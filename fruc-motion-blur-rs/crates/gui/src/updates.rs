//! The update checker's UI: the automatic checks (at start and every hour while the app stays
//! open), the banner above the queue, the release-notes window, the "Updates" card on the
//! Output tab, and the download / install flow.
//!
//! All network and file work runs on worker threads (fmb-update blocks) that hand their result
//! over a channel and wake the UI with `request_repaint`; nothing here waits. A check cannot
//! be interrupted mid-request (it gives up after 30 s on a dead network), but its thread is
//! detached, so it never holds up exit. A download polls a cancel flag between reads; the
//! flag is raised by "Cancel" and when the app closes, which then waits up to a second for
//! the download to remove its partial file. Installers and partial files left in the
//! download folder by earlier runs (installed, declined, or a download cut off by a crash)
//! are deleted at the next start.
//!
//! Only an installer whose SHA-256 GitHub published is installed from the app: the download
//! is checked against that digest and its size, and checked again right before it is
//! started (it may have waited for hours behind a render). Without a digest the banner
//! offers "Download", which opens the release page.
//!
//! The installer is never started while a render runs or starts, in the app or in the
//! command-line tool (`fmb.exe` holds [`fmb_core::CLI_RENDER_MUTEX_NAME`] while it renders):
//! setup closes both, which would end the render. The user can have it installed when the
//! render has finished instead.
//!
//! A silent update shows no messages, so one that fails would just leave the app closed.
//! Before the installer is started the version it installs is written to a small file next
//! to it ([`PENDING_NAME`]); a start that finds that file while still being another version
//! knows the update didn't finish, checks for the release again whatever the settings say,
//! and says so in the banner, with the path of setup's log, whatever that check finds.
//!
//! Preferences live in the settings.json "ui" map (`ui.update`, see [`crate::persist::UpdatePrefs`]); every
//! change to them is reported through [`Request::SavePrefs`]. Anything that needs the app
//! (dialogs, opening the browser, quitting for the installer) is handed out as a
//! [`Request`] from [`Updates::take_requests`].

use crate::persist::UiState;
use crate::platform;
use crate::theme;
use crate::widgets::{check, hint, tip, trailing_row};
use egui::{Button, Margin, RichText, Stroke, Vec2};
use fmb_core::fmt_size;
use fmb_update::{
    CHECK_INTERVAL_SECS, InstallerAsset, ReleaseInfo, UpdateError, UpdateStatus, Updater, Version,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Download progress wakes the UI at most this often (a fast line reports every 256 KiB).
const PROGRESS_REPAINT: Duration = Duration::from_millis(100);
/// How long closing the app waits for a cancelled download to clean up.
const EXIT_WAIT: Duration = Duration::from_secs(1);
/// The longest the app sleeps before it looks at the hourly check again. The wake-up is
/// scheduled for the moment the check is due; this cap only matters when the clock jumped
/// or the PC slept through the scheduled moment (then the check follows within this time).
const WAKE_CAP: Duration = Duration::from_secs(5 * 60);
/// While an install waits for a render in the command-line tool (which sends the app no
/// events), the app looks this often whether it has finished.
const CLI_POLL: Duration = Duration::from_secs(2);
/// The command-line render marker is looked up at most this often.
const CLI_PROBE_TTL: Duration = Duration::from_millis(500);

/// The file in the download folder that names the version a started installer installs.
const PENDING_NAME: &str = "pending-update.txt";
/// The installer that relaunched the app is still running for a moment and can't be deleted
/// yet; the clean-up tries once more after this long.
const CLEANUP_RETRY: Duration = Duration::from_secs(60);

/// Orders the start-up clean-up of the download folder against a download: `true` once a
/// download has begun, after which the clean-up must not touch the folder.
static DOWNLOAD_BEGUN: Mutex<bool> = Mutex::new(false);

/// What the app has to do for the update flow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    /// `ui.update` changed: save settings.json.
    SavePrefs,
    /// The installer is downloaded and verified: ask "Install now?" (then [`Request::Install`]
    /// through [`Updates::install_confirmed`], or [`Updates::install_declined`]).
    ConfirmInstall { version: String },
    /// "Update now" or "Install now" while a render runs: offer to update after it
    /// ([`Updates::install_after_run`] on yes, [`Updates::after_run_declined`] on no).
    ConfirmAfterRun,
    /// Install the downloaded update now, unless a render runs (then ask about afterwards):
    /// the app calls [`Updates::install_now`] with what keeps it back right now.
    Install,
    /// The installer has started: save and close the app now (setup replaces its files).
    Quit,
    /// Open a release page in the browser.
    OpenUrl(String),
}

/// What keeps the update from being installed right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Busy {
    Idle,
    /// A render runs or starts in the app.
    App,
    /// A render runs in the command-line tool (`fmb.exe`).
    Cli,
}

impl Busy {
    pub fn any(self) -> bool {
        self != Busy::Idle
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    /// The check when the app starts (if an hour has passed since the last one): silent on
    /// errors, honours "Skip this version".
    Startup,
    /// The check every hour while the app stays open: like `Startup`, and it never re-opens
    /// a banner the user closed for the same version.
    Hourly,
    /// "Check now": always reports, and shows a skipped or closed version again.
    Manual,
}

impl Origin {
    fn automatic(self) -> bool {
        self != Origin::Manual
    }
}

/// Wall-clock and monotonic time, injectable so tests can step through hours.
pub trait Clock {
    /// Unix seconds (may jump: the user or Windows sets the clock).
    fn unix_secs(&self) -> u64;
    /// Seconds since some fixed moment of this process; never goes back.
    fn mono_secs(&self) -> u64;
}

struct SystemClock(Instant);

impl Clock for SystemClock {
    fn unix_secs(&self) -> u64 {
        fmb_update::unix_now()
    }
    fn mono_secs(&self) -> u64 {
        self.0.elapsed().as_secs()
    }
}

/// Seconds until the next automatic check is due (0 = now), `None` when automatic checks
/// are off. Due when an hour has passed since the last finished check by the wall clock
/// (which also counts the time the app was closed or the PC slept), or by the monotonic
/// clock of this session (which keeps working when the wall clock was set back). A
/// `last_check` in the future therefore waits for the monotonic hour instead of checking at
/// once and again and again.
fn auto_check_wait(enabled: bool, last_check: u64, now: u64, mono_since: u64) -> Option<u64> {
    if !enabled {
        return None;
    }
    let wall = now
        .checked_sub(last_check)
        .map(|elapsed| CHECK_INTERVAL_SECS.saturating_sub(elapsed));
    let mono = CHECK_INTERVAL_SECS.saturating_sub(mono_since);
    Some(wall.map_or(mono, |w| w.min(mono)))
}

struct Check {
    origin: Origin,
    rx: Receiver<Result<UpdateStatus, UpdateError>>,
}

/// The inline result next to "Check now".
#[derive(Debug, Clone)]
enum Note {
    UpToDate,
    Available(String),
    Failed { text: String, detail: String },
}

struct Download {
    asset: InstallerAsset,
    done: Arc<AtomicU64>,
    total: Arc<AtomicU64>,
    cancel: Arc<AtomicBool>,
    rx: Receiver<Result<PathBuf, UpdateError>>,
    thread: Option<JoinHandle<()>>,
}

/// A downloaded and verified installer, with what it was verified against.
#[derive(Debug, Clone)]
struct Downloaded {
    path: PathBuf,
    size: u64,
    sha256: String,
}

const PHASE_VERIFYING: u8 = 0;
const PHASE_STARTING: u8 = 1;

/// What the install thread ended with.
enum Installed {
    Started,
    /// The file no longer matches what was downloaded (it was deleted).
    Damaged(UpdateError),
    /// The installer could not be started.
    NotStarted(String),
    /// A render started in the command-line tool while the installer was checked: not
    /// started, it waits for the render instead.
    Busy,
}

struct Installing {
    phase: Arc<AtomicU8>,
    rx: Receiver<Installed>,
    /// The file being installed (back to [`Stage::Ready`] if a render keeps it back).
    file: Downloaded,
    /// Setup has started and the app was asked to quit: nothing more comes from the thread
    /// (its sender is gone), and the stage must stay "installing" until the app has closed.
    started: bool,
}

enum Stage {
    /// The release is offered: "Update now" / "Download", "What's new", "Skip".
    Offer,
    Downloading(Download),
    /// Downloaded and verified, waiting for the user's go (or the end of the render).
    Ready(Downloaded),
    /// The installer is checked once more and started on a worker thread; the app closes
    /// when it has started.
    Installing(Installing),
    /// The download or the installer start failed: the banner's text, and the technical
    /// details for its tooltip.
    Failed {
        text: String,
        detail: String,
    },
}

pub struct Updates {
    ctx: egui::Context,
    clock: Box<dyn Clock>,
    /// Whether a render runs in the command-line tool right now.
    cli_probe: Box<dyn Fn() -> bool>,
    /// The same, uncached and usable on the install thread: its last look before setup
    /// starts.
    cli_probe_now: Arc<dyn Fn() -> bool + Send + Sync>,
    /// The install thread saw a command-line render: count it as running until then, even if
    /// the cached probe hasn't seen it yet.
    cli_seen_until: Option<Instant>,
    check: Option<Check>,
    /// `clock.mono_secs()` when a check was started or tried and has not finished: an
    /// automatic check that could not start is not tried again on every frame, but an hour
    /// later. Cleared when a check finishes.
    last_attempt_mono: Option<u64>,
    /// `clock.mono_secs()` when the last check finished, or when the app started.
    last_check_mono: u64,
    note: Option<Note>,
    /// The newer release a check found; kept while the banner is closed.
    release: Option<ReleaseInfo>,
    banner_open: bool,
    /// The version whose banner the user closed: automatic checks leave it closed.
    closed_for: Option<Version>,
    stage: Stage,
    notes_open: bool,
    /// The user agreed to update once the current render has finished.
    after_run: bool,
    /// "Install now?" or "install after the render?" is being asked.
    asking: bool,
    /// An installed (Inno Setup) copy, which can replace itself; otherwise "Download" opens
    /// the release page.
    installed_build: bool,
    /// The version of an update that was started before this start and didn't happen.
    unfinished: Option<String>,
    requests: Vec<Request>,
    /// Unit tests: the senders of the checks that were "started" (no thread, no network).
    #[cfg(test)]
    test_checks: Vec<mpsc::Sender<Result<UpdateStatus, UpdateError>>>,
    /// Unit tests: how often a check was tried, and whether trying fails to start one.
    #[cfg(test)]
    test_attempts: usize,
    #[cfg(test)]
    test_check_fails_to_start: bool,
}

impl Updates {
    pub fn new(ctx: &egui::Context) -> Self {
        let dir = download_dir();
        // A silent setup that is still running (this copy was started by hand meanwhile) is
        // not a failed update: its marker stays for the copy the setup starts afterwards.
        let setup_running = fmb_core::named_mutex_exists(fmb_core::SETUP_MUTEX_NAME)
            || fmb_core::named_mutex_exists(fmb_core::SETUP_WINDOW_MUTEX_NAME);
        let unfinished = take_unfinished_update(&dir, CURRENT_VERSION, setup_running);
        if let Some(v) = &unfinished {
            log::warn!(
                "the update to {v} did not finish (this is {CURRENT_VERSION}); setup's log: {}",
                dir.join(fmb_update::SETUP_LOG_NAME).display()
            );
        }
        let spawned = std::thread::Builder::new()
            .name("update-cleanup".into())
            .spawn(move || {
                if clean_download_dir(&dir) > 0 {
                    std::thread::sleep(CLEANUP_RETRY);
                    clean_download_dir(&dir);
                }
            });
        if let Err(e) = spawned {
            log::warn!("update clean-up thread: {e}");
        }
        let mut u = Self::bare(
            ctx,
            Box::new(SystemClock(Instant::now())),
            Box::new(cli_render_probe()),
        );
        u.installed_build = installed_build();
        u.unfinished = unfinished;
        u
    }

    /// The state without any side effect (no marker read, no clean-up thread).
    fn bare(ctx: &egui::Context, clock: Box<dyn Clock>, cli_probe: Box<dyn Fn() -> bool>) -> Self {
        let last_check_mono = clock.mono_secs();
        Self {
            ctx: ctx.clone(),
            clock,
            cli_probe,
            cli_probe_now: Arc::new(|| fmb_core::named_mutex_exists(&cli_mutex_name())),
            cli_seen_until: None,
            check: None,
            last_attempt_mono: None,
            last_check_mono,
            note: None,
            release: None,
            banner_open: false,
            closed_for: None,
            stage: Stage::Offer,
            notes_open: false,
            after_run: false,
            asking: false,
            installed_build: false,
            unfinished: None,
            requests: Vec::new(),
            #[cfg(test)]
            test_checks: Vec::new(),
            #[cfg(test)]
            test_attempts: 0,
            #[cfg(test)]
            test_check_fails_to_start: false,
        }
    }

    /// The check at start: when an hour has passed since the last one and the user hasn't
    /// switched automatic checks off, or whatever the settings say when an update didn't
    /// finish.
    pub fn startup(&mut self, ui_state: &UiState) {
        let prefs = ui_state.update_prefs();
        let now = self.clock.unix_secs();
        if self.unfinished.is_some() {
            // The user asked for this update: find it again to say what happened.
            self.start_check(Origin::Startup);
        } else if !prefs.check_on_startup {
            log::info!("automatic update checks are off");
        } else if fmb_update::should_check(prefs.last_check, now, CHECK_INTERVAL_SECS) {
            self.start_check(Origin::Startup);
        } else {
            log::info!("update check skipped: the last one was less than an hour ago");
        }
    }

    /// The hourly check while the app stays open; call every frame (it is cheap). Starts a
    /// check when one is due and nothing of the update flow is in progress, and otherwise
    /// schedules a repaint for when it will be due (at most [`WAKE_CAP`] ahead), so an idle
    /// window is woken once for it instead of being polled. Returns that wait.
    pub fn tick(&mut self, ui_state: &UiState) -> Option<Duration> {
        let prefs = ui_state.update_prefs();
        if self.auto_check_blocked() {
            // Every one of these ends with an event that repaints (a check or download
            // finishing, a dialog answered, a render ending), and then this runs again.
            return None;
        }
        let mono = self.clock.mono_secs();
        let mono_since = mono.saturating_sub(self.last_check_mono);
        let mut wait = auto_check_wait(
            prefs.check_on_startup,
            prefs.last_check,
            self.clock.unix_secs(),
            mono_since,
        )?;
        // A check that was tried but could not start doesn't count as finished (nothing
        // stored it): without this it would be tried again on every frame.
        if let Some(a) = self.last_attempt_mono {
            wait = wait.max(CHECK_INTERVAL_SECS.saturating_sub(mono.saturating_sub(a)));
        }
        if wait == 0 {
            self.start_check(Origin::Hourly);
            return None;
        }
        let d = Duration::from_secs(wait).min(WAKE_CAP);
        self.ctx.request_repaint_after(d);
        Some(d)
    }

    /// An automatic check must not start now: a check runs already, a download or an
    /// installer start is under way, the user is being asked about installing, or an install
    /// is promised for the end of a render (a check could otherwise swap what the user
    /// agreed to install).
    fn auto_check_blocked(&self) -> bool {
        self.check.is_some()
            || self.asking
            || self.after_run
            || matches!(self.stage, Stage::Downloading(_) | Stage::Installing(_))
    }

    pub fn take_requests(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.requests)
    }

    /// A release-notes window is open (keyboard shortcuts of the main window pause).
    pub fn modal_open(&self) -> bool {
        self.notes_open
    }

    /// The installer is being checked or started: the app must not start a render now.
    pub fn installing(&self) -> bool {
        matches!(self.stage, Stage::Installing(_))
    }

    /// What keeps the update from being installed right now (`app_busy`: a render runs or
    /// starts in the app).
    pub fn busy(&self, app_busy: bool) -> Busy {
        if app_busy {
            Busy::App
        } else if self.cli_seen_until.is_some_and(|t| Instant::now() < t) || (self.cli_probe)() {
            Busy::Cli
        } else {
            Busy::Idle
        }
    }

    fn start_check(&mut self, origin: Origin) {
        if let Some(c) = &mut self.check {
            // A click on "Check now" during an automatic check makes it report like a manual one.
            if origin == Origin::Manual {
                c.origin = Origin::Manual;
            }
            return;
        }
        self.last_attempt_mono = Some(self.clock.mono_secs());
        #[cfg(test)]
        {
            self.test_attempts += 1;
            if self.test_check_fails_to_start {
                log::warn!("update check ({origin:?}) could not start (unit test)");
                return;
            }
            log::info!("update check ({origin:?}) started (unit test)");
            let (tx, rx) = mpsc::channel();
            self.test_checks.push(tx);
            self.check = Some(Check { origin, rx });
        }
        #[cfg(not(test))]
        self.spawn_check(origin);
    }

    #[cfg(not(test))]
    fn spawn_check(&mut self, origin: Origin) {
        let Some(updater) = updater() else {
            if origin == Origin::Manual {
                self.note = Some(Note::Failed {
                    text: "Update checks are switched off in the self-test.".into(),
                    detail: String::new(),
                });
            }
            return;
        };
        log::info!("update check ({origin:?}) started");
        let (tx, rx) = mpsc::channel();
        let ctx = self.ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("update-check".into())
            .spawn(move || {
                let _ = tx.send(updater.check(CURRENT_VERSION));
                ctx.request_repaint();
            });
        match spawned {
            Ok(_) => self.check = Some(Check { origin, rx }),
            Err(e) => {
                log::warn!("update check thread: {e}");
                if origin == Origin::Manual {
                    self.note = Some(Note::Failed {
                        text: "Couldn't start the update check.".into(),
                        detail: e.to_string(),
                    });
                }
            }
        }
    }

    /// Picks up finished checks, downloads and installer starts; starts a promised install
    /// once the render has ended (`app_busy`: a render runs or starts in the app).
    pub fn poll(&mut self, ui_state: &mut UiState, app_busy: bool) {
        if let Some(c) = &self.check {
            let origin = c.origin;
            match c.rx.try_recv() {
                Ok(result) => {
                    self.check = None;
                    self.check_finished(origin, result, ui_state);
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.check = None;
                    let e = UpdateError::InvalidResponse("the update check stopped".into());
                    self.check_finished(origin, Err(e), ui_state);
                }
            }
        }
        if let Stage::Downloading(d) = &self.stage {
            match d.rx.try_recv() {
                Ok(Ok(path)) => {
                    let asset = d.asset.clone();
                    self.downloaded(path, &asset, app_busy);
                }
                Ok(Err(UpdateError::Cancelled)) => {
                    log::info!("update download cancelled");
                    self.stage = Stage::Offer;
                }
                Ok(Err(e)) => {
                    log::warn!("update download failed: {e}");
                    self.after_run = false;
                    let text = match &e {
                        UpdateError::ChecksumMismatch { .. } | UpdateError::SizeMismatch { .. } => {
                            DAMAGED.to_owned()
                        }
                        UpdateError::Network(_) => {
                            "The download failed: couldn't reach GitHub.".to_owned()
                        }
                        _ => format!("The download failed: {}", sentence(&e)),
                    };
                    self.stage = failed(text, e.to_string());
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.after_run = false;
                    self.stage = failed("The download stopped unexpectedly.", "");
                }
            }
        }
        if let Stage::Installing(i) = &mut self.stage
            && !i.started
        {
            match i.rx.try_recv() {
                Ok(Installed::Started) => {
                    // Final: the thread has ended, and the app closes on `Quit`. Polling the
                    // receiver again would report its end as a failed start.
                    i.started = true;
                    self.requests.push(Request::Quit);
                }
                Ok(Installed::Busy) => {
                    log::info!(
                        "a render started in the command-line tool; the update waits for it"
                    );
                    let file = i.file.clone();
                    self.stage = Stage::Ready(file);
                    self.after_run = true;
                    self.banner_open = true;
                    // The cached probe may not have seen it yet.
                    self.cli_seen_until = Some(Instant::now() + CLI_PROBE_TTL);
                    self.ctx.request_repaint_after(CLI_POLL);
                }
                Ok(Installed::Damaged(e)) => {
                    log::warn!("the downloaded installer changed before it was started: {e}");
                    self.after_run = false;
                    self.banner_open = true;
                    self.stage = failed(DAMAGED, e.to_string());
                }
                Ok(Installed::NotStarted(e)) => self.launch_failed(e),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.launch_failed("the installer start stopped unexpectedly".into());
                }
            }
        }
        if self.after_run && matches!(self.stage, Stage::Ready(_)) {
            match self.busy(app_busy) {
                Busy::Idle => {
                    log::info!("rendering finished; installing the update as promised");
                    self.after_run = false;
                    self.requests.push(Request::Install);
                }
                // The command-line tool sends no events: look again in a moment.
                Busy::Cli => self.ctx.request_repaint_after(CLI_POLL),
                Busy::App => {}
            }
        }
    }

    fn check_finished(
        &mut self,
        origin: Origin,
        result: Result<UpdateStatus, UpdateError>,
        ui_state: &mut UiState,
    ) {
        // Stored even after a failure, so a rate limit or an offline PC isn't asked again
        // at every start or every frame; the next automatic check is an hour later.
        let mut prefs = ui_state.update_prefs();
        prefs.last_check = self.clock.unix_secs();
        self.last_check_mono = self.clock.mono_secs();
        // It finished: the usual rule (either clock) decides the next one.
        self.last_attempt_mono = None;
        ui_state.set_update_prefs(&prefs);
        self.requests.push(Request::SavePrefs);
        match result {
            Ok(UpdateStatus::UpToDate { latest }) => {
                log::info!("update check ({origin:?}): up to date, latest release {latest}");
                self.note = Some(Note::UpToDate);
                self.unfinished_without_release();
            }
            Ok(UpdateStatus::Available(release)) => {
                log::info!(
                    "update check ({origin:?}): {} available (installer: {}, sha256: {})",
                    release.tag,
                    release
                        .installer
                        .as_ref()
                        .map_or("none", |a| a.name.as_str()),
                    release
                        .installer
                        .as_ref()
                        .is_some_and(|a| a.sha256.is_some())
                );
                self.note = Some(Note::Available(release.version.to_string()));
                let skipped = !prefs.skipped_version.is_empty()
                    && prefs.skipped_version.eq_ignore_ascii_case(&release.tag);
                let unfinished = self.unfinished.take();
                if origin.automatic() && skipped && unfinished.is_none() {
                    log::info!("{} was skipped by the user; no banner", release.tag);
                } else {
                    let found = release.version.to_string();
                    self.offer(release, origin);
                    if let Some(v) = unfinished {
                        // Another version than the one that failed is now the latest: say
                        // both, and "Try again" installs the newer one.
                        let now = if v == found {
                            String::new()
                        } else {
                            format!(" {found} is available.")
                        };
                        self.stage = unfinished_stage(&v, &now);
                        self.banner_open = true;
                    }
                }
            }
            Err(e) => {
                log::warn!("update check ({origin:?}) failed: {e}");
                self.unfinished_without_release();
                // Automatic checks stay silent on errors.
                if origin == Origin::Manual {
                    self.note = Some(Note::Failed {
                        text: friendly(&e),
                        detail: e.to_string(),
                    });
                }
            }
        }
    }

    /// The check found no release to offer (up to date, or it failed): the update that didn't
    /// finish is still reported, in a banner without a release (only "Download", which opens
    /// the releases page, and close).
    fn unfinished_without_release(&mut self) {
        if let Some(v) = self.unfinished.take()
            && self.release.is_none()
        {
            self.stage = unfinished_stage(&v, "");
            self.banner_open = true;
        }
    }

    fn offer(&mut self, release: ReleaseInfo, origin: Origin) {
        if matches!(self.stage, Stage::Installing(_)) {
            // A check that was already running when the install began: setup for the
            // release the user agreed to is being started and the app closes in a moment.
            // Swapping the release now would drop that install's result (no quit, no save)
            // while setup still starts; the newer one is found again after the update.
            log::info!(
                "{} found while an update is being installed; left for later",
                release.tag
            );
            return;
        }
        let same = self
            .release
            .as_ref()
            .is_some_and(|r| r.version == release.version);
        // A repeated check must not throw away a download in progress or a finished one.
        if !same || matches!(self.stage, Stage::Failed { .. }) {
            self.cancel_download();
            self.stage = Stage::Offer;
            // A promise to install was given for another file.
            self.after_run = false;
        }
        let closed = origin.automatic() && self.closed_for.as_ref() == Some(&release.version);
        if closed {
            log::info!("{}: the banner stays closed", release.tag);
        } else {
            self.banner_open = true;
        }
        self.release = Some(release);
    }

    /// The release can be installed from the app: an installed copy, an installer asset,
    /// and a SHA-256 digest from GitHub to verify it against.
    fn can_update_in_app(&self) -> bool {
        self.installed_build
            && self
                .release
                .as_ref()
                .and_then(|r| r.installer.as_ref())
                .is_some_and(|a| a.sha256.is_some())
    }

    /// Why "Download" is offered instead of "Update now" (its tooltip).
    fn download_reason(&self) -> &'static str {
        let asset = self.release.as_ref().and_then(|r| r.installer.as_ref());
        if self.release.is_none() {
            "Open the releases page in your browser"
        } else if !self.installed_build {
            "This copy wasn't installed with the installer, so it can't update itself; \
             opens the release page in your browser"
        } else if asset.is_none() {
            "This release has no installer for the app to use; opens the release page in \
             your browser"
        } else {
            "GitHub published no SHA-256 checksum for the installer, so the app can't verify \
             it; opens the release page in your browser"
        }
    }

    fn update_now(&mut self, busy: Busy) {
        if busy.any() {
            self.ask_after_run();
        } else {
            self.start_download();
        }
    }

    /// Asks the app to offer "install when the render has finished" ([`Request::ConfirmAfterRun`]).
    fn ask_after_run(&mut self) {
        self.asking = true;
        self.requests.push(Request::ConfirmAfterRun);
    }

    fn start_download(&mut self) {
        if matches!(self.stage, Stage::Downloading(_) | Stage::Installing(_)) {
            return;
        }
        if let Stage::Ready(d) = &self.stage {
            // Already here: straight to the question (or the install after the run).
            if !self.after_run {
                let version = self.version_text();
                log::info!("update {version} already downloaded: {}", d.path.display());
                self.asking = true;
                self.requests.push(Request::ConfirmInstall { version });
            }
            return;
        }
        if !self.can_update_in_app() {
            return;
        }
        let Some(asset) = self.release.as_ref().and_then(|r| r.installer.clone()) else {
            return;
        };
        let Some(updater) = updater() else { return };
        let dir = download_dir();
        log::info!(
            "downloading {} ({} bytes) to {}",
            asset.name,
            asset.size,
            dir.display()
        );
        let done = Arc::new(AtomicU64::new(0));
        let total = Arc::new(AtomicU64::new(asset.size));
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let ctx = self.ctx.clone();
        let (d, t, c) = (done.clone(), total.clone(), cancel.clone());
        let a = asset.clone();
        let spawned = std::thread::Builder::new()
            .name("update-download".into())
            .spawn(move || {
                if let Ok(mut begun) = DOWNLOAD_BEGUN.lock() {
                    *begun = true;
                }
                let mut last = Instant::now();
                let progress = |bytes: u64, of: u64| {
                    d.store(bytes, Ordering::Relaxed);
                    t.store(of, Ordering::Relaxed);
                    if last.elapsed() >= PROGRESS_REPAINT {
                        last = Instant::now();
                        ctx.request_repaint();
                    }
                };
                let result = updater.download_installer(&a, &dir, progress, &c);
                let _ = tx.send(result);
                ctx.request_repaint();
            });
        match spawned {
            Ok(thread) => {
                self.stage = Stage::Downloading(Download {
                    asset,
                    done,
                    total,
                    cancel,
                    rx,
                    thread: Some(thread),
                });
            }
            Err(e) => self.stage = failed("Couldn't start the download.", e.to_string()),
        }
    }

    fn cancel_download(&mut self) {
        if let Stage::Downloading(d) = &self.stage {
            d.cancel.store(true, Ordering::Relaxed);
        }
    }

    fn downloaded(&mut self, path: PathBuf, asset: &InstallerAsset, app_busy: bool) {
        let Some(sha256) = asset.sha256.clone() else {
            // Never offered without a digest; refuse rather than install something unverified.
            let _ = std::fs::remove_file(&path);
            self.after_run = false;
            self.stage = failed(
                "GitHub published no checksum for this installer, so it can't be installed \
                 from the app.",
                "",
            );
            return;
        };
        log::info!(
            "update downloaded and verified (size and SHA-256): {}",
            path.display()
        );
        self.stage = Stage::Ready(Downloaded {
            path,
            size: asset.size,
            sha256,
        });
        if self.after_run {
            // `poll` starts it as soon as the render is over.
            if !self.busy(app_busy).any() {
                self.after_run = false;
                self.requests.push(Request::Install);
            }
        } else {
            self.asking = true;
            self.requests.push(Request::ConfirmInstall {
                version: self.version_text(),
            });
        }
    }

    /// "Install now?" was answered with yes: the app installs (or, if a render runs
    /// meanwhile, asks about installing afterwards).
    pub fn install_confirmed(&mut self) {
        self.asking = false;
        if matches!(self.stage, Stage::Ready(_)) {
            self.requests.push(Request::Install);
        }
    }

    /// "Install now?" was answered with no: the banner keeps an "Install now" button.
    pub fn install_declined(&mut self) {
        log::info!("update install postponed");
        self.asking = false;
        self.banner_open = true;
    }

    /// The user agreed to update when the render has finished: download now if needed.
    pub fn install_after_run(&mut self) {
        log::info!("update will be installed when rendering finishes");
        self.asking = false;
        self.after_run = true;
        self.banner_open = true;
        // A download already running just carries on (and installs when the run is over).
        if matches!(self.stage, Stage::Offer | Stage::Failed { .. }) {
            self.stage = Stage::Offer;
            self.start_download();
            if !matches!(self.stage, Stage::Downloading(_)) {
                // The download could not start: there is nothing to install afterwards, and
                // a promise left standing would block every automatic check.
                log::warn!("the update download could not start; nothing waits for the render");
                self.after_run = false;
            }
        }
    }

    /// "Install it when rendering has finished?" was answered with no.
    pub fn after_run_declined(&mut self) {
        self.asking = false;
    }

    /// [`Request::Install`]: installs now, unless a render runs or starts (`busy`, looked up
    /// by the app right now: a render may have started while "Install now?" was open); then
    /// asks about installing afterwards instead.
    pub fn install_now(&mut self, busy: Busy) {
        if busy.any() {
            log::info!("install held back: a render runs ({busy:?})");
            self.ask_after_run();
        } else {
            self.begin_install();
        }
    }

    /// Installs the downloaded update: on a worker thread, checks the file's size and
    /// SHA-256 once more, notes which version it installs (so the next start can tell
    /// whether it worked), and starts it as a silent update. The app must have made sure no
    /// render runs; [`Request::Quit`] follows when setup has started.
    fn begin_install(&mut self) {
        let Stage::Ready(d) = &self.stage else {
            return;
        };
        let file = d.clone();
        let d = d.clone();
        let version = self.version_text();
        let phase = Arc::new(AtomicU8::new(PHASE_VERIFYING));
        let (tx, rx) = mpsc::channel();
        let ctx = self.ctx.clone();
        let p = phase.clone();
        let cli_busy = self.cli_probe_now.clone();
        log::info!("checking {} again before starting it", d.path.display());
        let spawned = std::thread::Builder::new()
            .name("update-install".into())
            .spawn(move || {
                let _ = tx.send(install(&d, &version, &p, &ctx, &*cli_busy));
                ctx.request_repaint();
            });
        match spawned {
            Ok(_) => {
                self.banner_open = true;
                self.stage = Stage::Installing(Installing {
                    phase,
                    rx,
                    file,
                    started: false,
                });
            }
            Err(e) => self.launch_failed(e.to_string()),
        }
    }

    /// Starting the installer failed: the app stays open and says so.
    fn launch_failed(&mut self, error: String) {
        log::warn!("could not start the installer: {error}");
        self.after_run = false;
        self.banner_open = true;
        self.stage = failed(format!("Couldn't start the installer: {error}"), "");
    }

    fn version_text(&self) -> String {
        self.release
            .as_ref()
            .map_or_else(String::new, |r| r.version.to_string())
    }

    fn release_page(&self) -> String {
        self.release.as_ref().map_or_else(
            || fmb_update::RELEASES_PAGE.to_owned(),
            |r| r.html_url.clone(),
        )
    }

    /// The banner's text, its colour and its tooltip, `None` while it is hidden.
    fn banner_text(&self, busy: Busy) -> Option<(String, egui::Color32, String)> {
        if !self.banner_open {
            return None;
        }
        if self.release.is_none() && !matches!(self.stage, Stage::Failed { .. }) {
            return None;
        }
        let v = self.version_text();
        let waits_for = match busy {
            Busy::Cli => "the render in the command-line tool finishes",
            _ => "rendering finishes",
        };
        let cli_detail = if busy == Busy::Cli {
            "A render is running in the command-line tool (fmb.exe). Installing now would end \
             it, so the update waits until it has finished."
        } else {
            ""
        };
        let (text, color) = match &self.stage {
            Stage::Offer => (
                format!("FRUC Motion Blur {v} is available (you have {CURRENT_VERSION})"),
                theme::c().text_bright,
            ),
            Stage::Downloading(d) => {
                let done = d.done.load(Ordering::Relaxed);
                let total = d.total.load(Ordering::Relaxed).max(1);
                let pct = (done as f64 / total as f64 * 100.0).floor();
                let mut t = format!(
                    "Downloading FRUC Motion Blur {v}...  {pct:.0}%  ({} of {})",
                    fmt_size(done),
                    fmt_size(total)
                );
                if self.after_run {
                    t.push_str(&format!("  ·  installs when {waits_for}"));
                }
                (t, theme::c().text_bright)
            }
            Stage::Ready(_) if self.after_run && busy.any() => (
                format!("FRUC Motion Blur {v} will be installed when {waits_for}"),
                theme::c().text_bright,
            ),
            Stage::Ready(_) => (
                format!("FRUC Motion Blur {v} is downloaded and ready to install"),
                theme::c().text_bright,
            ),
            Stage::Installing(i) => {
                let t = if i.phase.load(Ordering::Relaxed) == PHASE_VERIFYING {
                    format!("Checking the downloaded installer of FRUC Motion Blur {v}...")
                } else {
                    format!("Starting the installer of FRUC Motion Blur {v}...")
                };
                (t, theme::c().text_bright)
            }
            Stage::Failed { text, .. } => (text.clone(), theme::c().error),
        };
        let detail = match &self.stage {
            Stage::Failed { detail, .. } if !detail.is_empty() => format!("{text}\n\n{detail}"),
            Stage::Ready(_) | Stage::Downloading(_) if self.after_run && !cli_detail.is_empty() => {
                format!("{text}\n\n{cli_detail}")
            }
            Stage::Installing(_) => format!(
                "{text}\n\nIts size and SHA-256 are compared with what GitHub published once \
                 more; then the app closes, the update installs and the app starts again."
            ),
            _ => text.clone(),
        };
        Some((text, color, detail))
    }

    /// The slim banner above the queue (`app_busy`: a render runs or starts in the app).
    pub fn banner(&mut self, ui: &mut egui::Ui, ui_state: &mut UiState, app_busy: bool) {
        if !self.banner_open {
            let id = egui::Id::unique("update banner light");
            crate::fx::enter(ui.ctx(), id, false, 0.25);
            return;
        }
        let busy = self.busy(app_busy);
        let Some((text, color, detail)) = self.banner_text(busy) else {
            return;
        };
        // it comes in from above; another stage of it lights up
        let id = egui::Id::unique("update banner light");
        let come = crate::fx::enter(ui.ctx(), id, true, 0.25);
        let words: String = text.chars().filter(|c| !c.is_ascii_digit()).collect();
        let new = crate::fx::changed(ui.ctx(), id.with("stage"), words, 0.35);
        let color = crate::fx::mix(theme::c().text_bright, color, new);
        crate::fx::slide(ui, come, Vec2::new(0.0, -14.0), |ui| {
            self.banner_frame(ui, ui_state, busy, &text, color, &detail);
        });
    }

    fn banner_frame(
        &mut self,
        ui: &mut egui::Ui,
        ui_state: &mut UiState,
        busy: Busy,
        text: &str,
        color: egui::Color32,
        detail: &str,
    ) {
        let downloading = match &self.stage {
            Stage::Downloading(d) => {
                let total = d.total.load(Ordering::Relaxed).max(1);
                Some(d.done.load(Ordering::Relaxed) as f32 / total as f32)
            }
            _ => None,
        };
        let installing = matches!(self.stage, Stage::Installing(_));
        egui::Frame::new()
            .fill(theme::c().banner)
            .stroke(Stroke::new(1.0, theme::c().accent.gamma_multiply(0.6)))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(12, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let lead = |ui: &mut egui::Ui| {
                    let r = ui.add(
                        egui::Label::new(RichText::new(text).color(color).strong())
                            .truncate()
                            // The tooltip below already holds the full text.
                            .show_tooltip_when_elided(false),
                    );
                    crate::probe!(ui.ctx(), r.rect, "update:banner");
                    r.on_hover_text(detail);
                };
                trailing_row(ui, "update banner", lead, |ui| {
                    ui.add_space(4.0);
                    if let Some(f) = downloading {
                        // On the same row, so the banner keeps its height.
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::new(160.0, 6.0), egui::Sense::hover());
                        crate::widgets::bar(ui, rect, f);
                        ui.add_space(4.0);
                    }
                    if installing {
                        // Same height as a row with buttons.
                        ui.add_sized(Vec2::new(28.0, 28.0), egui::Spinner::new().size(16.0));
                    }
                    self.banner_buttons(ui, ui_state, busy);
                });
            });
        ui.add_space(8.0);
    }

    fn banner_buttons(&mut self, ui: &mut egui::Ui, ui_state: &mut UiState, busy: Busy) {
        let button = |ui: &mut egui::Ui, label: &str, tooltip: &str| {
            // The step that updates is the accent button.
            let main = matches!(label, "Update now" | "Install now" | "Try again");
            let b = if main {
                Button::new(RichText::new(label).color(egui::Color32::WHITE).strong())
                    .fill(theme::c().accent)
                    .stroke(Stroke::NONE)
            } else {
                Button::new(label)
            };
            let r = ui.add(b.min_size(Vec2::new(0.0, 28.0)));
            crate::probe_ui!(ui, r, "update:{label}");
            if tooltip.is_empty() {
                r.clicked()
            } else {
                r.on_hover_text(tooltip).clicked()
            }
        };
        let close = |ui: &mut egui::Ui| {
            let r = ui.add(
                Button::new(RichText::new("✕").color(theme::c().muted))
                    .frame(false)
                    .min_size(Vec2::new(26.0, 26.0)),
            );
            crate::probe_ui!(ui, r, "update:close");
            r.on_hover_text("Hide this until a newer version is found or you check by hand")
                .clicked()
        };
        match &self.stage {
            Stage::Installing(_) => {}
            Stage::Downloading(_) => {
                if button(ui, "Cancel", "Stop the download") {
                    self.after_run = false;
                    self.cancel_download();
                }
            }
            Stage::Ready(_) if self.after_run && busy.any() => {
                if button(ui, "Cancel", "Don't install it after this render") {
                    log::info!("update after the run cancelled");
                    self.after_run = false;
                }
            }
            // Buttons in reading order (Tab follows it): [Install now] [What's new] [x].
            Stage::Ready(_) => {
                if button(
                    ui,
                    "Install now",
                    "Close the app, install the update and start again",
                ) {
                    if busy.any() {
                        self.ask_after_run();
                    } else {
                        self.install_confirmed();
                    }
                }
                if button(ui, "What's new", "") {
                    self.notes_open = true;
                }
                if close(ui) {
                    self.close_banner();
                }
            }
            // [What's new] [Update now | Download] [Skip this version] [x]
            Stage::Offer | Stage::Failed { .. } => {
                let known = self.release.is_some();
                if known && button(ui, "What's new", "") {
                    self.notes_open = true;
                }
                if self.can_update_in_app() {
                    let label = if matches!(self.stage, Stage::Failed { .. }) {
                        "Try again"
                    } else {
                        "Update now"
                    };
                    if button(
                        ui,
                        label,
                        "Download the installer, then close the app and update it",
                    ) {
                        self.stage = Stage::Offer;
                        self.update_now(busy);
                    }
                } else if button(ui, "Download", self.download_reason()) {
                    self.requests.push(Request::OpenUrl(self.release_page()));
                }
                if known
                    && button(
                        ui,
                        "Skip this version",
                        "Don't tell me about this version again",
                    )
                {
                    self.skip_version(ui_state);
                }
                if close(ui) {
                    self.close_banner();
                }
            }
        }
    }

    fn close_banner(&mut self) {
        self.banner_open = false;
        self.closed_for = self.release.as_ref().map(|r| r.version.clone());
    }

    fn skip_version(&mut self, ui_state: &mut UiState) {
        let Some(tag) = self.release.as_ref().map(|r| r.tag.clone()) else {
            return;
        };
        log::info!("skipping {tag}");
        let mut prefs = ui_state.update_prefs();
        prefs.skipped_version = tag;
        ui_state.set_update_prefs(&prefs);
        self.requests.push(Request::SavePrefs);
        self.cancel_download();
        self.stage = Stage::Offer;
        self.after_run = false;
        self.close_banner();
    }

    /// The "What's new" window.
    pub fn notes_window(&mut self, ctx: &egui::Context) {
        if !self.notes_open {
            return;
        }
        let Some(r) = &self.release else {
            self.notes_open = false;
            return;
        };
        let mut close = false;
        let mut open_page = false;
        let modal = egui::Modal::new(egui::Id::unique("release notes"))
            .frame(crate::widgets::dialog_frame(ctx))
            .show(ctx, |ui| {
                let width = (ctx.content_rect().width() - 120.0).clamp(320.0, 640.0);
                ui.set_width(width);
                ui.label(
                    RichText::new(format!("What's new in {}", r.name))
                        .size(theme::TITLE)
                        .strong()
                        .color(theme::c().text_bright),
                );
                let mut sub = format!("Version {}", r.version);
                if let Some(date) = r.published_at.as_deref().and_then(|d| d.get(..10)) {
                    sub.push_str(&format!(" · released {date}"));
                }
                sub.push_str(&format!(" · you have {CURRENT_VERSION}"));
                ui.label(
                    RichText::new(sub)
                        .color(theme::c().muted)
                        .size(theme::SMALL),
                );
                ui.add_space(8.0);
                let max_h = (ctx.content_rect().height() - 220.0).clamp(120.0, 460.0);
                let area = egui::Frame::new()
                    .fill(theme::c().bg)
                    .stroke(Stroke::new(1.0, theme::c().border))
                    .corner_radius(8)
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(max_h)
                            .auto_shrink([false, true])
                            .show(ui, |ui| notes_ui(ui, &r.notes));
                    });
                crate::probe!(ui.ctx(), area.response.rect, "update:notes");
                ui.add_space(12.0);
                trailing_row(
                    ui,
                    "notes buttons",
                    |_| {},
                    |ui| {
                        let p = ui.add(
                            Button::new(
                                RichText::new("Open the release page ↗").color(theme::c().accent),
                            )
                            .frame(false)
                            .min_size(Vec2::new(0.0, 30.0)),
                        );
                        crate::probe!(ui.ctx(), p.rect, "update:notes_page");
                        open_page |= p.on_hover_text(&r.html_url).clicked();
                        let c = ui.add(Button::new("Close").min_size(Vec2::new(84.0, 30.0)));
                        crate::probe!(ui.ctx(), c.rect, "update:notes_close");
                        if !ui.memory(|m| m.focused().is_some()) {
                            c.request_focus();
                        }
                        close |= c.clicked();
                    },
                );
            });
        if open_page {
            self.requests.push(Request::OpenUrl(r.html_url.clone()));
        }
        if close || modal.should_close() {
            self.notes_open = false;
        }
    }

    /// The "Updates" card on the Output tab. Returns true when a preference changed.
    pub fn card(&mut self, ui: &mut egui::Ui, ui_state: &mut UiState) -> bool {
        let mut prefs = ui_state.update_prefs();
        let mut changed = false;
        let r = check(
            ui,
            &mut prefs.check_on_startup,
            "Check for updates automatically",
        );
        crate::probe_ui!(ui, r, "update_on_startup");
        let r = tip(
            r,
            "When the app starts and then every hour while it is open (at most once an hour).\n\
             Only asks GitHub which version is the newest; nothing about you or your PC is sent.\n\
             Nothing is downloaded or installed without your OK.",
        );
        if r.changed() {
            ui_state.set_update_prefs(&prefs);
            changed = true;
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            let checking = self.check.is_some();
            let r = ui.add_enabled(
                !checking && !self.installing(),
                Button::new("Check now").min_size(Vec2::new(96.0, 28.0)),
            );
            crate::probe_ui!(ui, r, "update_check_now");
            if r.on_hover_text("Ask GitHub for the newest version now")
                .clicked()
            {
                self.start_check(Origin::Manual);
            }
            let id = egui::Id::unique("update note light");
            let t = crate::fx::changed(ui.ctx(), id, checking, 0.3);
            if checking {
                ui.add(egui::Spinner::new().size(16.0));
                ui.label(RichText::new("Checking...").color(theme::c().muted));
            } else if let Some(note) = &self.note {
                let (text, color, detail) = match note {
                    Note::UpToDate => (
                        format!("You're up to date ({CURRENT_VERSION})"),
                        theme::c().done_text,
                        "",
                    ),
                    Note::Available(v) => {
                        (format!("Update available: {v}"), theme::c().accent_text, "")
                    }
                    Note::Failed { text, detail } => {
                        (text.clone(), theme::c().error, detail.as_str())
                    }
                };
                let r = egui::Label::new(RichText::new(&text).color(color)).wrap();
                let r = crate::fx::slide(ui, t, Vec2::new(10.0, 0.0), |ui| ui.add(r));
                crate::probe!(ui.ctx(), r.rect, "update:note");
                if !detail.is_empty() {
                    r.on_hover_text(detail);
                }
            }
        });
        hint(ui, &format!("You have FRUC Motion Blur {CURRENT_VERSION}."));
        changed
    }
}

impl Updates {
    /// The app is closing: stop a download and give it a moment to remove its partial file
    /// (the process ends right after, taking a detached thread with it mid-cleanup).
    pub fn shutdown(&mut self) {
        self.cancel_download();
        let Stage::Downloading(d) = &mut self.stage else {
            return;
        };
        let Some(thread) = d.thread.take() else {
            return;
        };
        let deadline = Instant::now() + EXIT_WAIT;
        while !thread.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if thread.is_finished() {
            let _ = thread.join();
            log::info!("update download stopped for exit");
        } else {
            log::warn!("the update download did not stop in time; the next start removes it");
        }
    }
}

impl Drop for Updates {
    fn drop(&mut self) {
        // Never keep a download going after the window closed.
        self.cancel_download();
    }
}

/// What the banner says when a download doesn't match what GitHub published.
const DAMAGED: &str =
    "The download was damaged (it doesn't match what GitHub published), so it was deleted.";

/// The install thread: verify again, look once more (uncached) for a render in the
/// command-line tool (`cli_busy`), write the marker, start setup.
fn install(
    d: &Downloaded,
    version: &str,
    phase: &AtomicU8,
    ctx: &egui::Context,
    cli_busy: &dyn Fn() -> bool,
) -> Installed {
    #[cfg(feature = "selftest")]
    {
        let pause = TEST_VERIFY_PAUSE_MS.load(Ordering::Relaxed);
        if pause > 0 {
            std::thread::sleep(Duration::from_millis(pause));
        }
    }
    if let Err(e) = fmb_update::verify_installer(&d.path, d.size, &d.sha256) {
        if let Err(r) = std::fs::remove_file(&d.path)
            && r.kind() != std::io::ErrorKind::NotFound
        {
            log::warn!("could not delete {}: {r}", d.path.display());
        }
        return Installed::Damaged(e);
    }
    // Hashing took a moment; a render that started in it would be ended by setup.
    if cli_busy() {
        return Installed::Busy;
    }
    phase.store(PHASE_STARTING, Ordering::Relaxed);
    ctx.request_repaint();
    let pending = d.path.with_file_name(PENDING_NAME);
    let real = !platform::is_dry_run();
    if !version.is_empty()
        && let Err(e) = std::fs::write(&pending, version)
    {
        log::warn!("could not write {}: {e}", pending.display());
    }
    let started = launch_installer(&d.path);
    // A dry run started nothing, so nothing will relaunch the app to read the marker.
    if started.is_err() || !real {
        let _ = std::fs::remove_file(&pending);
    }
    match started {
        Ok(()) => {
            log::info!("installer started ({})", d.path.display());
            Installed::Started
        }
        Err(e) => Installed::NotStarted(e),
    }
}

/// Unit tests: what the marker next to each dry-run installer said when it was "started".
#[cfg(test)]
static TEST_MARKER_AT_START: Mutex<Vec<(PathBuf, Option<String>)>> = Mutex::new(Vec::new());

/// Reads and removes the note [`install`] left in `dir`. Returns the version it names if
/// that isn't `current`: the update that was started didn't happen. While the setup still
/// runs (`setup_running`: its `SetupMutex` exists) nothing is read or removed: the update is
/// in progress, not failed, and the copy the setup relaunches checks.
fn take_unfinished_update(dir: &Path, current: &str, setup_running: bool) -> Option<String> {
    if setup_running {
        return None;
    }
    let pending = dir.join(PENDING_NAME);
    let text = std::fs::read_to_string(&pending).ok()?;
    let _ = std::fs::remove_file(&pending);
    let version = text.trim();
    let plausible = !version.is_empty()
        && version.len() <= 64
        && version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+'));
    (plausible && version != current).then(|| version.to_owned())
}

/// The banner state for an update to `version` that didn't finish; `extra` follows the text.
fn unfinished_stage(version: &str, extra: &str) -> Stage {
    failed(
        format!("The update to {version} did not finish. This is still {CURRENT_VERSION}.{extra}"),
        format!(
            "Setup wrote what happened to {}",
            download_dir().join(fmb_update::SETUP_LOG_NAME).display()
        ),
    )
}

/// Removes installers and partial downloads that earlier runs left in our download folder.
/// An installer that is still running can't be deleted (its file is in use) and stays;
/// returns how many files stayed for that reason.
fn clean_download_dir(dir: &Path) -> usize {
    let Ok(begun) = DOWNLOAD_BEGUN.lock() else {
        return 0;
    };
    if *begun {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0; // no folder: nothing was ever downloaded
    };
    let mut kept = 0;
    for e in entries.filter_map(Result::ok) {
        let path = e.path();
        let ours = path
            .extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| x.eq_ignore_ascii_case("part") || x.eq_ignore_ascii_case("exe"));
        if ours && path.is_file() {
            match std::fs::remove_file(&path) {
                Ok(()) => log::info!("removed old update file {}", path.display()),
                Err(e) => {
                    kept += 1;
                    log::info!("old update file {} kept: {e}", path.display());
                }
            }
        }
    }
    drop(begun);
    kept
}

fn failed(text: impl Into<String>, detail: impl Into<String>) -> Stage {
    Stage::Failed {
        text: text.into(),
        detail: detail.into(),
    }
}

// ---------------------------------------------------------------------- release notes

/// One block of the release notes as the dialog shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum NoteLine {
    /// A blank line between blocks.
    Gap,
    Heading(String),
    /// A list item, with the source's indent in spaces; continuation lines are joined.
    Bullet {
        indent: usize,
        text: String,
    },
    /// A horizontal rule.
    Rule,
    /// A paragraph: the source's hard-wrapped lines joined with spaces.
    Para(String),
    /// A table row's cells (the `|---|` separator row is dropped); `header` for the row
    /// above the separator.
    Row {
        cells: Vec<String>,
        header: bool,
    },
}

/// Turns the release notes' markdown into the blocks the dialog draws: headings, list items,
/// rules, paragraphs (hard-wrapped lines joined, so the dialog wraps them to its width) and
/// table rows; emphasis markers and link targets are dropped.
fn note_lines(notes: &str) -> Vec<NoteLine> {
    let mut out: Vec<NoteLine> = Vec::new();
    let mut in_table = false;
    // The previous source line ended with a markdown hard break (two spaces or `\`).
    let mut hard_break = false;
    for raw in notes.trim().lines() {
        let line = raw.trim_end();
        if line.trim().is_empty() {
            if !matches!(out.last(), None | Some(NoteLine::Gap)) {
                out.push(NoteLine::Gap);
            }
            in_table = false;
            hard_break = false;
            continue;
        }
        let broke = std::mem::replace(&mut hard_break, raw.ends_with("  ") || line.ends_with('\\'));
        let line = line.strip_suffix('\\').unwrap_or(line);
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        if is_table_separator(trimmed) {
            // The line above was the header.
            match out.last_mut() {
                Some(NoteLine::Row { header, .. }) => *header = true,
                Some(NoteLine::Para(p)) if p.contains('|') => {
                    let cells = table_cells(p);
                    *out.last_mut().expect("just matched") = NoteLine::Row {
                        cells,
                        header: true,
                    };
                }
                _ => {}
            }
            in_table = true;
            continue;
        }
        if trimmed.starts_with('|') || (in_table && trimmed.contains('|')) {
            out.push(NoteLine::Row {
                cells: table_cells(trimmed),
                header: false,
            });
            continue;
        }
        in_table = false;
        if let Some(h) = heading(trimmed) {
            out.push(NoteLine::Heading(inline(h)));
        } else if let Some(item) = bullet(trimmed) {
            out.push(NoteLine::Bullet {
                indent,
                text: inline(item),
            });
        } else if trimmed.len() >= 3 && trimmed.chars().all(|c| matches!(c, '-' | '*' | '_' | ' '))
        {
            out.push(NoteLine::Rule);
        } else {
            let text = inline(trimmed);
            let numbered = numbered_item(trimmed);
            match out.last_mut() {
                // A wrapped line continues the paragraph or the list item above it.
                Some(NoteLine::Para(p) | NoteLine::Bullet { text: p, .. })
                    if !broke && !numbered =>
                {
                    p.push(' ');
                    p.push_str(&text);
                }
                _ => out.push(NoteLine::Para(text)),
            }
        }
    }
    while matches!(out.last(), Some(NoteLine::Gap)) {
        out.pop();
    }
    out
}

/// `|---|:---:|`, `--- | ---`: the line under a table's header.
fn is_table_separator(line: &str) -> bool {
    line.contains('|')
        && line.contains("---")
        && line
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

/// The cells of a table row, without the outer pipes; `\|` stays a pipe inside a cell.
fn table_cells(line: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut chars = line.trim().chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cell.push('|');
                chars.next();
            }
            '|' => cells.push(std::mem::take(&mut cell)),
            c => cell.push(c),
        }
    }
    cells.push(cell);
    let line = line.trim();
    if line.starts_with('|') {
        cells.remove(0);
    }
    if line.ends_with('|') && !line.ends_with("\\|") {
        cells.pop();
    }
    cells.iter().map(|c| inline(c.trim())).collect()
}

fn bullet(line: &str) -> Option<&str> {
    line.strip_prefix("- ")
        .or_else(|| line.strip_prefix("* "))
        .or_else(|| line.strip_prefix("+ "))
}

/// `1. text` / `2) text`: a numbered item starts a new line.
fn numbered_item(line: &str) -> bool {
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    digits > 0 && line[digits..].starts_with(['.', ')']) && line[digits + 1..].starts_with(' ')
}

/// Plain-text rendering of the release notes (see [`note_lines`]).
fn notes_ui(ui: &mut egui::Ui, notes: &str) {
    let lines = note_lines(notes);
    if lines.is_empty() {
        ui.label(RichText::new("This release has no notes.").color(theme::c().muted));
        return;
    }
    for line in lines {
        match line {
            NoteLine::Gap => ui.add_space(6.0),
            NoteLine::Heading(h) => {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(h)
                        .strong()
                        .size(theme::BODY + 1.5)
                        .color(theme::c().text_bright),
                );
            }
            NoteLine::Bullet { indent, text } => {
                ui.horizontal_top(|ui| {
                    ui.add_space(indent as f32 * 7.0 + 4.0);
                    ui.label(RichText::new("•").color(theme::c().accent));
                    ui.add(egui::Label::new(text).wrap());
                });
            }
            NoteLine::Rule => {
                ui.separator();
            }
            NoteLine::Para(p) => {
                ui.add(egui::Label::new(p).wrap());
            }
            NoteLine::Row { cells, header } => {
                let text = cells.join("   ·   ");
                let t = if header {
                    RichText::new(text).strong().color(theme::c().text_bright)
                } else {
                    RichText::new(text)
                };
                ui.horizontal_top(|ui| {
                    ui.add_space(4.0);
                    ui.add(egui::Label::new(t).wrap());
                });
            }
        }
    }
}

fn heading(line: &str) -> Option<&str> {
    let rest = line.trim_start_matches('#');
    (rest.len() < line.len() && line.len() - rest.len() <= 6 && rest.starts_with(' '))
        .then(|| rest.trim())
}

/// `**bold**`, `` `code` `` and `[text](url)` become plain text.
fn inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let link = after.find("](").and_then(|close| {
            let target = &after[close + 2..];
            target.find(')').map(|end| (close, close + 2 + end + 1))
        });
        match link {
            Some((close, consumed)) => {
                out.push_str(&rest[..open]);
                out.push_str(&after[..close]);
                rest = &after[consumed..];
            }
            None => {
                out.push_str(&rest[..=open]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    let out = out.replace("**", "").replace("__", "").replace('`', "");
    // A single `*` is emphasis unless it stands alone between spaces ("2 * 3").
    let chars: Vec<char> = out.chars().collect();
    chars
        .iter()
        .enumerate()
        .filter(|&(i, &c)| {
            let spaced = |j: Option<usize>| {
                j.and_then(|j| chars.get(j))
                    .is_none_or(|c| c.is_whitespace())
            };
            c != '*' || (spaced(i.checked_sub(1)) && spaced(Some(i + 1)))
        })
        .map(|(_, c)| *c)
        .collect()
}

/// The error as a sentence for the UI ("could not ..." -> "Could not ....").
fn sentence(e: &UpdateError) -> String {
    let s = e.to_string();
    let mut c = s.chars();
    let mut out = match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect::<String>(),
        None => return String::new(),
    };
    if !out.ends_with(['.', '!', '?']) {
        out.push('.');
    }
    out
}

/// What "Check now" says when the check failed.
fn friendly(e: &UpdateError) -> String {
    match e {
        UpdateError::Network(_) => "Couldn't reach GitHub. Check your internet connection.".into(),
        _ => sentence(e),
    }
}

/// Starts the downloaded installer as a silent in-place update. In the self-test this only
/// logs what it would start (and checks the file is there): tests never run an installer.
fn launch_installer(path: &Path) -> Result<(), String> {
    if platform::dry(
        "launch installer",
        &(path, fmb_update::silent_update_args(path)),
    ) {
        #[cfg(test)]
        if let Ok(mut seen) = TEST_MARKER_AT_START.lock() {
            let marker = std::fs::read_to_string(path.with_file_name(PENDING_NAME)).ok();
            seen.push((path.to_owned(), marker));
        }
        return match std::fs::metadata(path) {
            Ok(m) if m.is_file() => {
                log::info!("dry run: the installer has {} bytes", m.len());
                Ok(())
            }
            _ => Err(format!("{} does not exist", path.display())),
        };
    }
    fmb_update::launch_installer(path, true).map_err(|e| sentence(&e))
}

/// Whether `fmb.exe` renders right now (it holds the CLI render marker), looked up at most
/// every [`CLI_PROBE_TTL`].
fn cli_render_probe() -> impl Fn() -> bool {
    let cache = std::cell::Cell::new(None::<(Instant, bool)>);
    move || {
        if let Some((at, v)) = cache.get()
            && at.elapsed() < CLI_PROBE_TTL
        {
            return v;
        }
        let v = fmb_core::named_mutex_exists(&cli_mutex_name());
        cache.set(Some((Instant::now(), v)));
        v
    }
}

/// The CLI render marker's name; the self-test uses a name of its own, so a real `fmb.exe`
/// rendering on the same PC doesn't change what the test sees.
fn cli_mutex_name() -> String {
    #[cfg(feature = "selftest")]
    if TEST_SERVER.get().is_some() {
        return test_cli_mutex_name();
    }
    fmb_core::CLI_RENDER_MUTEX_NAME.to_owned()
}

/// The fake GitHub a self-test can point the checker at (`127.0.0.1:port`, installed copy or
/// not): set by the `update` script's `FMB_UPDATE_TEST` (see `selftest::fake_github`).
#[cfg(feature = "selftest")]
static TEST_SERVER: std::sync::OnceLock<(u16, bool)> = std::sync::OnceLock::new();

/// Self-test: how long the install thread waits before it verifies (to screenshot that step).
#[cfg(feature = "selftest")]
static TEST_VERIFY_PAUSE_MS: AtomicU64 = AtomicU64::new(0);

/// Self-test: talk to the fake GitHub on `127.0.0.1:port` instead of GitHub, and behave like
/// an installed copy (`installed`) or a portable one. Call before [`Updates::new`].
#[cfg(feature = "selftest")]
pub fn use_test_server(port: u16, installed: bool) {
    let _ = TEST_SERVER.set((port, installed));
}

/// Self-test: the CLI render marker name this process watches (see [`cli_mutex_name`]).
#[cfg(feature = "selftest")]
pub fn test_cli_mutex_name() -> String {
    format!(
        "{}-selftest-{}",
        fmb_core::CLI_RENDER_MUTEX_NAME,
        std::process::id()
    )
}

/// Self-test: pause the install thread for `ms` before it verifies the installer.
#[cfg(feature = "selftest")]
pub fn set_test_verify_pause(ms: u64) {
    TEST_VERIFY_PAUSE_MS.store(ms, Ordering::Relaxed);
}

fn installed_build() -> bool {
    #[cfg(feature = "selftest")]
    if let Some((_, installed)) = TEST_SERVER.get() {
        return *installed;
    }
    fmb_update::is_installed_build()
}

fn updater() -> Option<Updater> {
    #[cfg(feature = "selftest")]
    if let Some((port, _)) = TEST_SERVER.get() {
        return Some(Updater::loopback_for_tests(*port, "/api"));
    }
    if platform::is_dry_run() {
        // The self-test never asks the real GitHub (rate limits, and no network in tests).
        log::info!("self-test: the update check against GitHub is skipped");
        return None;
    }
    // Unit tests never reach the network.
    #[cfg(test)]
    let real = None;
    #[cfg(not(test))]
    let real = Some(Updater::github());
    real
}

fn download_dir() -> PathBuf {
    #[cfg(feature = "selftest")]
    if TEST_SERVER.get().is_some()
        && let Some(dir) = fmb_core::config_path().parent()
    {
        return dir.join("update-download");
    }
    fmb_update::default_download_dir()
}

/// What the self-test reads and does.
#[cfg(feature = "selftest")]
impl Updates {
    pub fn checking(&self) -> bool {
        self.check.is_some()
    }

    pub fn stage_name(&self) -> &'static str {
        match self.stage {
            Stage::Offer => "offer",
            Stage::Downloading(_) => "downloading",
            Stage::Ready(_) => "ready",
            Stage::Installing(_) => "installing",
            Stage::Failed { .. } => "failed",
        }
    }

    /// The downloaded installer, while one is ready.
    pub fn ready_file(&self) -> Option<PathBuf> {
        match &self.stage {
            Stage::Ready(d) => Some(d.path.clone()),
            _ => None,
        }
    }

    /// Runs the check the app does every hour (honours "Skip this version" and a closed
    /// banner, silent errors).
    pub fn test_hourly_check(&mut self) {
        self.start_check(Origin::Hourly);
    }

    /// `update.banner` (text or null when hidden), `update.note`, `update.stage`,
    /// `update.after_run`, `update.notes_open`, `update.checking`, `update.installed_build`,
    /// `update.busy` (`idle`, `app` or `cli`).
    pub fn test_value(&self, key: &str, app_busy: bool) -> serde_json::Value {
        use serde_json::Value;
        let busy = self.busy(app_busy);
        match key {
            "update.banner" => self
                .banner_text(busy)
                .map_or(Value::Null, |(t, _, _)| Value::String(t)),
            "update.note" => match &self.note {
                None => Value::Null,
                Some(Note::UpToDate) => format!("You're up to date ({CURRENT_VERSION})").into(),
                Some(Note::Available(v)) => format!("Update available: {v}").into(),
                Some(Note::Failed { text, .. }) => text.clone().into(),
            },
            "update.stage" => self.stage_name().into(),
            "update.after_run" => self.after_run.into(),
            "update.notes_open" => self.notes_open.into(),
            "update.checking" => self.checking().into(),
            "update.installed_build" => self.installed_build.into(),
            "update.busy" => match busy {
                Busy::Idle => "idle",
                Busy::App => "app",
                Busy::Cli => "cli",
            }
            .into(),
            _ => Value::Null,
        }
    }
}

#[cfg(test)]
mod tests;
