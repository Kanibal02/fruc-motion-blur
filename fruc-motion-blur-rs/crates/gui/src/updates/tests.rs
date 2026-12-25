use super::*;
use std::cell::Cell;
use std::rc::Rc;

const HOUR: u64 = CHECK_INTERVAL_SECS;
/// 2026-12-13 12:00 UTC, an arbitrary "now".
const T0: u64 = 1_796_990_400;

/// A clock the test moves by hand: wall (Unix) and monotonic seconds separately, so a test
/// can make the wall clock jump while real time goes on, or the other way round.
#[derive(Clone)]
struct TestClock {
    unix: Rc<Cell<u64>>,
    mono: Rc<Cell<u64>>,
}

impl TestClock {
    fn new() -> Self {
        Self {
            unix: Rc::new(Cell::new(T0)),
            mono: Rc::new(Cell::new(1_000)),
        }
    }
    /// Real time passes: both clocks move.
    fn pass(&self, secs: u64) {
        self.unix.set(self.unix.get() + secs);
        self.mono.set(self.mono.get() + secs);
    }
}

impl Clock for TestClock {
    fn unix_secs(&self) -> u64 {
        self.unix.get()
    }
    fn mono_secs(&self) -> u64 {
        self.mono.get()
    }
}

struct Rig {
    u: Updates,
    clock: TestClock,
    cli: Rc<Cell<bool>>,
    /// What the install thread's last, uncached look for a command-line render sees.
    cli_now: Arc<AtomicBool>,
    ui: UiState,
}

impl Rig {
    /// Automatic checks on, last check `ago` seconds before T0 (`None`: never).
    fn new(ago: Option<u64>) -> Self {
        let clock = TestClock::new();
        let cli = Rc::new(Cell::new(false));
        let c = cli.clone();
        let mut u = Updates::bare(
            &egui::Context::default(),
            Box::new(clock.clone()),
            Box::new(move || c.get()),
        );
        u.installed_build = true;
        let cli_now = Arc::new(AtomicBool::new(false));
        let n = cli_now.clone();
        u.cli_probe_now = Arc::new(move || n.load(Ordering::Relaxed));
        let mut ui = UiState::default();
        let mut prefs = ui.update_prefs();
        prefs.check_on_startup = true;
        prefs.last_check = ago.map_or(0, |a| T0 - a);
        ui.set_update_prefs(&prefs);
        Self {
            u,
            clock,
            cli,
            cli_now,
            ui,
        }
    }

    fn checks(&self) -> usize {
        self.u.test_checks.len()
    }

    /// Answers the running check and lets the app pick it up.
    fn answer(&mut self, result: Result<UpdateStatus, UpdateError>) {
        let tx = self
            .u
            .test_checks
            .last()
            .expect("a check was started")
            .clone();
        tx.send(result).expect("the check is waiting");
        self.u.poll(&mut self.ui, false);
        assert!(self.u.check.is_none(), "the check was picked up");
    }

    fn up_to_date(&mut self) {
        let latest = Version::parse(CURRENT_VERSION).unwrap();
        self.answer(Ok(UpdateStatus::UpToDate { latest }));
    }

    fn last_check(&self) -> u64 {
        self.ui.update_prefs().last_check
    }

    fn banner(&self) -> Option<String> {
        self.u.banner_text(self.u.busy(false)).map(|(t, _, _)| t)
    }
}

fn release(version: &str) -> ReleaseInfo {
    ReleaseInfo {
        version: Version::parse(version).unwrap(),
        tag: format!("v{version}"),
        name: format!("FRUC Motion Blur v{version}"),
        notes: String::new(),
        html_url: String::new(),
        published_at: None,
        installer: None,
    }
}

fn release_with_installer(version: &str, sha256: Option<&str>) -> ReleaseInfo {
    let mut r = release(version);
    r.installer = Some(InstallerAsset {
        name: format!("FRUC-Motion-Blur-Setup-{version}.exe"),
        download_url: format!("https://github.com/x/y/releases/download/v{version}/a.exe"),
        size: 10,
        sha256: sha256.map(str::to_owned),
    });
    r
}

/// An installer start in progress, fed by `rx`.
fn installing_stage(rx: Receiver<Installed>, phase: u8) -> Stage {
    Stage::Installing(Installing {
        phase: Arc::new(AtomicU8::new(phase)),
        rx,
        file: Downloaded {
            path: PathBuf::from("setup.exe"),
            size: 10,
            sha256: "a".repeat(64),
        },
        started: false,
    })
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fmb-update-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp folder");
    dir
}

// ---------------------------------------------------------------------- hourly checks

#[test]
fn the_automatic_check_waits_an_hour_by_either_clock() {
    // (enabled, last_check, now, monotonic seconds since the last check) -> wait
    assert_eq!(auto_check_wait(false, 0, T0, 0), None, "switched off");
    assert_eq!(auto_check_wait(true, 0, T0, 0), Some(0), "never checked");
    assert_eq!(auto_check_wait(true, T0, T0, 0), Some(HOUR), "just checked");
    assert_eq!(auto_check_wait(true, T0 - 600, T0, 600), Some(HOUR - 600));
    assert_eq!(
        auto_check_wait(true, T0 - HOUR, T0, HOUR),
        Some(0),
        "an hour"
    );
    // The app was started 20 minutes after the last check: the wall clock decides.
    assert_eq!(auto_check_wait(true, T0 - 1200, T0, 0), Some(HOUR - 1200));
    // The PC slept a day; the monotonic clock may not have counted it.
    assert_eq!(auto_check_wait(true, T0 - 24 * HOUR, T0, 60), Some(0));
    // The wall clock was set back half an hour: the monotonic hour decides.
    assert_eq!(auto_check_wait(true, T0 + 1800, T0, 600), Some(HOUR - 600));
    assert_eq!(auto_check_wait(true, T0 + 1800, T0, HOUR), Some(0));
}

#[test]
fn at_launch_a_check_runs_only_when_an_hour_has_passed() {
    let mut r = Rig::new(Some(30 * 60));
    r.u.startup(&r.ui);
    assert_eq!(r.checks(), 0, "30 minutes ago: not due");
    // Woken when it is due (capped), not polled.
    assert_eq!(r.u.tick(&r.ui), Some(WAKE_CAP));
    r.clock.pass(29 * 60);
    assert_eq!(r.u.tick(&r.ui), Some(Duration::from_secs(60)));
    assert_eq!(r.checks(), 0);
    r.clock.pass(60);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1, "due an hour after the last check");

    let mut r = Rig::new(Some(HOUR + 5));
    r.u.startup(&r.ui);
    assert_eq!(r.checks(), 1, "an hour ago: due");
    assert_eq!(r.u.check.as_ref().map(|c| c.origin), Some(Origin::Startup));
    // No second check on top of the running one.
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);

    let mut r = Rig::new(None);
    r.u.startup(&r.ui);
    assert_eq!(r.checks(), 1, "never checked");

    // A last check in the future (the clock was set back since) counts as due at launch.
    let mut r = Rig::new(None);
    let mut prefs = r.ui.update_prefs();
    prefs.last_check = T0 + 3 * HOUR;
    r.ui.set_update_prefs(&prefs);
    r.u.startup(&r.ui);
    assert_eq!(r.checks(), 1);

    // Switched off: no check at launch, none later, no wake-ups.
    let mut r = Rig::new(Some(5 * HOUR));
    let mut prefs = r.ui.update_prefs();
    prefs.check_on_startup = false;
    r.ui.set_update_prefs(&prefs);
    r.u.startup(&r.ui);
    assert_eq!(r.u.tick(&r.ui), None);
    r.clock.pass(10 * HOUR);
    assert_eq!(r.u.tick(&r.ui), None);
    assert_eq!(r.checks(), 0);
}

#[test]
fn an_unfinished_update_forces_the_launch_check_even_when_switched_off() {
    let mut r = Rig::new(Some(60));
    let mut prefs = r.ui.update_prefs();
    prefs.check_on_startup = false;
    r.ui.set_update_prefs(&prefs);
    r.u.unfinished = Some("9.0.0".into());
    r.u.startup(&r.ui);
    assert_eq!(r.checks(), 1);
}

#[test]
fn while_open_it_checks_every_hour_and_never_more_often() {
    let mut r = Rig::new(Some(HOUR));
    r.u.startup(&r.ui);
    let mut times = Vec::new();
    // Ten hours in one-minute frames; every check answers after 20 s.
    for _ in 0..(10 * 60) {
        r.u.tick(&r.ui);
        if r.u.check.is_some() {
            times.push(r.clock.unix_secs());
            r.clock.pass(20);
            r.up_to_date();
            r.clock.pass(40);
        } else {
            r.clock.pass(60);
        }
    }
    assert_eq!(r.checks(), 10, "one at launch, then one an hour: {times:?}");
    for w in times.windows(2) {
        assert!(
            w[1] - w[0] >= HOUR,
            "two checks less than an hour apart: {w:?}"
        );
    }
    // Each finished check is stored (settings.json is saved on the request).
    assert!(r.last_check() > T0 + 9 * HOUR);
    assert!(r.u.take_requests().contains(&Request::SavePrefs));
}

#[test]
fn failed_and_manual_checks_restart_the_hour_and_automatic_ones_stay_silent() {
    let mut r = Rig::new(Some(HOUR));
    r.u.startup(&r.ui);
    let offline = UpdateError::Network(Box::new(std::io::Error::other("offline")));
    r.answer(Err(offline));
    assert!(
        r.u.note.is_none(),
        "an automatic check says nothing when it fails"
    );
    assert_eq!(r.banner(), None);
    assert_eq!(
        r.last_check(),
        T0,
        "a failed check counts: no retry every frame"
    );
    r.clock.pass(HOUR - 1);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);
    r.clock.pass(1);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 2);
    let e = UpdateError::RateLimited {
        reset_at_unix: None,
    };
    r.answer(Err(e));
    assert!(r.u.note.is_none());
    // "Check now" half an hour later moves the next automatic check to an hour after it.
    r.clock.pass(HOUR / 2);
    r.u.start_check(Origin::Manual);
    r.up_to_date();
    r.clock.pass(HOUR - 1);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 3, "the manual one only");
    r.clock.pass(1);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 4);
}

#[test]
fn checks_do_not_stack_after_the_pc_slept_for_a_day() {
    let mut r = Rig::new(Some(HOUR));
    r.u.startup(&r.ui);
    r.up_to_date();
    // A day asleep: the wall clock jumps, the monotonic one (maybe) not.
    r.clock.unix.set(r.clock.unix.get() + 24 * HOUR);
    for _ in 0..50 {
        r.u.tick(&r.ui);
    }
    assert_eq!(r.checks(), 2, "one check after waking, not 24");
    r.up_to_date();
    for _ in 0..50 {
        r.u.tick(&r.ui);
    }
    assert_eq!(r.checks(), 2);
    assert_eq!(
        r.u.tick(&r.ui),
        Some(WAKE_CAP),
        "the next one is an hour away"
    );
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 3);
}

#[test]
fn a_clock_set_back_does_not_cause_extra_checks() {
    let mut r = Rig::new(Some(HOUR));
    r.u.startup(&r.ui);
    r.up_to_date();
    let checked = r.last_check();
    // Ten minutes later the clock is set back two hours.
    r.clock.pass(600);
    r.clock.unix.set(checked - 2 * HOUR);
    for _ in 0..20 {
        r.u.tick(&r.ui);
        r.clock.pass(60);
    }
    assert_eq!(r.checks(), 1, "no check at once, and none every frame");
    // An hour of real time after the last check, the next one runs.
    r.clock.pass(HOUR - 600 - 20 * 60);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 2);
    r.up_to_date();
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 2);
}

#[test]
fn no_automatic_check_while_the_update_flow_is_busy() {
    let mut r = Rig::new(Some(2 * HOUR));
    // A manual check runs.
    r.u.start_check(Origin::Manual);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);
    assert_eq!(r.u.check.as_ref().map(|c| c.origin), Some(Origin::Manual));
    r.up_to_date();
    r.clock.pass(2 * HOUR);
    // "Install now?" is being asked.
    r.u.asking = true;
    assert_eq!(r.u.tick(&r.ui), None);
    assert_eq!(r.checks(), 1);
    r.u.asking = false;
    // An install is promised for the end of a render.
    r.u.after_run = true;
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);
    r.u.after_run = false;
    // A download runs.
    let (_tx, rx) = mpsc::channel();
    r.u.stage = Stage::Downloading(Download {
        asset: release_with_installer("9.0.0", Some(&"a".repeat(64)))
            .installer
            .unwrap(),
        done: Arc::default(),
        total: Arc::default(),
        cancel: Arc::default(),
        rx,
        thread: None,
    });
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);
    // The installer is being started.
    let (_tx, rx) = mpsc::channel();
    r.u.stage = installing_stage(rx, PHASE_VERIFYING);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);
    assert!(r.u.installing());
    // Idle again: it runs.
    r.u.stage = Stage::Offer;
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 2);
    assert_eq!(r.u.check.as_ref().map(|c| c.origin), Some(Origin::Hourly));
}

#[test]
fn hourly_checks_respect_skip_and_a_closed_banner() {
    let mut r = Rig::new(Some(HOUR));
    r.u.startup(&r.ui);
    r.answer(Ok(UpdateStatus::Available(release("9.1.0"))));
    assert_eq!(
        r.banner(),
        Some(format!(
            "FRUC Motion Blur 9.1.0 is available (you have {CURRENT_VERSION})"
        ))
    );
    // Closed: the hourly check finding the same version leaves it closed.
    r.u.close_banner();
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    r.answer(Ok(UpdateStatus::Available(release("9.1.0"))));
    assert_eq!(r.banner(), None);
    assert_eq!(
        r.u.take_requests()
            .iter()
            .filter(|q| **q == Request::SavePrefs)
            .count(),
        2
    );
    // A newer version opens it again.
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    r.answer(Ok(UpdateStatus::Available(release("9.2.0"))));
    assert!(r.banner().is_some());
    // "Check now" shows a closed version again.
    r.u.close_banner();
    r.u.start_check(Origin::Manual);
    r.answer(Ok(UpdateStatus::Available(release("9.2.0"))));
    assert!(r.banner().is_some());
    // Skipped: no banner from the hourly check, but from "Check now".
    let mut prefs = r.ui.update_prefs();
    prefs.skipped_version = "V9.3.0".into();
    r.ui.set_update_prefs(&prefs);
    r.u.close_banner();
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    r.answer(Ok(UpdateStatus::Available(release("9.3.0"))));
    assert_eq!(r.banner(), None);
    r.u.start_check(Origin::Manual);
    r.answer(Ok(UpdateStatus::Available(release("9.3.0"))));
    assert!(r.banner().is_some());
}

#[test]
fn a_check_finding_another_version_withdraws_the_promise_to_install() {
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    r.u.stage = Stage::Ready(Downloaded {
        path: PathBuf::from("x.exe"),
        size: 10,
        sha256: "a".repeat(64),
    });
    r.u.after_run = true;
    // fmb.exe renders, so the promise waits.
    r.cli.set(true);
    r.u.start_check(Origin::Manual);
    // The same version keeps the download and the promise.
    r.answer(Ok(UpdateStatus::Available(release_with_installer(
        "9.0.0",
        Some(&"a".repeat(64)),
    ))));
    assert!(r.u.after_run);
    assert!(matches!(r.u.stage, Stage::Ready(_)));
    // Another version: back to the offer, and nothing is installed without asking.
    r.u.start_check(Origin::Manual);
    r.answer(Ok(UpdateStatus::Available(release_with_installer(
        "9.1.0",
        Some(&"b".repeat(64)),
    ))));
    assert!(!r.u.after_run);
    assert!(matches!(r.u.stage, Stage::Offer));
    r.u.poll(&mut r.ui, false);
    assert!(!r.u.take_requests().contains(&Request::Install));
}

// ---------------------------------------------------------------------- renders

#[test]
fn a_render_in_the_command_line_tool_holds_the_install_back() {
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    r.u.banner_open = true;
    assert_eq!(r.u.busy(false), Busy::Idle);
    assert_eq!(r.u.busy(true), Busy::App);
    r.cli.set(true);
    assert_eq!(r.u.busy(false), Busy::Cli);
    assert_eq!(
        r.u.busy(true),
        Busy::App,
        "the app's own render is named first"
    );

    // "Update now" while fmb.exe renders: asked about afterwards, nothing downloaded.
    r.u.update_now(r.u.busy(false));
    assert_eq!(r.u.take_requests(), [Request::ConfirmAfterRun]);
    assert!(r.u.auto_check_blocked(), "no automatic check while asking");
    r.u.after_run_declined();
    assert!(!r.u.auto_check_blocked());

    // Downloaded while it renders, with the promise: waits, and says why.
    r.u.after_run = true;
    let asset = r.u.release.as_ref().unwrap().installer.clone().unwrap();
    r.u.downloaded(PathBuf::from("setup.exe"), &asset, false);
    assert!(
        r.u.take_requests().is_empty(),
        "no install while fmb.exe renders"
    );
    assert_eq!(
        r.banner(),
        Some(
            "FRUC Motion Blur 9.0.0 will be installed when the render in the command-line tool \
             finishes"
                .into()
        )
    );
    let detail = r.u.banner_text(Busy::Cli).unwrap().2;
    assert!(detail.contains("A render is running in the command-line tool"));
    for _ in 0..5 {
        r.u.poll(&mut r.ui, false);
    }
    assert!(r.u.take_requests().is_empty());
    // The app's own render: the usual text.
    assert_eq!(
        r.u.banner_text(Busy::App).unwrap().0,
        "FRUC Motion Blur 9.0.0 will be installed when rendering finishes"
    );
    // A render in the app ends while fmb.exe still renders: still waiting.
    r.u.poll(&mut r.ui, true);
    r.u.poll(&mut r.ui, false);
    assert!(r.u.take_requests().is_empty());
    // fmb.exe finished: installed as promised, without asking again.
    r.cli.set(false);
    r.u.poll(&mut r.ui, false);
    assert_eq!(r.u.take_requests(), [Request::Install]);
    assert!(!r.u.after_run);
}

#[test]
fn every_way_to_install_waits_for_a_render() {
    for busy in [Busy::App, Busy::Cli] {
        let mut r = Rig::new(Some(HOUR));
        r.cli.set(busy == Busy::Cli);
        let app = busy == Busy::App;
        r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
        // 1. "Update now" / "Try again".
        r.u.update_now(r.u.busy(app));
        assert_eq!(r.u.take_requests(), [Request::ConfirmAfterRun], "{busy:?}");
        r.u.after_run_declined();
        // 2. A finished download without a promise asks "Install now?" ...
        let asset = r.u.release.as_ref().unwrap().installer.clone().unwrap();
        r.u.downloaded(PathBuf::from("setup.exe"), &asset, app);
        assert!(matches!(
            r.u.take_requests().as_slice(),
            [Request::ConfirmInstall { .. }]
        ));
        // ... and the yes becomes an install request, which the app answers with what
        // keeps it back right now (guard 3): a render that started while the question was
        // open asks about afterwards instead of installing.
        r.u.install_confirmed();
        assert_eq!(r.u.take_requests(), [Request::Install]);
        r.u.install_now(r.u.busy(app));
        assert_eq!(r.u.take_requests(), [Request::ConfirmAfterRun], "{busy:?}");
        assert!(!r.u.installing(), "{busy:?}");
        assert!(matches!(r.u.stage, Stage::Ready(_)));
        r.u.after_run_declined();
        // A promise never installs while busy.
        r.u.after_run = true;
        r.u.poll(&mut r.ui, app);
        assert!(r.u.take_requests().is_empty(), "{busy:?}");
    }
}

// ---------------------------------------------------------------------- trust

#[test]
fn without_a_published_digest_only_the_release_page_is_offered() {
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", None));
    assert!(!r.u.can_update_in_app());
    assert!(r.u.download_reason().contains("SHA-256"));
    r.u.start_download();
    assert!(matches!(r.u.stage, Stage::Offer), "nothing is downloaded");
    // A digest makes the in-app update possible.
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    assert!(r.u.can_update_in_app());
    // Not an installed copy, or no installer: the release page, with the reason.
    r.u.installed_build = false;
    assert!(!r.u.can_update_in_app());
    assert!(r.u.download_reason().contains("wasn't installed"));
    r.u.installed_build = true;
    r.u.release = Some(release("9.0.0"));
    assert!(r.u.download_reason().contains("no installer"));
}

/// Waits for the install thread and returns what `poll` asked for.
fn finish_install(r: &mut Rig) -> Vec<Request> {
    for _ in 0..500 {
        r.u.poll(&mut r.ui, false);
        let q = r.u.take_requests();
        if !q.is_empty() || !matches!(r.u.stage, Stage::Installing(_)) {
            return q;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("the install thread did not finish");
}

#[test]
fn the_installer_is_verified_again_right_before_it_starts() {
    // The installer start is a dry run: it only logs and checks the file exists.
    platform::set_dry_run(true);
    let dir = temp_dir("install");
    let path = dir.join("FRUC-Motion-Blur-Setup-9.0.0.exe");
    let data = b"not really an installer, only test bytes".repeat(1000);
    let sum = fmb_update::sha256_of(&data);
    let ready = |r: &mut Rig| {
        std::fs::write(&path, &data).unwrap();
        r.u.release = Some(release_with_installer("9.0.0", Some(&sum)));
        r.u.stage = Stage::Ready(Downloaded {
            path: path.clone(),
            size: data.len() as u64,
            sha256: sum.clone(),
        });
    };

    // Unchanged: checked, started, and the app is asked to quit.
    let mut r = Rig::new(Some(HOUR));
    ready(&mut r);
    r.u.begin_install();
    assert!(r.u.installing());
    let text = r.banner().unwrap();
    assert!(
        text.starts_with("Checking the downloaded installer")
            || text.starts_with("Starting the installer"),
        "{text}"
    );
    assert_eq!(finish_install(&mut r), [Request::Quit]);
    assert!(path.exists(), "the started installer stays");
    // The marker named the version when setup was started, and a dry run removes it again
    // (nothing will relaunch the app to read it).
    let seen = TEST_MARKER_AT_START.lock().unwrap().clone();
    assert!(
        seen.contains(&(path.clone(), Some("9.0.0".into()))),
        "marker written before the start: {seen:?}"
    );
    assert!(!dir.join(PENDING_NAME).exists());
    // The app is closing: later frames (one always follows the close) must not report the
    // finished thread as a failed start, nor open the render guard again.
    for _ in 0..3 {
        r.u.poll(&mut r.ui, false);
        assert!(r.u.take_requests().is_empty());
        assert!(
            r.u.installing(),
            "still installing until the app has closed"
        );
    }

    // Changed on disk since the download (same size): deleted, the damaged message, and
    // the app stays open.
    let mut r = Rig::new(Some(HOUR));
    ready(&mut r);
    let mut bad = data.clone();
    bad[17] ^= 0x20;
    std::fs::write(&path, &bad).unwrap();
    r.u.after_run = true;
    r.u.begin_install();
    assert!(finish_install(&mut r).is_empty());
    assert!(!path.exists(), "a damaged installer is deleted");
    assert_eq!(r.banner().as_deref(), Some(DAMAGED));
    assert!(!r.u.after_run);
    assert!(r.u.can_update_in_app(), "\"Try again\" downloads it again");

    // Gone (the temp folder was cleaned): the same, never a start.
    let mut r = Rig::new(Some(HOUR));
    ready(&mut r);
    std::fs::remove_file(&path).unwrap();
    r.u.begin_install();
    assert!(finish_install(&mut r).is_empty());
    assert_eq!(r.banner().as_deref(), Some(DAMAGED));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failed_installer_start_keeps_the_app_open_and_says_so() {
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    r.u.after_run = true;
    r.u.banner_open = true;
    let (tx, rx) = mpsc::channel();
    r.u.stage = installing_stage(rx, PHASE_STARTING);
    assert_eq!(
        r.banner().as_deref(),
        Some("Starting the installer of FRUC Motion Blur 9.0.0...")
    );
    tx.send(Installed::NotStarted("Access is denied.".into()))
        .unwrap();
    r.u.poll(&mut r.ui, false);
    assert!(r.u.take_requests().is_empty(), "no quit");
    assert_eq!(
        r.banner().as_deref(),
        Some("Couldn't start the installer: Access is denied.")
    );
    assert!(!r.u.after_run);
}

// ---------------------------------------------------------------------- unfinished update

#[test]
fn old_installers_and_partial_downloads_are_removed_and_nothing_else() {
    let dir = temp_dir("clean");
    std::fs::create_dir_all(dir.join("sub.exe")).expect("temp folder");
    for f in [
        "FRUC-Motion-Blur-Setup-1.0.0.exe",
        "a.exe.part",
        "notes.txt",
    ] {
        std::fs::write(dir.join(f), b"x").expect("temp file");
    }
    assert_eq!(clean_download_dir(&dir), 0);
    let mut left: Vec<String> = std::fs::read_dir(&dir)
        .expect("temp folder")
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(left, ["notes.txt", "sub.exe"]);
    // A folder that doesn't exist is fine.
    clean_download_dir(&dir.join("missing"));
}

#[test]
fn an_update_that_did_not_happen_is_noticed_once() {
    let dir = temp_dir("pending");
    let pending = dir.join(PENDING_NAME);
    // No note: nothing was started.
    assert_eq!(take_unfinished_update(&dir, "2.0.0", false), None);
    // The setup is still running (an old copy started by hand meanwhile): no notice, and
    // the note stays for the copy the setup relaunches.
    std::fs::write(&pending, "2.0.1\r\n").expect("temp file");
    assert_eq!(take_unfinished_update(&dir, "2.0.0", true), None);
    assert!(pending.exists(), "the note stays while the setup runs");
    // The note names another version than the one running: the update failed.
    assert_eq!(
        take_unfinished_update(&dir, "2.0.0", false),
        Some("2.0.1".into())
    );
    assert!(!pending.exists(), "the note is read once");
    assert_eq!(take_unfinished_update(&dir, "2.0.0", false), None);
    // The note names the running version: the update worked.
    std::fs::write(&pending, "2.0.1").expect("temp file");
    assert_eq!(take_unfinished_update(&dir, "2.0.1", false), None);
    assert!(!pending.exists());
    // Anything that isn't a version is ignored.
    std::fs::write(&pending, "<html>not a version</html>").expect("temp file");
    assert_eq!(take_unfinished_update(&dir, "2.0.0", false), None);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The unfinished update is reported whatever the check finds: the same release, another
/// one, none (up to date), or nothing at all (offline); and only once.
#[test]
fn an_unfinished_update_is_reported_whatever_the_check_finds() {
    let fails = format!("The update to 2.0.1 did not finish. This is still {CURRENT_VERSION}.");
    let with_pending = || {
        let mut r = Rig::new(Some(HOUR));
        r.u.unfinished = Some("2.0.1".into());
        r.u.startup(&r.ui);
        r
    };

    let mut r = with_pending();
    r.answer(Ok(UpdateStatus::Available(release("2.0.1"))));
    assert_eq!(r.banner(), Some(fails.clone()));

    let mut r = with_pending();
    r.answer(Ok(UpdateStatus::Available(release("2.0.2"))));
    assert_eq!(r.banner(), Some(format!("{fails} 2.0.2 is available.")));
    assert_eq!(r.u.version_text(), "2.0.2");

    let mut r = with_pending();
    r.up_to_date();
    assert_eq!(r.banner(), Some(fails.clone()));

    let mut r = with_pending();
    let offline = UpdateError::Network(Box::new(std::io::Error::other("offline")));
    r.answer(Err(offline));
    assert_eq!(r.banner(), Some(fails.clone()));
    assert!(r.u.unfinished.is_none(), "reported once");
    // The hourly check that follows doesn't bring it back.
    r.u.close_banner();
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    r.up_to_date();
    assert_eq!(r.banner(), None);
    // A later check that finds a release offers it as usual.
    r.u.start_check(Origin::Manual);
    r.answer(Ok(UpdateStatus::Available(release("2.0.2"))));
    assert_eq!(
        r.banner(),
        Some(format!(
            "FRUC Motion Blur 2.0.2 is available (you have {CURRENT_VERSION})"
        ))
    );

    // Without an unfinished update, an up-to-date check shows nothing.
    let mut r = Rig::new(Some(2 * HOUR));
    r.u.startup(&r.ui);
    r.up_to_date();
    assert_eq!(r.banner(), None);
}

// ---------------------------------------------------------------------- release notes

#[test]
fn release_notes_join_wrapped_lines_and_show_tables_as_rows() {
    use NoteLine::*;
    let para = |s: &str| Para(s.into());
    let row = |cells: &[&str], header: bool| Row {
        cells: cells.iter().map(|c| (*c).to_owned()).collect(),
        header,
    };
    let notes = "## What's new\n\
                 \n\
                 Flow blur is faster: the AMD and Intel\n\
                 encoders are offered when your PC\n\
                 has them.\n\
                 \n\
                 - **First** item that is\n\
                 \x20 wrapped in the source\n\
                 - Second\n\
                 \x20\x20- nested\n\
                 1. one\n\
                 2. two\n\
                 \n\
                 | File | Size |\n\
                 |---|---:|\n\
                 | `FRUC-Motion-Blur-Setup-2.0.1.exe` | 84.5 MB |\n\
                 | SHA256SUMS.txt | 1 KB |\n\
                 \n\
                 Line with a hard break  \n\
                 next line\\\n\
                 last line\n\
                 \n\
                 ---\n\
                 \n\
                 Name | Value\n\
                 --- | ---\n\
                 a \\| b | c\n\n\n";
    assert_eq!(
        note_lines(notes),
        vec![
            Heading("What's new".into()),
            Gap,
            para(
                "Flow blur is faster: the AMD and Intel encoders are offered when your PC has them."
            ),
            Gap,
            Bullet {
                indent: 0,
                text: "First item that is wrapped in the source".into()
            },
            Bullet {
                indent: 0,
                text: "Second".into()
            },
            Bullet {
                indent: 2,
                text: "nested".into()
            },
            para("1. one"),
            para("2. two"),
            Gap,
            row(&["File", "Size"], true),
            row(&["FRUC-Motion-Blur-Setup-2.0.1.exe", "84.5 MB"], false),
            row(&["SHA256SUMS.txt", "1 KB"], false),
            Gap,
            para("Line with a hard break"),
            para("next line"),
            para("last line"),
            Gap,
            Rule,
            Gap,
            row(&["Name", "Value"], true),
            row(&["a | b", "c"], false),
        ]
    );
    assert!(note_lines("  \n\n").is_empty());
    assert_eq!(note_lines("one\ntwo"), vec![para("one two")]);
    // A pipe in ordinary text is not a table.
    assert_eq!(note_lines("a | b"), vec![para("a | b")]);
}

#[test]
fn inline_markdown_becomes_plain_text() {
    assert_eq!(inline("**Faster** `turbo` mode"), "Faster turbo mode");
    assert_eq!(
        inline("New *Updates* card, 2 * 3"),
        "New Updates card, 2 * 3"
    );
    assert_eq!(
        inline("see [the docs](https://x.y/a) and [b](c)"),
        "see the docs and b"
    );
    assert_eq!(inline("a [bracket without link"), "a [bracket without link");
    assert_eq!(inline("x](y) [z]"), "x](y) [z]");
    assert_eq!(heading("## Changes"), Some("Changes"));
    assert_eq!(heading("#hashtag"), None);
    assert_eq!(heading("plain"), None);
}

#[test]
fn errors_read_as_sentences() {
    assert_eq!(
        sentence(&UpdateError::NoReleases),
        "No releases have been published yet."
    );
    let e = UpdateError::RateLimited {
        reset_at_unix: None,
    };
    assert_eq!(
        friendly(&e),
        "GitHub's update-check limit was reached; try again later."
    );
    let e = UpdateError::Network(Box::new(std::io::Error::other("dns")));
    assert!(friendly(&e).starts_with("Couldn't reach GitHub"));
}

// ---------------------------------------------------------------------- review fixes

#[test]
fn a_started_installer_is_final_even_after_its_thread_has_ended() {
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    let (tx, rx) = mpsc::channel();
    r.u.stage = installing_stage(rx, PHASE_STARTING);
    tx.send(Installed::Started).unwrap();
    drop(tx);
    r.u.poll(&mut r.ui, false);
    assert_eq!(r.u.take_requests(), [Request::Quit]);
    r.u.poll(&mut r.ui, false);
    r.u.poll(&mut r.ui, false);
    assert!(r.u.take_requests().is_empty());
    assert!(r.u.installing());
    assert!(
        matches!(r.u.stage, Stage::Installing(_)),
        "never \"failed\""
    );
    // Nothing of the update flow restarts meanwhile.
    r.clock.pass(2 * HOUR);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 0);
}

#[test]
fn a_check_finishing_during_the_installer_start_does_not_replace_it() {
    let mut r = Rig::new(Some(HOUR));
    r.u.startup(&r.ui);
    assert_eq!(r.checks(), 1);
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    let (tx, rx) = mpsc::channel();
    r.u.stage = installing_stage(rx, PHASE_VERIFYING);
    // The check that was already running finds a newer release.
    r.answer(Ok(UpdateStatus::Available(release_with_installer(
        "9.1.0",
        Some(&"b".repeat(64)),
    ))));
    let _ = r.u.take_requests(); // SavePrefs
    assert!(r.u.installing(), "the install goes on");
    assert_eq!(
        r.u.version_text(),
        "9.0.0",
        "the release being installed stays"
    );
    tx.send(Installed::Started).unwrap();
    r.u.poll(&mut r.ui, false);
    assert_eq!(
        r.u.take_requests(),
        [Request::Quit],
        "and the app still closes"
    );
}

#[test]
fn a_command_line_render_started_while_the_installer_is_checked_holds_it_back() {
    platform::set_dry_run(true);
    let dir = temp_dir("install-cli");
    let path = dir.join("FRUC-Motion-Blur-Setup-9.0.0.exe");
    let data = b"test bytes".repeat(100);
    let sum = fmb_update::sha256_of(&data);
    std::fs::write(&path, &data).unwrap();
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", Some(&sum)));
    r.u.stage = Stage::Ready(Downloaded {
        path: path.clone(),
        size: data.len() as u64,
        sha256: sum.clone(),
    });
    // The app saw nothing (its probe is cached), but fmb.exe began right after.
    r.cli_now.store(true, Ordering::Relaxed);
    r.u.install_now(r.u.busy(false));
    assert!(r.u.installing());
    assert!(finish_install(&mut r).is_empty(), "not started, no quit");
    assert!(matches!(r.u.stage, Stage::Ready(_)), "back to ready");
    assert!(r.u.after_run, "installs when the render has finished");
    assert_eq!(
        r.u.busy(false),
        Busy::Cli,
        "counted as running before the cache sees it"
    );
    assert!(
        !TEST_MARKER_AT_START
            .lock()
            .unwrap()
            .iter()
            .any(|(p, _)| p == &path),
        "setup was never started"
    );
    assert!(!dir.join(PENDING_NAME).exists());
    // The render goes on: nothing happens.
    r.cli.set(true);
    r.u.poll(&mut r.ui, false);
    assert!(r.u.take_requests().is_empty());
    // It ended: installed as promised.
    r.cli.set(false);
    r.cli_now.store(false, Ordering::Relaxed);
    std::thread::sleep(CLI_PROBE_TTL + Duration::from_millis(50));
    r.u.poll(&mut r.ui, false);
    assert_eq!(r.u.take_requests(), [Request::Install]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_check_that_cannot_start_is_tried_once_an_hour_not_every_frame() {
    let mut r = Rig::new(Some(HOUR));
    r.u.test_check_fails_to_start = true;
    for _ in 0..10 {
        r.u.tick(&r.ui);
    }
    assert_eq!(r.u.test_attempts, 1);
    r.clock.pass(HOUR - 1);
    r.u.tick(&r.ui);
    assert_eq!(r.u.test_attempts, 1);
    r.clock.pass(1);
    r.u.tick(&r.ui);
    assert_eq!(r.u.test_attempts, 2);
    // Once a check can start and finishes, the usual hour follows.
    r.u.test_check_fails_to_start = false;
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1);
    r.up_to_date();
    r.clock.pass(HOUR);
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 2);
}

#[test]
fn a_promise_to_install_is_dropped_when_the_download_cannot_start() {
    // Unit tests have no updater, so the download cannot start.
    let mut r = Rig::new(Some(HOUR));
    r.u.release = Some(release_with_installer("9.0.0", Some(&"a".repeat(64))));
    r.u.install_after_run();
    assert!(!matches!(r.u.stage, Stage::Downloading(_)));
    assert!(!r.u.after_run, "no promise without a download");
    r.u.tick(&r.ui);
    assert_eq!(r.checks(), 1, "automatic checks are not blocked");
}
