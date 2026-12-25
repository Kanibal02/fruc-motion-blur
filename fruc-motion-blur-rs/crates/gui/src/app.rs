//! App state, the top-level layout and the run flow. Everything slow (queue work, folder
//! walks, file dialogs, saving, shell calls) happens elsewhere; this thread only draws and
//! reacts. Repaints are reactive: the queue's wake-up callback, input, and the debounce
//! timers are the only reasons a frame is drawn.

use crate::backend::{self, Backend, Started, Worker};
use crate::bottom_bar::{self, BottomAction, BottomBar};
use crate::host::{self, HostFrame, Renderer, UiApp};
use crate::persist::{Saver, UiState, WindowState, keys};
use crate::platform;
use crate::queue_view::{QueueAction, QueueView};
use crate::render_log::RenderLog;
use crate::settings_view::{CommandPreview, Facts, OutputBrowse, PanelAction, SettingsView};
use crate::theme;
use crate::updates::{self, Updates};
use crate::widgets::{DialogButton, MessageDialog, message_dialog};
use egui::{Id, Key, Margin, Modifiers, ViewportCommand};
use fmb_core::{Capabilities, Config, Engine, Settings, VIDEO_EXTS};
use fmb_queue::{JobId, JobStatus, JobView, LogLine, RunSummary, StartError};
use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::task::{Context as TaskContext, Poll, Wake, Waker};
use std::time::{Duration, Instant};

pub const APP_NAME: &str = fmb_core::APP_NAME;
/// Settings reach the queue after this pause in edits.
const APPLY_DELAY: Duration = Duration::from_millis(120);
/// Saving waits for this pause in edits.
const SAVE_DELAY: Duration = Duration::from_millis(800);
const DEFAULT_SETTINGS_WIDTH: f32 = 440.0;
/// The settings panel never squeezes the queue below this (a narrow window, a wide saved
/// panel): at the minimum window size the panel is at its own minimum of 400.
const MIN_QUEUE_WIDTH: f32 = 560.0;
/// The bottom bar's height before it was first measured.
const BOTTOM_BAR_HEIGHT: f32 = 64.0;
/// A row's command preview for the Log tab: the row, the settings it was made for, and the
/// command line and filter graph (`None` when there is none to show).
type Preview = (JobId, Settings, Option<CommandPreview>);

/// What the Log tab previews for a clip, as `fmb --dry-run` prints it: Classic shows its
/// ffmpeg command and filter graph; Flow blur runs in-process, so it shows what the engine
/// reads and writes and its settings. Both add the output rate, what the engine will do to an
/// unusual input, and the real remux command (rotation, every audio track it keeps).
fn command_preview(
    path: &Path,
    intermediate: &Path,
    mp4: Option<&Path>,
    info: &fmb_core::ProbeInfo,
    s: &Settings,
) -> CommandPreview {
    let ffmpeg = fmb_core::ffmpeg_path();
    let (command, filter) = match s.engine {
        Engine::Fruc => {
            let args = fmb_core::build_render_command(path, intermediate, info, s);
            (
                fmb_core::command_text(ffmpeg, &args),
                fmb_core::filter_chain(info, s),
            )
        }
        Engine::Native => {
            let mut text = fmb_core::native_command_text(path, intermediate);
            let output = mp4.unwrap_or(intermediate);
            text.push_str(&format!("\noutput: {}", output.display()));
            (text, fmb_core::native_settings_text(s))
        }
    };
    let remux = mp4.map(|mp4| {
        let args = fmb_core::build_remux_command_for(intermediate, mp4, info, s);
        fmb_core::command_text(ffmpeg, &args)
    });
    let mut notes = vec![format!(
        "Frame rate: {}",
        fmb_core::output_rate_text(info, s)
    )];
    if let Some(e) = fmb_core::classic_support_error(info, s) {
        notes.push(format!("Cannot render with these settings: {e}"));
    }
    notes.extend(
        fmb_core::input_notices(info, s)
            .into_iter()
            .map(|n| n.strip_prefix("notice: ").map_or(n.clone(), str::to_owned)),
    );
    CommandPreview {
        command,
        filter,
        remux,
        notes,
    }
}

/// The scale for a window of `w` x `h` (at scale 1): 1 up to a bit above the size the app starts
/// with, then growing with the window, in steps. `now` keeps it from flickering between two.
fn zoom_for(w: f32, h: f32, now: f32) -> f32 {
    const STEP: f32 = 0.05;
    // (only a part of what would fit: more room for the clips, too)
    let fit = 1.0 + 0.4 * ((w / 1480.0).min(h / 870.0).clamp(1.0, 2.0) - 1.0);
    if (fit - now).abs() < 0.8 * STEP && now >= 1.0 {
        return now;
    }
    ((fit / STEP).floor() * STEP).max(1.0)
}

/// What came of files that were added; `of`: how many there were.
struct Added {
    clips: usize,
    of: Option<usize>,
}

/// How the speed of a render is shown.
const METER_KEY: &str = "render_meter";
const READY_STATUS: &str = "Add some videos to get started.";
/// Lines the Log tab keeps (the queue's own ring holds as many).
const LOG_CAP: usize = 2000;

/// What `main` hands the app.
pub struct AppInit {
    pub config: Config,
    /// Nothing was saved yet: start with Flow blur if this PC can run it.
    pub first_start: bool,
    /// Files from the command line (drag onto the exe, "Open with").
    pub files: Vec<PathBuf>,
    pub instance: Option<fmb_shell::Instance>,
}

enum Dialog {
    Message(MessageDialog),
    ConfirmQuit(MessageDialog),
    /// The update is downloaded: "Install now?".
    InstallNow(MessageDialog),
    /// "Update now" during a run: "Install when rendering has finished?".
    InstallAfterRun(MessageDialog),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickKind {
    Files,
    Folder,
    /// The output folder (Output tab).
    Output(OutputBrowse),
}

/// A native file dialog running on rfd's own thread; polled when its waker repaints us.
struct Pick {
    kind: PickKind,
    /// The chosen paths; empty when cancelled.
    future: Pin<Box<dyn Future<Output = Vec<PathBuf>>>>,
}

struct RepaintWaker(egui::Context);

impl Wake for RepaintWaker {
    fn wake(self: Arc<Self>) {
        self.0.request_repaint();
    }
}

pub struct App {
    ctx: egui::Context,
    backend: Backend,
    /// Settings changes and run starts, off the UI thread and in order.
    worker: Worker,
    rows: Vec<JobView>,
    rev: Option<u64>,
    running: bool,
    /// Stop was pressed; the status keeps saying so until the run has ended.
    stopping: bool,
    /// Render was pressed and the worker is starting the run.
    starting: bool,
    overall: f32,
    status: String,
    /// The same while clips are rendered, in parts.
    line: Option<bottom_bar::RunLine>,
    /// The status holds a message (a run summary, an error, "copied"), not the queue's state:
    /// it stays until clips are added.
    status_pinned: bool,
    settings: Settings,
    ui_state: UiState,
    capabilities: Option<Arc<Capabilities>>,
    /// The "something is missing" warning was shown (once per start).
    caps_warned: bool,
    /// The flow-blur engine: `None` when it is not in this build.
    native: Option<Result<(), String>>,
    /// First start and no setting touched yet: Flow blur is chosen, but not known to run yet.
    prefer_flow: bool,
    /// ffmpeg and ffprobe were found; `None` while the check runs.
    ffmpeg_found: Option<bool>,
    /// The queue's log for the Log tab, and the last sequence number read.
    log: VecDeque<LogLine>,
    log_seq: u64,
    render_log: RenderLog,
    /// The command a probed, not yet started row would run, for the Log tab: computed once
    /// per row and settings (it looks at the disk for free output names).
    preview: Option<Preview>,
    /// A preview being worked out off the UI thread (it looks at the disk for free output
    /// names, which can hang on an unreachable network share).
    preview_rx: Option<Receiver<Preview>>,
    updates: Updates,
    queue_view: QueueView,
    settings_view: SettingsView,
    apply_at: Option<Instant>,
    save_at: Option<Instant>,
    saver: Saver,
    dialogs: Vec<Dialog>,
    pick: Option<Pick>,
    added_tx: Sender<Added>,
    added_rx: Receiver<Added>,
    ffmpeg_rx: Option<Receiver<bool>>,
    instance: Option<fmb_shell::Instance>,
    /// Which host draws the window (logged; shown by the self-test).
    #[cfg_attr(not(feature = "selftest"), allow(dead_code))]
    renderer: Renderer,
    window: Option<WindowState>,
    settings_width: f32,
    quit_confirmed: bool,
    close_requested: bool,
    /// The GPU stopped working (driver update, reset): the window closes and the app starts
    /// again on the CPU renderer with these files.
    relaunch: Option<Vec<PathBuf>>,
    /// `on_exit` ran (the config is saved); otherwise dropping the app saves it.
    exited: bool,
    /// Test placement: keep the window from ever being activated. Checked every frame:
    /// winit rewrites the extended style whenever its own window flags change (eframe
    /// showing the window after the first frame, maximizing, ...), dropping ours.
    keep_no_activate: bool,
    #[cfg(feature = "selftest")]
    selftest: Option<crate::selftest::SelfTest>,
    /// The `update` script's fake GitHub (kept alive with the app).
    #[cfg(feature = "selftest")]
    selftest_github: Option<crate::selftest::fake_github::FakeGitHub>,
}

impl App {
    pub fn new(ctx: &egui::Context, renderer: Renderer, init: AppInit) -> Self {
        log::info!("renderer in use: {}", renderer.label());
        crate::fx::init(renderer);
        if !theme::init(ctx) {
            log::error!("no system font found; text will be missing");
        }
        crate::fx::init_style(ctx);
        #[cfg(feature = "selftest")]
        ctx.options_mut(|o| o.warn_on_id_clash = true);
        // No Ctrl+Plus/Minus zoom: it wouldn't be kept across restarts.
        ctx.options_mut(|o| o.zoom_with_keyboard = false);
        // Self-test: render at another scale than the monitor's (0.8 on a 125% monitor
        // draws exactly what a 100% monitor shows).
        #[cfg(feature = "selftest")]
        if let Some(z) = std::env::var("FMB_SELFTEST_ZOOM")
            .ok()
            .and_then(|z| z.parse::<f32>().ok())
            .filter(|z| (0.25..=4.0).contains(z))
        {
            ctx.set_zoom_factor(z);
        }

        let AppInit {
            config,
            first_start,
            files,
            instance,
        } = init;
        let mut settings = config.settings.validated();
        if first_start {
            // (it goes back to Classic if only that can run here, see `prefer_flow`)
            settings.engine = Engine::Native;
            settings.flow_quality = fmb_core::FlowQuality::Medium;
        }
        let ui_state = UiState { map: config.ui };
        crate::meter::set(ctx, crate::meter::Meter::from_key(ui_state.str(METER_KEY)));

        #[cfg(feature = "selftest")]
        let selftest = crate::selftest::SelfTest::from_env();
        #[cfg(feature = "selftest")]
        if selftest.is_some() {
            platform::set_dry_run(true);
        }
        #[cfg(feature = "selftest")]
        let backend = match &selftest {
            Some(st) if st.uses_fake_queue() => {
                let c = ctx.clone();
                Backend::Fake(crate::selftest::fake::FakeQueue::new(
                    settings.clone(),
                    Box::new(move || c.request_repaint()),
                ))
            }
            _ => backend::real(settings.clone(), ctx),
        };
        #[cfg(not(feature = "selftest"))]
        let backend = backend::real(settings.clone(), ctx);
        let worker = Worker::new(backend.clone(), ctx);

        if let Some(i) = &instance {
            let c = ctx.clone();
            i.set_notify(move || c.request_repaint());
        }

        let (ffmpeg_tx, ffmpeg_rx) = mpsc::channel();
        let c = ctx.clone();
        // PATH can contain slow (network) folders.
        let spawned = std::thread::Builder::new()
            .name("ffmpeg-check".into())
            .spawn(move || {
                let _ = ffmpeg_tx.send(fmb_core::ffmpeg_available());
                c.request_repaint();
            });
        if let Err(e) = spawned {
            log::warn!("ffmpeg check thread: {e}");
        }

        let (added_tx, added_rx) = mpsc::channel();
        let settings_width = ui_state
            .settings_width()
            .unwrap_or(DEFAULT_SETTINGS_WIDTH)
            .clamp(400.0, 900.0);
        let settings_view = SettingsView::new(ui_state.settings_tab());
        #[cfg(feature = "selftest")]
        let selftest_github = selftest
            .as_ref()
            .and_then(|_| crate::selftest::fake_github::from_env());
        let updates = Updates::new(ctx);
        let mut app = Self {
            ctx: ctx.clone(),
            backend,
            worker,
            rows: Vec::new(),
            rev: None,
            running: false,
            stopping: false,
            starting: false,
            overall: 0.0,
            status: READY_STATUS.into(),
            line: None,
            status_pinned: false,
            settings,
            ui_state,
            capabilities: None,
            caps_warned: false,
            native: None,
            prefer_flow: first_start,
            ffmpeg_found: None,
            log: VecDeque::new(),
            log_seq: 0,
            render_log: RenderLog::new(),
            preview: None,
            preview_rx: None,
            updates,
            queue_view: QueueView::default(),
            settings_view,
            apply_at: None,
            save_at: None,
            saver: Saver::new(),
            dialogs: Vec::new(),
            pick: None,
            added_tx,
            added_rx,
            ffmpeg_rx: Some(ffmpeg_rx),
            instance,
            renderer,
            window: None,
            settings_width,
            quit_confirmed: false,
            close_requested: false,
            relaunch: None,
            exited: false,
            keep_no_activate: std::env::var_os("FMB_GUI_POS").is_some(),
            #[cfg(feature = "selftest")]
            selftest,
            #[cfg(feature = "selftest")]
            selftest_github,
        };
        app.updates.startup(&app.ui_state);
        if !files.is_empty() {
            app.add_paths(files);
        }
        app
    }

    // ------------------------------------------------------------------ state from outside

    /// Picks up everything that changed outside the UI thread since the last frame.
    fn poll(&mut self, frame: &HostFrame<'_>) {
        if self.keep_no_activate
            && let Some(hwnd) = frame.hwnd()
        {
            platform::never_activate(hwnd);
        }
        let rev = self.backend.revision();
        if self.rev != Some(rev) {
            self.rev = Some(rev);
            self.refresh();
        }
        while let Ok(Added { clips: n, of }) = self.added_rx.try_recv() {
            if n > 0 && !self.busy() {
                self.overall = 0.0;
            }
            if n == 0 {
                self.say(
                    "Nothing new to add: no videos in there, or they are in the list already.",
                );
            } else if let Some(of) = of.filter(|&of| of > n) {
                let left = of - n;
                self.say(format!(
                    "Added {n} of {of} files. {left} are no videos or were in the list already."
                ));
            } else {
                let s = if n == 1 { "" } else { "s" };
                self.status = format!("Added {n} clip{s}. Analysing...");
                self.status_pinned = false;
            }
        }
        if let Some(rx) = &self.ffmpeg_rx
            && let Ok(found) = rx.try_recv()
        {
            self.ffmpeg_rx = None;
            // The self-test's fake queue needs no ffmpeg.
            let found = found || !matches!(self.backend, Backend::Real(_));
            self.ffmpeg_found = Some(found);
            if !found {
                log::warn!("ffmpeg / ffprobe not found");
                self.caps_warned = true;
                self.dialogs.push(Dialog::Message(MessageDialog::warning(
                    APP_NAME,
                    "ffmpeg / ffprobe were not found.\n\n\
                     Put the ffmpeg build with fruc_vulkan in an \"ffmpeg\" folder next to \
                     the app and restart.",
                )));
            }
        }
        if let Some(instance) = &self.instance {
            let launches: Vec<Vec<PathBuf>> = instance.drain().collect();
            for paths in launches {
                log::info!("another launch handed over {} path(s)", paths.len());
                if !paths.is_empty() {
                    self.add_paths(paths);
                }
                self.show_window(frame, true);
            }
        }
        if let Some(started) = self.worker.start_result() {
            self.started(started);
        }
        let busy = self.busy();
        self.updates.poll(&mut self.ui_state, busy);
        // The hourly update check; schedules its own wake-up instead of being polled.
        self.updates.tick(&self.ui_state);
        self.poll_pick();
        if self.renderer == Renderer::Gpu && self.relaunch.is_none() && host::gpu_lost() {
            self.gpu_lost();
        }
        self.auto_status();
    }

    fn minimized(&self) -> bool {
        self.ctx.input(|i| i.viewport().minimized == Some(true))
    }

    /// Shows the window again: another launch handed over files (`to_front`: also raise
    /// it), or a close question must be seen.
    fn show_window(&self, frame: &HostFrame<'_>, to_front: bool) {
        let minimized = self.minimized();
        let Some(hwnd) = frame.hwnd() else {
            if minimized {
                self.ctx
                    .send_viewport_cmd(ViewportCommand::Minimized(false));
            }
            return;
        };
        if self.keep_no_activate {
            // Test placement: never take the foreground from whoever uses the PC; only
            // un-minimise, without activating.
            log::info!("test placement: showing the window without activating it");
            if minimized {
                platform::show_no_activate(hwnd);
            }
        } else if to_front || minimized {
            platform::bring_to_front(hwnd);
        }
    }

    /// The clips that are not done, for a restart on the CPU renderer.
    fn unfinished(&self) -> Vec<PathBuf> {
        self.rows
            .iter()
            .filter(|j| j.status != JobStatus::Done)
            .map(|j| j.path.to_path_buf())
            .collect()
    }

    /// The GPU device was lost or reported an error (a driver update or reset): nothing can
    /// be drawn any more. Close and start again on the CPU renderer with the clips that are
    /// not done.
    fn gpu_lost(&mut self) {
        let files = self.unfinished();
        log::error!(
            "the GPU stopped working; restarting on the CPU renderer with {} file(s)",
            files.len()
        );
        self.relaunch = Some(files);
        self.quit_confirmed = true;
        self.ctx.send_viewport_cmd(ViewportCommand::Close);
    }

    /// The queue changed: new rows, totals, maybe the end of a run or capability detection.
    fn refresh(&mut self) {
        self.rows = self.backend.snapshot();
        self.queue_view.rows_changed(&self.rows);
        self.running = self.backend.is_running();
        if self.running
            && let Some(o) = self.backend.overall()
        {
            self.overall = o.fraction as f32;
            if !self.stopping {
                self.status = o.message();
                let (head, left) = o.parts();
                let pace = crate::meter::pace(&self.rows, &self.settings);
                self.line = pace.map(|pace| bottom_bar::RunLine { head, pace, left });
            }
        }
        if let Some(summary) = self.backend.take_run_summary() {
            self.run_finished(&summary);
        }
        // Detection runs again after a device change: the queue goes back to `None`, then
        // reports the new device.
        let caps = self.backend.capabilities();
        let same = match (&caps, &self.capabilities) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            match caps {
                Some(c) => self.capabilities_known(c),
                None => self.capabilities = None,
            }
        }
        let native = self.backend.native_support();
        if native != self.native {
            if let Some(Err(why)) = &native
                && why != fmb_queue::NATIVE_CHECKING
            {
                log::warn!("graphics card: {}", why.replace('\n', " | "));
            }
            self.native = native;
        }
        self.warn_missing();
        if self.prefer_flow {
            match self.native {
                Some(Ok(())) => {
                    self.settings_changed();
                    self.fit_codec();
                }
                Some(Err(_)) if self.capabilities.is_some() => {
                    self.settings.engine = Engine::Fruc;
                    self.settings_changed();
                    self.fit_codec();
                }
                _ => {}
            }
        }
        let lines = self.backend.log_since(self.log_seq);
        if let Some(last) = lines.last() {
            self.log_seq = last.seq;
            self.render_log.write(&lines);
            self.log.extend(lines);
            while self.log.len() > LOG_CAP {
                self.log.pop_front();
            }
        }
    }

    /// Shows a message in the status line until clips are added.
    fn say(&mut self, text: impl Into<String>) {
        self.status = text.into();
        self.status_pinned = true;
    }

    /// While nothing runs and no message is shown, the status says what the queue holds:
    /// clips being analysed, clips ready (and why Render can't start yet), or the start hint.
    fn auto_status(&mut self) {
        if self.busy() || self.status_pinned {
            return;
        }
        let plural = |n: usize| if n == 1 { "clip" } else { "clips" };
        let analysing = self
            .rows
            .iter()
            .filter(|j| j.status == JobStatus::Analysing)
            .count();
        let ready = self
            .rows
            .iter()
            .filter(|j| j.status == JobStatus::Ready)
            .count();
        let text = if self.rows.is_empty() {
            READY_STATUS.to_owned()
        } else if analysing > 0 {
            format!("Analysing {analysing} {}...", plural(analysing))
        } else if ready > 0 {
            match self.render_block() {
                Some(why) => format!("{ready} {} ready · can't render yet: {why}", plural(ready)),
                None => format!("{ready} {} ready. Press Render to start.", plural(ready)),
            }
        } else {
            return;
        };
        self.status = text;
    }

    /// Why Render can't be used now, if it can't (the queue would refuse the start).
    fn render_block(&self) -> Option<String> {
        if self.ffmpeg_found == Some(false) {
            return Some("FFmpeg was not found in ffmpeg/bin or PATH".into());
        }
        if let Some(why) = self.gpu_problem() {
            return Some(crate::gpu_box::title(why).to_owned());
        }
        match self.settings.engine {
            Engine::Fruc => {
                let Some(c) = &self.capabilities else {
                    return Some("the GPU check is still running".into());
                };
                if !c.ready() {
                    let missing = c.missing();
                    return Some(if missing.is_empty() {
                        "this ffmpeg build has no frame mixer".into()
                    } else {
                        format!("missing {}", missing.join(", "))
                    });
                }
                if !c.codecs.is_empty() && !c.codecs.contains(&self.settings.codec) {
                    return Some(format!(
                        "{} encoding is not supported by this Vulkan device",
                        self.settings.codec.label()
                    ));
                }
                if !c.mixers.is_empty() && !c.mixers.contains(&self.settings.mixer) {
                    return Some(format!(
                        "the {} frame mixer is not supported by this ffmpeg build",
                        self.settings.mixer.label()
                    ));
                }
                None
            }
            Engine::Native => match &self.native {
                None => Some("the flow-blur engine is not available in this build".into()),
                Some(Ok(())) => {
                    let nvenc = self.capabilities.as_deref().map(|c| c.nvenc.as_slice());
                    match nvenc {
                        Some(list) if !list.is_empty() && !list.contains(&self.settings.codec) => {
                            Some(format!(
                                "{} encoding is not supported by this GPU's NVENC encoder",
                                self.settings.codec.label()
                            ))
                        }
                        _ => None,
                    }
                }
                Some(Err(e)) => Some(crate::gpu_box::title(e).to_owned()),
            },
        }
    }

    /// Why this PC's graphics card can't render at all: both engines work with the optical flow
    /// of newer NVIDIA cards. `None` as well while it is being checked, and when Classic passed
    /// its own test all the same.
    fn gpu_problem(&self) -> Option<&str> {
        let why = self.native.as_ref()?.as_ref().err()?;
        if why == fmb_queue::NATIVE_CHECKING {
            return None;
        }
        let classic = self.capabilities.as_ref().is_some_and(|c| c.ready());
        (!classic || self.settings.engine == Engine::Native).then_some(why)
    }

    /// Says once what Classic lacks, unless the red box says it already.
    fn warn_missing(&mut self) {
        let (Some(caps), Some(Ok(()))) = (&self.capabilities, &self.native) else {
            return;
        };
        let missing = caps.missing();
        if missing.is_empty() || self.settings.engine != Engine::Fruc || self.caps_warned {
            return;
        }
        self.caps_warned = true;
        self.dialogs.push(Dialog::Message(MessageDialog::warning(
            APP_NAME,
            format!(
                "This ffmpeg build or GPU can't run the blur pipeline.\n\nMissing: {}",
                missing.join(", ")
            ),
        )));
    }

    /// The first selected row in table order (the Log tab describes it).
    fn selected_row(&self) -> Option<&JobView> {
        let sel = self.queue_view.selected();
        self.rows.iter().find(|j| sel.contains(&j.id))
    }

    /// Keeps the command preview of the selected row current. It is worked out on a short
    /// thread; a failure is kept too, so it is not retried every frame.
    fn update_preview(&mut self) {
        if let Some(rx) = &self.preview_rx {
            match rx.try_recv() {
                Ok(p) => {
                    self.preview = Some(p);
                    self.preview_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => self.preview_rx = None,
            }
        }
        let Some(job) = self.selected_row() else {
            self.preview = None;
            return;
        };
        let fresh =
            matches!(&self.preview, Some((id, s, _)) if *id == job.id && *s == self.settings);
        if fresh {
            return;
        }
        let id = job.id;
        let settings = self.settings.clone();
        // Not before the start-up check has resolved ffmpeg (the lookup may scan PATH).
        let (Some(info), Some(true), true) =
            (job.job_info(), self.ffmpeg_found, job.command.is_empty())
        else {
            self.preview = Some((id, settings, None));
            return;
        };
        let path = job.path.to_path_buf();
        let (tx, rx) = mpsc::channel();
        let ctx = self.ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("command-preview".into())
            .spawn(move || {
                let s = settings.clone().validated();
                let preview = fmb_core::plan_output_paths(&path, &info, &s).ok().map(
                    |(intermediate, mp4)| {
                        command_preview(&path, &intermediate, mp4.as_deref(), &info, &s)
                    },
                );
                let _ = tx.send((id, settings, preview));
                ctx.request_repaint();
            });
        match spawned {
            Ok(_) => self.preview_rx = Some(rx),
            Err(e) => {
                log::warn!("command preview thread: {e}");
                self.preview = Some((id, self.settings.clone(), None));
            }
        }
    }

    /// Detection finished: say once what is missing, and move off a codec this GPU can't
    /// encode.
    fn capabilities_known(&mut self, caps: Arc<Capabilities>) {
        log::info!(
            "capabilities: {}; codecs {:?}; mixers {:?}",
            caps.version,
            caps.codecs,
            caps.mixers
        );
        let missing = caps.missing();
        if !caps.ready() {
            log::warn!("missing: {}", missing.join(", "));
        }
        self.capabilities = Some(caps.clone());
        self.fit_codec();
        if !caps.mixers.is_empty() && !caps.mixers.contains(&self.settings.mixer) {
            log::info!(
                "the {} mixer is not in this ffmpeg, using {}",
                self.settings.mixer.label(),
                caps.mixers[0].label()
            );
            self.settings.mixer = caps.mixers[0];
            self.settings_changed();
        }
        self.capabilities = Some(caps);
    }

    /// Moves off a codec the chosen engine's encoder can't make here (after detection, and
    /// after an engine change: Classic and Flow blur use different encoders).
    fn fit_codec(&mut self) {
        let Some(caps) = self.capabilities.clone() else {
            return;
        };
        let usable = bottom_bar::usable_codecs(&caps, self.settings.engine);
        if !usable.is_empty() && !usable.contains(&self.settings.codec) {
            log::info!(
                "{} is not supported by the {} engine here, using {}",
                self.settings.codec.label(),
                self.settings.engine.label(),
                usable[0].label()
            );
            self.settings.codec = usable[0];
            self.settings_changed();
        }
    }

    fn run_finished(&mut self, s: &RunSummary) {
        log::info!("run finished: {}", s.message());
        // nothing is left to stop
        self.dialogs
            .retain(|d| !matches!(d, Dialog::ConfirmQuit(_)));
        self.stopping = false;
        self.say(s.message());
        // Full when the run went through every clip (failures included); a stopped run
        // keeps the bar where it stopped.
        if !s.stopped {
            self.overall = 1.0;
        }
        if s.done > 0 {
            if self.ui_state.play_sound() {
                platform::beep();
            }
            if self.ui_state.open_folder_when_done()
                && let Some(out) = s.first_output.as_deref().filter(|o| !o.is_empty())
            {
                platform::reveal(Path::new(out));
            }
        }
    }

    // ------------------------------------------------------------------ actions

    /// Adds files/folders on a worker thread (folders can be huge or on slow drives).
    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        let backend = self.backend.clone();
        let tx = self.added_tx.clone();
        let ctx = self.ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("add-files".into())
            .spawn(move || {
                // (how many clips a folder holds is not known)
                let of = paths.iter().all(|p| p.is_file()).then_some(paths.len());
                let clips = backend.add_paths(&paths);
                let _ = tx.send(Added { clips, of });
                ctx.request_repaint();
            });
        if let Err(e) = spawned {
            log::error!("could not start adding files: {e}");
        }
    }

    fn open_pick(&mut self, kind: PickKind, frame: &HostFrame<'_>) {
        if self.pick.is_some() {
            return;
        }
        let start = self.ui_state.str(keys::LAST_DIR).to_owned();
        #[cfg(feature = "selftest")]
        if self.selftest.is_some() {
            // Never a real dialog under test: answer "cancelled".
            log::info!("dry run: {kind:?} dialog at {start:?} cancelled");
            if let PickKind::Output(why) = kind
                && self
                    .settings_view
                    .output_dir_picked(&mut self.settings, why, None)
            {
                self.settings_changed();
            }
            return;
        }
        let mut d = rfd::AsyncFileDialog::new().set_parent(frame.parent);
        if !start.is_empty() {
            // Not checked here (an offline network folder takes seconds to answer): the
            // dialog runs on its own thread and ignores a folder that doesn't exist.
            d = d.set_directory(&start);
        }
        let future: Pin<Box<dyn Future<Output = Vec<PathBuf>>>> = match kind {
            PickKind::Output(_) => {
                let mut d = rfd::AsyncFileDialog::new().set_parent(frame.parent);
                let current = self.settings.output_directory.trim();
                if !current.is_empty() {
                    d = d.set_directory(current);
                }
                let f = d.set_title("Choose output folder").pick_folder();
                Box::pin(async move {
                    f.await
                        .map(|h| vec![h.path().to_path_buf()])
                        .unwrap_or_default()
                })
            }
            PickKind::Folder => {
                let f = d.set_title("Add folder").pick_folder();
                Box::pin(async move {
                    f.await
                        .map(|h| vec![h.path().to_path_buf()])
                        .unwrap_or_default()
                })
            }
            PickKind::Files => {
                let exts: Vec<&str> = VIDEO_EXTS
                    .iter()
                    .map(|e| e.trim_start_matches('.'))
                    .collect();
                let f = d
                    .set_title("Add videos")
                    .add_filter("Videos", &exts)
                    .add_filter("All files", &["*"])
                    .pick_files();
                Box::pin(async move {
                    f.await
                        .map(|v| v.iter().map(|h| h.path().to_path_buf()).collect())
                        .unwrap_or_default()
                })
            }
        };
        self.pick = Some(Pick { kind, future });
        self.poll_pick();
    }

    fn poll_pick(&mut self) {
        let Some(pick) = &mut self.pick else { return };
        let waker = Waker::from(Arc::new(RepaintWaker(self.ctx.clone())));
        let mut cx = TaskContext::from_waker(&waker);
        let paths = match pick.future.as_mut().poll(&mut cx) {
            Poll::Pending => return,
            Poll::Ready(p) => p,
        };
        let kind = pick.kind;
        self.pick = None;
        if let PickKind::Output(why) = kind {
            let chosen = paths.into_iter().next();
            if self
                .settings_view
                .output_dir_picked(&mut self.settings, why, chosen)
            {
                self.settings_changed();
            }
            return;
        }
        if paths.is_empty() {
            return; // cancelled
        }
        let last_dir = if kind == PickKind::Folder {
            paths.first().cloned()
        } else {
            paths
                .first()
                .and_then(|p| p.parent().map(Path::to_path_buf))
        };
        if let Some(dir) = last_dir {
            self.ui_state
                .set_str(keys::LAST_DIR, &dir.to_string_lossy());
            self.ui_changed();
        }
        self.add_paths(paths);
    }

    fn render(&mut self) {
        if self.starting || self.running || self.card_refused() {
            return;
        }
        if self.updates.installing() {
            // Setup is about to close the app; a render now would be cut off.
            self.say("The update is being installed; the app closes in a moment.");
            return;
        }
        // Checking and creating the output folder can take seconds (a network share).
        if self.worker.start(&self.settings) {
            self.starting = true;
            self.status = "Starting...".into();
            self.apply_at = None;
        } else {
            self.say("Couldn't start: the queue stopped working. Restart the app.");
        }
    }

    /// Nothing starts while the red box is there (the keyboard and the clips' menu get here too).
    fn card_refused(&mut self) -> bool {
        let Some(why) = self
            .gpu_problem()
            .map(|w| crate::gpu_box::title(w).to_owned())
        else {
            return false;
        };
        self.say(format!("Can't render: {why}."));
        true
    }

    fn render_again(&mut self, ids: Vec<fmb_queue::JobId>) {
        if self.starting || self.updates.installing() || self.card_refused() {
            return;
        }
        if self.worker.render_again(ids, &self.settings) {
            self.starting = true;
            self.apply_at = None;
        }
    }

    fn started(&mut self, started: Started) {
        self.starting = false;
        match started {
            Started::Ok(n) => {
                log::info!("run started with {n} clip(s)");
                self.stopping = false;
                if !self.running {
                    self.overall = 0.0;
                }
                // (a run whose clips all fail at once is over before this arrives)
                self.running = self.backend.is_running();
                self.save_now();
            }
            Started::Refused(e @ (StartError::OutputFolder(_) | StartError::NotReady(_))) => {
                self.dialogs.push(Dialog::Message(MessageDialog::warning(
                    APP_NAME,
                    e.to_string(),
                )));
            }
            Started::Refused(e) => self.say(e.to_string()),
            Started::WorkerGone => {
                log::error!("the queue worker stopped");
                self.say("Couldn't start: the queue stopped working. Restart the app.");
            }
        }
    }

    fn apply_queue_action(&mut self, a: QueueAction, frame: &HostFrame<'_>) {
        match a {
            QueueAction::AddFiles => self.open_pick(PickKind::Files, frame),
            QueueAction::AddFolder => self.open_pick(PickKind::Folder, frame),
            QueueAction::ClearFinished => {
                self.backend.clear_finished();
            }
            QueueAction::ClearAll => {
                // While running only the finished rows go, and the status keeps the totals.
                let running = self.backend.is_running();
                self.backend.clear_all();
                if !running {
                    self.overall = 0.0;
                    self.say("Queue cleared.");
                }
            }
            QueueAction::Remove(ids) => {
                self.backend.remove(&ids);
            }
            QueueAction::RenderAgain(ids) => self.render_again(ids),
            QueueAction::SetPart(ids, part) => {
                self.backend.set_part(&ids, part);
                if ids.len() > 1 {
                    self.say(format!("Applied to {} clips.", ids.len()));
                }
                // the Log tab's command follows
                self.preview = None;
            }
            QueueAction::CopyText(text) => {
                platform::copy_text(text);
                self.say("Copied the ffmpeg command to the clipboard.");
            }
            QueueAction::Reveal(p) => platform::reveal(&p),
            QueueAction::Open(p) => platform::open(&p),
        }
    }

    fn apply_panel_action(&mut self, a: PanelAction, frame: &HostFrame<'_>) {
        match a {
            PanelAction::BrowseOutput(why) => self.open_pick(PickKind::Output(why), frame),
            PanelAction::CopyCommand(text) => {
                platform::copy_text(text);
                self.say("Command copied to clipboard");
            }
            PanelAction::OpenLogFolder => {
                let dir = fmb_core::log_dir();
                // The render log thread creates it; it may not have run yet.
                let _ = std::fs::create_dir_all(&dir);
                platform::open(&dir);
            }
        }
    }

    // ------------------------------------------------------------------ updates

    fn update_requests(&mut self) {
        for r in self.updates.take_requests() {
            match r {
                updates::Request::SavePrefs => self.ui_changed(),
                updates::Request::ConfirmInstall { version } => {
                    self.dialogs
                        .push(Dialog::InstallNow(MessageDialog::question(
                            APP_NAME,
                            format!(
                                "FRUC Motion Blur {version} has been downloaded and verified.\n\n\
                                 Install now? The app will close and restart."
                            ),
                        )));
                }
                updates::Request::ConfirmAfterRun => {
                    let busy = self.updates.busy(self.busy());
                    self.ask_install_after_run(busy);
                }
                updates::Request::Install => self.install_update(),
                updates::Request::Quit => {
                    // The installer has started (written its marker first): save and close
                    // so setup can replace the files; it starts the app again afterwards.
                    log::info!("installer started; quitting");
                    self.save_now();
                    self.quit_confirmed = true;
                    self.ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                updates::Request::OpenUrl(url) => platform::open_url(&url),
            }
        }
    }

    /// Asks whether to install the update when the render that keeps it back has finished.
    fn ask_install_after_run(&mut self, busy: updates::Busy) {
        if self
            .dialogs
            .iter()
            .any(|d| matches!(d, Dialog::InstallAfterRun(_)))
        {
            return;
        }
        let text = if busy == updates::Busy::Cli {
            "A render is running in the command-line tool (fmb.exe), so the update can't be \
             installed right now: installing would end that render.\n\n\
             Install it automatically when the render has finished?"
        } else {
            "Rendering is running, so the update can't be installed right now.\n\n\
             Install it automatically when rendering has finished?"
        };
        self.dialogs
            .push(Dialog::InstallAfterRun(MessageDialog::question(
                APP_NAME, text,
            )));
    }

    /// Installs the downloaded update (checked again and started on a worker thread, then
    /// the app quits); never while a render runs or starts, here or in the command-line tool.
    fn install_update(&mut self) {
        // Looked up now: a render may have started while "Install now?" was open. A busy
        // app is asked about afterwards through the update flow, so it knows a question is
        // open.
        let busy = self.updates.busy(self.busy());
        self.updates.install_now(busy);
    }

    fn apply_bottom_action(&mut self, a: BottomAction) {
        match a {
            BottomAction::Render => self.render(),
            BottomAction::Skip => {
                self.backend.skip_active();
                if !self.stopping {
                    self.status = "Skipping the active clip...".into();
                }
            }
            BottomAction::Stop => {
                self.backend.stop();
                self.stopping = true;
                self.status = "Stopping...".into();
            }
            BottomAction::PickCodec(codec) => {
                if codec != self.settings.codec {
                    self.settings.codec = codec;
                    self.settings_changed();
                }
            }
        }
    }

    // ------------------------------------------------------------------ settings & saving

    /// A setting changed: hand it to the queue after a short pause, save after a longer one.
    fn settings_changed(&mut self) {
        self.prefer_flow = false;
        let now = Instant::now();
        self.apply_at = Some(now + APPLY_DELAY);
        self.save_at = Some(now + SAVE_DELAY);
        // The timers run in `logic`, at the start of a frame.
        self.ctx.request_repaint_after(APPLY_DELAY);
    }

    /// A GUI preference changed: save after a pause.
    fn ui_changed(&mut self) {
        self.save_at = Some(Instant::now() + SAVE_DELAY);
        self.ctx.request_repaint_after(SAVE_DELAY);
    }

    fn config(&mut self) -> Config {
        if let Some(w) = &self.window {
            self.ui_state.set_window(w);
        }
        Config {
            settings: self.settings.clone(),
            ui: self.ui_state.map.clone(),
        }
    }

    fn save_now(&mut self) {
        self.save_at = None;
        let c = self.config();
        self.saver.save(c);
    }

    fn run_timers(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        if self.apply_at.is_some_and(|t| t <= now) {
            self.apply_at = None;
            self.worker.set_settings(&self.settings);
        }
        if self.save_at.is_some_and(|t| t <= now) {
            self.save_now();
        }
        for t in [self.apply_at, self.save_at].into_iter().flatten() {
            ctx.request_repaint_after(t.saturating_duration_since(now));
        }
    }

    /// Remembers where the window is, for the next start.
    fn track_window(&mut self, ctx: &egui::Context) {
        let ppp = ctx.pixels_per_point();
        // Points shrink with the zoom factor; the window is restored in unzoomed (winit
        // logical) units.
        let zoom = ctx.zoom_factor();
        let (outer, inner, maximized, minimized) = ctx.input(|i| {
            let v = i.viewport();
            (v.outer_rect, v.inner_rect, v.maximized, v.minimized)
        });
        if minimized == Some(true) {
            return;
        }
        let mut w = self.window.unwrap_or(WindowState {
            position: None,
            width: 0.0,
            height: 0.0,
            maximized: false,
        });
        if maximized == Some(true) {
            w.maximized = true;
        } else if let (Some(o), Some(i)) = (outer, inner) {
            w = WindowState {
                position: Some((
                    (o.min.x * ppp).round() as i32,
                    (o.min.y * ppp).round() as i32,
                )),
                width: i.width() * zoom,
                height: i.height() * zoom,
                maximized: false,
            };
        }
        if w.width > 0.0 && self.window != Some(w) {
            self.window = Some(w);
        }
    }

    // ------------------------------------------------------------------ layout

    fn modal_open(&self) -> bool {
        !self.dialogs.is_empty() || self.pick.is_some() || self.updates.modal_open()
    }

    /// A large (maximised) window shows everything larger instead of leaving it empty.
    fn fit_zoom(&self, ctx: &egui::Context) {
        #[cfg(feature = "selftest")]
        if std::env::var_os("FMB_SELFTEST_ZOOM").is_some() {
            return;
        }
        let now = ctx.zoom_factor();
        let size = ctx.content_rect().size() * now;
        let want = zoom_for(size.x, size.y, now);
        if (want - now).abs() > 0.001 {
            ctx.set_zoom_factor(want);
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context, frame: &HostFrame<'_>) {
        if self.modal_open() {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::O)) {
            self.open_pick(PickKind::Files, frame);
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Enter)) {
            if let Some((id, part)) = self.queue_view.pending_cut(ctx, &self.rows) {
                self.backend.set_part(&[id], part);
            }
            self.render();
        }
        let popup_open = egui::Popup::is_any_open(ctx);
        if !ctx.egui_wants_keyboard_input() && !popup_open {
            for a in self.queue_view.handle_keys(ctx, &self.rows) {
                self.apply_queue_action(a, frame);
            }
        }
    }

    fn drops(&mut self, ctx: &egui::Context) {
        let (dropped, hovering) = ctx.input(|i| {
            let d: Vec<PathBuf> = i
                .raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect();
            (d, !i.raw.hovered_files.is_empty())
        });
        // Added even while a dialog is open: the overlay invited the drop, and adding
        // doesn't touch what any dialog shows.
        if !dropped.is_empty() {
            self.add_paths(dropped);
        }
        let t = crate::fx::fade(ctx, Id::unique("drop overlay"), hovering, 0.16);
        if t > 0.0 {
            // it closes in on the window's edge and opens up again
            let rect = ctx.content_rect().shrink(6.0 + 16.0 * (1.0 - t));
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                Id::unique("drop"),
            ));
            let all = ctx.content_rect();
            painter.rect_filled(all, 0.0, egui::Color32::from_black_alpha((165.0 * t) as u8));
            painter.rect(
                rect,
                10.0,
                theme::c().accent.gamma_multiply(0.14 * t),
                egui::Stroke::new(2.0, theme::c().accent.gamma_multiply(t)),
                egui::StrokeKind::Inside,
            );
            let ink = theme::c().text_bright.gamma_multiply(t);
            let c = rect.center();
            let up = egui::vec2(0.0, 26.0 + 10.0 * (1.0 - t));
            let (font, middle) = (theme::icon(30.0), egui::Align2::CENTER_CENTER);
            painter.text(c - up, middle, theme::icons::ADD, font, ink);
            let font = theme::title(26.0);
            painter.text(c + up * 0.4, middle, "Drop to add to the queue", font, ink);
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        let Some(d) = self.dialogs.first() else {
            return;
        };
        let msg = match d {
            Dialog::Message(m)
            | Dialog::ConfirmQuit(m)
            | Dialog::InstallNow(m)
            | Dialog::InstallAfterRun(m) => m,
        };
        let Some(answer) = message_dialog(ctx, Id::unique("message dialog"), msg) else {
            return;
        };
        let yes = answer == DialogButton::Yes;
        match self.dialogs.remove(0) {
            Dialog::Message(_) => {}
            Dialog::InstallNow(_) if yes => self.updates.install_confirmed(),
            Dialog::InstallNow(_) => self.updates.install_declined(),
            Dialog::InstallAfterRun(_) => {
                if yes {
                    self.updates.install_after_run();
                } else {
                    self.updates.after_run_declined();
                }
            }
            Dialog::ConfirmQuit(_) => {
                if yes {
                    log::info!("quit confirmed while rendering");
                    self.quit_confirmed = true;
                    self.backend.stop();
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
            }
        }
    }

    /// A run is active or being started (Render was pressed and the worker is preparing it).
    fn busy(&self) -> bool {
        self.running || self.starting
    }

    fn close_request(&mut self, ctx: &egui::Context, frame: &HostFrame<'_>) {
        if self.close_requested {
            self.close_requested = false;
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
        if !ctx.input(|i| i.viewport().close_requested()) {
            return;
        }
        if self.busy() && !self.quit_confirmed {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            // Closed from the taskbar while minimised: the question has to be seen.
            self.show_window(frame, false);
            if !self
                .dialogs
                .iter()
                .any(|d| matches!(d, Dialog::ConfirmQuit(_)))
            {
                self.dialogs
                    .push(Dialog::ConfirmQuit(MessageDialog::question(
                        APP_NAME,
                        "Rendering is running. Stop and quit?",
                    )));
            }
        }
    }
}

impl UiApp for App {
    fn logic(&mut self, ctx: &egui::Context, frame: &HostFrame<'_>) {
        self.poll(frame);
        // Requests raised outside a click (an install promised for the end of the run)
        // must start while the window is minimised too, when only `logic` runs.
        self.update_requests();
        self.close_request(ctx, frame);
        self.run_timers(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &HostFrame<'_>) {
        #[cfg(feature = "selftest")]
        let started = std::time::Instant::now();
        let ctx = ui.ctx().clone();
        self.fit_zoom(&ctx);
        self.queue_view.update(&ctx, &self.rows, self.running);
        self.queue_view.backdrop(&ctx, self.running);
        self.shortcuts(&ctx, frame);
        self.drops(&ctx);

        // The bottom bar's space is reserved first (panels claim space in the order they are
        // added), but its widgets are added last, so Tab goes toolbar, table, settings, then
        // the bar, the order they read in. Its height comes from the previous pass.
        let bar_height_id = Id::unique("bottom bar height");
        let bar_height = ctx
            .data(|d| d.get_temp::<f32>(bar_height_id))
            .unwrap_or(BOTTOM_BAR_HEIGHT);
        let bar_rect = egui::Panel::bottom("bottom")
            .frame(
                egui::Frame::new()
                    .fill(theme::c().panel)
                    .inner_margin(Margin::symmetric(16, 0)),
            )
            .show(ui, |ui| {
                ui.allocate_space(egui::vec2(ui.available_width(), bar_height))
                    .1
            })
            .inner;

        let max_panel = (ctx.content_rect().width() - MIN_QUEUE_WIDTH).clamp(400.0, 900.0);
        if self.settings_view.tab == 4 {
            self.update_preview();
        }
        let capabilities = self.capabilities.clone();
        let busy = self.busy();
        let panel = egui::Panel::right("settings")
            .resizable(true)
            .default_size(self.settings_width.min(max_panel))
            .min_size(400.0)
            .max_size(max_panel)
            .frame(
                egui::Frame::new()
                    .fill(theme::c().panel)
                    .inner_margin(Margin {
                        left: 16,
                        right: 16,
                        top: crate::title_bar::HEIGHT as i8,
                        bottom: 8,
                    }),
            )
            .show(ui, |ui| {
                let sel = self.queue_view.selected();
                let selected = self.rows.iter().find(|j| sel.contains(&j.id));
                let facts = Facts {
                    capabilities: capabilities.as_deref(),
                    native: self.native.as_ref(),
                    ffmpeg_found: self.ffmpeg_found,
                    fastest: (self.rows.iter())
                        .filter_map(|j| Some(j.info.as_ref()?.fps.to_f64()))
                        .fold(0.0, f64::max),
                    running: busy,
                    selected,
                    preview: self
                        .preview
                        .as_ref()
                        .filter(|(id, _, _)| selected.is_some_and(|j| j.id == *id))
                        .and_then(|(_, _, p)| p.as_ref()),
                    log: &self.log,
                };
                self.settings_view.show(
                    ui,
                    &mut self.settings,
                    &mut self.ui_state,
                    &facts,
                    &mut self.updates,
                )
            });
        let changes = panel.inner;
        if changes.settings {
            self.settings_changed();
            self.fit_codec();
        }
        if changes.ui {
            self.ui_changed();
        }
        if let Some(a) = changes.action {
            self.apply_panel_action(a, frame);
        }
        let width = panel.response.rect.width();
        // Squeezed by a narrow window: keep the user's width for when there is room again.
        let squeezed = width >= max_panel - 0.5 && self.settings_width > width;
        if (width - self.settings_width).abs() > 0.5 && !squeezed {
            self.settings_width = width;
            self.ui_state.set_settings_width(width);
            self.ui_changed();
        }

        let actions = egui::CentralPanel::default()
            // (see-through: the backdrop is behind it)
            .frame(egui::Frame::new().inner_margin(Margin {
                left: 14,
                right: 10,
                top: crate::title_bar::HEIGHT as i8 + 4,
                bottom: 8,
            }))
            .show(ui, |ui| {
                self.updates.banner(ui, &mut self.ui_state, busy);
                let why = self.gpu_problem();
                let id = Id::unique("gpu box");
                let t = crate::fx::enter(ui.ctx(), id, why.is_some(), 0.3);
                if let Some(why) = why {
                    crate::fx::slide(ui, t, egui::vec2(0.0, -14.0), |ui| {
                        crate::gpu_box::show(ui, why);
                    });
                }
                self.queue_view.show(ui, &self.rows, &self.settings)
            })
            .inner;
        for a in actions {
            self.apply_queue_action(a, frame);
        }

        let blocked = self.render_block();
        let bar = BottomBar {
            blocked: blocked.as_deref(),
            status: &self.status,
            line: self.line.as_ref().filter(|_| {
                self.running && !self.stopping && self.status.starts_with("Rendering ")
            }),
            overall: self.overall,
            running: self.running,
            starting: self.starting,
            codec: self.settings.codec,
            codecs: self
                .capabilities
                .as_deref()
                .map(|c| bottom_bar::usable_codecs(c, self.settings.engine))
                .filter(|c| !c.is_empty()),
            engine: self.settings.engine,
        };
        let bottom = ui.scope_builder(
            egui::UiBuilder::new()
                .id_salt("bottom bar")
                .max_rect(bar_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
            |ui| bottom_bar::show(ui, &bar),
        );
        let used = bottom.response.rect.height();
        if (used - bar_height).abs() > 0.5 {
            ctx.data_mut(|d| d.insert_temp(bar_height_id, used));
            ctx.request_discard("the bottom bar changed height");
        }
        if let Some(a) = bottom.inner {
            self.apply_bottom_action(a);
        }

        crate::title_bar::show(ui, frame.hwnd(), true);

        self.dialogs(&ctx);
        self.updates.notes_window(&ctx);
        self.update_requests();
        self.track_window(&ctx);
        let meter = crate::meter::now(&ctx).key();
        let kept = self.ui_state.str(METER_KEY);
        if kept != meter && !(kept.is_empty() && meter == crate::meter::Meter::default().key()) {
            self.ui_state.set_str(METER_KEY, meter);
            self.ui_changed();
        }
        crate::touch::show(&ctx);
        #[cfg(feature = "selftest")]
        if let Some(d) = self.selftest.as_ref().and_then(|s| s.next_due()) {
            ctx.request_repaint_after(d);
        }
        #[cfg(feature = "selftest")]
        crate::fx::log_frame(started, if self.running { "rendering" } else { "idle" });
    }

    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        #[cfg(feature = "selftest")]
        self.selftest_step(ctx, raw);
        #[cfg(not(feature = "selftest"))]
        let _ = (ctx, raw);
    }

    fn clear_color(&self) -> egui::Color32 {
        theme::c().bg
    }

    fn on_exit(&mut self) {
        log::info!("exiting");
        // First: a launch from now on must become the primary instance itself, instead of
        // handing its files to a window that is going away.
        if let Some(instance) = self.instance.take() {
            let late: usize = instance.drain().map(|p| p.len()).sum();
            if late > 0 {
                log::warn!("{late} path(s) handed over while closing were not added");
            }
        }
        if self.running {
            self.backend.stop();
            // The stop lines are logged as the jobs end: wait a little for them, then write
            // them to render.log (no frame comes any more to pick them up).
            let until = Instant::now() + Duration::from_secs(3);
            while self.backend.is_running() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        let lines = self.backend.log_since(self.log_seq);
        if let Some(last) = lines.last() {
            self.log_seq = last.seq;
            self.render_log.write(&lines);
        }
        self.updates.shutdown();
        let c = self.config();
        self.saver.save_and_wait(c);
        self.exited = true;
        if let Some(files) = self.relaunch.take() {
            platform::relaunch_on_cpu(&files);
        }
    }
}

/// The files that were not done when the window ended without a clean exit (a panic), for
/// `main` to hand to a restarted app.
static UNFINISHED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

/// See [`UNFINISHED`].
pub fn take_unfinished() -> Vec<PathBuf> {
    UNFINISHED
        .lock()
        .map(|mut f| std::mem::take(&mut *f))
        .unwrap_or_default()
}

impl Drop for App {
    /// A panic unwinding out of the window (the hosts drop the app then) would lose edits
    /// still waiting for the 800 ms auto-save, and the queue.
    fn drop(&mut self) {
        if !self.exited {
            log::warn!("the window ended without a clean exit; saving the settings");
            let c = self.config();
            self.saver.save_and_wait(c);
            if let Ok(mut f) = UNFINISHED.lock() {
                *f = self.unfinished();
            }
        }
    }
}

// The self-test's hooks into the app (a child module, so it can see the app's state).
#[cfg(feature = "selftest")]
#[path = "selftest/app_hooks.rs"]
mod selftest_hooks;

#[cfg(test)]
mod zoom_tests {
    use super::zoom_for;

    #[test]
    fn grows_only_with_large_windows() {
        for (w, h) in [
            (960.0, 560.0),
            (1400.0, 820.0),
            (1480.0, 2000.0),
            (3000.0, 800.0),
        ] {
            assert_eq!(zoom_for(w, h, 1.0), 1.0, "{w} x {h}");
        }
        // 2560 x 1440 at 125 %, maximised
        let z = zoom_for(2048.0, 1104.0, 1.0);
        assert!((1.05..1.15).contains(&z), "{z}");
        // it settles
        assert_eq!(zoom_for(2048.0, 1104.0, z), z);
        // and goes back
        assert_eq!(zoom_for(1400.0, 820.0, z), 1.0);
    }
}
