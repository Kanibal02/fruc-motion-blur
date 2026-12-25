//! Running one job: probe, reserve output names, render, remux, clean up (the Python
//! `Renderer._run_job` / `_run_process` / `_read_progress` / `_stop_process` state machine),
//! plus the seam for the native engine.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::command::{
    build_remux_command_for, build_render_command, classic_notices, classic_support_error,
    command_text, flow_rate_notices, output_paths,
};
use crate::probe::{ProbeInfo, probe_with};
use crate::settings::{Engine, Settings};
use crate::{py, tools};

/// Stage of a running job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Probing,
    Rendering,
    Remuxing,
}

/// Progress of the current stage.
#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    pub stage: Stage,
    /// 0.0..=1.0 of the current stage.
    pub fraction: f64,
    /// Seconds of output written so far.
    pub processed_secs: f64,
    /// Times realtime.
    pub speed: Option<f64>,
    pub eta_secs: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogLevel {
    Info,
    Error,
    /// A line of ffmpeg's own output (for Flow blur: its decode and encode children).
    Ffmpeg,
    /// What an engine did to an unusual input or setting (tone-mapped HDR, deinterlaced,
    /// cropped an odd size, kept the rotation, reduced or kept the frame rate, clamped the
    /// blur) and engine warnings. `fmb` prints these; the GUI shows them in its Log tab.
    Notice,
}

/// The level of one Flow blur engine log line (fmb-native `render_with_log`): its ffmpeg
/// children's stderr comes prefixed `"decoder: "` / `"encoder: "`, its notes and warnings
/// start with `"notice: "` / `"warning: "`; anything else is information.
pub fn native_log_level(line: &str) -> LogLevel {
    if line.starts_with("decoder: ") || line.starts_with("encoder: ") {
        LogLevel::Ffmpeg
    } else if line.starts_with("notice: ") || line.starts_with("warning: ") {
        LogLevel::Notice
    } else {
        LogLevel::Info
    }
}

/// What [`run_job`] reports while it works.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Probed(ProbeInfo),
    /// The command line about to run (quoted for display) and its filter graph.
    Command {
        command: String,
        filter: String,
    },
    Stage(Stage),
    Progress(Progress),
    Log {
        level: LogLevel,
        line: String,
    },
}

/// Shared cancel flag. Cancelling is graceful: `q` on ffmpeg's stdin, then terminate, then
/// kill, 2 s apart.
///
/// [`cancel`](Self::cancel) is the Python "Cancel active" (the queue's Skip): the part
/// rendered so far is kept, and remuxed when [`JobRequest::remux_partial_on_cancel`] is set.
/// [`stop`](Self::stop) is the Python "Stop queue": it cancels too, but a usable partial file
/// is kept as it is (never remuxed) and a remux that is already running is stopped as well.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<CancelFlags>);

#[derive(Debug, Default)]
struct CancelFlags {
    cancelled: AtomicBool,
    stopping: AtomicBool,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
    }

    /// Cancels because the whole queue stops (see the type docs).
    pub fn stop(&self) {
        self.0.stopping.store(true, Ordering::SeqCst);
        self.0.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    /// True after [`stop`](Self::stop).
    pub fn is_stopping(&self) -> bool {
        self.0.stopping.load(Ordering::SeqCst)
    }
}

/// A finished job.
#[derive(Debug, Clone, PartialEq)]
pub struct JobResult {
    pub output: PathBuf,
    pub size_bytes: u64,
    pub elapsed: Duration,
    /// Times realtime.
    pub speed: f64,
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Done(JobResult),
    /// `message` is "Cancelled; output saved at ..." when a partial file was kept.
    Cancelled {
        output: Option<PathBuf>,
        message: String,
    },
    /// `output` is the kept intermediate when only the remux failed.
    Failed {
        error: String,
        output: Option<PathBuf>,
    },
}

/// Everything [`run_job`] needs for one input.
#[derive(Clone, Copy)]
pub struct JobRequest<'a> {
    pub input: &'a Path,
    pub settings: &'a Settings,
    pub cancel: &'a CancelToken,
    /// True for "Skip" (remux what was rendered), false when the whole queue is stopping.
    /// [`CancelToken::stop`] has the same effect when the decision is made later.
    pub remux_partial_on_cancel: bool,
    pub native: Option<&'a dyn NativeRenderer>,
    /// Reuse the probe made when the file was added.
    pub probe: Option<&'a ProbeInfo>,
}

/// The native (flow-blur) engine, implemented outside this crate.
pub trait NativeRenderer: Send + Sync {
    /// `Ok` when the engine can run on this device, otherwise a user-facing reason.
    fn support(&self, device_index: u32) -> std::result::Result<(), String>;
    /// Renders `job.input` into `job.intermediate`.
    fn render(
        &self,
        job: &NativeJob<'_>,
        cancel: &CancelToken,
        progress: &mut dyn FnMut(f64, f64, Option<f64>),
        log: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String>;
}

/// One render for the native engine.
#[derive(Clone, Copy)]
pub struct NativeJob<'a> {
    pub input: &'a Path,
    pub intermediate: &'a Path,
    pub probe: &'a ProbeInfo,
    pub settings: &'a Settings,
    pub ffmpeg: &'a Path,
}

/// Message when the native engine is chosen but not compiled in.
pub(crate) const NO_NATIVE: &str = "The flow-blur engine is not available in this build";

/// The executables [`run_job_with`] runs.
#[derive(Debug, Clone, Copy)]
pub struct ToolPaths<'a> {
    pub ffmpeg: &'a Path,
    pub ffprobe: &'a Path,
}

impl ToolPaths<'static> {
    /// The ffmpeg and ffprobe found by [`crate::ffmpeg_path`] / [`crate::ffprobe_path`].
    pub fn found() -> Self {
        Self {
            ffmpeg: tools::ffmpeg_path(),
            ffprobe: tools::ffprobe_path(),
        }
    }
}

/// Lines of ffmpeg's stderr kept for the error message of a failed render.
const STDERR_TAIL: usize = 40;
/// Each step of the graceful stop waits this long for the process to exit.
const STOP_STEP: Duration = Duration::from_secs(2);

/// Runs one job to its end, reporting through `events`.
pub fn run_job(req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome {
    run_job_with(req, ToolPaths::found(), events)
}

/// [`run_job`] with explicit ffmpeg/ffprobe executables (tests use a fake ffmpeg).
pub fn run_job_with(
    req: &JobRequest<'_>,
    tools: ToolPaths<'_>,
    events: &mut dyn FnMut(Event),
) -> Outcome {
    run_job_inner(req, tools, events, &mut run_process)
}

/// One ffmpeg process to run (the arguments of Python's `_run_process`).
pub(crate) struct ProcessCall<'a> {
    pub program: &'a Path,
    pub args: &'a [String],
    pub stage: Stage,
    /// Python `honor_cancel`: a cancel ends this process. A stop always does.
    pub honor_cancel: bool,
    /// The cancel ends this process even without `honor_cancel` (queue stopping).
    pub stopping_mode: bool,
    pub cancel: &'a CancelToken,
    pub duration: f64,
    pub low_priority: bool,
}

impl ProcessCall<'_> {
    fn should_stop(&self) -> bool {
        self.cancel.is_cancelled()
            && (self.honor_cancel || self.stopping_mode || self.cancel.is_stopping())
    }
}

/// What a finished process left behind.
pub(crate) struct ProcessResult {
    /// Exit code as Python reports it (unsigned DWORD on Windows).
    pub code: i64,
    /// The last [`STDERR_TAIL`] non-empty stderr lines.
    pub stderr_tail: Vec<String>,
    /// The process was told to stop (`q`, then terminate) because of a cancel or stop: even
    /// with exit code 0 its output may be cut short.
    pub stopped: bool,
}

type Runner<'r> =
    dyn FnMut(&ProcessCall<'_>, &mut dyn FnMut(Event)) -> io::Result<ProcessResult> + 'r;

fn delete_if_present(path: &Path) {
    let _ = std::fs::remove_file(path);
}

fn non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// The state machine, with the process runner injectable for tests.
pub(crate) fn run_job_inner(
    req: &JobRequest<'_>,
    tools: ToolPaths<'_>,
    events: &mut dyn FnMut(Event),
    runner: &mut Runner<'_>,
) -> Outcome {
    let started = Instant::now();
    let s = req.settings;
    let cancel = req.cancel;
    let name = req.input.file_name().map_or_else(
        || req.input.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let fail = |events: &mut dyn FnMut(Event), error: String, output: Option<PathBuf>| {
        events(Event::Log {
            level: LogLevel::Error,
            line: format!("{name}: {error}"),
        });
        Outcome::Failed { error, output }
    };
    let cancelled_outcome = || Outcome::Cancelled {
        output: None,
        message: "Cancelled by user".into(),
    };

    let native = match (s.engine, req.native) {
        (Engine::Native, None) => return fail(events, NO_NATIVE.into(), None),
        (Engine::Native, Some(n)) => Some(n),
        (Engine::Fruc, _) => None,
    };
    if !req.input.is_file() {
        return fail(events, "Input file no longer exists".into(), None);
    }

    events(Event::Stage(Stage::Probing));
    let probe = match req.probe {
        Some(p) => p.clone(),
        None => match probe_with(tools.ffprobe, req.input) {
            Ok(p) => p,
            Err(e) => return fail(events, e.to_string(), None),
        },
    };
    events(Event::Probed(probe.clone()));
    if cancel.is_cancelled() {
        return cancelled_outcome();
    }
    // Fail before reserving names or starting ffmpeg (classic_support_error is None for the
    // Flow blur engine).
    if let Some(error) = classic_support_error(&probe, s) {
        return fail(events, error, None);
    }
    let notices = match s.engine {
        Engine::Fruc => classic_notices(&probe, s),
        Engine::Native => flow_rate_notices(&probe, s),
    };
    for line in notices {
        events(Event::Log {
            level: LogLevel::Notice,
            line: format!("{name}: {line}"),
        });
    }

    let (intermediate, mp4) = match output_paths(req.input, &probe, s) {
        Ok(paths) => paths,
        Err(e) => return fail(events, e.to_string(), None),
    };
    // A stop (or a request made while the queue stops) never remuxes a partial render.
    let stopping_mode = !req.remux_partial_on_cancel;

    // ---- render
    let (code, tail) = match native {
        None => {
            let args = build_render_command(req.input, &intermediate, &probe, s);
            let filter = args
                .iter()
                .position(|a| a == "-filter_complex" || a == "-vf")
                .and_then(|i| args.get(i + 1))
                .cloned()
                .unwrap_or_default();
            events(Event::Command {
                command: command_text(tools.ffmpeg, &args),
                filter,
            });
            events(Event::Stage(Stage::Rendering));
            let call = ProcessCall {
                program: tools.ffmpeg,
                args: &args,
                stage: Stage::Rendering,
                honor_cancel: true,
                stopping_mode,
                cancel,
                duration: probe.duration,
                low_priority: s.low_priority,
            };
            match runner(&call, events) {
                Ok(r) => (r.code, r.stderr_tail),
                Err(e) => {
                    delete_if_present(&intermediate);
                    return fail(events, e.to_string(), None);
                }
            }
        }
        Some(engine) => {
            events(Event::Command {
                command: native_command_text(req.input, &intermediate) + &part_text(&probe),
                filter: native_settings_text(s),
            });
            events(Event::Stage(Stage::Rendering));
            match render_native(engine, req, tools, &probe, &intermediate, events) {
                Ok(()) => (0, Vec::new()),
                Err(e) if !cancel.is_cancelled() => {
                    delete_if_present(&intermediate);
                    return fail(events, e, None);
                }
                Err(e) => (1, vec![e]),
            }
        }
    };
    let mut cancelled = cancel.is_cancelled();
    if code != 0 && !cancelled {
        delete_if_present(&intermediate);
        let mut error = format!("FFmpeg render failed with exit code {code}");
        if !tail.is_empty() {
            error.push('\n');
            error.push_str(&tail.join("\n"));
        }
        return fail(events, error, None);
    }
    if !non_empty_file(&intermediate) {
        delete_if_present(&intermediate);
        if cancelled {
            return cancelled_outcome();
        }
        return fail(
            events,
            "FFmpeg completed without producing an output file".into(),
            None,
        );
    }

    // ---- remux
    let mut output = intermediate.clone();
    if let Some(mp4) = mp4.filter(|_| !(cancelled && (stopping_mode || cancel.is_stopping()))) {
        let args = build_remux_command_for(&intermediate, &mp4, &probe, s);
        events(Event::Log {
            level: LogLevel::Info,
            line: format!("Remux command: {}", command_text(tools.ffmpeg, &args)),
        });
        events(Event::Stage(Stage::Remuxing));
        let cancelled_before_remux = cancelled;
        let call = ProcessCall {
            program: tools.ffmpeg,
            args: &args,
            stage: Stage::Remuxing,
            honor_cancel: !cancelled,
            stopping_mode,
            cancel,
            duration: probe.duration,
            low_priority: s.low_priority,
        };
        let kept = intermediate.display();
        match runner(&call, events) {
            Err(e) => {
                delete_if_present(&mp4);
                let error = format!("MP4 remux failed; valid intermediate kept at {kept}: {e}");
                return fail(events, error, Some(intermediate));
            }
            Ok(r) => {
                cancelled = cancel.is_cancelled();
                if (cancelled && !cancelled_before_remux) || r.stopped {
                    // The remux was stopped (a cancel during a normal remux, or a stop during
                    // the remux of a skipped render): ffmpeg may still exit 0 with a valid but
                    // shortened MP4, so the complete intermediate is what is kept.
                    delete_if_present(&mp4);
                } else if r.code != 0 {
                    delete_if_present(&mp4);
                    if !cancelled {
                        let error = format!(
                            "MP4 remux failed; valid intermediate kept at {kept} (exit code {})",
                            r.code
                        );
                        return fail(events, error, Some(intermediate));
                    }
                } else if !non_empty_file(&mp4) {
                    delete_if_present(&mp4);
                    if !cancelled {
                        let error = format!(
                            "MP4 remux produced no file; valid intermediate kept at {kept}"
                        );
                        return fail(events, error, Some(intermediate));
                    }
                } else {
                    output = mp4;
                    if !s.keep_intermediate {
                        delete_if_present(&intermediate);
                    }
                }
            }
        }
    }

    if cancelled || cancel.is_cancelled() {
        let message = format!("Cancelled; output saved at {}", output.display());
        return Outcome::Cancelled {
            output: Some(output),
            message,
        };
    }
    let size_bytes = std::fs::metadata(&output).map(|m| m.len()).unwrap_or(0);
    events(Event::Log {
        level: LogLevel::Info,
        line: format!("Completed: {}", output.display()),
    });
    let elapsed = started.elapsed();
    let secs = elapsed.as_secs_f64();
    let speed = if secs > 0.0 {
        probe.duration / secs
    } else {
        0.0
    };
    Outcome::Done(JobResult {
        output,
        size_bytes,
        elapsed,
        speed,
    })
}

/// The "command" of a flow-blur render: the engine runs in-process (its own ffmpeg decode and
/// NVENC encode children), so there is no single command line; this names what it reads and
/// writes. [`run_job`] reports it as `Event::Command`; previews and `--dry-run` show it too.
pub fn native_command_text(input: &Path, intermediate: &Path) -> String {
    format!(
        "flow-blur engine: {} -> {}",
        input.display(),
        intermediate.display()
    )
}

/// The settings a flow-blur render uses, shown as its "filter" (the Classic engine's
/// filter-graph slot). Device 0 means the engine picks the first capable NVIDIA device.
pub fn native_settings_text(s: &Settings) -> String {
    let device = if s.device_index == 0 {
        "auto".to_string()
    } else {
        s.device_index.to_string()
    };
    // The requested output rate (0 = the source's) only when set; the rate a clip actually
    // gets is `output_rate` (shown next to this by previews and `--dry-run`).
    let fps = if s.output_fps == 0 {
        String::new()
    } else {
        format!(" output_fps={}", s.output_fps)
    };
    let fps = if s.double_fps {
        format!("{fps} double_fps=true")
    } else {
        fps
    };
    let fps = if s.merge_audio {
        format!("{fps} merge_audio=true")
    } else {
        fps
    };
    let ai = if s.ai_masking && s.hud_protect {
        " ai_masking=true"
    } else {
        ""
    };
    format!(
        "mode={} max_samples={} weighting={} shutter={} flow_quality={} grid={} jitter={} hud_protect={} \
         hud_sensitivity={} artifact_guard={} linear_light={}{ai}{fps} encoder={} qp={} device={device}",
        s.mode.key(),
        s.max_samples,
        s.weighting.key(),
        s.blur_amount,
        s.flow_quality.key(),
        s.grid,
        s.jitter,
        s.hud_protect,
        s.hud_sensitivity,
        s.artifact_guard,
        s.linear_light,
        s.codec.nvenc_encoder(),
        s.qp
    )
}

/// " (0:31 to 0:52)" for a part of the clip.
pub fn part_text(probe: &ProbeInfo) -> String {
    probe.cut.map_or_else(String::new, |c| {
        format!(" (only {:.2} s to {:.2} s)", c.start, c.end)
    })
}

fn render_native(
    engine: &dyn NativeRenderer,
    req: &JobRequest<'_>,
    tools: ToolPaths<'_>,
    probe: &ProbeInfo,
    intermediate: &Path,
    events: &mut dyn FnMut(Event),
) -> std::result::Result<(), String> {
    let job = NativeJob {
        input: req.input,
        intermediate,
        probe,
        settings: req.settings,
        ffmpeg: tools.ffmpeg,
    };
    let events = RefCell::new(events);
    let duration = probe.duration;
    let mut progress = |fraction: f64, processed: f64, speed: Option<f64>| {
        let speed = speed.filter(|v| *v > 0.0);
        let eta_secs = speed.map(|v| (duration - processed).max(0.0) / v);
        (events.borrow_mut())(Event::Progress(Progress {
            stage: Stage::Rendering,
            fraction: fraction.clamp(0.0, 1.0),
            processed_secs: processed,
            speed,
            eta_secs,
        }));
    };
    let name = req
        .input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    // The children's last stderr lines go into the error message, as for a Classic render.
    let mut tail: VecDeque<String> = VecDeque::new();
    let mut log = |line: &str| {
        let line = line.trim_end();
        if line.is_empty() {
            return;
        }
        let level = native_log_level(line);
        let line = match level {
            LogLevel::Ffmpeg => {
                if tail.len() == STDERR_TAIL {
                    tail.pop_front();
                }
                tail.push_back(line.to_string());
                line.to_string()
            }
            LogLevel::Notice => format!("{name}: {line}"),
            _ => line.to_string(),
        };
        (events.borrow_mut())(Event::Log { level, line });
    };
    let result = engine.render(&job, req.cancel, &mut progress, &mut log);
    result.map_err(|e| {
        if tail.is_empty() || req.cancel.is_cancelled() {
            e
        } else {
            let lines: Vec<String> = tail.into_iter().collect();
            format!("{e}\n{}", lines.join("\n"))
        }
    })
}

// ---------------------------------------------------------------------------- progress

/// `key=value` lines of ffmpeg's `-progress` output (Python `parse_progress`): each line is
/// stripped and split at its first `=`; later keys replace earlier ones.
pub fn parse_progress<'a>(lines: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    for raw in lines {
        if let Some((key, value)) = raw.trim().split_once('=') {
            values.insert(key.to_string(), value.to_string());
        }
    }
    values
}

/// Seconds of output written (Python `progress_seconds`): `out_time_us`, else the
/// `out_time` timecode, else 0. Never negative.
///
/// One deliberate difference: an `out_time_us` like `--5` passed Python's digit check and
/// then raised; here it is treated as unusable and `out_time` is read instead.
pub fn progress_seconds(values: &BTreeMap<String, String>) -> f64 {
    let us = values.get("out_time_us").map_or("", String::as_str);
    let digits = us.trim_start_matches('-');
    if !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = us.parse::<i128>()
    {
        return (n as f64 / 1_000_000.0).max(0.0);
    }
    let value = values.get("out_time").map_or("0", String::as_str);
    let parts: Vec<&str> = value.split(':').collect();
    let [h, m, sec] = parts.as_slice() else {
        return 0.0;
    };
    match (py::int_str(h), py::int_str(m), py::float_str(sec)) {
        (Some(h), Some(m), Some(sec)) => {
            let total = (h * 3600 + m * 60) as f64 + sec;
            // Python's max(0.0, nan) is 0.0.
            if total > 0.0 { total } else { 0.0 }
        }
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------- processes

enum Pipe {
    Out(String),
    Err(String),
    OutEnd,
    ErrEnd,
}

/// Reads `pipe` line by line on its own thread (Python's universal newlines: `\n`, `\r`
/// and `\r\n` all end a line; invalid UTF-8 is replaced).
fn spawn_reader(
    pipe: Option<impl Read + Send + 'static>,
    tx: mpsc::Sender<Pipe>,
    line: fn(String) -> Pipe,
    end: Pipe,
) {
    let _ = thread::Builder::new()
        .name("fmb-pipe".into())
        .spawn(move || {
            if let Some(mut pipe) = pipe {
                let mut buf = [0u8; 8192];
                let mut pending: Vec<u8> = Vec::new();
                loop {
                    match pipe.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            for &b in &buf[..n] {
                                if b == b'\n' || b == b'\r' {
                                    let text = String::from_utf8_lossy(&pending).into_owned();
                                    pending.clear();
                                    if tx.send(line(text)).is_err() {
                                        return;
                                    }
                                } else {
                                    pending.push(b);
                                }
                            }
                        }
                    }
                }
                if !pending.is_empty() {
                    let _ = tx.send(line(String::from_utf8_lossy(&pending).into_owned()));
                }
            }
            let _ = tx.send(end);
        });
}

/// Python `_stop_process`: `q` on stdin and 2 s to finish the file, then terminate, then
/// kill, each followed by a 2 s wait. (On Windows terminate and kill are the same call.)
fn stop_process(child: &tools::Child, stdin: &mut Option<impl Write>) {
    if matches!(child.wait_timeout(Duration::ZERO), Ok(Some(_))) {
        return;
    }
    let wrote = stdin
        .as_mut()
        .is_some_and(|w| w.write_all(b"q\n").and_then(|()| w.flush()).is_ok());
    if wrote && matches!(child.wait_timeout(STOP_STEP), Ok(Some(_))) {
        return;
    }
    for _ in 0..2 {
        if matches!(child.wait_timeout(Duration::ZERO), Ok(Some(_))) {
            return;
        }
        let _ = child.kill();
        if matches!(child.wait_timeout(STOP_STEP), Ok(Some(_))) {
            return;
        }
    }
}

/// Python `_run_process` + `_read_progress` + `_read_stderr`: runs one ffmpeg, turns its
/// `-progress pipe:1` output into [`Event::Progress`], forwards stderr lines as
/// [`LogLevel::Ffmpeg`] logs (keeping the last [`STDERR_TAIL`]), and stops it gracefully when
/// the call says so.
pub(crate) fn run_process(
    call: &ProcessCall<'_>,
    events: &mut dyn FnMut(Event),
) -> io::Result<ProcessResult> {
    events(Event::Log {
        level: LogLevel::Info,
        line: command_text(call.program, call.args),
    });
    let mut cmd = tools::command(call.program, call.low_priority);
    cmd.args(call.args).stdin_piped();
    let child = cmd.spawn()?;
    let mut stdin = child.take_stdin();
    let (tx, rx) = mpsc::channel();
    spawn_reader(child.take_stdout(), tx.clone(), Pipe::Out, Pipe::OutEnd);
    spawn_reader(child.take_stderr(), tx, Pipe::Err, Pipe::ErrEnd);

    let mut tail: VecDeque<String> = VecDeque::new();
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let (mut out_open, mut err_open) = (true, true);
    let mut stopped = false;
    let mut on_line = |msg: Pipe, stopped: bool, events: &mut dyn FnMut(Event)| match msg {
        Pipe::Out(raw) => {
            // Python stops reading progress once it decided to stop the process.
            if stopped {
                return;
            }
            let Some((key, value)) = raw.trim().split_once('=') else {
                return;
            };
            values.insert(key.to_string(), value.to_string());
            if key == "progress" {
                let seconds = progress_seconds(&values);
                let duration = call.duration;
                let fraction = if duration != 0.0 {
                    (seconds / duration).min(0.999)
                } else {
                    0.0
                };
                let speed = values
                    .get("speed")
                    .map_or("0x", String::as_str)
                    .trim_end_matches('x');
                let speed = py::float_str(speed).unwrap_or(0.0);
                let eta_secs = (speed > 0.0).then(|| (duration - seconds).max(0.0) / speed);
                events(Event::Progress(Progress {
                    stage: call.stage,
                    fraction,
                    processed_secs: seconds,
                    speed: (speed > 0.0).then_some(speed),
                    eta_secs,
                }));
                values.clear();
            }
        }
        Pipe::Err(raw) => {
            let line = raw.trim_end();
            if !line.is_empty() {
                if tail.len() == STDERR_TAIL {
                    tail.pop_front();
                }
                tail.push_back(line.to_string());
                events(Event::Log {
                    level: LogLevel::Ffmpeg,
                    line: line.to_string(),
                });
            }
        }
        Pipe::OutEnd | Pipe::ErrEnd => {}
    };

    if call.should_stop() {
        stop_process(&child, &mut stdin);
        stopped = true;
    }
    // The exit is polled on every turn, not only after stdout ended: a pipe write end that
    // leaked into another process (one started by std::process::Command while this child was
    // being created inherits it) would otherwise keep the job waiting after ffmpeg exited.
    let status = loop {
        if out_open || err_open {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Pipe::OutEnd) => out_open = false,
                Ok(Pipe::ErrEnd) => err_open = false,
                Ok(msg) => on_line(msg, stopped, events),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => (out_open, err_open) = (false, false),
            }
        }
        if !stopped && call.should_stop() {
            stop_process(&child, &mut stdin);
            stopped = true;
        }
        let wait = if out_open || err_open {
            Duration::ZERO
        } else {
            Duration::from_millis(50)
        };
        if let Some(status) = child.wait_timeout(wait)? {
            break status;
        }
    };
    // What the pipes still hold is read for up to 2 s after the exit (Python joins the
    // stderr reader for 2 s); the final progress block usually arrives here.
    let deadline = Instant::now() + STOP_STEP;
    while out_open || err_open {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(Pipe::OutEnd) => out_open = false,
            Ok(Pipe::ErrEnd) => err_open = false,
            Ok(msg) => on_line(msg, stopped, events),
            Err(_) => break,
        }
    }
    drop(stdin);
    Ok(ProcessResult {
        code: tools::exit_code(status),
        stderr_tail: tail.into(),
        stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rational::Rational;
    use std::sync::Mutex;

    fn probe() -> ProbeInfo {
        ProbeInfo {
            width: 320,
            height: 180,
            fps: Rational::from_int(30),
            duration: 10.0,
            codec: "h264".into(),
            audio_codec: None,
            pixel_format: None,
            video_stream_index: None,
            start_time: 0.0,
            size_bytes: 5,
            ..Default::default()
        }
    }

    fn tools() -> ToolPaths<'static> {
        ToolPaths {
            ffmpeg: Path::new("ffmpeg.exe"),
            ffprobe: Path::new("ffprobe.exe"),
        }
    }

    struct Case {
        dir: tempfile::TempDir,
        source: PathBuf,
        settings: Settings,
        cancel: CancelToken,
        probe: ProbeInfo,
    }

    impl Case {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let source = dir.path().join("video.mp4");
            std::fs::write(&source, b"input").unwrap();
            Case {
                dir,
                source,
                settings: Settings::default(),
                cancel: CancelToken::new(),
                probe: probe(),
            }
        }

        fn run(&self, remux_partial: bool, runner: &mut Runner<'_>) -> (Outcome, Vec<Event>) {
            let req = JobRequest {
                input: &self.source,
                settings: &self.settings,
                cancel: &self.cancel,
                remux_partial_on_cancel: remux_partial,
                native: None,
                probe: Some(&self.probe),
            };
            let mut events = Vec::new();
            let outcome = run_job_inner(&req, tools(), &mut |e| events.push(e), runner);
            (outcome, events)
        }

        fn files(&self) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(self.dir.path())
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    fn ok(code: i64) -> io::Result<ProcessResult> {
        Ok(ProcessResult {
            code,
            stderr_tail: Vec::new(),
            stopped: false,
        })
    }

    fn write_last(call: &ProcessCall<'_>, bytes: &[u8]) {
        std::fs::write(call.args.last().unwrap(), bytes).unwrap();
    }

    #[test]
    fn cancel_token_is_shared() {
        let a = CancelToken::new();
        let b = a.clone();
        assert!(!b.is_cancelled());
        a.cancel();
        assert!(b.is_cancelled() && !b.is_stopping());
        let c = CancelToken::new();
        c.stop();
        assert!(c.is_cancelled() && c.is_stopping());
    }

    #[test]
    fn native_engine_without_renderer_fails() {
        let settings = Settings {
            engine: Engine::Native,
            ..Settings::default()
        };
        let cancel = CancelToken::new();
        let req = JobRequest {
            input: Path::new("clip.mp4"),
            settings: &settings,
            cancel: &cancel,
            remux_partial_on_cancel: true,
            native: None,
            probe: None,
        };
        let outcome = run_job(&req, &mut |_| {});
        assert_eq!(
            outcome,
            Outcome::Failed {
                error: NO_NATIVE.into(),
                output: None
            }
        );
    }

    #[test]
    fn missing_input_fails() {
        let case = Case::new();
        std::fs::remove_file(&case.source).unwrap();
        let (outcome, _) = case.run(true, &mut |_, _| ok(0));
        assert_eq!(
            outcome,
            Outcome::Failed {
                error: "Input file no longer exists".into(),
                output: None
            }
        );
    }

    /// Python test_render_launch_failure_removes_reserved_intermediate.
    #[test]
    fn render_launch_failure_removes_reserved_intermediate() {
        let case = Case::new();
        let (outcome, events) = case.run(true, &mut |_, _| {
            Err(io::Error::other("Could not start FFmpeg"))
        });
        assert!(
            matches!(outcome, Outcome::Failed { ref error, output: None } if error == "Could not start FFmpeg")
        );
        assert_eq!(case.files(), ["video.mp4"]);
        assert!(events.iter().any(|e| matches!(e, Event::Log { level: LogLevel::Error, line } if line == "video.mp4: Could not start FFmpeg")));
    }

    /// Python test_failed_remux_exposes_intermediate_and_cleans_partial_mp4.
    #[test]
    fn failed_remux_exposes_intermediate_and_cleans_partial_mp4() {
        for launch_error in [false, true] {
            let case = Case::new();
            let (outcome, _) = case.run(true, &mut |call, _| {
                write_last(call, b"video");
                match call.stage {
                    Stage::Remuxing if launch_error => {
                        Err(io::Error::other("Could not start remux"))
                    }
                    Stage::Remuxing => ok(1),
                    _ => ok(0),
                }
            });
            let Outcome::Failed {
                error,
                output: Some(kept),
            } = outcome
            else {
                panic!("expected a failure with the intermediate, got {outcome:?}");
            };
            assert!(
                kept.is_file() && kept.extension().unwrap() == "ts",
                "{kept:?}"
            );
            assert!(
                error.starts_with("MP4 remux failed; valid intermediate kept at "),
                "{error}"
            );
            if launch_error {
                assert!(error.ends_with(": Could not start remux"), "{error}");
            } else {
                assert!(error.ends_with("(exit code 1)"), "{error}");
            }
            assert_eq!(
                case.files().iter().filter(|f| f.ends_with(".mp4")).count(),
                1,
                "{:?}",
                case.files()
            );
        }
    }

    /// Python test_cancelled_render_is_remuxed_and_kept.
    #[test]
    fn cancelled_render_is_remuxed_and_kept() {
        let case = Case::new();
        let calls = Mutex::new(Vec::new());
        let (outcome, _) = case.run(true, &mut |call, _| {
            calls.lock().unwrap().push((call.stage, call.honor_cancel));
            write_last(call, b"partial video");
            if call.stage == Stage::Rendering {
                case.cancel.cancel();
            }
            ok(0)
        });
        assert_eq!(
            *calls.lock().unwrap(),
            [(Stage::Rendering, true), (Stage::Remuxing, false)]
        );
        let Outcome::Cancelled {
            output: Some(out),
            message,
        } = outcome
        else {
            panic!("{outcome:?}")
        };
        assert!(out.is_file() && out.extension().unwrap() == "mp4");
        assert!(message.contains("output saved"), "{message}");
        assert_eq!(
            case.files().len(),
            2,
            "the temp intermediate was removed: {:?}",
            case.files()
        );
    }

    /// Stopping the queue keeps the usable intermediate and never remuxes it.
    #[test]
    fn stop_keeps_the_intermediate_without_remuxing() {
        for (remux_partial, stop) in [(false, false), (true, true)] {
            let case = Case::new();
            let mut stages = Vec::new();
            let (outcome, _) = case.run(remux_partial, &mut |call, _| {
                stages.push(call.stage);
                write_last(call, b"partial");
                if stop {
                    case.cancel.stop()
                } else {
                    case.cancel.cancel()
                }
                ok(1)
            });
            assert_eq!(stages, [Stage::Rendering]);
            let Outcome::Cancelled {
                output: Some(out), ..
            } = outcome
            else {
                panic!("{outcome:?}")
            };
            assert!(out.to_string_lossy().ends_with(".temp.ts") && out.is_file());
        }
    }

    /// A cancel that arrives during the remux removes the partial MP4 and keeps the render.
    #[test]
    fn cancel_during_remux_keeps_the_intermediate() {
        let case = Case::new();
        let (outcome, _) = case.run(true, &mut |call, _| {
            write_last(call, b"data");
            if call.stage == Stage::Remuxing {
                assert!(call.honor_cancel);
                case.cancel.cancel();
                return ok(1);
            }
            ok(0)
        });
        let Outcome::Cancelled {
            output: Some(out),
            message,
        } = outcome
        else {
            panic!("{outcome:?}")
        };
        assert!(out.to_string_lossy().ends_with(".temp.ts"));
        assert_eq!(
            message,
            format!("Cancelled; output saved at {}", out.display())
        );
        assert!(
            !case
                .files()
                .iter()
                .any(|f| f.contains("_FRUC") && f.ends_with(".mp4"))
        );
    }

    #[test]
    fn render_failures_and_empty_outputs() {
        // Non-zero exit: the intermediate goes, the stderr tail is part of the message.
        let case = Case::new();
        let (outcome, _) = case.run(true, &mut |_, _| {
            Ok(ProcessResult {
                code: 3,
                stderr_tail: vec!["Device lost".into()],
                stopped: false,
            })
        });
        assert_eq!(
            outcome,
            Outcome::Failed {
                error: "FFmpeg render failed with exit code 3\nDevice lost".into(),
                output: None
            }
        );
        assert_eq!(case.files(), ["video.mp4"]);
        // Exit 0 without output.
        let case = Case::new();
        let (outcome, _) = case.run(true, &mut |_, _| ok(0));
        assert_eq!(
            outcome,
            Outcome::Failed {
                error: "FFmpeg completed without producing an output file".into(),
                output: None
            }
        );
        assert_eq!(case.files(), ["video.mp4"]);
        // Cancelled before anything was written.
        let case = Case::new();
        let (outcome, _) = case.run(true, &mut |_, _| {
            case.cancel.cancel();
            ok(1)
        });
        assert_eq!(
            outcome,
            Outcome::Cancelled {
                output: None,
                message: "Cancelled by user".into()
            }
        );
        assert_eq!(case.files(), ["video.mp4"]);
        // The remux exits 0 but writes nothing.
        let case = Case::new();
        let (outcome, _) = case.run(true, &mut |call, _| {
            if call.stage == Stage::Rendering {
                write_last(call, b"data");
            }
            ok(0)
        });
        let Outcome::Failed {
            error,
            output: Some(_),
        } = outcome
        else {
            panic!("{outcome:?}")
        };
        assert!(error.starts_with("MP4 remux produced no file; valid intermediate kept at "));
    }

    #[test]
    fn success_paths_and_events() {
        let mut case = Case::new();
        case.settings.keep_intermediate = true;
        let (outcome, events) = case.run(true, &mut |call, _| {
            write_last(call, b"data");
            ok(0)
        });
        let Outcome::Done(result) = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(result.output.extension().unwrap(), "mp4");
        assert_eq!(result.size_bytes, 4);
        assert!(
            case.files().iter().any(|f| f.ends_with("fps.ts")),
            "{:?}",
            case.files()
        );
        let stages: Vec<Stage> = events
            .iter()
            .filter_map(|e| match e {
                Event::Stage(s) => Some(*s),
                _ => None,
            })
            .collect();
        assert_eq!(stages, [Stage::Probing, Stage::Rendering, Stage::Remuxing]);
        let Some(Event::Command { command, filter }) =
            events.iter().find(|e| matches!(e, Event::Command { .. }))
        else {
            panic!()
        };
        assert!(command.starts_with("ffmpeg.exe -y -benchmark"), "{command}");
        assert!(filter.starts_with("fruc_vulkan="));

        // No MP4: the intermediate is the output, with its final name.
        let mut case = Case::new();
        case.settings.auto_mp4 = false;
        let (outcome, _) = case.run(true, &mut |call, _| {
            assert_eq!(call.stage, Stage::Rendering);
            write_last(call, b"data");
            ok(0)
        });
        let Outcome::Done(result) = outcome else {
            panic!("{outcome:?}")
        };
        assert!(
            result
                .output
                .to_string_lossy()
                .ends_with("_FRUC4x_blur_30fps.ts")
        );
    }

    #[test]
    fn progress_values() {
        let v = parse_progress([
            "out_time_us=2500000",
            "speed=1.5x",
            "progress=continue",
            "junk",
        ]);
        assert_eq!(progress_seconds(&v), 2.5);
        let v = parse_progress(["out_time=01:02:03.500000"]);
        assert_eq!(progress_seconds(&v), 3723.5);
        let v = parse_progress(["out_time_us=--5", "out_time=00:00:02"]);
        assert_eq!(progress_seconds(&v), 2.0);
        assert_eq!(progress_seconds(&parse_progress(["out_time=N/A"])), 0.0);
    }

    #[test]
    fn native_texts_name_the_engine_and_every_setting_it_uses() {
        let s = Settings {
            engine: Engine::Native,
            codec: crate::Codec::Hevc,
            ..Settings::default()
        };
        assert_eq!(
            native_command_text(Path::new("in.mp4"), Path::new("out.temp.ts")),
            "flow-blur engine: in.mp4 -> out.temp.ts"
        );
        assert_eq!(
            native_settings_text(&s),
            "mode=balanced max_samples=32 weighting=box shutter=1 flow_quality=fast grid=4 jitter=true \
             hud_protect=true hud_sensitivity=0.5 artifact_guard=true linear_light=false \
             encoder=hevc_nvenc qp=28 device=auto"
        );
        let forced = Settings {
            device_index: 2,
            ..s
        };
        assert!(native_settings_text(&forced).ends_with(" device=2"));
        let ai = Settings {
            ai_masking: true,
            ..forced
        };
        assert!(native_settings_text(&ai).contains(" linear_light=false ai_masking=true encoder="));
    }

    struct FakeNative(std::result::Result<(), String>);

    impl NativeRenderer for FakeNative {
        fn support(&self, _: u32) -> std::result::Result<(), String> {
            Ok(())
        }
        fn render(
            &self,
            job: &NativeJob<'_>,
            _cancel: &CancelToken,
            progress: &mut dyn FnMut(f64, f64, Option<f64>),
            log: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            progress(0.5, 5.0, Some(2.0));
            log("native says hi");
            if self.0.is_ok() {
                std::fs::write(job.intermediate, b"native").unwrap();
            }
            self.0.clone()
        }
    }

    #[test]
    fn native_engine_shares_naming_remux_and_clean_up() {
        let mut case = Case::new();
        case.settings.engine = Engine::Native;
        for result in [Ok(()), Err("GPU fell over".to_string())] {
            let native = FakeNative(result.clone());
            let req = JobRequest {
                input: &case.source,
                settings: &case.settings,
                cancel: &case.cancel,
                remux_partial_on_cancel: true,
                native: Some(&native),
                probe: Some(&case.probe),
            };
            let mut events = Vec::new();
            let outcome = run_job_inner(&req, tools(), &mut |e| events.push(e), &mut |call, _| {
                assert_eq!(call.stage, Stage::Remuxing);
                write_last(call, b"mp4");
                ok(0)
            });
            match result {
                Ok(()) => {
                    let Outcome::Done(r) = outcome else {
                        panic!("{outcome:?}")
                    };
                    assert!(
                        r.output
                            .to_string_lossy()
                            .ends_with("video_flowblur_30fps.mp4")
                    );
                    assert!(
                        events
                            .iter()
                            .any(|e| matches!(e, Event::Progress(p) if p.eta_secs == Some(2.5)))
                    );
                }
                Err(e) => assert_eq!(
                    outcome,
                    Outcome::Failed {
                        error: e,
                        output: None
                    }
                ),
            }
        }
        assert_eq!(case.files().len(), 2, "{:?}", case.files());
    }

    /// The engine's lines reach the log with their level (children's stderr as Ffmpeg,
    /// notes as Notice with the file name), and a failure carries the children's last lines.
    struct LoggingNative;

    impl NativeRenderer for LoggingNative {
        fn support(&self, _: u32) -> std::result::Result<(), String> {
            Ok(())
        }
        fn render(
            &self,
            _job: &NativeJob<'_>,
            _cancel: &CancelToken,
            _progress: &mut dyn FnMut(f64, f64, Option<f64>),
            log: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            log("notice: HDR input (smpte2084 / bt2020 / bt2020nc): tone-mapped to SDR");
            log("decoder: [hevc @ 0x1] something odd");
            log("encoder: [h264_nvenc @ 0x2] OpenEncodeSessionEx failed");
            log("output 60/1 fps from 120/1 fps");
            Err("Flow blur failed: encoder pipe failed".into())
        }
    }

    #[test]
    fn native_log_lines_keep_their_level_and_feed_the_error() {
        let mut case = Case::new();
        case.settings.engine = Engine::Native;
        let req = JobRequest {
            input: &case.source,
            settings: &case.settings,
            cancel: &case.cancel,
            remux_partial_on_cancel: true,
            native: Some(&LoggingNative),
            probe: Some(&case.probe),
        };
        let mut events = Vec::new();
        let outcome = run_job_inner(&req, tools(), &mut |e| events.push(e), &mut |_, _| ok(0));
        let logs: Vec<(LogLevel, String)> = events
            .iter()
            .filter_map(|e| match e {
                Event::Log { level, line } => Some((*level, line.clone())),
                _ => None,
            })
            .collect();
        assert!(
            logs.contains(&(
                LogLevel::Notice,
                "video.mp4: notice: HDR input (smpte2084 / bt2020 / bt2020nc): tone-mapped to SDR"
                    .into()
            ))
        );
        assert!(logs.contains(&(
            LogLevel::Ffmpeg,
            "decoder: [hevc @ 0x1] something odd".into()
        )));
        assert!(logs.contains(&(LogLevel::Info, "output 60/1 fps from 120/1 fps".into())));
        let Outcome::Failed { error, .. } = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(
            error,
            "Flow blur failed: encoder pipe failed\ndecoder: [hevc @ 0x1] something odd\n\
             encoder: [h264_nvenc @ 0x2] OpenEncodeSessionEx failed"
        );
    }
}
