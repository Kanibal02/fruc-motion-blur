//! `fmb`: render files and folders from the command line (see docs/DESIGN.md section 5).
//!
//! Examples:
//!     fmb clip.mp4
//!     fmb a.mp4 b.mkv -m 8 --codec hevc --qp 24
//!     fmb folder\ -j 2 -o out\ --dry-run
//!
//! Exit codes: 0 every file succeeded, 1 a file failed (or an input was not found), 2 usage
//! error, nothing to do or the engine cannot run here, 130 cancelled with Ctrl+C.
//!
//! Ctrl+C (or Ctrl+Break) ends the renders in progress and keeps what was rendered so far
//! (remuxed to MP4 as usual); files not started yet are skipped. A second Ctrl+C also stops
//! a remux that is running and leaves the partial intermediate as it is.

mod args;
mod collect;

use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use fmb_core::{
    CancelToken, Capabilities, Engine, Event, JobRequest, LogLevel, NativeRenderer, Outcome,
    ProbeInfo, Settings, Stage, build_remux_command_for, build_render_command,
    classic_support_error, command_text, detect_capabilities, ffmpeg_available, ffmpeg_path,
    fmt_dur, fmt_size, fps_filename_text, hold_cli_render_marker, hold_running_marker,
    native_command_text, native_settings_text, output_rate, output_rate_text, plan_output_paths,
    prewarm_tools, probe, run_job,
};

use crate::args::Cli;

const EXIT_FAILED: u8 = 1;
const EXIT_USAGE: u8 = 2;
const EXIT_CANCELLED: u8 = 130;

/// Test hook: interrupt as Ctrl+C would, this many milliseconds after the first render
/// reported progress. Read only by debug builds (the integration tests), never by release.
#[cfg_attr(not(debug_assertions), allow(dead_code))]
const CANCEL_AFTER_ENV: &str = "FMB_TEST_CANCEL_AFTER_MS";

const NO_FFMPEG: &str = "FFmpeg was not found in ffmpeg/bin or PATH";

// Rust writes to a Windows console with WriteConsoleW, so non-ASCII file names show
// correctly. Write errors (closed pipe) are ignored rather than panicking like println!.
fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn warn(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

fn usage_exit(msg: &str) -> ExitCode {
    warn(msg);
    ExitCode::from(EXIT_USAGE)
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.to_string_lossy().into_owned(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// The blur plan of `s` (the app's Blur plan column, plus the blur amount when not 100%).
fn plan_summary(s: &Settings) -> String {
    let codec = format!("{} QP {}", s.codec.label(), s.qp);
    let blur = format!("{:.0}% blur", s.blur_amount * 100.0);
    match s.engine {
        Engine::Fruc if s.blur_amount == 1.0 => {
            format!(
                "{}\u{d7} \u{b7} {} \u{b7} {codec}",
                s.multiplier,
                s.mixer.label()
            )
        }
        Engine::Fruc => format!(
            "{}\u{d7} \u{b7} {} \u{b7} {blur} \u{b7} {codec}",
            s.multiplier,
            s.mixer.label()
        ),
        Engine::Native => format!(
            "Flow blur \u{b7} {} samples \u{b7} {blur} \u{b7} {codec}",
            s.max_samples
        ),
    }
}

/// [`plan_summary`] for one clip, plus `" → 60 fps"` when its output rate is reduced.
fn plan_for(s: &Settings, info: &ProbeInfo) -> String {
    let out = output_rate(info, s);
    if out == info.fps {
        plan_summary(s)
    } else {
        format!(
            "{} \u{2192} {} fps",
            plan_summary(s),
            fps_filename_text(out)
        )
    }
}

/// Why the chosen engine cannot run. `native` is the flow-blur renderer of this build;
/// without one core refuses the engine with its own message before touching any file.
fn engine_unavailable(s: &Settings, native: Option<&dyn NativeRenderer>) -> Option<String> {
    if s.engine != Engine::Native {
        return None;
    }
    if let Some(n) = native {
        return n
            .support(s.device_index)
            .err()
            .map(|e| format!("Flow blur cannot run here: {e}"));
    }
    let token = CancelToken::new();
    let req = JobRequest {
        input: Path::new(""),
        settings: s,
        cancel: &token,
        remux_partial_on_cancel: true,
        native: None,
        probe: None,
    };
    match run_job(&req, &mut |_| {}) {
        Outcome::Failed { error, .. } => Some(error),
        _ => None,
    }
}

/// What the Classic engine lacks for `s` on this machine (the queue's NotReady texts).
fn classic_problem(caps: &Capabilities, s: &Settings) -> Option<String> {
    let missing = caps.missing();
    if !missing.is_empty() {
        return Some(format!("Missing: {}", missing.join(", ")));
    }
    if caps.mixers.is_empty() {
        return Some("Missing: frame mixer".into());
    }
    if !caps.codecs.contains(&s.codec) {
        return Some(format!(
            "{} encoding is not supported by this Vulkan device",
            s.codec.label()
        ));
    }
    if !caps.mixers.contains(&s.mixer) {
        return Some(format!(
            "the {} frame mixer is not supported by this ffmpeg build",
            s.mixer.key()
        ));
    }
    None
}

fn list<T>(items: &[T], key: impl Fn(&T) -> &'static str) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items.iter().map(key).collect::<Vec<_>>().join(", ")
    }
}

fn print_caps(device: u32) -> ExitCode {
    if !ffmpeg_available() {
        return usage_exit(NO_FFMPEG);
    }
    let caps = detect_capabilities(device);
    let yes = |b: bool| if b { "yes" } else { "no" };
    say(&format!("ffmpeg:        {}", ffmpeg_path().display()));
    say(&format!("version:       {}", caps.version));
    say(&format!("device:        {device}"));
    say(&format!("vulkan device: {}", yes(caps.vulkan_device)));
    say(&format!("fruc_vulkan:   {}", yes(caps.fruc_vulkan)));
    say(&format!("libplacebo:    {}", yes(caps.libplacebo)));
    say(&format!(
        "codecs:        {}",
        list(&caps.codecs, |c| c.key())
    ));
    say(&format!(
        "mixers:        {}",
        list(&caps.mixers, |m| m.key())
    ));
    say(&format!(
        "nvenc:         {}",
        list(&caps.nvenc, |c| c.key())
    ));
    match fmb_flow::renderer().support(device) {
        Ok(()) => say("flow blur:     available"),
        Err(e) => say(&format!("flow blur:     not available: {e}")),
    }
    let missing = caps.missing();
    if caps.ready() {
        say("classic engine: ready");
        ExitCode::SUCCESS
    } else {
        let what = if missing.is_empty() {
            "frame mixer".to_string()
        } else {
            missing.join(", ")
        };
        say(&format!("classic engine: missing {what}"));
        ExitCode::from(EXIT_FAILED)
    }
}

/// State shared by the worker threads.
struct Run<'a> {
    settings: &'a Settings,
    part: fmb_core::Part,
    token: &'a CancelToken,
    /// Capabilities, detected once (in the background from the start).
    caps: &'a OnceLock<Capabilities>,
    /// The flow-blur renderer, used when the engine is Flow blur.
    native: Option<Arc<dyn NativeRenderer>>,
    /// Set when the engine turned out not to work here; the run stops.
    engine_problem: Mutex<Option<String>>,
    /// Held while printing so each line stays whole.
    print: Mutex<()>,
    done: AtomicUsize,
    failed: AtomicUsize,
    cancelled: AtomicUsize,
    /// Test hook ([`CANCEL_AFTER_ENV`]): interrupt this long after the first render progress.
    test_cancel: Option<(u64, Interrupt)>,
    test_cancel_armed: std::sync::Once,
}

/// What Ctrl+C does.
type Interrupt = std::sync::Arc<dyn Fn() + Send + Sync>;

impl Run<'_> {
    fn lock(&self) -> MutexGuard<'_, ()> {
        self.print.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn line(&self, text: &str) {
        let _guard = self.lock();
        say(text);
    }

    fn fail(&self, name: &str, error: &str) {
        self.failed.fetch_add(1, Ordering::SeqCst);
        let mut lines = error.lines();
        let first = lines.next().unwrap_or_default();
        let _guard = self.lock();
        warn(&format!("  {name}: FAILED - {first}"));
        for more in lines {
            warn(&format!("    {more}"));
        }
    }

    fn arm_test_cancel(&self) {
        let Some((ms, interrupt)) = &self.test_cancel else {
            return;
        };
        self.test_cancel_armed.call_once(|| {
            let (ms, interrupt) = (*ms, interrupt.clone());
            let _ = thread::Builder::new()
                .name("fmb-test-cancel".into())
                .spawn(move || {
                    thread::sleep(Duration::from_millis(ms));
                    interrupt();
                });
        });
    }

    fn capabilities(&self) -> &Capabilities {
        self.caps
            .get_or_init(|| detect_capabilities(self.settings.device_index))
    }

    fn process(&self, path: &Path) {
        let name = file_name(path);
        let info = match probe(path) {
            Ok(info) => info.part(self.part),
            Err(e) => return self.fail(&name, &e.to_string()),
        };
        self.line(&format!(
            "{name}: {}  ->  {}",
            info.details(),
            plan_for(self.settings, &info)
        ));
        if self.settings.engine == Engine::Fruc
            && let Some(problem) = classic_problem(self.capabilities(), self.settings)
        {
            let mut slot = self
                .engine_problem
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            slot.get_or_insert(problem);
            self.token.stop();
            return;
        }
        if self.token.is_cancelled() {
            return;
        }
        self.render(path, &name, &info);
    }

    fn render(&self, path: &Path, name: &str, info: &ProbeInfo) {
        let req = JobRequest {
            input: path,
            settings: self.settings,
            cancel: self.token,
            remux_partial_on_cancel: true,
            native: self.native.as_deref(),
            probe: Some(info),
        };
        let mut last: Option<Instant> = None;
        let mut stage = Stage::Probing;
        let mut events = |event: Event| match event {
            Event::Stage(s) => {
                stage = s;
                last = None;
            }
            // What the engine did to an unusual input (both engines), on stderr like a warning.
            Event::Log {
                level: LogLevel::Notice,
                line,
            } => {
                let _guard = self.lock();
                warn(&format!("  {line}"));
            }
            Event::Progress(p) => {
                if stage == Stage::Rendering {
                    self.arm_test_cancel();
                }
                // The first update of a stage, then at most one a second.
                if last.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
                    return;
                }
                last = Some(Instant::now());
                let label = match stage {
                    Stage::Remuxing => "remuxing",
                    _ => "rendering",
                };
                let speed = p.speed.map_or_else(String::new, |v| format!("  {v:.2}x"));
                let eta = p
                    .eta_secs
                    .map_or_else(String::new, |v| format!("  {} left", fmt_dur(v)));
                self.line(&format!(
                    "  {name}: {label} {:5.1}%{speed}{eta}",
                    p.fraction * 100.0
                ));
            }
            _ => {}
        };
        match run_job(&req, &mut events) {
            Outcome::Done(r) => {
                self.done.fetch_add(1, Ordering::SeqCst);
                self.line(&format!(
                    "  {name}: done -> {}  {}  {:.1}s  {:.2}x",
                    file_name(&r.output),
                    fmt_size(r.size_bytes),
                    r.elapsed.as_secs_f64(),
                    r.speed
                ));
            }
            Outcome::Cancelled { output, .. } => {
                self.cancelled.fetch_add(1, Ordering::SeqCst);
                match output {
                    Some(out) => self.line(&format!("  {name}: cancelled; kept {}", out.display())),
                    None => self.line(&format!("  {name}: cancelled")),
                }
            }
            Outcome::Failed { error, output } => {
                self.fail(name, &error);
                if let Some(out) = output {
                    self.line(&format!("  {name}: kept {}", out.display()));
                }
            }
        }
    }
}

/// `--dry-run`: the commands each file would run. Returns false if a file could not be read.
fn dry_run(files: &[std::path::PathBuf], s: &Settings, part: fmb_core::Part) -> bool {
    let mut ok = true;
    for path in files {
        let name = file_name(path);
        let info = match probe(path) {
            Ok(info) => info.part(part),
            Err(e) => {
                warn(&format!("  {name}: FAILED - {e}"));
                ok = false;
                continue;
            }
        };
        say(&format!(
            "{name}: {}  ->  {}",
            info.details(),
            plan_for(s, &info)
        ));
        if let Some(problem) = classic_support_error(&info, s) {
            warn(&format!("  {name}: cannot render - {problem}"));
            ok = false;
            continue;
        }
        say(&format!("  rate:   {}", output_rate_text(&info, s)));
        for note in fmb_core::input_notices(&info, s) {
            say(&format!("  {note}"));
        }
        match plan_output_paths(path, &info, s) {
            Ok((intermediate, mp4)) => {
                if s.engine == Engine::Native {
                    // The flow-blur engine runs in-process (its own ffmpeg decode and NVENC
                    // encode children), so there is no single render command to print.
                    say(&format!(
                        "  render: {}",
                        native_command_text(path, &intermediate) + &fmb_core::part_text(&info)
                    ));
                    say(&format!("  engine: {}", native_settings_text(s)));
                    let output = mp4.as_deref().unwrap_or(&intermediate);
                    say(&format!("  output: {}", output.display()));
                } else {
                    let render = build_render_command(path, &intermediate, &info, s);
                    say(&format!(
                        "  render: {}",
                        command_text(ffmpeg_path(), &render)
                    ));
                }
                if let Some(mp4) = mp4 {
                    let remux = build_remux_command_for(&intermediate, &mp4, &info, s);
                    say(&format!(
                        "  remux:  {}",
                        command_text(ffmpeg_path(), &remux)
                    ));
                }
            }
            Err(e) => {
                warn(&format!("  {name}: FAILED - {e}"));
                ok = false;
            }
        }
    }
    ok
}

/// With `--out-dir`, the folder must be usable before any work starts: created now (except
/// in a dry run, which creates nothing) and a folder, not a file.
fn check_output_folder(settings: &Settings, dry_run: bool) -> Result<(), String> {
    if settings.output_same_as_source {
        return Ok(());
    }
    let dir = Path::new(&settings.output_directory);
    let cannot =
        |e: &dyn std::fmt::Display| format!("cannot use output folder {}: {e}", dir.display());
    if dir.exists() && !dir.is_dir() {
        return Err(cannot(&"a file with that name exists"));
    }
    if !dry_run {
        std::fs::create_dir_all(dir).map_err(|e| cannot(&e))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    // Before anything else: this may be the Flow blur worker (fmb_flow's helper process).
    if let Some(code) = fmb_flow::worker_main() {
        return code;
    }
    let cli = Cli::parse();
    if cli.caps {
        let device = cli.settings().device_index;
        return print_caps(device);
    }
    let settings = cli.settings();
    let native = (settings.engine == Engine::Native).then(fmb_flow::renderer);
    if let Some(reason) = engine_unavailable(&settings, native.as_deref()) {
        return usage_exit(&reason);
    }
    if !ffmpeg_available() {
        return usage_exit(NO_FFMPEG);
    }
    let collected = collect::collect(&cli.inputs);
    for p in &collected.missing {
        warn(&format!("not found: {}", p.display()));
    }
    let files = collected.files;
    if files.is_empty() {
        warn("no input files");
        // Only inputs that do not exist: exit code 1 as documented; 2 for empty folders.
        let code = if collected.missing.is_empty() {
            EXIT_USAGE
        } else {
            EXIT_FAILED
        };
        return ExitCode::from(code);
    }
    if let Err(msg) = check_output_folder(&settings, cli.dry_run) {
        return usage_exit(&msg);
    }
    let t0 = Instant::now();

    if cli.dry_run {
        let ok = dry_run(&files, &settings, cli.part());
        return if ok && collected.missing.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(EXIT_FAILED)
        };
    }

    // Lets the uninstaller see that the program is in use.
    hold_running_marker();
    // Lets the app's updater see that a render runs here: a silent update would end it (setup
    // closes fmb.exe and its ffmpeg), so the app waits for it to finish.
    hold_cli_render_marker();
    // Later ffmpeg/ffprobe starts are faster once these exist; made in the background.
    prewarm_tools();

    let token = CancelToken::new();
    let presses = std::sync::Arc::new(AtomicUsize::new(0));
    let interrupt = {
        let token = token.clone();
        let presses = presses.clone();
        move || {
            if presses.fetch_add(1, Ordering::SeqCst) == 0 {
                warn(
                    "cancelling (the part rendered so far is kept; press Ctrl+C again to stop at once)...",
                );
                token.cancel();
            } else {
                token.stop();
            }
        }
    };
    if let Err(e) = ctrlc::set_handler(interrupt.clone()) {
        warn(&format!("warning: Ctrl+C handling unavailable: {e}"));
    }
    let test_cancel = if cfg!(debug_assertions) {
        std::env::var(CANCEL_AFTER_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|ms| (ms, std::sync::Arc::new(interrupt) as Interrupt))
    } else {
        None
    };

    let caps = OnceLock::new();
    let run = Run {
        settings: &settings,
        part: cli.part(),
        token: &token,
        caps: &caps,
        native,
        engine_problem: Mutex::new(None),
        print: Mutex::new(()),
        done: AtomicUsize::new(0),
        failed: AtomicUsize::new(0),
        cancelled: AtomicUsize::new(0),
        test_cancel,
        test_cancel_armed: std::sync::Once::new(),
    };
    let next = AtomicUsize::new(0);
    let worker = || {
        while !token.is_cancelled() {
            let Some(path) = files.get(next.fetch_add(1, Ordering::SeqCst)) else {
                break;
            };
            run.process(path);
        }
    };
    thread::scope(|scope| {
        if settings.engine == Engine::Fruc {
            // The GPU tests take a few seconds; they run while the first files are probed.
            let _ = thread::Builder::new()
                .name("fmb-detect".into())
                .spawn_scoped(scope, || {
                    let _ = run.capabilities();
                });
        }
        let wanted = args::workers(&settings, files.len());
        let spawned = (0..wanted)
            .filter(|_| thread::Builder::new().spawn_scoped(scope, worker).is_ok())
            .count();
        if spawned == 0 {
            worker();
        }
    });

    if let Some(problem) = run
        .engine_problem
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        return usage_exit(&format!("the Classic engine cannot run here: {problem}"));
    }
    let done = run.done.load(Ordering::SeqCst);
    let failed = run.failed.load(Ordering::SeqCst);
    let cancelled = run.cancelled.load(Ordering::SeqCst);
    let skipped = files.len().saturating_sub(done + failed + cancelled);
    let mut summary = format!("{done} done");
    if failed > 0 {
        summary.push_str(&format!(", {failed} failed"));
    }
    if cancelled > 0 {
        summary.push_str(&format!(", {cancelled} cancelled"));
    }
    if skipped > 0 {
        summary.push_str(&format!(", {skipped} not started"));
    }
    let secs = t0.elapsed().as_secs_f64();
    if token.is_cancelled() {
        warn(&format!("cancelled after {secs:.1}s: {summary}"));
        ExitCode::from(EXIT_CANCELLED)
    } else {
        say(&format!("all done in {secs:.1}s: {summary}"));
        if failed > 0 || !collected.missing.is_empty() {
            ExitCode::from(EXIT_FAILED)
        } else {
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmb_core::{Codec, Mixer};

    #[test]
    fn plan_texts() {
        let s = Settings::default();
        assert_eq!(plan_summary(&s), "4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28");
        let s = Settings {
            blur_amount: 1.5,
            codec: Codec::Hevc,
            ..Settings::default()
        };
        assert_eq!(
            plan_summary(&s),
            "4\u{d7} \u{b7} Linear \u{b7} 150% blur \u{b7} H.265 QP 28"
        );
        let s = Settings {
            engine: Engine::Native,
            ..Settings::default()
        };
        assert_eq!(
            plan_summary(&s),
            "Flow blur \u{b7} 32 samples \u{b7} 100% blur \u{b7} H.264 QP 28"
        );
    }

    #[test]
    fn native_engine_is_refused_without_renderer_or_device() {
        let s = Settings {
            engine: Engine::Native,
            ..Settings::default()
        };
        assert_eq!(
            engine_unavailable(&s, None).as_deref(),
            Some("The flow-blur engine is not available in this build")
        );
        assert_eq!(engine_unavailable(&Settings::default(), None), None);
        // A device that does not exist: the flow-blur support check refuses it.
        let missing = Settings {
            device_index: 15,
            ..s
        };
        let flow = fmb_flow::renderer();
        let why = engine_unavailable(&missing, Some(flow.as_ref())).unwrap_or_default();
        assert!(why.starts_with("Flow blur cannot run here: "), "{why}");
    }

    #[test]
    fn classic_problems() {
        let ok = Capabilities {
            version: "ffmpeg version x".into(),
            fruc_vulkan: true,
            libplacebo: true,
            vulkan_device: true,
            codecs: vec![Codec::H264],
            mixers: vec![Mixer::Linear],
            nvenc: vec![],
        };
        let s = Settings::default();
        assert_eq!(classic_problem(&ok, &s), None);
        let hevc = Settings {
            codec: Codec::Hevc,
            ..Settings::default()
        };
        assert_eq!(
            classic_problem(&ok, &hevc).as_deref(),
            Some("H.265 encoding is not supported by this Vulkan device")
        );
        let hermite = Settings {
            mixer: Mixer::Hermite,
            ..Settings::default()
        };
        assert_eq!(
            classic_problem(&ok, &hermite).as_deref(),
            Some("the hermite frame mixer is not supported by this ffmpeg build")
        );
        let none = Capabilities::default();
        assert!(
            classic_problem(&none, &s)
                .unwrap_or_default()
                .starts_with("Missing: fruc_vulkan filter, libplacebo filter")
        );
    }
}
