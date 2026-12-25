//! `run_job` with real child processes: a fake ffmpeg (`tests/support/fake_ffmpeg.rs`)
//! stands in for the real one, so no GPU is needed. Covers what the Python tests did with
//! `subprocess` (progress parsing, handles released) and the cancel/stop paths of
//! `Renderer._stop_process`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fmb_core::{
    CancelToken, Event, JobRequest, LogLevel, Outcome, ProbeInfo, Rational, Settings, Stage,
    ToolPaths, run_job_with,
};

const FAKE: &str = env!("CARGO_BIN_EXE_fmb-fake-ffmpeg");

struct Case {
    dir: tempfile::TempDir,
    source: PathBuf,
    settings: Settings,
    cancel: CancelToken,
}

impl Case {
    fn new(directives: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("clip one.mp4");
        std::fs::write(&source, directives).unwrap();
        Case {
            dir,
            source,
            settings: Settings::default(),
            cancel: CancelToken::new(),
        }
    }

    /// Runs the job; `on_event` may cancel through the token it is given.
    fn run(
        &self,
        program: &Path,
        remux_partial: bool,
        on_event: &mut dyn FnMut(&Event, &CancelToken),
    ) -> (Outcome, Vec<Event>, Duration) {
        let probe = ProbeInfo {
            width: 320,
            height: 180,
            fps: Rational::from_int(30),
            duration: 10.0,
            codec: "h264".into(),
            audio_codec: Some("aac".into()),
            pixel_format: None,
            video_stream_index: Some(0),
            start_time: 0.0,
            size_bytes: 1,
            ..Default::default()
        };
        let req = JobRequest {
            input: &self.source,
            settings: &self.settings,
            cancel: &self.cancel,
            remux_partial_on_cancel: remux_partial,
            native: None,
            probe: Some(&probe),
        };
        let tools = ToolPaths {
            ffmpeg: program,
            ffprobe: program,
        };
        let mut events = Vec::new();
        let t0 = Instant::now();
        let outcome = run_job_with(&req, tools, &mut |e| {
            on_event(&e, &self.cancel);
            events.push(e);
        });
        (outcome, events, t0.elapsed())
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

fn fake() -> &'static Path {
    Path::new(FAKE)
}

fn cancel_on_first_render_progress(stop: bool) -> impl FnMut(&Event, &CancelToken) {
    move |e, cancel| {
        if let Event::Progress(p) = e
            && p.stage == Stage::Rendering
            && !cancel.is_cancelled()
        {
            if stop { cancel.stop() } else { cancel.cancel() }
        }
    }
}

#[test]
fn success_reports_progress_stderr_and_cleans_the_intermediate() {
    let case = Case::new("render.stderr=2\n");
    let (outcome, events, _) = case.run(fake(), true, &mut |_, _| {});
    let Outcome::Done(result) = outcome else {
        panic!("{outcome:?}")
    };
    assert!(
        result
            .output
            .to_string_lossy()
            .ends_with("clip one_FRUC4x_blur_30fps.mp4")
    );
    assert!(result.size_bytes > 0 && result.speed > 0.0);
    assert_eq!(
        case.files(),
        ["clip one.mp4", "clip one_FRUC4x_blur_30fps.mp4"]
    );
    let progress: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Progress(p) if p.stage == Stage::Rendering => Some(p.clone()),
            _ => None,
        })
        .collect();
    // Two progress blocks plus ffmpeg's final "progress=end" block.
    assert_eq!(progress.len(), 3, "{events:?}");
    assert_eq!(progress[2].processed_secs, 2.0);
    assert_eq!(
        (progress[0].fraction, progress[0].processed_secs),
        (0.1, 1.0)
    );
    assert_eq!(
        (progress[0].speed, progress[0].eta_secs),
        (Some(2.0), Some(4.5))
    );
    let ffmpeg_lines: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::Log {
                level: LogLevel::Ffmpeg,
                line,
            } => Some(line.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        ffmpeg_lines.contains(&"fake render stderr 2"),
        "{ffmpeg_lines:?}"
    );
    assert!(
        ffmpeg_lines.contains(&"fake remux stderr 1"),
        "{ffmpeg_lines:?}"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Progress(p) if p.stage == Stage::Remuxing))
    );
}

#[test]
fn failed_render_keeps_the_stderr_tail_and_removes_the_intermediate() {
    let case = Case::new("render.exit=3\nrender.stderr=50\n");
    let (outcome, _, _) = case.run(fake(), true, &mut |_, _| {});
    let Outcome::Failed {
        error,
        output: None,
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    let lines: Vec<&str> = error.lines().collect();
    assert_eq!(lines[0], "FFmpeg render failed with exit code 3");
    assert_eq!(lines.len(), 41, "the last 40 stderr lines: {error}");
    assert_eq!(lines[1], "fake render stderr 11");
    assert_eq!(lines[40], "fake render stderr 50");
    assert_eq!(case.files(), ["clip one.mp4"]);
}

#[test]
fn zero_size_output_is_an_error() {
    let case = Case::new("render.write=empty\n");
    let (outcome, _, _) = case.run(fake(), true, &mut |_, _| {});
    assert_eq!(
        outcome,
        Outcome::Failed {
            error: "FFmpeg completed without producing an output file".into(),
            output: None
        }
    );
    assert_eq!(case.files(), ["clip one.mp4"]);
}

#[test]
fn failed_remux_keeps_the_intermediate() {
    let case = Case::new("remux.exit=1\n");
    let (outcome, _, _) = case.run(fake(), true, &mut |_, _| {});
    let Outcome::Failed {
        error,
        output: Some(kept),
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert!(error.ends_with("(exit code 1)"), "{error}");
    assert!(kept.is_file());
    assert_eq!(
        case.files(),
        ["clip one.mp4", "clip one_FRUC4x_blur_30fps.temp.ts"]
    );
}

#[test]
fn missing_ffmpeg_fails_and_leaves_nothing() {
    let case = Case::new("");
    let missing = case.dir.path().join("no-ffmpeg.exe");
    let (outcome, _, _) = case.run(&missing, true, &mut |_, _| {});
    assert!(
        matches!(outcome, Outcome::Failed { output: None, .. }),
        "{outcome:?}"
    );
    assert_eq!(case.files(), ["clip one.mp4"]);
}

/// Skip: `q` stops the render gracefully, the partial file is remuxed and kept.
#[test]
fn skip_stops_with_q_and_remuxes_the_partial_render() {
    let case = Case::new("render.wait=q\nrender.progress=1\n");
    let (outcome, events, took) =
        case.run(fake(), true, &mut cancel_on_first_render_progress(false));
    let Outcome::Cancelled {
        output: Some(out),
        message,
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert!(
        out.to_string_lossy().ends_with(".mp4") && out.is_file(),
        "{out:?}"
    );
    assert_eq!(
        message,
        format!("Cancelled; output saved at {}", out.display())
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log { line, .. } if line == "fake render got q"))
    );
    assert!(took < Duration::from_secs(2), "graceful stop took {took:?}");
    assert_eq!(case.files().len(), 2, "{:?}", case.files());
}

/// Stop: the partial intermediate is kept as it is, no remux runs.
#[test]
fn stop_keeps_the_partial_intermediate_without_remux() {
    let case = Case::new("render.wait=q\nrender.progress=1\n");
    let (outcome, events, _) = case.run(fake(), true, &mut cancel_on_first_render_progress(true));
    let Outcome::Cancelled {
        output: Some(out), ..
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert!(
        out.to_string_lossy().ends_with("_30fps.temp.ts") && out.is_file(),
        "{out:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Stage(Stage::Remuxing)))
    );
    assert_eq!(case.files().len(), 2, "{:?}", case.files());
}

/// An ffmpeg that ignores `q` is terminated after 2 s; what it wrote is still used.
#[test]
fn ignored_q_escalates_to_terminate() {
    let case = Case::new("render.wait=forever\nrender.progress=1\n");
    let (outcome, _, took) = case.run(fake(), true, &mut cancel_on_first_render_progress(false));
    let Outcome::Cancelled {
        output: Some(out), ..
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert!(out.to_string_lossy().ends_with(".mp4"), "{out:?}");
    assert!(
        took >= Duration::from_secs(2) && took < Duration::from_secs(10),
        "{took:?}"
    );
}

/// Cancelled before anything was written: nothing is left behind.
#[test]
fn cancel_before_output_leaves_nothing() {
    let case = Case::new("render.wait=q\nrender.progress=1\nrender.write=none\n");
    let (outcome, _, _) = case.run(fake(), true, &mut cancel_on_first_render_progress(false));
    assert_eq!(
        outcome,
        Outcome::Cancelled {
            output: None,
            message: "Cancelled by user".into()
        }
    );
    assert_eq!(case.files(), ["clip one.mp4"]);
}

/// Skip, then Stop while the partial render is being remuxed: ffmpeg ends the remux on `q`
/// with exit 0 and a valid but shortened MP4. That MP4 is removed and the complete partial
/// intermediate is kept as it is.
#[test]
fn stop_during_remux_of_a_skipped_render_keeps_the_intermediate() {
    let case = Case::new("render.wait=q\nrender.progress=1\nremux.wait=q\nremux.progress=1\n");
    let mut on_event = |e: &Event, cancel: &CancelToken| {
        if let Event::Progress(p) = e {
            match p.stage {
                Stage::Rendering if !cancel.is_cancelled() => cancel.cancel(),
                Stage::Remuxing if !cancel.is_stopping() => cancel.stop(),
                _ => {}
            }
        }
    };
    let (outcome, events, took) = case.run(fake(), true, &mut on_event);
    let Outcome::Cancelled {
        output: Some(out), ..
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert!(
        out.to_string_lossy().ends_with("_30fps.temp.ts") && out.is_file(),
        "{out:?}"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log { line, .. } if line == "fake remux got q"))
    );
    assert!(took < Duration::from_secs(4), "{took:?}");
    assert_eq!(
        case.files(),
        ["clip one.mp4", "clip one_FRUC4x_blur_30fps.temp.ts"]
    );
}

/// The job ends when ffmpeg exits even if another process still holds its output pipes.
#[test]
fn exit_is_noticed_while_another_process_holds_the_pipes() {
    let case = Case::new("render.linger=30\n");
    let (outcome, _, took) = case.run(fake(), true, &mut |_, _| {});
    assert!(matches!(outcome, Outcome::Done(_)), "{outcome:?}");
    assert!(took < Duration::from_secs(10), "{took:?}");
}

/// A probe returns when ffprobe exits even if another process still holds its pipes.
#[test]
fn probe_returns_while_another_process_holds_the_pipes() {
    let case = Case::new("render.linger=30\nrender.write=none\nrender.progress=0\n");
    let t0 = Instant::now();
    let result = fmb_core::probe_with(fake(), &case.source);
    let took = t0.elapsed();
    assert!(
        result.is_err(),
        "the fake prints no ffprobe JSON: {result:?}"
    );
    assert!(took < Duration::from_secs(10), "{took:?}");
}
