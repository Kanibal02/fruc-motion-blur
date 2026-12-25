//! A real render on the GPU with the bundled ffmpeg. Ignored by default (needs the owner's
//! test clip, a Vulkan GPU with fruc_vulkan, and a few seconds of GPU time). Run with
//! `cargo test -p fmb-core --test gpu -- --ignored --nocapture`.
//!
//! The clip is first cut to its first 2 s (stream copy) into a scratch folder under the
//! workspace's `compare/`, so the test renders a short input and never writes next to the
//! owner's videos.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fmb_core::{
    CancelToken, Event, JobRequest, Outcome, Settings, ToolPaths, detect_capabilities_with,
    probe_with, run_job_with,
};

/// A recording to render (the environment variable `FMB_TEST_CLIP`).
fn clip() -> String {
    std::env::var("FMB_TEST_CLIP").expect("set FMB_TEST_CLIP to a video")
}

fn repo() -> PathBuf {
    // crates/core -> fruc-motion-blur-rs -> the Python app's folder (has ffmpeg/bin).
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap()
        .to_path_buf()
}

/// Frames a constant-rate resampler makes from `file`: its video packets span from the first
/// to the last timestamp plus one frame. (OBS recordings have irregular timestamps, so this
/// is not always the packet count.)
fn expected_frames(ffprobe: &Path, file: &Path, fps: f64) -> u64 {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
        ])
        .args(["-of", "csv=p=0"])
        .arg(file)
        .output()
        .unwrap();
    let times: Vec<f64> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().trim_end_matches(',').parse().ok())
        .collect();
    let first = times.iter().copied().fold(f64::INFINITY, f64::min);
    let last = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ((last - first) * fps).round() as u64 + 1
}

fn video_frames(ffprobe: &Path, file: &Path) -> u64 {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
        ])
        .args(["stream=nb_read_packets", "-of", "csv=p=0"])
        .arg(file)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).trim().parse().unwrap()
}

#[test]
#[ignore = "real GPU render of the owner's test clip"]
fn renders_two_seconds_of_a_real_clip() {
    let bin = repo().join("ffmpeg").join("bin");
    let ffmpeg = bin.join("ffmpeg.exe");
    let ffprobe = bin.join("ffprobe.exe");
    assert!(ffmpeg.is_file(), "{}", ffmpeg.display());
    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .join("compare")
        .join("core-gpu-test");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();
    let input = out_dir.join("tas 1 (2s).mp4");
    let cut = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-t",
            "2",
            "-i",
            &clip(),
        ])
        .args(["-map", "0:v:0", "-map", "0:a:0?", "-c", "copy"])
        .arg(&input)
        .status()
        .unwrap();
    assert!(cut.success());

    let caps = detect_capabilities_with(&ffmpeg, 0);
    println!("capabilities: {caps:?}");
    assert!(caps.ready(), "missing: {:?}", caps.missing());

    let probe = probe_with(&ffprobe, &input).unwrap();
    let in_frames = video_frames(&ffprobe, &input);
    let want_frames = expected_frames(&ffprobe, &input, probe.fps.to_f64());
    println!(
        "input: {} ({in_frames} packets, {want_frames} frames at a constant rate)",
        probe.details()
    );
    let settings = Settings {
        output_same_as_source: false,
        output_directory: out_dir.to_string_lossy().into_owned(),
        ..Settings::default()
    };
    let cancel = CancelToken::new();
    let req = JobRequest {
        input: &input,
        settings: &settings,
        cancel: &cancel,
        remux_partial_on_cancel: true,
        native: None,
        probe: None,
    };
    let t0 = Instant::now();
    let mut last_error_lines = Vec::new();
    let outcome = run_job_with(
        &req,
        ToolPaths {
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        },
        &mut |e| {
            if let Event::Command { command, .. } = &e {
                println!("command: {command}");
            }
            if let Event::Log { line, .. } = e {
                last_error_lines.push(line);
            }
        },
    );
    let took = t0.elapsed();
    let Outcome::Done(result) = outcome else {
        panic!("{outcome:?}\nlog:\n{}", last_error_lines.join("\n"));
    };
    let out_frames = video_frames(&ffprobe, &result.output);
    println!(
        "output: {} ({} bytes, {out_frames} frames) in {:.2} s, {:.2}x realtime",
        result.output.display(),
        result.size_bytes,
        took.as_secs_f64(),
        result.speed
    );
    assert!(result.output.is_file() && result.size_bytes > 0);
    assert_eq!(
        out_frames, want_frames,
        "the blur keeps the source frame rate and length"
    );
    let left: Vec<_> = std::fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(
        left.len(),
        2,
        "only the cut input and the MP4 remain: {left:?}"
    );
}
