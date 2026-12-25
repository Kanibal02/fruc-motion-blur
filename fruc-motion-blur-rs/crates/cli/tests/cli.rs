//! End-to-end tests of the `fmb` binary on tiny generated clips. They need ffmpeg (the
//! repository's `ffmpeg/bin`, `$FMB_FFMPEG_DIR` or PATH; skipped otherwise) and never touch the
//! real config: FMB_CONFIG_DIR always points into the test's temp folder. Tests that render
//! on the GPU are `#[ignore]`d: `cargo test -p fmb-cli -- --ignored --test-threads=1`.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Folder holding ffmpeg.exe and ffprobe.exe, the same way the program finds them.
fn ffmpeg_dir() -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    if let Some(dir) = std::env::var_os("FMB_FFMPEG_DIR").map(PathBuf::from)
        && dir.join(exe).is_file()
    {
        return Some(dir);
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for dir in manifest.ancestors() {
        let bin = dir.join("ffmpeg").join("bin");
        if bin.join(exe).is_file() {
            return Some(bin);
        }
    }
    std::env::var_os("PATH")
        .and_then(|path| std::env::split_paths(&path).find(|d| d.join(exe).is_file()))
}

/// A temp folder inside the cargo target folder (render outputs never go to the system temp).
fn scratch() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("fmb-cli-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap()
}

fn ffmpeg_or_skip() -> Option<PathBuf> {
    let dir = ffmpeg_dir();
    if dir.is_none() {
        eprintln!("ffmpeg not found; skipping");
    }
    dir
}

fn tool(dir: &Path, name: &str) -> PathBuf {
    dir.join(if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    })
}

/// A temp folder (whose name has a space and a non-ASCII letter) with an empty config folder
/// and optionally a generated clip.
struct Fixture {
    _tmp: tempfile::TempDir,
    ff: PathBuf,
    dir: PathBuf,
    clip: PathBuf,
    config: PathBuf,
}

/// `seconds` of testsrc2 at `size` and `rate`, H.264 with AAC audio.
fn fixture(ff: PathBuf, size: &str, rate: u32, seconds: u32) -> Fixture {
    let tmp = scratch();
    // Normalised (CARGO_TARGET_TMPDIR may hold forward slashes), as the program prints paths.
    let root = std::path::absolute(tmp.path()).unwrap();
    let dir = root.join("in dir \u{fc}");
    let config = root.join("config");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::create_dir_all(&config).unwrap();
    let clip = dir.join("clip \u{fc}.mp4");
    let status = Command::new(tool(&ff, "ffmpeg"))
        .args(["-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i"])
        .arg(format!("testsrc2=size={size}:rate={rate}"))
        .args(["-f", "lavfi", "-i", "sine=frequency=440"])
        .args(["-t", &seconds.to_string()])
        .args([
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        ])
        .args(["-c:a", "aac", "-shortest"])
        .arg(&clip)
        .status()
        .unwrap();
    assert!(status.success());
    Fixture {
        _tmp: tmp,
        ff,
        dir,
        clip,
        config,
    }
}

fn small(ff: PathBuf) -> Fixture {
    fixture(ff, "640x360", 30, 2)
}

fn fmb_cmd(f: &Fixture) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_fmb"));
    cmd.env("FMB_CONFIG_DIR", &f.config)
        .env("FMB_FFMPEG_DIR", &f.ff)
        .env("FMB_NO_WARM", "1")
        .env_remove(CANCEL_ENV);
    cmd
}

const CANCEL_ENV: &str = "FMB_TEST_CANCEL_AFTER_MS";

fn fmb(f: &Fixture, args: &[&OsStr]) -> Output {
    fmb_cmd(f).args(args).output().unwrap()
}

/// `fmb` without a fixture clip (config in a fresh temp folder).
fn fmb_bare(args: &[&str]) -> (Output, tempfile::TempDir) {
    let tmp = scratch();
    let out = Command::new(env!("CARGO_BIN_EXE_fmb"))
        .args(args)
        .env("FMB_CONFIG_DIR", tmp.path())
        .env("FMB_NO_WARM", "1")
        .output()
        .unwrap();
    (out, tmp)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn args<'a>(clip: &'a Path, extra: &'a [&'a str]) -> Vec<&'a OsStr> {
    let mut v = vec![clip.as_os_str()];
    v.extend(extra.iter().map(OsStr::new));
    v
}

/// Quoted like `subprocess.list2cmdline` for the paths used here (spaces, no quotes).
fn quote(p: &Path) -> String {
    let s = p.to_string_lossy();
    if s.contains(' ') {
        format!("\"{s}\"")
    } else {
        s.into_owned()
    }
}

/// (frames, duration seconds) of the first video stream, counted by decoding.
fn frames_and_duration(ff: &Path, file: &Path) -> (u64, f64) {
    let out = Command::new(tool(ff, "ffprobe"))
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=nb_read_frames:format=duration"])
        .args(["-of", "default=nw=1"])
        .arg(file)
        .output()
        .unwrap();
    let stdout = text(&out.stdout);
    let value = |key: &str| {
        stdout
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    (
        value("nb_read_frames=").parse().unwrap_or(0),
        value("duration=").parse().unwrap_or(0.0),
    )
}

#[test]
fn help_and_version() {
    let (out, cfg) = fmb_bare(&["--help"]);
    let stdout = text(&out.stdout);
    assert_eq!(out.status.code(), Some(0));
    for opt in [
        "--engine",
        "--multiplier",
        "--quality",
        "--grid",
        "--mixer",
        "--blur",
        "--codec",
        "--qp",
        "--jobs",
        "--out-dir",
        "--no-mp4",
        "--keep-intermediate",
        "--device",
        "--samples",
        "--weighting",
        "--dry-run",
        "--caps",
        "--use-config",
    ] {
        assert!(stdout.contains(opt), "{opt} missing from help:\n{stdout}");
    }
    // No trimming and no size targeting in this program.
    for opt in ["--ss", "--start", "--size", "--bitrate", "--target"] {
        assert!(!stdout.contains(opt), "{opt} must not exist");
    }
    assert!(listing(cfg.path()).is_empty());

    let (out, _cfg) = fmb_bare(&["--version"]);
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        text(&out.stdout).trim(),
        concat!("fmb ", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn bad_arguments_are_usage_errors() {
    let bad: &[&[&str]] = &[
        &[],
        &["a.mp4", "-m", "5"],
        &["a.mp4", "--qp", "50"],
        &["a.mp4", "--codec", "vp9"],
        &["a.mp4", "--engine", "turbo"],
        &["a.mp4", "--blur", "3"],
        &["a.mp4", "-j", "9"],
        &["a.mp4", "--ss", "5"],
        &["a.mp4", "--nope"],
    ];
    for argv in bad {
        let (out, cfg) = fmb_bare(argv);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{argv:?}: {}",
            text(&out.stderr)
        );
        assert!(!text(&out.stderr).is_empty(), "{argv:?}");
        assert!(listing(cfg.path()).is_empty());
    }
}

#[test]
fn native_engine_fails_cleanly() {
    let tmp = scratch();
    let input = tmp.path().join("a.mp4");
    std::fs::write(&input, b"not a video").unwrap();
    // Flow blur is in this build; a Vulkan device that does not exist is refused up front.
    let (out, cfg) = fmb_bare(&[
        input.to_str().unwrap(),
        "--engine",
        "native",
        "--device",
        "15",
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    assert!(
        text(&out.stderr).starts_with("Flow blur cannot run here: "),
        "{}",
        text(&out.stderr)
    );
    assert!(text(&out.stdout).is_empty());
    assert_eq!(listing(tmp.path()), vec!["a.mp4"]);
    assert!(listing(cfg.path()).is_empty());
}

#[test]
fn missing_inputs() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    let missing = f.dir.join("nope.mp4");

    // Exit code 1 when an input was not found, as documented.
    let out = fmb(&f, &[missing.as_os_str()]);
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("not found: "), "{stderr}");
    assert!(stderr.contains("nope.mp4"), "{stderr}");
    assert!(stderr.contains("no input files"), "{stderr}");

    // An empty folder is "nothing to do": exit code 2.
    let empty = f.dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let out = fmb(&f, &[empty.as_os_str()]);
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("no input files"), "{stderr}");

    // One good, one missing: the good one is still processed, but the run reports failure.
    let out = fmb(
        &f,
        &[
            f.clip.as_os_str(),
            missing.as_os_str(),
            "--dry-run".as_ref(),
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stdout).starts_with("clip \u{fc}.mp4: "));

    // A file that is not a video fails, with ffprobe's reason.
    let junk = f.dir.join("junk.mp4");
    std::fs::write(&junk, b"junk").unwrap();
    let out = fmb(&f, &[junk.as_os_str(), "--dry-run".as_ref()]);
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("junk.mp4: FAILED - "), "{stderr}");
    assert!(listing(&f.config).is_empty());
}

#[test]
fn dry_run_prints_exact_commands_and_writes_nothing() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    let before = listing(&f.dir);
    let out = fmb(&f, &args(&f.clip, &["--dry-run"]));
    let stdout = text(&out.stdout);
    println!("{stdout}");
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let lines = command_lines(&stdout);
    assert_eq!(lines.len(), 3, "{stdout}");
    assert_eq!(
        lines[0],
        "clip \u{fc}.mp4: 360p30 \u{b7} 0:02 \u{b7} H.264  ->  4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28"
    );
    let ffmpeg = quote(&tool(&f.ff, "ffmpeg"));
    let base = f.dir.join("clip \u{fc}_FRUC4x_blur_30fps");
    let ts = quote(Path::new(&format!("{}.temp.ts", base.display())));
    let mp4 = quote(Path::new(&format!("{}.mp4", base.display())));
    let clip = quote(&f.clip);
    assert_eq!(
        lines[1],
        format!(
            "  render: {ffmpeg} -y -benchmark -init_hw_device vulkan=vk:0 -filter_hw_device vk \
             -hwaccel vulkan -hwaccel_output_format vulkan -i {clip} \
             -vf fruc_vulkan=fps=source_fps*4:perf=fast:grid=4,libplacebo=fps=30/1:frame_mixer=linear \
             -map 0:0 -map 0:a:0? -c:v h264_vulkan -qp 28 -c:a copy -progress pipe:1 -nostats \
             -stats_period 0.25 -f mpegts {ts}"
        )
    );
    assert_eq!(
        lines[2],
        format!(
            "  remux:  {ffmpeg} -y -i {ts} -map 0:v:0 -map 0:a:0? -c copy -movflags +faststart \
             -progress pipe:1 -nostats -stats_period 0.25 {mp4}"
        )
    );
    assert_eq!(listing(&f.dir), before);
    assert!(listing(&f.config).is_empty());

    // Options reach the command; a relative output folder is taken from the current folder.
    let out = fmb_cmd(&f)
        .args([f.clip.as_os_str()])
        .args([
            "--dry-run",
            "-m",
            "16",
            "--codec",
            "av1",
            "--qp",
            "20",
            "--blur",
            "0.5",
        ])
        .args([
            "--quality",
            "slow",
            "--grid",
            "1",
            "--mixer",
            "hermite",
            "--device",
            "1",
        ])
        .args(["--no-mp4", "-o", "rel out"])
        .current_dir(&f.dir)
        .output()
        .unwrap();
    let stdout = text(&out.stdout);
    println!("{stdout}");
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let lines = command_lines(&stdout);
    assert_eq!(lines.len(), 2, "no remux line with --no-mp4: {stdout}");
    let mkv = f
        .dir
        .join("rel out")
        .join("clip \u{fc}_FRUC16x_blur_30fps_AV1.mkv");
    for part in [
        "vulkan=vk:1 ",
        "-filter_complex [0:0]fruc_vulkan=fps=source_fps*16:perf=slow:grid=1,split=2",
        "libplacebo=fps=60/1:frame_mixer=hermite:extra_opts=frame_mixer=custom\\\\:frame_mixer_preset=hermite\\\\:frame_mixer_blur=0.5,libplacebo=fps=30/1",
        // RULE_AV1_NVENC: AV1 downloads at the end of the graph and encodes with NVENC.
        "libplacebo=fps=30/1:frame_mixer=hermite:extra_opts=frame_mixer=custom\\\\:frame_mixer_preset=hermite\\\\:frame_mixer_blur=0.5,hwdownload,format=nv12[outv] ",
        "-map [outv] ",
        // --qp 20 on av1_nvenc's 0-255 scale (Codec::encoder_qp).
        "-c:v av1_nvenc -qp 58 ",
        "-f matroska ",
    ] {
        assert!(lines[1].contains(part), "{part} not in {}", lines[1]);
    }
    assert!(lines[1].ends_with(&quote(&mkv)), "{}", lines[1]);
    assert!(!f.dir.join("rel out").exists(), "a dry run creates nothing");
}

#[test]
fn dry_run_describes_the_flow_blur_engine() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    let before = listing(&f.dir);
    let extra = [
        "--dry-run",
        "--engine",
        "native",
        "--codec",
        "hevc",
        "--samples",
        "64",
        "-m",
        "8",
    ];
    let out = fmb(&f, &args(&f.clip, &extra));
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    println!("{stdout}");
    if stderr.starts_with("Flow blur cannot run here: ") {
        eprintln!("no flow-blur device; skipping: {stderr}");
        return;
    }
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let lines = command_lines(&stdout);
    assert_eq!(lines.len(), 5, "{stdout}");
    assert_eq!(
        lines[0],
        "clip \u{fc}.mp4: 360p30 \u{b7} 0:02 \u{b7} H.264  ->  Flow blur \u{b7} 64 samples \
         \u{b7} 100% blur \u{b7} H.265 QP 28"
    );
    let base = f.dir.join("clip \u{fc}_flowblur_30fps_HEVC");
    let ts = PathBuf::from(format!("{}.temp.ts", base.display()));
    let mp4 = PathBuf::from(format!("{}.mp4", base.display()));
    // No ffmpeg render command (the engine runs in-process); the multiplier does not apply.
    assert_eq!(
        lines[1],
        format!(
            "  render: flow-blur engine: {} -> {}",
            f.clip.display(),
            ts.display()
        )
    );
    assert!(
        lines[2].starts_with("  engine: mode=balanced max_samples=64 weighting=box shutter=1 "),
        "{}",
        lines[2]
    );
    assert!(
        lines[2].ends_with(" linear_light=false encoder=hevc_nvenc qp=28 device=auto"),
        "{}",
        lines[2]
    );
    assert_eq!(lines[3], format!("  output: {}", mp4.display()));
    assert!(lines[4].starts_with("  remux:  "), "{}", lines[4]);
    assert!(lines[4].ends_with(&quote(&mp4)), "{}", lines[4]);
    assert!(
        !stdout.contains("fruc_vulkan") && !stdout.contains("FRUC"),
        "{stdout}"
    );
    assert_eq!(listing(&f.dir), before);

    // --no-mp4: the intermediate is the output, and nothing is remuxed.
    let extra = [
        "--dry-run",
        "--engine",
        "native",
        "--no-mp4",
        "--device",
        "1",
    ];
    let out = fmb(&f, &args(&f.clip, &extra));
    let stdout = text(&out.stdout);
    if out.status.code() == Some(0) {
        let lines = command_lines(&stdout);
        assert_eq!(lines.len(), 4, "{stdout}");
        assert!(lines[2].ends_with(" device=1"), "{}", lines[2]);
        assert!(
            lines[3].starts_with("  output: ") && lines[3].ends_with(".ts"),
            "{stdout}"
        );
    }
}

/// The dry run's lines without its `rate:` and `notice:` lines (checked on their own).
fn command_lines(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter(|l| !l.starts_with("  rate:") && !l.starts_with("  notice:"))
        .collect()
}

#[test]
fn fps_option_reduces_fast_sources_only() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = fixture(ff, "320x180", 120, 1);
    let out = fmb(&f, &args(&f.clip, &["--dry-run", "--fps", "60", "-m", "4"]));
    let stdout = text(&out.stdout);
    println!("{stdout}");
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let lines = command_lines(&stdout);
    assert!(
        lines[0].ends_with("4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28 \u{2192} 60 fps"),
        "{}",
        lines[0]
    );
    assert!(
        stdout.contains("\n  rate:   120 \u{2192} 60 fps\n"),
        "{stdout}"
    );
    // Flow blur takes the same rate (a whole factor) and names the file for it.
    let flow = fmb(
        &f,
        &args(&f.clip, &["--dry-run", "--fps", "60", "--engine", "native"]),
    );
    let flow_out = text(&flow.stdout);
    if flow.status.code() == Some(0) {
        assert!(
            flow_out.contains("  rate:   120 \u{2192} 60 fps"),
            "{flow_out}"
        );
        assert!(flow_out.contains("_flowblur_60fps.mp4"), "{flow_out}");
        assert!(flow_out.contains(" output_fps=60 encoder="), "{flow_out}");
    }
    // 120 fps interpolated x4 = 480 fps, 8 per output frame: mixed at 120 then 60.
    assert!(
        lines[1].contains(
            " -vf fruc_vulkan=fps=source_fps*4:perf=fast:grid=4,\
             libplacebo=fps=120/1:frame_mixer=linear,libplacebo=fps=60/1:frame_mixer=linear "
        ),
        "{}",
        lines[1]
    );
    let base = f.dir.join("clip \u{fc}_FRUC4x_blur_60fps");
    assert!(
        lines[1].ends_with(&quote(Path::new(&format!("{}.temp.ts", base.display())))),
        "{}",
        lines[1]
    );

    // --fps 0 and a rate the source does not exceed change nothing.
    let plain = fmb(&f, &args(&f.clip, &["--dry-run", "-m", "4"]));
    for extra in [&["--fps", "0"][..], &["--fps", "120"][..]] {
        let mut a = vec!["--dry-run", "-m", "4"];
        a.extend_from_slice(extra);
        let same = fmb(&f, &args(&f.clip, &a));
        assert_eq!(text(&same.stdout), text(&plain.stdout), "{extra:?}");
    }
    assert!(text(&plain.stdout).contains("_FRUC4x_blur_120fps"));
    for bad in ["24", "59.94", "x"] {
        let out = fmb(&f, &args(&f.clip, &["--dry-run", "--fps", bad]));
        assert_eq!(out.status.code(), Some(2), "--fps {bad}");
    }
}

#[test]
fn saved_settings_only_with_use_config() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    let cfg = f.config.join("settings-v2.json");
    let saved =
        r#"{"version":2,"settings":{"multiplier":8,"codec":"hevc","qp":22},"ui":{"tab":"log"}}"#;
    std::fs::write(&cfg, saved).unwrap();
    let header = |extra: &[&str]| {
        let out = fmb(&f, &args(&f.clip, extra));
        assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
        text(&out.stdout)
            .lines()
            .next()
            .unwrap_or_default()
            .to_string()
    };
    assert!(header(&["--dry-run"]).ends_with("4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28"));
    assert!(
        header(&["--dry-run", "--use-config"])
            .ends_with("8\u{d7} \u{b7} Linear \u{b7} H.265 QP 22")
    );
    assert!(header(&["--dry-run", "--use-config", "--qp", "30"]).ends_with("H.265 QP 30"));
    assert_eq!(
        std::fs::read_to_string(&cfg).unwrap(),
        saved,
        "never written"
    );
    assert_eq!(listing(&f.config), vec!["settings-v2.json"]);
}

#[test]
fn folder_input_is_not_recursive() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    std::fs::write(f.dir.join("readme.txt"), "x").unwrap();
    std::fs::create_dir_all(f.dir.join("sub")).unwrap();
    std::fs::copy(&f.clip, f.dir.join("sub").join("deeper.mp4")).unwrap();
    std::fs::copy(&f.clip, f.dir.join("another.mkv")).unwrap();
    let out = fmb(&f, &[f.dir.as_os_str(), "--dry-run".as_ref()]);
    let stdout = text(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let headers: Vec<&str> = stdout.lines().filter(|l| !l.starts_with(' ')).collect();
    assert_eq!(headers.len(), 2, "{stdout}");
    assert!(headers[0].starts_with("another.mkv: "), "{stdout}");
    assert!(headers[1].starts_with("clip \u{fc}.mp4: "), "{stdout}");
}

#[test]
fn caps_reports_the_machine() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let tmp = scratch();
    let out = Command::new(env!("CARGO_BIN_EXE_fmb"))
        .arg("--caps")
        .env("FMB_CONFIG_DIR", tmp.path())
        .env("FMB_FFMPEG_DIR", &ff)
        .env("FMB_NO_WARM", "1")
        .output()
        .unwrap();
    let stdout = text(&out.stdout);
    println!("{stdout}");
    // 0 when the Classic engine can run here, 1 when something is missing.
    assert!(
        matches!(out.status.code(), Some(0 | 1)),
        "{}",
        text(&out.stderr)
    );
    assert!(stdout.contains(&format!("ffmpeg:        {}", tool(&ff, "ffmpeg").display())));
    assert!(stdout.contains("version:       ffmpeg version"), "{stdout}");
    let verdict = stdout.lines().last().unwrap_or_default();
    assert_eq!(
        verdict == "classic engine: ready",
        out.status.code() == Some(0),
        "{stdout}"
    );
    assert!(listing(tmp.path()).is_empty());

    // Without any ffmpeg: a usage error.
    let empty = scratch();
    let out = Command::new(env!("CARGO_BIN_EXE_fmb"))
        .arg("--caps")
        .env("FMB_CONFIG_DIR", tmp.path())
        .env("FMB_FFMPEG_DIR", empty.path())
        .env("PATH", empty.path())
        .output()
        .unwrap();
    // The exe's ancestors may still hold the repository's ffmpeg/bin, which is found first.
    if !text(&out.stdout).contains("ffmpeg:") {
        assert_eq!(out.status.code(), Some(2));
        assert!(text(&out.stderr).contains("FFmpeg was not found"));
    }
}

/// A real 2 s 640x360 render through the Classic engine (GPU).
#[test]
#[ignore = "renders on the GPU"]
fn real_render_classic() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    let out = fmb(&f, &[f.clip.as_os_str()]);
    let stdout = text(&out.stdout);
    println!("{stdout}");
    eprintln!("{}", text(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(
        stdout.contains("clip \u{fc}.mp4: done -> clip \u{fc}_FRUC4x_blur_30fps.mp4  "),
        "{stdout}"
    );
    assert!(
        stdout
            .lines()
            .last()
            .unwrap_or_default()
            .starts_with("all done in ")
    );
    assert_eq!(
        listing(&f.dir),
        vec!["clip \u{fc}.mp4", "clip \u{fc}_FRUC4x_blur_30fps.mp4"],
        "the .temp.ts intermediate is removed"
    );
    let result = f.dir.join("clip \u{fc}_FRUC4x_blur_30fps.mp4");
    let (frames, duration) = frames_and_duration(&f.ff, &result);
    println!("output: {frames} frames, {duration} s");
    assert_eq!(frames, 60);
    assert!((duration - 2.0).abs() < 0.1, "{duration}");
    assert!(listing(&f.config).is_empty());
}

/// Process ids of the ffmpeg/ffprobe processes whose parent is `parent` (`None` if
/// PowerShell can't be asked).
#[cfg(windows)]
fn tool_children(parent: u32) -> Option<Vec<u32>> {
    use std::os::windows::process::CommandExt;
    let script = format!(
        "Get-CimInstance Win32_Process -Filter 'ParentProcessId={parent}' | \
         Where-Object {{ $_.Name -like 'ff*.exe' }} | ForEach-Object {{ $_.ProcessId }}; 'ok'"
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .output()
        .ok()?;
    let stdout = text(&out.stdout);
    let (ids, ok) = stdout
        .trim()
        .rsplit_once('\n')
        .unwrap_or(("", stdout.trim()));
    (ok.trim() == "ok").then(|| ids.lines().filter_map(|l| l.trim().parse().ok()).collect())
}

/// Starts a render that takes several seconds, cancels it with `cancel(child)` about 2 s in,
/// and checks that the partial output was remuxed and kept and that no ffmpeg outlived it.
#[cfg(windows)]
fn cancel_case(cancel: impl FnOnce(&std::process::Child) -> bool, hook_ms: Option<u64>) {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let Some(ff) = ffmpeg_or_skip() else { return };
    // 5 s of 1080p60 at 8x: well over 2 s of rendering.
    let f = fixture(ff, "1920x1080", 60, 5);
    let mut cmd = fmb_cmd(&f);
    cmd.arg(&f.clip)
        .args(["-m", "8"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(ms) = hook_ms {
        cmd.env(CANCEL_ENV, ms.to_string());
    }
    {
        use std::os::windows::process::CommandExt;
        // Its own process group, so a Ctrl+Break reaches fmb and nothing else.
        cmd.creation_flags(0x0000_0200); // CREATE_NEW_PROCESS_GROUP
    }
    let mut child = cmd.spawn().unwrap();
    let pid = child.id();
    let t0 = Instant::now();
    // stdout is read as it comes, to know when the render has started.
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let pipe = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        use std::io::BufRead;
        let mut all = String::new();
        for line in std::io::BufReader::new(pipe).lines().map_while(Result::ok) {
            all.push_str(&line);
            all.push('\n');
            let _ = tx.send(line);
        }
        all
    });
    // Wait for the first status line of the file (the render has begun), watching the
    // ffmpeg children of *this* fmb all along.
    let mut saw_child = false;
    let mut started = false;
    let wait = Instant::now();
    while !started && wait.elapsed() < Duration::from_secs(90) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => started = line.starts_with("  "),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if tool_children(pid).is_some_and(|c| !c.is_empty()) {
            saw_child = true;
        }
    }
    assert!(started, "the render never reported progress");
    if hook_ms.is_none() {
        // Let it render a little longer, then interrupt.
        std::thread::sleep(Duration::from_millis(1500));
    }
    if hook_ms.is_none() && !cancel(&child) {
        let _ = child.kill();
        let _ = child.wait();
        eprintln!("could not send the cancel; skipping");
        return;
    }
    let out = child.wait_with_output().unwrap();
    let stdout = reader.join().unwrap();
    let stderr = text(&out.stderr);
    println!("{stdout}\n{stderr}");
    println!("ended after {:.1}s", t0.elapsed().as_secs_f64());
    assert!(saw_child, "never saw an ffmpeg child of fmb");
    assert_eq!(out.status.code(), Some(130), "{stderr}");
    assert!(stderr.contains("cancelling"), "{stderr}");
    assert!(stderr.contains("cancelled after "), "{stderr}");
    let mp4 = f.dir.join("clip \u{fc}_FRUC8x_blur_60fps.mp4");
    let ts = f.dir.join("clip \u{fc}_FRUC8x_blur_60fps.temp.ts");
    if stdout.contains(&format!("cancelled; kept {}", mp4.display())) {
        assert_eq!(
            listing(&f.dir),
            vec!["clip \u{fc}.mp4", "clip \u{fc}_FRUC8x_blur_60fps.mp4"],
            "partial render remuxed, intermediate removed"
        );
        let (frames, duration) = frames_and_duration(&f.ff, &mp4);
        println!("partial output: {frames} frames, {duration} s");
        assert!(frames > 0 && frames < 300, "{frames}");
    } else {
        // Known engine limitation (the Python app behaves the same): when the GPU is so busy
        // that ffmpeg does not quit on "q" within 2 s it is killed, and its unflushed MPEG-TS
        // can hold no audio packet yet; the MP4 remux then fails ("sample rate not set") and
        // the `.temp.ts` is kept as the partial output, or nothing usable was written at all.
        assert!(
            stdout.contains(&format!("cancelled; kept {}", ts.display()))
                || stdout.contains("clip \u{fc}.mp4: cancelled\n"),
            "{stdout}"
        );
        eprintln!("NOTE: partial render was not remuxed (busy GPU; see the comment)");
    }
    std::thread::sleep(Duration::from_millis(500));
    let left = tool_children(pid).unwrap_or_default();
    assert!(left.is_empty(), "ffmpeg children outlived fmb: {left:?}");
}

/// Cancel through the program's test hook (the same code path as the Ctrl+C handler).
#[cfg(windows)]
#[test]
#[ignore = "renders on the GPU"]
fn cancel_keeps_partial_output_hook() {
    cancel_case(|_| true, Some(1500));
}

/// A real Ctrl+Break sent to fmb's own process group only. Needs a console shared with the
/// test (skipped when there is none).
#[cfg(windows)]
#[test]
#[ignore = "renders on the GPU"]
fn cancel_keeps_partial_output_ctrl_break() {
    cancel_case(
        |child| {
            // SAFETY: plain Win32 call with a process-group id we created; it only reaches
            // processes in that group attached to our console.
            let ok = unsafe {
                windows_sys::Win32::System::Console::GenerateConsoleCtrlEvent(
                    windows_sys::Win32::System::Console::CTRL_BREAK_EVENT,
                    child.id(),
                )
            };
            ok != 0
        },
        None,
    );
}

/// An output folder that cannot be used is reported at once (exit 2), before any probing or
/// GPU check, and a missing one is created.
#[test]
fn unusable_output_folder_is_refused_before_any_work() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    let file = f.dir.join("a file");
    std::fs::write(&file, b"x").unwrap();
    for extra in [&[][..], &["--dry-run"][..]] {
        let mut argv: Vec<&OsStr> = vec![f.clip.as_os_str(), "-o".as_ref(), file.as_os_str()];
        argv.extend(extra.iter().map(|a| OsStr::new(*a)));
        let t0 = std::time::Instant::now();
        let out = fmb(&f, &argv);
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{extra:?} {stderr}");
        assert!(
            stderr.trim().starts_with("cannot use output folder ") && stderr.contains("a file"),
            "{stderr}"
        );
        assert!(text(&out.stdout).is_empty(), "{}", text(&out.stdout));
        assert!(t0.elapsed() < std::time::Duration::from_secs(5));
    }
}

/// Running over a folder twice does not pick up the first run's outputs.
#[test]
fn folder_input_skips_own_outputs() {
    let Some(ff) = ffmpeg_or_skip() else { return };
    let f = small(ff);
    std::fs::copy(&f.clip, f.dir.join("clip \u{fc}_FRUC4x_blur_30fps.mp4")).unwrap();
    std::fs::copy(&f.clip, f.dir.join("clip \u{fc}_flowblur_30fps.mp4")).unwrap();
    let out = fmb(&f, &[f.dir.as_os_str(), "--dry-run".as_ref()]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let stdout = text(&out.stdout);
    let headers: Vec<&str> = stdout.lines().filter(|l| !l.starts_with(' ')).collect();
    assert_eq!(headers.len(), 1, "{stdout}");
    assert!(headers[0].starts_with("clip \u{fc}.mp4: "), "{stdout}");
}
