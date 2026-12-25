//! Golden parity tests: fmb-core against what the Python engine (`fruc_app/ffmpeg.py`,
//! `models.py`, `settings.py`) returned for the same inputs. The fixtures in
//! `tests/fixtures/` were produced by `tools/gen_fixtures.py` and are a frozen record; they
//! are never edited by hand.
//!
//! Everything is compared exactly. Where the port differs on purpose, the Python-expected
//! value is rewritten by a named rule and the number of cases each rule touched is printed
//! and pinned:
//!
//! - `RULE_PROGRESS_MALFORMED_US`: an `out_time_us` such as `--5` passed Python's
//!   `lstrip("-").isdigit()` check and then made `int()` raise inside the progress reader
//!   (which would have failed the render). Rust ignores the value and reads `out_time`.
//! - `RULE_PROBE_EXCEPTION_TEXT`: ffprobe output that is not valid JSON, or that holds
//!   `NaN`/`Infinity` (which Python's json module accepts and serde_json rejects), fails in
//!   both, with the same "Unsupported or incomplete video metadata: " prefix; the text after
//!   it is the JSON library's own message and is not compared.
//! - `RULE_VIDEO_START_OFFSET`: the Python app ignored the video stream's start time, so a
//!   clip whose video starts after 0 (OBS: often 0.03 s) got black frames for the gap from
//!   the libplacebo mixer (2x-8x) or was shifted early by the gap (12x/16x). The fixtures
//!   all start at 0 (0 cases there: every Python value is compared unchanged); the test
//!   `video_start_offset_rule` replays every filter and command case with the video starting
//!   at 0.032031 s and rewrites Python's value: the graph starts with `setpts=PTS-STARTPTS`,
//!   ends with `settb=AVTB,setpts=PTS+32031` (before `[outv]` in the complex graph), and
//!   `-enc_time_base:v filter` follows `-qp N`.
//!
//! - `RULE_AV1_NVENC`: the Python app encoded AV1 with `av1_vulkan`, whose bitstream
//!   (NVIDIA driver 617.14, this ffmpeg build) only NVDEC decodes: libdav1d and libaom reject
//!   most frames. Rust encodes AV1 with `av1_nvenc` and appends `,hwdownload,format=nv12`
//!   (`format=p010le` for the `yuv420p10le` probes) to the graph (before `[outv]` in the
//!   complex graph), and passes `-qp` on av1_nvenc's 0-255 scale (`7.4 * qp - 90`, so the
//!   quality matches HEVC at that QP). Every AV1 render command of the fixtures is rewritten
//!   that way; H.264 and HEVC commands are compared unchanged.
//!
//! - `RULE_ROTATION_KEPT`: a source with a display-matrix rotation is rendered with
//!   `-noautorotate` and the remux gets `-display_rotation <degrees>` (Python wrote phone clips
//!   sideways). The fixtures have no rotation: 0 cases; unit tests in `src/command.rs`.
//! - `RULE_VFR_NOMINAL_RATE`: a measured `avg_frame_rate` that is not a standard rate is
//!   replaced by a standard `r_frame_rate` (within 5 %, or avg < r <= 1.5 avg), else snapped
//!   to the nearest standard rate within 2 % (phones: 59.43 or 59.74 for 60; junk r 59/1).
//!   `select_fps` stays Python's; no probe fixture changes: 0 cases; unit tests in
//!   `src/probe.rs`.
//! - `RULE_UNDECODABLE_REFUSED`: a source the Vulkan decoder cannot read (H.264 High 10,
//!   4:2:2, 4:4:4, other codecs) is refused before rendering with a message; Python started the
//!   render and failed with "Function not implemented". No command value changes: 0 cases
//!   (the fixtures' H.264 `yuv420p10le` commands are still compared, they are just never run).
//! - `RULE_TEN_BIT_OUTPUT`: a `yuv420p10le` source rendered to H.264 gets `:format=nv12` on
//!   the last libplacebo mixer (h264_vulkan has no 10-bit profile; Python's encoder failed to
//!   open). HDR sources with H.264 are refused before rendering (not a command value).
//! - `RULE_DEINTERLACE`: an interlaced source (ffprobe `field_order` tt/bb/tb/bt) gets
//!   `bwdif_vulkan=mode=send_frame:parity=auto:deint=all` right before `fruc_vulkan` (Python
//!   interpolated the combed fields). The fixtures have no field order: 0 cases;
//!   `deinterlace_and_audio_track_rules` replays all 362 command cases as interlaced.
//! - `RULE_ALL_AUDIO_TRACKS`: a source with two or more audio tracks maps `0:a?` and gives
//!   each track `-c:a:N copy` or `-c:a:N aac -b:a:N 320k` by the first track's rule (Python kept
//!   only the first track). One track: Python's command (0 fixture cases); the same test
//!   replays all 362 command cases with a second (Opus) track.
//!
//! The three deliberate differences listed in docs/DESIGN.md section 3 (job object and
//! priority of child processes, progress/stderr reading, parallel capability tests) are
//! process behaviour and change no fixture value: 0 cases each.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::path::{Path, PathBuf};

use fmb_core::{
    Codec, Config, DEINTERLACE, ProbeInfo, Rational, Settings, build_remux_command,
    build_render_command, command_text, filter_chain, format_time, fps_filename_text, output_paths,
    parse_probe_output, parse_progress, plan_output_paths, progress_seconds, select_fps,
};
use serde_json::{Value, json};

/// `RULE_AV1_NVENC` applied to a Python render argv for a source with pixel format
/// `pix_fmt`; returns false (and changes nothing) when the command does not encode with
/// av1_vulkan.
fn av1_nvenc(want: &mut [String], pix_fmt: Option<&str>) -> bool {
    let Some(c) = want.iter().position(|a| a == "-c:v") else {
        return false;
    };
    if want[c + 1] != "av1_vulkan" {
        return false;
    }
    want[c + 1] = "av1_nvenc".into();
    // av1_nvenc's -qp is the 0-255 quantiser index: 7.4 * qp - 90 (Codec::encoder_qp).
    assert_eq!(want[c + 2], "-qp");
    let qp: i64 = want[c + 3].parse().unwrap();
    want[c + 3] = ((qp * 37 - 450 + 2) / 5).clamp(1, 255).to_string();
    // 10-bit sources come out of the Vulkan graph as P010.
    let format = match pix_fmt {
        Some("yuv420p10le") => "p010le",
        Some("yuv420p" | "nv12") | None => "nv12",
        Some(other) => panic!("pixel format {other} not covered by RULE_AV1_NVENC"),
    };
    let g = want
        .iter()
        .position(|a| a == "-vf" || a == "-filter_complex")
        .unwrap()
        + 1;
    want[g] = match want[g].strip_suffix("[outv]") {
        Some(body) => format!("{body},hwdownload,format={format}[outv]"),
        None => format!("{},hwdownload,format={format}", want[g]),
    };
    true
}

const MAX_PRINTED: usize = 40;

fn load(name: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    match serde_json::from_str(&text) {
        Ok(Value::Array(cases)) => cases,
        other => panic!("{name} is not a JSON array: {other:?}"),
    }
}

/// Collects mismatches for one fixture file and turns them into a single test failure.
struct Report {
    file: &'static str,
    cases: usize,
    failed: usize,
    messages: Vec<String>,
    rules: BTreeMap<&'static str, usize>,
}

impl Report {
    fn new(file: &'static str) -> Self {
        Self {
            file,
            cases: 0,
            failed: 0,
            messages: Vec::new(),
            rules: BTreeMap::new(),
        }
    }

    fn case(&mut self, id: impl Display, errs: Vec<String>) {
        self.cases += 1;
        if !errs.is_empty() {
            self.failed += 1;
            self.messages
                .extend(errs.into_iter().map(|e| format!("case {id}: {e}")));
        }
    }

    fn rule(&mut self, name: &'static str) {
        *self.rules.entry(name).or_default() += 1;
    }

    fn finish(self, expected_rules: &[(&'static str, usize)]) {
        for m in self.messages.iter().take(MAX_PRINTED) {
            eprintln!("{}: {m}", self.file);
        }
        if self.messages.len() > MAX_PRINTED {
            eprintln!(
                "{}: ... {} more",
                self.file,
                self.messages.len() - MAX_PRINTED
            );
        }
        println!(
            "{}: {}/{} cases pass, rules {:?}",
            self.file,
            self.cases - self.failed,
            self.cases,
            self.rules
        );
        assert!(self.cases > 0, "{}: no cases", self.file);
        assert_eq!(
            self.failed, 0,
            "{}: {} of {} cases fail",
            self.file, self.failed, self.cases
        );
        let want: BTreeMap<&str, usize> = expected_rules.iter().copied().collect();
        assert_eq!(self.rules, want, "{}: rule counts changed", self.file);
    }
}

fn check<T: PartialEq + std::fmt::Debug>(errs: &mut Vec<String>, what: &str, want: T, got: T) {
    if want != got {
        errs.push(format!("{what}: want {want:?}, got {got:?}"));
    }
}

/// A Python `RenderSettings.to_dict()` read the way the app reads a Python settings file.
fn settings(py: &Value) -> Settings {
    Config::from_json(py).settings
}

fn probe(py: &Value) -> ProbeInfo {
    ProbeInfo {
        width: py["width"].as_u64().unwrap() as u32,
        height: py["height"].as_u64().unwrap() as u32,
        fps: Rational::parse(py["fps"].as_str().unwrap()).unwrap(),
        duration: py["duration"].as_f64().unwrap(),
        codec: py["codec"].as_str().unwrap().to_string(),
        audio_codec: py["audio_codec"].as_str().map(str::to_owned),
        pixel_format: py["pixel_format"].as_str().map(str::to_owned),
        video_stream_index: py["video_stream_index"].as_u64().map(|i| i as u32),
        start_time: 0.0,
        size_bytes: 0,
        ..Default::default()
    }
}

/// `RULE_TEN_BIT_OUTPUT` on a Python graph: a 10-bit source rendered to H.264 gets
/// `:format=nv12` on the last libplacebo mixer. Returns false when the rule does not apply.
fn ten_bit_graph(graph: &mut String, p: &ProbeInfo, s: &Settings) -> bool {
    if s.codec != Codec::H264 || p.pixel_format.as_deref() != Some("yuv420p10le") {
        return false;
    }
    *graph = match graph.strip_suffix("[outv]") {
        Some(body) => format!("{body}:format=nv12[outv]"),
        None => format!("{graph}:format=nv12"),
    };
    true
}

/// `RULE_TEN_BIT_OUTPUT` (and, after it, the start-offset rewrite `offset`) on a Python render
/// argv, counted in `report`.
fn depth_rule(
    want: &mut [String],
    p: &ProbeInfo,
    s: &Settings,
    offset: Option<fn(&str) -> String>,
    report: &mut Report,
) {
    let g = want
        .iter()
        .position(|a| a == "-vf" || a == "-filter_complex")
        .unwrap()
        + 1;
    if ten_bit_graph(&mut want[g], p, s) {
        report.rule("RULE_TEN_BIT_OUTPUT");
    }
    if let Some(f) = offset {
        want[g] = f(&want[g]);
    }
}

fn probe_json(p: &ProbeInfo) -> Value {
    json!({
        "width": p.width, "height": p.height, "fps": p.fps.to_string(), "duration": p.duration,
        "codec": p.codec, "audio_codec": p.audio_codec, "pixel_format": p.pixel_format,
        "video_stream_index": p.video_stream_index,
    })
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn filter_chain_matches_python() {
    let mut report = Report::new("filter_chain.json");
    for (i, case) in load("filter_chain.json").iter().enumerate() {
        let mut errs = Vec::new();
        let (p, s) = (probe(&case["probe"]), settings(&case["settings"]));
        let got = filter_chain(&p, &s);
        let mut want = case["want"].as_str().unwrap().to_string();
        if ten_bit_graph(&mut want, &p, &s) {
            report.rule("RULE_TEN_BIT_OUTPUT");
        }
        check(&mut errs, "filter", want.as_str(), got.as_str());
        report.case(i, errs);
    }
    report.finish(&[("RULE_TEN_BIT_OUTPUT", 28)]);
}

#[test]
fn commands_match_python() {
    let mut report = Report::new("commands.json");
    for (i, case) in load("commands.json").iter().enumerate() {
        let mut errs = Vec::new();
        let s = settings(&case["settings"]);
        let p = probe(&case["probe"]);
        let input = Path::new(case["input"].as_str().unwrap());
        let intermediate = Path::new(case["intermediate"].as_str().unwrap());
        let mp4 = Path::new(case["mp4"].as_str().unwrap());
        let program = Path::new(case["program"].as_str().unwrap());
        let render = build_render_command(input, intermediate, &p, &s);
        let remux = build_remux_command(intermediate, mp4);
        let mut want_render = strings(&case["want_render"]);
        let mut want_render_text = case["want_render_text"].as_str().unwrap().to_string();
        let before = want_render.clone();
        depth_rule(&mut want_render, &p, &s, None, &mut report);
        if av1_nvenc(&mut want_render, p.pixel_format.as_deref()) {
            report.rule("RULE_AV1_NVENC");
        }
        if want_render != before {
            want_render_text = command_text(program, &want_render);
        }
        check(&mut errs, "render", want_render, render.clone());
        check(
            &mut errs,
            "remux",
            strings(&case["want_remux"]),
            remux.clone(),
        );
        check(
            &mut errs,
            "render text",
            want_render_text.as_str(),
            &command_text(program, &render),
        );
        check(
            &mut errs,
            "remux text",
            case["want_remux_text"].as_str().unwrap(),
            &command_text(program, &remux),
        );
        report.case(i, errs);
    }
    report.finish(&[("RULE_AV1_NVENC", 119), ("RULE_TEN_BIT_OUTPUT", 27)]);
}

#[test]
fn frame_rates_match_python() {
    let mut report = Report::new("fps.json");
    for (i, case) in load("fps.json").iter().enumerate() {
        let mut errs = Vec::new();
        match case["kind"].as_str().unwrap() {
            "select_fps" => {
                let got = select_fps(case["avg"].as_str(), case["real"].as_str())
                    .ok()
                    .map(|r| r.to_string());
                check(
                    &mut errs,
                    "select_fps",
                    case["want"].as_str().map(str::to_owned),
                    got,
                );
            }
            "fps_filename_text" => {
                let fps = Rational::parse(case["fps"].as_str().unwrap()).unwrap();
                check(
                    &mut errs,
                    "fps_filename_text",
                    case["want"].as_str().unwrap(),
                    &fps_filename_text(fps),
                );
            }
            "fps_text" => {
                let fps = Rational::parse(case["fps"].as_str().unwrap()).unwrap();
                let p = ProbeInfo {
                    width: 1,
                    height: 1,
                    fps,
                    duration: 1.0,
                    codec: "unknown".into(),
                    audio_codec: None,
                    pixel_format: None,
                    video_stream_index: None,
                    start_time: 0.0,
                    size_bytes: 0,
                    ..Default::default()
                };
                check(
                    &mut errs,
                    "fps_text",
                    case["want"].as_str().unwrap(),
                    &p.fps_text(),
                );
            }
            other => errs.push(format!("unknown kind {other}")),
        }
        report.case(i, errs);
    }
    report.finish(&[]);
}

#[test]
fn settings_loading_matches_python() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let defaults = Settings::default();
    let mut report = Report::new("settings_load.json");
    for (i, case) in load("settings_load.json").iter().enumerate() {
        let mut errs = Vec::new();
        std::fs::write(&path, case["text"].as_str().unwrap()).unwrap();
        let s = Config::load_from(&path).settings;
        let w = &case["want"];
        let int = |k: &str| w[k].as_u64().unwrap() as u32;
        let text = |k: &str| w[k].as_str().unwrap().to_string();
        let flag = |k: &str| w[k].as_bool().unwrap();
        check(&mut errs, "multiplier", int("multiplier"), s.multiplier);
        check(
            &mut errs,
            "performance",
            text("performance"),
            s.flow_quality.key().to_string(),
        );
        check(&mut errs, "grid", int("grid"), s.grid);
        check(
            &mut errs,
            "frame_mixer",
            text("frame_mixer"),
            s.mixer.key().to_string(),
        );
        check(
            &mut errs,
            "blur_amount",
            w["blur_amount"].as_f64().unwrap(),
            s.blur_amount,
        );
        check(
            &mut errs,
            "video_codec",
            text("video_codec"),
            s.codec.key().to_string(),
        );
        check(&mut errs, "qp", int("qp"), s.qp);
        check(
            &mut errs,
            "parallel_jobs",
            int("parallel_jobs"),
            s.parallel_jobs,
        );
        check(&mut errs, "auto_mp4", flag("auto_mp4"), s.auto_mp4);
        check(&mut errs, "keep_ts", flag("keep_ts"), s.keep_intermediate);
        check(
            &mut errs,
            "output_same_as_source",
            flag("output_same_as_source"),
            s.output_same_as_source,
        );
        check(
            &mut errs,
            "output_directory",
            text("output_directory"),
            s.output_directory.clone(),
        );
        check(
            &mut errs,
            "device_index",
            int("device_index"),
            s.device_index,
        );
        // Settings the Python app did not have stay at their defaults for its files.
        let rust_only = Settings {
            engine: s.engine,
            low_priority: s.low_priority,
            mode: s.mode,
            max_samples: s.max_samples,
            weighting: s.weighting,
            jitter: s.jitter,
            hud_protect: s.hud_protect,
            hud_sensitivity: s.hud_sensitivity,
            ai_masking: s.ai_masking,
            artifact_guard: s.artifact_guard,
            linear_light: s.linear_light,
            output_fps: s.output_fps,
            double_fps: s.double_fps,
            ..defaults.clone()
        };
        check(&mut errs, "new settings", &defaults, &rust_only);
        report.case(i, errs);
    }
    report.finish(&[]);
}

#[test]
fn output_names_match_python() {
    let mut report = Report::new("output_paths.json");
    for (i, case) in load("output_paths.json").iter().enumerate() {
        let mut errs = Vec::new();
        let root = tempfile::tempdir().unwrap();
        let out_dir = case["settings"]["output_directory"].as_str().unwrap();
        let mut py = case["settings"].as_object().unwrap().clone();
        let where_ = if out_dir.is_empty() {
            root.path().to_path_buf()
        } else {
            root.path().join(out_dir)
        };
        if !out_dir.is_empty() {
            py.insert("output_directory".into(), json!(where_.to_string_lossy()));
        }
        let s = settings(&Value::Object(py));
        std::fs::create_dir_all(&where_).unwrap();
        let input = root.path().join(case["input"].as_str().unwrap());
        std::fs::write(&input, b"src").unwrap();
        for f in strings(&case["files"]) {
            std::fs::write(where_.join(f), b"x").unwrap();
        }
        for d in strings(&case["dirs"]) {
            std::fs::create_dir(where_.join(d)).unwrap();
        }
        let p = ProbeInfo {
            width: 1920,
            height: 1080,
            fps: Rational::parse(case["fps"].as_str().unwrap()).unwrap(),
            duration: 10.0,
            codec: "unknown".into(),
            audio_codec: None,
            pixel_format: None,
            video_stream_index: None,
            start_time: 0.0,
            size_bytes: 0,
            ..Default::default()
        };
        let rel = |q: &Path| -> String {
            q.strip_prefix(root.path())
                .unwrap()
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/")
        };
        let want: Vec<Option<String>> = case["want"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect();
        let want_norm: Vec<Option<String>> = want
            .iter()
            .map(|w| w.as_ref().map(|x| x.replace('\\', "/")))
            .collect();
        let (pi, pm) = plan_output_paths(&input, &p, &s).unwrap();
        check(
            &mut errs,
            "plan",
            want_norm.clone(),
            vec![Some(rel(&pi)), pm.as_deref().map(rel)],
        );
        let (ri, rm) = output_paths(&input, &p, &s).unwrap();
        check(
            &mut errs,
            "reserved",
            want_norm,
            vec![Some(rel(&ri)), rm.as_deref().map(rel)],
        );
        if !ri.is_file() {
            errs.push("the intermediate was not reserved".into());
        }
        report.case(i, errs);
    }
    report.finish(&[]);
}

const METADATA: &str = "Unsupported or incomplete video metadata: ";

#[test]
fn probe_parsing_matches_python() {
    let mut report = Report::new("probe.json");
    for (i, case) in load("probe.json").iter().enumerate() {
        let mut errs = Vec::new();
        let got = parse_probe_output(
            case["returncode"].as_i64().unwrap(),
            case["stdout"].as_str().unwrap(),
            case["stderr"].as_str().unwrap(),
        );
        let stdout = case["stdout"].as_str().unwrap();
        match (&case["want"]["ok"], &case["want"]["error"], got) {
            (ok, _, Ok(p)) if !ok.is_null() => {
                check(&mut errs, "probe", ok.clone(), probe_json(&p))
            }
            (_, Value::String(want), Err(e)) => {
                let got = e.to_string();
                let unparseable = serde_json::from_str::<Value>(stdout).is_err();
                if want.starts_with(METADATA) && unparseable && got.starts_with(METADATA) {
                    report.rule("RULE_PROBE_EXCEPTION_TEXT");
                } else {
                    check(&mut errs, "error", want.as_str(), got.as_str());
                }
            }
            (want_ok, want_err, got) => {
                errs.push(format!("want {want_ok} / {want_err}, got {got:?}"))
            }
        }
        report.case(i, errs);
    }
    report.finish(&[("RULE_PROBE_EXCEPTION_TEXT", 3)]);
}

#[test]
fn progress_parsing_matches_python() {
    let mut report = Report::new("progress.json");
    for (i, case) in load("progress.json").iter().enumerate() {
        let mut errs = Vec::new();
        let lines = strings(&case["lines"]);
        let values = parse_progress(lines.iter().map(String::as_str));
        let want_values: BTreeMap<String, String> = case["want_values"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect();
        check(&mut errs, "values", &want_values, &values);
        let got = progress_seconds(&values);
        match &case["want_seconds"] {
            Value::Number(n) => check(&mut errs, "seconds", n.as_f64().unwrap(), got),
            Value::String(s) if s == "inf" => check(&mut errs, "seconds", f64::INFINITY, got),
            _ if case.get("want_error").is_some() => {
                // RULE_PROGRESS_MALFORMED_US: Python raised; Rust reads out_time instead.
                let mut without = values.clone();
                without.remove("out_time_us");
                check(&mut errs, "seconds (rule)", progress_seconds(&without), got);
                report.rule("RULE_PROGRESS_MALFORMED_US");
            }
            other => errs.push(format!("unexpected fixture value {other}")),
        }
        report.case(i, errs);
    }
    report.finish(&[("RULE_PROGRESS_MALFORMED_US", 1)]);
}

#[test]
fn formatting_matches_python() {
    let mut report = Report::new("misc.json");
    for (i, case) in load("misc.json").iter().enumerate() {
        let mut errs = Vec::new();
        match case["kind"].as_str().unwrap() {
            "format_time" => {
                check(
                    &mut errs,
                    "format_time",
                    case["want"].as_str().unwrap(),
                    &format_time(case["secs"].as_f64()),
                );
            }
            "command_text" => {
                let args = strings(&case["args"]);
                let got = command_text(Path::new(&args[0]), &args[1..]);
                check(
                    &mut errs,
                    "command_text",
                    case["want"].as_str().unwrap(),
                    got.as_str(),
                );
            }
            other => errs.push(format!("unknown kind {other}")),
        }
        report.case(i, errs);
    }
    report.finish(&[]);
}

/// `RULE_VIDEO_START_OFFSET` applied to a Python filter graph for a 32031 us start.
fn offset_graph(py: &str) -> String {
    const TAIL: &str = ",settb=AVTB,setpts=PTS+32031";
    match py.strip_suffix("[outv]") {
        Some(body) => {
            let (head, rest) = body.split_once(']').unwrap();
            format!("{head}]setpts=PTS-STARTPTS,{rest}{TAIL}[outv]")
        }
        None => format!("setpts=PTS-STARTPTS,{py}{TAIL}"),
    }
}

#[test]
fn video_start_offset_rule() {
    let mut report = Report::new("filter_chain.json + start_time");
    for (i, case) in load("filter_chain.json").iter().enumerate() {
        let mut errs = Vec::new();
        let mut p = probe(&case["probe"]);
        p.start_time = 0.032031;
        report.rule("RULE_VIDEO_START_OFFSET");
        let s = settings(&case["settings"]);
        let mut want = case["want"].as_str().unwrap().to_string();
        if ten_bit_graph(&mut want, &p, &s) {
            report.rule("RULE_TEN_BIT_OUTPUT");
        }
        let want = offset_graph(&want);
        check(
            &mut errs,
            "filter",
            want.as_str(),
            filter_chain(&p, &s).as_str(),
        );
        report.case(i, errs);
    }
    report.finish(&[
        ("RULE_TEN_BIT_OUTPUT", 28),
        ("RULE_VIDEO_START_OFFSET", 1230),
    ]);

    let mut report = Report::new("commands.json + start_time");
    for (i, case) in load("commands.json").iter().enumerate() {
        let mut errs = Vec::new();
        let s = settings(&case["settings"]);
        let mut p = probe(&case["probe"]);
        p.start_time = 0.032031;
        let input = Path::new(case["input"].as_str().unwrap());
        let intermediate = Path::new(case["intermediate"].as_str().unwrap());
        report.rule("RULE_VIDEO_START_OFFSET");
        let mut want = strings(&case["want_render"]);
        depth_rule(&mut want, &p, &s, Some(offset_graph), &mut report);
        let qp = want.iter().position(|a| a == "-qp").unwrap() + 2;
        want.splice(
            qp..qp,
            ["-enc_time_base:v".to_string(), "filter".to_string()],
        );
        if av1_nvenc(&mut want, p.pixel_format.as_deref()) {
            report.rule("RULE_AV1_NVENC");
        }
        check(
            &mut errs,
            "render",
            want,
            build_render_command(input, intermediate, &p, &s),
        );
        report.case(i, errs);
    }
    report.finish(&[
        ("RULE_AV1_NVENC", 119),
        ("RULE_TEN_BIT_OUTPUT", 27),
        ("RULE_VIDEO_START_OFFSET", 362),
    ]);

    // Below one microsecond (or negative) nothing changes.
    let case = &load("commands.json")[0];
    let mut p = probe(&case["probe"]);
    for start in [0.0000004, -0.5] {
        p.start_time = start;
        assert_eq!(
            build_render_command(
                Path::new(case["input"].as_str().unwrap()),
                Path::new(case["intermediate"].as_str().unwrap()),
                &p,
                &settings(&case["settings"]),
            ),
            strings(&case["want_render"])
        );
    }
}

/// `RULE_DEINTERLACE` on a Python filter graph: the GPU deinterlacer right before
/// `fruc_vulkan` (after the stream label of the complex graph).
fn deinterlace_graph(py: &str) -> String {
    match py.strip_prefix('[') {
        Some(rest) => {
            let (label, graph) = rest.split_once(']').unwrap();
            format!("[{label}]{DEINTERLACE},{graph}")
        }
        None => format!("{DEINTERLACE},{py}"),
    }
}

/// `RULE_DEINTERLACE` and `RULE_ALL_AUDIO_TRACKS`, replayed over every command case: the
/// same source as interlaced (`field_order` tt), and with a second (Opus) audio track.
/// Progressive sources and sources with one audio track keep Python's command (the plain
/// fixtures above, 0 cases there).
#[test]
fn deinterlace_and_audio_track_rules() {
    let mut report = Report::new("commands.json + interlaced");
    for (i, case) in load("commands.json").iter().enumerate() {
        let mut errs = Vec::new();
        let s = settings(&case["settings"]);
        let mut p = probe(&case["probe"]);
        p.field_order = Some("tt".into());
        let input = Path::new(case["input"].as_str().unwrap());
        let intermediate = Path::new(case["intermediate"].as_str().unwrap());
        report.rule("RULE_DEINTERLACE");
        let mut want = strings(&case["want_render"]);
        depth_rule(&mut want, &p, &s, Some(deinterlace_graph), &mut report);
        if av1_nvenc(&mut want, p.pixel_format.as_deref()) {
            report.rule("RULE_AV1_NVENC");
        }
        check(
            &mut errs,
            "render",
            want,
            build_render_command(input, intermediate, &p, &s),
        );
        report.case(i, errs);
    }
    report.finish(&[
        ("RULE_AV1_NVENC", 119),
        ("RULE_DEINTERLACE", 362),
        ("RULE_TEN_BIT_OUTPUT", 27),
    ]);

    let copyable = ["aac", "ac3", "eac3", "mp3"];
    let mut report = Report::new("commands.json + second audio track");
    for (i, case) in load("commands.json").iter().enumerate() {
        let mut errs = Vec::new();
        let s = settings(&case["settings"]);
        let mut p = probe(&case["probe"]);
        let first = p.audio_codec.clone().unwrap_or_else(|| "aac".into());
        p.audio_codec = Some(first.clone());
        p.audio_codecs = vec![first.clone(), "opus".into()];
        let input = Path::new(case["input"].as_str().unwrap());
        let intermediate = Path::new(case["intermediate"].as_str().unwrap());
        report.rule("RULE_ALL_AUDIO_TRACKS");
        let mut want = strings(&case["want_render"]);
        depth_rule(&mut want, &p, &s, None, &mut report);
        if av1_nvenc(&mut want, p.pixel_format.as_deref()) {
            report.rule("RULE_AV1_NVENC");
        }
        let map = want.iter().position(|a| a == "0:a:0?").unwrap();
        want[map] = "0:a?".into();
        let ca = want.iter().position(|a| a == "-c:a").unwrap();
        let end = if want[ca + 1] == "copy" {
            ca + 2
        } else {
            ca + 4
        };
        let mut tracks: Vec<String> = Vec::new();
        for (t, codec) in [first.as_str(), "opus"].iter().enumerate() {
            if copyable.contains(codec) {
                tracks.extend([format!("-c:a:{t}"), "copy".into()]);
            } else {
                tracks.extend([
                    format!("-c:a:{t}"),
                    "aac".into(),
                    format!("-b:a:{t}"),
                    "320k".into(),
                ]);
            }
        }
        want.splice(ca..end, tracks);
        check(
            &mut errs,
            "render",
            want,
            build_render_command(input, intermediate, &p, &s),
        );
        report.case(i, errs);
    }
    report.finish(&[
        ("RULE_ALL_AUDIO_TRACKS", 362),
        ("RULE_AV1_NVENC", 119),
        ("RULE_TEN_BIT_OUTPUT", 27),
    ]);
}
