//! ffprobe: what the renderer needs to know about an input file.

use std::path::Path;
use std::time::Duration;

use crate::error::{Error, Result};
use crate::fmt::fmt_dur;
use crate::rational::Rational;
use crate::{py, tools};

/// Facts about the input's first real video stream (cover art skipped).
///
/// `Default` exists so that tests and fakes can write `..Default::default()`; a default value
/// is not a valid probe (0x0, 0 fps).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProbeInfo {
    pub width: u32,
    pub height: u32,
    pub fps: Rational,
    /// Seconds.
    pub duration: f64,
    /// ffprobe codec name (`"h264"`, `"hevc"`, ...); `"unknown"` when not reported.
    pub codec: String,
    pub audio_codec: Option<String>,
    pub pixel_format: Option<String>,
    /// Absolute stream index of the video stream in the file.
    pub video_stream_index: Option<u32>,
    pub size_bytes: u64,
    /// Seconds by which the video stream starts after the container start (the video's
    /// `start_time` minus `format.start_time`, or minus the earliest stream `start_time`
    /// when the format has none); 0.0 when not reported, not a finite number, or not
    /// positive. OBS recordings often start the video a few hundredths of a second after
    /// the audio; the Classic engine keeps that offset (see `filter_chain`). A video that
    /// is the earliest stream (or the only one) has 0.
    pub start_time: f64,
    /// Display-matrix rotation in degrees counter-clockwise, as ffprobe's `rotation` reports
    /// it, normalised to 0, 90, 180 or 270 (ffprobe's -90 is 270). 0 when the stream has no
    /// display matrix or its angle is not a multiple of 90. `width` and `height` stay the
    /// stored (coded) size; [`ProbeInfo::display_size`] is the size players show
    /// (`RULE_ROTATION_KEPT`).
    pub rotation: u32,
    /// True when `avg_frame_rate` was replaced by the nominal `r_frame_rate` because the
    /// source's frame timing is irregular (`RULE_VFR_NOMINAL_RATE`).
    pub variable_frame_rate: bool,
    /// ffprobe `color_transfer` (`"bt709"`, `"smpte2084"` = HDR10/PQ, `"arib-std-b67"` =
    /// HLG, ...); `None` when not reported or `"unknown"`.
    pub color_transfer: Option<String>,
    /// Codec name of every audio stream in file order (`audio_codec` is the first one);
    /// empty when there is no audio. More than one makes the Classic engine keep them all
    /// (`RULE_ALL_AUDIO_TRACKS`).
    pub audio_codecs: Vec<String>,
    /// ffprobe `field_order` of the video (`"progressive"`, `"tt"`, `"bb"`, `"tb"`, `"bt"`);
    /// `None` when not reported. See [`ProbeInfo::interlaced`] (`RULE_DEINTERLACE`).
    pub field_order: Option<String>,
    /// Only this part of the file is rendered ([`ProbeInfo::part`]); `duration` is then the
    /// part's length. `None` as ffprobe reads it.
    pub cut: Option<Cut>,
}

/// A part of a clip in seconds from its start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cut {
    pub start: f64,
    pub end: f64,
}

/// Which part of a clip to render, as it is chosen: the same choice fits clips of any length.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Part {
    #[default]
    Whole,
    /// Its first seconds.
    First(f64),
    /// Its last seconds.
    Last(f64),
    /// From one time to another, in seconds.
    Between(f64, f64),
}

/// Shorter parts are not rendered: a few frames, so the blur has something to work with.
pub const PART_MIN: f64 = 0.1;

impl Part {
    /// The part of a clip that is `length` seconds long; `None` for all of it (also when the
    /// part would be the whole clip or makes no sense for it).
    pub fn cut(self, length: f64) -> Option<Cut> {
        let (a, b) = match self {
            Part::Whole => return None,
            Part::First(s) => (0.0, s),
            Part::Last(s) => (length - s, length),
            Part::Between(a, b) => (a, b),
        };
        if !(a.is_finite() && b.is_finite() && length > PART_MIN) {
            return None;
        }
        let end = b.clamp(PART_MIN, length);
        let start = a.clamp(0.0, end - PART_MIN);
        // (a few milliseconds are rounding, not a cut)
        (start > 0.005 || end < length - 0.005).then_some(Cut { start, end })
    }
}

impl Cut {
    pub fn length(self) -> f64 {
        self.end - self.start
    }

    /// For file names: `"0m31-0m52"`, with tenths where they matter (`"0m31.5-0m52"`).
    pub fn name_text(self) -> String {
        let t = |s: f64| {
            let tenths = (s * 10.0).round() as u64;
            let (m, s, d) = (tenths / 600, tenths % 600 / 10, tenths % 10);
            if d == 0 {
                format!("{m}m{s:02}")
            } else {
                format!("{m}m{s:02}.{d}")
            }
        };
        format!("{}-{}", t(self.start), t(self.end))
    }
}

impl ProbeInfo {
    /// This clip with only `part` of it to render.
    pub fn part(&self, part: Part) -> ProbeInfo {
        let mut p = self.clone();
        p.cut = part.cut(self.duration);
        if let Some(c) = p.cut {
            p.duration = c.length();
            if c.start > 0.0 {
                // The video's later start only matters at the start of the file.
                p.start_time = (self.start_time - c.start).max(0.0);
            }
        }
        p
    }

    /// True when ffprobe reports an interlaced field order (`tt`, `bb`, `tb`, `bt`).
    pub fn interlaced(&self) -> bool {
        matches!(self.field_order.as_deref(), Some("tt" | "bb" | "tb" | "bt"))
    }

    /// The size players show: `width x height` swapped for a 90 or 270 degree rotation.
    pub fn display_size(&self) -> (u32, u32) {
        if self.rotation % 180 == 90 {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }

    /// True for an HDR transfer (PQ / HDR10 or HLG).
    pub fn is_hdr(&self) -> bool {
        matches!(
            self.color_transfer.as_deref(),
            Some("smpte2084" | "arib-std-b67")
        )
    }

    /// `"60"` for whole rates, otherwise up to 3 decimals without trailing zeros
    /// (`"59.94"`, `"29.97"`), like the Python `ProbeInfo.fps_text`.
    pub fn fps_text(&self) -> String {
        if self.fps.den == 1 {
            return self.fps.num.to_string();
        }
        let text = format!("{:.3}", self.fps.to_f64());
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }

    /// One-line summary for the queue's Source column: `"1440p60 · 0:10 · HEVC"`. The
    /// height is the displayed one; a picture displayed taller than wide is named by its
    /// width and marked portrait (`"2160p60 portrait · 0:10 · HEVC"` for a phone's rotated
    /// 3840x2160 recording); HDR sources add `HDR` after the codec.
    pub fn details(&self) -> String {
        self.details_variants()[0].clone()
    }

    /// [`ProbeInfo::details`] and shorter forms for a narrow column, longest first; the
    /// size, `portrait` and `HDR` stay in all of them: `"2160p60 portrait · 0:10 · HEVC HDR"`,
    /// `"2160p60 portrait · HEVC HDR"`, `"2160p60 portrait HDR"`, `"2160p portrait HDR"`
    /// (`"1440p60 · 0:10 · HEVC"` ... `"1440p"` for a plain landscape SDR clip).
    pub fn details_variants(&self) -> [String; 4] {
        let (w, h) = self.display_size();
        let (lines, portrait) = if h > w { (w, " portrait") } else { (h, "") };
        let size = format!("{lines}p{}{portrait}", self.fps_text());
        let hdr = if self.is_hdr() { " HDR" } else { "" };
        let codec = codec_label(&self.codec);
        [
            format!(
                "{size} \u{b7} {} \u{b7} {codec}{hdr}",
                fmt_dur(self.duration)
            ),
            format!("{size} \u{b7} {codec}{hdr}"),
            format!("{size}{hdr}"),
            format!("{lines}p{portrait}{hdr}"),
        ]
    }
}

/// Display name of an ffprobe codec name.
fn codec_label(codec: &str) -> String {
    match codec {
        "h264" => "H.264".into(),
        "hevc" => "HEVC".into(),
        "av1" => "AV1".into(),
        "vp9" => "VP9".into(),
        "prores" => "ProRes".into(),
        other => other.to_uppercase(),
    }
}

/// Frame rate from one ffprobe field (Python `parse_fps`): positive and at most 2000.
pub fn parse_fps(value: Option<&str>) -> Result<Rational> {
    let text = value.unwrap_or("");
    if text.is_empty() || text == "0/0" || text == "N/A" {
        return Err(Error::Ffmpeg("missing frame rate".into()));
    }
    match Rational::parse(text) {
        Some(fps) if fps.is_positive() && !fps.gt_int(2000) => Ok(fps),
        _ => Err(Error::Ffmpeg(format!("invalid frame rate: {text}"))),
    }
}

/// `avg_frame_rate`, else `r_frame_rate` (Python `select_fps`).
pub fn select_fps(avg_frame_rate: Option<&str>, real_frame_rate: Option<&str>) -> Result<Rational> {
    parse_fps(avg_frame_rate)
        .or_else(|_| parse_fps(real_frame_rate))
        .map_err(|_| Error::Ffmpeg("FFprobe did not report a usable frame rate".into()))
}

/// Largest relative distance of `avg_frame_rate` from a standard `r_frame_rate` at which the
/// source is read as a constant-rate recording with irregular timing (`RULE_VFR_NOMINAL_RATE`).
const NOMINAL_RATE_TOLERANCE: f64 = 0.05;

/// Largest relative distance at which a measured average is snapped to the nearest standard
/// rate when `r_frame_rate` gives no usable hint (`RULE_VFR_NOMINAL_RATE`).
const SNAP_TOLERANCE: f64 = 0.02;

/// Capture rates real recorders use (`RULE_VFR_NOMINAL_RATE`).
const STANDARD_RATES: [(i64, i64); 28] = [
    (10, 1),
    (12, 1),
    (15, 1),
    (20, 1),
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (48000, 1001),
    (48, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
    (72, 1),
    (75, 1),
    (90, 1),
    (100, 1),
    (120000, 1001),
    (120, 1),
    (144, 1),
    (165, 1),
    (180, 1),
    (200, 1),
    (240000, 1001),
    (240, 1),
    (300, 1),
    (360, 1),
];

fn standard_rates() -> impl Iterator<Item = Rational> {
    STANDARD_RATES
        .iter()
        .filter_map(|&(n, d)| Rational::new(n, d))
}

fn is_standard_rate(r: Rational) -> bool {
    standard_rates().any(|s| s == r)
}

fn rel_distance(a: Rational, b: Rational) -> f64 {
    (a.to_f64() / b.to_f64() - 1.0).abs()
}

/// The frame rate both engines render at (the Flow blur adapter hands it to fmb-native):
/// [`select_fps`] (Python), except `RULE_VFR_NOMINAL_RATE`. With a usable `avg_frame_rate`
/// that is not itself a standard rate (and differs from `r_frame_rate`), in this order:
/// 1. `r_frame_rate` is a standard rate and the average lies within 5 % of it (Galaxy S24
///    Ultra: 59.43 or 59.74 average for 60/1; a 60.05 average for 60/1), or below it with
///    avg < r <= 1.5 avg (heavy drops): `r_frame_rate`. The engines fill the holes (more
///    frames, steady cadence) instead of slowing the clip's rate to the average.
/// 2. Otherwise, the average lies within 2 % of a standard rate: the nearest one (recorders
///    that write junk such as 59/1 or 90000/1 into `r_frame_rate`).
/// 3. Otherwise the average (Python).
///
/// The second value is true when the result is not the reported average. The average gave
/// an output rate no player expects and a mixer cadence that does not divide the
/// interpolated rate.
pub fn select_source_fps(
    avg_frame_rate: Option<&str>,
    real_frame_rate: Option<&str>,
) -> Result<(Rational, bool)> {
    let chosen = select_fps(avg_frame_rate, real_frame_rate)?;
    let Ok(avg) = parse_fps(avg_frame_rate) else {
        return Ok((chosen, false));
    };
    let real = parse_fps(real_frame_rate).ok();
    if Some(avg) == real || is_standard_rate(avg) {
        return Ok((avg, false));
    }
    if let Some(r) = real.filter(|r| is_standard_rate(*r))
        && (rel_distance(avg, r) <= NOMINAL_RATE_TOLERANCE
            || (r.to_f64() > avg.to_f64() && r.to_f64() <= 1.5 * avg.to_f64()))
    {
        return Ok((r, true));
    }
    let nearest = standard_rates()
        .map(|s| (rel_distance(avg, s), s))
        .min_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((d, s)) = nearest
        && d <= SNAP_TOLERANCE
    {
        return Ok((s, true));
    }
    Ok((avg, false))
}

/// ffprobe's display-matrix `rotation` (side data of the stream) normalised to 0, 90, 180 or
/// 270; 0 when absent or not a multiple of 90.
fn rotation_of(video: &serde_json::Value) -> u32 {
    use serde_json::Value;
    let Some(list) = video.get("side_data_list").and_then(Value::as_array) else {
        return 0;
    };
    list.iter()
        .filter_map(|d| d.get("rotation").and_then(py::float))
        .find(|r| r.is_finite())
        .map(|r| r.round() as i64)
        .filter(|r| r % 90 == 0)
        .map_or(0, |r| r.rem_euclid(360) as u32)
}

const METADATA: &str = "Unsupported or incomplete video metadata: ";

/// ffprobe's `-of json` output to [`ProbeInfo`] (Python `probe_media` after the process
/// ran), including its error messages. `size_bytes` is left 0.
pub fn parse_probe_output(returncode: i64, stdout: &str, stderr: &str) -> Result<ProbeInfo> {
    if returncode != 0 {
        let message = stderr.trim();
        let message = if message.is_empty() {
            "ffprobe failed"
        } else {
            message
        };
        let last = message
            .split([
                '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}',
                '\u{2029}',
            ])
            .next_back()
            .unwrap_or(message);
        return Err(Error::Ffmpeg(last.to_string()));
    }
    parse_metadata(stdout).map_err(|e| Error::Ffmpeg(format!("{METADATA}{e}")))
}

/// Deliberate difference (`RULE_PROBE_FAILURE_WORDING`): when ffprobe itself fails (a
/// damaged or truncated file, not a video), the message says what that means for the user
/// and keeps ffprobe's last line in brackets; Python showed only ffprobe's line ("Invalid data
/// found when processing input"). `parse_probe_output` keeps Python's text (parity fixtures).
pub const RULE_PROBE_FAILURE_WORDING: &str =
    "This file is damaged or is not a video ffmpeg can read";

fn probe_failure(code: i64, e: crate::Error, input: &Path) -> crate::Error {
    match e {
        crate::Error::Ffmpeg(text) if code != 0 => {
            // ffprobe starts its line with the input path, which the message already names.
            let path = format!("{}: ", input.display());
            let text = text.strip_prefix(&path).unwrap_or(&text);
            crate::Error::Ffmpeg(format!("{RULE_PROBE_FAILURE_WORDING} (ffprobe: {text})"))
        }
        other => other,
    }
}

/// The body of Python's `try:` block; errors carry Python's exception text.
fn parse_metadata(stdout: &str) -> std::result::Result<ProbeInfo, String> {
    use serde_json::Value;
    let data: Value = serde_json::from_str(stdout).map_err(|e| e.to_string())?;
    let empty = Vec::new();
    let streams = data
        .get("streams")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let video = streams
        .iter()
        .find(|s| {
            s.get("codec_type").and_then(Value::as_str) == Some("video")
                && !s
                    .get("disposition")
                    .and_then(|d| d.get("attached_pic"))
                    .is_some_and(py::truthy)
        })
        // Python: StopIteration, whose text is empty.
        .ok_or_else(String::new)?;
    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"));
    let format_duration = data.get("format").and_then(|f| f.get("duration"));
    let duration = [video.get("duration"), format_duration]
        .into_iter()
        .flatten()
        .filter_map(py::float)
        .find(|d| d.is_finite() && *d > 0.0)
        .ok_or("duration is unavailable")?;
    let dimension = |key: &str| -> std::result::Result<i128, String> {
        py::int(video.get(key).ok_or_else(|| format!("'{key}'"))?)
    };
    let (width, height) = (dimension("width")?, dimension("height")?);
    if width <= 0 || height <= 0 {
        return Err("invalid video dimensions".into());
    }
    let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else {
        return Err("invalid video dimensions".into());
    };
    let (fps, variable_frame_rate) = select_source_fps(
        video.get("avg_frame_rate").and_then(Value::as_str),
        video.get("r_frame_rate").and_then(Value::as_str),
    )
    .map_err(|e| e.to_string())?;
    let codec = match video.get("codec_name") {
        Some(v) if py::truthy(v) => py::str_of(v),
        _ => "unknown".to_string(),
    };
    let audio_codec = audio.map(|a| py::str_of(a.get("codec_name").unwrap_or(&Value::Null)));
    let pixel_format = video
        .get("pix_fmt")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let video_stream_index = match video.get("index") {
        Some(v) => u32::try_from(py::int(v)?).ok(),
        None => None,
    };
    // Not read by the Python app: never an error, anything unusable is 0. ffmpeg subtracts
    // the container start (`format.start_time`, the earliest stream's start) from every
    // stream, so the video reaches the filter graph at `video start - container start`;
    // only that difference is an offset (0 when the video is the earliest stream).
    let start_of = |v: Option<&Value>| v.and_then(py::float).filter(|t| t.is_finite());
    let container_start = start_of(data.get("format").and_then(|f| f.get("start_time")))
        .or_else(|| {
            streams
                .iter()
                .filter_map(|s| start_of(s.get("start_time")))
                .reduce(f64::min)
        })
        .unwrap_or(0.0);
    let start_time = start_of(video.get("start_time"))
        .map(|t| t - container_start)
        .filter(|t| t.is_finite() && *t > 0.0)
        .unwrap_or(0.0);
    Ok(ProbeInfo {
        width,
        height,
        fps,
        duration,
        codec,
        audio_codec,
        pixel_format,
        video_stream_index,
        size_bytes: 0,
        start_time,
        rotation: rotation_of(video),
        variable_frame_rate,
        color_transfer: video
            .get("color_transfer")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty() && *t != "unknown")
            .map(str::to_owned),
        audio_codecs: streams
            .iter()
            .filter(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
            .map(|a| py::str_of(a.get("codec_name").unwrap_or(&Value::Null)))
            .collect(),
        field_order: video
            .get("field_order")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty() && *t != "unknown")
            .map(str::to_owned),
        cut: None,
    })
}

/// Runs ffprobe on `input` (Python `probe_media` rules: cover art skipped, duration
/// fallback from stream to format, avg_frame_rate then r_frame_rate).
pub fn probe(input: &Path) -> Result<ProbeInfo> {
    probe_with(crate::tools::ffprobe_path(), input)
}

/// [`probe`] with an explicit ffprobe executable.
pub fn probe_with(ffprobe: &Path, input: &Path) -> Result<ProbeInfo> {
    let mut cmd = tools::command(ffprobe, false);
    cmd.args([
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
    ])
    .arg(input);
    let out = tools::run_with_timeout(&cmd, Duration::from_secs(30), "ffprobe")?;
    let code = tools::exit_code(out.status);
    let mut info = parse_probe_output(
        code,
        &String::from_utf8_lossy(&out.stdout),
        &String::from_utf8_lossy(&out.stderr),
    )
    .map_err(|e| probe_failure(code, e, input))?;
    info.size_bytes = std::fs::metadata(input).map(|m| m.len()).unwrap_or(0);
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(fps: Rational) -> ProbeInfo {
        ProbeInfo {
            width: 2560,
            height: 1440,
            fps,
            duration: 10.2,
            codec: "hevc".into(),
            audio_codec: Some("aac".into()),
            pixel_format: Some("yuv420p".into()),
            video_stream_index: Some(0),
            start_time: 0.0,
            size_bytes: 1,
            ..Default::default()
        }
    }

    #[test]
    fn parts_of_a_clip() {
        let cut = |p: Part| p.cut(180.0).map(|c| (c.start, c.end));
        assert_eq!(cut(Part::Whole), None);
        assert_eq!(cut(Part::First(30.0)), Some((0.0, 30.0)));
        assert_eq!(cut(Part::Last(30.0)), Some((150.0, 180.0)));
        assert_eq!(cut(Part::Between(31.0, 52.0)), Some((31.0, 52.0)));
        // longer than the clip: all of it
        assert_eq!(cut(Part::Last(500.0)), None);
        assert_eq!(cut(Part::Between(-3.0, 500.0)), None);
        // the wrong way round or past the end: never empty
        assert_eq!(
            cut(Part::Between(52.0, 31.0)),
            Some((31.0 - PART_MIN, 31.0))
        );
        assert_eq!(
            cut(Part::Between(300.0, 400.0)),
            Some((180.0 - PART_MIN, 180.0))
        );
        assert_eq!(cut(Part::First(f64::NAN)), None);
        let text = |a, b| Cut { start: a, end: b }.name_text();
        assert_eq!(text(31.0, 52.0), "0m31-0m52");
        assert_eq!(text(150.25, 180.0), "2m30.3-3m00");
        let p = ProbeInfo {
            duration: 180.0,
            start_time: 0.03,
            ..Default::default()
        };
        let q = p.part(Part::Last(30.0));
        assert_eq!((q.duration, q.start_time), (30.0, 0.0));
        assert_eq!(p.part(Part::First(30.0)).start_time, 0.03);
        assert_eq!(p.part(Part::Whole), p);
    }

    #[test]
    fn probe_failure_is_worded_for_users() {
        let e = parse_probe_output(
            1,
            "",
            "x\nC:\\v\\a.mp4: Invalid data found when processing input",
        )
        .unwrap_err();
        assert_eq!(
            probe_failure(1, e, Path::new("C:\\v\\a.mp4")).to_string(),
            "This file is damaged or is not a video ffmpeg can read (ffprobe: Invalid data \
             found when processing input)"
        );
        // Metadata errors (exit code 0) keep Python's text.
        let e = parse_probe_output(0, "nope", "").unwrap_err();
        assert!(
            probe_failure(0, e, Path::new("a.mp4"))
                .to_string()
                .starts_with(METADATA)
        );
    }

    #[test]
    fn fps_text_and_details() {
        assert_eq!(info(Rational::from_int(60)).fps_text(), "60");
        assert_eq!(
            info(Rational::new(60000, 1001).unwrap()).fps_text(),
            "59.94"
        );
        assert_eq!(
            info(Rational::new(30000, 1001).unwrap()).fps_text(),
            "29.97"
        );
        assert_eq!(info(Rational::new(121, 2).unwrap()).fps_text(), "60.5");
        assert_eq!(
            info(Rational::from_int(60)).details(),
            "1440p60 \u{b7} 0:10 \u{b7} HEVC"
        );
    }

    fn video(extra: serde_json::Value) -> serde_json::Value {
        let mut v = serde_json::json!({"codec_type": "video", "index": 2, "width": 1920,
            "height": 1080, "avg_frame_rate": "60000/1001", "codec_name": "h264"});
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    }

    fn parse(streams: serde_json::Value, duration: serde_json::Value) -> Result<ProbeInfo> {
        let text =
            serde_json::json!({"streams": streams, "format": {"duration": duration}}).to_string();
        parse_probe_output(0, &text, "")
    }

    #[test]
    fn frame_rate_selection() {
        assert_eq!(
            select_fps(Some("60000/1001"), Some("60/1")).unwrap(),
            Rational::new(60000, 1001).unwrap()
        );
        assert_eq!(
            select_fps(Some("0/0"), Some("24000/1001")).unwrap(),
            Rational::new(24000, 1001).unwrap()
        );
        assert!(select_fps(Some("0/0"), None).is_err());
    }

    #[test]
    fn stream_duration_falls_back_to_container() {
        use serde_json::json;
        for d in [
            json!("N/A"),
            json!("nan"),
            json!("inf"),
            json!("-2"),
            json!(null),
            json!("0"),
        ] {
            let p = parse(json!([video(json!({"duration": d}))]), json!("12.5")).unwrap();
            assert_eq!(p.duration, 12.5);
        }
        for d in ["N/A", "nan", "inf", "-1", "0"] {
            let e = parse(json!([video(json!({}))]), json!(d))
                .unwrap_err()
                .to_string();
            assert!(e.contains("duration is unavailable"), "{e}");
        }
    }

    #[test]
    fn cover_art_is_skipped() {
        use serde_json::json;
        let cover = video(
            json!({"index": 0, "disposition": {"attached_pic": 1}, "width": 500, "height": 500}),
        );
        let p = parse(json!([cover, video(json!({}))]), json!("12.5")).unwrap();
        assert_eq!((p.width, p.video_stream_index), (1920, Some(2)));
        let only_cover = video(json!({"disposition": {"attached_pic": 1}}));
        assert!(parse(json!([only_cover]), json!("12.5")).is_err());
    }

    #[test]
    fn video_start_time_is_read_leniently() {
        use serde_json::json;
        for (v, want) in [
            (json!("0.032031"), 0.032031),
            (json!("0.000000"), 0.0),
            (json!("N/A"), 0.0),
            (json!("-0.5"), 0.0),
            (json!("nan"), 0.0),
            (json!(1.5), 1.5),
        ] {
            let audio = json!({"codec_type": "audio", "start_time": "0.000000"});
            let p = parse(
                json!([video(json!({"start_time": v})), audio]),
                json!("12.5"),
            )
            .unwrap();
            assert_eq!(p.start_time, want, "{v}");
        }
        let p = parse(json!([video(json!({}))]), json!("12.5")).unwrap();
        assert_eq!(p.start_time, 0.0);
    }

    fn parse_with_format(streams: serde_json::Value, format_start: serde_json::Value) -> f64 {
        let text = serde_json::json!({"streams": streams,
            "format": {"duration": "12.5", "start_time": format_start}})
        .to_string();
        parse_probe_output(0, &text, "").unwrap().start_time
    }

    #[test]
    fn video_start_is_relative_to_the_container_start() {
        use serde_json::json;
        let audio = |t: serde_json::Value| json!({"codec_type": "audio", "start_time": t});
        let v = |t: &str| video(json!({"start_time": t}));
        // OBS: audio at 0, video at 0.032 -> 0.032.
        let obs = json!([v("0.032031"), audio(json!("0.000000"))]);
        assert_eq!(parse_with_format(obs.clone(), json!("0.000000")), 0.032031);
        // Without format.start_time the earliest stream is the reference.
        assert_eq!(parse(obs, json!("12.5")).unwrap().start_time, 0.032031);
        // Audio after the video: the video is the earliest stream -> no offset.
        let late_audio = json!([v("0.032031"), audio(json!("0.100000"))]);
        assert_eq!(
            parse_with_format(late_audio.clone(), json!("0.032031")),
            0.0
        );
        assert_eq!(parse(late_audio, json!("12.5")).unwrap().start_time, 0.0);
        // No audio: the video defines the container start.
        assert_eq!(
            parse_with_format(json!([v("0.032031")]), json!("0.032031")),
            0.0
        );
        assert_eq!(
            parse(json!([v("0.032031")]), json!("12.5"))
                .unwrap()
                .start_time,
            0.0
        );
        // A negative container start moves the video later; an unusable one falls back.
        let neg = json!([v("0.000000"), audio(json!("-0.050000"))]);
        assert!((parse_with_format(neg.clone(), json!("-0.050000")) - 0.05).abs() < 1e-12);
        assert!((parse_with_format(neg, json!("N/A")) - 0.05).abs() < 1e-12);
    }

    /// RULE_VFR_NOMINAL_RATE: expected values worked out by hand.
    #[test]
    fn nominal_rate_replaces_a_measured_average_close_to_it() {
        let r = |n, d| Rational::new(n, d).unwrap();
        let cases = [
            // S24 Ultra: 59.43 average, 60 nominal (0.95 % off) -> 60.
            ("26775000/450511", "60/1", r(60, 1), true),
            // The owner's S24 Ultra clip: 59.74 average (closer to 59.94 than 60) -> r's 60.
            ("5943750/99499", "60/1", r(60, 1), true),
            // 6 of 300 frames dropped: 58.8 (2 % off) -> 60.
            ("294/5", "60/1", r(60, 1), true),
            ("2997/100", "30000/1001", r(30000, 1001), true),
            // Averages slightly above a standard r -> r.
            ("71040/1183", "60/1", r(60, 1), true),
            ("11850/197", "60/1", r(60, 1), true),
            // Heavy drops (25 % / 19 %) under a standard r: the nominal rate, holes filled.
            ("13440/299", "60/1", r(60, 1), true),
            ("195/4", "60/1", r(60, 1), true),
            // A standard average is a real rate (NTSC) -> Python.
            ("60000/1001", "60/1", r(60000, 1001), false),
            ("24000/1001", "24000/1001", r(24000, 1001), false),
            // Junk r_frame_rate (59/1, 90000/1, 1001/17): the average snapped to the nearest
            // standard rate within 2 %.
            ("29628000/501011", "59/1", r(60000, 1001), true),
            ("15041250/253423", "59/1", r(60000, 1001), true),
            ("723210000/12066581", "90000/1", r(60000, 1001), true),
            ("26775000/450511", "1001/17", r(60000, 1001), true),
            // Far from any standard rate and no usable r -> the average.
            ("4400/100", "90000/1", r(44, 1), false),
            ("4400/100", "4400/100", r(44, 1), false),
            ("0/0", "60/1", r(60, 1), false),
        ];
        for (avg, real, want, vfr) in cases {
            assert_eq!(
                select_source_fps(Some(avg), Some(real)).unwrap(),
                (want, vfr),
                "{avg} {real}"
            );
        }
    }

    /// RULE_ROTATION_KEPT: the display matrix angle, its normalisation and the shown size.
    #[test]
    fn rotation_and_display_size() {
        use serde_json::json;
        for (rotation, want) in [
            (json!(-90), 270),
            (json!(90), 90),
            (json!(-180), 180),
            (json!(180), 180),
            (json!(270), 270),
            (json!(-270), 90),
            (json!(0), 0),
            (json!(45), 0),
            (json!("-90.00"), 270),
        ] {
            let side = json!([{"side_data_type": "Display Matrix", "rotation": rotation}]);
            let p = parse(
                json!([video(
                    json!({"width": 3840, "height": 2160, "side_data_list": side})
                )]),
                json!("10"),
            )
            .unwrap();
            assert_eq!(p.rotation, want, "{rotation}");
            let shown = if want % 180 == 90 {
                (2160, 3840)
            } else {
                (3840, 2160)
            };
            assert_eq!(p.display_size(), shown);
        }
        let p = parse(json!([video(json!({}))]), json!("10")).unwrap();
        assert_eq!((p.rotation, p.display_size()), (0, (1920, 1080)));
    }

    #[test]
    fn phone_clip_probe_and_details() {
        use serde_json::json;
        // The S24 Ultra clip as ffprobe reports it (fields the probe reads).
        let side = json!([{"side_data_type": "Display Matrix", "rotation": -90}]);
        let v = json!({"codec_type": "video", "index": 0, "codec_name": "hevc",
            "width": 3840, "height": 2160, "pix_fmt": "yuv420p", "color_transfer": "bt709",
            "r_frame_rate": "60/1", "avg_frame_rate": "26775000/450511",
            "duration": "10.011356", "side_data_list": side});
        let p = parse(json!([v]), json!("10.011356")).unwrap();
        assert_eq!(p.fps, Rational::from_int(60));
        assert!(p.variable_frame_rate);
        assert_eq!(p.rotation, 270);
        assert!(!p.is_hdr());
        assert_eq!(p.details(), "2160p60 portrait \u{b7} 0:10 \u{b7} HEVC");
        let hdr = ProbeInfo {
            width: 1280,
            height: 720,
            color_transfer: Some("smpte2084".into()),
            ..info(Rational::from_int(60))
        };
        assert!(hdr.is_hdr());
        assert_eq!(hdr.details(), "720p60 \u{b7} 0:10 \u{b7} HEVC HDR");
        let phone_hdr = ProbeInfo {
            color_transfer: Some("smpte2084".into()),
            ..p.clone()
        };
        assert_eq!(
            phone_hdr.details_variants(),
            [
                "2160p60 portrait \u{b7} 0:10 \u{b7} HEVC HDR",
                "2160p60 portrait \u{b7} HEVC HDR",
                "2160p60 portrait HDR",
                "2160p portrait HDR"
            ]
        );
        // Interlacing and every audio track's codec are read too.
        let two = parse(
            json!([
                video(json!({"field_order": "tt"})),
                {"codec_type": "audio", "codec_name": "aac"},
                {"codec_type": "audio", "codec_name": "opus"}
            ]),
            json!("10"),
        )
        .unwrap();
        assert!(two.interlaced());
        assert_eq!(two.audio_codecs, ["aac", "opus"]);
        assert_eq!(two.audio_codec.as_deref(), Some("aac"));
        for (t, want) in [("unknown", None), ("arib-std-b67", Some("arib-std-b67"))] {
            let p = parse(json!([video(json!({"color_transfer": t}))]), json!("10")).unwrap();
            assert_eq!(p.color_transfer.as_deref(), want);
        }
    }

    #[test]
    fn failed_ffprobe_reports_its_last_line() {
        let e =
            parse_probe_output(1, "", "Error opening input\nclip.mp4: No such file\n").unwrap_err();
        assert_eq!(e.to_string(), "clip.mp4: No such file");
        assert_eq!(
            parse_probe_output(1, "", "  ").unwrap_err().to_string(),
            "ffprobe failed"
        );
    }
}
