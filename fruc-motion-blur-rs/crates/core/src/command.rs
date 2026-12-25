//! ffmpeg argument lists of the Classic engine and output naming. Must equal the Python
//! output argument for argument (golden fixtures in `tests/fixtures/`).

use std::fs::OpenOptions;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::error::{Error, Result};
use crate::probe::ProbeInfo;
use crate::rational::Rational;
use crate::settings::{Codec, Engine, Settings};

/// Audio codecs copied into the output as they are; anything else becomes AAC 320k.
const COPYABLE_AUDIO: [&str; 4] = ["aac", "ac3", "eac3", "mp3"];

/// `f"{x:.2f}".rstrip("0").rstrip(".")`.
fn two_decimals_trimmed(x: f64) -> String {
    let text = format!("{x:.2}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text
    }
}

/// Frame rate as used in output names: `"60"` for whole rates, otherwise up to 2 decimals
/// without trailing zeros (`"59.94"`, `"23.98"`), like the Python `fps_filename_text`.
pub fn fps_filename_text(fps: Rational) -> String {
    if fps.den == 1 {
        return fps.num.to_string();
    }
    two_decimals_trimmed(fps.to_f64())
}

fn rate(r: Option<Rational>) -> String {
    // Products of a real frame rate and a multiplier never overflow; "0/1" is unreachable.
    r.unwrap_or_default().to_string()
}

/// Whole microseconds by which the video stream starts after 0 (`ProbeInfo::start_time`);
/// 0 when it starts at 0 or earlier.
fn start_offset_us(probe: &ProbeInfo) -> i64 {
    let us = (probe.start_time * 1e6).round();
    if us.is_finite() && us >= 1.0 {
        // Saturating cast; real offsets are far below.
        us as i64
    } else {
        0
    }
}

/// The frame rate of the rendered video, for both engines: the source's, unless
/// `s.output_fps` is set and the source is faster than it by more than 0.5 fps (a rate is
/// never raised); then `output_fps/1`, or for an NTSC-family source (denominator 1001) that
/// is a whole multiple of `output_fps x 1000/1001` that NTSC rate (119.88 -> 59.94,
/// 239.76 -> 119.88), so each output frame mixes a whole number of interpolated frames.
///
/// `RULE_FLOW_WHOLE_RATIO`: the Flow blur engine (fmb-native) makes one output frame from
/// every n-th source frame, so it lowers the rate only when the source rate is a whole
/// multiple of that rate (120 -> 60, 240 -> 60, 119.88 -> 59.94, 120 -> 30); otherwise
/// (144 -> 60, 100 -> 60) it keeps the source rate and [`output_rate_note`] says why.
/// The output name, the plan labels and the rate handed to the engine all come from here,
/// so the name carries the rate actually written.
pub fn output_rate(probe: &ProbeInfo, s: &Settings) -> Rational {
    if let Some(r) = doubled_rate(probe, s) {
        return r;
    }
    match requested_rate(probe, s) {
        Some(r) if s.engine == Engine::Fruc || whole_ratio(probe.fps, r) => r,
        _ => probe.fps,
    }
}

/// Twice the source's rate when `s.double_fps` asks for it: Flow blur only (RIFE makes the frames
/// in between), and not beyond `s.output_fps` (120 when that is 0).
fn doubled_rate(probe: &ProbeInfo, s: &Settings) -> Option<Rational> {
    let most = if s.output_fps == 0 { 120 } else { s.output_fps };
    let fits = probe.fps.to_f64() * 2.0 <= f64::from(most) + 0.5;
    if s.engine != Engine::Native || !s.double_fps || !fits {
        return None;
    }
    Rational::new(probe.fps.num.checked_mul(2)?, probe.fps.den)
}

/// The reduced rate `s.output_fps` asks for on this source (see [`output_rate`]), whichever
/// engine renders it; `None` when the source rate stays.
fn requested_rate(probe: &ProbeInfo, s: &Settings) -> Option<Rational> {
    if s.output_fps == 0 || probe.fps.to_f64() <= f64::from(s.output_fps) + 0.5 {
        return None;
    }
    let ntsc = i64::from(s.output_fps) * 1000;
    if probe.fps.den == 1001
        && probe.fps.num % ntsc == 0
        && let Some(r) = Rational::new(ntsc, 1001)
    {
        return Some(r);
    }
    Some(Rational::from_int(i64::from(s.output_fps)))
}

/// True when `source` is a whole multiple of `out` (both reduced, positive).
fn whole_ratio(source: Rational, out: Rational) -> bool {
    let a = i128::from(source.num) * i128::from(out.den);
    let b = i128::from(source.den) * i128::from(out.num);
    b > 0 && a % b == 0
}

/// Why the rate `s.output_fps` asks for is not used on this source (`RULE_FLOW_WHOLE_RATIO`:
/// Flow blur and a source rate that is not a whole multiple of it); `None` when the
/// requested rate is used or nothing was requested. Shown by `fmb --dry-run`, in the GUI's
/// Log tab preview and logged when the render starts.
pub fn output_rate_note(probe: &ProbeInfo, s: &Settings) -> Option<String> {
    let wanted = requested_rate(probe, s)?;
    if output_rate(probe, s) == wanted {
        return None;
    }
    Some(format!(
        "Flow blur keeps {} fps: it can only lower the frame rate by a whole factor, and {} \
         is not a multiple of {} (the Classic engine can do this one)",
        fps_filename_text(probe.fps),
        fps_filename_text(probe.fps),
        fps_filename_text(wanted)
    ))
}

/// One line about the frame rate of the output: `"60 fps (source)"` or `"120 -> 60 fps"`
/// (why a requested rate is not used is [`output_rate_note`], also in [`input_notices`]).
pub fn output_rate_text(probe: &ProbeInfo, s: &Settings) -> String {
    let out = output_rate(probe, s);
    let source = fps_filename_text(probe.fps);
    if out != probe.fps {
        format!("{source} \u{2192} {} fps", fps_filename_text(out))
    } else {
        format!("{source} fps (source)")
    }
}

/// `RULE_DEINTERLACE`: the GPU deinterlacer put in front of `fruc_vulkan` for an interlaced
/// source: one frame per frame (the source rate stays), field parity from the stream, every
/// frame (the Vulkan decoder does not always carry the per-frame interlace flag). Measured on
/// a 1080i30 tff clip at 4x: 120 of 120 frames, the comb ratio (adjacent-row / two-row
/// difference) of a moving frame 1.39 without and 0.56 with it.
pub const DEINTERLACE: &str = "bwdif_vulkan=mode=send_frame:parity=auto:deint=all";

/// Largest number of interpolated frames one libplacebo mixer stage takes per output frame
/// (the Python graphs: 6x single stage; 8x and paired 16x mix 4 then 2; paired 12x mixes 6).
const MAX_STAGE_RATIO: f64 = 6.0;
/// Mixed frames per output frame from which pairs are averaged with blend_vulkan first
/// (Python: multiplier >= 12).
const PAIR_FROM_RATIO: f64 = 12.0;
/// libplacebo's frame timing breaks above roughly 1000 fps input.
const MAX_MIXER_INPUT_FPS: f64 = 1000.0;

/// How the interpolated frames are mixed down to the output rate.
struct MixPlan {
    /// Average frame pairs with blend_vulkan before the mixers (the 12x/16x graph).
    paired: bool,
    /// Target rate of each libplacebo mixer stage, the last one is [`output_rate`].
    targets: Vec<Rational>,
}

/// Python's rules (multiplier >= 12 pairs; 8 and 16 use two stages, at twice and once the
/// source rate) expressed through the ratio R = interpolated rate / output rate, so that a
/// reduced output rate stays inside the same limits: pair when R >= 12 (or, for a reduced
/// rate only, when the interpolated rate is above 1000 fps); then add stages at 2x, 4x, ...
/// the output rate until no stage mixes more than 6 frames. With the source rate as output
/// this gives exactly the Python graphs.
fn mix_plan(probe: &ProbeInfo, s: &Settings) -> MixPlan {
    let out = output_rate(probe, s);
    let interpolated = probe.fps.to_f64() * f64::from(s.multiplier);
    // Exact for the source rate as output (R = multiplier).
    let mut ratio = (probe.fps.num as f64 * f64::from(s.multiplier) * out.den as f64)
        / (probe.fps.den as f64 * out.num as f64);
    let reduced = out != probe.fps;
    let paired = ratio >= PAIR_FROM_RATIO || (reduced && interpolated > MAX_MIXER_INPUT_FPS);
    if paired {
        ratio /= 2.0;
    }
    let mut targets = vec![out];
    while ratio > MAX_STAGE_RATIO && targets.len() < 8 {
        ratio /= 2.0;
        let next = targets[0].mul_int(2).unwrap_or(targets[0]);
        targets.insert(0, next);
    }
    MixPlan { paired, targets }
}

/// True when this ffmpeg's Vulkan video decoder (NVIDIA, driver 617.14) decodes the source:
/// H.264 4:2:0 8-bit, HEVC / AV1 / VP9 4:2:0 8- or 10-bit. An unreported codec (`"unknown"`)
/// or pixel format is tried with Vulkan like the Python app did. Anything else (H.264 High 10,
/// 4:2:2 and 4:4:4, ProRes, MPEG-2, VP8, ...) fails the Vulkan hwaccel ("Failed setup for
/// format vulkan"), ffmpeg falls back to software frames and the Vulkan graph stops with
/// "Function not implemented". Uploading software frames is no way out with this ffmpeg build:
/// `hwupload` into the (multiplane) Vulkan frames corrupts the picture (green, even for an
/// upload/download round trip) and `disable_multiplane=1` breaks the Vulkan encoders, so such
/// sources are refused before rendering (`RULE_UNDECODABLE_REFUSED`, [`classic_support_error`]).
pub fn vulkan_decodes(probe: &ProbeInfo) -> bool {
    let pix = probe.pixel_format.as_deref();
    let yuv420_8 = matches!(pix, None | Some("yuv420p" | "yuvj420p"));
    match probe.codec.as_str() {
        "unknown" => true,
        "h264" => yuv420_8,
        "hevc" | "av1" | "vp9" => yuv420_8 || pix == Some("yuv420p10le"),
        _ => false,
    }
}

/// True when the source has more than 8 bits per sample (the Vulkan frames are then P010).
fn ten_bit(probe: &ProbeInfo) -> bool {
    probe.pixel_format.as_deref().is_some_and(high_bit_depth)
}

/// Why the Classic engine cannot render `probe` with `s`, checked before anything runs; `None`
/// when it can (always `None` for the Flow blur engine).
///
/// - `RULE_UNDECODABLE_REFUSED`: the source is not one the Vulkan decoder reads
///   ([`vulkan_decodes`]); Python's render failed at once with "Function not implemented".
/// - `RULE_TEN_BIT_OUTPUT`: an HDR source (PQ or HLG) with H.264: h264_vulkan has no 10-bit
///   profile and an 8-bit H.264 file cannot carry HDR; HEVC and AV1 keep it.
pub fn classic_support_error(probe: &ProbeInfo, s: &Settings) -> Option<String> {
    if s.engine != Engine::Fruc {
        return None;
    }
    if !vulkan_decodes(probe) {
        let format = probe.pixel_format.as_deref().unwrap_or("unknown format");
        return Some(format!(
            "The GPU video decoder cannot read this video ({} {format}). The Classic engine \
             needs H.264 8-bit 4:2:0, or HEVC, AV1 or VP9 4:2:0 8/10-bit: use the Flow blur \
             engine, or convert it first.",
            codec_name(&probe.codec)
        ));
    }
    if s.codec == Codec::H264 && probe.is_hdr() {
        let kind = if probe.color_transfer.as_deref() == Some("arib-std-b67") {
            "HLG"
        } else {
            "HDR10 (PQ)"
        };
        return Some(format!(
            "This video is {kind} HDR. H.264 cannot keep HDR: choose HEVC or AV1 as the output codec."
        ));
    }
    None
}

/// What to change so that [`classic_support_error`] goes away, as a short label for the
/// queue row: `"Use Flow blur"` for a source the GPU decoder cannot read, `"Use HEVC or
/// AV1"` for HDR with H.264. `None` when the Classic engine can render it.
pub fn classic_support_fix(probe: &ProbeInfo, s: &Settings) -> Option<&'static str> {
    classic_support_error(probe, s)?;
    Some(if vulkan_decodes(probe) {
        "Use HEVC or AV1"
    } else {
        "Use Flow blur"
    })
}

/// Notes about what the Classic engine does to an unusual input, logged as
/// [`crate::LogLevel::Notice`] when the render starts (the Flow blur engine logs its own).
pub fn classic_notices(probe: &ProbeInfo, s: &Settings) -> Vec<String> {
    let mut out = Vec::new();
    if s.engine != Engine::Fruc {
        return out;
    }
    if probe.interlaced() {
        out.push(format!(
            "notice: interlaced input (field order {}): deinterlaced on the GPU \
             (bwdif_vulkan, same frame rate) before the interpolation",
            probe.field_order.as_deref().unwrap_or("?")
        ));
    }
    if probe.rotation != 0 {
        let (w, h) = probe.display_size();
        out.push(format!(
            "notice: display rotation {} degrees: rendered in the stored orientation ({}x{}); \
             the MP4 gets the rotation back and plays as {w}x{h}",
            probe.rotation, probe.width, probe.height
        ));
    }
    if probe.variable_frame_rate {
        out.push(format!(
            "notice: irregular frame timing: rendered at the nominal {} fps (gaps are filled \
             by the interpolation)",
            probe.fps_text()
        ));
    }
    if probe.audio_codecs.len() > 1 {
        out.push(format!(
            "notice: {} audio tracks ({}): {}",
            probe.audio_codecs.len(),
            probe.audio_codecs.join(", "),
            if s.merge_audio {
                "merged into one"
            } else {
                "all of them are kept"
            }
        ));
    }
    let out_rate = output_rate(probe, s);
    if out_rate != probe.fps {
        out.push(format!(
            "notice: output frame rate {} fps from a {} fps source",
            fps_filename_text(out_rate),
            probe.fps_text()
        ));
    }
    out
}

/// What a render of `probe` with `s` will do to an unusual input, before anything runs, for
/// previews and `fmb --dry-run`: [`classic_notices`] for Classic; for Flow blur what
/// fmb-native does and logs itself when it runs (HDR tone-mapped to 8-bit SDR, more than 8
/// bits converted to 8, interlaced deinterlaced, rotation kept as metadata, an odd size
/// cropped to even, the nominal rate of an irregular clip), plus [`flow_rate_notices`].
pub fn input_notices(probe: &ProbeInfo, s: &Settings) -> Vec<String> {
    if s.engine == Engine::Fruc {
        return classic_notices(probe, s);
    }
    let mut out = Vec::new();
    if probe.is_hdr() {
        out.push(
            "notice: HDR input: tone-mapped to SDR BT.709, the output is 8-bit SDR (the Classic \
             engine with HEVC or AV1 keeps HDR)"
                .to_string(),
        );
    } else if ten_bit(probe) {
        out.push(format!(
            "notice: {} input is converted to 8 bits",
            probe.pixel_format.as_deref().unwrap_or("high bit depth")
        ));
    }
    if probe.interlaced() {
        out.push("notice: interlaced input: deinterlaced by the decoder (same frame rate)".into());
    }
    if probe.rotation != 0 {
        let (w, h) = probe.display_size();
        out.push(format!(
            "notice: display rotation {} degrees: rendered in the stored orientation ({}x{}); \
             the MP4 gets the rotation back and plays as {w}x{h}",
            probe.rotation, probe.width, probe.height
        ));
    }
    if !probe.width.is_multiple_of(2) || !probe.height.is_multiple_of(2) {
        out.push(format!(
            "notice: odd picture size {}x{}: the output is {}x{}",
            probe.width,
            probe.height,
            probe.width & !1,
            probe.height & !1
        ));
    }
    if probe.variable_frame_rate {
        out.push(format!(
            "notice: irregular frame timing: rendered at the nominal {} fps",
            probe.fps_text()
        ));
    }
    out.extend(flow_rate_notices(probe, s));
    out
}

/// The frame-rate notices of a Flow blur render: the reduced rate it writes, or why a
/// requested rate is not used. `run_job` logs these itself (fmb-native's own "output N/M fps"
/// line is Info level). There is no blur-length notice: fmb-native reaches 2 output frame
/// intervals at any whole ratio (it adds several per-frame blurs per output frame), and
/// `Settings` caps the blur at 200%.
pub fn flow_rate_notices(probe: &ProbeInfo, s: &Settings) -> Vec<String> {
    let mut out = Vec::new();
    let out_rate = output_rate(probe, s);
    if out_rate != probe.fps {
        let step = (probe.fps.to_f64() / out_rate.to_f64()).round().max(1.0);
        out.push(format!(
            "notice: output frame rate {} fps from a {} fps source (one frame per {step} source frames)",
            fps_filename_text(out_rate),
            probe.fps_text()
        ));
    }
    if let Some(note) = output_rate_note(probe, s) {
        out.push(format!("notice: {note}"));
    }
    out
}

/// Display name of an ffprobe codec name for messages.
fn codec_name(codec: &str) -> String {
    match codec {
        "h264" => "H.264".into(),
        "hevc" => "HEVC".into(),
        other => other.to_uppercase(),
    }
}

/// The fruc_vulkan + libplacebo filter graph (Python `filter_chain`).
///
/// fruc_vulkan always interpolates the source rate by the multiplier; the mixers end at
/// [`output_rate`] (see `mix_plan` for the staging). With `output_fps` 0 (or a source not
/// faster than it) this is the Python graph.
///
/// Deliberate difference (`RULE_VIDEO_START_OFFSET`): when the video stream starts after 0
/// (`start_time` > 0, as in many OBS recordings), the graph first rebases the video to 0
/// (`setpts=PTS-STARTPTS`) and at the end moves it back by the same offset
/// (`settb=AVTB,setpts=PTS+<microseconds>`; the render command adds
/// `-enc_time_base:v filter` so the encoder keeps that precision). Python's graph made the
/// libplacebo mixer fill the gap before the first frame with black frames (2x-8x) or shifted
/// the whole video early by the gap (12x/16x).
///
/// Deliberate difference (`RULE_TEN_BIT_OUTPUT`): a source with more than 8 bits per sample
/// rendered to H.264 gets `:format=nv12` on the last libplacebo mixer (h264_vulkan has no
/// 10-bit profile; Python's render failed when opening the encoder). HDR sources never reach
/// this with H.264 ([`classic_support_error`]).
///
/// Deliberate difference (`RULE_DEINTERLACE`): an interlaced source
/// ([`ProbeInfo::interlaced`]) gets [`DEINTERLACE`] right before `fruc_vulkan` (Python
/// interpolated the combed fields as they were).
pub fn filter_chain(probe: &ProbeInfo, s: &Settings) -> String {
    let m = s.multiplier;
    let mut fruc = format!(
        "fruc_vulkan=fps=source_fps*{m}:perf={}:grid={}",
        s.flow_quality.key(),
        s.grid
    );
    if probe.interlaced() {
        // RULE_DEINTERLACE
        fruc = format!("{DEINTERLACE},{fruc}");
    }
    let plan = mix_plan(probe, s);
    let blur = two_decimals_trimmed(s.blur_amount);
    let sep = "\\\\:";
    let mixer = s.mixer.key();
    let mixers: Vec<String> = plan
        .targets
        .iter()
        .map(|target| {
            let mut text = format!("libplacebo=fps={target}:frame_mixer={mixer}");
            if blur != "1" {
                text.push_str(&format!(
                    ":extra_opts=frame_mixer=custom{sep}frame_mixer_preset={mixer}{sep}frame_mixer_blur={blur}"
                ));
            }
            text
        })
        .collect();
    let mut mixer_chain = mixers.join(",");
    if s.codec == Codec::H264 && ten_bit(probe) {
        // RULE_TEN_BIT_OUTPUT
        mixer_chain.push_str(":format=nv12");
    }
    let offset = start_offset_us(probe);
    let rebase = if offset > 0 {
        mixer_chain.push_str(&format!(",settb=AVTB,setpts=PTS+{offset}"));
        "setpts=PTS-STARTPTS,"
    } else {
        ""
    };
    if !plan.paired {
        return format!("{rebase}{fruc},{mixer_chain}");
    }
    // Half the interpolated rate (Python: source rate x multiplier/2, the same value).
    let paired_rate = rate(probe.fps.mul_int(i64::from(m)).and_then(|r| r.div_int(2)));
    let paired_pts = format!("N/(({paired_rate})*TB)");
    let stream = probe
        .video_stream_index
        .map_or_else(|| "v:0".to_string(), |i| i.to_string());
    format!(
        "[0:{stream}]{rebase}{fruc},split=2[even0][odd0];\
         [even0]framestep=2,setpts={paired_pts}[even];\
         [odd0]trim=start_frame=1,framestep=2,setpts={paired_pts}[odd];\
         [even][odd]blend_vulkan=all_mode=average[paired];\
         [paired]{mixer_chain}[outv]"
    )
}

fn path_arg(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// Filters appended to the graph when the encoder takes system-memory frames
/// ([`Codec::classic_downloads`]) and the source has 8 bits per sample.
pub const AV1_DOWNLOAD: &str = "hwdownload,format=nv12";

/// [`AV1_DOWNLOAD`] for a source with more than 8 bits per sample (HDR / Main 10): the
/// Vulkan frames are then P010, and `hwdownload` cannot convert them to nv12 (ffmpeg:
/// "Invalid output format nv12 for hwframe download"). `format=nv12|p010le` does not work:
/// ffmpeg still picks nv12.
pub const AV1_DOWNLOAD_10BIT: &str = "hwdownload,format=p010le";

/// True when an ffprobe `pix_fmt` has more than 8 bits per sample (`yuv420p10le`,
/// `p010le`, `yuv444p12be`, ...).
pub fn high_bit_depth(pix_fmt: &str) -> bool {
    let f = pix_fmt
        .strip_suffix("le")
        .or_else(|| pix_fmt.strip_suffix("be"))
        .unwrap_or(pix_fmt);
    let head = f.trim_end_matches(|c: char| c.is_ascii_digit());
    let tail = &f[head.len()..];
    let depth: u32 = match (head, tail.len()) {
        // p010, p016, p210, p416: the last two digits are the depth
        ("p", 3) => tail[1..].parse().unwrap_or(8),
        // yuv420p10, yuv444p12, gbrp10, gray10 (not nv12/nv16: their digits are the layout)
        (h, 2) if h.ends_with('p') || h == "gray" => tail.parse().unwrap_or(8),
        _ => 8,
    };
    depth > 8
}

/// The download filters of the Classic AV1 graph for `probe` (`RULE_AV1_NVENC`).
pub fn av1_download(probe: &ProbeInfo) -> &'static str {
    if probe.pixel_format.as_deref().is_some_and(high_bit_depth) {
        AV1_DOWNLOAD_10BIT
    } else {
        AV1_DOWNLOAD
    }
}

/// The filter graph that mixes the `tracks` audio tracks of input number `input` into one,
/// `[mixed]`: every track at its own loudness (`normalize=0`; the limiter only works where the
/// sum would clip) and at its own start time (`first_pts=0`). The sound starts 1024 samples in,
/// because the AAC encoder puts that many in front of it: without the trim the picture would
/// begin 21 ms after the sound. The Flow blur engine has the same
/// one (`fmb_native::io::merge_audio_graph`).
pub fn merge_audio_graph(input: usize, tracks: usize) -> String {
    let mut graph = String::new();
    let mut inputs = String::new();
    for i in 0..tracks {
        graph.push_str(&format!(
            "[{input}:a:{i}]aresample=48000:async=1:first_pts=0,\
             aformat=channel_layouts=stereo[track{i}];"
        ));
        inputs.push_str(&format!("[track{i}]"));
    }
    format!(
        "{graph}{inputs}amix=inputs={tracks}:duration=longest:normalize=0,\
         alimiter=limit=0.95:level=0:latency=1,atrim=start_sample=1024[mixed]"
    )
}

/// The render argv without the program (Python `build_render_command` minus `argv[0]`).
///
/// Deliberate difference (`RULE_AV1_NVENC`): AV1 is encoded with `av1_nvenc` after
/// `hwdownload,format=nv12` (`format=p010le` for a 10-bit source) at the end of the graph,
/// with the QP mapped to av1_nvenc's 0-255 scale ([`Codec::encoder_qp`]), instead of with
/// `av1_vulkan` (Python):
/// av1_vulkan's bitstream (NVIDIA driver 617.14, ffmpeg N-126386) is decoded only by NVDEC;
/// libdav1d and libaom reject most frames, so software players and browsers could not play
/// it. H.264 and HEVC are unchanged.
pub fn build_render_command(
    input: &Path,
    intermediate: &Path,
    probe: &ProbeInfo,
    s: &Settings,
) -> Vec<String> {
    let copyable = |codec: Option<&str>| codec.is_some_and(|a| COPYABLE_AUDIO.contains(&a));
    let several_tracks = probe.audio_codecs.len() > 1;
    let merge = several_tracks && s.merge_audio;
    let (audio_map, audio): (&str, Vec<String>) = if merge {
        (
            "[mixed]",
            ["-c:a", "aac", "-b:a", "320k"].map(String::from).to_vec(),
        )
    } else if several_tracks {
        // RULE_ALL_AUDIO_TRACKS: every track, each copied or made AAC by the same rule.
        let mut args = Vec::new();
        for (i, codec) in probe.audio_codecs.iter().enumerate() {
            if copyable(Some(codec)) {
                args.extend([format!("-c:a:{i}"), "copy".into()]);
            } else {
                args.extend([
                    format!("-c:a:{i}"),
                    "aac".into(),
                    format!("-b:a:{i}"),
                    "320k".into(),
                ]);
            }
        }
        ("0:a?", args)
    } else if copyable(probe.audio_codec.as_deref()) {
        ("0:a:0?", vec!["-c:a".into(), "copy".into()])
    } else {
        (
            "0:a:0?",
            ["-c:a", "aac", "-b:a", "320k"].map(String::from).to_vec(),
        )
    };
    let mut graph = filter_chain(probe, s);
    if s.codec.classic_downloads() {
        // RULE_AV1_NVENC: av1_nvenc takes system-memory frames (Vulkan -> CUDA hwmap is
        // not implemented in ffmpeg); the download is cheap next to the interpolation.
        let download = av1_download(probe);
        graph = match graph.strip_suffix("[outv]") {
            Some(body) => format!("{body},{download}[outv]"),
            None => format!("{graph},{download}"),
        };
    }
    let video_stream = probe
        .video_stream_index
        .map_or_else(|| "0:v:0".to_string(), |i| format!("0:{i}"));
    let video_filter: [String; 4] = if mix_plan(probe, s).paired {
        [
            "-filter_complex".into(),
            graph,
            "-map".into(),
            "[outv]".into(),
        ]
    } else {
        ["-vf".into(), graph, "-map".into(), video_stream]
    };
    let (_, container) = s.codec.container();
    let mut args: Vec<String> = vec![
        "-y".into(),
        "-benchmark".into(),
        "-init_hw_device".into(),
        format!("vulkan=vk:{}", s.device_index),
        "-filter_hw_device".into(),
        "vk".into(),
    ];
    args.extend(["-hwaccel", "vulkan", "-hwaccel_output_format", "vulkan"].map(String::from));
    if probe.rotation != 0 {
        // RULE_ROTATION_KEPT: render the stored picture; the remux sets the rotation again.
        args.push("-noautorotate".into());
    }
    if let Some(c) = probe.cut {
        // Before -i: jumps there, then decodes up to the exact frame; times start at 0.
        args.extend(["-ss".into(), format!("{:.6}", c.start)]);
        args.extend(["-t".into(), format!("{:.6}", c.length())]);
    }
    args.extend(["-i".into(), path_arg(input)]);
    if probe.cut.is_some_and(|c| c.start > 0.0) {
        // Copied sound begins a packet before the cut: drop what lies before 0.
        args.extend(["-ss".into(), "0".into()]);
    }
    args.extend(video_filter);
    if merge {
        args.push("-filter_complex".into());
        args.push(merge_audio_graph(0, probe.audio_codecs.len()));
    }
    args.extend(["-map", audio_map, "-c:v", s.codec.classic_encoder(), "-qp"].map(String::from));
    args.push(s.codec.encoder_qp(s.qp).to_string());
    if start_offset_us(probe) > 0 {
        // RULE_VIDEO_START_OFFSET: keep the microsecond timestamps the graph restored.
        args.extend(["-enc_time_base:v", "filter"].map(String::from));
    }
    args.extend(audio);
    args.extend(
        [
            "-progress",
            "pipe:1",
            "-nostats",
            "-stats_period",
            "0.25",
            "-f",
            container,
        ]
        .map(String::from),
    );
    args.push(path_arg(intermediate));
    args
}

/// The remux-to-MP4 argv without the program (Python `build_remux_command`), for a source
/// without rotation. Use [`build_remux_command_for`] when the source probe is known.
pub fn build_remux_command(intermediate: &Path, mp4: &Path) -> Vec<String> {
    remux_command(intermediate, mp4, 0, false)
}

/// [`build_remux_command`] for the render of `probe`.
///
/// Deliberate difference (`RULE_ROTATION_KEPT`): a source with a display-matrix rotation
/// (phones: 3840x2160 stored, rotation -90, shown as 2160x3840 portrait) is rendered in its
/// stored orientation with `-noautorotate` (ffmpeg does not rotate hardware frames anyway, and
/// a software transpose would pull every 4K frame to the CPU), and the remux sets the same
/// rotation on the MP4 with `-display_rotation <degrees>` before `-i` (MPEG-TS cannot hold a
/// display matrix). The Python app wrote the stored picture without the rotation, so phone
/// clips came out sideways. The Flow blur engine also works in the stored orientation
/// (fmb-native decodes with `-noautorotate`), so its remux gets the same rotation, and it maps
/// every audio track (`0:a?`), because fmb-native carries all of them into the intermediate;
/// so does a Classic render of a source with several audio tracks (`RULE_ALL_AUDIO_TRACKS`).
/// Classic without rotation and with at most one audio track: exactly [`build_remux_command`].
pub fn build_remux_command_for(
    intermediate: &Path,
    mp4: &Path,
    probe: &ProbeInfo,
    s: &Settings,
) -> Vec<String> {
    let all_audio = s.engine == Engine::Native || probe.audio_codecs.len() > 1;
    remux_command(intermediate, mp4, probe.rotation, all_audio)
}

fn remux_command(intermediate: &Path, mp4: &Path, rotation: u32, all_audio: bool) -> Vec<String> {
    let mut args: Vec<String> = vec!["-y".into()];
    if rotation != 0 {
        args.extend(["-display_rotation".into(), rotation.to_string()]);
    }
    args.extend(["-i".into(), path_arg(intermediate)]);
    args.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            if all_audio { "0:a?" } else { "0:a:0?" },
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            "-stats_period",
            "0.25",
        ]
        .map(String::from),
    );
    args.push(path_arg(mp4));
    args
}

/// Output stem without folder, suffix or extension.
fn output_stem(input: &Path, probe: &ProbeInfo, s: &Settings) -> String {
    let stem = input
        .file_stem()
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_default();
    let fps = fps_filename_text(output_rate(probe, s));
    let mut out = match s.engine {
        Engine::Fruc => format!("{stem}_FRUC{}x_blur_{fps}fps", s.multiplier),
        Engine::Native => format!("{stem}_flowblur_{fps}fps"),
    };
    if s.codec != Codec::H264 {
        out.push('_');
        out.push_str(&s.codec.key().to_uppercase());
    }
    if let Some(c) = probe.cut {
        out.push('_');
        out.push_str(&c.name_text());
    }
    out
}

/// Python `Path.resolve()` equality, approximately: absolute, lexically normalised,
/// case-insensitive on Windows.
fn same_path(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| {
        let abs = p
            .canonicalize()
            .or_else(|_| std::path::absolute(p))
            .unwrap_or_else(|_| p.to_path_buf());
        let text = abs
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string();
        if cfg!(windows) {
            text.to_lowercase()
        } else {
            text
        }
    };
    norm(a) == norm(b)
}

/// (intermediate, mp4) names that are free right now, without reserving anything (the
/// Python `output_paths`). Native engine stem: `"{stem}_flowblur_{fps}fps"` (+ `"_HEVC"` /
/// `"_AV1"`), otherwise the Python naming. Useful for previews and dry runs; renders use
/// [`output_paths`], which also reserves the name.
pub fn plan_output_paths(
    input: &Path,
    probe: &ProbeInfo,
    s: &Settings,
) -> Result<(PathBuf, Option<PathBuf>)> {
    let directory = if s.output_same_as_source {
        pathlib_normal(input.parent().unwrap_or(Path::new("")))
    } else {
        pathlib_normal(Path::new(&s.output_directory))
    };
    let stem = output_stem(input, probe, s);
    let (extension, _) = s.codec.container();
    let separate_intermediate = s.keep_intermediate || !s.auto_mp4;
    for suffix in 0..10000 {
        let tag = if suffix == 0 {
            String::new()
        } else {
            format!(" ({suffix})")
        };
        let base = directory.join(format!("{stem}{tag}"));
        let with = |ext: &str| {
            let mut name = base.clone().into_os_string();
            name.push(ext);
            PathBuf::from(name)
        };
        let mp4 = s.auto_mp4.then(|| with(".mp4"));
        let intermediate = if separate_intermediate {
            with(&format!(".{extension}"))
        } else {
            with(&format!(".temp.{extension}"))
        };
        if !intermediate.exists()
            && mp4.as_ref().is_none_or(|m| !m.exists())
            && !same_path(&intermediate, input)
        {
            return Ok((intermediate, mp4));
        }
    }
    Err(Error::Other(
        "Could not find an available output filename".into(),
    ))
}

/// The path spelled the way Python's `pathlib` spells it: separators unified (`\\` on
/// Windows), repeated and trailing separators and `.` components dropped (`..` is kept), so
/// the logged command text equals the Python app's.
fn pathlib_normal(p: &Path) -> PathBuf {
    p.components()
        .filter(|c| !matches!(c, std::path::Component::CurDir))
        .collect()
}

/// Serialises name reservation across all jobs of this process (Python: the renderer's
/// state lock around `output_paths` + `touch(exist_ok=False)`).
static RESERVE: Mutex<()> = Mutex::new(());

/// (intermediate, mp4) output paths (Python `output_paths`), with the intermediate name
/// reserved: its folder is created and the file itself is created empty and exclusively,
/// under a process-wide lock, so parallel jobs never pick the same name. The caller owns
/// the empty file from then on (delete it on failure).
pub fn output_paths(
    input: &Path,
    probe: &ProbeInfo,
    s: &Settings,
) -> Result<(PathBuf, Option<PathBuf>)> {
    let _guard = RESERVE.lock().unwrap_or_else(|e| e.into_inner());
    // Another program can take the name between the check and the create; then the next
    // free name is chosen (Python failed the job with "File exists" instead).
    for _ in 0..100 {
        let (intermediate, mp4) = plan_output_paths(input, probe, s)?;
        if let Some(dir) = intermediate.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&intermediate)
        {
            Ok(_) => return Ok((intermediate, mp4)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(Error::Other(
        "Could not find an available output filename".into(),
    ))
}

/// The command line quoted like Python's `subprocess.list2cmdline`.
pub fn command_text(program: &Path, args: &[String]) -> String {
    let program = program.to_string_lossy();
    crate::py::list2cmdline(
        std::iter::once(program.as_ref()).chain(args.iter().map(String::as_str)),
    )
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    fn output_folder_is_spelled_like_pathlib() {
        // Expected values printed by Python: str(Path(d) / "n.ts").
        for (dir, want) in [
            ("rel out/sub/", r"rel out\sub\n.ts"),
            ("./rel out//sub/.", r"rel out\sub\n.ts"),
            ("C:/x/./y/", r"C:\x\y\n.ts"),
            (".", "n.ts"),
            ("", "n.ts"),
            ("a/../b", r"a\..\b\n.ts"),
        ] {
            assert_eq!(
                super::pathlib_normal(std::path::Path::new(dir)).join("n.ts"),
                std::path::PathBuf::from(want),
                "{dir:?}"
            );
            assert_eq!(
                super::pathlib_normal(std::path::Path::new(dir))
                    .join("n.ts")
                    .to_string_lossy(),
                want,
                "{dir:?}"
            );
        }
        let parent = |i: &str| super::pathlib_normal(std::path::Path::new(i).parent().unwrap());
        assert_eq!(
            parent("a/b/c.mp4").join("n.ts").to_string_lossy(),
            r"a\b\n.ts"
        );
        assert_eq!(parent("./c.mp4").join("n.ts").to_string_lossy(), "n.ts");
    }

    use super::*;

    fn probe() -> ProbeInfo {
        ProbeInfo {
            width: 1920,
            height: 1080,
            fps: Rational::new(60000, 1001).unwrap(),
            duration: 12.5,
            codec: "h264".into(),
            audio_codec: Some("aac".into()),
            pixel_format: Some("yuv420p".into()),
            video_stream_index: None,
            start_time: 0.0,
            size_bytes: 0,
            ..Default::default()
        }
    }

    #[test]
    fn filter_chain_is_exactly_fruc_then_mixer() {
        assert_eq!(
            filter_chain(&probe(), &Settings::default()),
            "fruc_vulkan=fps=source_fps*4:perf=fast:grid=4,libplacebo=fps=60000/1001:frame_mixer=linear"
        );
        let s = Settings {
            multiplier: 8,
            ..Settings::default()
        };
        assert_eq!(
            filter_chain(&probe(), &s),
            "fruc_vulkan=fps=source_fps*8:perf=fast:grid=4,\
             libplacebo=fps=120000/1001:frame_mixer=linear,\
             libplacebo=fps=60000/1001:frame_mixer=linear"
        );
    }

    #[test]
    fn twelve_and_sixteen_pair_frames() {
        for (m, paired, mixers) in [(12, "360000/1001", 1), (16, "480000/1001", 2)] {
            let chain = filter_chain(
                &probe(),
                &Settings {
                    multiplier: m,
                    ..Settings::default()
                },
            );
            assert!(chain.contains(&format!("fps=source_fps*{m}")));
            assert!(chain.contains(&format!("setpts=N/(({paired})*TB)")));
            assert!(chain.contains("blend_vulkan=all_mode=average"));
            assert_eq!(chain.matches("libplacebo=").count(), mixers);
        }
        let s = Settings {
            multiplier: 16,
            ..Settings::default()
        };
        let cmd = build_render_command(Path::new("in.mp4"), Path::new("out.ts"), &probe(), &s);
        let map = cmd.iter().position(|a| a == "-map").unwrap();
        assert_eq!(cmd[map + 1], "[outv]");
        assert!(cmd.contains(&"-filter_complex".to_string()));
    }

    /// RULE_AV1_NVENC: AV1 downloads at the very end of the graph (after the start-offset
    /// restore, before `[outv]`) and encodes with av1_nvenc; the rest is the Vulkan command.
    #[test]
    fn av1_downloads_to_nvenc_at_the_end_of_the_graph() {
        let av1 = |m: u32, start: f64| {
            let mut p = probe();
            p.start_time = start;
            let s = Settings {
                codec: Codec::Av1,
                multiplier: m,
                ..Settings::default()
            };
            let h264 = Settings {
                codec: Codec::H264,
                ..s.clone()
            };
            (
                build_render_command(Path::new("i.mp4"), Path::new("o.mkv"), &p, &s),
                build_render_command(Path::new("i.mp4"), Path::new("o.mkv"), &p, &h264),
            )
        };
        let (cmd, h264) = av1(4, 0.032031);
        let graph = cmd.iter().position(|a| a == "-vf").unwrap() + 1;
        assert!(cmd[graph].ends_with("setpts=PTS+32031,hwdownload,format=nv12"));
        let (cmd16, _) = av1(16, 0.0);
        let graph16 = cmd16.iter().position(|a| a == "-filter_complex").unwrap() + 1;
        assert!(cmd16[graph16].ends_with(
            ",libplacebo=fps=60000/1001:frame_mixer=linear,hwdownload,format=nv12[outv]"
        ));
        // Apart from graph, encoder, QP and container, AV1 is the H.264 command.
        let mut want = h264.clone();
        want[graph] = format!("{},{AV1_DOWNLOAD}", h264[graph]);
        let c = want.iter().position(|a| a == "-c:v").unwrap() + 1;
        want[c] = "av1_nvenc".into();
        assert_eq!(want[c + 1], "-qp");
        assert_eq!(want[c + 2], "28");
        want[c + 2] = "117".into();
        let f = want.iter().position(|a| a == "-f").unwrap() + 1;
        want[f] = "matroska".into();
        assert_eq!(cmd, want);
    }

    /// RULE_AV1_NVENC on a 10-bit source: the Vulkan frames are P010, so AV1 downloads as
    /// p010le (hwdownload cannot convert to nv12); H.264/HEVC never download.
    #[test]
    fn av1_downloads_p010_for_a_10_bit_source() {
        let mut p = probe();
        p.pixel_format = Some("yuv420p10le".into());
        for (m, paired) in [(4, false), (16, true)] {
            let s = Settings {
                codec: Codec::Av1,
                multiplier: m,
                ..Settings::default()
            };
            let cmd = build_render_command(Path::new("i.mp4"), Path::new("o.mkv"), &p, &s);
            let flag = if paired { "-filter_complex" } else { "-vf" };
            let graph = &cmd[cmd.iter().position(|a| a == flag).unwrap() + 1];
            let want = if paired {
                ",hwdownload,format=p010le[outv]"
            } else {
                ",hwdownload,format=p010le"
            };
            assert!(graph.ends_with(want), "{graph}");
            assert!(!graph.contains("nv12"), "{graph}");
            for codec in [Codec::H264, Codec::Hevc] {
                let s = Settings { codec, ..s.clone() };
                let cmd = build_render_command(Path::new("i.mp4"), Path::new("o.ts"), &p, &s);
                assert!(!cmd.join(" ").contains("hwdownload"));
            }
        }
    }

    #[test]
    fn bit_depth_from_pix_fmt() {
        for f in [
            "yuv420p10le",
            "yuv420p10be",
            "yuv444p12le",
            "p010le",
            "p016le",
            "p210le",
            "gbrp10le",
            "gray10le",
            "yuv422p10le",
        ] {
            assert!(high_bit_depth(f), "{f}");
        }
        for f in [
            "yuv420p", "yuvj420p", "nv12", "nv16", "nv21", "yuv444p", "gray", "bgr0", "rgb24", "",
        ] {
            assert!(!high_bit_depth(f), "{f}");
        }
        let mut p = probe();
        assert_eq!(av1_download(&p), AV1_DOWNLOAD);
        p.pixel_format = None;
        assert_eq!(av1_download(&p), AV1_DOWNLOAD);
        p.pixel_format = Some("yuv420p10le".into());
        assert_eq!(av1_download(&p), AV1_DOWNLOAD_10BIT);
    }

    #[test]
    fn blur_amount_uses_custom_kernel() {
        let s = Settings {
            blur_amount: 1.5,
            ..Settings::default()
        };
        let chain = filter_chain(&probe(), &s);
        assert!(
            chain.contains("frame_mixer=custom\\\\:frame_mixer_preset=linear"),
            "{chain}"
        );
        assert!(chain.contains("frame_mixer_blur=1.5"));
    }

    #[test]
    fn command_is_hardware_native_and_codecs_pick_container() {
        let cmd = build_render_command(
            Path::new("in.mp4"),
            Path::new("out.ts"),
            &probe(),
            &Settings::default(),
        );
        let at = |flag: &str| cmd.iter().position(|a| a == flag).unwrap();
        assert!(at("-init_hw_device") < at("-i"));
        assert_eq!(cmd[at("-hwaccel_output_format") + 1], "vulkan");
        assert_eq!(cmd[at("-c:v") + 1], "h264_vulkan");
        assert!(!cmd.join(" ").contains("hwdownload"));
        for (codec, encoder, container) in [
            (Codec::Hevc, "hevc_vulkan", "mpegts"),
            (Codec::Av1, "av1_nvenc", "matroska"),
        ] {
            let s = Settings {
                codec,
                ..Settings::default()
            };
            let cmd = build_render_command(Path::new("in.mp4"), Path::new("out"), &probe(), &s);
            let at = |flag: &str| cmd.iter().position(|a| a == flag).unwrap();
            assert_eq!(cmd[at("-c:v") + 1], encoder);
            assert_eq!(cmd[at("-f") + 1], container);
            assert_eq!(
                cmd.join(" ").contains("hwdownload"),
                codec == Codec::Av1,
                "{codec:?}"
            );
        }
        let mut opus = probe();
        opus.audio_codec = Some("opus".into());
        let cmd = build_render_command(
            Path::new("in.webm"),
            Path::new("out.ts"),
            &opus,
            &Settings::default(),
        );
        let at = cmd.iter().position(|a| a == "-c:a").unwrap();
        assert_eq!(cmd[at + 1], "aac");
    }

    #[test]
    fn output_names_avoid_overwrites_and_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("clip.mp4");
        std::fs::write(&source, b"x").unwrap();
        let s = Settings::default();
        let (ts, mp4) = plan_output_paths(&source, &probe(), &s).unwrap();
        assert_eq!(ts.file_name().unwrap(), "clip_FRUC4x_blur_59.94fps.temp.ts");
        assert_eq!(
            mp4.as_ref().unwrap().file_name().unwrap(),
            "clip_FRUC4x_blur_59.94fps.mp4"
        );
        std::fs::write(mp4.unwrap(), b"x").unwrap();
        let (ts1, mp41) = output_paths(&source, &probe(), &s).unwrap();
        assert!(
            ts1.to_string_lossy().contains("(1)")
                && mp41.unwrap().to_string_lossy().contains("(1)")
        );
        assert!(ts1.is_file(), "the intermediate name is reserved");
        let (ts2, _) = output_paths(&source, &probe(), &s).unwrap();
        assert!(ts2.to_string_lossy().contains("(2)"));

        let av1 = Settings {
            codec: Codec::Av1,
            ..Settings::default()
        };
        let (i, m) = plan_output_paths(&source, &probe(), &av1).unwrap();
        assert_eq!(
            i.file_name().unwrap(),
            "clip_FRUC4x_blur_59.94fps_AV1.temp.mkv"
        );
        assert_eq!(
            m.unwrap().file_name().unwrap(),
            "clip_FRUC4x_blur_59.94fps_AV1.mp4"
        );
        let native = Settings {
            engine: Engine::Native,
            codec: Codec::Hevc,
            ..Settings::default()
        };
        let (i, _) = plan_output_paths(&source, &probe(), &native).unwrap();
        assert_eq!(
            i.file_name().unwrap(),
            "clip_flowblur_59.94fps_HEVC.temp.ts"
        );
    }

    fn fast(fps: Rational) -> ProbeInfo {
        ProbeInfo {
            width: 2560,
            height: 1440,
            fps,
            video_stream_index: Some(0),
            ..probe()
        }
    }

    fn at(m: u32, output_fps: u32) -> Settings {
        Settings {
            multiplier: m,
            output_fps,
            ..Settings::default()
        }
    }

    fn paired_graph(m: u32, paired: &str, mixers: &str) -> String {
        format!(
            "[0:0]fruc_vulkan=fps=source_fps*{m}:perf=fast:grid=4,split=2[even0][odd0];\
             [even0]framestep=2,setpts=N/(({paired})*TB)[even];\
             [odd0]trim=start_frame=1,framestep=2,setpts=N/(({paired})*TB)[odd];\
             [even][odd]blend_vulkan=all_mode=average[paired];[paired]{mixers}[outv]"
        )
    }

    fn lp(rate: &str) -> String {
        format!("libplacebo=fps={rate}:frame_mixer=linear")
    }

    #[test]
    fn output_rate_only_ever_reduces() {
        let r = |n, d| Rational::new(n, d).unwrap();
        for (fps, out, want) in [
            (r(120, 1), 0, r(120, 1)),
            (r(120, 1), 60, r(60, 1)),
            (r(120, 1), 30, r(30, 1)),
            (r(120, 1), 120, r(120, 1)),
            (r(240, 1), 120, r(120, 1)),
            (r(60, 1), 120, r(60, 1)),
            (r(60, 1), 60, r(60, 1)),
            (r(60000, 1001), 60, r(60000, 1001)),
            (r(121, 2), 60, r(121, 2)),  // 60.5: not more than 0.5 faster
            (r(1211, 20), 60, r(60, 1)), // 60.55
            // NTSC family: the matching NTSC rate when it divides the source evenly.
            (r(120000, 1001), 60, r(60000, 1001)),
            (r(120000, 1001), 30, r(30000, 1001)),
            (r(240000, 1001), 120, r(120000, 1001)),
            (r(240000, 1001), 60, r(60000, 1001)),
            (r(144000, 1001), 60, r(60, 1)), // 143.86: not a whole multiple of 59.94
            (r(120000, 1001), 120, r(120000, 1001)),
        ] {
            assert_eq!(output_rate(&fast(fps), &at(4, out)), want, "{fps} -> {out}");
        }
    }

    #[test]
    fn double_fps_doubles_up_to_the_chosen_rate() {
        let r = |n, d| Rational::new(n, d).unwrap();
        for (fps, out, want) in [
            (r(60, 1), 0, r(120, 1)),
            (r(60, 1), 120, r(120, 1)),
            (r(60000, 1001), 120, r(120000, 1001)),
            (r(30, 1), 120, r(60, 1)),
            (r(30, 1), 60, r(60, 1)),
            // it would be more than chosen
            (r(60, 1), 60, r(60, 1)),
            (r(120, 1), 0, r(120, 1)),
            // faster clips are still lowered
            (r(240, 1), 120, r(120, 1)),
            (r(120, 1), 60, r(60, 1)),
        ] {
            let s = Settings {
                engine: Engine::Native,
                double_fps: true,
                ..at(4, out)
            };
            assert_eq!(output_rate(&fast(fps), &s), want, "{fps} -> {out}");
            assert_eq!(output_rate_note(&fast(fps), &s), None);
        }
        let s = Settings {
            engine: Engine::Native,
            double_fps: true,
            ..Settings::default()
        };
        assert_eq!(output_rate_text(&fast(r(60, 1)), &s), "60 \u{2192} 120 fps");
        let (i, _) = plan_output_paths(Path::new("C:/clips/mv.mp4"), &fast(r(60, 1)), &s).unwrap();
        assert_eq!(i.file_name().unwrap(), "mv_flowblur_120fps.temp.ts");
        // Classic has no RIFE
        let s = Settings {
            engine: Engine::Fruc,
            ..s
        };
        assert_eq!(output_rate(&fast(r(60, 1)), &s), r(60, 1));
    }

    /// RULE_FLOW_WHOLE_RATIO: Flow blur takes the same rate as Classic when the source is a
    /// whole multiple of it (the table fmb-native's own `output_rate` test uses), and keeps
    /// the source rate otherwise, saying why.
    #[test]
    fn flow_blur_output_rate_needs_a_whole_ratio() {
        let r = |n, d| Rational::new(n, d).unwrap();
        let native = |out| Settings {
            engine: Engine::Native,
            ..at(4, out)
        };
        for (fps, out, want, note) in [
            (r(120, 1), 0, r(120, 1), false),
            (r(120, 1), 60, r(60, 1), false),
            (r(120, 1), 30, r(30, 1), false),
            (r(240, 1), 60, r(60, 1), false),
            (r(240, 1), 120, r(120, 1), false),
            (r(120000, 1001), 60, r(60000, 1001), false),
            (r(240000, 1001), 120, r(120000, 1001), false),
            (r(60, 1), 60, r(60, 1), false),
            (r(60, 1), 120, r(60, 1), false),
            (r(60000, 1001), 60, r(60000, 1001), false),
            (r(144, 1), 60, r(144, 1), true),
            (r(100, 1), 60, r(100, 1), true),
            (r(90, 1), 60, r(90, 1), true),
            (r(144000, 1001), 60, r(144000, 1001), true),
        ] {
            let p = fast(fps);
            let s = native(out);
            assert_eq!(output_rate(&p, &s), want, "{fps} -> {out}");
            assert_eq!(output_rate_note(&p, &s).is_some(), note, "{fps} -> {out}");
            // Classic never needs a note.
            assert_eq!(output_rate_note(&p, &at(4, out)), None);
        }
        let p = fast(r(144, 1));
        assert_eq!(output_rate_text(&p, &native(60)), "144 fps (source)");
        assert_eq!(
            output_rate_note(&p, &native(60)).unwrap(),
            "Flow blur keeps 144 fps: it can only lower the frame rate by a whole factor, and \
             144 is not a multiple of 60 (the Classic engine can do this one)"
        );
        assert!(
            input_notices(&p, &native(60))
                .last()
                .unwrap()
                .starts_with("notice: Flow blur keeps")
        );
        assert_eq!(
            output_rate_text(&fast(r(120, 1)), &native(60)),
            "120 \u{2192} 60 fps"
        );
        assert_eq!(
            output_rate_text(&fast(r(60, 1)), &native(60)),
            "60 fps (source)"
        );
        // The output name carries the rate written.
        let source = Path::new("C:/clips/mv.mp4");
        let (i, _) = plan_output_paths(source, &fast(r(120, 1)), &native(60)).unwrap();
        assert_eq!(i.file_name().unwrap(), "mv_flowblur_60fps.temp.ts");
        let (i, _) = plan_output_paths(source, &fast(r(144, 1)), &native(60)).unwrap();
        assert_eq!(i.file_name().unwrap(), "mv_flowblur_144fps.temp.ts");
    }

    /// RULE_ALL_AUDIO_TRACKS: two or more audio tracks are all mapped, each copied or made
    /// AAC by the first track's rule; the remux keeps them all. One track: Python's command.
    #[test]
    fn every_audio_track_is_kept() {
        let mut p = fast(Rational::from_int(60));
        p.audio_codec = Some("aac".into());
        p.audio_codecs = vec!["aac".into(), "opus".into(), "mp3".into()];
        let s = Settings::default();
        let a = build_render_command(Path::new("in.mp4"), Path::new("o.ts"), &p, &s);
        let joined = a.join(" ");
        assert!(
            joined.contains("-map 0:0 -map 0:a? -c:v h264_vulkan -qp 28"),
            "{joined}"
        );
        assert!(
            joined.contains("-qp 28 -c:a:0 copy -c:a:1 aac -b:a:1 320k -c:a:2 copy -progress"),
            "{joined}"
        );
        let remux = build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &p, &s);
        assert!(remux.join(" ").contains("-map 0:v:0 -map 0:a? -c copy"));
        // Merged: one AAC track out of all three.
        let one = Settings {
            merge_audio: true,
            ..s.clone()
        };
        let a = build_render_command(Path::new("in.mp4"), Path::new("o.ts"), &p, &one);
        let joined = a.join(" ");
        assert!(
            joined.contains("[track0][track1][track2]amix=inputs=3:"),
            "{joined}"
        );
        assert!(
            joined.contains("-map [mixed] -c:v h264_vulkan -qp 28 -c:a aac -b:a 320k -progress"),
            "{joined}"
        );
        assert!(!joined.contains("0:a?"), "{joined}");
        // One track: exactly the old command, also with merging on.
        p.audio_codecs = vec!["aac".into()];
        let old = build_render_command(Path::new("in.mp4"), Path::new("o.ts"), &p, &s);
        let merging = build_render_command(Path::new("in.mp4"), Path::new("o.ts"), &p, &one);
        assert_eq!(old, merging);
        assert!(
            old.join(" ")
                .contains("-map 0:a:0? -c:v h264_vulkan -qp 28 -c:a copy -progress")
        );
        assert_eq!(
            build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &p, &s),
            build_remux_command(Path::new("o.ts"), Path::new("o.mp4"))
        );
    }

    /// RULE_DEINTERLACE: an interlaced source gets bwdif_vulkan right before fruc_vulkan (also
    /// after the start-offset rebase and in the paired graph); progressive is unchanged.
    #[test]
    fn interlaced_sources_are_deinterlaced_first() {
        let mut p = fast(Rational::from_int(30));
        p.field_order = Some("tt".into());
        assert!(p.interlaced());
        assert_eq!(
            filter_chain(&p, &at(4, 0)),
            format!(
                "{DEINTERLACE},fruc_vulkan=fps=source_fps*4:perf=fast:grid=4,{}",
                lp("30/1")
            )
        );
        assert!(
            filter_chain(&p, &at(16, 0))
                .starts_with(&format!("[0:0]{DEINTERLACE},fruc_vulkan=fps=source_fps*16"))
        );
        p.start_time = 0.032;
        assert!(
            filter_chain(&p, &at(4, 0))
                .starts_with(&format!("setpts=PTS-STARTPTS,{DEINTERLACE},fruc_vulkan"))
        );
        let s = Settings::default();
        assert!(
            classic_notices(&p, &s)[0].starts_with("notice: interlaced input (field order tt)")
        );
        for progressive in [None, Some("progressive"), Some("unknown")] {
            p.field_order = progressive.map(str::to_owned);
            assert!(!p.interlaced());
            assert!(!filter_chain(&p, &s).contains("bwdif"));
        }
    }

    #[test]
    fn support_fix_says_what_to_change() {
        let mut p = fast(Rational::from_int(60));
        let s = Settings::default();
        assert_eq!(classic_support_fix(&p, &s), None);
        p.pixel_format = Some("yuv422p".into());
        p.codec = "h264".into();
        assert_eq!(classic_support_fix(&p, &s), Some("Use Flow blur"));
        p.pixel_format = Some("yuv420p10le".into());
        p.codec = "hevc".into();
        p.color_transfer = Some("smpte2084".into());
        assert_eq!(classic_support_fix(&p, &s), Some("Use HEVC or AV1"));
        let hevc = Settings {
            codec: Codec::Hevc,
            ..Settings::default()
        };
        assert_eq!(classic_support_fix(&p, &hevc), None);
        let flow = Settings {
            engine: Engine::Native,
            ..Settings::default()
        };
        assert_eq!(classic_support_fix(&p, &flow), None);
    }

    /// 120 fps source, 60 fps output: graphs checked by hand against the staging rule
    /// (R = 120 x M / 60 frames per output frame; pair when R >= 12; stages at 2x, 4x the
    /// output rate until no stage mixes more than 6).
    #[test]
    fn reduced_output_graphs() {
        let p = fast(Rational::from_int(120));
        let single = |m: u32, mixers: &str| {
            format!("fruc_vulkan=fps=source_fps*{m}:perf=fast:grid=4,{mixers}")
        };
        let cases = [
            (2, single(2, &lp("60/1"))),                                // R 4
            (3, single(3, &lp("60/1"))),                                // R 6
            (4, single(4, &format!("{},{}", lp("120/1"), lp("60/1")))), // R 8: 4 + 2
            (6, paired_graph(6, "360/1", &lp("60/1"))),                 // R 12: pair, 6
            (
                8,
                paired_graph(8, "480/1", &format!("{},{}", lp("120/1"), lp("60/1"))),
            ), // pair, 4 + 2
            (
                12,
                paired_graph(12, "720/1", &format!("{},{}", lp("120/1"), lp("60/1"))),
            ), // pair, 6 + 2
            (
                16,
                paired_graph(
                    16,
                    "960/1",
                    &format!("{},{},{}", lp("240/1"), lp("120/1"), lp("60/1")),
                ),
            ), // pair, 4+2+2
        ];
        for (m, want) in cases {
            assert_eq!(filter_chain(&p, &at(m, 60)), want, "{m}x");
            let cmd = build_render_command(Path::new("in.mp4"), Path::new("o.ts"), &p, &at(m, 60));
            assert_eq!(cmd.contains(&"-filter_complex".to_string()), m >= 6, "{m}x");
        }
        // 120 -> 30 at 2x: R 8.
        assert_eq!(
            filter_chain(&p, &at(2, 30)),
            single(2, &format!("{},{}", lp("60/1"), lp("30/1")))
        );
        // 144 -> 60 at 8x: R 19.2, pair, then 9.6 -> 4.8 + 2.
        assert_eq!(
            filter_chain(&fast(Rational::from_int(144)), &at(8, 60)),
            paired_graph(8, "576/1", &format!("{},{}", lp("120/1"), lp("60/1")))
        );
        // 144 -> 120 at 8x: R 9.6, but 1152 fps is too fast for libplacebo: pair, 4.8.
        assert_eq!(
            filter_chain(&fast(Rational::from_int(144)), &at(8, 120)),
            paired_graph(8, "576/1", &lp("120/1"))
        );
        // 240 -> 60 at 3x: R 12, pair at half the interpolated rate (odd multiplier).
        assert_eq!(
            filter_chain(&fast(Rational::from_int(240)), &at(3, 60)),
            paired_graph(3, "360/1", &lp("60/1"))
        );
        // The start offset still wraps the reduced graph.
        let mut late = fast(Rational::from_int(120));
        late.start_time = 0.032031;
        assert_eq!(
            filter_chain(&late, &at(4, 60)),
            format!(
                "setpts=PTS-STARTPTS,{},settb=AVTB,setpts=PTS+32031",
                single(4, &format!("{},{}", lp("120/1"), lp("60/1")))
            )
        );
    }

    #[test]
    fn output_fps_changes_nothing_when_the_source_is_not_faster() {
        let r = |n, d| Rational::new(n, d).unwrap();
        for fps in [r(30, 1), r(60000, 1001), r(60, 1), r(121, 2)] {
            for m in crate::settings::MULTIPLIERS {
                let p = fast(fps);
                assert_eq!(filter_chain(&p, &at(m, 60)), filter_chain(&p, &at(m, 0)));
                assert_eq!(
                    build_render_command(Path::new("i.mp4"), Path::new("o.ts"), &p, &at(m, 120)),
                    build_render_command(Path::new("i.mp4"), Path::new("o.ts"), &p, &at(m, 0))
                );
            }
        }
    }

    #[test]
    fn reduced_output_is_named_by_its_rate() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("clip.mp4");
        let p = fast(Rational::from_int(120));
        let (_, mp4) = plan_output_paths(&source, &p, &at(4, 60)).unwrap();
        assert_eq!(
            mp4.unwrap().file_name().unwrap(),
            "clip_FRUC4x_blur_60fps.mp4"
        );
        let (_, mp4) = plan_output_paths(&source, &p, &at(4, 0)).unwrap();
        assert_eq!(
            mp4.unwrap().file_name().unwrap(),
            "clip_FRUC4x_blur_120fps.mp4"
        );
    }

    #[test]
    fn parallel_reservations_never_collide() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("clip.mp4");
        std::fs::write(&source, b"x").unwrap();
        let names: Vec<PathBuf> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        output_paths(&source, &probe(), &Settings::default())
                            .unwrap()
                            .0
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let unique: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(unique.len(), 8);
    }

    fn strs(text: &str) -> Vec<String> {
        text.split(' ').map(String::from).collect()
    }

    /// The S24 Ultra clip (3840x2160 stored, rotation -90, nominal 60 fps).
    fn phone() -> ProbeInfo {
        ProbeInfo {
            width: 3840,
            height: 2160,
            fps: Rational::from_int(60),
            duration: 10.011356,
            codec: "hevc".into(),
            audio_codec: Some("aac".into()),
            pixel_format: Some("yuv420p".into()),
            video_stream_index: Some(0),
            rotation: 270,
            variable_frame_rate: true,
            color_transfer: Some("bt709".into()),
            ..Default::default()
        }
    }

    /// RULE_ROTATION_KEPT: hand-written expected render and remux commands.
    #[test]
    fn rotated_source_renders_stored_and_remuxes_with_rotation() {
        let s = Settings::default();
        assert_eq!(
            build_render_command(Path::new("p.mp4"), Path::new("o.ts"), &phone(), &s),
            strs(
                "-y -benchmark -init_hw_device vulkan=vk:0 -filter_hw_device vk -hwaccel vulkan \
                 -hwaccel_output_format vulkan -noautorotate -i p.mp4 -vf \
                 fruc_vulkan=fps=source_fps*4:perf=fast:grid=4,libplacebo=fps=60/1:frame_mixer=linear \
                 -map 0:0 -map 0:a:0? -c:v h264_vulkan -qp 28 -c:a copy -progress pipe:1 -nostats \
                 -stats_period 0.25 -f mpegts o.ts"
            )
        );
        let remux = strs(
            "-y -display_rotation 270 -i o.ts -map 0:v:0 -map 0:a:0? -c copy -movflags +faststart \
             -progress pipe:1 -nostats -stats_period 0.25 o.mp4",
        );
        assert_eq!(
            build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &phone(), &s),
            remux
        );
        // Without rotation: the Python remux.
        let plain = build_remux_command(Path::new("o.ts"), Path::new("o.mp4"));
        let mut want = remux.clone();
        want.drain(1..3);
        assert_eq!(plain, want);
        // Flow blur: the same rotation, and every audio track.
        let native = Settings {
            engine: Engine::Native,
            ..Settings::default()
        };
        let mut want_native = remux.clone();
        want_native[8] = "0:a?".into();
        assert_eq!(
            build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &phone(), &native),
            want_native
        );
        let mut plain_native = plain.clone();
        plain_native[6] = "0:a?".into();
        assert_eq!(
            build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &probe(), &native),
            plain_native
        );
        assert_eq!(
            build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &probe(), &s),
            plain
        );
        let mut r90 = phone();
        r90.rotation = 90;
        let cmd = build_remux_command_for(Path::new("o.ts"), Path::new("o.mp4"), &r90, &s);
        assert_eq!(cmd[1..3], ["-display_rotation", "90"]);
        // Not rotated: no -noautorotate (the Python command).
        let cmd = build_render_command(Path::new("i.mp4"), Path::new("o.ts"), &probe(), &s);
        assert!(!cmd.contains(&"-noautorotate".to_string()));
    }

    /// RULE_TEN_BIT_OUTPUT graphs and RULE_UNDECODABLE_REFUSED: hand-written expectations.
    #[test]
    fn ten_bit_graphs_and_undecodable_sources() {
        let src = |codec: &str, pix: &str| ProbeInfo {
            codec: codec.into(),
            pixel_format: Some(pix.into()),
            fps: Rational::from_int(60),
            video_stream_index: Some(0),
            ..probe()
        };
        let h264 = Settings::default();
        let hevc = Settings {
            codec: Codec::Hevc,
            ..Settings::default()
        };
        let lp = "libplacebo=fps=60/1:frame_mixer=linear";
        let fruc = "fruc_vulkan=fps=source_fps*4:perf=fast:grid=4";
        for (codec, pix, s, want) in [
            (
                "hevc",
                "yuv420p10le",
                &h264,
                format!("{fruc},{lp}:format=nv12"),
            ),
            (
                "av1",
                "yuv420p10le",
                &h264,
                format!("{fruc},{lp}:format=nv12"),
            ),
            ("hevc", "yuv420p10le", &hevc, format!("{fruc},{lp}")),
            ("vp9", "yuv420p", &h264, format!("{fruc},{lp}")),
        ] {
            assert_eq!(filter_chain(&src(codec, pix), s), want, "{codec} {pix}");
            assert_eq!(classic_support_error(&src(codec, pix), s), None);
        }
        // 16x: the nv12 output ends the mixer chain, before the start-offset restore.
        let s16 = Settings {
            multiplier: 16,
            ..Settings::default()
        };
        let mut p = src("hevc", "yuv420p10le");
        p.start_time = 0.032031;
        assert_eq!(
            filter_chain(&p, &s16),
            "[0:0]setpts=PTS-STARTPTS,\
             fruc_vulkan=fps=source_fps*16:perf=fast:grid=4,split=2[even0][odd0];\
             [even0]framestep=2,setpts=N/((480/1)*TB)[even];\
             [odd0]trim=start_frame=1,framestep=2,setpts=N/((480/1)*TB)[odd];\
             [even][odd]blend_vulkan=all_mode=average[paired];\
             [paired]libplacebo=fps=120/1:frame_mixer=linear,\
             libplacebo=fps=60/1:frame_mixer=linear:format=nv12,settb=AVTB,setpts=PTS+32031[outv]"
        );
        // Sources the Vulkan decoder cannot read are refused, whatever the output codec.
        for (codec, pix) in [
            ("h264", "yuv422p"),
            ("h264", "yuv444p"),
            ("h264", "yuv420p10le"),
            ("prores", "yuv422p10le"),
            ("mpeg2video", "yuv420p"),
            ("hevc", "yuv422p10le"),
        ] {
            assert!(!vulkan_decodes(&src(codec, pix)), "{codec} {pix}");
            for s in [&h264, &hevc] {
                let e = classic_support_error(&src(codec, pix), s).unwrap();
                assert!(e.contains(pix) && e.contains("convert it first"), "{e}");
            }
            let native = Settings {
                engine: Engine::Native,
                ..Settings::default()
            };
            assert_eq!(classic_support_error(&src(codec, pix), &native), None);
        }
        assert_eq!(
            classic_support_error(&src("h264", "yuv422p"), &h264).unwrap(),
            "The GPU video decoder cannot read this video (H.264 yuv422p). The Classic engine \
             needs H.264 8-bit 4:2:0, or HEVC, AV1 or VP9 4:2:0 8/10-bit: use the Flow blur \
             engine, or convert it first."
        );
        for (codec, pix) in [
            ("unknown", "yuv420p"),
            ("h264", "yuvj420p"),
            ("vp9", "yuv420p10le"),
        ] {
            assert!(vulkan_decodes(&src(codec, pix)), "{codec} {pix}");
        }
    }

    /// RULE_TEN_BIT_OUTPUT: HDR with H.264 fails before rendering, with a reason.
    #[test]
    fn hdr_with_h264_is_refused_up_front() {
        let hdr = |t: &str| ProbeInfo {
            codec: "hevc".into(),
            pixel_format: Some("yuv420p10le".into()),
            color_transfer: Some(t.into()),
            ..probe()
        };
        let e = classic_support_error(&hdr("smpte2084"), &Settings::default()).unwrap();
        assert!(e.contains("HDR10 (PQ)") && e.contains("HEVC or AV1"), "{e}");
        let e = classic_support_error(&hdr("arib-std-b67"), &Settings::default()).unwrap();
        assert!(e.contains("HLG"), "{e}");
        for codec in [Codec::Hevc, Codec::Av1] {
            let s = Settings {
                codec,
                ..Settings::default()
            };
            assert_eq!(classic_support_error(&hdr("smpte2084"), &s), None);
        }
        let native = Settings {
            engine: Engine::Native,
            ..Settings::default()
        };
        assert_eq!(classic_support_error(&hdr("smpte2084"), &native), None);
        assert_eq!(
            classic_support_error(&hdr("bt709"), &Settings::default()),
            None
        );
    }
}
