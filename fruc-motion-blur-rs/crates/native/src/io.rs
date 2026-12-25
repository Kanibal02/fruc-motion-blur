//! ffmpeg/ffprobe child processes (raw NV12 over pipes) and input probing.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::{Codec, Error, Result};

#[cfg(windows)]
fn no_window(cmd: &mut Command) {
    spawn_flags(cmd, false);
}
#[cfg(not(windows))]
fn no_window(_cmd: &mut Command) {}

/// CREATE_NO_WINDOW, plus BELOW_NORMAL_PRIORITY_CLASS when `low_priority`.
#[cfg(windows)]
fn spawn_flags(cmd: &mut Command, low_priority: bool) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    cmd.creation_flags(
        CREATE_NO_WINDOW
            | if low_priority {
                BELOW_NORMAL_PRIORITY_CLASS
            } else {
                0
            },
    );
}
#[cfg(not(windows))]
fn spawn_flags(_cmd: &mut Command, _low_priority: bool) {}

/// Where child-process stderr lines and warnings go: a channel drained by `render`'s calling
/// thread (None = our own stderr).
pub type LogTx = std::sync::mpsc::Sender<String>;

/// Forward each stderr line of `child` to `log` (or our stderr); the thread ends at EOF.
fn forward_stderr(
    child: &mut Child,
    log: Option<LogTx>,
    prefix: &'static str,
) -> Option<std::thread::JoinHandle<()>> {
    use std::io::BufRead;
    child.stderr.take().map(|err| {
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(err).lines() {
                let Ok(line) = line else { break };
                match &log {
                    Some(tx) => {
                        let _ = tx.send(format!("{prefix}{line}"));
                    }
                    None => eprintln!("{prefix}{line}"),
                }
            }
        })
    })
}

/// Anonymous pipe with a large kernel buffer (std's pipes are small, which caps raw 1440p
/// NV12 transfers). Returns (read end, write end); std makes the child's end inheritable.
#[cfg(windows)]
pub fn big_pipe(size: u32) -> Result<(std::fs::File, std::fs::File)> {
    use std::os::windows::io::FromRawHandle;
    let mut r = std::ptr::null_mut();
    let mut w = std::ptr::null_mut();
    let ok = unsafe {
        windows_sys::Win32::System::Pipes::CreatePipe(&mut r, &mut w, std::ptr::null(), size)
    };
    if ok == 0 {
        return Err(Error(format!(
            "CreatePipe: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(unsafe {
        (
            std::fs::File::from_raw_handle(r as _),
            std::fs::File::from_raw_handle(w as _),
        )
    })
}

pub const PIPE_BYTES: u32 = 16 << 20;

fn seek_args(start: Option<f64>, duration: Option<f64>) -> Vec<String> {
    let mut a = Vec::new();
    if let Some(s) = start {
        a.push("-ss".into());
        a.push(format!("{s:.6}"));
    }
    if let Some(d) = duration {
        a.push("-t".into());
        a.push(format!("{d:.6}"));
    }
    a
}

/// What ffprobe says about the input.
#[derive(Debug, Clone, Default)]
pub struct ProbeInfo {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration: f64,
    pub nb_frames: u64,
    pub pix_fmt: String,
    pub audio_codec: Option<String>,
    /// video stream start_time and container start_time, seconds (0 if unknown)
    pub video_start: f64,
    pub format_start: f64,
    /// ffprobe colour tags of the video stream ("" if unknown)
    pub color_range: String,
    pub color_space: String,
    pub color_transfer: String,
    pub color_primaries: String,
    /// r_frame_rate != avg_frame_rate (likely variable frame rate)
    pub maybe_vfr: bool,
    /// absolute stream index of the video stream used (the first video stream that is not an
    /// attached picture / cover art); None = unknown (the children then use `V:0`)
    pub video_index: Option<usize>,
    /// display-matrix rotation of the video stream in ffprobe's convention (degrees
    /// counter-clockwise, e.g. -90 for a portrait phone recording stored landscape); 0 = none.
    /// The engine works in the STORED orientation and hands this on (see `Stats::rotation`).
    pub rotation: f64,
    /// ffprobe field_order ("progressive", "tt", "bb", "tb", "bt", "unknown" or "")
    pub field_order: String,
    /// sample aspect ratio (0/0 or 1/1 = square pixels)
    pub sar_num: u32,
    pub sar_den: u32,
    /// codec names of every audio stream, in stream order (`audio_codec` is the first)
    pub audio_codecs: Vec<String>,
}

impl ProbeInfo {
    /// HDR transfer (PQ / HLG): the engine is 8-bit SDR, so the decoder tone-maps it
    pub fn hdr(&self) -> bool {
        matches!(self.color_transfer.as_str(), "smpte2084" | "arib-std-b67")
    }
    /// interlaced per the stream's field order (deinterlaced by the decoder)
    pub fn interlaced(&self) -> bool {
        matches!(self.field_order.as_str(), "tt" | "bb" | "tb" | "bt")
    }
    /// non-square pixels
    pub fn anamorphic(&self) -> bool {
        self.sar_num > 0 && self.sar_den > 0 && self.sar_num != self.sar_den
    }
    /// The decoder's `-map` target for the video stream.
    pub fn video_map(&self) -> String {
        match self.video_index {
            Some(i) => format!("0:{i}"),
            None => "0:V:0".into(),
        }
    }
    /// full-range (pc/jpeg) luma/chroma
    pub fn full_range(&self) -> bool {
        self.color_range == "pc" || self.color_range == "jpeg" || self.pix_fmt.starts_with("yuvj")
    }
    /// more than 8 bits per component (converted to 8-bit NV12 by the decoder)
    pub fn high_bit_depth(&self) -> bool {
        let f = self.pix_fmt.as_str();
        f.contains("10") || f.contains("12") || f.contains("16") || f.starts_with("p01")
    }
}

/// A colour tag value usable on the output, or the bt709 default when unknown.
fn tag_or_bt709(v: &str) -> &str {
    match v {
        "" | "unknown" | "reserved" | "unspecified" => "bt709",
        v => v,
    }
}

/// ffprobe next to the given ffmpeg executable.
pub fn ffprobe_for(ffmpeg: &Path) -> PathBuf {
    let name = if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };
    match ffmpeg.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.join(name),
        _ => PathBuf::from(name),
    }
}

fn parse_rate(s: &str) -> Option<(u32, u32)> {
    let mut it = s.trim().split('/');
    let n: u32 = it.next()?.trim().parse().ok()?;
    let d: u32 = it.next().unwrap_or("1").trim().parse().ok()?;
    if n == 0 || d == 0 { None } else { Some((n, d)) }
}

pub fn probe(ffmpeg: &Path, input: &Path) -> Result<ProbeInfo> {
    let run = |args: &[&str]| -> Result<String> {
        let mut cmd = Command::new(ffprobe_for(ffmpeg));
        cmd.args(["-v", "error"]).args(args).arg(input);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        no_window(&mut cmd);
        let out = cmd
            .output()
            .map_err(|e| Error(format!("spawn ffprobe: {e}")))?;
        if !out.status.success() {
            return Err(Error(format!(
                "ffprobe failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    // every stream (the video stream is the first one that is not an attached picture: a cover
    // art stream can come first) plus the container
    let v = run(&[
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt,start_time,color_range,color_space,color_transfer,color_primaries,field_order,sample_aspect_ratio:stream_disposition=attached_pic:stream_side_data=rotation:format=duration,start_time",
        "-of",
        "default",
    ])?;
    let mut p = ProbeInfo::default();
    let mut r_rate = None;
    let mut avg_rate = None;
    // parse section by section: [STREAM] ... [/STREAM], [FORMAT] ... [/FORMAT]
    let mut streams: Vec<std::collections::HashMap<String, String>> = Vec::new();
    let mut format: std::collections::HashMap<String, String> = Default::default();
    let mut cur: Option<std::collections::HashMap<String, String>> = None;
    let mut in_format = false;
    for line in v.lines() {
        let t = line.trim();
        match t {
            "[STREAM]" => cur = Some(Default::default()),
            "[/STREAM]" => streams.extend(cur.take()),
            "[FORMAT]" => in_format = true,
            "[/FORMAT]" => in_format = false,
            _ => {
                let Some((k, val)) = t.split_once('=') else {
                    continue;
                };
                // side data keys ("rotation") and "DISPOSITION:attached_pic" stay in the stream
                let k = k.trim().trim_start_matches("DISPOSITION:").to_string();
                if let Some(s) = cur.as_mut() {
                    s.entry(k).or_insert_with(|| val.trim().to_string());
                } else if in_format {
                    format.insert(k, val.trim().to_string());
                }
            }
        }
    }
    let get = |m: &std::collections::HashMap<String, String>, k: &str| {
        m.get(k).cloned().unwrap_or_default()
    };
    let num = |s: String, d: f64| s.parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or(d);
    let vs = streams
        .iter()
        .find(|s| get(s, "codec_type") == "video" && get(s, "attached_pic") != "1")
        .ok_or_else(|| Error("ffprobe: no video stream".into()))?;
    p.video_index = get(vs, "index").parse().ok();
    p.width = get(vs, "width").parse().unwrap_or(0);
    p.height = get(vs, "height").parse().unwrap_or(0);
    r_rate = parse_rate(&get(vs, "r_frame_rate")).or(r_rate);
    avg_rate = parse_rate(&get(vs, "avg_frame_rate")).or(avg_rate);
    p.nb_frames = get(vs, "nb_frames").parse().unwrap_or(0);
    p.pix_fmt = get(vs, "pix_fmt");
    p.video_start = num(get(vs, "start_time"), 0.0);
    p.color_range = get(vs, "color_range");
    p.color_space = get(vs, "color_space");
    p.color_transfer = get(vs, "color_transfer");
    p.color_primaries = get(vs, "color_primaries");
    p.field_order = get(vs, "field_order");
    p.rotation = num(get(vs, "rotation"), 0.0);
    if let Some((a, b)) = get(vs, "sample_aspect_ratio").split_once(':') {
        p.sar_num = a.trim().parse().unwrap_or(0);
        p.sar_den = b.trim().parse().unwrap_or(0);
    }
    p.format_start = num(get(&format, "start_time"), 0.0);
    p.duration = num(get(&format, "duration"), 0.0);
    p.audio_codecs = streams
        .iter()
        .filter(|s| get(s, "codec_type") == "audio")
        .map(|s| get(s, "codec_name"))
        .collect();
    p.audio_codec = p.audio_codecs.first().cloned();
    // The average rate, except for variable-frame-rate input whose nominal (r_frame_rate) rate
    // is plausibly the capture rate (avg < r <= 1.5 avg: dropped frames lower the average).
    // Any r above avg counts (a phone's 60 fps recording averaged 59.43, under 1 % below).
    let rate_of = |r: (u32, u32)| r.0 as f64 / r.1 as f64;
    let (n, d) = match (avg_rate, r_rate) {
        // [round 4 fix] any average below the nominal rate snaps to it (was: only > 1 % below, so a
        // few dropped frames kept an odd average rate that --fps then refused as non-integer)
        (Some(a), Some(r)) if rate_of(r) > rate_of(a) && rate_of(r) <= rate_of(a) * 1.5 => r,
        _ => avg_rate
            .or(r_rate)
            .ok_or_else(|| Error("ffprobe: no frame rate".into()))?,
    };
    p.fps_num = n;
    p.fps_den = d;
    p.maybe_vfr = match (r_rate, avg_rate) {
        (Some((a, b)), Some((c, e))) => (a as f64 / b as f64 - c as f64 / e as f64).abs() > 0.01,
        _ => false,
    };
    if p.width == 0 || p.height == 0 {
        return Err(Error("ffprobe: no video stream".into()));
    }
    Ok(p)
}

/// Decoder child: the reader thread owns `stdout`, the controlling thread keeps `child`.
pub struct Decoder {
    pub child: Child,
    pub stdout: Option<Box<dyn Read + Send>>,
    pub frame_bytes: usize,
}

/// Fill `buf` with the next frame from a raw pipe; Ok(false) at clean EOF.
pub fn read_frame(r: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let n_total = buf.len();
    let mut got = 0;
    while got < n_total {
        let n = r.read(&mut buf[got..])?;
        if n == 0 {
            if got == 0 {
                return Ok(false);
            }
            return Err(Error(format!(
                "decoder: truncated frame ({got} of {n_total} bytes)"
            )));
        }
        got += n;
    }
    Ok(true)
}

impl Decoder {
    /// `pad_w`/`pad_h`: output buffer size (>= width/height); padding is added on the right
    /// and bottom by ffmpeg's pad filter when needed.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        ffmpeg: &Path,
        input: &Path,
        width: u32,
        height: u32,
        pad_w: u32,
        pad_h: u32,
        start: Option<f64>,
        duration: Option<f64>,
        hwdec: bool,
    ) -> Result<Decoder> {
        Self::spawn_ex(
            ffmpeg,
            input,
            width,
            height,
            pad_w,
            pad_h,
            start,
            duration,
            hwdec,
            &DecodeOpts::default(),
        )
    }

    /// As `spawn`, plus constant-frame-rate output and range conversion (see `DecodeOpts`).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_ex(
        ffmpeg: &Path,
        input: &Path,
        width: u32,
        height: u32,
        pad_w: u32,
        pad_h: u32,
        start: Option<f64>,
        duration: Option<f64>,
        hwdec: bool,
        o: &DecodeOpts,
    ) -> Result<Decoder> {
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if o.tonemap {
            // libplacebo needs a Vulkan device; it uploads the (NVDEC-decoded, downloaded)
            // frames itself and returns NV12 in system memory
            cmd.args([
                "-init_hw_device",
                "vulkan=fmbvk",
                "-filter_hw_device",
                "fmbvk",
            ]);
        }
        if hwdec {
            cmd.args(["-hwaccel", "cuda"]);
        }
        cmd.args(seek_args(start, duration));
        // Stored orientation: without this ffmpeg inserts a CPU transpose for a display-matrix
        // rotation and pipes e.g. 2160x3840 frames to an engine sized 3840x2160 (same byte
        // count, so no error: a sheared garbage picture). The rotation is carried to the
        // output as metadata instead (see `EncodeSpec::rotation`).
        cmd.arg("-noautorotate");
        cmd.arg("-i").arg(input);
        cmd.args(["-map", o.map.as_deref().unwrap_or("0:V:0")]);
        let mut vf: Vec<String> = Vec::new();
        if o.deinterlace {
            // same frame rate (one frame per frame); only frames flagged interlaced are touched
            vf.push("bwdif=mode=send_frame:parity=auto:deint=interlaced".into());
        }
        if o.tonemap {
            // HDR (PQ/HLG, BT.2020) -> SDR BT.709 limited range, tone-mapped on the GPU
            vf.push("libplacebo=tonemapping=auto:gamut_mode=perceptual:colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv:format=nv12".into());
        } else if o.full_to_limited {
            vf.push("scale=in_range=pc:out_range=tv".into());
        }
        if let Some((n, d)) = o.cfr {
            // the first frame becomes t=0 (the source's start offset is restored by the
            // encoder's -itsoffset); gaps/jitter are then filled/dropped to the nominal rate
            vf.push("setpts=PTS-STARTPTS".into());
            cmd.args(["-fps_mode", "cfr", "-r", &format!("{n}/{d}")]);
        } else {
            cmd.args(["-fps_mode", "passthrough"]);
        }
        if pad_w != width || pad_h != height {
            vf.push(format!("pad={pad_w}:{pad_h}:0:0"));
        }
        if !vf.is_empty() {
            cmd.args(["-vf", &vf.join(",")]);
        }
        cmd.args(["-f", "rawvideo", "-pix_fmt", "nv12", "-"]);
        let errs = if o.log.is_some() {
            Stdio::piped()
        } else {
            Stdio::inherit()
        };
        #[cfg(windows)]
        let (rd, wr) = big_pipe(PIPE_BYTES)?;
        #[cfg(windows)]
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(wr))
            .stderr(errs);
        #[cfg(not(windows))]
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(errs);
        spawn_flags(&mut cmd, o.low_priority);
        #[allow(unused_mut)]
        let mut child = cmd
            .spawn()
            .map_err(|e| Error(format!("spawn decoder {}: {e}", ffmpeg.display())))?;
        drop(cmd); // closes our copy of the child's write end, so EOF arrives
        if o.log.is_some() {
            // detached: ends when the decoder exits or is killed
            let _ = forward_stderr(&mut child, o.log.clone(), "decoder: ");
        }
        #[cfg(windows)]
        let stdout: Option<Box<dyn Read + Send>> = Some(Box::new(rd));
        #[cfg(not(windows))]
        let stdout: Option<Box<dyn Read + Send>> = child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>);
        Ok(Decoder {
            child,
            stdout,
            frame_bytes: (pad_w * pad_h * 3 / 2) as usize,
        })
    }

    /// Convenience for tools that read on the same thread.
    pub fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool> {
        let n = self.frame_bytes;
        let s = self
            .stdout
            .as_mut()
            .ok_or_else(|| Error("decoder stdout taken".into()))?;
        read_frame(s, &mut buf[..n])
    }
}

/// Extra decoder options used by `render`.
#[derive(Debug, Clone, Default)]
pub struct DecodeOpts {
    /// constant frame rate at this rate (frames duplicated/dropped by timestamp before the
    /// engine, so the frame count matches the nominal rate and the audio stays in sync)
    pub cfr: Option<(u32, u32)>,
    /// convert full-range input to limited range (the engine and the output are limited range)
    pub full_to_limited: bool,
    /// tone-map HDR (PQ/HLG) to SDR BT.709 with libplacebo on a Vulkan device
    pub tonemap: bool,
    /// deinterlace (bwdif, same frame rate) before the engine
    pub deinterlace: bool,
    /// `-map` target of the video stream (None = "0:V:0", the first non-cover-art video)
    pub map: Option<String>,
    /// start the decoder at BELOW_NORMAL priority (Windows)
    pub low_priority: bool,
    /// forward the decoder's stderr lines here (None = inherit our stderr)
    pub log: Option<LogTx>,
}

pub struct EncodeSpec<'a> {
    pub ffmpeg: &'a Path,
    pub output: &'a Path,
    pub audio_from: Option<&'a Path>,
    /// probed audio codec of `audio_from` (None = no audio stream)
    pub audio_codec: Option<&'a str>,
    /// codec names of ALL audio streams of `audio_from` (every one is mapped; empty = only
    /// `audio_codec`, the first)
    pub audio_codecs: &'a [String],
    /// several tracks: mix them into one
    pub merge_audio: bool,
    /// display-matrix rotation for the output (ffprobe convention, degrees CCW; 0 = none),
    /// written with `-display_rotation` (Matroska/MP4/MOV keep it, MPEG-TS cannot)
    pub rotation: f64,
    /// sample aspect ratio for the output (0 or equal = square, not written)
    pub sar_num: u32,
    pub sar_den: u32,
    /// visible size; the piped frames are `pad_w` x `pad_h`
    pub width: u32,
    pub height: u32,
    pub pad_w: u32,
    pub pad_h: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub start: Option<f64>,
    pub duration: Option<f64>,
    pub codec: Codec,
    pub qp: u32,
    pub preset: &'a str,
    /// colour tags of the source (ffprobe names; unknown -> bt709); range is always tv
    pub color_space: &'a str,
    pub color_transfer: &'a str,
    pub color_primaries: &'a str,
    /// start time of the first piped frame in the output timeline, seconds (source video
    /// start offset relative to the audio); applied in microseconds by the filter graph
    /// (`settb=AVTB,setpts=PTS+<us>` + `-enc_time_base:v filter`), not on the 1/fps grid
    pub video_offset: f64,
    /// start the encoder at BELOW_NORMAL priority (Windows)
    pub low_priority: bool,
    /// forward the encoder's stderr lines here (None = our stderr); the tail is kept either way
    pub log: Option<LogTx>,
}

/// Encoder child: the writer thread owns `stdin`, the controlling thread keeps `child`.
pub struct Encoder {
    pub child: Child,
    pub stdin: Option<Box<dyn Write + Send>>,
    /// last lines the encoder wrote to stderr (each line is also forwarded to our stderr)
    pub stderr_tail: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
    stderr_thread: Option<std::thread::JoinHandle<()>>,
}

impl Encoder {
    /// The last stderr lines, joined with " | " (waits for the stderr reader to finish, so
    /// call it after the child has exited or been killed).
    pub fn stderr_summary(&mut self) -> String {
        if let Some(t) = self.stderr_thread.take() {
            let _ = t.join();
        }
        let v = self
            .stderr_tail
            .lock()
            .map(|q| q.iter().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        if v.is_empty() {
            "(no stderr output)".into()
        } else {
            v.join(" | ")
        }
    }
}

type StderrTail = (
    std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
    Option<std::thread::JoinHandle<()>>,
);

fn spawn_stderr_tail(child: &mut Child, log: Option<LogTx>) -> StderrTail {
    use std::io::BufRead;
    let tail = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()));
    let th = child.stderr.take().map(|err| {
        let tail = tail.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(err).lines() {
                let Ok(line) = line else { break };
                match &log {
                    Some(tx) => {
                        let _ = tx.send(format!("encoder: {line}"));
                    }
                    None => eprintln!("{line}"),
                }
                if let Ok(mut q) = tail.lock() {
                    if q.len() >= 8 {
                        q.pop_front();
                    }
                    q.push_back(line);
                }
            }
        })
    });
    (tail, th)
}

/// The filter graph that mixes the `tracks` audio tracks of input number `input` into one,
/// `[mixed]`. The same as `fmb_core::merge_audio_graph` (a test in fmb-flow compares them).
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

/// Audio codecs that are stream-copied; anything else is re-encoded to AAC 320k.
pub fn audio_copyable(codec: &str) -> bool {
    matches!(codec, "aac" | "ac3" | "eac3" | "mp3")
}

impl Encoder {
    pub fn spawn(s: &EncodeSpec) -> Result<Encoder> {
        // [round 5b fix] ffmpeg's MPEG-TS muxer writes AV1 without a readable video stream (exit
        // code 0, audio only); refuse instead of producing a broken file
        if matches!(s.codec, Codec::Av1) && s.output.as_os_str() != "null" {
            let e = s
                .output
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(e.as_str(), "ts" | "m2ts" | "mts") {
                return Err(Error(format!(
                    "AV1 cannot be written to a .{e} file (MPEG-TS); use .mkv or .mp4"
                )));
            }
        }
        let mut cmd = Command::new(s.ffmpeg);
        cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
        cmd.args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-s",
            &format!("{}x{}", s.pad_w, s.pad_h),
        ]);
        // Declare the colour of the raw frames on the INPUT side. Untagged rawvideo is treated as
        // BT.601 and ffmpeg then inserts a 601 -> 709 matrix conversion because of the output tags
        // below, which shifted every colour (found by the round-1 picture review).
        cmd.args([
            "-color_range",
            "tv",
            "-colorspace",
            tag_or_bt709(s.color_space),
            "-color_primaries",
            tag_or_bt709(s.color_primaries),
            "-color_trc",
            tag_or_bt709(s.color_transfer),
        ]);
        let rate = format!("{}/{}", s.fps_num, s.fps_den);
        cmd.args(["-framerate", &rate]);
        if s.fps_den == 1001 && s.fps_num > 60_000 {
            // ffmpeg takes 120000/1001 for 120, and the sound drifts away; `-r` is taken as it is
            cmd.args(["-r", &rate]);
        }
        if s.rotation.is_finite() && s.rotation.abs() > 0.01 {
            // metadata only: -noautorotate keeps ffmpeg from rotating the pixels itself
            cmd.args([
                "-noautorotate",
                "-display_rotation:v:0",
                &format!("{}", s.rotation),
            ]);
        }
        cmd.args(["-i", "-"]);
        // Video start offset in whole microseconds. -itsoffset on the raw input rounded it to the
        // input's 1/fps time base (mvmnt: 0.033333 instead of 0.032031 s).
        let offset_us = (s.video_offset * 1e6).round();
        let offset_us = if offset_us.is_finite() && offset_us >= 1.0 {
            offset_us as i64
        } else {
            0
        };
        let with_audio =
            s.audio_from.is_some() && s.audio_codec.is_some() && s.output.as_os_str() != "null";
        // A segment's piped video covers [video_offset, video_offset + duration) of the output
        // timeline (the first frame keeps the source's start offset), so the segment end is
        // duration + video_offset for both streams. Ending at `duration` dropped the last
        // video_offset x fps frames (mvmnt: video starts at 0.033 s, 4 of 720 frames lost).
        let seg_end = s.duration.map(|d| d + s.video_offset.max(0.0));
        if let (Some(a), true) = (s.audio_from, with_audio) {
            cmd.args(seek_args(s.start, seg_end));
            cmd.arg("-i").arg(a);
            let merge = s.merge_audio && s.audio_codecs.len() > 1;
            if merge {
                cmd.args([
                    "-filter_complex",
                    &merge_audio_graph(1, s.audio_codecs.len()),
                ]);
            }
            // every audio track, each copied when the codec allows it, else AAC 320k
            cmd.args([
                "-map",
                "0:v:0",
                "-map",
                if merge { "[mixed]" } else { "1:a?" },
            ]);
            let codecs: Vec<&str> = if s.audio_codecs.is_empty() {
                s.audio_codec.into_iter().collect()
            } else {
                s.audio_codecs.iter().map(|c| c.as_str()).collect()
            };
            if merge {
                cmd.args(["-c:a", "aac", "-b:a", "320k"]);
            } else if codecs.iter().all(|c| audio_copyable(c)) {
                cmd.args(["-c:a", "copy"]);
            } else {
                for (i, c) in codecs.iter().enumerate() {
                    if audio_copyable(c) {
                        cmd.args([format!("-c:a:{i}"), "copy".into()]);
                    } else {
                        cmd.args([
                            format!("-c:a:{i}"),
                            "aac".into(),
                            format!("-b:a:{i}"),
                            "320k".into(),
                        ]);
                    }
                }
            }
        } else {
            cmd.args(["-map", "0:v:0"]);
        }
        let mut vf: Vec<String> = Vec::new();
        if s.pad_w != s.width || s.pad_h != s.height {
            // odd sizes: 4:2:0 cannot be odd, crop to the even size at or below (1919x1079 ->
            // 1918x1078; ffmpeg's crop would round the same way)
            vf.push(format!("crop={}:{}:0:0", s.width & !1, s.height & !1));
        }
        if s.sar_num > 0 && s.sar_den > 0 && s.sar_num != s.sar_den {
            vf.push(format!("setsar={}/{}", s.sar_num, s.sar_den));
        }
        if offset_us > 0 {
            vf.push(format!("settb=AVTB,setpts=PTS+{offset_us}"));
        }
        if !vf.is_empty() {
            cmd.args(["-vf", &vf.join(",")]);
        }
        if offset_us > 0 {
            // keep the filter's microsecond time base in the encoder (as the Classic engine
            // does); frames are already constant-rate, so no output frame-rate conversion
            cmd.args(["-enc_time_base:v", "filter", "-fps_mode:v", "passthrough"]);
        }
        let null_out = s.output.as_os_str() == "null";
        if null_out {
            // benchmark sink: read the pipe, encode nothing
            cmd.args(["-f", "null", "-"]);
            return spawn_with_stdin(cmd, s.low_priority, s.log.clone());
        }
        let enc = match s.codec {
            Codec::H264 => "h264_nvenc",
            Codec::Hevc => "hevc_nvenc",
            Codec::Av1 => "av1_nvenc",
        };
        cmd.args([
            "-c:v",
            enc,
            "-preset",
            s.preset,
            "-rc",
            "constqp",
            "-qp",
            &s.qp.to_string(),
        ]);
        // output tags = the source's (full-range sources were converted to tv by the decoder)
        cmd.args(["-color_range", "tv"]);
        cmd.args([
            "-colorspace",
            tag_or_bt709(s.color_space),
            "-color_primaries",
            tag_or_bt709(s.color_primaries),
        ]);
        cmd.args(["-color_trc", tag_or_bt709(s.color_transfer)]);
        if with_audio {
            // A segment ends at its duration for both streams (not -shortest: with a video start
            // offset, -shortest cut the last video frames of the segment). A full clip keeps
            // both streams' own ends, as in the source.
            if let Some(d) = seg_end {
                cmd.args(["-t", &format!("{d:.6}")]);
            }
        }
        let ext = s
            .output
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "mp4" || ext == "mov" {
            cmd.args(["-movflags", "+faststart"]);
        }
        // [round 5b fix] a trimmed start (input -ss on the copied audio) has the same problem in
        // every container: the demuxer seeks by the VIDEO stream's keyframe index, so the copied
        // audio began at the keyframe before the seek point (tas --ss 1: source 0 s, i.e. pts -1 s);
        // Matroska then shifted the whole file by +1 s (video start 1.0, audio 0: 1 s A/V offset,
        // kept by a remux to MP4) and MP4 carried the extra second behind an edit list. Output
        // -ss 0 drops the copied packets before the output start there too.
        let trimmed = s.start.is_some_and(|t| t > 0.0);
        if with_audio && (trimmed || matches!(ext.as_str(), "ts" | "m2ts" | "mts")) {
            // [round 5b speed] MPEG-TS cannot carry the copied audio's priming / pre-roll (the
            // AAC packet at pts -1024 samples that MP4 hides with an edit list, or the packets
            // before a seek point): the muxer kept it and the whole file started there, so the
            // video began 21.3 ms after the audio, also after the remux to MP4. Output -ss 0
            // drops the copied packets before the output start; video and audio then both start
            // at the source's offsets (Matroska / MP4 keep using their own mechanisms).
            cmd.args(["-ss", "0"]);
        }
        cmd.arg(s.output);
        spawn_with_stdin(cmd, s.low_priority, s.log.clone())
    }
}

#[allow(unused_variables)]
fn spawn_with_stdin(mut cmd: Command, low_priority: bool, log: Option<LogTx>) -> Result<Encoder> {
    #[cfg(windows)]
    {
        let (rd, wr) = big_pipe(PIPE_BYTES)?;
        cmd.stdin(Stdio::from(rd))
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        spawn_flags(&mut cmd, low_priority);
        let mut child = cmd
            .spawn()
            .map_err(|e| Error(format!("spawn encoder: {e}")))?;
        drop(cmd); // closes our copy of the child's read end
        let (stderr_tail, stderr_thread) = spawn_stderr_tail(&mut child, log);
        Ok(Encoder {
            child,
            stdin: Some(Box::new(wr)),
            stderr_tail,
            stderr_thread,
        })
    }
    #[cfg(not(windows))]
    {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| Error(format!("spawn encoder: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .map(|s| Box::new(s) as Box<dyn Write + Send>);
        let (stderr_tail, stderr_thread) = spawn_stderr_tail(&mut child, log);
        Ok(Encoder {
            child,
            stdin,
            stderr_tail,
            stderr_thread,
        })
    }
}

/// Write all of `data` to the encoder pipe.
pub fn write_all(w: &mut impl Write, data: &[u8]) -> Result<()> {
    w.write_all(data)?;
    Ok(())
}
