//! fmb-native: optical-flow vector motion blur on NVIDIA's hardware optical flow
//! (VK_NV_optical_flow).

pub mod debug;
pub mod engine;
pub mod gpu;
pub mod io;
mod kit;
mod mask_net;
mod net;
mod quality;
pub mod shaders;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(format!("io: {e}"))
    }
}
impl From<String> for Error {
    fn from(e: String) -> Self {
        Error(e)
    }
}
impl From<&str> for Error {
    fn from(e: &str) -> Self {
        Error(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowQuality {
    Fast,
    Medium,
    Slow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
    Av1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weighting {
    Box,
    Tent,
    Gaussian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugView {
    None,
    Flow,
    Cost,
    Mask,
    Samples,
    Confidence,
}

/// Speed against picture quality
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// a coarser motion field: about a third faster, slightly rougher edges in fast motion
    Speed,
    #[default]
    Balanced,
    /// a second pass with pictures in between by a neural network (`quality`): several times
    /// slower, fewer artifacts next to fast motion
    Quality,
}

#[derive(Debug, Clone)]
pub struct NativeParams {
    pub input: PathBuf,
    pub output: PathBuf,
    pub ffmpeg: PathBuf,
    /// 0 = probe with ffprobe
    pub width: u32,
    pub height: u32,
    /// 0 = probe with ffprobe
    pub fps_num: u32,
    pub fps_den: u32,
    pub start: Option<f64>,
    pub duration: Option<f64>,
    pub codec: Codec,
    pub qp: u32,
    /// NVENC preset (p1..p7)
    pub preset: String,
    /// Vulkan physical device; None = first device with VK_NV_optical_flow (discrete first)
    pub device_index: Option<usize>,
    pub hwdec: bool,
    pub flow_quality: FlowQuality,
    pub grid: u32,
    pub temporal_hints: bool,
    /// cap of the adaptive per-pixel sample count
    pub max_samples: u32,
    /// exposure as a fraction of the frame interval (1.0 = 360 degrees)
    pub shutter: f32,
    /// target spacing between samples along a streak, px
    pub sample_spacing: f32,
    pub weighting: Weighting,
    pub jitter: bool,
    pub hud_protect: bool,
    pub hud_sensitivity: f32,
    /// AI Masking (experimental): a network finds the UI instead of the engine's own search
    /// (only with `hud_protect`)
    pub ai_masking: bool,
    /// Twice the source's frame rate: the network of Quality makes the frames in between, and
    /// the blur is that of the doubled clip (`shutter` counts its frames). Not together with
    /// `output_fps`.
    pub double_rate: bool,
    /// A clip with several audio tracks: all of them mixed into one
    pub merge_audio: bool,
    /// per-pixel static-overlay guard (detailed pixel unchanged over 3 frames but long vector)
    pub artifact_guard: bool,
    /// blend in linear light: the blur shader converts every sample BT.709 limited YCbCr ->
    /// R'G'B' -> ^2.4, averages, and converts back (implemented since stage 3; costs more
    /// fetches). It assumes the BT.709 matrix/transfer whatever the source tags say (a warning
    /// is logged for other tags).
    pub linear_light: bool,
    /// how much time to spend on the picture
    pub mode: Mode,
    pub debug_view: DebugView,
    /// output frame indices to dump as PNG into `dump_dir`
    pub dump_frames: Vec<u64>,
    pub dump_dir: Option<PathBuf>,
    /// Output frame rate: 0 = the source rate. Otherwise the rate is only ever reduced, and
    /// only when the source is faster by more than 0.5 fps (as the Classic engine's
    /// `output_rate`): `output_fps/1`, or the matching NTSC rate (`output_fps*1000/1001`) for an
    /// NTSC-family source that is a whole multiple of it. The source/output ratio must be an
    /// integer n (one output frame per n source frames, centred on a source frame); other
    /// ratios are refused. `shutter` is then measured in OUTPUT frame intervals.
    pub output_fps: u32,
    /// start both ffmpeg children at BELOW_NORMAL priority (Windows)
    pub low_priority: bool,
    /// Start once more in this process after a driver reset (default). Off in the app's render
    /// process: the driver can hang in a process that lost its device, the app starts a new one.
    pub retry_device_lost: bool,
    /// an ffprobe result the caller already has (width, height, fps, start times, duration,
    /// audio codec, colour tags, pix_fmt); None = `render` runs ffprobe itself
    pub probe: Option<io::ProbeInfo>,
}

impl NativeParams {
    pub fn new(input: PathBuf, output: PathBuf, ffmpeg: PathBuf) -> Self {
        NativeParams {
            input,
            output,
            ffmpeg,
            width: 0,
            height: 0,
            fps_num: 0,
            fps_den: 1,
            start: None,
            duration: None,
            codec: Codec::Hevc,
            qp: 20,
            preset: "p4".into(),
            device_index: None,
            hwdec: true,
            flow_quality: FlowQuality::Medium,
            grid: 4,
            temporal_hints: true,
            max_samples: 32,
            shutter: 1.0,
            sample_spacing: 1.25,
            weighting: Weighting::Box,
            jitter: true,
            hud_protect: true,
            hud_sensitivity: 0.5,
            ai_masking: false,
            double_rate: false,
            merge_audio: false,
            artifact_guard: true,
            linear_light: false,
            mode: Mode::Balanced,
            debug_view: DebugView::None,
            dump_frames: Vec::new(),
            dump_dir: None,
            output_fps: 0,
            low_priority: false,
            retry_device_lost: true,
            probe: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Progress {
    pub frames_done: u64,
    /// estimated total output frames (0 = unknown)
    pub frames_total: u64,
    pub fps: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub frames: u64,
    pub seconds: f64,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    /// GPU thread blocked waiting for a decoded frame (reader slower than GPU)
    pub decode_wait: f64,
    /// recording + submitting (host)
    pub upload_submit: f64,
    /// GPU thread blocked waiting for GPU results
    pub gpu_wait: f64,
    /// GPU thread blocked waiting for the writer to free a readback slot (encoder slower)
    pub encode_wait: f64,
    /// GPU stage time sums from timestamps, seconds
    pub gpu_upload: f64,
    pub gpu_flow: f64,
    pub gpu_post: f64,
    /// pushes whose flow started before the previous blur ended (GPU overlap), of `lead_n`
    /// measured, and the summed lead in seconds (see `engine::GpuTimes::flow_lead`)
    pub gpu_overlap_n: u64,
    pub gpu_lead_n: u64,
    pub gpu_lead: f64,
    /// reader thread: time inside pipe reads and MB/s while reading
    pub pipe_read_s: f64,
    pub pipe_read_mbps: f64,
    /// writer thread: time inside pipe writes and MB/s while writing
    pub pipe_write_s: f64,
    pub pipe_write_mbps: f64,
    /// source frames decoded and run through the optical flow (`frames` = output frames)
    pub source_frames: u64,
    /// output frame rate and the number of source frames per output frame
    pub out_fps_num: u32,
    pub out_fps_den: u32,
    pub frame_step: u32,
    /// exposure of an output frame in SOURCE frame intervals (after clamping to 2 output
    /// intervals; [round 5b long] above 2.0 it is built from several per-frame blurs)
    pub shutter_effective: f32,
    /// Display-matrix rotation of the source (ffprobe convention: degrees counter-clockwise,
    /// e.g. -90 for a portrait phone video stored landscape); 0 = none. The engine renders the
    /// STORED orientation and writes this rotation into the output with `-display_rotation`:
    /// Matroska/MP4/MOV keep it, MPEG-TS cannot. The app's remux to MP4 must therefore pass
    /// `-display_rotation:v:0 <rotation>` as an INPUT option before `-i <intermediate>` when
    /// this is non-zero (works with `-c copy`; harmless for a Matroska intermediate).
    pub rotation: f64,
    /// encoded (stored) size: `width`/`height` rounded down to even
    pub out_width: u32,
    pub out_height: u32,
    /// colour tags written to the output (ffprobe names; range is always tv)
    pub color_space: String,
    pub color_transfer: String,
    pub color_primaries: String,
    /// HDR input was tone-mapped to SDR BT.709 by the decoder
    pub tonemapped: bool,
    /// interlaced input was deinterlaced by the decoder
    pub deinterlaced: bool,
    /// [r5d] scene cuts found (the blur does not cross them)
    pub scene_cuts: u64,
    /// [r6] source frames that repeat the frame before them (skipped by the exposure)
    pub repeated_frames: u64,
    /// [r9] source frames that differ from the one before by a fade (motion search not refined)
    pub fade_frames: u64,
}

/// The output frame rate for a source rate `src_num/src_den` and a requested `output_fps`
/// (0 = source rate): (num, den, n) with n source frames per output frame. The rule matches
/// the Classic engine's `fmb_core::command::output_rate`: only ever reduce, only when the
/// source is faster than `output_fps` by more than 0.5 fps; NTSC-family sources (den 1001)
/// that are a whole multiple of `output_fps*1000/1001` get that NTSC rate. Errors when the
/// ratio is not an integer (not supported yet).
pub fn output_rate(src_num: u32, src_den: u32, output_fps: u32) -> Result<(u32, u32, u32)> {
    let src_den = src_den.max(1);
    let src = src_num as f64 / src_den as f64;
    if output_fps == 0 || src <= output_fps as f64 + 0.5 {
        return Ok((src_num, src_den, 1));
    }
    let ntsc = output_fps as u64 * 1000;
    let (on, od) = if src_den == 1001 && (src_num as u64).is_multiple_of(ntsc) {
        (output_fps * 1000, 1001)
    } else {
        (output_fps, 1)
    };
    // n = (src_num / src_den) / (on / od)
    let a = src_num as u64 * od as u64;
    let b = src_den as u64 * on as u64;
    if b == 0 || !a.is_multiple_of(b) {
        return Err(Error(format!(
            "output frame rate {on}/{od} is not a whole fraction of the source rate {src_num}/{src_den} ({:.3} source frames per output frame); only integer ratios are supported",
            a as f64 / b.max(1) as f64
        )));
    }
    Ok((on, od, (a / b) as u32))
}

#[derive(Debug, Clone)]
pub struct Support {
    /// the selected device
    pub device_index: usize,
    pub device_name: String,
    /// every Vulkan device: "index: name (type) [selected]: usable | why rejected"
    pub devices: Vec<String>,
    pub optical_flow: bool,
    pub grids: Vec<u32>,
    pub cost: bool,
    pub bidirectional: bool,
    pub hint: bool,
    pub global_flow: bool,
    pub min_size: (u32, u32),
    pub max_size: (u32, u32),
    pub input_formats: Vec<String>,
    pub flow_formats: Vec<String>,
    pub cost_formats: Vec<String>,
    pub queue_families: Vec<String>,
}

/// Is VK_NV_optical_flow usable, and with which grids/formats. `device_index`: an explicit
/// Vulkan device, or None = the device `render` would pick. `devices` lists every device and
/// why it was rejected. Errors (never panics) when the explicit device is missing or no device
/// qualifies; the error lists every device the same way.
pub fn support(device_index: Option<usize>) -> Result<Support> {
    let i0 = gpu::create_instance()?;
    let r = support_on(&i0, device_index);
    unsafe { i0.instance.destroy_instance(None) };
    r
}

/// A graphics card (or what stands in for one) as Vulkan reports it.
#[derive(Debug, Clone)]
pub struct Card {
    pub index: usize,
    pub name: String,
    /// PCI ids of the maker (0x10de: NVIDIA) and the model
    pub vendor: u32,
    pub model: u32,
    /// drawn by the processor
    pub software: bool,
    /// why the engine cannot use it (None = usable)
    pub reject: Option<String>,
}

/// Every graphics card Vulkan reports, usable or not.
pub fn cards() -> Result<Vec<Card>> {
    let i0 = gpu::create_instance()?;
    let r = gpu::check_all(&i0);
    unsafe { i0.instance.destroy_instance(None) };
    Ok(r?
        .into_iter()
        .map(|d| Card {
            index: d.index,
            name: d.name,
            vendor: d.ids.0,
            model: d.ids.1,
            software: d.software,
            reject: d.reject,
        })
        .collect())
}

fn support_on(i0: &gpu::Instance0, device_index: Option<usize>) -> Result<Support> {
    let (checks, chosen) = gpu::select_device(i0, device_index)?;
    let devices = checks
        .iter()
        .map(|d| {
            format!(
                "{}: {} ({}){}: {}",
                d.index,
                d.name,
                if d.discrete {
                    "discrete"
                } else {
                    "not discrete"
                },
                if d.index == chosen { " [selected]" } else { "" },
                d.reject.as_deref().unwrap_or("usable")
            )
        })
        .collect();
    let d = &checks[chosen];
    let fams = unsafe {
        i0.instance
            .get_physical_device_queue_family_properties(d.pdev)
    };
    let queue_families = fams
        .iter()
        .enumerate()
        .map(|(i, f)| {
            format!(
                "{i}: {:?} x{} ts_bits={}",
                f.queue_flags, f.queue_count, f.timestamp_valid_bits
            )
        })
        .collect();
    let mut s = Support {
        device_index: d.index,
        device_name: d.name.clone(),
        devices,
        optical_flow: true,
        grids: vec![],
        cost: false,
        bidirectional: false,
        hint: false,
        global_flow: false,
        min_size: (0, 0),
        max_size: (0, 0),
        input_formats: vec![],
        flow_formats: vec![],
        cost_formats: vec![],
        queue_families,
    };
    if let Some(c) = &d.caps {
        s.grids = gpu::grids_list(c.grids);
        s.cost = c.cost_supported;
        s.bidirectional = c.bidirectional;
        s.hint = c.hint_supported;
        s.global_flow = c.global_flow;
        s.min_size = c.min_wh;
        s.max_size = c.max_wh;
        s.input_formats = c.input_formats.iter().map(|f| format!("{f:?}")).collect();
        s.flow_formats = c.flow_formats.iter().map(|f| format!("{f:?}")).collect();
        s.cost_formats = c.cost_formats.iter().map(|f| format!("{f:?}")).collect();
    }
    Ok(s)
}

/// Probe the input with ffprobe (next to `ffmpeg`).
pub fn probe(ffmpeg: &std::path::Path, input: &std::path::Path) -> Result<io::ProbeInfo> {
    io::probe(ffmpeg, input)
}

const ENCODER_DIED: &str = "encoder pipe failed";
const ENCODER_ENDED: &str = "encoder thread ended early";

fn kill_child(c: &mut std::process::Child) {
    // our own child, by handle
    let _ = c.kill();
    let _ = c.wait();
}

/// Render `params.input` (or a segment of it) to `params.output`. Warnings and the ffmpeg
/// children's stderr go to our stderr; see `render_with_log` to receive them instead.
///
/// Threads: reader (decoder stdout -> mapped staging buffers), the calling thread (GPU
/// submission), writer (mapped readback buffers -> encoder stdin). Buffers are handed over by
/// slot index through small bounded channels, so there are no per-frame allocations and no
/// host copies besides the pipe transfers themselves. On error or cancel both ffmpeg children
/// are killed by handle.
pub fn render(
    params: &NativeParams,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<Stats> {
    render_with_log(params, cancel, progress, &mut |m: &str| eprintln!("{m}"))
}

/// As `render`, but every warning/notice of the engine and every stderr line of the two
/// ffmpeg children (prefixed "decoder: " / "encoder: ") is passed to `log`, always on the
/// calling thread. `progress` fires at the first output frame, then at most every 100 ms
/// while frames are produced, and once more when the output is complete.
///
/// A lost GPU (driver reset: rare, also caused by other programs) is not the clip's fault:
/// the file is rendered once more from the start on a freshly opened GPU.
pub fn render_with_log(
    params: &NativeParams,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    log: &mut dyn FnMut(&str),
) -> Result<Stats> {
    let r = render_attempt(params, cancel, progress, log, true);
    match r {
        Err(e)
            if params.retry_device_lost
                && e.0.contains(DEVICE_LOST)
                && !cancel.load(Ordering::Relaxed) =>
        {
            log(&format!(
                "warning: the graphics driver reset during the render ({e}); starting this file again"
            ));
            // give the driver a moment to come back
            std::thread::sleep(std::time::Duration::from_secs(2));
            render_attempt(params, cancel, progress, log, false)
        }
        r => r,
    }
}

const DEVICE_LOST: &str = "ERROR_DEVICE_LOST";

fn render_attempt(
    params: &NativeParams,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    log: &mut dyn FnMut(&str),
    first: bool,
) -> Result<Stats> {
    let (log_tx, log_rx) = std::sync::mpsc::channel::<String>();
    let r = render_impl(params, cancel, progress, log, log_tx, &log_rx, first);
    // the children's last stderr lines (their forwarding threads end at the pipes' EOF)
    let t0 = Instant::now();
    loop {
        match log_rx.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(m) => log(&m),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) if t0.elapsed().as_secs_f64() > 2.0 => {
                break;
            }
            Err(_) => {}
        }
    }
    r
}

fn render_impl(
    params: &NativeParams,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    log: &mut dyn FnMut(&str),
    log_tx: io::LogTx,
    log_rx: &std::sync::mpsc::Receiver<String>,
    first: bool,
) -> Result<Stats> {
    let p = params;
    // Start-up overlaps (starting an ffmpeg/ffprobe process takes ~0.25-0.5 s, opening the GPU
    // ~0.25 s): the GPU is opened while the input is probed, and decoder, encoder and engine are
    // set up side by side below. Errors are still reported in the old order: probe, GPU, rest.
    let gpu_open = {
        let device = p.device_index;
        std::thread::spawn(move || gpu::Gpu::new(device))
    };
    let need_probe = p.width == 0 || p.height == 0 || p.fps_num == 0;
    let info = match &p.probe {
        Some(pi) => pi.clone(),
        None => io::probe(&p.ffmpeg, &p.input).or_else(|e| {
            if need_probe {
                Err(e)
            } else {
                Ok(io::ProbeInfo::default())
            }
        })?,
    };
    let (vw, vh) = if p.width == 0 || p.height == 0 {
        (info.width, info.height)
    } else {
        (p.width, p.height)
    };
    let (fps_num, fps_den) = if p.fps_num == 0 {
        (info.fps_num, info.fps_den.max(1))
    } else {
        (p.fps_num, p.fps_den.max(1))
    };
    if vw == 0 || vh == 0 || fps_num == 0 {
        return Err(Error(format!(
            "no picture size / frame rate (size {vw}x{vh}, rate {fps_num}/{fps_den}): set them or pass a complete probe"
        )));
    }
    // padded buffer size (engine: width % 4 == 0, even height); an odd source size is padded
    // here and the output is cropped to the even size at or below it (4:2:0 cannot be odd)
    let (pw, ph) = (vw.div_ceil(4) * 4, vh.div_ceil(2) * 2);
    if vw % 2 != 0 || vh % 2 != 0 {
        log(&format!(
            "notice: odd picture size {vw}x{vh}: the output is {}x{} (4:2:0 needs even sizes)",
            vw & !1,
            vh & !1
        ));
    }
    if vw < 32 || vh < 32 {
        return Err(Error(format!(
            "picture {vw}x{vh} is too small for the optical flow (at least 32x32)"
        )));
    }
    // output rate: one output frame per `step` source frames (frames 0, step, 2 step, ...)
    let (out_num, out_den, step) = output_rate(fps_num, fps_den, p.output_fps)?;
    let double = p.double_rate && step == 1;
    let out_num = if double { out_num * 2 } else { out_num };
    // --- validate before spawning anything ---
    let null_out = p.output.as_os_str() == "null";
    if !null_out {
        let dir = match p.output.parent() {
            Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
            _ => PathBuf::from("."),
        };
        if !dir.is_dir() {
            return Err(Error(format!(
                "output folder {} does not exist",
                dir.display()
            )));
        }
        if p.output.is_dir() {
            return Err(Error(format!("output {} is a folder", p.output.display())));
        }
    }
    let start = p.start.unwrap_or(0.0);
    if !start.is_finite() || start < 0.0 {
        return Err(Error(format!("invalid start time {start}")));
    }
    if let Some(d) = p.duration.filter(|d| !(d.is_finite() && *d > 0.0)) {
        return Err(Error(format!("invalid duration {d}")));
    }
    if info.duration > 0.0 && start >= info.duration {
        return Err(Error(format!(
            "start {start:.3} s is not before the end of the input ({:.3} s)",
            info.duration
        )));
    }
    let tonemap = info.hdr();
    if tonemap {
        log(&format!(
            "notice: HDR input ({} / {} / {}): tone-mapped to SDR BT.709 by the decoder (libplacebo on Vulkan); the output is 8-bit SDR. Use the Classic engine to keep HDR.",
            info.color_transfer, info.color_primaries, info.color_space
        ));
    } else if info.high_bit_depth() {
        log(&format!(
            "notice: {} input is converted to 8-bit NV12 by the decoder (the engine is 8-bit)",
            info.pix_fmt
        ));
    }
    let deinterlace = info.interlaced();
    if deinterlace {
        log(&format!(
            "notice: interlaced input (field order {}): deinterlaced by the decoder (bwdif, same frame rate)",
            info.field_order
        ));
    }
    if info.rotation.abs() > 0.01 {
        log(&format!(
            "notice: display rotation {} degrees: rendered in the stored orientation ({vw}x{vh}); the rotation is written to the output as metadata (Stats::rotation)",
            info.rotation
        ));
    }
    // Output colour tags = the colour of the frames the engine receives: BT.709 after the
    // tone-mapping; otherwise the source's, with unspecified values resolved the way players
    // guess them (HD -> BT.709, SD -> BT.601), so the tags agree with the pixel values.
    let hd = vw.max(vh) >= 1280 || vw.min(vh) > 576;
    let guess = |v: &str, sd: &'static str| -> String {
        match v {
            "" | "unknown" | "reserved" | "unspecified" => {
                (if hd { "bt709" } else { sd }).to_string()
            }
            v => v.to_string(),
        }
    };
    let (out_space, out_trc, out_prim) = if tonemap {
        (
            "bt709".to_string(),
            "bt709".to_string(),
            "bt709".to_string(),
        )
    } else {
        (
            guess(&info.color_space, "smpte170m"),
            guess(&info.color_transfer, "bt709"),
            guess(&info.color_primaries, "smpte170m"),
        )
    };
    if info.maybe_vfr {
        log(&format!(
            "warning: input may be variable frame rate; the decoder forces a constant {fps_num}/{fps_den} fps (frames duplicated/dropped by timestamp, audio stays in sync)"
        ));
    }
    // exposure in source frame intervals: `shutter` counts output intervals = step source
    // intervals. One blur pass covers at most [i-1, i+1] (2.0); [round 5b long] at a reduced
    // output rate a longer exposure (up to 2 output intervals) is built from several per-frame
    // blurs (`TilePlan`), so only the 2-output-interval limit remains.
    let shutter_req = if p.shutter.is_finite() {
        p.shutter.max(0.0)
    } else {
        0.0
    };
    let shutter_max = 2.0 * step as f32;
    let shutter_src = (shutter_req * step as f32).min(shutter_max);
    let shutter_eff = shutter_src.min(2.0);
    let tile_mode = step > 1 && shutter_src > 2.0 + 1e-4;
    if step > 1 {
        log(&format!(
            "output {out_num}/{out_den} fps from {fps_num}/{fps_den} fps: one frame per {step} source frames; shutter {:.2} output intervals = {shutter_src:.2} source intervals{}",
            shutter_src / step as f32,
            if tile_mode {
                format!(
                    " (built from {} per-frame blurs per output frame)",
                    TilePlan::tiles_per_output(shutter_src as f64)
                )
            } else {
                String::new()
            }
        ));
    }
    if shutter_req * step as f32 > shutter_max + 1e-4 {
        log(&format!(
            "warning: shutter clamped: {shutter_req:.2}{} is longer than the 2.0 output intervals the engine supports; using 2.0",
            if step > 1 { " output intervals" } else { "" },
        ));
    }
    if p.linear_light {
        let non709 = |t: &str| !matches!(t, "" | "unknown" | "unspecified" | "reserved" | "bt709");
        if non709(&info.color_space) || non709(&info.color_transfer) {
            log(&format!(
                "warning: linear light assumes the BT.709 matrix and a 2.4 gamma, the source is tagged {}/{}",
                info.color_space, info.color_transfer
            ));
        }
    }
    // Source video start relative to the audio (container start). The decoder re-bases the
    // first decoded frame to t=0, the encoder puts it back at this offset. With -ss the
    // decoder keeps the first frame at or after the seek point. Output frame k is source
    // frame k*step, so a reduced rate starts at the same time.
    let video_offset = {
        let rel = info.video_start - info.format_start;
        let fps = fps_num as f64 / fps_den as f64;
        if rel.is_finite() && fps > 0.0 {
            let k = ((start - rel) * fps - 1e-6).ceil().max(0.0);
            (rel + k / fps - start).max(0.0)
        } else {
            0.0
        }
    };
    let total_est = {
        // [round 4 fix] an explicit duration is clamped to what remains of the input
        let rest = (info.duration - p.start.unwrap_or(0.0)).max(0.0);
        let dur = match p.duration {
            Some(d) if info.duration > 0.0 => d.min(rest),
            Some(d) => d,
            None => rest,
        };
        let src = (dur * fps_num as f64 / fps_den as f64).round() as u64;
        if double {
            src * 2
        } else {
            src.div_ceil(step as u64)
        }
    };

    // nothing is spawned (and no output file touched) before the GPU is known to work
    let gpu = Arc::new(
        gpu_open
            .join()
            .map_err(|_| Error("GPU start-up thread panicked".into()))??,
    );
    let debug_mode = match p.debug_view {
        DebugView::None => 0,
        DebugView::Flow => 1,
        DebugView::Confidence | DebugView::Cost => 2,
        DebugView::Mask => 3,
        DebugView::Samples => 4,
    };
    let blur = engine::BlurCfg {
        max_samples: p.max_samples,
        shutter: shutter_eff,
        spacing: p.sample_spacing,
        weighting: match p.weighting {
            Weighting::Box => 0,
            Weighting::Tent => 1,
            Weighting::Gaussian => 2,
        },
        jitter: p.jitter,
        hud: p.hud_protect,
        hud_sensitivity: p.hud_sensitivity,
        ai: None,
        ahead: 0,
        guard: if p.artifact_guard { 1.0 } else { 0.0 },
        debug_mode,
        linear_light: p.linear_light,
        mix: p.mode == Mode::Quality && debug_mode == 0 && !double,
    };
    let fc = engine::FlowCfg {
        grid: p.grid,
        quality: p.flow_quality,
        cost: false,
        temporal_hints: p.temporal_hints,
        rgrid: if p.mode == Mode::Speed { 4 } else { 2 },
    };
    let dopts = io::DecodeOpts {
        cfr: Some((fps_num, fps_den)),
        full_to_limited: info.full_range(),
        tonemap,
        deinterlace,
        map: info.video_index.map(|_| info.video_map()),
        low_priority: p.low_priority,
        log: Some(log_tx.clone()),
    };
    let espec = io::EncodeSpec {
        ffmpeg: &p.ffmpeg,
        output: &p.output,
        audio_from: Some(&p.input),
        audio_codec: info.audio_codec.as_deref(),
        audio_codecs: &info.audio_codecs,
        merge_audio: p.merge_audio,
        rotation: info.rotation,
        sar_num: info.sar_num,
        sar_den: info.sar_den,
        width: vw,
        height: vh,
        pad_w: pw,
        pad_h: ph,
        fps_num: out_num,
        fps_den: out_den,
        start: p.start,
        duration: p.duration,
        codec: p.codec,
        qp: p.qp,
        preset: &p.preset,
        color_space: &out_space,
        color_transfer: &out_trc,
        color_primaries: &out_prim,
        video_offset,
        low_priority: p.low_priority,
        log: Some(log_tx.clone()),
    };
    let log_mem = log_tx.clone();
    let gone = || Error("start-up thread panicked".into());
    let (dec, enc, eng) = std::thread::scope(|sc| {
        let d = sc.spawn(|| {
            io::Decoder::spawn_ex(
                &p.ffmpeg, &p.input, vw, vh, pw, ph, p.start, p.duration, p.hwdec, &dopts,
            )
        });
        let e = sc.spawn(|| io::Encoder::spawn(&espec));
        let one = |fc: engine::FlowCfg, b: engine::BlurCfg, tiles: bool| {
            engine::Engine::new_vis(gpu.clone(), pw, ph, vw, vh, fc, b).and_then(|mut g| {
                if tiles {
                    g.enable_accumulation()?;
                }
                Ok(g)
            })
        };
        // AI Masking first: the engines need the size of its masks
        let mut blur = blur;
        let mut ahead = None;
        if p.ai_masking && p.hud_protect {
            let per_60th = (fps_num as f64 / fps_den as f64 / 60.0).round().max(1.0) as u32;
            match mask_net::Ahead::new(gpu.clone(), (vw, vh), (pw, ph), per_60th) {
                Ok(a) => {
                    blur.ai = Some([a.net.width, a.net.height, a.net.used]);
                    blur.ahead = mask_net::Ahead::frames(per_60th);
                    ahead = Some(a);
                }
                Err(x) if x.0.contains("OUT_OF_DEVICE_MEMORY") => {
                    let _ = log_mem.send(
                        "warning: not enough free video memory for AI Masking at this size; this clip uses the normal UI protection"
                            .into(),
                    );
                }
                Err(x) => {
                    return (
                        d.join().unwrap_or_else(|_| Err(gone())),
                        e.join().unwrap_or_else(|_| Err(gone())),
                        Err(x),
                    );
                }
            }
        }
        let eng = one(fc, blur, tile_mode).and_then(|e| {
            if !blur.mix && !double {
                return Ok((e, None));
            }
            // the same exposure, counted in frames of the doubled clip
            // (a window of nothing would never finish an output)
            let w = if double { shutter_eff.max(0.02) } else { shutter_src * 2.0 };
            let tiles = double || w > 2.0 + 1e-4;
            // (half the motion per frame: the coarser field and half the samples measured the same)
            let fc = engine::FlowCfg { rgrid: 4, ..fc };
            let b = engine::BlurCfg {
                max_samples: blur.max_samples.div_ceil(2).max(8),
                shutter: w.min(2.0),
                mix: false,
                ahead: 0,
                ..blur
            };
            let parts = net::Net::new(gpu.clone(), pw, ph, double)
                .and_then(|n| Ok((n, one(fc, b, tiles)?)));
            let (network, again) = match parts {
                Ok(p) => p,
                Err(x) if double && x.0.contains("OUT_OF_DEVICE_MEMORY") => {
                    return Err(Error(
                        "not enough free video memory to double the frame rate at this size (close other programs, or turn off \"Double the frame rate\")"
                            .into(),
                    ));
                }
                Err(x) if x.0.contains("OUT_OF_DEVICE_MEMORY") => {
                    let _ = log_mem.send(
                        "warning: not enough free video memory for Quality at this size; this clip is rendered as Balanced"
                            .into(),
                    );
                    return Ok((e, None));
                }
                Err(x) => return Err(x),
            };
            let again_step = if double { 1 } else { 2 * step };
            let second = quality::Second::new(
                network,
                again,
                tiles.then(|| TilePlan::new(again_step, w as f64, blur.weighting)),
                again_step,
                p.hud_protect && blur.ai.is_none(),
            );
            Ok((e, Some(second)))
        });
        let eng = eng.map(|(e, s)| (e, s, ahead));
        (
            d.join().unwrap_or_else(|_| Err(gone())),
            e.join().unwrap_or_else(|_| Err(gone())),
            eng,
        )
    });
    drop(espec);
    drop(dopts);
    drop(log_tx);
    drop(log_mem);
    let (mut dec, mut enc, (mut eng, mut second, mut ahead)) = match (dec, enc, eng) {
        (Ok(d), Ok(e), Ok(g)) => (d, e, g),
        (d, e, g) => {
            let first = [d.as_ref().err(), g.as_ref().err(), e.as_ref().err()]
                .into_iter()
                .flatten()
                .next()
                .map(|x| x.0.clone());
            if let Ok(mut d) = d {
                kill_child(&mut d.child);
            }
            if let Ok(mut e) = e {
                kill_child(&mut e.child);
            }
            return Err(Error(first.unwrap_or_default()));
        }
    };
    // [round 5b long] exposure longer than one blur pass: tiles of per-frame blurs
    let mut plan = if tile_mode {
        Some(TilePlan::new(step, shutter_src as f64, blur.weighting))
    } else {
        None
    };
    let frame_bytes = eng.frame_bytes();

    // --- reader: free staging slot -> fill from the pipe -> filled ---
    let nst = engine::NST + ahead.as_ref().map_or(0, |a| a.waiting());
    let (free_tx, free_rx) = sync_channel::<usize>(nst);
    let (filled_tx, filled_rx) = sync_channel::<(usize, Step)>(nst);
    for s in 0..nst {
        free_tx.send(s).ok();
    }
    let st_bufs: Vec<engine::HostBuf> = (0..nst).map(|s| eng.staging_buf(s)).collect();
    let mut dec_out = dec
        .stdout
        .take()
        .ok_or_else(|| Error("decoder stdout".into()))?;
    let reader = std::thread::spawn(move || -> Result<(f64, u64)> {
        let mut t_read = 0.0;
        let mut bytes = 0u64;
        // [r5d] cut test: a frame is handed on once its successor is known (see CutTest)
        let mut cut = CutTest::default();
        let mut held: Option<usize> = None;
        for slot in free_rx {
            let buf = unsafe { st_bufs[slot].as_mut() };
            let t0 = Instant::now();
            let got = io::read_frame(&mut dec_out, &mut buf[..frame_bytes])?;
            t_read += t0.elapsed().as_secs_f64();
            if !got {
                break;
            }
            bytes += frame_bytes as u64;
            let step = cut.next(Some(&cut_grid(buf, pw as usize, ph as usize)));
            if let Some(h) = held.replace(slot)
                && filled_tx.send((h, step)).is_err()
            {
                return Ok((t_read, bytes));
            }
        }
        if let Some(h) = held {
            let _ = filled_tx.send((h, cut.next(None)));
        }
        Ok((t_read, bytes))
    });

    // --- writer: (slot, frame) -> pipe -> slot returned ---
    let (out_tx, out_rx) = sync_channel::<usize>(engine::RING);
    let (done_tx, done_rx) = sync_channel::<usize>(engine::RING);
    let out_bufs: Vec<engine::HostBuf> = (0..engine::RING)
        .map(|s| match &second {
            Some(q) if double => q.out_buf(s),
            _ => eng.out_buf(s),
        })
        .collect();
    let mut enc_in = enc
        .stdin
        .take()
        .ok_or_else(|| Error("encoder stdin".into()))?;
    // set by the writer on its first pipe error (the encoder died): the GPU loop stops at once
    let enc_dead = Arc::new(AtomicBool::new(false));
    let enc_dead_w = enc_dead.clone();
    let writer = std::thread::spawn(move || -> Result<(f64, u64)> {
        let mut t_write = 0.0;
        let mut bytes = 0u64;
        let mut err = None;
        for slot in out_rx {
            if err.is_none() {
                let data = unsafe { out_bufs[slot].as_ref() };
                let t0 = Instant::now();
                match io::write_all(&mut enc_in, data) {
                    Ok(()) => bytes += data.len() as u64,
                    Err(e) => {
                        enc_dead_w.store(true, Ordering::Relaxed);
                        err = Some(e)
                    }
                }
                t_write += t0.elapsed().as_secs_f64();
            }
            let _ = done_tx.send(slot);
        }
        drop(enc_in);
        match err {
            Some(e) => Err(e),
            None => Ok((t_write, bytes)),
        }
    });

    let mut st = Stats {
        width: vw,
        height: vh,
        out_fps_num: out_num,
        out_fps_den: out_den,
        frame_step: step,
        shutter_effective: shutter_src,
        rotation: info.rotation,
        out_width: vw & !1,
        out_height: vh & !1,
        color_space: out_space.clone(),
        color_transfer: out_trc.clone(),
        color_primaries: out_prim.clone(),
        tonemapped: tonemap,
        deinterlaced: deinterlace,
        ..Default::default()
    };
    let t_start = Instant::now();
    let emitted = |i: u64| !double && i.is_multiple_of(step as u64);
    let mut pending_up: std::collections::VecDeque<(usize, u64)> = Default::default();
    let mut inflight: std::collections::VecDeque<engine::Ticket> = Default::default();
    let mut out_busy = [false; engine::RING];
    let mut done = 0u64;
    let mut eof = false;
    let mut free_tx = Some(free_tx);
    // AI Masking: frames that were read but wait for their mask, and whether there are more
    let mut waiting: std::collections::VecDeque<(usize, Step)> = Default::default();
    let mut more = true;
    // progress: first output frame, then at most every PROGRESS_EVERY, then at the end
    let mut last_report: Option<(Instant, u64)> = None;
    let mut report = |done: u64, force: bool, progress: &mut dyn FnMut(Progress)| {
        let due = match last_report {
            None => done > 0,
            Some((t, d)) => done != d && (force || t.elapsed().as_secs_f64() >= PROGRESS_EVERY),
        };
        if due {
            progress(Progress {
                frames_done: done,
                frames_total: total_est.max(done),
                fps: done as f64 / t_start.elapsed().as_secs_f64().max(1e-9),
            });
            last_report = Some((Instant::now(), done));
        }
    };

    // test hook: FMB_TEST_DEVICE_LOST=<n> fails the first attempt at source frame n
    let fault_at: Option<u64> = std::env::var("FMB_TEST_DEVICE_LOST")
        .ok()
        .filter(|_| first)
        .and_then(|v| v.trim().parse().ok());
    let mut run = || -> Result<()> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error("cancelled".into()));
            }
            if enc_dead.load(Ordering::Relaxed) {
                return Err(Error(ENCODER_DIED.into()));
            }
            while let Ok(m) = log_rx.try_recv() {
                log(&m);
            }
            // return staging slots whose uploads finished
            let upv = eng.up_done()?;
            while let Some(&(s, v)) = pending_up.front() {
                if v <= upv || pending_up.len() >= engine::NST - 2 {
                    if v > upv {
                        eng.wait_up(v)?;
                    }
                    pending_up.pop_front();
                    if let Some(tx) = &free_tx {
                        let _ = tx.send(s);
                    }
                } else {
                    break;
                }
            }
            // next decoded frame
            let mut src_step = Step::Normal;
            let slot = if eof {
                None
            } else {
                let t0 = Instant::now();
                let r = match ahead.as_mut() {
                    None => filled_rx.recv().ok(),
                    Some(a) => {
                        let j = eng.frames_in();
                        while a.behind(j) {
                            let f = if more { filled_rx.recv().ok() } else { None };
                            more = f.is_some();
                            waiting.extend(f);
                            let buf = f.map(|(s, step)| (eng.staging_vk(s), step == Step::Cut));
                            a.step(buf, |i| {
                                let mut to = vec![eng.ai_vk(i)?];
                                if let Some(q) = &second {
                                    to.extend(q.ai_vk(i)?);
                                }
                                Ok(to)
                            })?;
                        }
                        waiting.pop_front()
                    }
                };
                st.decode_wait += t0.elapsed().as_secs_f64();
                if r.is_none() {
                    eof = true;
                    free_tx = None; // lets the reader finish
                }
                r.map(|(s, step)| {
                    src_step = step;
                    match step {
                        Step::Cut => {
                            eng.mark_cut();
                            st.scene_cuts += 1;
                        }
                        Step::Repeat => {
                            eng.mark_repeat();
                            st.repeated_frames += 1;
                        }
                        Step::Fade => {
                            eng.mark_fade();
                            st.fade_frames += 1;
                        }
                        Step::Normal => {}
                    }
                    s
                })
            };
            // the output frame this push produces (blurred and read back only if emitted)
            let next = eng.next_output_index();
            // [round 5b long] tile mode: the blur jobs of frame `next`; it has an output when
            // one of them finalizes an output frame
            let jobs = match (plan.as_mut(), next) {
                (Some(pl), Some(c)) => Some(pl.jobs(c, eng.sides(c, slot.is_none()))?),
                _ => None,
            };
            let emit_next = match &jobs {
                Some(j) => j.iter().any(|b| b.has_final()),
                None => next.is_some_and(emitted),
            };
            let blur_next = jobs.as_ref().map_or(emit_next, |j| !j.is_empty());
            if slot.is_none() && !blur_next {
                // end of input, and the last frame (if any) is not emitted: no flush needed
                while let Some(t) = inflight.pop_front() {
                    emit(p, pw, ph, &eng, &mut second, t, &mut st, &out_tx, &mut done)?;
                }
                if let Some(q) = second.as_mut().filter(|_| double) {
                    free_slots(q, &mut out_busy, &out_tx, &done_rx, &mut done)?;
                    q.feed(None, src_step)?;
                    let mut last = None;
                    while let Some(s) = q.take()? {
                        send(&out_tx, s, &mut done)?;
                        last = Some(s);
                    }
                    // nothing lies behind the last frame: it stays for two, as long as in the source
                    if let Some(s) = last {
                        send(&out_tx, s, &mut done)?;
                    }
                }
                break;
            }
            // the readback slot of an emitted output must be free
            if let (Some(i), true) = (next, emit_next) {
                let s = (i as usize) % engine::RING;
                let t0 = Instant::now();
                while out_busy[s] {
                    // emit finished work first so the writer can make progress
                    if let Some(t) = inflight.pop_front() {
                        emit(p, pw, ph, &eng, &mut second, t, &mut st, &out_tx, &mut done)?;
                        continue;
                    }
                    let r = done_rx.recv().map_err(|_| Error(ENCODER_ENDED.into()))?;
                    out_busy[r] = false;
                }
                st.encode_wait += t0.elapsed().as_secs_f64();
            }
            while let Ok(r) = done_rx.try_recv() {
                out_busy[r] = false;
            }
            let opts = engine::SubmitOpts {
                blur: blur_next,
                export_flow: false,
                hud_update: !blur_next && p.hud_protect && ahead.is_none() && !double,
            };
            if let Some(j) = jobs {
                eng.set_jobs(j)?;
            }
            if fault_at.is_some_and(|n| eng.frames_in() == n) {
                return Err(Error(format!("simulated {DEVICE_LOST}")));
            }
            let t1 = Instant::now();
            let pushed = eng.push(slot, opts)?;
            st.upload_submit += t1.elapsed().as_secs_f64();
            if let Some(s) = slot {
                pending_up.push_back((s, pushed.up_value));
            }
            if let Some(t) = pushed.ticket {
                if t.has_output {
                    out_busy[t.out_slot] = true;
                }
                inflight.push_back(t);
            }
            if let Some(q) = second.as_mut() {
                if double {
                    free_slots(q, &mut out_busy, &out_tx, &done_rx, &mut done)?;
                }
                q.feed(slot.map(|s| eng.staging_vk(s)), src_step)?;
                while double && q.running() > 2 {
                    if let Some(s) = q.take()? {
                        out_busy[s] = true;
                        send(&out_tx, s, &mut done)?;
                    }
                }
            }
            // keep up to 2 pushes in flight on the GPU (the second pass fills it by itself)
            let ahead = if second.is_some() { 1 } else { 2 };
            while inflight.len() > ahead || (eof && !inflight.is_empty()) {
                let t = inflight.pop_front().unwrap();
                emit(p, pw, ph, &eng, &mut second, t, &mut st, &out_tx, &mut done)?;
            }
            if slot.is_none() && eng.next_output_index().is_none() && inflight.is_empty() {
                break;
            }
            report(done, false, progress);
        }
        report(done, true, progress);
        Ok(())
    };

    let result = run();
    drop(run);
    drop(free_tx);
    st.source_frames = eng.frames_in();

    if let Some(a) = ahead.as_mut() {
        let _ = a.net.wait();
    }
    let _ = eng.idle();
    if let Some(q) = &second {
        q.idle();
    }
    if result.is_err() {
        // kill both children by handle; their pipes break and the threads end
        kill_child(&mut dec.child);
        kill_child(&mut enc.child);
    }
    drop(filled_rx);
    drop(out_tx);
    let rr = reader
        .join()
        .map_err(|_| Error("reader thread panicked".into()))?;
    let wr = writer
        .join()
        .map_err(|_| Error("writer thread panicked".into()))?;
    let encoder_failed = enc_dead.load(Ordering::Relaxed) || wr.is_err();
    if let Err(e) = result {
        // (a driver reset takes the encoder down too: keep its name, the caller restarts on it)
        if (encoder_failed && !e.0.contains(DEVICE_LOST))
            || e.0 == ENCODER_DIED
            || e.0 == ENCODER_ENDED
        {
            // the encoder had already exited by itself: report its status and stderr, not the
            // pipe error (kill_child above waited, so this is its real exit status)
            let es = enc.child.wait()?;
            return Err(Error(format!(
                "encoder exited with {es}: {}",
                enc.stderr_summary()
            )));
        }
        return Err(e);
    }
    // normal end: the decoder has hit EOF; the encoder finishes once stdin is closed
    let ds = dec.child.wait()?;
    let es = enc.child.wait()?;
    if !es.success() || wr.is_err() {
        return Err(Error(format!(
            "encoder exited with {es}: {}",
            enc.stderr_summary()
        )));
    }
    let (tr, br) = rr?;
    let (tw, bw) = wr?;
    if !ds.success() {
        return Err(Error(format!("decoder exited with {ds}")));
    }
    if done == 0 {
        return Err(Error(format!(
            "the input segment has no video frames (start {start:.3} s, duration {}, input {:.3} s)",
            p.duration
                .map(|d| format!("{d:.3} s"))
                .unwrap_or_else(|| "to the end".into()),
            info.duration
        )));
    }
    st.frames = done;
    st.seconds = t_start.elapsed().as_secs_f64();
    st.fps = done as f64 / st.seconds.max(1e-9);
    st.pipe_read_s = tr;
    st.pipe_read_mbps = br as f64 / 1e6 / tr.max(1e-9);
    st.pipe_write_s = tw;
    st.pipe_write_mbps = bw as f64 / 1e6 / tw.max(1e-9);
    // final report (the encoder has finished): frames_total = frames_done
    progress(Progress {
        frames_done: done,
        frames_total: done,
        fps: st.fps,
    });
    Ok(st)
}

/// Seconds between progress reports while frames are produced.
const PROGRESS_EVERY: f64 = 0.1;

/// [round 5b long] Exposure longer than one blur pass at a reduced output rate.
///
/// Output frame k is centred on source frame i = k*step; its exposure is the window
/// [i - W/2, i + W/2] (W = shutter in SOURCE intervals, 2 < W <= 2*step), clipped to the
/// clip ([0, last]). It is tiled by m = ceil(W/2) per-frame blurs centred on the source
/// frames c_q = i - (m-1) + 2q (q = 0..m-1); tile q covers [c_q - 1, c_q + 1] intersected with
/// the window, i.e. a blur of frame c_q over [a, b] (a <= 0 <= b, |a|,|b| <= 1) with the two
/// pairs around it (the engine's ordinary blur, HUD-protected). Neighbouring tiles touch, the
/// outer ones are cut at the window edge, so the union is exactly the window and nothing is
/// sampled outside it. Output = sum(weight_q x blur_q) / sum(weight_q), weight_q = the
/// integral of the weighting curve over the tile (its length for box). Tiles with the same
/// frame and window (box weighting) are shared by neighbouring outputs, so for W = 2*step
/// (e.g. 120 -> 60 at shutter 2.0) every output costs one blur. Two f32 accumulators on the GPU
/// hold the open outputs (at most two are open at a time because W <= 2*step).
struct TilePlan {
    step: u64,
    w: f64,
    m: u64,
    weighting: u32,
    /// open outputs: k -> weight accumulated so far
    open: std::collections::BTreeMap<u64, f64>,
    /// [r11] first frames of the latest scenes
    cuts: Vec<u64>,
}

impl TilePlan {
    fn tiles_per_output(w: f64) -> u64 {
        ((w / 2.0) - 1e-9).ceil().max(1.0) as u64
    }

    fn new(step: u32, w: f64, weighting: u32) -> TilePlan {
        TilePlan {
            step: step as u64,
            w,
            m: Self::tiles_per_output(w),
            weighting,
            open: Default::default(),
            cuts: vec![],
        }
    }

    /// the weighting curve (shaders::BLUR `curve`) at x in [-1, 1] across the output window
    fn curve(&self, x: f64) -> f64 {
        match self.weighting {
            1 => (1.0 - x.abs()).max(0.0) + 1e-3,
            2 => (-2.0 * x * x).exp(),
            _ => 1.0,
        }
    }

    /// integral of the curve over output-relative times [u0, u1] (source intervals)
    fn weight(&self, u0: f64, u1: f64) -> f64 {
        if self.weighting == 0 {
            return u1 - u0;
        }
        let n = 64;
        let h = (u1 - u0) / n as f64;
        let s = 2.0 / self.w;
        let mut acc = self.curve(u0 * s) + self.curve(u1 * s);
        for q in 1..n {
            acc += self.curve((u0 + q as f64 * h) * s) * if q % 2 == 1 { 4.0 } else { 2.0 };
        }
        acc * h / 3.0
    }

    /// The blur jobs of source frame c. `side.last`: c is the last source frame (the flush):
    /// the window is cut at c and every open output is finalized.
    ///
    /// [r11] The exposure also leaves out what the engine does not blur: pairs of repeated frames
    /// (nothing moves, a sharp copy would lie in the streak) and everything beyond a scene cut.
    /// The weights count only what is exposed.
    fn jobs(&mut self, c: u64, side: engine::Sides) -> Result<Vec<engine::BlurJob>> {
        let is_last = side.last;
        if side.next_cut {
            self.cuts.retain(|&x| x + 2 * self.m > c);
            self.cuts.push(c + 1);
        }
        let (r, m, hw) = (self.step, self.m, self.w / 2.0);
        // (output k, a, b, weight, first, last, accumulate_only)
        let mut parts: Vec<(u64, f64, f64, f64, bool, bool, bool)> = vec![];
        let k0 = c.saturating_sub(m - 1).div_ceil(r);
        let k1 = (c + m - 1) / r;
        let cf = c as f64;
        for k in k0..=k1 {
            let i = k * r;
            if (is_last && i > c) || !(c + m - 1 - i).is_multiple_of(2) {
                continue;
            }
            let fi = i as f64;
            let lo = (fi - hw).max(0.0);
            let hi = if is_last { (fi + hw).min(cf) } else { fi + hw };
            let a = ((cf - 1.0).max(lo) - cf).min(0.0);
            let b = ((cf + 1.0).min(hi) - cf).max(0.0);
            let last = is_last || c == i + m - 1;
            if b - a < 1e-6 {
                continue;
            }
            // a scene that starts at the output's frame or between it and the tile before this
            // one: what was collected so far belongs to another scene
            if self.cuts.iter().any(|&x| x <= i && x <= c && x + 1 >= c) {
                self.open.remove(&k);
            }
            let first = !self.open.contains_key(&k);
            let a = if side.prev_ok { a } else { 0.0 };
            let b = if side.next_ok { b } else { 0.0 };
            // (never 0: the last tile must be able to finish the output)
            let other_scene = self.cuts.iter().any(|&x| x > i && x <= c);
            let wgt = if other_scene {
                1e-6
            } else if b - a < 1e-6 {
                1e-3 // the frame as it is, when it has nothing else
            } else {
                self.weight(cf - fi + a, cf - fi + b)
            };
            parts.push((k, a, b, wgt, first, last, false));
        }
        if is_last {
            // open outputs whose remaining tiles lie past the end: finalize from the accumulator
            for &k in self.open.keys() {
                if k * r <= c && !parts.iter().any(|p| p.0 == k) {
                    parts.push((k, 0.0, 0.0, 0.0, false, true, true));
                }
            }
            // an output that never got a tile (a one-frame clip): its exposure is empty, the
            // output is the frame itself (window [0, 0] at its own centre)
            if c.is_multiple_of(r)
                && !parts.iter().any(|p| p.0 == c / r)
                && !self.open.contains_key(&(c / r))
            {
                parts.push((c / r, 0.0, 0.0, 1.0, true, true, false));
            }
        }
        // build the jobs (one per distinct window; with a curve also per output position)
        let mut jobs: Vec<engine::BlurJob> = vec![];
        for &(k, a, b, wgt, first, last, only) in &parts {
            let acc_w = self.open.get(&k).copied().unwrap_or(0.0);
            let total = acc_w + wgt;
            let t = engine::AccTarget {
                acc: (k % 2) as u32,
                weight: wgt as f32,
                first,
                last,
                inv_total: if last {
                    (1.0 / total.max(1e-12)) as f32
                } else {
                    0.0
                },
                // [round 5b fix] HUD pixels from the output's centre frame k*r
                centre: ((k * r) as i64 - c as i64) as i32,
            };
            let xoff = if self.weighting == 0 {
                0.0
            } else {
                (c as f64 - (k * r) as f64) as f32
            };
            let job = engine::BlurJob {
                t0: a as f32,
                t1: b as f32,
                xoff,
                xscale: (2.0 / self.w) as f32,
                accumulate_only: only,
                targets: [Some(t), None],
            };
            match jobs.iter_mut().find(|j| {
                !only
                    && !j.accumulate_only
                    && j.t0 == job.t0
                    && j.t1 == job.t1
                    && j.xoff == job.xoff
                    && j.targets[1].is_none()
            }) {
                Some(j) => j.targets[1] = Some(t),
                None => jobs.push(job),
            }
            if last {
                self.open.remove(&k);
            } else {
                *self.open.entry(k).or_insert(0.0) += wgt;
            }
        }
        if is_last {
            self.open.clear();
        }
        let finals = parts.iter().filter(|p| p.5).count();
        if finals > 1 {
            return Err(Error(format!(
                "internal: {finals} output frames finish at source frame {c} (shutter {} source intervals, step {r})",
                self.w
            )));
        }
        Ok(jobs)
    }
}

/// [r5d] Mean luma of each cell of a 64x36 grid (4x4 point samples per cell).
fn cut_grid(nv12: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut g = Vec::with_capacity(64 * 36);
    for cy in 0..36 {
        for cx in 0..64 {
            let mut s = 0u32;
            for sy in 0..4 {
                let y = (cy * 4 + sy) * h / 144;
                for sx in 0..4 {
                    s += nv12[y * w + (cx * 4 + sx) * w / 256] as u32;
                }
            }
            g.push(s as f32 / 16.0);
        }
    }
    g
}

/// [r5d] Scene-cut test. A cut is one picture change much larger than the changes just before
/// and just after it; in a fast flick the neighbouring changes are large too (measured: cuts
/// of an edited trailer 2.5x and more, the worst flicks of three game clips below 2x). Feed
/// every frame's grid, then `None`; the answer is about the frame fed one call earlier.
///
/// [r6] The same look-ahead finds repeated frames (a game running at 97 fps recorded at 120):
/// practically no change anywhere in the picture while a neighbouring change is large. Measured
/// on three 120 fps game recordings: repeats below 0.05 of the neighbouring change (20-34 % of
/// the moving frames), real frames above 0.2.
#[derive(Default)]
struct CutTest {
    last: Vec<f32>,
    /// changes into the two latest frames: older, newer
    d: [f32; 2],
    /// largest single-cell change into the newer of the two
    peak: f32,
    /// repeats in a row so far
    run: u32,
    /// the change into the newer of the two is a fade
    fade: bool,
}

/// What a source frame is, compared with the one before it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Step {
    Normal,
    Cut,
    Repeat,
    /// [r9] the whole picture got brighter or darker (fade in / out)
    Fade,
}

/// [r9] Is the change from grid `a` to grid `b` (mean difference `diff`) one of brightness for the
/// whole picture? Then `b = gain a + offset` explains nearly all of it; motion does not fit. A
/// picture without any contrast (black, white) next to a normal one counts as well.
fn is_fade(a: &[f32], b: &[f32], diff: f32) -> bool {
    let n = a.len() as f32;
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut va, mut vb, mut ab) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        va += (x - ma) * (x - ma);
        vb += (y - mb) * (y - mb);
        ab += (x - ma) * (y - mb);
    }
    if va.min(vb) / n < 0.5 {
        return true;
    }
    let gain = ab / va;
    let rest = a
        .iter()
        .zip(b)
        .map(|(x, y)| (y - mb - gain * (x - ma)).abs())
        .sum::<f32>()
        / n;
    rest < 0.4 * diff
}

impl CutTest {
    const MIN: f32 = 20.0;
    const RATIO: f32 = 2.2;
    const FADE_MIN: f32 = 0.8;

    fn next(&mut self, grid: Option<&[f32]>) -> Step {
        let (mut now, mut peak) = (0.0f32, 0.0f32);
        let mut fade = false;
        if let Some(g) = grid {
            if self.last.len() == g.len() {
                for (a, b) in g.iter().zip(&self.last) {
                    let d = (a - b).abs();
                    now += d;
                    peak = peak.max(d);
                }
                now /= g.len() as f32;
                fade = now >= Self::FADE_MIN && is_fade(&self.last, g, now);
            }
            self.last = g.to_vec();
        }
        let [older, mid] = self.d;
        let mid_peak = self.peak;
        let around = older.max(now);
        let step = if mid >= Self::MIN && mid >= Self::RATIO * around {
            Step::Cut
        } else if older >= 0.6 && mid <= 0.35 && mid <= 0.1 * around && mid_peak <= 2.0 {
            Step::Repeat
        } else if self.fade {
            Step::Fade
        } else {
            Step::Normal
        };
        self.fade = fade;
        // "The change before" skips repeats: a moving frame between two repeats has no change on
        // either side and would look like a cut. After 4 repeats in a row the picture is standing.
        self.run = if step == Step::Repeat {
            self.run + 1
        } else {
            0
        };
        let before = if self.run > 0 && self.run <= 4 {
            older
        } else {
            mid
        };
        (self.d, self.peak) = ([before, now], peak);
        step
    }
}

/// Wait for a ticket, collect its GPU times and hand an emitted frame to the writer
/// (tickets of source frames that are not emitted have no output).
/// Hands a finished output to the writer.
fn send(tx: &SyncSender<usize>, slot: usize, done: &mut u64) -> Result<()> {
    tx.send(slot).map_err(|_| Error(ENCODER_ENDED.into()))?;
    *done += 1;
    Ok(())
}

/// Twice the frame rate: makes sure that the slots of the next two outputs are free, sending
/// finished ones and waiting for the writer where needed.
fn free_slots(
    q: &mut quality::Second,
    busy: &mut [bool; engine::RING],
    tx: &SyncSender<usize>,
    rx: &std::sync::mpsc::Receiver<usize>,
    done: &mut u64,
) -> Result<()> {
    while let Ok(r) = rx.try_recv() {
        busy[r] = false;
    }
    let need = q.next_slots();
    // (at most two outputs stay with the GPU, RING is 6: those never are the next two)
    while q.running() > 2 {
        if let Some(s) = q.take()? {
            busy[s] = true;
            send(tx, s, done)?;
        }
    }
    while need.iter().any(|&s| busy[s]) {
        let r = rx.recv().map_err(|_| Error(ENCODER_ENDED.into()))?;
        busy[r] = false;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit(
    p: &NativeParams,
    pw: u32,
    ph: u32,
    eng: &engine::Engine,
    second: &mut Option<quality::Second>,
    t: engine::Ticket,
    st: &mut Stats,
    tx: &SyncSender<usize>,
    done: &mut u64,
) -> Result<()> {
    let t0 = Instant::now();
    eng.wait(&t)?;
    st.gpu_wait += t0.elapsed().as_secs_f64();
    if let Some(g) = eng.gpu_times(&t) {
        st.gpu_upload += g.upload * 1e-3;
        st.gpu_flow += g.flow * 1e-3;
        st.gpu_post += g.post * 1e-3;
        if let Some(l) = g.flow_lead {
            st.gpu_lead_n += 1;
            st.gpu_lead += l * 1e-3;
            st.gpu_overlap_n += (l > 0.0) as u64;
        }
    }
    if !t.has_output {
        return Ok(());
    }
    if let Some(q) = second {
        q.mix_into(eng.out_vk(t.out_slot))?;
    }
    // dump indices are OUTPUT frame indices
    let out_index = *done;
    if let (Some(dir), true) = (&p.dump_dir, p.dump_frames.contains(&out_index)) {
        let rgb = debug::nv12_to_rgb(&debug::Nv12 {
            data: eng.output(&t),
            w: pw as usize,
            h: ph as usize,
        });
        debug::write_png(
            &dir.join(format!("frame_{out_index:06}.png")),
            pw as usize,
            ph as usize,
            &rgb,
        )?;
    }
    tx.send(t.out_slot)
        .map_err(|_| Error(ENCODER_ENDED.into()))?;
    *done += 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CutTest, Step, output_rate};

    /// [round 5b long] simulate the GPU accumulators over a whole clip: every output frame must
    /// come out once, in order, as an exact tiling of its (clipped) window with weights that
    /// sum to 1, and no sample may lie outside the window.
    #[test]
    fn tile_plan_leaves_out_repeats_and_other_scenes() {
        // frames 0..12, frame 5 repeats 4, a new scene starts at 9; one output per 2 frames
        for w in [2.4, 3.0, 4.0] {
            let mut plan = super::TilePlan::new(2, w, 0);
            let mut acc: [Vec<(u64, f32, f32, f32)>; 2] = [vec![], vec![]];
            let mut outs = vec![];
            for c in 0..12 {
                for j in plan.jobs(c, sides(c, 12, &[5], &[9])).unwrap() {
                    let mut tg = j.targets;
                    if tg[1].is_some_and(|t| t.last) {
                        tg.swap(0, 1);
                    }
                    for t in tg.iter().flatten() {
                        let a = &mut acc[t.acc as usize];
                        if t.first {
                            a.clear();
                        }
                        a.push((c, j.t0, j.t1, t.weight));
                        if t.last {
                            let sum: f32 = a.iter().map(|x| x.3).sum();
                            assert!((sum * t.inv_total - 1.0).abs() < 1e-4);
                            outs.push(a.clone());
                        }
                    }
                }
            }
            assert_eq!(outs.len(), 6);
            for (k, parts) in outs.iter().enumerate() {
                let scene = |f: u64| f >= 9;
                for &(c, a, b, wgt) in parts.iter().filter(|p| p.3 > 0.01) {
                    assert_eq!(scene(c), scene(2 * k as u64), "w {w} k {k}: {parts:?}");
                    assert!((b - a - wgt).abs() < 1e-5);
                    // nothing over the pairs (4, 5) and (8, 9)
                    assert!(!(b > 0.0 && (c == 4 || c == 8)), "{parts:?}");
                    assert!(!(a < 0.0 && (c == 5 || c == 9)), "{parts:?}");
                }
                assert!(parts.iter().any(|p| p.3 > 0.01), "w {w} k {k}: {parts:?}");
            }
        }
    }

    #[test]
    fn a_scene_of_one_frame_stays_alone() {
        // frame 8 is a scene of its own (a flash); its output must not contain its neighbours
        for w in [2.4, 3.0, 4.0] {
            let mut plan = super::TilePlan::new(2, w, 0);
            let mut acc: [Vec<(u64, f32)>; 2] = [vec![], vec![]];
            let mut out = None;
            for c in 0..14 {
                for j in plan.jobs(c, sides(c, 14, &[], &[7, 9])).unwrap() {
                    let mut tg = j.targets;
                    if tg[1].is_some_and(|t| t.last) {
                        tg.swap(0, 1);
                    }
                    for t in tg.iter().flatten() {
                        let a = &mut acc[t.acc as usize];
                        if t.first {
                            a.clear();
                        }
                        a.push((c, t.weight * t.inv_total.max(1.0)));
                        if t.last && t.acc == 0 && (8..=10).contains(&c) && out.is_none() {
                            out = Some(a.clone());
                        }
                    }
                }
            }
            let parts = out.unwrap();
            let own: f32 = parts
                .iter()
                .filter(|p| (7..9).contains(&p.0))
                .map(|p| p.1)
                .sum();
            let all: f32 = parts.iter().map(|p| p.1).sum();
            assert!(own > 0.0 && all > 0.0, "w {w}: {parts:?}");
            for p in parts.iter().filter(|p| !(7..9).contains(&p.0)) {
                assert!(p.1 < 0.02, "w {w}: {parts:?}");
            }
        }
    }

    /// `Engine::sides` for a clip of n frames with repeated frames and scene starts
    fn sides(c: u64, n: u64, repeats: &[u64], cuts: &[u64]) -> super::engine::Sides {
        let bad = |x: u64| repeats.contains(&x) || cuts.contains(&x);
        super::engine::Sides {
            last: c == n - 1,
            prev_ok: c > 0 && !bad(c),
            next_ok: c + 1 < n && !bad(c + 1),
            next_cut: c + 1 < n && cuts.contains(&(c + 1)),
        }
    }

    #[test]
    fn tile_plan_tiles_every_window_exactly() {
        for (step, s) in [
            (2u32, 2.0f64),
            (2, 1.5),
            (2, 1.25),
            (4, 1.0),
            (4, 2.0),
            (4, 1.5),
            (3, 2.0),
            (3, 1.0),
            (8, 2.0),
            (2, 1.01),
        ] {
            let w = s * step as f64;
            for n in 1..=27u64 {
                for weighting in [0u32, 1] {
                    let mut plan = super::TilePlan::new(step, w, weighting);
                    // per accumulator: contributions (abs start, abs end, weight)
                    let mut acc: [Vec<(f64, f64, f64)>; 2] = [vec![], vec![]];
                    let mut outs: Vec<(Vec<(f64, f64, f64)>, f64, u64)> = vec![];
                    for c in 0..n {
                        let jobs = plan.jobs(c, sides(c, n, &[], &[])).unwrap();
                        let mut finals = 0;
                        for j in &jobs {
                            assert!(
                                j.t0 <= 0.0 && j.t1 >= 0.0 && j.t0 >= -1.0 && j.t1 <= 1.0,
                                "{step} {s} {n} {c} {j:?}"
                            );
                            if c == 0 {
                                assert_eq!(j.t0, 0.0);
                            }
                            if c == n - 1 {
                                assert_eq!(j.t1, 0.0);
                            }
                            let mut tg = j.targets;
                            if tg[1].is_some_and(|t| t.last) {
                                tg.swap(0, 1);
                            }
                            for t in tg.iter().flatten() {
                                let a = &mut acc[t.acc as usize];
                                if t.first {
                                    a.clear();
                                }
                                if !j.accumulate_only {
                                    a.push((
                                        c as f64 + j.t0 as f64,
                                        c as f64 + j.t1 as f64,
                                        t.weight as f64,
                                    ));
                                }
                                if t.last {
                                    finals += 1;
                                    outs.push((a.clone(), t.inv_total as f64, c));
                                }
                            }
                        }
                        assert!(finals <= 1);
                    }
                    let n_out = n.div_ceil(step as u64);
                    assert_eq!(outs.len() as u64, n_out, "step {step} s {s} n {n}");
                    for (k, (parts, inv, _)) in outs.iter().enumerate() {
                        let i = (k as u64 * step as u64) as f64;
                        let lo = (i - w / 2.0).max(0.0);
                        let hi = (i + w / 2.0).min((n - 1) as f64);
                        let mut p = parts.clone();
                        p.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                        let wsum: f64 = p.iter().map(|x| x.2).sum();
                        assert!(
                            (wsum * inv - 1.0).abs() < 1e-4,
                            "weights step {step} s {s} n {n} k {k}: {p:?} inv {inv}"
                        );
                        if hi - lo < 1e-9 {
                            assert_eq!(p.len(), 1);
                            continue;
                        }
                        assert!(
                            (p[0].0 - lo).abs() < 1e-5 && (p.last().unwrap().1 - hi).abs() < 1e-5,
                            "ends step {step} s {s} n {n} k {k}: {p:?} want [{lo}, {hi}]"
                        );
                        for q in 1..p.len() {
                            assert!(
                                (p[q].0 - p[q - 1].1).abs() < 1e-5,
                                "gap/overlap step {step} s {s} n {n} k {k}: {p:?}"
                            );
                        }
                        if weighting == 0 {
                            for x in &p {
                                assert!((x.2 - (x.1 - x.0)).abs() < 1e-5);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cut_test_finds_cuts_and_ignores_flicks() {
        let find = |levels: &[f32], what: Step| -> Vec<usize> {
            let mut t = CutTest::default();
            let mut cuts = vec![];
            for (n, v) in levels.iter().enumerate() {
                if t.next(Some(&[*v; 8])) == what {
                    cuts.push(n - 1);
                }
            }
            if t.next(None) == what {
                cuts.push(levels.len() - 1);
            }
            cuts
        };
        let run = |levels: &[f32]| find(levels, Step::Cut);
        assert_eq!(run(&[10.0, 12.0, 80.0, 81.0, 80.0]), [2]);
        // cut into the last frame
        assert_eq!(run(&[10.0, 12.0, 80.0]), [2]);
        // a flick: large changes in a row
        assert_eq!(run(&[10.0, 40.0, 95.0, 60.0, 20.0]), [0usize; 0]);
        // small jump
        assert_eq!(run(&[10.0, 10.0, 25.0, 25.0]), [0usize; 0]);
        assert_eq!(run(&[10.0]), [0usize; 0]);
        // a fast turn with every other frame repeated has no cuts
        assert_eq!(run(&[0.0, 25.0, 50.0, 50.0, 82.0, 82.0, 55.0]), [0usize; 0]);
        // repeats: a copy between moving frames; a still camera or a slow start is not one
        // fades: brightness of a picture with contrast goes up; the same picture shifted is motion
        let pic: Vec<f32> = (0..64).map(|i| 40.0 + ((i * 37) % 64) as f32).collect();
        let bright: Vec<f32> = pic.iter().map(|v| 16.0 + (v - 16.0) * 1.3).collect();
        let shifted: Vec<f32> = (0..64).map(|i| pic[(i + 1) % 64]).collect();
        let mean = |a: &[f32], b: &[f32]| {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
        };
        assert!(super::is_fade(&pic, &bright, mean(&pic, &bright)));
        assert!(super::is_fade(&[16.0; 64], &pic, mean(&[16.0; 64], &pic)));
        assert!(!super::is_fade(&pic, &shifted, mean(&pic, &shifted)));
        let mut t = CutTest::default();
        let steps: Vec<Step> = [Some(&pic[..]), Some(&bright[..]), None]
            .into_iter()
            .map(|g| t.next(g))
            .collect();
        assert_eq!(steps[2], Step::Fade);
        let rep = |levels: &[f32]| find(levels, Step::Repeat);
        assert_eq!(rep(&[10.0, 15.0, 15.0, 25.0, 30.0]), [2]);
        assert_eq!(rep(&[10.0, 10.0, 10.0, 10.0]), [0usize; 0]);
        assert_eq!(rep(&[10.0, 11.0, 12.0, 14.0]), [0usize; 0]);
    }

    #[test]
    fn output_rate_only_ever_reduces() {
        // (src, output_fps) -> (out, step); the same table as fmb_core::command's test
        for ((n, d), o, want) in [
            ((120, 1), 0, Some((120, 1, 1))),
            ((120, 1), 60, Some((60, 1, 2))),
            ((120, 1), 30, Some((30, 1, 4))),
            ((120, 1), 120, Some((120, 1, 1))),
            ((240, 1), 120, Some((120, 1, 2))),
            ((60, 1), 120, Some((60, 1, 1))),
            ((60, 1), 60, Some((60, 1, 1))),
            ((60000, 1001), 60, Some((60000, 1001, 1))),
            ((121, 2), 60, Some((121, 2, 1))),
            ((1211, 20), 60, None), // 60.55 -> 60: not an integer ratio
            ((120000, 1001), 60, Some((60000, 1001, 2))),
            ((120000, 1001), 30, Some((30000, 1001, 4))),
            ((240000, 1001), 120, Some((120000, 1001, 2))),
            ((240000, 1001), 60, Some((60000, 1001, 4))),
            ((144000, 1001), 60, None), // 143.86 -> 60/1
            ((144, 1), 60, None),
            ((120000, 1001), 120, Some((120000, 1001, 1))),
            ((90, 1), 30, Some((30, 1, 3))),
        ] {
            let got = output_rate(n, d, o).ok();
            assert_eq!(got, want, "{n}/{d} -> {o}");
        }
    }
}
