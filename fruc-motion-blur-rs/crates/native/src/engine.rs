//! GPU frame engine: NV12 upload -> optical flow (one session, consecutive pairs) ->
//! flow conversion + consistency -> HUD mask -> blur -> NV12 readback.
//!
//! Synchronisation model (stage 2): three timeline semaphores, one per stage, value = push
//! index + 1 (push j = the j-th source frame, 0-based):
//!   U_j  (optical-flow queue, family has TRANSFER; speed round 3) upload of frame j into the
//!        ring + g_ref (after copying g_ref -> g_in). It used to be on the compute queue behind
//!        P_{j-1}: a semaphore signal covers all earlier work on its queue, so up = j+1 waited
//!        for the blur and F_j never overlapped it. FMB_UPLOAD_ON_COMPUTE=1 restores that.
//!        waits flow >= j (F_{j-1} done reading g_in/g_ref), post >= j+3-RING (ring slot
//!        j%RING free: its last reader is the blur of frame j+1-RING in P_{j+2-RING})
//!        signals up = j+1
//!   F_j  (optical-flow queue) flow of pair (j-1, j) into of_fwd/of_bwd
//!        waits up >= j+1, conv >= j (C_{j-1} done reading of_fwd/of_bwd)
//!        signals flow = j+1
//!   P_j  (compute queue) mask update for frame j-1, blur of output frame j-1 into readback
//!        slot (j-1)%RING; waits conv >= j+1, post >= j; signals post = j+1
//!   C_j  (compute queue, submitted before P_j) convert of pair (j-1, j) into flow/conf ring
//!        slot (j-1)%RING; waits flow >= j+1, post >= j; signals conv = j+1.
//! So the upload of frame j+1 and the flow of pair (j, j+1) overlap the blur of frame j-1
//! (measured with GpuTimes::flow_lead: > 0 in ~2/3 of pushes with RING 4, ~99% with RING 6,
//! which relaxed U_j's ring-slot wait). The ring images y/uv are CONCURRENT.
//! Images touched by both queue families are CONCURRENT (no ownership transfers); every
//! image stays in GENERAL. Each semaphore wait is a full memory dependency (ALL_COMMANDS).
//! For push 0 the host signals flow = 1 and post = 1 (nothing to do).
//! Host-side buffers: NST persistently mapped staging buffers (filled directly by the
//! decoder reader thread) and RING mapped readback buffers (read directly by the writer).

use std::sync::Arc;

use ash::vk;

use crate::gpu::{Buffer, Gpu, Image, grid_bit, image_barrier, vkcheck, vkr};
use crate::shaders;
use crate::{Error, FlowQuality, Result};

pub const RING: usize = 6;
pub const NST: usize = 5; // [r5d] 5: the reader holds one frame back for the cut test
const QPF: u32 = 17; // timestamp queries per push: 0-1 U, 2-3 F, 4-5 P, 6-7 CF (coarse flow), 8-9 D (downscale),
// [round 5b speed] 10-13 C (start, after convert, after refine, end), 14-16 P (after mask q, near, state)

/// Round 4 engine options. `Engine::new_vis` reads them from the environment so lib.rs and
/// fmb-lab need no new fields (`R4Cfg::from_env`); `Engine::new_r4` takes them explicitly.
///   FMB_COARSE=0|4|8        coarse optical-flow level at 1/4 (default) or 1/8 scale, 0 = off
///   FMB_COARSE_GRID=1|2|4   grid of the coarse session (default 2)
///   FMB_COARSE_PERF=fast|medium|slow (default medium)
///   FMB_HINTS=0|1           coarse forward flow as external hints of the full-res session
///   FMB_PARITY=0|1          two full-res sessions on alternating input images (no copy;
///                           default 0: saves only ~0.2 ms of upload, costs 5-8 % flow quality
///                           in flicks because the temporal hints come from 2 frames back)
///   FMB_ENGINE_VIEW=coarse|hint-diff  engine debug views (replace the blur output)
///   FMB_STATS=1             print per-stage GPU ms/push when the engine is dropped
#[derive(Clone, Copy, Debug)]
pub struct R4Cfg {
    /// coarse level scale: 0 = off, else 2..16 (4 and 8 tested)
    pub coarse_scale: u32,
    pub coarse_grid: u32,
    pub coarse_quality: FlowQuality,
    /// feed the coarse forward flow into the full-resolution session as external hints
    pub hints: bool,
    /// two full-resolution sessions bound to alternating input images (no per-frame copy)
    pub parity: bool,
    /// 0 none, 5 coarse, 6 hint-diff (engine debug views; replace mask + blur)
    pub view: u32,
}

impl Default for R4Cfg {
    fn default() -> Self {
        R4Cfg {
            coarse_scale: 4,
            coarse_grid: 2,
            coarse_quality: FlowQuality::Medium,
            hints: false,
            parity: false,
            view: 0,
        }
    }
}

impl R4Cfg {
    pub fn from_env() -> R4Cfg {
        let mut c = R4Cfg::default();
        let get = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase());
        if let Some(v) = get("FMB_COARSE").and_then(|v| v.parse::<u32>().ok()) {
            c.coarse_scale = v;
        }
        if let Some(v) = get("FMB_COARSE_GRID").and_then(|v| v.parse::<u32>().ok()) {
            c.coarse_grid = v;
        }
        match get("FMB_COARSE_PERF").as_deref() {
            Some("fast") => c.coarse_quality = FlowQuality::Fast,
            Some("slow") => c.coarse_quality = FlowQuality::Slow,
            Some("medium") => c.coarse_quality = FlowQuality::Medium,
            _ => {}
        }
        if let Some(v) = get("FMB_HINTS") {
            c.hints = v == "1";
        }
        if let Some(v) = get("FMB_PARITY") {
            c.parity = v == "1";
        }
        match get("FMB_ENGINE_VIEW").as_deref() {
            Some("coarse") => c.view = 5,
            Some("hint-diff") => c.view = 6,
            _ => {}
        }
        c
    }
}

fn perf_level(q: FlowQuality) -> vk::OpticalFlowPerformanceLevelNV {
    match q {
        FlowQuality::Fast => vk::OpticalFlowPerformanceLevelNV::FAST,
        FlowQuality::Medium => vk::OpticalFlowPerformanceLevelNV::MEDIUM,
        FlowQuality::Slow => vk::OpticalFlowPerformanceLevelNV::SLOW,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FlowCfg {
    pub grid: u32,
    pub quality: FlowQuality,
    pub cost: bool,
    pub temporal_hints: bool,
    /// [r11] pixels per texel of the checked motion field: 2, or 4 (faster, a little less
    /// exact at edges)
    pub rgrid: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct BlurCfg {
    pub max_samples: u32,
    pub shutter: f32,
    /// target spacing between samples along the streak, px
    pub spacing: f32,
    /// 0 box, 1 tent, 2 gaussian
    pub weighting: u32,
    pub jitter: bool,
    pub hud: bool,
    pub hud_sensitivity: f32,
    /// AI Masking: the UI comes from masks written to `Engine::ai_vk` instead of the engine's own
    /// search: their width, lines, and the lines that show the picture
    pub ai: Option<[u32; 3]>,
    /// staging slots beyond NST (frames that wait for their mask)
    pub ahead: usize,
    /// 0..1 strength of the per-pixel static-overlay guard
    pub guard: f32,
    /// 0 picture, 1 flow, 2 confidence, 3 mask, 4 samples; 5 coarse, 6 hint-diff (engine
    /// views, round 4: replace mask + blur)
    pub debug_mode: u32,
    /// blend in linear light (BT.709 YCbCr -> RGB, gamma 2.4 -> linear, average, back)
    pub linear_light: bool,
    /// [r11] also write the mask for the Quality mode's second pass behind every output (one
    /// byte per 4x4 pixels, see shaders::BLUR main_mix)
    pub mix: bool,
}

impl Default for BlurCfg {
    fn default() -> Self {
        BlurCfg {
            max_samples: 32,
            shutter: 0.5,
            spacing: 1.25,
            weighting: 0,
            jitter: true,
            hud: true,
            hud_sensitivity: 0.5,
            ai: None,
            ahead: 0,
            guard: 1.0,
            debug_mode: 0,
            linear_light: false,
            mix: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SubmitOpts {
    pub blur: bool,
    pub export_flow: bool,
    /// [round 4 pipeline edit] with `blur == false`: still run the HUD mask pass for this
    /// frame (no blur, no readback). Reduced output frame rates skip the blur of frames that
    /// are not emitted, but the HUD state is temporal and ping-pongs per source frame.
    pub hud_update: bool,
}

/// Output frame `frame_index` will be in readback slot `out_slot` once the post timeline
/// reaches `value`.
#[derive(Clone, Copy, Debug)]
pub struct Ticket {
    pub value: u64,
    pub out_slot: usize,
    pub frame_index: u64,
    pub push_index: u64,
    pub has_output: bool,
    pub has_upload: bool,
}

/// What a push produced: the staging slot it consumed is free once `up` reaches `up_value`.
#[derive(Clone, Copy, Debug)]
pub struct Pushed {
    pub up_value: u64,
    pub ticket: Option<Ticket>,
}

/// GPU time of one push in milliseconds (from timestamps)
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTimes {
    pub upload: f64,
    pub flow: f64,
    pub post: f64,
    /// round 4: coarse optical flow CF_j (incl. its two small copies) and the downscale D_j
    pub coarse_flow: f64,
    pub down: f64,
    /// ms by which this push's flow F_j started before the previous push's blur P_{j-1} ended
    /// (> 0 = flow and blur overlap on the GPU; None for the first ticket or the flush)
    pub flow_lead: Option<f64>,
}

/// A mapped host buffer that may be handed to another thread. The engine owns the memory;
/// the slot protocol in `render` guarantees exclusive access.
#[derive(Clone, Copy)]
pub struct HostBuf {
    pub ptr: *mut u8,
    pub len: usize,
}
unsafe impl Send for HostBuf {}
impl HostBuf {
    /// # Safety
    /// The caller must hold exclusive access to the slot.
    pub unsafe fn as_mut<'a>(self) -> &'a mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    /// # Safety
    /// No GPU or host writes may be in flight on this slot.
    pub unsafe fn as_ref<'a>(self) -> &'a [u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvPc {
    flow_w: u32,
    flow_h: u32,
    flags: u32,
    grid: u32,
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HudPc {
    width: u32,
    height: u32,
    qw: u32,
    qh: u32,
    flow_w: u32,
    flow_h: u32,
    flags: u32,
    pad0: u32,
    grid: f32,
    sens: f32,
    shutter: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlurPc {
    width: u32,
    height: u32,
    vis_w: u32,
    vis_h: u32,
    flow_w: u32,
    flow_h: u32,
    grid: f32,
    shutter: f32,
    max_samples: u32,
    flags: u32,
    spacing: f32,
    guard: f32,
    frame: u32,
    lp_w: u32,
    lp_h: u32,
    /// [round 5a] sample cap where both halves are certain fallback (0 = off)
    flick_cap: u32,
    /// [round 5b long] tile window / curve mapping (flag F_WIN) and two accumulation targets
    wt0: f32,
    wt1: f32,
    xoff: f32,
    xscale: f32,
    acc: [AccPc; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AccPc {
    off: u32,
    w: f32,
    flags: u32,
    inv: f32,
}

/// [round 5b long] blur flags beyond the BlurCfg ones (shaders::BLUR F_WIN / F_ACC / F_ACC_ONLY)
const F_WIN: u32 = 32;
const F_ACC: u32 = 64;
const F_ACC_ONLY: u32 = 128;

/// [round 5b long] one accumulation target of a blur job: output `acc` (0/1 = which of the two
/// accumulators) += `weight` x this blur. `first` starts the accumulator (no read), `last`
/// writes (accumulator + weight x blur) x `inv_total` as NV12 bytes into the readback slot of
/// the frame being blurred (at most one target per frame may be `last`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AccTarget {
    pub acc: u32,
    pub weight: f32,
    pub first: bool,
    pub last: bool,
    pub inv_total: f32,
    /// [round 5b fix] centre frame of this output relative to the blurred frame (i - c). HUD
    /// matte pixels of the target take the centre frame's pixel (bound frames c-1..c+1 only;
    /// clamped to +-1), so a changing HUD counter is not a mix of the tile frames. 0 = off.
    pub centre: i32,
}

/// [round 5b long] one blur of the frame a push processes, over the window [t0, t1] (source
/// intervals relative to that frame, t0 <= 0 <= t1, |t| <= 1), with the weighting curve
/// evaluated at x = (xoff + t) * xscale, accumulated into up to two targets. `accumulate_only`:
/// no blur (weight ignored), only finalizes the `last` target from its accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlurJob {
    pub t0: f32,
    pub t1: f32,
    pub xoff: f32,
    pub xscale: f32,
    pub accumulate_only: bool,
    pub targets: [Option<AccTarget>; 2],
}

/// [r11] the neighbourhood of the frame a push blurs (`Engine::sides`)
#[derive(Clone, Copy, Debug)]
pub struct Sides {
    /// it is the clip's last frame
    pub last: bool,
    /// the exposure may run over the pair before / after it (no cut, no repeated frame)
    pub prev_ok: bool,
    pub next_ok: bool,
    /// a new scene starts right after it
    pub next_cut: bool,
}

impl BlurJob {
    pub fn has_final(&self) -> bool {
        self.targets.iter().flatten().any(|t| t.last)
    }
}

/// round 4 picture: candidate validation pass (shaders::REFINE)
#[repr(C)]
#[derive(Clone, Copy)]
struct RefPc {
    width: u32,
    height: u32,
    vis_w: u32,
    vis_h: u32,
    rw: u32,
    rh: u32,
    flow_w: u32,
    flow_h: u32,
    grid: f32,
    flags: u32,
    cext: [f32; 2],
    rgrid: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LpPc {
    rw: u32,
    rh: u32,
    lw: u32,
    lh: u32,
    rgrid: f32,
    pad: [u32; 3],
}

/// Round 4 picture: refined (validated) half-res flow per pair + its 1/16-res low-pass.
struct Refine {
    /// full-res pixels per refined texel (FMB_RGRID, default 2)
    rgrid: u32,
    rw: u32,
    rh: u32,
    lw: u32,
    lh: u32,
    /// FMB_REFINE=0: pass the local flow through (A/B switch; keeps the rest of round 4)
    pass: bool,
    flow: Vec<Image>,
    conf: Vec<Image>,
    lp: Vec<Image>,
    lpc: Vec<Image>,
    /// [r8] what `refp` writes and `medp` cleans into flow / conf: [2 k] fwd, [2 k + 1] bwd
    raw: Vec<Image>,
    refp: Pipe,
    medp: Pipe,
    lpp: Pipe,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DownPc {
    width: u32,
    height: u32,
    cw: u32,
    ch: u32,
    scale: u32,
    pitch: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HintPc {
    hw: u32,
    hh: u32,
    cfw: u32,
    cfh: u32,
    hgrid: f32,
    ctexel: f32,
    scale: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ViewPc {
    width: u32,
    height: u32,
    mode: u32,
    pad0: u32,
    lext: [f32; 2],
    cext: [f32; 2],
}

/// Coarse optical-flow level (round 4).
pub struct Coarse {
    /// downscale factor and the coarse session's grid
    pub scale: u32,
    pub grid: u32,
    /// coarse frame size, packed row pitch (bytes) and coarse flow size
    pub cw: u32,
    pub ch: u32,
    pitch: u32,
    pub cfw: u32,
    pub cfh: u32,
    session: vk::OpticalFlowSessionNV,
    c_in: Image,
    c_ref: Image,
    of_fwd: Image,
    of_bwd: Image,
    /// packed R8 planes of the pair (written by the downscale, copied by the flow queue)
    cbuf: Buffer,
    /// ring (like `Engine::flow`/`conf`): coarse flow in FULL-RES pixels and its consistency
    flow: Vec<Image>,
    conf: Vec<Image>,
    export: Buffer,
    down: Pipe,
    cconv: Pipe,
    cb_down: Vec<vk::CommandBuffer>,
    cb_cflow: Vec<vk::CommandBuffer>,
    tl_cdown: vk::Semaphore,
    tl_cflow: vk::Semaphore,
}

/// External hints of the full-resolution session (round 4).
struct Hint {
    grid: u32,
    hw: u32,
    hh: u32,
    img: Image,
    buf: Buffer,
    pipe: Pipe,
    cb: Vec<vk::CommandBuffer>,
    tl: vk::Semaphore,
}

#[derive(Default)]
struct AccTimes {
    n: u64,
    upload: f64,
    flow: f64,
    post: f64,
    coarse_flow: f64,
    down: f64,
    /// [round 5b speed] per-pass split (FMB_STATS=1): convert, refine, refine_lp, hud q, hud near,
    /// hud state, blur (incl. the host barrier); np = pushes with a valid split
    np: u64,
    pass: [f64; 7],
}

fn destroy_pipe(dev: &ash::Device, p: &Pipe) {
    unsafe {
        for &x in &p.pipes {
            dev.destroy_pipeline(x, None);
        }
        dev.destroy_pipeline_layout(p.pl, None);
        dev.destroy_descriptor_set_layout(p.dsl, None);
    }
}

fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

struct Pipe {
    dsl: vk::DescriptorSetLayout,
    pl: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    sets: Vec<vk::DescriptorSet>,
}

pub struct Engine {
    pub gpu: Arc<Gpu>,
    /// buffer/texture size (padded: width % 4 == 0, height even)
    pub width: u32,
    pub height: u32,
    /// visible picture size (<= width/height); samples are clamped to it
    pub vis_w: u32,
    pub vis_h: u32,
    pub flow_w: u32,
    pub flow_h: u32,
    pub grid: u32,
    /// full-res sessions: [0] only, or with `r4.parity` [0] for even j (INPUT g_ref, REF
    /// g_in) and [1] for odd j (INPUT g_in, REF g_ref); frame j is uploaded into g[j % 2]
    sessions: Vec<vk::OpticalFlowSessionNV>,
    pub r4: R4Cfg,
    pub coarse: Option<Coarse>,
    hint: Option<Hint>,
    viewp: Pipe,
    rf: Refine,
    acc: std::sync::Mutex<AccTimes>,
    g_in: Image,
    g_ref: Image,
    of_fwd: Image,
    of_bwd: Image,
    cost: Option<(Image, Image)>,
    y: Vec<Image>,
    uv: Vec<Image>,
    flow: Vec<Image>,
    conf: Vec<Image>,
    mask: Vec<Image>,
    /// [round 5a] FMB_FLICK_CAP (default 24, 0 = off)
    flick_cap: u32,
    /// [round 5b long] accumulators (binding 17): placeholder or 2 x `acc_floats` f32
    accb: Buffer,
    /// [round 5b speed] frame-level failure share of the current blur (binding 18)
    gfb: Buffer,
    acc_floats: u32,
    /// [round 5b long] blur jobs for the next push (`set_jobs`); None = the BlurCfg blur
    jobs: Option<Vec<BlurJob>>,
    /// [r5d] cuts[j % RING]: scene cut between source frames j-1 and j
    cuts: [bool; RING],
    next_cut: bool,
    /// [r6] dups[j % RING]: source frame j repeats frame j-1 (see `mark_repeat`)
    dups: [bool; RING],
    next_dup: bool,
    /// [r9] fades[j % RING]: the picture got brighter / darker as a whole from j-1 to j
    fades: [bool; RING],
    next_fade: bool,
    staging: Vec<Buffer>,
    ai: Vec<Buffer>,
    out: Vec<Buffer>,
    export: Buffer,
    sampler: vk::Sampler,
    dpool: vk::DescriptorPool,
    conv: Pipe,
    maskp: Pipe,
    blurp: Pipe,
    modules: Vec<vk::ShaderModule>,
    pool_c: vk::CommandPool,
    pool_f: vk::CommandPool,
    cb_upload: Vec<vk::CommandBuffer>,
    cb_flow: Vec<vk::CommandBuffer>,
    cb_post: Vec<vk::CommandBuffer>,
    cb_conv: Vec<vk::CommandBuffer>,
    cb_bench: vk::CommandBuffer,
    tl_up: vk::Semaphore,
    tl_flow: vk::Semaphore,
    tl_post: vk::Semaphore,
    tl_conv: vk::Semaphore,
    bench_val: u64,
    qpool: vk::QueryPool,
    ts_ok: bool,
    upload_on_compute: bool,
    /// end timestamp of the last ticket's P (for `GpuTimes::flow_lead`), 0 = none
    prev_post_end: std::sync::atomic::AtomicU64,
    /// [round 5b speed] FMB_STATS=1: read the per-pass split queries
    stats_split: bool,
    frames_in: u64,
    flushed: bool,
    rr_staging: usize,
    exec_flags: vk::OpticalFlowExecuteFlagsNV,
    pub blur: BlurCfg,
}

impl Engine {
    pub fn new(
        gpu: Arc<Gpu>,
        width: u32,
        height: u32,
        fc: FlowCfg,
        blur: BlurCfg,
    ) -> Result<Engine> {
        Self::new_vis(gpu, width, height, width, height, fc, blur)
    }

    /// `width`/`height`: buffer size (width % 4 == 0, even height); `vis_*`: real picture.
    pub fn new_vis(
        gpu: Arc<Gpu>,
        width: u32,
        height: u32,
        vis_w: u32,
        vis_h: u32,
        fc: FlowCfg,
        blur: BlurCfg,
    ) -> Result<Engine> {
        let mut r4 = R4Cfg::from_env();
        if blur.debug_mode >= 5 {
            r4.view = blur.debug_mode;
        }
        Self::new_r4(gpu, width, height, vis_w, vis_h, fc, blur, r4)
    }

    /// `new_vis` with explicit round-4 options.
    #[allow(clippy::too_many_arguments)]
    pub fn new_r4(
        gpu: Arc<Gpu>,
        width: u32,
        height: u32,
        vis_w: u32,
        vis_h: u32,
        fc: FlowCfg,
        blur: BlurCfg,
        mut r4: R4Cfg,
    ) -> Result<Engine> {
        let mut blur = blur;
        // round 4 picture: FMB_PICTURE_VIEW=refine shows the winning candidate per pixel
        if std::env::var("FMB_PICTURE_VIEW").is_ok_and(|v| v.trim().eq_ignore_ascii_case("refine"))
        {
            blur.debug_mode = 7;
        }
        // [round 5a layers] FMB_PICTURE_VIEW=layer: red = screen-attached layer map S, green = matte
        if std::env::var("FMB_PICTURE_VIEW").is_ok_and(|v| v.trim().eq_ignore_ascii_case("layer")) {
            blur.debug_mode = 8;
        }
        let flick_cap: u32 = std::env::var("FMB_FLICK_CAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(24);
        let refine_pass = std::env::var("FMB_REFINE").is_ok_and(|v| v.trim() == "0");
        if !width.is_multiple_of(4) || !height.is_multiple_of(2) {
            return Err(Error(format!(
                "engine needs width % 4 == 0 and even height (got {width}x{height})"
            )));
        }
        let caps = gpu.caps.clone();
        if !caps.input_formats.contains(&vk::Format::R8_UNORM) {
            return Err(Error(format!(
                "optical flow input formats {:?} lack R8_UNORM",
                caps.input_formats
            )));
        }
        if !caps.flow_formats.contains(&vk::Format::R16G16_S10_5_NV) {
            return Err(Error(format!(
                "optical flow output formats {:?} lack R16G16_S10_5_NV",
                caps.flow_formats
            )));
        }
        if !caps.bidirectional {
            return Err(Error("optical flow engine lacks bidirectional flow".into()));
        }
        let gb = grid_bit(fc.grid);
        if gb == vk::OpticalFlowGridSizeFlagsNV::UNKNOWN || !caps.grids.contains(gb) {
            return Err(Error(format!(
                "grid {} not supported (supported: {:?})",
                fc.grid,
                crate::gpu::grids_list(caps.grids)
            )));
        }
        if width < caps.min_wh.0
            || height < caps.min_wh.1
            || width > caps.max_wh.0
            || height > caps.max_wh.1
        {
            return Err(Error(format!(
                "{width}x{height} outside optical flow limits {:?}..{:?}",
                caps.min_wh, caps.max_wh
            )));
        }
        let use_cost = fc.cost && caps.cost_supported && !caps.cost_formats.is_empty();
        let grid = fc.grid;
        let flow_w = width.div_ceil(grid);
        let flow_h = height.div_ceil(grid);
        let dev = &gpu.device;

        // --- images ---
        let g_usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let ofi = Some(vk::OpticalFlowUsageFlagsNV::INPUT);
        let g_in = gpu.create_image(
            vk::Format::R8_UNORM,
            width,
            height,
            g_usage,
            vk::ImageCreateFlags::empty(),
            ofi,
            true,
            None,
        )?;
        let g_ref = gpu.create_image(
            vk::Format::R8_UNORM,
            width,
            height,
            g_usage,
            vk::ImageCreateFlags::empty(),
            ofi,
            true,
            None,
        )?;
        let ofo = Some(vk::OpticalFlowUsageFlagsNV::OUTPUT);
        let mk_flow = || {
            gpu.create_image(
                vk::Format::R16G16_S10_5_NV,
                flow_w,
                flow_h,
                vk::ImageUsageFlags::SAMPLED,
                vk::ImageCreateFlags::MUTABLE_FORMAT,
                ofo,
                true,
                Some(vk::Format::R16G16_SINT),
            )
        };
        let of_fwd = mk_flow()?;
        let of_bwd = mk_flow()?;
        let cost = if use_cost {
            let cf = caps.cost_formats[0];
            let oc = Some(vk::OpticalFlowUsageFlagsNV::COST);
            let a = gpu.create_image(
                cf,
                flow_w,
                flow_h,
                vk::ImageUsageFlags::SAMPLED,
                vk::ImageCreateFlags::empty(),
                oc,
                true,
                None,
            )?;
            let b = gpu.create_image(
                cf,
                flow_w,
                flow_h,
                vk::ImageUsageFlags::SAMPLED,
                vk::ImageCreateFlags::empty(),
                oc,
                true,
                None,
            )?;
            Some((a, b))
        } else {
            None
        };
        let ring_usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let st_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let f16 = vk::Format::R16G16B16A16_SFLOAT;
        let none = vk::ImageCreateFlags::empty();
        let (mut y, mut uv, mut flow, mut conf, mut mask) =
            (vec![], vec![], vec![], vec![], vec![]);
        for _ in 0..RING {
            // written by the upload on the optical-flow queue, read by the blur on compute
            y.push(gpu.create_image(
                vk::Format::R8_UNORM,
                width,
                height,
                ring_usage,
                none,
                None,
                true,
                None,
            )?);
            uv.push(gpu.create_image(
                vk::Format::R8G8_UNORM,
                width / 2,
                height / 2,
                ring_usage,
                none,
                None,
                true,
                None,
            )?);
            flow.push(gpu.create_image(f16, flow_w, flow_h, st_usage, none, None, false, None)?);
            conf.push(gpu.create_image(f16, flow_w, flow_h, st_usage, none, None, false, None)?);
        }
        // HUD v2 images: [0],[1] persistent gradient state (ping-pong, full res), [2] q and
        // [3] near (1/4 res), [4] matte of the current frame (full res, RGBA8)
        let hud_usage = st_usage | vk::ImageUsageFlags::TRANSFER_DST;
        let (qw, qh) = (width.div_ceil(4), height.div_ceil(4));
        for _ in 0..2 {
            mask.push(gpu.create_image(f16, width, height, hud_usage, none, None, false, None)?);
        }
        for _ in 0..2 {
            mask.push(gpu.create_image(f16, qw, qh, hud_usage, none, None, false, None)?);
        }
        mask.push(gpu.create_image(
            vk::Format::R8G8B8A8_UNORM,
            width,
            height,
            hud_usage,
            none,
            None,
            false,
            None,
        )?);
        // [round 5a layers] [5],[6] layer statistics (ping-pong, full res), [7] layq (1/4 res)
        for _ in 0..2 {
            mask.push(gpu.create_image(f16, width, height, hud_usage, none, None, false, None)?);
        }
        mask.push(gpu.create_image(f16, qw, qh, hud_usage, none, None, false, None)?);
        // round 4 picture: refined field (half res) and its low-pass (texel 16 px), per pair
        let rgrid: u32 = std::env::var("FMB_RGRID")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&g| (1..=8).contains(&g))
            .unwrap_or(fc.rgrid.clamp(1, 8));
        let (rw, rh) = (width.div_ceil(rgrid), height.div_ceil(rgrid));
        let (lw, lh) = (width.div_ceil(16), height.div_ceil(16));
        let (mut rflow, mut rconf, mut rlp, mut rlpc) = (vec![], vec![], vec![], vec![]);
        let mut rraw = vec![];
        for _ in 0..RING {
            rraw.push(gpu.create_image(f16, rw, rh, st_usage, none, None, false, None)?);
            rraw.push(gpu.create_image(f16, rw, rh, st_usage, none, None, false, None)?);
            rflow.push(gpu.create_image(f16, rw, rh, st_usage, none, None, false, None)?);
            rconf.push(gpu.create_image(f16, rw, rh, st_usage, none, None, false, None)?);
            rlp.push(gpu.create_image(f16, lw, lh, st_usage, none, None, false, None)?);
            rlpc.push(gpu.create_image(f16, lw, lh, st_usage, none, None, false, None)?);
        }
        let frame_bytes = (width * height * 3 / 2) as u64;
        // [r11] the mask behind the picture (`BlurCfg::mix`)
        let mask_bytes = ((width / 4).next_multiple_of(4) * (height / 4)) as u64;
        let mut staging = Vec::new();
        for _ in 0..NST + blur.ahead {
            staging.push(gpu.create_buffer(
                frame_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
                false,
            )?);
        }
        let mut out = Vec::new();
        for _ in 0..RING {
            out.push(gpu.create_buffer(
                frame_bytes + mask_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
                true,
            )?);
        }
        // AI Masking: the network's mask per ring slot (a placeholder without it)
        let mut ai = Vec::new();
        for _ in 0..RING {
            ai.push(gpu.create_buffer(
                blur.ai.map_or(256, |a| (a[0] * a[1]) as u64),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                false,
                false,
            )?);
        }
        let export = gpu.create_buffer(
            (flow_w * flow_h * 16) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
            true,
        )?;
        // [round 5b long] accumulator placeholder (device local, never read unless F_ACC)
        let accb = gpu.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, false, false)?;
        // [round 5b speed] [0..4) failure share, then one u32 per 16x16 matte tile
        // [r11] and the running mask (`BlurCfg::mix`) of the two accumulators
        let gmask = if blur.mix {
            2 * 4 * (width / 4 * (height / 4)) as u64
        } else {
            0
        };
        let gfb = gpu.create_buffer(
            (16 + 4 * width.div_ceil(16) * height.div_ceil(16)) as u64 + gmask,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
            false,
        )?;

        // --- round 4: coarse level + hints (validated first; everything optional) ---
        let fp = gpu.of.fp();
        let mk_session = |w: u32,
                          h: u32,
                          grid: vk::OpticalFlowGridSizeFlagsNV,
                          q: FlowQuality,
                          flags: vk::OpticalFlowSessionCreateFlagsNV,
                          hint_grid: vk::OpticalFlowGridSizeFlagsNV,
                          cost_fmt: vk::Format,
                          binds: &[(vk::OpticalFlowSessionBindingPointNV, vk::ImageView)]|
         -> Result<vk::OpticalFlowSessionNV> {
            let sci = vk::OpticalFlowSessionCreateInfoNV::default()
                .width(w)
                .height(h)
                .image_format(vk::Format::R8_UNORM)
                .flow_vector_format(vk::Format::R16G16_S10_5_NV)
                .cost_format(cost_fmt)
                .output_grid_size(grid)
                .hint_grid_size(hint_grid)
                .performance_level(perf_level(q))
                .flags(flags);
            let mut session = vk::OpticalFlowSessionNV::null();
            vkcheck(
                unsafe {
                    (fp.create_optical_flow_session_nv)(
                        dev.handle(),
                        &sci,
                        std::ptr::null(),
                        &mut session,
                    )
                },
                "vkCreateOpticalFlowSessionNV",
            )?;
            for &(point, view) in binds {
                let r = vkcheck(
                    unsafe {
                        (fp.bind_optical_flow_session_image_nv)(
                            dev.handle(),
                            session,
                            point,
                            view,
                            vk::ImageLayout::GENERAL,
                        )
                    },
                    &format!("vkBindOpticalFlowSessionImageNV({point:?})"),
                );
                if let Err(e) = r {
                    unsafe {
                        (fp.destroy_optical_flow_session_nv)(
                            dev.handle(),
                            session,
                            std::ptr::null(),
                        )
                    };
                    return Err(e);
                }
            }
            Ok(session)
        };
        if r4.coarse_scale == 1 || r4.coarse_scale > 16 {
            return Err(Error(format!(
                "coarse scale {} not supported (0 = off, 2..16)",
                r4.coarse_scale
            )));
        }
        let cgb = grid_bit(r4.coarse_grid);
        if r4.coarse_scale > 0
            && (cgb == vk::OpticalFlowGridSizeFlagsNV::UNKNOWN || !caps.grids.contains(cgb))
        {
            return Err(Error(format!(
                "coarse grid {} not supported",
                r4.coarse_grid
            )));
        }
        if r4.coarse_scale > 0
            && (width.div_ceil(r4.coarse_scale) < caps.min_wh.0
                || height.div_ceil(r4.coarse_scale) < caps.min_wh.1)
        {
            r4.coarse_scale = 0; // tiny input: no coarse level
        }
        if r4.coarse_scale == 0
            || !caps.hint_supported
            || !caps.hint_formats.contains(&vk::Format::R16G16_S10_5_NV)
        {
            r4.hints = false;
        }
        let shared_dev = |size: u64, usage: vk::BufferUsageFlags| {
            gpu.create_buffer_ex(size, usage, false, false, true)
        };
        struct CoarseRes {
            scale: u32,
            cw: u32,
            ch: u32,
            pitch: u32,
            cfw: u32,
            cfh: u32,
            session: vk::OpticalFlowSessionNV,
            c_in: Image,
            c_ref: Image,
            of_fwd: Image,
            of_bwd: Image,
            cbuf: Buffer,
            flow: Vec<Image>,
            conf: Vec<Image>,
            export: Buffer,
        }
        let cres = if r4.coarse_scale > 0 {
            let sc = r4.coarse_scale;
            let (cw, ch) = (width.div_ceil(sc), height.div_ceil(sc));
            let pitch = cw.div_ceil(4) * 4;
            let (cfw, cfh) = (cw.div_ceil(r4.coarse_grid), ch.div_ceil(r4.coarse_grid));
            let ci_usage = vk::ImageUsageFlags::TRANSFER_DST;
            let c_in = gpu.create_image(
                vk::Format::R8_UNORM,
                cw,
                ch,
                ci_usage,
                none,
                ofi,
                true,
                None,
            )?;
            let c_ref = gpu.create_image(
                vk::Format::R8_UNORM,
                cw,
                ch,
                ci_usage,
                none,
                ofi,
                true,
                None,
            )?;
            let mk_cflow = || {
                gpu.create_image(
                    vk::Format::R16G16_S10_5_NV,
                    cfw,
                    cfh,
                    vk::ImageUsageFlags::SAMPLED,
                    vk::ImageCreateFlags::MUTABLE_FORMAT,
                    ofo,
                    true,
                    Some(vk::Format::R16G16_SINT),
                )
            };
            let cof_fwd = mk_cflow()?;
            let cof_bwd = mk_cflow()?;
            let cbuf = shared_dev(
                (2 * pitch * ch) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )?;
            let (mut cf, mut cc) = (vec![], vec![]);
            for _ in 0..RING {
                cf.push(gpu.create_image(f16, cfw, cfh, st_usage, none, None, false, None)?);
                cc.push(gpu.create_image(f16, cfw, cfh, st_usage, none, None, false, None)?);
            }
            let cexport = gpu.create_buffer(
                (cfw * cfh * 16) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
                true,
            )?;
            let session = mk_session(
                cw,
                ch,
                cgb,
                r4.coarse_quality,
                vk::OpticalFlowSessionCreateFlagsNV::BOTH_DIRECTIONS,
                vk::OpticalFlowGridSizeFlagsNV::empty(),
                vk::Format::UNDEFINED,
                &[
                    (vk::OpticalFlowSessionBindingPointNV::INPUT, c_in.view),
                    (vk::OpticalFlowSessionBindingPointNV::REFERENCE, c_ref.view),
                    (
                        vk::OpticalFlowSessionBindingPointNV::FLOW_VECTOR,
                        cof_fwd.view,
                    ),
                    (
                        vk::OpticalFlowSessionBindingPointNV::BACKWARD_FLOW_VECTOR,
                        cof_bwd.view,
                    ),
                ],
            )?;
            Some(CoarseRes {
                scale: sc,
                cw,
                ch,
                pitch,
                cfw,
                cfh,
                session,
                c_in,
                c_ref,
                of_fwd: cof_fwd,
                of_bwd: cof_bwd,
                cbuf,
                flow: cf,
                conf: cc,
                export: cexport,
            })
        } else {
            None
        };
        // hint grid: the finest supported one that is >= the output grid
        let hres = if r4.hints {
            let hg = [1u32, 2, 4, 8]
                .into_iter()
                .filter(|&g| g >= grid && caps.hint_grids.contains(grid_bit(g)))
                .min();
            match hg {
                None => {
                    r4.hints = false;
                    None
                }
                Some(hg) => {
                    let (hw, hh) = (width.div_ceil(hg), height.div_ceil(hg));
                    let img = gpu.create_image(
                        vk::Format::R16G16_S10_5_NV,
                        hw,
                        hh,
                        vk::ImageUsageFlags::TRANSFER_DST,
                        none,
                        Some(vk::OpticalFlowUsageFlagsNV::HINT),
                        true,
                        None,
                    )?;
                    let buf = shared_dev(
                        (hw * hh * 4) as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                    )?;
                    Some((hg, hw, hh, img, buf))
                }
            }
        } else {
            None
        };

        // --- full-resolution optical flow session(s) ---
        let mut flags = vk::OpticalFlowSessionCreateFlagsNV::BOTH_DIRECTIONS;
        if use_cost {
            flags |= vk::OpticalFlowSessionCreateFlagsNV::ENABLE_COST;
        }
        let mut hint_gb = vk::OpticalFlowGridSizeFlagsNV::empty();
        if let Some((hg, ..)) = &hres {
            flags |= vk::OpticalFlowSessionCreateFlagsNV::ENABLE_HINT;
            hint_gb = grid_bit(*hg);
        }
        let mut sessions = vec![];
        let n_sessions = if r4.parity { 2 } else { 1 };
        for si in 0..n_sessions {
            // parity: frame j is uploaded into [g_in, g_ref][j % 2]; session 0 serves even j
            // (INPUT g_ref = frame j-1, REF g_in = frame j), session 1 odd j (INPUT g_in)
            let (inp, rf) = if r4.parity && si == 0 {
                (g_ref.view, g_in.view)
            } else {
                (g_in.view, g_ref.view)
            };
            let mut binds = vec![
                (vk::OpticalFlowSessionBindingPointNV::INPUT, inp),
                (vk::OpticalFlowSessionBindingPointNV::REFERENCE, rf),
                (
                    vk::OpticalFlowSessionBindingPointNV::FLOW_VECTOR,
                    of_fwd.view,
                ),
                (
                    vk::OpticalFlowSessionBindingPointNV::BACKWARD_FLOW_VECTOR,
                    of_bwd.view,
                ),
            ];
            if let Some((a, b)) = &cost {
                binds.push((vk::OpticalFlowSessionBindingPointNV::COST, a.view));
                binds.push((vk::OpticalFlowSessionBindingPointNV::BACKWARD_COST, b.view));
            }
            if let Some((_, _, _, himg, _)) = &hres {
                binds.push((vk::OpticalFlowSessionBindingPointNV::HINT, himg.view));
            }
            sessions.push(mk_session(
                width,
                height,
                gb,
                fc.quality,
                flags,
                hint_gb,
                if use_cost {
                    caps.cost_formats[0]
                } else {
                    vk::Format::UNDEFINED
                },
                &binds,
            )?);
        }

        // --- sampler, shaders, pipelines ---
        let sampler = vkr(
            unsafe {
                dev.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .max_lod(0.0),
                    None,
                )
            },
            "vkCreateSampler",
        )?;
        let conv_mod =
            gpu.shader_module(&shaders::compile("flow_convert", shaders::FLOW_CONVERT)?)?;
        let mask_mod = gpu.shader_module(&shaders::compile("hud", shaders::HUD)?)?;
        let blur_mod = gpu.shader_module(&shaders::compile("blur", shaders::BLUR)?)?;
        let down_mod =
            gpu.shader_module(&shaders::compile("coarse_down", shaders::COARSE_DOWN)?)?;
        let cconv_mod = gpu.shader_module(&shaders::compile(
            "coarse_convert",
            shaders::COARSE_CONVERT,
        )?)?;
        let hint_mod = gpu.shader_module(&shaders::compile("hint_pack", shaders::HINT_PACK)?)?;
        let view_mod =
            gpu.shader_module(&shaders::compile("engine_view", shaders::ENGINE_VIEW)?)?;
        let ref_mod = gpu.shader_module(&shaders::compile("refine", shaders::REFINE)?)?;
        let med_mod =
            gpu.shader_module(&shaders::compile("refine_med", &shaders::refine_med())?)?;
        let lp_mod = gpu.shader_module(&shaders::compile("refine_lp", shaders::REFINE_LP)?)?;
        let cs = vk::ShaderStageFlags::COMPUTE;
        use vk::DescriptorType as Dt;
        let conv_types = [
            Dt::SAMPLED_IMAGE,
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
            Dt::STORAGE_BUFFER,
            Dt::STORAGE_IMAGE,
        ];
        let mut mask_types = vec![Dt::SAMPLER];
        mask_types.extend(std::iter::repeat_n(Dt::SAMPLED_IMAGE, 9));
        mask_types.extend([
            Dt::STORAGE_IMAGE,
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
            Dt::STORAGE_IMAGE,
        ]);
        // [round 5a layers] 16 lay_prev, 17 lay_out, 18 layq (read), 19 layq (write)
        mask_types.extend([
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
        ]);
        // AI Masking: 20 the network's mask
        mask_types.push(Dt::STORAGE_BUFFER);
        let mut blur_types = vec![Dt::SAMPLER];
        blur_types.extend(std::iter::repeat_n(Dt::SAMPLED_IMAGE, 11));
        blur_types.push(Dt::STORAGE_BUFFER);
        // round 4: bindings 13-16 = coarse flow prev/next, coarse conf prev/next (not read by
        // the blur yet; for the picture agent)
        blur_types.extend(std::iter::repeat_n(Dt::SAMPLED_IMAGE, 4));
        // [round 5b long] 17 = accumulators (a 256-byte placeholder until enable_accumulation)
        blur_types.push(Dt::STORAGE_BUFFER);
        // [round 5b speed] 18 = frame-level failure share (main_gfail -> main_y/main_uv)
        blur_types.push(Dt::STORAGE_BUFFER);
        let down_types = [Dt::SAMPLED_IMAGE, Dt::SAMPLED_IMAGE, Dt::STORAGE_BUFFER];
        let hint_types = [Dt::SAMPLED_IMAGE, Dt::STORAGE_BUFFER];
        let mut view_types = vec![Dt::SAMPLER];
        view_types.extend(std::iter::repeat_n(Dt::SAMPLED_IMAGE, 5));
        view_types.push(Dt::STORAGE_BUFFER);
        let mut ref_types = vec![Dt::SAMPLER];
        ref_types.extend(std::iter::repeat_n(Dt::SAMPLED_IMAGE, 7));
        ref_types.extend([Dt::STORAGE_IMAGE, Dt::STORAGE_IMAGE, Dt::SAMPLED_IMAGE]);
        let lp_types = [
            Dt::SAMPLER,
            Dt::SAMPLED_IMAGE,
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
            Dt::STORAGE_IMAGE,
        ];

        let n = RING as u32;
        let all_types: [&[Dt]; 10] = [
            &conv_types[..],
            &mask_types[..],
            &blur_types[..],
            &down_types[..],
            &conv_types[..],
            &hint_types[..],
            &view_types[..],
            &ref_types[..],
            &ref_types[..],
            &lp_types[..],
        ];
        let count = |t: Dt| -> u32 {
            all_types
                .iter()
                .map(|v| v.iter().filter(|&&x| x == t).count() as u32)
                .sum::<u32>()
                * n
        };
        let sizes: Vec<vk::DescriptorPoolSize> = [
            Dt::SAMPLER,
            Dt::SAMPLED_IMAGE,
            Dt::STORAGE_IMAGE,
            Dt::STORAGE_BUFFER,
        ]
        .iter()
        .map(|&t| vk::DescriptorPoolSize {
            ty: t,
            descriptor_count: count(t),
        })
        .collect();
        let dpool = vkr(
            unsafe {
                dev.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(all_types.len() as u32 * n)
                        .pool_sizes(&sizes),
                    None,
                )
            },
            "descriptor pool",
        )?;

        let mk = |types: &[Dt],
                  pc_size: u32,
                  module: vk::ShaderModule,
                  entries: &[&std::ffi::CStr]|
         -> Result<Pipe> {
            let bindings: Vec<_> = types
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(t)
                        .descriptor_count(1)
                        .stage_flags(cs)
                })
                .collect();
            let dsl = vkr(
                unsafe {
                    dev.create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                },
                "dsl",
            )?;
            let l = [dsl];
            let r = [vk::PushConstantRange::default()
                .stage_flags(cs)
                .offset(0)
                .size(pc_size)];
            let pl = vkr(
                unsafe {
                    dev.create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&l)
                            .push_constant_ranges(&r),
                        None,
                    )
                },
                "pipeline layout",
            )?;
            let mut pipes = vec![];
            for e in entries {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(cs)
                    .module(module)
                    .name(e);
                let ci = [vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(pl)];
                let p = unsafe {
                    dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                }
                .map_err(|(_, e2)| Error(format!("vkCreateComputePipelines({e:?}): {e2:?}")))?;
                pipes.push(p[0]);
            }
            let layouts = vec![dsl; RING];
            let sets = vkr(
                unsafe {
                    dev.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(dpool)
                            .set_layouts(&layouts),
                    )
                },
                "alloc sets",
            )?;
            Ok(Pipe {
                dsl,
                pl,
                pipes,
                sets,
            })
        };
        let conv = mk(
            &conv_types,
            std::mem::size_of::<ConvPc>() as u32,
            conv_mod,
            &[c"main"],
        )?;
        let maskp = mk(
            &mask_types,
            std::mem::size_of::<HudPc>() as u32,
            mask_mod,
            &[c"main_q", c"main_near", c"main_state", c"main_ai"],
        )?;
        let blurp = mk(
            &blur_types,
            std::mem::size_of::<BlurPc>() as u32,
            blur_mod,
            &[
                c"main_y",
                c"main_uv",
                c"main_gfail",
                c"main_tile",
                c"main_mix",
            ],
        )?;
        let downp = mk(
            &down_types,
            std::mem::size_of::<DownPc>() as u32,
            down_mod,
            &[c"main"],
        )?;
        let cconvp = mk(
            &conv_types,
            std::mem::size_of::<ConvPc>() as u32,
            cconv_mod,
            &[c"main"],
        )?;
        let hintp = mk(
            &hint_types,
            std::mem::size_of::<HintPc>() as u32,
            hint_mod,
            &[c"main"],
        )?;
        let viewp = mk(
            &view_types,
            std::mem::size_of::<ViewPc>() as u32,
            view_mod,
            &[c"main_y", c"main_uv"],
        )?;
        let refp = mk(
            &ref_types,
            std::mem::size_of::<RefPc>() as u32,
            ref_mod,
            &[c"main"],
        )?;
        let medp = mk(
            &ref_types,
            std::mem::size_of::<RefPc>() as u32,
            med_mod,
            &[c"main"],
        )?;
        let lpp = mk(
            &lp_types,
            std::mem::size_of::<LpPc>() as u32,
            lp_mod,
            &[c"main"],
        )?;

        // --- descriptors ---
        // ring slot k: conv/mask/blur for output frame i with i % RING == k
        let gl = vk::ImageLayout::GENERAL;
        for k in 0..RING {
            let kp = (k + RING - 1) % RING;
            let kn = (k + 1) % RING;
            let img = |v: vk::ImageView| {
                [vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(gl)]
            };
            let smp = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let aib = [vk::DescriptorBufferInfo::default()
                .buffer(ai[k].buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let eb = [vk::DescriptorBufferInfo::default()
                .buffer(export.buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let ob = [vk::DescriptorBufferInfo::default()
                .buffer(out[k].buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let ab = [vk::DescriptorBufferInfo::default()
                .buffer(accb.buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let gb = [vk::DescriptorBufferInfo::default()
                .buffer(gfb.buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            enum D<'a> {
                I([vk::DescriptorImageInfo; 1]),
                S(&'a [vk::DescriptorImageInfo; 1]),
                B(&'a [vk::DescriptorBufferInfo; 1]),
            }
            let write_set = |set: vk::DescriptorSet, types: &[Dt], ds: Vec<D>| {
                let writes: Vec<_> = ds
                    .iter()
                    .enumerate()
                    .map(|(i, d)| {
                        let w = vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(i as u32)
                            .descriptor_type(types[i]);
                        match d {
                            D::I(x) => w.image_info(x),
                            D::S(x) => w.image_info(*x),
                            D::B(x) => w.buffer_info(*x),
                        }
                    })
                    .collect();
                unsafe { dev.update_descriptor_sets(&writes, &[]) };
            };
            write_set(
                conv.sets[k],
                &conv_types,
                vec![
                    D::I(img(of_fwd.alt_view)),
                    D::I(img(of_bwd.alt_view)),
                    D::I(img(flow[k].view)),
                    D::B(&eb),
                    D::I(img(conf[k].view)),
                ],
            );
            write_set(
                maskp.sets[k],
                &mask_types,
                vec![
                    D::S(&smp),
                    D::I(img(y[kp].view)),
                    D::I(img(y[k].view)),
                    D::I(img(y[kn].view)),
                    D::I(img(uv[kp].view)),
                    D::I(img(uv[k].view)),
                    D::I(img(uv[kn].view)),
                    D::I(img(flow[k].view)),
                    D::I(img(flow[kp].view)),
                    D::I(img(mask[(k + 1) % 2].view)),
                    D::I(img(mask[k % 2].view)),
                    D::I(img(mask[2].view)),
                    D::I(img(mask[2].view)),
                    D::I(img(mask[3].view)),
                    D::I(img(mask[3].view)),
                    D::I(img(mask[4].view)),
                    D::I(img(mask[5 + (k + 1) % 2].view)),
                    D::I(img(mask[5 + k % 2].view)),
                    D::I(img(mask[7].view)),
                    D::I(img(mask[7].view)),
                    D::B(&aib),
                ],
            );
            write_set(
                blurp.sets[k],
                &blur_types,
                vec![
                    D::S(&smp),
                    D::I(img(y[kp].view)),
                    D::I(img(uv[kp].view)),
                    D::I(img(y[k].view)),
                    D::I(img(uv[k].view)),
                    D::I(img(y[kn].view)),
                    D::I(img(uv[kn].view)),
                    // round 4 picture: 7-10 = REFINED half-res field of pairs (i-1,i), (i,i+1)
                    D::I(img(rflow[kp].view)),
                    D::I(img(rflow[k].view)),
                    D::I(img(rconf[kp].view)),
                    D::I(img(rconf[k].view)),
                    D::I(img(mask[4].view)),
                    D::B(&ob),
                    // 13-16: low-passed refined field / confidence of the two pairs
                    D::I(img(rlp[kp].view)),
                    D::I(img(rlp[k].view)),
                    D::I(img(rlpc[kp].view)),
                    D::I(img(rlpc[k].view)),
                    D::B(&ab),
                    D::B(&gb),
                ],
            );
            // refine pair (k, k+1): frames y[k], y[kn]; temporal candidate = refined pair k-1
            write_set(
                refp.sets[k],
                &ref_types,
                vec![
                    D::S(&smp),
                    D::I(img(y[k].view)),
                    D::I(img(y[kn].view)),
                    D::I(img(uv[k].view)),
                    D::I(img(uv[kn].view)),
                    D::I(img(flow[k].view)),
                    D::I(img(cres.as_ref().map_or(flow[k].view, |c| c.flow[k].view))),
                    D::I(img(rflow[kp].view)),
                    D::I(img(rraw[2 * k].view)),
                    D::I(img(rraw[2 * k + 1].view)),
                    D::I(img(rconf[kp].view)),
                ],
            );
            // same layout; the two flow inputs are the raw refined fields of this pair
            write_set(
                medp.sets[k],
                &ref_types,
                vec![
                    D::S(&smp),
                    D::I(img(y[k].view)),
                    D::I(img(y[kn].view)),
                    D::I(img(uv[k].view)),
                    D::I(img(uv[kn].view)),
                    D::I(img(rraw[2 * k].view)),
                    D::I(img(rraw[2 * k + 1].view)),
                    D::I(img(rflow[kp].view)),
                    D::I(img(rflow[k].view)),
                    D::I(img(rconf[k].view)),
                    D::I(img(rconf[kp].view)),
                ],
            );
            write_set(
                lpp.sets[k],
                &lp_types,
                vec![
                    D::S(&smp),
                    D::I(img(rflow[k].view)),
                    D::I(img(rconf[k].view)),
                    D::I(img(rlp[k].view)),
                    D::I(img(rlpc[k].view)),
                ],
            );
            write_set(
                viewp.sets[k],
                &view_types,
                vec![
                    D::S(&smp),
                    D::I(img(y[k].view)),
                    D::I(img(flow[k].view)),
                    D::I(img(cres.as_ref().map_or(flow[k].view, |c| c.flow[k].view))),
                    D::I(img(conf[k].view)),
                    D::I(img(cres.as_ref().map_or(conf[k].view, |c| c.conf[k].view))),
                    D::B(&ob),
                ],
            );
            if let Some(c) = &cres {
                let cb_ = [vk::DescriptorBufferInfo::default()
                    .buffer(c.cbuf.buf)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                write_set(
                    downp.sets[k],
                    &down_types,
                    vec![D::I(img(y[kp].view)), D::I(img(y[k].view)), D::B(&cb_)],
                );
                let ce = [vk::DescriptorBufferInfo::default()
                    .buffer(c.export.buf)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                write_set(
                    cconvp.sets[k],
                    &conv_types,
                    vec![
                        D::I(img(c.of_fwd.alt_view)),
                        D::I(img(c.of_bwd.alt_view)),
                        D::I(img(c.flow[k].view)),
                        D::B(&ce),
                        D::I(img(c.conf[k].view)),
                    ],
                );
                if let Some((_, _, _, _, hbuf)) = &hres {
                    let hb = [vk::DescriptorBufferInfo::default()
                        .buffer(hbuf.buf)
                        .offset(0)
                        .range(vk::WHOLE_SIZE)];
                    write_set(
                        hintp.sets[k],
                        &hint_types,
                        vec![D::I(img(c.of_fwd.alt_view)), D::B(&hb)],
                    );
                }
            }
        }

        // --- command buffers, timelines, queries ---
        let mk_pool = |qf: u32| {
            vkr(
                unsafe {
                    dev.create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(qf)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                },
                "vkCreateCommandPool",
            )
        };
        let pool_c = mk_pool(gpu.qf_compute)?;
        let pool_f = mk_pool(gpu.qf_flow)?;
        let alloc = |pool: vk::CommandPool, count: u32| {
            vkr(
                unsafe {
                    dev.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(count),
                    )
                },
                "vkAllocateCommandBuffers",
            )
        };
        // the upload runs on the optical-flow queue (family has TRANSFER), see the header
        // FMB_UPLOAD_ON_COMPUTE=1 restores the old placement (for before/after measurements)
        let upload_on_compute = std::env::var_os("FMB_UPLOAD_ON_COMPUTE").is_some_and(|v| v == "1");
        let cb_upload = alloc(if upload_on_compute { pool_c } else { pool_f }, n)?;
        let cb_post = alloc(pool_c, n + 1)?;
        let cb_conv = alloc(pool_c, n)?;
        let mut cb_flow = alloc(pool_f, n + 1)?;
        let cb_bench = cb_flow.pop().unwrap();
        let tl_up = gpu.create_timeline()?;
        let tl_flow = gpu.create_timeline()?;
        let tl_post = gpu.create_timeline()?;
        let tl_conv = gpu.create_timeline()?;
        let coarse = match cres {
            None => {
                // unused pipelines of the coarse level are destroyed right away
                for p in [&downp, &cconvp] {
                    destroy_pipe(dev, p);
                }
                None
            }
            Some(c) => Some(Coarse {
                scale: c.scale,
                grid: r4.coarse_grid,
                cw: c.cw,
                ch: c.ch,
                pitch: c.pitch,
                cfw: c.cfw,
                cfh: c.cfh,
                session: c.session,
                c_in: c.c_in,
                c_ref: c.c_ref,
                of_fwd: c.of_fwd,
                of_bwd: c.of_bwd,
                cbuf: c.cbuf,
                flow: c.flow,
                conf: c.conf,
                export: c.export,
                down: downp,
                cconv: cconvp,
                cb_down: alloc(pool_c, n)?,
                cb_cflow: alloc(pool_f, n)?,
                tl_cdown: gpu.create_timeline()?,
                tl_cflow: gpu.create_timeline()?,
            }),
        };
        let hint = match hres {
            None => {
                destroy_pipe(dev, &hintp);
                None
            }
            Some((hg, hw, hh, img, buf)) => Some(Hint {
                grid: hg,
                hw,
                hh,
                img,
                buf,
                pipe: hintp,
                cb: alloc(pool_c, n)?,
                tl: gpu.create_timeline()?,
            }),
        };
        let qpool = vkr(
            unsafe {
                dev.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(QPF * n),
                    None,
                )
            },
            "vkCreateQueryPool",
        )?;
        unsafe { dev.reset_query_pool(qpool, 0, QPF * n) };
        let ts_ok = gpu.ts_compute && gpu.ts_flow;

        let mut e = Engine {
            gpu: gpu.clone(),
            width,
            height,
            vis_w,
            vis_h,
            flow_w,
            flow_h,
            grid,
            sessions,
            r4,
            coarse,
            hint,
            viewp,
            rf: Refine {
                rgrid,
                rw,
                rh,
                lw,
                lh,
                pass: refine_pass,
                flow: rflow,
                conf: rconf,
                lp: rlp,
                lpc: rlpc,
                raw: rraw,
                refp,
                medp,
                lpp,
            },
            acc: std::sync::Mutex::new(AccTimes::default()),
            g_in,
            g_ref,
            of_fwd,
            of_bwd,
            cost,
            y,
            uv,
            flow,
            conf,
            mask,
            flick_cap,
            accb,
            gfb,
            acc_floats: 0,
            jobs: None,
            cuts: [false; RING],
            next_cut: false,
            dups: [false; RING],
            next_dup: false,
            fades: [false; RING],
            next_fade: false,
            staging,
            ai,
            out,
            export,
            sampler,
            dpool,
            conv,
            maskp,
            blurp,
            modules: vec![
                conv_mod, mask_mod, blur_mod, down_mod, cconv_mod, hint_mod, view_mod, ref_mod,
                lp_mod, med_mod,
            ],
            pool_c,
            pool_f,
            cb_upload,
            cb_flow,
            cb_post,
            cb_conv,
            cb_bench,
            tl_up,
            tl_flow,
            tl_post,
            tl_conv,
            bench_val: 0,
            qpool,
            ts_ok,
            upload_on_compute,
            prev_post_end: std::sync::atomic::AtomicU64::new(0),
            stats_split: std::env::var_os("FMB_STATS").is_some_and(|v| v == "1"),
            frames_in: 0,
            flushed: false,
            rr_staging: 0,
            exec_flags: if fc.temporal_hints {
                vk::OpticalFlowExecuteFlagsNV::empty()
            } else {
                vk::OpticalFlowExecuteFlagsNV::DISABLE_TEMPORAL_HINTS
            },
            blur,
        };
        e.init_layouts()?;
        Ok(e)
    }

    pub fn cost_enabled(&self) -> bool {
        self.cost.is_some()
    }

    pub fn frame_bytes(&self) -> usize {
        (self.width * self.height * 3 / 2) as usize
    }

    pub fn staging_buf(&self, slot: usize) -> HostBuf {
        HostBuf {
            ptr: self.staging[slot].ptr,
            len: self.frame_bytes(),
        }
    }

    /// Where the network's mask of frame `i` goes (`BlurCfg::ai`), once its last reader is done.
    pub fn ai_vk(&self, i: u64) -> Result<vk::Buffer> {
        if i >= RING as u64 {
            // the push that blurred frame n signals n + 2
            self.gpu.wait_timeline(self.tl_post, i - RING as u64 + 2)?;
        }
        Ok(self.ai[(i % RING as u64) as usize].buf)
    }

    /// the staging slot as a transfer target (for a copy on the GPU instead of `staging_buf`)
    pub fn staging_vk(&self, slot: usize) -> vk::Buffer {
        self.staging[slot].buf
    }

    /// the readback slot as a storage buffer (the picture, then the mask of `BlurCfg::mix`)
    pub fn out_vk(&self, slot: usize) -> vk::Buffer {
        self.out[slot].buf
    }

    pub fn out_buf(&self, slot: usize) -> HostBuf {
        HostBuf {
            ptr: self.out[slot].ptr,
            len: self.frame_bytes(),
        }
    }

    fn all_images(&self) -> Vec<vk::Image> {
        let mut v = vec![
            self.g_in.img,
            self.g_ref.img,
            self.of_fwd.img,
            self.of_bwd.img,
        ];
        if let Some((a, b)) = &self.cost {
            v.push(a.img);
            v.push(b.img);
        }
        for k in 0..RING {
            v.extend([
                self.y[k].img,
                self.uv[k].img,
                self.flow[k].img,
                self.conf[k].img,
            ]);
        }
        v.extend(self.mask.iter().map(|m| m.img));
        v.extend(
            self.rf
                .flow
                .iter()
                .chain(&self.rf.conf)
                .chain(&self.rf.lp)
                .chain(&self.rf.lpc)
                .chain(&self.rf.raw)
                .map(|m| m.img),
        );
        if let Some(c) = &self.coarse {
            v.extend([c.c_in.img, c.c_ref.img, c.of_fwd.img, c.of_bwd.img]);
            v.extend(c.flow.iter().chain(c.conf.iter()).map(|m| m.img));
        }
        if let Some(h) = &self.hint {
            v.push(h.img.img);
        }
        v
    }

    fn begin(&self, cb: vk::CommandBuffer, simultaneous: bool) -> Result<()> {
        let dev = &self.gpu.device;
        vkr(
            unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) },
            "vkResetCommandBuffer",
        )?;
        let flags = if simultaneous {
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        } else {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        };
        vkr(
            unsafe {
                dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(flags))
            },
            "vkBeginCommandBuffer",
        )
    }

    fn end(&self, cb: vk::CommandBuffer) -> Result<()> {
        vkr(
            unsafe { self.gpu.device.end_command_buffer(cb) },
            "vkEndCommandBuffer",
        )
    }

    fn submit(
        &self,
        queue: vk::Queue,
        cb: vk::CommandBuffer,
        waits: &[(vk::Semaphore, u64)],
        signal: (vk::Semaphore, u64),
    ) -> Result<()> {
        let w: Vec<_> = waits
            .iter()
            .filter(|(_, v)| *v > 0)
            .map(|&(s, v)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(s)
                    .value(v)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        let sigs = [vk::SemaphoreSubmitInfo::default()
            .semaphore(signal.0)
            .value(signal.1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let si = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&w)
            .command_buffer_infos(&cbs)
            .signal_semaphore_infos(&sigs);
        vkr(
            unsafe {
                self.gpu
                    .device
                    .queue_submit2(queue, &[si], vk::Fence::null())
            },
            "vkQueueSubmit2",
        )
    }

    fn init_layouts(&mut self) -> Result<()> {
        let cb = self.cb_post[RING];
        self.begin(cb, false)?;
        let bars: Vec<_> = self
            .all_images()
            .into_iter()
            .map(|img| {
                image_barrier(
                    img,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    vk::ImageLayout::UNDEFINED,
                )
            })
            .collect();
        let dev = &self.gpu.device;
        unsafe {
            dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&bars),
            );
            // mask state starts at zero
            let zero = vk::ClearColorValue { float32: [0.0; 4] };
            for m in &self.mask {
                dev.cmd_clear_color_image(
                    cb,
                    m.img,
                    vk::ImageLayout::GENERAL,
                    &zero,
                    &[crate::gpu::color_range()],
                );
            }
        }
        self.end(cb)?;
        // use a throwaway timeline value on tl_up: 0 -> u64::MAX is not allowed, so wait idle
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let si = vk::SubmitInfo2::default().command_buffer_infos(&cbs);
        vkr(
            unsafe {
                self.gpu
                    .device
                    .queue_submit2(self.gpu.q_compute, &[si], vk::Fence::null())
            },
            "vkQueueSubmit2(init)",
        )?;
        vkr(
            unsafe { self.gpu.device.queue_wait_idle(self.gpu.q_compute) },
            "vkQueueWaitIdle",
        )
    }

    pub fn frames_in(&self) -> u64 {
        self.frames_in
    }

    /// Output frame index the next push will produce (if any)
    pub fn next_output_index(&self) -> Option<u64> {
        if self.frames_in == 0 || self.flushed {
            None
        } else {
            Some(self.frames_in - 1)
        }
    }

    pub fn up_done(&self) -> Result<u64> {
        vkr(
            unsafe { self.gpu.device.get_semaphore_counter_value(self.tl_up) },
            "vkGetSemaphoreCounterValue",
        )
    }
    pub fn post_done(&self) -> Result<u64> {
        vkr(
            unsafe { self.gpu.device.get_semaphore_counter_value(self.tl_post) },
            "vkGetSemaphoreCounterValue",
        )
    }
    pub fn wait_up(&self, v: u64) -> Result<()> {
        self.gpu.wait_timeline(self.tl_up, v)
    }

    /// [round 5b speed] the per-pass split queries of P when the mask does not run
    fn ts_mask_skipped(&self, cb: vk::CommandBuffer, push: u64) {
        for k in 14..17 {
            self.ts(cb, push, k);
        }
    }

    fn ts(&self, cb: vk::CommandBuffer, push: u64, k: u32) {
        if self.ts_ok {
            let q = QPF * (push % RING as u64) as u32 + k;
            unsafe {
                self.gpu.device.cmd_write_timestamp2(
                    cb,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    self.qpool,
                    q,
                )
            };
        }
    }

    /// Convenience for tools: copy `data` into the next staging slot (waiting for it) and push.
    pub fn push_bytes(&mut self, data: Option<&[u8]>, opts: SubmitOpts) -> Result<Option<Ticket>> {
        match data {
            None => Ok(self.push(None, opts)?.ticket),
            Some(d) => {
                let slot = self.rr_staging;
                self.rr_staging = (slot + 1) % NST;
                // slot was last used by push frames_in - NST
                if self.frames_in >= NST as u64 {
                    self.wait_up(self.frames_in - NST as u64 + 1)?;
                }
                let n = self.frame_bytes();
                if d.len() < n {
                    return Err(Error(format!("short frame: {} < {n}", d.len())));
                }
                unsafe { self.staging_buf(slot).as_mut().copy_from_slice(&d[..n]) };
                Ok(self.push(Some(slot), opts)?.ticket)
            }
        }
    }

    /// Feed the next source frame from staging slot `slot` (`Some`), or flush the last output
    /// (`None`). The caller guarantees that the readback slot of the produced output
    /// (`next_output_index() % RING`) is no longer being read.
    pub fn push(&mut self, slot: Option<usize>, opts: SubmitOpts) -> Result<Pushed> {
        let dev = self.gpu.device.clone();
        let Some(slot) = slot else {
            // [round 5b long] jobs replace the BlurCfg blur
            let jobs = self.jobs.take();
            let want = jobs.as_ref().map_or(opts.blur, |v| !v.is_empty());
            if self.frames_in == 0 || self.flushed || !want {
                return Ok(Pushed {
                    up_value: 0,
                    ticket: None,
                });
            }
            let has_output = jobs
                .as_ref()
                .is_none_or(|v| v.iter().any(|b| b.has_final()));
            self.flushed = true;
            let j = self.frames_in; // virtual push index
            let i = j - 1;
            let hp = i > 0 && self.pair_ok(i);
            self.host_gate(j)?;
            let cb = self.cb_post[RING];
            self.begin(cb, false)?;
            self.ts(cb, j, 4);
            if self.r4.view != 0 {
                self.record_view(cb, i);
            } else if let Some(jobs) = &jobs {
                self.record_mask(cb, i, hp, false, None);
                for b in jobs {
                    self.record_blur_job(cb, i, hp, false, b);
                }
            } else {
                self.record_mask(cb, i, hp, false, None);
                self.record_blur(cb, i, hp, false);
            }
            self.record_host_barrier(cb);
            self.ts(cb, j, 5);
            self.end(cb)?;
            // [round 4 fix] also wait for the last upload (U_{j-1} signals up = j): with a one-frame
            // input nothing else orders this blur after U_0, which runs on the optical-flow queue
            self.submit(
                self.gpu.q_compute,
                cb,
                &[(self.tl_post, j), (self.tl_up, j)],
                (self.tl_post, j + 1),
            )?;
            let t = Ticket {
                value: j + 1,
                out_slot: (i as usize) % RING,
                frame_index: i,
                push_index: j,
                has_output,
                has_upload: false,
            };
            return Ok(Pushed {
                up_value: 0,
                ticket: Some(t),
            });
        };
        let j = self.frames_in;
        self.frames_in += 1;
        let k = (j as usize) % RING;
        // [r5d] a scene cut between j-1 and j ends the exposure on both sides, like a clip end
        self.cuts[k] = std::mem::take(&mut self.next_cut);
        self.dups[k] = std::mem::take(&mut self.next_dup);
        self.fades[k] = std::mem::take(&mut self.next_fade);
        let hn = self.pair_ok(j);
        let hp = j >= 2 && self.pair_ok(j - 1);
        self.host_gate(j)?;
        let st_buf = self.staging[slot].buf;

        // --- U_j: upload (optical-flow queue, so it does not queue behind the blur) ---
        let cb = self.cb_upload[k];
        self.begin(cb, false)?;
        self.ts(cb, j, 0);
        let (w, h) = (self.width, self.height);
        let sub = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let gl = vk::ImageLayout::GENERAL;
        // parity (round 4): frame j goes into [g_in, g_ref][j % 2] and the session of that
        // parity reads it; otherwise g_ref -> g_in copy, then frame j into g_ref
        let g_dst = if self.r4.parity && j.is_multiple_of(2) {
            self.g_in.img
        } else {
            self.g_ref.img
        };
        unsafe {
            if j > 0 && !self.r4.parity {
                let r = [vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })];
                dev.cmd_copy_image(cb, self.g_ref.img, gl, self.g_in.img, gl, &r);
                // g_ref was just read by the copy; finish it before overwriting g_ref
                let bar = [image_barrier(
                    self.g_ref.img,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    gl,
                )];
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&bar),
                );
            }
            let ry = [vk::BufferImageCopy::default()
                .image_subresource(sub)
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                })];
            let ruv = [vk::BufferImageCopy::default()
                .buffer_offset((w * h) as u64)
                .image_subresource(sub)
                .image_extent(vk::Extent3D {
                    width: w / 2,
                    height: h / 2,
                    depth: 1,
                })];
            dev.cmd_copy_buffer_to_image(cb, st_buf, g_dst, gl, &ry);
            dev.cmd_copy_buffer_to_image(cb, st_buf, self.y[k].img, gl, &ry);
            dev.cmd_copy_buffer_to_image(cb, st_buf, self.uv[k].img, gl, &ruv);
        }
        self.ts(cb, j, 1);
        self.end(cb)?;
        let q_up = if self.upload_on_compute {
            self.gpu.q_compute
        } else {
            self.gpu.q_flow
        };
        // ring slot k was last read by the blur of frame j+1-RING (frames j-RING..j+2-RING),
        // i.e. P_{j+2-RING}, which signals post = j+3-RING
        self.submit(
            q_up,
            cb,
            &[
                (self.tl_flow, j),
                (self.tl_post, (j + 3).saturating_sub(RING as u64)),
            ],
            (self.tl_up, j + 1),
        )?;
        let up_value = j + 1;
        if j == 0 {
            // nothing to compute for the first frame: advance flow/post (and the round-4
            // timelines) by hand
            let mut sems = vec![self.tl_flow, self.tl_post, self.tl_conv];
            if let Some(c) = &self.coarse {
                sems.extend([c.tl_cdown, c.tl_cflow]);
            }
            if let Some(h) = &self.hint {
                sems.push(h.tl);
            }
            for s in sems {
                let si = vk::SemaphoreSignalInfo::default().semaphore(s).value(1);
                vkr(unsafe { dev.signal_semaphore(&si) }, "vkSignalSemaphore")?;
            }
            return Ok(Pushed {
                up_value,
                ticket: None,
            });
        }

        // --- round 4, D_j (aux compute queue): downscale frames j-1 and j into cbuf ---
        //   waits up >= j+1 (y[k] uploaded), cflow >= j (CF_{j-1} done copying cbuf)
        if let Some(c) = &self.coarse {
            let cb = c.cb_down[k];
            self.begin(cb, false)?;
            self.ts(cb, j, 8);
            let pc = DownPc {
                width: self.width,
                height: self.height,
                cw: c.cw,
                ch: c.ch,
                scale: c.scale,
                pitch: c.pitch,
                pad0: 0,
                pad1: 0,
            };
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, c.down.pipes[0]);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    c.down.pl,
                    0,
                    &[c.down.sets[k]],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    c.down.pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&pc),
                );
                dev.cmd_dispatch(cb, (c.pitch / 4).div_ceil(16), c.ch.div_ceil(16), 2);
            }
            self.ts(cb, j, 9);
            self.end(cb)?;
            self.submit(
                self.gpu.q_aux,
                cb,
                &[(self.tl_up, j + 1), (c.tl_cflow, j)],
                (c.tl_cdown, j + 1),
            )?;
        }
        // with hints the coarse flow must run before the full-res flow; without, after it
        // (so the downscale overlaps the full-res flow instead of stalling the flow queue)
        if let (Some(c), Some(h)) = (&self.coarse, &self.hint) {
            self.submit_coarse_flow(j, k)?;
            // --- H_j (aux queue): coarse fwd -> packed S10.5 hints; waits cflow >= j+1 ---
            let cb = h.cb[k];
            self.begin(cb, false)?;
            let pc = HintPc {
                hw: h.hw,
                hh: h.hh,
                cfw: c.cfw,
                cfh: c.cfh,
                hgrid: h.grid as f32,
                ctexel: (c.scale * c.grid) as f32,
                scale: c.scale as f32,
                pad0: 0,
            };
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, h.pipe.pipes[0]);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    h.pipe.pl,
                    0,
                    &[h.pipe.sets[k]],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    h.pipe.pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&pc),
                );
                dev.cmd_dispatch(cb, h.hw.div_ceil(16), h.hh.div_ceil(16), 1);
            }
            self.end(cb)?;
            self.submit(self.gpu.q_aux, cb, &[(c.tl_cflow, j + 1)], (h.tl, j + 1))?;
        }

        // --- F_j: optical flow of pair (j-1, j) (flow queue) ---
        let cb = self.cb_flow[k];
        self.begin(cb, false)?;
        self.ts(cb, j, 2);
        if let Some(h) = &self.hint {
            // hbuf -> HINT image (the previous execute read it: barrier first)
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let bar = [image_barrier(h.img.img, all, rw, all, rw, gl)];
            let r = [vk::BufferImageCopy::default()
                .image_subresource(sub)
                .image_extent(vk::Extent3D {
                    width: h.hw,
                    height: h.hh,
                    depth: 1,
                })];
            unsafe {
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&bar),
                );
                dev.cmd_copy_buffer_to_image(cb, h.buf.buf, h.img.img, gl, &r);
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&bar),
                );
            }
        }
        let info = vk::OpticalFlowExecuteInfoNV::default().flags(self.exec_flags);
        let session = self.sessions[if self.r4.parity { (j % 2) as usize } else { 0 }];
        unsafe { (self.gpu.of.fp().cmd_optical_flow_execute_nv)(cb, session, &info) };
        self.ts(cb, j, 3);
        self.end(cb)?;
        let mut waits = vec![(self.tl_up, j + 1), (self.tl_conv, j)];
        if let Some(h) = &self.hint {
            waits.push((h.tl, j + 1));
        }
        self.submit(self.gpu.q_flow, cb, &waits, (self.tl_flow, j + 1))?;
        if self.coarse.is_some() && self.hint.is_none() {
            self.submit_coarse_flow(j, k)?;
        }

        // --- C_j: convert pair (j-1, j) out of of_fwd/of_bwd (compute queue). Separate submit so
        // the flow of the next pair only waits for this, not for the blur. ---
        let i = j - 1;
        let cb = self.cb_conv[k];
        self.begin(cb, false)?;
        self.ts(cb, j, 10);
        self.record_convert(cb, (i as usize) % RING, opts.export_flow, i, Some(j));
        self.ts(cb, j, 13);
        self.end(cb)?;
        let mut waits = vec![(self.tl_flow, j + 1), (self.tl_post, j)];
        if let Some(c) = &self.coarse {
            waits.push((c.tl_cflow, j + 1));
        }
        self.submit(self.gpu.q_compute, cb, &waits, (self.tl_conv, j + 1))?;

        // --- P_j: mask + blur output frame j-1 (compute queue) ---
        let cb = self.cb_post[k];
        self.begin(cb, false)?;
        self.ts(cb, j, 4);
        // [round 5b long] jobs (set_jobs) replace the BlurCfg blur of this push
        let jobs = self.jobs.take();
        let blur = jobs.as_ref().map_or(opts.blur, |v| !v.is_empty());
        let has_output = jobs
            .as_ref()
            .map_or(opts.blur, |v| v.iter().any(|b| b.has_final()));
        if has_output && self.r4.view != 0 {
            self.ts_mask_skipped(cb, j);
            self.record_view(cb, i);
        } else if let Some(jobs) = &jobs {
            if blur || opts.hud_update {
                self.record_mask(cb, i, hp, hn, Some(j));
            } else {
                self.ts_mask_skipped(cb, j);
            }
            for b in jobs {
                self.record_blur_job(cb, i, hp, hn, b);
            }
        } else {
            if opts.blur || opts.hud_update {
                self.record_mask(cb, i, hp, hn, Some(j));
            } else {
                self.ts_mask_skipped(cb, j);
            }
            if opts.blur {
                self.record_blur(cb, i, hp, hn);
            }
        }
        self.record_host_barrier(cb);
        self.ts(cb, j, 5);
        self.end(cb)?;
        self.submit(
            self.gpu.q_compute,
            cb,
            &[(self.tl_conv, j + 1), (self.tl_post, j)],
            (self.tl_post, j + 1),
        )?;
        let t = Ticket {
            value: j + 1,
            out_slot: (i as usize) % RING,
            frame_index: i,
            push_index: j,
            has_output,
            has_upload: true,
        };
        Ok(Pushed {
            up_value,
            ticket: Some(t),
        })
    }

    /// CF_j (optical-flow queue): copy the packed planes into the coarse session's images and
    /// run the coarse flow. Waits cdown >= j+1 (D_j wrote cbuf), conv >= j (C_{j-1} done
    /// reading the coarse flow outputs); signals cflow = j+1.
    fn submit_coarse_flow(&self, j: u64, k: usize) -> Result<()> {
        let c = self.coarse.as_ref().unwrap();
        let dev = &self.gpu.device;
        let cb = c.cb_cflow[k];
        self.begin(cb, false)?;
        self.ts(cb, j, 6);
        let gl = vk::ImageLayout::GENERAL;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let bars = [
            image_barrier(c.c_in.img, all, rw, all, rw, gl),
            image_barrier(c.c_ref.img, all, rw, all, rw, gl),
        ];
        let sub = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let ext = vk::Extent3D {
            width: c.cw,
            height: c.ch,
            depth: 1,
        };
        let r0 = [vk::BufferImageCopy::default()
            .buffer_row_length(c.pitch)
            .image_subresource(sub)
            .image_extent(ext)];
        let r1 = [vk::BufferImageCopy::default()
            .buffer_offset((c.pitch * c.ch) as u64)
            .buffer_row_length(c.pitch)
            .image_subresource(sub)
            .image_extent(ext)];
        unsafe {
            dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&bars),
            );
            dev.cmd_copy_buffer_to_image(cb, c.cbuf.buf, c.c_in.img, gl, &r0);
            dev.cmd_copy_buffer_to_image(cb, c.cbuf.buf, c.c_ref.img, gl, &r1);
            dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&bars),
            );
            let info = vk::OpticalFlowExecuteInfoNV::default();
            (self.gpu.of.fp().cmd_optical_flow_execute_nv)(cb, c.session, &info);
        }
        self.ts(cb, j, 7);
        self.end(cb)?;
        self.submit(
            self.gpu.q_flow,
            cb,
            &[(c.tl_cdown, j + 1), (self.tl_conv, j)],
            (c.tl_cflow, j + 1),
        )
    }

    /// Engine debug views 5 (coarse) / 6 (hint-diff) for output frame i (pair (i, i+1)).
    fn record_view(&self, cb: vk::CommandBuffer, i: u64) {
        let dev = &self.gpu.device;
        let k = (i as usize) % RING;
        let cext = match &self.coarse {
            Some(c) => [
                (c.cfw * c.scale * c.grid) as f32,
                (c.cfh * c.scale * c.grid) as f32,
            ],
            None => [
                (self.flow_w * self.grid) as f32,
                (self.flow_h * self.grid) as f32,
            ],
        };
        let pc = ViewPc {
            width: self.width,
            height: self.height,
            mode: self.r4.view,
            pad0: 0,
            lext: [
                (self.flow_w * self.grid) as f32,
                (self.flow_h * self.grid) as f32,
            ],
            cext,
        };
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.viewp.pl,
                0,
                &[self.viewp.sets[k]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                self.viewp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.viewp.pipes[0]);
            dev.cmd_dispatch(
                cb,
                (self.width / 4).div_ceil(16),
                self.height.div_ceil(16),
                1,
            );
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.viewp.pipes[1]);
            dev.cmd_dispatch(
                cb,
                (self.width / 4).div_ceil(16),
                (self.height / 2).div_ceil(16),
                1,
            );
        }
    }

    /// Before reusing command buffers / query slots of push j: push j-RING must be complete.
    fn host_gate(&self, j: u64) -> Result<()> {
        if j >= RING as u64 {
            // P_{j-RING} signalled post = j-RING+1 (and it waited for U/F of that push)
            self.gpu.wait_timeline(self.tl_post, j - RING as u64 + 1)?;
        }
        if self.ts_ok {
            unsafe {
                self.gpu
                    .device
                    .reset_query_pool(self.qpool, QPF * (j % RING as u64) as u32, QPF)
            };
        }
        Ok(())
    }

    /// Convert pair (i, i+1) (`flow_slot` = i % RING), then (round 4 picture) refine it and
    /// low-pass the refined field.
    fn record_convert(
        &self,
        cb: vk::CommandBuffer,
        flow_slot: usize,
        export: bool,
        i: u64,
        tsj: Option<u64>,
    ) {
        let dev = &self.gpu.device;
        let pc = ConvPc {
            flow_w: self.flow_w,
            flow_h: self.flow_h,
            flags: export as u32,
            grid: self.grid,
            width: self.vis_w,
            height: self.vis_h,
            pad0: 0,
            pad1: 0,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.conv.pipes[0]);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.conv.pl,
                0,
                &[self.conv.sets[flow_slot]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                self.conv.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            dev.cmd_dispatch(cb, self.flow_w.div_ceil(16), self.flow_h.div_ceil(16), 1);
            if let Some(c) = &self.coarse {
                let pc = ConvPc {
                    flow_w: c.cfw,
                    flow_h: c.cfh,
                    flags: export as u32,
                    grid: c.grid,
                    width: c.cw,
                    height: c.ch,
                    pad0: c.scale,
                    pad1: 0,
                };
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, c.cconv.pipes[0]);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    c.cconv.pl,
                    0,
                    &[c.cconv.sets[flow_slot]],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    c.cconv.pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&pc),
                );
                dev.cmd_dispatch(cb, c.cfw.div_ceil(16), c.cfh.div_ceil(16), 1);
            }
        }
        self.compute_barrier(cb);
        if let Some(j) = tsj {
            self.ts(cb, j, 11);
        }
        let rf = &self.rf;
        let cext = match &self.coarse {
            Some(c) => [
                (c.cfw * c.scale * c.grid) as f32,
                (c.cfh * c.scale * c.grid) as f32,
            ],
            None => [
                (self.flow_w * self.grid) as f32,
                (self.flow_h * self.grid) as f32,
            ],
        };
        let pass = rf.pass || self.fades[(i as usize + 1) % RING];
        let flags = ((i >= 1 && !self.cuts[(i as usize) % RING]) as u32) | ((pass as u32) << 2);
        let rpc = RefPc {
            width: self.width,
            height: self.height,
            vis_w: self.vis_w,
            vis_h: self.vis_h,
            rw: rf.rw,
            rh: rf.rh,
            flow_w: self.flow_w,
            flow_h: self.flow_h,
            grid: self.grid as f32,
            flags,
            cext,
            rgrid: rf.rgrid as f32,
            pad0: 0,
        };
        let lpc = LpPc {
            rw: rf.rw,
            rh: rf.rh,
            lw: rf.lw,
            lh: rf.lh,
            rgrid: rf.rgrid as f32,
            pad: [0; 3],
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, rf.refp.pipes[0]);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                rf.refp.pl,
                0,
                &[rf.refp.sets[flow_slot]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                rf.refp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&rpc),
            );
            dev.cmd_dispatch(cb, rf.rw.div_ceil(16), rf.rh.div_ceil(16), 1);
        }
        self.compute_barrier(cb);
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, rf.medp.pipes[0]);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                rf.medp.pl,
                0,
                &[rf.medp.sets[flow_slot]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                rf.medp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&rpc),
            );
            dev.cmd_dispatch(cb, rf.rw.div_ceil(16), rf.rh.div_ceil(16), 1);
        }
        self.compute_barrier(cb);
        if let Some(j) = tsj {
            self.ts(cb, j, 12);
        }
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, rf.lpp.pipes[0]);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                rf.lpp.pl,
                0,
                &[rf.lpp.sets[flow_slot]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                rf.lpp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&lpc),
            );
            dev.cmd_dispatch(cb, rf.lw.div_ceil(8), rf.lh.div_ceil(8), 1);
        }
        self.compute_barrier(cb);
    }

    fn compute_barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    /// HUD v2: q + near from the state before frame i (1/4 res), then the state update and the
    /// matte of frame i (full res).
    fn record_mask(
        &self,
        cb: vk::CommandBuffer,
        i: u64,
        has_prev: bool,
        has_next: bool,
        tsj: Option<u64>,
    ) {
        let dev = &self.gpu.device;
        let k = (i as usize) % RING;
        let reset = i == 0 || self.cuts[k];
        let flags = (reset as u32) | ((has_next as u32) << 1) | ((has_prev as u32) << 2);
        let (qw, qh) = (self.width.div_ceil(4), self.height.div_ceil(4));
        let pc = HudPc {
            width: self.width,
            height: self.height,
            qw,
            qh,
            flow_w: self.flow_w,
            flow_h: self.flow_h,
            flags,
            pad0: 0,
            grid: self.grid as f32,
            sens: self.blur.hud_sensitivity,
            shutter: self.blur.shutter,
            pad1: 0.0,
        };
        if let Some([w, lines, used]) = self.blur.ai {
            // (nothing of the search is needed, and nothing is remembered from frame to frame)
            let pc = HudPc {
                pad0: w | (lines << 16),
                pad1: used as f32,
                grid: self.vis_w as f32,
                sens: self.vis_h as f32,
                ..pc
            };
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.maskp.pl,
                    0,
                    &[self.maskp.sets[k]],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    self.maskp.pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&pc),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.maskp.pipes[3]);
                dev.cmd_dispatch(cb, self.width.div_ceil(16), self.height.div_ceil(16), 1);
            }
            self.compute_barrier(cb);
            if let Some(j) = tsj {
                self.ts_mask_skipped(cb, j);
            }
            return;
        }
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.maskp.pl,
                0,
                &[self.maskp.sets[k]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                self.maskp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.maskp.pipes[0]);
            dev.cmd_dispatch(cb, qw.div_ceil(16), qh.div_ceil(16), 1);
        }
        self.compute_barrier(cb);
        if let Some(j) = tsj {
            self.ts(cb, j, 14);
        }
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.maskp.pipes[1]);
            dev.cmd_dispatch(cb, qw.div_ceil(16), qh.div_ceil(16), 1);
        }
        self.compute_barrier(cb);
        if let Some(j) = tsj {
            self.ts(cb, j, 15);
        }
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.maskp.pipes[2]);
            dev.cmd_dispatch(cb, self.width.div_ceil(16), self.height.div_ceil(16), 1);
        }
        self.compute_barrier(cb);
        if let Some(j) = tsj {
            self.ts(cb, j, 16);
        }
    }

    fn record_blur(&self, cb: vk::CommandBuffer, i: u64, has_prev: bool, has_next: bool) {
        let dev = &self.gpu.device;
        let k = (i as usize) % RING;
        let b = &self.blur;
        let flags = (has_prev as u32)
            | ((has_next as u32) << 1)
            | ((b.jitter as u32) << 2)
            | ((b.hud as u32) << 3)
            | ((b.linear_light as u32) << 4)
            | ((b.debug_mode & 255) << 8)
            | ((b.weighting & 255) << 16);
        let pc = BlurPc {
            width: self.width,
            height: self.height,
            vis_w: self.vis_w,
            vis_h: self.vis_h,
            // round 4 picture: the blur reads the refined half-res field (grid 2)
            flow_w: self.rf.rw,
            flow_h: self.rf.rh,
            grid: self.rf.rgrid as f32,
            shutter: b.shutter,
            max_samples: b.max_samples.max(1),
            flags,
            spacing: b.spacing.max(0.25),
            guard: b.guard,
            frame: i as u32,
            lp_w: self.rf.lw,
            lp_h: self.rf.lh,
            flick_cap: self.flick_cap,
            wt0: 0.0,
            wt1: 0.0,
            xoff: 0.0,
            xscale: 0.0,
            acc: [AccPc::default(); 2],
        };
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.blurp.pl,
                0,
                &[self.blurp.sets[k]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                self.blurp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            // [round 5b speed] frame-level failure share once, then the blur reads it
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[2]);
            dev.cmd_dispatch(cb, 1, 1, 1);
            // [round 5b speed] matte tile map (skips matte fetches that cannot change a weight)
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[3]);
            dev.cmd_dispatch(cb, self.rf.lw.div_ceil(8), self.rf.lh.div_ceil(8), 1);
        }
        self.compute_barrier(cb);
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[0]);
            dev.cmd_dispatch(
                cb,
                (self.width / 4).div_ceil(16),
                self.height.div_ceil(16),
                1,
            );
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[1]);
            dev.cmd_dispatch(
                cb,
                (self.width / 4).div_ceil(16),
                (self.height / 2).div_ceil(16),
                1,
            );
            if b.mix {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[4]);
                let (mw, mh) = (self.width / 4, self.height / 4);
                dev.cmd_dispatch(cb, mw.div_ceil(4).div_ceil(8), mh.div_ceil(8), 1);
            }
        }
    }

    /// [round 5b long] one blur job of frame i (tile window + accumulation, see `BlurJob`),
    /// followed by a compute barrier (the next job may read the accumulator it wrote).
    fn record_blur_job(
        &self,
        cb: vk::CommandBuffer,
        i: u64,
        has_prev: bool,
        has_next: bool,
        job: &BlurJob,
    ) {
        let dev = &self.gpu.device;
        let k = (i as usize) % RING;
        let b = &self.blur;
        let flags = (has_prev as u32)
            | ((has_next as u32) << 1)
            | ((b.jitter as u32) << 2)
            | ((b.hud as u32) << 3)
            | ((b.linear_light as u32) << 4)
            | F_WIN
            | F_ACC
            | if job.accumulate_only { F_ACC_ONLY } else { 0 }
            | ((b.debug_mode & 255) << 8)
            | ((b.weighting & 255) << 16);
        // the target that finalizes goes first (it reads the accumulator before any store)
        let mut tg = job.targets;
        if tg[1].is_some_and(|t| t.last) {
            tg.swap(0, 1);
        }
        let mut acc = [AccPc::default(); 2];
        for (a, t) in acc.iter_mut().zip(tg.iter()) {
            if let Some(t) = t {
                *a = AccPc {
                    off: t.acc.min(1) * self.acc_floats,
                    w: t.weight,
                    flags: 1
                        | ((t.first as u32) << 1)
                        | ((t.last as u32) << 2)
                        // [round 5b fix] bits 8-9: HUD centre frame code (1 = c-1, 3 = c+1)
                        | if job.accumulate_only || t.centre == 0 {
                            0
                        } else {
                            ((t.centre.clamp(-1, 1) + 2) as u32) << 8
                        },
                    inv: t.inv_total,
                };
            }
        }
        let pc = BlurPc {
            width: self.width,
            height: self.height,
            vis_w: self.vis_w,
            vis_h: self.vis_h,
            flow_w: self.rf.rw,
            flow_h: self.rf.rh,
            grid: self.rf.rgrid as f32,
            // the static-overlay guard scales with the displacement over this tile's window
            shutter: job.t1 - job.t0,
            max_samples: b.max_samples.max(1),
            flags,
            spacing: b.spacing.max(0.25),
            guard: b.guard,
            frame: i as u32,
            lp_w: self.rf.lw,
            lp_h: self.rf.lh,
            flick_cap: self.flick_cap,
            wt0: job.t0,
            wt1: job.t1,
            xoff: job.xoff,
            xscale: job.xscale,
            acc,
        };
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.blurp.pl,
                0,
                &[self.blurp.sets[k]],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                self.blurp.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            // [round 5b speed] frame-level failure share once, then the blur reads it
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[2]);
            dev.cmd_dispatch(cb, 1, 1, 1);
            // [round 5b speed] matte tile map (skips matte fetches that cannot change a weight)
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[3]);
            dev.cmd_dispatch(cb, self.rf.lw.div_ceil(8), self.rf.lh.div_ceil(8), 1);
        }
        self.compute_barrier(cb);
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[0]);
            dev.cmd_dispatch(
                cb,
                (self.width / 4).div_ceil(16),
                self.height.div_ceil(16),
                1,
            );
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[1]);
            dev.cmd_dispatch(
                cb,
                (self.width / 4).div_ceil(16),
                (self.height / 2).div_ceil(16),
                1,
            );
            if b.mix {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.blurp.pipes[4]);
                let (mw, mh) = (self.width / 4, self.height / 4);
                dev.cmd_dispatch(cb, mw.div_ceil(4).div_ceil(8), mh.div_ceil(8), 1);
            }
        }
        self.compute_barrier(cb);
    }

    /// [round 5b long] allocate the two f32 accumulators (2 x width x height x 1.5 floats) that
    /// blur jobs with targets need. Call before the first push.
    pub fn enable_accumulation(&mut self) -> Result<()> {
        if self.acc_floats != 0 {
            return Ok(());
        }
        if self.frames_in != 0 {
            return Err(Error(
                "enable_accumulation must be called before the first push".into(),
            ));
        }
        let floats = self.width * self.height * 3 / 2;
        let nb = self.gpu.create_buffer(
            2 * floats as u64 * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
            false,
        )?;
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(nb.buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes: Vec<_> = self
            .blurp
            .sets
            .iter()
            .map(|&set| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(17)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)
            })
            .collect();
        // no push has been submitted yet, so no set is in use
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        let old = std::mem::replace(&mut self.accb, nb);
        self.gpu.destroy_buffer(&old);
        self.acc_floats = floats;
        Ok(())
    }

    /// [r5d] The next pushed source frame starts a new scene: no blur, flow or HUD evidence
    /// crosses the boundary before it (both sides are treated like a clip end).
    pub fn mark_cut(&mut self) {
        self.next_cut = true;
    }

    /// [r6] The next pushed source frame is a copy of the one before it (a game running below
    /// the recording rate). Nothing moves between the two, so blurring over that pair would leave
    /// a sharp copy inside the streak: the exposure skips it and uses the frame's other side,
    /// which carries the whole motion.
    pub fn mark_repeat(&mut self) {
        self.next_dup = true;
    }

    /// [r9] The next pushed source frame is brighter or darker as a whole than the one before it
    /// (fade). REFINE compares brightness and would pick wrong vectors everywhere; the optical
    /// flow hardware copes with it, so this pair keeps its vectors as they are.
    pub fn mark_fade(&mut self) {
        self.next_fade = true;
    }

    /// [r11] What lies around source frame c = `next_output_index()`, for `TilePlan::jobs`. Call
    /// it after the marks for the next push. `last`: that push is the flush.
    pub fn sides(&self, c: u64, last: bool) -> Sides {
        Sides {
            last,
            prev_ok: c > 0 && self.pair_ok(c),
            next_ok: !last && !self.next_cut && !self.next_dup,
            next_cut: !last && self.next_cut,
        }
    }

    /// may the exposure run over the pair (j-1, j)?
    fn pair_ok(&self, j: u64) -> bool {
        let k = (j as usize) % RING;
        !self.cuts[k] && !self.dups[k]
    }

    /// [round 5b long] blur jobs for the frame the NEXT push processes (frame
    /// `next_output_index()`); they replace the BlurCfg blur of that push (`SubmitOpts::blur`
    /// is then ignored; the HUD mask runs when there is at least one job or
    /// `SubmitOpts::hud_update`). An empty list = no blur. The push has an output (readback
    /// slot `frame % RING`) when a job has a `last` target.
    pub fn set_jobs(&mut self, jobs: Vec<BlurJob>) -> Result<()> {
        if jobs.len() > 8 {
            return Err(Error(format!(
                "{} blur jobs for one frame (at most 8)",
                jobs.len()
            )));
        }
        let mut finals = 0;
        for j in &jobs {
            if !(j.t0 <= 0.0 && j.t1 >= 0.0 && j.t0 >= -1.0 && j.t1 <= 1.0) {
                return Err(Error(format!(
                    "blur job window [{}, {}] outside [-1, 1] or not around 0",
                    j.t0, j.t1
                )));
            }
            if j.targets.iter().all(|t| t.is_none()) {
                return Err(Error("blur job without a target".into()));
            }
            finals += j.targets.iter().flatten().filter(|t| t.last).count();
        }
        if finals > 1 {
            return Err(Error("more than one finalized output in one frame".into()));
        }
        if !jobs.is_empty() && self.acc_floats == 0 {
            return Err(Error("blur jobs need enable_accumulation()".into()));
        }
        self.jobs = Some(jobs);
        Ok(())
    }

    fn record_host_barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    pub fn wait(&self, t: &Ticket) -> Result<()> {
        self.gpu.wait_timeline(self.tl_post, t.value)
    }

    /// GPU stage times of the ticket's push (call after `wait`).
    pub fn gpu_times(&self, t: &Ticket) -> Option<GpuTimes> {
        if !self.ts_ok {
            return None;
        }
        let base = QPF * (t.push_index % RING as u64) as u32;
        let mut v = [0u64; 6];
        let r = unsafe {
            self.gpu.device.get_query_pool_results(
                self.qpool,
                base,
                &mut v,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        let ms = |a: u64, b: u64| {
            (b.wrapping_sub(a)) as f64 * self.gpu.timestamp_period_ns as f64 * 1e-6
        };
        use std::sync::atomic::Ordering::Relaxed;
        if t.has_upload {
            r.ok()?;
            let prev = self.prev_post_end.swap(v[5], Relaxed);
            let flow_lead = (prev != 0).then(|| {
                (prev as i64 - v[2] as i64) as f64 * self.gpu.timestamp_period_ns as f64 * 1e-6
            });
            let (mut coarse_flow, mut down) = (0.0, 0.0);
            if self.coarse.is_some() {
                let mut c4 = [0u64; 4];
                if unsafe {
                    self.gpu.device.get_query_pool_results(
                        self.qpool,
                        base + 6,
                        &mut c4,
                        vk::QueryResultFlags::TYPE_64,
                    )
                }
                .is_ok()
                {
                    coarse_flow = ms(c4[0], c4[1]);
                    down = ms(c4[2], c4[3]);
                }
            }
            let g = GpuTimes {
                upload: ms(v[0], v[1]),
                flow: ms(v[2], v[3]),
                post: ms(v[4], v[5]),
                coarse_flow,
                down,
                flow_lead,
            };
            // [round 5b speed] per-pass split, only with FMB_STATS=1
            let mut split = None;
            if self.stats_split {
                let mut c7 = [0u64; 7];
                if unsafe {
                    self.gpu.device.get_query_pool_results(
                        self.qpool,
                        base + 10,
                        &mut c7,
                        vk::QueryResultFlags::TYPE_64,
                    )
                }
                .is_ok()
                {
                    split = Some([
                        ms(c7[0], c7[1]),
                        ms(c7[1], c7[2]),
                        ms(c7[2], c7[3]),
                        ms(v[4], c7[4]),
                        ms(c7[4], c7[5]),
                        ms(c7[5], c7[6]),
                        ms(c7[6], v[5]),
                    ]);
                }
            }
            if let Ok(mut a) = self.acc.lock() {
                if let Some(sp) = split {
                    a.np += 1;
                    for (x, y) in a.pass.iter_mut().zip(sp) {
                        *x += y;
                    }
                }
                a.n += 1;
                a.upload += g.upload;
                a.flow += g.flow;
                a.post += g.post;
                a.coarse_flow += g.coarse_flow;
                a.down += g.down;
            }
            Some(g)
        } else {
            let mut v2 = [0u64; 2];
            unsafe {
                self.gpu.device.get_query_pool_results(
                    self.qpool,
                    base + 4,
                    &mut v2,
                    vk::QueryResultFlags::TYPE_64,
                )
            }
            .ok()?;
            self.prev_post_end.store(0, Relaxed);
            Some(GpuTimes {
                upload: 0.0,
                flow: 0.0,
                post: ms(v2[0], v2[1]),
                coarse_flow: 0.0,
                down: 0.0,
                flow_lead: None,
            })
        }
    }

    /// NV12 bytes of the ticket's output frame. Call `wait` first.
    pub fn output(&self, t: &Ticket) -> &[u8] {
        unsafe { self.out_buf(t.out_slot).as_ref() }
    }

    /// Exported flow of the last pair submitted with `export_flow` (call `wait` first):
    /// per flow texel [fwd.x, fwd.y, bwd.x, bwd.y] in pixels.
    pub fn exported_flow(&self) -> Vec<[f32; 4]> {
        let n = (self.flow_w * self.flow_h) as usize;
        let s = unsafe { std::slice::from_raw_parts(self.export.ptr as *const [f32; 4], n) };
        s.to_vec()
    }

    /// Exported coarse flow of the last pair submitted with `export_flow` (call `wait` first):
    /// per coarse flow texel [fwd.x, fwd.y, bwd.x, bwd.y] in FULL-RES pixels, plus the coarse
    /// flow size and the full-res pixels per texel (scale x coarse grid).
    pub fn exported_coarse_flow(&self) -> Option<(Vec<[f32; 4]>, usize, usize, f32)> {
        let c = self.coarse.as_ref()?;
        let n = (c.cfw * c.cfh) as usize;
        let s = unsafe { std::slice::from_raw_parts(c.export.ptr as *const [f32; 4], n) };
        Some((
            s.to_vec(),
            c.cfw as usize,
            c.cfh as usize,
            (c.scale * c.grid) as f32,
        ))
    }

    /// Run the optical flow alone `iters` times on the currently loaded pair; returns seconds.
    pub fn bench_flow_only(&mut self, iters: u32) -> Result<f64> {
        self.idle()?;
        let cb = self.cb_bench;
        self.begin(cb, true)?;
        let info = vk::OpticalFlowExecuteInfoNV::default().flags(self.exec_flags);
        unsafe { (self.gpu.of.fp().cmd_optical_flow_execute_nv)(cb, self.sessions[0], &info) };
        self.end(cb)?;
        let t0 = std::time::Instant::now();
        // a private timeline chain on tl_flow continues from its current value
        let mut v = vkr(
            unsafe { self.gpu.device.get_semaphore_counter_value(self.tl_flow) },
            "counter",
        )?;
        for _ in 0..iters {
            self.submit(
                self.gpu.q_flow,
                cb,
                &[(self.tl_flow, v)],
                (self.tl_flow, v + 1),
            )?;
            v += 1;
        }
        self.gpu.wait_timeline(self.tl_flow, v)?;
        self.bench_val = v;
        Ok(t0.elapsed().as_secs_f64())
    }

    pub fn idle(&self) -> Result<()> {
        vkr(
            unsafe { self.gpu.device.queue_wait_idle(self.gpu.q_compute) },
            "vkQueueWaitIdle",
        )?;
        vkr(
            unsafe { self.gpu.device.queue_wait_idle(self.gpu.q_flow) },
            "vkQueueWaitIdle",
        )
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if std::env::var_os("FMB_STATS").is_some_and(|v| v == "1")
            && let Ok(a) = self.acc.lock()
        {
            {
                let n = a.n.max(1) as f64;
                eprintln!(
                    "engine gpu ms/push over {} pushes: upload {:.3}, flow {:.3}, coarse flow {:.3}, downscale {:.3}, post {:.3} (coarse {:?}, hints {}, parity {})",
                    a.n,
                    a.upload / n,
                    a.flow / n,
                    a.coarse_flow / n,
                    a.down / n,
                    a.post / n,
                    self.coarse.as_ref().map(|c| (c.scale, c.grid, c.cw, c.ch)),
                    self.hint.as_ref().map_or("off".to_string(), |h| format!(
                        "grid {} ({}x{})",
                        h.grid, h.hw, h.hh
                    )),
                    self.r4.parity
                );
                let np = a.np.max(1) as f64;
                eprintln!(
                    "engine pass ms/push over {} pushes: convert {:.3}, refine {:.3}, refine_lp {:.3}, hud q {:.3}, hud near {:.3}, hud state {:.3}, blur {:.3}",
                    a.np,
                    a.pass[0] / np,
                    a.pass[1] / np,
                    a.pass[2] / np,
                    a.pass[3] / np,
                    a.pass[4] / np,
                    a.pass[5] / np,
                    a.pass[6] / np
                );
            }
        }
        let g = self.gpu.clone();
        let dev = &g.device;
        unsafe {
            let _ = dev.device_wait_idle();
            for &s in &self.sessions {
                (g.of.fp().destroy_optical_flow_session_nv)(dev.handle(), s, std::ptr::null());
            }
            for s in [self.tl_up, self.tl_flow, self.tl_post, self.tl_conv] {
                dev.destroy_semaphore(s, None);
            }
            if let Some(c) = &self.coarse {
                (g.of.fp().destroy_optical_flow_session_nv)(
                    dev.handle(),
                    c.session,
                    std::ptr::null(),
                );
                dev.destroy_semaphore(c.tl_cdown, None);
                dev.destroy_semaphore(c.tl_cflow, None);
                destroy_pipe(dev, &c.down);
                destroy_pipe(dev, &c.cconv);
            }
            if let Some(h) = &self.hint {
                dev.destroy_semaphore(h.tl, None);
                destroy_pipe(dev, &h.pipe);
            }
            destroy_pipe(dev, &self.viewp);
            destroy_pipe(dev, &self.rf.refp);
            destroy_pipe(dev, &self.rf.medp);
            destroy_pipe(dev, &self.rf.lpp);
            dev.destroy_query_pool(self.qpool, None);
            dev.destroy_command_pool(self.pool_c, None);
            dev.destroy_command_pool(self.pool_f, None);
            for p in [&self.conv, &self.maskp, &self.blurp] {
                for &x in &p.pipes {
                    dev.destroy_pipeline(x, None);
                }
                dev.destroy_pipeline_layout(p.pl, None);
                dev.destroy_descriptor_set_layout(p.dsl, None);
            }
            dev.destroy_descriptor_pool(self.dpool, None);
            for m in &self.modules {
                dev.destroy_shader_module(*m, None);
            }
            dev.destroy_sampler(self.sampler, None);
        }
        for i in [&self.g_in, &self.g_ref, &self.of_fwd, &self.of_bwd] {
            g.destroy_image(i);
        }
        if let Some((a, b)) = &self.cost {
            g.destroy_image(a);
            g.destroy_image(b);
        }
        for v in [
            &self.y,
            &self.uv,
            &self.flow,
            &self.conf,
            &self.mask,
            &self.rf.flow,
            &self.rf.conf,
            &self.rf.lp,
            &self.rf.lpc,
            &self.rf.raw,
        ] {
            for i in v {
                g.destroy_image(i);
            }
        }
        for b in self
            .staging
            .iter()
            .chain(self.ai.iter())
            .chain(self.out.iter())
            .chain([&self.export, &self.accb, &self.gfb])
        {
            g.destroy_buffer(b);
        }
        if let Some(c) = &self.coarse {
            for i in [&c.c_in, &c.c_ref, &c.of_fwd, &c.of_bwd]
                .into_iter()
                .chain(c.flow.iter())
                .chain(c.conf.iter())
            {
                g.destroy_image(i);
            }
            g.destroy_buffer(&c.cbuf);
            g.destroy_buffer(&c.export);
        }
        if let Some(h) = &self.hint {
            g.destroy_image(&h.img);
            g.destroy_buffer(&h.buf);
        }
    }
}
