//! fmb-lab: command-line lab for the native engine (support query, flow proof, flow timing,
//! end-to-end render).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use fmb_native::debug::{self, Flow, Nv12};
use fmb_native::engine::{BlurCfg, Engine, FlowCfg, SubmitOpts};
use fmb_native::gpu::Gpu;
use fmb_native::{Codec, DebugView, FlowQuality, NativeParams, Result, Weighting};

/// The repository's own FFmpeg, from the folder of this crate.
const DEFAULT_FFMPEG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../ffmpeg/bin/ffmpeg.exe"
);

#[derive(Parser)]
#[command(name = "fmb-lab", about = "FRUC Motion Blur native engine lab")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Q {
    Fast,
    Medium,
    Slow,
}
impl From<Q> for FlowQuality {
    fn from(q: Q) -> Self {
        match q {
            Q::Fast => FlowQuality::Fast,
            Q::Medium => FlowQuality::Medium,
            Q::Slow => FlowQuality::Slow,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum C {
    H264,
    Hevc,
    Av1,
}

#[derive(Clone, Copy, ValueEnum)]
enum Dv {
    None,
    Flow,
    Cost,
    Confidence,
    Mask,
    Samples,
}

#[derive(Clone, Copy, ValueEnum)]
enum Wt {
    Box,
    Tent,
    Gaussian,
}

#[derive(clap::Args, Clone)]
struct Src {
    /// input video
    #[arg(short, long)]
    input: PathBuf,
    #[arg(long, default_value = DEFAULT_FFMPEG)]
    ffmpeg: PathBuf,
    /// width/height (0 = ffprobe)
    #[arg(long, default_value_t = 0)]
    width: u32,
    #[arg(long, default_value_t = 0)]
    height: u32,
    #[arg(long = "ss")]
    start: Option<f64>,
    #[arg(short = 't', long = "t")]
    duration: Option<f64>,
    /// Vulkan device index (default: first device with VK_NV_optical_flow, discrete first)
    #[arg(long)]
    device: Option<usize>,
    /// decode on the CPU instead of NVDEC
    #[arg(long)]
    swdec: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// print VK_NV_optical_flow support
    Support {
        /// Vulkan device index (default: the device render would pick)
        #[arg(long)]
        device: Option<usize>,
    },
    /// decode frames, compute flow, write HSV/warp PNGs and statistics
    Flowtest {
        #[command(flatten)]
        src: Src,
        /// number of frames to decode (pairs = frames - 1)
        #[arg(long, default_value_t = 8)]
        frames: usize,
        /// pair indices to write PNGs for
        #[arg(long, value_delimiter = ',', default_value = "3")]
        png_pairs: Vec<usize>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 4)]
        grid: u32,
        #[arg(long, value_enum, default_value = "medium")]
        perf: Q,
        #[arg(long)]
        no_hints: bool,
        #[arg(long)]
        cost: bool,
        /// extra stats region x,y,w,h (luma px), e.g. a HUD element
        #[arg(long, value_delimiter = ',')]
        region: Vec<usize>,
        /// HSV saturation reference magnitude (px)
        #[arg(long, default_value_t = 40.0)]
        hsv_max: f32,
    },
    /// round 4: flow reliability per pair (fwd/bwd consistency, warp error) for the
    /// full-res flow and the coarse flow, plus the per-16px-block best-of oracle
    Flowrel {
        #[command(flatten)]
        src: Src,
        #[arg(long, default_value_t = 12)]
        frames: usize,
        #[arg(long, value_enum, default_value = "medium")]
        perf: Q,
        /// coarse level scale (0 = off)
        #[arg(long, default_value_t = 4)]
        coarse: u32,
        #[arg(long, default_value_t = 2)]
        coarse_grid: u32,
        #[arg(long, value_enum, default_value = "medium")]
        coarse_perf: Q,
        /// coarse forward flow as external hints of the full-res session
        #[arg(long)]
        hints: bool,
        /// one full-res session + g_ref->g_in copy instead of two alternating sessions
        #[arg(long)]
        no_parity: bool,
        #[arg(long)]
        no_temporal_hints: bool,
        /// source frame index of the first decoded frame (for the printout only)
        #[arg(long, default_value_t = 0)]
        first: u64,
        /// write A | A warped (full) | A warped (coarse) | B half-size PNGs for these pairs
        #[arg(long, value_delimiter = ',')]
        png_pairs: Vec<usize>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// time the optical flow alone and upload+flow
    Bench {
        #[command(flatten)]
        src: Src,
        #[arg(long, default_value_t = 40)]
        frames: usize,
        #[arg(long, value_delimiter = ',', default_value = "4")]
        grids: Vec<u32>,
        #[arg(long, value_delimiter = ',', default_value = "fast,medium,slow")]
        perfs: Vec<String>,
        #[arg(long, default_value_t = 240)]
        iters: u32,
        #[arg(long, default_value_t = 3)]
        repeats: u32,
    },
    /// end-to-end render: decode pipe -> flow -> blur -> encode pipe
    Render {
        #[command(flatten)]
        src: Src,
        #[arg(short, long)]
        output: PathBuf,
        /// 0 = ffprobe
        #[arg(long, default_value_t = 0)]
        fps_num: u32,
        #[arg(long, default_value_t = 1)]
        fps_den: u32,
        #[arg(long, value_enum, default_value = "hevc")]
        codec: C,
        #[arg(long, default_value_t = 20)]
        qp: u32,
        #[arg(long, default_value = "p4")]
        preset: String,
        #[arg(long, default_value_t = 4)]
        grid: u32,
        #[arg(long, value_enum, default_value = "medium")]
        perf: Q,
        #[arg(long)]
        no_hints: bool,
        /// cap of the adaptive per-pixel sample count
        #[arg(long, default_value_t = 32)]
        samples: u32,
        /// target spacing of samples along a streak (px)
        #[arg(long, default_value_t = 1.25)]
        spacing: f32,
        #[arg(long, default_value_t = 1.0)]
        shutter: f32,
        #[arg(long, value_enum, default_value = "box")]
        weighting: Wt,
        #[arg(long)]
        no_jitter: bool,
        #[arg(long)]
        no_hud: bool,
        /// AI Masking: a network finds the UI
        #[arg(long)]
        ai: bool,
        #[arg(long, default_value_t = 0.5)]
        hud_sensitivity: f32,
        #[arg(long)]
        no_guard: bool,
        /// blend in linear light instead of gamma-encoded YCbCr
        #[arg(long)]
        linear_light: bool,
        /// speed, balanced or quality
        #[arg(long, default_value = "balanced")]
        mode: String,
        #[arg(long, value_enum, default_value = "none")]
        debug_view: Dv,
        #[arg(long, value_delimiter = ',')]
        dump_frames: Vec<u64>,
        #[arg(long)]
        dump_dir: Option<PathBuf>,
        /// output frame rate (0 = source; only ever reduces, integer ratios only); the
        /// shutter is then measured in output frame intervals
        #[arg(long, default_value_t = 0)]
        fps: u32,
        /// start the ffmpeg children at below-normal priority
        #[arg(long)]
        low_priority: bool,
        /// probe here and hand the result to the engine (NativeParams::probe), as the app does
        #[arg(long)]
        probe_first: bool,
    },
}

fn dims(src: &Src) -> Result<(u32, u32)> {
    if src.width > 0 && src.height > 0 {
        return Ok((src.width, src.height));
    }
    let i = fmb_native::probe(&src.ffmpeg, &src.input)?;
    Ok((i.width, i.height))
}

fn decode_frames(src: &mut Src, n: usize) -> Result<Vec<Vec<u8>>> {
    let (w, h) = dims(src)?;
    src.width = w;
    src.height = h;
    let mut dec = fmb_native::io::Decoder::spawn(
        &src.ffmpeg,
        &src.input,
        w,
        h,
        w,
        h,
        src.start,
        src.duration,
        !src.swdec,
    )?;
    let mut frames = Vec::new();
    for _ in 0..n {
        let mut b = vec![0u8; dec.frame_bytes];
        if !dec.read_frame(&mut b)? {
            break;
        }
        frames.push(b);
    }
    let _ = dec.child.kill(); // our own child (by handle): we stop reading early
    let _ = dec.child.wait();
    Ok(frames)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Support { device } => {
            let s = fmb_native::support(device)?;
            println!("{s:#?}");
        }
        Cmd::Flowtest {
            mut src,
            frames,
            png_pairs,
            out_dir,
            grid,
            perf,
            no_hints,
            cost,
            region,
            hsv_max,
        } => {
            std::fs::create_dir_all(&out_dir)?;
            let fr = decode_frames(&mut src, frames)?;
            println!("decoded {} frames", fr.len());
            let gpu = Arc::new(Gpu::new(src.device)?);
            println!(
                "device: {} (compute qf {}, flow qf {})",
                gpu.device_name, gpu.qf_compute, gpu.qf_flow
            );
            let mut eng = Engine::new(
                gpu,
                src.width,
                src.height,
                FlowCfg {
                    grid,
                    quality: perf.into(),
                    cost,
                    temporal_hints: !no_hints,
                    rgrid: 2,
                },
                BlurCfg::default(),
            )?;
            println!(
                "flow {}x{} grid {} cost={}",
                eng.flow_w,
                eng.flow_h,
                grid,
                eng.cost_enabled()
            );
            let (w, h) = (src.width as usize, src.height as usize);
            let opts = SubmitOpts {
                blur: false,
                export_flow: true,
                hud_update: false,
            };
            println!(
                "pair | fwd mean p50 p90 p99 max >1px | bwd mean p99 | MAD id  bwdwarp  fwdwarp | fb-consistency px | region fwd mean p99 max"
            );
            for (j, f) in fr.iter().enumerate() {
                let Some(t) = eng.push_bytes(Some(f), opts)? else {
                    continue;
                };
                eng.wait(&t)?;
                let pair = j - 1;
                let fv = eng.exported_flow();
                let flow = Flow {
                    v: &fv,
                    fw: eng.flow_w as usize,
                    fh: eng.flow_h as usize,
                    grid: grid as f32,
                };
                let a = Nv12 {
                    data: &fr[pair],
                    w,
                    h,
                };
                let b = Nv12 {
                    data: &fr[pair + 1],
                    w,
                    h,
                };
                let full = (0, 0, w, h);
                let sf = debug::mag_stats(&flow, 0, full);
                let sb = debug::mag_stats(&flow, 1, full);
                let ya: Vec<f32> = fr[pair][..w * h].iter().map(|&x| x as f32).collect();
                let yb: Vec<f32> = fr[pair + 1][..w * h].iter().map(|&x| x as f32).collect();
                // pull A onto B with the backward flow (anchored on B), and B onto A with forward
                let (warp_ab, l_ab) = debug::warp_rgb(&a, &flow, 1);
                let (_warp_ba, l_ba) = debug::warp_rgb(&b, &flow, 0);
                let mad_id = debug::mad(&ya, &yb, w, h, 16);
                let mad_b = debug::mad(&l_ab, &yb, w, h, 16);
                let mad_f = debug::mad(&l_ba, &ya, w, h, 16);
                let fb = debug::fb_consistency(&flow, w, h);
                let reg = if region.len() == 4 {
                    let r =
                        debug::mag_stats(&flow, 0, (region[0], region[1], region[2], region[3]));
                    format!("{:.2} {:.2} {:.2}", r.mean, r.p99, r.max)
                } else {
                    "-".into()
                };
                println!(
                    "{pair:4} | {:.2} {:.2} {:.2} {:.2} {:.1} {:.0}% | {:.2} {:.2} | {mad_id:.2} {mad_b:.2} {mad_f:.2} | {fb:.2} | {reg}",
                    sf.mean,
                    sf.p50,
                    sf.p90,
                    sf.p99,
                    sf.max,
                    sf.frac_over_1px * 100.0,
                    sb.mean,
                    sb.p99
                );
                if png_pairs.contains(&pair) {
                    let rgb_a = debug::nv12_to_rgb(&a);
                    let rgb_b = debug::nv12_to_rgb(&b);
                    let hsv_f = debug::flow_hsv(&flow, w, h, 0, hsv_max);
                    let hsv_b = debug::flow_hsv(&flow, w, h, 1, hsv_max);
                    debug::write_png(
                        &out_dir.join(format!("pair{pair:03}_flow_fwd_hsv.png")),
                        w,
                        h,
                        &hsv_f,
                    )?;
                    debug::write_png(
                        &out_dir.join(format!("pair{pair:03}_flow_bwd_hsv.png")),
                        w,
                        h,
                        &hsv_b,
                    )?;
                    debug::write_png(
                        &out_dir.join(format!("pair{pair:03}_A_warped_to_B.png")),
                        w,
                        h,
                        &warp_ab,
                    )?;
                    debug::write_png(
                        &out_dir.join(format!("pair{pair:03}_B_real.png")),
                        w,
                        h,
                        &rgb_b,
                    )?;
                    // A | A warped to B | B   (half size)
                    let (sbs, sw, sh) = debug::side_by_side_half(&[&rgb_a, &warp_ab, &rgb_b], w, h);
                    debug::write_png(
                        &out_dir.join(format!("pair{pair:03}_A_warpedA_B_half.png")),
                        sw,
                        sh,
                        &sbs,
                    )?;
                    // |B - warpedA| x4 and |B - A| x4 difference images (luma), half size
                    let diff = |l: &[f32]| -> Vec<u8> {
                        let mut o = vec![0u8; w * h * 3];
                        for i in 0..w * h {
                            let d = ((l[i] - yb[i]).abs() * 4.0).min(255.0) as u8;
                            o[i * 3] = d;
                            o[i * 3 + 1] = d;
                            o[i * 3 + 2] = d;
                        }
                        o
                    };
                    let (sbs, sw, sh) = debug::side_by_side_half(&[&diff(&ya), &diff(&l_ab)], w, h);
                    debug::write_png(
                        &out_dir.join(format!(
                            "pair{pair:03}_absdiff_x4_unwarped_vs_warped_half.png"
                        )),
                        sw,
                        sh,
                        &sbs,
                    )?;
                    println!("     wrote PNGs for pair {pair}");
                }
            }
        }
        Cmd::Flowrel {
            src,
            frames,
            perf,
            coarse,
            coarse_grid,
            coarse_perf,
            hints,
            no_parity,
            no_temporal_hints,
            first,
            png_pairs,
            out_dir,
        } => {
            let r4 = fmb_native::engine::R4Cfg {
                coarse_scale: coarse,
                coarse_grid,
                coarse_quality: coarse_perf.into(),
                hints,
                parity: !no_parity,
                view: 0,
            };
            flowrel(
                src,
                frames,
                perf.into(),
                !no_temporal_hints,
                r4,
                first,
                &png_pairs,
                out_dir,
            )?;
        }
        Cmd::Bench {
            mut src,
            frames,
            grids,
            perfs,
            iters,
            repeats,
        } => {
            let fr = decode_frames(&mut src, frames)?;
            println!(
                "decoded {} frames (machine shared/loaded: other GPU work may be running)",
                fr.len()
            );
            let gpu = Arc::new(Gpu::new(src.device)?);
            let perf_of = |s: &str| match s {
                "fast" => FlowQuality::Fast,
                "slow" => FlowQuality::Slow,
                _ => FlowQuality::Medium,
            };
            let mut cfgs = Vec::new();
            for &g in &grids {
                for p in &perfs {
                    cfgs.push((g, p.clone()));
                }
            }
            let mut res: Vec<(Vec<f64>, Vec<f64>)> = vec![(vec![], vec![]); cfgs.len()];
            for rep in 0..repeats {
                for (ci, (g, p)) in cfgs.iter().enumerate() {
                    let mut eng = match Engine::new(
                        gpu.clone(),
                        src.width,
                        src.height,
                        FlowCfg {
                            grid: *g,
                            quality: perf_of(p),
                            cost: false,
                            temporal_hints: true,
                            rgrid: 2,
                        },
                        BlurCfg::default(),
                    ) {
                        Ok(e) => e,
                        Err(e) => {
                            println!("grid {g} perf {p}: {e}");
                            continue;
                        }
                    };
                    // upload + flow + convert, real consecutive frames, host lag of one frame
                    let opts = SubmitOpts {
                        blur: false,
                        export_flow: false,
                        hud_update: false,
                    };
                    let n = fr.len();
                    eng.push_bytes(Some(&fr[0]), opts)?;
                    let t0 = Instant::now();
                    let mut pend = None;
                    let total = (iters as usize).max(n);
                    for k in 1..total {
                        // ping-pong through the decoded frames so every pair is a real pair
                        let cyc = 2 * (n - 1);
                        let m = k % cyc;
                        let idx = if m < n { m } else { cyc - m };
                        let t = eng.push_bytes(Some(&fr[idx]), opts)?;
                        if let Some(p) = pend.take() {
                            eng.wait(&p)?;
                        }
                        pend = t;
                    }
                    if let Some(p) = pend {
                        eng.wait(&p)?;
                    }
                    let up = (total - 1) as f64 / t0.elapsed().as_secs_f64();
                    let secs = eng.bench_flow_only(iters)?;
                    let only = iters as f64 / secs;
                    res[ci].0.push(only);
                    res[ci].1.push(up);
                    println!(
                        "rep {rep} grid {g} perf {p:6}: flow-only {only:7.1} flows/s | upload+flow+convert {up:7.1} frames/s"
                    );
                }
            }
            println!("--- summary (median [min-max], {repeats} repeats, interleaved) ---");
            for (ci, (g, p)) in cfgs.iter().enumerate() {
                let (a, b) = &mut res[ci];
                if a.is_empty() {
                    continue;
                }
                let (amin, amax) = (
                    a.iter().cloned().fold(f64::MAX, f64::min),
                    a.iter().cloned().fold(0.0, f64::max),
                );
                let (bmin, bmax) = (
                    b.iter().cloned().fold(f64::MAX, f64::min),
                    b.iter().cloned().fold(0.0, f64::max),
                );
                println!(
                    "grid {g} perf {p:6}: flow-only {:.1} [{amin:.1}-{amax:.1}] flows/s | upload+flow {:.1} [{bmin:.1}-{bmax:.1}] fps",
                    median(a),
                    median(b)
                );
            }
        }
        Cmd::Render {
            src,
            output,
            fps_num,
            fps_den,
            codec,
            qp,
            preset,
            grid,
            perf,
            no_hints,
            samples,
            spacing,
            shutter,
            weighting,
            no_jitter,
            no_hud,
            ai,
            hud_sensitivity,
            no_guard,
            linear_light,
            mode,
            debug_view,
            dump_frames,
            dump_dir,
            fps,
            low_priority,
            probe_first,
        } => {
            let mut p = NativeParams::new(src.input.clone(), output, src.ffmpeg.clone());
            p.width = src.width;
            p.height = src.height;
            p.fps_num = fps_num;
            p.fps_den = fps_den;
            p.start = src.start;
            p.duration = src.duration;
            p.device_index = src.device;
            p.hwdec = !src.swdec;
            p.codec = match codec {
                C::H264 => Codec::H264,
                C::Hevc => Codec::Hevc,
                C::Av1 => Codec::Av1,
            };
            p.qp = qp;
            p.preset = preset;
            p.grid = grid;
            p.flow_quality = perf.into();
            p.temporal_hints = !no_hints;
            p.max_samples = samples;
            p.sample_spacing = spacing;
            p.shutter = shutter;
            p.weighting = match weighting {
                Wt::Box => Weighting::Box,
                Wt::Tent => Weighting::Tent,
                Wt::Gaussian => Weighting::Gaussian,
            };
            p.jitter = !no_jitter;
            p.hud_protect = !no_hud;
            p.ai_masking = ai;
            p.hud_sensitivity = hud_sensitivity;
            p.artifact_guard = !no_guard;
            p.linear_light = linear_light;
            p.mode = match mode.as_str() {
                "speed" => fmb_native::Mode::Speed,
                "balanced" => fmb_native::Mode::Balanced,
                "quality" => fmb_native::Mode::Quality,
                m => return Err(format!("unknown mode {m}").into()),
            };
            p.debug_view = match debug_view {
                Dv::None => DebugView::None,
                Dv::Flow => DebugView::Flow,
                Dv::Cost => DebugView::Cost,
                Dv::Confidence => DebugView::Confidence,
                Dv::Mask => DebugView::Mask,
                Dv::Samples => DebugView::Samples,
            };
            p.dump_frames = dump_frames;
            if let Some(d) = &dump_dir {
                std::fs::create_dir_all(d)?;
            }
            p.dump_dir = dump_dir;
            p.output_fps = fps;
            p.double_rate = std::env::var_os("FMB_LAB_DOUBLE").is_some();
            p.low_priority = low_priority;
            if probe_first {
                p.probe = Some(fmb_native::probe(&p.ffmpeg, &p.input)?);
            }
            let cancel = AtomicBool::new(false);
            let t0 = Instant::now();
            let mut n_prog = 0u64;
            let st = fmb_native::render_with_log(
                &p,
                &cancel,
                &mut |pr| {
                    n_prog += 1;
                    eprint!(
                        "\r{}/{} frames, {:.1} fps   ",
                        pr.frames_done, pr.frames_total, pr.fps
                    )
                },
                &mut |m| eprintln!("\n[log] {m}"),
            )?;
            eprintln!();
            println!(
                "progress callbacks: {n_prog} in {:.2}s | source frames {} -> output {} at {}/{} fps (step {}), shutter {:.2} source intervals",
                t0.elapsed().as_secs_f64(),
                st.source_frames,
                st.frames,
                st.out_fps_num,
                st.out_fps_den,
                st.frame_step,
                st.shutter_effective
            );
            let n = st.frames.max(1) as f64;
            let ms = |x: f64| x * 1000.0 / n;
            // upload and flow run for every SOURCE frame (differs from output frames with --fps)
            let ns = st.source_frames.max(1) as f64;
            let ms_src = |x: f64| x * 1000.0 / ns;
            println!(
                "frames {} ({}x{}) in {:.2}s = {:.1} fps | host ms/frame: decode wait {:.2}, submit {:.2}, gpu wait {:.2}, encode wait {:.2} | gpu ms: upload {:.2}, flow {:.2} per source frame, convert+mask+blur {:.2} per output frame | pipe read {:.0} MB/s ({:.2}s busy), write {:.0} MB/s ({:.2}s busy)",
                st.frames,
                st.width,
                st.height,
                st.seconds,
                st.fps,
                ms(st.decode_wait),
                ms(st.upload_submit),
                ms(st.gpu_wait),
                ms(st.encode_wait),
                ms_src(st.gpu_upload),
                ms_src(st.gpu_flow),
                ms(st.gpu_post),
                st.pipe_read_mbps,
                st.pipe_read_s,
                st.pipe_write_mbps,
                st.pipe_write_s
            );
            println!(
                "output: {}x{} stored, rotation {} deg, colour {}/{}/{} tv, tonemapped {}, deinterlaced {}",
                st.out_width,
                st.out_height,
                st.rotation,
                st.color_space,
                st.color_transfer,
                st.color_primaries,
                st.tonemapped,
                st.deinterlaced
            );
            println!(
                "gpu overlap: flow F_j started before blur P_j-1 ended in {}/{} pushes, mean lead {:.2} ms",
                st.gpu_overlap_n,
                st.gpu_lead_n,
                st.gpu_lead * 1000.0 / st.gpu_lead_n.max(1) as f64
            );
        }
    }
    Ok(())
}

/// round 4 reliability table (see `Cmd::Flowrel`)
#[allow(clippy::too_many_arguments)]
fn flowrel(
    mut src: Src,
    frames: usize,
    perf: FlowQuality,
    temporal_hints: bool,
    r4: fmb_native::engine::R4Cfg,
    first: u64,
    png_pairs: &[usize],
    out_dir: Option<PathBuf>,
) -> Result<()> {
    let fr = decode_frames(&mut src, frames)?;
    let gpu = Arc::new(Gpu::new(src.device)?);
    println!(
        "hint support: {} grids {:?} formats {:?}",
        gpu.caps.hint_supported,
        fmb_native::gpu::grids_list(gpu.caps.hint_grids),
        gpu.caps.hint_formats
    );
    let fc = FlowCfg {
        grid: 4,
        quality: perf,
        cost: false,
        temporal_hints,
        rgrid: 2,
    };
    let (w, h) = (src.width as usize, src.height as usize);
    let mut eng = Engine::new_r4(
        gpu,
        src.width,
        src.height,
        src.width,
        src.height,
        fc,
        BlurCfg::default(),
        r4,
    )?;
    println!(
        "config: {:?} (effective: coarse {:?}, hints {})",
        r4,
        eng.coarse.as_ref().map(|c| (c.scale, c.grid, c.cw, c.ch)),
        eng.r4.hints
    );
    println!(
        "frame | mag full coarse | pass% full coarse | out% | MAD id full coarse oracle(full,coarse,zero) | MAD-in full coarse (in% full coarse) | fwd MAD-in full coarse"
    );
    let opts = SubmitOpts {
        blur: false,
        export_flow: true,
        hud_update: false,
    };
    let mut acc = [0f64; 15];
    let mut n = 0f64;
    let border = 16;
    let npx = (w - 2 * border) * (h - 2 * border);
    for (j, f) in fr.iter().enumerate() {
        let Some(t) = eng.push_bytes(Some(f), opts)? else {
            continue;
        };
        eng.wait(&t)?;
        let pair = j - 1;
        let a = Nv12 {
            data: &fr[pair],
            w,
            h,
        };
        let b = Nv12 {
            data: &fr[pair + 1],
            w,
            h,
        };
        let fv = eng.exported_flow();
        let full = Flow {
            v: &fv,
            fw: eng.flow_w as usize,
            fh: eng.flow_h as usize,
            grid: eng.grid as f32,
        };
        let (sf, bf) = debug::reliability(&a, &b, &full, border);
        let zero_v = vec![[0f32; 4]; 4];
        let zero = Flow {
            v: &zero_v,
            fw: 2,
            fh: 2,
            grid: (w.max(h)) as f32,
        };
        let (sz, bz) = debug::reliability(&a, &b, &zero, border);
        let (sc, bc, cv) = match eng.exported_coarse_flow() {
            Some((cv, cfw, cfh, tex)) => {
                let cf = Flow {
                    v: &cv,
                    fw: cfw,
                    fh: cfh,
                    grid: tex,
                };
                let (sc, bc) = debug::reliability(&a, &b, &cf, border);
                (sc, bc, Some((cv.clone(), cfw, cfh, tex)))
            }
            None => (debug::RelStats::default(), bf.clone(), None),
        };
        let or = debug::oracle_mad(&[&bf, &bc, &bz], npx);
        println!(
            "{:5} | {:6.1} {:6.1} | {:5.1} {:5.1} | {:4.1} | {:5.2} {:5.2} {:5.2} {:5.2} | {:5.2} {:5.2} ({:3.0} {:3.0}) | {:5.2} {:5.2}",
            first + pair as u64,
            sf.mag,
            sc.mag,
            sf.pass * 100.0,
            sc.pass * 100.0,
            sf.out * 100.0,
            sz.mad,
            sf.mad,
            sc.mad,
            or,
            sf.mad_in,
            sc.mad_in,
            sf.frac_in * 100.0,
            sc.frac_in * 100.0,
            sf.mad_fwd_in,
            sc.mad_fwd_in
        );
        for (i, v) in [
            sf.mag,
            sc.mag,
            sf.pass,
            sc.pass,
            sf.out,
            sz.mad,
            sf.mad,
            sc.mad,
            or,
            sf.mad_in,
            sc.mad_in,
            sf.frac_in,
            sc.frac_in,
            sf.mad_fwd_in,
            sc.mad_fwd_in,
        ]
        .iter()
        .enumerate()
        {
            acc[i] += *v as f64;
        }
        n += 1.0;
        if let (Some(dir), true) = (&out_dir, png_pairs.contains(&pair)) {
            std::fs::create_dir_all(dir)?;
            let rgb_a = debug::nv12_to_rgb(&a);
            let rgb_b = debug::nv12_to_rgb(&b);
            let (wf, _) = debug::warp_rgb(&a, &full, 1);
            let wc = match &cv {
                Some((cv, cfw, cfh, tex)) => {
                    debug::warp_rgb(
                        &a,
                        &Flow {
                            v: cv,
                            fw: *cfw,
                            fh: *cfh,
                            grid: *tex,
                        },
                        1,
                    )
                    .0
                }
                None => wf.clone(),
            };
            let (sbs, sw, sh) = debug::side_by_side_half(&[&rgb_a, &wf, &wc, &rgb_b], w, h);
            debug::write_png(
                &dir.join(format!(
                    "rel_{:05}_A_wfull_wcoarse_B.png",
                    first + pair as u64
                )),
                sw,
                sh,
                &sbs,
            )?;
        }
    }
    let m = |i: usize| acc[i] / n.max(1.0);
    println!(
        "MEAN  | {:6.1} {:6.1} | {:5.1} {:5.1} | {:4.1} | {:5.2} {:5.2} {:5.2} {:5.2} | {:5.2} {:5.2} ({:3.0} {:3.0}) | {:5.2} {:5.2}  ({} pairs)",
        m(0),
        m(1),
        m(2) * 100.0,
        m(3) * 100.0,
        m(4) * 100.0,
        m(5),
        m(6),
        m(7),
        m(8),
        m(9),
        m(10),
        m(11) * 100.0,
        m(12) * 100.0,
        m(13),
        m(14),
        n
    );
    Ok(())
}
