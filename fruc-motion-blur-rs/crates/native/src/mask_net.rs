//! AI Masking (experimental): a small network that says for every pixel whether it belongs to the
//! game's UI. A U-Net (2.9 M weights) trained on hand-marked game clips; weights in
//! assets/mask/ui-mask.bin, written by compare/r19/export.py (batch norms folded in).
//!
//! It sees a frame scaled to 1280 pixels in width and how the brightness of four neighbours in
//! time (1 and 4 sixtieths of a second away, both directions) differs from it.
//!
//! Features are stored like in `net`: planes of 4 channels, half floats. The small frames live
//! in a ring, one slot per source frame, so a frame is scaled only once.

use crate::gpu::Gpu;
use crate::kit::{Kit, Layer, Pass, pack};
use crate::{Error, Result};
use ash::vk;
use std::sync::Arc;

static WEIGHTS: &[u8] = include_bytes!("../assets/mask/ui-mask.bin");

/// width the network was trained at (a multiple of 16)
const WIDTH: u32 = 1280;
/// channels of the five levels (full size, 1/2 .. 1/16)
const CH: [usize; 5] = [20, 40, 80, 128, 160];
/// masks that are remembered for the median
const MASKS: u64 = 5;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pc {
    /// source picture; small picture; padded small picture (multiple of 16)
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    pw: u32,
    ph: u32,
    /// input and output grid of a convolution
    iw: u32,
    ih: u32,
    ow: u32,
    oh: u32,
    wofs: u32,
    bofs: u32,
    /// ring slots: the frame, then its neighbours -4, -1, +1, +4 (or: the five masks of `MEDIAN`)
    slot: [u32; 5],
    /// line length of the source frame in bytes
    pitch: u32,
    /// lines between the start of its two planes
    lines: u32,
}

const HEAD: &str = r#"
struct Pc { w: u32, h: u32, sw: u32, sh: u32, pw: u32, ph: u32, iw: u32, ih: u32, ow: u32, oh: u32, wofs: u32, bofs: u32,
    s0: u32, s1: u32, s2: u32, s3: u32, s4: u32, pitch: u32, lines: u32 }
var<immediate> pc: Pc;
fn up(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
"#;

/// NV12 (BT.709, limited) -> RGB8 at the small size, area average
const SMALL: &str = r#"
@group(0) @binding(0) var<storage, read> N: array<u32>;
@group(0) @binding(1) var<storage, read_write> S: array<u32>;
fn by(i: u32) -> f32 { return f32((N[i / 4u] >> (8u * (i & 3u))) & 255u); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= pc.sw || g.y >= pc.sh) { return; }
    let k = vec2<f32>(f32(pc.w) / f32(pc.sw), f32(pc.h) / f32(pc.sh));
    let a = vec2<f32>(g.xy) * k; let b = a + k;
    var y = 0.0; var n = 0.0;
    let y1 = min(u32(ceil(b.y - 0.001)), pc.h); let x1 = min(u32(ceil(b.x - 0.001)), pc.w);
    for (var j = u32(a.y); j < y1; j = j + 1u) {
        let wy = min(b.y, f32(j) + 1.0) - max(a.y, f32(j));
        for (var i = u32(a.x); i < x1; i = i + 1u) {
            let w = wy * (min(b.x, f32(i) + 1.0) - max(a.x, f32(i)));
            y += by(j * pc.pitch + i) * w; n += w;
        }
    }
    y = (y / max(n, 1e-6) - 16.0) / 219.0;
    var c = vec2<f32>(0.0); n = 0.0;
    let ca = a * 0.5; let cb = b * 0.5;
    let v1 = min(u32(ceil(cb.y - 0.001)), pc.h / 2u); let u1 = min(u32(ceil(cb.x - 0.001)), pc.w / 2u);
    for (var j = u32(ca.y); j < v1; j = j + 1u) {
        let wy = min(cb.y, f32(j) + 1.0) - max(ca.y, f32(j));
        for (var i = u32(ca.x); i < u1; i = i + 1u) {
            let w = wy * (min(cb.x, f32(i) + 1.0) - max(ca.x, f32(i)));
            let p = (pc.lines + j) * pc.pitch + i * 2u;
            c += vec2<f32>(by(p), by(p + 1u)) * w; n += w;
        }
    }
    c = (c / max(n, 1e-6) - 128.0) / 224.0;
    let rgb = vec3<f32>(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y, y + 1.8556 * c.x);
    S[pc.s0 * pc.sw * pc.sh + g.y * pc.sw + g.x] = pack4x8unorm(vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0));
}
"#;

/// the network's 7 inputs (padded to 8) from five small frames
const PREP: &str = r#"
@group(0) @binding(0) var<storage, read> S: array<u32>;
@group(0) @binding(1) var<storage, read_write> Y: array<vec2<u32>>;
fn px(s: u32, i: u32) -> vec3<f32> { return unpack4x8unorm(S[s * pc.sw * pc.sh + i]).rgb; }
fn lum(s: u32, i: u32) -> f32 { return dot(px(s, i), vec3<f32>(0.299, 0.587, 0.114)); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= pc.pw || g.y >= pc.ph) { return; }
    let i = min(g.y, pc.sh - 1u) * pc.sw + min(g.x, pc.sw - 1u);
    let o = g.y * pc.pw + g.x;
    let y = lum(pc.s0, i);
    let d = (vec4<f32>(lum(pc.s1, i), lum(pc.s2, i), lum(pc.s3, i), lum(pc.s4, i)) - y) * 2.0;
    let c = px(pc.s0, i) - 0.5;
    Y[o] = vec2<u32>(pack2x16float(c.xy), pack2x16float(vec2<f32>(c.z, d.x)));
    Y[pc.pw * pc.ph + o] = vec2<u32>(pack2x16float(d.yz), pack2x16float(vec2<f32>(d.w, 0.0)));
}
"#;

/// 1x1 convolution to one channel, sigmoid, one byte per pixel
fn last_src(ci: usize) -> String {
    format!(
        "{HEAD}
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    if (g.x * 4u >= pc.pw || g.y >= pc.ph) {{ return; }}
    var r = vec4<f32>(bitcast<f32>(W[pc.bofs].x));
    for (var c = 0u; c < {ci}u; c = c + 1u) {{
        let a = W[pc.wofs + c * 2u]; let b = W[pc.wofs + c * 2u + 1u];
        let w = vec4<f32>(unpack2x16float(a.x).x, unpack2x16float(a.z).x, unpack2x16float(b.x).x, unpack2x16float(b.z).x);
        let i = (c * pc.ph + g.y) * pc.pw + g.x * 4u;
        r += vec4<f32>(dot(w, up(X[i])), dot(w, up(X[i + 1u])), dot(w, up(X[i + 2u])), dot(w, up(X[i + 3u])));
    }}
    Y[((pc.s0 * pc.ph + g.y) * pc.pw) / 4u + g.x] = pack4x8unorm(1.0 / (1.0 + exp(-r)));
}}
"
    )
}

/// The middle value of five masks in a row: no flicker
const MEDIAN: &str = r#"
@group(0) @binding(0) var<storage, read> M: array<u32>;
@group(0) @binding(1) var<storage, read_write> Y: array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 4u >= pc.pw || g.y >= pc.ph) { return; }
    let i = g.y * (pc.pw / 4u) + g.x; let n = pc.pw / 4u * pc.ph;
    let a = unpack4x8unorm(M[pc.s0 * n + i]); let b = unpack4x8unorm(M[pc.s1 * n + i]);
    let c = unpack4x8unorm(M[pc.s2 * n + i]); let d = unpack4x8unorm(M[pc.s3 * n + i]);
    let e = unpack4x8unorm(M[pc.s4 * n + i]);
    let f = max(min(a, b), min(c, d)); let h = min(max(a, b), max(c, d));
    Y[i] = pack4x8unorm(max(min(f, h), min(max(f, h), e)));
}
"#;

/// What a convolution does besides convolving
#[derive(Clone, Copy, PartialEq)]
enum Extra {
    None,
    /// adds binding 3 before the activation
    Add,
    /// its input is binding 1 at half the size (nearest) and then this many groups of binding 3
    Join(usize),
}

/// 3x3 convolution + ReLU, `ci` = groups of 4 channels in binding 1. One thread makes 4 output
/// channels of 2x2 pixels, so every weight that is read serves 4 pixels.
fn conv_src(ci: usize, stride: i32, dil: i32, extra: Extra) -> String {
    let mut s = String::from(HEAD);
    s += "@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> Z: array<vec2<u32>>;
fn mm(k: u32) -> mat4x4<f32> { let a = W[k]; let b = W[k + 1u]; return mat4x4<f32>(up(a.xy), up(a.zw), up(b.xy), up(b.zw)); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 2u >= pc.ow || g.y * 2u >= pc.oh) { return; }
";
    s += &format!(
        "    let o = vec2<i32>(g.xy) * {};\n    let area = pc.iw * pc.ih;\n",
        2 * stride
    );
    // the input positions the 2x2 pixels need, without doubles
    let mut at: Vec<i32> = (0..2)
        .flat_map(|p| (-1..2).map(move |k| p * stride + k * dil))
        .collect();
    at.sort_unstable();
    at.dedup();
    let ix = |v: i32| at.iter().position(|&a| a == v).unwrap();
    for (i, v) in at.iter().enumerate() {
        s += &format!(
            "    let x{i} = o.x + ({v}); let fx{i} = select(0.0, 1.0, x{i} >= 0 && x{i} < i32(pc.iw)); let cx{i} = u32(clamp(x{i}, 0, i32(pc.iw) - 1));
    let y{i} = o.y + ({v}); let fy{i} = select(0.0, 1.0, y{i} >= 0 && y{i} < i32(pc.ih)); let cy{i} = u32(clamp(y{i}, 0, i32(pc.ih) - 1));\n"
        );
    }
    let groups = ci + if let Extra::Join(n) = extra { n } else { 0 };
    s += "    let bias = bitcast<vec4<f32>>(W[pc.bofs + g.z]);\n";
    for a in 0..4 {
        s += &format!("    var a{a} = bias;\n");
    }
    s += &format!("    var wp = pc.wofs + g.z * {}u;\n", groups * 18);
    let mut part = |n: usize, from: &str, half: bool| {
        s += &format!("    for (var c = 0u; c < {n}u; c = c + 1u) {{\n");
        s += if half {
            "        let cp = c * (area / 4u);\n"
        } else {
            "        let cp = c * area;\n"
        };
        for y in 0..at.len() {
            for x in 0..at.len() {
                let i = if half {
                    format!("(cy{y} / 2u) * (pc.iw / 2u) + cx{x} / 2u")
                } else {
                    format!("cy{y} * pc.iw + cx{x}")
                };
                // (only positions that some pixel uses)
                let used = |v: usize| (0..2).any(|p| (at[v] - p * stride) % dil == 0);
                if used(x) && used(y) {
                    s += &format!(
                        "        let v{y}_{x} = up({from}[cp + {i}]) * (fx{x} * fy{y});\n"
                    );
                }
            }
        }
        for k in 0..9 {
            s += &format!("        {{ let m = mm(wp + {}u);", k * 2);
            for a in 0..4 {
                let x = ix((a % 2) * stride + (k % 3 - 1) * dil);
                let y = ix((a / 2) * stride + (k / 3 - 1) * dil);
                s += &format!(" a{a} += m * v{y}_{x};");
            }
            s += " }\n";
        }
        s += "        wp += 18u;\n    }\n";
    };
    part(ci, "X", matches!(extra, Extra::Join(_)));
    if let Extra::Join(n) = extra {
        part(n, "Z", false);
    }
    for a in 0..4 {
        let (px, py) = (a % 2, a / 2);
        s +=
            &format!("    {{ let i = (g.z * pc.oh + g.y * 2u + {py}u) * pc.ow + g.x * 2u + {px}u;");
        if extra == Extra::Add {
            s += &format!(" a{a} += up(Z[i]);");
        }
        s += &format!(
            " let r = max(a{a}, vec4<f32>(0.0)); Y[i] = vec2<u32>(pack2x16float(r.xy), pack2x16float(r.zw)); }}\n"
        );
    }
    s + "}\n"
}

pub struct MaskNet {
    k: Kit,
    small: Pass<Pc>,
    passes: Vec<Pass<Pc>>,
    median: Pass<Pc>,
    /// the steadied mask
    out: usize,
    slots: u32,
    /// the mask: `width` x `height` bytes, of which `used` lines show the picture
    pub width: u32,
    pub height: u32,
    pub used: u32,
}

/// The size the network looks at: `WIDTH` wide, an upright phone clip `WIDTH` high.
fn small_size(w: u32, h: u32) -> (u32, u32) {
    if h > w {
        // (the width stays a multiple of 16: the picture is only padded at the bottom)
        let sw = (w as f32 * WIDTH as f32 / h as f32 / 16.0).round() as u32 * 16;
        return (sw.max(16), WIDTH);
    }
    let sh = (h as f32 * WIDTH as f32 / w as f32 / 2.0).round() as u32 * 2;
    (WIDTH, sh.max(2))
}

impl MaskNet {
    /// `w`/`h`: the picture; `pitch`/`lines`: its NV12 buffer (bytes per line, lines of luma);
    /// `slots`: how many frames are remembered
    pub fn new(
        gpu: Arc<Gpu>,
        (w, h): (u32, u32),
        (pitch, lines): (u32, u32),
        slots: u32,
    ) -> Result<MaskNet> {
        let (sw, sh) = small_size(w, h);
        let (pw, ph) = (sw, sh.next_multiple_of(16));
        let mut src = WEIGHTS;
        let mut words: Vec<u32> = Vec::with_capacity(WEIGHTS.len() / 4 + 4096);
        let mut layers = vec![];
        let mut layer = |ci, co, k| -> Result<()> {
            layers.push(pack(&mut src, &mut words, ci, co, k)?);
            Ok(())
        };
        layer(7, CH[0], 9)?;
        for i in 1..5 {
            layer(CH[i - 1], CH[i], 9)?;
            layer(CH[i], CH[i], 9)?;
            layer(CH[i], CH[i], 9)?;
        }
        for _ in 0..4 {
            layer(CH[4], CH[4], 9)?;
        }
        for i in (0..4).rev() {
            layer(CH[i + 1] + CH[i], CH[i], 9)?;
            layer(CH[i], CH[i], 9)?;
        }
        layer(CH[0], 1, 1)?;
        if !src.is_empty() {
            return Err(Error(
                "the mask network's file has an unexpected size".into(),
            ));
        }

        let mut k = Kit::new(gpu, size_of::<Pc>() as u32)?;
        let sb = vk::BufferUsageFlags::STORAGE_BUFFER;
        let weights = k.buffer(
            words.len() as u64 * 4,
            sb | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let ring = k.buffer(sw as u64 * sh as u64 * 4 * slots as u64, sb)?;
        let input = k.buffer(pw as u64 * ph as u64 * 16, sb)?;
        // per level: what the way up needs again, and two to work in
        let mut lv = vec![];
        for (l, c) in CH.iter().enumerate() {
            let b = (pw as u64 * ph as u64 >> (2 * l)) * (*c as u64 / 4) * 8;
            lv.push([k.buffer(b, sb)?, k.buffer(b, sb)?, k.buffer(b, sb)?]);
        }
        let masks = k.buffer(pw as u64 * ph as u64 * MASKS, sb)?;
        let out = k.buffer(
            pw as u64 * ph as u64,
            sb | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let base = Pc {
            w,
            h,
            sw,
            sh,
            pw,
            ph,
            pitch,
            lines,
            ..Default::default()
        };
        // (the source frame's buffer is set by `feed`)
        let small = k.pass(
            "mask small",
            &format!("{HEAD}{SMALL}"),
            &[(0, ring, ring), (1, ring, ring)],
            base,
            [sw.div_ceil(8), sh.div_ceil(8), 1],
        )?;
        let mut passes = vec![k.pass(
            "mask prep",
            &format!("{HEAD}{PREP}"),
            &[(0, ring, ring), (1, input, input)],
            base,
            [pw.div_ceil(8), ph.div_ceil(8), 1],
        )?];
        let mut li = layers.iter();
        // `l`: level of the output
        let mut conv = |l: usize,
                        ci: usize,
                        (stride, dil): (u32, i32),
                        extra: Extra,
                        (x, z, y): (usize, usize, usize)|
         -> Result<()> {
            let &Layer { wofs, bofs } = li.next().expect("one layer per pass");
            let (ow, oh) = (pw >> l, ph >> l);
            let pc = Pc {
                iw: ow * stride,
                ih: oh * stride,
                ow,
                oh,
                wofs,
                bofs,
                ..base
            };
            passes.push(k.pass(
                "mask conv",
                &conv_src(ci.div_ceil(4), stride as i32, dil, extra),
                &[(0, weights, weights), (1, x, x), (2, y, y), (3, z, z)],
                pc,
                [ow.div_ceil(16), oh.div_ceil(16), CH[l] as u32 / 4],
            )?);
            Ok(())
        };
        const ONE: (u32, i32) = (1, 1);
        let no = weights;
        conv(0, 7, ONE, Extra::None, (input, no, lv[0][0]))?;
        for l in 1..5 {
            let [keep, a, b] = lv[l];
            conv(l, CH[l - 1], (2, 1), Extra::None, (lv[l - 1][0], no, a))?;
            conv(l, CH[l], ONE, Extra::None, (a, no, b))?;
            conv(l, CH[l], ONE, Extra::Add, (b, a, keep))?;
        }
        let [x, a, b] = lv[4];
        conv(4, CH[4], (1, 2), Extra::None, (x, no, a))?;
        conv(4, CH[4], ONE, Extra::Add, (a, x, b))?;
        conv(4, CH[4], (1, 4), Extra::None, (b, no, a))?;
        conv(4, CH[4], ONE, Extra::Add, (a, b, x))?;
        let mut below = x;
        for l in (0..4).rev() {
            let [keep, a, b] = lv[l];
            conv(l, CH[l + 1], ONE, Extra::Join(CH[l] / 4), (below, keep, a))?;
            conv(l, CH[l], ONE, Extra::None, (a, no, b))?;
            below = b;
        }
        let &Layer { wofs, bofs } = li.next().expect("one layer per pass");
        passes.push(k.pass(
            "mask last",
            &last_src(CH[0] / 4),
            &[(0, weights, weights), (1, below, below), (2, masks, masks)],
            Pc { wofs, bofs, ..base },
            [pw.div_ceil(32), ph.div_ceil(8), 1],
        )?);
        let median = k.pass(
            "mask median",
            &format!("{HEAD}{MEDIAN}"),
            &[(0, masks, masks), (1, out, out)],
            base,
            [pw.div_ceil(32), ph.div_ceil(8), 1],
        )?;
        k.upload(weights, &words)?;
        Ok(MaskNet {
            k,
            small,
            passes,
            median,
            out,
            slots,
            width: pw,
            height: ph,
            used: sh,
        })
    }

    /// Bytes of a finished mask.
    pub fn bytes(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// Starts one step; every part is optional:
    /// - `frame`: its number and its NV12 buffer (STORAGE usage), remembered for `slots` frames;
    /// - `look`: makes the mask of the first of these frames; the others are its neighbours
    ///   -4, -1, +1, +4;
    /// - `finish`: the middle value of the masks of these five frames goes to the buffers.
    ///
    /// `wait` before using a finished mask and before changing the frame's buffer (the next `run`
    /// waits by itself).
    pub fn run(
        &mut self,
        frame: Option<(u64, vk::Buffer)>,
        look: Option<[u64; 5]>,
        finish: Option<([u64; 5], &[vk::Buffer])>,
    ) -> Result<()> {
        self.k.wait()?;
        if frame.is_none() && look.is_none() && finish.is_none() {
            return Ok(());
        }
        let slot = |f: u64| (f % self.slots as u64) as u32;
        if let Some((n, b)) = frame {
            self.small.pc.slot[0] = slot(n);
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(b)
                .range(vk::WHOLE_SIZE)];
            let w = [vk::WriteDescriptorSet::default()
                .dst_set(self.small.sets[0])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)];
            // no command buffer using the set is running (waited above)
            unsafe { self.k.gpu.device.update_descriptor_sets(&w, &[]) };
        }
        if let Some(f) = look {
            self.passes[0].pc.slot = f.map(slot);
            let last = self.passes.len() - 1;
            self.passes[last].pc.slot[0] = (f[0] % MASKS) as u32;
        }
        if let Some((f, _)) = finish {
            self.median.pc.slot = f.map(|n| (n % MASKS) as u32);
        }
        let all = [vk::BufferCopy::default().size(self.bytes())];
        self.k.submit(|d, cb| {
            Kit::barrier(d, cb);
            if frame.is_some() {
                self.k.run(cb, &self.small, 0);
                Kit::barrier(d, cb);
            }
            if look.is_some() {
                for p in &self.passes {
                    self.k.run(cb, p, 0);
                    Kit::barrier(d, cb);
                }
            }
            if let Some((_, to)) = finish {
                self.k.run(cb, &self.median, 0);
                Kit::barrier(d, cb);
                for b in to {
                    unsafe { d.cmd_copy_buffer(cb, self.k.bufs[self.out].buf, *b, &all) };
                }
                Kit::barrier(d, cb);
            }
        })?;
        self.k.pending = true;
        Ok(())
    }

    pub fn wait(&mut self) -> Result<()> {
        self.k.wait()
    }
}

/// The order of work: which mask is made when, a few frames ahead of the blur.
///
/// Step t takes frame t, looks at frame t - 4s (s = frames per sixtieth of a second; its
/// neighbours up to t are there) and finishes the mask of frame t - 4s - 2.
pub struct Ahead {
    pub net: MaskNet,
    s: u64,
    /// next step
    t: u64,
    /// first frames of the scenes (0 first)
    scenes: Vec<u64>,
    /// number of frames, once the end is known
    count: Option<u64>,
}

impl Ahead {
    /// frames that must be readable ahead of the one that is blurred
    pub fn frames(s: u32) -> usize {
        4 * s as usize + 3
    }

    pub fn new(
        gpu: Arc<Gpu>,
        size: (u32, u32),
        buffer: (u32, u32),
        frames_per_60th: u32,
    ) -> Result<Ahead> {
        let s = frames_per_60th.max(1);
        Ok(Ahead {
            net: MaskNet::new(gpu, size, buffer, 8 * s + 1)?,
            s: s as u64,
            t: 0,
            scenes: vec![0],
            count: None,
        })
    }

    /// the same for this clip
    pub fn waiting(&self) -> usize {
        Self::frames(self.s as u32)
    }

    /// Whether another step is needed before frame `j` is pushed into the engine (which then
    /// blurs frame j - 1). That mask is then complete; the one of `j` is being made meanwhile.
    pub fn behind(&self, j: u64) -> bool {
        self.t <= j + 4 * self.s + 2
    }

    /// frame `n`, or the nearest one of `of`'s scene
    fn near(&self, of: u64, n: i64) -> u64 {
        near(&self.scenes, self.count, of, n)
    }

    /// The next step. `frame`: the next frame's buffer (STORAGE usage) and whether a new scene
    /// starts with it, None after the end. `to`: where the finished mask of a frame goes.
    pub fn step(
        &mut self,
        frame: Option<(vk::Buffer, bool)>,
        to: impl FnOnce(u64) -> Result<Vec<vk::Buffer>>,
    ) -> Result<()> {
        let t = self.t;
        match frame {
            Some((_, true)) if t > 0 => self.scenes.push(t),
            None if self.count.is_none() => self.count = Some(t),
            _ => {}
        }
        self.t += 1;
        let there = |n: &u64| self.count.is_none_or(|c| *n < c);
        let look = t
            .checked_sub(4 * self.s)
            .filter(there)
            .map(|n| [0i64, -4, -1, 1, 4].map(|o| self.near(n, n as i64 + o * self.s as i64)));
        let done = t.checked_sub(4 * self.s + 2).filter(there);
        let bufs = match done {
            Some(i) => to(i)?,
            None => vec![],
        };
        let finish = done.map(|i| {
            (
                [-2i64, -1, 0, 1, 2].map(|o| self.near(i, i as i64 + o)),
                &bufs[..],
            )
        });
        self.net.run(frame.map(|f| (t, f.0)), look, finish)
    }
}

fn near(scenes: &[u64], count: Option<u64>, of: u64, n: i64) -> u64 {
    let k = scenes.partition_point(|&a| a <= of);
    let first = scenes[k - 1];
    let end = scenes.get(k).copied().or(count).unwrap_or(u64::MAX);
    (n.max(first as i64) as u64).min(end - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sizes() {
        assert_eq!(small_size(2560, 1440), (1280, 720));
        assert_eq!(small_size(3440, 1440), (1280, 536));
        assert_eq!(small_size(1080, 1920), (720, 1280));
        assert_eq!(small_size(1080, 1080), (1280, 1280));
        assert_eq!(small_size(100, 4000), (32, 1280));
    }

    #[test]
    fn neighbours_stay_in_their_scene() {
        let s = [0, 10, 12];
        assert_eq!(
            [-4, -1, 1, 4].map(|o| near(&s, None, 5, 5 + o)),
            [1, 4, 6, 9]
        );
        assert_eq!(
            [-4, -1, 1, 4].map(|o| near(&s, None, 8, 8 + o)),
            [4, 7, 9, 9]
        );
        assert_eq!(
            [-4, -1, 1, 4].map(|o| near(&s, None, 10, 10 + o)),
            [10, 10, 11, 11]
        );
        assert_eq!(
            [-4, -1, 1, 4].map(|o| near(&s, Some(15), 13, 13 + o)),
            [12, 12, 14, 14]
        );
        assert_eq!([-2, 0, 2].map(|o| near(&[0], Some(1), 0, o)), [0, 0, 0]);
    }

    /// FMB_MASK_TEST="frames.nv12;out.gray;W;H": five frames (t-4, t-1, t, t+1, t+4) -> the mask of t
    #[test]
    #[ignore = "needs a GPU and files"]
    fn one_mask() {
        let v = std::env::var("FMB_MASK_TEST").unwrap();
        let v: Vec<&str> = v.split(';').collect();
        let (w, h): (u32, u32) = (v[2].parse().unwrap(), v[3].parse().unwrap());
        let gpu = Arc::new(Gpu::new(None).unwrap());
        let t = std::time::Instant::now();
        let mut n = MaskNet::new(gpu.clone(), (w, h), (w, h), 9).unwrap();
        println!("start-up {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        let size = (w * h * 3 / 2) as usize;
        let d = std::fs::read(v[0]).unwrap();
        assert_eq!(d.len(), size * 5);
        let u = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let b = gpu.create_buffer(size as u64, u, true, true).unwrap();
        for (i, f) in d.chunks_exact(size).enumerate() {
            n.wait().unwrap();
            unsafe { std::ptr::copy_nonoverlapping(f.as_ptr(), b.ptr, size) };
            n.run(Some((i as u64, b.buf)), None, None).unwrap();
        }
        n.wait().unwrap();
        let bytes = (n.width * n.height) as u64;
        let u = vk::BufferUsageFlags::TRANSFER_DST;
        let o = gpu.create_buffer(bytes, u, true, true).unwrap();
        n.run(None, Some([2, 0, 1, 3, 4]), Some(([2; 5], &[o.buf])))
            .unwrap();
        n.wait().unwrap();
        let s = unsafe { std::slice::from_raw_parts(o.ptr, (n.width * n.used) as usize) };
        std::fs::write(v[1], s).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..20 {
            n.run(
                Some((4, b.buf)),
                Some([2, 0, 1, 3, 4]),
                Some(([2; 5], &[o.buf])),
            )
            .unwrap();
        }
        n.wait().unwrap();
        println!("{:.1} ms per mask", t.elapsed().as_secs_f64() * 50.0);
        gpu.destroy_buffer(&b);
        gpu.destroy_buffer(&o);
    }
}
