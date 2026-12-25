//! Quality mode: the picture halfway between two frames, by the RIFE v4.6 network
//! (hzwer/Practical-RIFE, weights as converted by nihui/rife-ncnn-vulkan, both MIT; see
//! assets/rife/README.md), run with plain compute shaders on the engine's device.
//!
//! The network estimates, coarse to fine (1/8, 1/4, 1/2, 1), the motion from the middle picture
//! to both frames and a blend mask. Each of its four blocks is two convolutions with stride 2,
//! eight residual 3x3 convolutions and one transposed convolution. Unlike the original, the
//! middle picture is warped from the NV12 planes directly, so colours never take a detour.
//!
//! Features are stored in planes of 4 channels = 2 x u32 (half floats): neighbouring threads then
//! read neighbouring memory (interleaved channels were several times slower). The arithmetic
//! is f32. One convolution thread computes 4 output channels of 2x2 pixels, so every weight
//! that is read serves 4 pixels.

use crate::gpu::Gpu;
use crate::kit::{Kit, Pass, pack};
use crate::{Error, Result};
use ash::vk;
use std::sync::Arc;

static WEIGHTS: &[u8] = include_bytes!("../assets/rife/rife-v4.6.bin");

/// (input channels, channels, scale) of the four blocks
const BLOCKS: [(usize, usize, u32); 4] = [(7, 192, 8), (12, 128, 4), (12, 96, 2), (12, 64, 1)];

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pc {
    /// true picture size, padded size (multiple of 32)
    w: u32,
    h: u32,
    pw: u32,
    ph: u32,
    /// size of the pass's input and output grids
    iw: u32,
    ih: u32,
    ow: u32,
    oh: u32,
    /// first vec4<u32> of the weights / of the biases
    wofs: u32,
    bofs: u32,
    t: f32,
    pad: u32,
}

/// What the picture between two frames should be
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mid {
    Net,
    /// the new frame itself
    Copy,
}

pub struct Net {
    k: Kit,
    /// frame bytes on the device, by parity
    nv: [usize; 2],
    out: usize,
    check: usize,
    to_rgb: Pass<Pc>,
    passes: Vec<Pass<Pc>>,
    mix: Pass<Pc>,
    frame_bytes: u64,
    frames: u64,
}

const HEAD: &str = r#"
struct Pc { w: u32, h: u32, pw: u32, ph: u32, iw: u32, ih: u32, ow: u32, oh: u32, wofs: u32, bofs: u32, t: f32, pad: u32 }
var<immediate> pc: Pc;
"#;

/// 3x3 convolution, `ci`/`co` in groups of 4 channels; residual: + input before the activation
fn conv_src(ci: usize, stride: usize, residual: bool) -> String {
    let n = if stride == 1 { 4 } else { 5 };
    let mut s = String::from(HEAD);
    s += "@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec2<u32>>;
fn up(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn mm(k: u32) -> mat4x4<f32> { let a = W[k]; let b = W[k + 1u]; return mat4x4<f32>(up(a.xy), up(a.zw), up(b.xy), up(b.zw)); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 2u >= pc.ow || g.y * 2u >= pc.oh) { return; }
";
    s += &format!(
        "    let CI = {ci}u; let o = vec2<i32>(g.xy) * {};\n",
        2 * stride
    );
    for i in 0..n {
        s += &format!(
            "    let x{i} = o.x + {i} - 1; let fx{i} = select(0.0, 1.0, x{i} >= 0 && x{i} < i32(pc.iw)); let cx{i} = u32(clamp(x{i}, 0, i32(pc.iw) - 1));
    let y{i} = o.y + {i} - 1; let fy{i} = select(0.0, 1.0, y{i} >= 0 && y{i} < i32(pc.ih)); let cy{i} = u32(clamp(y{i}, 0, i32(pc.ih) - 1)) * pc.iw;\n"
        );
    }
    s += "    let bias = bitcast<vec4<f32>>(W[pc.bofs + g.z]);\n";
    for a in 0..4 {
        s += &format!("    var a{a} = bias;\n");
    }
    s += "    var wp = pc.wofs + g.z * CI * 18u;\n    for (var c = 0u; c < CI; c = c + 1u) {\n        let cp = c * pc.iw * pc.ih;\n";
    for y in 0..n {
        for x in 0..n {
            s += &format!("        let v{y}{x} = up(X[cp + cy{y} + cx{x}]) * (fx{x} * fy{y});\n");
        }
    }
    for k in 0..9 {
        let (kx, ky) = (k % 3, k / 3);
        s += &format!("        {{ let m = mm(wp + {}u);", k * 2);
        for a in 0..4 {
            let (px, py) = (a % 2, a / 2);
            s += &format!(" a{a} += m * v{}{};", py * stride + ky, px * stride + kx);
        }
        s += " }\n";
    }
    s += "        wp += 18u;\n    }\n";
    for a in 0..4 {
        let (px, py) = (a % 2, a / 2);
        if residual {
            s += &format!(
                "    a{a} += up(X[g.z * pc.iw * pc.ih + cy{} + cx{}]);\n",
                py + 1,
                px + 1
            );
        }
        // (no even-size assumption: the grids of the smallest block can be odd)
        s += &format!(
            "    if (g.x * 2u + {px}u < pc.ow && g.y * 2u + {py}u < pc.oh) {{ let r = max(a{a}, a{a} * 0.2); Y[(g.z * pc.oh + g.y * 2u + {py}u) * pc.ow + g.x * 2u + {px}u] = vec2<u32>(pack2x16float(r.xy), pack2x16float(r.zw)); }}\n"
        );
    }
    s + "}\n"
}

/// 4x4 transposed convolution with stride 2, then the 2x pixel shuffle: output texel (u, v)
/// holds, per output channel p, its 2x2 pixels in one vec4
fn deconv_src(ci: usize) -> String {
    format!(
        "{HEAD}
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<f32>>;
fn up(v: vec2<u32>) -> vec4<f32> {{ return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }}
fn mm(k: u32) -> mat4x4<f32> {{ let a = W[k]; let b = W[k + 1u]; return mat4x4<f32>(up(a.xy), up(a.zw), up(b.xy), up(b.zw)); }}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    if (g.x >= pc.ow || g.y >= pc.oh) {{ return; }}
    let CI = {ci}u;
    let i0 = vec2<i32>((g.xy + 1u) / 2u);
    let k0 = (g.xy + 1u) % 2u;
    var a = bitcast<vec4<f32>>(W[pc.bofs + g.z]);
    for (var j = 0u; j < 4u; j = j + 1u) {{
        let d = vec2<u32>(j & 1u, j >> 1u);
        let q = i0 - vec2<i32>(d);
        if (q.x < 0 || q.y < 0 || q.x >= i32(pc.iw) || q.y >= i32(pc.ih)) {{ continue; }}
        let kk = k0 + d * 2u;
        let xb = u32(q.y) * pc.iw + u32(q.x);
        let wb = pc.wofs + g.z * CI * 32u + (kk.y * 4u + kk.x) * 2u;
        for (var c = 0u; c < CI; c = c + 1u) {{
            a += mm(wb + c * 32u) * up(X[xb + c * pc.iw * pc.ih]);
        }}
    }}
    Y[(g.y * pc.ow + g.x) * 5u + g.z] = a;
}}
"
    )
}

/// accumulated motion + mask at padded full-resolution pixel p, from the first `n` blocks
fn acc_src(n: usize, m: u32) -> String {
    let mut s = String::new();
    for (b, (_, _, sc)) in BLOCKS.iter().enumerate().take(n) {
        let sc = sc * m;
        s += &format!(
            "@group(0) @binding({}) var<storage, read> F{b}: array<vec4<f32>>;
fn f{b}(x: u32, y: u32) -> array<f32, 5> {{
    let i = ((y / 2u) * (pc.pw / {}u) + x / 2u) * 5u; let j = (y & 1u) * 2u + (x & 1u);
    return array<f32, 5>(F{b}[i][j], F{b}[i + 1u][j], F{b}[i + 2u][j], F{b}[i + 3u][j], F{b}[i + 4u][j]);
}}\n",
            b + 5,
            sc * 2
        );
    }
    s += "struct Acc { f: vec4<f32>, m: f32 }\nfn acc(p: vec2<f32>) -> Acc {\n    var r = Acc(vec4<f32>(0.0), 0.0);\n";
    for (b, (_, _, sc)) in BLOCKS.iter().enumerate().take(n) {
        let sc = sc * m;
        s += &format!(
            "    {{ let lim = vec2<f32>(f32(pc.pw / {sc}u) - 1.0, f32(pc.ph / {sc}u) - 1.0);
      let q = clamp((p + 0.5) / {sc}.0 - 0.5, vec2<f32>(0.0), lim); let i = floor(q); let t = q - i;
      let a = vec2<u32>(i); let b = min(a + 1u, vec2<u32>(lim));
      let w = vec4<f32>((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
      var v = f{b}(a.x, a.y); r.f += w.x * {sc}.0 * vec4<f32>(v[0], v[1], v[2], v[3]); r.m += w.x * v[4];
      if (w.y > 0.0) {{ v = f{b}(b.x, a.y); r.f += w.y * {sc}.0 * vec4<f32>(v[0], v[1], v[2], v[3]); r.m += w.y * v[4]; }}
      if (w.z > 0.0) {{ v = f{b}(a.x, b.y); r.f += w.z * {sc}.0 * vec4<f32>(v[0], v[1], v[2], v[3]); r.m += w.z * v[4]; }}
      if (w.w > 0.0) {{ v = f{b}(b.x, b.y); r.f += w.w * {sc}.0 * vec4<f32>(v[0], v[1], v[2], v[3]); r.m += w.w * v[4]; }} }}\n"
        );
    }
    s + "    return r;\n}\n"
}

/// input of block b: both frames warped by the motion so far, shrunk to the block's scale
fn prep_src(b: usize, m: u32) -> String {
    let s = BLOCKS[b].2 * m;
    let mut o = String::from(HEAD);
    o += "@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec2<u32>>;
";
    o += &acc_src(b, m);
    for n in ["A", "B"] {
        o += &format!(
            "fn w{n}(p: vec2<f32>) -> vec3<f32> {{
    let lim = vec2<f32>(f32(pc.pw) - 1.0, f32(pc.ph) - 1.0);
    let q = clamp(p, vec2<f32>(0.0), lim); let i = floor(q); let t = q - i;
    let a = vec2<u32>(i); let b = min(a + 1u, vec2<u32>(lim));
    let u = mix(unpack4x8unorm({n}[a.y * pc.pw + a.x]).xyz, unpack4x8unorm({n}[a.y * pc.pw + b.x]).xyz, t.x);
    let v = mix(unpack4x8unorm({n}[b.y * pc.pw + a.x]).xyz, unpack4x8unorm({n}[b.y * pc.pw + b.x]).xyz, t.x);
    return mix(u, v, t.y);
}}\n"
        );
    }
    let taps = if s == 1 { 1 } else { 4 };
    o += &format!(
        "@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    if (g.x >= pc.ow || g.y >= pc.oh) {{ return; }}
    var a = vec3<f32>(0.0); var b = vec3<f32>(0.0); var f = vec4<f32>(0.0); var m = 0.0;
    for (var j = 0u; j < {taps}u; j = j + 1u) {{
        let p = vec2<f32>(g.xy * {s}u + {}u + vec2<u32>(j & 1u, j >> 1u));
        let r = acc(p);
        a += wA(p + r.f.xy); b += wB(p + r.f.zw); f += r.f; m += r.m;
    }}
    let k = 1.0 / {taps}.0; a *= k; b *= k; f *= k / {s}.0; m *= k;
    let i = g.y * pc.ow + g.x; let pl = pc.ow * pc.oh;
    Y[i] = vec2<u32>(pack2x16float(a.xy), pack2x16float(vec2<f32>(a.z, b.x)));
    Y[i + pl] = vec2<u32>(pack2x16float(b.yz), pack2x16float(vec2<f32>(pc.t, m)));
",
        if s == 1 { 0 } else { s / 2 - 1 }
    );
    if b > 0 {
        o += "    Y[i + 2u * pl] = vec2<u32>(pack2x16float(f.xy), pack2x16float(f.zw));\n";
    }
    o + "}\n"
}

/// NV12 (BT.709 limited; exactness is irrelevant, the network only looks for motion) -> RGBA8
const RGB: &str = r#"
@group(0) @binding(1) var<storage, read> N: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
fn by(i: u32) -> f32 { return f32((N[i / 4u] >> (8u * (i & 3u))) & 255u); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= pc.pw || g.y >= pc.ph) { return; }
    let x = min(g.x, pc.w - 1u); let y = min(g.y, pc.h - 1u);
    let c = pc.w * pc.h + (y / 2u) * pc.w + (x & 0xfffffffeu);
    let l = 1.16438 * (by(y * pc.w + x) - 16.0); let u = by(c) - 128.0; let v = by(c + 1u) - 128.0;
    let rgb = vec3<f32>(l + 1.79274 * v, l - 0.21325 * u - 0.53291 * v, l + 2.1124 * u) / 255.0;
    Y[g.y * pc.pw + g.x] = pack4x8unorm(vec4<f32>(rgb, 1.0));
}
"#;

/// `Net::mix` (z = 0 luma, 1 chroma)
const MIX: &str = r#"
@group(0) @binding(0) var<storage, read_write> A: array<u32>;
@group(0) @binding(1) var<storage, read> B: array<u32>;
fn mask(x: u32, y: u32) -> f32 {
    let mw = (pc.w / 4u + 3u) / 4u;
    let c = vec2<u32>(min(x, pc.w / 4u - 1u), min(y, pc.h / 4u - 1u));
    let v = A[pc.w * pc.h * 3u / 8u + c.y * mw + c.x / 4u];
    return f32((v >> (8u * (c.x & 3u))) & 255u) / 255.0;
}
fn mask_at(p: vec2<f32>) -> f32 {
    let q = max(p / 4.0 - 0.5, vec2<f32>(0.0)); let i = floor(q); let t = q - i; let c = vec2<u32>(i);
    return mix(mix(mask(c.x, c.y), mask(c.x + 1u, c.y), t.x), mix(mask(c.x, c.y + 1u), mask(c.x + 1u, c.y + 1u), t.x), t.y);
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 4u >= pc.w || g.y >= select(pc.h / 2u, pc.h, g.z == 0u)) { return; }
    let i = (g.y * pc.w + g.x * 4u + g.z * pc.w * pc.h) / 4u;
    let a = unpack4x8unorm(A[i]); let b = unpack4x8unorm(B[i]);
    var m: vec4<f32>;
    if (g.z == 0u) {
        for (var j = 0u; j < 4u; j = j + 1u) { m[j] = mask_at(vec2<f32>(f32(g.x * 4u + j) + 0.5, f32(g.y) + 0.5)); }
    } else {
        let y = f32(g.y) * 2.0 + 1.0;
        m = vec2<f32>(mask_at(vec2<f32>(f32(g.x * 4u) + 1.0, y)), mask_at(vec2<f32>(f32(g.x * 4u) + 3.0, y))).xxyy;
    }
    if (any(m > vec4<f32>(0.0))) { A[i] = pack4x8unorm(mix(a, b, m)); }
}
"#;

/// Do the two frames agree once they are moved to the middle? Per cell of a 64x36 grid (8x8 points
/// each): the luma difference of the moved frames, and of the frames as they are.
const CHECK: &str = "
@compute @workgroup_size(8, 4, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= 64u || g.y >= 36u) { return; }
    let size = vec2<f32>(f32(pc.w), f32(pc.h));
    var moved = 0.0; var still = 0.0;
    for (var j = 0u; j < 64u; j = j + 1u) {
        let p = floor((vec2<f32>(g.xy) + (vec2<f32>(f32(j & 7u), f32(j >> 3u)) + 0.5) / 8.0) / vec2<f32>(64.0, 36.0) * size);
        let r = acc(p);
        moved += abs(yA(p + r.f.xy) - yB(p + r.f.zw)); still += abs(yA(p) - yB(p));
    }
    let i = (g.y * 64u + g.x) * 2u;
    Y[i] = u32(moved / 64.0 * 256.0); Y[i + 1u] = u32(still / 64.0 * 256.0);
}
";
const CHECK_WORDS: usize = 64 * 36 * 2;

/// Shares of the older frame, the newer frame (both moved) and of each frame as it is
const MOVED: &str = "
fn weights(p: vec2<f32>, r: Acc) -> vec3<f32> { let m = 1.0 / (1.0 + exp(-r.m)); return vec3<f32>(m, 1.0 - m, 0.0); }
";
const STILL: &str = "
@group(0) @binding(4) var<storage, read> K: array<u32>;
fn overlay(p: vec2<f32>) -> bool {
    let c = vec2<u32>(clamp(round(p), vec2<f32>(0.0), vec2<f32>(f32(pc.w) - 1.0, f32(pc.h) - 1.0)));
    let i = c.y * pc.w + c.x; return ((K[i / 32u] >> (i & 31u)) & 1u) != 0u;
}
fn weights(p: vec2<f32>, r: Acc) -> vec3<f32> {
    if (overlay(p)) { return vec3<f32>(0.0, 0.0, 0.5); }
    let m = 1.0 / (1.0 + exp(-r.m));
    let a = select(m, 0.0, overlay(p + r.f.xy)); let b = select(1.0 - m, 0.0, overlay(p + r.f.zw));
    if (a + b < 0.02) { return vec3<f32>(m, 1.0 - m, 0.0); }
    return vec3<f32>(a, b, 0.0) / (a + b);
}
";

/// What stays exactly where it is although the picture moves: letters, a crosshair, the outlines
/// of a HUD. C counts per pixel for how many frames it has not changed while there was an edge
/// next to it (flat, dark scenery does not change either); without an edge the count stays, so
/// that white letters survive a white wall. A pixel is part of an overlay when that is long
/// enough. The first pass counts, the second one writes one bit per pixel into K, two pixels
/// wider than what it found.
const KEEP: &str = "
@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read_write> C: array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 4u >= pc.w || g.y >= pc.h) { return; }
    let ww = pc.w / 4u; let i = g.y * ww + g.x;
    var lo = vec4<f32>(255.0); var hi = vec4<f32>(0.0);
    for (var y = 0u; y < 3u; y = y + 1u) {
        let row = u32(clamp(i32(g.y + y) - 1, 0, i32(pc.h) - 1)) * ww;
        let m = unpack4x8unorm(B[row + g.x]) * 255.0;
        let l = unpack4x8unorm(B[row + max(g.x, 1u) - 1u]).w * 255.0; let r = unpack4x8unorm(B[row + min(g.x + 1u, ww - 1u)]).x * 255.0;
        let a = vec4<f32>(l, m.xyz); let b = vec4<f32>(m.yzw, r);
        lo = min(lo, min(m, min(a, b))); hi = max(hi, max(m, max(a, b)));
    }
    let d = abs(unpack4x8unorm(A[i]) - unpack4x8unorm(B[i])) * 255.0;
    var c = unpack4x8unorm(C[i]) * 255.0;
    c = select(c, min(c + 1.0, vec4<f32>(60.0)), hi - lo >= vec4<f32>(24.0));
    C[i] = pack4x8unorm(select(select(vec4<f32>(0.0), max(c - 3.0, vec4<f32>(0.0)), d < vec4<f32>(16.0)), c, d < vec4<f32>(9.0)) / 255.0);
}
";
const KEEP_BITS: &str = "
@group(0) @binding(3) var<storage, read> C: array<u32>;
@group(0) @binding(4) var<storage, read_write> K: array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x * 32u >= pc.w || g.y >= pc.h) { return; }
    // columns: does any of the 5 lines hold an overlay pixel?
    var col: array<bool, 40>;
    for (var y = 0; y < 5; y = y + 1) {
        let row = u32(clamp(i32(g.y) + y - 2, 0, i32(pc.h) - 1)) * (pc.w / 4u);
        for (var k = 0; k < 10; k = k + 1) {
            let x = i32(g.x) * 8 + k - 1;
            if (x < 0 || x >= i32(pc.w / 4u)) { continue; }
            let v = unpack4x8unorm(C[row + u32(x)]) * 255.0 >= vec4<f32>(8.0);
            for (var j = 0; j < 4; j = j + 1) { if (v[j]) { col[k * 4 + j] = true; } }
        }
    }
    var word = 0u;
    for (var x = 0; x < 32; x = x + 1) {
        if (col[x + 2] || col[x + 3] || col[x + 4] || col[x + 5] || col[x + 6]) { word |= 1u << u32(x); }
    }
    K[(g.y * pc.w) / 32u + g.x] = word;
}
";

/// the middle picture: both frames' NV12 planes warped and blended (z = 0 luma, 1 chroma)
fn out_src(m: u32, check: bool, still: bool) -> String {
    let mut o = String::from(HEAD);
    o += "@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y: array<u32>;
";
    o += &acc_src(4, m);
    for n in ["A", "B"] {
        o += &format!(
            "fn b{n}(i: u32) -> f32 {{ return f32(({n}[i / 4u] >> (8u * (i & 3u))) & 255u); }}
fn y{n}(p: vec2<f32>) -> f32 {{
    let lim = vec2<f32>(f32(pc.w) - 1.0, f32(pc.h) - 1.0);
    let q = clamp(p, vec2<f32>(0.0), lim); let i = floor(q); let t = q - i;
    let a = vec2<u32>(i); let b = min(a + 1u, vec2<u32>(lim));
    return mix(mix(b{n}(a.y * pc.w + a.x), b{n}(a.y * pc.w + b.x), t.x), mix(b{n}(b.y * pc.w + a.x), b{n}(b.y * pc.w + b.x), t.x), t.y);
}}
fn c{n}(p: vec2<f32>) -> vec2<f32> {{
    let lim = vec2<f32>(f32(pc.w / 2u) - 1.0, f32(pc.h / 2u) - 1.0);
    let q = clamp(p, vec2<f32>(0.0), lim); let i = floor(q); let t = q - i;
    let a = vec2<u32>(i); let b = min(a + 1u, vec2<u32>(lim)); let o = pc.w * pc.h;
    let i0 = o + a.y * pc.w; let i1 = o + b.y * pc.w; let xa = a.x * 2u; let xb = b.x * 2u;
    return mix(mix(vec2<f32>(b{n}(i0 + xa), b{n}(i0 + xa + 1u)), vec2<f32>(b{n}(i0 + xb), b{n}(i0 + xb + 1u)), t.x),
               mix(vec2<f32>(b{n}(i1 + xa), b{n}(i1 + xa + 1u)), vec2<f32>(b{n}(i1 + xb), b{n}(i1 + xb + 1u)), t.x), t.y);
}}\n"
        );
    }
    if check {
        return o + CHECK;
    }
    // `still`: the overlay (see KEEP) is taken from the two frames as it is, and nowhere else is
    // drawn with pixels of it: the network drags letters along when the scenery behind them moves
    // fast, which nobody sees in a mixed picture but does see when it is shown by itself.
    o + if still { STILL } else { MOVED } + "fn r8(v: f32) -> u32 { return u32(clamp(round(v), 0.0, 255.0)); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let x = g.x * 4u;
    if (x >= pc.w) { return; }
    var word = 0u;
    if (g.z == 0u) {
        if (g.y >= pc.h) { return; }
        for (var j = 0u; j < 4u; j = j + 1u) {
            let p = vec2<f32>(f32(x + j), f32(g.y));
            let r = acc(p); let w = weights(p, r);
            word |= r8(yA(p + r.f.xy) * w.x + yB(p + r.f.zw) * w.y + (yA(p) + yB(p)) * w.z) << (8u * j);
        }
        Y[(g.y * pc.w + x) / 4u] = word;
        return;
    }
    if (g.y >= pc.h / 2u) { return; }
    for (var j = 0u; j < 2u; j = j + 1u) {
        let c = vec2<f32>(f32(x / 2u + j), f32(g.y));
        let r = acc(c * 2.0 + 0.5); let w = weights(c * 2.0 + 0.5, r);
        let v = cA(c + 0.5 * r.f.xy) * w.x + cB(c + 0.5 * r.f.zw) * w.y + (cA(c) + cB(c)) * w.z;
        word |= (r8(v.x) | (r8(v.y) << 8u)) << (16u * j);
    }
    Y[(pc.w * pc.h + g.y * pc.w + x) / 4u] = word;
}
"
}

impl Net {
    /// `w`/`h`: size of the NV12 frames (w a multiple of 4, h even: the engine's padded size)
    /// `still`: the pictures are shown by themselves, keep what stands still exactly as it is
    pub fn new(gpu: Arc<Gpu>, w: u32, h: u32, still: bool) -> Result<Net> {
        // The motion is searched at 1/m of the size: at 1440p 1/2 measured as good as the full
        // size against 120 fps references and costs a quarter. (FMB_NET_SCALE for tests.)
        let m: u32 = std::env::var("FMB_NET_SCALE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(if w.min(h) >= 900 { 2 } else { 1 });
        let (pw, ph) = (w.next_multiple_of(32 * m), h.next_multiple_of(32 * m));
        // --- weights ---
        let mut src = WEIGHTS;
        let mut packed: Vec<u32> = Vec::with_capacity(WEIGHTS.len() / 4 + 4096);
        let mut layers = vec![];
        for (ci, c, _) in BLOCKS {
            layers.push(pack(&mut src, &mut packed, ci, c / 2, 9)?);
            layers.push(pack(&mut src, &mut packed, c / 2, c, 9)?);
            for _ in 0..8 {
                layers.push(pack(&mut src, &mut packed, c, c, 9)?);
            }
            // (ncnn stores a transposed convolution as [out][in][k] too)
            layers.push(pack(&mut src, &mut packed, c, 24, 16)?);
        }
        if !src.is_empty() {
            return Err(Error("the network file has an unexpected size".into()));
        }

        let mut n = Net {
            k: Kit::new(gpu.clone(), std::mem::size_of::<Pc>() as u32)?,
            nv: [0; 2],
            out: 0,
            check: 0,
            to_rgb: Pass {
                pipe: vk::Pipeline::null(),
                sets: [vk::DescriptorSet::null(); 2],
                pc: Pc::default(),
                groups: [0; 3],
            },
            passes: vec![],
            mix: Pass {
                pipe: vk::Pipeline::null(),
                sets: [vk::DescriptorSet::null(); 2],
                pc: Pc::default(),
                groups: [0; 3],
            },
            frame_bytes: w as u64 * h as u64 * 3 / 2,
            frames: 0,
        };
        let sb = vk::BufferUsageFlags::STORAGE_BUFFER;
        let (tdst, tsrc) = (
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::BufferUsageFlags::TRANSFER_SRC,
        );
        let mut buf = |bytes: u64, usage| -> Result<usize> {
            n.k.bufs
                .push(gpu.create_buffer(bytes, usage, false, false)?);
            Ok(n.k.bufs.len() - 1)
        };
        let px = pw as u64 * ph as u64;
        let weights = buf(packed.len() as u64 * 4, sb | tdst)?;
        let nv = [
            buf(n.frame_bytes, sb | tdst)?,
            buf(n.frame_bytes, sb | tdst)?,
        ];
        let rgb = [buf(px * 4, sb)?, buf(px * 4, sb)?];
        // features (8 bytes per 4 channels), sized for the largest block
        let x = buf(px * 3 * 8, sb)?;
        let c1 = buf(px / 4 * 8 * 8, sb)?;
        let c2 = [buf(px / 16 * 16 * 8, sb)?, buf(px / 16 * 16 * 8, sb)?];
        let mut flows = vec![];
        for (_, _, s) in BLOCKS {
            let s = s * m;
            flows.push(buf(px / (s as u64 * s as u64) / 4 * 5 * 16, sb)?);
        }
        let out = buf(n.frame_bytes, sb | tsrc)?;
        n.nv = nv;
        n.out = out;
        n.k.bufs
            .push(gpu.create_buffer(CHECK_WORDS as u64 * 4, sb, true, true)?);
        let check = n.k.bufs.len() - 1;
        n.check = check;

        // --- passes ---
        let base = Pc {
            w,
            h,
            pw,
            ph,
            t: 0.5,
            ..Default::default()
        };
        // (binding, buffer when the newest frame has parity 0, parity 1)
        let same = |b: u32, i: usize| (b, i, i);
        let p = n.k.pass(
            "net rgb",
            &format!("{HEAD}{RGB}"),
            &[(1, nv[0], nv[1]), (2, rgb[0], rgb[1])],
            base,
            [pw.div_ceil(8), ph.div_ceil(8), 1],
        )?;
        n.to_rgb = p;
        let mut li = layers.iter();
        for (b, &(ci, c, s)) in BLOCKS.iter().enumerate() {
            let s = s * m;
            // A = the older frame
            let older = |v: [usize; 2]| (1u32, v[1], v[0]);
            let newer = |v: [usize; 2]| (2u32, v[0], v[1]);
            let (iw, ih) = (pw / s, ph / s);
            let mut binds = vec![older(rgb), newer(rgb), same(3, x)];
            for (k, f) in flows.iter().enumerate().take(b) {
                binds.push(same(5 + k as u32, *f));
            }
            let pc = Pc {
                ow: iw,
                oh: ih,
                ..base
            };
            let p = n.k.pass(
                "net prep",
                &prep_src(b, m),
                &binds,
                pc,
                [iw.div_ceil(8), ih.div_ceil(8), 1],
            )?;
            n.passes.push(p);
            // convolutions
            let (hw, hh, qw, qh) = (iw / 2, ih / 2, iw / 4, ih / 4);
            let mut conv = |n: &mut Net,
                            (cin, cout): (usize, usize),
                            stride: usize,
                            residual: bool,
                            from: usize,
                            to: usize,
                            (iw, ih, ow, oh): (u32, u32, u32, u32)|
             -> Result<()> {
                let l = li.next().expect("one layer per pass");
                let (c4i, c4o) = (cin.div_ceil(4), cout / 4);
                let src = conv_src(c4i, stride, residual);
                let pc = Pc {
                    iw,
                    ih,
                    ow,
                    oh,
                    wofs: l.wofs,
                    bofs: l.bofs,
                    ..base
                };
                let p = n.k.pass(
                    "net conv",
                    &src,
                    &[same(0, weights), same(1, from), same(2, to)],
                    pc,
                    [ow.div_ceil(16), oh.div_ceil(16), c4o as u32],
                )?;
                n.passes.push(p);
                Ok(())
            };
            conv(&mut n, (ci, c / 2), 2, false, x, c1, (iw, ih, hw, hh))?;
            conv(&mut n, (c / 2, c), 2, false, c1, c2[0], (hw, hh, qw, qh))?;
            for k in 0..8 {
                conv(
                    &mut n,
                    (c, c),
                    1,
                    true,
                    c2[k % 2],
                    c2[(k + 1) % 2],
                    (qw, qh, qw, qh),
                )?;
            }
            let l = li.next().expect("one layer per pass");
            let pc = Pc {
                iw: qw,
                ih: qh,
                ow: hw,
                oh: hh,
                wofs: l.wofs,
                bofs: l.bofs,
                ..base
            };
            let p = n.k.pass(
                "net deconv",
                &deconv_src(c / 4),
                &[same(0, weights), same(1, c2[0]), same(2, flows[b])],
                pc,
                [hw.div_ceil(8), hh.div_ceil(8), 5],
            )?;
            n.passes.push(p);
        }
        // (a word of K holds 32 pixels of one line)
        let still = still && w.is_multiple_of(32) && std::env::var_os("FMB_NET_STILL").is_none();
        let mut binds = vec![(1, nv[1], nv[0]), (2, nv[0], nv[1]), same(3, out)];
        let mut bits = 0;
        if still {
            let luma = w as u64 * h as u64;
            n.k.bufs
                .push(gpu.create_buffer(luma, sb | tdst, false, false)?);
            n.k.bufs
                .push(gpu.create_buffer(luma / 8, sb, false, false)?);
            let count = n.k.bufs.len() - 2;
            bits = count + 1;
            n.k.upload(count, &vec![0; luma as usize / 4])?;
            let p = n.k.pass(
                "net keep",
                &format!("{HEAD}{KEEP}"),
                &[(1, nv[1], nv[0]), (2, nv[0], nv[1]), same(3, count)],
                base,
                [w.div_ceil(32), h.div_ceil(8), 1],
            )?;
            n.passes.push(p);
            let p = n.k.pass(
                "net keep bits",
                &format!("{HEAD}{KEEP_BITS}"),
                &[same(3, count), same(4, bits)],
                base,
                [w.div_ceil(256), h.div_ceil(8), 1],
            )?;
            n.passes.push(p);
        }
        for (k, f) in flows.iter().enumerate() {
            binds.push(same(5 + k as u32, *f));
        }
        let mut out_binds = binds.clone();
        if still {
            out_binds.push(same(4, bits));
        }
        let p = n.k.pass(
            "net out",
            &out_src(m, false, still),
            &out_binds,
            base,
            [w.div_ceil(32), h.div_ceil(8), 2],
        )?;
        n.passes.push(p);
        binds[2] = same(3, check);
        let p = n.k.pass(
            "net check",
            &out_src(m, true, false),
            &binds,
            base,
            [8, 9, 1],
        )?;
        n.passes.push(p);

        // (its buffers are set by `mix`)
        n.mix = n.k.pass(
            "net mix",
            &format!("{HEAD}{MIX}"),
            &[same(0, out)],
            base,
            [w.div_ceil(32), h.div_ceil(8), 2],
        )?;

        n.k.upload(weights, &packed)?;
        Ok(n)
    }

    /// Takes the next frame (NV12 bytes in `src`, a buffer with TRANSFER_SRC usage) and starts
    /// writing: the picture halfway between the previous frame and this one to `mid`, and this
    /// frame itself to `copy` (both TRANSFER_DST). `wait` before using them, before changing
    /// `src`, and before the next call.
    pub fn next(
        &mut self,
        src: vk::Buffer,
        mid: Option<(vk::Buffer, Mid)>,
        copy: Option<vk::Buffer>,
    ) -> Result<()> {
        self.wait()?;
        let par = (self.frames % 2) as usize;
        let mid = mid.filter(|_| self.frames > 0);
        let full = [vk::BufferCopy::default().size(self.frame_bytes)];
        self.k.submit(|d, cb| {
            unsafe {
                d.cmd_copy_buffer(cb, src, self.k.bufs[self.nv[par]].buf, &full);
                if let Some(c) = copy {
                    d.cmd_copy_buffer(cb, src, c, &full);
                }
                if let Some((m, Mid::Copy)) = mid {
                    d.cmd_copy_buffer(cb, src, m, &full);
                }
            }
            Kit::barrier(d, cb);
            self.k.run(cb, &self.to_rgb, par);
            if let Some((m, Mid::Net)) = mid {
                let stamp = |i: u32| {
                    if self.k.ts != vk::QueryPool::null() {
                        let st = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
                        unsafe { d.cmd_write_timestamp(cb, st, self.k.ts, i) };
                    }
                };
                if self.k.ts != vk::QueryPool::null() {
                    unsafe { d.cmd_reset_query_pool(cb, self.k.ts, 0, 128) };
                }
                stamp(0);
                for (i, p) in self.passes.iter().enumerate() {
                    Kit::barrier(d, cb);
                    self.k.run(cb, p, par);
                    stamp(i as u32 + 1);
                }
                Kit::barrier(d, cb);
                unsafe { d.cmd_copy_buffer(cb, self.k.bufs[self.out].buf, m, &full) };
            }
            Kit::barrier(d, cb);
        })?;
        self.k.pending = true;
        self.frames += 1;
        Ok(())
    }

    /// After `next` with `Mid::Net` and `wait`: how badly the two frames match in the middle, from
    /// 0 (perfectly) to 1 (moving them there did not help: nothing in common, or too fast).
    pub fn mismatch(&self) -> f32 {
        let p = self.k.bufs[self.check].ptr as *const u32;
        // written by the last submission, which has finished
        let v = unsafe { std::slice::from_raw_parts(p, CHECK_WORDS) };
        let sum = |k: usize| v.iter().skip(k).step_by(2).map(|&x| x as f64).sum::<f64>();
        let cells = (CHECK_WORDS / 2) as f64 * 256.0;
        // (+1: noise in a still picture is no mismatch)
        (sum(0) / cells / (sum(1) / cells + 1.0)) as f32
    }

    /// Starts mixing: `a` (NV12 bytes, then one mask byte per 4x4 pixels) moves towards `b` (NV12
    /// bytes) as far as the mask says. Both need STORAGE usage; `wait` before touching either.
    pub fn mix(&mut self, a: vk::Buffer, b: vk::Buffer) -> Result<()> {
        self.wait()?;
        let set = self.mix.sets[0];
        for (i, x) in [(0, a), (1, b)] {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(x)
                .range(vk::WHOLE_SIZE)];
            let w = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)];
            // no command buffer using the set is running (waited above)
            unsafe { self.k.gpu.device.update_descriptor_sets(&w, &[]) };
        }
        self.k.submit(|d, cb| {
            Kit::barrier(d, cb);
            self.k.run(cb, &self.mix, 0);
            Kit::barrier(d, cb);
        })?;
        self.k.pending = true;
        Ok(())
    }

    /// Starts copying a frame; `wait` before using it.
    pub fn copy(&mut self, src: vk::Buffer, to: vk::Buffer) -> Result<()> {
        self.wait()?;
        let full = [vk::BufferCopy::default().size(self.frame_bytes)];
        self.k.submit(|d, cb| {
            unsafe { d.cmd_copy_buffer(cb, src, to, &full) };
            Kit::barrier(d, cb);
        })?;
        self.k.pending = true;
        Ok(())
    }

    pub fn wait(&mut self) -> Result<()> {
        self.k.wait()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Buffer;

    /// FMB_NET_TEST="a.nv12;b.nv12;out.nv12;W;H": writes the middle picture and prints the time
    #[test]
    #[ignore = "needs a GPU and files"]
    fn middle_picture() {
        let v = std::env::var("FMB_NET_TEST").unwrap();
        let v: Vec<&str> = v.split(';').collect();
        let (w, h): (u32, u32) = (v[3].parse().unwrap(), v[4].parse().unwrap());
        let gpu = Arc::new(Gpu::new(None).unwrap());
        let t = std::time::Instant::now();
        let mut n = Net::new(gpu.clone(), w, h, false).unwrap();
        println!("start-up {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        let u = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let b: Vec<Buffer> = (0..3)
            .map(|_| gpu.create_buffer(n.frame_bytes, u, true, true).unwrap())
            .collect();
        for i in 0..2 {
            let d = std::fs::read(v[i]).unwrap();
            assert_eq!(d.len() as u64, n.frame_bytes);
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), b[i].ptr, d.len()) };
        }
        n.next(b[0].buf, None, None).unwrap();
        n.next(b[1].buf, Some((b[2].buf, Mid::Net)), None).unwrap();
        n.wait().unwrap();
        let o = unsafe { std::slice::from_raw_parts(b[2].ptr, n.frame_bytes as usize) };
        std::fs::write(v[2], o).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..20 {
            n.next(b[1].buf, Some((b[2].buf, Mid::Net)), None).unwrap();
        }
        n.wait().unwrap();
        println!(
            "{:.1} ms per picture",
            t.elapsed().as_secs_f64() * 1e3 / 20.0
        );
        let qi = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(128);
        n.k.ts = unsafe { gpu.device.create_query_pool(&qi, None).unwrap() };
        n.next(b[1].buf, Some((b[2].buf, Mid::Net)), None).unwrap();
        n.wait().unwrap();
        let mut q = vec![0u64; n.passes.len() + 1];
        let f = vk::QueryResultFlags::TYPE_64;
        unsafe {
            gpu.device
                .get_query_pool_results(n.k.ts, 0, &mut q, f)
                .unwrap()
        };
        let ms: Vec<f64> = q
            .windows(2)
            .map(|w| (w[1] - w[0]) as f64 * gpu.timestamp_period_ns as f64 * 1e-6)
            .collect();
        for (i, c) in ms.chunks(12).enumerate() {
            let r = |a: f64| (a * 100.0).round() / 100.0;
            println!(
                "ms block {i}: {:?}",
                c.iter().map(|v| r(*v)).collect::<Vec<_>>()
            );
        }
        for x in &b {
            gpu.destroy_buffer(x);
        }
    }
}
