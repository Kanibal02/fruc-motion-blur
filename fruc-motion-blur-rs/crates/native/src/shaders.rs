//! WGSL compute shaders, compiled to SPIR-V at startup with naga (no glslc on the target PC).

use crate::{Error, Result};

/// Converts the raw optical-flow output (R16G16_S10_5_NV read through an R16G16_SINT view,
/// 1/32 px units) into one RGBA16F image per frame pair: .xy = forward flow anchored on the
/// older frame (A -> B), .zw = backward flow anchored on the newer frame (B -> A), in pixels.
/// Also writes a confidence image per pair from the forward/backward consistency check:
/// .x = confidence of the forward vector (anchored on A), .y = of the backward vector
/// (anchored on B), .z = hardware-cost based confidence (1 when cost is off).
/// Optionally exports the flow as f32 into a host-visible buffer for debugging.
pub const FLOW_CONVERT: &str = r#"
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
var<immediate> pc: ConvPc;

@group(0) @binding(0) var fwd_in: texture_2d<i32>;
@group(0) @binding(1) var bwd_in: texture_2d<i32>;
@group(0) @binding(2) var flow_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> export_buf: array<vec4<f32>>;
@group(0) @binding(4) var conf_out: texture_storage_2d<rgba16float, write>;

fn ld_f(c: vec2<i32>) -> vec2<f32> {
    let cc = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(pc.flow_w) - 1, i32(pc.flow_h) - 1));
    return vec2<f32>(textureLoad(fwd_in, cc, 0).xy) * (1.0 / 32.0);
}
fn ld_b(c: vec2<i32>) -> vec2<f32> {
    let cc = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(pc.flow_w) - 1, i32(pc.flow_h) - 1));
    return vec2<f32>(textureLoad(bwd_in, cc, 0).xy) * (1.0 / 32.0);
}

// consistency of vector v anchored at texel c, checked against the opposite field `other`
fn consistency(c: vec2<i32>, v: vec2<f32>, is_fwd: bool) -> f32 {
    let g = f32(pc.grid);
    let pos = (vec2<f32>(c) + 0.5) * g + v;
    let dims = vec2<f32>(f32(pc.width), f32(pc.height));
    if (pos.x < 0.0 || pos.y < 0.0 || pos.x >= dims.x || pos.y >= dims.y) {
        // target leaves the frame: cannot be verified; the blur rejects out-of-frame fetches
        return 1.0;
    }
    let tc = vec2<i32>(floor(pos / g));
    var o: vec2<f32>;
    if (is_fwd) {
        o = ld_b(tc);
    } else {
        o = ld_f(tc);
    }
    let err = length(v + o);
    let tol = 1.5 + 0.06 * length(v);
    let r = err / tol;
    return exp(-0.5 * r * r);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.flow_w || gid.y >= pc.flow_h) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    let f = ld_f(c);
    let b = ld_b(c);
    let v = vec4<f32>(f, b);
    textureStore(flow_out, c, v);
    let cf = consistency(c, f, true);
    let cb = consistency(c, b, false);
    textureStore(conf_out, c, vec4<f32>(cf, cb, 1.0, 1.0));
    if ((pc.flags & 1u) != 0u) {
        export_buf[gid.y * pc.flow_w + gid.x] = v;
    }
}
"#;

/// HUD / overlay protection v2, all per pixel. Three entry points sharing one layout:
///  main_q     (1/4 res)  block sum of last frame's overlay-edge confidence e
///  main_near  (1/4 res)  soft max of q within ~24 px ("near overlay evidence")
///  main_state (full res) updates the persistent gradient EMAs (L2) and writes the matte:
///      state: .xy = EMA of the luma gradient orientation (double angle, x |g|), .z = peak-hold of |g| (decay 0.93 per moving frame), .w = EMA of 'has a static-flat neighbour'
///      matte: .x = M (soft alpha), .y = L1 (instant static guard), .z = e (overlay edge)
pub const HUD: &str = r#"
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
var<immediate> pc: HudPc;

@group(0) @binding(0) var lin: sampler;
@group(0) @binding(1) var y_p: texture_2d<f32>;
@group(0) @binding(2) var y_c: texture_2d<f32>;
@group(0) @binding(3) var y_n: texture_2d<f32>;
@group(0) @binding(4) var uv_p: texture_2d<f32>;
@group(0) @binding(5) var uv_c: texture_2d<f32>;
@group(0) @binding(6) var uv_n: texture_2d<f32>;
@group(0) @binding(7) var flow_next: texture_2d<f32>;
@group(0) @binding(8) var flow_prev: texture_2d<f32>;
@group(0) @binding(9) var state_prev: texture_2d<f32>;
@group(0) @binding(10) var state_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var q_tex: texture_2d<f32>;
@group(0) @binding(12) var q_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var near_tex: texture_2d<f32>;
@group(0) @binding(14) var near_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var matte_out: texture_storage_2d<rgba8unorm, write>;
// AI Masking: the network's mask, one byte per pixel; pad0 = its width | lines << 16, pad1 = the
// lines that show the picture
@group(0) @binding(20) var<storage, read> ai_buf: array<u32>;
fn ai_at(x: i32, y: i32) -> f32 {
    let w = pc.pad0 & 0xffffu;
    let i = u32(clamp(y, 0, i32(pc.pad1) - 1)) * w + u32(clamp(x, 0, i32(w) - 1));
    return f32((ai_buf[i / 4u] >> (8u * (i & 3u))) & 255u) / 255.0;
}
@compute @workgroup_size(16, 16, 1)
fn main_ai(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.width || gid.y >= pc.height) {
        return;
    }
    // grid, sens = the visible width and height here
    let p = (vec2<f32>(gid.xy) + 0.5) * vec2<f32>(f32(pc.pad0 & 0xffffu) / pc.grid, pc.pad1 / pc.sens) - 0.5;
    let b = vec2<i32>(floor(p));
    let f = p - vec2<f32>(b);
    let m = mix(mix(ai_at(b.x, b.y), ai_at(b.x + 1, b.y), f.x), mix(ai_at(b.x, b.y + 1), ai_at(b.x + 1, b.y + 1), f.x), f.y);
    textureStore(matte_out, vec2<i32>(gid.xy), vec4<f32>(clamp((m - 0.35) / 0.3, 0.0, 1.0), 0.0, 0.0, 0.0));
}
// [round 5a layers] screen-attached layer map S. lay: full res ping-pong, .x = EMA luma M,
// .y = EMA squared deviation V (rises fast, decays only while the surroundings move), .z = [r5d] outline
// evidence (persistent step in M; enclosure test only), .w = viewmodel evidence (for next frame's 1/4-res fill). layq (1/4 res): .x = wide reference
// of V, .y = large-scale enclosure by persistent edges (frame border counts), .z = block V ratio
@group(0) @binding(16) var lay_prev: texture_2d<f32>;
@group(0) @binding(17) var lay_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(18) var layq_tex: texture_2d<f32>;
@group(0) @binding(19) var layq_out: texture_storage_2d<rgba16float, write>;

const H_RESET: u32 = 1u;
const H_NEXT: u32 = 2u;
const H_PREV: u32 = 4u;

fn lim() -> vec2<i32> {
    return vec2<i32>(i32(pc.width) - 1, i32(pc.height) - 1);
}
fn st_at(q: vec2<i32>) -> vec4<f32> {
    if ((pc.flags & H_RESET) != 0u) {
        return vec4<f32>(0.0);
    }
    return textureLoad(state_prev, clamp(q, vec2<i32>(0, 0), lim()), 0);
}
// overlay-edge confidence from the persistent state
fn e_of(s: vec4<f32>) -> f32 {
    let k = mix(2.0, 0.5, clamp(pc.sens, 0.0, 1.0));
    // coherence against the PEAK gradient: the edge must be present with the same orientation
    // and a stable contrast in most moving frames (also a natural warm-up of ~6 frames).
    // Next to static-flat pixels (opaque icon whose edge contrast follows the background)
    // a lower coherence is enough.
    let c = length(s.xy) / (s.z + 0.004);
    let nb = smoothstep(0.45, 0.75, s.w);
    return smoothstep(mix(0.62, 0.28, nb), mix(0.88, 0.5, nb), c) * smoothstep(0.012 * k, 0.04 * k, s.z);
}
fn yc(q: vec2<i32>) -> f32 {
    return textureLoad(y_c, clamp(q, vec2<i32>(0, 0), lim()), 0).x;
}
// [round 5a layers] previous layer statistics; a reset starts with a HIGH variance so that
// nothing is classified as screen-attached until enough moving frames were seen
fn lay_at(q: vec2<i32>) -> vec4<f32> {
    if ((pc.flags & H_RESET) != 0u) {
        return vec4<f32>(yc(q), 0.01, 0.0, 0.0);
    }
    return textureLoad(lay_prev, clamp(q, vec2<i32>(0, 0), lim()), 0);
}
fn yp(q: vec2<i32>) -> f32 {
    return textureLoad(y_p, clamp(q, vec2<i32>(0, 0), lim()), 0).x;
}
fn yn(q: vec2<i32>) -> f32 {
    return textureLoad(y_n, clamp(q, vec2<i32>(0, 0), lim()), 0).x;
}
fn flow_mag(p: vec2<f32>) -> f32 {
    let uv = p / (vec2<f32>(f32(pc.flow_w), f32(pc.flow_h)) * pc.grid);
    var m = 0.0;
    if ((pc.flags & H_NEXT) != 0u) {
        m = length(textureSampleLevel(flow_next, lin, uv, 0.0).xy);
    }
    if ((pc.flags & H_PREV) != 0u) {
        m = max(m, length(textureSampleLevel(flow_prev, lin, uv, 0.0).zw));
    }
    return m;
}

// --- [r5c] proof of screen attachment. A pixel is attached to the screen only if it stayed put
// while the scenery around it moved ACROSS its structure; a still camera or motion along an edge
// (aperture) proves nothing. Shared by L2, the matte and S.
fn ys(t: texture_2d<f32>, q: vec2<f32>) -> f32 {
    return textureSampleLevel(t, lin, q / vec2<f32>(f32(pc.width), f32(pc.height)), 0.0).x;
}
// flow vector at q: next = forward i -> i+1 (flow_next.xy), else backward i -> i-1 (flow_prev.zw)
fn fvec(q: vec2<f32>, nxt: bool) -> vec2<f32> {
    let uv = q / (vec2<f32>(f32(pc.flow_w), f32(pc.flow_h)) * pc.grid);
    if (nxt) {
        return textureSampleLevel(flow_next, lin, uv, 0.0).xy;
    }
    return textureSampleLevel(flow_prev, lin, uv, 0.0).zw;
}
// robust background motion around p: per direction the fastest of 32 / 96 / 224 px, then the
// vector of the THIRD fastest direction (one moving object or a HUD block cannot fake it)
fn ring_vec(p: vec2<f32>, nxt: bool) -> vec2<f32> {
    var v1 = vec2<f32>(0.0);
    var v2 = vec2<f32>(0.0);
    var v3 = vec2<f32>(0.0);
    var m1 = -1.0;
    var m2 = -1.0;
    var m3 = -1.0;
    for (var k = 0; k < 8; k = k + 1) {
        let ang = f32(k) * 0.785398;
        let dir = vec2<f32>(cos(ang), sin(ang));
        var vk = fvec(p + dir * 32.0, nxt);
        let va = fvec(p + dir * 96.0, nxt);
        if (dot(va, va) > dot(vk, vk)) { vk = va; }
        let vb = fvec(p + dir * 224.0, nxt);
        if (dot(vb, vb) > dot(vk, vk)) { vk = vb; }
        let mk = dot(vk, vk);
        if (mk > m1) {
            m3 = m2; v3 = v2;
            m2 = m1; v2 = v1;
            m1 = mk; v1 = vk;
        } else if (mk > m2) {
            m3 = m2; v3 = v2;
            m2 = mk; v2 = vk;
        } else if (mk > m3) {
            m3 = mk; v3 = vk;
        }
    }
    return v3;
}
// mean absolute difference of the 3x3 patch cp of frame i at p against frame t at p + o
fn pdiff(t: texture_2d<f32>, p: vec2<f32>, o: vec2<f32>, cp: array<f32, 9>) -> f32 {
    var a = cp;
    var s = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        let d = vec2<f32>(f32(k % 3 - 1), f32(k / 3 - 1));
        s = s + abs(ys(t, p + o + d) - a[k]);
    }
    return s / 9.0;
}
// one frame pair: .x = pin (the patch stayed put although the background motion vr would have
// changed it), .y = follow (the patch changed on screen but matches where its own flow vl says
// it came from / goes = scenery). Motion along an edge changes neither: no evidence.
// .z = weak pin (ratio 1.2-1.8, change up to 25-45/255): the rim of a translucent panel changes
// with the background behind it; used only for the slow L2 accumulation (which also demands a
// coherent orientation over many frames), never directly in the matte
fn pair_ev(t: texture_2d<f32>, p: vec2<f32>, cp: array<f32, 9>, vr: vec2<f32>, vl: vec2<f32>) -> vec3<f32> {
    let dfix = pdiff(t, p, vec2<f32>(0.0), cp);
    let dr = pdiff(t, p, vr, cp);
    let dl = pdiff(t, p, vl, cp);
    // the local flow must agree: either it says "static here" (the flow tracked the overlay) or
    // the patch must not be found where the local flow points either (motion-blurred source
    // frames change little along the smear, so the ring test alone is fooled there)
    let pl = max(1.0 - smoothstep(0.75, 1.5, length(vl)), smoothstep(2.0, 3.0, dl / (dfix + 1.5 / 255.0)));
    // a pair whose background does not move proves nothing either way: neutral (1), so that
    // the caller can demand proof from EVERY moving pair (min) and still pin in the first
    // moving frame after a standstill
    let pin = smoothstep(2.0, 3.0, dr / (dfix + 1.5 / 255.0)) * smoothstep(3.0 / 255.0, 7.0 / 255.0, dr) * pl * (1.0 - smoothstep(10.0 / 255.0, 20.0 / 255.0, dfix));
    let plw = max(1.0 - smoothstep(0.75, 1.5, length(vl)), smoothstep(1.2, 1.8, dl / (dfix + 1.5 / 255.0)));
    let pw = smoothstep(1.2, 1.8, dr / (dfix + 1.5 / 255.0)) * smoothstep(3.0 / 255.0, 7.0 / 255.0, dr) * plw * (1.0 - smoothstep(25.0 / 255.0, 45.0 / 255.0, dfix));
    let mv = smoothstep(1.0, 2.0, length(vr));
    let fol = smoothstep(1.6, 2.6, dfix / (dl + 1.5 / 255.0)) * smoothstep(3.0 / 255.0, 7.0 / 255.0, dfix) * smoothstep(0.75, 1.5, length(vl));
    return vec3<f32>(mix(1.0, pin, mv), fol, mix(1.0, pw, mv));
}

@compute @workgroup_size(16, 16, 1)
fn main_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.qw || gid.y >= pc.qh) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    var sum = 0.0;
    var vsum = 0.0;
    var evm = 0.0;
    var osum = 0.0;
    for (var dy = 0; dy < 4; dy = dy + 1) {
        for (var dx = 0; dx < 4; dx = dx + 1) {
            let q = c * 4 + vec2<i32>(dx, dy);
            sum = sum + e_of(st_at(q));
            // [round 5a layers] block mean of V and block max of the viewmodel evidence
            let l = lay_at(q);
            vsum = vsum + l.y;
            // [round 5a fix] .w is now the attachment age: block MEAN (single-pixel holes from
            // the per-pixel resets inside a translucent panel are filled from the block)
            evm = evm + l.w / 16.0;
            // [r6] only an outline that has been there for ~20+ moving frames counts
            osum = osum + smoothstep(0.45, 0.75, l.z);
        }
    }
    // about 3 confident overlay-edge pixels in the block = full evidence
    textureStore(q_out, c, vec4<f32>(min(sum / 3.0, 1.0), vsum / 16.0, evm, min(osum / 3.0, 1.0)));
}

@compute @workgroup_size(16, 16, 1)
fn main_near(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.qw || gid.y >= pc.qh) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    let ql = vec2<i32>(i32(pc.qw) - 1, i32(pc.qh) - 1);
    // round 3: "near overlay" is no longer a 24 px disc (it froze low-contrast scenery in a
    // wide zone around every icon). tight = evidence in this 4 px cell or the adjacent ones;
    // enclosed = evidence in (almost) all 8 directions within 26 px = flat interior of an icon.
    var tight = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            var w = 1.0;
            if (dx != 0 || dy != 0) { w = 0.92; }
            if (dx != 0 && dy != 0) { w = 0.8; }
            tight = max(tight, w * textureLoad(q_tex, clamp(c + vec2<i32>(dx, dy), vec2<i32>(0, 0), ql), 0).x);
        }
    }
    // opposite-direction pairs that both hit evidence: within 12 px on two axes (thin parts: barrels,
    // glyph strokes) or within 26 px on three axes (thick bodies). Scenery beside an icon
    // has evidence on one side only.
    var hs: array<f32, 8>;
    var hl: array<f32, 8>;
    for (var k = 0; k < 8; k = k + 1) {
        let ang = f32(k) * 0.785398;
        let dir = vec2<f32>(cos(ang), sin(ang));
        var h = 0.0;
        for (var r = 1; r <= 6; r = r + 1) {
            let o = vec2<i32>(round(dir * f32(r)));
            h = max(h, textureLoad(q_tex, clamp(c + o, vec2<i32>(0, 0), ql), 0).x);
            if ((k & 1) == 1) {
                // diagonal rays must not slip through a 4-connected edge
                h = max(h, textureLoad(q_tex, clamp(c + o - vec2<i32>(sign(o.x), 0), vec2<i32>(0, 0), ql), 0).x);
                h = max(h, textureLoad(q_tex, clamp(c + o - vec2<i32>(0, sign(o.y)), vec2<i32>(0, 0), ql), 0).x);
            }
            if (r == 3) {
                hs[k] = h;
            }
        }
        hl[k] = h;
    }
    var ps = 0.0;
    var pl = 0.0;
    var wide = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        wide = wide + hl[k];
    }
    for (var k = 0; k < 4; k = k + 1) {
        ps = ps + min(hs[k], hs[k + 4]);
        pl = pl + min(hl[k], hl[k + 4]);
    }
    let encl = max(smoothstep(0.9, 1.7, ps), smoothstep(1.5, 2.3, pl));
    let m = max(tight, encl);
    textureStore(near_out, c, vec4<f32>(m, tight, encl, min(wide, 1.0)));

    // --- [round 5a layers] wide reference of the temporal variance: per direction the max of
    // the block-mean V at 64 / 160 / 320 px, reference = the SECOND largest direction (robust
    // against one bright outlier; inside a panel at least two directions reach the scenery) ---
    let vq = textureLoad(q_tex, c, 0).y;
    var m1 = 0.0;
    var m2 = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let ang = f32(k) * 0.785398;
        let dir = vec2<f32>(cos(ang), sin(ang));
        var mk = 0.0;
        mk = max(mk, textureLoad(q_tex, clamp(c + vec2<i32>(round(dir * 16.0)), vec2<i32>(0, 0), ql), 0).y);
        mk = max(mk, textureLoad(q_tex, clamp(c + vec2<i32>(round(dir * 40.0)), vec2<i32>(0, 0), ql), 0).y);
        mk = max(mk, textureLoad(q_tex, clamp(c + vec2<i32>(round(dir * 80.0)), vec2<i32>(0, 0), ql), 0).y);
        if (mk > m1) {
            m2 = m1;
            m1 = mk;
        } else if (mk > m2) {
            m2 = mk;
        }
    }
    let vref = m2;
    let rq = vq / (vref + 6e-5);
    // large-scale enclosure: 8 rays up to 96 cells (384 px) look for persistent overlay edges
    // (q.x); leaving the frame counts as a hit. Only for candidate cells (low V ratio).
    var encl_l = 0.0;
    if (rq < 0.6) {
        var hr: array<f32, 8>;
        var real = 0.0;
        for (var k = 0; k < 8; k = k + 1) {
            let ang = f32(k) * 0.785398;
            let dir = vec2<f32>(cos(ang), sin(ang));
            var h = 0.0;
            var border = false;
            for (var r = 1; r <= 96; r = r + 1) {
                let o = vec2<i32>(round(dir * f32(r)));
                let cc = c + o;
                if (cc.x < 0 || cc.y < 0 || cc.x > ql.x || cc.y > ql.y) {
                    h = 1.0;
                    border = true;
                    break;
                }
                let qe = textureLoad(q_tex, cc, 0);
                h = max(h, smoothstep(0.25, 0.6, max(qe.x, qe.w)));
                if ((k & 1) == 1) {
                    let qf = textureLoad(q_tex, clamp(cc - vec2<i32>(sign(o.x), 0), vec2<i32>(0, 0), ql), 0);
                    h = max(h, smoothstep(0.25, 0.6, max(qf.x, qf.w)));
                }
                if (h > 0.95) {
                    break;
                }
            }
            hr[k] = h;
            if (!border) {
                real = real + h;
            }
        }
        var pr = 0.0;
        for (var k = 0; k < 4; k = k + 1) {
            pr = pr + min(hr[k], hr[k + 4]);
        }
        // [r6] the frame border closes a panel that sits flush against it (minimap in a corner:
        // 5 of 8 rays still meet its own outline), but it cannot make a panel out of open scenery
        encl_l = smoothstep(2.4, 3.5, pr) * smoothstep(3.5, 4.8, real);
    }
    textureStore(layq_out, c, vec4<f32>(vref, encl_l, rq, 0.0));
}

@compute @workgroup_size(16, 16, 1)
fn main_state(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.width || gid.y >= pc.height) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    let p = vec2<f32>(c) + 0.5;
    let has_n = (pc.flags & H_NEXT) != 0u;
    let has_p = (pc.flags & H_PREV) != 0u;
    let sens = clamp(pc.sens, 0.0, 1.0);

    // --- current frame neighbourhood, Sobel gradient (luma per pixel) ---
    let c00 = yc(c + vec2<i32>(-1, -1));
    let c10 = yc(c + vec2<i32>(0, -1));
    let c20 = yc(c + vec2<i32>(1, -1));
    let c01 = yc(c + vec2<i32>(-1, 0));
    let c11 = yc(c);
    let c21 = yc(c + vec2<i32>(1, 0));
    let c02 = yc(c + vec2<i32>(-1, 1));
    let c12 = yc(c + vec2<i32>(0, 1));
    let c22 = yc(c + vec2<i32>(1, 1));
    let g = vec2<f32>((c20 + 2.0 * c21 + c22) - (c00 + 2.0 * c01 + c02), (c02 + 2.0 * c12 + c22) - (c00 + 2.0 * c10 + c20)) / 8.0;
    let mag = length(g);
    // orientation in double-angle form: the sign of an overlay edge flips when the background
    // behind a grey/translucent overlay goes from darker to brighter, its orientation does not
    let g2 = vec2<f32>(g.x * g.x - g.y * g.y, 2.0 * g.x * g.y) / max(mag, 1e-6);

    // --- L1: largest change of this pixel across its exposure window (plus-shaped mean
    // against codec noise, half-weighted point difference, chroma) ---
    let mc = (2.0 * c11 + c01 + c21 + c10 + c12) / 6.0;
    let uvq = p / vec2<f32>(f32(pc.width), f32(pc.height));
    let uvc = textureSampleLevel(uv_c, lin, uvq, 0.0).xy;
    var d = 0.0;
    var dpt_p = 0.0;
    if (has_n) {
        let n11 = yn(c);
        let mn = (2.0 * n11 + yn(c + vec2<i32>(-1, 0)) + yn(c + vec2<i32>(1, 0)) + yn(c + vec2<i32>(0, -1)) + yn(c + vec2<i32>(0, 1))) / 6.0;
        let du = abs(textureSampleLevel(uv_n, lin, uvq, 0.0).xy - uvc);
        d = max(d, max(max(abs(mn - mc), 0.5 * abs(n11 - c11)), max(du.x, du.y)));
    }
    if (has_p) {
        let p11 = yp(c);
        let mp = (2.0 * p11 + yp(c + vec2<i32>(-1, 0)) + yp(c + vec2<i32>(1, 0)) + yp(c + vec2<i32>(0, -1)) + yp(c + vec2<i32>(0, 1))) / 6.0;
        let du = abs(textureSampleLevel(uv_p, lin, uvq, 0.0).xy - uvc);
        dpt_p = abs(p11 - c11);
        d = max(d, max(max(abs(mp - mc), 0.5 * dpt_p), max(du.x, du.y)));
    }
    // 1.5/255 at the default sensitivity: 3/255 froze low-contrast moving texture (tas 180 wall)
    let thr = (1.5 / 255.0) * mix(0.5, 1.5, sens);
    let l1 = 1.0 - smoothstep(thr, 2.0 * thr, d);
    // looser version used only next to overlay evidence (slightly translucent icon interiors)
    let l1_loose = 1.0 - smoothstep(8.0 * thr, 16.0 * thr, d);

    // --- L2: persistent gradient EMAs, updated only where the surroundings move ---
    let prev = st_at(c);
    var st = prev;
    // [r5c] shared motion measure and per-frame proof (see pair_ev). movl = robust background
    // speed (third fastest ring direction, both pairs); pin / fol = proof for / against
    // attachment from THIS frame's pairs (i-1, i) and (i, i+1): no warm-up, and the pair
    // (i, i+1) already proves real HUD in the last still frame before motion starts.
    let cp = array<f32, 9>(c00, c10, c20, c01, c11, c21, c02, c12, c22);
    // proof must hold in EVERY pair whose background moves (min; a still pair is neutral):
    // scenery that happens to pass the test in one pair (flow failure, motion along stripes
    // with the ring vector off the local one) rarely passes it in both
    var pin = 1.0;
    var pinw = 1.0;
    var fol = 0.0;
    var movl = 0.0;
    var mov_n = 0.0;
    var mov_p = 0.0;
    if (has_n) {
        let vr = ring_vec(p, true);
        mov_n = length(vr);
        movl = max(movl, mov_n);
        let ev = pair_ev(y_n, p, cp, vr, fvec(p, true));
        pin = min(pin, ev.x);
        pinw = min(pinw, ev.z);
        fol = max(fol, ev.y);
    }
    if (has_p) {
        let vr = ring_vec(p, false);
        mov_p = length(vr);
        movl = max(movl, mov_p);
        let ev = pair_ev(y_p, p, cp, vr, fvec(p, false));
        pin = min(pin, ev.x);
        pinw = min(pinw, ev.z);
        fol = max(fol, ev.y);
    }
    pin = pin * smoothstep(1.0, 2.0, movl);
    pinw = max(pinw * smoothstep(1.0, 2.0, movl), pin);
    // one pair saying "follows the flow" outweighs the other saying "stayed put"
    pin = pin * (1.0 - fol);
    pinw = pinw * (1.0 - fol);
    // [r8] only one moving pair (repeated frame, first moving frame, clip end): chance matches of
    // scenery have no second witness, so the pixel must also have been steady so far (an overlay
    // is; grid and chain in csgo 166 are not)
    pin = pin * max(smoothstep(1.0, 2.0, min(mov_n, mov_p)), 1.0 - smoothstep(1.5e-4, 6.0e-4, lay_at(c).y));
    if (has_n || has_p) {
        // static-flat neighbour at +-2 px (point test over the window)
        var nb = 0.0;
        for (var k = 0; k < 4; k = k + 1) {
            var o = vec2<i32>(2, 0);
            if (k == 1) { o = vec2<i32>(-2, 0); }
            if (k == 2) { o = vec2<i32>(0, 2); }
            if (k == 3) { o = vec2<i32>(0, -2); }
            let v = yc(c + o);
            var dd = 0.0;
            if (has_n) {
                dd = abs(yn(c + o) - v);
            }
            if (has_p) {
                dd = max(dd, abs(yp(c + o) - v));
            }
            nb = max(nb, 1.0 - smoothstep(3.0 * thr, 6.0 * thr, dd));
        }
        // [r5c] L2 learns ONLY from proof (pin) and is released by counter-proof (fol): the
        // orientation EMA alone was fooled by any oriented / repeating texture moving across
        // its stripes (orientation is translation invariant) and by edges moving along
        // themselves. Without either (still camera, aperture) the state is held unchanged.
        let rate = 0.3 * pin + 0.1 * (pinw - pin);
        let rel = 1.0 - 0.7 * fol;
        st = vec4<f32>(mix(prev.xy, g2, rate) * rel, mix(prev.z, max(mag, prev.z * 0.93), max(pinw, fol)), mix(prev.w, nb, rate) * (1.0 - 0.5 * fol));
        // fast release: the pixel changed a lot and the remembered edge is gone or reversed
        let pp = dot(prev.xy, prev.xy);
        if (has_p && dpt_p > 0.06 && pp > 1e-5 && (dot(g2, prev.xy) < 0.0 || mag * mag < 0.06 * pp)) {
            st = vec4<f32>(st.xy * 0.3, st.zw);
        }
    }
    textureStore(state_out, c, st);

    // --- L3: matte. e dilated ~3 px with a soft falloff; flat interiors = L1-static pixels
    // within ~24 px of overlay evidence. e and "near" come from the state before this frame
    // (overlays are static, one frame of lag is free) ---
    var offs = array<i32, 5>(-2, -1, 0, 1, 2);
    var ed = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let o = vec2<i32>(offs[dx + 2], offs[dy + 2]);
            let dist = length(vec2<f32>(o));
            let w = 1.0 - smoothstep(1.0, 2.6, dist);
            ed = max(ed, w * e_of(st_at(c + o)));
        }
    }
    let e0 = e_of(prev);
    let nuv = p / (vec2<f32>(f32(pc.qw), f32(pc.qh)) * 4.0);
    let near_s = textureSampleLevel(near_tex, lin, nuv, 0.0);
    let near_raw = near_s.x;
    let near = smoothstep(0.15, 0.5, near_raw);
    // enclosed by persistent overlay edges = interior of an icon: protected whatever the pixel
    // does (translucent grey icons change with the background by more than any L1 threshold)
    let encl = near_s.z;
    // spatially flat + nearly unchanged + evidence within ~24 px in some direction: icon
    // interior whose outline is not learnt yet (first moving frames). Textured scenery next to
    // an icon is not flat, so it no longer freezes (round 2 used the 24 px zone without `flat`).
    let flat = 1.0 - smoothstep(1.0 / 255.0, 2.5 / 255.0, mag);
    let m0 = max(max(max(ed, smoothstep(0.5, 0.9, encl)), l1_loose * flat * smoothstep(0.3, 0.8, near_s.w)), max(l1 * near, l1_loose * smoothstep(0.55, 0.9, near_raw)));
    // [r5c] this frame's proof protects at once (first moving frame, no learnt state yet), and
    // this frame's counter-proof releases at once: a pixel whose content follows its flow is
    // never held, whatever the learnt state says (probation for everything learnt before)
    // [r12] a flat pixel far from any overlay evidence can stand still by chance (grey antenna, plain
    // wall: sharp specks in the blur). At once protects only what looks like an overlay (contrast)
    // or lies next to / inside a known one.
    let lo9 = min(min(min(min(c00, c10), min(c20, c01)), min(min(c21, c02), min(c12, c22))), c11);
    let hi9 = max(max(max(max(c00, c10), max(c20, c01)), max(max(c21, c02), max(c12, c22))), c11);
    let wit = max(max(smoothstep(0.1, 0.4, near_s.w), textureSampleLevel(layq_tex, lin, nuv, 0.0).y), smoothstep(16.0 / 255.0, 36.0 / 255.0, hi9 - lo9));
    let m = max(m0, pin * wit) * (1.0 - fol);

    // --- [round 5a layers] screen-attached layer map S ---
    // temporal statistics of the luma: M (EMA) and V (EMA of the squared deviation). V rises
    // fast whenever the pixel deviates clearly (also with a still camera: cuts release S at
    // once), and decays / M follows only while the surroundings move (a still camera freezes it)
    // [round 5a fix] low-variance evidence is gathered only while the BACKGROUND moves at least
    // ~2-4 px per frame (robust ring speed above); a rise of V is evidence against attachment at
    // any speed (no gate), so slow pans / still cameras release S instead of flooding it
    let gl = smoothstep(2.0, 4.0, movl);
    let l0 = lay_at(c);
    let dev2 = (c11 - l0.x) * (c11 - l0.x);
    var vv = l0.y;
    // [round 5a fix] attachment age (.w): grows only with moving background frames (~25-40 to
    // full), is cleared by a cut-like change of this pixel (> 4 sigma and > 8/255) and starts at 0
    // on reset, so S needs proof gathered while the background moved
    // [r5c] NOT gated by the per-pixel counter-proof: inside a translucent panel the background
    // showing through follows the flow, so `fol` fires there on every textured pixel and S died
    var age = min(l0.w + gl / 30.0, 1.0);
    if (dev2 > 16.0 * vv + 1e-3) {
        age = 0.0;
    }
    // [round 5a fix] content that follows the flow is scenery: on a textured pixel whose
    // screen-fixed change (point, i-1 -> i) is clearly larger than the flow-compensated one, the
    // age drops fast (slow / distant scenery no longer collects S while the camera moves)
    // [r5c] kept as in round 5 (the 3x3 block mean of the age fills the panel holes it makes)
    if (has_p) {
        let uvf = p / (vec2<f32>(f32(pc.flow_w), f32(pc.flow_h)) * pc.grid);
        let bw = textureSampleLevel(flow_prev, lin, uvf, 0.0).zw;
        let qb = vec2<i32>(round(p + bw - 0.5));
        let rc = abs(yp(qb) - c11);
        if (length(bw) > 1.5 && mag > 4.0 / 255.0 && dpt_p > 6.0 / 255.0 && rc * 3.0 < dpt_p) {
            age = max(age - 0.25, 0.0);
        }
    }
    if (dev2 > 4.0 * vv + 1e-4) {
        vv = mix(vv, dev2, 0.6);
    } else if (dev2 > vv) {
        vv = mix(vv, dev2, 0.3);
    } else {
        vv = mix(vv, dev2, 0.08 * gl);
    }
    let mm = mix(l0.x, c11, 0.12 * gl);
    // [r5d] outline evidence for the enclosure test only (never for the matte): a step in the
    // TEMPORAL MEAN. The rim of a translucent panel cannot be proven by `pin` (the scenery
    // showing through it follows the flow), but it stays a step in the mean at the same place,
    // while moving scenery averages out. Gathered only while the background moves.
    let a00 = lay_at(c + vec2<i32>(-1, -1)).x;
    let a10 = lay_at(c + vec2<i32>(0, -1)).x;
    let a20 = lay_at(c + vec2<i32>(1, -1)).x;
    let a01 = lay_at(c + vec2<i32>(-1, 0)).x;
    let a21 = lay_at(c + vec2<i32>(1, 0)).x;
    let a02 = lay_at(c + vec2<i32>(-1, 1)).x;
    let a12 = lay_at(c + vec2<i32>(0, 1)).x;
    let a22 = lay_at(c + vec2<i32>(1, 1)).x;
    let ga = vec2<f32>((a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02), (a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20)) / 8.0;
    // Slow to learn, quick to forget: a real rim is there in EVERY moving frame, scenery that
    // drifts slowly leaves a step that comes and goes (shadowed wall, csgo 276).
    let og = smoothstep(0.012, 0.03, length(ga));
    var otl = l0.z;
    if (og < otl) {
        otl = mix(otl, og, 0.35 * gl);
    } else {
        otl = mix(otl, og, 0.05 * smoothstep(3.0, 7.0, movl));
    }
    if (dev2 > 16.0 * l0.y + 1e-3) {
        otl = otl * 0.7;
    }
    // spatially smoothed V (plus shape at 2 px) against the wide reference; [round 5a fix] the
    // centre uses THIS frame's V so a cut / clear change releases S in the same frame
    let vs = (2.0 * vv + lay_at(c + vec2<i32>(2, 0)).y + lay_at(c - vec2<i32>(2, 0)).y + lay_at(c + vec2<i32>(0, 2)).y + lay_at(c - vec2<i32>(0, 2)).y) / 6.0;
    let lq = textureSampleLevel(layq_tex, lin, nuv, 0.0);
    // the scenery around must really change ((3..8)/255 rms) before anything is classified
    let act = smoothstep(1.4e-4, 1.0e-3, lq.x);
    let rv = vs / (lq.x + 6e-5);
    // translucent panel: clearly lower V than the surroundings AND enclosed by persistent edges
    // (V ratio from the block means over a 3x3 footprint at 16 px, so the interior does not
    // fragment where strong background contrast shows through; the per-pixel ratio only cuts
    // clear scenery, which keeps the border crisp)
    var vb = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            vb = vb + textureSampleLevel(q_tex, lin, (p + vec2<f32>(f32(dx), f32(dy)) * 16.0) / (vec2<f32>(f32(pc.qw), f32(pc.qh)) * 4.0), 0.0).y;
        }
    }
    let rvb = (vb / 9.0) / (lq.x + 6e-5);
    // enclosure dilated by ~4 px so it reaches the outline (the 1/4-res cells on the outline
    // itself are not enclosed); outside the outline the per-pixel ratio cuts it
    let qd4 = vec2<f32>(f32(pc.qw), f32(pc.qh)) * 4.0;
    var enl = lq.y;
    enl = max(enl, textureSampleLevel(layq_tex, lin, (p + vec2<f32>(4.0, 0.0)) / qd4, 0.0).y);
    enl = max(enl, textureSampleLevel(layq_tex, lin, (p - vec2<f32>(4.0, 0.0)) / qd4, 0.0).y);
    enl = max(enl, textureSampleLevel(layq_tex, lin, (p + vec2<f32>(0.0, 4.0)) / qd4, 0.0).y);
    enl = max(enl, textureSampleLevel(layq_tex, lin, (p - vec2<f32>(0.0, 4.0)) / qd4, 0.0).y);
    let s_panel = (1.0 - smoothstep(0.15, 0.45, min(rvb, rv))) * (1.0 - smoothstep(0.5, 0.9, rv)) * act * enl;
    // [round 5a fix] S = panel cue only. The round-5a viewmodel cue (low V against the pixel's
    // own 6 px texture, filled over 8 px) marked only parts of the sleeve / knife / icon rims, and
    // same-layer weighting then cut them into stippled fragments (csgo 168-169, AK rim csgo 271,
    // phone dot csgo 361). Removed until a cue covers whole objects; .w stays 0.
    // [round 5a fix] age over a 3x3 footprint of 16 px blocks (previous frame): inside a
    // translucent panel the background showing through follows the flow and resets single
    // pixels (holes -> light specks in the flick, tas 297-299); scenery is low over whole blocks
    var agb = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            agb = agb + textureSampleLevel(q_tex, lin, (p + vec2<f32>(f32(dx), f32(dy)) * 16.0) / qd4, 0.0).z;
        }
    }
    let s_lay = clamp(s_panel * smoothstep(0.5, 1.0, max(age, agb / 9.0)), 0.0, 1.0);
    let ev = age;
    textureStore(lay_out, c, vec4<f32>(mm, vv, otl, ev));
    // inside a translucent panel only the persistent edges (glyphs, outline) stay matted: the
    // interior is no longer frozen but blurred along the background motion, gathering only
    // same-layer samples (the old engine's "background blurred through the panel")
    let m_out = mix(m, ed * (1.0 - fol), s_lay);
    // .a [round 5a layers]: S (was the round-3 fill hint, unread since round 4)
    // [r8] the static guard is for overlays: a pixel whose value keeps changing over time and that
    // has no overlay evidence near it is scenery that matched by chance in this one frame (grey
    // wall in a repeated frame before a jump: light specks, csgo 166)
    let l1_out = l1 * max(near, 1.0 - smoothstep(1.5e-4, 6.0e-4, vv));
    textureStore(matte_out, c, vec4<f32>(m_out, l1_out, e0, s_lay));
}
"#;

/// Optical-flow vector motion blur. For output frame i and pixel p it integrates the scene
/// radiance arriving at p over the exposure window t in [-s/2, s/2] (frame units, centred on
/// frame i). The radiance at time i+t is reconstructed from the two real frames bracketing it
/// (F[i-1],F[i] for t<0; F[i],F[i+1] for t>0): each side is fetched at the position the
/// surface passing through p came from (one fixed-point refinement of the flow lookup),
/// weighted by temporal distance, flow consistency, frame bounds and HUD rejection.
/// Every output pixel is a convex combination of clamped bilinear fetches of real pixels.
/// Writes NV12 bytes packed into u32 words straight into the readback buffer.
pub const BLUR: &str = r#"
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
    // round 4 picture: size of the low-passed refined field (texel = 16 px)
    lp_w: u32,
    lp_h: u32,
    // [round 5a] sample cap where both halves are certain fallback (0 = off)
    flick_cap: u32,
    // [round 5b long] tile jobs (F_WIN): exposure window [wt0, wt1] relative to frame i (source
    // intervals), curve position x = (xoff + t) * xscale across the OUTPUT window
    wt0: f32,
    wt1: f32,
    xoff: f32,
    xscale: f32,
    // [round 5b long] accumulation targets (F_ACC): float offset of the accumulator in acc_buf,
    // weight, flags (1 active, 2 first, 4 last), 1 / total weight (applied by the last target)
    a0_off: u32,
    a0_w: f32,
    a0_flags: u32,
    a0_inv: f32,
    a1_off: u32,
    a1_w: f32,
    a1_flags: u32,
    a1_inv: f32,
}
var<immediate> pc: BlurPc;

@group(0) @binding(0) var lin: sampler;
@group(0) @binding(1) var y_p: texture_2d<f32>;
@group(0) @binding(2) var uv_p: texture_2d<f32>;
@group(0) @binding(3) var y_c: texture_2d<f32>;
@group(0) @binding(4) var uv_c: texture_2d<f32>;
@group(0) @binding(5) var y_n: texture_2d<f32>;
@group(0) @binding(6) var uv_n: texture_2d<f32>;
// pair (i-1, i): .xy fwd anchored on i-1 (into i), .zw bwd anchored on i (into i-1)
@group(0) @binding(7) var flow_prev: texture_2d<f32>;
// pair (i, i+1): .xy fwd anchored on i (into i+1), .zw bwd anchored on i+1 (into i)
@group(0) @binding(8) var flow_next: texture_2d<f32>;
@group(0) @binding(9) var conf_prev: texture_2d<f32>;
@group(0) @binding(10) var conf_next: texture_2d<f32>;
@group(0) @binding(11) var mask_tex: texture_2d<f32>;
@group(0) @binding(12) var<storage, read_write> out_buf: array<u32>;
// round 4 picture: bindings 7-10 now hold the REFINED half-res field (grid 2); 13-16 its
// low-passed version (1/16 res): .xy/.zw mean vectors, conf .x/.y mean confidence
@group(0) @binding(13) var lp_prev: texture_2d<f32>;
@group(0) @binding(14) var lp_next: texture_2d<f32>;
@group(0) @binding(15) var lpc_prev: texture_2d<f32>;
@group(0) @binding(16) var lpc_next: texture_2d<f32>;
// [round 5b long] two f32 accumulators in NV12 order (w*h luma, then w*h/2 interleaved CbCr)
@group(0) @binding(17) var<storage, read_write> acc_buf: array<f32>;
// [round 5b speed] [0], [1] = frame-level failure share (global_fail), computed once per blur by
// main_gfail; from [4] on: one word per 16x16 tile of the matte (main_tile, see tile_free)
@group(0) @binding(18) var<storage, read_write> gf_buf: array<f32>;

const F_PREV: u32 = 1u;
const F_NEXT: u32 = 2u;
const F_JITTER: u32 = 4u;
const F_HUD: u32 = 8u;
const F_LINEAR: u32 = 16u;
// [round 5b long] F_WIN: window/curve from wt0/wt1/xoff/xscale; F_ACC: accumulate into the
// targets instead of writing out_buf directly; F_ACC_ONLY: no blur (finalize an accumulator)
const F_WIN: u32 = 32u;
const F_ACC: u32 = 64u;
const F_ACC_ONLY: u32 = 128u;

fn has(f: u32) -> bool {
    return (pc.flags & f) != 0u;
}
fn mode() -> u32 {
    return (pc.flags >> 8u) & 255u;
}
fn weighting() -> u32 {
    return (pc.flags >> 16u) & 255u;
}
fn buf_dims() -> vec2<f32> {
    return vec2<f32>(f32(pc.width), f32(pc.height));
}
fn vis() -> vec2<f32> {
    return vec2<f32>(f32(pc.vis_w), f32(pc.vis_h));
}
fn fuv(p: vec2<f32>) -> vec2<f32> {
    return p / (vec2<f32>(f32(pc.flow_w), f32(pc.flow_h)) * pc.grid);
}
// round 4 picture: the refined field is packed per anchor: "A image" (bindings 7/8,
// flow_*) = (fwd.xy, fwd conf, kind), "B image" (bindings 9/10, conf_*) = (bwd.xy, bwd conf,
// kind), so a sample needs one fetch per side
fn fa(next: bool, p: vec2<f32>) -> vec4<f32> {
    if (next) {
        return textureSampleLevel(flow_next, lin, fuv(p), 0.0);
    }
    return textureSampleLevel(flow_prev, lin, fuv(p), 0.0);
}
fn fb(next: bool, p: vec2<f32>) -> vec4<f32> {
    if (next) {
        return textureSampleLevel(conf_next, lin, fuv(p), 0.0);
    }
    return textureSampleLevel(conf_prev, lin, fuv(p), 0.0);
}
// (fwd.xy, bwd.xy) and (fwd conf, bwd conf, fwd kind, bwd kind) at p
fn fl(next: bool, p: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(fa(next, p).xy, fb(next, p).xy);
}
fn cf(next: bool, p: vec2<f32>) -> vec4<f32> {
    let a = fa(next, p);
    let b = fb(next, p);
    return vec4<f32>(a.z, b.z, a.w, b.w);
}
fn lpuv(p: vec2<f32>) -> vec2<f32> {
    return p / (vec2<f32>(f32(pc.lp_w), f32(pc.lp_h)) * 16.0);
}
fn lpf(next: bool, p: vec2<f32>) -> vec4<f32> {
    if (next) {
        return textureSampleLevel(lp_next, lin, lpuv(p), 0.0);
    }
    return textureSampleLevel(lp_prev, lin, lpuv(p), 0.0);
}
fn lpc(next: bool, p: vec2<f32>) -> vec4<f32> {
    if (next) {
        return textureSampleLevel(lpc_next, lin, lpuv(p), 0.0);
    }
    return textureSampleLevel(lpc_prev, lin, lpuv(p), 0.0);
}
// edge-aware (joint bilateral on the centre frame's luma) lookup of the refined field at p:
// the 4 surrounding half-res texels, bilinear weights x luma similarity, so a layer boundary
// (viewmodel / scenery) stays crisp instead of mixing both sides' vectors
fn fl_ea(next: bool, p: vec2<f32>) -> vec2<f32> {
    let t = p / pc.grid - 0.5;
    let t0 = floor(t);
    let f = t - t0;
    let y0 = luma_at(1u, p);
    let lim = vec2<i32>(i32(pc.flow_w) - 1, i32(pc.flow_h) - 1);
    var acc = vec2<f32>(0.0);
    var ws = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let d = vec2<f32>(f32(k & 1), f32(k >> 1u));
        let c = t0 + d;
        let wb = mix(1.0 - f.x, f.x, d.x) * mix(1.0 - f.y, f.y, d.y);
        let dy = (luma_at(1u, (c + 0.5) * pc.grid) - y0) / 0.04;
        let w = wb * (exp(-dy * dy) + 0.002);
        let cc = clamp(vec2<i32>(c), vec2<i32>(0, 0), lim);
        // next: fwd of pair (i,i+1) (A image); prev: bwd of pair (i-1,i) (B image)
        var v: vec2<f32>;
        if (next) {
            v = textureLoad(flow_next, cc, 0).xy;
        } else {
            v = textureLoad(conf_prev, cc, 0).xy;
        }
        acc = acc + w * v;
        ws = ws + w;
    }
    return acc / max(ws, 1e-6);
}
// matte of frame i (full resolution): .x = M, .y = L1 static guard, .z = overlay-edge e
fn matte(p: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(mask_tex, lin, p / buf_dims(), 0.0);
}
fn mask_at(p: vec2<f32>) -> f32 {
    return matte(p).x;
}
fn inside(q: vec2<f32>) -> f32 {
    let v = vis();
    if (q.x < -0.5 || q.y < -0.5 || q.x > v.x + 0.5 || q.y > v.y + 0.5) {
        return 0.0;
    }
    return 1.0;
}
// frame: 0 = i-1, 1 = i, 2 = i+1. Returns luma in .x, or chroma in .xy
fn fetch(frame: u32, q: vec2<f32>, chroma: bool) -> vec2<f32> {
    if (chroma) {
        let qc = clamp(q, vec2<f32>(1.0, 1.0), vis() - vec2<f32>(1.0, 1.0));
        let uv = qc / buf_dims();
        if (frame == 0u) {
            return textureSampleLevel(uv_p, lin, uv, 0.0).xy;
        } else if (frame == 1u) {
            return textureSampleLevel(uv_c, lin, uv, 0.0).xy;
        }
        return textureSampleLevel(uv_n, lin, uv, 0.0).xy;
    }
    let ql = clamp(q, vec2<f32>(0.5, 0.5), vis() - vec2<f32>(0.5, 0.5));
    let uv = ql / buf_dims();
    if (frame == 0u) {
        return vec2<f32>(textureSampleLevel(y_p, lin, uv, 0.0).x, 0.0);
    } else if (frame == 1u) {
        return vec2<f32>(textureSampleLevel(y_c, lin, uv, 0.0).x, 0.0);
    }
    return vec2<f32>(textureSampleLevel(y_n, lin, uv, 0.0).x, 0.0);
}
fn luma_at(frame: u32, p: vec2<f32>) -> f32 {
    return fetch(frame, p, false).x;
}

// BT.709 limited range YCbCr <-> R'G'B'
fn yuv_to_rgb(y: f32, uv: vec2<f32>) -> vec3<f32> {
    let yy = (y * 255.0 - 16.0) / 219.0;
    let cb = (uv.x * 255.0 - 128.0) / 224.0;
    let cr = (uv.y * 255.0 - 128.0) / 224.0;
    return vec3<f32>(yy + 1.5748 * cr, yy - 0.18732 * cb - 0.46812 * cr, yy + 1.8556 * cb);
}
// sample colour used for accumulation: (Y,0,0) or (Cb,Cr,0) in gamma space, or linear RGB
fn col(frame: u32, q: vec2<f32>, chroma: bool) -> vec3<f32> {
    if (has(F_LINEAR)) {
        let y = fetch(frame, q, false).x;
        let uv = fetch(frame, q, true);
        let rgb = clamp(yuv_to_rgb(y, uv), vec3<f32>(0.0), vec3<f32>(1.0));
        return pow(rgb, vec3<f32>(2.4));
    }
    let c = fetch(frame, q, chroma);
    return vec3<f32>(c, 0.0);
}
fn finish(c: vec3<f32>, chroma: bool) -> vec2<f32> {
    if (has(F_LINEAR)) {
        let yuv = rgb_to_yuv(pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)));
        if (chroma) {
            return yuv.yz;
        }
        return vec2<f32>(yuv.x, 0.0);
    }
    return c.xy;
}

fn ign(p: vec2<f32>) -> f32 {
    // interleaved gradient noise (Jimenez 2014)
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn curve(x: f32) -> f32 {
    // x in [-1, 1] across the exposure window
    let w = weighting();
    if (w == 1u) {
        return max(1.0 - abs(x), 0.0) + 1e-3;
    } else if (w == 2u) {
        return exp(-2.0 * x * x);
    }
    return 1.0;
}

fn rgb_to_yuv(c: vec3<f32>) -> vec3<f32> {
    let y = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    return vec3<f32>(
        (16.0 + 219.0 * y) / 255.0,
        (128.0 + 224.0 * (c.z - y) / 1.8556) / 255.0,
        (128.0 + 224.0 * (c.x - y) / 1.5748) / 255.0,
    );
}

struct Setup {
    s_prev: f32,   // motion scale (time) for the past half (0 = keep still)
    s_next: f32,
    n: u32,
    hudrej: f32,   // 1 when this pixel moves and HUD samples must be rejected
    vn: vec2<f32>, // refined fwd of pair (i,i+1) at p (motion i -> i+1), edge-aware
    wn: vec2<f32>, // refined bwd of pair (i,i+1) sampled at p (anchored on i+1)
    vp: vec2<f32>, // refined fwd of pair (i-1,i) sampled at p (anchored on i-1)
    wp: vec2<f32>, // refined bwd of pair (i-1,i) at p (anchored on i, into i-1), edge-aware
    ln: vec2<f32>, // low-passed fwd of pair (i,i+1) at p (fallback motion)
    lp: vec2<f32>, // low-passed bwd of pair (i-1,i) at p
    conf: f32,
    mask: f32,
    fail: f32,     // round 4: degradation factor (0 = trust the refined vectors, 1 = smooth fallback)
    fail_n: f32,   // [round 4 fix] per half: t >= 0 uses pair (i,i+1), t < 0 pair (i-1,i)
    fail_p: f32,
    t0: f32,       // exposure window [t0, t1] (one-sided at the clip ends)
    t1: f32,
    lay: f32,      // [round 5a layers] screen-attached layer value S at p (matte .a)
}

// [round 5a layers] same-layer sampling weight: samples whose layer value differs from the
// centre pixel's are rejected (panel interior gathers only panel, scenery only scenery)
fn layw(sc: f32, ss: f32) -> f32 {
    return 1.0 - smoothstep(0.2, 0.55, abs(sc - ss));
}

// [round 4 fix] frame-level failure share per pair (x: pair (i,i+1), y: pair (i-1,i)),
// computed once per workgroup (main_y/main_uv) from a 12x8 grid of the low-passed confidence
var<private> g_fail: vec4<f32>;
fn lfail(c: f32) -> f32 {
    return 1.0 - smoothstep(0.3, 0.65, c);
}
// [r10] same for the share of vectors confirmed from the other frame
fn cfail(c: f32) -> f32 {
    return 1.0 - smoothstep(0.15, 0.5, c);
}
// [r10] hands, weapon, HUD in a frame that fails as a whole: matched and confirmed
fn sure(conf: f32, sh: f32) -> f32 {
    return smoothstep(0.4, 0.7, conf) * smoothstep(0.5, 0.8, sh);
}
// [r10] what is known about the motion of a whole pair, on a 12x8 grid of the low-passed field:
// .x share of the picture where the vectors fail, .y of that, the share where the motion is still
// one smooth flow (a fast turn: the two directions mirror each other and neighbouring cells
// move alike) and not a jumble (scenery that jumped further than the hardware can search)
fn pair_state(next: bool) -> vec2<f32> {
    var f = 0.0;
    var g = 1e-3;
    var o = 0.0;
    for (var y = 0; y < 8; y = y + 1) {
        for (var x = 0; x < 12; x = x + 1) {
            let cell = vis() / vec2<f32>(12.0, 8.0);
            let q = (vec2<f32>(f32(x), f32(y)) + 0.5) * cell;
            let c = lpc(next, q);
            let e = max(lfail(select(c.y, c.x, next)), cfail(select(c.w, c.z, next)));
            f = f + e;
            if (e > 0.01) {
                let v = lpf(next, q);
                let r = lpf(next, q + vec2<f32>(select(cell.x, -cell.x, x == 11), 0.0)).xy;
                let d = lpf(next, q + vec2<f32>(0.0, select(cell.y, -cell.y, y == 7))).xy;
                let l = max(length(v.xy), 6.0);
                let m = max(length(v.xy + v.zw), 0.7 * max(length(r - v.xy), length(d - v.xy))) / l;
                g = g + e;
                o = o + e * (1.0 - smoothstep(0.5, 1.0, m));
            }
        }
    }
    return vec2<f32>(f / 96.0, o / g);
}
fn global_fail() -> vec4<f32> {
    var n = vec2<f32>(0.0);
    var p = vec2<f32>(0.0);
    if (has(F_NEXT)) {
        n = pair_state(true);
    }
    if (has(F_PREV)) {
        p = pair_state(false);
    }
    if (!has(F_NEXT)) {
        n = p;
    }
    if (!has(F_PREV)) {
        p = n;
    }
    return vec4<f32>(n.x, p.x, n.y, p.y);
}
// low-passed vector of a pair at p, widened (5 taps over ~200 px) as the frame-level failure
// share w grows: in a frame-wide failure the fallback motion becomes one smooth field
fn lp_wide(next: bool, p: vec2<f32>, w: f32) -> vec4<f32> {
    let c = lpf(next, p);
    if (w < 0.01) {
        return c;
    }
    let r = 96.0;
    let a = lpf(next, p + vec2<f32>(r, 0.0)) + lpf(next, p - vec2<f32>(r, 0.0)) + lpf(next, p + vec2<f32>(0.0, r)) + lpf(next, p - vec2<f32>(0.0, r));
    return mix(c, (c + a) / 5.0, w);
}

fn setup(p: vec2<f32>) -> Setup {
    var s: Setup;
    // frame-level term: when a large share of the frame fails, the whole frame degrades as one
    // event (no islands of confident wrong vectors inside a failed flick frame)
    let gw = vec2<f32>(smoothstep(0.4, 0.7, g_fail.x), smoothstep(0.4, 0.7, g_fail.y));
    let has_p = has(F_PREV);
    let has_n = has(F_NEXT);
    var fn_ = vec4<f32>(0.0);
    var fp_ = vec4<f32>(0.0);
    var ln = vec2<f32>(0.0);
    var lp = vec2<f32>(0.0);
    var cn = 1.0;
    var cp = 1.0;
    var gn = 0.0;
    var gp = 0.0;
    var un = 0.0;
    var up = 0.0;
    var hn = 0.0;
    var hp = 0.0;
    // the per-pixel refined confidence is only read by the confidence debug view
    let dbg = mode() == 2u;
    if (has_n) {
        fn_ = vec4<f32>(fl_ea(true, p), fb(true, p).xy);
        if (dbg) {
            cn = cf(true, p).x;
        }
        ln = lp_wide(true, p, gw.x).xy;
        let c = lpc(true, p);
        gn = c.x;
        un = sure(c.x, c.z);
        hn = cfail(c.z);
    }
    if (has_p) {
        fp_ = vec4<f32>(fa(false, p).xy, fl_ea(false, p));
        if (dbg) {
            cp = cf(false, p).y;
        }
        lp = lp_wide(false, p, gw.y).zw;
        let c = lpc(false, p);
        gp = c.y;
        up = sure(c.y, c.w);
        hp = cfail(c.w);
    }
    // round 4: no mirrored motion at the clip ends any more; the exposure window is
    // one-sided there (nothing is invented before the first / after the last frame)
    if (!has_n) {
        fn_ = vec4<f32>(-fp_.zw, fp_.zw);
        ln = -lp;
        cn = cp;
        gn = gp;
        un = up;
        hn = hp;
    }
    if (!has_p) {
        fp_ = vec4<f32>(fn_.xy, -fn_.xy);
        lp = -ln;
        cp = cn;
        gp = gn;
        up = un;
        hp = hn;
    }
    s.t0 = select(0.0, -0.5 * pc.shutter, has_p);
    s.t1 = select(0.0, 0.5 * pc.shutter, has_n);
    if (has(F_WIN)) {
        // [round 5b long] tile of a longer output window (host clips it to the clip ends)
        s.t0 = select(0.0, pc.wt0, has_p);
        s.t1 = select(0.0, pc.wt1, has_n);
    }
    s.vn = fn_.xy;
    s.wn = fn_.zw;
    s.vp = fp_.xy;
    s.wp = fp_.zw;
    s.ln = ln;
    s.lp = lp;
    s.conf = min(cn, cp);
    // round 4 smooth degradation: where the refined vectors are poor in BOTH directions over a
    // ~50 px neighbourhood (low-passed confidence, smooth in space), fade towards a directional
    // blur of F[i] along the low-passed motion: never torn, at worst smooth mush.
    // [round 4 fix] per half (was max(gn, gp) for both halves: one good pair kept the other
    // half's bad vectors, e.g. the frame before a cut blended the next shot), raised by the
    // frame-level failure share
    // [r10] ... except what is certain (hands, weapon) or shows no sign of failing itself
    s.fail_n = max(lfail(gn), gw.x * (1.0 - un) * min(2.5 * max(lfail(gn), hn), 1.0));
    s.fail_p = max(lfail(gp), gw.y * (1.0 - up) * min(2.5 * max(lfail(gp), hp), 1.0));
    if (!has_n) {
        s.fail_n = s.fail_p;
    }
    if (!has_p) {
        s.fail_p = s.fail_n;
    }
    s.fail = max(s.fail_n, s.fail_p);

    var mt = vec4<f32>(0.0, 0.0, 0.0, 0.5);
    if (has(F_HUD)) {
        mt = matte(p);
    }
    var keep = 1.0;
    s.mask = 0.0;
    s.lay = mt.w * select(0.0, 1.0, has(F_HUD));
    let mlen = max(length(s.vn), length(s.wp));
    if (has(F_HUD)) {
        // L3 matte as alpha (the exposure shrinks to F[i](p) alone as M -> 1), and L1: a pixel
        // that does not change across its window while the flow says it moves is static content
        s.mask = mt.x;
        var l1 = mt.y * smoothstep(1.5, 4.0, mlen * pc.shutter);
        if (l1 > 0.01) {
            // [r7] single pixels of moving texture (bricks) match across frames by chance and
            // stood as sharp dots in the blur; a real overlay has static neighbours (a 1 px line
            // reaches about 0.3 here, a lone pixel at most 0.06)
            let sup = 0.25 * (matte(p + vec2<f32>(1.5, 0.5)).y + matte(p + vec2<f32>(-0.5, 1.5)).y
                + matte(p + vec2<f32>(-1.5, -0.5)).y + matte(p + vec2<f32>(0.5, -1.5)).y);
            l1 = l1 * smoothstep(0.12, 0.28, sup);
        }
        keep = (1.0 - mt.x) * (1.0 - pc.guard * l1);
    } else if (pc.guard > 0.0) {
        let c0 = luma_at(1u, p);
        var d = 0.0;
        if (has_n) {
            d = max(d, abs(luma_at(2u, p) - c0));
        }
        if (has_p) {
            d = max(d, abs(luma_at(0u, p) - c0));
        }
        let st = exp(-pow(d / 0.010, 2.0));
        keep = keep * (1.0 - pc.guard * st * smoothstep(3.0, 10.0, mlen));
    }
    // [r10] a pair whose motion is a jumble has no direction to blur in: any would melt the
    // picture, so its half of the exposure closes. A fast turn keeps its smooth smear.
    // (Measured: flicks of two clips 0.4 and more smooth, the timelapse and double jumps after a
    // repeated frame mostly below 0.3.)
    let shut = smoothstep(vec2<f32>(0.5), vec2<f32>(0.75), g_fail.xy)
        * (1.0 - smoothstep(vec2<f32>(0.26), vec2<f32>(0.36), g_fail.zw));
    s.s_next = keep * (1.0 - shut.x * (1.0 - un));
    s.s_prev = keep * (1.0 - shut.y * (1.0 - up));
    let ln_ = mix(length(s.vn), max(length(s.ln), length(s.vn)), s.fail_n);
    let lp_ = mix(length(s.wp), max(length(s.lp), length(s.wp)), s.fail_p);
    let len = s.s_next * s.t1 * ln_ - s.s_prev * s.t0 * lp_;
    s.n = u32(clamp(ceil(len / pc.spacing), 1.0, f32(max(pc.max_samples, 1u))));
    // [round 5a] cost: where both halves are (nearly) certain fallback the result is a smooth
    // single-frame smear anyway; cap the sample count there (pc.flick_cap, 0 = off)
    let fmin = min(s.fail_n, s.fail_p);
    if (pc.flick_cap > 0u && fmin > 0.85) {
        let cap = mix(f32(s.n), f32(min(pc.flick_cap, s.n)), smoothstep(0.85, 0.98, fmin));
        s.n = max(u32(ceil(cap)), 1u);
    }
    s.hudrej = 0.0;
    if (has(F_HUD)) {
        s.hudrej = smoothstep(1.0, 3.0, len);
    }
    return s;
}

// radiance at p at time i+t, as (sum w*c, sum w)
// blk: running "an overlay edge lies between p and the previous samples of this half" (the
// integration walks outward from t = 0, see integrate); dt = time step between samples
fn sample_t(p: vec2<f32>, t: f32, s: Setup, chroma: bool, blk: ptr<function, f32>, dt: f32) -> vec4<f32> {
    let next = t >= 0.0;
    var tau: f32;
    var fra: u32;
    var sc: f32;
    var v0: vec2<f32>;
    var w0: vec2<f32>;
    if (next) {
        tau = t;
        fra = 1u;
        sc = s.s_next;
        v0 = s.vn;
        w0 = s.wn;
    } else {
        tau = 1.0 + t;
        fra = 0u;
        sc = s.s_prev;
        v0 = s.vp;
        w0 = s.wp;
    }
    var fail = select(s.fail_p, s.fail_n, next);
    if (fail > 0.02 && fail < 0.98 && s.n >= 12u) {
        // [r10] between trust and fallback every sample takes one of the two paths, in proportion
        // (golden-ratio sequence along the streak): the same mean as computing and mixing both
        fail = select(0.0, 1.0, fract(abs(t) / dt * 0.618034 + 0.5) < fail);
    }
    var r2 = vec4<f32>(0.0);
    // [round 5a] cost: near-certain fallback / trust runs one path only
    if (fail < 0.98) {
        // The motion scale sc (matte, guard) scales TIME, not the vectors: both fetches keep
        // pointing at the same surface and sc -> 0 converges to F[i](p).
        var te = tau * sc;
        if (!next) {
            te = 1.0 - (1.0 - tau) * sc;
        }
        // A side: surface at a in frame A with a + te*fwd(a) = p (one fixed-point refinement;
        // the confidence comes with the same fetch)
        let ea = fa(next, p - te * v0);
        let a = p - te * ea.xy;
        // B side: surface at b in frame B with b + (1-te)*bwd(b) = p
        let eb = fb(next, p - (1.0 - te) * w0);
        let b = p - (1.0 - te) * eb.xy;
        var wa = (1.0 - te) * inside(a);
        var wb = te * inside(b);
        wa = wa * (0.05 + 0.95 * ea.z);
        wb = wb * (0.05 + 0.95 * eb.z);
        if (has(F_HUD)) {
            // [round 5a layers] one matte fetch per side gives the overlay matte and S
            // [round 5b speed] skipped where the tile map proves both factors are exactly 1
            if (!tile_free(a, s.hudrej, s.lay)) {
                let ma = matte(a);
                wa = wa * (1.0 - s.hudrej * ma.x) * layw(s.lay, ma.w);
            }
            if (!tile_free(b, s.hudrej, s.lay)) {
                let mb = matte(b);
                wb = wb * (1.0 - s.hudrej * mb.x) * layw(s.lay, mb.w);
            }
        }
        let cA = col(fra, a, chroma);
        let cB = col(fra + 1u, b, chroma);
        r2 = vec4<f32>(cA * wa + cB * wb, wa + wb);
    }
    if (fail <= 0.02) {
        return r2;
    }
    // fallback: single-frame gather from F[i] along the low-passed (smooth) motion
    let q = select(p + t * sc * s.lp, p - t * sc * s.ln, next);
    let c = col(1u, q, chroma);
    var w = inside(q);
    if (has(F_HUD)) {
        // [round 4 fix] same-layer stopgap: the gather stops at the first overlay matte it
        // crosses (tested at the sample and half a step back towards p), so a translucent panel's
        // interior gathers only from inside the panel and panel content does not streak out
        let mtq = matte(q);
        let mq = mtq.x;
        if (s.hudrej > 0.0) {
            let qh = mix(q, p, min(0.5 * dt / max(abs(t), 1e-4), 1.0));
            *blk = max(*blk, s.hudrej * max(mq, mask_at(qh)));
        }
        w = w * (1.0 - s.hudrej * mq) * (1.0 - *blk) * layw(s.lay, mtq.w);
    }
    let r1 = vec4<f32>(c * w, w);
    if (fail >= 0.98) {
        return r1;
    }
    return mix(r2, r1, fail);
}

fn debug_rgb(p: vec2<f32>, s: Setup) -> vec3<f32> {
    let m = mode();
    if (m == 1u) {
        // flow: hue = direction, brightness = magnitude (40 px = full)
        let v = s.vn;
        let mag = min(length(v) / 40.0, 1.0);
        let ang = atan2(v.y, v.x);
        let h = vec3<f32>(cos(ang), cos(ang - 2.094395), cos(ang + 2.094395)) * 0.5 + 0.5;
        return mix(vec3<f32>(1.0), h, mag);
    } else if (m == 2u) {
        // confidence: green = reliable, red = poor (min of both halves), blue = degradation
        let c = s.conf;
        let g = luma_at(1u, p);
        return mix(vec3<f32>(g * 0.4), vec3<f32>(1.0 - c, c, s.fail), 0.7);
    } else if (m == 3u) {
        // HUD view over the dimmed picture: red = matte M, green = overlay-edge e, blue = L1
        let g = luma_at(1u, p);
        let mt = matte(p);
        return mix(vec3<f32>(g), vec3<f32>(mt.x, mt.z, mt.y), 0.7);
    } else if (m == 4u) {
        // samples: black = 1, white = max_samples
        let x = f32(s.n - 1u) / f32(max(pc.max_samples, 2u) - 1u);
        return vec3<f32>(x, x, x);
    } else if (m == 8u) {
        // [round 5a layers] layer view over the dimmed picture: red = S, green = matte M
        let g = luma_at(1u, p);
        let mt = matte(p);
        return mix(vec3<f32>(g * 0.8), vec3<f32>(mt.w, mt.x * 0.7, 0.15), 0.6);
    } else if (m == 7u) {
        // refine: winning candidate of the fwd vector of pair (i,i+1) at p: grey local,
        // blue coarse, red zero, yellow temporal, green neighbour; dark = low confidence
        let k = round(cf(true, p).z * 32.0);
        var c = vec3<f32>(0.0, 0.85, 0.0);
        if (k < 0.5) {
            c = vec3<f32>(0.6);
        } else if (k < 1.5) {
            c = vec3<f32>(0.2, 0.4, 1.0);
        } else if (k < 2.5) {
            c = vec3<f32>(1.0, 0.1, 0.1);
        } else if (k < 3.5) {
            c = vec3<f32>(1.0, 0.9, 0.1);
        }
        let g = luma_at(1u, p);
        return mix(vec3<f32>(g), c * (0.3 + 0.7 * cf(true, p).x), 0.75);
    }
    return vec3<f32>(0.5);
}

fn integrate(p: vec2<f32>, chroma: bool) -> vec2<f32> {
    let s = setup(p);
    if (mode() != 0u) {
        let yuv = rgb_to_yuv(debug_rgb(p, s));
        if (chroma) {
            return yuv.yz;
        }
        return vec2<f32>(yuv.x, 0.0);
    }
    if (s.n <= 1u) {
        return fetch(1u, p, chroma);
    }
    var j = 0.5;
    if (has(F_JITTER)) {
        // chroma uses the luma pixel grid of its top-left luma pixel
        j = ign(floor(p) + vec2<f32>(f32(pc.frame % 64u) * 5.0, 0.0));
    }
    let n = s.n;
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    // [round 4 fix] walk outward from t = 0: first k0..n-1 (t >= 0, increasing), then k0-1..0
    // (t < 0, decreasing), so the fallback can stop at the first overlay edge on each side
    let span = s.t1 - s.t0;
    var k0 = 0u;
    if (span > 0.0) {
        k0 = u32(clamp(ceil(-s.t0 / span * f32(n) - j), 0.0, f32(n)));
    }
    let dt = span / f32(n);
    var blk = 0.0;
    for (var m = 0u; m < n; m = m + 1u) {
        var k = k0 + m;
        if (m >= n - k0) {
            k = n - 1u - m;
        }
        if (m == n - k0) {
            blk = 0.0;
        }
        let u = (f32(k) + j) / f32(n);
        var x = 2.0 * u - 1.0;
        let t = mix(s.t0, s.t1, u);
        if (has(F_WIN)) {
            x = (pc.xoff + t) * pc.xscale;
        }
        let r = sample_t(p, t, s, chroma, &blk, dt);
        let wc = curve(x);
        acc = acc + wc * r.xyz;
        wsum = wsum + wc * r.w;
    }
    // tiny weight on the real centre pixel: never divide by zero, still convex
    let eps = 1e-4;
    acc = acc + eps * col(1u, p, chroma);
    wsum = wsum + eps;
    return finish(acc / wsum, chroma);
}

fn to_byte(x: f32) -> u32 {
    return u32(clamp(round(x * 255.0), 0.0, 255.0));
}

// [round 5b long] one accumulation target: acc = (first ? 0 : acc) + w v; the last target
// writes the normalised byte into *ob instead of storing (each element is owned by one thread,
// so read-then-write needs no synchronisation)
fn acc_one(off: u32, w: f32, fl: u32, inv: f32, idx: u32, v: f32, ob: ptr<function, u32>) {
    if ((fl & 1u) == 0u) {
        return;
    }
    var prev = 0.0;
    if ((fl & 2u) == 0u) {
        prev = acc_buf[off + idx];
    }
    let sum = prev + w * v;
    if ((fl & 4u) != 0u) {
        *ob = to_byte(sum * inv);
    } else {
        acc_buf[off + idx] = sum;
    }
}
// [round 5b fix] HUD from the output's centre frame: a target whose centre frame is c-1 (code 1)
// or c+1 (code 3, flags bits 8-9) adds M (F_centre(p) - F_c(p)) to this tile, so a matted pixel
// (exposure shrunk to F_c(p)) shows the centre frame's HUD instead of a mix of the tile frames
fn ctr_code(fl: u32) -> u32 {
    let code = (fl >> 8u) & 3u;
    if ((code == 1u && has(F_PREV)) || (code == 3u && has(F_NEXT))) {
        return code;
    }
    return 0u;
}
fn ctr_any() -> bool {
    return has(F_HUD) && !has(F_ACC_ONLY) && (ctr_code(pc.a0_flags) != 0u || ctr_code(pc.a1_flags) != 0u);
}
fn ctr_shift(fl: u32, d: vec4<f32>) -> vec2<f32> {
    let code = ctr_code(fl);
    if (code == 1u) {
        return d.xy;
    } else if (code == 3u) {
        return d.zw;
    }
    return vec2<f32>(0.0);
}
// (M (F_{c-1} - F_c), M (F_{c+1} - F_c)) at p, luma in .x/.z or chroma in .xy/.zw
fn ctr_delta(p: vec2<f32>, chroma: bool) -> vec4<f32> {
    if (!ctr_any()) {
        return vec4<f32>(0.0);
    }
    let m = matte(p).x;
    if (m <= 0.0) {
        return vec4<f32>(0.0);
    }
    let f1 = fetch(1u, p, chroma);
    var d = vec4<f32>(0.0);
    if (has(F_PREV)) {
        d = vec4<f32>(m * (fetch(0u, p, chroma) - f1), d.zw);
    }
    if (has(F_NEXT)) {
        d = vec4<f32>(d.xy, m * (fetch(2u, p, chroma) - f1));
    }
    return d;
}
fn acc_byte(idx: u32, v: f32, d: vec2<f32>) -> u32 {
    var ob = 0u;
    acc_one(pc.a0_off, pc.a0_w, pc.a0_flags, pc.a0_inv, idx, v + ctr_shift(pc.a0_flags, vec4<f32>(d.x, 0.0, d.y, 0.0)).x, &ob);
    acc_one(pc.a1_off, pc.a1_w, pc.a1_flags, pc.a1_inv, idx, v + ctr_shift(pc.a1_flags, vec4<f32>(d.x, 0.0, d.y, 0.0)).x, &ob);
    return ob;
}
fn acc_final() -> bool {
    return ((pc.a0_flags | pc.a1_flags) & 4u) != 0u;
}

// [round 5b speed] tile map of the matte: tile (tx, ty) covers pixels [16 tx, 16 tx + 16) and its
// word holds max M (byte 0), min S (byte 1), max S (byte 2) over pixels [16 tx - 2, 16 tx + 17]
// (clamped), which contains every texel a bilinear matte(q) can read for q in the tile (with
// clamp-to-edge, also for q outside the frame after clamping the tile index). The matte is RGBA8,
// so the bytes are exact.
@compute @workgroup_size(8, 8, 1)
fn main_tile(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.lp_w || gid.y >= pc.lp_h) {
        return;
    }
    let lim = vec2<i32>(i32(pc.width) - 1, i32(pc.height) - 1);
    let o = vec2<i32>(gid.xy) * 16 - 2;
    var mmax = 0.0;
    var smin = 1.0;
    var smax = 0.0;
    for (var y = 0; y < 20; y = y + 1) {
        for (var x = 0; x < 20; x = x + 1) {
            let c = clamp(o + vec2<i32>(x, y), vec2<i32>(0, 0), lim);
            let m = textureLoad(mask_tex, c, 0);
            mmax = max(mmax, abs(m.x));
            smin = min(smin, m.w);
            smax = max(smax, m.w);
        }
    }
    let wv = u32(round(clamp(mmax, 0.0, 1.0) * 255.0)) | (u32(round(clamp(smin, 0.0, 1.0) * 255.0)) << 8u) | (u32(round(clamp(smax, 0.0, 1.0) * 255.0)) << 16u);
    gf_buf[4u + gid.y * pc.lp_w + gid.x] = bitcast<f32>(wv);
}
// true when matte(q) cannot change a sample weight: (1 - hudrej M) == 1 exactly (hudrej == 0 or
// M == 0 on every texel) and layw(lay, S) == 1 exactly (|lay - S| <= 0.2 on every texel; 0.001
// margin for the filter's rounding)
fn tile_free(q: vec2<f32>, hudrej: f32, lay: f32) -> bool {
    let tmax = vec2<f32>(f32(pc.lp_w) - 1.0, f32(pc.lp_h) - 1.0);
    let t = vec2<u32>(clamp(floor(q / 16.0), vec2<f32>(0.0, 0.0), tmax));
    let wv = bitcast<u32>(gf_buf[4u + t.y * pc.lp_w + t.x]);
    let smin = f32((wv >> 8u) & 255u) / 255.0;
    let smax = f32((wv >> 16u) & 255u) / 255.0;
    return ((wv & 255u) == 0u || hudrej == 0.0) && smax - lay <= 0.199 && lay - smin <= 0.199;
}

// [round 5b speed] one thread: the frame-level failure share of this blur (same loop as before)
@compute @workgroup_size(1, 1, 1)
fn main_gfail() {
    let g = global_fail();
    gf_buf[0] = g.x;
    gf_buf[1] = g.y;
    gf_buf[2] = g.z;
    gf_buf[3] = g.w;
}

@compute @workgroup_size(16, 16, 1)
fn main_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    // [round 5b speed] was computed by thread 0 of every workgroup behind a barrier
    g_fail = vec4<f32>(gf_buf[0], gf_buf[1], gf_buf[2], gf_buf[3]);
    let x4 = gid.x * 4u;
    if (x4 >= pc.width || gid.y >= pc.height) {
        return;
    }
    if (has(F_ACC)) {
        // [round 5b long] accumulate this tile into its output(s)
        var aw = 0u;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let p = vec2<f32>(f32(x4 + j) + 0.5, f32(gid.y) + 0.5);
            var v = 0.0;
            if (!has(F_ACC_ONLY)) {
                v = integrate(p, false).x;
            }
            let dl = ctr_delta(p, false);
            aw = aw | (acc_byte(gid.y * pc.width + x4 + j, v, dl.xz) << (8u * j));
        }
        if (acc_final()) {
            out_buf[(gid.y * pc.width + x4) / 4u] = aw;
        }
        return;
    }
    var word = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let p = vec2<f32>(f32(x4 + j) + 0.5, f32(gid.y) + 0.5);
        word = word | (to_byte(integrate(p, false).x) << (8u * j));
    }
    out_buf[(gid.y * pc.width + x4) / 4u] = word;
}

@compute @workgroup_size(16, 16, 1)
fn main_uv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // [round 5b speed] was computed by thread 0 of every workgroup behind a barrier
    g_fail = vec4<f32>(gf_buf[0], gf_buf[1], gf_buf[2], gf_buf[3]);
    let cx2 = gid.x * 2u;
    if (cx2 >= pc.width / 2u || gid.y >= pc.height / 2u) {
        return;
    }
    if (has(F_ACC)) {
        // [round 5b long] accumulate this tile into its output(s)
        let base = pc.width * pc.height + gid.y * pc.width + cx2 * 2u;
        var aw = 0u;
        for (var j = 0u; j < 2u; j = j + 1u) {
            let cx = cx2 + j;
            let p = vec2<f32>(f32(2u * cx) + 1.0, f32(2u * gid.y) + 1.0);
            var c = vec2<f32>(0.0);
            if (!has(F_ACC_ONLY)) {
                c = integrate(p, true);
            }
            let dc = ctr_delta(p, true);
            aw = aw | (acc_byte(base + 2u * j, c.x, dc.xz) << (16u * j)) | (acc_byte(base + 2u * j + 1u, c.y, dc.yw) << (16u * j + 8u));
        }
        if (acc_final()) {
            out_buf[base / 4u] = aw;
        }
        return;
    }
    var word = 0u;
    for (var j = 0u; j < 2u; j = j + 1u) {
        let cx = cx2 + j;
        // chroma sample centre in luma coordinates (left-sited horizontally is ignored)
        let p = vec2<f32>(f32(2u * cx) + 1.0, f32(2u * gid.y) + 1.0);
        let c = integrate(p, true);
        word = word | (to_byte(c.x) << (16u * j)) | (to_byte(c.y) << (16u * j + 8u));
    }
    out_buf[(pc.width * pc.height + gid.y * pc.width + cx2 * 2u) / 4u] = word;
}

// [r11] Quality mode: how far each 4x4 cell should move towards the second pass (`quality`), one
// byte per cell behind the picture: where the per-pixel motion is not confirmed (smoothed over
// ~6 px), and everywhere in a frame whose exposure half is closed. Never on HUD pixels.
fn unsure(p: vec2<f32>) -> f32 {
    var c = 1.0;
    if (has(F_NEXT)) {
        c = min(c, cf(true, p).x);
    }
    if (has(F_PREV)) {
        c = min(c, cf(false, p).y);
    }
    return 1.0 - clamp((c - 0.48) / 0.3, 0.0, 1.0);
}
@compute @workgroup_size(8, 8, 1)
fn main_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mw = pc.width / 4u;
    let mh = pc.height / 4u;
    let stride = (mw + 3u) / 4u;
    if (gid.x >= stride || gid.y >= mh) {
        return;
    }
    let gf = vec4<f32>(gf_buf[0], gf_buf[1], gf_buf[2], gf_buf[3]);
    let sh = smoothstep(vec2<f32>(0.5), vec2<f32>(0.75), gf.xy) * (1.0 - smoothstep(vec2<f32>(0.26), vec2<f32>(0.36), gf.zw));
    let closed = max(select(0.0, sh.x, has(F_NEXT)), select(0.0, sh.y, has(F_PREV)));
    var word = 0u;
    var done = !has(F_ACC);
    for (var j = 0u; j < 4u; j = j + 1u) {
        let c = vec2<u32>(gid.x * 4u + j, gid.y);
        if (c.x >= mw) {
            break;
        }
        var m = 0.0;
        if (!has(F_ACC_ONLY)) {
            let p = vec2<f32>(c) * 4.0 + 2.0;
            var sum = 0.0;
            var hud = 0.0;
            for (var y = -3; y <= 3; y = y + 1) {
                for (var x = -3; x <= 3; x = x + 1) {
                    let o = vec2<f32>(f32(x), f32(y));
                    let w = exp(-0.2222 * dot(o, o));
                    m = m + w * unsure(clamp(p + o * 4.0, vec2<f32>(0.5), vis() - 0.5));
                    sum = sum + w;
                    if (abs(x) < 2 && abs(y) < 2) {
                        hud = max(hud, abs(mask_at(p + o * 2.0)));
                    }
                }
            }
            m = max(m / sum, closed);
            if (has(F_HUD)) {
                m = m * (1.0 - clamp(2.0 * hud, 0.0, 1.0));
            }
        }
        if (has(F_ACC)) {
            // the largest value over the tiles of an output window
            for (var k = 0u; k < 2u; k = k + 1u) {
                let fl = select(pc.a1_flags, pc.a0_flags, k == 0u);
                if ((fl & 1u) == 0u) {
                    continue;
                }
                let second = select(pc.a1_off, pc.a0_off, k == 0u) != 0u;
                let at = 4u + pc.lp_w * pc.lp_h + c.y * mw + c.x + select(0u, mw * mh, second);
                var v = m;
                if ((fl & 2u) == 0u) {
                    v = max(v, gf_buf[at]);
                }
                if ((fl & 4u) != 0u) {
                    done = true;
                    word = word | (u32(round(clamp(v, 0.0, 1.0) * 255.0)) << (8u * j));
                } else {
                    gf_buf[at] = v;
                }
            }
        } else {
            word = word | (u32(round(clamp(m, 0.0, 1.0) * 255.0)) << (8u * j));
        }
    }
    if (done) {
        out_buf[pc.width * pc.height * 3u / 8u + gid.y * stride + gid.x] = word;
    }
}
"#;

// ---------------------------------------------------------------------------------------
// Round 4 engine: coarse (1/4 or 1/8 scale) optical-flow level. These passes do not touch
// the blur or HUD maths.
// ---------------------------------------------------------------------------------------

/// Box-filter downscale of the two frames of a pair (A = older, B = newer) into a packed R8
/// buffer (plane 0 = A, plane 1 = B, rows of `pitch` bytes), which the optical-flow queue
/// then copies into the coarse session's INPUT/REFERENCE images. A buffer (not a storage
/// image) avoids needing R8 storage-image support on an optical-flow input image.
pub const COARSE_DOWN: &str = r#"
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
var<immediate> pc: DownPc;

@group(0) @binding(0) var y_a: texture_2d<f32>;
@group(0) @binding(1) var y_b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;

fn box_at(plane: u32, c: vec2<u32>) -> f32 {
    let s = pc.scale;
    let lim = vec2<i32>(i32(pc.width) - 1, i32(pc.height) - 1);
    var acc = 0.0;
    for (var dy = 0u; dy < s; dy = dy + 1u) {
        for (var dx = 0u; dx < s; dx = dx + 1u) {
            let q = clamp(vec2<i32>(c * s + vec2<u32>(dx, dy)), vec2<i32>(0, 0), lim);
            if (plane == 0u) {
                acc = acc + textureLoad(y_a, q, 0).x;
            } else {
                acc = acc + textureLoad(y_b, q, 0).x;
            }
        }
    }
    return acc / f32(s * s);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let words = pc.pitch / 4u;
    if (gid.x >= words || gid.y >= pc.ch) {
        return;
    }
    let plane = gid.z;
    var word = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let x = gid.x * 4u + j;
        if (x < pc.cw) {
            let v = u32(clamp(round(box_at(plane, vec2<u32>(x, gid.y)) * 255.0), 0.0, 255.0));
            word = word | (v << (8u * j));
        }
    }
    out_buf[plane * words * pc.ch + gid.y * words + gid.x] = word;
}
"#;

/// Coarse flow conversion: like FLOW_CONVERT (same bindings and push-constant layout), but
/// the vectors are scaled from coarse pixels to FULL-RESOLUTION pixels (pad0 = scale), and
/// the consistency tolerance is the full-res one (1.5 px + 6% of |v|). Output per coarse
/// flow texel: flow .xy = fwd (anchored on A, into B), .zw = bwd (anchored on B, into A);
/// conf .x = fwd consistency, .y = bwd consistency, .z = 1.
pub const COARSE_CONVERT: &str = r#"
struct ConvPc {
    flow_w: u32,
    flow_h: u32,
    flags: u32,
    grid: u32,
    width: u32,
    height: u32,
    scale: u32,
    pad1: u32,
}
var<immediate> pc: ConvPc;

@group(0) @binding(0) var fwd_in: texture_2d<i32>;
@group(0) @binding(1) var bwd_in: texture_2d<i32>;
@group(0) @binding(2) var flow_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> export_buf: array<vec4<f32>>;
@group(0) @binding(4) var conf_out: texture_storage_2d<rgba16float, write>;

// coarse-pixel vectors
fn ld_f(c: vec2<i32>) -> vec2<f32> {
    let cc = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(pc.flow_w) - 1, i32(pc.flow_h) - 1));
    return vec2<f32>(textureLoad(fwd_in, cc, 0).xy) * (1.0 / 32.0);
}
fn ld_b(c: vec2<i32>) -> vec2<f32> {
    let cc = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(pc.flow_w) - 1, i32(pc.flow_h) - 1));
    return vec2<f32>(textureLoad(bwd_in, cc, 0).xy) * (1.0 / 32.0);
}

fn consistency(c: vec2<i32>, v: vec2<f32>, is_fwd: bool) -> f32 {
    let g = f32(pc.grid);
    let pos = (vec2<f32>(c) + 0.5) * g + v;
    let dims = vec2<f32>(f32(pc.width), f32(pc.height));
    if (pos.x < 0.0 || pos.y < 0.0 || pos.x >= dims.x || pos.y >= dims.y) {
        return 1.0;
    }
    let tc = vec2<i32>(floor(pos / g));
    var o: vec2<f32>;
    if (is_fwd) {
        o = ld_b(tc);
    } else {
        o = ld_f(tc);
    }
    let s = f32(pc.scale);
    let err = length(v + o) * s;
    let tol = 1.5 + 0.06 * length(v) * s;
    let r = err / tol;
    return exp(-0.5 * r * r);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.flow_w || gid.y >= pc.flow_h) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    let f = ld_f(c);
    let b = ld_b(c);
    let s = f32(pc.scale);
    let v = vec4<f32>(f, b) * s;
    textureStore(flow_out, c, v);
    let cf = consistency(c, f, true);
    let cb = consistency(c, b, false);
    textureStore(conf_out, c, vec4<f32>(cf, cb, 1.0, 1.0));
    if ((pc.flags & 1u) != 0u) {
        export_buf[gid.y * pc.flow_w + gid.x] = v;
    }
}
"#;

/// External hints for the full-resolution session: the coarse FORWARD flow, bilinearly
/// resampled to the hint grid and scaled to full-res pixels, packed as S10.5 (i16 x, i16 y
/// per u32) into a buffer that the optical-flow queue copies into the HINT image.
pub const HINT_PACK: &str = r#"
struct HintPc {
    hw: u32,
    hh: u32,
    cfw: u32,
    cfh: u32,
    hgrid: f32,
    // full-res pixels per coarse flow texel (scale * coarse grid)
    ctexel: f32,
    scale: f32,
    pad0: u32,
}
var<immediate> pc: HintPc;

@group(0) @binding(0) var cfwd: texture_2d<i32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

fn ld(c: vec2<i32>) -> vec2<f32> {
    let cc = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(pc.cfw) - 1, i32(pc.cfh) - 1));
    return vec2<f32>(textureLoad(cfwd, cc, 0).xy);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.hw || gid.y >= pc.hh) {
        return;
    }
    let centre = (vec2<f32>(gid.xy) + 0.5) * pc.hgrid;
    let t = centre / pc.ctexel - 0.5;
    let t0 = floor(t);
    let f = t - t0;
    let c0 = vec2<i32>(t0);
    let a = mix(ld(c0), ld(c0 + vec2<i32>(1, 0)), f.x);
    let b = mix(ld(c0 + vec2<i32>(0, 1)), ld(c0 + vec2<i32>(1, 1)), f.x);
    // raw units are 1/32 coarse px; full-res S10.5 = raw * scale
    let v = clamp(round(mix(a, b, f.y) * pc.scale), vec2<f32>(-32768.0), vec2<f32>(32767.0));
    let vi = vec2<i32>(v);
    out_buf[gid.y * pc.hw + gid.x] = (bitcast<u32>(vi.x) & 0xffffu) | ((bitcast<u32>(vi.y) & 0xffffu) << 16u);
}
"#;

/// Engine debug views (replace mask+blur when selected; NV12 straight into the readback
/// buffer). mode 5 "coarse": coarse forward flow of pair (i, i+1), same colours as
/// `--debug-view flow` (hue = direction, saturation = |v| / 40 px), darkened where the
/// coarse fwd/bwd check fails. mode 6 "hint-diff": over the dimmed picture, red = |local fwd
/// - coarse fwd| (32 px = full), green = local fwd confidence, blue = coarse fwd confidence.
pub const ENGINE_VIEW: &str = r#"
struct ViewPc {
    width: u32,
    height: u32,
    mode: u32,
    pad0: u32,
    // full-res extent covered by the local / coarse flow images (texels x pixels per texel)
    lext: vec2<f32>,
    cext: vec2<f32>,
}
var<immediate> pc: ViewPc;

@group(0) @binding(0) var lin: sampler;
@group(0) @binding(1) var y_c: texture_2d<f32>;
@group(0) @binding(2) var flow_l: texture_2d<f32>;
@group(0) @binding(3) var flow_c: texture_2d<f32>;
@group(0) @binding(4) var conf_l: texture_2d<f32>;
@group(0) @binding(5) var conf_c: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<u32>;

fn rgb_to_yuv(c: vec3<f32>) -> vec3<f32> {
    let y = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    return vec3<f32>(
        (16.0 + 219.0 * y) / 255.0,
        (128.0 + 224.0 * (c.z - y) / 1.8556) / 255.0,
        (128.0 + 224.0 * (c.x - y) / 1.5748) / 255.0,
    );
}

fn view_rgb(p: vec2<f32>) -> vec3<f32> {
    let g = textureSampleLevel(y_c, lin, p / vec2<f32>(f32(pc.width), f32(pc.height)), 0.0).x;
    let vl = textureSampleLevel(flow_l, lin, p / pc.lext, 0.0).xy;
    let vc = textureSampleLevel(flow_c, lin, p / pc.cext, 0.0).xy;
    let cl = textureSampleLevel(conf_l, lin, p / pc.lext, 0.0).x;
    let cc = textureSampleLevel(conf_c, lin, p / pc.cext, 0.0).x;
    if (pc.mode == 5u) {
        let mag = min(length(vc) / 40.0, 1.0);
        let ang = atan2(vc.y, vc.x);
        let h = vec3<f32>(cos(ang), cos(ang - 2.094395), cos(ang + 2.094395)) * 0.5 + 0.5;
        return mix(vec3<f32>(1.0), h, mag) * (0.35 + 0.65 * cc);
    }
    let d = min(length(vl - vc) / 32.0, 1.0);
    return mix(vec3<f32>(g * 0.5), vec3<f32>(d, cl, cc), 0.7);
}

fn to_byte(x: f32) -> u32 {
    return u32(clamp(round(x * 255.0), 0.0, 255.0));
}

@compute @workgroup_size(16, 16, 1)
fn main_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x4 = gid.x * 4u;
    if (x4 >= pc.width || gid.y >= pc.height) {
        return;
    }
    var word = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let p = vec2<f32>(f32(x4 + j) + 0.5, f32(gid.y) + 0.5);
        word = word | (to_byte(rgb_to_yuv(view_rgb(p)).x) << (8u * j));
    }
    out_buf[(gid.y * pc.width + x4) / 4u] = word;
}

@compute @workgroup_size(16, 16, 1)
fn main_uv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cx2 = gid.x * 2u;
    if (cx2 >= pc.width / 2u || gid.y >= pc.height / 2u) {
        return;
    }
    var word = 0u;
    for (var j = 0u; j < 2u; j = j + 1u) {
        let cx = cx2 + j;
        let p = vec2<f32>(f32(2u * cx) + 1.0, f32(2u * gid.y) + 1.0);
        let c = rgb_to_yuv(view_rgb(p));
        word = word | (to_byte(c.y) << (16u * j)) | (to_byte(c.z) << (16u * j + 8u));
    }
    out_buf[(pc.width * pc.height + gid.y * pc.width + cx2 * 2u) / 4u] = word;
}
"#;

// ---------------------------------------------------------------------------------------
// Round 4 picture: candidate validation (REFINE) and the low-passed field (REFINE_LP).
// ---------------------------------------------------------------------------------------

/// Candidate validation for one frame pair (A = older, B = newer), at HALF resolution.
/// For every half-res texel (full-res position p = 2h + 1) and both directions, candidate
/// vectors {local flow, coarse flow, zero, previous pair's refined vector, local flow of 8
/// neighbours 8 px away} are scored by photometric consistency between the two real frames:
/// mean |X(p+o) - Y(p+o+v)| over a 3x3 window at 2 px spacing (luma) + 0.5 x chroma at p,
/// plus a small bias per candidate kind. Output: ref .xy = refined fwd (anchored on A),
/// .zw = refined bwd (anchored on B), full-res pixels; conf .x/.y = photometric confidence of
/// the winner (1 when its target leaves the frame: unverifiable, the blur rejects
/// out-of-frame fetches), .z/.w = winning candidate kind / 16 (debug view).
pub const REFINE: &str = r#"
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
    cext_x: f32,
    cext_y: f32,
    // full-res pixels per refined texel (2 = half resolution)
    rgrid: f32,
    pad0: u32,
}
var<immediate> pc: RefPc;

@group(0) @binding(0) var lin: sampler;
@group(0) @binding(1) var y_a: texture_2d<f32>;
@group(0) @binding(2) var y_b: texture_2d<f32>;
@group(0) @binding(3) var uv_a: texture_2d<f32>;
@group(0) @binding(4) var uv_b: texture_2d<f32>;
@group(0) @binding(5) var flow: texture_2d<f32>;
@group(0) @binding(6) var cflow: texture_2d<f32>;
@group(0) @binding(7) var ref_prev: texture_2d<f32>;
// outputs, packed per anchor: A image = (fwd.xy, fwd conf, kind/16), B image = (bwd.xy, ...)
@group(0) @binding(8) var ref_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var conf_out: texture_storage_2d<rgba16float, write>;
// previous pair's refined B image (temporal candidate of the bwd vector)
@group(0) @binding(10) var ref_prev_b: texture_2d<f32>;

const R_PREV: u32 = 1u;     // ref_prev holds the previous pair's refined field
const R_PASS: u32 = 4u;     // pass-through: output the local flow (A/B switch)

fn bufd() -> vec2<f32> {
    return vec2<f32>(f32(pc.width), f32(pc.height));
}
fn visd() -> vec2<f32> {
    return vec2<f32>(f32(pc.vis_w), f32(pc.vis_h));
}
fn yl(b: bool, q: vec2<f32>) -> f32 {
    let qc = clamp(q, vec2<f32>(0.5), visd() - vec2<f32>(0.5));
    if (b) {
        return textureSampleLevel(y_b, lin, qc / bufd(), 0.0).x;
    }
    return textureSampleLevel(y_a, lin, qc / bufd(), 0.0).x;
}
fn cl(b: bool, q: vec2<f32>) -> vec2<f32> {
    let qc = clamp(q, vec2<f32>(1.0), visd() - vec2<f32>(1.0));
    if (b) {
        return textureSampleLevel(uv_b, lin, qc / bufd(), 0.0).xy;
    }
    return textureSampleLevel(uv_a, lin, qc / bufd(), 0.0).xy;
}
fn raw(q: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(flow, lin, q / (vec2<f32>(f32(pc.flow_w), f32(pc.flow_h)) * pc.grid), 0.0);
}
fn crs(q: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(cflow, lin, q / vec2<f32>(pc.cext_x, pc.cext_y), 0.0);
}
fn tmp(q: vec2<f32>) -> vec4<f32> {
    let uv = q / (vec2<f32>(f32(pc.rw), f32(pc.rh)) * pc.rgrid);
    return vec4<f32>(textureSampleLevel(ref_prev, lin, uv, 0.0).xy, textureSampleLevel(ref_prev_b, lin, uv, 0.0).xy);
}

struct Best {
    v: vec2<f32>,
    cost: f32,
    kind: f32,
    oof: f32,
}

// cost of vector v for anchor frame X (bwd: X = B) against the target frame Y
fn cost_of(bwd: bool, p: vec2<f32>, v: vec2<f32>, xs: array<f32, 9>, xc: vec2<f32>) -> vec2<f32> {
    var s = 0.0;
    var n = 0.0;
    let vv = visd();
    for (var k = 0; k < 9; k = k + 1) {
        let o = vec2<f32>(f32(k % 3 - 1), f32(k / 3 - 1)) * 2.0;
        let q = p + o + v;
        if (q.x < 0.0 || q.y < 0.0 || q.x > vv.x || q.y > vv.y) {
            continue;
        }
        s = s + abs(yl(!bwd, q) - xs[k]);
        n = n + 1.0;
    }
    if (n < 4.5) {
        // target leaves the frame: unverifiable. [round 4 fix] it competes at the failure
        // level (12/255), so it wins only where nothing verifiable matches (was 3/255, which beat
        // every honest candidate in a flick and left a full-confidence band at all frame edges)
        return vec2<f32>(12.0 / 255.0, 1.0);
    }
    let dc = abs(cl(!bwd, p + v) - xc);
    return vec2<f32>(s / n + 0.25 * (dc.x + dc.y), 0.0);
}

fn refine(bwd: bool, p: vec2<f32>) -> Best {
    var xs: array<f32, 9>;
    var mean = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        let o = vec2<f32>(f32(k % 3 - 1), f32(k / 3 - 1)) * 2.0;
        xs[k] = yl(bwd, p + o);
        mean = mean + xs[k];
    }
    mean = mean / 9.0;
    let xc = cl(bwd, p);
    let r = raw(p);
    var loc = r.xy;
    if (bwd) {
        loc = r.zw;
    }
    var b: Best;
    b.v = loc;
    let c0 = cost_of(bwd, p, loc, xs, xc);
    b.cost = c0.x;
    b.kind = 0.0;
    b.oof = c0.y;
    if ((pc.flags & R_PASS) != 0u) {
        return b;
    }
    // 0 local, 1 coarse, 2 zero, 3 temporal, 4..11 neighbours; [r7] 12..15 at 28 px and 16..19 at
    // 64 px: beside a hand-held object the optical flow of the scenery is the object's for some
    // 30 px, and the near neighbours are all inside that band (dark, unblurred strip along the
    // radio in Sons of the Forest)
    for (var k = 1; k < 20; k = k + 1) {
        var v = vec2<f32>(0.0);
        var bias = 0.0;
        if (k == 1) {
            let c = crs(p);
            v = select(c.xy, c.zw, bwd);
            bias = 0.6 / 255.0;
        } else if (k == 2) {
            // [r8] was 0.6: on weakly textured ground "stands still" matched about as well as the
            // real motion and won in blobs; overlays have the HUD pass and the static guard
            v = vec2<f32>(0.0);
            bias = 3.0 / 255.0;
        } else if (k == 3) {
            if ((pc.flags & R_PREV) == 0u) {
                continue;
            }
            let t = tmp(p);
            v = select(t.xy, t.zw, bwd);
            bias = 0.4 / 255.0;
        } else {
            var ang = f32(k - 4) * 0.785398;
            var dist = 8.0;
            bias = 0.8 / 255.0;
            if (k >= 16) {
                ang = f32(k - 16) * 1.570796;
                dist = 64.0;
                bias = 1.2 / 255.0;
            } else if (k >= 12) {
                ang = f32(k - 12) * 1.570796 + 0.785398;
                dist = 28.0;
                bias = 1.0 / 255.0;
            }
            let q = p + vec2<f32>(cos(ang), sin(ang)) * dist;
            let rq = raw(q);
            v = select(rq.xy, rq.zw, bwd);
        }
        let c = cost_of(bwd, p, v, xs, xc);
        let ce = c.x + bias;
        if (ce < b.cost) {
            b.v = v;
            b.cost = ce;
            b.kind = f32(k);
            b.oof = c.y;
        }
    }
    // [r12] nothing fits well: settle on the exact vector around the best one. It differs along a
    // turning object, and the optical flow loses thin parts (antenna, spear tip) to the fast
    // scenery behind them. (Candidates from 120 to 340 px away found false matches: horror 481.)
    if (b.cost > 5.0 / 255.0) {
        for (var i = 0; i < 24; i = i + 1) {
            let ang = f32(i % 8) * 0.785398;
            let v = b.v + vec2<f32>(cos(ang), sin(ang)) * select(select(1.0, 2.0, i < 16), 5.0, i < 8);
            let c = cost_of(bwd, p, v, xs, xc);
            if (c.y < 0.5 && c.x + 0.3 / 255.0 < b.cost) {
                b.v = v;
                b.cost = c.x + 0.3 / 255.0;
            }
        }
    }
    // texture contrast of the window scales the tolerance (sub-pixel misregistration of
    // high-contrast texture costs more than codec noise on flat areas)
    var con = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        con = con + abs(xs[k] - mean);
    }
    b.cost = b.cost / (1.0 + 4.0 * con / 9.0);
    return b;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.rw || gid.y >= pc.rh) {
        return;
    }
    let p = (vec2<f32>(gid.xy) + 0.5) * pc.rgrid;
    let f = refine(false, p);
    let b = refine(true, p);
    let tau = 3.0 / 255.0;
    var cf = 1.0 - smoothstep(tau, 4.0 * tau, f.cost);
    var cb = 1.0 - smoothstep(tau, 4.0 * tau, b.cost);
    // [round 4 fix] an unverifiable (out-of-frame) winner gets a neutral confidence and is
    // flagged with .w < 0, so REFINE_LP leaves it out of the confidence mean
    var kf = f.kind / 32.0;
    var kb = b.kind / 32.0;
    if (f.oof > 0.5) {
        cf = 0.5;
        kf = -1.0;
    }
    if (b.oof > 0.5) {
        cb = 0.5;
        kb = -1.0;
    }
    textureStore(ref_out, vec2<i32>(gid.xy), vec4<f32>(f.v, cf, kf));
    textureStore(conf_out, vec2<i32>(gid.xy), vec4<f32>(b.v, cb, kb));
}
"#;

/// [r8] Clean-up of the refined field: REFINE's bindings and helpers with another entry point
/// (`flow` = raw refined fwd field, `cflow` = raw refined bwd field).
pub fn refine_med() -> String {
    let head = &REFINE[..REFINE.find("@compute").expect("REFINE entry point")];
    format!("{head}{}", REFINE_MED_MAIN.replace("//VOTE\n", &med_vote()))
}

/// The vote of `clean`, written out without arrays or loops: indexed local arrays cost 5 ms per
/// frame here (they live in memory, not in registers).
fn med_vote() -> String {
    use std::fmt::Write;
    const N: usize = 21;
    let mut s =
        String::from("    let v0 = e0.xy;\n    let w0 = 0.01 + e0.z * e0.z;\n    var s0 = 0.0;\n");
    for k in 1..N {
        // golden-angle spiral, about 1 to 29 texels
        let a = k as f32 * 2.399_963;
        let r = 1.2 + 0.07 * (k * k) as f32;
        let (x, y) = ((a.cos() * r).round() as i32, (a.sin() * r).round() as i32);
        let far = 1.0 - 0.4 * k as f32 / (N - 1) as f32;
        let _ = write!(
            s,
            "    let t{k} = tap(bwd, clamp(gc + vec2<i32>({x}, {y}), vec2<i32>(0), hi), yc, cc);\n    \
             let v{k} = t{k}.xy;\n    let w{k} = {far:.3} * t{k}.z;\n    var s{k} = 0.0;\n"
        );
    }
    s.push_str("    var d = 0.0;\n");
    for i in 0..N {
        for j in i + 1..N {
            let _ = write!(
                s,
                "    d = min(length(v{i} - v{j}), 6.0);\n    s{i} = s{i} + w{j} * d;\n    \
                 s{j} = s{j} + w{i} * d;\n"
            );
        }
    }
    s.push_str("    var vb = v0;\n    var bs = s0 * 0.95;\n    let wsum = w0");
    for k in 1..N {
        let _ = write!(s, " + w{k}");
    }
    s.push_str(";\n");
    for k in 1..N {
        let _ = write!(
            s,
            "    if (w{k} > 1e-4 && s{k} < bs) {{\n        bs = s{k};\n        vb = v{k};\n    }}\n"
        );
    }
    s
}

/// Every texel compares its vector with those of the pixels of the same surface around it (same
/// anchor frame, similar luma and chroma, weighted by confidence) and takes the one they agree
/// on: a weighted vector median with a truncated distance, i.e. the strongest mode, never an
/// average. Removes stray zero vectors in moving scenery and pulls the ragged motion border of a
/// hand-held object to its image edge. A vector that matches clearly better than the agreed one
/// is kept (small objects with a motion of their own).
const REFINE_MED_MAIN: &str = r#"
fn raw_at(bwd: bool, c: vec2<i32>) -> vec4<f32> {
    if (bwd) {
        return textureLoad(cflow, c, 0);
    }
    return textureLoad(flow, c, 0);
}

fn conf_from(cost: f32, xs: array<f32, 9>) -> f32 {
    var mean = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        mean = mean + xs[k] / 9.0;
    }
    var con = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        con = con + abs(xs[k] - mean);
    }
    let tau = 3.0 / 255.0;
    return 1.0 - smoothstep(tau, 4.0 * tau, cost / (1.0 + 4.0 * con / 9.0));
}

// vector of a neighbour and its say: confidence x similarity to the centre pixel
fn tap(bwd: bool, c: vec2<i32>, yc: f32, cc: vec2<f32>) -> vec3<f32> {
    let e = raw_at(bwd, c);
    let q = (vec2<f32>(c) + 0.5) * pc.rgrid;
    let dc = abs(cl(bwd, q) - cc);
    let d = abs(yl(bwd, q) - yc) + 2.0 * (dc.x + dc.y);
    return vec3<f32>(e.xy, (0.004 + e.z * e.z) * exp(-d * 14.0));
}

// [r10] first trusted vector along a ray from gc; .z = its weight as the motion of the lost pixel at
// p (0 = none). It has to explain why p was lost: following it leads to a place that belongs to
// something else in the other frame, i.e. p slides behind an object (or came out from behind it).
fn ray(bwd: bool, gc: vec2<i32>, p: vec2<f32>, k: i32, yc: f32, cc: vec2<f32>) -> vec4<f32> {
    let ang = f32(k) * 0.3926991;
    let dir = vec2<f32>(cos(ang), sin(ang));
    let hi = vec2<i32>(i32(pc.rw) - 1, i32(pc.rh) - 1);
    for (var j = 1; j <= 7; j = j + 1) {
        let r = 3.0 * f32(j) + f32(j * j);
        let c = gc + vec2<i32>(dir * r);
        if (any(c < vec2<i32>(0)) || any(c > hi)) {
            break;
        }
        let e = raw_at(bwd, c);
        if (e.z < 0.45 || e.w < -0.5) {
            continue;
        }
        let l = length(e.xy);
        let q = p + e.xy;
        let t = vec2<i32>(floor(q / pc.rgrid));
        if (l < 4.0 || any(t < vec2<i32>(0)) || any(t > hi)) {
            return vec4<f32>(0.0);
        }
        let o = raw_at(!bwd, t);
        let hid = smoothstep(0.4, 0.7, o.z) * smoothstep(0.35, 0.65, length(o.xy + e.xy) / l);
        let s = (vec2<f32>(c) + 0.5) * pc.rgrid;
        let dc = abs(cl(bwd, s) - cc);
        let d = abs(yl(bwd, s) - yc) + 2.0 * (dc.x + dc.y);
        return vec4<f32>(e.xy, max(hid, 0.15) * exp(-4.0 * d) / (r + 6.0), hid);
    }
    return vec4<f32>(0.0);
}

// motion of a pixel that has no counterpart in the other frame; .z = 0: not found
fn fill(bwd: bool, gc: vec2<i32>, p: vec2<f32>, yc: f32, cc: vec2<f32>) -> vec3<f32> {
    // one round: the best vector so far and the mean of those like it
    var b = vec3<f32>(0.0);
    var v = vec2<f32>(0.0);
    var w = 0.0;
    var u = 0.0;
    for (var k = 0; k < 16; k = k + 1) {
        let h = ray(bwd, gc, p, (k * 5) % 16, yc, cc);
        if (h.z <= 0.0) {
            continue;
        }
        if (h.z > b.z) {
            if (length(h.xy - b.xy) > 0.3 * length(h.xy) + 2.0) {
                v = vec2<f32>(0.0);
                w = 0.0;
                u = 0.0;
            }
            b = h.xyz;
        }
        if (length(h.xy - b.xy) < 0.3 * length(b.xy) + 2.0) {
            v = v + h.z * h.xy;
            w = w + h.z;
            u = u + h.z * h.w;
        }
    }
    if (b.z < 0.0008) {
        return vec3<f32>(0.0, 0.0, -1.0);
    }
    return vec3<f32>(v / w, u / w);
}

fn clean(bwd: bool, gc: vec2<i32>) -> vec4<f32> {
    let e0 = raw_at(bwd, gc);
    if ((pc.flags & R_PASS) != 0u) {
        return e0;
    }
    let hi = vec2<i32>(i32(pc.rw) - 1, i32(pc.rh) - 1);
    // four direct neighbours agree and match: nothing to do (most of the picture)
    var spread = 0.0;
    var cmin = e0.z;
    var cavg = 0.2 * e0.z;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(select(0, 2 - 4 * (k / 2), k % 2 == 0), select(0, 2 - 4 * (k / 2), k % 2 == 1));
        let e = raw_at(bwd, clamp(gc + o, vec2<i32>(0), hi));
        spread = max(spread, length(e.xy - e0.xy));
        cmin = min(cmin, e.z);
        cavg = cavg + 0.2 * e.z;
    }
    if (spread < 1.0 && cmin > 0.35) {
        return e0;
    }
    let p = (vec2<f32>(gc) + 0.5) * pc.rgrid;
    let yc = yl(bwd, p);
    let cc = cl(bwd, p);
    if (cavg < 0.45) {
        let h = fill(bwd, gc, p, yc, cc);
        if (h.z >= 0.0) {
            return vec4<f32>(h.xy, mix(0.5, 0.7, h.z), 0.875);
        }
    }
//VOTE
    // no majority (mean truncated distance to the winner above half the maximum): a flick with
    // random vectors; leave it to the low-passed fallback
    if (length(vb - e0.xy) < 1.0 || bs > 3.0 * wsum) {
        return e0;
    }
    var xs: array<f32, 9>;
    for (var k = 0; k < 9; k = k + 1) {
        xs[k] = yl(bwd, p + vec2<f32>(f32(k % 3 - 1), f32(k / 3 - 1)) * 2.0);
    }
    let c0 = cost_of(bwd, p, e0.xy, xs, cc);
    let c1 = cost_of(bwd, p, vb, xs, cc);
    if (c0.y < 0.5 && c0.x + 5.0 / 255.0 < c1.x && e0.z > 0.5) {
        return e0;
    }
    if (c1.y > 0.5) {
        return vec4<f32>(vb, 0.5, -1.0);
    }
    // never surer than its surroundings: on a flat wall in a flick every vector "matches", and
    // the smooth fallback has to stay in charge there
    let zb = min(conf_from(c1.x, xs), cavg + 0.1);
    return vec4<f32>(vb, zb, 0.9375);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.rw || gid.y >= pc.rh) {
        return;
    }
    let c = vec2<i32>(gid.xy);
    textureStore(ref_out, c, clean(false, c));
    textureStore(conf_out, c, clean(true, c));
}
"#;

/// Low-passed refined field per pair at 1/16 resolution (texel = 16 full-res px): each
/// texel averages the half-res refined field over a 48x48 px neighbourhood (12x12 bilinear
/// taps). lp .xy/.zw = (conf^2 + 0.02)-weighted mean fwd/bwd vectors, lpc .x/.y = mean
/// fwd/bwd confidence. Sampled bilinearly by the blur: the degradation factor and the
/// fallback motion are smooth in space by construction.
pub const REFINE_LP: &str = r#"
struct LpPc {
    rw: u32,
    rh: u32,
    lw: u32,
    lh: u32,
    rgrid: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
var<immediate> pc: LpPc;

@group(0) @binding(0) var lin: sampler;
@group(0) @binding(1) var ref_in: texture_2d<f32>;
@group(0) @binding(2) var conf_in: texture_2d<f32>;
@group(0) @binding(3) var lp_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var lpc_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pc.lw || gid.y >= pc.lh) {
        return;
    }
    // centre of the LP texel in full-res pixels (16 px per LP texel)
    let c = (vec2<f32>(gid.xy) + 0.5) * 16.0;
    let rd = vec2<f32>(f32(pc.rw), f32(pc.rh)) * pc.rgrid;
    var af = vec2<f32>(0.0);
    var ab = vec2<f32>(0.0);
    var wf = 0.0;
    var wb = 0.0;
    var cs = vec2<f32>(0.0);
    var cn = vec2<f32>(0.0);
    var ag = vec2<f32>(0.0);
    var an = vec2<f32>(0.0);
    let rl = vec2<i32>(i32(pc.rw) - 1, i32(pc.rh) - 1);
    for (var y = 0; y < 12; y = y + 1) {
        for (var x = 0; x < 12; x = x + 1) {
            // taps 4 px apart; [round 4 fix] point loads so the out-of-frame flag (.w < 0) is
            // not blended with verified texels
            let q = c + (vec2<f32>(f32(x), f32(y)) - 5.5) * 4.0;
            let tc = clamp(vec2<i32>(floor(q / pc.rgrid)), vec2<i32>(0, 0), rl);
            let ea = textureLoad(ref_in, tc, 0);
            let eb = textureLoad(conf_in, tc, 0);
            // [r10] do the two directions agree? On a plain wall almost every vector matches the
            // picture; only a true one is confirmed from the other frame
            let ta = vec2<i32>(floor((q + ea.xy) / pc.rgrid));
            let tb = vec2<i32>(floor((q + eb.xy) / pc.rgrid));
            if (((x + y) & 1) == 0 && all(ta >= vec2<i32>(0)) && all(ta <= rl)) {
                let d = length(ea.xy + textureLoad(conf_in, ta, 0).xy);
                ag.x = ag.x + 1.0 - smoothstep(1.0, 2.0, d / (2.0 + 0.08 * length(ea.xy)));
                an.x = an.x + 1.0;
            }
            if (((x + y) & 1) == 1 && all(tb >= vec2<i32>(0)) && all(tb <= rl)) {
                let d = length(eb.xy + textureLoad(ref_in, tb, 0).xy);
                ag.y = ag.y + 1.0 - smoothstep(1.0, 2.0, d / (2.0 + 0.08 * length(eb.xy)));
                an.y = an.y + 1.0;
            }
            let w1 = ea.z * ea.z + 0.02;
            let w2 = eb.z * eb.z + 0.02;
            af = af + w1 * ea.xy;
            ab = ab + w2 * eb.xy;
            wf = wf + w1;
            wb = wb + w2;
            // unverifiable winners do not vote in the confidence mean
            let vf = select(1.0, 0.0, ea.w < -0.5);
            let vb = select(1.0, 0.0, eb.w < -0.5);
            cs = cs + vec2<f32>(ea.z * vf, eb.z * vb);
            cn = cn + vec2<f32>(vf, vb);
        }
    }
    // no verified texel at all (whole neighbourhood leaves the frame): neutral 0.5
    let cm = select(vec2<f32>(0.5), cs / max(cn, vec2<f32>(1.0)), cn > vec2<f32>(0.5));
    textureStore(lp_out, vec2<i32>(gid.xy), vec4<f32>(af / wf, ab / wb));
    // share of confirmed vectors around here; too few to tell (all leave the frame): no verdict
    let sh = select(vec2<f32>(1.0), ag / max(an, vec2<f32>(1.0)), an > vec2<f32>(10.0));
    textureStore(lpc_out, vec2<i32>(gid.xy), vec4<f32>(cm, sh));
}
"#;

pub fn compile(name: &str, src: &str) -> Result<Vec<u32>> {
    compile_opts(name, src, true)
}

/// Without naga's guard against endless loops, which costs time in every iteration: only for
/// shaders whose loops all have constant bounds (the network's).
pub fn compile_fast(name: &str, src: &str) -> Result<Vec<u32>> {
    compile_opts(name, src, false)
}

fn compile_opts(name: &str, src: &str, bound_loops: bool) -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| {
        Error(format!(
            "shader {name}: WGSL parse error: {}",
            e.emit_to_string(src)
        ))
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::IMMEDIATES
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    );
    let info = validator.validate(&module).map_err(|e| {
        Error(format!(
            "shader {name}: validation error: {}",
            e.emit_to_string(src)
        ))
    })?;
    let mut opts = naga::back::spv::Options {
        lang_version: (1, 3),
        force_loop_bounding: bound_loops,
        ..Default::default()
    };
    opts.flags.remove(naga::back::spv::WriterFlags::DEBUG);
    opts.flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    naga::back::spv::write_vec(&module, &info, &opts, None)
        .map_err(|e| Error(format!("shader {name}: SPIR-V write error: {e}")))
}

#[cfg(test)]
mod tests {
    #[test]
    fn shaders_compile() {
        for (n, s) in [
            ("refine_med", super::refine_med().as_str()),
            ("conv", super::FLOW_CONVERT),
            ("hud", super::HUD),
            ("blur", super::BLUR),
            ("coarse_down", super::COARSE_DOWN),
            ("coarse_convert", super::COARSE_CONVERT),
            ("hint_pack", super::HINT_PACK),
            ("engine_view", super::ENGINE_VIEW),
            ("refine", super::REFINE),
            ("refine_lp", super::REFINE_LP),
        ] {
            super::compile(n, s).unwrap();
        }
    }
}
