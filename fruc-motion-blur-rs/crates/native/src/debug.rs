//! CPU-side debug helpers: NV12 -> RGB, flow visualisation, flow-based warping, PNG output,
//! flow statistics. Used by fmb-lab to prove the flow is right.

use std::path::Path;

use crate::{Error, Result};

pub struct Nv12<'a> {
    pub data: &'a [u8],
    pub w: usize,
    pub h: usize,
}

impl Nv12<'_> {
    pub fn y_at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x] as f32
    }
    fn uv_at(&self, cx: usize, cy: usize) -> (f32, f32) {
        let o = self.w * self.h + cy * self.w + cx * 2;
        (self.data[o] as f32, self.data[o + 1] as f32)
    }
    /// bilinear luma at continuous position (pixel centres at +0.5), clamped
    pub fn y_bilinear(&self, px: f32, py: f32) -> f32 {
        let x = (px - 0.5).clamp(0.0, (self.w - 1) as f32);
        let y = (py - 0.5).clamp(0.0, (self.h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let a = self.y_at(x0, y0) * (1.0 - fx) + self.y_at(x1, y0) * fx;
        let b = self.y_at(x0, y1) * (1.0 - fx) + self.y_at(x1, y1) * fx;
        a * (1.0 - fy) + b * fy
    }
    pub fn uv_bilinear(&self, px: f32, py: f32) -> (f32, f32) {
        let cw = self.w / 2;
        let ch = self.h / 2;
        let x = (px / 2.0 - 0.5).clamp(0.0, (cw - 1) as f32);
        let y = (py / 2.0 - 0.5).clamp(0.0, (ch - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(cw - 1);
        let y1 = (y0 + 1).min(ch - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let l = |a: (f32, f32), b: (f32, f32), t: f32| {
            (a.0 * (1.0 - t) + b.0 * t, a.1 * (1.0 - t) + b.1 * t)
        };
        let a = l(self.uv_at(x0, y0), self.uv_at(x1, y0), fx);
        let b = l(self.uv_at(x0, y1), self.uv_at(x1, y1), fx);
        l(a, b, fy)
    }
}

/// BT.709 limited range YUV -> 8-bit RGB
pub fn yuv_to_rgb(y: f32, u: f32, v: f32) -> [u8; 3] {
    let c = (y - 16.0) * (255.0 / 219.0);
    let d = (u - 128.0) * (255.0 / 224.0);
    let e = (v - 128.0) * (255.0 / 224.0);
    let r = c + 1.5748 * e;
    let g = c - 0.1873 * d - 0.4681 * e;
    let b = c + 1.8556 * d;
    [
        r.round().clamp(0.0, 255.0) as u8,
        g.round().clamp(0.0, 255.0) as u8,
        b.round().clamp(0.0, 255.0) as u8,
    ]
}

/// Dense flow field at flow-grid resolution.
pub struct Flow<'a> {
    pub v: &'a [[f32; 4]],
    pub fw: usize,
    pub fh: usize,
    pub grid: f32,
}

impl Flow<'_> {
    /// bilinear sample of the flow at continuous luma position; comp 0 = forward, 1 = backward
    pub fn at(&self, px: f32, py: f32, comp: usize) -> (f32, f32) {
        let x = (px / self.grid - 0.5).clamp(0.0, (self.fw - 1) as f32);
        let y = (py / self.grid - 0.5).clamp(0.0, (self.fh - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.fw - 1);
        let y1 = (y0 + 1).min(self.fh - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let g = |xx: usize, yy: usize| {
            let t = self.v[yy * self.fw + xx];
            (t[comp * 2], t[comp * 2 + 1])
        };
        let l = |a: (f32, f32), b: (f32, f32), t: f32| {
            (a.0 * (1.0 - t) + b.0 * t, a.1 * (1.0 - t) + b.1 * t)
        };
        l(l(g(x0, y0), g(x1, y0), fx), l(g(x0, y1), g(x1, y1), fx), fy)
    }
}

pub fn nv12_to_rgb(f: &Nv12) -> Vec<u8> {
    let mut out = vec![0u8; f.w * f.h * 3];
    for y in 0..f.h {
        for x in 0..f.w {
            let (u, v) = f.uv_at(x / 2, y / 2);
            out[(y * f.w + x) * 3..][..3].copy_from_slice(&yuv_to_rgb(f.y_at(x, y), u, v));
        }
    }
    out
}

/// Backward warp: out(p) = src(p + flow_comp(p)), i.e. pull `src` onto the frame the flow
/// component is anchored on.
pub fn warp_rgb(src: &Nv12, flow: &Flow, comp: usize) -> (Vec<u8>, Vec<f32>) {
    let (w, h) = (src.w, src.h);
    let mut out = vec![0u8; w * h * 3];
    let mut luma = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let (dx, dy) = flow.at(px, py, comp);
            let (qx, qy) = (px + dx, py + dy);
            let yy = src.y_bilinear(qx, qy);
            let (u, v) = src.uv_bilinear(qx, qy);
            luma[y * w + x] = yy;
            out[(y * w + x) * 3..][..3].copy_from_slice(&yuv_to_rgb(yy, u, v));
        }
    }
    (out, luma)
}

fn hsv(h: f32, s: f32, v: f32) -> [u8; 3] {
    let h6 = (h.rem_euclid(1.0)) * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    let (r, g, b) = match i {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

/// HSV flow visualisation at full luma resolution: hue = direction, saturation/value grow
/// with magnitude (white = static). `max_mag` maps to full saturation.
pub fn flow_hsv(flow: &Flow, w: usize, h: usize, comp: usize, max_mag: f32) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = flow.at(x as f32 + 0.5, y as f32 + 0.5, comp);
            let m = (dx * dx + dy * dy).sqrt();
            let ang = dy.atan2(dx) / std::f32::consts::TAU;
            let s = (m / max_mag).min(1.0);
            out[(y * w + x) * 3..][..3].copy_from_slice(&hsv(ang, s, 1.0));
        }
    }
    out
}

pub fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Result<()> {
    let f = std::fs::File::create(path)
        .map_err(|e| Error(format!("create {}: {e}", path.display())))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut wr = enc.write_header().map_err(|e| Error(format!("png: {e}")))?;
    wr.write_image_data(rgb)
        .map_err(|e| Error(format!("png: {e}")))?;
    Ok(())
}

/// side-by-side (horizontal) concat of equally sized RGB images, each downscaled 2x
pub fn side_by_side_half(imgs: &[&[u8]], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let hw = w / 2;
    let hh = h / 2;
    let ow = hw * imgs.len();
    let mut out = vec![0u8; ow * hh * 3];
    for (k, img) in imgs.iter().enumerate() {
        for y in 0..hh {
            for x in 0..hw {
                for c in 0..3 {
                    let s = img[((2 * y) * w + 2 * x) * 3 + c] as u32
                        + img[((2 * y) * w + 2 * x + 1) * 3 + c] as u32
                        + img[((2 * y + 1) * w + 2 * x) * 3 + c] as u32
                        + img[((2 * y + 1) * w + 2 * x + 1) * 3 + c] as u32;
                    out[(y * ow + k * hw + x) * 3 + c] = ((s + 2) / 4) as u8;
                }
            }
        }
    }
    (out, ow, hh)
}

#[derive(Debug, Default, Clone)]
pub struct MagStats {
    pub mean: f32,
    pub p50: f32,
    pub p90: f32,
    pub p99: f32,
    pub max: f32,
    pub frac_over_1px: f32,
}

/// magnitude statistics of flow component `comp` over flow texels inside the luma-space
/// rectangle (x, y, w, h)
pub fn mag_stats(flow: &Flow, comp: usize, rect: (usize, usize, usize, usize)) -> MagStats {
    let g = flow.grid as usize;
    let mut m: Vec<f32> = Vec::new();
    for fy in rect.1 / g..((rect.1 + rect.3) / g).min(flow.fh) {
        for fx in rect.0 / g..((rect.0 + rect.2) / g).min(flow.fw) {
            let t = flow.v[fy * flow.fw + fx];
            m.push((t[comp * 2].powi(2) + t[comp * 2 + 1].powi(2)).sqrt());
        }
    }
    if m.is_empty() {
        return MagStats::default();
    }
    m.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f32| m[((m.len() - 1) as f32 * p) as usize];
    MagStats {
        mean: m.iter().sum::<f32>() / m.len() as f32,
        p50: q(0.5),
        p90: q(0.9),
        p99: q(0.99),
        max: *m.last().unwrap(),
        frac_over_1px: m.iter().filter(|&&x| x > 1.0).count() as f32 / m.len() as f32,
    }
}

/// mean absolute luma difference over the frame minus a border
pub fn mad(a: &[f32], b: &[f32], w: usize, h: usize, border: usize) -> f32 {
    let mut s = 0f64;
    let mut n = 0u64;
    for y in border..h - border {
        for x in border..w - border {
            s += (a[y * w + x] - b[y * w + x]).abs() as f64;
            n += 1;
        }
    }
    (s / n as f64) as f32
}

/// mean forward/backward consistency error |fwd(p) + bwd(p + fwd(p))| in px over the frame
pub fn fb_consistency(flow: &Flow, w: usize, h: usize) -> f32 {
    let mut s = 0f64;
    let mut n = 0u64;
    let step = flow.grid as usize;
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let px = x as f32 + 0.5 * step as f32;
            let py = y as f32 + 0.5 * step as f32;
            let (fx, fy) = flow.at(px, py, 0);
            let (bx, by) = flow.at(px + fx, py + fy, 1);
            s += (((fx + bx).powi(2) + (fy + by).powi(2)).sqrt()) as f64;
            n += 1;
        }
    }
    (s / n as f64) as f32
}

/// Round 4: reliability of one flow field for the pair (A, B).
#[derive(Debug, Default, Clone, Copy)]
pub struct RelStats {
    /// mean forward magnitude (px)
    pub mag: f32,
    /// fraction of in-frame lattice points whose forward vector passes the fwd/bwd check
    /// (|fwd(p) + bwd(p + fwd(p))| < 1.5 px + 6% |fwd|), and the same for backward; averaged
    pub pass: f32,
    /// fraction of lattice points whose target leaves the frame (not counted in `pass`)
    pub out: f32,
    /// mean |B(p) - A(p + bwd(p))| (8-bit luma) over the frame minus the border
    pub mad: f32,
    /// the same over the pixels whose target p + bwd(p) stays inside the frame (content that
    /// enters the frame cannot be warped), and that fraction of pixels
    pub mad_in: f32,
    pub frac_in: f32,
    /// forward direction: mean |A(p) - B(p + fwd(p))| over pixels whose target stays inside
    /// (external hints only steer the forward flow)
    pub mad_fwd_in: f32,
}

/// Reliability of `flow` (fwd anchored on A, bwd anchored on B, full-res px) plus the
/// per-block (16x16 px) sums of the warp error, for "best candidate" oracle estimates.
pub fn reliability(a: &Nv12, b: &Nv12, flow: &Flow, border: usize) -> (RelStats, Vec<f64>) {
    let (w, h) = (a.w, a.h);
    let (bw, bh) = (w.div_ceil(16), h.div_ceil(16));
    let mut blocks = vec![0f64; bw * bh];
    let mut s = 0f64;
    let mut n = 0u64;
    let (mut s_in, mut n_in) = (0f64, 0u64);
    let (mut s_f, mut n_f) = (0f64, 0u64);
    for y in border..h - border {
        for x in border..w - border {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let (dx, dy) = flow.at(px, py, 1);
            let e = (a.y_bilinear(px + dx, py + dy) - b.y_at(x, y)).abs() as f64;
            s += e;
            n += 1;
            let (qx, qy) = (px + dx, py + dy);
            if qx >= 0.0 && qy >= 0.0 && qx < w as f32 && qy < h as f32 {
                s_in += e;
                n_in += 1;
            }
            let (fx, fy) = flow.at(px, py, 0);
            let (rx, ry) = (px + fx, py + fy);
            if rx >= 0.0 && ry >= 0.0 && rx < w as f32 && ry < h as f32 {
                s_f += (b.y_bilinear(rx, ry) - a.y_at(x, y)).abs() as f64;
                n_f += 1;
            }
            blocks[(y / 16) * bw + x / 16] += e;
        }
    }
    let mut mag = 0f64;
    let mut pass = 0u64;
    let mut inside = 0u64;
    let mut outside = 0u64;
    let mut cnt = 0u64;
    for y in (2..h).step_by(4) {
        for x in (2..w).step_by(4) {
            let (px, py) = (x as f32, y as f32);
            for comp in 0..2 {
                let (vx, vy) = flow.at(px, py, comp);
                if comp == 0 {
                    mag += ((vx * vx + vy * vy).sqrt()) as f64;
                    cnt += 1;
                }
                let (qx, qy) = (px + vx, py + vy);
                if qx < 0.0 || qy < 0.0 || qx >= w as f32 || qy >= h as f32 {
                    outside += 1;
                    continue;
                }
                inside += 1;
                let (ox, oy) = flow.at(qx, qy, 1 - comp);
                let err = ((vx + ox).powi(2) + (vy + oy).powi(2)).sqrt();
                if err < 1.5 + 0.06 * (vx * vx + vy * vy).sqrt() {
                    pass += 1;
                }
            }
        }
    }
    let st = RelStats {
        mag: (mag / cnt.max(1) as f64) as f32,
        pass: pass as f32 / inside.max(1) as f32,
        out: outside as f32 / (inside + outside).max(1) as f32,
        mad: (s / n.max(1) as f64) as f32,
        mad_in: (s_in / n_in.max(1) as f64) as f32,
        frac_in: n_in as f32 / n.max(1) as f32,
        mad_fwd_in: (s_f / n_f.max(1) as f64) as f32,
    };
    (st, blocks)
}

/// Mean warp error if every 16x16 block could pick the best of several fields (oracle).
pub fn oracle_mad(fields: &[&[f64]], n_pixels: usize) -> f32 {
    let nb = fields[0].len();
    let mut s = 0f64;
    for i in 0..nb {
        s += fields.iter().map(|f| f[i]).fold(f64::MAX, f64::min);
    }
    (s / n_pixels.max(1) as f64) as f32
}
