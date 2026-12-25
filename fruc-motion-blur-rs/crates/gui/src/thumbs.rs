//! Pictures of the clips: one frame from the middle of each, read by ffmpeg in the background
//! (a few at a time, below normal priority), the ones on screen first. They are kept as small
//! JPEGs in the settings folder, so the next start has them at once.

use egui::{Color32, ColorImage, TextureHandle, TextureOptions};
use fmb_queue::JobView;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};

/// A picture as it is read and kept, for the clip in the viewer; the list uses a third of it.
const LARGE: [usize; 2] = [960, 540];
const SMALL: [usize; 2] = [LARGE[0] / 3, LARGE[1] / 3];
/// Pictures of the film strip.
const STRIP: [usize; 2] = [192, 108];
/// Frames in it.
pub const STRIP_FRAMES: u32 = 14;
/// Clips read at the same time.
const WORKERS: usize = 3;
/// Files kept in the folder: more than the first number are cut down to the second.
const FILES: [usize; 2] = [600, 400];

#[derive(Clone)]
pub struct Pic {
    pub sharp: TextureHandle,
    /// Smeared sideways, and a colour of the picture for buttons (the small ones only).
    pub smear: Option<(TextureHandle, Color32)>,
}

/// Which picture of a clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum What {
    /// For the list, with the smeared one and the colour.
    Small,
    /// For the viewer.
    Large,
    /// One of the frames of the film strip.
    Strip(u32),
    /// The exact frame at this time (milliseconds).
    At(u32),
}

/// Picks a kind of picture.
type Which = fn(What) -> bool;

impl What {
    /// Textures kept at most; the ones not seen for longest go first.
    const KEPT: [(Which, usize); 4] = [
        (|w| w == What::Small, 160),
        (|w| w == What::Large, 6),
        (|w| matches!(w, What::Strip(_)), 4 * STRIP_FRAMES as usize),
        (|w| matches!(w, What::At(_)), 6),
    ];
}

type Key = (Arc<Path>, What);

struct Made {
    key: Key,
    sharp: Option<ColorImage>,
    smear: Option<(ColorImage, Color32)>,
}

struct Entry {
    /// `None`: there is no picture.
    pic: Option<Pic>,
    seen: u64,
}

/// What the threads work on.
#[derive(Default)]
struct Work {
    /// In the order they are needed; replaced every frame, so clips scrolled past are skipped.
    wanted: VecDeque<(Key, f64)>,
    busy: HashSet<Key>,
    end: bool,
}

type Shared = Arc<(Mutex<Work>, Condvar)>;

pub struct Thumbs {
    have: HashMap<Key, Entry>,
    /// Asked for since the last update.
    asked: VecDeque<(Key, f64)>,
    work: Shared,
    made: Receiver<Made>,
    now: u64,
}

impl Thumbs {
    pub fn new(ctx: &egui::Context) -> Self {
        let (tx, made) = channel();
        let work = Shared::default();
        for n in 0..WORKERS {
            let (w, c, tx) = (work.clone(), ctx.clone(), tx.clone());
            let run = move || {
                worker(&w, &tx, &c);
                if n == 0 {
                    tidy(&folder());
                }
            };
            if let Err(e) = std::thread::Builder::new()
                .name("clip pictures".into())
                .spawn(run)
            {
                log::warn!("clip pictures: {e}");
            }
        }
        Self {
            have: HashMap::new(),
            asked: VecDeque::new(),
            work,
            made,
            now: 0,
        }
    }

    /// Once per frame: takes over finished pictures and hands on what is still missing, `rest`
    /// (clips further down the list) last.
    pub fn update(&mut self, ctx: &egui::Context, rest: &[JobView]) {
        self.now += 1;
        let mut done = Vec::new();
        while let Ok(m) = self.made.try_recv() {
            let name = format!("clip {}", m.key.0.display());
            let load = |img| ctx.load_texture(&name, img, TextureOptions::LINEAR);
            let pic = m.sharp.map(|img| Pic {
                sharp: load(img),
                smear: m.smear.map(|(img, c)| (load(img), c)),
            });
            done.push(m.key.clone());
            let seen = self.now;
            self.have.insert(m.key, Entry { pic, seen });
        }
        let mut wanted = std::mem::take(&mut self.asked);
        for j in rest {
            if let Some(info) = &j.info {
                wanted.push_back(((j.path.clone(), What::Small), info.duration));
            }
        }
        wanted.retain(|(k, _)| !self.have.contains_key(k));
        if (!wanted.is_empty() || !done.is_empty())
            && let Ok(mut w) = self.work.0.lock()
        {
            for k in &done {
                w.busy.remove(k);
            }
            wanted.retain(|(k, _)| !w.busy.contains(k));
            w.wanted = wanted;
            if !w.wanted.is_empty() {
                self.work.1.notify_all();
            }
        }
        for (kind, keep) in What::KEPT {
            while self.have.keys().filter(|k| kind(k.1)).count() > keep {
                let old = self
                    .have
                    .iter()
                    .filter(|(k, _)| kind(k.1))
                    .min_by_key(|(_, e)| e.seen)
                    .map(|(k, e)| (k.clone(), e.seen));
                match old {
                    Some((k, seen)) if seen + 1 < self.now => self.have.remove(&k),
                    _ => break,
                };
            }
        }
    }

    pub fn get(&mut self, j: &JobView, what: What) -> Option<Pic> {
        // The length is known once the clip was read; before that nothing is asked for.
        let info = j.info.as_ref()?;
        let key = (j.path.clone(), what);
        if let Some(e) = self.have.get_mut(&key) {
            e.seen = self.now;
            return e.pic.clone();
        }
        self.asked.push_back((key, info.duration));
        None
    }
}

impl Drop for Thumbs {
    fn drop(&mut self) {
        if let Ok(mut w) = self.work.0.lock() {
            w.wanted.clear();
            w.end = true;
        }
        self.work.1.notify_all();
    }
}

fn worker(work: &(Mutex<Work>, Condvar), tx: &Sender<Made>, ctx: &egui::Context) {
    loop {
        let (key, length) = {
            let Ok(mut w) = work.0.lock() else { return };
            loop {
                if w.end {
                    return;
                }
                if let Some(x) = w.wanted.pop_front() {
                    w.busy.insert(x.0.clone());
                    break x;
                }
                w = match work.1.wait(w) {
                    Ok(w) => w,
                    Err(_) => return,
                };
            }
        };
        let (sharp, smear) = match key.1 {
            What::Large => (picture(&key.0, length), None),
            What::Small => match picture(&key.0, length) {
                Some(f) => (Some(smaller(&f)), Some((smeared(&f), accent(&f)))),
                None => (None, None),
            },
            What::Strip(i) => {
                let at = length * (f64::from(i) + 0.5) / f64::from(STRIP_FRAMES);
                let jpg = source(&key.0).and_then(|f| read(&f, STRIP, Seek::Near(at)));
                (jpg.and_then(|d| decode(&d)), None)
            }
            What::At(ms) => {
                let at = f64::from(ms) / 1000.0;
                let jpg = source(&key.0).and_then(|f| {
                    read(&f, LARGE, Seek::Exact(at, true))
                        .filter(|d| !d.is_empty())
                        .or_else(|| read(&f, LARGE, Seek::Exact(at, false)))
                });
                (jpg.and_then(|d| decode(&d)), None)
            }
        };
        if tx.send(Made { key, sharp, smear }).is_err() {
            return;
        }
        ctx.request_repaint();
    }
}

/// The backdrop of the empty window: made from one of the built-in pictures.
pub fn built_in(ctx: &egui::Context) -> Option<Pic> {
    let img = crate::widgets::decode(include_bytes!("../assets/presets/short.png"))?;
    let load = |img| ctx.load_texture("built-in backdrop", img, TextureOptions::LINEAR);
    let smear = (load(smeared(&img)), crate::theme::START.accent);
    Some(Pic {
        sharp: load(img),
        smear: Some(smear),
    })
}

fn folder() -> PathBuf {
    fmb_core::config_path().with_file_name("clip pictures")
}

/// Removes the oldest files once there are many.
fn tidy(dir: &Path) {
    let Ok(list) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<_> = list
        .flatten()
        .filter(|f| f.path().extension().is_some_and(|e| e == "jpg"))
        .filter_map(|f| Some((f.metadata().ok()?.modified().ok()?, f.path())))
        .collect();
    if files.len() > FILES[0] {
        files.sort();
        for (_, f) in &files[..files.len() - FILES[1]] {
            let _ = std::fs::remove_file(f);
        }
    }
}

/// The file to read (self-test: a picture that stands for a clip that does not exist).
fn source(path: &Path) -> Option<PathBuf> {
    if cfg!(feature = "selftest")
        && let Some(dir) = std::env::var_os("FMB_THUMB_DIR")
    {
        return Some(PathBuf::from(dir).join(path.with_extension("jpg").file_name()?));
    }
    Some(path.to_path_buf())
}

/// The clip's picture from the folder, else from the clip.
fn picture(path: &Path, length: f64) -> Option<ColorImage> {
    let file = source(path)?;
    let meta = std::fs::metadata(&file).ok()?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (
        file.to_string_lossy().to_lowercase(),
        meta.len(),
        meta.modified().ok(),
    )
        .hash(&mut h);
    let kept = folder().join(format!("{:016x}.jpg", h.finish()));
    if let Some(img) = std::fs::read(&kept).ok().and_then(|d| decode(&d)) {
        return Some(img);
    }
    // Only a complete frame near the middle is decoded: up to 20 times quicker than the exact
    // middle. Some files have none there: then the very first frame.
    let jpg = read(&file, LARGE, Seek::Near(length / 2.0))
        .filter(|d| !d.is_empty())
        .or_else(|| read(&file, LARGE, Seek::First))?;
    let img = decode(&jpg)?;
    if std::fs::create_dir_all(folder()).is_ok() {
        // (written aside first: another window may read it at the same time)
        let part = kept.with_extension(format!("{}.part", std::process::id()));
        if std::fs::write(&part, &jpg).is_err() || std::fs::rename(&part, &kept).is_err() {
            let _ = std::fs::remove_file(&part);
        }
    }
    Some(img)
}

fn decode(jpg: &[u8]) -> Option<ColorImage> {
    let mut d = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(jpg));
    let rgb = d.decode().ok()?;
    let (w, h) = d.dimensions()?;
    let known = [w, h] == LARGE || [w, h] == STRIP;
    (known && rgb.len() == w * h * 3).then(|| ColorImage::from_rgb([w, h], &rgb))
}

#[derive(Clone, Copy)]
enum Seek {
    First,
    /// A complete frame at or before this time: quick.
    Near(f64),
    /// The frame at this time, decoded on the graphics card (`true`) or the processor.
    Exact(f64, bool),
}

/// One frame as a JPEG of `size`.
fn read(file: &Path, size: [usize; 2], seek: Seek) -> Option<Vec<u8>> {
    let [w, h] = size;
    // (the pictures of the self-test have only one frame)
    let seek = if file.extension().is_some_and(|e| e == "jpg") {
        Seek::First
    } else {
        seek
    };
    let mut cmd: Vec<std::ffi::OsString> = Vec::new();
    let add = |cmd: &mut Vec<std::ffi::OsString>, args: &[&str]| {
        cmd.extend(args.iter().map(Into::into));
    };
    add(&mut cmd, &["-v", "error", "-nostdin", "-threads", "2"]);
    match seek {
        Seek::First => {}
        Seek::Near(s) => {
            add(&mut cmd, &["-skip_frame", "nokey", "-noaccurate_seek"]);
            add(&mut cmd, &["-ss", &format!("{s:.2}")]);
        }
        Seek::Exact(s, gpu) => {
            if gpu {
                add(&mut cmd, &["-hwaccel", "cuda"]);
            }
            add(&mut cmd, &["-ss", &format!("{s:.3}")]);
        }
    }
    cmd.extend(["-i".into(), file.into()]);
    add(&mut cmd, &["-frames:v", "1", "-an", "-sn", "-dn", "-vf"]);
    cmd.push(format!(
        "scale={w}:{h}:force_original_aspect_ratio=increase:flags=area,crop={w}:{h},format=yuvj420p"
    ).into());
    add(
        &mut cmd,
        &["-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "-"],
    );
    fmb_core::ffmpeg_output(&cmd, std::time::Duration::from_secs(20))
}

/// A third of the size.
fn smaller(img: &ColorImage) -> ColorImage {
    let [w, h] = SMALL;
    let from = img.pixels();
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut s = [0u16; 3];
            for v in 0..3 {
                for u in 0..3 {
                    let c = from[(y * 3 + v) * LARGE[0] + x * 3 + u];
                    s[0] += u16::from(c.r());
                    s[1] += u16::from(c.g());
                    s[2] += u16::from(c.b());
                }
            }
            out.push(Color32::from_rgb(
                (s[0] / 9) as u8,
                (s[1] / 9) as u8,
                (s[2] / 9) as u8,
            ));
        }
    }
    ColorImage::new(SMALL, out)
}

/// The picture small, soft and pulled far to the sides, as if the camera turned quickly.
fn smeared(img: &ColorImage) -> ColorImage {
    const W: usize = 240;
    const H: usize = 135;
    let [w, h] = img.resolution();
    let from = img.pixels();
    let mut px = vec![[0f32; 3]; W * H];
    let (sx, sy) = (w / W, h / H);
    for y in 0..H {
        for x in 0..W {
            let o = &mut px[y * W + x];
            for v in 0..sy {
                for u in 0..sx {
                    let c = from[(y * sy + v) * w + x * sx + u];
                    for (o, c) in o.iter_mut().zip([c.r(), c.g(), c.b()]) {
                        *o += f32::from(c) / (sx * sy) as f32;
                    }
                }
            }
        }
    }
    for _ in 0..2 {
        px = blurred(&px, W, H, 26, true);
    }
    px = blurred(&px, W, H, 1, false);
    let pixels = px
        .iter()
        .map(|p| {
            // darker, so text on top stays readable
            let f = |v: f32| (v * 0.62).round().clamp(0.0, 150.0) as u8;
            Color32::from_rgb(f(p[0]), f(p[1]), f(p[2]))
        })
        .collect();
    ColorImage::new([W, H], pixels)
}

fn blurred(px: &[[f32; 3]], w: usize, h: usize, r: usize, sideways: bool) -> Vec<[f32; 3]> {
    let (len, n) = if sideways { (w, h) } else { (h, w) };
    let at = |line: usize, i: usize| if sideways { line * w + i } else { i * w + line };
    let mut out = vec![[0f32; 3]; px.len()];
    for line in 0..n {
        for i in 0..len {
            let (a, b) = (i.saturating_sub(r), (i + r).min(len - 1));
            let mut s = [0f32; 3];
            for k in a..=b {
                for (s, v) in s.iter_mut().zip(px[at(line, k)]) {
                    *s += v;
                }
            }
            out[at(line, i)] = s.map(|v| v / (b - a + 1) as f32);
        }
    }
    out
}

/// The strongest colour of the picture, made light enough to stand on a dark window.
fn accent(img: &ColorImage) -> Color32 {
    let mut bins = [0f32; 24];
    for c in img.pixels().iter().step_by(17) {
        let h = egui::ecolor::Hsva::from(*c);
        // Skin, dust and mud are everywhere: only real colours count.
        if h.s > 0.35 && h.v > 0.25 {
            bins[((h.h * 24.0) as usize).min(23)] += h.s * h.s * h.v;
        }
    }
    let total: f32 = bins.iter().sum();
    let score = |i: usize| bins[i] + 0.5 * (bins[(i + 1) % 24] + bins[(i + 23) % 24]);
    let best = (0..24).max_by(|a, b| score(*a).total_cmp(&score(*b)));
    let (Some(best), true) = (best, total > img.pixels().len() as f32 / 17.0 * 0.004) else {
        return crate::theme::START.accent;
    };
    let hue = (best as f32 + 0.5) / 24.0;
    let light = |c: Color32| {
        let [r, g, b, _] = egui::Rgba::from(c).to_array();
        0.2126 * r + 0.7152 * g + 0.0722 * b
    };
    let mut s = 0.72;
    let mut c = Color32::from(egui::ecolor::Hsva::new(hue, s, 1.0, 1.0));
    while light(c) < 0.42 && s > 0.2 {
        s -= 0.03;
        c = Color32::from(egui::ecolor::Hsva::new(hue, s, 1.0, 1.0));
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_of_a_picture() {
        let grey = ColorImage::filled([64, 64], Color32::from_gray(90));
        assert_eq!(accent(&grey), crate::theme::START.accent);
        let mut red = grey.clone();
        red.pixels_mut()[..2000].fill(Color32::from_rgb(200, 20, 20));
        let c = accent(&red);
        assert!(c.r() > c.g() && c.r() > c.b(), "{c:?}");
    }

    #[test]
    fn smearing_keeps_flat_areas() {
        let img = ColorImage::filled([960, 540], Color32::from_gray(100));
        let s = smeared(&img);
        assert!(s.pixels().iter().all(|c| c.r() == 62 && c.g() == 62));
    }
}
