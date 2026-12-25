//! The small movements of the app: bars that leave a trail, things that glide or slide into
//! place. Nothing moves with the CPU renderer or when Windows' "Animation effects" are off, and
//! nothing keeps moving (and redrawing) unless something is being rendered.

use crate::host::Renderer;
use egui::{Color32, Context, Id, Mesh, Painter, Pos2, Rect, Shape, TextureId, pos2, vec2};
use std::cell::Cell;
use std::time::Duration;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

pub fn init(renderer: Renderer) {
    ON.set(renderer == Renderer::Gpu && crate::platform::animations_on());
}

/// After `theme::init`.
pub fn init_style(ctx: &Context) {
    // egui's own fades (menus, tooltips, dialogs, scrolling)
    ctx.all_styles_mut(|s| {
        if !on() {
            s.animation_time = 0.0;
            s.scroll_animation = egui::style::ScrollAnimation::none();
        }
    });
}

/// Self-test: how long the UI pass took and how far apart the frames are, with `FMB_FRAME_LOG`
/// naming the file.
#[cfg(feature = "selftest")]
pub fn log_frame(started: std::time::Instant, note: &str) {
    use std::io::Write as _;
    use std::sync::{Mutex, OnceLock};
    type Log = Option<Mutex<(std::io::BufWriter<std::fs::File>, std::time::Instant)>>;
    static LOG: OnceLock<Log> = OnceLock::new();
    let log = LOG.get_or_init(|| {
        let f = std::fs::File::create(std::env::var_os("FMB_FRAME_LOG")?).ok()?;
        Some(Mutex::new((
            std::io::BufWriter::new(f),
            std::time::Instant::now(),
        )))
    });
    if let Some(Ok(mut l)) = log.as_ref().map(|l| l.lock()) {
        let at = l.1.elapsed().as_secs_f64() * 1e3;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let start = at - ms;
        let _ = writeln!(l.0, "{start:.2} {ms:.3} {note}");
        let _ = l.0.flush();
    }
}

/// Whether things may move.
pub fn on() -> bool {
    ON.get()
}

/// `value`, following changes smoothly.
pub fn glide(ctx: &Context, id: Id, value: f32, seconds: f32) -> f32 {
    if !on() {
        return value;
    }
    ctx.animate_value_with_time(id, value, seconds)
}

/// 0 to 1 while `yes`, back to 0 when not.
pub fn fade(ctx: &Context, id: Id, yes: bool, seconds: f32) -> f32 {
    if !on() {
        return f32::from(u8::from(yes));
    }
    ctx.animate_bool_with_time_and_easing(id, yes, seconds, egui::emath::easing::cubic_out)
}

/// 0 to 1 during the first moments of the thing called `id`, starting `delay` seconds after it
/// was first seen.
pub fn appear(ctx: &Context, id: Id, delay: f32, seconds: f32) -> f32 {
    if !on() {
        return 1.0;
    }
    let now = ctx.time();
    let start = ctx.data_mut(|d| *d.get_temp_mut_or_insert_with(id, || now + f64::from(delay)));
    let t = ((now - start) as f32 / seconds).clamp(0.0, 1.0);
    if t < 1.0 {
        ctx.request_repaint();
    }
    egui::emath::easing::cubic_out(t)
}

/// 0 to 1 whenever `value` has become another one (1 from the start: nothing changed yet).
pub fn changed(ctx: &Context, id: Id, value: impl std::hash::Hash, seconds: f32) -> f32 {
    if !on() {
        return 1.0;
    }
    let value = {
        use std::hash::{BuildHasher as _, BuildHasherDefault, DefaultHasher};
        BuildHasherDefault::<DefaultHasher>::default().hash_one(value)
    };
    let now = ctx.time();
    let start = ctx.data_mut(|d| {
        let s = d.get_temp_mut_or_insert_with(id, || (value, f64::MIN));
        if s.0 != value {
            *s = (value, now);
        }
        s.1
    });
    ease_since(ctx, now, start, seconds)
}

/// 0 to 1 after `shown` became true, every time; call it while it is false, too.
pub fn enter(ctx: &Context, id: Id, shown: bool, seconds: f32) -> f32 {
    if !on() {
        return f32::from(u8::from(shown));
    }
    if !shown {
        ctx.data_mut(|d| d.remove_temp::<f64>(id));
        return 0.0;
    }
    appear(ctx, id, 0.0, seconds)
}

fn ease_since(ctx: &Context, now: f64, start: f64, seconds: f32) -> f32 {
    let t = ((now - start) as f32 / seconds).clamp(0.0, 1.0);
    if t < 1.0 {
        ctx.request_repaint();
    }
    egui::emath::easing::cubic_out(t)
}

/// Shows `add` moved by `by`, coming into place and view as `t` goes to 1.
pub fn slide<R>(
    ui: &mut egui::Ui,
    t: f32,
    by: egui::Vec2,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.scope(|ui| {
        if t >= 1.0 {
            return add(ui);
        }
        ui.multiply_opacity(t);
        let by = egui::emath::TSTransform::from_translation(by * (1.0 - t));
        ui.with_visual_transform(by, add).inner
    })
    .inner
}

/// Asks for the next picture of a movement that goes on by itself: at the screen's own rate
/// while the window is in use, seldom while another program is.
fn keep_moving(ctx: &Context) {
    if ctx.input(|i| i.focused) || cfg!(feature = "selftest") {
        ctx.request_repaint();
    } else {
        ctx.request_repaint_after(Duration::from_millis(50));
    }
}

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    a.lerp_to_gamma(b, t.clamp(0.0, 1.0))
}

/// A rectangle whose colour runs from `a` on the left to `b` on the right.
pub fn gradient(p: &Painter, r: Rect, a: Color32, b: Color32) {
    let mut m = Mesh::default();
    m.colored_vertex(r.left_top(), a);
    m.colored_vertex(r.right_top(), b);
    m.colored_vertex(r.right_bottom(), b);
    m.colored_vertex(r.left_bottom(), a);
    m.add_triangle(0, 1, 2);
    m.add_triangle(0, 2, 3);
    p.add(Shape::mesh(m));
}

/// [`gradient`] from top to bottom.
pub fn gradient_down(p: &Painter, r: Rect, a: Color32, b: Color32) {
    let mut m = Mesh::default();
    m.colored_vertex(r.left_top(), a);
    m.colored_vertex(r.right_top(), a);
    m.colored_vertex(r.right_bottom(), b);
    m.colored_vertex(r.left_bottom(), b);
    m.add_triangle(0, 1, 2);
    m.add_triangle(0, 2, 3);
    p.add(Shape::mesh(m));
}

/// A progress bar as something in motion: brightest at its head, fading out behind it, with
/// streaks running through while `moving`.
pub fn trail(ui: &egui::Ui, id: Id, rect: Rect, fraction: f32, color: Color32, moving: bool) {
    let l = crate::theme::c();
    let round = rect.height() / 2.0;
    let p = ui.painter();
    p.rect_filled(rect, round, l.progress_track);
    let f = glide(ui.ctx(), id, fraction.clamp(0.0, 1.0), 0.35);
    if f <= 0.0 {
        return;
    }
    let w = (rect.width() * f).max(rect.height());
    let fill = Rect::from_min_size(rect.min, vec2(w, rect.height()));
    if !moving || !on() {
        p.rect_filled(fill, round, color);
        return;
    }
    let body = Rect::from_min_max(
        pos2(fill.left() + round, fill.top()),
        pos2(fill.right() - round, fill.bottom()),
    );
    let tail = mix(l.progress_track, color, 0.45);
    p.rect_filled(
        Rect::from_min_size(fill.min, vec2(round * 2.0, fill.height())),
        round,
        tail,
    );
    p.rect_filled(
        Rect::from_min_size(
            pos2(fill.right() - round * 2.0, fill.top()),
            vec2(round * 2.0, fill.height()),
        ),
        round,
        color,
    );
    gradient(p, body, tail, color);
    // streaks, faster than the bar itself
    let clip = p.with_clip_rect(body.intersect(p.clip_rect()));
    let t = ui.ctx().time();
    let bright = mix(color, Color32::WHITE, 0.65);
    let clear = Color32::from_rgba_premultiplied(0, 0, 0, 0);
    for k in 0..3 {
        let len = 46.0 + 22.0 * k as f32;
        let span = f64::from(rect.width() + len);
        let speed = 210.0 + 70.0 * f64::from(k);
        let x = ((t * speed + f64::from(k) * span * 0.37) % span) as f32 - len;
        let s = Rect::from_min_size(pos2(rect.left() + x, fill.top()), vec2(len, fill.height()));
        let glow = bright.gamma_multiply(0.5);
        let head = Rect::from_min_size(s.right_top(), vec2(9.0, s.height()));
        gradient(&clip, s, clear, glow);
        gradient(&clip, head, glow, clear);
    }
    keep_moving(ui.ctx());
}

const WHOLE: Rect = Rect {
    min: Pos2::ZERO,
    max: Pos2 { x: 1.0, y: 1.0 },
};

/// The part of a 16:9 picture that fills `rect` without distortion, `zoom` (1 = all) closer.
pub fn cover(rect: Rect, zoom: f32) -> Rect {
    let want = rect.width() / rect.height();
    let have = 16.0 / 9.0;
    let size = if want > have {
        vec2(1.0, have / want)
    } else {
        vec2(want / have, 1.0)
    };
    Rect::from_center_size(WHOLE.center(), size / zoom)
}

/// A picture with round corners.
pub fn picture(p: &Painter, rect: Rect, round: f32, tex: TextureId, uv: Rect, tint: Color32) {
    p.add(egui::epaint::RectShape::filled(rect, round, tint).with_texture(tex, uv));
}

/// A picture that comes out of what is behind it: clear on its left side, whole at `full` (0 to
/// 1 of the width), and dissolving again at its lower edge.
pub fn picture_from_left(p: &Painter, rect: Rect, tex: TextureId, uv: Rect, full: f32, alpha: f32) {
    const NX: u32 = 20;
    const NY: u32 = 12;
    let soft = |t: f32| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut m = Mesh::with_texture(tex);
    for j in 0..=NY {
        let v = j as f32 / NY as f32;
        for i in 0..=NX {
            let k = i as f32 / NX as f32;
            let a = soft(k / full) * soft((1.0 - v) / 0.35) * alpha;
            m.vertices.push(egui::epaint::Vertex {
                pos: pos2(
                    rect.left() + rect.width() * k,
                    rect.top() + rect.height() * v,
                ),
                uv: pos2(uv.left() + uv.width() * k, uv.top() + uv.height() * v),
                color: Color32::WHITE.gamma_multiply(a),
            });
            if i < NX && j < NY {
                let b = j * (NX + 1) + i;
                m.add_triangle(b, b + 1, b + NX + 1);
                m.add_triangle(b + 1, b + NX + 2, b + NX + 1);
            }
        }
    }
    p.add(Shape::mesh(m));
}

/// A clip's picture smeared sideways over the whole of `rect`; drifts while `moving`.
pub fn backdrop(ctx: &Context, p: &Painter, rect: Rect, tex: TextureId, alpha: f32, moving: bool) {
    let mut uv = cover(rect, 1.25);
    let drift = fade(ctx, Id::unique("backdrop drift"), moving, 0.8);
    if drift > 0.0 && on() {
        let x = (ctx.time() * 0.35).sin() as f32 * 0.09;
        uv = uv.translate(vec2(x * drift, 0.0));
        keep_moving(ctx);
    }
    p.image(tex, rect, uv, Color32::WHITE.gamma_multiply(alpha));
}
