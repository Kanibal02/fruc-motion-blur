//! What every clickable thing does under the mouse, without knowing about it: it lights up softly,
//! gives a little when it is pressed, and a ring of light runs from the pointer through it when
//! it is clicked. One look at the end of a frame at what egui says is hovered and clicked, so no
//! button can be forgotten.

use crate::{fx, theme};
use egui::{Color32, Context, Id, LayerId, Pos2, Rect, Response, Sense, Stroke, StrokeKind, pos2};

const RIPPLE: f32 = 0.38;
/// Higher things are areas, not buttons (a dialog's background, the picture of a clip).
const HIGHEST: f32 = 230.0;

#[derive(Clone, Copy)]
struct Lit {
    id: Id,
    /// what its light belongs to: itself, or the row of the list the cell is in
    key: Id,
    layer: LayerId,
    rect: Rect,
    clip: Rect,
}

#[derive(Clone, Copy)]
struct Ripple {
    lit: Lit,
    from: Pos2,
    start: f64,
}

#[derive(Clone, Default)]
struct State {
    /// hovered now or a moment ago
    lit: Vec<Lit>,
    ripples: Vec<Ripple>,
}

/// A thing that only takes clicks: buttons, switches, rows, links. Sliders and text fields have
/// their own ways to answer.
fn button(ctx: &Context, id: Id) -> Option<(Response, Lit)> {
    let r = ctx.read_response(id)?;
    let only_clicks = r.sense.senses_click() && !r.sense.contains(Sense::drag());
    if !r.enabled() || !only_clicks || r.rect.height() > HIGHEST || r.rect.height() < 6.0 {
        return None;
    }
    let mut lit = Lit {
        id,
        key: id,
        layer: r.layer_id,
        rect: r.rect,
        clip: r.interact_rect,
    };
    // Every cell of the list is a widget of its own; the whole row answers.
    if let Some(list) = ctx.data(|d| d.get_temp::<Rect>(Id::unique("list")))
        && (r.rect.height() - crate::queue_view::ROW_HEIGHT).abs() < 1.0
        && list.contains(r.rect.center())
    {
        lit.key = Id::unique(("list row", r.rect.top().round() as i32));
        lit.rect = Rect::from_x_y_ranges(list.x_range(), r.rect.y_range());
        lit.clip = Rect::from_x_y_ranges(list.x_range(), r.interact_rect.y_range());
    }
    Some((r, lit))
}

/// Call at the end of a frame.
pub fn show(ctx: &Context) {
    if !fx::on() {
        return;
    }
    let l = theme::c();
    let key = Id::unique("touch");
    let mut s: State = ctx.data(|d| d.get_temp(key)).unwrap_or_default();
    let now = ctx.time();
    let (hovered, clicked) =
        ctx.interaction_snapshot(|i| (i.hovered.iter().copied().collect::<Vec<Id>>(), i.clicked));
    for (_, new) in hovered.iter().filter_map(|&id| button(ctx, id)) {
        match s.lit.iter_mut().find(|k| k.key == new.key) {
            Some(k) => *k = new,
            None => {
                // (a fade starts from what it was last: not lit)
                fx::fade(ctx, new.key.with("touch"), false, 0.0);
                s.lit.push(new);
            }
        }
    }
    // clicks with the mouse, and Enter or Space on what has the focus
    let pointer = ctx.input(|i| i.pointer.interact_pos().or(i.pointer.latest_pos()));
    let by_key = ctx
        .input(|i| i.key_pressed(egui::Key::Enter) || i.key_pressed(egui::Key::Space))
        .then(|| ctx.memory(|m| m.focused()))
        .flatten();
    for (id, from) in [(clicked, pointer), (by_key, None)] {
        if let Some((_, lit)) = id.and_then(|id| button(ctx, id)) {
            let from = from.unwrap_or(lit.rect.center());
            s.ripples.push(Ripple {
                lit,
                from: pos2(
                    from.x.clamp(lit.rect.left(), lit.rect.right()),
                    from.y.clamp(lit.rect.top(), lit.rect.bottom()),
                ),
                start: now,
            });
        }
    }
    // something that moved or went away takes its light along
    let down = ctx.input(|i| i.pointer.primary_down());
    let round = f32::from(l.radius);
    s.lit.retain_mut(|k| {
        let Some((_, lit)) = button(ctx, k.id) else {
            return false;
        };
        *k = lit;
        let on = hovered.contains(&k.id);
        let t = fx::fade(ctx, k.key.with("touch"), on, 0.14);
        let press = fx::fade(ctx, k.key.with("press"), on && down, 0.08);
        if t > 0.0 {
            let p = ctx.layer_painter(k.layer).with_clip_rect(k.clip);
            let a = 11.0 * t + 10.0 * press;
            p.rect_filled(k.rect, round, Color32::from_white_alpha(a as u8));
            if press > 0.0 {
                let line = Stroke::new(1.0, l.accent.gamma_multiply(0.55 * press));
                p.rect_stroke(k.rect, round, line, StrokeKind::Inside);
            }
        }
        on || t > 0.0
    });
    s.ripples.retain(|r| {
        let t = ((now - r.start) as f32 / RIPPLE).clamp(0.0, 1.0);
        if t >= 1.0 {
            return false;
        }
        let grow = egui::emath::easing::cubic_out(t);
        let far = [
            r.lit.rect.left_top(),
            r.lit.rect.right_top(),
            r.lit.rect.left_bottom(),
            r.lit.rect.right_bottom(),
        ];
        let far = far.iter().map(|c| c.distance(r.from)).fold(0.0, f32::max);
        // (a row is long: the ring needn't reach its end)
        let radius = 4.0 + grow * far.min(260.0);
        let p = ctx.layer_painter(r.lit.layer).with_clip_rect(r.lit.clip);
        let ink = fx::mix(Color32::WHITE, l.accent, 0.4);
        p.circle_filled(r.from, radius, ink.gamma_multiply(0.20 * (1.0 - t)));
        ctx.request_repaint();
        true
    });
    ctx.data_mut(|d| d.insert_temp(key, s));
}
