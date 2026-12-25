//! Controls that show where the chosen preset stands: a slider with its lowest and highest value
//! at the ends and a mark at the preset's value; a click on the mark goes back to it.

use crate::{fx, theme};
use egui::{Align2, FontId, Rect, RichText, Sense, Stroke, pos2, vec2};
use std::ops::RangeInclusive;

/// `ends`: what the lowest and the highest value are ("25% shorter", "200% longer").
pub fn marked_slider(
    ui: &mut egui::Ui,
    value: &mut i64,
    range: RangeInclusive<i64>,
    default: i64,
    ends: [&str; 2],
    describe: impl Fn(i64) -> String,
) -> egui::Response {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        let width = ui.available_width();
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new(describe(*value))
                    .size(theme::SMALL)
                    .color(theme::c().text_bright)
                    .strong(),
            );
        });
        ui.spacing_mut().slider_width = width;
        let (low, high) = (*range.start(), *range.end());
        // The handle glides to a value it is given (a preset, a click on the mark); under the
        // mouse and with the keyboard it is where it is.
        let ctx = ui.ctx().clone();
        let key = ui.next_auto_id().with("marked");
        let last = ctx.data(|d| d.get_temp::<egui::Id>(key));
        let last = last.and_then(|i| ctx.read_response(i));
        let held = last.is_some_and(|r| {
            r.dragged() || r.has_focus() || r.is_pointer_button_down_on() || r.hovered()
        });
        let shown = fx::glide(&ctx, key, *value as f32, if held { 0.0 } else { 0.2 });
        let before = *value;
        let mut r = ui.add(
            egui::Slider::from_get_set(low as f64..=high as f64, |set| match set {
                Some(v) => {
                    *value = v.round() as i64;
                    v
                }
                None if held => *value as f64,
                None => f64::from(shown),
            })
            .integer()
            .show_value(false)
            .trailing_fill(true),
        );
        ctx.data_mut(|d| d.insert_temp(key, r.id));
        if *value == before && r.changed() {
            r.flags.remove(egui::response::Flags::CHANGED);
        }
        // a halo around the handle
        let near = r.hovered() || r.dragged() || r.has_focus();
        let near = fx::fade(&ctx, key.with("near"), near, 0.14);
        let grab = fx::fade(&ctx, key.with("grab"), r.dragged(), 0.12);
        // where the slider puts its handle for a value (the same as egui does)
        let pad = r.rect.height() / 2.5
            * match ui.visuals().handle_shape {
                egui::style::HandleShape::Circle => 1.0,
                egui::style::HandleShape::Rect { aspect_ratio } => aspect_ratio,
            };
        let line = r.rect.x_range().shrink(pad);
        let t = (default - low) as f32 / (high - low).max(1) as f32;
        let x = egui::lerp(line.min..=line.max, t);
        if near > 0.0 {
            let at = (shown - low as f32) / (high - low).max(1) as f32;
            let at = if held {
                (*value - low) as f32 / (high - low).max(1) as f32
            } else {
                at
            };
            let c = pos2(egui::lerp(line.min..=line.max, at), r.rect.center().y);
            let ink = theme::c().accent.gamma_multiply(0.16 * near + 0.14 * grab);
            ui.painter().circle_filled(c, 12.0 + 3.0 * grab, ink);
        }
        let on = ui.is_enabled();
        let changed = *value != default;
        let off = fx::fade(&ctx, key.with("off"), changed, 0.18);
        let mark = match (on, changed) {
            (false, _) => theme::c().faint,
            (true, _) => fx::mix(theme::c().muted, theme::c().accent_text, off),
        };
        let (row, _) = ui.allocate_exact_size(vec2(width, 20.0), Sense::hover());
        let font = FontId::proportional(theme::SMALL);
        let p = ui.painter().clone();
        // (behind the handle when it stands on the mark)
        if off > 0.0 {
            let y = r.rect.center().y;
            let h = r.rect.height() / 2.0 * off;
            p.vline(x, y - h..=y + h, Stroke::new(3.0, mark.gamma_multiply(off)));
        }
        let tip = pos2(x, r.rect.bottom() + 1.0);
        p.add(egui::Shape::convex_polygon(
            vec![tip, tip + vec2(4.0, 5.0), tip + vec2(-4.0, 5.0)],
            mark,
            Stroke::NONE,
        ));
        // the mark's text under it; an end it would touch shows only its number, or nothing
        let row = row.with_min_y(row.top() + 5.0);
        let text = format!("preset {}", describe(default));
        let galley = p.layout_no_wrap(text, font.clone(), mark);
        let half = galley.size().x / 2.0;
        let cx = x.clamp(
            row.left() + half,
            (row.right() - half).max(row.left() + half),
        );
        let own = Rect::from_center_size(pos2(cx, row.center().y), galley.size());
        let color = if on {
            theme::c().muted
        } else {
            theme::c().faint
        };
        for (end, align, at) in [
            (ends[0], Align2::LEFT_CENTER, row.left_center()),
            (ends[1], Align2::RIGHT_CENTER, row.right_center()),
        ] {
            for text in [end, end.split(',').next().unwrap_or(end)] {
                let g = p.layout_no_wrap(text.to_owned(), font.clone(), color);
                let rect = align.anchor_size(at, g.size());
                if !rect.expand2(vec2(5.0, 0.0)).intersects(own) {
                    p.galley(rect.min, g, color);
                    break;
                }
            }
        }
        p.galley(own.min, galley, mark);
        if changed && on {
            let back = ui
                .interact(own.expand(3.0), r.id.with("preset"), Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text("Back to the preset's value");
            back.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Button, true, "Back to the preset's value")
            });
            if back.clicked() {
                *value = default;
                r.mark_changed();
            }
        }
        r
    })
    .inner
}

/// [`marked_slider`] over a list of allowed values.
pub fn marked_steps(
    ui: &mut egui::Ui,
    value: &mut u32,
    steps: &[u32],
    default: u32,
    ends: [&str; 2],
    describe: impl Fn(u32) -> String,
) -> egui::Response {
    let at = |v: u32| {
        steps
            .iter()
            .position(|&s| s >= v)
            .unwrap_or(steps.len() - 1) as i64
    };
    let mut i = at(*value);
    let r = marked_slider(
        ui,
        &mut i,
        0..=steps.len() as i64 - 1,
        at(default),
        ends,
        |i| describe(steps[i as usize]),
    );
    if r.changed() {
        *value = steps[i as usize];
    }
    r
}

/// The note behind a check box that differs from the preset.
pub fn changed_note(ui: &mut egui::Ui, value: bool, default: bool) {
    let id = ui.scope_id().with("changed note");
    let t = fx::enter(ui.ctx(), id, value != default, 0.2);
    if value != default {
        let text = if default { "preset: on" } else { "preset: off" };
        let color = theme::c().accent_text.gamma_multiply(t);
        ui.label(RichText::new(text).size(theme::SMALL).color(color));
    }
}
