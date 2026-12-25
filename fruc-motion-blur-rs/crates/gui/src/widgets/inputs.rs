use crate::{fx, theme};
use egui::{Button, DragValue, TextEdit, Vec2};
use std::ops::RangeInclusive;

/// A field answers: a line in the accent colour while the mouse or the keyboard is on it, and a
/// flash when its value became another one.
fn answer(ui: &egui::Ui, r: &egui::Response, value: impl std::hash::Hash) {
    let ctx = ui.ctx();
    let near = r.enabled() && (r.hovered() || r.has_focus());
    let near = fx::fade(ctx, r.id.with("near"), near, 0.14);
    let new = 1.0 - fx::changed(ctx, r.id.with("value"), value, 0.4);
    let l = theme::c();
    let p = ui.painter();
    if new > 0.0 {
        p.rect_filled(r.rect, l.radius, l.accent.gamma_multiply(0.22 * new));
    }
    let line = (0.55 * near).max(new);
    if line > 0.0 {
        let line = egui::Stroke::new(1.0, l.accent.gamma_multiply(line));
        p.rect_stroke(r.rect, l.radius, line, egui::StrokeKind::Inside);
    }
}

const SPIN_BUTTON: f32 = 26.0;
const FIELD_H: f32 = 26.0;
/// Widest a spin box's number field gets; the rest of the row stays free.
const SPIN_FIELD_MAX: f32 = 116.0;
/// Widest a drop-down gets: the same cap as the text fields, so the right edges of a card's
/// controls line up.
pub const FIELD_MAX: f32 = 420.0;

/// Spin box for a float setting: a drag/typing field (arrow keys step too) plus -/+ buttons.
/// It fits the width it is given (the field shrinks first). `changed()` on the result (the
/// field's response) means the value changed.
pub fn spin_f64(
    ui: &mut egui::Ui,
    value: &mut f64,
    range: RangeInclusive<f64>,
    step: f64,
    decimals: usize,
    suffix: &str,
) -> egui::Response {
    let before = *value;
    let (min, max) = (*range.start(), *range.end());
    let mut r = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            // Narrow padding, so "+" fits the square button instead of widening it.
            ui.spacing_mut().button_padding.x = 4.0;
            let room = ui.available_width() - 2.0 * (SPIN_BUTTON + 3.0);
            let field = ui.add_sized(
                Vec2::new(room.clamp(44.0, SPIN_FIELD_MAX), FIELD_H),
                DragValue::new(value)
                    .range(range)
                    .speed(step / 4.0)
                    .fixed_decimals(decimals)
                    .suffix(suffix),
            );
            // Fixed sizes: a button grows with its glyph, and the row must add up exactly.
            let minus = ui
                .add_sized(Vec2::splat(SPIN_BUTTON), Button::new("-"))
                .on_hover_text("Decrease");
            if minus.clicked() {
                *value = (*value - step).max(min);
            }
            let plus = ui
                .add_sized(Vec2::splat(SPIN_BUTTON), Button::new("+"))
                .on_hover_text("Increase");
            if plus.clicked() {
                *value = (*value + step).min(max);
            }
            answer(ui, &field, (*value * 1e6) as i64);
            #[cfg(feature = "selftest")]
            crate::selftest::record_spin(ui.ctx(), field.id, minus.rect, plus.rect);
            field
        })
        .inner;
    // The buttons step from a value that may carry more decimals than shown (typed or
    // loaded); keep what is stored what is shown, like Qt's spin boxes.
    if *value != before {
        let scale = 10f64.powi(i32::try_from(decimals).unwrap_or(0));
        *value = ((*value * scale).round() / scale).clamp(min, max);
        r.mark_changed();
    }
    r
}

/// Spin box for an integer setting (see [`spin_f64`]).
pub fn spin_i64(
    ui: &mut egui::Ui,
    value: &mut i64,
    range: RangeInclusive<i64>,
    step: i64,
    suffix: &str,
) -> egui::Response {
    let mut v = *value as f64;
    let mut r = spin_f64(
        ui,
        &mut v,
        *range.start() as f64..=*range.end() as f64,
        step as f64,
        0,
        suffix,
    );
    // Typed values are rounded like Qt's QSpinBox does.
    let new = v.round() as i64;
    if new != *value {
        *value = new;
        r.mark_changed();
    }
    r
}

fn combo_width(ui: &egui::Ui) -> f32 {
    ui.available_width().clamp(90.0, FIELD_MAX)
}

/// A truncated drop-down shows its whole current text as a tooltip (egui's `ComboBox` cuts it
/// off with "…" and nothing else).
pub fn combo_tip(r: egui::Response, text: &str, width: f32) -> egui::Response {
    let ui_room = width
        - r.ctx.global_style().spacing.icon_width
        - 2.0 * r.ctx.global_style().spacing.button_padding.x
        - 4.0;
    let font = egui::TextStyle::Body.resolve(&r.ctx.global_style());
    let needed = r.ctx.fonts_mut(|f| {
        f.layout_no_wrap(text.to_owned(), font, egui::Color32::WHITE)
            .size()
            .x
    });
    if needed > ui_room {
        r.on_hover_text(text)
    } else {
        r
    }
}

/// Drop-down over a fixed list of `(value, label)`. `changed()` when a new item was picked.
/// A value that is not in the list shows as empty (cannot happen for enums).
pub fn combo<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    id: &str,
    value: &mut T,
    items: &[(T, &str)],
) -> egui::Response {
    let width = combo_width(ui);
    combo_sized(ui, id, value, items, width)
}

/// [`combo`] with a fixed width.
pub fn combo_sized<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    id: &str,
    value: &mut T,
    items: &[(T, &str)],
    width: f32,
) -> egui::Response {
    let selected = items
        .iter()
        .find(|(v, _)| v == value)
        .map_or("", |(_, l)| *l);
    let mut changed = false;
    let mut r = egui::ComboBox::from_id_salt(id)
        .width(width)
        .truncate()
        .selected_text(selected)
        .show_ui(ui, |ui| {
            for (v, label) in items {
                let item = ui.selectable_label(v == value, *label);
                crate::probe_ui!(ui, item, "{id}={label}");
                if item.clicked() && v != value {
                    *value = *v;
                    changed = true;
                }
            }
        })
        .response;
    crate::probe_ui!(ui, r, "{id}");
    answer(ui, &r, selected);
    if changed {
        r.mark_changed();
    }
    combo_tip(r, selected, width)
}

/// A one-line text field as wide as the room it has.
pub fn text_field(ui: &mut egui::Ui, id: &str, text: &mut String) -> egui::Response {
    let r = ui.add(
        TextEdit::singleline(text)
            .id_salt(id)
            .desired_width(ui.available_width().min(FIELD_MAX)),
    );
    crate::probe_ui!(ui, r, "{id}");
    // (typing is no surprise, a folder that was chosen elsewhere is)
    let typed = r.has_focus();
    answer(ui, &r, if typed { "" } else { text.as_str() });
    r
}
