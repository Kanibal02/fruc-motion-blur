use crate::fx;
use crate::theme;
use egui::{
    Align, Button, Color32, CornerRadius, Margin, Rect, RichText, Role, Sense, Shape, Stroke,
    StrokeKind, TextFormat, Vec2, WidgetInfo, pos2, vec2,
};

/// The "Render" button. While it can be pressed and the mouse is on it, light runs through.
pub fn primary_button(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    main_button(ui, theme::icons::PLAY, text, enabled)
}

/// [`primary_button`] with another icon.
pub fn main_button(ui: &mut egui::Ui, icon: &str, text: &str, enabled: bool) -> egui::Response {
    let l = theme::c();
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, r) = ui.allocate_exact_size(Vec2::new(150.0, 34.0), sense);
    r.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, text));
    if ui.is_rect_visible(rect) {
        let hot = fx::fade(ui.ctx(), r.id.with("hot"), enabled && r.hovered(), 0.15);
        let down = enabled && r.is_pointer_button_down_on();
        let ready = fx::fade(ui.ctx(), r.id.with("ready"), enabled, 0.2);
        let fill = fx::mix(l.main, l.accent, hot * 0.35);
        let fill = fx::mix(l.accent_disabled, fill, ready);
        let color = fx::mix(l.accent_disabled_text, l.on_main, ready);
        let shape = if down { rect.shrink(1.0) } else { rect };
        let p = ui.painter();
        p.rect_filled(shape, l.radius, fill);
        let over = enabled && r.hovered();
        let t = fx::enter(ui.ctx(), r.id.with("sweep"), over, 0.5);
        {
            if t > 0.0 && t < 1.0 {
                let x = rect.left() - 60.0 + (rect.width() + 60.0) * t;
                let s = Rect::from_min_size(pos2(x, shape.top()), vec2(60.0, shape.height()));
                fx::gradient(
                    &p.with_clip_rect(shape.shrink2(vec2(2.0, 0.0)).intersect(p.clip_rect())),
                    s,
                    Color32::TRANSPARENT,
                    Color32::from_white_alpha(90),
                );
            }
        }
        let text = p.layout_no_wrap(text.to_owned(), theme::semi(theme::BODY + 0.5), color);
        let play = p.layout_no_wrap(icon.to_owned(), theme::icon(12.0), color);
        let w = play.size().x + 8.0 + text.size().x;
        let c = shape.center();
        let x = c.x - w / 2.0;
        p.galley(pos2(x, c.y - play.size().y / 2.0), play.clone(), color);
        p.galley(
            pos2(x + play.size().x + 8.0, c.y - text.size().y / 2.0),
            text,
            color,
        );
        if r.has_focus() {
            p.rect_stroke(
                rect.expand(2.0),
                l.radius + 2,
                Stroke::new(1.5, l.text),
                StrokeKind::Outside,
            );
        }
    }
    r
}

/// A button with an icon of [`theme::icons`] before its text. `quiet`: without a background
/// until the mouse is on it.
pub fn icon_button(ui: &mut egui::Ui, icon: &str, text: &str, quiet: bool) -> egui::Response {
    let l = theme::c();
    let mut job = egui::text::LayoutJob::default();
    let color = if quiet { l.muted } else { l.text };
    if !icon.is_empty() {
        job.append(
            icon,
            0.0,
            TextFormat {
                valign: Align::Center,
                ..TextFormat::simple(theme::icon(11.5), Color32::PLACEHOLDER)
            },
        );
    }
    let gap = if icon.is_empty() { 0.0 } else { 7.0 };
    job.append(
        text,
        gap,
        TextFormat {
            valign: Align::Center,
            ..TextFormat::simple(
                egui::FontId::proportional(theme::BODY),
                Color32::PLACEHOLDER,
            )
        },
    );
    ui.scope(|ui| {
        ui.visuals_mut().widgets.inactive.fg_stroke.color = color;
        if quiet {
            ui.visuals_mut().widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
        }
        let r = ui.add(Button::new(job).min_size(Vec2::new(0.0, 30.0)));
        r.widget_info(|| WidgetInfo::labeled(Role::Button, true, text));
        r
    })
    .inner
}

/// A switch; its knob glides over when clicked.
pub fn check(ui: &mut egui::Ui, value: &mut bool, text: &str) -> egui::Response {
    let l = theme::c();
    let mark = vec2(32.0, 18.0);
    let gap = 8.0;
    let room = (ui.available_width() - mark.x - gap).max(40.0);
    let galley = ui.painter().layout(
        text.to_owned(),
        egui::FontId::proportional(theme::BODY),
        l.text,
        room,
    );
    let size = vec2(
        mark.x + gap + galley.size().x,
        galley.size().y.max(ui.spacing().interact_size.y),
    );
    let (rect, mut r) = ui.allocate_exact_size(size, Sense::click());
    if r.clicked() {
        *value = !*value;
        r.mark_changed();
    }
    let on = *value;
    r.widget_info(|| WidgetInfo::selected(Role::CheckBox, ui.is_enabled(), on, text));
    if ui.is_rect_visible(rect) {
        let t = fx::fade(ui.ctx(), r.id.with("on"), on, 0.16);
        let hot = fx::fade(
            ui.ctx(),
            r.id.with("hot"),
            r.hovered() || r.has_focus(),
            0.14,
        );
        let press = r.is_pointer_button_down_on();
        let press = fx::fade(ui.ctx(), r.id.with("press"), press, 0.1);
        let p = ui.painter();
        let m = Rect::from_min_size(pos2(rect.left(), rect.center().y - mark.y / 2.0), mark);
        let line = fx::mix(l.check_border, l.text, hot);
        let round = mark.y / 2.0;
        let line = fx::mix(line, l.accent, t);
        p.rect_filled(m, round, fx::mix(l.field, l.accent, t));
        p.rect_stroke(m, round, Stroke::new(1.0, line), StrokeKind::Inside);
        let x = egui::lerp(m.left() + round..=m.right() - round, t);
        let knob = fx::mix(l.check_border, l.on_accent, t);
        let at = pos2(x, m.center().y);
        p.circle_filled(at, round + 3.0 * hot, l.text.gamma_multiply(0.12 * hot));
        p.circle_filled(at, round - 4.0 + 1.5 * press, knob);
        let at = pos2(m.right() + gap, rect.center().y - galley.size().y / 2.0);
        p.galley(at, galley, l.text);
    }
    r
}

/// [`check`], greyed and inert unless `enabled`.
pub fn check_enabled(
    ui: &mut egui::Ui,
    enabled: bool,
    value: &mut bool,
    text: &str,
) -> egui::Response {
    ui.add_enabled_ui(enabled, |ui| check(ui, value, text))
        .inner
}

/// One option of a segmented control.
pub struct Segment<'a, T> {
    pub value: T,
    pub label: &'a str,
    pub tooltip: &'a str,
    pub enabled: bool,
}

/// Joined toggle buttons shown in `items` order (also inside right-to-left rows); returns
/// the value clicked this frame.
pub fn segmented<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: Option<T>,
    items: &[Segment<'_, T>],
) -> Option<T> {
    segmented_sized(ui, current, None, items, &[62.0])
}

/// [`segmented_fill`] with a mark under the preset's choice, and comparison pictures in the
/// tooltips.
pub fn segmented_marked<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: T,
    default: T,
    items: &[Segment<'_, T>],
    shots: &'static super::Shots,
    topic: &'static str,
) -> Option<T> {
    segmented_row(ui, Some(current), Some((default, shots, topic)), items)
}

/// [`segmented`] for settings form rows: as wide as the combos and sliders around it (the
/// row's room up to `FIELD_MAX`), split evenly, so every control in a card ends at the same
/// right edge.
pub fn segmented_fill<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: Option<T>,
    items: &[Segment<'_, T>],
) -> Option<T> {
    segmented_row(ui, current, None, items)
}

fn segmented_row<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: Option<T>,
    default: Option<(T, &'static super::Shots, &'static str)>,
    items: &[Segment<'_, T>],
) -> Option<T> {
    // The frame's inner margin (3 each side).
    let total = ui.available_width().clamp(90.0, super::inputs::FIELD_MAX);
    let room = total - 6.0;
    let n = items.len().max(1) as f32;
    let each = (room / n).floor();
    // A label wider than an even share ("Same as source" in a narrow panel) would make its
    // button grow past the row and push the panel wider: then each segment gets its label's
    // width plus an even share of what is left, so the control still fills the row exactly.
    let pad = 2.0 * ui.spacing().button_padding.x;
    let natural: Vec<f32> = items
        .iter()
        .map(|item| {
            let text = egui::WidgetText::from(RichText::new(item.label).strong());
            let galley = text.into_galley(
                ui,
                Some(egui::TextWrapMode::Extend),
                f32::INFINITY,
                egui::TextStyle::Button,
            );
            (galley.size().x + pad).ceil()
        })
        .collect();
    let widest = natural.iter().copied().fold(0.0, f32::max);
    let spare = room - natural.iter().sum::<f32>();
    let widths: Vec<f32> = if spare < 0.0 {
        // Four segments in the narrowest panel: less air around the labels.
        let less = (spare / n).floor();
        // (half a point less: egui rounds each button to whole pixels)
        let tight = (ui.spacing().button_padding.x + less / 2.0 - 0.5).max(1.0);
        return ui
            .scope(|ui| {
                ui.spacing_mut().button_padding.x = tight;
                let widths: Vec<f32> = natural.iter().map(|w| w + less).collect();
                segmented_sized(ui, current, default, items, &widths)
            })
            .inner;
    } else if widest <= each {
        vec![each]
    } else {
        let share = (spare / n).floor();
        natural.iter().map(|w| w + share).collect()
    };
    segmented_sized(ui, current, default, items, &widths)
}

/// `widths[i]` is the least width of item `i` (the last one repeats for the rest).
pub fn segmented_sized<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: Option<T>,
    default: Option<(T, &'static super::Shots, &'static str)>,
    items: &[Segment<'_, T>],
    widths: &[f32],
) -> Option<T> {
    let mut clicked = None;
    let l = theme::c();
    egui::Frame::new()
        .fill(l.field)
        .corner_radius(l.radius + 1)
        .inner_margin(Margin::same(3))
        .show(ui, |ui| {
            // Drawn under the labels, once it is known where the chosen one is.
            let pill = ui.painter().add(Shape::Noop);
            let id = ui
                .scope_id()
                .with(("segments", items.first().map(|i| i.label)));
            let left = ui.max_rect().left();
            ui.spacing_mut().item_spacing.x = 0.0;
            // Inside a right-to-left row the first item must be added last.
            let rtl = ui.layout().prefer_right_to_left();
            let width_of = |i: usize| widths.get(i).or(widths.last()).copied().unwrap_or(62.0);
            let ordered: Vec<(usize, &Segment<'_, T>)> = if rtl {
                items.iter().enumerate().rev().collect()
            } else {
                items.iter().enumerate().collect()
            };
            for (i, item) in ordered {
                let min_width = width_of(i);
                let sel = current == Some(item.value);
                let k = id.with(item.label);
                let last = ui.ctx().data(|d| d.get_temp::<egui::Id>(k.with("id")));
                let last = last.and_then(|i| ui.ctx().read_response(i));
                let hot = last.is_some_and(|r| r.hovered() || r.has_focus());
                let hot = fx::fade(ui.ctx(), k.with("hot"), hot && item.enabled, 0.14);
                let chosen = fx::fade(ui.ctx(), k.with("chosen"), sel, 0.18);
                let color = fx::mix(l.muted, l.text_bright, hot * 0.8);
                let text = RichText::new(item.label).color(fx::mix(color, l.on_segment, chosen));
                let b = Button::new(text)
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(l.radius))
                    .min_size(Vec2::new(min_width, 26.0));
                let r = ui
                    .push_id(item.label, |ui| ui.add_enabled(item.enabled, b))
                    .inner;
                ui.ctx().data_mut(|d| d.insert_temp(k.with("id"), r.id));
                if sel {
                    let x = fx::glide(ui.ctx(), id.with("x"), r.rect.left() - left, 0.18);
                    let w = fx::glide(ui.ctx(), id.with("w"), r.rect.width(), 0.18);
                    let at =
                        Rect::from_min_size(pos2(left + x, r.rect.top()), vec2(w, r.rect.height()));
                    let shape = Shape::rect_filled(at, l.radius, l.segment);
                    ui.painter().set(pill, shape);
                }
                crate::probe_ui!(ui, r, "seg:{}", item.label);
                if default.is_some_and(|d| d.0 == item.value) {
                    let c = r.rect.center_bottom() - Vec2::new(0.0, 4.0);
                    let color = l.accent_text;
                    ui.painter()
                        .hline(c.x - 9.0..=c.x + 9.0, c.y, Stroke::new(2.0, color));
                }
                let r = if let Some((_, shots, topic)) = default {
                    super::pictures_tip(r, item.tooltip, shots, topic)
                } else if item.enabled {
                    r.on_hover_text(item.tooltip)
                } else {
                    r.on_disabled_hover_text(item.tooltip)
                };
                if r.clicked() {
                    clicked = Some(item.value);
                }
            }
        });
    clicked
}

/// Tab strip: plain labels; the line under the current one glides to the next.
/// Returns the responses so callers (and the self-test) can locate the tabs.
pub fn tab_strip(ui: &mut egui::Ui, current: &mut usize, labels: &[&str]) -> Vec<egui::Response> {
    let mut out = Vec::with_capacity(labels.len());
    let l = theme::c();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 20.0;
        ui.spacing_mut().button_padding.x = 0.0;
        for (i, t) in labels.iter().enumerate() {
            let sel = *current == i;
            let font = if sel {
                theme::semi(theme::BODY)
            } else {
                egui::FontId::proportional(theme::BODY)
            };
            let k = ui.scope_id().with(("tab", i));
            let hot = ui.ctx().data(|d| d.get_temp::<bool>(k)).unwrap_or(false);
            let lit = fx::fade(ui.ctx(), k.with("lit"), sel || hot, 0.16);
            let color = fx::mix(l.muted, l.text_bright, lit);
            let r = ui.add(
                Button::new(RichText::new(*t).font(font).color(color))
                    .frame(false)
                    .min_size(Vec2::new(0.0, 30.0)),
            );
            let over = r.hovered() || r.has_focus();
            ui.ctx().data_mut(|d| d.insert_temp(k, over));
            if r.clicked() {
                *current = i;
            }
            // a thin line grows under a tab the mouse is on
            let w = fx::fade(ui.ctx(), k.with("line"), over && !sel, 0.16) * r.rect.width() / 2.0;
            if w > 0.0 {
                let c = r.rect.center_bottom() - Vec2::new(0.0, 1.0);
                ui.painter()
                    .hline(c.x - w..=c.x + w, c.y, Stroke::new(1.0, l.muted));
            }
            out.push(r);
        }
        if let Some(r) = out.get(*current) {
            let left = ui.max_rect().left();
            let id = ui.scope_id().with("tab line");
            let x = left + fx::glide(ui.ctx(), id.with("x"), r.rect.left() - left, 0.18);
            let w = fx::glide(ui.ctx(), id.with("w"), r.rect.width(), 0.18);
            let y = r.rect.bottom();
            ui.painter().rect_filled(
                Rect::from_min_size(pos2(x, y - 2.0), vec2(w, 2.0)),
                0.0,
                l.accent,
            );
        }
    });
    out
}
