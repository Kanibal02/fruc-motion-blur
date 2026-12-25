use crate::theme;
use egui::{Align, Layout, Margin, RichText, TextStyle, Vec2};

/// A titled settings group.
pub fn card<R>(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let l = theme::c();
    // It lights up a little under the mouse.
    let id = ui.scope_id().with(("card", title));
    let was = ui.data(|d| d.get_temp::<egui::Rect>(id));
    let hot = was.is_some_and(|r| ui.rect_contains_pointer(r));
    let near = crate::fx::fade(ui.ctx(), id.with("near"), hot, 0.2);
    let r = egui::Frame::new()
        .fill(l.card.gamma_multiply(1.0 - 0.3 * near))
        .stroke(egui::Stroke::new(1.0, l.border.gamma_multiply(near)))
        .corner_radius(l.round)
        .inner_margin(Margin::same(13))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .color(l.text_bright)
                    .font(theme::semi(theme::BODY + 1.0)),
            );
            ui.add_space(4.0);
            add(ui)
        });
    ui.data_mut(|d| d.insert_temp(id, r.response.rect));
    ui.add_space(4.0);
    r.inner
}

/// Gap between the label column and the controls.
const LABEL_GAP: f32 = 14.0;

/// Room the controls of a form row get at least, so a narrow panel squeezes the labels
/// (which then wrap) rather than the controls.
const CONTROL_MIN: f32 = 200.0;
/// Horizontal space a card's frame takes (margins and border).
const CARD_CHROME: f32 = 26.0;

/// Width of the label column for a set of form labels (like a Qt form layout: as wide as the
/// widest label), so the controls of every card on a tab line up. In a narrow panel it gives
/// way to the controls; longer labels then wrap. Call it outside the cards, on the tab's
/// `Ui`.
pub fn label_width(ui: &egui::Ui, labels: &[&str]) -> f32 {
    let font = TextStyle::Body.resolve(ui.style());
    let widest = ui.ctx().fonts_mut(|f| {
        labels
            .iter()
            .map(|t| {
                f.layout_no_wrap((*t).to_owned(), font.clone(), theme::c().text)
                    .size()
                    .x
            })
            .fold(0.0, f32::max)
    });
    let inner = ui.available_width() - CARD_CHROME;
    let spacing = ui.spacing().item_spacing.x;
    let cap = (inner - CONTROL_MIN - spacing - LABEL_GAP).max(inner * 0.3);
    widest.ceil().min(cap).max(48.0) + LABEL_GAP
}

/// One "label: control" row of a settings card. `label_w` comes from [`label_width`]. When
/// `enabled` is false the label is greyed and every control added by `add` is disabled
/// (the 1.x app's `setEnabled` rules).
pub fn form_row<R>(
    ui: &mut egui::Ui,
    label_w: f32,
    label: &str,
    enabled: bool,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    row(ui, label_w, label, None, enabled, add)
}

/// Room an "i" takes in the label column.
const INFO_W: f32 = 22.0;

/// [`label_width`] for rows made with [`form_row_info`].
pub fn info_label_width(ui: &egui::Ui, labels: &[&str]) -> f32 {
    label_width(ui, labels) + INFO_W
}

/// [`form_row`] with an "i" at the end of the label column. `topic` ("#blur-amount") is the
/// option's section on the page with the pictures.
pub fn form_row_info<R>(
    ui: &mut egui::Ui,
    label_w: f32,
    label: &str,
    topic: Option<&'static str>,
    enabled: bool,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    row(ui, label_w, label, topic, enabled, add)
}

fn row<R>(
    ui: &mut egui::Ui,
    label_w: f32,
    label: &str,
    topic: Option<&'static str>,
    enabled: bool,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let on = ui.scope_id().with(("row", label));
    let on = crate::fx::fade(ui.ctx(), on, enabled, 0.18);
    let r = ui
        .horizontal(|ui| {
            let h = ui.spacing().interact_size.y;
            ui.allocate_ui_with_layout(
                Vec2::new(label_w, h),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.set_min_size(Vec2::new(label_w, h));
                    ui.spacing_mut().item_spacing.x = 0.0;
                    let info = if topic.is_some() { INFO_W } else { 0.0 };
                    let text_w = label_w - LABEL_GAP - info;
                    ui.allocate_ui_with_layout(
                        Vec2::new(text_w, h),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_min_size(Vec2::new(text_w, h));
                            ui.set_max_width(text_w);
                            let rich = RichText::new(label);
                            let l = theme::c();
                            let ink = crate::fx::mix(l.faint, l.text, on);
                            ui.add(egui::Label::new(rich.color(ink)).wrap());
                        },
                    );
                    if let Some(t) = topic {
                        ui.add_space(INFO_W - 16.0);
                        super::info_button(ui, t);
                    }
                },
            );
            // The label cell already holds the gap.
            ui.spacing_mut().item_spacing.x = 0.0;
            enabled_ui(ui, on, enabled, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                add(ui)
            })
            .inner
        })
        .inner;
    ui.add_space(2.0);
    r
}

/// `add_enabled_ui` that doesn't switch the light off at once: `on` is on its way to `enabled`.
pub fn enabled_ui<R>(
    ui: &mut egui::Ui,
    on: f32,
    enabled: bool,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    ui.scope(|ui| {
        let off = ui.visuals().disabled_alpha;
        let now = egui::lerp(off..=1.0, on);
        if enabled {
            ui.multiply_opacity(now);
        } else {
            ui.visuals_mut().disabled_alpha = now;
        }
        ui.add_enabled_ui(enabled, add).inner
    })
}

/// Small grey explanatory text that wraps.
pub fn hint(ui: &mut egui::Ui, text: &str) -> egui::Response {
    // a new text comes in bright
    let id = ui.next_auto_id().with("hint");
    let t = crate::fx::changed(ui.ctx(), id, text, 0.35);
    let color = crate::fx::mix(theme::c().accent_text, theme::c().muted, t);
    let color = color.gamma_multiply(0.35 + 0.65 * t);
    ui.add(egui::Label::new(RichText::new(text).color(color).size(theme::SMALL)).wrap())
}

/// Attaches a tooltip that also shows while the widget is disabled (Qt shows tooltips on
/// disabled controls too, and they explain why a control matters).
pub fn tip(r: egui::Response, text: &str) -> egui::Response {
    r.on_hover_text(text).on_disabled_hover_text(text)
}
