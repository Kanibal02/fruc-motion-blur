//! The red box above the clips on a PC whose graphics card can't run the program. It has no
//! button to close it: nothing can be rendered until the reason is gone.

use crate::theme;
use egui::{Color32, FontId, Label, Margin, RichText, Stroke, vec2};

const FILL: Color32 = Color32::from_rgb(0x8c, 0x1c, 0x1c);
const EDGE: Color32 = Color32::from_rgb(0xff, 0x6b, 0x57);
const SOFT: Color32 = Color32::from_rgb(0xff, 0xdc, 0xd6);

/// `why`: a title, what to do and the cards that were found, a line each (see
/// `fmb_flow::cards::problem`).
pub fn show(ui: &mut egui::Ui, why: &str) {
    let mut lines = why.lines();
    let title = lines.next().unwrap_or_default();
    let text = lines.next().unwrap_or_default();
    let found = lines.next().unwrap_or_default();
    let r = egui::Frame::new()
        .fill(FILL)
        .stroke(Stroke::new(1.5, EDGE))
        .corner_radius(theme::c().round)
        .inner_margin(Margin::symmetric(18, 15))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 16.0;
                let icon = RichText::new(theme::icons::FAILED).font(theme::icon(34.0));
                ui.add(Label::new(icon.color(Color32::WHITE)).selectable(false));
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing = vec2(0.0, 5.0);
                    let title = RichText::new(title).font(theme::title(24.0));
                    ui.add(Label::new(title.color(Color32::WHITE)).wrap());
                    let size = FontId::proportional(theme::BODY + 1.0);
                    let text = RichText::new(text).font(size).color(Color32::WHITE);
                    ui.add(Label::new(text).wrap());
                    if !found.is_empty() {
                        let found = RichText::new(found).size(theme::SMALL).color(SOFT);
                        ui.add(Label::new(found).wrap());
                    }
                });
            });
        });
    crate::probe!(ui.ctx(), r.response.rect, "gpu box");
    ui.add_space(10.0);
}

/// The box's title alone, for the status line and tooltips.
pub fn title(why: &str) -> &str {
    why.lines().next().unwrap_or_default()
}
