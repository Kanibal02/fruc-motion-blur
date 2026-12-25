use crate::meter::Meter;
use crate::theme;
use egui::{Color32, FontId, Sense, Vec2};

/// The overall progress bar at the top of the bottom bar.
pub fn thin_bar(ui: &mut egui::Ui, fraction: f32, moving: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 4.0), Sense::hover());
    let id = ui.scope_id().with("overall");
    crate::fx::trail(ui, id, rect, fraction, theme::c().accent, moving);
    // the end of a run (and its start) flashes through the bar once
    let t = crate::fx::changed(ui.ctx(), id.with("run"), moving, 0.7);
    if t < 1.0 {
        let ink = Color32::WHITE.gamma_multiply(0.7 * (1.0 - t));
        let grow = rect.expand2(Vec2::new(0.0, 2.0 * (1.0 - t)));
        ui.painter().rect_filled(grow, 4.0, ink);
    }
}

/// A slim accent bar filled to `fraction` in `rect`.
pub fn bar(ui: &egui::Ui, rect: egui::Rect, fraction: f32) {
    crate::fx::trail(
        ui,
        ui.scope_id().with("bar"),
        rect,
        fraction,
        theme::c().accent,
        true,
    );
}

/// How a clip stands: an icon and a few words, and under them a bar while it is worked on.
/// `texts`: longest first; the first that fits is shown. Returns whether it was a shorter one.
/// `pace`: the speed, behind every text but the last.
pub fn status_cell(
    ui: &mut egui::Ui,
    id: egui::Id,
    icon: &str,
    color: Color32,
    fraction: Option<f32>,
    texts: &[&str],
    pace: Option<&dyn Fn(Meter) -> String>,
) -> (egui::Response, bool) {
    let l = theme::c();
    let size = Vec2::new(ui.available_width().max(40.0), ui.available_height());
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    if !ui.is_rect_visible(rect) {
        return (response, false);
    }
    let p = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
    let y = rect.center().y - if fraction.is_some() { 4.0 } else { 0.0 };
    let mut x = rect.left();
    if fraction.is_none() {
        // the sign of a new state jumps in
        let t = crate::fx::changed(ui.ctx(), id.with("sign"), icon, 0.3);
        let g = p.layout_no_wrap(icon.to_owned(), theme::icon(8.0 + 5.0 * t), color);
        p.galley(
            egui::pos2(x + 7.0 - g.size().x / 2.0, y - g.size().y / 2.0),
            g,
            color,
        );
        x += 21.0;
    }
    let font = FontId::proportional(theme::BODY - 0.5);
    let ink = if fraction.is_some() { l.text } else { color };
    let mut shortened = false;
    for (i, t) in texts.iter().enumerate() {
        let last = i + 1 == texts.len();
        let pace = pace.filter(|_| !last);
        let head = match pace {
            Some(_) => format!("{t} \u{b7} "),
            None => (*t).to_owned(),
        };
        let g = p.layout_no_wrap(head, font.clone(), ink);
        let more = pace.map_or(0.0, |f| {
            let g = p.layout_no_wrap(f(crate::meter::now(ui.ctx())), font.clone(), ink);
            g.size().x
        });
        if x + g.size().x + more <= rect.right() - 4.0 || last {
            shortened = i > 0;
            let at = egui::pos2(x + g.size().x, y);
            p.galley(egui::pos2(x, y - g.size().y / 2.0), g, ink);
            if let Some(f) = pace {
                crate::meter::show(ui, id, at, &font, ink, f);
            }
            break;
        }
    }
    if let Some(f) = fraction {
        let bar = egui::Rect::from_min_size(
            egui::pos2(rect.left(), y + 11.0),
            Vec2::new(rect.width() - 8.0, 3.0),
        );
        crate::fx::trail(ui, id.with("bar"), bar, f, l.accent, true);
    }
    (response, shortened)
}
