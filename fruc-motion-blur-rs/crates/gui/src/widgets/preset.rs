//! The big picture buttons of the two main looks, and the small "i" that opens an option's
//! page of comparison pictures.

use crate::theme;
use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Rect, Role, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Vec2, WidgetInfo, pos2, vec2,
};

/// The page that explains every option with pictures of its low, middle and high setting.
const OPTIONS_PAGE: &str = "https://github.com/Kanibal02/fruc-motion-blur/blob/main/fruc-motion-blur-rs/docs/options/README.md";

/// A picture built into the program: `assets/presets` (PNG, 480x270) or `docs/options` (JPEG).
#[derive(Clone, Copy)]
pub struct Picture {
    pub name: &'static str,
    pub data: &'static [u8],
}

/// `picture!("mode-speed")`: docs/options/mode-speed.jpg, the page's picture
#[macro_export]
macro_rules! picture {
    ($name:literal) => {
        $crate::widgets::Picture {
            name: $name,
            data: include_bytes!(concat!("../../../../docs/options/", $name, ".jpg")),
        }
    };
}

/// The comparison in a tooltip: the option's two ends, or off and on
pub type Shots = [(&'static str, Picture); 2];

/// Remembers where the settings panel begins: tooltips with a button open to the left of it,
/// where they cover no other option (they stay open while the pointer is on its way to them).
pub fn set_tip_edge(ui: &egui::Ui) {
    let left = ui.max_rect().left();
    ui.ctx().data_mut(|d| d.insert_temp(tip_edge_id(), left));
}

fn tip_edge_id() -> egui::Id {
    egui::Id::unique("tip_edge")
}

/// Shows `add` beside the settings panel while the pointer is on `r`; it gets the width for its
/// pictures.
fn tip_beside(r: egui::Response, add: impl Fn(&mut egui::Ui, f32)) -> egui::Response {
    use egui::{RectAlign, Tooltip};
    const OTHERS: &[RectAlign] = &[
        RectAlign::LEFT,
        RectAlign::LEFT_END,
        RectAlign::BOTTOM_END,
        RectAlign::TOP_END,
    ];
    let edge = r.ctx.data(|d| d.get_temp::<f32>(tip_edge_id()));
    let edge = edge.map_or(r.rect.left(), |e| e.min(r.rect.left()));
    let w = (edge - r.ctx.content_rect().left() - 40.0).clamp(320.0, 480.0);
    let mut tip = if r.enabled() {
        Tooltip::for_enabled(&r)
    } else {
        Tooltip::for_disabled(&r)
    };
    tip.popup = tip
        .popup
        .anchor(r.rect.with_min_x(edge))
        .align(RectAlign::LEFT_START)
        .align_alternatives(OTHERS)
        .width(w);
    tip.show(|ui| {
        ui.set_max_width(w);
        add(ui, w);
    });
    r
}

/// Tooltip of an option: a short text, one comparison and a button to the page's section
/// `topic` with all the pictures. It shows on disabled controls too, and stays open while the
/// pointer moves into it.
pub fn pictures_tip(
    r: egui::Response,
    text: &str,
    shots: &'static Shots,
    topic: &'static str,
) -> egui::Response {
    tip_beside(r, |ui, width| {
        const GAP: f32 = 2.0;
        let w = ((width - GAP) / 2.0).floor();
        ui.label(text);
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            for (caption, picture) in shots {
                ui.vertical(|ui| {
                    ui.set_width(w);
                    if let Some(t) = picture.texture(ui.ctx()) {
                        ui.image((t.id(), vec2(w, (w * 9.0 / 16.0).round())));
                    }
                    ui.label(egui::RichText::new(*caption).size(theme::SMALL));
                });
            }
        });
        more_button(ui, topic);
    })
}

/// The button in a tooltip that opens the page at `topic`
fn more_button(ui: &mut egui::Ui, topic: &'static str) {
    ui.add_space(4.0);
    let r = ui
        .button("More photos and details")
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    crate::probe_ui!(ui, r, "more:{topic}");
    if r.clicked() {
        open_page(topic);
    }
}

fn open_page(topic: &str) {
    // `tools/docs-preview.py` shows the pages from this computer.
    let preview = std::env::var("FMB_OPTIONS_PAGE").ok();
    let preview = preview.filter(|p| p.starts_with("http://127.0.0.1:"));
    let page = preview.as_deref().unwrap_or(OPTIONS_PAGE);
    crate::platform::open_url(&format!("{page}{topic}"));
}

impl Picture {
    /// The picture as a texture, decoded the first time it is shown.
    fn texture(&self, ctx: &egui::Context) -> Option<TextureHandle> {
        let id = egui::Id::unique(("picture", self.name));
        if let Some(t) = ctx.data(|d| d.get_temp::<Option<TextureHandle>>(id)) {
            return t;
        }
        let t =
            decode(self.data).map(|img| ctx.load_texture(self.name, img, TextureOptions::LINEAR));
        ctx.data_mut(|d| d.insert_temp(id, t.clone()));
        t
    }
}

/// A JPEG, or an 8-bit RGB or RGBA PNG; `None` for anything else.
pub fn decode(data: &[u8]) -> Option<ColorImage> {
    if data.starts_with(&[0xff, 0xd8]) {
        let mut d = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(data));
        let rgb = d.decode().ok()?;
        let (w, h) = d.dimensions()?;
        return (rgb.len() == w * h * 3).then(|| ColorImage::from_rgb([w, h], &rgb));
    }
    let png = data;
    let mut reader = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    if info.bit_depth != png::BitDepth::Eight {
        return None;
    }
    let size = [info.width as usize, info.height as usize];
    let data = &buf[..info.buffer_size()];
    match info.color_type {
        png::ColorType::Rgb => Some(ColorImage::from_rgb(size, data)),
        png::ColorType::Rgba => Some(ColorImage::from_rgba_unmultiplied(size, data)),
        _ => None,
    }
}

/// A look as a button: its picture with the name and a few words below. Hovering shows the
/// picture large with the whole explanation. `width` includes the border.
#[allow(clippy::too_many_arguments)]
pub fn preset_button(
    ui: &mut egui::Ui,
    width: f32,
    picture: Picture,
    title: &str,
    short: &str,
    explanation: &str,
    topic: &'static str,
    selected: bool,
    recommended: bool,
) -> egui::Response {
    const TEXT_H: f32 = 44.0;
    let pic_h = ((width - 4.0) * 9.0 / 16.0).round();
    let (rect, r) = ui.allocate_exact_size(vec2(width, pic_h + TEXT_H + 2.0), Sense::click());
    r.widget_info(|| WidgetInfo::selected(Role::Button, ui.is_enabled(), selected, title));
    if ui.is_rect_visible(rect) {
        let hot = r.hovered() || r.has_focus();
        let l = theme::c();
        let near = crate::fx::fade(ui.ctx(), r.id.with("near"), hot, 0.22);
        // it rises a little and glows in the clip's colour
        let rect = rect.translate(vec2(0.0, -2.0 * near));
        let p = ui.painter();
        if near > 0.0 {
            let glow = egui::epaint::Shadow {
                offset: [0, 3],
                blur: 16,
                spread: 0,
                color: l.accent.gamma_multiply(0.30 * near),
            };
            p.add(glow.as_shape(rect, l.round));
            p.rect_filled(rect, l.round, l.window);
        }
        let on = crate::fx::fade(ui.ctx(), r.id.with("chosen"), selected, 0.18);
        let fill = crate::fx::mix(crate::fx::mix(l.field, l.hover, near), l.selection, on);
        p.rect_filled(rect, l.round, fill);
        let pic = Rect::from_min_size(rect.min + Vec2::splat(2.0), vec2(width - 4.0, pic_h));
        if let Some(t) = picture.texture(ui.ctx()) {
            let r = l.round.saturating_sub(2);
            let round = CornerRadius {
                nw: r,
                ne: r,
                sw: 0,
                se: 0,
            };
            let uv = crate::fx::cover(pic, 1.0 + 0.09 * near);
            p.add(
                egui::epaint::RectShape::filled(pic, round, Color32::WHITE)
                    .with_texture(t.id(), uv),
            );
        }
        // light runs over the picture once
        let sweep = f32::from(u8::from(hot));
        let sweep = crate::fx::glide(ui.ctx(), r.id.with("sweep"), sweep, 0.5);
        if hot && sweep > 0.0 && sweep < 1.0 {
            let w = pic.width() * 0.45;
            let x = pic.left() - w + (pic.width() + w) * sweep;
            let band = Rect::from_min_size(pos2(x, pic.top()), vec2(w, pic.height()));
            let clip = p.with_clip_rect(pic.intersect(p.clip_rect()));
            let light = Color32::from_white_alpha(70);
            crate::fx::gradient(&clip, band, Color32::TRANSPARENT, light);
        }
        if recommended {
            tag(p, pic, "Recommended");
        }
        let left = rect.left() + 10.0;
        p.text(
            pos2(left, pic.bottom() + 6.0),
            Align2::LEFT_TOP,
            title,
            theme::semi(theme::BODY + 0.5),
            theme::c().text_bright,
        );
        p.text(
            pos2(left, pic.bottom() + 25.0),
            Align2::LEFT_TOP,
            short,
            FontId::proportional(theme::SMALL),
            if selected {
                theme::c().muted_selected
            } else {
                theme::c().muted
            },
        );
        if on > 0.0 {
            let ring = Stroke::new(2.0, l.accent.gamma_multiply(on));
            p.rect_stroke(rect, l.round, ring, StrokeKind::Inside);
        }
    }
    tip_beside(r, |ui, w| {
        ui.label(explanation);
        ui.add_space(4.0);
        if let Some(t) = picture.texture(ui.ctx()) {
            ui.image((t.id(), vec2(w, (w * 9.0 / 16.0).round())));
        }
        more_button(ui, topic);
    })
}

/// A small label in the corner of a picture.
fn tag(p: &egui::Painter, pic: Rect, text: &str) {
    let l = theme::c();
    let size = if pic.width() < 170.0 {
        9.5
    } else {
        theme::SMALL - 0.5
    };
    let g = p.layout_no_wrap(text.to_owned(), theme::semi(size), l.on_accent);
    let size = g.size() + vec2(10.0, 4.0);
    let r = Rect::from_min_size(pos2(pic.right() - size.x - 5.0, pic.top() + 5.0), size);
    p.rect_filled(r, 3.0, l.accent);
    p.galley(r.min + vec2(5.0, 2.0), g, l.on_accent);
}

/// What an option looks like at its present value: `stops` are pictures at some values, and the
/// two around `at` are mixed, so the picture follows a slider.
pub fn live_picture(
    ui: &mut egui::Ui,
    (group, option): (&str, &str),
    stops: &[(f32, Picture)],
    at: f32,
    note: &str,
) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, (w * 0.40).round()), Sense::hover());
    if !ui.is_rect_visible(rect) || stops.is_empty() {
        return;
    }
    let l = theme::c();
    let ctx = ui.ctx().clone();
    let id = egui::Id::unique(("live picture", option));
    let at = crate::fx::glide(&ctx, id, at, 0.25);
    let hi = stops
        .iter()
        .position(|s| s.0 >= at)
        .unwrap_or(stops.len() - 1);
    let (a, b) = (stops[hi.saturating_sub(1)], stops[hi]);
    let mix = if b.0 > a.0 {
        ((at - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    // another option's pictures come in softly
    let group = egui::Id::unique(("live group", group));
    let new = crate::fx::changed(&ctx, group, option, 0.25);
    let p = ui.painter();
    let round = f32::from(l.round);
    p.rect_filled(rect, round, l.progress_track);
    for (pic, alpha) in [(a.1, 1.0), (b.1, mix)] {
        if alpha > 0.0
            && let Some(t) = pic.texture(&ctx)
        {
            let tint = Color32::WHITE.gamma_multiply(alpha * (0.25 + 0.75 * new));
            crate::fx::picture(p, rect, round, t.id(), crate::fx::cover(rect, 1.0), tint);
        }
    }
    let g = p.layout_no_wrap(note.to_owned(), theme::semi(theme::SMALL), Color32::WHITE);
    let r = Rect::from_min_size(
        pos2(rect.left() + 8.0, rect.bottom() - g.size().y - 11.0),
        g.size() + vec2(12.0, 5.0),
    );
    p.rect_filled(r, 3.0, Color32::from_black_alpha(165));
    p.galley(r.min + vec2(6.0, 2.5), g, Color32::WHITE);
}

/// The round "i" beside an option: opens the section `topic` ("#blur-amount") of the page with
/// the pictures.
pub fn info_button(ui: &mut egui::Ui, topic: &'static str) {
    let (rect, r) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, format!("Pictures: {topic}")));
    let near = r.hovered() || r.has_focus();
    let near = crate::fx::fade(ui.ctx(), r.id.with("near"), near, 0.14);
    let color = crate::fx::mix(theme::c().faint, theme::c().accent_text, near);
    let p = ui.painter();
    let disc = theme::c().accent.gamma_multiply(0.18 * near);
    p.circle_filled(rect.center(), 7.0 + 2.0 * near, disc);
    p.circle_stroke(rect.center(), 7.0, Stroke::new(1.0, color));
    p.text(
        rect.center(),
        Align2::CENTER_CENTER,
        "i",
        FontId::proportional(theme::SMALL),
        color,
    );
    crate::probe_ui!(ui, r, "info:{topic}");
    let r = r
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("See what this does in pictures (opens GitHub in your browser)");
    if r.clicked() {
        open_page(topic);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_pictures_decode() {
        for p in crate::settings_view::preset_pictures() {
            let img = decode(p.data).unwrap_or_else(|| panic!("{} does not decode", p.name));
            let [w, h] = img.resolution();
            assert!(w >= 480 && w * 9 / 16 == h, "{} is {w}x{h}", p.name);
        }
        assert!(decode(b"not a png").is_none());
    }

    /// Every picture and every section of the page is used in the program and the other way round.
    #[test]
    fn page_pictures_exist() {
        let page = include_str!("../../../../docs/options/README.md");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/options");
        for part in page.split("](").skip(1) {
            let file = part.split(')').next().unwrap_or_default();
            if file.ends_with(".jpg") {
                assert!(dir.join(file).is_file(), "{file} is missing");
                let data = std::fs::read(dir.join(file)).unwrap();
                assert!(decode(&data).is_some(), "{file} does not decode");
            }
        }
    }

    /// Every "i" leads to a heading that exists on the page (GitHub makes the anchor from it).
    #[test]
    fn every_topic_has_a_section() {
        let page = include_str!("../../../../docs/options/README.md");
        let anchors: Vec<String> = page
            .lines()
            .filter_map(|l| l.strip_prefix("## "))
            .map(|h| {
                h.trim()
                    .to_lowercase()
                    .replace(['(', ')', ','], "")
                    .replace(' ', "-")
            })
            .collect();
        let code = concat!(
            include_str!("../settings_view/blur.rs"),
            include_str!("../settings_view/flow.rs"),
            include_str!("../settings_view/encoder.rs"),
        );
        let mut n = 0;
        for part in code.split("\"#").skip(1) {
            let topic = part.split('"').next().unwrap_or_default();
            assert!(anchors.iter().any(|a| a == topic), "no section for {topic}");
            n += 1;
        }
        assert!(n >= 10, "found only {n} topics");
    }
}
