//! Colours, fonts, shapes and egui style: [`c`]. The window is dark glass over the picture of the
//! chosen clip, smeared sideways, and the accent colour is one of that picture.

use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, FontTweak, Stroke, Vec2,
    epaint::text::VariationCoords,
};
use std::cell::Cell;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// Behind everything (the queue's side).
    pub bg: Color32,
    /// The settings side, the bar at the bottom.
    pub panel: Color32,
    /// Menus, tooltips and dialogs: always opaque.
    pub window: Color32,
    pub stripe: Color32,
    pub field: Color32,
    pub hover: Color32,
    pub border: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    /// Text on the accent colour.
    pub on_accent: Color32,
    pub accent_text: Color32,
    /// The main button.
    pub main: Color32,
    pub on_main: Color32,
    pub accent_disabled: Color32,
    pub accent_disabled_text: Color32,
    /// The chosen part of a segmented control.
    pub segment: Color32,
    pub on_segment: Color32,
    pub check_border: Color32,
    pub selection: Color32,
    pub muted_selected: Color32,
    pub text: Color32,
    pub text_bright: Color32,
    pub muted: Color32,
    pub faint: Color32,
    /// The plan and result cells.
    pub cell: Color32,
    pub progress_track: Color32,
    pub done: Color32,
    pub failed: Color32,
    pub warn: Color32,
    pub warn_fill: Color32,
    pub error: Color32,
    pub cancelled: Color32,
    pub banner: Color32,
    pub done_text: Color32,
    /// Corners of buttons and fields.
    pub radius: u8,
    /// Corners of pictures and cards.
    pub round: u8,
    /// Settings groups sit in a box of this colour (transparent: only space around them).
    pub card: Color32,
}

const fn rgb(v: u32) -> Color32 {
    Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

const fn white(a: u8) -> Color32 {
    Color32::from_rgba_premultiplied(a, a, a, a)
}

/// Before the first clip; from then on the accent is the clip's (see [`set_accent`]).
pub const START: Look = Look {
    bg: rgb(0x0e1416),
    panel: Color32::from_rgba_premultiplied(6, 9, 10, 150),
    window: rgb(0x1a2123),
    stripe: white(8),
    field: white(24),
    hover: white(44),
    border: white(26),
    accent: rgb(0x7fd1c8),
    accent_hover: rgb(0xa3e0d9),
    on_accent: rgb(0x0b1112),
    accent_text: rgb(0x9adcd5),
    main: rgb(0xf4f7f7),
    on_main: rgb(0x0b1112),
    accent_disabled: white(24),
    accent_disabled_text: rgb(0x9aa5a7),
    segment: white(58),
    on_segment: rgb(0xffffff),
    check_border: rgb(0x9aa5a7),
    selection: white(30),
    muted_selected: rgb(0xd5dcdd),
    text: rgb(0xe9eeee),
    text_bright: rgb(0xffffff),
    muted: rgb(0xb4bebf),
    faint: rgb(0x869193),
    cell: rgb(0xd5dcdd),
    progress_track: white(28),
    done: rgb(0x7bd88f),
    failed: rgb(0xff6b57),
    warn: rgb(0xffa14f),
    warn_fill: rgb(0x9a4f12),
    error: rgb(0xff9686),
    cancelled: rgb(0x9aa5a7),
    banner: white(28),
    done_text: rgb(0x8fe3a1),
    radius: 5,
    round: 6,
    card: Color32::from_rgba_premultiplied(0, 0, 0, 70),
};

thread_local! {
    static NOW: Cell<Look> = const { Cell::new(START) };
}

/// The look in use.
pub fn c() -> Look {
    NOW.get()
}

/// The accent follows the clip in the viewer.
pub fn set_accent(ctx: &egui::Context, accent: Color32) {
    let mut l = c();
    if l.accent == accent {
        return;
    }
    let lighter = |k: f32| {
        let f = |v: u8| (f32::from(v) + (255.0 - f32::from(v)) * k).round() as u8;
        rgb(u32::from(f(accent.r())) << 16
            | u32::from(f(accent.g())) << 8
            | u32::from(f(accent.b())))
    };
    l.accent = accent;
    l.accent_hover = lighter(0.3);
    l.accent_text = lighter(0.35);
    NOW.set(l);
    apply(ctx);
}

/// Text sizes in points.
pub const BODY: f32 = 13.5;
pub const SMALL: f32 = 11.5;
pub const TITLE: f32 = 17.0;

/// Body text in a heavier weight.
pub fn semi(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semi".into()))
}

/// Large titles.
pub fn title(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("title".into()))
}

pub fn icon(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("icons".into()))
}

/// Characters of Windows' icon font (Segoe Fluent Icons / Segoe MDL2 Assets).
pub mod icons {
    pub const ADD: &str = "\u{e710}";
    pub const FOLDER: &str = "\u{e8b7}";
    pub const PLAY: &str = "\u{e768}";
    pub const STOP: &str = "\u{e71a}";
    pub const SKIP: &str = "\u{e893}";
    pub const DONE: &str = "\u{e73e}";
    pub const FAILED: &str = "\u{e7ba}";
    pub const CANCELLED: &str = "\u{e711}";
    pub const WAITING: &str = "\u{e823}";
    pub const FILM: &str = "\u{e8b2}";
    pub const DOWNLOAD: &str = "\u{e896}";
    pub const BIN: &str = "\u{e74d}";
    pub const LOCK: &str = "\u{e72e}";
    pub const CUT: &str = "\u{e8c6}";
    pub const MINIMISE: &str = "\u{e921}";
    pub const MAXIMISE: &str = "\u{e922}";
    pub const RESTORE: &str = "\u{e923}";
    pub const CLOSE: &str = "\u{e8bb}";
}

/// Symbols the UI itself uses (⚡ ⚠) that the text fonts lack; loaded up front so the first use
/// doesn't wait for the system font scan.
const SYMBOL_FONT: &str = "seguisym.ttf";

type Axes = &'static [(&'static [u8; 4], f32)];

fn fonts_dir() -> std::path::PathBuf {
    let windir = std::env::var_os("WINDIR").unwrap_or_else(|| "C:\\Windows".into());
    std::path::PathBuf::from(windir).join("Fonts")
}

/// Loads the system fonts. Returns false if no usable UI font was found (egui's bundled
/// fonts are not compiled in, so the caller must not show any text then).
pub fn install_fonts(ctx: &egui::Context) -> bool {
    let mut defs = FontDefinitions::empty();
    let dir = fonts_dir();
    let mut add = |family: FontFamily, names: &[(&str, Axes)]| -> bool {
        for (name, axes) in names {
            let key = format!("{name}{axes:?}");
            if !defs.font_data.contains_key(&key) {
                let Ok(bytes) = std::fs::read(dir.join(name)) else {
                    continue;
                };
                let data = FontData::from_owned(bytes).tweak(FontTweak {
                    coords: VariationCoords::new(axes.iter().copied()),
                    // These sit higher in their line than the text next to them.
                    y_offset_factor: match *name {
                        "bahnschrift.ttf" => 0.07,
                        "SegoeIcons.ttf" | "segmdl2.ttf" => 0.09,
                        _ => 0.0,
                    },
                    ..Default::default()
                });
                defs.font_data.insert(key.clone(), Arc::new(data));
            }
            defs.families.entry(family).or_default().push(key);
            return true;
        }
        false
    };
    const PLAIN: Axes = &[];
    // Bahnschrift comes with Windows 10 and 11.
    let body: &[(&str, Axes)] = &[("bahnschrift.ttf", &[(b"wght", 380.0), (b"wdth", 100.0)])];
    let semi: &[(&str, Axes)] = &[
        ("bahnschrift.ttf", &[(b"wght", 620.0), (b"wdth", 100.0)]),
        ("seguisb.ttf", PLAIN),
    ];
    let title: &[(&str, Axes)] = &[
        ("bahnschrift.ttf", &[(b"wght", 700.0), (b"wdth", 75.0)]),
        ("segoeuib.ttf", PLAIN),
    ];
    let last: &[(&str, Axes)] = &[
        ("segoeui.ttf", PLAIN),
        ("tahoma.ttf", PLAIN),
        ("arial.ttf", PLAIN),
    ];
    let symbols: &[(&str, Axes)] = &[(SYMBOL_FONT, PLAIN)];
    let mut found = add(FontFamily::Proportional, body);
    found |= add(FontFamily::Proportional, last);
    if !found {
        log::error!("no UI font found in {}", fonts_dir().display());
        return false;
    }
    add(FontFamily::Proportional, symbols);
    for (name, list) in [("semi", semi), ("title", title)] {
        add(FontFamily::Name(name.into()), list);
        add(FontFamily::Name(name.into()), last);
        add(FontFamily::Name(name.into()), symbols);
    }
    // A family must exist even when its font does not: text then falls back.
    add(
        FontFamily::Name("icons".into()),
        &[("SegoeIcons.ttf", PLAIN), ("segmdl2.ttf", PLAIN)],
    );
    add(FontFamily::Name("icons".into()), last);
    add(
        FontFamily::Monospace,
        &[("consola.ttf", PLAIN), ("cour.ttf", PLAIN)],
    );
    add(FontFamily::Monospace, last);
    add(FontFamily::Monospace, symbols);
    ctx.set_fonts(defs);
    true
}

/// At start-up: the look, its fonts and style. False without any usable font.
pub fn init(ctx: &egui::Context) -> bool {
    let ok = install_fonts(ctx);
    apply(ctx);
    ok
}

fn apply(ctx: &egui::Context) {
    let l = c();
    let theme = egui::Theme::Dark;
    if ctx.theme() != theme {
        ctx.set_theme(theme);
    }
    ctx.style_mut_of(theme, |style| {
        use egui::TextStyle as T;
        style
            .text_styles
            .insert(T::Body, FontId::proportional(BODY));
        style
            .text_styles
            .insert(T::Button, FontId::proportional(BODY));
        style
            .text_styles
            .insert(T::Small, FontId::proportional(SMALL));
        style.text_styles.insert(T::Heading, title(TITLE));
        style
            .text_styles
            .insert(T::Monospace, FontId::monospace(BODY));
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
        style.spacing.combo_height = 300.0;
        style.interaction.tooltip_delay = 0.4;
        style.animation_time = 0.14;
        let v = &mut style.visuals;
        v.dark_mode = true;
        // Hinting on and no sub-pixel binning: the crispest egui can draw text at 100%.
        v.text_options.font_hinting = true;
        v.text_options.subpixel_binning = false;
        v.override_text_color = None;
        v.panel_fill = l.window;
        v.window_fill = l.window;
        v.window_stroke = Stroke::new(1.0, l.border);
        v.window_corner_radius = CornerRadius::same(l.round.max(4));
        v.menu_corner_radius = CornerRadius::same(l.round.clamp(4, 8));
        v.extreme_bg_color = l.field;
        v.text_edit_bg_color = Some(l.field);
        v.faint_bg_color = l.stripe;
        v.selection.bg_fill = l.accent.gamma_multiply(0.45);
        v.selection.stroke = Stroke::new(1.0, l.text);
        v.hyperlink_color = l.accent_text;
        v.warn_fg_color = l.warn;
        v.error_fg_color = l.error;
        let r = CornerRadius::same(l.radius);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, l.border);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, l.text);
        v.widgets.noninteractive.corner_radius = r;
        for w in [
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
        ] {
            w.corner_radius = r;
            w.fg_stroke = Stroke::new(1.0, l.text);
            w.bg_stroke = Stroke::NONE;
            w.expansion = 0.0;
        }
        v.widgets.inactive.bg_fill = l.field;
        v.widgets.inactive.weak_bg_fill = l.field;
        v.widgets.hovered.bg_fill = l.hover;
        // (buttons light up in touch.rs, softly)
        v.widgets.hovered.weak_bg_fill = if crate::fx::on() { l.field } else { l.hover };
        v.widgets.hovered.fg_stroke = Stroke::new(1.0, l.text_bright);
        v.widgets.active.bg_fill = l.segment;
        v.widgets.active.weak_bg_fill = l.segment;
        v.widgets.active.fg_stroke = Stroke::new(1.0, l.text_bright);
        v.widgets.open.bg_fill = l.hover;
        v.widgets.open.weak_bg_fill = l.hover;
    });
}
