//! Blur tab: which engine renders, the look as presets (Flow blur: the pictures "Short" and
//! "Long", then "Speed", "Balanced" and "Quality"), and below, folded away, the "Advanced"
//! options. Each of those marks the value the presets give it, shows comparison pictures of its
//! settings when hovered, and has an "i" that opens the page with the pictures (`docs/options`).

use super::Cx;
use crate::picture;
use crate::widgets::{
    Picture, Segment, Shots, card, changed_note, check, combo, form_row_info, hint, info_button,
    info_label_width, live_picture, marked_slider, marked_steps, pictures_tip, preset_button,
    segmented_fill, segmented_marked, tip,
};
use egui::Vec2;
use fmb_core::{
    BLUR_RANGE, Engine, FlowQuality, MAX_SAMPLES, MULTIPLIERS, Mixer, Mode, Settings, Weighting,
};

const ADVANCED_LABELS: [&str; 4] = ["Blur amount", "Samples", "Weighting", "Sensitivity"];

/// Classic presets (the Python app's). Each also sets the blur amount to 100%.
const CLASSIC_PRESETS: [ClassicPreset; 4] = [
    ClassicPreset {
        name: "Clean",
        multiplier: 4,
        mixer: Mixer::Linear,
        picture: picture!("classic-4"),
        short: "Natural and quick",
        explanation: "4\u{d7} sampling, Linear mixing, 100% blur: a natural trail at a quick render speed.",
    },
    ClassicPreset {
        name: "Smooth",
        multiplier: 6,
        mixer: Mixer::Linear,
        picture: picture!("classic-6"),
        short: "Smoother trails",
        explanation: "6\u{d7} sampling, Linear mixing, 100% blur: smoother trails on fast motion, \
                      about 1.5 times the render time of Clean.",
    },
    ClassicPreset {
        name: "Insane",
        multiplier: 8,
        mixer: Mixer::Linear,
        picture: picture!("classic-8"),
        short: "The smoothest",
        explanation: "8\u{d7} sampling, Linear mixing, 100% blur: the smoothest trails, about twice the \
                      render time of Clean.",
    },
    ClassicPreset {
        name: "Soft",
        multiplier: 4,
        mixer: Mixer::Hermite,
        picture: picture!("classic-hermite"),
        short: "Lighter, subtle",
        explanation: "4\u{d7} sampling, Hermite mixing, 100% blur: a lighter, more subtle trail.",
    },
];

struct ClassicPreset {
    name: &'static str,
    multiplier: u32,
    mixer: Mixer,
    picture: Picture,
    short: &'static str,
    explanation: &'static str,
}

/// One of the two looks of Flow blur: what a click sets and what the button shows.
struct FlowPreset {
    name: &'static str,
    blur: f64,
    samples: u32,
    picture: Picture,
    short: &'static str,
    explanation: &'static str,
}

/// Both also set even ("Box") weighting. 48 samples: measured against 64 in five clips, no
/// difference in the long blur, a tenth to a sixth less time.
const FLOW_PRESETS: [FlowPreset; 2] = [
    FlowPreset {
        name: "Short",
        blur: 1.0,
        samples: 32,
        picture: Picture {
            name: "short",
            data: include_bytes!("../../assets/presets/short.png"),
        },
        short: "Clear, natural blur",
        explanation: "The blur of a real camera whose shutter stays open for the whole frame. \
                      Details stay readable in fast scenes. The quicker of the two, and the \
                      better one for 30 fps clips.",
    },
    FlowPreset {
        name: "Long",
        blur: 2.0,
        samples: 48,
        picture: Picture {
            name: "long",
            data: include_bytes!("../../assets/presets/long.png"),
        },
        short: "Strong, extra smooth",
        explanation: "Twice the blur: every frame flows into the next, for the smoothest motion \
                      and long trails. Takes a little longer to render.",
    },
];

/// The second choice of Flow blur: time against quality.
struct ModeChoice {
    mode: Mode,
    picture: Picture,
    short: &'static str,
    explanation: &'static str,
}

const MODES: [ModeChoice; 3] = [
    ModeChoice {
        mode: Mode::Speed,
        picture: picture!("mode-speed"),
        short: "Quickest",
        explanation: "About a third less render time than Balanced. In very fast motion edges \
                      get a little rougher; slow scenes look the same.",
    },
    ModeChoice {
        mode: Mode::Balanced,
        picture: picture!("mode-balanced"),
        short: "Quick and clean",
        explanation: "The best mix of time and quality, right for nearly every clip.",
    },
    ModeChoice {
        mode: Mode::Quality,
        picture: picture!("mode-quality"),
        short: "Fewest artifacts",
        explanation: "Takes 3 to 5 times as long as Balanced. A neural network (RIFE) draws the \
                      pictures between your frames, which cleans up garbled spots and halos \
                      next to fast motion. In 4K it uses about 3.5 GB of video memory.",
    },
];

/// Samples a look uses. Speed: 24 measured 4 % more false edges than 48, a tenth less time.
fn preset_samples(p: &FlowPreset, mode: Mode) -> u32 {
    match mode {
        Mode::Speed => 24,
        Mode::Balanced | Mode::Quality => p.samples,
    }
}

/// The values "Advanced" marks as the preset's
struct Defaults {
    name: &'static str,
    blur: f64,
    samples: u32,
    multiplier: u32,
}

const SENSITIVITY: f64 = 0.5;

/// The look whose button is lit: the one chosen last (also after changes in "Advanced"), before
/// any choice the one closest to the settings.
fn chosen_look(cx: &Cx<'_>) -> &'static FlowPreset {
    let saved = cx.ui_state.str(crate::persist::keys::FLOW_LOOK);
    FLOW_PRESETS
        .iter()
        .find(|p| p.name == saved)
        .unwrap_or(if cx.settings.blur_amount >= 1.5 {
            &FLOW_PRESETS[1]
        } else {
            &FLOW_PRESETS[0]
        })
}

fn defaults(cx: &Cx<'_>) -> Defaults {
    match cx.settings.engine {
        Engine::Fruc => {
            let active = active_preset(cx.settings);
            let p = CLASSIC_PRESETS
                .iter()
                .find(|p| p.name == active)
                .unwrap_or(&CLASSIC_PRESETS[0]);
            Defaults {
                name: p.name,
                blur: 1.0,
                samples: 32,
                multiplier: p.multiplier,
            }
        }
        Engine::Native => {
            let p = chosen_look(cx);
            Defaults {
                name: p.name,
                blur: p.blur,
                samples: preset_samples(p, cx.settings.mode),
                multiplier: 4,
            }
        }
    }
}

/// Is anything in "Advanced" not what the presets say?
fn differs(s: &Settings, d: &Defaults) -> bool {
    match s.engine {
        Engine::Fruc => active_preset(s) == "Custom",
        Engine::Native => {
            !same(s.blur_amount, d.blur)
                || s.max_samples != d.samples
                || s.weighting != Weighting::Box
                || !same(s.hud_sensitivity, SENSITIVITY)
                || !s.artifact_guard
                || s.linear_light
                || !s.jitter
        }
    }
}

fn reset(s: &mut Settings, d: &Defaults) {
    s.blur_amount = d.blur;
    match s.engine {
        Engine::Fruc => {
            s.multiplier = d.multiplier;
            s.mixer = Mixer::Linear;
        }
        Engine::Native => {
            s.max_samples = d.samples;
            s.weighting = Weighting::Box;
            s.hud_sensitivity = SENSITIVITY;
            s.artifact_guard = true;
            s.linear_light = false;
            s.jitter = true;
        }
    }
}

const SHOTS_BLUR: &Shots = &[
    ("25%", picture!("blur-amount-25")),
    ("200% (Long)", picture!("blur-amount-200")),
];
const SHOTS_SAMPLES: &Shots = &[
    (
        "16: a pattern in long trails (enlarged)",
        picture!("samples-16"),
    ),
    ("64: smooth", picture!("samples-64")),
];
const SHOTS_WEIGHTING: &Shots = &[
    ("Box", picture!("blur-amount-200")),
    ("Gaussian", picture!("weighting-gaussian")),
];
const SHOTS_MULTIPLIER: &Shots = &[
    ("2\u{d7}", picture!("classic-2")),
    ("16\u{d7}", picture!("classic-16")),
];
const SHOTS_MIXER: &Shots = &[
    ("Linear", picture!("classic-4")),
    ("Hermite", picture!("classic-hermite")),
];
const SHOTS_HUD: &Shots = &[("Off", picture!("hud-off")), ("On", picture!("hud-on"))];
const SHOTS_SENSITIVITY: &Shots = &[
    (
        "0%: the A is smeared (enlarged)",
        picture!("hud-sensitivity-0"),
    ),
    ("100%: less", picture!("hud-sensitivity-100")),
];
const SHOTS_AI: &Shots = &[
    ("Off: a menu smears as it opens", picture!("ai-panel-off")),
    ("On", picture!("ai-panel-on")),
];
const SHOTS_REPAIR: &Shots = &[
    ("Balanced", picture!("mode-balanced")),
    ("With RIFE", picture!("mode-quality")),
];
const SHOTS_DOUBLE: &Shots = &[
    ("A frame of your recording", picture!("rife-before")),
    ("The new one after it, drawn by RIFE", picture!("rife-made")),
];
const SHOTS_GUARD: &Shots = &[
    ("Off: a dirty health bar (enlarged)", picture!("guard-off")),
    ("On", picture!("guard-on")),
];
const SHOTS_LINEAR: &Shots = &[
    ("Off", picture!("linear-off")),
    ("On", picture!("linear-on")),
];
const SHOTS_DITHER: &Shots = &[
    ("Off (16 samples, enlarged)", picture!("samples-16")),
    ("On", picture!("dither")),
];

#[cfg(test)]
pub fn preset_pictures() -> Vec<Picture> {
    let looks = FLOW_PRESETS.iter().map(|p| p.picture);
    looks.chain(MODES.iter().map(|m| m.picture)).collect()
}

const MIXERS: [(Mixer, &str); 2] = [
    (Mixer::Linear, "Linear - more blur"),
    (Mixer::Hermite, "Hermite - less blur"),
];

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.005
}

/// The preset the current values match, or "Custom".
pub fn active_preset(s: &Settings) -> &'static str {
    match s.engine {
        Engine::Fruc => CLASSIC_PRESETS
            .iter()
            .find(|p| {
                p.multiplier == s.multiplier && p.mixer == s.mixer && same(s.blur_amount, 1.0)
            })
            .map_or("Custom", |p| p.name),
        Engine::Native => FLOW_PRESETS
            .iter()
            .find(|p| {
                same(s.blur_amount, p.blur)
                    && s.max_samples == preset_samples(p, s.mode)
                    && s.weighting == Weighting::Box
            })
            .map_or("Custom", |p| p.name),
    }
}

/// The one-line summary under the look controls ("Clean look · 4× sampling · 100% blur").
pub fn look_summary(s: &Settings) -> String {
    let pct = (s.blur_amount * 100.0).round();
    match s.engine {
        Engine::Fruc => format!(
            "{} look \u{b7} {}\u{d7} sampling \u{b7} {pct}% blur",
            active_preset(s),
            s.multiplier
        ),
        Engine::Native => format!(
            "{} look \u{b7} {} \u{b7} up to {} samples \u{b7} {pct}% blur \u{b7} {} weighting",
            active_preset(s),
            s.mode.label(),
            s.max_samples,
            s.weighting.label()
        ),
    }
}

pub fn show(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    engine_card(ui, cx);
    // the other engine's options come in from its side
    let native = cx.settings.engine == Engine::Native;
    let id = egui::Id::unique("engine change");
    let t = crate::fx::changed(ui.ctx(), id, native, 0.22);
    let by = Vec2::new(if native { 22.0 } else { -22.0 }, 0.0);
    crate::fx::slide(ui, t, by, |ui| options(ui, cx));
}

fn options(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    look_card(ui, cx);
    let open = advanced_header(ui, cx);
    let id = egui::Id::unique("advanced body");
    let mut state =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, open);
    state.set_open(open);
    let mut show = |ui: &mut egui::Ui| {
        let lw = info_label_width(ui, &ADVANCED_LABELS);
        blur_card(ui, cx, lw);
        if cx.settings.engine == Engine::Native {
            rife_card(ui, cx);
            artifacts_card(ui, cx, lw);
        }
    };
    if crate::fx::on() {
        state.show_body_unindented(ui, show);
    } else if open {
        show(ui);
    }
}

/// The line that folds the rest of the tab in and out; the choice is remembered.
fn advanced_header(ui: &mut egui::Ui, cx: &mut Cx<'_>) -> bool {
    let mut open = cx.ui_state.advanced_open();
    let d = defaults(cx);
    let r = ui
        .horizontal(|ui| {
            let l = crate::theme::c();
            let font = crate::theme::semi(crate::theme::BODY);
            let text =
                ui.painter()
                    .layout_no_wrap("Advanced".into(), font, egui::Color32::PLACEHOLDER);
            let size = Vec2::new(24.0 + text.size().x + 10.0, 28.0);
            let (rect, r) = ui.allocate_exact_size(size, egui::Sense::click());
            r.widget_info(|| {
                egui::WidgetInfo::selected(egui::Role::Button, true, open, "Advanced")
            });
            crate::probe_ui!(ui, r, "advanced");
            let ctx = ui.ctx();
            let hot = crate::fx::fade(ctx, r.id.with("hot"), r.hovered() || r.has_focus(), 0.15);
            let turn = crate::fx::fade(ctx, r.id.with("turn"), open, 0.18);
            let p = ui.painter();
            p.rect_filled(rect, l.radius, l.field.gamma_multiply(hot));
            let ink = crate::fx::mix(l.accent_text, l.text_bright, hot * 0.6);
            // the arrow turns from right to down
            let c = rect.left_center() + Vec2::new(12.0 + 2.0 * hot * (1.0 - turn), 0.0);
            let rot = egui::emath::Rot2::from_angle(turn * std::f32::consts::FRAC_PI_2);
            let points =
                [(-2.5, -4.5), (3.5, 0.0), (-2.5, 4.5)].map(|(x, y)| c + rot * Vec2::new(x, y));
            p.add(egui::Shape::convex_polygon(
                points.to_vec(),
                ink,
                egui::Stroke::NONE,
            ));
            let at = egui::pos2(rect.left() + 24.0, rect.center().y - text.size().y / 2.0);
            p.galley(at, text, ink);
            let differs = differs(cx.settings, &d);
            let t = crate::fx::enter(ui.ctx(), r.id.with("reset"), differs, 0.2);
            if differs {
                ui.add_space(8.0);
                let back = crate::fx::slide(ui, t, Vec2::new(-10.0, 0.0), |ui| {
                    ui.link(format!("Reset to {}", d.name))
                });
                crate::probe_ui!(ui, back, "reset");
                if tip(back, "Sets everything below to the preset's values.").clicked() {
                    reset(cx.settings, &d);
                    cx.mark_settings_changed();
                }
            }
            r
        })
        .inner;
    let r = tip(
        r,
        "Blur length, samples and more. The mark on an option is the preset's value; hover over \
         an option to see its settings in pictures, or click its \u{201c}i\u{201d} for the whole page.",
    );
    if r.clicked() {
        open = !open;
        cx.ui_state.set_bool(crate::persist::keys::ADVANCED, open);
        cx.mark_ui_changed();
    }
    ui.add_space(6.0);
    open
}

/// A check box with its "i".
fn check_info(
    ui: &mut egui::Ui,
    value: &mut bool,
    text: &str,
    topic: &'static str,
    default: bool,
) -> egui::Response {
    ui.horizontal(|ui| {
        let r = check(ui, value, text);
        info_button(ui, topic);
        changed_note(ui, *value, default);
        r
    })
    .inner
}

fn engine_card(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let native_tip: String = match cx.facts.native {
        None => "The flow-blur engine is not available in this build.".into(),
        Some(Ok(())) => "Our own Vulkan engine: hardware optical flow once per frame pair, then \
                         every pixel is blurred along its own motion. Faster on long clips and \
                         it can keep HUDs sharp."
            .into(),
        Some(Err(e)) => format!("Flow blur can't run here: {}.", crate::gpu_box::title(e)),
    };
    let native_ok = matches!(cx.facts.native, Some(Ok(())));
    card(ui, "Engine", |ui| {
        let engine = cx.settings.engine;
        ui.horizontal(|ui| {
            let items = [
                Segment {
                    value: Engine::Fruc,
                    label: "Classic",
                    tooltip: "ffmpeg's fruc_vulkan frame interpolation, mixed by libplacebo: \
                              the original FRUC Motion Blur pipeline.",
                    enabled: true,
                },
                Segment {
                    value: Engine::Native,
                    label: "Flow blur",
                    tooltip: &native_tip,
                    // Switching back must stay possible if the engine went away.
                    enabled: native_ok || cx.settings.engine == Engine::Native,
                },
            ];
            if let Some(e) = segmented_fill(ui, Some(cx.settings.engine), &items)
                && e != cx.settings.engine
            {
                cx.settings.engine = e;
                cx.mark_settings_changed();
            }
        });
        if !native_ok && engine == Engine::Native {
            hint(ui, &native_tip);
            return;
        }
        hint(
            ui,
            match engine {
                Engine::Native => {
                    "Recommended. Blurs every pixel along its own motion and keeps your HUD sharp."
                }
                Engine::Fruc => {
                    "The way of the first version: invents frames in between and mixes them. \
                     The HUD gets blurred too."
                }
            },
        );
    });
}

fn look_card(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let classic = cx.settings.engine == Engine::Fruc;
    let mixers = cx.facts.capabilities.map(|c| c.mixers.clone());
    card(ui, "Look", |ui| {
        let active = active_preset(cx.settings);
        if classic {
            for pair in CLASSIC_PRESETS.chunks(2) {
                ui.horizontal(|ui| {
                    let width = share(ui, 2);
                    for p in pair {
                        // A preset whose mixer this ffmpeg lacks can't be picked (Python).
                        let usable = mixers
                            .as_ref()
                            .is_none_or(|m| m.is_empty() || m.contains(&p.mixer));
                        let r = ui
                            .add_enabled_ui(usable, |ui| {
                                preset_button(
                                    ui,
                                    width,
                                    p.picture,
                                    p.name,
                                    p.short,
                                    p.explanation,
                                    "#samples-classic-engine",
                                    active == p.name,
                                    p.name == "Clean",
                                )
                            })
                            .inner;
                        crate::probe_ui!(ui, r, "preset:{}", p.name);
                        if !usable {
                            let mixer = p.mixer.label();
                            tip(r, &format!("This ffmpeg build has no {mixer} frame mixer."));
                        } else if r.clicked() {
                            cx.settings.multiplier = p.multiplier;
                            cx.settings.mixer = p.mixer;
                            cx.settings.blur_amount = 1.0;
                            cx.mark_settings_changed();
                        }
                    }
                });
                ui.add_space(4.0);
            }
        } else {
            flow_presets(ui, cx);
            ui.add_space(8.0);
            flow_modes(ui, cx);
            ui.add_space(8.0);
            let r = check(
                ui,
                &mut cx.settings.hud_protect,
                "Keep HUD and overlays sharp",
            );
            crate::probe_ui!(ui, r, "hud_protect");
            let r = pictures_tip(
                r,
                "Finds parts of the picture that stay put while the game moves (HUD, crosshair, \
                 kill feed, webcam) and leaves them unblurred.",
                SHOTS_HUD,
                "#hud-sensitivity",
            );
            cx.settings_changed(r);
            // on its own line below, a part of the option above
            let on = cx.settings.hud_protect;
            let light = egui::Id::unique("ai masking light");
            let light = crate::fx::fade(ui.ctx(), light, on, 0.18);
            let r = ui
                .horizontal(|ui| {
                    ui.add_space(22.0);
                    crate::widgets::enabled_ui(ui, light, on, |ui| {
                        let text = "AI Masking (experimental)";
                        switch(ui, &mut cx.settings.ai_masking, text, "#ai-masking")
                    })
                    .inner
                })
                .inner;
            crate::probe_ui!(ui, r, "ai_masking");
            let r = pictures_tip(
                r,
                "A small neural network looks for the game's UI. It also finds menus that open, \
                 maps and changing numbers, but it is experimental: now and then it misses \
                 something or keeps a piece of the game sharp. About half as fast.",
                SHOTS_AI,
                "#ai-masking",
            );
            cx.settings_changed(r);
        }
        hint(ui, &look_summary(cx.settings));
    });
}

/// "Short" and "Long" side by side, as wide as the card.
fn flow_presets(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let chosen = chosen_look(cx).name;
    ui.horizontal(|ui| {
        let width = share(ui, 2);
        for p in &FLOW_PRESETS {
            let r = preset_button(
                ui,
                width,
                p.picture,
                p.name,
                p.short,
                p.explanation,
                "#blur-amount",
                chosen == p.name,
                p.name == "Short",
            );
            crate::probe_ui!(ui, r, "preset:{}", p.name);
            if r.clicked() {
                cx.ui_state.set_str(crate::persist::keys::FLOW_LOOK, p.name);
                cx.mark_ui_changed();
                cx.settings.blur_amount = p.blur;
                cx.settings.max_samples = preset_samples(p, cx.settings.mode);
                cx.settings.weighting = Weighting::Box;
                // Measured: as quick as Fast here, with fewer false edges.
                cx.settings.flow_quality = FlowQuality::Medium;
                cx.mark_settings_changed();
            }
        }
    });
}

/// "Speed", "Balanced" and "Quality" side by side.
fn flow_modes(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    ui.horizontal(|ui| {
        let width = share(ui, MODES.len());
        for m in &MODES {
            let selected = cx.settings.mode == m.mode;
            let name = m.mode.label();
            let r = preset_button(
                ui,
                width,
                m.picture,
                name,
                m.short,
                m.explanation,
                "#speed-balanced-quality",
                selected,
                m.mode == Mode::Balanced,
            );
            crate::probe_ui!(ui, r, "mode:{name}");
            if r.clicked() && !selected {
                set_mode(cx, m.mode);
            }
        }
    });
}

/// Changes the mode; samples the user picked stay.
fn set_mode(cx: &mut Cx<'_>, mode: Mode) {
    let look = chosen_look(cx);
    if cx.settings.max_samples == preset_samples(look, cx.settings.mode) {
        cx.settings.max_samples = preset_samples(look, mode);
    }
    cx.settings.mode = mode;
    cx.mark_settings_changed();
}

/// A switch with its "i" that belongs to no preset.
pub fn switch(ui: &mut egui::Ui, on: &mut bool, text: &str, topic: &'static str) -> egui::Response {
    ui.horizontal(|ui| {
        let r = check(ui, on, text);
        info_button(ui, topic);
        r
    })
    .inner
}

/// "Double the frame rate", in Advanced and beside the frame rate on the Encoder tab.
pub fn double_check(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let text = "Double the frame rate (60 \u{2192} 120 fps)";
    let r = switch(ui, &mut cx.settings.double_fps, text, "#rife");
    crate::probe_ui!(ui, r, "double_fps");
    let r = pictures_tip(
        r,
        "RIFE draws a new frame between every two, then all of them are blurred. 60 fps clips \
         become 120 fps, 30 fps clips 60 fps. Takes about 2.5 times as long and makes bigger files.",
        SHOTS_DOUBLE,
        "#rife",
    );
    let r = cx.settings_changed(r);
    // 120 fps can't stay chosen when nothing makes them
    let off = r.changed() && !cx.settings.double_fps;
    if off && cx.facts.fastest <= 120.5 && cx.settings.output_fps == 120 {
        cx.settings.output_fps = 0;
    }
}

/// The neural network that draws frames, with everything it is used for.
fn rife_card(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    card(ui, "RIFE (AI frames)", |ui| {
        let mut repair = cx.settings.mode == Mode::Quality;
        let topic = "#speed-balanced-quality";
        let r = switch(ui, &mut repair, "Repair difficult spots", topic);
        crate::probe_ui!(ui, r, "rife_repair");
        let r = pictures_tip(
            r,
            "The same as \"Quality\" above: where the motion is too fast to follow, the frames of \
             RIFE are used. Takes 3 to 5 times as long.",
            SHOTS_REPAIR,
            "#speed-balanced-quality",
        );
        if r.changed() {
            set_mode(
                cx,
                if repair {
                    Mode::Quality
                } else {
                    Mode::Balanced
                },
            );
        }
        double_check(ui, cx);
        hint(
            ui,
            "RIFE is a neural network that draws the frames between yours. It is built in, there is \
             nothing to download.",
        );
    });
}

/// The picture above the options of a group shows the option the mouse was on last.
fn look_at(r: &egui::Response, group: &'static str, option: &'static str) {
    if r.hovered() || r.changed() || r.has_focus() {
        set_look(&r.ctx, group, option);
    }
}

fn set_look(ctx: &egui::Context, group: &'static str, option: &'static str) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique(("look at", group)), option));
}

fn looking_at(ctx: &egui::Context, group: &'static str) -> Option<&'static str> {
    ctx.data(|d| d.get_temp::<&'static str>(egui::Id::unique(("look at", group))))
}

fn blur_live(ui: &mut egui::Ui, s: &Settings) {
    const AMOUNT: [(f32, Picture); 6] = [
        (0.25, picture!("blur-amount-25")),
        (0.5, picture!("blur-amount-50")),
        (0.75, picture!("blur-amount-75")),
        (1.0, picture!("blur-amount-100")),
        (1.5, picture!("blur-amount-150")),
        (2.0, picture!("blur-amount-200")),
    ];
    const SAMPLES: [(f32, Picture); 5] = [
        (0.0, picture!("samples-16")),
        (1.0, picture!("samples-24")),
        (2.0, picture!("samples-32")),
        (3.0, picture!("samples-48")),
        (4.0, picture!("samples-64")),
    ];
    const MULTIPLIER: [(f32, Picture); 6] = [
        (2.0, picture!("classic-2")),
        (3.0, picture!("classic-3")),
        (4.0, picture!("classic-4")),
        (6.0, picture!("classic-6")),
        (8.0, picture!("classic-8")),
        (16.0, picture!("classic-16")),
    ];
    const WEIGHTING: [(f32, Picture); 3] = [
        (0.0, picture!("blur-amount-200")),
        (1.0, picture!("weighting-tent")),
        (2.0, picture!("weighting-gaussian")),
    ];
    const MIXER: [(f32, Picture); 2] = [
        (0.0, picture!("classic-4")),
        (1.0, picture!("classic-hermite")),
    ];
    let classic = s.engine == Engine::Fruc;
    match looking_at(ui.ctx(), "blur") {
        Some("samples") if classic => {
            let note = format!("Samples: {}\u{d7}", s.multiplier);
            live_picture(
                ui,
                ("blur", "multiplier"),
                &MULTIPLIER,
                s.multiplier as f32,
                &note,
            );
        }
        Some("samples") => {
            let at = MAX_SAMPLES.iter().position(|n| *n >= s.max_samples);
            let note = format!("Samples: {} (enlarged)", s.max_samples);
            live_picture(
                ui,
                ("blur", "samples"),
                &SAMPLES,
                at.unwrap_or(4) as f32,
                &note,
            );
        }
        Some("weighting") if classic => {
            let at = if s.mixer == Mixer::Linear { 0.0 } else { 1.0 };
            let note = format!("Weighting: {}", s.mixer.label());
            live_picture(ui, ("blur", "mixer"), &MIXER, at, &note);
        }
        Some("weighting") => {
            let at = Weighting::ALL.iter().position(|w| *w == s.weighting);
            let note = format!("Weighting: {}", s.weighting.label());
            live_picture(
                ui,
                ("blur", "weighting"),
                &WEIGHTING,
                at.unwrap_or(0) as f32,
                &note,
            );
        }
        _ => {
            let note = format!("Blur amount: {:.0}%", s.blur_amount * 100.0);
            live_picture(ui, ("blur", "amount"), &AMOUNT, s.blur_amount as f32, &note);
        }
    }
}

fn artifacts_live(ui: &mut egui::Ui, s: &Settings) {
    const SENSITIVITY: [(f32, Picture); 6] = [
        (0.0, picture!("hud-sensitivity-0")),
        (0.2, picture!("hud-sensitivity-20")),
        (0.4, picture!("hud-sensitivity-40")),
        (0.6, picture!("hud-sensitivity-60")),
        (0.8, picture!("hud-sensitivity-80")),
        (1.0, picture!("hud-sensitivity-100")),
    ];
    const GUARD: [(f32, Picture); 2] = [(0.0, picture!("guard-off")), (1.0, picture!("guard-on"))];
    const LINEAR: [(f32, Picture); 2] =
        [(0.0, picture!("linear-off")), (1.0, picture!("linear-on"))];
    const DITHER: [(f32, Picture); 2] = [(0.0, picture!("samples-16")), (1.0, picture!("dither"))];
    let on = |b: bool| if b { "on" } else { "off" };
    let at = |b: bool| f32::from(u8::from(b));
    match looking_at(ui.ctx(), "artifacts") {
        Some("guard") => {
            let note = format!(
                "Soften unreliable motion: {} (enlarged)",
                on(s.artifact_guard)
            );
            live_picture(
                ui,
                ("artifacts", "guard"),
                &GUARD,
                at(s.artifact_guard),
                &note,
            );
        }
        Some("linear") => {
            let note = format!("Linear light: {}", on(s.linear_light));
            live_picture(
                ui,
                ("artifacts", "linear"),
                &LINEAR,
                at(s.linear_light),
                &note,
            );
        }
        Some("dither") => {
            let note = format!("Dither: {} (enlarged)", on(s.jitter));
            live_picture(ui, ("artifacts", "dither"), &DITHER, at(s.jitter), &note);
        }
        _ => {
            let pct = s.hud_sensitivity * 100.0;
            let note = format!("Sensitivity: {pct:.0}% (enlarged)");
            live_picture(
                ui,
                ("artifacts", "sensitivity"),
                &SENSITIVITY,
                s.hud_sensitivity as f32,
                &note,
            );
        }
    }
}

/// Width of each of `n` buttons that fill the row.
fn share(ui: &mut egui::Ui, n: usize) -> f32 {
    const GAP: f32 = 10.0;
    ui.spacing_mut().item_spacing.x = GAP;
    let n = n as f32;
    ((ui.available_width() - GAP * (n - 1.0)) / n)
        .floor()
        .clamp(80.0, 300.0)
}

fn blur_card(ui: &mut egui::Ui, cx: &mut Cx<'_>, lw: f32) {
    let d = defaults(cx);
    let classic = cx.settings.engine == Engine::Fruc;
    let mixers = cx.facts.capabilities.map(|c| c.mixers.clone());
    card(ui, "Blur", |ui| {
        blur_live(ui, cx.settings);
        ui.add_space(6.0);
        let topic = if classic {
            "#samples-classic-engine"
        } else {
            "#samples"
        };
        form_row_info(ui, lw, "Samples", Some(topic), true, |ui| {
            if classic {
                let r = marked_steps(
                    ui,
                    &mut cx.settings.multiplier,
                    &MULTIPLIERS,
                    d.multiplier,
                    ["2\u{d7}, quick", "16\u{d7}, smooth"],
                    |m| format!("{m}\u{d7}"),
                );
                crate::probe_ui!(ui, r, "multiplier");
                let r = pictures_tip(
                    r,
                    "How many pictures are mixed into each frame. More = smoother trails, but \
                     slower.",
                    SHOTS_MULTIPLIER,
                    topic,
                );
                look_at(&r, "blur", "samples");
                cx.settings_changed(r);
            } else {
                let r = marked_steps(
                    ui,
                    &mut cx.settings.max_samples,
                    &MAX_SAMPLES,
                    d.samples,
                    ["16, quick", "64, smooth"],
                    |n| n.to_string(),
                );
                crate::probe_ui!(ui, r, "max_samples");
                let r = pictures_tip(
                    r,
                    "How many pictures at most are mixed along a trail. Too few leave a pattern in \
                     long trails; more take longer.",
                    SHOTS_SAMPLES,
                    topic,
                );
                look_at(&r, "blur", "samples");
                cx.settings_changed(r);
            }
        });
        ui.add_space(4.0);

        let mut pct = (cx.settings.blur_amount * 100.0).round() as i64;
        let range = (BLUR_RANGE.0 * 100.0) as i64..=(BLUR_RANGE.1 * 100.0) as i64;
        let r = form_row_info(ui, lw, "Blur amount", Some("#blur-amount"), true, |ui| {
            let default = (d.blur * 100.0).round() as i64;
            let ends = ["25%, shorter", "200%, longer"];
            marked_slider(ui, &mut pct, range, default, ends, |v| format!("{v}%"))
        });
        crate::probe_ui!(ui, r, "blur_amount");
        let r = pictures_tip(
            r,
            "How long the trail behind moving things is. 100% looks like a real camera.",
            SHOTS_BLUR,
            "#blur-amount",
        );
        look_at(&r, "blur", "amount");
        ui.add_space(4.0);
        if cx.settings_changed(r).changed() {
            cx.settings.blur_amount = pct as f64 / 100.0;
        }

        let topic = if classic {
            "#weighting-classic-engine"
        } else {
            "#weighting"
        };
        form_row_info(ui, lw, "Weighting", Some(topic), true, |ui| {
            if classic {
                let items: Vec<(Mixer, &str)> = MIXERS
                    .into_iter()
                    .filter(|(m, _)| {
                        *m == cx.settings.mixer
                            || mixers
                                .as_ref()
                                .is_none_or(|l| l.is_empty() || l.contains(m))
                    })
                    .collect();
                let r = combo(ui, "mixer", &mut cx.settings.mixer, &items);
                let r = pictures_tip(
                    r,
                    "How the samples are blended. Linear weighs them evenly for the most \
                     motion blur; Hermite favours the middle of the trail for a softer, \
                     lighter blur. Only mixers this ffmpeg build has are listed.",
                    SHOTS_MIXER,
                    topic,
                );
                look_at(&r, "blur", "weighting");
                cx.settings_changed(r);
            } else {
                let items = Weighting::ALL.map(|w| Segment {
                    value: w,
                    label: w.label(),
                    tooltip: match w {
                        Weighting::Box => {
                            "Every sample counts the same: the strongest, most \
                                           even trail (like a real camera shutter)."
                        }
                        Weighting::Tent => {
                            "Samples near the frame count more: a trail that \
                                            fades out at both ends."
                        }
                        Weighting::Gaussian => {
                            "A bell curve around the frame: the softest \
                                                trail, with the least ghosting."
                        }
                    },
                    enabled: true,
                });
                let now = cx.settings.weighting;
                if let Some(w) =
                    segmented_marked(ui, now, Weighting::Box, &items, SHOTS_WEIGHTING, topic)
                    && w != now
                {
                    cx.settings.weighting = w;
                    cx.mark_settings_changed();
                    set_look(ui.ctx(), "blur", "weighting");
                }
            }
        });
    });
}

fn artifacts_card(ui: &mut egui::Ui, cx: &mut Cx<'_>, lw: f32) {
    card(ui, "HUD and artifacts", |ui| {
        artifacts_live(ui, cx.settings);
        ui.add_space(6.0);
        // (the network of AI Masking has no such setting)
        let on = cx.settings.hud_protect && !cx.settings.ai_masking;
        let mut pct = (cx.settings.hud_sensitivity * 100.0).round() as i64;
        let r = form_row_info(ui, lw, "Sensitivity", Some("#hud-sensitivity"), on, |ui| {
            let ends = ["0%, clear ones", "100%, more"];
            marked_slider(ui, &mut pct, 0..=100, 50, ends, |v| format!("{v}%"))
        });
        crate::probe_ui!(ui, r, "hud_sensitivity");
        let r = pictures_tip(
            r,
            "How easily something counts as HUD. Raise it if parts of your HUD get smeared, \
             lower it if scenery stays sharp.",
            SHOTS_SENSITIVITY,
            "#hud-sensitivity",
        );
        look_at(&r, "artifacts", "sensitivity");
        if cx.settings_changed(r).changed() {
            cx.settings.hud_sensitivity = pct as f64 / 100.0;
        }
        let r = check_info(
            ui,
            &mut cx.settings.artifact_guard,
            "Soften unreliable motion",
            "#soften-unreliable-motion",
            true,
        );
        crate::probe_ui!(ui, r, "artifact_guard");
        let r = pictures_tip(
            r,
            "Blurs less where the program is unsure how something moves, instead of smearing \
             it the wrong way.",
            SHOTS_GUARD,
            "#soften-unreliable-motion",
        );
        look_at(&r, "artifacts", "guard");
        cx.settings_changed(r);
        let r = check_info(
            ui,
            &mut cx.settings.linear_light,
            "Blend in linear light",
            "#blend-in-linear-light",
            false,
        );
        crate::probe_ui!(ui, r, "linear_light");
        let r = pictures_tip(
            r,
            "Mixes the pictures like real light: lamps and flashes leave brighter trails.",
            SHOTS_LINEAR,
            "#blend-in-linear-light",
        );
        look_at(&r, "artifacts", "linear");
        cx.settings_changed(r);
        let few = cx.settings.max_samples < 64;
        let r = check_info(
            ui,
            &mut cx.settings.jitter,
            "Dither samples",
            "#dither-samples",
            true,
        );
        crate::probe_ui!(ui, r, "jitter");
        let r = pictures_tip(
            r,
            if few {
                "Turns visible steps in long trails into fine grain that is harder to notice."
            } else {
                "Turns visible steps in long trails into fine grain. At 64 samples there are \
                 hardly any steps anyway."
            },
            SHOTS_DITHER,
            "#dither-samples",
        );
        look_at(&r, "artifacts", "dither");
        cx.settings_changed(r);
    });
}
