//! Flow tab: optical-flow quality and grid, and the GPU card (device and what ffmpeg and the
//! GPU can do).

use super::Cx;
use crate::picture;
use crate::theme;
use crate::widgets::{
    Segment, Shots, card, form_row, form_row_info, hint, info_label_width, segmented_marked,
    spin_i64, tip,
};
use egui::RichText;
use fmb_core::{DEVICE_RANGE, Engine, FlowQuality, GRIDS};

const LABELS: [&str; 3] = ["Quality", "Grid", "Device"];

const SHOTS_SEARCH: &Shots = &[
    ("Fast", picture!("motion-fast")),
    ("Slow", picture!("motion-slow")),
];
const SHOTS_GRID: &Shots = &[("1", picture!("grid-1")), ("4", picture!("grid-4"))];

pub fn show(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let lw = info_label_width(ui, &LABELS);
    // the presets' motion search
    let preset = match cx.settings.engine {
        Engine::Fruc => FlowQuality::Fast,
        Engine::Native => FlowQuality::Medium,
    };
    card(ui, "Optical flow", |ui| {
        form_row_info(ui, lw, "Quality", Some("#motion-search"), true, |ui| {
            let items = FlowQuality::ALL.map(|q| Segment {
                value: q,
                label: q.label(),
                tooltip: match q {
                    FlowQuality::Fast => "The quickest motion search. Good for most gameplay.",
                    FlowQuality::Medium => {
                        "A more thorough motion search: fewer wobbly edges, \
                                            somewhat slower."
                    }
                    FlowQuality::Slow => {
                        "The best matching, for fine detail and fast camera \
                                          turns; the slowest."
                    }
                },
                enabled: true,
            });
            if let Some(q) = segmented_marked(
                ui,
                cx.settings.flow_quality,
                preset,
                &items,
                SHOTS_SEARCH,
                "#motion-search",
            ) && q != cx.settings.flow_quality
            {
                cx.settings.flow_quality = q;
                cx.mark_settings_changed();
            }
        });
        form_row_info(ui, lw, "Grid", Some("#motion-grid"), true, |ui| {
            let items = GRIDS.map(|g| Segment {
                value: g,
                label: match g {
                    1 => "1",
                    2 => "2",
                    _ => "4",
                },
                tooltip: match g {
                    1 => {
                        "One motion vector per pixel block of the smallest size: the finest \
                          detail, the slowest."
                    }
                    2 => "A middle ground between detail and speed.",
                    _ => {
                        "Coarser motion blocks: the fastest, with slightly blockier motion on \
                          small moving objects."
                    }
                },
                enabled: true,
            });
            if let Some(g) =
                segmented_marked(ui, cx.settings.grid, 4, &items, SHOTS_GRID, "#motion-grid")
                && g != cx.settings.grid
            {
                cx.settings.grid = g;
                cx.mark_settings_changed();
            }
        });
        hint(ui, "Fast = quickest; Slow = best matching");
        hint(ui, "Grid 1 = finest detail; 4 = faster/coarser");
    });

    card(ui, "GPU", |ui| {
        let running = cx.facts.running;
        form_row(ui, lw, "Device", !running, |ui| {
            let mut dev = i64::from(cx.settings.device_index);
            let r = spin_i64(
                ui,
                &mut dev,
                i64::from(DEVICE_RANGE.0)..=i64::from(DEVICE_RANGE.1),
                1,
                "",
            );
            crate::probe_ui!(ui, r, "device_index");
            let r = tip(r, device_tooltip(running, cx.settings.engine));
            if cx.settings_changed(r).changed() {
                cx.settings.device_index = u32::try_from(dev).unwrap_or(0);
            }
        });
        for (text, color) in status_lines(cx) {
            let id = ui.next_auto_id().with("line");
            let t = crate::fx::changed(ui.ctx(), id, &text, 0.3);
            let color = crate::fx::mix(theme::c().text_bright, color, t);
            let text = RichText::new(text).color(color.gamma_multiply(0.3 + 0.7 * t));
            ui.add(egui::Label::new(text.size(theme::SMALL)).wrap());
        }
    });
}

/// The Device row's tooltip. Device 0 means different things to the engines (the CLI's
/// `--device` help and DESIGN.md say the same).
fn device_tooltip(running: bool, engine: Engine) -> &'static str {
    match (running, engine) {
        (true, _) => "The GPU can't be changed while rendering.",
        (false, Engine::Fruc) => {
            "Which Vulkan GPU renders, counted from 0 (0 = the first device). For Flow blur, \
             0 instead means the first capable NVIDIA GPU, picked automatically. Only change \
             it on a PC with more than one GPU; the app checks the new device straight away."
        }
        (false, Engine::Native) => {
            "0 = automatic: Flow blur picks the first NVIDIA GPU with hardware optical flow. \
             1 to 15 forces that Vulkan device (counted from 0, as for Classic). Only change it \
             on a PC with more than one GPU; the app checks the new device straight away."
        }
    }
}

/// What the GPU card says about ffmpeg, the device and the chosen engine.
fn status_lines(cx: &Cx<'_>) -> Vec<(String, egui::Color32)> {
    let mut out = Vec::new();
    if cx.facts.ffmpeg_found == Some(false) {
        out.push((
            "FFmpeg was not found in ffmpeg/bin or PATH".to_owned(),
            theme::c().warn,
        ));
        return out;
    }
    match cx.facts.capabilities {
        None => out.push((
            "Checking ffmpeg and the GPU...".to_owned(),
            theme::c().muted,
        )),
        Some(c) => {
            if c.ready() {
                out.push((
                    "Vulkan ready \u{b7} fruc_vulkan \u{b7} libplacebo".to_owned(),
                    theme::c().done_text,
                ));
            } else {
                let missing = c.missing();
                let list = if missing.is_empty() {
                    "frame mixer".to_owned()
                } else {
                    missing.join(", ")
                };
                out.push((format!("Missing: {list}"), theme::c().warn));
            }
            // The encoders of the chosen engine: Vulkan for Classic (NVENC for its AV1),
            // NVENC for Flow blur.
            let usable = crate::bottom_bar::usable_codecs(c, cx.settings.engine);
            if !usable.is_empty() {
                let text = match cx.settings.engine {
                    Engine::Fruc => {
                        let list = usable
                            .iter()
                            .map(|c| {
                                if c.classic_downloads() {
                                    format!("{} (NVENC)", c.label())
                                } else {
                                    c.label().to_owned()
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("Encoders: {list}")
                    }
                    Engine::Native => {
                        let list = usable.iter().map(|c| c.label()).collect::<Vec<_>>();
                        format!("NVENC encoders: {}", list.join(", "))
                    }
                };
                out.push((text, theme::c().muted));
            }
            if !c.version.is_empty() {
                out.push((c.version.clone(), theme::c().muted));
            }
        }
    }
    if cx.settings.engine == Engine::Native {
        let (text, color) = match cx.facts.native {
            None => (
                "Flow blur: not available in this build".to_owned(),
                theme::c().warn,
            ),
            Some(Ok(())) if cx.settings.device_index == 0 => (
                "Flow blur: ready (GPU picked automatically)".to_owned(),
                theme::c().done_text,
            ),
            Some(Ok(())) => ("Flow blur: ready".to_owned(), theme::c().done_text),
            Some(Err(e)) => (
                format!("Flow blur: {}", crate::gpu_box::title(e)),
                theme::c().warn,
            ),
        };
        out.push((text, color));
    }
    out
}
