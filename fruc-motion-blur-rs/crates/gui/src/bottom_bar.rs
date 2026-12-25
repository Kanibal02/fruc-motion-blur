//! The bar under the queue: overall progress, status text, the quick codec picker (the same
//! value as the Encoder tab), Skip, Stop and Render.

use crate::theme;
use crate::widgets::{Segment, icon_button, primary_button, segmented, thin_bar, trailing_row};
use egui::RichText;
use fmb_core::{Capabilities, Codec, Engine};

const H264_TIP: &str = "H.264 - most compatible: every player, browser, phone and video editor.";
const HEVC_TIP: &str = "H.265 / HEVC - better compression: smaller files at the same QP.\n\
                        Plays on most PCs and phones from the last ten years.";
const AV1_TIP: &str = "AV1 - best compression, newest format.\n\
                       Needs a recent GPU to encode, and older players may not play it.";
const UNSUPPORTED_TIP: &str = "This GPU can't encode this codec with the Classic engine.";
const UNSUPPORTED_NVENC_TIP: &str = "This GPU's NVENC encoder can't make this codec.";
pub const SKIP_TIP: &str = "Ends the clip being rendered, keeps what was rendered so far and \
                            continues with the next one.";
pub const STOP_TIP: &str = "Ends the active clips and leaves the rest waiting.";

/// The codec tooltip texts, also used by the Encoder tab.
pub fn codec_tip(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => H264_TIP,
        Codec::Hevc => HEVC_TIP,
        Codec::Av1 => AV1_TIP,
    }
}

/// The codecs the chosen engine can encode here: Classic encodes through ffmpeg's Vulkan
/// encoders, Flow blur through NVENC. Empty means "not known" (every codec allowed).
pub fn usable_codecs(caps: &Capabilities, engine: Engine) -> &[Codec] {
    match engine {
        Engine::Fruc => &caps.codecs,
        Engine::Native => &caps.nvenc,
    }
}

/// The tooltip of a codec the engine's encoder can't make.
pub fn unsupported_tip(engine: Engine) -> &'static str {
    match engine {
        Engine::Fruc => UNSUPPORTED_TIP,
        Engine::Native => UNSUPPORTED_NVENC_TIP,
    }
}

pub struct BottomBar<'a> {
    pub status: &'a str,
    /// While clips are rendered: what stands before the speed, the speed, and what is left.
    pub line: Option<&'a RunLine>,
    pub overall: f32,
    pub running: bool,
    /// Render was pressed and the run is being started.
    pub starting: bool,
    pub codec: Codec,
    /// Codecs this PC can render; `None` until detection finished (all allowed meanwhile).
    pub codecs: Option<&'a [Codec]>,
    /// The engine the codecs are for (it names the encoder in the tooltip).
    pub engine: Engine,
    /// Why Render can't be used right now (ffmpeg missing, GPU check running, engine not
    /// usable); `None` when it can.
    pub blocked: Option<&'a str>,
}

pub struct RunLine {
    pub head: String,
    pub pace: crate::meter::Pace,
    pub left: Option<String>,
}

/// The run's line: the speed in it can be clicked (see [`crate::meter`]).
fn run_line(ui: &mut egui::Ui, line: &RunLine, color: egui::Color32) {
    let size = egui::vec2(ui.available_width(), ui.available_height().max(20.0));
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let font = egui::FontId::proportional(theme::BODY);
    let p = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
    let y = rect.center().y;
    let text = |x: f32, t: String| {
        let g = p.layout_no_wrap(t, font.clone(), color);
        let w = g.size().x;
        p.galley(egui::pos2(x, y - g.size().y / 2.0), g, color);
        x + w
    };
    let x = text(rect.left(), format!("{} \u{b7} ", line.head));
    let id = egui::Id::unique("run line");
    let at = egui::pos2(x, y);
    let w = crate::meter::show(ui, id, at, &font, color, &|m| line.pace.long(m));
    if let Some(left) = &line.left {
        text(x + w, format!(" \u{b7} {left}"));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomAction {
    Render,
    Skip,
    Stop,
    PickCodec(Codec),
}

pub fn show(ui: &mut egui::Ui, bar: &BottomBar<'_>) -> Option<BottomAction> {
    let mut action = None;
    ui.add_space(8.0);
    thin_bar(ui, bar.overall, bar.running);
    ui.add_space(8.0);
    // The status takes whatever the buttons leave, from the left edge, cut off if too long.
    let status = |ui: &mut egui::Ui| {
        // A new message comes in from below, bright; numbers that count are no new message.
        let words: String = match bar.line {
            Some(_) => "run".into(),
            None => bar.status.chars().filter(|c| !c.is_ascii_digit()).collect(),
        };
        let id = ui.scope_id().with("status");
        let t = crate::fx::changed(ui.ctx(), id, words, 0.3);
        let bright = crate::fx::changed(ui.ctx(), id.with("bright"), bar.running, 0.8);
        let l = theme::c();
        let color = crate::fx::mix(l.text_bright, l.muted, t.min(bright));
        crate::fx::slide(ui, t, egui::vec2(0.0, 8.0), |ui| {
            if let Some(line) = bar.line {
                run_line(ui, line, color);
                return;
            }
            ui.add(egui::Label::new(RichText::new(bar.status).color(color)).truncate())
                .on_hover_text(bar.status);
        });
    };
    trailing_row(ui, "bottom bar", status, |ui| {
        ui.add_space(4.0);
        let items = Codec::ALL.map(|value| {
            let enabled = bar.codecs.is_none_or(|list| list.contains(&value));
            Segment {
                value,
                label: match value {
                    Codec::H264 => "H.264",
                    Codec::Hevc => "H.265",
                    Codec::Av1 => "AV1",
                },
                tooltip: if enabled {
                    codec_tip(value)
                } else {
                    unsupported_tip(bar.engine)
                },
                enabled,
            }
        });
        if let Some(c) = segmented(ui, Some(bar.codec), &items) {
            action = Some(BottomAction::PickCodec(c));
        }
        ui.add_space(8.0);
        let live = ui.scope_id().with("live");
        let live = crate::fx::fade(ui.ctx(), live, bar.running, 0.2);
        let r = ui
            .scope(|ui| {
                crate::widgets::enabled_ui(ui, live, bar.running, |ui| {
                    ui.spacing_mut().button_padding.x = 16.0;
                    icon_button(ui, theme::icons::SKIP, "Skip", false)
                })
            })
            .inner
            .inner
            .on_hover_text(SKIP_TIP)
            .on_disabled_hover_text(SKIP_TIP);
        crate::probe_ui!(ui, r, "btn:Skip");
        if r.clicked() {
            action = Some(BottomAction::Skip);
        }
        let r = ui
            .scope(|ui| {
                crate::widgets::enabled_ui(ui, live, bar.running, |ui| {
                    ui.spacing_mut().button_padding.x = 16.0;
                    icon_button(ui, theme::icons::STOP, "Stop", false)
                })
            })
            .inner
            .inner
            .on_hover_text(STOP_TIP)
            .on_disabled_hover_text(STOP_TIP);
        crate::probe_ui!(ui, r, "btn:Stop");
        if r.clicked() {
            action = Some(BottomAction::Stop);
        }
        let enabled = !bar.running && !bar.starting && bar.blocked.is_none();
        let tip = match bar.blocked {
            Some(why) if !bar.running => format!("Can't render: {why}"),
            _ => "Render every ready clip (Ctrl+Enter)".to_owned(),
        };
        let r = primary_button(ui, "Render", enabled)
            .on_hover_text(&tip)
            .on_disabled_hover_text(&tip);
        crate::probe_ui!(ui, r, "btn:Render");
        if r.clicked() {
            action = Some(BottomAction::Render);
        }
    });
    ui.add_space(6.0);
    action
}
