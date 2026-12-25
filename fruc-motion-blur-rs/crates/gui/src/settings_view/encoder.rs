//! Encoder tab: codec and constant-quality QP, plus how audio is handled. There is no size
//! target in this program: QP alone decides the quality, and the file is as big as it needs
//! to be.

use super::Cx;
use super::blur::switch;
use crate::picture;
use crate::widgets::{
    Segment, Shots, card, combo, form_row, form_row_info, hint, info_label_width, marked_slider,
    pictures_tip, segmented_fill, tip,
};
use fmb_core::{Codec, Engine, QP_RANGE};

const LABELS: [&str; 3] = ["Codec", "Quality", "Frame rate"];

const SHOTS_QP: &Shots = &[
    ("18 (enlarged)", picture!("file-quality-18")),
    ("40", picture!("file-quality-40")),
];

const FPS_TIP_FLOW: &str = "Clips recorded above this rate are rendered down to it when their rate \
                            is a whole multiple of it (120 -> 60, 240 -> 60): each output frame \
                            is built from every second (fourth) source frame and its motion. \
                            Other clips keep their own rate.";

const FPS_TIP_120: &str = "None of your clips has more than 120 fps, so there is nothing to lower. To \
                           make 120 fps out of 60, turn on \"Double the frame rate\" below: RIFE \
                           then draws the missing frames.";
const FPS_TIP_120_CLASSIC: &str = "None of your clips has more than 120 fps, so there is nothing to \
                                   lower. Flow blur can make 120 fps out of 60 with RIFE.";

const FPS_TIP: &str = "Clips recorded above this rate are rendered down to it; each output frame \
                       then gathers more motion, like a slower camera shutter. Clips at or below \
                       it keep their own rate.";

fn codec_label(c: Codec) -> &'static str {
    match c {
        Codec::H264 => "H.264 - most compatible",
        Codec::Hevc => "H.265 / HEVC - better compression",
        Codec::Av1 => "AV1 - best compression / newer",
    }
}

pub fn show(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let lw = info_label_width(ui, &LABELS);
    card(ui, "Encoder", |ui| {
        form_row(ui, lw, "Codec", true, |ui| {
            // Only what this GPU can encode, once that is known.
            let usable = cx
                .facts
                .capabilities
                .map(|caps| crate::bottom_bar::usable_codecs(caps, cx.settings.engine))
                .unwrap_or_default();
            let items: Vec<(Codec, &str)> = Codec::ALL
                .into_iter()
                .filter(|c| *c == cx.settings.codec || usable.is_empty() || usable.contains(c))
                .map(|c| (c, codec_label(c)))
                .collect();
            let r = combo(ui, "codec", &mut cx.settings.codec, &items);
            let r = tip(r, crate::bottom_bar::codec_tip(cx.settings.codec));
            cx.settings_changed(r);
        });
        hint(
            ui,
            match cx.settings.engine {
                fmb_core::Engine::Fruc => {
                    "Only codecs this GPU can encode are listed. H.264 is safest for video editors."
                }
                fmb_core::Engine::Native => {
                    "Only codecs this GPU's NVENC encoder can make are listed. H.264 is safest for video editors."
                }
            },
        );
        ui.add_space(4.0);
        let mut qp = i64::from(cx.settings.qp);
        let range = i64::from(QP_RANGE.0)..=i64::from(QP_RANGE.1);
        let r = form_row_info(ui, lw, "Quality", Some("#file-quality"), true, |ui| {
            let ends = ["18, best", "40, small file"];
            marked_slider(ui, &mut qp, range, 28, ends, |v| format!("QP {v}"))
        });
        crate::probe_ui!(ui, r, "qp");
        let r = pictures_tip(
            r,
            "Lower keeps more detail and makes a bigger file; higher makes a smaller, blockier \
             one. 28 is the normal setting.",
            SHOTS_QP,
            "#file-quality",
        );
        if cx.settings_changed(r).changed() {
            cx.settings.qp = u32::try_from(qp).unwrap_or(QP_RANGE.0);
        }
        ui.add_space(4.0);
        // Both engines lower the rate of faster clips (fmb_core::output_rate); Flow blur only
        // by a whole factor (120 -> 60, 240 -> 60), otherwise the clip keeps its rate and the
        // Log tab says why.
        let classic = cx.settings.engine == Engine::Fruc;
        // 120 fps out of ordinary clips needs the frames of RIFE.
        let to_120 = cx.facts.fastest > 120.5
            || (!classic && cx.settings.double_fps)
            || cx.settings.output_fps == 120;
        form_row(ui, lw, "Frame rate", true, |ui| {
            // Every OUTPUT_FPS value (120 is for 240 fps clips).
            let items = [
                (0u32, "Source"),
                (120, "120 fps"),
                (60, "60 fps"),
                (30, "30 fps"),
            ]
            .map(|(value, label)| Segment {
                value,
                label,
                tooltip: match (value, classic) {
                    (120, false) if !to_120 => FPS_TIP_120,
                    (120, true) if !to_120 => FPS_TIP_120_CLASSIC,
                    (_, true) => FPS_TIP,
                    _ => FPS_TIP_FLOW,
                },
                enabled: value != 120 || to_120,
            });
            let current = cx.settings.output_fps;
            if let Some(v) = segmented_fill(ui, Some(current), &items)
                && v != current
            {
                cx.settings.output_fps = v;
                cx.mark_settings_changed();
            }
        });
        if !classic {
            super::blur::double_check(ui, cx);
        }
        if cx.settings.output_fps > 0 {
            hint(
                ui,
                if classic {
                    "Clips at or below this rate keep their own rate; the file name and the Blur \
                     plan show the rate written."
                } else {
                    "Flow blur lowers the rate by a whole factor (120 -> 60, 240 -> 60); other \
                     clips keep their own rate. The Blur plan shows the rate written."
                },
            );
        }
    });
    card(ui, "Audio", |ui| {
        let text = "Merge all audio tracks into one";
        let r = switch(ui, &mut cx.settings.merge_audio, text, "#audio");
        crate::probe_ui!(ui, r, "merge_audio");
        cx.settings_changed(tip(
            r,
            "For clips with the game and your voice on separate tracks: most players, Discord and \
             upload sites only play the first one. Leave it off if the first track already has \
             everything, or if you want to edit the tracks yourself.",
        ));
        hint(
            ui,
            if cx.settings.merge_audio {
                "Clips with one track stay as they are."
            } else {
                "Every audio track is kept: AAC, AC-3, E-AC-3 and MP3 are copied, anything else \
                 becomes AAC 320k."
            },
        );
    });
}
