//! Output tab: where files go, performance, what happens when a run finishes, and the
//! update checker.

use super::{Cx, OutputBrowse, PanelAction};
use crate::persist::keys;
use crate::widgets::{
    card, check, check_enabled, form_row, hint, label_width, spin_i64, text_field, tip,
};
use egui::{Button, Vec2};
use fmb_core::PARALLEL_RANGE;

const LABELS: [&str; 2] = ["Folder", "Parallel renders"];

const BROWSE_WIDTH: f32 = 76.0;

pub fn show(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    let lw = label_width(ui, &LABELS);
    card(ui, "Files", |ui| {
        let mut same = cx.settings.output_same_as_source;
        let r = check(ui, &mut same, "Save next to the source");
        crate::probe_ui!(ui, r, "same_dir");
        let r = tip(
            r,
            "Writes each result into the folder of its source clip. Untick it to collect every \
             result in one folder.",
        );
        if r.changed() {
            cx.settings.output_same_as_source = same;
            cx.mark_settings_changed();
            // Unticked with no folder: ask for one (cancelling ticks the box again).
            if !same && cx.settings.output_directory.trim().is_empty() {
                cx.state.browsing = true;
                cx.request(PanelAction::BrowseOutput(OutputBrowse::SameDirUnticked));
            }
        }
        let folder_enabled = !cx.settings.output_same_as_source;
        form_row(ui, lw, "Folder", folder_enabled, |ui| {
            let h = ui.spacing().interact_size.y;
            let room = ui.available_width() - BROWSE_WIDTH - ui.spacing().item_spacing.x;
            ui.allocate_ui(Vec2::new(room.max(80.0), h), |ui| {
                let r = text_field(ui, "output_dir", &mut cx.settings.output_directory);
                let r = tip(r, "The folder every result is written to. It is created when a run starts if it doesn't exist.");
                cx.settings_changed(r);
            });
            let browsing = cx.state.browsing;
            let r = ui.add_enabled(
                !browsing,
                Button::new("Browse").min_size(Vec2::new(BROWSE_WIDTH, h)),
            );
            crate::probe_ui!(ui, r, "browse_output");
            if tip(r, "Choose the output folder.").clicked() {
                cx.state.browsing = true;
                cx.request(PanelAction::BrowseOutput(OutputBrowse::Button));
            }
        });
        let r = check(ui, &mut cx.settings.auto_mp4, "Remux to MP4 when done");
        crate::probe_ui!(ui, r, "auto_mp4");
        let r = tip(
            r,
            "Rendering writes a .ts (H.264, H.265) or .mkv (AV1) file, which survives a crash. \
             When it is done it is copied into an .mp4, without re-encoding, which every \
             editor and player opens.",
        );
        cx.settings_changed(r);
        let remux = cx.settings.auto_mp4;
        let r = check_enabled(
            ui,
            remux,
            &mut cx.settings.keep_intermediate,
            "Keep the .ts / .mkv intermediate",
        );
        crate::probe_ui!(ui, r, "keep_intermediate");
        let r = tip(
            r,
            if remux {
                "Keeps the rendered .ts / .mkv next to the .mp4 instead of deleting it."
            } else {
                "Without the MP4 remux the .ts / .mkv is the result, so it is always kept."
            },
        );
        cx.settings_changed(r);
    });

    card(ui, "Performance", |ui| {
        form_row(ui, lw, "Parallel renders", true, |ui| {
            let mut n = i64::from(cx.settings.parallel_jobs);
            let r = spin_i64(
                ui,
                &mut n,
                i64::from(PARALLEL_RANGE.0)..=i64::from(PARALLEL_RANGE.1),
                1,
                "",
            );
            crate::probe_ui!(ui, r, "parallel_jobs");
            let r = tip(
                r,
                "Clips rendered at the same time. 1 is safest; higher values share the GPU, \
                 its memory and the disk, so each clip renders slower and a big clip can run \
                 out of video memory.",
            );
            if cx.settings_changed(r).changed() {
                cx.settings.parallel_jobs = u32::try_from(n).unwrap_or(1);
            }
        });
        hint(
            ui,
            "1 = safest \u{b7} higher values share GPU, VRAM, and disk",
        );
        ui.add_space(4.0);
        let r = check(
            ui,
            &mut cx.settings.low_priority,
            "Run ffmpeg at low priority (keeps the PC responsive)",
        );
        crate::probe_ui!(ui, r, "low_priority");
        let r = tip(
            r,
            "Starts ffmpeg below normal priority, so games and other programs stay smooth \
             while it renders. Renders take about as long when the PC is otherwise idle.",
        );
        cx.settings_changed(r);
    });

    card(ui, "When finished", |ui| {
        for (key, default, text, help) in [
            (
                keys::PLAY_SOUND,
                true,
                "Play a sound",
                "Plays the Windows notification sound when a run has finished.",
            ),
            (
                keys::OPEN_FOLDER,
                false,
                "Open the output folder",
                "Shows the first finished file in Explorer when a run has finished.",
            ),
        ] {
            let mut on = cx.ui_state.bool(key, default);
            let r = check(ui, &mut on, text);
            crate::probe_ui!(ui, r, "{key}");
            let r = tip(r, help);
            if r.changed() {
                cx.ui_state.set_bool(key, on);
            }
            cx.ui_changed(r);
        }
    });

    card(ui, "Updates", |ui| {
        if cx.updates.card(ui, cx.ui_state) {
            cx.mark_ui_changed();
        }
    });
}
