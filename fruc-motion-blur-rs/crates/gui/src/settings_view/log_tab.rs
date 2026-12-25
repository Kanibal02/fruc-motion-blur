//! Log tab: the selected row's ffmpeg command and filter graph, then the queue's log.

use super::{Cx, PanelAction};
use crate::theme;
use crate::widgets::{card, hint, tip};
use egui::{Button, FontId, RichText, TextEdit, Vec2};
use fmb_core::LogLevel;

/// Monospace size of the command and the log: a little under the body text, so a typical
/// ffmpeg line shows more of itself.
const MONO: f32 = theme::SMALL + 0.5;

fn level_color(l: LogLevel) -> egui::Color32 {
    match l {
        LogLevel::Info => theme::c().cell,
        LogLevel::Error => theme::c().error,
        LogLevel::Ffmpeg => theme::c().muted,
        LogLevel::Notice => theme::c().warn,
    }
}

/// A read-only, selectable monospace box.
fn code_box(ui: &mut egui::Ui, id: &str, text: &str, rows: usize) -> egui::Response {
    let mut t = text;
    let r = ui.add(
        TextEdit::multiline(&mut t)
            .id_salt(id)
            .font(FontId::monospace(MONO))
            .desired_rows(rows)
            .desired_width(f32::INFINITY),
    );
    crate::probe_ui!(ui, r, "{id}");
    r
}

pub fn show(ui: &mut egui::Ui, cx: &mut Cx<'_>) {
    card(ui, "Command", |ui| match cx.facts.selected {
        None => {
            hint(
                ui,
                "Select a clip in the queue to see its ffmpeg command and filter graph.",
            );
        }
        Some(job) => {
            let none = (String::new(), String::new(), None, &[][..], false);
            let (command, filter, remux, notes, preview) = if !job.command.is_empty() {
                (
                    job.command.to_string(),
                    job.filter.to_string(),
                    None,
                    &[][..],
                    false,
                )
            } else if let Some(p) = cx.facts.preview {
                (
                    p.command.clone(),
                    p.filter.clone(),
                    p.remux.clone(),
                    &p.notes[..],
                    true,
                )
            } else {
                none
            };
            ui.add(
                egui::Label::new(RichText::new(&*job.name).color(theme::c().text_bright))
                    .truncate(),
            )
            .on_hover_text(job.path.display().to_string());
            // When the output rate is reduced, the queue's Blur plan text ("... -> 60 fps"),
            // so the lower rate is stated and not only buried in the command.
            let reduced = match &job.run {
                Some(run) => run.summary.contains('\u{2192}'),
                None => job
                    .info
                    .as_deref()
                    .is_some_and(|p| fmb_core::output_rate(p, cx.settings) != p.fps),
            };
            if reduced {
                ui.add(
                    egui::Label::new(
                        RichText::new(job.plan_label(cx.settings))
                            .color(theme::c().muted)
                            .size(theme::SMALL),
                    )
                    .truncate(),
                );
            }
            if command.is_empty() || (preview && job.in_run) {
                hint(
                    ui,
                    if job.info.is_none() {
                        "This clip has not been analysed yet."
                    } else if job.in_run {
                        "Waiting in this run: its command appears when it starts."
                    } else {
                        "The command appears once ffmpeg has been found."
                    },
                );
                return;
            }
            // Flow blur runs in-process: its "command" names what the engine reads and writes,
            // and its "filter" is the engine's settings (fmb_core::native_command_text).
            let native = command.starts_with("flow-blur engine: ");
            if preview {
                hint(ui, "What a render with the current settings would run:");
                // The output rate and what the engine will do to this clip (HDR, rotation,
                // interlacing, odd size, audio tracks, a rate it cannot reach).
                for (i, note) in notes.iter().enumerate() {
                    let color = if i == 0 {
                        theme::c().cell
                    } else {
                        theme::c().warn
                    };
                    ui.add(
                        egui::Label::new(RichText::new(note).color(color).size(theme::SMALL))
                            .wrap(),
                    );
                }
            }
            ui.label(
                RichText::new(if native {
                    "Flow blur engine (in-process, no single ffmpeg command)"
                } else {
                    "Command"
                })
                .color(theme::c().muted)
                .size(theme::SMALL),
            );
            code_box(ui, "log_command", &command, 3);
            if !filter.is_empty() {
                ui.label(
                    RichText::new(if native {
                        "Engine settings"
                    } else {
                        "Filter graph"
                    })
                    .color(theme::c().muted)
                    .size(theme::SMALL),
                );
                code_box(ui, "log_filter", &filter, 2);
            }
            if let Some(remux) = &remux {
                ui.label(
                    RichText::new("Remux to MP4")
                        .color(theme::c().muted)
                        .size(theme::SMALL),
                );
                code_box(ui, "log_remux", remux, 2);
            }
            ui.add_space(2.0);
            // for a moment it says that it was done
            let copied = egui::Id::unique("command copied");
            let at = ui.data(|d| d.get_temp::<f64>(copied)).unwrap_or(f64::MIN);
            let since = ui.input(|i| i.time) - at;
            let text = if since < 1.4 {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(200));
                RichText::new("Copied").color(theme::c().done_text)
            } else {
                RichText::new("Copy command")
            };
            let r = ui.add(Button::new(text).min_size(Vec2::new(116.0, 28.0)));
            crate::probe_ui!(ui, r, "copy_command");
            if tip(
                r,
                if native {
                    "Copies what the Flow blur engine reads and writes and its settings, to \
                     report a problem."
                } else {
                    "Copies the whole ffmpeg command line, to run it yourself or report a problem."
                },
            )
            .clicked()
            {
                let text = if native && !filter.is_empty() {
                    format!("{command}\n{filter}")
                } else {
                    command
                };
                let now = ui.input(|i| i.time);
                ui.data_mut(|d| d.insert_temp(copied, now));
                cx.request(PanelAction::CopyCommand(text));
            }
        }
    });

    // Fill what is left of the panel, but never shrink to a sliver. What follows the log view
    // (the button row, the card's margins, the space after it) is measured: `slack` is
    // corrected each frame by what was left over, so the card ends at the panel's bottom.
    let slack_id = egui::Id::unique("log view slack");
    let slack: f32 = ui.ctx().data(|d| d.get_temp(slack_id)).unwrap_or(64.0);
    let mut grown = false;
    card(ui, "Log", |ui| {
        let log = cx.facts.log;
        let newest = log.back().map_or(0, |l| l.seq);
        let id = egui::Id::unique("log newest");
        let fresh = 1.0 - crate::fx::changed(ui.ctx(), id, newest, 0.45);
        let row_h = ui.fonts_mut(|f| f.row_height(&FontId::monospace(MONO)));
        let height = (ui.available_height() - slack).max(160.0);
        grown = height > 160.0;
        let area = egui::ScrollArea::both()
            .id_salt("render log")
            .auto_shrink([false, false])
            .max_height(height)
            .min_scrolled_height(height)
            // Follows new lines until the user scrolls up; scrolling back down follows again.
            .stick_to_bottom(true)
            .show_rows(ui, row_h, log.len().max(1), |ui, range| {
                if log.is_empty() {
                    ui.label(
                        RichText::new("Nothing logged yet.")
                            .font(FontId::monospace(MONO))
                            .color(theme::c().faint),
                    );
                    return;
                }
                for line in log.range(range) {
                    ui.add(
                        egui::Label::new(
                            RichText::new(&*line.text)
                                .font(FontId::monospace(MONO))
                                .color(if line.seq == newest {
                                    crate::fx::mix(
                                        level_color(line.level),
                                        theme::c().accent_text,
                                        fresh,
                                    )
                                } else {
                                    level_color(line.level)
                                }),
                        )
                        .extend(),
                    );
                }
            });
        crate::probe!(ui.ctx(), area.inner_rect, "log_view");
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let r = ui.add(Button::new("Open log folder").min_size(Vec2::new(0.0, 28.0)));
            crate::probe_ui!(ui, r, "open_log_folder");
            if tip(
                r,
                "Opens the folder with the render log: render.log, and render.old.log with \
                 what came before it grew past 5 MB.",
            )
            .clicked()
            {
                cx.request(PanelAction::OpenLogFolder);
            }
            let n = log.len();
            hint(ui, &format!("{n} line{}", if n == 1 { "" } else { "s" }));
        });
    });
    // Left over below the card (the scroll frame's margin is already outside this `ui`); a
    // point is kept free against rounding, or the panel could scroll by a fraction.
    let left = ui.available_height() - 1.0;
    // Room left: shrink the slack. Too tall: grow it, but only while the view can still
    // get shorter (at its 160 pt floor the panel scrolls instead).
    if left > 0.5 || (left < -0.5 && grown) {
        let new_slack = (slack - left).clamp(0.0, 400.0);
        if (new_slack - slack).abs() > 0.5 {
            ui.ctx().data_mut(|d| d.insert_temp(slack_id, new_slack));
            ui.ctx()
                .request_discard("the log view's height was measured");
        }
    }
}
