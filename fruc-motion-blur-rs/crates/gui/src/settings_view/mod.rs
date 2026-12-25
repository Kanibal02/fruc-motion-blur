//! The right-hand settings panel: a tab strip and one function per tab.
//!
//! Pattern for every tab:
//! - a tab is `fn show(ui: &mut egui::Ui, cx: &mut Cx<'_>)`;
//! - controls bind straight to `cx.settings` (or `cx.ui_state` for GUI-only preferences)
//!   through the helpers in `crate::widgets` and report edits with
//!   `cx.settings_changed(resp)` / `cx.ui_changed(resp)`; the app then hands the settings to
//!   the queue 120 ms and saves 800 ms after the last edit (debounced in `App`);
//! - visibility rules are evaluated inline from the current settings every frame; rows the
//!   current engine does not use are simply not drawn, rows that do not apply are disabled;
//! - layout: `card(title)` groups; `form_row(label_w, label, enabled, ..)` rows whose label
//!   column (`label_width` over all labels of the tab) lines the controls up; `hint(text)`
//!   for grey notes; `tip(resp, text)` for tooltips;
//! - every control is recorded with `probe_ui!` so the self-test can find and check it.

mod blur;
mod encoder;
mod flow;
mod log_tab;
mod output;

use crate::persist::UiState;
use crate::updates::Updates;
use fmb_core::{Capabilities, Settings};
use fmb_queue::{JobView, LogLine};
use std::collections::VecDeque;
use std::path::PathBuf;

#[cfg(feature = "selftest")]
pub use blur::active_preset;
#[cfg(test)]
pub use blur::preset_pictures;

pub const TABS: [&str; 5] = ["Blur", "Flow", "Encoder", "Output", "Log"];

/// What a render of the selected clip with the current settings would run (`fmb --dry-run`).
#[derive(Debug, Clone, PartialEq)]
pub struct CommandPreview {
    /// Classic: the ffmpeg command line; Flow blur: what the engine reads and writes.
    pub command: String,
    /// Classic: the filter graph; Flow blur: the engine's settings.
    pub filter: String,
    /// The remux to MP4 as it will run (rotation, audio maps); `None` without the remux.
    pub remux: Option<String>,
    /// The output frame rate, then what the engine does to an unusual input.
    pub notes: Vec<String>,
}

/// Read-only facts the tabs show or decide enable rules from.
pub struct Facts<'a> {
    /// What ffmpeg and the GPU can do; `None` until detection finished.
    pub capabilities: Option<&'a Capabilities>,
    /// The flow-blur engine: `None` when it is not in this build, otherwise whether it can
    /// run on the chosen device (or why not).
    pub native: Option<&'a Result<(), String>>,
    /// ffmpeg and ffprobe were found; `None` while the start-up check runs.
    pub ffmpeg_found: Option<bool>,
    /// Frame rate of the fastest clip in the list.
    pub fastest: f64,
    /// A run is active or being started.
    pub running: bool,
    /// The row the Log tab describes (the first selected one).
    pub selected: Option<&'a JobView>,
    /// For a probed row that has not run yet: what a render with the current settings would
    /// run.
    pub preview: Option<&'a CommandPreview>,
    /// The queue's log, oldest first.
    pub log: &'a VecDeque<LogLine>,
}

/// What the tabs work on, plus what they changed this frame.
pub struct Cx<'a> {
    pub settings: &'a mut Settings,
    pub ui_state: &'a mut UiState,
    pub facts: &'a Facts<'a>,
    pub state: &'a mut PanelState,
    /// The update checker (the Output tab's "Updates" card).
    pub updates: &'a mut Updates,
    changed: Changes,
}

/// Why the output-folder dialog was opened; decides what a cancel means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputBrowse {
    /// The "Browse" button: cancelling changes nothing.
    Button,
    /// "Save next to the source" was unticked with no folder set: cancelling ticks it again.
    SameDirUnticked,
}

/// Something the panel asks the app to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PanelAction {
    /// Open the output-folder dialog (without blocking); the answer goes to
    /// [`SettingsView::output_dir_picked`].
    BrowseOutput(OutputBrowse),
    CopyCommand(String),
    OpenLogFolder,
}

/// Edits made in the settings panel during one frame.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Changes {
    /// A `Settings` field changed: hand it to the queue and save.
    pub settings: bool,
    /// Only GUI preferences (the settings.json "ui" map) changed: save.
    pub ui: bool,
    pub action: Option<PanelAction>,
}

impl Cx<'_> {
    /// Records a settings edit if the widget reported a change; returns the response.
    pub fn settings_changed(&mut self, r: egui::Response) -> egui::Response {
        self.changed.settings |= r.changed();
        r
    }

    /// Records an edit of a GUI-only preference.
    pub fn ui_changed(&mut self, r: egui::Response) -> egui::Response {
        self.changed.ui |= r.changed();
        r
    }

    /// For edits made without a widget response (segmented controls, chips).
    pub fn mark_settings_changed(&mut self) {
        self.changed.settings = true;
    }

    /// For GUI preference edits made without a widget response.
    pub fn mark_ui_changed(&mut self) {
        self.changed.ui = true;
    }

    pub fn request(&mut self, a: PanelAction) {
        self.changed.action = Some(a);
    }
}

/// Panel state that is not a setting.
#[derive(Debug, Default)]
pub struct PanelState {
    /// The output-folder dialog is open (the Browse button waits for it).
    pub browsing: bool,
}

pub struct SettingsView {
    pub tab: usize,
    pub state: PanelState,
}

impl SettingsView {
    pub fn new(tab: usize) -> Self {
        Self {
            tab: tab.min(TABS.len() - 1),
            state: PanelState::default(),
        }
    }

    /// The output-folder dialog closed: `chosen` is the folder, `None` when cancelled.
    /// Returns whether `settings` changed.
    pub fn output_dir_picked(
        &mut self,
        settings: &mut Settings,
        why: OutputBrowse,
        chosen: Option<PathBuf>,
    ) -> bool {
        self.state.browsing = false;
        match chosen {
            Some(dir) => {
                let dir = dir.to_string_lossy().into_owned();
                let changed = settings.output_directory != dir || settings.output_same_as_source;
                settings.output_directory = dir;
                settings.output_same_as_source = false;
                changed
            }
            None => {
                if why == OutputBrowse::SameDirUnticked
                    && settings.output_directory.trim().is_empty()
                {
                    settings.output_same_as_source = true;
                    return true;
                }
                false
            }
        }
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        ui_state: &mut UiState,
        facts: &Facts<'_>,
        updates: &mut Updates,
    ) -> Changes {
        let before = self.tab;
        let tabs = crate::widgets::tab_strip(ui, &mut self.tab, &TABS);
        for (i, r) in tabs.iter().enumerate() {
            crate::probe!(ui.ctx(), r.rect, "tab{i}");
        }
        ui.separator();
        let mut cx = Cx {
            settings,
            ui_state,
            facts,
            state: &mut self.state,
            updates,
            changed: Changes::default(),
        };
        if self.tab != before {
            cx.ui_state.set_settings_tab(self.tab);
            cx.changed.ui = true;
        }
        // The new tab comes from the side it lies on.
        let ctx = ui.ctx().clone();
        let id = egui::Id::unique("tab change");
        if self.tab != before {
            let from = if self.tab > before { 1.0f32 } else { -1.0 };
            ctx.data_mut(|d| {
                let n = d.get_temp::<(u32, f32)>(id).map_or(0, |x| x.0);
                d.insert_temp(id, (n + 1, from));
            });
        }
        let (n, from) = ctx
            .data(|d| d.get_temp::<(u32, f32)>(id))
            .unwrap_or((0, 0.0));
        let t = if n == 0 {
            1.0
        } else {
            crate::fx::appear(&ctx, id.with(n), 0.0, 0.22)
        };
        crate::widgets::set_tip_edge(ui);
        #[cfg(feature = "selftest")]
        let room = ui.available_width();
        let area = egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .id_salt(("settings tab", self.tab))
            .show(ui, |ui| {
                // Room for the floating scroll bar, so it never covers the cards' edge.
                egui::Frame::new()
                    .inner_margin(egui::Margin {
                        left: 0,
                        right: 10,
                        top: 6,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        ui.multiply_opacity(t);
                        let by = egui::vec2(26.0 * from * (1.0 - t), 0.0);
                        let by = egui::emath::TSTransform::from_translation(by);
                        ui.with_visual_transform(by, |ui| match self.tab {
                            0 => blur::show(ui, &mut cx),
                            1 => flow::show(ui, &mut cx),
                            2 => encoder::show(ui, &mut cx),
                            3 => output::show(ui, &mut cx),
                            _ => log_tab::show(ui, &mut cx),
                        });
                    });
            });
        crate::probe!(ui.ctx(), area.inner_rect, "settings_area");
        #[cfg(feature = "selftest")]
        if area.content_size.x > room + 0.5 {
            let (tab, need) = (self.tab, area.content_size.x);
            crate::selftest::fail(&format!("tab {tab} needs {need} but has {room}"));
        }
        cx.changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_folder_dialog_answers() {
        let mut s = Settings::default();
        let mut view = SettingsView::new(0);
        assert!(s.output_same_as_source);

        // Unticking with no folder opened the dialog; cancelling ticks the box again.
        s.output_same_as_source = false;
        assert!(view.output_dir_picked(&mut s, OutputBrowse::SameDirUnticked, None));
        assert!(s.output_same_as_source);

        // A chosen folder is stored and unticks the box.
        let dir = PathBuf::from(r"D:\Clips\blurred");
        assert!(view.output_dir_picked(&mut s, OutputBrowse::Button, Some(dir.clone())));
        assert_eq!(s.output_directory, r"D:\Clips\blurred");
        assert!(!s.output_same_as_source);
        assert!(!view.output_dir_picked(&mut s, OutputBrowse::Button, Some(dir)));

        // "Browse" cancelled: nothing changes.
        assert!(!view.output_dir_picked(&mut s, OutputBrowse::Button, None));
        assert_eq!(s.output_directory, r"D:\Clips\blurred");
        assert!(!s.output_same_as_source);
        assert!(SettingsView::new(99).tab < TABS.len());
    }

    #[test]
    fn presets_match_only_their_exact_values() {
        let mut s = Settings::default();
        assert_eq!(blur::active_preset(&s), "Clean");
        s.multiplier = 6;
        assert_eq!(blur::active_preset(&s), "Smooth");
        s.blur_amount = 1.1;
        assert_eq!(blur::active_preset(&s), "Custom");
        s.engine = fmb_core::Engine::Native;
        s.blur_amount = 1.0;
        assert_eq!(blur::active_preset(&s), "Short");
        s.blur_amount = 2.0;
        assert_eq!(blur::active_preset(&s), "Custom");
        s.max_samples = 48;
        assert_eq!(blur::active_preset(&s), "Long");
        s.weighting = fmb_core::Weighting::Tent;
        assert_eq!(blur::active_preset(&s), "Custom");
    }
}
