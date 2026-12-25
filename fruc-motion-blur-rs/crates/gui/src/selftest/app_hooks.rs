//! The self-test's side inside the app: conditions, commands and checks that need the
//! app's state. A child module of `app`, so it can read the app's private fields.

use super::App;
use crate::backend::Backend;
use crate::selftest::{Cmd, Cond};
use fmb_queue::JobStatus;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Mutex;

/// The command-line render marker the `update` script holds (`Cmd::HoldCliRender`).
static CLI_MARKER: Mutex<Option<fmb_core::NamedMutex>> = Mutex::new(None);
/// The installer `Cmd::CorruptUpdateDownload` changed.
static CORRUPTED: Mutex<Option<PathBuf>> = Mutex::new(None);

impl App {
    pub(super) fn selftest_step(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        let Some(mut st) = self.selftest.take() else {
            return;
        };
        let rows = &self.rows;
        let running = self.running;
        let can_render = self.render_block().is_none() && !self.busy();
        let update_idle = !self.updates.checking();
        let update_stage = self.updates.stage_name();
        let cond = |c: Cond| match c {
            Cond::AllReady => !rows.is_empty() && rows.iter().all(|j| j.status == JobStatus::Ready),
            Cond::AnyRendering => rows.iter().any(|j| j.status == JobStatus::Rendering),
            Cond::MidRender => rows
                .iter()
                .any(|j| j.status == JobStatus::Rendering && j.progress >= 0.2),
            Cond::Running => running,
            Cond::NotRunning => !running,
            Cond::CanRender => can_render,
            Cond::UpdateIdle => update_idle,
            Cond::UpdateStage(name) => update_stage == name,
        };
        let cmds = st.inject(ctx, raw, &cond);
        self.selftest = Some(st);
        for c in cmds {
            match c {
                Cmd::LoadFake(n) => {
                    if let Backend::Fake(f) = &self.backend {
                        f.load(n);
                    }
                }
                Cmd::LoadMixed(n) => {
                    if let Backend::Fake(f) = &self.backend {
                        f.load_mixed(n);
                    }
                }
                Cmd::LoadPhoto => {
                    if let Backend::Fake(f) = &self.backend {
                        f.load_photo();
                    }
                }
                Cmd::FinishMixed => {
                    if let Backend::Fake(f) = &self.backend {
                        f.finish_mixed();
                    }
                }
                Cmd::AddFiles => {
                    let files: Vec<PathBuf> = std::env::var("FMB_SELFTEST_FILES")
                        .unwrap_or_default()
                        .split(';')
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from)
                        .collect();
                    self.add_paths(files);
                }
                Cmd::Log(name) => self.log_state(name),
                Cmd::Shot(name) => log::info!("SHOT {name}"),
                Cmd::RequestClose => self.close_requested = true,
                Cmd::Fail(m) => crate::selftest::fail(&m),
                Cmd::Expect(key, want, equal) => self.check(self.expect(key, want, equal)),
                Cmd::CheckSaved => self.check(self.check_saved()),
                Cmd::Resize(w, h) => {
                    log::info!("selftest: window inner size {w} x {h}");
                    // never past the test monitor, whatever the scale
                    let k = ctx.pixels_per_point();
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                        f32::from(w).min(2250.0 / k),
                        f32::from(h).min(1200.0 / k),
                    )));
                }
                Cmd::ExpectAllDone => self.check(self.all_done()),
                Cmd::UpdateMode(m) => match &self.selftest_github {
                    Some(gh) => gh.set_mode(m),
                    None => self.check(Err("no fake GitHub (FMB_UPDATE_TEST)".into())),
                },
                Cmd::UpdateHourly => self.updates.test_hourly_check(),
                Cmd::HoldCliRender(on) => {
                    let name = crate::updates::test_cli_mutex_name();
                    log::info!("selftest: command-line render marker {name}: {on}");
                    if let Ok(mut m) = CLI_MARKER.lock() {
                        *m = if on {
                            fmb_core::NamedMutex::create(&name)
                        } else {
                            None
                        };
                    }
                }
                Cmd::CorruptUpdateDownload => self.check(corrupt(self.updates.ready_file())),
                Cmd::ExpectCorruptedGone => {
                    let path = CORRUPTED.lock().ok().and_then(|p| p.clone());
                    self.check(match path {
                        Some(p) if !p.exists() => Ok(format!("{} was deleted", p.display())),
                        Some(p) => Err(format!("{} is still there", p.display())),
                        None => Err("nothing was corrupted".into()),
                    });
                }
                Cmd::CutterOpen => self.queue_view.test_cutter().open = true,
                Cmd::MoveAway => {
                    for j in self
                        .rows
                        .iter()
                        .filter(|j| j.path.to_string_lossy().contains("r23"))
                    {
                        let _ = std::fs::rename(&*j.path, j.path.with_extension("away"));
                    }
                }
                Cmd::Widths => log::info!(
                    "WIDTHS plan {:?} table {:?}",
                    crate::selftest::probed(ctx, "plan0").map(|p| p.rect),
                    crate::selftest::probed(ctx, "table").map(|p| p.rect)
                ),
                Cmd::ForceClose => {
                    self.quit_confirmed = true;
                    self.close_requested = true;
                }
                Cmd::Note => log::info!(
                    "NOTE zoom {} content {:?}",
                    ctx.zoom_factor(),
                    ctx.content_rect().size()
                ),
                Cmd::Frames => log::info!("FRAMES {}", ctx.cumulative_frame_nr()),
                Cmd::Sane => {
                    let real = self.backend.is_running();
                    if self.running && !real && self.rev == Some(self.backend.revision()) {
                        crate::selftest::fail("the app thinks a run goes on, the queue does not");
                    }
                    for o in crate::selftest::overlaps(ctx) {
                        log::info!("OVERLAP {o}");
                    }
                    let sel = self.queue_view.selected();
                    if sel.iter().any(|id| !self.rows.iter().any(|j| j.id == *id)) {
                        crate::selftest::fail("a clip that is gone is selected");
                    }
                    if self.settings != self.settings.clone().validated() {
                        crate::selftest::fail(&format!(
                            "invalid settings {}",
                            self.settings.to_json()
                        ));
                    }
                }
                Cmd::VerifyPause(ms) => crate::updates::set_test_verify_pause(ms),
            }
        }
    }

    fn check(&self, result: Result<String, String>) {
        match result {
            Ok(m) => log::info!("CHECK ok: {m}"),
            Err(m) => crate::selftest::fail(&m),
        }
    }

    /// The current value of a checkable key (see `Cmd::Expect`).
    fn value_of(&self, key: &str) -> Value {
        if let Some(k) = key.strip_prefix("ui.") {
            // Dotted paths reach into objects: `ui.window.width`.
            let mut parts = k.split('.');
            let first = parts.next().unwrap_or_default();
            let mut v = self.ui_state.map.get(first);
            for p in parts {
                v = v.and_then(|o| o.get(p));
            }
            return v.cloned().unwrap_or(Value::Null);
        }
        if key.starts_with("update.") {
            return self.updates.test_value(key, self.busy());
        }
        match key {
            "view.preset" => crate::settings_view::active_preset(&self.settings).into(),
            "view.render_block" => self.render_block().map_or(Value::Null, Value::from),
            "view.log_lines" => self.log.len().into(),
            "view.caps" => self.capabilities.is_some().into(),
            "view.part0" => self.rows.first().map(|j| format!("{:?}", j.part)).into(),
            "view.status0" => self.rows.first().map(|j| format!("{:?}", j.status)).into(),
            "view.overall" => f64::from(self.overall).into(),
            "view.backend_running" => self.backend.is_running().into(),
            "view.cutter_open" => self.queue_view.test_cutter_ref().open.into(),
            "view.cutter_seconds" => self.queue_view.test_cutter_ref().seconds.into(),
            "view.current" => self
                .rows
                .iter()
                .position(|j| Some(j.id) == self.queue_view.test_current())
                .into(),
            "view.sel_rows" => self
                .rows
                .iter()
                .enumerate()
                .filter(|(_, j)| self.queue_view.selected().contains(&j.id))
                .map(|(i, _)| i)
                .collect::<Vec<_>>()
                .into(),
            "view.part1" => self.rows.get(1).map(|j| format!("{:?}", j.part)).into(),
            "view.part2" => self.rows.get(2).map(|j| format!("{:?}", j.part)).into(),
            "view.rows" => self.rows.len().into(),
            "view.selected" => self.queue_view.selected().len().into(),
            "view.status" => self.status.clone().into(),
            "view.running" => self.running.into(),
            "view.dialogs" => self.dialogs.len().into(),
            "view.tab" => self.settings_view.tab.into(),
            "view.zoom" => f64::from(self.ctx.zoom_factor()).into(),
            _ => self
                .settings
                .to_json()
                .get(key)
                .cloned()
                .unwrap_or(Value::Null),
        }
    }

    fn expect(&self, key: &str, want: &str, equal: bool) -> Result<String, String> {
        let want: Value =
            serde_json::from_str(want).map_err(|e| format!("bad expectation {want}: {e}"))?;
        let got = self.value_of(key);
        let same = match (got.as_f64(), want.as_f64()) {
            (Some(a), Some(b)) => (a - b).abs() < 1e-9,
            _ => got == want,
        };
        let op = if equal { "==" } else { "!=" };
        if same == equal {
            Ok(format!("{key} = {got} ({op} {want})"))
        } else {
            Err(format!("{key} = {got}, expected {op} {want}"))
        }
    }

    /// Every row finished Done and its output is on disk.
    fn all_done(&self) -> Result<String, String> {
        if self.rows.is_empty() {
            return Err("no rows".into());
        }
        for j in &self.rows {
            if j.status != JobStatus::Done {
                return Err(format!("{} is {:?}: {}", j.name, j.status, j.error));
            }
            let out = std::path::Path::new(&*j.output);
            let size = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
            if size == 0 {
                return Err(format!("{} has no output at {}", j.name, out.display()));
            }
            log::info!(
                "selftest: {} -> {} ({size} bytes, {})",
                j.name,
                out.display(),
                j.result_label()
            );
        }
        Ok(format!(
            "{} row(s) done with their output on disk",
            self.rows.len()
        ))
    }

    /// settings.json on disk holds what the app has (the 800 ms auto-save ran).
    fn check_saved(&self) -> Result<String, String> {
        let path = fmb_core::config_path();
        let saved = fmb_core::Config::load_from(&path);
        if saved.settings != self.settings {
            return Err(format!(
                "saved settings differ: {} vs {}",
                saved.settings.to_json(),
                self.settings.to_json()
            ));
        }
        for k in [
            crate::persist::keys::PLAY_SOUND,
            crate::persist::keys::OPEN_FOLDER,
            crate::persist::keys::SETTINGS_TAB,
        ] {
            if saved.ui.get(k) != self.ui_state.map.get(k) {
                return Err(format!("saved ui.{k} differs"));
            }
        }
        Ok(format!("{} holds the current settings", path.display()))
    }

    pub(super) fn log_state(&self, name: &str) {
        let mut counts = std::collections::BTreeMap::<String, usize>::new();
        for j in &self.rows {
            *counts.entry(format!("{:?}", j.status)).or_default() += 1;
        }
        let selected: Vec<usize> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, j)| self.queue_view.selected().contains(&j.id))
            .map(|(i, _)| i)
            .collect();
        log::info!(
            "selftest {name}: renderer={} rows={} {counts:?} selected={selected:?} running={} \
             overall={:.3} status='{}' dialogs={} tab={} codec={} window={:?} ppp={} \
             settings_width={}",
            self.renderer.label(),
            self.rows.len(),
            self.running,
            self.overall,
            self.status,
            self.dialogs.len(),
            self.settings_view.tab,
            self.settings.codec.label(),
            self.window,
            self.ctx.pixels_per_point(),
            self.settings_width,
        );
        for (i, j) in self.rows.iter().take(12).enumerate() {
            log::info!(
                "selftest {name}: row {i}: {} | {} | {} | {} | {} | {:?} | {}",
                j.name,
                j.source_label(),
                j.plan_label(&self.settings),
                j.progress_label(),
                j.result_label(),
                j.status,
                j.output
            );
        }
    }
}

/// Flips one byte in the middle of the downloaded installer (the size stays the same).
fn corrupt(path: Option<PathBuf>) -> Result<String, String> {
    let path = path.ok_or("no downloaded installer")?;
    let mut data = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mid = data.len() / 2;
    let byte = data.get_mut(mid).ok_or("the installer is empty")?;
    *byte ^= 0xff;
    std::fs::write(&path, &data).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Ok(mut c) = CORRUPTED.lock() {
        *c = Some(path.clone());
    }
    Ok(format!("changed one byte of {}", path.display()))
}
