//! Scripted self-test (cargo feature `selftest`, `FMB_SELFTEST=<script>`): feeds pointer,
//! key and text events into egui's RawInput through the hosts' raw-input hook, so the real
//! widgets are driven without any OS-level input and without the window having focus.
//! Widget positions come from rects the UI records each frame ([`record`] via `probe!`, and
//! [`record_widget`] via `probe_ui!`, which also keeps the enabled state and the visible
//! part of the widget's scroll area). Pointer steps first wheel a widget into view and wait
//! until it stops moving; `ExpectShown` / `ExpectEnabled` check visibility and enable rules,
//! `Cmd::Expect` checks stored values.
//!
//! Scripts log their progress and the app's state to the app log; `SHOT <name>` lines tell
//! an outside harness (`tools/gui-shots.ps1`) when to take a PrintWindow screenshot.
//!
//! - `shots`: the look: empty queue, a mixed-state queue mid-run (every row state, long and
//!   Japanese names), its context menu, the finished run, then closes.
//! - `main`: fake rows (no ffmpeg); selection, Delete, context menu, a codec change, a full
//!   fake run, Skip, Stop, and the quit confirmation.
//! - `idle` / `progress` / `scroll`: 300 fake rows and nothing / a long fake run; 5000 rows
//!   scrolled with the wheel for 20 s (CPU measurements).
//! - `tabs`: every settings tab (and the Flow blur variant of Blur) at the default size, at
//!   the minimum size (960 x 560) and in a tall window with the narrowest panel.
//! - `settings`: clicks every settings control through its probe and checks the resulting
//!   value and settings.json; keyboard on a slider; Ctrl+Enter starts a run.
//! - `real`: adds `FMB_SELFTEST_FILES` (`;`-separated) to the real queue, renders, checks
//!   that every row ended Done with its output file on disk, closes.
//! - `update` (`FMB_UPDATE_TEST=installed`): the Updates card's "Check now" against the fake
//!   GitHub in [`fake_github`] (up to date, rate limit, offline, no releases, an update), the
//!   banner, the release notes, "Skip this version", the close button and an hourly check
//!   that leaves it closed; a release without a digest ("Download"); a damaged download; a
//!   download cancelled, one declined at "Install now?", one damaged on disk before the
//!   start (caught by the second check); "install when rendering finishes" for a render in
//!   the app and for one in the command-line tool (the script holds the CLI render marker
//!   itself, under a name of its own); then the dry-run installer start and the clean quit.
//!   Nothing goes to the network and no installer runs. `FMB_SELFTEST_COMPACT=1` runs it in
//!   the smallest window (960 x 560).
//!
//! File and folder dialogs never open under test (they answer "cancelled").

mod bugs;
pub mod fake;
pub mod fake_github;

use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Vec2};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Set by the first failed check: the process then exits with code 3 (see `main`), so the
/// harness can not mistake a failing script for a passing one.
static FAILED: AtomicBool = AtomicBool::new(false);

/// Logs a failed check and remembers it for the exit code.
pub fn fail(message: &str) {
    FAILED.store(true, Ordering::SeqCst);
    log::error!("SELFTEST FAIL {message}");
}

/// Whether any check failed in this process.
pub fn failed() -> bool {
    FAILED.load(Ordering::SeqCst)
}

/// Where a widget was drawn, the visible part of its scroll area, and whether it was enabled.
#[derive(Debug, Clone, Copy)]
pub struct Probe {
    pub rect: Rect,
    pub clip: Rect,
    pub enabled: bool,
    /// The widget's id and whether it had keyboard focus (widgets recorded by `probe_ui!`).
    pub id: Option<egui::Id>,
    pub focused: bool,
    /// `cumulative_pass_nr` when recorded: rows that are hidden stop being recorded.
    pass: u64,
}

fn probe_id(name: &str) -> egui::Id {
    egui::Id::unique(("probe", name))
}

fn store(ctx: &egui::Context, name: &str, rect: Rect, clip: Rect, enabled: bool) {
    store_probe(
        ctx,
        name,
        Probe {
            rect,
            clip,
            enabled,
            id: None,
            focused: false,
            pass: ctx.cumulative_pass_nr(),
        },
    );
}

static NAMES: std::sync::Mutex<std::collections::BTreeSet<String>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn store_probe(ctx: &egui::Context, name: &str, p: Probe) {
    if let Ok(mut n) = NAMES.lock()
        && !n.contains(name)
    {
        n.insert(name.to_owned());
    }
    ctx.data_mut(|d| d.insert_temp(probe_id(name), p));
}

pub fn record(ctx: &egui::Context, name: String, rect: Rect) {
    store(ctx, &name, rect, Rect::EVERYTHING, true);
}

/// Records a widget (see `probe_ui!`); spin boxes also get `<name>-` and `<name>+` for their
/// buttons.
pub fn record_widget(ui: &egui::Ui, r: &egui::Response, name: String) {
    let clip = ui.clip_rect();
    let enabled = r.enabled();
    store_probe(
        ui.ctx(),
        &name,
        Probe {
            rect: r.rect,
            clip,
            enabled,
            id: Some(r.id),
            focused: r.has_focus(),
            pass: ui.ctx().cumulative_pass_nr(),
        },
    );
    let spin = ui.ctx().data(|d| d.get_temp::<[Rect; 2]>(spin_id(r.id)));
    if let Some([minus, plus]) = spin {
        store(ui.ctx(), &format!("{name}-"), minus, clip, enabled);
        store(ui.ctx(), &format!("{name}+"), plus, clip, enabled);
    }
}

fn spin_id(field: egui::Id) -> egui::Id {
    egui::Id::unique(("spin buttons", field))
}

/// Remembers a spin box's -/+ buttons by its field's id, for [`record_widget`].
pub fn record_spin(ctx: &egui::Context, field: egui::Id, minus: Rect, plus: Rect) {
    ctx.data_mut(|d| d.insert_temp(spin_id(field), [minus, plus]));
}

/// The widget as drawn in one of the last frames; `None` if it isn't on screen any more.
pub fn probed(ctx: &egui::Context, name: &str) -> Option<Probe> {
    let now = ctx.cumulative_pass_nr();
    ctx.data(|d| d.get_temp::<Probe>(probe_id(name)))
        .filter(|p| now.saturating_sub(p.pass) <= 2)
}

/// App states a script can wait for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    AllReady,
    AnyRendering,
    /// A row is rendering and has reported at least 20% (mid-render, past the start-up).
    MidRender,
    Running,
    NotRunning,
    /// Render is enabled (ffmpeg found, capabilities known and enough).
    CanRender,
    /// No update check is running.
    UpdateIdle,
    /// The update banner's stage (`offer`, `downloading`, `ready`, `installing`, `failed`).
    UpdateStage(&'static str),
}

/// Things only the app can do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cmd {
    LoadFake(usize),
    /// Rows in every state, frozen in the middle of a run (screenshots).
    LoadMixed(usize),
    /// The rows of the README's photo.
    LoadPhoto,
    /// Ends the frozen run of `LoadMixed`: every row finished.
    FinishMixed,
    AddFiles,
    Log(&'static str),
    Shot(&'static str),
    RequestClose,
    /// Failed checks end up in the log as `SELFTEST FAIL`.
    Fail(String),
    /// A value is (`true`) or is not (`false`) the given JSON: a `Settings` field by name,
    /// `ui.<key>` for the "ui" map, or `view.<name>`.
    Expect(&'static str, &'static str, bool),
    /// settings.json on disk holds the current settings and "ui" map.
    CheckSaved,
    /// Sets the window's inner size in points.
    Resize(u16, u16),
    /// Every row is Done and its output file exists.
    ExpectAllDone,
    /// What the fake GitHub answers from now on (`update` script, `FMB_UPDATE_TEST`).
    UpdateMode(fake_github::Mode),
    /// Runs the hourly automatic check now.
    UpdateHourly,
    /// Holds (`true`) or releases the command-line render marker the app watches.
    HoldCliRender(bool),
    /// Changes one byte of the downloaded installer (same size), remembering its path.
    CorruptUpdateDownload,
    /// The installer changed by `CorruptUpdateDownload` is gone.
    ExpectCorruptedGone,
    /// The install thread waits this many milliseconds before it verifies.
    VerifyPause(u64),
    CutterOpen,
    Widths,
    MoveAway,
    ForceClose,
    Sane,
    Note,
    Frames,
}

// The full step set; stage 2's settings and keyboard scripts use the rest.
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum Step {
    Wait(f32),
    Until(Cond, f32),
    Move(&'static str),
    Button(&'static str, PointerButton, Modifiers, bool),
    KeyTap(Key, Modifiers),
    /// Modifier keys held from now on.
    Mods(Modifiers),
    Text(&'static str),
    Wheel(&'static str, f32),
    Do(Cmd),
    /// Primary button at a fraction of the widget's width (sliders).
    ButtonAt(&'static str, f32, bool),
    /// Pointer to a fraction of the widget (also outside it), then the button.
    Press(&'static str, f32, f32, bool),
    MoveAt(&'static str, f32, f32),
    Monkey(u64, u32),
    ShiftDown,
    /// The widget is drawn (`true`) or not (hidden row).
    ExpectShown(&'static str, bool),
    /// The widget is enabled (`true`) or disabled.
    ExpectEnabled(&'static str, bool),
    /// Give the widget keyboard focus (as if tabbed to); `probe_ui!` widgets only.
    Focus(&'static str),
    /// The widget has keyboard focus.
    ExpectFocused(&'static str),
    /// Drop the files of `FMB_SELFTEST_FILES` on the window (as from Explorer).
    DropFiles,
    /// Files are dragged over the window (`true`) from now on, or no longer (`false`).
    Hover(bool),
    /// Both widgets end at the same x (within a pixel): one common right edge.
    ExpectSameRight(&'static str, &'static str),
}

pub struct SelfTest {
    pub script: String,
    steps: Vec<Step>,
    next: usize,
    resume_at: Instant,
    until_deadline: Option<Instant>,
    /// Wheel ticks sent to bring the current step's widget into view.
    scrolls: u32,
    /// Where the current step's widget was last frame (it must stop moving first).
    last_aim: Option<Rect>,
    /// Files are being dragged over the window (see `Step::Hover`).
    hovering: bool,
    monkey: (u64, u32),
    later: std::collections::VecDeque<(u64, Vec<Event>)>,
}

const NONE: Modifiers = Modifiers::NONE;
// egui-winit sets both `ctrl` and `command` for Ctrl on Windows.
const CTRL: Modifiers = Modifiers {
    alt: false,
    ctrl: true,
    shift: false,
    mac_cmd: false,
    command: true,
};

fn click_with(name: &'static str, b: PointerButton, m: Modifiers) -> Vec<Step> {
    vec![
        Step::Move(name),
        Step::Wait(0.05),
        Step::Button(name, b, m, true),
        Step::Wait(0.05),
        Step::Button(name, b, m, false),
        // Modifiers are released a frame after the button: egui reads them when the click
        // completes.
        Step::Wait(0.05),
        Step::Mods(NONE),
        Step::Wait(0.2),
    ]
}

#[allow(dead_code)]
fn double_click(name: &'static str) -> Vec<Step> {
    let b = PointerButton::Primary;
    vec![
        Step::Move(name),
        Step::Wait(0.05),
        Step::Button(name, b, NONE, true),
        Step::Wait(0.03),
        Step::Button(name, b, NONE, false),
        Step::Wait(0.06),
        Step::Button(name, b, NONE, true),
        Step::Wait(0.03),
        Step::Button(name, b, NONE, false),
        Step::Wait(0.3),
    ]
}

fn click(name: &'static str) -> Vec<Step> {
    click_with(name, PointerButton::Primary, NONE)
}

fn right_click(name: &'static str) -> Vec<Step> {
    click_with(name, PointerButton::Secondary, NONE)
}

fn shot(name: &'static str) -> Vec<Step> {
    // The harness polls the log, then needs a moment for PrintWindow.
    vec![Step::Wait(0.3), Step::Do(Cmd::Shot(name)), Step::Wait(1.2)]
}

fn log(name: &'static str) -> Step {
    Step::Do(Cmd::Log(name))
}

fn close_menu() -> Vec<Step> {
    vec![Step::KeyTap(Key::Escape, NONE), Step::Wait(0.3)]
}

fn close() -> Vec<Step> {
    vec![
        Step::Do(Cmd::Log("selftest_done")),
        Step::Do(Cmd::RequestClose),
        Step::Wait(5.0),
        Step::Do(Cmd::Fail("the window did not close".into())),
    ]
}

/// "Check now" on the Updates card, then wait for the answer.
fn check_now() -> Vec<Step> {
    let mut s = click("update_check_now");
    s.extend([Step::Until(Cond::UpdateIdle, 40.0), Step::Wait(0.4)]);
    s
}

fn update_script() -> Vec<Step> {
    use fake_github::Mode;
    let mode = |m: Mode| Step::Do(Cmd::UpdateMode(m));
    let expect = |k: &'static str, v: &'static str| Step::Do(Cmd::Expect(k, v, true));
    let mut s = vec![Step::Wait(1.0)];
    if std::env::var_os("FMB_SELFTEST_COMPACT").is_some() {
        s.extend([Step::Do(Cmd::Resize(960, 560)), Step::Wait(0.8)]);
    }
    s.extend([
        expect("update.installed_build", "true"),
        expect("update.banner", "null"),
        Step::Do(Cmd::LoadFake(6)),
        Step::Wait(0.8),
    ]);
    s.extend(click("tab3"));
    s.push(mode(Mode::UpToDate));
    s.extend(check_now());
    s.push(expect("update.note", r#""You're up to date (1.0.1)""#));
    s.extend([Step::Move("update_check_now"), Step::Wait(0.6)]);
    s.extend(shot("updates_card_uptodate"));
    // The preference and what it does now.
    s.extend([Step::Move("update_on_startup"), Step::Wait(1.2)]);
    s.extend(shot("updates_card_tooltip"));
    s.push(mode(Mode::RateLimited));
    s.extend(check_now());
    s.push(expect("update.banner", "null"));
    s.extend(shot("updates_card_ratelimit"));
    s.push(mode(Mode::Offline));
    s.extend(check_now());
    s.push(expect(
        "update.note",
        r#""Couldn't reach GitHub. Check your internet connection.""#,
    ));
    s.push(mode(Mode::NoReleases));
    s.extend(check_now());
    s.push(expect(
        "update.note",
        r#""No releases have been published yet.""#,
    ));
    // An update: the banner above the queue.
    s.push(mode(Mode::Available));
    s.extend(check_now());
    s.extend([
        expect("update.note", r#""Update available: 9.9.9""#),
        expect(
            "update.banner",
            r#""FRUC Motion Blur 9.9.9 is available (you have 1.0.1)""#,
        ),
        Step::ExpectShown("update:Update now", true),
        Step::ExpectShown("update:Download", false),
        Step::ExpectShown("update:What's new", true),
        Step::ExpectShown("update:Skip this version", true),
        Step::ExpectShown("update:close", true),
    ]);
    s.extend([Step::Move("table"), Step::Wait(0.4)]);
    s.extend(shot("banner_available"));
    // The release notes.
    s.extend(click("update:What's new"));
    s.extend([Step::Wait(0.5), expect("update.notes_open", "true")]);
    s.extend(shot("release_notes"));
    s.extend(close_menu());
    s.push(expect("update.notes_open", "false"));
    // Skip this version: the banner goes.
    s.extend(click("update:Skip this version"));
    s.push(expect("update.banner", "null"));
    s.push(Step::ExpectShown("update:banner", false));
    // A manual check shows it again; the close button hides it for now.
    s.extend(check_now());
    s.push(Step::ExpectShown("update:close", true));
    s.extend(click("update:close"));
    s.push(expect("update.banner", "null"));
    s.extend(shot("banner_closed"));
    // The hourly check finds the same version: the closed banner stays closed.
    s.extend([
        Step::Do(Cmd::UpdateHourly),
        Step::Until(Cond::UpdateIdle, 40.0),
        Step::Wait(0.4),
    ]);
    s.push(expect("update.banner", "null"));
    update_install_steps(&mut s);
    s
}

/// The `update` script from a release without a digest to the dry-run installer start.
fn update_install_steps(s: &mut Vec<Step>) {
    use fake_github::Mode;
    let mode = |m: Mode| Step::Do(Cmd::UpdateMode(m));
    let expect = |k: &'static str, v: &'static str| Step::Do(Cmd::Expect(k, v, true));
    let stage = |name: &'static str, secs: f32| Step::Until(Cond::UpdateStage(name), secs);
    const DAMAGED: &str = r#""The download was damaged (it doesn't match what GitHub published), so it was deleted.""#;
    // No digest published: only "Download" (the release page), with the reason as tooltip.
    s.push(mode(Mode::NoDigest));
    s.extend(check_now());
    s.extend([
        Step::ExpectShown("update:Download", true),
        Step::ExpectShown("update:Update now", false),
        Step::Move("update:Download"),
        Step::Wait(1.2),
    ]);
    s.extend(shot("banner_no_digest"));
    // A digest that doesn't match: the download is refused and deleted.
    s.push(mode(Mode::BadDigest));
    s.extend(check_now());
    s.extend(click("update:Update now"));
    s.extend([
        stage("failed", 30.0),
        Step::Wait(0.3),
        expect("update.banner", DAMAGED),
    ]);
    s.extend([Step::Move("table"), Step::Wait(0.3)]);
    s.extend(shot("banner_failed"));
    // The real thing: downloading, cancelled.
    s.push(mode(Mode::Available));
    s.extend(check_now());
    s.push(expect("update.stage", r#""offer""#));
    s.extend(click("update:Update now"));
    s.extend([Step::Wait(1.0), expect("update.stage", r#""downloading""#)]);
    s.extend(shot("banner_downloading"));
    s.extend(click("update:Cancel"));
    s.push(stage("offer", 10.0));
    // Downloaded and verified: "Install now?" -> No keeps "Install now".
    s.extend(click("update:Update now"));
    s.extend([stage("ready", 30.0), Step::Wait(0.6)]);
    s.push(expect("view.dialogs", "1"));
    s.extend(shot("banner_ready_question"));
    s.extend(click("dialog:No"));
    s.extend([Step::Wait(0.3), expect("view.dialogs", "0")]);
    s.push(Step::ExpectShown("update:Install now", true));
    // The file changes on disk before the start: the second check catches it.
    s.push(Step::Do(Cmd::CorruptUpdateDownload));
    s.extend(click("update:Install now"));
    s.extend([
        stage("failed", 20.0),
        Step::Wait(0.3),
        expect("update.banner", DAMAGED),
    ]);
    s.push(Step::Do(Cmd::ExpectCorruptedGone));
    // "Try again" downloads it again.
    s.extend(click("update:Try again"));
    s.extend([stage("ready", 30.0), Step::Wait(0.5)]);
    s.extend(click("dialog:No"));
    s.push(Step::Wait(0.3));
    // A render in the app: "Install now" asks about afterwards; Cancel withdraws the promise.
    s.extend(click("btn:Render"));
    s.extend([Step::Until(Cond::Running, 10.0), Step::Wait(0.3)]);
    s.extend(click("update:Install now"));
    s.extend([Step::Wait(0.4), expect("view.dialogs", "1")]);
    s.extend(click("dialog:Yes"));
    s.extend([
        Step::Wait(0.3),
        expect("update.after_run", "true"),
        expect(
            "update.banner",
            r#""FRUC Motion Blur 9.9.9 will be installed when rendering finishes""#,
        ),
    ]);
    s.extend([Step::Move("table"), Step::Wait(0.3)]);
    s.extend(shot("banner_wait_render"));
    s.extend(click("update:Cancel"));
    s.push(expect("update.after_run", "false"));
    s.extend(click("btn:Stop"));
    s.extend([Step::Until(Cond::NotRunning, 20.0), Step::Wait(0.4)]);
    s.push(expect("update.stage", r#""ready""#));
    // A render in the command-line tool: the same, and it says why.
    s.extend([Step::Do(Cmd::HoldCliRender(true)), Step::Wait(0.8)]);
    s.push(expect("update.busy", r#""cli""#));
    s.extend(click("update:Install now"));
    s.push(Step::Wait(0.5));
    s.extend(shot("dialog_after_cli_render"));
    s.extend(click("dialog:Yes"));
    s.extend([
        Step::Wait(0.3),
        expect(
            "update.banner",
            r#""FRUC Motion Blur 9.9.9 will be installed when the render in the command-line tool finishes""#,
        ),
    ]);
    s.extend([Step::Move("update:banner"), Step::Wait(1.2)]);
    s.extend(shot("banner_wait_cli"));
    // It stays put while the render goes on.
    s.extend([Step::Move("table"), Step::Wait(3.0)]);
    s.extend([
        expect("update.stage", r#""ready""#),
        expect("update.after_run", "true"),
    ]);
    // The render ends: the second check (slowed down to be seen), the dry-run start, quit.
    s.extend([
        Step::Do(Cmd::VerifyPause(2500)),
        Step::Do(Cmd::Log("selftest_done")),
        Step::Do(Cmd::HoldCliRender(false)),
        stage("installing", 10.0),
        Step::Wait(0.2),
    ]);
    s.extend(shot("banner_verifying"));
    s.push(Step::Wait(8.0));
    s.push(Step::Do(Cmd::Fail(
        "the window did not close after the installer start".into(),
    )));
}

fn shots_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), log("empty")];
    s.extend(shot("empty"));
    s.extend([Do(Cmd::LoadMixed(40)), Wait(0.8)]);
    // A selected row, so the selection colour is in the picture.
    s.extend(click("row4"));
    s.push(log("mixed"));
    s.extend(shot("mixed"));
    s.extend(right_click("row3"));
    s.push(Wait(0.4));
    s.extend(shot("mixed_menu"));
    s.extend(close_menu());
    // The failed row's tooltip holds the error.
    s.extend([Move("result4"), Wait(1.2)]);
    s.extend(shot("failed_tip"));
    // Off the row again, so the tooltip doesn't sit in the next pictures.
    s.extend([Move("tab0"), Wait(0.6)]);
    s.extend([Hover(true), Wait(0.5)]);
    s.extend(shot("drop_overlay"));
    s.extend([Hover(false), Wait(0.3)]);
    s.extend([Do(Cmd::FinishMixed), Wait(0.8), log("finished")]);
    s.extend(shot("finished"));
    s.extend(close());
    s
}

/// The appearance with clips in every state, a selection, and the empty window.
fn looks_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), log("empty")];
    s.extend(click("seg:Flow blur"));
    s.push(Wait(0.6));
    s.extend(shot("empty"));
    s.extend([Do(Cmd::LoadMixed(12)), Wait(4.0)]);
    s.extend(click("row0"));
    s.extend([Move("tab4"), Wait(1.6)]);
    s.extend(shot("one"));
    s.extend(click("row3"));
    s.extend([Move("tab4"), Wait(1.6)]);
    s.extend(shot("two"));
    s.extend(click("advanced"));
    s.extend([Move("tab4"), Wait(0.8)]);
    s.extend(shot("advanced"));
    s.extend(click("tab3"));
    s.extend([Move("tab4"), Wait(0.8)]);
    s.extend(shot("output"));
    s.extend([Do(Cmd::FinishMixed), Wait(0.5)]);
    s.extend(close());
    s
}

/// Real clips: how smooth choosing clips, hovering and rendering are (`FMB_FRAME_LOG`).
fn real_smooth_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.5), Do(Cmd::AddFiles)];
    s.extend([Until(Cond::AllReady, 60.0), log("ready"), Wait(6.0)]);
    s.extend(shot("smooth"));
    s.extend(click("seg:Flow blur"));
    s.push(log("clicks"));
    for r in ["row1", "row2", "row3", "row0", "row1", "row2"] {
        s.extend(click(r));
        s.push(Wait(0.8));
    }
    s.push(log("hover"));
    for r in [
        "preset:Short",
        "preset:Long",
        "mode:Speed",
        "mode:Quality",
        "row1",
        "row3",
    ] {
        s.extend([Move(r), Wait(0.35)]);
    }
    s.extend([Until(Cond::CanRender, 30.0), log("render")]);
    s.extend(click("btn:Render"));
    s.extend([Until(Cond::AnyRendering, 30.0), Wait(3.0)]);
    s.extend(click("row2"));
    s.push(Wait(1.0));
    s.extend(click("row0"));
    s.extend([Wait(2.0), log("stop")]);
    s.extend(click("btn:Stop"));
    s.extend([Until(Cond::NotRunning, 30.0), Wait(0.5)]);
    s.extend(close());
    s
}

/// The large window, the live pictures and what hovering does.
fn big_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadMixed(8)), Wait(2.5)];
    s.extend(click("seg:Classic"));
    s.push(Wait(0.6));
    s.extend(shot("classic"));
    s.extend(click("seg:Flow blur"));
    s.extend([Wait(0.4), Move("preset:Long"), Wait(0.3)]);
    s.extend(shot("hover"));
    s.extend(click("window:Maximise"));
    s.extend([Wait(1.2), Move("tab4"), Wait(0.8)]);
    s.extend(shot("max"));
    s.extend(click("advanced"));
    s.push(Wait(0.6));
    s.extend([
        ButtonAt("blur_amount", 0.75, true),
        Wait(0.1),
        ButtonAt("blur_amount", 0.75, false),
        Wait(0.5),
    ]);
    s.extend(shot("max_advanced"));
    s.extend(click("window:Restore"));
    s.push(Wait(1.0));
    s.extend(shot("back"));
    s.extend([Do(Cmd::FinishMixed), Wait(0.5)]);
    s.extend(close());
    s
}

/// The red box (`FMB_FAKE_CARDS`): it is there with and without clips, Render stays off.
fn cards_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.2)];
    s.extend(shot("empty"));
    s.extend([Do(Cmd::LoadFake(4)), Wait(1.5)]);
    s.extend([
        KeyTap(Key::Enter, CTRL),
        Wait(0.8),
        Do(Cmd::Expect("view.running", "false", true)),
        log("tried to render"),
        ExpectEnabled("seg:Flow blur", false),
        ExpectShown("gpu box", true),
    ]);
    s.extend(shot("clips"));
    s.extend([Do(Cmd::Resize(960, 560)), Wait(0.8)]);
    s.extend(shot("min"));
    s.extend(close());
    s
}

/// While the card is still being checked (`FMB_FAKE_CARDS=checking`) there is no red box.
fn checking_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), ExpectShown("gpu box", false)];
    s.extend(shot("checking"));
    s.extend(close());
    s
}

/// The tooltips of AI Masking and RIFE, and the RIFE card.
fn ai_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::Resize(1500, 1150)), Do(Cmd::LoadFake(4))];
    s.push(Wait(0.6));
    s.extend(click("seg:Flow blur"));
    s.extend([Wait(0.5), Move("ai_masking"), Wait(1.2)]);
    s.extend(shot("masking"));
    s.extend(click("tab2"));
    s.extend([Wait(0.6), ExpectEnabled("seg:120 fps", false)]);
    s.extend(click("double_fps"));
    s.extend([Wait(0.5), expect("double_fps", "true")]);
    s.push(ExpectEnabled("seg:120 fps", true));
    s.extend(click("seg:120 fps"));
    s.extend([Wait(0.4), expect("output_fps", "120")]);
    s.extend([Move("double_fps"), Wait(1.2)]);
    s.extend(shot("double"));
    s.extend(click("double_fps"));
    s.extend([Wait(0.4), expect("output_fps", "0")]);
    s.push(ExpectEnabled("seg:120 fps", false));
    s.extend(click("merge_audio"));
    s.extend([Wait(0.5), expect("merge_audio", "true")]);
    s.extend([Move("merge_audio"), Wait(1.2)]);
    s.extend(shot("audio"));
    s.extend(click("merge_audio"));
    s.extend([Wait(0.4), expect("merge_audio", "false")]);
    s.extend(click("tab0"));
    s.extend(click("advanced"));
    s.extend([Wait(0.6), Wheel("settings_area", -4000.0), Wait(0.8)]);
    s.extend(shot("card"));
    s.extend(close());
    s
}

/// A clip that is being rendered can't be cut, and says so everywhere.
fn locked_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::LoadFake(4)), Wait(1.0)];
    s.extend(click("seg:Flow blur"));
    s.extend(click("advanced"));
    s.extend([Wait(0.6), Wheel("settings_area", -400.0), Wait(1.0)]);
    s.extend(shot("advanced"));
    s.extend(click("row1"));
    s.extend(click("cut"));
    s.extend(click("seg:Last"));
    s.extend([Wait(0.4), ExpectShown("cut:locked", false)]);
    s.extend(click("btn:Render"));
    s.extend([Until(Cond::AnyRendering, 5.0), Wait(0.6)]);
    s.push(ExpectShown("cut:locked", true));
    s.extend(shot("cutter"));
    s.extend(click("cut:strip"));
    s.extend([Wait(0.1), expect("view.part1", "\"Last(30.0)\"")]);
    s.extend(click("cut:done"));
    s.push(Wait(0.4));
    s.extend(shot("button"));
    s.extend(right_click("row1"));
    s.push(Wait(0.4));
    s.extend(shot("menu"));
    s.push(KeyTap(Key::Escape, NONE));
    s.extend(click("btn:Stop"));
    s.extend([Until(Cond::NotRunning, 10.0), Wait(0.3)]);
    s.extend(close());
    s
}

/// The speed of a render, in its three ways, by clicks at both places.
fn meter_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::LoadFake(4)), Wait(1.0)];
    s.extend(click("btn:Render"));
    for (name, kept) in [("fps", "\"fps\""), ("frame", "\"frame\"")] {
        s.push(Until(Cond::MidRender, 8.0));
        s.extend(click("meter"));
        s.push(Wait(0.02));
        s.extend(shot(if name == "fps" { "rolling" } else { "rolling2" }));
        s.push(Until(Cond::MidRender, 8.0));
        s.extend(shot(name));
        s.push(expect("ui.render_meter", kept));
    }
    s.push(Until(Cond::MidRender, 8.0));
    s.extend(click("meter"));
    s.extend([Wait(0.4), expect("ui.render_meter", "\"speed\"")]);
    s.extend(click("btn:Stop"));
    s.extend([Until(Cond::NotRunning, 10.0), Wait(0.3)]);
    s.extend(close());
    s
}

/// Pictures in the middle of movements (`effects`).
fn effects_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::LoadFake(8)), Wait(2.0)];
    s.extend(click("seg:Flow blur"));
    s.push(Wait(0.08));
    s.extend(shot("engine"));
    s.push(Wait(0.6));
    s.extend(click("row3"));
    s.push(Wait(0.06));
    s.extend(shot("row_click"));
    s.extend([Wait(0.5), KeyTap(Key::Delete, NONE), Wait(0.05)]);
    s.extend(shot("row_gone"));
    s.extend([Wait(0.5), Hover(true), Wait(0.5)]);
    s.extend(shot("drop"));
    s.extend([Hover(false), Wait(0.06)]);
    s.extend(shot("drop_left"));
    s.push(Wait(0.5));
    s.extend(click("btn:+ Add folder"));
    s.push(Wait(0.05));
    s.extend(shot("button_click"));
    s.extend(click("btn:Clear all"));
    s.push(Wait(0.08));
    s.extend(shot("cleared"));
    s.push(Wait(0.6));
    s.extend(close());
    s
}

/// The README's photos: a small window, so that everything in it is large.
fn photo_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8)];
    s.extend(click("seg:Flow blur"));
    s.push(Wait(0.3));
    s.extend(click("seg:H.265"));
    s.extend([
        Wait(0.3),
        Do(Cmd::LoadPhoto),
        Do(Cmd::Resize(1330, 770)),
        Wait(2.0),
    ]);
    s.extend(click("row0"));
    s.extend([Move("tab4"), Wait(1.2)]);
    s.extend(shot("app"));
    s.extend([Do(Cmd::FinishMixed), Wait(0.3)]);
    s.extend(close());
    s
}

/// The cutter on real clips (`FMB_SELFTEST_FILES`).
fn photo_cut_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8)];
    s.extend(click("seg:Flow blur"));
    s.extend([
        Wait(0.3),
        Do(Cmd::Resize(1330, 770)),
        Do(Cmd::AddFiles),
        Until(Cond::AllReady, 30.0),
        Wait(1.0),
    ]);
    s.extend(click("row0"));
    s.push(Wait(0.8));
    s.extend(click("cut"));
    s.push(Wait(1.0));
    s.extend(click("seg:From \u{2013} to"));
    s.push(Wait(0.3));
    for (from, to) in [(0.0, 0.32), (1.0, 0.74)] {
        s.extend([
            ButtonAt("cut:strip", from, true),
            Wait(0.1),
            ButtonAt("cut:strip", to, true),
            Wait(0.1),
            ButtonAt("cut:strip", to, false),
            Wait(0.5),
        ]);
    }
    s.extend([Move("tab4"), Wait(1.5), log("cut")]);
    s.extend(shot("cut"));
    s.extend(close());
    s
}

/// The cutter: choosing a part with the buttons, the handles, the keys and typed times.
/// `real`: with `FMB_SELFTEST_FILES`, whose second and third clip are longer than 30 s.
fn cut_script(real: bool) -> Vec<Step> {
    use Step::*;
    let part = |v: &'static str| Do(Cmd::Expect("view.part1", v, true));
    let mut s = vec![Wait(0.6)];
    if real {
        s.extend([Do(Cmd::AddFiles), Until(Cond::AllReady, 30.0), Wait(1.0)]);
    } else {
        s.extend([Do(Cmd::LoadFake(4)), Wait(1.5)]);
    }
    s.extend(click("row1"));
    s.push(Wait(0.6));
    s.extend(click("cut"));
    s.push(Wait(1.2));
    s.extend(shot("open"));
    s.extend(click("seg:Last"));
    s.extend([Wait(0.4), part("\"Last(30.0)\"")]);
    s.extend(shot("last"));
    s.extend(click("seg:First"));
    s.extend([Wait(0.3), part("\"First(30.0)\"")]);
    s.extend(click("seg:From \u{2013} to"));
    s.push(Wait(0.3));
    // drag the end handle to the middle, then the start one
    s.extend([
        ButtonAt("cut:strip", 0.25, true),
        Wait(0.1),
        ButtonAt("cut:strip", 0.25, false),
        Wait(0.3),
        ButtonAt("cut:strip", 0.75, true),
        Wait(0.1),
        ButtonAt("cut:strip", 0.75, false),
        Wait(0.8),
        log("dragged"),
    ]);
    s.extend(shot("between"));
    s.extend(click("cut:all"));
    s.extend([Wait(0.3), log("all")]);
    s.extend(click("cut:done"));
    s.push(Wait(0.6));
    s.extend(shot("closed"));
    s.extend(right_click("row2"));
    s.push(Wait(0.4));
    s.extend(shot("menu"));
    s.extend(click("menu:Whole clip"));
    s.extend([Wait(0.3), Do(Cmd::Expect("view.part2", "\"Whole\"", true))]);
    s.extend(right_click("row1"));
    s.push(Wait(0.4));
    s.extend(click("menu:Only the last 30 s"));
    s.extend([Wait(0.3), part("\"Last(30.0)\"")]);
    s.extend(close());
    s
}

fn main_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0)];
    s.extend([Do(Cmd::LoadFake(12)), Wait(1.0), log("loaded")]);
    // click row 0, ctrl-click row 1, shift-click row 4 (range from the anchor 1)
    s.extend(click("row0"));
    s.extend(click_with("row1", PointerButton::Primary, CTRL));
    s.extend(click_with("row4", PointerButton::Primary, Modifiers::SHIFT));
    s.push(log("selection"));
    s.push(Do(Cmd::Expect("view.selected", "4", true)));
    // Delete removes rows 1..=4 (shift-click replaced the selection with the range)
    s.extend([KeyTap(Key::Delete, NONE), Wait(0.4), log("after_delete")]);
    s.push(Do(Cmd::Expect("view.rows", "8", true)));
    // the codec picker changes the setting, which is saved 800 ms later
    s.extend(click("seg:H.265"));
    s.extend([Wait(1.3), log("after_codec")]);
    s.push(Do(Cmd::Expect("codec", "\"hevc\"", true)));
    s.push(Do(Cmd::CheckSaved));
    // tabs: the choice is remembered
    s.extend(click("tab2"));
    s.extend([Wait(1.0), Do(Cmd::Expect("ui.settings_tab", "2", true))]);
    // keyboard: Ctrl+A selects everything, arrow keys move the selection
    s.extend([KeyTap(Key::A, CTRL), Wait(0.2), log("select_all")]);
    s.push(Do(Cmd::Expect("view.selected", "8", true)));
    s.extend([
        KeyTap(Key::ArrowDown, NONE),
        KeyTap(Key::ArrowDown, NONE),
        Wait(0.2),
        log("arrows"),
    ]);
    s.push(Do(Cmd::Expect("view.selected", "1", true)));
    // scroll the table and back
    s.push(Move("table"));
    for _ in 0..10 {
        s.extend([Wheel("table", -120.0), Wait(0.03)]);
    }
    s.extend([Wait(0.5), log("scrolled")]);
    for _ in 0..16 {
        s.extend([Wheel("table", 120.0), Wait(0.03)]);
    }
    // a full run, Skip on the way
    s.extend(click("btn:Render"));
    s.extend([Until(Cond::AnyRendering, 10.0), Wait(0.8), log("rendering")]);
    s.extend(click("btn:Skip"));
    s.extend([Wait(0.5), log("skipped")]);
    s.extend([Until(Cond::NotRunning, 120.0), Wait(0.5), log("finished")]);
    s.extend(right_click("row0"));
    s.push(Wait(0.4));
    s.extend(click("menu:Render again"));
    s.extend([Until(Cond::AnyRendering, 10.0), Wait(0.5), log("again")]);
    s.extend(click("btn:Stop"));
    s.extend([Until(Cond::NotRunning, 20.0), Wait(0.4), log("stopped")]);
    // closing while rendering asks first; "No" keeps the window
    s.extend([KeyTap(Key::A, CTRL), Wait(0.2)]);
    s.extend(right_click("row1"));
    s.extend(click("menu:Render again"));
    s.extend([
        Until(Cond::Running, 5.0),
        Wait(0.5),
        Do(Cmd::RequestClose),
        Wait(0.6),
    ]);
    s.extend(shot("quit_dialog"));
    s.extend(click("dialog:No"));
    s.extend([Wait(0.4), log("quit_declined")]);
    s.push(Do(Cmd::Expect("view.running", "true", true)));
    s.extend([
        Do(Cmd::Log("selftest_done")),
        Do(Cmd::RequestClose),
        Wait(0.6),
    ]);
    s.extend(click("dialog:Yes"));
    s.push(Wait(5.0));
    s.push(Do(Cmd::Fail("the window did not close after Yes".into())));
    s
}

/// Every tab, shot under `prefix`.
fn tab_shots(s: &mut Vec<Step>, prefix: &'static [&'static str; 6]) {
    for (i, name) in prefix.iter().take(5).enumerate() {
        s.extend(click(["tab0", "tab1", "tab2", "tab3", "tab4"][i]));
        s.push(Step::Wait(0.4));
        s.extend(shot(name));
    }
    // The Blur tab again with the flow-blur engine (its own rows and card).
    s.extend(click("tab0"));
    s.extend(click("seg:Flow blur"));
    s.push(Step::Wait(0.4));
    s.extend(shot(prefix[5]));
    s.extend(click("seg:Classic"));
}

/// First start (run with FMB_TEST_FIRST_START=1): Flow blur is chosen where it can run, and the
/// user's own choice afterwards stays.
fn first_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadFake(2)), Wait(0.8)];
    s.extend([
        expect("engine", "\"native\""),
        expect("view.preset", "\"Short\""),
    ]);
    s.extend(click("tab0"));
    s.extend(click("seg:Classic"));
    s.extend([
        Do(Cmd::LoadFake(3)),
        Wait(1.2),
        expect("engine", "\"fruc\""),
    ]);
    s.push(Do(Cmd::CheckSaved));
    s.extend(close());
    s
}

/// The Blur tab's presets: the picture tooltip and the unfolded "Advanced" part.
fn presets_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadFake(6)), Wait(0.8)];
    s.extend(click("tab0"));
    s.extend(click("seg:Flow blur"));
    s.push(Wait(0.4));
    s.extend(shot("folded"));
    s.extend(click("preset:Long"));
    s.push(expect("view.preset", "\"Long\""));
    s.extend([Move("preset:Short"), Wait(1.0)]);
    s.extend(shot("tooltip"));
    s.extend([Move("mode:Quality"), Wait(1.0)]);
    s.extend(shot("tooltip_mode"));
    s.extend([Move("tab0"), Wait(0.4)]);
    s.extend(click("advanced"));
    s.push(Wait(0.4));
    s.extend(shot("advanced"));
    s.extend([Do(Cmd::Resize(960, 1150)), Wait(1.0)]);
    s.extend(shot("advanced_tall"));
    s.extend([
        ButtonAt("blur_amount", 0.3, true),
        Wait(0.05),
        ButtonAt("blur_amount", 0.3, false),
        Wait(0.3),
        Wait(1.0),
    ]);
    s.extend(shot("changed_tooltip"));
    s.extend([Move("linear_light"), Wait(1.0)]);
    s.extend(shot("tooltip_check"));
    s.extend([Move("tab0"), Wait(0.4), Move("max_samples"), Wait(1.0)]);
    s.extend(shot("tooltip_slider"));
    // Down to the next option: its own tooltip, the first one is not in the way.
    // (A probe counts as shown for two more frames, and every step draws one.)
    s.extend([
        Move("blur_amount"),
        Wait(1.0),
        Wait(0.1),
        Wait(0.1),
        Wait(0.1),
    ]);
    s.push(ExpectShown("more:#blur-amount", true));
    s.push(ExpectShown("more:#samples", false));
    s.extend(shot("tooltip_next"));
    s.extend([
        Move("tab0"),
        Wait(0.4),
        Do(Cmd::Resize(960, 560)),
        Wait(0.8),
    ]);
    s.extend([Move("mode:Quality"), Wait(1.0)]);
    s.extend(shot("tooltip_small"));
    s.extend([Do(Cmd::Resize(960, 1150)), Wait(0.8)]);
    s.extend([Move("tab0"), Wait(0.4)]);
    s.extend(click("tab1"));
    s.extend([Move("seg:Slow"), Wait(1.0)]);
    s.extend(shot("tooltip_search"));
    s.extend(click("tab2"));
    s.extend([Move("qp"), Wait(1.0)]);
    s.extend(shot("tooltip_qp"));
    // The pointer can go into the tooltip and press its button.
    s.extend([Move("more:#file-quality"), Wait(0.6)]);
    s.push(ExpectShown("more:#file-quality", true));
    s.extend(shot("tooltip_inside"));
    s.extend(click("more:#file-quality"));
    s.push(Wait(0.3));
    s.extend(click("tab0"));
    s.push(Wait(0.3));
    // Opens nothing under test (platform::DRY_RUN), only logs the page.
    s.extend(click("info:#blur-amount"));
    s.push(Wait(0.3));
    s.extend(click("seg:Classic"));
    s.push(Wait(0.4));
    s.extend(shot("classic"));
    s.extend(close());
    s
}

fn tabs_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadFake(6)), Wait(0.8)];
    s.extend(click("row1"));
    // The table frame and the toolbar above it share the queue's right margin.
    s.push(ExpectSameRight("table", "btn:Clear all"));
    tab_shots(
        &mut s,
        &["blur", "flow", "encoder", "output", "log", "blur_flow"],
    );
    // A reduced output rate: the 120 fps clip (row 4) shows "-> 60 fps" in its Blur plan and
    // in the Log tab's preview.
    s.extend(click("tab2"));
    s.extend(click("seg:60 fps"));
    s.push(expect("output_fps", "60"));
    s.extend(click("row4"));
    s.extend(click("tab4"));
    s.push(Wait(0.5));
    s.extend(shot("log_60fps"));
    s.extend(click("tab2"));
    s.extend(click("seg:Source"));
    s.push(expect("output_fps", "0"));
    s.extend(click("row1"));
    // The log of a run in progress, for the selected rendering row.
    s.extend([Do(Cmd::LoadMixed(12)), Wait(0.8)]);
    s.extend(click("row0"));
    s.extend(click("tab4"));
    s.extend([Wait(0.5), log("log_mixed")]);
    s.extend(shot("log_mixed"));
    s.extend([Do(Cmd::FinishMixed), Wait(0.5)]);
    s.extend([Do(Cmd::Resize(960, 560)), Wait(1.2), log("min")]);
    s.push(ExpectSameRight("table", "btn:Clear all"));
    tab_shots(
        &mut s,
        &[
            "min_blur",
            "min_flow",
            "min_encoder",
            "min_output",
            "min_log",
            "min_blur_flow",
        ],
    );
    s.extend([Do(Cmd::Resize(960, 1150)), Wait(1.2), log("tall")]);
    s.push(ExpectSameRight("table", "btn:Clear all"));
    tab_shots(
        &mut s,
        &[
            "tall_blur",
            "tall_flow",
            "tall_encoder",
            "tall_output",
            "tall_log",
            "tall_blur_flow",
        ],
    );
    s.extend(close());
    s
}

fn expect(key: &'static str, want: &'static str) -> Step {
    Step::Do(Cmd::Expect(key, want, true))
}

fn settings_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadFake(4)), Wait(0.6)];
    // ---- Blur
    s.extend(click("tab0"));
    // (a first start opens with Flow blur)
    s.extend(click("seg:Classic"));
    s.push(Wait(0.5));
    s.push(ExpectShown("blur_amount", false));
    s.extend(click("advanced"));
    s.extend([Wait(0.3), ExpectShown("blur_amount", true)]);
    s.extend(click("preset:Smooth"));
    s.extend([
        expect("multiplier", "6"),
        expect("mixer", "\"linear\""),
        expect("view.preset", "\"Smooth\""),
    ]);
    s.extend(click("preset:Soft"));
    s.extend([expect("multiplier", "4"), expect("mixer", "\"hermite\"")]);
    s.extend([
        ButtonAt("multiplier", 1.0, true),
        Wait(0.05),
        ButtonAt("multiplier", 1.0, false),
        Wait(0.3),
        expect("multiplier", "16"),
        expect("view.preset", "\"Custom\""),
    ]);
    s.extend(click("mixer"));
    s.push(Wait(0.3));
    s.extend(click("mixer=Linear - more blur"));
    s.push(expect("mixer", "\"linear\""));
    s.extend([
        ButtonAt("blur_amount", 0.0, true),
        Wait(0.05),
        ButtonAt("blur_amount", 0.0, false),
        Wait(0.3),
    ]);
    s.push(expect("blur_amount", "0.25"));
    s.extend([
        ButtonAt("blur_amount", 1.0, true),
        Wait(0.05),
        ButtonAt("blur_amount", 1.0, false),
        Wait(0.3),
    ]);
    s.push(expect("blur_amount", "2.0"));
    s.extend(click("preset:Clean"));
    s.extend([
        expect("multiplier", "4"),
        expect("blur_amount", "1.0"),
        expect("view.preset", "\"Clean\""),
    ]);
    s.push(ExpectShown("hud_protect", false));
    s.extend(click("seg:Flow blur"));
    s.extend([
        Wait(0.3),
        expect("engine", "\"native\""),
        ExpectShown("hud_protect", true),
    ]);
    s.extend(click("preset:Long"));
    s.extend([
        expect("blur_amount", "2.0"),
        expect("max_samples", "48"),
        expect("view.preset", "\"Long\""),
    ]);
    s.extend(click("preset:Short"));
    s.extend([
        expect("blur_amount", "1.0"),
        expect("max_samples", "32"),
        expect("view.preset", "\"Short\""),
    ]);
    // the three modes; Speed brings its own number of samples
    s.extend(click("mode:Speed"));
    s.extend([
        expect("mode", "\"speed\""),
        expect("max_samples", "24"),
        expect("view.preset", "\"Short\""),
    ]);
    s.extend(click("mode:Quality"));
    s.extend([
        expect("mode", "\"quality\""),
        expect("max_samples", "32"),
        ExpectShown("reset", false),
    ]);
    s.extend([
        ButtonAt("max_samples", 1.0, true),
        Wait(0.05),
        ButtonAt("max_samples", 1.0, false),
        Wait(0.3),
        expect("max_samples", "64"),
        ExpectShown("reset", true),
    ]);
    // samples picked by hand stay when the mode changes
    s.extend(click("mode:Balanced"));
    s.extend([expect("mode", "\"balanced\""), expect("max_samples", "64")]);
    s.extend(click("reset"));
    s.extend([
        expect("max_samples", "32"),
        expect("view.preset", "\"Short\""),
        Wait(0.2),
        ExpectShown("reset", false),
    ]);
    s.extend(click("seg:Gaussian"));
    s.push(expect("weighting", "\"gaussian\""));
    s.extend(click("hud_protect"));
    s.extend([
        expect("hud_protect", "false"),
        Wait(0.2),
        ExpectEnabled("hud_sensitivity", false),
        ExpectEnabled("ai_masking", false),
    ]);
    s.extend(click("hud_protect"));
    s.extend([
        expect("hud_protect", "true"),
        Wait(0.2),
        ExpectEnabled("hud_sensitivity", true),
    ]);
    s.extend(click("ai_masking"));
    s.extend([
        expect("ai_masking", "true"),
        Wait(0.2),
        ExpectEnabled("hud_sensitivity", false),
    ]);
    s.extend(click("ai_masking"));
    s.extend([
        expect("ai_masking", "false"),
        Wait(0.2),
        ExpectEnabled("hud_sensitivity", true),
    ]);
    s.extend([
        ButtonAt("hud_sensitivity", 1.0, true),
        Wait(0.05),
        ButtonAt("hud_sensitivity", 1.0, false),
        Wait(0.3),
    ]);
    s.push(expect("hud_sensitivity", "1.0"));
    s.extend(click("artifact_guard"));
    s.push(expect("artifact_guard", "false"));
    s.extend(click("linear_light"));
    s.push(expect("linear_light", "true"));
    s.extend(click("jitter"));
    s.push(expect("jitter", "false"));
    s.extend(click("seg:Classic"));
    s.extend([
        Wait(0.3),
        expect("engine", "\"fruc\""),
        ExpectShown("hud_protect", false),
    ]);
    // ---- Flow
    s.extend(click("tab1"));
    s.extend(click("seg:Slow"));
    s.push(expect("flow_quality", "\"slow\""));
    s.extend(click("seg:2"));
    s.push(expect("grid", "2"));
    s.extend(click("device_index+"));
    s.push(expect("device_index", "1"));
    s.extend(click("device_index-"));
    s.push(expect("device_index", "0"));
    // ---- Encoder
    s.extend(click("tab2"));
    s.extend(click("codec"));
    s.push(Wait(0.3));
    s.extend(click("codec=AV1 - best compression / newer"));
    s.push(expect("codec", "\"av1\""));
    s.extend([
        ButtonAt("qp", 0.0, true),
        Wait(0.05),
        ButtonAt("qp", 0.0, false),
        Wait(0.3),
    ]);
    s.push(expect("qp", "18"));
    s.extend([
        ButtonAt("qp", 1.0, true),
        Wait(0.05),
        ButtonAt("qp", 1.0, false),
        Wait(0.3),
    ]);
    s.push(expect("qp", "40"));
    // Keyboard: a focused slider steps with the arrow keys.
    s.extend([
        Focus("qp"),
        Wait(0.2),
        KeyTap(Key::ArrowLeft, NONE),
        KeyTap(Key::ArrowLeft, NONE),
        Wait(0.3),
    ]);
    s.push(expect("qp", "38"));
    // Output frame rate: each segment, then back to the source's rate.
    s.extend(click("seg:60 fps"));
    s.push(expect("output_fps", "60"));
    s.extend([Wait(0.4)]);
    s.extend(shot("encoder_60fps"));
    s.extend(click("seg:30 fps"));
    s.push(expect("output_fps", "30"));
    s.extend(click("seg:Source"));
    s.push(expect("output_fps", "0"));
    // ---- Output
    s.extend(click("tab3"));
    s.push(ExpectEnabled("browse_output", false));
    // Unticked with no folder: the dialog is asked for, and its "cancelled" ticks it again.
    s.extend(click("same_dir"));
    s.extend([Wait(0.3), expect("output_same_as_source", "true")]);
    s.extend(click("auto_mp4"));
    s.extend([
        expect("auto_mp4", "false"),
        Wait(0.2),
        ExpectEnabled("keep_intermediate", false),
    ]);
    s.extend(click("auto_mp4"));
    s.extend([
        expect("auto_mp4", "true"),
        Wait(0.2),
        ExpectEnabled("keep_intermediate", true),
    ]);
    s.extend(click("keep_intermediate"));
    s.push(expect("keep_intermediate", "true"));
    for _ in 0..4 {
        s.extend(click("parallel_jobs+"));
    }
    s.push(expect("parallel_jobs", "4"));
    s.extend(click("parallel_jobs-"));
    s.push(expect("parallel_jobs", "3"));
    s.extend(click("low_priority"));
    s.push(expect("low_priority", "false"));
    s.extend(click("play_sound"));
    s.push(expect("ui.play_sound", "false"));
    s.extend(click("open_folder_when_done"));
    s.push(expect("ui.open_folder_when_done", "true"));
    s.extend(click("update_on_startup"));
    s.push(expect("ui.update.check_on_startup", "true"));
    // ---- Log
    s.extend(click("row0"));
    s.extend(click("tab4"));
    s.extend([
        Wait(0.4),
        ExpectShown("log_command", true),
        ExpectShown("log_view", true),
    ]);
    s.extend(click("copy_command"));
    s.push(expect("view.status", "\"Command copied to clipboard\""));
    s.extend(click("open_log_folder"));
    s.extend([
        Wait(1.3),
        log("settings_done"),
        Do(Cmd::CheckSaved),
        expect("ui.settings_tab", "4"),
    ]);
    // Ctrl+Enter renders (the fake run), Stop ends it.
    s.extend([
        KeyTap(Key::Enter, CTRL),
        Until(Cond::Running, 5.0),
        Wait(0.5),
    ]);
    s.push(expect("view.running", "true"));
    s.extend(click("btn:Stop"));
    s.extend([Until(Cond::NotRunning, 20.0), Wait(0.3), log("stopped")]);
    s.extend(close());
    s
}

fn real_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::AddFiles), Wait(0.2), log("real_added")];
    s.extend(shot("real_analysing"));
    s.extend([
        Until(Cond::AllReady, 60.0),
        Until(Cond::CanRender, 60.0),
        Wait(0.5),
    ]);
    s.push(log("real_ready"));
    s.extend(shot("real_ready"));
    s.extend(click("btn:Render"));
    s.extend([
        Until(Cond::AnyRendering, 30.0),
        Wait(0.6),
        log("real_rendering"),
    ]);
    s.extend(shot("real_rendering"));
    s.extend([Until(Cond::NotRunning, 300.0), Wait(0.5), log("real_done")]);
    s.push(Do(Cmd::ExpectAllDone));
    s.extend(shot("real_done"));
    s.extend(click("row0"));
    s.extend(click("tab4"));
    s.push(Wait(0.5));
    s.extend(shot("real_log"));
    s.extend(close());
    s
}

/// Unusual inputs and the frame rate on fake rows, at the default and the minimum size: the
/// "Use HEVC or AV1" / "Use Flow blur" pills of rows the Classic engine cannot render (shown
/// when the files are added, gone when the codec or engine changes), the Source column's
/// short forms (portrait, HDR), the Log tab's preview (rate, notes, the remux with rotation
/// and every audio track), and Flow blur at 60 fps (the 120 fps row gets "-> 60 fps").
fn odd_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadFake(9)), Wait(0.8)];
    s.extend(click("tab0"));
    s.extend(click("seg:Classic"));
    s.extend(click("seg:H.264"));
    s.extend(click("row2"));
    s.push(log("odd_classic"));
    s.extend(shot("odd_classic"));
    s.extend([Move("progress2"), Wait(1.2)]);
    s.extend(shot("odd_pill_tip"));
    s.extend([Move("tab0"), Wait(0.4)]);
    s.extend(click("tab4"));
    s.push(Wait(0.6));
    s.extend(shot("odd_log_phone"));
    s.push(Move("table"));
    s.extend([
        Wheel("table", -120.0),
        Wait(0.4),
        Wheel("table", -120.0),
        Wait(0.4),
    ]);
    s.extend([Wheel("table", -120.0), Wait(0.6)]);
    s.extend(click("row7"));
    s.push(Wait(0.6));
    s.extend(shot("odd_log_interlaced"));
    s.push(Move("table"));
    for _ in 0..6 {
        s.extend([Wheel("table", 120.0), Wait(0.1)]);
    }
    // HEVC: the HDR row can render now; the 4:2:2 row still needs Flow blur.
    s.extend(click("seg:H.265"));
    s.extend([Wait(0.4), expect("codec", "\"hevc\"")]);
    s.extend(shot("odd_hevc"));
    // Flow blur: nothing is refused; 60 fps output.
    s.extend(click("tab0"));
    s.extend(click("seg:Flow blur"));
    s.extend(click("tab2"));
    s.extend(click("seg:60 fps"));
    s.extend([
        Wait(0.4),
        expect("output_fps", "60"),
        expect("engine", "\"native\""),
    ]);
    s.extend(click("row4"));
    s.push(Wait(0.4));
    s.extend(shot("odd_flow_60fps_encoder"));
    s.extend(click("tab4"));
    s.push(Wait(0.6));
    s.extend(shot("odd_flow_60fps_log"));
    s.extend([Do(Cmd::Resize(960, 560)), Wait(1.2), log("odd_min")]);
    s.extend(click("row2"));
    s.push(Wait(0.4));
    s.extend(shot("odd_min_flow_log"));
    // A tab click right after a shot is sometimes lost by the unfocused window: click
    // twice (idempotent).
    s.push(Wait(0.5));
    s.extend(click("tab2"));
    s.extend(click("tab2"));
    s.push(Wait(0.4));
    // Compact Frame rate row with all four segments (120 fps included).
    s.extend(shot("odd_min_flow_encoder"));
    s.extend(click("seg:Source"));
    s.extend(click("tab0"));
    s.extend(click("tab0"));
    s.extend(click("seg:Classic"));
    s.extend(click("seg:H.264"));
    s.push(Wait(0.4));
    s.extend(shot("odd_min_classic"));
    // The Classic Frame rate row on its own; 120 fps has nothing to lower in these clips.
    s.push(Wait(0.5));
    s.extend(click("tab2"));
    s.extend(click("tab2"));
    s.extend(click("seg:120 fps"));
    s.extend([Wait(0.4), expect("output_fps", "0")]);
    s.extend(click("seg:60 fps"));
    s.extend([Wait(0.4), expect("output_fps", "60")]);
    s.extend(shot("odd_min_classic_encoder"));
    s.extend(close());
    s
}

/// Flow blur through the real queue at 60 fps (`FMB_SELFTEST_FILES`: short clips, e.g. a
/// 120 fps one and an HDR one): the preview, one render, then the Log tab with the engine's
/// own lines (notices, the decode/encode children's stderr, the summary).
fn real_flow_log_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::AddFiles), Wait(0.2)];
    s.extend([Until(Cond::AllReady, 60.0), Wait(0.3)]);
    s.extend(click("tab0"));
    s.extend(click("seg:Flow blur"));
    s.extend(click("tab2"));
    s.extend(click("seg:60 fps"));
    s.extend([
        Until(Cond::CanRender, 90.0),
        Wait(0.6),
        expect("engine", "\"native\""),
        expect("output_fps", "60"),
    ]);
    s.extend(click("row0"));
    s.extend(click("tab4"));
    s.push(Wait(0.6));
    s.extend(shot("rfl_preview"));
    s.extend(click("btn:Render"));
    s.extend([Until(Cond::AnyRendering, 30.0), Wait(1.0)]);
    s.extend(shot("rfl_rendering"));
    s.extend([Until(Cond::NotRunning, 300.0), Wait(0.8), log("rfl_done")]);
    s.push(Do(Cmd::ExpectAllDone));
    s.extend(shot("rfl_log"));
    s.extend([Do(Cmd::Resize(960, 560)), Wait(1.2)]);
    s.extend(shot("rfl_min_log"));
    s.extend(close());
    s
}

/// Flow blur on fake rows: the Blur plan and output names of Flow blur rows, the Log tab's
/// preview, a run, the summary line, Show in folder (logged, not performed) and Render again.
fn flow_fake_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(1.0), Do(Cmd::LoadFake(6)), Wait(0.8)];
    s.extend(click("tab0"));
    s.extend(click("seg:Flow blur"));
    s.extend(click("seg:H.265"));
    s.extend([
        Wait(0.4),
        expect("engine", "\"native\""),
        expect("codec", "\"hevc\""),
    ]);
    s.extend(click("row1"));
    s.push(log("flow_fake_ready"));
    s.extend(shot("flow_fake_queue"));
    s.extend(click("tab4"));
    s.extend([Wait(0.5), ExpectShown("log_command", true)]);
    s.extend(shot("flow_fake_log_preview"));
    s.extend(click("btn:Render"));
    s.extend([
        Until(Cond::Running, 5.0),
        Until(Cond::NotRunning, 120.0),
        Wait(0.5),
        log("flow_fake_done"),
    ]);
    s.extend(shot("flow_fake_done"));
    s.extend(right_click("row0"));
    s.push(Wait(0.4));
    s.extend(shot("flow_fake_menu"));
    s.extend(click("menu:Show in folder"));
    s.extend([Wait(0.3), log("flow_fake_revealed")]);
    s.extend(right_click("row0"));
    s.push(Wait(0.4));
    s.extend(click("menu:Render again"));
    s.extend([
        Until(Cond::AnyRendering, 10.0),
        Until(Cond::NotRunning, 60.0),
        Wait(0.5),
        log("flow_fake_again"),
    ]);
    s.extend(close());
    s
}

/// Flow blur through the real queue (`FMB_SELFTEST_FILES`, one short clip): the tabs with
/// real support detection, a full render with the queue state logged every 0.25 s, then a
/// Render again ended by Skip and one ended by Stop.
fn real_flow_script() -> Vec<Step> {
    use Step::*;
    let mut s = vec![Wait(0.8), Do(Cmd::AddFiles), Wait(0.2)];
    s.extend([Until(Cond::AllReady, 60.0), Wait(0.3)]);
    s.extend(click("tab0"));
    s.extend(click("seg:Flow blur"));
    s.extend(click("seg:H.265"));
    s.extend([
        Until(Cond::CanRender, 90.0),
        Wait(0.6),
        expect("engine", "\"native\""),
        expect("codec", "\"hevc\""),
    ]);
    s.extend(click("row0"));
    s.push(log("real_flow_ready"));
    s.extend(shot("real_flow_blur"));
    s.extend(click("tab1"));
    s.push(Wait(0.4));
    s.extend(shot("real_flow_flow"));
    s.extend(click("tab2"));
    s.push(Wait(0.4));
    s.extend(shot("real_flow_encoder"));
    s.extend(click("tab4"));
    s.push(Wait(0.6));
    s.extend(shot("real_flow_log_preview"));
    s.extend(click("btn:Render"));
    s.push(Until(Cond::AnyRendering, 30.0));
    for i in 0..48 {
        s.extend([Wait(0.25), log("real_flow_progress")]);
        if i == 4 {
            s.push(Do(Cmd::Shot("real_flow_rendering")));
        }
    }
    s.extend([
        Until(Cond::NotRunning, 300.0),
        Wait(0.5),
        log("real_flow_done"),
    ]);
    s.push(Do(Cmd::ExpectAllDone));
    s.extend(shot("real_flow_done"));
    // Render again, Skip once it renders: the row keeps what was rendered.
    s.extend(right_click("row0"));
    s.push(Wait(0.4));
    s.extend(click("menu:Render again"));
    s.extend([Until(Cond::MidRender, 30.0), log("real_flow_before_skip")]);
    s.extend(click("btn:Skip"));
    s.extend([
        Until(Cond::NotRunning, 60.0),
        Wait(0.5),
        log("real_flow_skipped"),
    ]);
    s.extend(shot("real_flow_skipped"));
    s.extend([Wait(2.0), log("real_flow_skip_settled")]);
    // Render again, Stop once it renders: the row is cancelled, nothing kept.
    s.extend(right_click("row0"));
    s.push(Wait(0.4));
    s.extend(click("menu:Render again"));
    s.extend([Until(Cond::MidRender, 30.0), log("real_flow_before_stop")]);
    s.extend(click("btn:Stop"));
    s.extend([
        Until(Cond::NotRunning, 60.0),
        Wait(0.5),
        log("real_flow_stopped"),
    ]);
    s.extend(shot("real_flow_stopped"));
    s.extend([Wait(3.0), log("real_flow_stop_settled")]);
    s.extend(close());
    s
}

/// A file "dropped" by the script (egui-winit's own type is private).
#[derive(Debug)]
struct TestFile(std::path::PathBuf);

impl egui::DroppedFile for TestFile {
    fn path(&self) -> &std::path::Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.0).map_err(|e| e.to_string())
    }
}

fn wheel(dy: f32) -> Event {
    Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: Vec2::new(0.0, dy),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
        modifiers: NONE,
    }
}

fn push_button(
    raw: &mut egui::RawInput,
    pos: Pos2,
    button: PointerButton,
    m: Modifiers,
    pressed: bool,
) {
    raw.events.push(Event::ModifiersChanged(m));
    raw.events.push(Event::PointerMoved(pos));
    raw.events.push(Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: m,
    });
}

impl SelfTest {
    /// The script named by `FMB_SELFTEST`, if any.
    pub fn from_env() -> Option<Self> {
        let script = std::env::var("FMB_SELFTEST").ok()?;
        let steps = match script.as_str() {
            "shots" => shots_script(),
            "main" => main_script(),
            "looks" => looks_script(),
            "cut" => cut_script(false),
            "big" => big_script(),
            "real_cut" => cut_script(true),
            "photo" => photo_script(),
            "effects" => effects_script(),
            "meter" => meter_script(),
            "locked" => locked_script(),
            "ai" => ai_script(),
            "cards" => cards_script(),
            "checking" => checking_script(),
            "real_photo" => photo_cut_script(),
            "real_smooth" => real_smooth_script(),
            "tabs" => tabs_script(),
            "settings" => settings_script(),
            "presets" => presets_script(),
            "first" => first_script(),
            "real" => real_script(),
            "real_flow" => real_flow_script(),
            "flow_fake" => flow_fake_script(),
            "odd" => odd_script(),
            "real_flow_log" => real_flow_log_script(),
            "update" => update_script(),
            "idle" => vec![Step::Wait(0.5), Step::Do(Cmd::LoadFake(300)), log("loaded")],
            "hover" => {
                // Pointer moves with short pauses only: every step waits on a repaint timer
                // while hover animations run (catches lost delayed repaints).
                let mut s = vec![
                    Step::Wait(0.5),
                    Step::Do(Cmd::LoadFake(60)),
                    Step::Wait(0.5),
                ];
                for i in 0..150 {
                    let w = ["btn:Render", "seg:AV1", "row2", "btn:Add folder", "tab1"][i % 5];
                    s.extend([Step::Move(w), Step::Wait(0.03 + (i % 4) as f32 * 0.01)]);
                }
                s.extend([
                    log("hover_done"),
                    Step::Do(Cmd::RequestClose),
                    Step::Wait(5.0),
                ]);
                s
            }
            "scroll" => {
                // 5000 rows, then a wheel tick every 50 ms for 20 s (virtualisation check).
                let mut s = vec![
                    Step::Wait(0.5),
                    Step::Do(Cmd::LoadFake(5000)),
                    Step::Wait(1.0),
                ];
                s.push(log("loaded"));
                for i in 0..400 {
                    let dy = if (i / 100) % 2 == 0 { -120.0 } else { 120.0 };
                    s.extend([Step::Wheel("table", dy), Step::Wait(0.05)]);
                }
                s.push(log("scrolled"));
                s
            }
            "progress" => {
                let mut s = vec![
                    Step::Wait(0.5),
                    Step::Do(Cmd::LoadFake(300)),
                    Step::Wait(0.5),
                ];
                s.extend(click("btn:Render"));
                s.push(log("started"));
                s
            }
            other
                if other.starts_with("b_")
                    || other == "real_gone"
                    || other == "real_hdr"
                    || other == "real_short" =>
            {
                bugs::script(other).unwrap_or_default()
            }
            other => {
                fail(&format!("unknown script {other:?}"));
                return None;
            }
        };
        log::info!("selftest: script {script}, {} steps", steps.len());
        Some(Self {
            script,
            steps,
            next: 0,
            resume_at: Instant::now(),
            until_deadline: None,
            scrolls: 0,
            last_aim: None,
            hovering: false,
            monkey: (0, 0),
            later: Default::default(),
        })
    }

    /// Scripts that run on fake rows instead of the real queue.
    pub fn uses_fake_queue(&self) -> bool {
        !self.script.starts_with("real")
    }

    /// When the next step is due (the app asks for a repaint then).
    pub fn next_due(&self) -> Option<Duration> {
        if self.next >= self.steps.len() {
            return None;
        }
        if self.until_deadline.is_some() {
            // Conditions are re-checked when the app repaints anyway; poll slowly as a backstop.
            return Some(Duration::from_millis(250));
        }
        Some(self.resume_at.saturating_duration_since(Instant::now()))
    }

    /// Runs the steps that are due; returns what the app must do.
    pub fn inject(
        &mut self,
        ctx: &egui::Context,
        raw: &mut egui::RawInput,
        cond: &dyn Fn(Cond) -> bool,
    ) -> Vec<Cmd> {
        let mut cmds = Vec::new();
        // Keyboard input only reaches widgets of a focused window; the test window must not
        // take the real focus, so it pretends to have it.
        raw.focused = true;
        if self.hovering {
            raw.hovered_files.push(egui::HoveredFile {
                path: Some("C:/clips/dragged.mp4".into()),
                ..Default::default()
            });
            // Hovered files are input of every frame, not an event.
            ctx.request_repaint();
        }
        while let Some(step) = self.steps.get(self.next).cloned() {
            let now = Instant::now();
            if now < self.resume_at {
                break;
            }
            // Bring the widget a pointer step aims at into view first (the settings panel
            // scrolls): wheel over its scroll area until its centre is visible.
            let aimed = match &step {
                Step::Move(w) | Step::Button(w, ..) | Step::ButtonAt(w, ..) => probed(ctx, w),
                _ => None,
            };
            if let Some(p) = aimed
                && self.scrolls < 80
            {
                let visible = p.clip.shrink2(Vec2::new(0.0, 12.0));
                if !visible.contains(p.rect.center()) {
                    self.scrolls += 1;
                    log::debug!("selftest: scrolling {:?} into view of {:?}", p.rect, p.clip);
                    let dy = if p.rect.center().y > visible.bottom() {
                        -60.0
                    } else {
                        60.0
                    };
                    // Scroll areas often clip only vertically: stay in the widget's column.
                    let x = p.rect.center().x.clamp(p.clip.left(), p.clip.right());
                    raw.events
                        .push(Event::PointerMoved(Pos2::new(x, p.clip.center().y)));
                    raw.events.push(wheel(dy));
                    self.last_aim = None;
                    self.resume_at = now + Duration::from_millis(60);
                    break;
                }
                // Scrolling animates: only aim once the widget stopped moving.
                if self.last_aim != Some(p.rect) {
                    self.scrolls += 1;
                    self.last_aim = Some(p.rect);
                    self.resume_at = now + Duration::from_millis(40);
                    break;
                }
            }
            self.last_aim = None;
            self.scrolls = 0;
            let at = |name: &str| probed(ctx, name).map(|r| r.rect.center());
            let mut missing = |name: &str| {
                cmds.push(Cmd::Fail(format!("no widget '{name}' on screen")));
                Pos2::new(1.0, 1.0)
            };
            match step {
                Step::Wait(s) => self.resume_at = now + Duration::from_secs_f32(s),
                Step::Until(c, timeout) => {
                    let deadline = *self
                        .until_deadline
                        .get_or_insert(now + Duration::from_secs_f32(timeout));
                    if !cond(c) {
                        if now < deadline {
                            break;
                        }
                        cmds.push(Cmd::Fail(format!("timed out waiting for {c:?}")));
                    }
                    self.until_deadline = None;
                }
                Step::Move(w) => {
                    let p = at(w).unwrap_or_else(|| missing(w));
                    raw.events.push(Event::PointerMoved(p));
                }
                Step::Button(w, button, m, pressed) => {
                    let pos = at(w).unwrap_or_else(|| missing(w));
                    log::debug!("selftest: {button:?} {pressed} on '{w}' at {pos:?}");
                    push_button(raw, pos, button, m, pressed);
                }
                Step::ButtonAt(w, fx, pressed) => {
                    let pos = probed(ctx, w).map_or_else(
                        || missing(w),
                        |p| Pos2::new(p.rect.left() + fx * p.rect.width(), p.rect.center().y),
                    );
                    push_button(raw, pos, PointerButton::Primary, NONE, pressed);
                }
                Step::Press(w, fx, fy, pressed) => {
                    let pos = probed(ctx, w).map_or_else(|| missing(w), |p| at_part(&p, fx, fy));
                    push_button(raw, pos, PointerButton::Primary, NONE, pressed);
                }
                Step::ShiftDown => {
                    raw.events.push(Event::Key {
                        key: Key::ArrowDown,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: Modifiers::SHIFT,
                    });
                    self.next += 1;
                    break;
                }
                Step::MoveAt(w, fx, fy) => {
                    let pos = probed(ctx, w).map_or_else(|| missing(w), |p| at_part(&p, fx, fy));
                    raw.events.push(Event::PointerMoved(pos));
                }
                Step::Monkey(seed, n) => {
                    if self.monkey.0 == 0 {
                        self.monkey = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, 0);
                    }
                    if let Some((ms, ev)) = self.later.pop_front() {
                        raw.events.extend(ev);
                        self.resume_at = now + Duration::from_millis(ms);
                        break;
                    }
                    if self.monkey.1 < n {
                        self.monkey_step(ctx, &mut cmds);
                        self.resume_at = now + Duration::from_millis(4);
                        break;
                    }
                }
                Step::ExpectShown(w, want) => {
                    if probed(ctx, w).is_some() == want {
                        log::info!("CHECK ok: '{w}' shown={want}");
                    } else {
                        cmds.push(Cmd::Fail(format!("'{w}' shown should be {want}")));
                    }
                }
                Step::ExpectSameRight(a, b) => match (probed(ctx, a), probed(ctx, b)) {
                    (Some(pa), Some(pb)) if (pa.rect.right() - pb.rect.right()).abs() <= 1.0 => {
                        log::info!("CHECK ok: '{a}' and '{b}' end at x={:.1}", pa.rect.right());
                    }
                    (Some(pa), Some(pb)) => cmds.push(Cmd::Fail(format!(
                        "'{a}' ends at x={:.1} but '{b}' at x={:.1}",
                        pa.rect.right(),
                        pb.rect.right()
                    ))),
                    _ => cmds.push(Cmd::Fail(format!("'{a}' or '{b}' is not on screen"))),
                },
                Step::Focus(w) => match probed(ctx, w).and_then(|p| p.id) {
                    Some(id) => ctx.memory_mut(|m| m.request_focus(id)),
                    None => cmds.push(Cmd::Fail(format!("can't focus '{w}'"))),
                },
                Step::ExpectFocused(w) => match probed(ctx, w) {
                    Some(p) if p.focused => log::info!("CHECK ok: '{w}' has the focus"),
                    Some(_) => cmds.push(Cmd::Fail(format!("'{w}' should have the focus"))),
                    None => cmds.push(Cmd::Fail(format!("no widget '{w}' on screen"))),
                },
                Step::ExpectEnabled(w, want) => match probed(ctx, w) {
                    Some(p) if p.enabled == want => {
                        log::info!("CHECK ok: '{w}' enabled={want}");
                    }
                    Some(_) => cmds.push(Cmd::Fail(format!("'{w}' enabled should be {want}"))),
                    None => cmds.push(Cmd::Fail(format!("no widget '{w}' on screen"))),
                },
                Step::KeyTap(key, m) => {
                    raw.events.push(Event::ModifiersChanged(m));
                    for pressed in [true, false] {
                        raw.events.push(Event::Key {
                            key,
                            physical_key: None,
                            pressed,
                            repeat: false,
                            modifiers: m,
                        });
                    }
                    raw.events.push(Event::ModifiersChanged(NONE));
                    // One key per frame, so each one is seen by the widget in focus.
                    self.next += 1;
                    break;
                }
                Step::Mods(m) => raw.events.push(Event::ModifiersChanged(m)),
                Step::Text(t) => raw.events.push(Event::Text(t.to_owned())),
                Step::Hover(on) => self.hovering = on,
                Step::DropFiles => {
                    let files = std::env::var("FMB_SELFTEST_FILES").unwrap_or_default();
                    for f in files.split(';').filter(|f| !f.is_empty()) {
                        raw.dropped_files
                            .push(std::sync::Arc::new(TestFile(f.into())));
                    }
                }
                Step::Wheel(w, dy) => {
                    if let Some(p) = at(w) {
                        raw.events.push(Event::PointerMoved(p));
                    }
                    raw.events.push(wheel(dy));
                }
                Step::Do(c) => cmds.push(c),
            }
            self.next += 1;
            if self.next == self.steps.len() {
                cmds.push(Cmd::Log("selftest_done"));
            }
        }
        cmds
    }
}

fn at_part(p: &Probe, fx: f32, fy: f32) -> Pos2 {
    Pos2::new(
        p.rect.left() + fx * p.rect.width(),
        p.rect.top() + fy * p.rect.height(),
    )
}

impl SelfTest {
    fn random(&mut self, n: usize) -> usize {
        let x = &mut self.monkey.0;
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        ((*x >> 20) as usize) % n.max(1)
    }

    /// One random thing to do, queued as events of the next frames.
    fn monkey_step(&mut self, ctx: &egui::Context, cmds: &mut Vec<Cmd>) {
        self.monkey.1 += 1;
        MONKEY.store(true, std::sync::atomic::Ordering::Relaxed);
        let step = self.monkey.1;
        // (never the network, never minimised: no frames come then)
        let names: Vec<(String, Probe)> = NAMES
            .lock()
            .map(|n| n.iter().cloned().collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
            .filter(|n| {
                !n.starts_with("update")
                    && n != "window:Minimise"
                    && n != "dialog:Yes"
                    && n != "window:Close"
            })
            .filter_map(|n| probed(ctx, &n).map(|p| (n, p)))
            .filter(|(_, p)| p.rect.intersect(p.clip).is_positive())
            .collect();
        if names.is_empty() {
            return;
        }
        let i = self.random(names.len());
        let (name, p) = &names[i];
        let r = p.rect.intersect(p.clip);
        let (fx, fy) = (
            self.random(100) as f32 / 100.0,
            self.random(100) as f32 / 100.0,
        );
        let pos = Pos2::new(r.left() + fx * r.width(), r.top() + fy * r.height());
        let mods = match self.random(8) {
            0 => CTRL,
            1 => Modifiers::SHIFT,
            _ => NONE,
        };
        let button = |pos, b, pressed, m| {
            vec![
                Event::ModifiersChanged(m),
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: b,
                    pressed,
                    modifiers: m,
                },
            ]
        };
        let what = self.random(100);
        let q = &mut self.later;
        let b = PointerButton::Primary;
        let kind = match what {
            0..45 => {
                q.push_back((4, button(pos, b, true, mods)));
                q.push_back((4, button(pos, b, false, mods)));
                "click"
            }
            45..52 => {
                for _ in 0..6 {
                    q.push_back((2, button(pos, b, true, NONE)));
                    q.push_back((2, button(pos, b, false, NONE)));
                }
                "spam"
            }
            52..60 => {
                q.push_back((4, button(pos, PointerButton::Secondary, true, NONE)));
                q.push_back((4, button(pos, PointerButton::Secondary, false, NONE)));
                "right"
            }
            60..70 => {
                let to = names[(i * 7 + step as usize) % names.len()].1.rect.center();
                q.push_back((4, button(pos, b, true, NONE)));
                for k in 1..5 {
                    q.push_back((4, vec![Event::PointerMoved(pos.lerp(to, k as f32 / 4.0))]));
                }
                q.push_back((4, button(to, b, false, NONE)));
                "drag"
            }
            70..88 => {
                let keys = [
                    Key::Escape,
                    Key::Enter,
                    Key::Tab,
                    Key::Delete,
                    Key::ArrowUp,
                    Key::ArrowDown,
                    Key::ArrowLeft,
                    Key::ArrowRight,
                    Key::Space,
                    Key::A,
                    Key::Menu,
                    Key::Home,
                    Key::Backspace,
                ];
                let k = keys[(step as usize * 5 + i) % keys.len()];
                q.push_back((4, vec![Event::ModifiersChanged(mods)]));
                for pressed in [true, false] {
                    q.push_back((
                        2,
                        vec![Event::Key {
                            key: k,
                            physical_key: None,
                            pressed,
                            repeat: false,
                            modifiers: mods,
                        }],
                    ));
                }
                log::info!("monkey {step}: key {k:?} {mods:?}");
                "key"
            }
            88..92 => {
                let t = [
                    "9999999999",
                    "-1",
                    "0:0",
                    "x",
                    "\u{1f525}\u{65e5}",
                    "1e999",
                    ".",
                ];
                q.push_back((4, vec![Event::Text(t[i % t.len()].into())]));
                "text"
            }
            92..95 => {
                q.push_back((
                    4,
                    vec![
                        Event::PointerMoved(pos),
                        wheel(if i.is_multiple_of(2) { 200.0 } else { -200.0 }),
                    ],
                ));
                "wheel"
            }
            95..97 => {
                let s = [
                    (960, 560),
                    (1400, 820),
                    (2300, 600),
                    (1000, 1200),
                    (2100, 1150),
                ][i % 5];
                cmds.push(Cmd::Resize(s.0, s.1));
                "resize"
            }
            97..99 => {
                cmds.push(Cmd::LoadFake([1, 3, 12][i % 3]));
                "load"
            }
            _ => {
                if names.iter().any(|(n, p)| n == "btn:Stop" && p.enabled) {
                    cmds.push(Cmd::RequestClose);
                }
                "close"
            }
        };
        q.push_back((4, vec![Event::ModifiersChanged(NONE)]));
        cmds.push(Cmd::Sane);
        log::info!("monkey {step}: {kind} {name:?} at {pos:?} {mods:?}");
    }
}

/// Widgets drawn over each other: each pair once.
/// Random clicks go on: Tab and Space reach the minimise button too, and a minimised window
/// draws no frames.
static MONKEY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn monkey() -> bool {
    MONKEY.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn overlaps(ctx: &egui::Context) -> Vec<String> {
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let names: Vec<String> = NAMES
        .lock()
        .map(|n| n.iter().cloned().collect())
        .unwrap_or_default();
    let now = ctx.cumulative_pass_nr();
    let w: Vec<(String, Rect)> = names
        .into_iter()
        .filter(|n| !n.starts_with("dialog") && !n.starts_with("menu") && !n.contains('='))
        .filter_map(|n| probed(ctx, &n).map(|p| (n, p)))
        .filter(|(_, p)| p.id.is_some() && now.saturating_sub(p.pass) <= 1)
        .map(|(n, p)| (n, p.rect.intersect(p.clip)))
        .filter(|(_, r)| r.is_positive())
        .collect();
    let mut out = Vec::new();
    for (i, (a, ra)) in w.iter().enumerate() {
        for (b, rb) in &w[i + 1..] {
            let x = ra.intersect(*rb);
            if x.is_positive() && x.width() > 4.0 && x.height() > 4.0 {
                let key = format!("{a} / {b}");
                if SEEN.lock().is_ok_and(|mut s| s.insert(key.clone())) {
                    out.push(format!(
                        "{key}: {ra:?} {rb:?} window {:?}",
                        ctx.content_rect().size()
                    ));
                }
            }
        }
    }
    out
}
