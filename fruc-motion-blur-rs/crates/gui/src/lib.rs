//! FRUC Motion Blur desktop app: start-up (taskbar identity, single instance, config,
//! window placement) and the hand-over to whichever host can draw the window.
//!
//! Test hooks: `FMB_CONFIG_DIR` (settings, log and single-instance identity),
//! `FMB_GUI_POS=x,y` (open at this physical-pixel position without ever taking focus),
//! `FMB_GUI_FORCE_RENDERER=gpu|cpu|auto`, `FMB_FAKE_NO_GPU=1`, and with the `selftest`
//! feature `FMB_SELFTEST=<script>` (see `selftest`; also `FMB_SELFTEST_ZOOM`).

/// Records a widget's rect for the self-test (`probe!(ctx, rect, "name{}", i)`); compiles
/// to nothing without the `selftest` feature.
#[macro_export]
macro_rules! probe {
    ($ctx:expr, $rect:expr, $($name:tt)+) => {{
        #[cfg(feature = "selftest")]
        $crate::selftest::record($ctx, format!($($name)+), $rect);
        #[cfg(not(feature = "selftest"))]
        let _ = (&$ctx, &$rect, format_args!($($name)+));
    }};
}

/// Records a widget for the self-test with its enabled state and the clip rect of the `Ui`
/// it is in (so the self-test can scroll it into view first):
/// `probe_ui!(ui, response, "name{}", i)`. Compiles to nothing without `selftest`.
#[macro_export]
macro_rules! probe_ui {
    ($ui:expr, $resp:expr, $($name:tt)+) => {{
        #[cfg(feature = "selftest")]
        $crate::selftest::record_widget($ui, &$resp, format!($($name)+));
        #[cfg(not(feature = "selftest"))]
        let _ = (&$ui, &$resp, format_args!($($name)+));
    }};
}

mod app;
mod backend;
mod bottom_bar;
mod cutter;
mod fx;
mod gpu_box;
mod host;
mod logging;
mod meter;
mod persist;
mod platform;
mod queue_view;
mod render_log;
#[cfg(feature = "selftest")]
mod selftest;
mod settings_view;
mod setup;
mod theme;
mod thumbs;
mod title_bar;
mod touch;
mod updates;
mod widgets;

use app::{App, AppInit};
use persist::{UiState, WindowState};
use std::path::PathBuf;

const DEFAULT_SIZE: [f32; 2] = [1400.0, 820.0];
const MIN_SIZE: [f32; 2] = [960.0, 560.0];

pub use setup::setup_main;

/// The app (`fruc-motion-blur.exe`).
pub fn app_main() -> std::process::ExitCode {
    // Before anything else (single instance, log, window): this may be the Flow blur worker
    // (fmb_flow's helper process).
    if let Some(code) = fmb_flow::worker_main() {
        return code;
    }
    // What Windows' list of apps starts for "Uninstall".
    if std::env::args_os()
        .nth(1)
        .is_some_and(|a| a == setup::UNINSTALL_ARG)
    {
        return setup::uninstall_main();
    }
    run_app();
    std::process::ExitCode::SUCCESS
}

fn run_app() {
    let files: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    // Before logging starts: a launch that only hands its files to the open window must not
    // rotate that window's log.
    let launch = platform::acquire_instance(&files);
    if let platform::Launch::Forwarded = launch {
        return;
    }
    logging::init();
    install_panic_hook();
    platform::keep_overlays_out();
    // Lets the uninstaller see that the app is open.
    fmb_core::hold_running_marker();
    log::info!(
        "FRUC Motion Blur {} starting, config {}",
        env!("CARGO_PKG_VERSION"),
        fmb_core::config_path().display()
    );
    let instance = match launch {
        platform::Launch::Primary(i) => Some(i),
        platform::Launch::Standalone(e) => {
            log::warn!("single instance unavailable, running standalone: {e}");
            None
        }
        platform::Launch::Forwarded => None,
    };
    platform::set_app_user_model_id();

    let first_start = fmb_core::Config::is_first_start()
        || (cfg!(feature = "selftest") && std::env::var_os("FMB_TEST_FIRST_START").is_some());
    let config = fmb_core::Config::load();
    let ui_state = UiState {
        map: config.ui.clone(),
    };
    let saved_window = ui_state.window();
    let init = AppInit {
        config,
        first_start,
        files,
        instance,
    };
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        host::startup::run(
            app::APP_NAME,
            || viewport(saved_window),
            move |ctx, renderer| App::new(ctx, renderer, init),
        )
    }));
    let Ok(result) = run else {
        report_crash();
        std::process::exit(1);
    };
    if let Err(e) = result {
        log::error!("could not open the window: {e}");
        // Never a native box under test (it would pop up on the user's screen).
        if test_placement().is_some() {
            std::process::exit(1);
        }
        rfd::MessageDialog::new()
            .set_title(app::APP_NAME)
            .set_level(rfd::MessageLevel::Error)
            .set_description(format!("Could not open the window: {e}"))
            .show();
    }
    #[cfg(feature = "selftest")]
    if selftest::failed() {
        log::error!("exit: a self-test check failed");
        std::process::exit(3);
    }
    log::info!("exit");
}

/// The last panic's message and place, for the message box shown once it has ended the app.
static LAST_PANIC: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Panics go to the log (the release exe has no console for stderr). Nothing is shown from
/// inside the hook: it runs in the middle of a window message, where a modal box would
/// pump messages into a panicking window; `main` shows it after the window is gone.
fn install_panic_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed");
        let what = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_owned());
        let location = info.location().map(ToString::to_string).unwrap_or_default();
        log::error!("panic in thread '{name}' at {location}: {what}");
        if let Ok(mut last) = LAST_PANIC.lock() {
            *last = Some(format!("{what}\n({location})"));
        }
        default(info);
    }));
}

/// The window ended with a panic (the app has saved its settings while it unwound). A GPU
/// failure (a driver reset or update: egui-wgpu panics when its device is gone) restarts the
/// app on the CPU renderer with the unfinished files; anything else is explained in a box,
/// instead of the window just vanishing.
fn report_crash() {
    let what = LAST_PANIC
        .lock()
        .ok()
        .and_then(|mut l| l.take())
        .unwrap_or_default();
    log::error!("the app stopped after a panic");
    if host::gpu_lost() || what.contains("wgpu") {
        log::error!("the GPU renderer failed; restarting on the CPU renderer");
        platform::relaunch_on_cpu(&app::take_unfinished());
        return;
    }
    // Never a native box under test (it would pop up on the user's screen).
    if platform::is_dry_run() || test_placement().is_some() {
        return;
    }
    rfd::MessageDialog::new()
        .set_title(app::APP_NAME)
        .set_level(rfd::MessageLevel::Error)
        .set_description(format!(
            "FRUC Motion Blur ran into an unexpected problem and has to close.\n\n{what}\n\n\
             Details are in {}",
            logging::log_path().display()
        ))
        .show();
}

/// Test placement from `FMB_GUI_POS`: `x,y` (physical pixels of the virtual desktop), or
/// `saved` to use the saved position; either way the window opens without taking focus.
enum TestPlacement {
    At(i32, i32),
    Saved,
    /// Set but unusable (not a position, or not on any monitor).
    Invalid,
}

fn test_placement() -> Option<TestPlacement> {
    let v = std::env::var("FMB_GUI_POS").ok()?;
    if v.trim().eq_ignore_ascii_case("saved") {
        return Some(TestPlacement::Saved);
    }
    let mut it = v.split(',').map(|s| s.trim().parse::<i32>().ok());
    Some(match (it.next().flatten(), it.next().flatten()) {
        (Some(x), Some(y)) => TestPlacement::At(x, y),
        _ => TestPlacement::Invalid,
    })
}

fn window_icon() -> egui::IconData {
    const SIZE: u32 = 64;
    egui::IconData {
        rgba: include_bytes!(concat!(env!("OUT_DIR"), "/window_icon.rgba")).to_vec(),
        width: SIZE,
        height: SIZE,
    }
}

/// The window as both hosts create it: saved size and place when still on a monitor.
fn viewport(saved: Option<WindowState>) -> egui::ViewportBuilder {
    let size = saved.map_or(DEFAULT_SIZE, |w| {
        [w.width.max(MIN_SIZE[0]), w.height.max(MIN_SIZE[1])]
    });
    let mut vb = egui::ViewportBuilder::default()
        .with_title(format!("{} {}", app::APP_NAME, env!("CARGO_PKG_VERSION")))
        // The app draws its own bar (title_bar.rs).
        .with_decorations(false)
        .with_inner_size(size)
        .with_min_inner_size(MIN_SIZE)
        .with_drag_and_drop(true)
        .with_icon(window_icon());
    if test_placement().is_some_and(|t| !matches!(t, TestPlacement::Saved)) {
        return at_test_place(vb, size);
    }
    if test_placement().is_some() {
        vb = vb.with_active(false);
    }
    if let Some(w) = saved {
        if let Some(pos) = restored_position(&w, platform::visible_on_monitor) {
            vb = vb.with_position(pos);
        }
        if w.maximized {
            vb = vb.with_maximized(true);
        }
    }
    vb
}

/// The window at the place `FMB_GUI_POS` names, without the focus; unchanged without it.
fn at_test_place(vb: egui::ViewportBuilder, size: [f32; 2]) -> egui::ViewportBuilder {
    match test_placement() {
        // winit shows the window with SW_SHOWNOACTIVATE when `active` is false. The physical
        // position becomes logical points with the scale of the monitor it is on, as for a
        // saved position.
        Some(TestPlacement::At(x, y)) => {
            let w = WindowState {
                position: Some((x, y)),
                width: size[0],
                height: 30.0,
                maximized: false,
            };
            match restored_position(&w, platform::visible_on_monitor) {
                Some(pos) => vb.with_position(pos).with_active(false),
                None => {
                    // Never fall back to the default place: that is the user's screen.
                    log::error!("FMB_GUI_POS {x},{y} is not on a monitor; not opening");
                    std::process::exit(2);
                }
            }
        }
        Some(TestPlacement::Invalid) => {
            log::error!("FMB_GUI_POS is not `x,y` or `saved`; not opening");
            std::process::exit(2);
        }
        Some(TestPlacement::Saved) => vb.with_active(false),
        None => vb,
    }
}

/// Where to put a window saved at `w`: its old place (in logical points of the monitor it is
/// on), or `None` (Windows' default place on the primary monitor) when that spot is no longer
/// on any connected monitor, e.g. the second screen was unplugged.
fn restored_position(
    w: &WindowState,
    visible: impl Fn(platform::PhysRect) -> Option<f32>,
) -> Option<[f32; 2]> {
    let (x, y) = w.position?;
    // Physical size is at least the logical one; only the title bar strip is tested.
    let rect = platform::PhysRect {
        x,
        y,
        w: w.width as i32,
        h: 30,
    };
    match visible(rect) {
        // Logical points are converted with the target monitor's scale.
        Some(scale) => Some([x as f32 / scale, y as f32 / scale]),
        None => {
            log::info!("saved window position {x},{y} is off-screen; using the default place");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_position_needs_a_connected_monitor() {
        let w = WindowState {
            position: Some((-2500, 60)),
            width: 1400.0,
            height: 820.0,
            maximized: false,
        };
        // A 125% monitor at the left: back to the same physical spot.
        let left = |r: platform::PhysRect| (r.x >= -2560 && r.x < 0).then_some(1.25);
        assert_eq!(restored_position(&w, left), Some([-2000.0, 48.0]));
        // That monitor was unplugged.
        assert_eq!(restored_position(&w, |_| None), None);
        let unplaced = WindowState {
            position: None,
            ..w
        };
        assert_eq!(restored_position(&unplaced, left), None);
        // The real monitors: nothing is ever 200 000 px to the left.
        let far = WindowState {
            position: Some((-200_000, 60)),
            ..w
        };
        assert_eq!(restored_position(&far, platform::visible_on_monitor), None);
    }
}
