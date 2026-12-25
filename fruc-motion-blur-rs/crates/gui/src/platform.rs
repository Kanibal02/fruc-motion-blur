//! Everything the UI asks of Windows, behind one small facade over fmb-shell (and a few
//! Win32 calls for monitor geometry). Shell calls that can block (COM, Explorer start-up,
//! clipboard retries) run on a short-lived thread so the UI never waits for them.
//!
//! With the self-test running, side effects that would reach outside the app (clipboard,
//! Explorer, players, sounds, raising the window) are logged instead of performed.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static DRY_RUN: AtomicBool = AtomicBool::new(false);

/// Log side effects instead of performing them (self-test).
#[cfg_attr(not(feature = "selftest"), allow(dead_code))]
pub fn set_dry_run(on: bool) {
    DRY_RUN.store(on, Ordering::SeqCst);
}

/// Whether side effects are being logged instead of performed (a self-test is running).
pub fn is_dry_run() -> bool {
    DRY_RUN.load(Ordering::SeqCst)
}

pub(crate) fn dry(what: &str, detail: &dyn std::fmt::Debug) -> bool {
    let on = DRY_RUN.load(Ordering::SeqCst);
    if on {
        log::info!("dry run: {what} {detail:?}");
    }
    on
}

fn in_background(name: &str, f: impl FnOnce() -> fmb_shell::Result<()> + Send + 'static) {
    let label = name.to_owned();
    let spawned = std::thread::Builder::new()
        .name(format!("shell-{name}"))
        .spawn(move || {
            if let Err(e) = f() {
                log::warn!("{label} failed: {e}");
            }
        });
    if let Err(e) = spawned {
        log::warn!("{name}: could not start a thread: {e}");
    }
}

/// Puts text on the clipboard (the ffmpeg command of a row).
pub fn copy_text(text: String) {
    if dry("copy text", &text.len()) {
        return;
    }
    in_background("copy-text", move || fmb_shell::clipboard::copy_text(&text));
}

/// Opens Explorer on the file's folder with the file selected.
pub fn reveal(path: &Path) {
    if dry("reveal", &path) {
        return;
    }
    let path = path.to_path_buf();
    in_background("reveal", move || fmb_shell::reveal_in_explorer(&path));
}

/// Opens the file with its default app (plays a video).
pub fn open(path: &Path) {
    if dry("open", &path) {
        return;
    }
    let path = path.to_path_buf();
    in_background("open", move || fmb_shell::open_with_default_app(&path));
}

/// Opens an http(s) page in the default browser (the release page).
pub fn open_url(url: &str) {
    if dry("open url", &url) {
        return;
    }
    let url = url.to_owned();
    in_background("open-url", move || fmb_shell::open_url(&url));
}

/// The system "OK" sound.
pub fn beep() {
    if dry("beep", &()) {
        return;
    }
    fmb_shell::beep();
}

/// Brings the window forward after another launch handed us files.
pub fn bring_to_front(hwnd: isize) {
    if dry("bring to front", &hwnd) {
        return;
    }
    if !fmb_shell::bring_to_front(hwnd) {
        log::info!("bring to front: Windows kept the foreground elsewhere");
    }
}

/// Test placement: un-minimises the window without activating it (`bring_to_front` would
/// take the foreground).
#[cfg(windows)]
pub fn show_no_activate(hwnd: isize) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{IsIconic, SW_SHOWNOACTIVATE, ShowWindow};
    let hwnd = hwnd as windows_sys::Win32::Foundation::HWND;
    // SAFETY: `hwnd` is our own live top-level window (from the host's window handle); the
    // calls only query and change its show state.
    unsafe {
        if IsIconic(hwnd) != 0 {
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        }
    }
}

#[cfg(not(windows))]
pub fn show_no_activate(_hwnd: isize) {}

/// Windows limits a command line to 32767 characters; keep room for the exe path.
const MAX_ARGS_CHARS: usize = 30_000;

/// Starts the app again on the CPU renderer with `files` (after the GPU stopped working).
/// Files that don't fit on one command line are left out (and logged).
pub fn relaunch_on_cpu(files: &[PathBuf]) {
    let fit = fitting_args(files, MAX_ARGS_CHARS);
    if fit.len() < files.len() {
        log::warn!(
            "relaunch: {} of {} files don't fit on the command line",
            files.len() - fit.len(),
            files.len()
        );
    }
    if dry("relaunch on the cpu renderer", &fit.len()) {
        return;
    }
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => {
            log::error!("relaunch: no exe path: {e}");
            return;
        }
    };
    match std::process::Command::new(&exe)
        .args(fit)
        .env("FMB_GUI_FORCE_RENDERER", "cpu")
        .spawn()
    {
        Ok(child) => log::info!("relaunched on the cpu renderer (pid {})", child.id()),
        Err(e) => log::error!("relaunch failed: {e}"),
    }
}

/// The leading `files` whose quoted paths fit in `max` characters of a command line.
fn fitting_args(files: &[PathBuf], max: usize) -> &[PathBuf] {
    let mut used = 0;
    let n = files
        .iter()
        .take_while(|f| {
            // Quotes and the separating space.
            used += f.as_os_str().len() + 3;
            used <= max
        })
        .count();
    &files[..n]
}

/// Taskbar grouping and the identity Windows uses for jump lists.
pub fn set_app_user_model_id() {
    if let Err(e) = fmb_shell::set_app_user_model_id(fmb_shell::APP_USER_MODEL_ID) {
        log::warn!("app user model id: {e}");
    }
}

/// Outcome of the single-instance check at start-up.
pub enum Launch {
    /// Another window took the files; this process should exit.
    Forwarded,
    /// We are the only instance.
    Primary(fmb_shell::Instance),
    /// The check failed (the reason is given); run standalone.
    Standalone(String),
}

/// Hands `files` to an already open window, or becomes the instance others hand files to.
///
/// A separate config folder (FMB_CONFIG_DIR) is a separate profile, so it gets its own
/// instance; this also keeps test windows from swallowing each other's launches.
pub fn acquire_instance(files: &[PathBuf]) -> Launch {
    let base = fmb_shell::APP_USER_MODEL_ID;
    let app_id = match std::env::var_os("FMB_CONFIG_DIR").filter(|v| !v.is_empty()) {
        Some(dir) => {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            dir.to_string_lossy().to_lowercase().hash(&mut h);
            format!("{base}-{:016x}", h.finish())
        }
        None => base.to_owned(),
    };
    match fmb_shell::acquire(&app_id, files) {
        Ok(fmb_shell::Startup::Forwarded) => Launch::Forwarded,
        Ok(fmb_shell::Startup::Primary(i)) => Launch::Primary(i),
        // Better a second window than files that silently go nowhere.
        Err(e) => Launch::Standalone(e.to_string()),
    }
}

/// Test placement (FMB_GUI_POS): the window must never become the active window, not
/// even when Windows would hand it the activation (another window closing, a stray click),
/// so tests on a second monitor can't take the keyboard from whoever is using the PC.
#[cfg(windows)]
pub fn never_activate(hwnd: isize) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GWL_EXSTYLE, GetWindowLongPtrW, SetWindowLongPtrW, WS_EX_NOACTIVATE,
    };
    let hwnd = hwnd as windows_sys::Win32::Foundation::HWND;
    // SAFETY: `hwnd` is our own live top-level window (from the host's window handle); the
    // calls only read and write its extended style.
    unsafe {
        let style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        if style & WS_EX_NOACTIVATE as isize == 0 {
            log::info!("test placement: setting WS_EX_NOACTIVATE");
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE as isize);
        }
    }
}

#[cfg(not(windows))]
pub fn never_activate(_hwnd: isize) {}

/// A rectangle in physical pixels of the virtual desktop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// If the title bar area of `rect` is on a connected monitor, that monitor's scale factor
/// (1.0 = 96 dpi), so a saved window position is only restored where it can be seen.
#[cfg(windows)]
pub fn visible_on_monitor(rect: PhysRect) -> Option<f32> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromRect};
    use windows_sys::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
    // The top strip: enough of the title bar to grab the window with the mouse.
    let probe = RECT {
        left: rect.x.saturating_add(40),
        top: rect.y,
        right: rect.x.saturating_add(rect.w).saturating_sub(40),
        bottom: rect.y.saturating_add(30),
    };
    if probe.right <= probe.left {
        return None;
    }
    // SAFETY: plain value arguments; MonitorFromRect only reads the RECT we own.
    let monitor = unsafe { MonitorFromRect(&probe, MONITOR_DEFAULTTONULL) };
    if monitor.is_null() {
        return None;
    }
    let (mut dpi_x, mut dpi_y) = (0u32, 0u32);
    // SAFETY: `monitor` is a live handle just returned by Windows; the out pointers are
    // valid locals.
    let hr = unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) };
    if hr < 0 || dpi_x == 0 {
        return Some(1.0);
    }
    Some(dpi_x as f32 / 96.0)
}

#[cfg(not(windows))]
pub fn visible_on_monitor(_rect: PhysRect) -> Option<f32> {
    None
}

/// Keeps the hook DLLs of other programs out of this process: the frame rate overlays of games
/// (MSI Afterburner / RivaTuner and the like) take the window for a game and draw over it.
/// Windows offers this per process; it must come before the first window. It ends nothing in
/// those programs and changes nothing for other ones.
#[cfg(windows)]
pub fn keep_overlays_out() {
    use windows_sys::Win32::System::SystemServices::PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY as Policy;
    use windows_sys::Win32::System::Threading::{
        ProcessExtensionPointDisablePolicy, SetProcessMitigationPolicy,
    };
    let mut policy = Policy::default();
    policy.Anonymous.Flags = 1; // DisableExtensionPoints
    // SAFETY: a live struct of the size passed.
    let ok = unsafe {
        SetProcessMitigationPolicy(
            ProcessExtensionPointDisablePolicy,
            std::ptr::from_ref(&policy).cast(),
            std::mem::size_of::<Policy>(),
        )
    };
    if ok == 0 {
        log::warn!(
            "overlays of other programs can't be kept out: {}",
            std::io::Error::last_os_error()
        );
    }
    // RivaTuner's Vulkan layer has its own switch; read when Vulkan starts.
    // SAFETY: called at the start of `main`, before any other thread exists.
    unsafe { std::env::set_var("DISABLE_RTSS_LAYER", "1") };
}

#[cfg(not(windows))]
pub fn keep_overlays_out() {}

/// Windows' "Animation effects" (Settings, Accessibility, Visual effects).
#[cfg(windows)]
pub fn animations_on() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SPI_GETCLIENTAREAANIMATION, SystemParametersInfoW,
    };
    let mut on: i32 = 1;
    // SAFETY: this action writes one BOOL to the pointer.
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            std::ptr::from_mut(&mut on).cast(),
            0,
        )
    };
    ok == 0 || on != 0
}

#[cfg(not(windows))]
pub fn animations_on() -> bool {
    true
}

#[cfg(test)]
mod arg_tests {
    use super::*;

    #[test]
    fn relaunch_arguments_stop_at_the_command_line_limit() {
        let files: Vec<PathBuf> = (0..5)
            .map(|i| PathBuf::from(format!("C:\\v\\{i}.mp4")))
            .collect();
        // Each is 10 characters, 13 with quotes and a space.
        assert_eq!(fitting_args(&files, 1000).len(), 5);
        assert_eq!(fitting_args(&files, 39).len(), 3);
        assert_eq!(fitting_args(&files, 12).len(), 0);
        assert!(fitting_args(&[], 10).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn saved_positions_are_checked_against_the_monitors() {
        // Every Windows desktop has a monitor at the origin (the primary one).
        assert!(
            visible_on_monitor(PhysRect {
                x: 0,
                y: 0,
                w: 800,
                h: 30
            })
            .is_some()
        );
        let far = PhysRect {
            x: -200_000,
            y: 150_000,
            w: 800,
            h: 30,
        };
        assert_eq!(visible_on_monitor(far), None);
        let too_narrow = PhysRect {
            x: 0,
            y: 0,
            w: 60,
            h: 30,
        };
        assert_eq!(visible_on_monitor(too_narrow), None);
    }
}
