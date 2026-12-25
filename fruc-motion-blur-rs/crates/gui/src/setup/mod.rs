//! The installer's own window, in the look of the app. The work is done by Inno Setup
//! (`packaging\installer.iss`), which runs without a window of its own: it writes the files, the
//! shortcuts and the entry in Windows' list of apps, and it brings the uninstaller.
//!
//! `fmb-setup.exe` carries that installer inside (`payload`). It takes Inno Setup's switches, so
//! the app's updater can start it like any Inno Setup installer: with `/VERYSILENT` nothing is
//! shown, with `/SILENT` this window shows only the progress.
//!
//! The uninstaller's question is a window of the app itself ([`UNINSTALL_ARG`]).

mod payload;
mod view;
mod win;

use payload::Payload;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

/// `installer.iss` writes this switch into the uninstall entry.
pub const UNINSTALL_ARG: &str = "--uninstall";
/// The installed name of the app (`installer.iss`, `AppExe`).
const APP_EXE: &str = "FRUC Motion Blur.exe";
const UNINSTALLER: &str = "unins000.exe";
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// What the window is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Task {
    Install,
    /// Started by the app: no questions.
    Update,
    Uninstall,
}

/// The installer (`fmb-setup.exe`).
pub fn setup_main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let has = |s: &str| args.iter().any(|a| a.eq_ignore_ascii_case(s));
    crate::platform::keep_overlays_out();
    if has("/VERYSILENT") {
        return match install(&args, &|_| {}) {
            Ok(()) => ExitCode::SUCCESS,
            Err(f) => ExitCode::from(f.code),
        };
    }
    let task = if has("/SILENT") {
        Task::Update
    } else {
        Task::Install
    };
    view::run(task, args)
}

/// The question before the app is removed.
pub fn uninstall_main() -> ExitCode {
    crate::platform::keep_overlays_out();
    view::run(Task::Uninstall, Vec::new())
}

/// Why it did not work: Inno Setup's exit code, a text for the user and its log.
#[derive(Clone, Debug)]
struct Failure {
    code: u8,
    text: String,
    log: Option<PathBuf>,
}

impl From<std::io::Error> for Failure {
    fn from(e: std::io::Error) -> Self {
        Self {
            code: 3,
            text: e.to_string(),
            log: None,
        }
    }
}

/// Beside the one in the Start menu.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Shortcuts {
    desktop: bool,
    /// "Send to" in the right-click menu of files.
    send_to: bool,
}

/// The switches for an install from the window.
fn install_args(dir: &Path, shortcuts: Shortcuts, log: &Path) -> Vec<OsString> {
    let with = |k: &str, v: &std::ffi::OsStr| {
        let mut a = OsString::from(k);
        a.push(v);
        a
    };
    let mut tasks = Vec::new();
    if shortcuts.desktop {
        tasks.push("desktopicon");
    }
    if shortcuts.send_to {
        tasks.push("sendto");
    }
    vec![
        "/VERYSILENT".into(),
        "/SUPPRESSMSGBOXES".into(),
        "/NOCANCEL".into(),
        "/NORESTART".into(),
        "/CLOSEAPPLICATIONS".into(),
        // from a window: it offers to start the app itself
        "/WINDOW=1".into(),
        format!("/TASKS={}", tasks.join(",")).into(),
        with("/DIR=", dir.as_os_str()),
        with("/LOG=", log.as_os_str()),
    ]
}

/// The updater's switches, with this window in place of Inno Setup's.
fn quiet(args: &[OsString]) -> Vec<OsString> {
    let mut out: Vec<OsString> = args
        .iter()
        .filter(|a| !a.eq_ignore_ascii_case("/SILENT") && !a.eq_ignore_ascii_case("/VERYSILENT"))
        .cloned()
        .collect();
    out.insert(0, "/VERYSILENT".into());
    out
}

fn log_of(args: &[OsString]) -> Option<PathBuf> {
    args.iter()
        .filter_map(|a| a.to_str())
        .find_map(|a| Some(PathBuf::from(a.strip_prefix("/LOG=")?)))
}

/// A new folder of our own in the temp folder.
fn work_dir() -> std::io::Result<PathBuf> {
    let id = std::process::id();
    let mut last = None;
    for n in 0..20 {
        let dir = std::env::temp_dir().join(format!("FRUCMotionBlur-setup-{id}-{n}"));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("no temp folder")))
}

/// Takes the installer out of this exe and runs it to its end; `progress` gets 0 to 1.
fn install(args: &[OsString], progress: &dyn Fn(f32)) -> Result<(), Failure> {
    // An app that is started meanwhile sees that the update is still going on.
    let window = fmb_core::NamedMutex::create(fmb_core::SETUP_WINDOW_MUTEX_NAME);
    let mut payload = Payload::open(&std::env::current_exe()?)?;
    let dir = work_dir()?;
    let r = run_inner(&mut payload, &dir, args, progress, window);
    // (a virus scanner may still look at it)
    for _ in 0..20 {
        if std::fs::remove_dir_all(&dir).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    r
}

fn run_inner(
    payload: &mut Payload,
    dir: &Path,
    args: &[OsString],
    progress: &dyn Fn(f32),
    window: Option<fmb_core::NamedMutex>,
) -> Result<(), Failure> {
    const UNPACKED: f32 = 0.10;
    // Windows checks the new exe for viruses before it lets it run, which takes a few seconds;
    // the bar creeps on meanwhile, up to here
    const CHECKED: f32 = 0.45;
    const PATIENCE: Duration = Duration::from_secs(6);
    const ATTEMPTS: u32 = 4;
    let exe = dir.join("FRUC-Motion-Blur-Setup.exe");
    let note = dir.join("progress.txt");
    payload.extract(&exe, &|t| progress(t * UNPACKED))?;
    let mut args = quiet(args);
    let mut tell = OsString::from("/PROGRESS=");
    tell.push(&note);
    args.push(tell);
    let started = std::time::Instant::now();
    let mut window = window;
    let mut from = None;
    let mut attempt = 1;
    let code = loop {
        let waited = || {
            let creep = 1.0 - (-started.elapsed().as_secs_f32() / 5.0).exp();
            UNPACKED + (CHECKED - UNPACKED) * creep
        };
        // The app that started an update is about to end; and Inno Setup closes one that stays.
        while fmb_core::named_mutex_exists(fmb_core::RUNNING_MUTEX_NAME)
            && attempt == 1
            && started.elapsed() < PATIENCE
        {
            progress(waited());
            std::thread::sleep(Duration::from_millis(30));
        }
        // (starting it does not return before the virus scan is over)
        let start = std::thread::spawn({
            let (exe, dir, args) = (exe.clone(), dir.to_owned(), args.clone());
            move || {
                std::process::Command::new(&exe)
                    .args(&args)
                    .current_dir(&dir)
                    .spawn()
            }
        });
        while !start.is_finished() {
            progress(waited());
            std::thread::sleep(Duration::from_millis(30));
        }
        let mut child = start
            .join()
            .unwrap_or_else(|_| Err(std::io::Error::other("setup did not start")))?;
        let status = loop {
            if let Some(s) = child.try_wait()? {
                break s;
            }
            // from here on its own mark tells the app
            if window.is_some() && fmb_core::named_mutex_exists(fmb_core::SETUP_MUTEX_NAME) {
                window = None;
            }
            let waited = waited();
            let at = std::fs::read_to_string(&note).ok();
            if let Some(at) = at.and_then(|t| t.trim().parse::<f32>().ok()) {
                // it goes on from where it is
                let from = *from.get_or_insert(waited);
                progress(from + (1.0 - from) * (at / 100.0).clamp(0.0, 1.0));
            } else if from.is_none() {
                progress(waited);
            }
            std::thread::sleep(Duration::from_millis(30));
        };
        // 4, 5: it gave up because a program that it had closed was not gone yet, for example
        // the app's FFmpeg. It has put everything back; a moment later it works.
        if matches!(status.code(), Some(4 | 5)) && attempt < ATTEMPTS {
            attempt += 1;
            std::thread::sleep(Duration::from_millis(1500));
            continue;
        }
        break status.code();
    };
    drop(window);
    // 3010, 8: done, Windows wants a restart (never the case for this app's files)
    match code {
        Some(0 | 8 | 3010) => {
            progress(1.0);
            Ok(())
        }
        code => Err(Failure {
            code: code.and_then(|c| u8::try_from(c).ok()).unwrap_or(1).max(1),
            text: what_went_wrong(code),
            log: log_of(&args),
        }),
    }
}

/// Inno Setup's exit codes in plain words.
fn what_went_wrong(code: Option<i32>) -> String {
    match code {
        Some(1) => "Setup could not start. Is another installer of this app open?".into(),
        Some(3..=5) => "A file could not be written. Is the app still open, or is the disk full? \
                        Your settings are untouched."
            .into(),
        Some(7) => "Windows did not let setup go on.".into(),
        Some(c) => format!("Setup stopped (code {c})."),
        None => "Setup was ended from outside.".into(),
    }
}

/// Starts Inno Setup's uninstaller in `dir`; it waits until this program has ended.
fn start_uninstaller(dir: &Path, settings: bool) -> std::io::Result<()> {
    let mut c = std::process::Command::new(dir.join(UNINSTALLER));
    c.args(["/SILENT", "/NORESTART", "/WINDOW=1"]);
    if settings {
        c.arg("/SETTINGS=1");
    }
    #[cfg(feature = "selftest")]
    if std::env::var_os("FMB_GUI_POS").is_some() {
        c.arg("/SUPPRESSMSGBOXES");
    }
    // (not from inside the folder it removes)
    c.current_dir(std::env::temp_dir()).spawn().map(drop)
}

/// Where the app goes when the user picks the folder `picked`: into a folder of its own, unless
/// it is one already or is empty.
fn install_folder(picked: &Path) -> PathBuf {
    let own = picked
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case(crate::app::APP_NAME));
    let empty = std::fs::read_dir(picked).is_ok_and(|mut d| d.next().is_none());
    // (a drive's root is never the app's folder)
    if own || picked.join(APP_EXE).is_file() || (empty && picked.parent().is_some()) {
        picked.to_path_buf()
    } else {
        picked.join(crate::app::APP_NAME)
    }
}

fn default_folder() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA").map_or_else(std::env::temp_dir, PathBuf::from);
    base.join("Programs").join(crate::app::APP_NAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_for_inno_setup() {
        let args = |desktop, send_to| {
            let s = Shortcuts { desktop, send_to };
            install_args(Path::new(r"D:\My Apps\X"), s, Path::new(r"C:\t\s.log"))
        };
        assert!(args(false, false).iter().any(|a| a == "/TASKS="));
        assert!(args(false, true).iter().any(|a| a == "/TASKS=sendto"));
        let a = args(true, true);
        let a: Vec<_> = a.iter().map(|a| a.to_str().unwrap()).collect();
        assert!(a.contains(&r"/DIR=D:\My Apps\X"));
        assert!(a.contains(&"/TASKS=desktopicon,sendto"));
        assert!(a.contains(&"/VERYSILENT"));
        // what the updater passes arrives, only quieter
        let mut from_app: Vec<OsString> = fmb_update::SILENT_UPDATE_ARGS
            .iter()
            .map(OsString::from)
            .collect();
        from_app.push(r"/LOG=C:\t\setup.log".into());
        let q = quiet(&from_app);
        assert_eq!(q.len(), from_app.len());
        assert_eq!(q[0], "/VERYSILENT");
        assert!(!q.iter().any(|a| a == "/SILENT"));
        assert_eq!(log_of(&q), Some(PathBuf::from(r"C:\t\setup.log")));
    }

    /// Both sides must name the same things.
    #[test]
    fn the_script_agrees() {
        let iss = include_str!("../../../../packaging/installer.iss");
        for part in [
            "{param:PROGRESS|}",
            "{param:WINDOW|}",
            "WINDOW=1",
            "SETTINGS=1",
            fmb_core::SETUP_WINDOW_MUTEX_NAME,
            UNINSTALL_ARG,
            APP_EXE,
            win::UNINSTALL_KEY.rsplit('\\').next().unwrap(),
            r#"Name: "desktopicon""#,
            r#"Name: "sendto""#,
        ] {
            assert!(iss.contains(part), "installer.iss has no {part}");
        }
        // "Also delete my settings" means this app's file, never the Python app's beside it
        let file = fmb_core::config_path();
        let file = file.file_name().unwrap().to_str().unwrap();
        assert!(iss.contains(&format!(r"DeleteFile(Dir + '\{file}')")));
        assert!(!iss.contains(r"'\settings.json'"));
    }

    #[test]
    fn the_app_gets_a_folder_of_its_own() {
        let t = std::env::temp_dir().join(format!("fmb-folder-{}", std::process::id()));
        let own = t.join(crate::app::APP_NAME);
        std::fs::create_dir_all(&own).unwrap();
        // full of other things
        assert_eq!(install_folder(&t), own);
        assert_eq!(install_folder(&own), own);
        let empty = t.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(install_folder(&empty), empty);
        std::fs::remove_dir_all(&t).unwrap();
        assert!(default_folder().ends_with(r"Programs\FRUC Motion Blur"));
    }
}
