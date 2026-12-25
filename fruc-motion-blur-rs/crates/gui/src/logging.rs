//! The app log: `fruc-motion-blur.log` next to settings.json (so FMB_CONFIG_DIR moves it
//! too). The previous run's log is kept as `.old.log`. `FMB_LOG=debug|info|warn` sets
//! the level (default info).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

struct FileLogger {
    file: Mutex<File>,
    level: log::LevelFilter,
}

impl log::Log for FileLogger {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        // Our own crates at the chosen level; dependencies (wgpu is chatty) at warn.
        let ours = m.target().starts_with("fruc_motion_blur") || m.target().starts_with("fmb");
        m.level()
            <= if ours {
                self.level
            } else {
                log::LevelFilter::Warn
            }
    }

    fn log(&self, r: &log::Record<'_>) {
        if !self.enabled(r.metadata()) {
            return;
        }
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        if let Ok(mut f) = self.file.lock() {
            let _ = writeln!(f, "{ms} {:<5} {}: {}", r.level(), r.target(), r.args());
        }
    }

    fn flush(&self) {
        if let Ok(mut f) = self.file.lock() {
            let _ = f.flush();
        }
    }
}

pub fn log_path() -> PathBuf {
    fmb_core::config_dir().join("fruc-motion-blur.log")
}

/// Starts logging to the log file; without a writable config folder the app runs unlogged.
pub fn init() {
    let level = match std::env::var("FMB_LOG").unwrap_or_default().as_str() {
        "trace" => log::LevelFilter::Trace,
        "debug" => log::LevelFilter::Debug,
        "warn" => log::LevelFilter::Warn,
        "error" => log::LevelFilter::Error,
        "off" => return,
        _ => log::LevelFilter::Info,
    };
    let path = log_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::rename(&path, path.with_extension("old.log"));
    let Ok(file) = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)
    else {
        return;
    };
    let logger = FileLogger {
        file: Mutex::new(file),
        level,
    };
    if log::set_boxed_logger(Box::new(logger)).is_ok() {
        log::set_max_level(level.max(log::LevelFilter::Warn));
    }
}
