//! settings-v2.json: the engine settings plus a free-form `ui` map owned by the GUI.
//!
//! Shape: `{"version": 2, "settings": {...}, "ui": {...}}`, written to a temp file and renamed.
//! Location: `$FMB_CONFIG_DIR` if set; else the exe's folder when a settings-v2.json or
//! settings.json is already there (portable use); else `%LOCALAPPDATA%\FRUCMotionBlur`, the
//! Python app's folder.
//!
//! The Python app keeps using `settings.json` in the same folder, in its flat format. This app
//! never writes that file: it only reads it once, as a migration source, while no
//! settings-v2.json exists yet. (Sharing one file made each app reset the other's settings.)
//! A file without `"version"` is the Python app's flat format and is migrated on load.

use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::settings::Settings;

pub const APP_NAME: &str = "FRUC Motion Blur";
/// Version written to settings.json.
pub const CONFIG_VERSION: u32 = 2;
/// Folder name under %LOCALAPPDATA% (the Python app's).
const DIR_NAME: &str = "FRUCMotionBlur";
const FILE_NAME: &str = "settings-v2.json";
/// The Python app's settings file in the same folder: read once for migration, never written.
const LEGACY_FILE_NAME: &str = "settings.json";
/// Environment override for the config folder (every test and scripted run sets it).
pub(crate) const CONFIG_DIR_ENV: &str = "FMB_CONFIG_DIR";

/// Folder holding settings.json and the logs (see the module docs for the lookup order).
pub fn config_dir() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf));
    resolve_config_dir(
        std::env::var_os(CONFIG_DIR_ENV),
        exe_dir.as_deref(),
        std::env::var_os("LOCALAPPDATA"),
        std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")),
    )
}

fn non_empty(v: Option<OsString>) -> Option<OsString> {
    v.filter(|s| !s.is_empty())
}

fn resolve_config_dir(
    env_dir: Option<OsString>,
    exe_dir: Option<&Path>,
    local_appdata: Option<OsString>,
    home: Option<OsString>,
) -> PathBuf {
    if let Some(dir) = non_empty(env_dir) {
        return PathBuf::from(dir);
    }
    if let Some(dir) =
        exe_dir.filter(|d| d.join(FILE_NAME).is_file() || d.join(LEGACY_FILE_NAME).is_file())
    {
        return dir.to_path_buf();
    }
    if let Some(local) = non_empty(local_appdata) {
        return PathBuf::from(local).join(DIR_NAME);
    }
    // Python: Path.home() / "AppData" / "Local" / "FRUCMotionBlur".
    match non_empty(home) {
        Some(home) => PathBuf::from(home)
            .join("AppData")
            .join("Local")
            .join(DIR_NAME),
        None => PathBuf::from(DIR_NAME),
    }
}

/// Full path of the settings file this app reads and writes (`settings-v2.json`).
pub fn config_path() -> PathBuf {
    config_dir().join(FILE_NAME)
}

/// Folder for log files (`<config dir>\logs`, as the Python app).
pub fn log_dir() -> PathBuf {
    config_dir().join("logs")
}

/// Contents of settings.json.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    pub settings: Settings,
    /// GUI state (window place, panel width, tab, preferences); kept verbatim.
    pub ui: Map<String, Value>,
}

impl Config {
    /// Loads [`config_path`]. While that file does not exist, the Python app's settings.json
    /// in the same folder is migrated instead (and left untouched). A missing or unreadable
    /// file gives defaults.
    pub fn load() -> Config {
        Self::load_or_migrate(&config_path())
    }

    /// No settings of this program are saved yet. Settings of the Python app don't count: it
    /// had no Flow blur to choose.
    pub fn is_first_start() -> bool {
        !config_path().exists()
    }

    /// [`Config::load`] for an explicit settings-v2.json path: falls back to the
    /// `settings.json` next to it while `path` does not exist.
    fn load_or_migrate(path: &Path) -> Config {
        if path.exists() {
            return Self::load_from(path);
        }
        match path.parent() {
            Some(dir) => Self::load_from(&dir.join(LEGACY_FILE_NAME)),
            None => Config::default(),
        }
    }

    /// Like [`Config::load`] for an explicit file. Never fails.
    pub fn load_from(path: &Path) -> Config {
        read_settled(path)
            .ok()
            .and_then(|bytes| parse_python_json(&bytes))
            .map(|v| Self::from_json(&v))
            .unwrap_or_default()
    }

    /// Builds a config from parsed JSON: the versioned format, or the Python app's flat one.
    pub fn from_json(data: &Value) -> Config {
        let Some(obj) = data.as_object() else {
            return Config::default();
        };
        if obj.contains_key("version") {
            return Config {
                settings: obj
                    .get("settings")
                    .map(Settings::from_json)
                    .unwrap_or_default(),
                ui: obj
                    .get("ui")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
            };
        }
        // The Python app's flat format: only its own keys count (its `from_dict` ignored
        // everything else), four are renamed, and its UI-only keys (appearance,
        // advanced_open, reduced_motion) are dropped.
        let mut migrated = Map::new();
        for (old, new) in PYTHON_KEYS {
            if let Some(value) = obj.get(old) {
                migrated.insert(new.to_string(), value.clone());
            }
        }
        Config {
            settings: Settings::from_json(&Value::Object(migrated)),
            ui: Map::new(),
        }
    }

    /// The file contents: `{"version":2,"settings":{...},"ui":{...}}`.
    pub fn to_json(&self) -> Value {
        json!({
            "version": CONFIG_VERSION,
            "settings": self.settings.to_json(),
            "ui": Value::Object(self.ui.clone()),
        })
    }

    /// Saves to [`config_path`].
    pub fn save(&self) -> io::Result<()> {
        self.save_to(&config_path())
    }

    /// Writes `path` through a temp file in the same folder and a rename, so a crash never
    /// leaves a half-written file.
    pub fn save_to(&self, path: &Path) -> io::Result<()> {
        write_atomic(path, &self.to_json())
    }
}

/// Python flat-format keys and their names here.
const PYTHON_KEYS: [(&str, &str); 13] = [
    ("multiplier", "multiplier"),
    ("performance", "flow_quality"),
    ("grid", "grid"),
    ("frame_mixer", "mixer"),
    ("blur_amount", "blur_amount"),
    ("video_codec", "codec"),
    ("qp", "qp"),
    ("parallel_jobs", "parallel_jobs"),
    ("auto_mp4", "auto_mp4"),
    ("keep_ts", "keep_intermediate"),
    ("output_same_as_source", "output_same_as_source"),
    ("output_directory", "output_directory"),
    ("device_index", "device_index"),
];

/// Parses settings.json like Python's `json.loads`, which also accepts `NaN`, `Infinity`,
/// `-Infinity` and numbers too large for a float (they become infinity). Those values are
/// read as `null` here: every setting treats a non-finite number and `null` alike (default).
fn parse_python_json(bytes: &[u8]) -> Option<Value> {
    if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
        return Some(v);
    }
    let text = std::str::from_utf8(bytes).ok()?;
    serde_json::from_str(&nulls_for_non_finite(text)).ok()
}

/// Replaces `NaN`, `Infinity`, `-Infinity` and overflowing numbers outside strings by `null`.
fn nulls_for_non_finite(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            // Copy the string literal verbatim, honouring escapes.
            let start = i;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(b.len());
            out.push_str(&text[start..i]);
            continue;
        }
        let rest = &text[i..];
        if let Some(word) = ["-Infinity", "Infinity", "NaN"]
            .into_iter()
            .find(|w| rest.starts_with(w))
        {
            out.push_str("null");
            i += word.len();
            continue;
        }
        if c == b'-' || c.is_ascii_digit() {
            let len = rest
                .bytes()
                .take_while(|x| x.is_ascii_digit() || matches!(x, b'-' | b'+' | b'.' | b'e' | b'E'))
                .count();
            let token = &rest[..len];
            match token.parse::<f64>() {
                Ok(v) if v.is_infinite() => out.push_str("null"),
                _ => out.push_str(token),
            }
            i += len.max(1);
            continue;
        }
        out.push(c as char);
        // Multi-byte characters only occur inside strings in valid JSON; copy them whole.
        if c >= 0x80 {
            let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
            out.pop();
            out.push_str(&text[i..i + ch_len]);
            i += ch_len;
            continue;
        }
        i += 1;
    }
    out
}

/// Writes a uniquely named temp file next to `path` and renames it over `path`, so a crash
/// never leaves a half-written settings file and concurrent savers (the GUI and a CLI run)
/// never write into each other's temp file.
fn write_atomic(path: &Path, value: &Value) -> io::Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let text = serde_json::to_string_pretty(value).map_err(io::Error::other)?;
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = TempFile(PathBuf::from(tmp_name));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp.0)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    // std's rename replaces the target even while others have it open for reading (POSIX
    // semantics on current Windows); it can still be refused for a moment.
    for delay in BUSY_RETRIES {
        match std::fs::rename(&tmp.0, path) {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => std::thread::sleep(delay),
            other => return other,
        }
    }
    std::fs::rename(&tmp.0, path)
}

/// Removes the temp file if the save fails anywhere (a no-op after the rename).
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Waits between attempts when Windows reports settings.json as busy: replacing it fails
/// while another process has it open without delete sharing (an antivirus scan, an
/// editor), and opening it fails for a moment while another save replaces it.
const BUSY_RETRIES: [Duration; 8] = [
    Duration::from_millis(5),
    Duration::from_millis(10),
    Duration::from_millis(20),
    Duration::from_millis(40),
    Duration::from_millis(80),
    Duration::from_millis(160),
    Duration::from_millis(320),
    Duration::from_millis(640),
];

/// `fs::read`, retried while the file is busy (see [`BUSY_RETRIES`]).
fn read_settled(path: &Path) -> io::Result<Vec<u8>> {
    for delay in BUSY_RETRIES {
        match std::fs::read(path) {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => std::thread::sleep(delay),
            other => return other,
        }
    }
    std::fs::read(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_dir_lookup_order() {
        let exe = tempfile::tempdir().unwrap();
        let local = Some(OsString::from(r"C:\Users\x\AppData\Local"));
        assert_eq!(
            resolve_config_dir(
                Some("scratch".into()),
                Some(exe.path()),
                local.clone(),
                None
            ),
            PathBuf::from("scratch")
        );
        assert_eq!(
            resolve_config_dir(Some("".into()), Some(exe.path()), local.clone(), None),
            PathBuf::from(r"C:\Users\x\AppData\Local").join(DIR_NAME)
        );
        std::fs::write(exe.path().join(LEGACY_FILE_NAME), "{}").unwrap();
        assert_eq!(
            resolve_config_dir(None, Some(exe.path()), local.clone(), None),
            exe.path()
        );
        std::fs::remove_file(exe.path().join(LEGACY_FILE_NAME)).unwrap();
        std::fs::write(exe.path().join(FILE_NAME), "{}").unwrap();
        assert_eq!(
            resolve_config_dir(None, Some(exe.path()), local, None),
            exe.path()
        );
    }

    #[test]
    fn versioned_file_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join(FILE_NAME);
        let mut config = Config::default();
        config.settings.qp = 31;
        config.ui.insert("tab".into(), json!("flow"));
        config.save_to(&path).unwrap();
        let loaded = Config::load_from(&path);
        assert_eq!(loaded, config);
        assert_eq!(loaded.to_json()["version"], json!(CONFIG_VERSION));
        // Unreadable or missing files give defaults, never an error.
        std::fs::write(&path, "not json").unwrap();
        assert_eq!(Config::load_from(&path), Config::default());
        assert_eq!(
            Config::load_from(&dir.path().join("missing.json")),
            Config::default()
        );
    }

    #[test]
    fn python_flat_file_is_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        std::fs::write(
            &path,
            r#"{"multiplier": 16, "performance": "slow", "frame_mixer": "hermite", "video_codec": "av1",
                "keep_ts": true, "appearance": "Light", "reduced_motion": true, "qp": 31,
                "flow_quality": "medium", "engine": "native"}"#,
        )
        .unwrap();
        let c = Config::load_from(&path);
        let s = &c.settings;
        assert_eq!((s.multiplier, s.qp), (16, 31));
        assert_eq!(s.flow_quality, crate::FlowQuality::Slow);
        assert_eq!(s.mixer, crate::Mixer::Hermite);
        assert_eq!(s.codec, crate::Codec::Av1);
        assert!(s.keep_intermediate);
        assert_eq!(
            s.engine,
            crate::Engine::Fruc,
            "keys the Python app did not have are ignored"
        );
        assert!(c.ui.is_empty());
    }

    /// The Python app's settings.json is a one-time migration source: read while no
    /// settings-v2.json exists, never written, and ignored once the new file exists.
    #[test]
    fn python_settings_file_is_never_written() {
        let dir = tempfile::tempdir().unwrap();
        let legacy = dir.path().join(LEGACY_FILE_NAME);
        let path = dir.path().join(FILE_NAME);
        let python = r#"{"multiplier": 8, "video_codec": "hevc", "appearance": "Dark"}"#;
        std::fs::write(&legacy, python).unwrap();
        let mut c = Config::load_or_migrate(&path);
        assert_eq!(
            (c.settings.multiplier, c.settings.codec),
            (8, crate::Codec::Hevc)
        );
        c.settings.qp = 33;
        c.settings.low_priority = false;
        c.ui.insert("tab".into(), json!("log"));
        c.save_to(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&legacy).unwrap(), python);
        // The Python app saves again (flat format): this app keeps its own file.
        std::fs::write(&legacy, r#"{"multiplier": 2}"#).unwrap();
        let again = Config::load_or_migrate(&path);
        assert_eq!(again, c);
        assert!(!again.settings.low_priority && again.ui.contains_key("tab"));
    }

    #[test]
    fn python_non_finite_numbers_only_reset_their_own_setting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        std::fs::write(&path, r#"{"qp": 1e999, "blur_amount": NaN, "grid": -Infinity, "multiplier": 8, "output_directory": "NaN 1e999"}"#).unwrap();
        let s = Config::load_from(&path).settings;
        assert_eq!((s.qp, s.blur_amount, s.grid, s.multiplier), (28, 1.0, 4, 8));
        assert_eq!(s.output_directory, "NaN 1e999");
    }

    #[test]
    fn concurrent_saves_leave_a_valid_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE_NAME);
        std::thread::scope(|scope| {
            for qp in 20..28 {
                let path = &path;
                scope.spawn(move || {
                    let mut c = Config::default();
                    c.settings.qp = qp;
                    for _ in 0..10 {
                        c.save_to(path).unwrap();
                        let loaded = Config::load_from(path);
                        assert!((20..28).contains(&loaded.settings.qp));
                    }
                });
            }
        });
        let leftovers = std::fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(leftovers, 1, "no temp files are left behind");
    }
}
