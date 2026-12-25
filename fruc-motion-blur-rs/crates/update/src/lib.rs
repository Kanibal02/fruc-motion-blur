//! Update checker: asks GitHub for the latest release of FRUC Motion Blur
//! (`Kanibal02/fruc-motion-blur`), and can download, verify and start its installer
//! (`FRUC-Motion-Blur-Setup-<version>.exe`). Ported from the owner's other program,
//! whose identical updater was proven by a real update.
//!
//! Everything here blocks; run it on a worker thread. No async runtime is involved.
//!
//! Public API (crate root):
//!
//! ```text
//! pub fn check(current_version: &str) -> Result<UpdateStatus, UpdateError>;
//! pub fn download_installer(asset: &InstallerAsset, dest_dir: &Path,
//!                           progress: impl FnMut(u64 /*done*/, u64 /*total*/),
//!                           cancel: &AtomicBool) -> Result<PathBuf, UpdateError>;
//! pub fn launch_installer(path: &Path, silent: bool) -> Result<(), UpdateError>;  // then quit
//! pub fn default_download_dir() -> PathBuf;          // %TEMP%\FRUCMotionBlur-update
//! pub fn is_installed_build() -> bool;               // unins000.exe next to the exe
//! pub fn is_installed_dir(dir: &Path) -> bool;
//! pub fn should_check(last_check_unix_secs: u64, now_unix_secs: u64, min_interval_secs: u64) -> bool;
//! pub fn unix_now() -> u64;
//! pub const CHECK_INTERVAL_SECS: u64;                // one hour
//! pub fn verify_installer(path: &Path, size: u64, sha256: &str) -> Result<(), UpdateError>;
//! pub fn sha256_of(data: &[u8]) -> String;  pub fn sha256_hex(digest: &[u8]) -> String;
//! pub const RELEASES_PAGE: &str;                     // https://github.com/Kanibal02/fruc-motion-blur/releases/latest
//! pub const SILENT_UPDATE_ARGS: &[&str];  pub const SETUP_LOG_NAME: &str;
//! pub fn silent_update_args(installer: &Path) -> Vec<OsString>;  pub fn setup_log_path(installer: &Path) -> PathBuf;
//! pub enum UpdateStatus { UpToDate { latest: Version }, Available(ReleaseInfo) }
//! pub struct ReleaseInfo { pub version: Version, pub tag: String, pub name: String, pub notes: String,
//!                          pub html_url: String, pub published_at: Option<String>,
//!                          pub installer: Option<InstallerAsset> }
//! pub struct InstallerAsset { pub name: String, pub download_url: String, pub size: u64,
//!                             pub sha256: Option<String> }
//! pub enum UpdateError { Network(..), RateLimited { .. }, NoReleases, HttpStatus(u16),
//!     InvalidResponse(String), InvalidCurrentVersion { .. }, InvalidReleaseVersion { .. },
//!     DisallowedUrl(String), InvalidAsset(String), SizeMismatch { .. }, ChecksumMismatch { .. },
//!     Cancelled, Io { path, source }, Launch(io::Error) }   // Display + Error
//! pub struct Updater;   // github(), check(), download_installer(); free functions use github()
//! pub fn parse_version(&str) -> Result<Version, semver::Error>;  pub fn is_newer(&Version, &Version) -> bool;
//! pub fn parse_release(&[u8]) -> Result<ReleaseInfo, UpdateError>;
//! pub use semver::Version;
//! ```
//!
//! Requests: https only, api.github.com for the check, github.com then *.githubusercontent.com
//! for the download, User-Agent `fruc-motion-blur-updater` and nothing identifying.
//!
//! Typical GUI flow:
//!
//! 1. On startup (and every hour while the app stays open), if [`should_check`] says an hour
//!    has passed since the last check, call
//!    [`check`] on a worker thread with `env!("CARGO_PKG_VERSION")`. Store the check
//!    time even when it fails, so a rate limit or an offline machine is not hammered.
//! 2. On [`UpdateStatus::Available`], skip it silently if the user chose "skip this
//!    version" for that `tag`; otherwise show `name`, `notes` and the buttons.
//! 3. If [`is_installed_build`] and the release has an `installer`, offer
//!    "Update now": [`download_installer`] into [`default_download_dir`], then
//!    [`verify_installer`] again and [`launch_installer`] with `silent = true` and quit.
//!    Otherwise open `html_url`. (The GUI also requires a published `sha256` digest for the
//!    in-app update; without one it only offers the release page.)
//!
//! The silent update relaunches the app because packaging/installer.iss has a `[Run]` entry
//! without `skipifsilent` for silent mode.

mod client;
mod error;
mod install;
mod release;

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

pub use client::Updater;
pub use error::UpdateError;
pub use install::{
    SETUP_LOG_NAME, SILENT_UPDATE_ARGS, is_installed_build, is_installed_dir, launch_installer,
    setup_log_path, sha256_hex, sha256_of, silent_update_args, verify_installer,
};
pub use release::{
    InstallerAsset, RELEASES_PAGE, ReleaseInfo, UpdateStatus, is_newer, parse_release,
    parse_version,
};
pub use semver::Version;

/// Suggested `min_interval_secs` for [`should_check`]: at most one automatic check an hour
/// (GitHub allows 60 unauthenticated API requests an hour per IP address).
pub const CHECK_INTERVAL_SECS: u64 = 60 * 60;

/// Checks GitHub for a release newer than `current_version` (see [`Updater::check`]).
pub fn check(current_version: &str) -> Result<UpdateStatus, UpdateError> {
    Updater::github().check(current_version)
}

/// Downloads and verifies the installer (see [`Updater::download_installer`]).
pub fn download_installer(
    asset: &InstallerAsset,
    dest_dir: &Path,
    progress: impl FnMut(u64, u64),
    cancel: &AtomicBool,
) -> Result<PathBuf, UpdateError> {
    Updater::github().download_installer(asset, dest_dir, progress, cancel)
}

/// A per-user scratch folder for the downloaded installer (`%TEMP%\FRUCMotionBlur-update`).
pub fn default_download_dir() -> PathBuf {
    std::env::temp_dir().join("FRUCMotionBlur-update")
}

/// Whether an automatic check is due. A `last_check` in the future (the clock was set
/// back, or the settings file came from another machine) counts as stale, so a bad
/// timestamp can never block checks for good. Pass 0 for "never checked".
pub fn should_check(last_check_unix_secs: u64, now_unix_secs: u64, min_interval_secs: u64) -> bool {
    match now_unix_secs.checked_sub(last_check_unix_secs) {
        Some(elapsed) => elapsed >= min_interval_secs,
        None => true,
    }
}

/// Current time as Unix seconds (0 if the clock is before 1970), for [`should_check`].
pub fn unix_now() -> u64 {
    client::unix_now()
}

/// Turns a release asset name into a file name that stays inside the download folder:
/// only the last path component is kept, characters Windows forbids become `_`, leading
/// and trailing dots/spaces are dropped and DOS device names (`CON`, `NUL`, ...) get a
/// `_` prefix. Returns `None` when nothing usable is left or the name is over 200 chars.
pub(crate) fn sanitize_file_name(name: &str) -> Option<String> {
    let last = name.rsplit(['/', '\\']).next().unwrap_or_default();
    let cleaned: String = last
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c| c == '.' || c == ' ');
    if trimmed.is_empty() || trimmed.chars().count() > 200 {
        return None;
    }
    let stem = trimmed.split('.').next().unwrap_or_default().trim_end();
    let upper = stem.to_ascii_uppercase();
    let reserved = matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ((upper.starts_with("COM") || upper.starts_with("LPT"))
        && upper.len() == 4
        && upper.as_bytes()[3].is_ascii_digit());
    Some(if reserved {
        format!("_{trimmed}")
    } else {
        trimmed.to_owned()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The uninstaller removes the download folder the updater uses; both must agree.
    #[test]
    fn installer_script_removes_the_download_folder() {
        let iss = include_str!("../../../packaging/installer.iss");
        let dir = default_download_dir();
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .expect("folder name");
        assert!(iss.contains(&format!("{{localappdata}}\\Temp}}\\{name}\"")));
    }

    #[test]
    fn should_check_table() {
        let hour = CHECK_INTERVAL_SECS;
        assert_eq!(hour, 3600, "at most one automatic check an hour");
        let now = 1_796_934_840;
        assert!(should_check(0, now, hour), "never checked");
        assert!(!should_check(now, now, hour), "just checked");
        assert!(!should_check(now - hour + 1, now, hour));
        assert!(should_check(now - hour, now, hour), "exactly one interval");
        assert!(should_check(now - 24 * hour, now, hour), "a day later");
        assert!(
            should_check(now + 60, now, hour),
            "last check in the future"
        );
        assert!(should_check(u64::MAX, now, hour));
        assert!(should_check(now, now, 0), "zero interval always checks");
        assert!(!should_check(0, 0, hour), "clock at epoch, never checked");
    }

    #[test]
    fn sanitizing() {
        let ok = |input: &str, want: &str| {
            assert_eq!(
                sanitize_file_name(input).as_deref(),
                Some(want),
                "{input:?}"
            );
        };
        ok(
            "FRUC-Motion-Blur-Setup-1.0.0.exe",
            "FRUC-Motion-Blur-Setup-1.0.0.exe",
        );
        ok("../../Windows/evil.exe", "evil.exe");
        ok("..\\..\\evil.exe", "evil.exe");
        ok("C:\\Windows\\System32\\x.exe", "x.exe");
        ok("C:evil.exe", "C_evil.exe");
        ok("setup.exe:stream", "setup.exe_stream");
        ok("a<b>c|d?e*f\"g.exe", "a_b_c_d_e_f_g.exe");
        ok("tab\there.exe", "tab_here.exe");
        ok(" .hidden.exe. ", "hidden.exe");
        ok("NUL.exe", "_NUL.exe");
        ok("com1.exe", "_com1.exe");
        ok("lpt9", "_lpt9");
        ok("COM10.exe", "COM10.exe");
        ok("CONSOLE.exe", "CONSOLE.exe");
        ok("Setup-ü.exe", "Setup-ü.exe");
        for bad in ["", ".", "..", "../", "dir/", "...", "  ", "a\\..", "/"] {
            assert_eq!(sanitize_file_name(bad), None, "{bad:?}");
        }
        assert_eq!(sanitize_file_name(&"a".repeat(201)), None);
        assert!(sanitize_file_name(&"a".repeat(200)).is_some());
    }
}
