//! What the installer's window asks Windows: an earlier install, free space, a named switch.

use std::path::{Path, PathBuf};

/// Inno Setup's entry in Windows' list of apps (`AppId` of `packaging\installer.iss` + `_is1`).
pub const UNINSTALL_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\{B4D7BA28-E7AA-4302-B6CF-F878404D74A2}_is1";

/// The copy that is installed for this user.
#[derive(Clone, Debug, PartialEq)]
pub struct Installed {
    pub dir: PathBuf,
    pub version: String,
    pub desktop: bool,
    pub send_to: bool,
}

pub fn installed() -> Option<Installed> {
    let dir = PathBuf::from(value("InstallLocation")?.trim_end_matches('\\'));
    // (a folder that was deleted by hand is no install)
    if !dir.join(super::APP_EXE).is_file() {
        return None;
    }
    let tasks = value("Inno Setup: Selected Tasks").unwrap_or_default();
    let has = |t: &str| tasks.split(',').any(|x| x.eq_ignore_ascii_case(t));
    Some(Installed {
        dir,
        version: value("DisplayVersion").unwrap_or_default(),
        desktop: has("desktopicon"),
        send_to: has("sendto"),
    })
}

fn wide(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    s.as_ref().encode_wide().chain([0]).collect()
}

fn value(name: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_SZ, RegGetValueW};
    let (key, name) = (wide(UNINSTALL_KEY), wide(name));
    let mut buf = vec![0u16; 2048];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: NUL-terminated names, and a buffer of the size passed.
    let ok = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if ok != 0 {
        return None;
    }
    buf.truncate((bytes as usize / 2).saturating_sub(1));
    Some(String::from_utf16_lossy(&buf))
}

/// Bytes free for this user on the drive of `dir` (which need not exist yet).
pub fn free_space(dir: &Path) -> Option<u64> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let at = dir.ancestors().find(|a| a.is_dir())?;
    let at = wide(at);
    let mut free = 0u64;
    // SAFETY: a NUL-terminated path and one live output; the other two are optional.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            at.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free)
}

/// Whether this user may make files in `dir` (or in the folder it would be made in).
pub fn can_write(dir: &Path) -> bool {
    let Some(at) = dir.ancestors().find(|a| a.is_dir()) else {
        return false;
    };
    let probe = at.join(format!(".fmb-setup-{}", std::process::id()));
    let made = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .is_ok();
    if made {
        let _ = std::fs::remove_file(&probe);
    }
    made
}
