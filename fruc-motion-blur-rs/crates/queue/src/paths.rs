//! Turning dropped/picked paths into video files, and the path normalisation used to spot
//! files that are already in the queue.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fmb_core::is_video_file;

/// The Python `_add_paths` expansion: a folder gives the video files directly inside it (not
/// recursive, sorted by name); a file is taken when it is a video file; anything else
/// (missing paths, other extensions) is ignored.
pub(crate) fn expand(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for path in paths {
        match std::fs::metadata(path) {
            Ok(m) if m.is_dir() => {
                let mut files: Vec<PathBuf> = std::fs::read_dir(path)
                    .map(|entries| {
                        entries
                            .filter_map(|e| e.ok().map(|e| e.path()))
                            .filter(|p| p.is_file() && is_video_file(p))
                            .collect()
                    })
                    .unwrap_or_default();
                files.sort();
                out.extend(files);
            }
            Ok(m) if m.is_file() && is_video_file(path) => out.push(path.clone()),
            _ => {}
        }
    }
    out
}

/// The stored path (absolute, normalised) and the duplicate key (case-folded on Windows).
pub(crate) fn normalise(file: &Path) -> (Arc<Path>, String) {
    let absolute = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
    match absolute.to_str() {
        Some(s) => {
            let n = normpath(s);
            let key = normcase(&n);
            (Arc::from(Path::new(&n)), key)
        }
        // Not valid Unicode: keep the path untouched so it still opens.
        None => (
            Arc::from(absolute.as_path()),
            normcase(&absolute.to_string_lossy()),
        ),
    }
}

#[cfg(windows)]
const SEP: char = '\\';
#[cfg(not(windows))]
const SEP: char = '/';

/// Python `os.path.normpath`: unified separators, `.` and `..` resolved lexically,
/// duplicate separators collapsed. On Windows a verbatim prefix is dropped first
/// (`\\?\C:\x` is `C:\x`, `\\?\UNC\srv\share` is `\\srv\share`), as
/// `std::fs::canonicalize` and some file dialogs add it to paths that are already queued.
pub(crate) fn normpath(path: &str) -> String {
    #[cfg(windows)]
    let path = strip_verbatim(path).replace('/', "\\");
    let (prefix, rest) = split_prefix(&path);
    let rooted = rest.starts_with(SEP);
    let mut parts: Vec<&str> = Vec::new();
    for part in rest.split(SEP) {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else if !rooted {
                    parts.push("..");
                }
            }
            p => parts.push(p),
        }
    }
    let mut out = String::from(prefix);
    if rooted {
        out.push(SEP);
    }
    out.push_str(&parts.join(&SEP.to_string()));
    if out.is_empty() { ".".into() } else { out }
}

/// `\\?\C:\...` -> `C:\...` and `\\?\UNC\server\share...` -> `\\server\share...`;
/// other paths (and other verbatim forms) unchanged.
#[cfg(windows)]
fn strip_verbatim(path: &str) -> std::borrow::Cow<'_, str> {
    let Some(rest) = path.strip_prefix(r"\\?\") else {
        return path.into();
    };
    if let Some(unc) = rest
        .get(..4)
        .filter(|p| p.eq_ignore_ascii_case(r"UNC\"))
        .map(|_| &rest[4..])
    {
        return format!(r"\\{unc}").into();
    }
    let b = rest.as_bytes();
    if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
        return rest.into();
    }
    path.into()
}

/// Drive (`C:`) or UNC share (`\\server\share`) at the start of a Windows path.
#[cfg(windows)]
fn split_prefix(path: &str) -> (&str, &str) {
    if let Some(unc) = path.strip_prefix("\\\\") {
        let mut it = unc.splitn(3, '\\');
        let server = it.next().unwrap_or("");
        let share = it.next().unwrap_or("");
        if !server.is_empty() && !share.is_empty() {
            let len = 2 + server.len() + 1 + share.len();
            return path.split_at(len);
        }
        return ("", path);
    }
    let b = path.as_bytes();
    if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
        return path.split_at(2);
    }
    ("", path)
}

#[cfg(not(windows))]
fn split_prefix(path: &str) -> (&str, &str) {
    ("", path)
}

/// Python `os.path.normcase`: case-folded with backslashes on Windows, unchanged elsewhere.
pub(crate) fn normcase(path: &str) -> String {
    if cfg!(windows) {
        path.replace('/', "\\").to_lowercase()
    } else {
        path.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn windows_normpath_matches_python() {
        let cases = [
            ("C:/a/./b/../c.mp4", r"C:\a\c.mp4"),
            (r"C:\a\\b\", r"C:\a\b"),
            ("C:/../x", r"C:\x"),
            ("a/../../b", r"..\b"),
            (r"\\srv\share\x\..\y.mkv", r"\\srv\share\y.mkv"),
            ("", "."),
            ("C:", "C:"),
            ("C:/", "C:\\"),
            (r"\\?\C:\dir\a.mp4", r"C:\dir\a.mp4"),
            (r"\\?\c:\dir\..\a.mp4", r"c:\a.mp4"),
            (r"\\?\UNC\srv\share\x.mkv", r"\\srv\share\x.mkv"),
            (r"\\?\unc\srv\share\x.mkv", r"\\srv\share\x.mkv"),
        ];
        for (input, want) in cases {
            assert_eq!(normpath(input), want, "{input}");
        }
        assert_eq!(normcase("C:/Videos/A.MP4"), r"c:\videos\a.mp4");
    }

    #[test]
    fn folders_are_not_walked_recursively_and_only_videos_count() -> std::io::Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        std::fs::create_dir_all(root.join("sub"))?;
        for name in ["b.mp4", "A.MKV", "notes.txt", "sub/c.webm", "loose.txt"] {
            std::fs::write(root.join(name), b"x")?;
        }
        let got = expand(&[
            root.to_path_buf(),
            root.join("loose.txt"),
            root.join("missing.mp4"),
            root.join("b.mp4"),
        ]);
        let names: Vec<String> = got
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["A.MKV", "b.mp4", "b.mp4"]);
        Ok(())
    }

    #[test]
    fn relative_paths_are_made_absolute() {
        let (path, key) = normalise(Path::new("some clip.mp4"));
        assert!(path.is_absolute(), "{path:?}");
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(&*path, cwd.join("some clip.mp4"));
        assert_eq!(key, normcase(&cwd.join("some clip.mp4").to_string_lossy()));
    }
}
