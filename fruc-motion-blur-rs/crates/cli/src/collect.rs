//! Expands the command-line inputs into video files.

use std::fs;
use std::path::{Path, PathBuf};

use fmb_core::is_video_file;

/// Result of [`collect`]: files to render, in order, and inputs that don't exist.
#[derive(Debug, Default, PartialEq)]
pub struct Collected {
    pub files: Vec<PathBuf>,
    pub missing: Vec<PathBuf>,
}

/// Files are taken as given (any extension). Folders contribute their video files sorted by
/// name, not recursively (as the app's Add folder), skipping unfinished `.temp.` intermediates
/// and this program's own outputs (`_FRUC<n>x_blur_`, `_flowblur_`), so running over a folder
/// twice does not blur the first run's results again.
/// Paths are made absolute (ffmpeg gets them as they are). The same file named twice is
/// rendered once.
pub fn collect(inputs: &[PathBuf]) -> Collected {
    let mut out = Collected::default();
    for p in inputs {
        let p = std::path::absolute(p).unwrap_or_else(|_| p.clone());
        if p.is_dir() {
            out.files.extend(folder(&p));
        } else if p.is_file() {
            out.files.push(p);
        } else {
            out.missing.push(p);
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.files.retain(|p| {
        let key = p.to_string_lossy().to_lowercase();
        seen.insert(if cfg!(windows) {
            key
        } else {
            p.to_string_lossy().into_owned()
        })
    });
    out
}

fn folder(dir: &Path) -> Vec<PathBuf> {
    // Unreadable folders give nothing.
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            is_video_file(p) && !name.contains(".temp.") && !is_own_output(&name)
        })
        .collect();
    files.sort();
    files
}

/// True for names this program gives its outputs: `{stem}_FRUC{n}x_blur_...` (Classic) and
/// `{stem}_flowblur_...` (Flow blur).
fn is_own_output(name: &str) -> bool {
    if name.contains("_flowblur_") {
        return true;
    }
    name.match_indices("_FRUC").any(|(i, m)| {
        let rest = &name[i + m.len()..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        digits > 0 && rest[digits..].starts_with("x_blur_")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_outputs_are_recognised() {
        for own in [
            "clip_FRUC4x_blur_60fps.mp4",
            "clip_FRUC16x_blur_59.94fps_HEVC (1).mkv",
            "a_FRUC_b_FRUC8x_blur_30fps.ts",
            "clip_flowblur_60fps.mp4",
        ] {
            assert!(is_own_output(own), "{own}");
        }
        for other in [
            "clip.mp4",
            "clip_FRUCx_blur_.mp4",
            "FRUC4x_blur.mp4",
            "my_FRUC4x.mp4",
        ] {
            assert!(!is_own_output(other), "{other}");
        }
    }

    fn touch(path: &Path) {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(path, b"x").unwrap();
    }

    #[test]
    fn folders_files_and_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("in dir \u{fc}");
        for name in [
            "b.mp4",
            "A.MKV",
            "notes.txt",
            "clip_FRUC4x_blur_60fps.temp.ts",
            "sub/z.webm",
        ] {
            touch(&root.join(name));
        }
        let loose = tmp.path().join("loose.txt");
        touch(&loose);
        let missing = tmp.path().join("nope.mp4");

        let got = collect(&[
            root.clone(),
            loose.clone(),
            missing.clone(),
            root.join("b.mp4"),
        ]);
        assert_eq!(
            got.files,
            vec![root.join("A.MKV"), root.join("b.mp4"), loose]
        );
        assert_eq!(got.missing, vec![missing]);
    }

    #[test]
    fn relative_paths_become_absolute() {
        let got = collect(&[PathBuf::from("surely-missing-file.mp4")]);
        assert!(got.missing[0].is_absolute());
    }

    #[test]
    fn empty_inputs() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(collect(&[tmp.path().to_path_buf()]), Collected::default());
        assert_eq!(collect(&[]), Collected::default());
    }
}
