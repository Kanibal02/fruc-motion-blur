//! The queue's log lines on disk: `render.log` in `fmb_core::log_dir()`, rotated to
//! `render.old.log` when it grows past [`MAX_BYTES`]. Written on its own thread, so the UI
//! thread never waits for the disk.

use fmb_core::LogLevel;
use fmb_queue::LogLine;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_BYTES: u64 = 5 * 1024 * 1024;

pub struct RenderLog {
    tx: Option<Sender<Vec<String>>>,
    /// Says when the writer has written everything and ended.
    done: Option<Receiver<()>>,
}

fn level_name(l: LogLevel) -> &'static str {
    match l {
        LogLevel::Info => "INFO",
        LogLevel::Error => "ERROR",
        LogLevel::Ffmpeg => "FFMPEG",
        LogLevel::Notice => "NOTICE",
    }
}

impl RenderLog {
    pub fn new() -> Self {
        let dir = fmb_core::log_dir();
        let (tx, rx) = mpsc::channel::<Vec<String>>();
        let (done_tx, done) = mpsc::channel::<()>();
        let spawned = std::thread::Builder::new()
            .name("render-log".into())
            .spawn(move || {
                write_loop(&dir, &rx);
                let _ = done_tx.send(());
            });
        match spawned {
            Ok(_) => Self {
                tx: Some(tx),
                done: Some(done),
            },
            Err(e) => {
                log::warn!("render log thread: {e}");
                Self {
                    tx: None,
                    done: None,
                }
            }
        }
    }

    /// Queues lines for the file.
    pub fn write(&self, lines: &[LogLine]) {
        let Some(tx) = &self.tx else { return };
        if lines.is_empty() {
            return;
        }
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let text = lines
            .iter()
            .map(|l| format!("{ms} {:<6} {}", level_name(l.level), l.text))
            .collect();
        let _ = tx.send(text);
    }
}

impl Drop for RenderLog {
    /// The last lines (a run stopped by quitting) reach the file before the process ends:
    /// close the channel and give the writer a moment to finish.
    fn drop(&mut self) {
        self.tx = None;
        if let Some(done) = self.done.take() {
            let _ = done.recv_timeout(Duration::from_secs(1));
        }
    }
}

fn open(path: &Path) -> Option<(BufWriter<File>, u64)> {
    let f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()?;
    let len = f.metadata().map_or(0, |m| m.len());
    Some((BufWriter::new(f), len))
}

fn write_loop(dir: &Path, rx: &Receiver<Vec<String>>) {
    if let Err(e) = std::fs::create_dir_all(dir) {
        log::warn!("render log folder {}: {e}", dir.display());
        return;
    }
    let path: PathBuf = dir.join("render.log");
    let Some((mut out, mut len)) = open(&path) else {
        log::warn!("could not open {}", path.display());
        return;
    };
    while let Ok(first) = rx.recv() {
        for batch in std::iter::once(first).chain(rx.try_iter()) {
            for line in batch {
                if len >= MAX_BYTES {
                    let _ = out.flush();
                    drop(out);
                    let _ = std::fs::rename(&path, dir.join("render.old.log"));
                    let Some(reopened) = open(&path) else { return };
                    (out, len) = reopened;
                }
                if writeln!(out, "{line}").is_err() {
                    return;
                }
                len += line.len() as u64 + 1;
            }
        }
        let _ = out.flush();
    }
}
