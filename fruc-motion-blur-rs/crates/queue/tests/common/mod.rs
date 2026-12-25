//! A stand-in engine for the queue tests: no ffmpeg, no GPU. Probes, capability detection
//! and jobs can be held at gates and released by the test; every request is recorded.
#![allow(dead_code)] // each test binary uses a different subset

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fmb_core::{
    CancelToken, Capabilities, Codec, Engine, Event, JobRequest, JobResult, LogLevel, Mixer,
    NativeJob, NativeRenderer, Outcome, ProbeInfo, Progress, Rational, Settings, Stage,
};
use fmb_queue::{Backend, JobView, Queue};

pub const LONG: Duration = Duration::from_secs(10);

/// Named gates a fake call can wait at until the test opens them ("*" opens all).
#[derive(Default)]
pub struct Gate {
    open: Mutex<HashSet<String>>,
    cv: Condvar,
}

impl Gate {
    pub fn open(&self, key: &str) {
        self.open.lock().unwrap().insert(key.to_string());
        self.cv.notify_all();
    }

    /// True when opened, false when `cancel` was set first.
    pub fn wait(&self, key: &str, cancel: Option<&CancelToken>) -> bool {
        let mut open = self.open.lock().unwrap();
        loop {
            if open.contains(key) || open.contains("*") {
                return true;
            }
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return false;
            }
            open = self
                .cv
                .wait_timeout(open, Duration::from_millis(5))
                .unwrap()
                .0;
        }
    }
}

/// What a job request looked like and how its token ended.
#[derive(Debug, Clone)]
pub struct Seen {
    pub name: String,
    pub settings: Settings,
    pub remux_partial_on_cancel: bool,
    pub had_probe: bool,
    pub had_native: bool,
    pub cancelled: bool,
    pub stopping: bool,
}

pub fn ready_caps(version: &str) -> Capabilities {
    Capabilities {
        version: version.into(),
        fruc_vulkan: true,
        libplacebo: true,
        vulkan_device: true,
        codecs: vec![Codec::H264, Codec::Hevc],
        mixers: vec![Mixer::Linear, Mixer::Hermite],
        nvenc: vec![Codec::H264, Codec::Hevc, Codec::Av1],
    }
}

pub fn fake_probe(path: &Path) -> ProbeInfo {
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    ProbeInfo {
        width: 2560,
        height: 1440,
        // "120fps" in the name: a 120 fps clip (output rate tests).
        fps: Rational::from_int(if name.contains("120fps") { 120 } else { 60 }),
        duration: if name.contains("long") { 20.0 } else { 10.0 },
        codec: "h264".into(),
        audio_codec: Some("aac".into()),
        pixel_format: Some("yuv420p".into()),
        video_stream_index: Some(0),
        start_time: 0.0,
        size_bytes: 1_000_000,
        ..Default::default()
    }
}

/// Behaviour by file name: "bad" fails to probe; "hold" waits at `jobs` gate `render:<name>`
/// (or a cancel); "fail" fails; "remuxfail" fails after the render keeping the
/// intermediate; "panic" panics; "spam" sends progress for 600 ms.
#[derive(Default)]
pub struct Fake {
    pub no_ffmpeg: AtomicBool,
    pub caps: Mutex<HashMap<u32, Capabilities>>,
    pub detect_calls: Mutex<Vec<u32>>,
    pub hold_detect: Mutex<HashSet<u32>>,
    pub detect_gate: Gate,
    pub hold_probes: AtomicBool,
    pub probe_gate: Gate,
    pub probing: AtomicUsize,
    pub probing_max: AtomicUsize,
    pub probes: AtomicUsize,
    pub jobs: Gate,
    pub running: AtomicUsize,
    pub running_max: AtomicUsize,
    pub seen: Mutex<Vec<Seen>>,
}

fn bump_max(current: &AtomicUsize, max: &AtomicUsize) {
    let now = current.fetch_add(1, Ordering::SeqCst) + 1;
    max.fetch_max(now, Ordering::SeqCst);
}

impl Fake {
    pub fn new() -> Arc<Fake> {
        Arc::new(Fake::default())
    }

    pub fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

impl Backend for Fake {
    fn ffmpeg_available(&self) -> bool {
        !self.no_ffmpeg.load(Ordering::SeqCst)
    }

    fn detect_capabilities(&self, device_index: u32) -> Capabilities {
        self.detect_calls.lock().unwrap().push(device_index);
        if self.hold_detect.lock().unwrap().contains(&device_index) {
            self.detect_gate.wait(&format!("dev{device_index}"), None);
        }
        self.caps
            .lock()
            .unwrap()
            .get(&device_index)
            .cloned()
            .unwrap_or_else(|| ready_caps(&format!("fake ffmpeg, device {device_index}")))
    }

    fn probe(&self, input: &Path) -> fmb_core::Result<ProbeInfo> {
        bump_max(&self.probing, &self.probing_max);
        if self.hold_probes.load(Ordering::SeqCst) {
            let name = input.file_name().unwrap().to_string_lossy().into_owned();
            self.probe_gate.wait(&name, None);
        }
        self.probes.fetch_add(1, Ordering::SeqCst);
        self.probing.fetch_sub(1, Ordering::SeqCst);
        if input.to_string_lossy().contains("bad") {
            return Err(fmb_core::Error::Ffmpeg(
                "Unsupported or incomplete video metadata: no video stream".into(),
            ));
        }
        Ok(fake_probe(input))
    }

    fn run_job(&self, req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome {
        bump_max(&self.running, &self.running_max);
        let outcome = self.job(req, events);
        let name = req
            .input
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        self.seen.lock().unwrap().push(Seen {
            name,
            settings: req.settings.clone(),
            remux_partial_on_cancel: req.remux_partial_on_cancel,
            had_probe: req.probe.is_some(),
            had_native: req.native.is_some(),
            cancelled: req.cancel.is_cancelled(),
            stopping: req.cancel.is_stopping(),
        });
        self.running.fetch_sub(1, Ordering::SeqCst);
        outcome
    }
}

impl Fake {
    fn job(&self, req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome {
        let name = req
            .input
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let stem = req.input.with_extension("");
        let ts = PathBuf::from(format!("{}_blur.ts", stem.display()));
        let mp4 = PathBuf::from(format!("{}_blur.mp4", stem.display()));
        events(Event::Stage(Stage::Probing));
        let probe = req.probe.cloned().unwrap_or_else(|| fake_probe(req.input));
        events(Event::Probed(probe.clone()));
        events(Event::Command {
            command: format!("ffmpeg -i \"{name}\" {}", ts.display()),
            filter: format!("fruc_vulkan,libplacebo={}", req.settings.multiplier),
        });
        events(Event::Stage(Stage::Rendering));
        events(Event::Log {
            level: LogLevel::Ffmpeg,
            line: format!("frame=1 {name}"),
        });
        let progress = |fraction: f64| {
            Event::Progress(Progress {
                stage: Stage::Rendering,
                fraction,
                processed_secs: fraction * probe.duration,
                speed: Some(2.0),
                eta_secs: Some((1.0 - fraction) * probe.duration / 2.0),
            })
        };
        events(progress(0.5));
        if name.contains("panic") {
            panic!("fake engine panicked on purpose");
        }
        if name.contains("spam") {
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_millis(600) {
                events(progress(t0.elapsed().as_secs_f64()));
                thread::sleep(Duration::from_millis(1));
            }
        }
        if name.contains("remuxfail") {
            return Outcome::Failed {
                error: format!(
                    "MP4 remux failed; valid intermediate kept at {} (exit code 1)",
                    ts.display()
                ),
                output: Some(ts),
            };
        }
        if name.contains("fail") {
            events(Event::Log {
                level: LogLevel::Error,
                line: format!("{name}: FFmpeg render failed with exit code 1"),
            });
            return Outcome::Failed {
                error: "FFmpeg render failed with exit code 1".into(),
                output: None,
            };
        }
        if name.contains("hold") {
            self.jobs.wait(&format!("render:{name}"), Some(req.cancel));
        }
        let cancel = req.cancel;
        if cancel.is_cancelled() && (cancel.is_stopping() || !req.remux_partial_on_cancel) {
            // Stop: the partial render is kept as it is.
            return Outcome::Cancelled {
                message: format!("Cancelled; output saved at {}", ts.display()),
                output: Some(ts),
            };
        }
        events(Event::Stage(Stage::Remuxing));
        if name.contains("holdremux") {
            events(Event::Progress(Progress {
                stage: Stage::Remuxing,
                fraction: 0.4,
                processed_secs: 0.4 * probe.duration,
                speed: None,
                eta_secs: None,
            }));
            if !self.jobs.wait(&format!("remux:{name}"), Some(cancel)) {
                // Cancelled during the remux: the MP4 is deleted, the intermediate kept.
                return Outcome::Cancelled {
                    message: format!("Cancelled; output saved at {}", ts.display()),
                    output: Some(ts),
                };
            }
        }
        if cancel.is_cancelled() {
            // Skip: the partial render is remuxed.
            return Outcome::Cancelled {
                message: format!("Cancelled; output saved at {}", mp4.display()),
                output: Some(mp4),
            };
        }
        Outcome::Done(JobResult {
            output: mp4,
            size_bytes: 24_300_000,
            elapsed: Duration::from_secs(5),
            speed: 2.0,
        })
    }
}

/// A flow-blur engine that refuses device 7.
pub struct FakeNative;

impl NativeRenderer for FakeNative {
    fn support(&self, device_index: u32) -> Result<(), String> {
        if device_index == 7 {
            Err("no optical flow on this GPU".into())
        } else {
            Ok(())
        }
    }

    fn render(
        &self,
        _job: &NativeJob<'_>,
        _cancel: &CancelToken,
        _progress: &mut dyn FnMut(f64, f64, Option<f64>),
        _log: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        Ok(())
    }
}

pub fn queue(fake: &Arc<Fake>, s: &Settings) -> Queue {
    Queue::with_backend(s.clone(), None, None, Arc::clone(fake) as Arc<dyn Backend>)
}

pub fn native_settings() -> Settings {
    Settings {
        engine: Engine::Native,
        ..Settings::default()
    }
}

pub fn touch(dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&p, b"x").unwrap();
    p
}

/// Polls until `pred` holds, panicking with the row states after [`LONG`].
pub fn wait_for(q: &Queue, pred: impl Fn(&[JobView]) -> bool) -> Vec<JobView> {
    let t0 = Instant::now();
    loop {
        let rows = q.snapshot();
        if pred(&rows) {
            return rows;
        }
        assert!(
            t0.elapsed() < LONG,
            "timed out; rows: {:?}",
            rows.iter()
                .map(|r| (r.name.to_string(), r.status, r.error.to_string()))
                .collect::<Vec<_>>()
        );
        thread::sleep(Duration::from_millis(2));
    }
}

/// Polls `cond` until true or [`LONG`].
pub fn wait_until(what: &str, cond: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !cond() {
        assert!(t0.elapsed() < LONG, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(2));
    }
}

pub fn statuses(rows: &[JobView]) -> Vec<fmb_queue::JobStatus> {
    rows.iter().map(|r| r.status).collect()
}

/// A queue with `names` added, analysed and capabilities known.
pub fn ready_queue(fake: &Arc<Fake>, dir: &Path, names: &[&str], s: &Settings) -> Queue {
    let q = queue(fake, s);
    let paths: Vec<PathBuf> = names.iter().map(|n| touch(dir, n)).collect();
    assert_eq!(q.add_paths(&paths), names.len());
    wait_for(&q, |rows| {
        rows.iter()
            .all(|r| r.status != fmb_queue::JobStatus::Analysing)
    });
    wait_until("capabilities", || q.capabilities().is_some());
    q
}
