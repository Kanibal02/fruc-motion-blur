//! Regression tests for defects found in review: a panicking GPU check, progress going
//! backwards, Stop on a row that never probed, and `\\?\` spellings of queued files.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use fmb_core::{
    CancelToken, Capabilities, Codec, Engine, Event, JobRequest, JobResult, Mixer, NativeJob,
    NativeRenderer, Outcome, ProbeInfo, Progress, Rational, Settings, Stage,
};
use fmb_queue::{Backend, JobStatus, Queue, StartError};

#[derive(Default)]
struct Fake {
    /// detect_capabilities panics for device 1.
    panic_detect: AtomicBool,
    release: AtomicBool,
}

fn probe_of() -> ProbeInfo {
    ProbeInfo {
        width: 1920,
        height: 1080,
        fps: Rational::from_int(60),
        duration: 10.0,
        codec: "h264".into(),
        audio_codec: None,
        pixel_format: None,
        video_stream_index: Some(0),
        start_time: 0.0,
        size_bytes: 1000,
        ..Default::default()
    }
}

fn progress(f: f64) -> Event {
    Event::Progress(Progress {
        stage: Stage::Rendering,
        fraction: f,
        processed_secs: 0.0,
        speed: Some(1.0),
        eta_secs: None,
    })
}

impl Backend for Fake {
    fn ffmpeg_available(&self) -> bool {
        true
    }

    fn detect_capabilities(&self, device: u32) -> Capabilities {
        if device == 1 && self.panic_detect.load(Ordering::SeqCst) {
            panic!("detection panicked");
        }
        Capabilities {
            version: "fake".into(),
            fruc_vulkan: true,
            libplacebo: true,
            vulkan_device: true,
            codecs: vec![Codec::H264],
            mixers: vec![Mixer::Linear],
            nvenc: vec![],
        }
    }

    fn probe(&self, input: &Path) -> fmb_core::Result<ProbeInfo> {
        if input.to_string_lossy().contains("bad") {
            return Err(fmb_core::Error::Ffmpeg("no video stream".into()));
        }
        Ok(probe_of())
    }

    fn run_job(&self, req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome {
        events(Event::Stage(Stage::Rendering));
        events(progress(0.8));
        events(progress(0.3));
        events(progress(f64::NAN));
        while !self.release.load(Ordering::SeqCst) && !req.cancel.is_cancelled() {
            thread::sleep(Duration::from_millis(2));
        }
        if req.cancel.is_cancelled() {
            return Outcome::Cancelled {
                message: "Cancelled by user".into(),
                output: None,
            };
        }
        Outcome::Done(JobResult {
            output: PathBuf::from("x.mp4"),
            size_bytes: 1,
            elapsed: Duration::ZERO,
            speed: 1.0,
        })
    }
}

struct PanickingNative;

impl NativeRenderer for PanickingNative {
    fn support(&self, _device: u32) -> Result<(), String> {
        panic!("native support check panicked");
    }

    fn render(
        &self,
        _job: &NativeJob<'_>,
        _cancel: &CancelToken,
        _progress: &mut dyn FnMut(f64, f64, Option<f64>),
        _log: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        Err("unused".into())
    }
}

fn touch(dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, b"x").unwrap();
    p
}

fn wait(what: &str, f: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_secs(10), "timed out: {what}");
        thread::sleep(Duration::from_millis(2));
    }
}

fn queue(fake: &Arc<Fake>, native: Option<Arc<dyn NativeRenderer>>) -> Queue {
    Queue::with_backend(
        Settings::default(),
        None,
        native,
        Arc::clone(fake) as Arc<dyn Backend>,
    )
}

#[test]
fn a_panicking_gpu_check_ends_the_check() {
    let fake = Arc::new(Fake::default());
    fake.panic_detect.store(true, Ordering::SeqCst);
    let tmp = tempfile::tempdir().unwrap();
    let q = queue(&fake, None);
    q.add_paths(&[touch(tmp.path(), "a.mp4")]);
    wait("ready", || q.snapshot()[0].status == JobStatus::Ready);
    wait("caps dev0", || q.capabilities().is_some());
    let s1 = Settings {
        device_index: 1,
        ..Settings::default()
    };
    q.set_settings(&s1);
    wait("caps dev1", || q.capabilities().is_some());
    assert!(!q.capabilities().unwrap().ready());
    match q.start(&s1) {
        Err(StartError::NotReady(why)) => {
            assert!(!why.contains("still running"), "{why}")
        }
        other => panic!("{other:?}"),
    }
    assert!(
        q.log_since(0)
            .iter()
            .any(|l| l.text.contains("GPU check stopped unexpectedly"))
    );
}

#[test]
fn a_panicking_native_check_reports_a_reason() {
    let fake = Arc::new(Fake::default());
    let q = queue(&fake, Some(Arc::new(PanickingNative)));
    wait("native checked", || {
        q.native_support()
            .is_some_and(|r| r != Err("Checking the GPU…".into()))
    });
    assert_eq!(
        q.native_support(),
        Some(Err("The GPU check failed".to_string()))
    );
    // Classic detection still ran.
    wait("caps", || q.capabilities().is_some());
    assert!(q.capabilities().unwrap().ready());
    let native = Settings {
        engine: Engine::Native,
        ..Settings::default()
    };
    let tmp = tempfile::tempdir().unwrap();
    q.add_paths(&[touch(tmp.path(), "a.mp4")]);
    wait("ready", || q.snapshot()[0].status == JobStatus::Ready);
    assert!(matches!(q.start(&native), Err(StartError::NotReady(_))));
}

#[test]
fn progress_never_goes_backwards_within_a_stage() {
    let fake = Arc::new(Fake::default());
    let tmp = tempfile::tempdir().unwrap();
    let q = queue(&fake, None);
    q.add_paths(&[touch(tmp.path(), "a.mp4")]);
    wait("ready", || q.snapshot()[0].status == JobStatus::Ready);
    wait("caps", || q.capabilities().is_some());
    q.start(&Settings::default()).unwrap();
    wait("rendering", || q.snapshot()[0].progress > 0.7);
    // The 0.3 and NaN events came after 0.8 (the fake sends all three at once).
    thread::sleep(Duration::from_millis(50));
    let row = &q.snapshot()[0];
    assert_eq!(row.progress, 0.8);
    let overall = q.overall().unwrap().fraction;
    assert!((overall - 0.76).abs() < 1e-9, "{overall}");
    fake.release.store(true, Ordering::SeqCst);
    assert!(q.wait_idle(Some(Duration::from_secs(10))));
}

#[test]
fn stop_sends_a_never_probed_row_back_to_analysis() {
    let fake = Arc::new(Fake::default());
    let tmp = tempfile::tempdir().unwrap();
    let q = queue(&fake, None);
    q.add_paths(&[touch(tmp.path(), "a.mp4"), touch(tmp.path(), "bad.mp4")]);
    wait("analysed", || {
        q.snapshot()
            .iter()
            .all(|r| r.status != JobStatus::Analysing)
    });
    wait("caps", || q.capabilities().is_some());
    let bad = q.snapshot()[1].clone();
    assert_eq!(bad.status, JobStatus::Failed);
    // Finish a once so both rows can be rendered again.
    fake.release.store(true, Ordering::SeqCst);
    q.start(&Settings::default()).unwrap();
    assert!(q.wait_idle(Some(Duration::from_secs(10))));
    fake.release.store(false, Ordering::SeqCst);
    let ids: Vec<_> = q.snapshot().iter().map(|r| r.id).collect();
    assert_eq!(q.render_again(&ids, &Settings::default()).unwrap(), 2);
    wait("active", || q.snapshot()[0].status == JobStatus::Rendering);
    q.stop();
    assert!(q.wait_idle(Some(Duration::from_secs(10))));
    // The unreadable row is probed again (and fails again) instead of turning Ready.
    wait("re-analysed", || {
        q.snapshot()[1].status == JobStatus::Failed
    });
    let bad = &q.snapshot()[1];
    assert!(bad.info.is_none());
    assert!(bad.error.contains("no video stream"), "{}", bad.error);
    assert_eq!(bad.source_label(), "Unreadable");
    assert!(!bad.in_run && bad.run.is_none());
}

#[cfg(windows)]
#[test]
fn verbatim_spellings_are_duplicates() {
    let fake = Arc::new(Fake::default());
    let tmp = tempfile::tempdir().unwrap();
    let q = queue(&fake, None);
    let a = touch(tmp.path(), "a.mp4");
    assert_eq!(q.add_paths(std::slice::from_ref(&a)), 1);
    let abs = std::path::absolute(&a).unwrap();
    let verbatim = PathBuf::from(format!(r"\\?\{}", abs.display()));
    assert_eq!(q.add_paths(&[verbatim]), 0);
    let canonical = a.canonicalize().unwrap();
    assert!(canonical.to_string_lossy().starts_with(r"\\?\"));
    assert_eq!(q.add_paths(&[canonical]), 0);
    assert_eq!(q.len(), 1);
}
