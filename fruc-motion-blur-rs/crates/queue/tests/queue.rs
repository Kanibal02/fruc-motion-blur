//! Queue behaviour against a fake engine (no ffmpeg, no GPU): every transition, parallel
//! runs, Skip and Stop, render again, remove/clear rules, detection, notify and shutdown.
//! Ported cases from the Python `tests/test_renderer.py` and `tests/test_studio_ui.py` are
//! named in the doc comments.

mod common;

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use common::*;
use fmb_core::{Codec, LogLevel, Mixer, NativeRenderer, Settings};
use fmb_queue::{Backend, JobStatus, Queue, StartError, WeakQueue};

fn s() -> Settings {
    Settings::default()
}

#[test]
fn adding_files_folders_duplicates_and_unreadable_files() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("in folder ü");
    touch(&dir, "b clip.mp4");
    touch(&dir, "A clip.MKV");
    touch(&dir, "notes.txt");
    touch(&dir, "sub/deep.mp4");
    let bad = touch(tmp.path(), "bad.mp4");
    let loose_txt = touch(tmp.path(), "loose.txt");
    let fake = Fake::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&calls);
    let q = Queue::with_backend(
        s(),
        Some(Arc::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
        })),
        None,
        Arc::clone(&fake) as Arc<dyn Backend>,
    );
    assert!(q.is_empty());
    let r0 = q.revision();
    assert_eq!(q.add_paths(&[dir.clone(), bad.clone(), loose_txt]), 3);
    assert!(q.revision() > r0);
    let names: Vec<String> = q.snapshot().iter().map(|r| r.name.to_string()).collect();
    assert_eq!(
        names,
        ["A clip.MKV", "b clip.mp4", "bad.mp4"],
        "folder not walked, sorted"
    );

    // Same files again, spelled differently: skipped.
    let respelled = PathBuf::from(bad.to_string_lossy().to_uppercase().replace('\\', "/"));
    let dotted = dir.join("sub").join("..").join("b clip.mp4");
    let again = if cfg!(windows) {
        q.add_paths(&[respelled])
    } else {
        0
    };
    assert_eq!(again + q.add_paths(&[dotted, dir.clone()]), 0);
    assert_eq!(q.add_paths(&[]), 0);

    let rows = wait_for(&q, |rows| {
        rows.iter().all(|r| r.status != JobStatus::Analysing)
    });
    assert_eq!(
        statuses(&rows),
        [JobStatus::Ready, JobStatus::Ready, JobStatus::Failed]
    );
    assert_eq!(rows[0].source_label(), "1440p60 \u{b7} 0:10 \u{b7} H.264");
    assert_eq!(rows[0].progress_label(), "Ready");
    assert_eq!(
        rows[0].plan_label(&s()),
        "4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28"
    );
    assert!(rows[0].can_remove() && !rows[0].can_render_again() && !rows[0].in_run);
    assert!(rows[0].path.is_absolute());
    assert_ne!(rows[0].id, rows[1].id);
    assert_eq!(rows[2].source_label(), "Unreadable");
    assert_eq!(rows[2].result_label(), "error");
    assert!(
        rows[2]
            .error
            .starts_with("Unsupported or incomplete video metadata"),
        "{}",
        rows[2].error
    );
    assert!(
        rows[2].can_render_again(),
        "a failed probe can be retried with Render again"
    );
    assert_eq!(fake.probes.load(Ordering::SeqCst), 3);

    let log = q.log_since(0);
    assert!(log.iter().any(|l| &*l.text == "Added 3 files"));
    assert!(
        log.iter()
            .any(|l| l.level == LogLevel::Error && l.text.starts_with("bad.mp4: Unsupported"))
    );
    assert!(
        log.iter()
            .any(|l| &*l.text == "No new supported video files were found")
    );
    wait_until("notify", || calls.load(Ordering::SeqCst) > 0);
}

#[test]
fn analysis_probes_two_files_at_a_time_and_removed_rows_are_dropped() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    fake.hold_probes.store(true, Ordering::SeqCst);
    let q = queue(&fake, &s());
    let paths: Vec<PathBuf> = (0..6)
        .map(|i| touch(tmp.path(), &format!("c{i}.mp4")))
        .collect();
    assert_eq!(q.add_paths(&paths), 6);
    wait_until("two probes", || fake.probing.load(Ordering::SeqCst) == 2);
    thread::sleep(Duration::from_millis(50));
    assert_eq!(fake.probing_max.load(Ordering::SeqCst), 2);
    let rows = q.snapshot();
    assert!(rows.iter().all(|r| r.status == JobStatus::Analysing));
    assert_eq!(rows[0].source_label(), "Analysing\u{2026}");
    assert_eq!(rows[0].progress_label(), "Analysing\u{2026}");
    // Remove one being probed (c0) and one still waiting (c5).
    assert_eq!(q.remove(&[rows[0].id, rows[5].id]), 2);
    fake.probe_gate.open("*");
    let rows = wait_for(&q, |rows| rows.iter().all(|r| r.status == JobStatus::Ready));
    let names: Vec<&str> = rows.iter().map(|r| &*r.name).collect();
    assert_eq!(names, ["c1.mp4", "c2.mp4", "c3.mp4", "c4.mp4"]);
    assert_eq!(
        fake.probes.load(Ordering::SeqCst),
        5,
        "the waiting removed row is never probed"
    );
    assert_eq!(fake.probing_max.load(Ordering::SeqCst), 2);
}

#[test]
fn start_refusals() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = queue(&fake, &s());
    assert_eq!(q.start(&s()), Err(StartError::NothingToDo));
    // Rows still being analysed are not started.
    fake.hold_probes.store(true, Ordering::SeqCst);
    q.add_paths(&[touch(tmp.path(), "a.mp4")]);
    assert_eq!(q.start(&s()), Err(StartError::NothingToDo));
    fake.probe_gate.open("*");
    wait_for(&q, |rows| rows[0].status == JobStatus::Ready);
    wait_until("capabilities", || q.capabilities().is_some());

    fake.no_ffmpeg.store(true, Ordering::SeqCst);
    let e = q.start(&s()).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Cannot render: FFmpeg was not found in ffmpeg/bin or PATH"
    );
    fake.no_ffmpeg.store(false, Ordering::SeqCst);

    // Unsupported codec / mixer on this device.
    let av1 = Settings {
        codec: Codec::Av1,
        ..s()
    };
    assert_eq!(
        q.start(&av1),
        Err(StartError::NotReady(
            "AV1 encoding is not supported by this Vulkan device".into()
        ))
    );
    {
        let mut caps = ready_caps("linear only");
        caps.mixers = vec![Mixer::Linear];
        fake.caps.lock().unwrap().insert(2, caps);
        let mut broken = ready_caps("broken");
        broken.fruc_vulkan = false;
        broken.codecs.clear();
        fake.caps.lock().unwrap().insert(3, broken);
        let mut no_mixer = ready_caps("no mixer");
        no_mixer.mixers.clear();
        fake.caps.lock().unwrap().insert(4, no_mixer);
    }
    let hermite = Settings {
        mixer: Mixer::Hermite,
        device_index: 2,
        ..s()
    };
    // The device changed: capabilities are unknown until detected again.
    assert_eq!(
        q.start(&hermite),
        Err(StartError::NotReady(
            "the GPU check is still running".into()
        ))
    );
    wait_until("device 2", || {
        q.capabilities().is_some_and(|c| c.version == "linear only")
    });
    assert_eq!(
        q.start(&hermite).unwrap_err().to_string(),
        "Cannot render: the Hermite frame mixer is not supported by this ffmpeg build"
    );
    let broken = Settings {
        device_index: 3,
        ..s()
    };
    q.set_settings(&broken);
    wait_until("device 3", || {
        q.capabilities().is_some_and(|c| c.version == "broken")
    });
    assert_eq!(
        q.start(&broken),
        Err(StartError::NotReady(
            "fruc_vulkan filter, video encoder, Vulkan FRUC/encode pipeline".into()
        ))
    );
    assert!(
        q.log_since(0)
            .iter()
            .any(|l| l.level == LogLevel::Error && l.text.starts_with("Missing: fruc_vulkan"))
    );
    let no_mixer = Settings {
        device_index: 4,
        ..s()
    };
    q.set_settings(&no_mixer);
    wait_until("device 4", || {
        q.capabilities().is_some_and(|c| c.version == "no mixer")
    });
    assert_eq!(
        q.start(&no_mixer),
        Err(StartError::NotReady("frame mixer".into()))
    );

    // Output folder: unset, impossible, then created.
    let custom = |dir: &str| Settings {
        output_same_as_source: false,
        output_directory: dir.into(),
        ..s()
    };
    q.set_settings(&s());
    wait_until("device 0", || q.capabilities().is_some_and(|c| c.ready()));
    assert_eq!(
        q.start(&custom("")),
        Err(StartError::OutputFolder(
            "Choose a custom output folder or save beside the source.".into()
        ))
    );
    let file = touch(tmp.path(), "not a folder.txt");
    let under_file = file.join("out");
    match q.start(&custom(&under_file.to_string_lossy())) {
        Err(StartError::OutputFolder(why)) => {
            assert!(why.starts_with(&*under_file.to_string_lossy()), "{why}")
        }
        other => panic!("{other:?}"),
    }
    assert!(!q.is_running());
    let out = tmp.path().join("new").join("out");
    assert_eq!(q.start(&custom(&out.to_string_lossy())), Ok(1));
    assert!(out.is_dir(), "output folder created");
    assert_eq!(q.start(&s()), Err(StartError::AlreadyRunning));
    assert!(q.wait_idle(Some(LONG)));
    assert_eq!(
        q.start(&s()),
        Err(StartError::NothingToDo),
        "Done rows need Render again"
    );
}

#[test]
fn flow_blur_engine_needs_a_renderer_that_supports_the_device() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(&fake, tmp.path(), &["a.mp4"], &s());
    assert_eq!(q.native_support(), None, "not in this build");
    assert_eq!(
        q.start(&native_settings()),
        Err(StartError::NotReady(
            "The flow-blur engine is not available in this build".into()
        ))
    );
    drop(q);

    let native: Arc<dyn NativeRenderer> = Arc::new(FakeNative);
    let q = Queue::with_backend(
        s(),
        None,
        Some(native),
        Arc::clone(&fake) as Arc<dyn Backend>,
    );
    wait_until("native check", || q.native_support() == Some(Ok(())));
    let refused = Settings {
        device_index: 7,
        ..native_settings()
    };
    q.set_settings(&refused);
    assert_eq!(
        q.native_support(),
        Some(Err("Checking the GPU\u{2026}".into()))
    );
    wait_until("device 7", || {
        q.native_support() == Some(Err("no optical flow on this GPU".into()))
    });
    q.add_paths(&[touch(tmp.path(), "b.mp4")]);
    wait_for(&q, |rows| rows[0].status == JobStatus::Ready);
    assert_eq!(
        q.start(&refused).unwrap_err().to_string(),
        "Cannot render: no optical flow on this GPU"
    );
    let ok = native_settings();
    q.set_settings(&ok);
    wait_until("device 0", || q.native_support() == Some(Ok(())));
    assert_eq!(q.start(&ok), Ok(1));
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(rows[0].status, JobStatus::Done);
    assert!(
        rows[0]
            .plan_label(&s())
            .starts_with("Flow blur \u{b7} 32 samples \u{b7} 100%")
    );
    let seen = fake.seen();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].had_native && seen[0].had_probe);
}

/// Every transition of a normal run, frozen settings, and the summary (Python
/// `test_completed_job_keeps_its_sample_count_when_settings_change`,
/// `test_rendering_blocks_restart...`).
#[test]
fn run_transitions_frozen_settings_and_summary() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(&fake, tmp.path(), &["hold a.mp4", "b.mp4", "c.mp4"], &s());
    let hevc = Settings {
        codec: Codec::Hevc,
        multiplier: 6,
        ..s()
    };
    let rev = q.revision();
    assert_eq!(q.start(&hevc), Ok(3));
    assert!(q.is_running() && q.revision() > rev);
    let frozen = "6\u{d7} \u{b7} Linear \u{b7} H.265 QP 28";

    let rows = wait_for(&q, |rows| {
        rows[0].status == JobStatus::Rendering && rows[0].progress > 0.0
    });
    assert_eq!(
        statuses(&rows),
        [JobStatus::Rendering, JobStatus::Queued, JobStatus::Queued]
    );
    assert!(
        rows.iter()
            .all(|r| r.in_run && !r.can_remove() && !r.can_render_again())
    );
    assert_eq!(rows[1].progress_label(), "Queued");
    assert_eq!(rows[0].progress_label(), "Rendering 50% \u{b7} 2.0x");
    assert_eq!(rows[0].speed, Some(2.0));
    assert!(rows[0].eta.is_some());
    assert!(rows[0].command.contains("hold a.mp4"));
    assert_eq!(&*rows[0].filter, "fruc_vulkan,libplacebo=6");
    assert_eq!(q.start(&s()), Err(StartError::AlreadyRunning));
    assert_eq!(
        q.render_again(&[rows[0].id], &s()),
        Err(StartError::AlreadyRunning)
    );

    // New settings mid-run: run rows keep theirs, a row added now shows the new ones.
    let eight = Settings {
        multiplier: 8,
        ..hevc.clone()
    };
    q.set_settings(&eight);
    q.add_paths(&[touch(tmp.path(), "late.mp4")]);
    let rows = wait_for(&q, |rows| {
        rows.len() == 4 && rows[3].status == JobStatus::Ready
    });
    for r in &rows[..3] {
        assert_eq!(r.plan_label(&eight), frozen);
    }
    assert_eq!(
        rows[3].plan_label(&eight),
        "8\u{d7} \u{b7} Linear \u{b7} H.265 QP 28"
    );
    assert!(!rows[3].in_run);

    let o = q.overall().unwrap();
    assert_eq!((o.total, o.active, o.finished), (3, 1, 0));
    assert!(
        (o.fraction - 0.5 * 0.95 / 3.0).abs() < 1e-9,
        "{}",
        o.fraction
    );
    assert_eq!(o.speed, Some(2.0));
    assert!(
        o.message()
            .starts_with("Rendering 1/3 \u{b7} 2.0x realtime"),
        "{}",
        o.message()
    );

    fake.jobs.open("render:hold a.mp4");
    assert!(q.wait_idle(Some(LONG)));
    assert!(q.overall().is_none());
    let rows = q.snapshot();
    for r in &rows[..3] {
        assert_eq!(r.status, JobStatus::Done, "{}: {}", r.name, r.error);
        assert!(!r.in_run && r.progress == 1.0 && r.speed.is_none());
        assert_eq!(
            r.plan_label(&s()),
            frozen,
            "finished rows keep the frozen plan"
        );
        assert_eq!(r.result_label(), "24.3 MB \u{b7} 2.0x");
        assert!(r.output.ends_with("_blur.mp4"));
        assert!(r.can_remove() && r.can_render_again());
    }
    assert_eq!(
        rows[3].status,
        JobStatus::Ready,
        "added mid-run, not part of it"
    );
    let seen = fake.seen();
    assert_eq!(seen.len(), 3);
    for job in &seen {
        assert_eq!(job.settings.multiplier, 6, "frozen at start");
        assert_eq!(job.settings.codec, Codec::Hevc);
        assert!(job.remux_partial_on_cancel && job.had_probe && !job.cancelled);
    }

    let summary = q.take_run_summary().unwrap();
    assert_eq!(
        (
            summary.total,
            summary.done,
            summary.failed,
            summary.cancelled
        ),
        (3, 3, 0, 0)
    );
    assert!(!summary.stopped && summary.all_succeeded());
    assert!(
        summary
            .first_output
            .as_deref()
            .unwrap()
            .ends_with("hold a_blur.mp4")
    );
    assert!(
        summary.message().starts_with("Rendered 3 of 3 in "),
        "{}",
        summary.message()
    );
    assert!(q.take_run_summary().is_none(), "handed out once");

    let log = q.log_since(0);
    let texts: Vec<&str> = log.iter().map(|l| &*l.text).collect();
    assert!(
        texts
            .iter()
            .any(|t| t.starts_with("Rendering 3 clips with 6\u{d7}")),
        "{texts:?}"
    );
    assert!(texts.contains(&"Filter: fruc_vulkan,libplacebo=6"));
    assert!(
        log.iter()
            .any(|l| l.level == LogLevel::Ffmpeg && &*l.text == "frame=1 b.mp4")
    );
    assert!(texts.iter().any(|t| t.starts_with("Rendered 3 of 3")));
    // Incremental reads.
    let last = log.last().unwrap().seq;
    assert!(q.log_since(last).is_empty());
    assert_eq!(q.log_since(last - 1).len(), 1);
    assert!(log.windows(2).all(|w| w[1].seq == w[0].seq + 1));
}

/// Python `test_parallel_job_limit_is_honored`.
#[test]
fn parallel_job_limit_is_honoured() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let names: Vec<String> = (0..5).map(|i| format!("hold {i}.mp4")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let three = Settings {
        parallel_jobs: 3,
        ..s()
    };
    let q = ready_queue(&fake, tmp.path(), &refs, &three);
    assert_eq!(q.start(&three), Ok(5));
    wait_until("three running", || fake.running.load(Ordering::SeqCst) == 3);
    thread::sleep(Duration::from_millis(50));
    let rows = q.snapshot();
    assert_eq!(
        rows.iter()
            .filter(|r| r.status == JobStatus::Rendering)
            .count(),
        3
    );
    assert_eq!(
        rows.iter()
            .filter(|r| r.status == JobStatus::Queued)
            .count(),
        2
    );
    assert_eq!(q.overall().unwrap().active, 3);
    fake.jobs.open("*");
    assert!(q.wait_idle(Some(LONG)));
    assert_eq!(fake.running_max.load(Ordering::SeqCst), 3);
    assert!(q.snapshot().iter().all(|r| r.status == JobStatus::Done));
    // Out-of-range settings are clamped (parallel_jobs 1..=4).
    let many = Settings {
        parallel_jobs: 9,
        ..s()
    };
    let ids: Vec<_> = q.snapshot().iter().map(|r| r.id).collect();
    assert_eq!(q.render_again(&ids, &many), Ok(5));
    assert!(q.wait_idle(Some(LONG)));
    assert!(fake.running_max.load(Ordering::SeqCst) <= 4);
    assert!(
        fake.seen()
            .iter()
            .rev()
            .take(5)
            .all(|j| j.settings.parallel_jobs == 4)
    );
}

/// Python `cancel_current` + `test_cancelled_render_is_remuxed_and_kept`.
#[test]
fn skip_ends_the_active_row_keeps_its_output_and_continues() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(&fake, tmp.path(), &["hold a.mp4", "b.mp4"], &s());
    q.skip_active(); // idle: nothing happens
    assert_eq!(q.start(&s()), Ok(2));
    wait_for(&q, |rows| {
        rows[0].status == JobStatus::Rendering && rows[0].progress > 0.0
    });
    q.skip_active();
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(rows[0].status, JobStatus::Cancelled);
    assert!(
        rows[0].error.starts_with("Cancelled; output saved at"),
        "{}",
        rows[0].error
    );
    assert!(
        rows[0].output.ends_with("hold a_blur.mp4"),
        "partial render remuxed: {}",
        rows[0].output
    );
    assert_eq!(rows[0].progress_label(), "Cancelled");
    assert!(rows[0].result.is_none() && rows[0].can_render_again());
    assert_eq!(rows[1].status, JobStatus::Done, "the queue went on");
    let seen = fake.seen();
    let a = seen.iter().find(|j| j.name == "hold a.mp4").unwrap();
    assert!(a.cancelled && !a.stopping && a.remux_partial_on_cancel);
    let b = seen.iter().find(|j| j.name == "b.mp4").unwrap();
    assert!(
        !b.cancelled,
        "Skip only touches the rows active at the time"
    );
    let summary = q.take_run_summary().unwrap();
    assert_eq!(
        (summary.done, summary.cancelled, summary.stopped),
        (1, 1, false)
    );
    assert!(!summary.all_succeeded());
    assert!(
        summary.message().contains("\u{b7} 1 cancelled"),
        "{}",
        summary.message()
    );
    assert!(summary.first_output.unwrap().ends_with("b_blur.mp4"));
}

/// Rendering -> Remuxing, and a Skip during the remux (the intermediate is kept); finished
/// rows stay part of the run until it ends.
#[test]
fn remux_stage_and_skip_during_remux() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(&fake, tmp.path(), &["holdremux a.mp4", "hold b.mp4"], &s());
    assert_eq!(q.start(&s()), Ok(2));
    wait_for(&q, |rows| {
        rows[0].status == JobStatus::Rendering && rows[0].progress > 0.0
    });
    fake.jobs.open("render:holdremux a.mp4");
    let rows = wait_for(&q, |rows| {
        rows[0].status == JobStatus::Remuxing && rows[0].progress > 0.0
    });
    assert_eq!(rows[0].progress_label(), "Remuxing 40%");
    assert!(rows[0].speed.is_none() && !rows[0].can_remove());
    let o = q.overall().unwrap();
    assert!(
        (o.fraction - (0.95 + 0.05 * 0.4) / 2.0).abs() < 1e-9,
        "{}",
        o.fraction
    );
    assert_eq!((o.active, o.speed), (1, None));
    q.skip_active();
    let rows = wait_for(&q, |rows| rows[1].status == JobStatus::Rendering);
    assert_eq!(rows[0].status, JobStatus::Cancelled);
    assert!(
        rows[0].output.ends_with("holdremux a_blur.ts"),
        "{}",
        rows[0].output
    );
    // Finished, but still part of the running run.
    assert!(rows[0].in_run && !rows[0].can_remove() && !rows[0].can_render_again());
    assert_eq!(q.remove(&[rows[0].id]), 0);
    assert_eq!(q.clear_finished(), 0);
    assert_eq!(q.overall().unwrap().finished, 1);
    fake.jobs.open("render:hold b.mp4");
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(statuses(&rows), [JobStatus::Cancelled, JobStatus::Done]);
    assert!(rows.iter().all(|r| !r.in_run));
}

/// Python `stop_queue`: active rows end keeping their partial file as it is, waiting rows
/// stay waiting (Ready).
#[test]
fn stop_ends_active_rows_and_sends_waiting_rows_back_to_ready() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let two = Settings {
        parallel_jobs: 2,
        ..s()
    };
    let q = ready_queue(
        &fake,
        tmp.path(),
        &["hold a.mp4", "hold b.mp4", "hold c.mp4", "hold d.mp4"],
        &two,
    );
    assert_eq!(q.start(&two), Ok(4));
    wait_until("two running", || fake.running.load(Ordering::SeqCst) == 2);
    wait_for(&q, |rows| rows[1].status == JobStatus::Rendering);
    q.stop();
    let rows = q.snapshot();
    assert_eq!(
        statuses(&rows[2..]),
        [JobStatus::Ready, JobStatus::Ready],
        "at once"
    );
    assert!(
        rows[2..]
            .iter()
            .all(|r| !r.in_run && r.run.is_none() && r.can_remove())
    );
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(
        statuses(&rows),
        [
            JobStatus::Cancelled,
            JobStatus::Cancelled,
            JobStatus::Ready,
            JobStatus::Ready
        ]
    );
    for r in &rows[..2] {
        assert!(
            r.output.ends_with("_blur.ts"),
            "kept as is, not remuxed: {}",
            r.output
        );
        assert!(r.error.starts_with("Cancelled; output saved at"));
        assert!(r.run.is_some() && !r.in_run);
    }
    let seen = fake.seen();
    assert_eq!(seen.len(), 2, "no row started after the stop");
    assert!(seen.iter().all(|j| j.cancelled && j.stopping));
    let summary = q.take_run_summary().unwrap();
    assert_eq!((summary.total, summary.done, summary.cancelled), (4, 0, 2));
    assert!(summary.stopped && !summary.all_succeeded());
    assert!(
        summary
            .message()
            .ends_with("\u{b7} 2 cancelled \u{b7} stopped"),
        "{}",
        summary.message()
    );
    assert!(summary.first_output.is_none());
    q.stop(); // idle: nothing happens

    // The rows left waiting start again with Start.
    fake.jobs.open("*");
    assert_eq!(q.start(&two), Ok(2));
    assert!(q.wait_idle(Some(LONG)));
    assert_eq!(
        statuses(&q.snapshot()),
        [
            JobStatus::Cancelled,
            JobStatus::Cancelled,
            JobStatus::Done,
            JobStatus::Done
        ]
    );
}

#[test]
fn render_again_takes_finished_rows_only_with_current_settings() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(&fake, tmp.path(), &["a.mp4", "fail b.mp4", "c.mp4"], &s());
    let c = q.snapshot()[2].id;
    let first: Vec<_> = q.snapshot()[..2].iter().map(|r| r.id).collect();
    // Only a and b: render c's row later.
    q.remove(&[c]);
    assert_eq!(q.start(&s()), Ok(2));
    assert!(q.wait_idle(Some(LONG)));
    q.add_paths(&[tmp.path().join("c.mp4")]);
    let rows = wait_for(&q, |rows| {
        rows.len() == 3 && rows[2].status == JobStatus::Ready
    });
    assert_eq!(
        statuses(&rows),
        [JobStatus::Done, JobStatus::Failed, JobStatus::Ready]
    );
    assert_eq!(&*rows[1].error, "FFmpeg render failed with exit code 1");
    assert_eq!(rows[1].result_label(), "error");
    assert!(
        q.take_run_summary()
            .is_some_and(|s| s.failed == 1 && s.done == 1)
    );

    assert_eq!(
        q.render_again(&[rows[2].id], &s()),
        Err(StartError::NothingToDo),
        "Ready row"
    );
    assert_eq!(q.render_again(&[], &s()), Err(StartError::NothingToDo));
    let hermite = Settings {
        mixer: Mixer::Hermite,
        multiplier: 12,
        ..s()
    };
    assert_eq!(q.render_again(&first, &hermite), Ok(2));
    let during = q.snapshot();
    assert!(
        during[..2]
            .iter()
            .all(|r| r.in_run && r.error.is_empty() && r.result.is_none())
    );
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(
        statuses(&rows),
        [JobStatus::Done, JobStatus::Failed, JobStatus::Ready]
    );
    assert_eq!(
        rows[0].plan_label(&s()),
        "12\u{d7} \u{b7} Hermite \u{b7} H.264 QP 28"
    );
    let seen = fake.seen();
    assert_eq!(seen.len(), 4);
    assert!(
        seen[2..]
            .iter()
            .all(|j| j.settings.multiplier == 12 && j.settings.mixer == Mixer::Hermite)
    );
    let summary = q.take_run_summary().unwrap();
    assert_eq!(summary.total, 2);
}

#[test]
fn remove_and_clear_rules_while_running() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(
        &fake,
        tmp.path(),
        &["done.mp4", "hold a.mp4", "b.mp4"],
        &s(),
    );
    let ids: Vec<_> = q.snapshot().iter().map(|r| r.id).collect();
    // Finish the first row in its own run.
    q.remove(&ids[1..]);
    assert_eq!(q.start(&s()), Ok(1));
    assert!(q.wait_idle(Some(LONG)));
    q.add_paths(&[tmp.path().join("hold a.mp4"), tmp.path().join("b.mp4")]);
    wait_for(&q, |rows| {
        rows.len() == 3 && rows.iter().all(|r| r.status != JobStatus::Analysing)
    });
    assert_eq!(q.start(&s()), Ok(2));
    let rows = wait_for(&q, |rows| rows[1].status == JobStatus::Rendering);
    q.add_paths(&[touch(tmp.path(), "idle.mp4")]);
    wait_for(&q, |rows| {
        rows.len() == 4 && rows[3].status == JobStatus::Ready
    });

    assert_eq!(q.remove(&[rows[1].id, rows[2].id]), 0, "run rows stay");
    assert_eq!(q.clear_finished(), 1, "the row finished in the earlier run");
    assert_eq!(q.clear_all(), 1, "the idle row added mid-run");
    let names: Vec<String> = q.snapshot().iter().map(|r| r.name.to_string()).collect();
    assert_eq!(names, ["hold a.mp4", "b.mp4"]);
    fake.jobs.open("*");
    assert!(q.wait_idle(Some(LONG)));
    assert_eq!(q.clear_finished(), 2);
    assert!(q.is_empty());
    assert_eq!(q.len(), 0);
    assert_eq!(q.clear_all(), 0);
}

/// Python `test_failed_remux_exposes_intermediate...` and the worker boundary of `_run_one`
/// (a failing job never stops the queue).
#[test]
fn failures_keep_their_output_and_a_panicking_job_does_not_stop_the_run() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let q = ready_queue(
        &fake,
        tmp.path(),
        &["remuxfail a.mp4", "panic b.mp4", "c.mp4"],
        &s(),
    );
    assert_eq!(q.start(&s()), Ok(3));
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(
        statuses(&rows),
        [JobStatus::Failed, JobStatus::Failed, JobStatus::Done]
    );
    assert!(
        rows[0].output.ends_with("remuxfail a_blur.ts"),
        "intermediate exposed"
    );
    assert!(
        rows[0]
            .error
            .starts_with("MP4 remux failed; valid intermediate kept at")
    );
    assert_eq!(&*rows[1].error, "The render stopped unexpectedly");
    assert!(rows[1].output.is_empty());
    let summary = q.take_run_summary().unwrap();
    assert_eq!((summary.done, summary.failed), (1, 2));
    assert!(summary.message().contains("\u{b7} 2 failed"));
}

/// Python `test_stale_gpu_results...` and `test_changing_gpu_clears_previous_capabilities...`.
#[test]
fn capability_detection_at_start_and_per_device_ignores_stale_results() {
    let fake = Fake::new();
    fake.hold_detect.lock().unwrap().insert(0);
    let q = queue(&fake, &s());
    wait_until("detection started", || {
        fake.detect_calls.lock().unwrap().as_slice() == [0]
    });
    assert!(q.capabilities().is_none(), "not until detection finished");
    // Switch to device 1 while device 0 is still being detected.
    let one = Settings {
        device_index: 1,
        ..s()
    };
    q.set_settings(&one);
    wait_until("device 1", || q.capabilities().is_some());
    assert_eq!(q.capabilities().unwrap().version, "fake ffmpeg, device 1");
    fake.detect_gate.open("dev0");
    thread::sleep(Duration::from_millis(50));
    assert_eq!(
        q.capabilities().unwrap().version,
        "fake ffmpeg, device 1",
        "stale result dropped"
    );
    // Changing the device forgets the old capabilities at once.
    q.set_settings(&Settings {
        device_index: 5,
        ..s()
    });
    q.set_settings(&Settings {
        device_index: 5,
        ..s()
    }); // unchanged: no new detection
    wait_until("device 5", || {
        q.capabilities()
            .is_some_and(|c| c.version.ends_with("device 5"))
    });
    assert_eq!(fake.detect_calls.lock().unwrap().as_slice(), [0, 1, 5]);
    // Other settings do not detect again.
    q.set_settings(&Settings {
        device_index: 5,
        qp: 30,
        ..s()
    });
    thread::sleep(Duration::from_millis(30));
    assert_eq!(fake.detect_calls.lock().unwrap().len(), 3);
    let log = q.log_since(0);
    assert!(
        log.iter()
            .any(|l| &*l.text
                == "fake ffmpeg, device 5; mixers: linear, hermite; codecs: h264, hevc")
    );
    assert!(
        !log.iter().any(|l| l.text.contains("device 0")),
        "stale result not logged"
    );
}

/// Status changes wake the UI at once, progress at most ~10 times a second.
#[test]
fn notify_coalesces_progress() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let times: Arc<Mutex<Vec<Instant>>> = Arc::default();
    let t = Arc::clone(&times);
    let q = Queue::with_backend(
        s(),
        Some(Arc::new(move || t.lock().unwrap().push(Instant::now()))),
        None,
        Arc::clone(&fake) as Arc<dyn Backend>,
    );
    q.add_paths(&[touch(tmp.path(), "spam.mp4")]);
    wait_for(&q, |rows| rows[0].status == JobStatus::Ready);
    wait_until("capabilities", || q.capabilities().is_some());
    thread::sleep(Duration::from_millis(150));
    let rev = q.revision();
    let before = times.lock().unwrap().len();
    let t0 = Instant::now();
    assert_eq!(q.start(&s()), Ok(1));
    assert!(q.wait_idle(Some(LONG)));
    let run_time = t0.elapsed();
    thread::sleep(Duration::from_millis(150));
    let calls = times.lock().unwrap()[before..].to_vec();
    // ~600 progress events: the revision moved for each, the callback far less often.
    assert!(q.revision() - rev > 300, "{}", q.revision() - rev);
    let allowed = (run_time.as_millis() / 100) as usize + 12;
    assert!(
        calls.len() >= 3 && calls.len() <= allowed,
        "{} calls in {run_time:?}",
        calls.len()
    );
    assert!(
        calls.first().unwrap().duration_since(t0) < Duration::from_millis(100),
        "start notified at once"
    );
}

/// The callback may call back into the queue (it holds only a WeakQueue).
#[test]
fn notify_callback_can_call_back_into_the_queue() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let slot: Arc<OnceLock<WeakQueue>> = Arc::default();
    let seen = Arc::new(AtomicUsize::new(0));
    let (s2, n) = (Arc::clone(&slot), Arc::clone(&seen));
    let q = Queue::with_backend(
        s(),
        Some(Arc::new(move || {
            if let Some(q) = s2.get().and_then(WeakQueue::upgrade) {
                let rows = q.snapshot();
                let _ = (
                    q.overall(),
                    q.revision(),
                    q.len(),
                    q.is_running(),
                    q.capabilities(),
                );
                let _ = (q.log_since(0), q.native_support(), q.take_run_summary());
                q.set_settings(&Settings::default());
                n.fetch_add(rows.len(), Ordering::SeqCst);
            }
        })),
        None,
        Arc::clone(&fake) as Arc<dyn Backend>,
    );
    slot.set(q.downgrade()).ok().unwrap();
    let names: Vec<String> = (0..4).map(|i| format!("c{i}.mp4")).collect();
    let paths: Vec<PathBuf> = names.iter().map(|n| touch(tmp.path(), n)).collect();
    q.add_paths(&paths);
    wait_for(&q, |rows| rows.iter().all(|r| r.status == JobStatus::Ready));
    wait_until("capabilities", || q.capabilities().is_some());
    let two = Settings {
        parallel_jobs: 2,
        ..s()
    };
    assert_eq!(q.start(&two), Ok(4));
    assert!(q.wait_idle(Some(LONG)), "no deadlock");
    assert!(q.snapshot().iter().all(|r| r.status == JobStatus::Done));
    wait_until("callbacks", || seen.load(Ordering::SeqCst) > 0);
}

/// Dropping the last handle mid-run stops the render and joins every thread.
#[test]
fn dropping_the_queue_while_running_stops_and_joins() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let two = Settings {
        parallel_jobs: 2,
        ..s()
    };
    let q = ready_queue(
        &fake,
        tmp.path(),
        &["hold a.mp4", "hold b.mp4", "c.mp4"],
        &two,
    );
    let weak = q.downgrade();
    assert_eq!(q.start(&two), Ok(3));
    wait_until("two running", || fake.running.load(Ordering::SeqCst) == 2);
    let clone = q.clone();
    drop(q);
    assert!(weak.upgrade().is_some(), "a clone keeps it alive");
    assert!(clone.is_running());
    let t0 = Instant::now();
    drop(clone);
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    assert!(weak.upgrade().is_none());
    assert_eq!(fake.running.load(Ordering::SeqCst), 0, "workers joined");
    let seen = fake.seen();
    assert_eq!(seen.len(), 2, "no new row started during shutdown");
    assert!(seen.iter().all(|j| j.stopping), "a shutdown is a Stop");
}

#[test]
fn labels_and_texts() {
    use fmb_queue::{Overall, RunSummary};
    let o = Overall {
        fraction: 0.4,
        active: 2,
        finished: 1,
        total: 5,
        speed: Some(3.84),
        eta: Some(42.0),
        elapsed: 28.0,
    };
    assert_eq!(
        o.message(),
        "Rendering 3/5 \u{b7} 3.8x realtime \u{b7} 0:42 left"
    );
    let idle = Overall {
        active: 0,
        finished: 0,
        speed: None,
        eta: None,
        ..o
    };
    assert_eq!(idle.message(), "Rendering 1/5");
    let summary = RunSummary {
        total: 2,
        done: 2,
        failed: 0,
        cancelled: 0,
        elapsed: Duration::from_secs(62),
        stopped: false,
        first_output: None,
    };
    assert_eq!(summary.message(), "Rendered 2 of 2 in 1:02");
    assert!(summary.all_succeeded());
    assert_eq!(
        StartError::AlreadyRunning.to_string(),
        "A render is already running"
    );
    assert_eq!(StartError::NothingToDo.to_string(), "Nothing to render");
    assert_eq!(
        StartError::OutputFolder("x".into()).to_string(),
        "Output folder: x"
    );
}

#[test]
fn reduced_output_rate_shows_in_the_plan() {
    let tmp = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let sixty = Settings {
        output_fps: 60,
        ..s()
    };
    let q = ready_queue(&fake, tmp.path(), &["a_120fps.mp4", "b.mp4"], &sixty);
    let rows = q.snapshot();
    let plain = "4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28";
    let reduced = format!("{plain} \u{2192} 60 fps");
    assert_eq!(rows[0].plan_label(&sixty), reduced);
    assert_eq!(
        rows[1].plan_label(&sixty),
        plain,
        "a 60 fps clip keeps its rate"
    );
    assert_eq!(rows[0].plan_label(&s()), plain);
    let native = Settings {
        output_fps: 60,
        ..native_settings()
    };
    // Flow blur reduces 120 -> 60 too (RULE_FLOW_WHOLE_RATIO: a whole factor).
    assert!(rows[0].plan_label(&native).ends_with(" \u{2192} 60 fps"));
    assert!(!rows[1].plan_label(&native).contains('\u{2192}'));

    // Frozen per row when the run starts.
    assert_eq!(q.start(&sixty), Ok(2));
    assert!(q.wait_idle(Some(LONG)));
    let rows = q.snapshot();
    assert_eq!(rows[0].run.as_ref().unwrap().summary, reduced);
    assert_eq!(rows[1].run.as_ref().unwrap().summary, plain);
    assert_eq!(rows[0].plan_label(&s()), reduced);
}
