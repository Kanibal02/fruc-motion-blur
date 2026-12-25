//! The queue itself: shared state behind one mutex, two analysis workers, a capability
//! detection thread, one coordinator thread per run with `parallel_jobs` render workers,
//! and the notifier thread.
//!
//! Locking discipline: the state mutex is never held while calling out (backend, native
//! renderer, notify callback). Cancel tokens are plain atomics and are set under it.

use std::collections::{HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use fmb_core::{
    CancelToken, Capabilities, Engine, Event, JobRequest, LogLevel, NativeRenderer, Outcome, Part,
    ProbeInfo, Settings, Stage,
};

use crate::backend::{Backend, FfmpegBackend};
use crate::job::{JobId, JobStatus, JobView, RunInfo};
use crate::notify::{Notifier, Notify};
use crate::paths::{expand, normalise};
use crate::report::{LogLine, Overall, RunSummary, StartError};

/// ffprobe two files at a time, as the Python analysis pool did.
const ANALYSIS_WORKERS: usize = 2;
/// Most log lines kept.
const LOG_CAP: usize = 2000;
/// `NotReady` text while capability detection (or the flow-blur check) is still running.
pub(crate) const STILL_CHECKING: &str = "the GPU check is still running";
/// `NotReady` text without ffmpeg.
pub(crate) const NO_FFMPEG: &str = "FFmpeg was not found in ffmpeg/bin or PATH";
/// `NotReady` text for the flow-blur engine when no renderer was passed in.
pub(crate) const NO_NATIVE: &str = "The flow-blur engine is not available in this build";
/// `native_support` while the check for the current device is running.
pub const NATIVE_CHECKING: &str = "Checking the GPU\u{2026}";
/// `OutputFolder` text when a custom folder is chosen but empty.
pub(crate) const NO_FOLDER: &str = "Choose a custom output folder or save beside the source.";
/// Error of a row whose render panicked or whose worker vanished.
const UNEXPECTED: &str = "The render stopped unexpectedly";

struct Row {
    view: JobView,
    /// Duplicate key: normalised, case-folded on Windows.
    key: String,
    /// `seq` of the last run this row was picked for (0: never). Lets the per-run loops walk
    /// the rows once instead of looking each run id up.
    run_seq: u64,
}

struct Run {
    seq: u64,
    /// Every row the run started with, in row order.
    ids: Vec<JobId>,
    /// Rows not started yet.
    pending: VecDeque<JobId>,
    /// Rows being rendered and their cancel tokens.
    active: Vec<(JobId, CancelToken)>,
    settings: Arc<Settings>,
    started: Instant,
    stopped: bool,
}

struct State {
    rows: Vec<Row>,
    next_id: JobId,
    settings: Settings,
    log: VecDeque<LogLine>,
    log_seq: u64,
    caps: Option<Arc<Capabilities>>,
    /// Flow-blur support for the current device; `None` while it is checked.
    native_ok: Option<Result<(), String>>,
    /// Bumped when the device changes; detection results of older generations are dropped.
    detect_gen: u64,
    tasks: VecDeque<JobId>,
    analysis_workers: usize,
    run: Option<Run>,
    run_seq: u64,
    summary: Option<RunSummary>,
    shutdown: bool,
}

impl State {
    fn row(&self, id: JobId) -> Option<&JobView> {
        self.rows.iter().find(|r| r.view.id == id).map(|r| &r.view)
    }

    fn row_mut(&mut self, id: JobId) -> Option<&mut JobView> {
        self.rows
            .iter_mut()
            .find(|r| r.view.id == id)
            .map(|r| &mut r.view)
    }

    fn log(&mut self, level: LogLevel, text: impl Into<Arc<str>>) {
        self.log_seq += 1;
        if self.log.len() >= LOG_CAP {
            self.log.pop_front();
        }
        self.log.push_back(LogLine {
            seq: self.log_seq,
            level,
            text: text.into(),
        });
    }

    /// Takes new settings. Returns whether anything changed, and the detection to start
    /// when the device changed (its capabilities are unknown until then).
    fn apply_settings(&mut self, s: &Settings) -> (bool, Option<(u64, u32)>) {
        if self.settings == *s {
            return (false, None);
        }
        let redetect = (s.device_index != self.settings.device_index).then(|| {
            self.detect_gen += 1;
            self.caps = None;
            self.native_ok = None;
            (self.detect_gen, s.device_index)
        });
        self.settings = s.clone();
        (true, redetect)
    }

    fn picked(&self, pick: &dyn Fn(&JobView) -> bool) -> Vec<JobId> {
        self.rows
            .iter()
            .filter(|r| pick(&r.view))
            .map(|r| r.view.id)
            .collect()
    }
}

/// Whether `s`'s engine can run, from what detection found.
fn engine_ready(
    s: &Settings,
    caps: Option<&Capabilities>,
    native: Option<&Result<(), String>>,
    has_native: bool,
) -> Result<(), String> {
    match s.engine {
        Engine::Fruc => {
            let caps = caps.ok_or(STILL_CHECKING)?;
            if !caps.ready() {
                let mut missing = caps.missing();
                if missing.is_empty() {
                    missing.push("frame mixer");
                }
                return Err(missing.join(", "));
            }
            if !caps.codecs.contains(&s.codec) {
                return Err(format!(
                    "{} encoding is not supported by this Vulkan device",
                    s.codec.label()
                ));
            }
            if !caps.mixers.contains(&s.mixer) {
                return Err(format!(
                    "the {} frame mixer is not supported by this ffmpeg build",
                    s.mixer.label()
                ));
            }
            Ok(())
        }
        Engine::Native if !has_native => Err(NO_NATIVE.into()),
        Engine::Native => match native {
            None => Err(STILL_CHECKING.into()),
            Some(r) => r.clone(),
        },
    }
}

/// Creates the custom output folder when one is chosen.
fn ensure_output_folder(s: &Settings) -> Result<(), StartError> {
    if s.output_same_as_source {
        return Ok(());
    }
    let dir = &s.output_directory;
    if dir.is_empty() {
        return Err(StartError::OutputFolder(NO_FOLDER.into()));
    }
    std::fs::create_dir_all(dir).map_err(|e| StartError::OutputFolder(format!("{dir}: {e}")))
}

struct Shared {
    state: Mutex<State>,
    /// Signalled on every change worker threads or `wait_idle` may wait for.
    changed: Condvar,
    revision: AtomicU64,
    notifier: Notifier,
    backend: Arc<dyn Backend>,
    native: Option<Arc<dyn NativeRenderer>>,
    /// Threads joined on shutdown (analysis workers and run coordinators).
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // A panic while holding the lock would be a bug in this crate; the state is still
        // usable, so keep going rather than poisoning every later call.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, guard: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed.wait(guard).unwrap_or_else(|e| e.into_inner())
    }

    /// Call after releasing the lock: wakes waiting threads and the UI at once.
    fn changed_now(&self) {
        self.revision.fetch_add(1, Ordering::SeqCst);
        self.changed.notify_all();
        self.notifier.now();
    }

    /// Progress numbers or log lines only: the UI is woken at most ~10 times a second.
    fn changed_progress(&self) {
        self.revision.fetch_add(1, Ordering::SeqCst);
        self.notifier.progress();
    }

    fn keep_thread(&self, handle: JoinHandle<()>) {
        let mut threads = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        threads.retain(|h| !h.is_finished());
        threads.push(handle);
    }

    /// Starts analysis workers (up to two) when there is queued work.
    fn ensure_analysis_workers(self: &Arc<Self>) {
        let mut st = self.lock();
        while !st.shutdown && !st.tasks.is_empty() && st.analysis_workers < ANALYSIS_WORKERS {
            let shared = Arc::clone(self);
            let spawned = thread::Builder::new()
                .name("fmb-analysis".into())
                .spawn(move || analysis_worker(&shared));
            match spawned {
                Ok(handle) => {
                    st.analysis_workers += 1;
                    self.keep_thread(handle);
                }
                // Retried on the next add; the tasks stay queued.
                Err(_) => break,
            }
        }
    }

    /// Capability detection (and the flow-blur check) for `device` in the background. Not
    /// joined on shutdown: it only runs short ffmpeg tests, and its result is dropped once
    /// the queue is gone or the device changed again.
    fn start_detection(self: &Arc<Self>, generation: u64, device: u32) {
        let sh = Arc::clone(self);
        let spawned = thread::Builder::new()
            .name("fmb-detect".into())
            .spawn(move || detect(&sh, generation, device));
        if let Err(e) = spawned {
            // Without a result `start` would answer "still running" until the device changes.
            detection_failed(
                self,
                generation,
                &format!("Could not start the GPU check: {e}"),
            );
        }
    }

    fn shutdown(&self) {
        let mut st = self.lock();
        if st.shutdown {
            return;
        }
        st.shutdown = true;
        st.tasks.clear();
        if let Some(run) = &mut st.run {
            run.stopped = true;
            for (_, token) in &run.active {
                token.stop();
            }
        }
        drop(st);
        self.notifier.stop();
        self.changed.notify_all();
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        let me = thread::current().id();
        for handle in threads {
            if handle.thread().id() != me {
                let _ = handle.join();
            }
        }
    }
}

/// Message stored as the flow-blur reason when the GPU check itself broke down.
const DETECT_FAILED: &str = "The GPU check failed";

/// Ends detection `generation` without a result: nothing counts as available, with `why` in
/// the log, so `start` reports what is missing instead of waiting forever.
fn detection_failed(sh: &Shared, generation: u64, why: &str) {
    let mut st = sh.lock();
    if st.shutdown || st.detect_gen != generation {
        return;
    }
    st.log(LogLevel::Error, why.to_string());
    if sh.native.is_some() && st.native_ok.is_none() {
        st.native_ok = Some(Err(DETECT_FAILED.into()));
    }
    st.caps = Some(Arc::new(Capabilities::default()));
    drop(st);
    sh.changed_now();
}

fn detect(sh: &Shared, generation: u64, device: u32) {
    let current = |st: &State| !st.shutdown && st.detect_gen == generation;
    if let Some(native) = &sh.native {
        // A panicking check must not leave the queue "checking" forever.
        let support = catch_unwind(AssertUnwindSafe(|| native.support(device)))
            .unwrap_or_else(|_| Err(DETECT_FAILED.into()));
        let mut st = sh.lock();
        if !current(&st) {
            return;
        }
        if let Err(why) = &support {
            st.log(LogLevel::Info, format!("Flow blur is not available: {why}"));
        }
        st.native_ok = Some(support);
        drop(st);
        sh.changed_now();
    }
    let caps = match catch_unwind(AssertUnwindSafe(|| sh.backend.detect_capabilities(device))) {
        Ok(caps) => caps,
        Err(_) => {
            detection_failed(sh, generation, "The GPU check stopped unexpectedly");
            return;
        }
    };
    let mut st = sh.lock();
    if !current(&st) {
        return;
    }
    if caps.ready() {
        let mixers: Vec<&str> = caps.mixers.iter().map(|m| m.key()).collect();
        let codecs: Vec<&str> = caps.codecs.iter().map(|c| c.key()).collect();
        let line = format!(
            "{}; mixers: {}; codecs: {}",
            caps.version,
            mixers.join(", "),
            codecs.join(", ")
        );
        st.log(LogLevel::Info, line);
    } else {
        let mut missing = caps.missing();
        if missing.is_empty() {
            missing.push("frame mixer");
        }
        st.log(LogLevel::Error, format!("Missing: {}", missing.join(", ")));
    }
    st.caps = Some(Arc::new(caps));
    drop(st);
    sh.changed_now();
}

fn analysis_worker(sh: &Shared) {
    loop {
        let id = {
            let mut st = sh.lock();
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(id) = st.tasks.pop_front() {
                    break id;
                }
                st = sh.wait(st);
            }
        };
        analyse(sh, id);
    }
}

/// Python `_probe_jobs` + the `probe_ready` / `probe_failed` events.
fn analyse(sh: &Shared, id: JobId) {
    let path: Arc<Path> = {
        let st = sh.lock();
        match st.row(id) {
            Some(row) if row.status == JobStatus::Analysing => Arc::clone(&row.path),
            _ => return,
        }
    };
    let result = sh.backend.probe(&path);
    let mut st = sh.lock();
    let Some(row) = st.row_mut(id) else { return };
    // A late probe never overwrites a row that moved on.
    if row.status != JobStatus::Analysing {
        return;
    }
    match result {
        Ok(info) => {
            row.info = Some(Arc::new(info));
            row.status = JobStatus::Ready;
        }
        Err(e) => {
            row.status = JobStatus::Failed;
            row.error = e.to_string().into();
            let line = format!("{}: {e}", row.name);
            st.log(LogLevel::Error, line);
        }
    }
    drop(st);
    sh.changed_now();
}

/// Python `_run_queue`: `workers` render workers take the run's rows in order, then the run
/// finishes.
fn run_all(sh: &Shared, seq: u64, workers: usize) {
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .filter_map(|_| {
                thread::Builder::new()
                    .name("fmb-render".into())
                    .spawn_scoped(scope, || render_worker(sh, seq))
                    .ok()
            })
            .collect();
        if handles.is_empty() {
            render_worker(sh, seq);
        }
        for handle in handles {
            // A panicking worker is a bug; finish_run marks what it left behind.
            let _ = handle.join();
        }
    });
    finish_run(sh, seq);
}

struct NextJob {
    id: JobId,
    path: Arc<Path>,
    info: Option<Arc<ProbeInfo>>,
    token: CancelToken,
    settings: Arc<Settings>,
}

/// Takes the next row of the run (Python `_run_one`'s stop check) and marks it Rendering.
fn next_job(sh: &Shared, seq: u64) -> Option<NextJob> {
    let mut st = sh.lock();
    loop {
        if st.shutdown {
            return None;
        }
        let (id, token, settings) = {
            let run = st.run.as_mut().filter(|r| r.seq == seq && !r.stopped)?;
            let id = run.pending.pop_front()?;
            let token = CancelToken::new();
            run.active.push((id, token.clone()));
            (id, token, Arc::clone(&run.settings))
        };
        let Some(row) = st.row_mut(id) else {
            // Run rows cannot be removed; just in case.
            if let Some(run) = &mut st.run {
                run.active.retain(|(a, _)| *a != id);
            }
            continue;
        };
        row.status = JobStatus::Rendering;
        row.progress = 0.0;
        row.speed = None;
        row.eta = None;
        return Some(NextJob {
            id,
            path: Arc::clone(&row.path),
            info: row.job_info(),
            token,
            settings,
        });
    }
}

fn render_worker(sh: &Shared, seq: u64) {
    while let Some(job) = next_job(sh, seq) {
        sh.changed_now();
        let req = JobRequest {
            input: &job.path,
            settings: &job.settings,
            cancel: &job.token,
            // The token says later whether it was a Skip (cancel) or a Stop.
            remux_partial_on_cancel: true,
            native: sh.native.as_deref(),
            probe: job.info.as_deref(),
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            sh.backend
                .run_job(&req, &mut |event| on_event(sh, job.id, event))
        }))
        .unwrap_or_else(|_| Outcome::Failed {
            error: UNEXPECTED.into(),
            output: None,
        });
        finish_job(sh, seq, job.id, outcome);
    }
}

/// A job event: row fields, the log, and a wake-up (immediate for visible changes).
fn on_event(sh: &Shared, id: JobId, event: Event) {
    let mut st = sh.lock();
    let mut now = false;
    match event {
        Event::Probed(info) => {
            // (a part's facts are the job's own; the row keeps the whole clip's)
            if let Some(row) = st.row_mut(id)
                && info.cut.is_none()
                && row.info.as_deref() != Some(&info)
            {
                row.info = Some(Arc::new(info));
                now = true;
            }
        }
        Event::Command { command, filter } => {
            // Flow blur has no filter graph: its "filter" is the engine's settings, and its
            // command names what the in-process engine reads and writes.
            let line = if command.starts_with("flow-blur engine: ") {
                st.log(LogLevel::Info, command.clone());
                format!("Engine settings: {filter}")
            } else {
                format!("Filter: {filter}")
            };
            if let Some(row) = st.row_mut(id) {
                row.command = command.into();
                row.filter = filter.into();
            }
            st.log(LogLevel::Info, line);
            now = true;
        }
        Event::Stage(stage) => {
            let status = match stage {
                Stage::Remuxing => JobStatus::Remuxing,
                Stage::Probing | Stage::Rendering => JobStatus::Rendering,
            };
            if let Some(row) = st.row_mut(id)
                && row.status != status
            {
                row.status = status;
                row.progress = 0.0;
                row.speed = None;
                row.eta = None;
                now = true;
            }
        }
        Event::Progress(p) => {
            if let Some(row) = st.row_mut(id) {
                // Never backwards within a stage (Python: max(job.progress, fraction)); a
                // non-finite fraction is ignored. A stage change resets it to 0 above.
                if p.fraction.is_finite() {
                    row.progress = row.progress.max(p.fraction.clamp(0.0, 1.0));
                }
                row.speed = p.speed.filter(|v| *v > 0.0);
                row.eta = p.eta_secs;
            }
        }
        Event::Log { level, line } => st.log(level, line),
    }
    drop(st);
    if now {
        sh.changed_now();
    } else {
        sh.changed_progress();
    }
}

fn path_text(p: Option<&Path>) -> Arc<str> {
    p.map_or_else(
        || Arc::from(""),
        |p| Arc::from(p.to_string_lossy().as_ref()),
    )
}

/// Stores how a row ended.
fn finish_job(sh: &Shared, seq: u64, id: JobId, outcome: Outcome) {
    let mut st = sh.lock();
    if let Some(run) = st.run.as_mut().filter(|r| r.seq == seq) {
        run.active.retain(|(a, _)| *a != id);
    }
    if let Some(row) = st.row_mut(id) {
        row.speed = None;
        row.eta = None;
        match outcome {
            Outcome::Done(result) => {
                row.status = JobStatus::Done;
                row.progress = 1.0;
                row.error = Arc::from("");
                row.output = path_text(Some(&result.output));
                row.result = Some(Arc::new(result));
            }
            Outcome::Cancelled { output, message } => {
                row.status = JobStatus::Cancelled;
                row.error = message.into();
                row.output = path_text(output.as_deref());
            }
            Outcome::Failed { error, output } => {
                row.status = JobStatus::Failed;
                row.error = error.into();
                row.output = path_text(output.as_deref());
            }
        }
    }
    drop(st);
    sh.changed_now();
}

/// Python `queue_finished`: ends the run and stores its summary.
fn finish_run(sh: &Shared, seq: u64) {
    let mut st = sh.lock();
    let Some(run) = st.run.take_if(|r| r.seq == seq) else {
        return;
    };
    let mut summary = RunSummary {
        total: run.ids.len(),
        done: 0,
        failed: 0,
        cancelled: 0,
        elapsed: run.started.elapsed(),
        stopped: run.stopped,
        first_output: None,
    };
    for row in st
        .rows
        .iter_mut()
        .filter(|r| r.run_seq == seq)
        .map(|r| &mut r.view)
    {
        if row.in_run {
            match row.status {
                // Only reachable if a worker died or the queue shut down mid-run.
                JobStatus::Rendering | JobStatus::Remuxing => {
                    row.status = JobStatus::Failed;
                    row.error = UNEXPECTED.into();
                }
                JobStatus::Queued => {
                    row.status = JobStatus::Ready;
                    row.run = None;
                }
                _ => {}
            }
            row.in_run = false;
        }
        match row.status {
            JobStatus::Done => {
                summary.done += 1;
                if summary.first_output.is_none() {
                    summary.first_output = Some(row.output.to_string());
                }
            }
            JobStatus::Failed => summary.failed += 1,
            JobStatus::Cancelled => summary.cancelled += 1,
            _ => {}
        }
    }
    st.log(LogLevel::Info, summary.message());
    st.summary = Some(summary);
    drop(st);
    sh.changed_now();
}

/// The job queue. Cheap to clone (all clones share one queue) and `Send + Sync`. Every
/// method returns quickly (except [`wait_idle`](Self::wait_idle)); the work happens on
/// background threads. Dropping the last clone stops a running render (the partial file is
/// kept as a Stop keeps it), waits for the worker threads and leaves no ffmpeg running.
#[derive(Clone)]
pub struct Queue {
    handle: Arc<Handle>,
}

/// A handle that does not keep the queue alive (for the notify callback).
#[derive(Clone)]
pub struct WeakQueue {
    handle: Weak<Handle>,
}

impl WeakQueue {
    /// The queue, if it still exists.
    pub fn upgrade(&self) -> Option<Queue> {
        self.handle.upgrade().map(|handle| Queue { handle })
    }
}

struct Handle {
    shared: Arc<Shared>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.shared.shutdown();
    }
}

impl std::fmt::Debug for Queue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Queue")
            .field("revision", &self.revision())
            .finish_non_exhaustive()
    }
}

impl Queue {
    /// The queue over the real engine (ffmpeg through fmb-core). Starts capability
    /// detection in the background and keeps ffmpeg/ffprobe warm.
    ///
    /// `notify` is called from a background thread after changes (never under the queue's
    /// lock); it must not hold a strong `Queue` (use [`WeakQueue`]) or the queue is never
    /// dropped.
    pub fn new(
        settings: Settings,
        notify: Option<Notify>,
        native: Option<Arc<dyn NativeRenderer>>,
    ) -> Queue {
        fmb_core::prewarm_tools();
        Queue::with_backend(settings, notify, native, Arc::new(FfmpegBackend))
    }

    /// [`Queue::new`] over another engine (tests, previews).
    pub fn with_backend(
        settings: Settings,
        notify: Option<Notify>,
        native: Option<Arc<dyn NativeRenderer>>,
        backend: Arc<dyn Backend>,
    ) -> Queue {
        let settings = settings.validated();
        let device = settings.device_index;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                rows: Vec::new(),
                next_id: 1,
                settings,
                log: VecDeque::new(),
                log_seq: 0,
                caps: None,
                native_ok: None,
                detect_gen: 1,
                tasks: VecDeque::new(),
                analysis_workers: 0,
                run: None,
                run_seq: 0,
                summary: None,
                shutdown: false,
            }),
            changed: Condvar::new(),
            revision: AtomicU64::new(0),
            notifier: Notifier::new(notify),
            backend,
            native,
            threads: Mutex::new(Vec::new()),
        });
        shared.start_detection(1, device);
        Queue {
            handle: Arc::new(Handle { shared }),
        }
    }

    fn sh(&self) -> &Arc<Shared> {
        &self.handle.shared
    }

    pub fn downgrade(&self) -> WeakQueue {
        WeakQueue {
            handle: Arc::downgrade(&self.handle),
        }
    }

    /// Adds files and folders (folders not recursive; video files only). Files already in
    /// the queue (same absolute path, case-insensitive on Windows) are skipped. New rows
    /// start as `Analysing` and are probed two at a time in the background. Works during a
    /// run too (the new rows are not part of it). Returns how many rows were added.
    ///
    /// Touches the file system, so a UI calls it off its event thread.
    pub fn add_paths(&self, paths: &[PathBuf]) -> usize {
        let files: Vec<(Arc<Path>, String)> = expand(paths).iter().map(|f| normalise(f)).collect();
        let sh = self.sh();
        let mut st = sh.lock();
        let mut existing: HashSet<String> = st.rows.iter().map(|r| r.key.clone()).collect();
        let mut added = 0;
        for (path, key) in files {
            if !existing.insert(key.clone()) {
                continue;
            }
            let id = st.next_id;
            st.next_id += 1;
            st.rows.push(Row {
                view: JobView::new(id, path),
                key,
                run_seq: 0,
            });
            st.tasks.push_back(id);
            added += 1;
        }
        if added > 0 {
            let text = format!("Added {added} file{}", if added == 1 { "" } else { "s" });
            st.log(LogLevel::Info, text);
        } else if !paths.is_empty() {
            st.log(LogLevel::Info, "No new supported video files were found");
        }
        drop(st);
        if added > 0 {
            sh.ensure_analysis_workers();
            sh.changed_now();
        } else if !paths.is_empty() {
            sh.changed_progress();
        }
        added
    }

    /// New current settings (validated): idle rows' plan labels and the next run use them.
    /// A new `device_index` forgets the capabilities and detects them again.
    pub fn set_settings(&self, s: &Settings) {
        let sh = self.sh();
        let s = s.clone().validated();
        let (changed, redetect) = sh.lock().apply_settings(&s);
        if let Some((generation, device)) = redetect {
            sh.start_detection(generation, device);
        }
        if changed {
            sh.changed_now();
        }
    }

    /// Which part of these clips to render. Not for rows of a run; a finished row whose part
    /// changes is ready to be rendered again.
    pub fn set_part(&self, ids: &[JobId], part: Part) {
        let sh = self.sh();
        let mut changed = false;
        for r in sh.lock().rows.iter_mut() {
            let row = &mut r.view;
            if row.part == part || !ids.contains(&row.id) || !row.can_remove() {
                continue;
            }
            row.part = part;
            changed = true;
            if row.status.is_finished() && row.info.is_some() {
                row.status = JobStatus::Ready;
                row.progress = 0.0;
                row.run = None;
                row.result = None;
                row.error = Arc::from("");
                row.output = Arc::from("");
                row.command = Arc::from("");
                row.filter = Arc::from("");
            }
        }
        if changed {
            sh.changed_now();
        }
    }

    fn remove_where(&self, pred: impl Fn(&JobView) -> bool) -> usize {
        let sh = self.sh();
        let mut st = sh.lock();
        let before = st.rows.len();
        st.rows.retain(|r| !pred(&r.view));
        let removed = before - st.rows.len();
        if removed > 0 {
            let live: HashSet<JobId> = st.rows.iter().map(|r| r.view.id).collect();
            st.tasks.retain(|id| live.contains(id));
        }
        drop(st);
        if removed > 0 {
            sh.changed_now();
        }
        removed
    }

    /// Removes the given rows that are not part of a run ([`JobView::can_remove`]).
    pub fn remove(&self, ids: &[JobId]) -> usize {
        let ids: HashSet<JobId> = ids.iter().copied().collect();
        self.remove_where(|r| ids.contains(&r.id) && r.can_remove())
    }

    /// Removes Done, Cancelled and Failed rows that are not part of a run.
    pub fn clear_finished(&self) -> usize {
        self.remove_where(|r| r.status.is_finished() && r.can_remove())
    }

    /// Removes every row that is not part of a run.
    pub fn clear_all(&self) -> usize {
        self.remove_where(JobView::can_remove)
    }

    /// Starts a run over every Ready row with `s` frozen for the run (`s` also becomes the
    /// current settings). Refuses while a run is active, with no Ready row, when ffmpeg or
    /// the chosen engine cannot run (`NotReady`, also while detection is still running),
    /// or when the custom output folder is unset or cannot be created. Returns the number
    /// of rows in the run.
    pub fn start(&self, s: &Settings) -> Result<usize, StartError> {
        self.begin(s, &|r: &JobView| r.status == JobStatus::Ready)
    }

    /// Renders the given finished rows again, now, with `s` (same checks as
    /// [`start`](Self::start)).
    pub fn render_again(&self, ids: &[JobId], s: &Settings) -> Result<usize, StartError> {
        let ids: HashSet<JobId> = ids.iter().copied().collect();
        self.begin(s, &|r: &JobView| {
            ids.contains(&r.id) && r.can_render_again()
        })
    }

    fn begin(&self, s: &Settings, pick: &dyn Fn(&JobView) -> bool) -> Result<usize, StartError> {
        let sh = self.sh();
        let s = s.clone().validated();
        let mut st = sh.lock();
        let (changed, redetect) = st.apply_settings(&s);
        let quick = if st.run.is_some() {
            Err(StartError::AlreadyRunning)
        } else if st.picked(pick).is_empty() {
            Err(StartError::NothingToDo)
        } else {
            Ok(())
        };
        let caps = st.caps.clone();
        let native_ok = st.native_ok.clone();
        drop(st);
        if let Some((generation, device)) = redetect {
            sh.start_detection(generation, device);
        }
        if changed {
            sh.changed_now();
        }
        quick?;
        if !sh.backend.ffmpeg_available() {
            return Err(StartError::NotReady(NO_FFMPEG.into()));
        }
        engine_ready(&s, caps.as_deref(), native_ok.as_ref(), sh.native.is_some())
            .map_err(StartError::NotReady)?;
        ensure_output_folder(&s)?;

        // Re-checked: another thread may have changed the queue meanwhile.
        let mut st = sh.lock();
        if st.run.is_some() {
            return Err(StartError::AlreadyRunning);
        }
        let ids = st.picked(pick);
        if ids.is_empty() {
            return Err(StartError::NothingToDo);
        }
        st.run_seq += 1;
        let seq = st.run_seq;
        // The run's plan without a clip (for the log line); rows get theirs with the clip's
        // frame rate (" → 60 fps" when the output rate is reduced).
        let info = Arc::new(RunInfo::of(&s, None));
        let picked: HashSet<JobId> = ids.iter().copied().collect();
        for r in st.rows.iter_mut().filter(|r| picked.contains(&r.view.id)) {
            r.run_seq = seq;
            let row = &mut r.view;
            {
                row.status = JobStatus::Queued;
                row.in_run = true;
                row.run = Some(match row.info.as_deref() {
                    Some(probe) => Arc::new(RunInfo::of(&s, Some(probe))),
                    None => Arc::clone(&info),
                });
                row.progress = 0.0;
                row.speed = None;
                row.eta = None;
                row.result = None;
                row.error = Arc::from("");
                row.output = Arc::from("");
                row.command = Arc::from("");
                row.filter = Arc::from("");
            }
        }
        let workers = usize::try_from(s.parallel_jobs)
            .unwrap_or(1)
            .clamp(1, 4)
            .min(ids.len());
        let n = ids.len();
        st.log(
            LogLevel::Info,
            format!(
                "Rendering {n} clip{} with {}, {workers} at a time",
                if n == 1 { "" } else { "s" },
                info.summary
            ),
        );
        st.run = Some(Run {
            seq,
            pending: ids.iter().copied().collect(),
            ids,
            active: Vec::new(),
            settings: Arc::new(s),
            started: Instant::now(),
            stopped: false,
        });
        drop(st);

        let runner = Arc::clone(sh);
        let spawned = thread::Builder::new()
            .name("fmb-run".into())
            .spawn(move || run_all(&runner, seq, workers));
        match spawned {
            Ok(handle) => sh.keep_thread(handle),
            Err(e) => {
                let mut st = sh.lock();
                let ids = st.run.as_ref().map(|r| r.ids.clone()).unwrap_or_default();
                for id in ids {
                    if let Some(row) = st.row_mut(id) {
                        row.status = JobStatus::Failed;
                        row.error = format!("Could not start the render thread: {e}").into();
                    }
                }
                drop(st);
                finish_run(sh, seq);
            }
        }
        sh.changed_now();
        Ok(n)
    }

    /// Python "Cancel active": ends the rows being rendered, keeps what was rendered so far
    /// (remuxed to MP4 when that is on) and continues with the next rows.
    pub fn skip_active(&self) {
        let st = self.sh().lock();
        if let Some(run) = &st.run {
            for (_, token) in &run.active {
                token.cancel();
            }
        }
    }

    /// Python "Stop queue": ends the active rows (a usable partial file is kept as it is,
    /// never remuxed) and sends the rows still waiting back to Ready. The run then finishes
    /// on its own with `stopped` set in its summary.
    pub fn stop(&self) {
        let sh = self.sh();
        let mut st = sh.lock();
        let Some(run) = &mut st.run else { return };
        run.stopped = true;
        for (_, token) in &run.active {
            token.stop();
        }
        let waiting: HashSet<JobId> = run.pending.drain(..).collect();
        let mut reanalyse = Vec::new();
        for row in st.rows.iter_mut().map(|r| &mut r.view) {
            if !waiting.contains(&row.id) {
                continue;
            }
            row.in_run = false;
            row.run = None;
            if row.info.is_some() {
                row.status = JobStatus::Ready;
            } else {
                // Joined through Render again after a failed probe: it was never analysed
                // successfully, so it is analysed again rather than shown as Ready.
                row.status = JobStatus::Analysing;
                row.error = Arc::from("");
                reanalyse.push(row.id);
            }
        }
        st.tasks.extend(reanalyse);
        st.log(LogLevel::Info, "Stopping the queue");
        drop(st);
        sh.ensure_analysis_workers();
        sh.changed_now();
    }

    pub fn is_running(&self) -> bool {
        self.sh().lock().run.is_some()
    }

    /// Blocks until no run is active, or `timeout` passes; true if idle. For the CLI and
    /// tests; a UI does not call this on its event thread.
    pub fn wait_idle(&self, timeout: Option<Duration>) -> bool {
        let sh = self.sh();
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut st = sh.lock();
        while st.run.is_some() && !st.shutdown {
            st = match deadline {
                None => sh.wait(st),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return false;
                    }
                    sh.changed
                        .wait_timeout(st, d - now)
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
            };
        }
        st.run.is_none()
    }

    /// Progress of the current run; `None` when idle.
    pub fn overall(&self) -> Option<Overall> {
        let st = self.sh().lock();
        let run = st.run.as_ref()?;
        let (mut total, mut prog, mut speed) = (0.0, 0.0, 0.0);
        let (mut active, mut finished) = (0, 0);
        let seq = run.seq;
        for row in st.rows.iter().filter(|r| r.run_seq == seq).map(|r| &r.view) {
            let d = row
                .length()
                .filter(|d| d.is_finite() && *d > 0.0)
                .unwrap_or(1.0);
            total += d;
            if !row.in_run {
                continue;
            }
            match row.status {
                s if s.is_finished() => {
                    prog += d;
                    finished += 1;
                }
                JobStatus::Rendering => {
                    prog += d * row.progress * 0.95;
                    active += 1;
                    speed += row.speed.unwrap_or(0.0);
                }
                JobStatus::Remuxing => {
                    prog += d * (0.95 + 0.05 * row.progress);
                    active += 1;
                }
                _ => {}
            }
        }
        let fraction = if total > 0.0 {
            (prog / total).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let elapsed = run.started.elapsed().as_secs_f64();
        Some(Overall {
            fraction,
            active,
            finished,
            total: run.ids.len(),
            speed: (speed > 0.0).then_some(speed),
            eta: (fraction > 0.03).then(|| elapsed / fraction - elapsed),
            elapsed,
        })
    }

    /// The summary of the last finished run, handed out once.
    pub fn take_run_summary(&self) -> Option<RunSummary> {
        self.sh().lock().summary.take()
    }

    /// All rows in order. Cheap enough to call every frame.
    pub fn snapshot(&self) -> Vec<JobView> {
        self.sh()
            .lock()
            .rows
            .iter()
            .map(|r| r.view.clone())
            .collect()
    }

    /// Increases on every change (progress and log lines included). Read it before
    /// [`snapshot`](Self::snapshot): if it is unchanged since the last one, nothing changed.
    pub fn revision(&self) -> u64 {
        self.sh().revision.load(Ordering::SeqCst)
    }

    pub fn len(&self) -> usize {
        self.sh().lock().rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Capabilities of the configured device; `None` until background detection finished
    /// (and again right after `device_index` changed).
    pub fn capabilities(&self) -> Option<Arc<Capabilities>> {
        self.sh().lock().caps.clone()
    }

    /// Whether the flow-blur engine can run on the configured device; `None` when it is not
    /// in this build. While the check runs (at start-up and after a device change) it is
    /// `Some(Err("Checking the GPU…"))`.
    pub fn native_support(&self) -> Option<Result<(), String>> {
        self.sh().native.as_ref()?;
        let st = self.sh().lock();
        Some(
            st.native_ok
                .clone()
                .unwrap_or_else(|| Err(NATIVE_CHECKING.into())),
        )
    }

    /// Log lines with a sequence number above `seq` (capped ring of 2000 lines).
    pub fn log_since(&self, seq: u64) -> Vec<LogLine> {
        let st = self.sh().lock();
        let start = st.log.partition_point(|l| l.seq <= seq);
        st.log.range(start..).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_is_send_sync_and_clone() {
        fn check<T: Send + Sync + Clone + 'static>() {}
        check::<Queue>();
        check::<WeakQueue>();
        check::<JobView>();
    }

    #[test]
    fn log_ring_is_capped_and_ordered() {
        let mut st = State {
            rows: Vec::new(),
            next_id: 1,
            settings: Settings::default(),
            log: VecDeque::new(),
            log_seq: 0,
            caps: None,
            native_ok: None,
            detect_gen: 1,
            tasks: VecDeque::new(),
            analysis_workers: 0,
            run: None,
            run_seq: 0,
            summary: None,
            shutdown: false,
        };
        for i in 0..2500 {
            st.log(LogLevel::Ffmpeg, format!("line {i}"));
        }
        assert_eq!(st.log.len(), LOG_CAP);
        assert_eq!(st.log.front().unwrap().seq, 501);
        assert_eq!(st.log.back().unwrap().seq, 2500);
        assert_eq!(&*st.log.back().unwrap().text, "line 2499");
    }
}
