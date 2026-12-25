//! What the UI drives: the real job queue, or (self-test builds) a fake one that produces
//! every row state without running ffmpeg. Both have the same quick, non-blocking methods.

use fmb_core::{Capabilities, Settings};
use fmb_queue::{JobId, JobView, LogLine, Overall, Queue, RunSummary, StartError};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

#[cfg(feature = "selftest")]
use crate::selftest::fake::FakeQueue;

#[derive(Clone)]
pub enum Backend {
    Real(Queue),
    #[cfg(feature = "selftest")]
    Fake(Arc<FakeQueue>),
}

/// The real queue, waking the UI on every change. The callback holds only the egui context
/// (no queue handle), so dropping the app drops the queue.
pub fn real(settings: Settings, ctx: &egui::Context) -> Backend {
    let ctx = ctx.clone();
    let notify: fmb_queue::Notify = Arc::new(move || ctx.request_repaint());
    // The flow-blur engine (fmb-flow over fmb-native): the queue checks `support()` per
    // device and the Blur tab enables "Flow blur" when it is Ok.
    Backend::Real(Queue::new(
        settings,
        Some(notify),
        Some(fmb_flow::renderer()),
    ))
}

macro_rules! each {
    ($self:ident, $q:ident => $e:expr) => {
        match $self {
            Backend::Real($q) => $e,
            #[cfg(feature = "selftest")]
            Backend::Fake($q) => $e,
        }
    };
}

impl Backend {
    pub fn revision(&self) -> u64 {
        each!(self, q => q.revision())
    }

    pub fn snapshot(&self) -> Vec<JobView> {
        each!(self, q => q.snapshot())
    }

    pub fn overall(&self) -> Option<Overall> {
        each!(self, q => q.overall())
    }

    pub fn take_run_summary(&self) -> Option<RunSummary> {
        each!(self, q => q.take_run_summary())
    }

    /// `None` until the background capability detection has finished.
    pub fn capabilities(&self) -> Option<Arc<Capabilities>> {
        each!(self, q => q.capabilities())
    }

    /// The flow-blur engine: `None` when it is not in this build, else whether it can run.
    pub fn native_support(&self) -> Option<Result<(), String>> {
        each!(self, q => q.native_support())
    }

    /// Log lines after `seq` (the queue keeps the last 2000).
    pub fn log_since(&self, seq: u64) -> Vec<LogLine> {
        each!(self, q => q.log_since(seq))
    }

    pub fn is_running(&self) -> bool {
        each!(self, q => q.is_running())
    }

    /// Walks folders and stats files, so call it off the UI thread.
    pub fn add_paths(&self, paths: &[PathBuf]) -> usize {
        each!(self, q => q.add_paths(paths))
    }

    pub fn set_settings(&self, settings: &Settings) {
        each!(self, q => q.set_settings(settings))
    }

    pub fn remove(&self, ids: &[JobId]) -> usize {
        each!(self, q => q.remove(ids))
    }

    pub fn clear_finished(&self) -> usize {
        each!(self, q => q.clear_finished())
    }

    pub fn clear_all(&self) -> usize {
        each!(self, q => q.clear_all())
    }

    pub fn set_part(&self, ids: &[JobId], part: fmb_core::Part) {
        each!(self, q => q.set_part(ids, part));
    }

    pub fn start(&self, settings: &Settings) -> Result<usize, StartError> {
        each!(self, q => q.start(settings))
    }

    pub fn render_again(&self, ids: &[JobId], settings: &Settings) -> Result<usize, StartError> {
        each!(self, q => q.render_again(ids, settings))
    }

    /// Ends the clips being rendered (their partial output is kept) and goes on.
    pub fn skip_active(&self) {
        each!(self, q => q.skip_active())
    }

    pub fn stop(&self) {
        each!(self, q => q.stop())
    }
}

/// Queue calls that can take long run here, in order, on one worker thread: starting a run
/// checks and creates the output folder (seconds on an unreachable network share).
enum Command {
    Settings(Settings),
    Start(Settings),
    RenderAgain(Vec<JobId>, Settings),
}

/// The commands of a batch that still matter, in order: settings followed by anything else
/// are dropped (newer settings replace them, and a start applies its own).
fn coalesce(batch: Vec<Command>) -> Vec<Command> {
    let n = batch.len();
    batch
        .into_iter()
        .enumerate()
        .filter(|(i, c)| !(matches!(c, Command::Settings(_)) && i + 1 < n))
        .map(|(_, c)| c)
        .collect()
}

/// How a [`Worker::start`] or [`Worker::render_again`] went.
pub enum Started {
    Ok(usize),
    Refused(StartError),
    /// The worker thread is gone (it panicked); nothing was started.
    WorkerGone,
}

pub struct Worker {
    tx: Option<Sender<Command>>,
    started: Receiver<Result<usize, StartError>>,
}

impl Worker {
    pub fn new(backend: Backend, ctx: &egui::Context) -> Self {
        let (tx, rx) = mpsc::channel::<Command>();
        let (started_tx, started) = mpsc::channel();
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("queue-commands".into())
            .spawn(move || {
                while let Ok(first) = rx.recv() {
                    let mut batch = vec![first];
                    batch.extend(rx.try_iter());
                    for cmd in coalesce(batch) {
                        let result = match cmd {
                            Command::Settings(s) => {
                                backend.set_settings(&s);
                                continue;
                            }
                            Command::Start(s) => backend.start(&s),
                            Command::RenderAgain(ids, s) => backend.render_again(&ids, &s),
                        };
                        let _ = started_tx.send(result);
                        ctx.request_repaint();
                    }
                }
            });
        let tx = match spawned {
            Ok(_) => Some(tx),
            Err(e) => {
                log::error!("queue worker thread: {e}");
                None
            }
        };
        Self { tx, started }
    }

    fn send(&self, cmd: Command) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.send(cmd).is_ok())
    }

    /// Hands these settings to the queue (idle rows show the new plan), soon.
    pub fn set_settings(&self, settings: &Settings) {
        if !self.send(Command::Settings(settings.clone())) {
            log::error!("the queue worker is gone; settings not applied");
        }
    }

    /// Starts a run; the result comes from [`Worker::start_result`]. False if the worker is
    /// gone (the start then never happens).
    pub fn start(&self, settings: &Settings) -> bool {
        self.send(Command::Start(settings.clone()))
    }

    /// Renders finished rows again with these settings; answered like [`Worker::start`].
    pub fn render_again(&self, ids: Vec<JobId>, settings: &Settings) -> bool {
        self.send(Command::RenderAgain(ids, settings.clone()))
    }

    /// The answer to the last start or render-again, once there is one.
    pub fn start_result(&self) -> Option<Started> {
        match self.started.try_recv() {
            Ok(Ok(n)) => Some(Started::Ok(n)),
            Ok(Err(e)) => Some(Started::Refused(e)),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Started::WorkerGone),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_qp(qp: u32) -> Settings {
        Settings {
            qp,
            ..Settings::default()
        }
    }

    fn describe(cmds: &[Command]) -> Vec<String> {
        cmds.iter()
            .map(|c| match c {
                Command::Settings(s) => format!("set {}", s.qp),
                Command::Start(s) => format!("start {}", s.qp),
                Command::RenderAgain(ids, s) => format!("again {ids:?} {}", s.qp),
            })
            .collect()
    }

    #[test]
    fn only_the_newest_settings_are_applied_and_starts_keep_their_order() {
        let batch = vec![
            Command::Settings(with_qp(20)),
            Command::Settings(with_qp(22)),
            Command::Start(with_qp(22)),
            Command::RenderAgain(vec![3], with_qp(22)),
            Command::Settings(with_qp(30)),
            Command::Settings(with_qp(32)),
        ];
        assert_eq!(
            describe(&coalesce(batch)),
            ["start 22", "again [3] 22", "set 32"]
        );
        assert_eq!(
            describe(&coalesce(vec![Command::Settings(with_qp(20))])),
            ["set 20"]
        );
        assert!(coalesce(Vec::new()).is_empty());
    }
}
