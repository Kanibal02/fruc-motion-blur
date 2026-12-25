//! UI-independent job queue for FRUC Motion Blur (docs/DESIGN.md section 4): rows with
//! cheap snapshots, a revision counter and a notify callback; background analysis (ffprobe
//! two files at a time) and capability detection; runs with settings frozen at start and
//! `parallel_jobs` render workers; Skip (Python "Cancel active") and Stop (Python "Stop
//! queue"); run summaries and a capped log.
//!
//! Threads only, no async runtime and no UI types. The UI talks to a [`Queue`] handle:
//! - mutations ([`Queue::add_paths`], [`Queue::set_settings`], [`Queue::start`],
//!   [`Queue::render_again`], [`Queue::skip_active`], [`Queue::stop`], ...) are quick calls
//!   (`add_paths` and `start` touch the file system, so call them off the event thread);
//! - state is read through [`Queue::snapshot`], [`Queue::overall`],
//!   [`Queue::take_run_summary`], [`Queue::capabilities`], [`Queue::log_since`];
//! - [`Queue::revision`] changes whenever anything changed, and the optional [`Notify`]
//!   callback fires from a background thread (immediately for status changes, at most ~10
//!   times a second for progress and log lines), never while the queue's lock is held. It
//!   must hold only a [`WeakQueue`].
//!
//! The engine calls go through [`Backend`]; [`Queue::new`] uses [`FfmpegBackend`] (fmb-core),
//! tests pass their own through [`Queue::with_backend`].

mod backend;
mod job;
mod notify;
mod paths;
mod queue;
mod report;

pub use backend::{Backend, FfmpegBackend};
pub use job::{JobId, JobStatus, JobView, RunInfo};
pub use notify::Notify;
pub use queue::{NATIVE_CHECKING, Queue, WeakQueue};
pub use report::{LogLine, Overall, RunSummary, StartError};
