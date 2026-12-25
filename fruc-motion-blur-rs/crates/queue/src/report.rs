//! Run totals, the end-of-run summary, start refusals and log lines.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use fmb_core::{LogLevel, fmt_dur};

/// Progress of the whole run.
#[derive(Debug, Clone, PartialEq)]
pub struct Overall {
    /// 0.0..=1.0, weighted by clip duration (rendering counts 95% of a clip, remuxing 5%).
    pub fraction: f64,
    /// Rows rendering or remuxing.
    pub active: usize,
    /// Rows of the run that are done, failed or cancelled.
    pub finished: usize,
    pub total: usize,
    /// Sum of the active renders' speeds (times realtime).
    pub speed: Option<f64>,
    /// Seconds left for the whole run (once 3% is done).
    pub eta: Option<f64>,
    /// Seconds since the run started.
    pub elapsed: f64,
}

impl Overall {
    /// `"Rendering 2/5 · 3.8x realtime · 0:42 left"`.
    pub fn message(&self) -> String {
        let (mut text, left) = self.parts();
        if let Some(speed) = self.speed {
            text.push_str(&format!(" \u{b7} {speed:.1}x realtime"));
        }
        if let Some(left) = left {
            text.push_str(&format!(" \u{b7} {left}"));
        }
        text
    }

    /// What stands before and behind the speed: `"Rendering 2/5"`, `"0:42 left"`.
    pub fn parts(&self) -> (String, Option<String>) {
        let current = (self.finished + self.active.max(1)).min(self.total);
        (
            format!("Rendering {current}/{}", self.total),
            self.eta.map(|eta| format!("{} left", fmt_dur(eta))),
        )
    }
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
pub struct RunSummary {
    /// Rows the run started with (rows Stop sent back to Ready included).
    pub total: usize,
    pub done: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub elapsed: Duration,
    /// The run was stopped before every row was rendered.
    pub stopped: bool,
    /// Output of the first row that finished Done, in row order.
    pub first_output: Option<String>,
}

impl RunSummary {
    /// Status-bar text for the finished run, for example
    /// `"Rendered 3 of 4 in 1:02 · 1 failed"` or `"Rendered 1 of 5 in 0:20 · 1 cancelled · stopped"`.
    pub fn message(&self) -> String {
        let mut text = format!(
            "Rendered {} of {} in {}",
            self.done,
            self.total,
            fmt_dur(self.elapsed.as_secs_f64())
        );
        if self.failed > 0 {
            text.push_str(&format!(" \u{b7} {} failed", self.failed));
        }
        if self.cancelled > 0 {
            text.push_str(&format!(" \u{b7} {} cancelled", self.cancelled));
        }
        if self.stopped {
            text.push_str(" \u{b7} stopped");
        }
        text
    }

    pub fn all_succeeded(&self) -> bool {
        !self.stopped && self.done == self.total
    }
}

/// Why [`crate::Queue::start`] or [`crate::Queue::render_again`] refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartError {
    AlreadyRunning,
    NothingToDo,
    /// The chosen engine cannot run; lists what is missing.
    NotReady(String),
    /// The output folder is not set or could not be created.
    OutputFolder(String),
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StartError::AlreadyRunning => f.write_str("A render is already running"),
            StartError::NothingToDo => f.write_str("Nothing to render"),
            StartError::NotReady(missing) => write!(f, "Cannot render: {missing}"),
            StartError::OutputFolder(why) => write!(f, "Output folder: {why}"),
        }
    }
}

impl std::error::Error for StartError {}

/// One line of the queue's log.
#[derive(Debug, Clone, PartialEq)]
pub struct LogLine {
    /// Increases by one per line, from 1.
    pub seq: u64,
    pub level: LogLevel,
    pub text: Arc<str>,
}
