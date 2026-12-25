//! One row of the queue as the UI sees it, and the labels of its columns.

use std::path::Path;
use std::sync::Arc;

use fmb_core::{
    Cut, Engine, JobResult, Part, ProbeInfo, Settings, classic_support_error, classic_support_fix,
    fmt_size, fps_filename_text, output_rate,
};

pub type JobId = u64;

/// Life of a row: `Analysing -> Ready | Failed`, then per run
/// `Queued -> Rendering -> [Remuxing] -> Done | Cancelled | Failed`. Stop sends rows that
/// were still `Queued` back to `Ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JobStatus {
    Analysing,
    Ready,
    Queued,
    Rendering,
    Remuxing,
    Done,
    Cancelled,
    Failed,
}

impl JobStatus {
    /// Done, Cancelled or Failed.
    pub fn is_finished(self) -> bool {
        matches!(
            self,
            JobStatus::Done | JobStatus::Cancelled | JobStatus::Failed
        )
    }

    /// Rendering or Remuxing.
    pub fn is_active(self) -> bool {
        matches!(self, JobStatus::Rendering | JobStatus::Remuxing)
    }
}

/// Settings frozen when a row started.
#[derive(Debug, Clone, PartialEq)]
pub struct RunInfo {
    pub engine: Engine,
    /// For example `"4× · Linear · H.265 QP 28"`, plus `" → 60 fps"` when the output rate
    /// is reduced (`Settings::output_fps`).
    pub summary: String,
    /// Frames per second of the output (0: not known).
    pub rate: f64,
}

impl RunInfo {
    pub(crate) fn of(s: &Settings, info: Option<&ProbeInfo>) -> RunInfo {
        RunInfo {
            engine: s.engine,
            summary: plan_summary(s, info),
            rate: info.map_or(0.0, |i| fmb_core::output_rate(i, s).to_f64()),
        }
    }
}

/// One row as the UI sees it; large parts are shared behind `Arc`, so a snapshot is cheap.
#[derive(Debug, Clone)]
pub struct JobView {
    pub id: JobId,
    pub path: Arc<Path>,
    pub name: Arc<str>,
    pub status: JobStatus,
    pub info: Option<Arc<ProbeInfo>>,
    /// The part of the clip that is rendered.
    pub part: Part,
    /// 0.0..=1.0 of the current stage (render or remux).
    pub progress: f64,
    /// Times realtime, while rendering.
    pub speed: Option<f64>,
    /// Seconds left in the current stage.
    pub eta: Option<f64>,
    /// The settings the row was (or is being) rendered with; `None` until it first joins a
    /// run, and again when Stop sends it back to Ready.
    pub run: Option<Arc<RunInfo>>,
    pub result: Option<Arc<JobResult>>,
    /// Why it failed, or the cancel message ("Cancelled; output saved at ...").
    pub error: Arc<str>,
    /// Output file: the MP4 (or intermediate) of a done row, the partial file kept by a
    /// cancel, or the intermediate kept when only the remux failed. Empty otherwise.
    pub output: Arc<str>,
    /// The last render command line of this row (quoted for display).
    pub command: Arc<str>,
    /// Its filter graph.
    pub filter: Arc<str>,
    /// Part of the current run (queued, active, or already finished in it). Cleared when
    /// the run ends.
    pub in_run: bool,
}

impl JobView {
    pub(crate) fn new(id: JobId, path: Arc<Path>) -> JobView {
        let name: Arc<str> = path
            .file_name()
            .map_or_else(|| path.to_string_lossy(), |n| n.to_string_lossy())
            .into();
        JobView {
            id,
            path,
            name,
            status: JobStatus::Analysing,
            info: None,
            part: Part::Whole,
            progress: 0.0,
            speed: None,
            eta: None,
            run: None,
            result: None,
            error: Arc::from(""),
            output: Arc::from(""),
            command: Arc::from(""),
            filter: Arc::from(""),
            in_run: false,
        }
    }
}

/// The blur plan text of `s` for a clip probed as `info`, as the Blur plan column shows it.
pub(crate) fn plan_summary(s: &Settings, info: Option<&ProbeInfo>) -> String {
    let codec = format!("{} QP {}", s.codec.label(), s.qp);
    let plan = match s.engine {
        Engine::Fruc => format!(
            "{}\u{d7} \u{b7} {} \u{b7} {codec}",
            s.multiplier,
            s.mixer.label()
        ),
        Engine::Native => format!(
            "Flow blur \u{b7} {} samples \u{b7} {:.0}% \u{b7} {codec}",
            s.max_samples,
            s.blur_amount * 100.0
        ),
    };
    match info.map(|p| (p.fps, output_rate(p, s))) {
        Some((source, out)) if out != source => {
            format!("{plan} \u{2192} {} fps", fps_filename_text(out))
        }
        _ => plan,
    }
}

impl JobView {
    /// Source column: the probe summary, or what is happening instead.
    pub fn source_label(&self) -> String {
        match (&self.info, self.status) {
            (Some(info), _) => info.details(),
            (None, JobStatus::Analysing) => "Analysing\u{2026}".into(),
            (None, JobStatus::Failed) => "Unreadable".into(),
            (None, _) => String::new(),
        }
    }

    /// The part to render in seconds; `None` for the whole clip or before it was read.
    pub fn cut(&self) -> Option<Cut> {
        self.part.cut(self.info.as_ref()?.duration)
    }

    /// Seconds of video to render.
    pub fn length(&self) -> Option<f64> {
        let whole = self.info.as_ref()?.duration;
        Some(self.cut().map_or(whole, Cut::length))
    }

    /// The clip as it goes to a render: only its part.
    pub fn job_info(&self) -> Option<Arc<ProbeInfo>> {
        let info = self.info.as_ref()?;
        Some(match self.cut() {
            Some(_) => Arc::new(info.part(self.part)),
            None => Arc::clone(info),
        })
    }

    /// Blur plan column: the frozen run settings for started rows, else `s`.
    pub fn plan_label(&self, s: &Settings) -> String {
        match &self.run {
            Some(run) => run.summary.clone(),
            None => plan_summary(s, self.info.as_deref()),
        }
    }

    /// Progress pill text.
    pub fn progress_label(&self) -> String {
        let pct = (self.progress.clamp(0.0, 1.0) * 100.0).floor();
        match self.status {
            JobStatus::Analysing => "Analysing\u{2026}".into(),
            JobStatus::Ready => "Ready".into(),
            JobStatus::Queued => "Queued".into(),
            JobStatus::Rendering => match self.speed {
                Some(speed) => format!("Rendering {pct:.0}% \u{b7} {speed:.1}x"),
                None => format!("Rendering {pct:.0}%"),
            },
            JobStatus::Remuxing => format!("Remuxing {pct:.0}%"),
            JobStatus::Done => "Done".into(),
            JobStatus::Cancelled => "Cancelled".into(),
            JobStatus::Failed => "Failed".into(),
        }
    }

    /// Result column: `"24.3 MB · 3.9x"`, `"error"` for failures, else empty.
    pub fn result_label(&self) -> String {
        match (self.status, &self.result) {
            (JobStatus::Done, Some(r)) => {
                format!("{} \u{b7} {:.1}x", fmt_size(r.size_bytes), r.speed)
            }
            (JobStatus::Failed, _) => "error".into(),
            _ => String::new(),
        }
    }

    /// Why this waiting row cannot be rendered with `s` and what to change, as
    /// (`fmb_core::classic_support_error`, `fmb_core::classic_support_fix`): a source the
    /// Classic engine cannot read ("Use Flow blur"), HDR with H.264 ("Use HEVC or AV1").
    /// Only for a probed Ready row outside a run; it follows the current settings, so it shows
    /// as soon as the file is added and goes away when the engine or codec is changed.
    pub fn support_problem(&self, s: &Settings) -> Option<(String, &'static str)> {
        if self.status != JobStatus::Ready || self.in_run {
            return None;
        }
        let info = self.info.as_deref()?;
        Some((
            classic_support_error(info, s)?,
            classic_support_fix(info, s)?,
        ))
    }

    /// Rows that are not part of a run can be removed.
    pub fn can_remove(&self) -> bool {
        !self.in_run && !self.status.is_active()
    }

    /// Finished rows outside a run can be rendered again.
    pub fn can_render_again(&self) -> bool {
        self.status.is_finished() && !self.in_run
    }
}
