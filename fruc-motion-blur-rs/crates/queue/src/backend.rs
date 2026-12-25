//! What the queue runs: ffmpeg through fmb-core, or a stand-in (tests, previews).

use std::path::Path;

use fmb_core::{Capabilities, Event, JobRequest, Outcome, ProbeInfo};

/// The engine calls the queue makes, all from its background threads and never while the
/// queue's lock is held. [`FfmpegBackend`] is the real one; tests pass their own through
/// [`crate::Queue::with_backend`] so no ffmpeg is needed.
pub trait Backend: Send + Sync + 'static {
    /// ffmpeg and ffprobe were found ([`fmb_core::ffmpeg_available`]).
    fn ffmpeg_available(&self) -> bool;
    /// [`fmb_core::detect_capabilities`]: may take seconds.
    fn detect_capabilities(&self, device_index: u32) -> Capabilities;
    /// [`fmb_core::probe`] of a file being added.
    fn probe(&self, input: &Path) -> fmb_core::Result<ProbeInfo>;
    /// [`fmb_core::run_job`]: runs one job to its end, honouring `req.cancel`.
    fn run_job(&self, req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome;
}

/// The real engine: fmb-core with the ffmpeg/ffprobe it finds.
#[derive(Debug, Clone, Copy, Default)]
pub struct FfmpegBackend;

impl Backend for FfmpegBackend {
    fn ffmpeg_available(&self) -> bool {
        fmb_core::ffmpeg_available()
    }

    fn detect_capabilities(&self, device_index: u32) -> Capabilities {
        fmb_core::detect_capabilities(device_index)
    }

    fn probe(&self, input: &Path) -> fmb_core::Result<ProbeInfo> {
        fmb_core::probe(input)
    }

    fn run_job(&self, req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome {
        fmb_core::run_job(req, events)
    }
}
