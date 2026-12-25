//! fmb-flow: the fmb-native flow-blur engine behind fmb-core's [`NativeRenderer`] seam.
//!
//! Core picks the intermediate path (`.ts` for H.264/HEVC, `.mkv` for AV1) and does the
//! remux, naming and clean-up; the engine's ffmpeg encode child picks the muxer from the
//! file extension, so the intermediate is written exactly where core expects it.
//!
//! In the app and in `fmb` the engine runs in a helper process (the same program started
//! again, see [`worker_main`]): a graphics driver reset can leave the driver spinning for
//! ever inside the process that lost the device, and only ending that process helps.

pub mod cards;
mod protocol;
mod supervise;
mod worker;

pub use worker::worker_main;

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use fmb_core::{CancelToken, NativeJob, NativeRenderer, Settings, fps_filename_text, output_rate};
use fmb_native as nat;

use protocol::{Params, Request, Stats};
use supervise::{End, Limits, ProcessLink};

/// How long the support check in a helper may take.
const SUPPORT_LIMIT: Duration = Duration::from_secs(15);

/// The flow-blur renderer for [`fmb_core::JobRequest::native`] and the queue.
pub fn renderer() -> Arc<dyn NativeRenderer> {
    Arc::new(FlowRenderer)
}

struct FlowRenderer;

/// Device 0 lets the engine pick (first device with VK_NV_optical_flow, discrete first);
/// any other index is used as given.
fn device(index: u32) -> Option<usize> {
    (index != 0).then_some(index as usize)
}

/// The engine parameters for one render of `job`.
pub fn params(job: &NativeJob<'_>) -> nat::NativeParams {
    let mut p = nat::NativeParams::new(
        job.input.to_path_buf(),
        job.intermediate.to_path_buf(),
        job.ffmpeg.to_path_buf(),
    );
    apply_settings(&mut p, job.settings);
    apply_rate(&mut p, job.probe.fps);
    apply_output_rate(&mut p, job.probe, job.settings);
    if let Some(c) = job.probe.cut {
        p.start = (c.start > 0.0).then_some(c.start);
        p.duration = Some(c.length());
    }
    p
}

/// The output rate is core's (`fmb_core::output_rate`, the rate the file is named after):
/// the requested `output_fps` goes to the engine only when core reduces the rate for this
/// clip, so the engine (same rule, `fmb_native::output_rate`) never sees a ratio it would
/// refuse (`RULE_FLOW_WHOLE_RATIO`: 144 -> 60 keeps 144 fps instead of failing).
fn apply_output_rate(p: &mut nat::NativeParams, probe: &fmb_core::ProbeInfo, s: &Settings) {
    let rate = fmb_core::output_rate(probe, s);
    p.double_rate = rate.to_f64() > probe.fps.to_f64();
    p.output_fps = if rate != probe.fps && !p.double_rate {
        s.output_fps
    } else {
        0
    };
}

/// Core's source rate (`select_source_fps`, `RULE_VFR_NOMINAL_RATE`) goes to the engine, so
/// both engines render variable-rate input at the same rate and the file name and progress
/// (both from core's rate) match the output. The engine still probes the rest (size,
/// rotation, colour, audio).
fn apply_rate(p: &mut nat::NativeParams, fps: fmb_core::Rational) {
    if let (Ok(num), Ok(den)) = (u32::try_from(fps.num), u32::try_from(fps.den))
        && num > 0
        && den > 0
    {
        p.fps_num = num;
        p.fps_den = den;
    }
}

fn apply_settings(p: &mut nat::NativeParams, s: &Settings) {
    use fmb_core::{Codec, FlowQuality, Mode, Weighting};
    p.merge_audio = s.merge_audio;
    p.mode = match s.mode {
        Mode::Speed => nat::Mode::Speed,
        Mode::Balanced => nat::Mode::Balanced,
        Mode::Quality => nat::Mode::Quality,
    };
    p.max_samples = s.max_samples;
    p.shutter = s.blur_amount as f32;
    p.weighting = match s.weighting {
        Weighting::Box => nat::Weighting::Box,
        Weighting::Tent => nat::Weighting::Tent,
        Weighting::Gaussian => nat::Weighting::Gaussian,
    };
    p.jitter = s.jitter;
    p.hud_protect = s.hud_protect;
    p.hud_sensitivity = s.hud_sensitivity as f32;
    p.ai_masking = s.ai_masking;
    p.artifact_guard = s.artifact_guard;
    p.linear_light = s.linear_light;
    p.flow_quality = match s.flow_quality {
        FlowQuality::Fast => nat::FlowQuality::Fast,
        FlowQuality::Medium => nat::FlowQuality::Medium,
        FlowQuality::Slow => nat::FlowQuality::Slow,
    };
    p.grid = s.grid;
    p.codec = match s.codec {
        Codec::H264 => nat::Codec::H264,
        Codec::Hevc => nat::Codec::Hevc,
        Codec::Av1 => nat::Codec::Av1,
    };
    // av1_nvenc reads -qp on its 0-255 scale; H.264/HEVC get the QP as is.
    p.qp = s.codec.encoder_qp(s.qp);
    p.device_index = device(s.device_index);
    p.low_priority = s.low_priority;
}

impl NativeRenderer for FlowRenderer {
    fn support(&self, device_index: u32) -> Result<(), String> {
        if !worker::can_start() {
            return support_here(device_index);
        }
        // One answer per device for as long as the process runs.
        static ANSWERS: Mutex<Option<HashMap<u32, Result<(), String>>>> = Mutex::new(None);
        let mut answers = ANSWERS.lock().unwrap_or_else(PoisonError::into_inner);
        let answers = answers.get_or_insert_with(HashMap::new);
        if let Some(answer) = answers.get(&device_index) {
            return answer.clone();
        }
        let request = Request::Support {
            device: device_index,
        };
        let Ok(mut link) = ProcessLink::start(&request, false) else {
            return support_here(device_index);
        };
        let end = supervise::follow(
            &mut link,
            Limits::answer(SUPPORT_LIMIT),
            &|| false,
            &mut |_, _, _| {},
            &mut |_| {},
        );
        let answer = match end {
            End::Done(_) => Ok(()),
            End::Failed(why) => Err(why),
            // not remembered: the next check may well work
            End::Restart(why) => return Err(unchecked(&why)),
        };
        answers.insert(device_index, answer.clone());
        answer
    }

    fn render(
        &self,
        job: &NativeJob<'_>,
        cancel: &CancelToken,
        progress: &mut dyn FnMut(f64, f64, Option<f64>),
        log: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        let p = params(job);
        let out_rate = output_rate(job.probe, job.settings);
        // Progress counts OUTPUT frames: seconds of video = frames / output rate.
        let fps = out_rate.to_f64();
        let mut on_frames = |done: u64, total: u64, speed: f64| {
            let (fraction, processed, speed) = position(done, total, speed, fps);
            progress(fraction, processed, speed);
        };
        let stats = if worker::can_start() {
            // keeps the helper's ffmpeg starts as fast as they were in-process
            fmb_core::prewarm_tools();
            let mut start = |attempt| {
                let request = Request::Render {
                    attempt,
                    params: Box::new(Params(p.clone())),
                };
                ProcessLink::start(&request, p.low_priority)
            };
            supervise::supervise(
                &mut start,
                Limits::RENDER,
                &|| cancel.is_cancelled(),
                &mut on_frames,
                &mut *log,
            )
            .and_then(|st| st.ok_or_else(|| "the render process sent no result".into()))
        } else {
            render_here(&p, cancel, &mut on_frames, log)
        };
        match stats {
            Ok(st) => {
                for line in summary(&st, out_rate) {
                    log(&line);
                }
                Ok(())
            }
            Err(e) => Err(format!("Flow blur failed: {e}")),
        }
    }
}

/// The answer when the check itself went wrong (three lines, as `cards::problem`).
fn unchecked(why: &str) -> String {
    let why = why.replace('\n', " ");
    format!(
        "The graphics card could not be checked\nStart the program again. If this stays, install \
         the newest NVIDIA driver and restart the PC.\nReason: {why}"
    )
}

/// The support check in this process.
fn support_here(device_index: u32) -> Result<(), String> {
    match catch_unwind(|| nat::support(device(device_index))) {
        Ok(Ok(s)) if s.optical_flow => Ok(()),
        Ok(Ok(s)) => Err(format!("{} has no usable optical flow", s.device_name)),
        Ok(Err(_)) => {
            let cards = catch_unwind(nat::cards).ok().and_then(Result::ok);
            let cards = cards.unwrap_or_default();
            Err(cards::problem(&cards, device(device_index)))
        }
        Err(_) => Err(unchecked("the check crashed")),
    }
}

/// A render in this process, for programs that cannot start a helper (tests).
fn render_here(
    p: &nat::NativeParams,
    cancel: &CancelToken,
    on_frames: &mut dyn FnMut(u64, u64, f64),
    log: &mut dyn FnMut(&str),
) -> Result<Stats, String> {
    let flag = AtomicBool::new(cancel.is_cancelled());
    let finished = AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        // The engine checks its flag once per frame; this mirrors the token into it even
        // while no progress is reported (startup, a stalled decoder).
        scope.spawn(|| {
            while !finished.load(Ordering::Relaxed) {
                if cancel.is_cancelled() {
                    flag.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let mut on_progress = |pr: nat::Progress| {
            if cancel.is_cancelled() {
                flag.store(true, Ordering::Relaxed);
            }
            on_frames(pr.frames_done, pr.frames_total, pr.fps);
        };
        let r = catch_unwind(AssertUnwindSafe(|| {
            nat::render_with_log(p, &flag, &mut on_progress, &mut *log)
        }));
        finished.store(true, Ordering::Relaxed);
        r
    });
    match result {
        Ok(Ok(st)) => Ok((&st).into()),
        Ok(Err(e)) => Err(e.0),
        Err(_) => Err("the engine panicked".into()),
    }
}

/// (fraction done, seconds of video done, speed as a multiple of real time).
fn position(done: u64, total: u64, frames_per_s: f64, out_fps: f64) -> (f64, f64, Option<f64>) {
    let fraction = if total > 0 {
        done as f64 / total as f64
    } else {
        0.0
    };
    if out_fps > 0.0 {
        (
            fraction,
            done as f64 / out_fps,
            Some(frames_per_s / out_fps),
        )
    } else {
        (fraction, 0.0, None)
    }
}

/// What the engine reports after a render: the summary line, notes about what it did to an
/// unusual input that it does not log itself, and a warning if the rate it wrote is not the
/// one core named the file after.
fn summary(st: &Stats, out_rate: fmb_core::Rational) -> Vec<String> {
    let rate = format!("{}/{}", st.out_fps_num, st.out_fps_den);
    let mut lines = vec![format!(
        "Flow blur: {} frames {}x{} at {rate} fps from {} source frames in {:.1} s ({:.1} fps)",
        st.frames,
        st.out_width.max(st.width),
        st.out_height.max(st.height),
        st.source_frames,
        st.seconds,
        st.fps
    )];
    let written =
        fmb_core::Rational::new(i64::from(st.out_fps_num), i64::from(st.out_fps_den.max(1)));
    if st.out_fps_num > 0 && written != Some(out_rate) {
        lines.push(format!(
            "warning: the engine wrote {rate} fps, but the file is named for {} fps",
            fps_filename_text(out_rate)
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use fmb_core::{Codec, FlowQuality, Mode, Weighting};

    /// Both engines mix audio tracks with the same filters, and only when asked to.
    #[test]
    fn audio_tracks_are_mixed_the_same_way() {
        for n in 2..5 {
            assert_eq!(
                fmb_core::merge_audio_graph(1, n),
                nat::io::merge_audio_graph(1, n)
            );
        }
        for merge_audio in [false, true] {
            let s = Settings {
                merge_audio,
                ..Settings::default()
            };
            let mut p = nat::NativeParams::new("in.mp4".into(), "o.ts".into(), "ffmpeg".into());
            apply_settings(&mut p, &s);
            assert_eq!(p.merge_audio, merge_audio);
        }
    }

    #[test]
    fn settings_map_to_engine_params() {
        let s = Settings {
            mode: Mode::Quality,
            max_samples: 64,
            blur_amount: 0.5,
            weighting: Weighting::Gaussian,
            jitter: false,
            hud_protect: false,
            hud_sensitivity: 0.25,
            ai_masking: true,
            artifact_guard: false,
            linear_light: true,
            flow_quality: FlowQuality::Slow,
            grid: 2,
            codec: Codec::Av1,
            qp: 33,
            device_index: 3,
            low_priority: true,
            ..Settings::default()
        };
        let mut p = nat::NativeParams::new("a".into(), "b.mkv".into(), "ffmpeg".into());
        apply_settings(&mut p, &s);
        assert_eq!(p.mode, nat::Mode::Quality);
        assert_eq!(p.max_samples, 64);
        assert_eq!(p.shutter, 0.5);
        assert_eq!(p.weighting, nat::Weighting::Gaussian);
        assert!(!p.jitter && !p.hud_protect && !p.artifact_guard && p.linear_light);
        assert_eq!(p.hud_sensitivity, 0.25);
        assert!(p.ai_masking);
        assert_eq!(p.flow_quality, nat::FlowQuality::Slow);
        assert_eq!(p.grid, 2);
        assert_eq!(p.codec, nat::Codec::Av1);
        // AV1's QP on av1_nvenc's 0-255 scale (Codec::encoder_qp: 7.4 * 33 - 90).
        assert_eq!(p.qp, 154);
        assert_eq!(p.device_index, Some(3));
        assert!(p.low_priority);
        let normal = Settings {
            low_priority: false,
            codec: Codec::Hevc,
            ..s
        };
        apply_settings(&mut p, &normal);
        assert!(!p.low_priority);
        assert_eq!((p.codec, p.qp), (nat::Codec::Hevc, 33));
        assert_eq!(p.output, std::path::PathBuf::from("b.mkv"));
    }

    /// Core's rate (RULE_VFR_NOMINAL_RATE) overrides the engine's own probe rule.
    #[test]
    fn core_rate_goes_to_the_engine() {
        let mut p = nat::NativeParams::new("a".into(), "b.ts".into(), "ffmpeg".into());
        assert_eq!(p.fps_num, 0);
        apply_rate(&mut p, fmb_core::Rational::new(60000, 1001).unwrap());
        assert_eq!((p.fps_num, p.fps_den), (60000, 1001));
        // An unusable rate leaves the engine to probe.
        let mut q = nat::NativeParams::new("a".into(), "b.ts".into(), "ffmpeg".into());
        apply_rate(&mut q, fmb_core::Rational::default());
        assert_eq!(q.fps_num, 0);
    }

    /// RULE_FLOW_WHOLE_RATIO: the engine is asked for a lower rate only when core lowers it.
    #[test]
    fn output_rate_follows_core() {
        let r = |n, d| fmb_core::Rational::new(n, d).unwrap();
        for (fps, ask, want) in [
            (r(120, 1), 60, 60),
            (r(120, 1), 0, 0),
            (r(60, 1), 60, 0),
            (r(60, 1), 120, 0),
            (r(144, 1), 60, 0),
            (r(240, 1), 60, 60),
            (r(120000, 1001), 60, 60),
        ] {
            let probe = fmb_core::ProbeInfo {
                fps,
                width: 2560,
                height: 1440,
                ..Default::default()
            };
            let s = Settings {
                engine: fmb_core::Engine::Native,
                output_fps: ask,
                ..Settings::default()
            };
            let mut p = nat::NativeParams::new("a".into(), "b.ts".into(), "ffmpeg".into());
            apply_output_rate(&mut p, &probe, &s);
            assert_eq!(p.output_fps, want, "{fps} asked {ask}");
            // The engine's own rule then gives core's rate.
            let (n, d, _) = nat::output_rate(fps.num as u32, fps.den as u32, p.output_fps).unwrap();
            assert_eq!(
                r(i64::from(n), i64::from(d)),
                fmb_core::output_rate(&probe, &s)
            );
        }
    }

    #[test]
    fn summary_warns_when_the_rate_differs() {
        let st = Stats {
            frames: 240,
            out_fps_num: 60,
            out_fps_den: 1,
            source_frames: 480,
            ..Stats::default()
        };
        let lines = summary(&st, fmb_core::Rational::from_int(60));
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("240 frames") && lines[0].contains("60/1 fps"));
        let lines = summary(&st, fmb_core::Rational::from_int(120));
        assert!(lines[1].starts_with("warning: the engine wrote 60/1 fps"));
    }

    #[test]
    fn device_zero_is_automatic() {
        let mut p = nat::NativeParams::new("a".into(), "b.ts".into(), "ffmpeg".into());
        apply_settings(&mut p, &Settings::default());
        assert_eq!(p.device_index, None);
        assert_eq!(p.codec, nat::Codec::H264);
    }
}
