//! A stand-in for `fmb_queue::Queue` that shows every row state without ffmpeg: rows with
//! invented probe results, a simulated run that reports progress ~10 times a second through
//! the same wake-up path (render, then remux), a failure, skips and stops; and a frozen
//! "mid-run" queue with every state at once for screenshots.

use fmb_core::{
    Capabilities, Codec, Engine, JobResult, LogLevel, Mixer, ProbeInfo, Rational, Settings,
};
use fmb_queue::{JobId, JobStatus, JobView, LogLine, Overall, RunInfo, RunSummary, StartError};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Seconds one fake render takes, and its remux.
const RENDER_SECONDS: f64 = 2.5;
const REMUX_SECONDS: f64 = 0.5;

struct State {
    jobs: Vec<JobView>,
    settings: Settings,
    next_id: JobId,
    run: Option<Run>,
    summary: Option<RunSummary>,
    log: Vec<LogLine>,
    log_seq: u64,
}

/// Appends a log line, like the real queue's ring (capped at 2000).
fn log_line(st: &mut State, level: LogLevel, text: impl Into<String>) {
    st.log_seq += 1;
    let text: String = text.into();
    st.log.push(LogLine {
        seq: st.log_seq,
        level,
        text: text.into(),
    });
    if st.log.len() > 2000 {
        st.log.remove(0);
    }
}

struct Run {
    ids: Vec<JobId>,
    started: Instant,
    /// Stop: end everything.
    cancel: Arc<AtomicBool>,
    /// Skip: end the active clips, keep going.
    skip: Arc<AtomicBool>,
    /// `load_mixed`: nothing moves until `finish_mixed`.
    frozen: bool,
}

pub struct FakeQueue {
    state: Mutex<State>,
    revision: AtomicU64,
    notify: Box<dyn Fn() + Send + Sync>,
    capabilities: Arc<Capabilities>,
    /// Those of a PC with the cards of `FMB_FAKE_CARDS`.
    no_capabilities: Arc<Capabilities>,
}

fn media(i: usize) -> ProbeInfo {
    let (width, height, fps) = [
        (2560, 1440, Rational::from_int(60)),
        (1920, 1080, Rational::from_int(60)),
        (3840, 2160, Rational::from_int(30)),
        (1920, 1080, Rational::new(60_000, 1001).unwrap_or_default()),
        (1920, 1080, Rational::from_int(120)),
    ][i % 5];
    let duration = std::env::var("FMB_FAKE_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8.0 + ((i * 37) % 300) as f64);
    let kbps = [40_000u64, 12_000, 60_000, 20_000, 30_000][i % 5];
    let plain = ProbeInfo {
        width,
        height,
        fps,
        duration,
        codec: ["hevc", "h264", "av1"][i % 3].into(),
        audio_codec: Some(["aac", "opus", "aac"][i % 3].into()),
        pixel_format: Some("yuv420p".into()),
        video_stream_index: Some(0),
        start_time: 0.0,
        size_bytes: kbps * 1000 / 8 * duration as u64,
        ..Default::default()
    };
    // Unusual inputs among the first rows (the `odd` script): a phone's portrait HDR clip
    // (Classic needs HEVC or AV1 for it), an H.264 4:2:2 clip the GPU decoder cannot read
    // (Classic refuses it: Flow blur), and an interlaced clip with two audio tracks.
    match i {
        2 => ProbeInfo {
            width: 3840,
            height: 2160,
            rotation: 270,
            codec: "hevc".into(),
            pixel_format: Some("yuv420p10le".into()),
            color_transfer: Some("smpte2084".into()),
            audio_codecs: vec!["aac".into()],
            ..plain
        },
        5 => ProbeInfo {
            codec: "h264".into(),
            pixel_format: Some("yuv422p".into()),
            ..plain
        },
        7 => ProbeInfo {
            field_order: Some("tt".into()),
            audio_codec: Some("aac".into()),
            audio_codecs: vec!["aac".into(), "opus".into()],
            ..plain
        },
        _ => plain,
    }
}

/// Names that exercise the font fallback (emoji, CJK, accents) as file names do.
fn fake_name(i: usize) -> String {
    // The looks script: names that belong to the pictures in FMB_THUMB_DIR.
    if let Ok(list) = std::env::var("FMB_FAKE_NAMES") {
        let names: Vec<&str> = list.split(';').collect();
        return format!("{}.mp4", names[i % names.len()]);
    }
    let games = [
        "Valorant",
        "Apex",
        "CS2",
        "Minecraft",
        "Fortnite",
        "Overwatch 2",
        "Rocket League",
    ];
    match i {
        1 => "Clutch 1v5 🔥 ace.mp4".into(),
        6 => "日本語のクリップ.mkv".into(),
        9 => "Ünïcödé café montage.mov".into(),
        // Very long names must be elided in the middle (the extension stays visible).
        11 => format!(
            "{} - final final v3 (really final) - with commentary and the director's cut.mp4",
            "A very long recording name from the tournament grand finals ".repeat(3)
        ),
        _ => format!(
            "{} {:04}-{:02}-{:02} {:02}-{:02}-{:02}.mp4",
            games[i % games.len()],
            2026,
            1 + i % 12,
            1 + i % 28,
            i % 24,
            (i * 7) % 60,
            (i * 13) % 60
        ),
    }
}

fn view(id: JobId, path: &Arc<Path>) -> JobView {
    JobView {
        id,
        path: Arc::clone(path),
        name: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
            .into(),
        status: JobStatus::Analysing,
        info: None,
        part: fmb_core::Part::Whole,
        progress: 0.0,
        speed: None,
        eta: None,
        run: None,
        result: None,
        error: "".into(),
        output: "".into(),
        command: "".into(),
        filter: "".into(),
        in_run: false,
    }
}

/// The Blur plan text of `s` (the queue's own wording).
fn plan_text(s: &Settings) -> String {
    let blank = view(0, &Arc::from(Path::new("x.mp4")));
    blank.plan_label(s)
}

/// The output a real run would name for `j` (core's naming: `_FRUC4x_blur_60fps`,
/// `_flowblur_60fps_HEVC`, ...), or a plain stand-in for rows without a probe.
fn output_of(j: &JobView, s: &Settings) -> String {
    if let Some(info) = j.info.as_deref()
        && let Ok((intermediate, mp4)) = fmb_core::plan_output_paths(&j.path, info, s)
    {
        return mp4.unwrap_or(intermediate).display().to_string();
    }
    let stem = j
        .path
        .file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let dir = j.path.parent().unwrap_or(Path::new(""));
    let fps = j
        .info
        .as_ref()
        .map_or(60, |i| fmb_core::output_rate(i, s).to_f64().round() as i64);
    dir.join(format!("{stem}_{}x_{fps}fps.mp4", s.multiplier))
        .display()
        .to_string()
}

fn fake_command(j: &JobView, s: &Settings) -> String {
    if s.engine == Engine::Native {
        let out = output_of(j, s);
        let intermediate = Path::new(&out).with_extension("temp.ts");
        return fmb_core::native_command_text(&j.path, &intermediate);
    }
    format!(
        "ffmpeg -hide_banner -init_hw_device vulkan=vk:{} -hwaccel vulkan -i \"{}\" \
         -vf \"fruc_vulkan=...,libplacebo=frame_mixer={}\" -c:v {} -qp {} \"{}\"",
        s.device_index,
        j.path.display(),
        s.mixer.key(),
        s.codec.classic_encoder(),
        s.qp,
        output_of(j, s)
    )
}

/// Another PC's graphics cards, none of them usable: `FMB_FAKE_CARDS=name|maker|model;...` (ids
/// in hexadecimal).
fn fake_cards() -> Option<Vec<fmb_flow::cards::Card>> {
    let list = std::env::var("FMB_FAKE_CARDS").ok()?;
    let id = |s: Option<&str>| u32::from_str_radix(s.unwrap_or("0"), 16).unwrap_or(0);
    let cards = list.split(';').enumerate().map(|(index, c)| {
        let mut part = c.split('|');
        fmb_flow::cards::Card {
            index,
            name: part.next().unwrap_or_default().to_owned(),
            vendor: id(part.next()),
            model: id(part.next()),
            software: false,
            reject: Some("no VK_NV_optical_flow".into()),
        }
    });
    Some(cards.collect())
}

impl FakeQueue {
    pub fn new(settings: Settings, notify: Box<dyn Fn() + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State {
                jobs: Vec::new(),
                settings,
                next_id: 1,
                run: None,
                summary: None,
                log: Vec::new(),
                log_seq: 0,
            }),
            revision: AtomicU64::new(1),
            notify,
            // Everything works, so every control is enabled in the screenshots.
            no_capabilities: Arc::default(),
            capabilities: Arc::new(Capabilities {
                version: "ffmpeg version fake (self-test)".into(),
                fruc_vulkan: true,
                libplacebo: true,
                vulkan_device: true,
                codecs: Codec::ALL.to_vec(),
                mixers: Mixer::ALL.to_vec(),
                nvenc: Codec::ALL.to_vec(),
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn changed(&self) {
        self.revision.fetch_add(1, Ordering::SeqCst);
        (self.notify)();
    }

    fn push_rows(st: &mut State, count: usize) {
        let first = st.jobs.len();
        for i in first..first + count {
            let id = st.next_id;
            st.next_id += 1;
            let path: Arc<Path> =
                PathBuf::from(format!("C:\\Videos\\Captures\\{}", fake_name(i))).into();
            let mut v = view(id, &path);
            v.info = Some(Arc::new(media(i)));
            v.status = JobStatus::Ready;
            st.jobs.push(v);
        }
    }

    /// `count` ready rows (long, emoji, Japanese and accented names among them).
    pub fn load(&self, count: usize) {
        let mut st = self.lock();
        Self::push_rows(&mut st, count);
        log_line(&mut st, LogLevel::Info, format!("Added {count} files"));
        drop(st);
        self.changed();
    }

    /// `count` rows in every state, frozen in the middle of a run: two rendering, one
    /// remuxing, done, failed, cancelled, queued, analysing, and a ready row added during
    /// the run.
    pub fn load_mixed(&self, count: usize) {
        let mut st = self.lock();
        Self::push_rows(&mut st, count.max(12));
        let s = st.settings.clone();
        let summary = plan_text(&s);
        let frozen_run = Arc::new(RunInfo {
            rate: 60.0,
            engine: s.engine,
            summary,
        });
        let mut ids = Vec::new();
        for (i, j) in st.jobs.iter_mut().enumerate() {
            let in_run = !matches!(i, 8 | 9);
            if in_run {
                j.in_run = true;
                j.run = Some(Arc::clone(&frozen_run));
                j.status = JobStatus::Queued;
                ids.push(j.id);
            }
            match i {
                0 => rendering(j, &s, 0.80, 3.8),
                1 => rendering(j, &s, 0.35, 4.4),
                2 => {
                    j.status = JobStatus::Remuxing;
                    j.progress = 0.4;
                    j.command = fake_command(j, &s).into();
                }
                3 | 10 => done(j, &s, 1.0),
                4 => failed(j, &s),
                7 => cancelled(j, &s),
                8 => {
                    j.status = JobStatus::Analysing;
                    j.info = None;
                }
                9 => j.status = JobStatus::Ready,
                _ => {}
            }
        }
        log_line(
            &mut st,
            LogLevel::Info,
            "ffmpeg version fake (self-test); mixers: linear, hermite; codecs: h264, hevc, av1",
        );
        log_line(
            &mut st,
            LogLevel::Info,
            format!("Run started: {} clips", ids.len()),
        );
        for i in 0..30 {
            log_line(
                &mut st,
                LogLevel::Ffmpeg,
                format!(
                    "frame={:>5} fps=212 q=28.0 size={:>7}KiB time=00:00:{:02}.00 bitrate=38211.4kbits/s speed=3.80x",
                    120 * (i + 1),
                    4100 * (i + 1),
                    (i * 2) % 60
                ),
            );
        }
        log_line(
            &mut st,
            LogLevel::Error,
            "FFmpeg render failed with exit code 1: Device creation failed: -1313558101.",
        );
        log_line(
            &mut st,
            LogLevel::Info,
            "Filter: fruc_vulkan=fps=source_fps*4:perf=fast:grid=4,libplacebo=fps=60:frame_mixer=linear",
        );
        st.run = Some(Run {
            ids,
            started: Instant::now() - Duration::from_secs(42),
            cancel: Arc::new(AtomicBool::new(false)),
            skip: Arc::new(AtomicBool::new(false)),
            frozen: true,
        });
        drop(st);
        self.changed();
    }

    /// The photo for the README: a run as it really goes on an RTX card (1440p60, Balanced).
    pub fn load_photo(&self) {
        let mut st = self.lock();
        Self::push_rows(&mut st, 6);
        let s = st.settings.clone();
        let run = Arc::new(RunInfo {
            rate: 60.0,
            engine: s.engine,
            summary: plan_text(&s),
        });
        let mut ids = Vec::new();
        for (i, j) in st.jobs.iter_mut().enumerate() {
            let seconds = [48.0, 31.0, 22.0, 64.0, 27.0, 40.0][i % 6];
            j.info = Some(Arc::new(ProbeInfo {
                duration: seconds,
                size_bytes: (seconds * 5.0e6) as u64,
                ..media(0)
            }));
            j.in_run = true;
            j.run = Some(Arc::clone(&run));
            j.status = JobStatus::Queued;
            ids.push(j.id);
            match i {
                0 => rendering(j, &s, 0.62, 1.1),
                1 | 2 => {
                    done(j, &s, 1.0);
                    j.result = Some(Arc::new(JobResult {
                        output: PathBuf::from(&*j.output),
                        size_bytes: (seconds * 4.1e6) as u64,
                        elapsed: Duration::from_secs_f64(seconds / 1.1),
                        speed: 1.1,
                    }));
                }
                _ => {}
            }
        }
        st.run = Some(Run {
            ids,
            started: Instant::now() - Duration::from_secs(75),
            cancel: Arc::new(AtomicBool::new(false)),
            skip: Arc::new(AtomicBool::new(false)),
            frozen: true,
        });
        drop(st);
        self.changed();
    }

    /// Finishes the frozen run of [`FakeQueue::load_mixed`]: every row done, except the
    /// failed and cancelled ones; the analysing row becomes ready.
    pub fn finish_mixed(&self) {
        let mut st = self.lock();
        let s = st.settings.clone();
        for j in st.jobs.iter_mut() {
            match j.status {
                JobStatus::Rendering | JobStatus::Remuxing | JobStatus::Queued => {
                    done(j, &s, 1.0);
                }
                JobStatus::Analysing => {
                    j.info = Some(Arc::new(media(j.id as usize)));
                    j.status = JobStatus::Ready;
                }
                _ => {}
            }
        }
        end_run(&mut st, false);
        drop(st);
        self.changed();
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::SeqCst)
    }

    pub fn snapshot(&self) -> Vec<JobView> {
        self.lock().jobs.clone()
    }

    pub fn capabilities(&self) -> Option<Arc<Capabilities>> {
        if fake_cards().is_some() {
            return Some(Arc::clone(&self.no_capabilities));
        }
        Some(Arc::clone(&self.capabilities))
    }

    /// The self-test pretends the flow-blur engine works, so its controls can be checked.
    pub fn native_support(&self) -> Option<Result<(), String>> {
        if std::env::var("FMB_FAKE_CARDS").is_ok_and(|c| c == "checking") {
            return Some(Err(fmb_queue::NATIVE_CHECKING.into()));
        }
        Some(match fake_cards() {
            Some(cards) => Err(fmb_flow::cards::problem(&cards, None)),
            None => Ok(()),
        })
    }

    pub fn log_since(&self, seq: u64) -> Vec<LogLine> {
        let st = self.lock();
        st.log.iter().filter(|l| l.seq > seq).cloned().collect()
    }

    pub fn is_running(&self) -> bool {
        self.lock().run.is_some()
    }

    /// Adds as many fake rows as there are video files in `paths` (folders not recursive).
    pub fn add_paths(&self, paths: &[PathBuf]) -> usize {
        let n = paths
            .iter()
            .map(|p| {
                if p.is_dir() {
                    std::fs::read_dir(p).map_or(0, |rd| {
                        rd.filter_map(Result::ok)
                            .filter(|e| fmb_core::is_video_file(&e.path()))
                            .count()
                    })
                } else {
                    usize::from(fmb_core::is_video_file(p))
                }
            })
            .sum();
        if n > 0 {
            self.load(n);
        }
        n
    }

    pub fn set_settings(&self, settings: &Settings) {
        self.lock().settings = settings.clone();
        self.changed();
    }

    fn remove_where(&self, pred: impl Fn(&JobView) -> bool) -> usize {
        let mut st = self.lock();
        let before = st.jobs.len();
        st.jobs.retain(|j| !pred(j));
        let n = before - st.jobs.len();
        drop(st);
        if n > 0 {
            self.changed();
        }
        n
    }

    pub fn remove(&self, ids: &[JobId]) -> usize {
        self.remove_where(|j| ids.contains(&j.id) && j.can_remove())
    }

    pub fn set_part(&self, ids: &[JobId], part: fmb_core::Part) {
        for j in self.lock().jobs.iter_mut() {
            if ids.contains(&j.id) && j.can_remove() {
                if j.part == part {
                    continue;
                }
                j.part = part;
                // (as the real queue does)
                if j.status.is_finished() && j.info.is_some() {
                    j.status = JobStatus::Ready;
                    j.progress = 0.0;
                    j.run = None;
                    j.result = None;
                    j.error = "".into();
                    j.output = "".into();
                    j.command = "".into();
                    j.filter = "".into();
                }
            }
        }
        self.changed();
    }

    pub fn clear_finished(&self) -> usize {
        self.remove_where(|j| j.status.is_finished() && j.can_remove())
    }

    pub fn clear_all(&self) -> usize {
        self.remove_where(JobView::can_remove)
    }

    pub fn start(self: &Arc<Self>, settings: &Settings) -> Result<usize, StartError> {
        self.start_rows(settings, |j| j.status == JobStatus::Ready)
    }

    pub fn render_again(
        self: &Arc<Self>,
        ids: &[JobId],
        settings: &Settings,
    ) -> Result<usize, StartError> {
        self.start_rows(settings, |j| ids.contains(&j.id) && j.can_render_again())
    }

    fn start_rows(
        self: &Arc<Self>,
        settings: &Settings,
        pick: impl Fn(&JobView) -> bool,
    ) -> Result<usize, StartError> {
        let mut st = self.lock();
        if st.run.is_some() {
            return Err(StartError::AlreadyRunning);
        }
        st.settings = settings.clone();
        log_line(
            &mut st,
            LogLevel::Info,
            format!("Run started with {}", plan_text(settings)),
        );
        let frozen = Arc::new(RunInfo {
            rate: 60.0,
            engine: settings.engine,
            summary: plan_text(settings),
        });
        let ids: Vec<JobId> = st.jobs.iter().filter(|j| pick(j)).map(|j| j.id).collect();
        if ids.is_empty() {
            return Err(StartError::NothingToDo);
        }
        for j in st.jobs.iter_mut().filter(|j| ids.contains(&j.id)) {
            j.status = JobStatus::Queued;
            j.in_run = true;
            j.progress = 0.0;
            j.result = None;
            j.error = "".into();
            j.run = Some(Arc::clone(&frozen));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let skip = Arc::new(AtomicBool::new(false));
        st.run = Some(Run {
            ids: ids.clone(),
            started: Instant::now(),
            cancel: Arc::clone(&cancel),
            skip: Arc::clone(&skip),
            frozen: false,
        });
        let parallel = settings.parallel_jobs.clamp(1, 4) as usize;
        if std::env::var_os("FMB_FAKE_INSTANT").is_some() {
            for j in st.jobs.iter_mut().filter(|j| ids.contains(&j.id)) {
                failed(j, settings);
            }
            end_run(&mut st, false);
            drop(st);
            self.changed();
            return Ok(ids.len());
        }
        drop(st);
        self.changed();
        let me = Arc::clone(self);
        let n = ids.len();
        let spawned = std::thread::Builder::new()
            .name("fake-run".into())
            .spawn(move || me.simulate(&ids, parallel, &cancel, &skip));
        if let Err(e) = spawned {
            log::error!("fake run thread: {e}");
        }
        Ok(n)
    }

    fn simulate(&self, ids: &[JobId], parallel: usize, cancel: &AtomicBool, skip: &AtomicBool) {
        let tick = Duration::from_millis(100);
        let render_step = tick.as_secs_f64() / RENDER_SECONDS;
        let remux_step = tick.as_secs_f64() / REMUX_SECONDS;
        loop {
            std::thread::sleep(tick);
            let mut st = self.lock();
            let s = st.settings.clone();
            let cancelled = cancel.load(Ordering::SeqCst);
            let skipped = skip.swap(false, Ordering::SeqCst);
            let mut active = 0;
            for j in st.jobs.iter_mut().filter(|j| ids.contains(&j.id)) {
                match j.status {
                    JobStatus::Rendering | JobStatus::Remuxing if cancelled => {
                        cancelled_row(j, &s, false);
                    }
                    JobStatus::Queued if cancelled => {
                        // Stop leaves the rest waiting.
                        j.status = JobStatus::Ready;
                        j.run = None;
                    }
                    JobStatus::Rendering if skipped => cancelled_row(j, &s, true),
                    JobStatus::Rendering => {
                        j.progress = (j.progress + render_step).min(1.0);
                        j.speed = Some(3.1 + (j.id % 5) as f64 * 0.7);
                        j.eta = Some((1.0 - j.progress) * RENDER_SECONDS);
                        if j.progress >= 1.0 {
                            if j.name.contains("Fortnite") {
                                failed(j, &s);
                            } else {
                                j.status = JobStatus::Remuxing;
                                j.progress = 0.0;
                                j.speed = None;
                                active += 1;
                            }
                        } else {
                            active += 1;
                        }
                    }
                    JobStatus::Remuxing => {
                        j.progress = (j.progress + remux_step).min(1.0);
                        if j.progress >= 1.0 {
                            done(j, &s, RENDER_SECONDS + REMUX_SECONDS);
                        } else {
                            active += 1;
                        }
                    }
                    _ => {}
                }
            }
            if !cancelled {
                for j in st.jobs.iter_mut().filter(|j| ids.contains(&j.id)) {
                    if active >= parallel {
                        break;
                    }
                    if j.status == JobStatus::Queued {
                        rendering(j, &s, 0.0, 3.5);
                        active += 1;
                    }
                }
            }
            let finished = active == 0;
            if finished {
                end_run(&mut st, cancelled);
            }
            drop(st);
            self.changed();
            if finished {
                return;
            }
        }
    }

    pub fn skip_active(&self) {
        let st = self.lock();
        if let Some(run) = &st.run {
            run.skip.store(true, Ordering::SeqCst);
        }
    }

    pub fn stop(&self) {
        let mut st = self.lock();
        let frozen = st.run.as_ref().is_some_and(|r| r.frozen);
        if let Some(run) = &st.run {
            run.cancel.store(true, Ordering::SeqCst);
        }
        if frozen {
            // Nothing simulates the frozen run: end it here.
            let s = st.settings.clone();
            for j in st.jobs.iter_mut() {
                match j.status {
                    JobStatus::Rendering | JobStatus::Remuxing => cancelled_row(j, &s, false),
                    JobStatus::Queued => {
                        j.status = JobStatus::Ready;
                        j.run = None;
                    }
                    _ => {}
                }
            }
            end_run(&mut st, true);
            drop(st);
            self.changed();
        }
    }

    pub fn overall(&self) -> Option<Overall> {
        let st = self.lock();
        let run = st.run.as_ref()?;
        let (mut total, mut prog, mut active, mut finished, mut speed) = (0.0, 0.0, 0, 0, 0.0);
        for j in st.jobs.iter().filter(|j| run.ids.contains(&j.id)) {
            let d = j.info.as_ref().map_or(1.0, |i| i.duration);
            total += d;
            if j.status.is_finished() {
                prog += d;
                finished += 1;
            } else if j.status == JobStatus::Rendering {
                prog += d * j.progress * 0.95;
                active += 1;
                speed += j.speed.unwrap_or(0.0);
            } else if j.status == JobStatus::Remuxing {
                prog += d * (0.95 + 0.05 * j.progress);
                active += 1;
            }
        }
        let fraction = if total > 0.0 { prog / total } else { 0.0 };
        let elapsed = run.started.elapsed().as_secs_f64();
        Some(Overall {
            fraction,
            active,
            finished,
            total: run.ids.len(),
            speed: (speed != 0.0).then_some(speed),
            eta: (fraction > 0.03).then(|| elapsed / fraction - elapsed),
            elapsed,
        })
    }

    pub fn take_run_summary(&self) -> Option<RunSummary> {
        self.lock().summary.take()
    }
}

fn rendering(j: &mut JobView, s: &Settings, progress: f64, speed: f64) {
    j.status = JobStatus::Rendering;
    j.progress = progress;
    j.speed = Some(speed);
    j.eta = Some(42.0 * (1.0 - progress));
    j.command = fake_command(j, s).into();
    j.filter = match s.engine {
        Engine::Fruc => format!("fruc_vulkan,libplacebo=frame_mixer={}", s.mixer.key()),
        Engine::Native => fmb_core::native_settings_text(s),
    }
    .into();
}

fn done(j: &mut JobView, s: &Settings, seconds: f64) {
    let duration = j.info.as_ref().map_or(10.0, |i| i.duration);
    let elapsed = seconds.max(0.1) * (1.0 + (j.id % 4) as f64 * 0.3);
    j.status = JobStatus::Done;
    j.progress = 1.0;
    j.speed = None;
    j.eta = None;
    if j.command.is_empty() {
        j.command = fake_command(j, s).into();
    }
    let output = output_of(j, s);
    j.output = output.clone().into();
    j.result = Some(Arc::new(JobResult {
        output: PathBuf::from(output),
        size_bytes: (duration * (0.5 + (j.id % 5) as f64 * 0.15) * 1_000_000.0) as u64,
        elapsed: Duration::from_secs_f64(elapsed),
        speed: (duration / elapsed / 8.0).max(0.5),
    }));
}

fn failed(j: &mut JobView, s: &Settings) {
    j.status = JobStatus::Failed;
    j.progress = 1.0;
    j.speed = None;
    j.eta = None;
    j.command = fake_command(j, s).into();
    j.error = "ffmpeg exited with code 1:\n\
               [fruc_vulkan @ 0000021c] Failed to allocate optical flow session: \
               VK_ERROR_OUT_OF_DEVICE_MEMORY\n\
               Error while filtering: Cannot allocate memory"
        .into();
}

/// A row ended by Skip (`kept`: its partial output was remuxed) or Stop.
fn cancelled_row(j: &mut JobView, s: &Settings, kept: bool) {
    j.status = JobStatus::Cancelled;
    j.speed = None;
    j.eta = None;
    if kept {
        let out = output_of(j, s);
        j.error = format!("Cancelled; output saved at {out}").into();
        j.output = out.into();
    } else {
        j.error = "Cancelled".into();
    }
}

fn cancelled(j: &mut JobView, s: &Settings) {
    j.command = fake_command(j, s).into();
    cancelled_row(j, s, true);
}

fn end_run(st: &mut State, stopped: bool) {
    let Some(run) = st.run.take() else { return };
    let mut s = RunSummary {
        total: run.ids.len(),
        done: 0,
        failed: 0,
        cancelled: 0,
        elapsed: run.started.elapsed(),
        stopped,
        first_output: None,
    };
    for j in st.jobs.iter_mut().filter(|j| run.ids.contains(&j.id)) {
        j.in_run = false;
        match j.status {
            JobStatus::Done => {
                s.done += 1;
                if s.first_output.is_none() {
                    s.first_output = Some(j.output.to_string());
                }
            }
            JobStatus::Failed => s.failed += 1,
            JobStatus::Cancelled => s.cancelled += 1,
            _ => {}
        }
    }
    let msg = s.message();
    log_line(st, LogLevel::Info, msg);
    st.summary = Some(s);
}
