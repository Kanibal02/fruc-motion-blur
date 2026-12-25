# FRUC Motion Blur 2 (Rust): design contract

This is the contract the crates are built against. If you need to change a public item named
here, change this file in the same edit and keep the workspace compiling.

The first version, written in Python and no longer in the repository, is the behaviour reference of
the Classic engine; what it did is recorded in `crates/core/tests/fixtures`. The look and the
plumbing come from the owner's other program, a video compressor.

## 1. Workspace

```
fruc-motion-blur-rs/
  Cargo.toml          workspace: resolver "3", edition 2024, version, MIT, profiles release + fast
  crates/core         fmb-core    engine, no UI: settings, config, probe, capabilities, ffmpeg commands, process runner, one-job runner
  crates/queue        fmb-queue   job queue with snapshots, revision counter and notify callback
  crates/cli          fmb-cli     binary `fmb`
  crates/gui          fmb-gui     binary `fruc-motion-blur` (window title "FRUC Motion Blur <version>")
  crates/shell        fmb-shell   single instance, Explorer/clipboard helpers (from vidcomp-shell)
  crates/update       fmb-update  GitHub release check + verified installer download (ported from the owner's other program)
  crates/flow         fmb-flow    adapter: `renderer() -> Arc<dyn NativeRenderer>` over fmb-native
                                  (Settings -> NativeParams, CancelToken -> engine cancel flag,
                                  engine progress -> seam progress); used by the CLI and the GUI
  crates/native       fmb-native  NEW flow-blur engine. Not a workspace member: it has its own
                                  [workspace] table, the main workspace lists it under `exclude`,
                                  and fmb-flow depends on it by path.
  packaging/          build.ps1, installer.iss (later)
  docs/               this file, options (the pages with photos)
  compare/            git-ignored render outputs
```

No async runtime anywhere: threads, channels, mutexes, condvars. Windows 10+ x64 only
(`x86_64-pc-windows-msvc`), but keep non-Windows stubs compiling where the copied code has them.

Environment overrides (every test, benchmark and scripted GUI run sets the first one):

| Variable | Effect |
|---|---|
| `FMB_CONFIG_DIR` | folder for settings-v2.json and logs instead of the real one |
| `FMB_FFMPEG_DIR` | folder containing ffmpeg.exe and ffprobe.exe |
| `FMB_GUI_POS=x,y` | open the window there (physical pixels), never activated: for scripted tests |
| `FMB_GUI_FORCE_RENDERER=gpu\|cpu\|auto`, `FMB_FAKE_NO_GPU=1` | renderer selection tests |
| `FMB_NO_WARM=1` | no keeper processes |
| `FMB_SELFTEST=<script>` | scripted self-test (only in builds with the `selftest` feature) |

Config folder, in order: `$FMB_CONFIG_DIR`; the exe's folder if a `settings-v2.json` or
`settings.json` is already there (portable); otherwise `%LOCALAPPDATA%\FRUCMotionBlur` (the
Python app's folder). The file is `settings-v2.json`. The Python app's `settings.json` in the
same folder is never written: it is read once, as a migration source, while no
`settings-v2.json` exists (both apps sharing one file reset each other's settings).

ffmpeg/ffprobe lookup, in order: `$FMB_FFMPEG_DIR`; `ffmpeg\` then `ffmpeg\bin\` next to the
exe; `ffmpeg\bin\` in any ancestor folder of the exe (development: the repository root has
`ffmpeg/bin/`); PATH (bare names are resolved on PATH only, never the current folder).

## 2. Two engines

| | `Engine::Fruc` ("Classic") | `Engine::Native` ("Flow blur") |
|---|---|---|
| What | ffmpeg: Vulkan decode -> `fruc_vulkan` -> libplacebo `frame_mixer` -> Vulkan encode. A 1:1 port of the Python app's commands | our own Vulkan pipeline in `fmb-native`: hardware optical flow once per frame pair, one compute pass integrates every pixel along its motion |
| Status | must match the Python app exactly (golden fixtures) | connected through `NativeRenderer` by `fmb-flow` (CLI `--engine native`, GUI "Flow blur" when `support()` is Ok); the engine is still being tuned in `crates/native` |
| Settings used | multiplier, mixer, blur_amount, flow_quality, grid | max_samples, weighting, blur_amount (= shutter), flow_quality, grid, jitter, hud_protect, hud_sensitivity, ai_masking, artifact_guard, linear_light, codec, qp, output_fps (rule 13), device_index (0 = the engine picks the first capable NVIDIA device automatically; 1-15 forces that Vulkan device. Classic reads 0 as Vulkan device 0) |
| Encoder | ffmpeg Vulkan encoders | NVENC, in the engine's own ffmpeg encode child; it picks the muxer from the intermediate's extension (`.ts` / `.mkv`) |

Both write the same intermediate container (MPEG-TS for H.264/HEVC, Matroska for AV1) and share
the remux-to-MP4 stage, output naming and cancel semantics.

### 2.1 The Flow blur helper process

A graphics driver reset can leave the NVIDIA driver spinning for ever inside the process that
lost the device, so `fmb-flow` renders in a process it can kill: the current executable started
again with the hidden first argument `--fmb-flow-worker`. Every `main` calls
`fmb_flow::worker_main()` before anything else; a program that does not (test binaries) renders
in-process.

- Protocol (`flow/src/protocol.rs`): one JSON object per line. Request on stdin (render or
  support check), later `cancel` (closing stdin means the same); progress, log, done, error on
  stdout.
- Process (`fmb_core::Helper`): in the app's kill-on-close job plus a job of its own, so it and
  its ffmpeg children die together.
- Watchdog (`flow/src/supervise.rs`): 60 s to the first progress, 30 s between progress
  messages, 60 s for completing the output; a cancelled helper gets 3 s. Progress is sent only
  by the render thread, never by a timer. Time the PC slept does not count.
- A hang, a crash or `ERROR_DEVICE_LOST` starts the file again in a new helper, at most twice.
  Other errors are not retried.
- The support check runs in a helper too (15 s limit, answer cached per device).
- Test hooks (read by the helper, first attempt only): `FMB_TEST_WORKER_HANG`,
  `FMB_TEST_WORKER_CRASH`, `FMB_TEST_WORKER_DEVICE_LOST` = output frame count.

## 3. fmb-core public API

```rust
// ---- settings.rs (serde: lowercase enum names, unknown keys ignored, missing keys = default)
pub enum Engine { Fruc, Native }                 // default Fruc
pub enum FlowQuality { Fast, Medium, Slow }      // Python "performance"; default Fast
pub enum Mixer { Linear, Hermite }               // default Linear
pub enum Weighting { Box, Tent, Gaussian }       // default Box
pub enum Codec { H264, Hevc, Av1 }               // default H264 (as Python)
pub struct Settings {
    pub engine: Engine,
    pub multiplier: u32,            // 2,3,4,6,8,12,16; default 4
    pub flow_quality: FlowQuality,
    pub grid: u32,                  // 1,2,4; default 4
    pub mixer: Mixer,
    pub blur_amount: f64,           // 0.25..=2.0; default 1.0
    pub codec: Codec,
    pub qp: u32,                    // 18..=40; default 28
    pub parallel_jobs: u32,         // 1..=4; default 1
    pub auto_mp4: bool,             // default true
    pub keep_intermediate: bool,    // Python keep_ts; default false
    pub output_same_as_source: bool,// default true
    pub output_directory: String,
    pub device_index: u32,          // 0..=15
    pub low_priority: bool,         // new; default true (BELOW_NORMAL for ffmpeg children)
    pub max_samples: u32,           // 16,32,64; default 32
    pub weighting: Weighting,
    pub jitter: bool,               // default true
    pub hud_protect: bool,          // default true
    pub hud_sensitivity: f64,       // 0.0..=1.0; default 0.5
    pub ai_masking: bool,           // experimental; default false; a network finds the HUD (needs hud_protect)
    pub artifact_guard: bool,       // default true
    pub linear_light: bool,         // default false
    pub output_fps: u32,            // new; 0 (default) = source rate, or 30/60/120; anything else -> 0
}
impl Settings { pub fn validated(self) -> Settings; }   // Python RenderSettings.validate rules: bad value -> default, numbers clamped

// ---- config.rs
pub const APP_NAME: &str = "FRUC Motion Blur";
pub const CONFIG_VERSION: u32 = 2;
pub fn config_dir() -> PathBuf;  pub fn config_path() -> PathBuf /* <dir>\settings-v2.json */;  pub fn log_dir() -> PathBuf;
pub struct Config { pub settings: Settings, pub ui: serde_json::Map<String, Value> }   // `ui` is owned by the GUI
impl Config { load(), load_from(&Path), from_json(&Value), to_json(), save(), save_to(&Path) }
// File: {"version":2,"settings":{...},"ui":{...}}, written to a temp file and renamed.
// load(): config_path(); while it does not exist, the Python settings.json next to it (read only).
// A file without "version" is the Python app's flat format: migrate (performance -> flow_quality,
// frame_mixer -> mixer, video_codec -> codec, keep_ts -> keep_intermediate; appearance,
// advanced_open, reduced_motion are dropped). Unreadable file -> defaults, never an error.

// ---- rational.rs
pub struct Rational { pub num: i64, pub den: i64 }       // reduced, den > 0; Display "a/b"

// ---- probe.rs
pub struct ProbeInfo {
    pub width: u32, pub height: u32, pub fps: Rational, pub duration: f64,
    pub codec: String, pub audio_codec: Option<String>, pub pixel_format: Option<String>,
    pub video_stream_index: Option<u32>, pub size_bytes: u64,
    pub start_time: f64,            // s the video starts after the container start (video start_time - format.start_time,
                                    // or - earliest stream start_time); 0.0 when unknown, not finite or not positive
    pub rotation: u32,              // display-matrix rotation, degrees counter-clockwise like ffprobe, normalised to 0/90/180/270
                                    // (ffprobe -90 = 270); width/height stay the stored size (RULE_ROTATION_KEPT)
    pub variable_frame_rate: bool,  // fps is r_frame_rate because avg_frame_rate was a jittery average (RULE_VFR_NOMINAL_RATE)
    pub color_transfer: Option<String>, // ffprobe color_transfer ("smpte2084" = HDR10, "arib-std-b67" = HLG); None if unknown
    pub audio_codecs: Vec<String>,  // every audio stream's codec, file order (audio_codec = the first) (RULE_ALL_AUDIO_TRACKS)
    pub field_order: Option<String>,// ffprobe field_order; tt/bb/tb/bt = interlaced (RULE_DEINTERLACE)
}                                   // derives Default (for tests and fakes: `..Default::default()`)
impl ProbeInfo { fps_text() -> String /* "59.94", "60" */, details() -> String /* "1440p60 · 0:10 · HEVC", "2160p60 portrait · 0:10 · HEVC HDR" */,
                 details_variants() -> [String; 4] /* details, then without duration, without codec, without fps: size, "portrait" and "HDR" always stay */,
                 display_size() -> (u32, u32) /* shown size: w/h swapped for 90/270 */, is_hdr() -> bool, interlaced() -> bool }
pub fn probe(input: &Path) -> Result<ProbeInfo>;     // Python probe_media rules (cover art skipped, duration fallback, avg then r frame rate;
                                                     // RULE_VFR_NOMINAL_RATE via select_source_fps)

// ---- caps.rs
pub struct Capabilities {
    pub version: String, pub fruc_vulkan: bool, pub libplacebo: bool, pub vulkan_device: bool,
    pub codecs: Vec<Codec>,        // codecs whose Classic encoder (Vulkan; av1_nvenc for AV1) passed the fruc pipeline test
    pub mixers: Vec<Mixer>,
    pub nvenc: Vec<Codec>,         // codecs whose NVENC encoder passed a test encode (used by the native engine)
}
impl Capabilities { missing() -> Vec<&'static str>, ready() -> bool /* Classic engine usable */ }
pub fn detect_capabilities(device_index: u32) -> Capabilities;   // run the independent ffmpeg tests in parallel
pub fn ffmpeg_available() -> bool;

// ---- command.rs  (must equal the Python output argument for argument; golden fixtures)
pub fn filter_chain(probe: &ProbeInfo, s: &Settings) -> String;
pub fn build_render_command(input: &Path, intermediate: &Path, probe: &ProbeInfo, s: &Settings) -> Vec<String>;  // argv without the program
pub fn build_remux_command(intermediate: &Path, mp4: &Path) -> Vec<String>;            // Python remux (no rotation)
pub fn build_remux_command_for(intermediate: &Path, mp4: &Path, probe: &ProbeInfo, s: &Settings) -> Vec<String>; // + rotation (Classic)
pub fn classic_support_error(probe: &ProbeInfo, s: &Settings) -> Option<String>;     // why Classic cannot render this; checked before rendering
pub fn classic_support_fix(probe: &ProbeInfo, s: &Settings) -> Option<&'static str>;  // "Use Flow blur" (undecodable) / "Use HEVC or AV1" (HDR + H.264): the queue row's pill
pub fn classic_notices(probe, s) -> Vec<String>;  // "notice: ..." lines run_job logs (LogLevel::Notice) before a Classic render:
                                                  // deinterlaced, rotation kept, nominal rate, all audio tracks kept, reduced rate
pub fn input_notices(probe, s) -> Vec<String>;    // what a render will do to an unusual input, before anything runs (dry run, GUI preview):
                                                  // classic_notices, or for Flow blur what fmb-native logs when it runs (tone-mapped HDR,
                                                  // 10 -> 8 bit, deinterlaced, rotation, odd size cropped, nominal rate) + flow_rate_notices
pub fn flow_rate_notices(probe, s) -> Vec<String>; // Flow blur: "notice: output frame rate 60 fps from a 120 fps source ..." and/or
                                                  // output_rate_note; run_job logs them before a Flow blur render (fmb-native's own
                                                  // rate line is Info level). No blur-length notice: the engine reaches 2 output
                                                  // intervals at any whole ratio and Settings caps the blur at 200%.
pub const DEINTERLACE: &str;                      // "bwdif_vulkan=mode=send_frame:parity=auto:deint=all" (RULE_DEINTERLACE)
pub fn vulkan_decodes(probe: &ProbeInfo) -> bool;    // false -> Classic refuses the source (RULE_UNDECODABLE_REFUSED)
pub fn output_paths(input: &Path, probe: &ProbeInfo, s: &Settings) -> Result<(PathBuf, Option<PathBuf>)>;   // (intermediate, mp4)
pub fn command_text(program: &Path, args: &[String]) -> String;   // quoted like subprocess.list2cmdline
pub fn output_rate(probe: &ProbeInfo, s: &Settings) -> Rational;   // both engines, see below and rule 13
pub fn output_rate_note(probe: &ProbeInfo, s: &Settings) -> Option<String>; // why a requested rate is not used (Flow blur, 144 -> 60)
pub fn output_rate_text(probe: &ProbeInfo, s: &Settings) -> String;        // "120 → 60 fps" / "60 fps (source)" (dry run, GUI preview)
// The source rate, unless output_fps > 0 and the source is faster than it by
// more than 0.5 fps (never raised): then output_fps/1, or for an NTSC-family source (den 1001)
// that is a whole multiple of output_fps x 1000/1001 that NTSC rate (119.88 -> 59.94 "59.94fps",
// 239.76 -> 119.88), so every output frame mixes a whole number of interpolated frames.
// Flow blur: the same rate when the source is a whole multiple of it, else the source rate
// (RULE_FLOW_WHOLE_RATIO); fmb-flow hands output_fps to the engine only when this reduces.
// Used for the mixer targets, the -vf/-filter_complex choice, the output name ("..._60fps") and
// the plan labels (" → 60 fps"). fruc_vulkan still interpolates the SOURCE rate x multiplier.
// Mixer staging, by R = source fps x multiplier / output rate: pair frames with blend_vulkan
// first when R >= 12 (or, for a reduced rate only, when the interpolated rate is > 1000 fps),
// then halve R; add libplacebo stages at 2x, 4x, ... the output rate until no stage mixes more
// than 6 frames. With the source rate as output this is exactly Python's graph (8/16 -> two
// stages, >= 12 -> paired). E.g. 120 -> 60 fps: 2x one stage; 4x 120,60; 6x paired, 60;
// 8x/12x paired, 120,60; 16x paired, 240,120,60.
// Native engine output stem: "{stem}_flowblur_{fps}fps" (+ "_HEVC"/"_AV1"), otherwise the Python naming;
// {fps} is output_rate, the rate actually written (mvmnt 120 fps --fps 60 -> "_flowblur_60fps").

// ---- job.rs
pub enum Stage { Probing, Rendering, Remuxing }
pub struct Progress { pub stage: Stage, pub fraction: f64, pub processed_secs: f64, pub speed: Option<f64>, pub eta_secs: Option<f64> }
pub enum LogLevel { Info, Error, Ffmpeg, Notice }  // Notice: what an engine did to an unusual input / engine warnings
pub fn native_log_level(line: &str) -> LogLevel;   // fmb-native render_with_log lines: "decoder: "/"encoder: " -> Ffmpeg,
                                                   // "notice: "/"warning: " -> Notice, else Info
pub enum Event { Probed(ProbeInfo), Command { command: String, filter: String }, Stage(Stage), Progress(Progress), Log { level: LogLevel, line: String } }
#[derive(Clone)] pub struct CancelToken;   // new(), cancel(), is_cancelled(); cancel is graceful: "q" on stdin, then terminate, then kill (2 s each)
pub struct JobResult { pub output: PathBuf, pub size_bytes: u64, pub elapsed: Duration, pub speed: f64 /* x realtime */ }
pub enum Outcome {
    Done(JobResult),
    Cancelled { output: Option<PathBuf>, message: String },   // "Cancelled; output saved at ..." when a partial file was kept
    Failed { error: String, output: Option<PathBuf> },         // output = kept intermediate when only the remux failed
}
pub struct JobRequest<'a> {
    pub input: &'a Path, pub settings: &'a Settings, pub cancel: &'a CancelToken,
    pub remux_partial_on_cancel: bool,          // true for "Skip", false when the whole queue is stopping
    pub native: Option<&'a dyn NativeRenderer>,
    pub probe: Option<&'a ProbeInfo>,           // reuse the probe made when the file was added
}
pub fn run_job(req: &JobRequest<'_>, events: &mut dyn FnMut(Event)) -> Outcome;
// The Python Renderer._run_job state machine: probe, reserve output names (exclusive create under a
// process-wide lock), render, remux, clean-up rules for every failure and cancel path.

pub trait NativeRenderer: Send + Sync {
    fn support(&self, device_index: u32) -> std::result::Result<(), String>;
    fn render(&self, job: &NativeJob<'_>, cancel: &CancelToken,
              progress: &mut dyn FnMut(f64 /*fraction*/, f64 /*processed secs*/, Option<f64> /*speed*/),
              log: &mut dyn FnMut(&str)) -> std::result::Result<(), String>;
}
pub struct NativeJob<'a> { pub input: &'a Path, pub intermediate: &'a Path, pub probe: &'a ProbeInfo, pub settings: &'a Settings, pub ffmpeg: &'a Path }
// Engine::Native with `native: None` fails with "The flow-blur engine is not available in this build".

// ---- tools.rs (copied from vidcomp-core: Cmd::spawn through CreateProcessW inside a kill-on-close
// job object, CREATE_NO_WINDOW, handle list, pipe reader threads, run_with_timeout, keepers, which)
pub fn ffmpeg_path() -> &'static Path;  pub fn ffprobe_path() -> &'static Path;  pub fn prewarm_tools();
pub const RUNNING_MUTEX_NAME: &str = "FRUCMotionBlurRunning";  pub fn hold_running_marker();
pub const SETUP_MUTEX_NAME: &str = "FRUCMotionBlurSetupMutex";  pub fn named_mutex_exists(name: &str) -> bool;  // installer still running?

pub const VIDEO_EXTS: [&str; 15];  pub fn is_video_file(&Path) -> bool;   // the Python VIDEO_EXTENSIONS set
pub fn fmt_size(bytes) -> String;  pub fn fmt_dur(secs) -> String;       // "24.3 MB", "0:10" / "1:02:03"
pub type Result<T> = std::result::Result<T, Error>;
```

Additions made by the scaffold (additive; all exported from the crate root):
- `Settings::from_json(&Value) -> Settings` (lenient reader used by `Deserialize`: wrong type or
  value not allowed -> default, numbers clamped, Python `float()` accepts numbers, bools and
  numeric strings for blur_amount/qp/parallel_jobs/device_index/hud_sensitivity) and
  `Settings::to_json()`. Constants `MULTIPLIERS, GRIDS, MAX_SAMPLES, BLUR_RANGE, QP_RANGE,
  PARALLEL_RANGE, DEVICE_RANGE, HUD_SENSITIVITY_RANGE`.
- Every settings enum: `ALL`, `key()` (serde/ffmpeg value), `label()`; `Codec::label()` is
  "H.264"/"H.265"/"AV1", plus `Codec::vulkan_encoder()`, `Codec::classic_encoder()` / `Codec::classic_downloads()`
  (the Classic render's encoder: av1_nvenc after a download for AV1, rule 8 below) and
  `Codec::container() -> (ext, muxer)`.
- `Rational`: `new(num, den) -> Option`, `from_int`, `parse(&str)`, `approx(f64)`, `mul_int`,
  `div_int`, `to_f64`, `is_positive`, `gt_int`; `Default` = 0/1.
- `Error { Ffmpeg(String), Cancelled, Timeout { program, seconds }, Other(String), Io(io::Error) }`.
- `fmt_size(bytes: u64)`, `fmt_dur(secs: f64)`. `Config::save()/save_to()` return `io::Result<()>`.
- `ffmpeg_available()` and `which(name)` live in tools.rs (exported at the root like the rest).

Additions made by the core owner (additive; all exported from the crate root):
- `CancelToken::stop()` / `is_stopping()`: the Python "Stop queue" cancel (a usable partial file
  is kept as it is, never remuxed, and a remux already running is stopped too). `cancel()` is
  "Skip". The queue cannot know at request time which one will come, so it should create
  requests with `remux_partial_on_cancel: true` and call `stop()` or `cancel()` on the token;
  `remux_partial_on_cancel: false` still means "treat any cancel as a stop".
- `ToolPaths { ffmpeg, ffprobe }` (`ToolPaths::found()`), `run_job_with(req, tools, events)`:
  `run_job` with explicit executables (tests use a fake ffmpeg).
- `output_paths` reserves the intermediate (creates its folder and the empty file exclusively,
  under a process-wide lock); `plan_output_paths` (same signature) only picks the names, for
  previews and `--dry-run`. `fps_filename_text(Rational)`.
- `probe_with(ffprobe, input)`, `parse_probe_output(returncode, stdout, stderr)`,
  `parse_fps(Option<&str>)`, `select_fps(avg, real)`; `detect_capabilities_with(ffmpeg, device)`.
- `parse_progress(lines) -> BTreeMap`, `progress_seconds(&map) -> f64`, `format_time(Option<f64>)`
  (Python's `HH:MM:SS`).
- `OUTPUT_FPS: [u32; 4] = [0, 30, 60, 120]`, `Settings::output_fps`, `output_rate` (above).
  Config files without the key read 0. Not expressible by the Python engine, so its cases are
  hand-checked Rust unit tests in `command.rs`, not golden fixtures.
- `Rational::parse` follows Python 3.12 `Fraction(str)` exactly (exponents, digit underscores).
- A failed render's error is `"FFmpeg render failed with exit code N"` followed by the last 40
  stderr lines, one per line (the first line alone is the Python message).
- Engine::Native: `Event::Command` carries `native_command_text(in, intermediate)` =
  `"flow-blur engine: <in> -> <intermediate>"` and `native_settings_text(settings)` (every
  setting the engine uses, `key=value`, ending `encoder=<x>_nvenc qp=N device=auto|N`) as its
  "filter"; `fmb --dry-run` and the GUI's Log tab preview show the same two texts for Flow blur
  instead of an ffmpeg command (plus the output path and the remux command). A renderer error while not cancelled fails the job and
  removes the intermediate, otherwise naming, remux and clean-up are shared. `native_settings_text`
  adds ` output_fps=N` before `encoder=` when a rate is requested.
- Flow blur log lines (fmb-flow uses `fmb_native::render_with_log`): every line goes to
  `Event::Log` with `native_log_level`; Notice lines get the file name in front
  (`"clip.mp4: notice: HDR input ..."`), the last 40 decoder/encoder lines are appended to the
  error of a failed render (as Classic's stderr tail). fmb-flow adds a summary line
  (`"Flow blur: 240 frames 2560x1440 at 60/1 fps from 479 source frames ..."`) and a
  `warning:` if the written rate differs from `output_rate`. `fmb` prints Notice lines on
  stderr; the GUI shows them in WARN colour in the Log tab and as `NOTICE` in render.log.
- The crate has a `fmb-fake-ffmpeg` bin target (tests only).

Differences from the Python engine that are deliberate (each one is a named rule in the parity
test, nothing else may differ):
1. Child processes are created inside a kill-on-close job object and with BELOW_NORMAL priority when `low_priority` is on.
2. Progress uses `out_time_us` from `-progress pipe:1`; stderr is drained on its own thread and the last 40 lines are kept for the error message.
3. Capability tests run in parallel (plus the NVENC test encodes, which Python did not have).

These three change no fixture value (0 cases each). Found while porting, also deliberate and
pinned in `crates/core/tests/parity.rs`:
4. `RULE_PROGRESS_MALFORMED_US` (1 of 60 progress cases): an `out_time_us` like `--5` made
   Python's progress reader raise (failing the render); Rust ignores it and reads `out_time`.
5. `RULE_PROBE_EXCEPTION_TEXT` (3 of 72 probe cases): ffprobe output that is not JSON (or holds
   `NaN`/`Infinity`) fails in both with "Unsupported or incomplete video metadata: "; the JSON
   library's own message after it differs.
6. Not in fixtures: when another program takes the reserved intermediate name between the check
   and the exclusive create, the next free name is used (Python failed the job with "File
   exists"); frame-rate fractions whose parts do not fit in an `i64` are rejected (Python
   accepted e.g. `1e-400`); settings.json with `NaN`/`Infinity`/`1e999` is read like Python
   (that one setting falls back to its default) by turning those tokens into `null`.
7. `RULE_VIDEO_START_OFFSET` (0 fixture cases; the test `video_start_offset_rule` replays all
   1230 filter and 362 command cases with the video starting at 0.032031 s): when the video
   stream starts after the container start (`start_time` >= 1 us, i.e. after the earliest
   stream, common in OBS recordings with audio at 0 and video at 0.032 s; ffmpeg already
   rebases every stream by the container start, so a video that is the earliest or only
   stream gets no offset and exactly the Python command), the Classic graph
   starts with `setpts=PTS-STARTPTS`, ends with `settb=AVTB,setpts=PTS+<start in us>` (before
   `[outv]` in the 12x/16x graph) and the render command gets `-enc_time_base:v filter` after
   `-qp N`. Python's libplacebo mixer emitted black frames for the gap (4 extra black frames on
   the mvmnt clip at 2x-8x) and its 12x/16x graph shifted the video early by the gap; now the
   frame count, the first picture and the audio offset equal the source's. A source starting
   at 0 gets exactly the Python command.
8. `RULE_AV1_NVENC` (119 of 362 command cases, every AV1 one; also applied in
   `video_start_offset_rule`): the Classic engine encodes AV1 with `av1_nvenc` at the mapped
   QP (below) and appends `,hwdownload,format=nv12` (`format=p010le` for 10-bit sources) to
   the end of the graph (after the start-offset restore, before
   `[outv]` in the 12x/16x graph) instead of using `av1_vulkan` like Python. av1_vulkan's
   bitstream (RTX 4070 SUPER, driver 617.14, bundled ffmpeg N-126386; also with the Python
   app's command) is decoded fully only by NVDEC (`av1_cuvid`): libaom rejects every frame
   ("Failed to decode tile data", "Corrupt frame detected"), libdav1d reports "Invalid data"
   and drops or mis-decodes frames, so software players and browsers could not play it. No
   av1_vulkan option (profile, level, tier, tune, quality, rc_mode, async_depth, -bf 0, -g 1),
   container (mkv/mp4/ivf) or bitstream filter (av1_frame_split, av1_metadata) fixed it, even
   all-intra; the sequence and frame headers parse cleanly, so the tile data is what the
   software decoders reject. `hwmap=derive_device=cuda` is not implemented for Vulkan frames
   ("Failed to map frame: -40"), hence the download. Measured on a 3 s 1440p60 cut at 4x, QP 28:
   av1_vulkan 2.95 s / 55.8 MB (libdav1d 174 of 180 frames with errors, libaom 0), av1_nvenc 3.45 s /
   50.1 MB (libdav1d, libaom and av1_cuvid all 180 of 180). The capability test checks the same
   pipeline (`Codec::classic_encoder()`, `Codec::classic_downloads()`, retried like the NVENC
   tests while other programs hold the encoder sessions), so AV1 is offered only where
   av1_nvenc works: on AMD/Intel GPUs Classic offers no AV1 (av1_vulkan would need the encoder
   choice carried in `Capabilities`). A source with more than 8 bits per sample (`pix_fmt`
   such as `yuv420p10le`, HDR/Main 10 recordings) leaves the Vulkan graph as P010, which
   `hwdownload` cannot turn into nv12, so it downloads with `format=p010le` instead (10-bit
   AV1 output; `format=nv12|p010le` still picks nv12 and fails). `-qp` is passed on
   av1_nvenc's 0-255 quantiser scale, `Codec::encoder_qp(qp) = 7.4 * qp - 90` clamped to
   1-255 (28 -> 117), in both engines: av1_nvenc read the raw QP 28 as almost lossless (files
   4.5 times the HEVC size). The formula matches HEVC's quality (PSNR against a near-lossless
   encode, 1440p60 game clip, NVENC p4 constqp): HEVC 18/22/25/28/32/36/40 = AV1
   41/72/98/119/147/176/206, AV1 files 0-30% smaller from QP 25 up. H.264 and HEVC commands are
   byte-identical to Python's.

Odd inputs (found with a Galaxy S24 Ultra clip and a matrix of generated files; measurements in
`compare/odd/classic-notes.md`). Ordinary inputs (no rotation, 4:2:0 8-bit H.264 or 4:2:0
8/10-bit HEVC/AV1/VP9 rendered to a codec that takes their depth, nominal or matching frame
rates) get exactly the Python commands:
9. `RULE_ROTATION_KEPT` (0 fixture cases, the fixtures have no rotation; unit test
   `rotated_source_renders_stored_and_remuxes_with_rotation`): a source with a display-matrix
   rotation (phones store 3840x2160 with rotation -90) is rendered in stored orientation with
   `-noautorotate` before `-i`, and the remux gets `-display_rotation <ProbeInfo::rotation>`
   before `-i`, so the MP4 carries the source's display matrix (MPEG-TS cannot hold one).
   Python's output was the stored picture without rotation: sideways. ffmpeg does not insert
   its autorotate transpose for Vulkan frames (it would be a software transpose of every frame
   otherwise), so speed is unchanged. The Flow blur engine works the same way (fmb-native
   decodes with `-noautorotate` and writes the stored picture), so `build_remux_command_for`
   with `Engine::Native` also gets `-display_rotation`, and maps every audio track (`0:a?`,
   fmb-native carries all of them). `--no-mp4` keeps the .ts / .mkv without rotation.
10. `RULE_VFR_NOMINAL_RATE` (0 of 612 fps and 72 probe cases change; `select_fps` itself is
   Python's): `select_source_fps` (sets `ProbeInfo::variable_frame_rate`) keeps a usable
   `avg_frame_rate` that equals `r_frame_rate` or is itself a standard rate (24000/1001, 25,
   60, ... `STANDARD_RATES`); otherwise (1) a standard `r_frame_rate` wins when the average is
   within 5 % of it or below it with avg < r <= 1.5 avg (heavy drops: the holes are filled
   instead of slowing the clip to the average), (2) else the average snaps to the nearest
   standard rate within 2 % (recorders that write junk such as 59/1 or 90000/1 into
   `r_frame_rate`), (3) else the average. One rule for both engines: the Flow blur adapter
   hands this rate to fmb-native (`NativeParams::fps_num/fps_den`), so file name, progress
   and output agree. The
   S24 clip (60 fps with one 107 ms hole) gave 26775000/450511 = 59.43: output named `59.43fps`,
   `r_frame_rate` 59/1 in the MP4 and a mixer rate that does not divide the 240 fps
   interpolated stream. fruc_vulkan interpolates over timestamp gaps, so with the nominal rate
   the output is constant 60 fps with the hole filled (601 frames for 10.01 s, audio in sync);
   no `fps` filter is added (it would duplicate frames into the hole).
11. `RULE_UNDECODABLE_REFUSED` (no command value changes): a source the Vulkan decoder cannot
   read (`vulkan_decodes`: only H.264 4:2:0 8-bit and HEVC/AV1/VP9 4:2:0 8/10-bit are; an
   `"unknown"` codec is tried) is refused before rendering by `classic_support_error`: "The GPU
   video decoder cannot read this video (H.264 yuv422p). The Classic engine needs H.264 8-bit
   4:2:0, or HEVC, AV1 or VP9 4:2:0 8/10-bit: use the Flow blur engine, or convert it first." Python started the render and
   failed at once ("Failed setup for format vulkan", then "Function not implemented") for
   H.264 High 10, 4:2:2 and 4:4:4. Software decoding + `hwupload` is not a way out with this
   ffmpeg build: uploading into the multiplane Vulkan frames corrupts the picture (green; even
   a plain upload/download round trip), and `-init_hw_device vulkan=vk:0,disable_multiplane=1`
   fixes the upload but breaks h264_vulkan ("Unable to perform query: VK_NOT_READY") and
   crashes hevc_vulkan (measured, `compare/odd/classic-notes.md`).
12. `RULE_TEN_BIT_OUTPUT` (28 of 1230 filter and 27 of 362 command cases: 10-bit probes rendered
   to H.264; the H.264 `yuv420p10le` ones among them are refused by rule 11 anyway): h264_vulkan has no 10-bit profile, so the last libplacebo mixer gets
   `:format=nv12` (Python: "Error while opening encoder"). HEVC needs nothing (hevc_vulkan
   picks Main 10 for P010 frames; colour tags and HDR10 mastering/CLL SEI are kept, checked
   with ffprobe), AV1 already downloads P010 (rule 8). An HDR source (PQ or HLG) with H.264
   is refused before anything runs (`classic_support_error`, called by `run_job` after the
   probe, before the output name is reserved, and by `fmb --dry-run`): "This video is HDR10 (PQ) HDR. H.264
   cannot keep HDR: choose HEVC or AV1 as the output codec."

13. `RULE_FLOW_WHOLE_RATIO` (not expressible by the Python engine; unit tests
   `flow_blur_output_rate_needs_a_whole_ratio` in core and `output_rate_follows_core` in flow):
   `output_rate` serves both engines. fmb-native builds one output frame from every n-th
   source frame and refuses other ratios, so Flow blur takes the Classic rate only when the
   source is a whole multiple of it (120 -> 60, 240 -> 60/120, 119.88 -> 59.94, 120 -> 30)
   and otherwise keeps the source rate (144 -> 60 stays 144; `output_rate_note` says so in
   the dry run, the preview and the log). Measured: mvmnt 0-4 s cut (120 fps, video at
   0.032 s, two AAC tracks) `--engine native --fps 60`: 240 frames, 60/1, video start
   0.032033, audio tracks unchanged, output frame k matches source frame 2k; a 60 fps source
   with `--fps 0/60/120` gives byte-identical video. The blur amount is measured in output
   frame intervals at every ratio: at 120 -> 60 or 240 -> 60 fmb-native builds an exposure
   longer than 2 source intervals from several per-frame blurs per output frame, so up to the
   200% cap nothing is clamped (measured: 240 -> 60 at 100% logs "shutter 1.00 output
   intervals = 4.00 source intervals (built from 2 per-frame blurs per output frame)").
14. `RULE_DEINTERLACE` (0 fixture cases, the fixtures have no field order; parity test
   `deinterlace_and_audio_track_rules` replays all 362 command cases as interlaced): an
   interlaced source (`field_order` tt/bb/tb/bt) gets `DEINTERLACE` right before
   `fruc_vulkan` (after the start-offset rebase; after `[0:N]` in the paired graph). Python
   interpolated the combed fields. Measured on a 1080i30 tff clip, 4x: 120 of 120 frames, 30/1,
   comb ratio (adjacent-row / two-row difference, frame 60) 1.39 without, 0.56 with
   (`compare/app5/deint/`). Flow blur deinterlaces in its decoder (bwdif) already.
15. `RULE_ALL_AUDIO_TRACKS` (0 fixture cases; the same test replays all 362 command cases with a
   second, Opus, track): with two or more audio tracks the render maps `0:a?` and gives each
   track `-c:a:N copy` (AAC, AC-3, E-AC-3, MP3) or `-c:a:N aac -b:a:N 320k`, in place of
   Python's `-map 0:a:0?` + `-c:a ...`; the remux maps `0:a?`. One track (or none): Python's
   command. Flow blur already kept every track with the same per-track rule.
16. `RULE_PROBE_FAILURE_WORDING` (0 of 72 probe cases: `parse_probe_output` keeps Python's text;
   only `probe_with` wraps it): when ffprobe exits with an error (truncated file without a
   moov atom, not a video) the message is "This file is damaged or is not a video ffmpeg can
   read (ffprobe: Invalid data found when processing input)" (ffprobe's leading input path is
   dropped, the message already names the file); Python showed only ffprobe's last line.

## 4. fmb-queue public API

```rust
pub type JobId = u64;
pub type Notify = Arc<dyn Fn() + Send + Sync>;
pub enum JobStatus { Analysing, Ready, Queued, Rendering, Remuxing, Done, Cancelled, Failed }
pub struct RunInfo { pub engine: Engine, pub summary: String }   // settings frozen when the row started, e.g. "4× · Linear · H.265 QP 28" (+ " → 60 fps" when that row's output rate is reduced)
pub struct JobView {
    pub id: JobId, pub path: Arc<Path>, pub name: Arc<str>, pub status: JobStatus,
    pub info: Option<Arc<ProbeInfo>>, pub progress: f64, pub speed: Option<f64>, pub eta: Option<f64>,
    pub run: Option<Arc<RunInfo>>, pub result: Option<Arc<JobResult>>,
    pub error: Arc<str>, pub output: Arc<str>, pub command: Arc<str>, pub filter: Arc<str>, pub in_run: bool,
}
impl JobView { source_label(), plan_label(&Settings), progress_label(), result_label(), can_remove(), can_render_again(),
               support_problem(&Settings) -> Option<(String, &'static str)> /* Ready rows outside a run: classic_support_error + fix */ }
pub struct Overall { pub fraction: f64, pub active: usize, pub finished: usize, pub total: usize, pub speed: Option<f64>, pub eta: Option<f64>, pub elapsed: f64 }
impl Overall { message() -> String }          // "Rendering 2/5 · 3.8x realtime · 0:42 left"
pub struct RunSummary { pub total, done, failed, cancelled: usize, pub elapsed: Duration, pub stopped: bool, pub first_output: Option<String> }
impl RunSummary { message() -> String, all_succeeded() -> bool }
pub enum StartError { AlreadyRunning, NothingToDo, NotReady(String), OutputFolder(String) }
pub struct LogLine { pub seq: u64, pub level: LogLevel, pub text: Arc<str> }

pub struct Queue;  pub struct WeakQueue;       // Queue: Clone (handle)
impl Queue {
    pub fn new(settings: Settings, notify: Option<Notify>, native: Option<Arc<dyn NativeRenderer>>) -> Queue;
    pub fn downgrade(&self) -> WeakQueue;
    pub fn add_paths(&self, paths: &[PathBuf]) -> usize;      // files and folders (folders not recursive), duplicates skipped; probes 2 at a time in the background
    pub fn set_settings(&self, s: &Settings);
    pub fn remove(&self, ids: &[JobId]) -> usize;  pub fn clear_finished(&self) -> usize;  pub fn clear_all(&self) -> usize;
    pub fn start(&self, s: &Settings) -> Result<usize, StartError>;            // every Ready row; settings frozen for the run
    pub fn render_again(&self, ids: &[JobId], s: &Settings) -> Result<usize, StartError>;   // finished rows only, now, with current settings
    pub fn skip_active(&self);      // Python "Cancel active": end the rows being rendered, keep partial output (remux it), continue the queue
    pub fn stop(&self);             // Python "Stop queue": end active rows, keep usable intermediates, remaining rows go back to Ready
    pub fn is_running(&self) -> bool;  pub fn wait_idle(&self, timeout: Option<Duration>) -> bool;
    pub fn overall(&self) -> Option<Overall>;  pub fn take_run_summary(&self) -> Option<RunSummary>;
    pub fn snapshot(&self) -> Vec<JobView>;  pub fn revision(&self) -> u64;  pub fn len(&self) -> usize;
    pub fn capabilities(&self) -> Option<Arc<Capabilities>>;   // None until background detection finished
    pub fn native_support(&self) -> Option<Result<(), String>>;
    pub fn log_since(&self, seq: u64) -> Vec<LogLine>;         // capped ring (2000 lines)
}
```

Additions made by the scaffold: `WeakQueue::upgrade() -> Option<Queue>`, `Queue::is_empty()`,
`JobStatus::is_finished()` / `is_active()`, `impl Display + Error for StartError`.

Additions made by the queue owner (additive): `pub trait Backend: Send + Sync + 'static
{ ffmpeg_available(), detect_capabilities(device), probe(&Path), run_job(&JobRequest, &mut
dyn FnMut(Event)) -> Outcome }`, `pub struct FfmpegBackend` (fmb-core), `Queue::with_backend(settings,
notify, native, Arc<dyn Backend>)` (`Queue::new` = `FfmpegBackend` + `prewarm_tools()`); `RunInfo`
and `LogLine` are exported from the crate root.

Semantics (where this file or the Python app left a choice):
- `add_paths`: a file counts only with a video extension (Python); folders are not walked,
  their files sorted by name; duplicates = same absolute normalised path, case-insensitive on
  Windows. Adding works during a run (Python refused); new rows are not part of the run. A failed
  probe makes the row Failed (`error` = the probe error, Source "Unreadable"); Render again
  retries it (the job probes again).
- `start` takes only Ready rows (Python also restarted Failed/Cancelled; here that is Render
  again) and never Analysing rows. Refusal order: AlreadyRunning, NothingToDo, NotReady(ffmpeg
  missing: "FFmpeg was not found in ffmpeg/bin or PATH"), NotReady(engine), OutputFolder. Classic
  NotReady texts: "the GPU check is still running" (also right after a device change), the
  `missing()` list (or "frame mixer"), "<codec label> encoding is not supported by this Vulkan
  device", "the <mixer> frame mixer is not supported by this ffmpeg build". Flow blur: the
  "not available in this build" text, the renderer's own reason, or still checking. The settings
  passed to `start`/`render_again` also become the current settings.
- A run's rows keep `in_run = true` until the run ends (finished ones included), so they can be
  neither removed nor rendered again mid-run; `clear_finished`/`clear_all` touch only rows
  outside the run. `RunInfo` stays on finished rows (their plan stays frozen); Stop clears it on
  the rows it sends back to Ready.
- Job requests use `remux_partial_on_cancel: true`; `skip_active` calls `cancel()` on the active
  rows' tokens (partial output remuxed, queue continues), `stop` calls `stop()` (partial file kept
  as it is), turns every waiting row back to Ready at once and no further row starts.
  `RunSummary.total` counts every row the run started with. Dropping the last handle is a Stop
  that also joins the coordinator and analysis threads (detection threads are not joined).
- Probing inside the job keeps the row Rendering (there is no Probing status). A panicking job
  fails its row ("The render stopped unexpectedly") and the run goes on.
- `native_support()` is checked on the detection thread: `Some(Err("Checking the GPU…"))` until
  then. Log ring: Event::Log lines as they come, "Filter: <graph>" per Command event (the command
  line itself is logged by core), "Added N files", probe errors, the capability line or
  "Missing: …", run start and the summary line. `revision` also moves for progress and log lines.

Rules: one mutex for the state, never held while calling out; notify fires immediately on status
changes and at most ~10 times a second for progress, never under the lock; the callback must hold
only a `WeakQueue`. Analysis: ffprobe for two files at a time. A run uses one coordinator thread
plus `parallel_jobs` workers. Capability detection starts in `Queue::new` on a background thread
and again when `device_index` changes. `start` refuses with `NotReady` listing what is missing
when the chosen engine cannot run. Tests use an injectable job-runner so no ffmpeg is needed.

## 5. fmb-cli (`fmb`)

`fmb [OPTIONS] <INPUT>...` renders files/folders with core directly (worker threads =
`--jobs`), prints one progress line per file and a summary, Ctrl+C cancels gracefully, exit code
0 only when every file succeeded. Options mirror `Settings` (`--engine`, `-m/--multiplier`,
`--quality fast|medium|slow`, `--grid`, `--mixer`, `--blur`, `--codec`, `--qp`, `--jobs`,
`--out-dir`, `--no-mp4`, `--keep-intermediate`, `--device` (Classic: Vulkan device index; Flow blur: 0 = automatic, the first capable NVIDIA
device, 1-15 = force that device), `--fps 0|30|60|120` (0 = source; both engines, `output_rate`),
native ones), plus `--dry-run`
(print the commands, plus a `rate:` line from `output_rate_text` and `input_notices`), `--caps`
(print capabilities), `--ss/--t` are NOT offered (no trim feature). Notice log lines of a
render (both engines) are printed on stderr as `  clip.mp4: notice: ...`. `fmb.exe` carries a
Windows version resource and the icon like the GUI exe (`crates/cli/build.rs`, winresource,
version from the workspace `version`).
Settings start from defaults, not from the saved config, unless `--use-config` is given.

## 6. fmb-gui

The window, palette, fonts, spacing, widgets, renderer selection (DX12 -> Vulkan -> GL -> CPU
host), `UiApp` seam, repaint-on-demand, logging, persist/debounce and self-test machinery are the
compressor's (`crates/gui` there, handoff sections 4 and 4a): copy those files and adapt. The
result must look like the same family of app: `BG #16171d`, `PANEL #1b1c23`, accent `#6d5cff`,
Segoe UI 13.5 pt, cards with accent titles, 32 pt striped table rows, bottom action bar. Dark
theme only. No animation. Default size 1400 x 820 pt, minimum 960 x 560.

```
+----------------------------------------------------------------------------------------------+
| [icon] FRUC Motion Blur 1.0.0                                                          _ [] X |
+-------------------------------------------------------------+--------------------------------+
| (update banner when offered)                                | Blur   Flow   Encoder  Output  Log |
| Queue  3 clips      [+ Add files][+ Add folder][Clear finished][Clear all] |                    |
| +---------------------------------------------------------+ | cards ...                       |
| | File      | Source            | Blur plan       | Progress | Result |                       |
| | a.mp4     | 1440p60 · 0:10 · HEVC | 4× · Linear · H.265 QP 28 | (Rendering 80% · 3.8x) | |  |
| +---------------------------------------------------------+ |                                |
+-------------------------------------------------------------+--------------------------------+
| [==== overall progress ====================================================================] |
| status text                               [H.264|H.265|AV1]   [Skip]  [Stop]  [   Render   ] |
+----------------------------------------------------------------------------------------------+
```

Queue table columns: File, Source (`ProbeInfo::details`), Blur plan (current settings for idle
rows, the frozen `RunInfo` for started rows), Progress pill ("Analysing…", "Ready", "Queued",
"Rendering 80% · 3.8x", "Remuxing 40%", green "Done", red "Failed", grey "Cancelled"), Result
("24.3 MB · 3.9x", red "error"; tooltip = output path, time taken, or the error). Context menu:
Render again, Show in folder, Open output, Copy command, Remove. Double-click a finished row =
Show in folder. Delete, Ctrl+A, Ctrl+O, Ctrl+Enter (start) as in the compressor/Python app.
Drag and drop of files and folders with the drop overlay. Empty state hint.

Settings tabs (rows that the current engine does not use are not drawn):

- **Blur**: card "Engine" (segmented `Classic` | `Flow blur`; Flow blur disabled with a tooltip
  when `native_support` is not Ok). Card "Look": preset chips (Classic: Clean = 4× Linear,
  Smooth = 6× Linear, Insane = 8× Linear, Soft = 4× Hermite; Flow blur: Light = 50%, Natural =
  100%, Heavy = 150%), "Samples" (Classic: chips 2× 3× 4× 6× 8× 12× 16×; Flow blur: segmented
  16 / 32 / 64), "Blur amount" captioned slider 25-200% ("shorter trail" | value | "longer
  trail"), "Weighting" (Classic: combo Linear - more blur / Hermite - less blur; Flow blur:
  segmented Box / Tent / Gaussian), a hint line "Clean look · 4× sampling · 100% blur". Card
  "HUD and artifacts" (Flow blur only): check "Keep HUD and overlays sharp", "Sensitivity"
  slider, check "Soften unreliable motion", check "Blend in linear light", check "Dither samples".
- **Flow**: card "Optical flow": Quality segmented Fast / Medium / Slow, Grid segmented 1 / 2 /
  4, hints (Python texts: "Fast = quickest; Slow = best matching", "Grid 1 = finest detail; 4 =
  faster/coarser"). Card "GPU": device index spin box 0-15 (tooltip per engine: Classic = Vulkan device counted
  from 0; Flow blur = 0 picks the first capable NVIDIA GPU automatically, 1-15 forces one; the
  status line then reads "Flow blur: ready (GPU picked automatically)"), a status line from `Capabilities`
  ("Vulkan ready · fruc_vulkan · libplacebo" in DONE_TEXT, or the missing parts in WARN).
- **Encoder**: card "Encoder": Codec combo (only supported codecs; labels "H.264 - most
  compatible", "H.265 / HEVC - better compression", "AV1 - best compression / newer"),
  Quality captioned slider QP 18-40 ("higher quality" | "QP 28" | "smaller file"), Frame rate
  segmented "Source" | "120 fps" | "60 fps" | "30 fps" (`output_fps` 0/120/60/30, every
  `OUTPUT_FPS` value; both engines, with a per-engine tooltip and hint: Flow blur only by a
  whole factor). A reduced rate shows as "→ 60 fps" in the
  Blur plan column and above the Log tab's command. Card "Audio":
  hint "Every audio track is kept: AAC, AC-3, E-AC-3 and MP3 are copied, anything else becomes AAC 320k."
- **Output**: card "Files": check "Save next to the source", Folder field + Browse (disabled when
  the check is on), check "Remux to MP4 when done", check "Keep the .ts / .mkv intermediate".
  Card "Performance": "Parallel renders" spin 1-4 with the Python hint, check "Run ffmpeg at low
  priority". Card "When finished": check "Play a sound", check "Open the output folder". Card
  "Updates": check "Check for updates automatically" (tooltip: at start and then every hour,
  nothing about you or your PC is sent, nothing installed without your OK), "Check now" with the
  inline result, "You have FRUC Motion Blur X." (see "Updater" below).
- **Log**: the last command and filter graph of the selected row (monospace, selectable, "Copy
  command"), then the capped log (monospace, auto-scroll, level colours; Notice in WARN), "Open log folder".
  A row that has not run shows a preview (`CommandPreview`: command, filter, the real
  `build_remux_command_for` remux with rotation and audio maps, and notes: "Frame rate: ...",
  "Cannot render with these settings: ..." and `input_notices`).

Queue rows: a Ready row that the chosen engine/codec cannot render (`JobView::support_problem`)
shows a WARN pill "Use Flow blur" / "Use HEVC or AV1" in the Progress column (tooltip: the full
`classic_support_error`) as soon as it is probed, and it follows engine/codec changes. The
Source column shows the longest `details_variants` form that fits; columns: File min 110,
Source/Blur plan/Progress/Result preferred 205/235/150/110, minimum 120/90/85/55, so the
shortest form ("2160p portrait HDR") fits at 960 x 560.

Bottom bar: thin overall bar; status text (`Overall::message`, `RunSummary::message`, hints);
codec segmented control (same value as the Encoder tab, unsupported codecs disabled); `Skip`
(enabled while running; tooltip "Ends the clip being rendered, keeps what was rendered so far and
continues with the next one."); `Stop` ("Ends the active clips and leaves the rest waiting.");
primary `Render` (150 x 34). Closing during a run asks "Rendering is running. Stop and quit?".
When capabilities are missing: one in-window warning dialog after start-up listing them.

Settings persist through `Config` (`ui` map: window place, panel width, selected tab, sound /
open-folder preferences, update preferences), debounced as in the compressor (queue 120 ms, save
800 ms, final save on exit and in `Drop`).

Self-test: the `selftest` cargo feature with a fake backend that shows every row state without
ffmpeg, scripted input through `raw_input_hook`, and `SHOT name` log lines for an outside
screenshot harness. Scripted windows open on the secondary monitor only (it is left of the
primary: physical x from -2560 to -1, 2560 x 1600, 125% scaling; use `FMB_GUI_POS=-2500,60`),
are never activated, and are closed by process id.

Updater (`crates/update`, `crates/gui/src/updates.rs`, glue in `app.rs`, `packaging/installer.iss`):
the same code and order as the other program's updater whose real 2.0.0 -> 2.0.1 update was
proven on 2026-12-13 (request, host allow-list, timeouts, 2 MiB JSON cap, asset choice, `.part`
file, size then SHA-256, marker before the start, `/SILENT /SUPPRESSMSGBOXES /NOCANCEL /NORESTART
/CLOSEAPPLICATIONS /LOG=...`, detached spawn with job breakaway, `[Run]` relaunch on a silent
update), with these differences:
- Checks: at start when an hour has passed since the last finished check (an unfinished update
  forces one), and every hour while the app stays open (`Updates::tick`: due by the wall clock
  from `ui.update.last_check` or by the session's monotonic clock, so a sleep or a clock set back
  causes one check, not a burst; the wake-up is a `request_repaint_after` for the due time, capped
  at 5 min, no per-frame polling). Automatic checks are silent on errors, honour "Skip this
  version", never re-open a banner closed for the same version, and never start while a check,
  download, install question, promised install or installer start is in progress. Every finished
  check, also a failed or manual one, restarts the hour. `CHECK_INTERVAL_SECS` = 3600.
- Only an installer with a GitHub `sha256:` digest is installed in the app; otherwise "Download"
  opens the release page (tooltip says why). Right before the start the file's size and SHA-256
  are checked again on a worker thread (`fmb_update::verify_installer`, banner "Checking the
  downloaded installer..."), which then writes `pending-update.txt` and starts setup; the app
  closes on `Request::Quit`. A mismatch deletes the file ("The download was damaged ..."); a failed
  start keeps the app open ("Couldn't start the installer: ..."). Render is refused while this runs.
- Never during a render: the app's own (running or starting) or one in `fmb.exe`, which holds
  `FRUCMotionBlurCliRunning` while it renders (`fmb_core::hold_cli_render_marker`; the app looks it
  up at most every 0.5 s, every 2 s while an install waits for it). All three guards ("Update now" /
  "Try again", "Install now", and the re-check before `begin_install`) lead to "install when
  rendering finishes" / "... when the render in the command-line tool finishes", with Cancel.
- "The update to X did not finish" is shown whatever the start-up check finds (same release, a
  newer one, up to date, offline), once.
- Release notes: paragraphs joined, tables as "cell · cell" rows (`note_lines`).
- Tests: `crates/update/tests` (loopback HTTP server), `crates/gui/src/updates/tests.rs` (an
  injectable `Clock` steps through hours), `installer.iss` drift tests in core/update/shell, and
  the GUI self-test `update` against the loopback fake GitHub with a dry-run installer start.

## 7. Working rules for everyone

- Never read or write the owner's real settings: set `FMB_CONFIG_DIR` to a scratch folder in
  every test and run.
- No synthetic mouse/keyboard input, no window on the primary monitor, screenshots only with
  `PrintWindow`, stop only processes you started (by PID, never by name).
- Nothing outside `fruc-motion-blur-rs/` is modified. No git commits.
- Timing: interleaved A/B, 3+ repeats, median [min-max]; the PC is in use.
