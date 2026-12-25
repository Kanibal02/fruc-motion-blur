//! User settings. Serialised as a flat JSON object with lowercase enum names. Reading is
//! lenient like the Python `RenderSettings.from_dict(...).validate()`: unknown keys are
//! ignored, missing keys take the default, and a value of the wrong type or outside its
//! allowed set falls back to the default, while numbers are clamped into range.
//!
//! There is no size targeting in this program: quality is a constant QP.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

/// Which renderer turns a clip into a blurred clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    /// "Classic": ffmpeg fruc_vulkan + libplacebo frame mixing (the Python pipeline).
    #[default]
    Fruc,
    /// "Flow blur": the fmb-native engine.
    Native,
}

/// Optical-flow quality (the Python `performance` setting, fruc_vulkan `perf=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FlowQuality {
    #[default]
    Fast,
    Medium,
    Slow,
}

/// How much time the native engine spends on the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Speed,
    #[default]
    Balanced,
    Quality,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Speed, Mode::Balanced, Mode::Quality];
    pub fn key(self) -> &'static str {
        match self {
            Mode::Speed => "speed",
            Mode::Balanced => "balanced",
            Mode::Quality => "quality",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Mode::Speed => "Speed",
            Mode::Balanced => "Balanced",
            Mode::Quality => "Quality",
        }
    }
}

/// libplacebo frame mixer (the Python `frame_mixer` setting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mixer {
    #[default]
    Linear,
    Hermite,
}

/// Temporal sample weighting of the native engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Weighting {
    #[default]
    Box,
    Tent,
    Gaussian,
}

/// Output video codec (the Python `video_codec` setting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Codec {
    #[default]
    H264,
    Hevc,
    Av1,
}

impl Engine {
    pub const ALL: [Engine; 2] = [Engine::Fruc, Engine::Native];
    /// Settings-key value (`"fruc"`, `"native"`).
    pub fn key(self) -> &'static str {
        match self {
            Engine::Fruc => "fruc",
            Engine::Native => "native",
        }
    }
    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            Engine::Fruc => "Classic",
            Engine::Native => "Flow blur",
        }
    }
}

impl FlowQuality {
    pub const ALL: [FlowQuality; 3] = [FlowQuality::Fast, FlowQuality::Medium, FlowQuality::Slow];
    /// Value of fruc_vulkan's `perf=` option and the settings key.
    pub fn key(self) -> &'static str {
        match self {
            FlowQuality::Fast => "fast",
            FlowQuality::Medium => "medium",
            FlowQuality::Slow => "slow",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            FlowQuality::Fast => "Fast",
            FlowQuality::Medium => "Medium",
            FlowQuality::Slow => "Slow",
        }
    }
}

impl Mixer {
    pub const ALL: [Mixer; 2] = [Mixer::Linear, Mixer::Hermite];
    /// Value of libplacebo's `frame_mixer=` option and the settings key.
    pub fn key(self) -> &'static str {
        match self {
            Mixer::Linear => "linear",
            Mixer::Hermite => "hermite",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Mixer::Linear => "Linear",
            Mixer::Hermite => "Hermite",
        }
    }
}

impl Weighting {
    pub const ALL: [Weighting; 3] = [Weighting::Box, Weighting::Tent, Weighting::Gaussian];
    pub fn key(self) -> &'static str {
        match self {
            Weighting::Box => "box",
            Weighting::Tent => "tent",
            Weighting::Gaussian => "gaussian",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Weighting::Box => "Box",
            Weighting::Tent => "Tent",
            Weighting::Gaussian => "Gaussian",
        }
    }
}

impl Codec {
    pub const ALL: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];
    /// Settings key (`"h264"`, `"hevc"`, `"av1"`).
    pub fn key(self) -> &'static str {
        match self {
            Codec::H264 => "h264",
            Codec::Hevc => "hevc",
            Codec::Av1 => "av1",
        }
    }
    /// Short label: `H.264`, `H.265`, `AV1`.
    pub fn label(self) -> &'static str {
        match self {
            Codec::H264 => "H.264",
            Codec::Hevc => "H.265",
            Codec::Av1 => "AV1",
        }
    }
    /// The ffmpeg Vulkan encoder of the Classic engine.
    pub fn vulkan_encoder(self) -> &'static str {
        match self {
            Codec::H264 => "h264_vulkan",
            Codec::Hevc => "hevc_vulkan",
            Codec::Av1 => "av1_vulkan",
        }
    }
    /// The encoder the Classic engine's render command uses: the Vulkan encoder, except for
    /// AV1, which uses `av1_nvenc` fed with downloaded frames (`RULE_AV1_NVENC`, DESIGN.md
    /// section 3: av1_vulkan's output is not decodable by software AV1 decoders).
    pub fn classic_encoder(self) -> &'static str {
        match self {
            Codec::Av1 => "av1_nvenc",
            other => other.vulkan_encoder(),
        }
    }
    /// The `-qp` value the encoder gets for the quality setting `qp` (the H.264/HEVC scale,
    /// 0-51), in both engines. H.264 and HEVC take it as is. av1_nvenc reads `-qp` as the
    /// AV1 quantiser index (0-255), where 28 means almost lossless (a file about 4.5 times
    /// the HEVC one), so AV1 gets the index whose quality matches HEVC at `qp`:
    /// `7.4 * qp - 90`, clamped to 1-255. Fitted on a 1440p60 game clip (hevc_nvenc vs
    /// av1_nvenc, p4, constqp, PSNR against a near-lossless encode): HEVC 18/22/25/28/32/36/40
    /// matched AV1 41/72/98/119/147/176/206, with AV1 files 0-30% smaller from QP 25 up.
    pub fn encoder_qp(self, qp: u32) -> u32 {
        match self {
            Codec::Av1 => ((i64::from(qp) * 37 - 450 + 2) / 5).clamp(1, 255) as u32,
            Codec::H264 | Codec::Hevc => qp,
        }
    }
    /// True when the Classic engine downloads the Vulkan frames to system memory (`nv12`,
    /// `p010le` for a 10-bit source) before the encoder (only AV1, whose encoder is NVENC:
    /// see [`Codec::classic_encoder`]).
    pub fn classic_downloads(self) -> bool {
        self == Codec::Av1
    }
    /// The NVENC encoder the flow-blur engine's ffmpeg encode child uses.
    pub fn nvenc_encoder(self) -> &'static str {
        match self {
            Codec::H264 => "h264_nvenc",
            Codec::Hevc => "hevc_nvenc",
            Codec::Av1 => "av1_nvenc",
        }
    }
    /// Intermediate container: (file extension, ffmpeg muxer). MPEG-TS for H.264/HEVC,
    /// Matroska for AV1.
    pub fn container(self) -> (&'static str, &'static str) {
        match self {
            Codec::H264 | Codec::Hevc => ("ts", "mpegts"),
            Codec::Av1 => ("mkv", "matroska"),
        }
    }
}

/// Allowed sample multipliers of the Classic engine.
pub const MULTIPLIERS: [u32; 7] = [2, 3, 4, 6, 8, 12, 16];
/// Allowed optical-flow grid sizes.
pub const GRIDS: [u32; 3] = [1, 2, 4];
/// Allowed sample counts of the native engine.
pub const MAX_SAMPLES: [u32; 5] = [16, 24, 32, 48, 64];
pub const BLUR_RANGE: (f64, f64) = (0.25, 2.0);
pub const QP_RANGE: (u32, u32) = (18, 40);
pub const PARALLEL_RANGE: (u32, u32) = (1, 4);
pub const DEVICE_RANGE: (u32, u32) = (0, 15);
pub const HUD_SENSITIVITY_RANGE: (f64, f64) = (0.0, 1.0);
/// Allowed output frame rates; 0 = same as the source.
pub const OUTPUT_FPS: [u32; 4] = [0, 30, 60, 120];

/// Every user setting of the engine (UI-only preferences live in [`crate::Config::ui`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Settings {
    pub engine: Engine,
    /// 2, 3, 4, 6, 8, 12 or 16; default 4.
    pub multiplier: u32,
    pub flow_quality: FlowQuality,
    /// 1, 2 or 4; default 4.
    pub grid: u32,
    pub mixer: Mixer,
    /// Shutter length, 0.25..=2.0; default 1.0.
    pub blur_amount: f64,
    pub codec: Codec,
    /// Constant quantiser, 18..=40; default 28.
    pub qp: u32,
    /// 1..=4; default 1.
    pub parallel_jobs: u32,
    pub auto_mp4: bool,
    /// Python `keep_ts`.
    pub keep_intermediate: bool,
    pub output_same_as_source: bool,
    pub output_directory: String,
    /// Vulkan device index, 0..=15.
    pub device_index: u32,
    /// Run ffmpeg children at BELOW_NORMAL priority; default true.
    pub low_priority: bool,
    /// Native engine: speed against quality; default balanced.
    pub mode: Mode,
    /// Native engine: one of [`MAX_SAMPLES`]; default 32.
    pub max_samples: u32,
    pub weighting: Weighting,
    pub jitter: bool,
    pub hud_protect: bool,
    /// 0.0..=1.0; default 0.5.
    pub hud_sensitivity: f64,
    /// Native engine, experimental: a small network finds the HUD (needs `hud_protect`, then
    /// `hud_sensitivity` is not used); default off.
    pub ai_masking: bool,
    pub artifact_guard: bool,
    pub linear_light: bool,
    /// Output frame rate: 0 (default) = the source's; 30, 60 or 120 reduce a faster source
    /// to that rate (never raise it; an NTSC-family source gets the matching NTSC rate, e.g.
    /// 119.88 -> 59.94). See [`crate::output_rate`].
    pub output_fps: u32,
    /// Flow blur: twice the frame rate (60 -> 120), RIFE makes the frames in between; only as
    /// far as `output_fps` allows (0: up to 120)
    pub double_fps: bool,
    /// Clips with several audio tracks (game, voice): all of them mixed into one
    pub merge_audio: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engine: Engine::Fruc,
            multiplier: 4,
            flow_quality: FlowQuality::Fast,
            grid: 4,
            mixer: Mixer::Linear,
            blur_amount: 1.0,
            codec: Codec::H264,
            qp: 28,
            parallel_jobs: 1,
            auto_mp4: true,
            keep_intermediate: false,
            output_same_as_source: true,
            output_directory: String::new(),
            device_index: 0,
            low_priority: true,
            mode: Mode::Balanced,
            max_samples: 32,
            weighting: Weighting::Box,
            jitter: true,
            hud_protect: true,
            hud_sensitivity: 0.5,
            ai_masking: false,
            artifact_guard: true,
            linear_light: false,
            output_fps: 0,
            double_fps: false,
            merge_audio: false,
        }
    }
}

fn clamp_f64(value: f64, (low, high): (f64, f64), default: f64) -> f64 {
    if value.is_finite() {
        value.clamp(low, high)
    } else {
        default
    }
}

fn choice(value: u32, allowed: &[u32], default: u32) -> u32 {
    if allowed.contains(&value) {
        value
    } else {
        default
    }
}

/// Python `float(value)` for a JSON value: numbers, booleans (1/0) and numeric strings
/// (with Python's whitespace and digit-underscore rules).
fn py_float(value: &Value) -> Option<f64> {
    crate::py::float(value)
}

/// Python `int(min(high, max(low, float(value))))`; non-finite or unreadable -> `None`.
fn clamped_int(value: &Value, (low, high): (u32, u32)) -> Option<u32> {
    let v = py_float(value).filter(|v| v.is_finite())?;
    Some(v.clamp(f64::from(low), f64::from(high)).trunc() as u32)
}

/// An integer that must be one of `allowed`. Like Python, only real JSON integers count
/// (not `4.0`, `"4"` or `true`).
fn int_choice(value: &Value, allowed: &[u32]) -> Option<u32> {
    let n = u32::try_from(value.as_u64()?).ok()?;
    allowed.contains(&n).then_some(n)
}

fn enum_value<T: for<'de> Deserialize<'de>>(value: &Value) -> Option<T> {
    // Only exact lowercase strings ("fast", "hevc", ...), as Python compares them.
    value.as_str()?;
    serde_json::from_value(value.clone()).ok()
}

impl Settings {
    /// Applies the Python `RenderSettings.validate` rules to values already in memory:
    /// values outside their allowed set go back to the default, numbers are clamped, and
    /// non-finite floats take the default.
    pub fn validated(self) -> Settings {
        let d = Settings::default();
        Settings {
            multiplier: choice(self.multiplier, &MULTIPLIERS, d.multiplier),
            grid: choice(self.grid, &GRIDS, d.grid),
            blur_amount: clamp_f64(self.blur_amount, BLUR_RANGE, d.blur_amount),
            qp: self.qp.clamp(QP_RANGE.0, QP_RANGE.1),
            parallel_jobs: self.parallel_jobs.clamp(PARALLEL_RANGE.0, PARALLEL_RANGE.1),
            device_index: self.device_index.clamp(DEVICE_RANGE.0, DEVICE_RANGE.1),
            max_samples: choice(self.max_samples, &MAX_SAMPLES, d.max_samples),
            output_fps: choice(self.output_fps, &OUTPUT_FPS, d.output_fps),
            hud_sensitivity: clamp_f64(
                self.hud_sensitivity,
                HUD_SENSITIVITY_RANGE,
                d.hud_sensitivity,
            ),
            ..self
        }
    }

    /// Reads settings from a JSON object leniently (see the module docs). Anything that is
    /// not an object gives the defaults. The result is already [`validated`](Self::validated).
    pub fn from_json(value: &Value) -> Settings {
        let empty = Map::new();
        let map = value.as_object().unwrap_or(&empty);
        let d = Settings::default();
        let get = |key: &str| map.get(key);
        let boolean =
            |key: &str, default: bool| get(key).and_then(Value::as_bool).unwrap_or(default);
        let float = |key: &str, range: (f64, f64), default: f64| {
            get(key)
                .and_then(py_float)
                .map_or(default, |v| clamp_f64(v, range, default))
        };
        let clamped = |key: &str, range: (u32, u32), default: u32| {
            get(key)
                .and_then(|v| clamped_int(v, range))
                .unwrap_or(default)
        };
        let chosen = |key: &str, allowed: &[u32], default: u32| {
            get(key)
                .and_then(|v| int_choice(v, allowed))
                .unwrap_or(default)
        };
        Settings {
            engine: get("engine").and_then(enum_value).unwrap_or(d.engine),
            multiplier: chosen("multiplier", &MULTIPLIERS, d.multiplier),
            flow_quality: get("flow_quality")
                .and_then(enum_value)
                .unwrap_or(d.flow_quality),
            grid: chosen("grid", &GRIDS, d.grid),
            mixer: get("mixer").and_then(enum_value).unwrap_or(d.mixer),
            blur_amount: float("blur_amount", BLUR_RANGE, d.blur_amount),
            codec: get("codec").and_then(enum_value).unwrap_or(d.codec),
            qp: clamped("qp", QP_RANGE, d.qp),
            parallel_jobs: clamped("parallel_jobs", PARALLEL_RANGE, d.parallel_jobs),
            auto_mp4: boolean("auto_mp4", d.auto_mp4),
            keep_intermediate: boolean("keep_intermediate", d.keep_intermediate),
            output_same_as_source: boolean("output_same_as_source", d.output_same_as_source),
            output_directory: get("output_directory")
                .and_then(Value::as_str)
                .map_or(d.output_directory, str::to_owned),
            device_index: clamped("device_index", DEVICE_RANGE, d.device_index),
            low_priority: boolean("low_priority", d.low_priority),
            mode: get("mode").and_then(enum_value).unwrap_or(d.mode),
            max_samples: chosen("max_samples", &MAX_SAMPLES, d.max_samples),
            weighting: get("weighting").and_then(enum_value).unwrap_or(d.weighting),
            jitter: boolean("jitter", d.jitter),
            hud_protect: boolean("hud_protect", d.hud_protect),
            hud_sensitivity: float("hud_sensitivity", HUD_SENSITIVITY_RANGE, d.hud_sensitivity),
            ai_masking: boolean("ai_masking", d.ai_masking),
            artifact_guard: boolean("artifact_guard", d.artifact_guard),
            linear_light: boolean("linear_light", d.linear_light),
            output_fps: chosen("output_fps", &OUTPUT_FPS, d.output_fps),
            double_fps: boolean("double_fps", d.double_fps),
            merge_audio: boolean("merge_audio", d.merge_audio),
        }
    }

    /// The settings as a JSON object (the same shape [`from_json`](Self::from_json) reads).
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| Value::Object(Map::new()))
    }
}

impl<'de> Deserialize<'de> for Settings {
    /// Lenient: never fails for any JSON value (see [`Settings::from_json`]).
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(Settings::from_json(&value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_match_the_design() {
        let s = Settings::default();
        assert_eq!(s.engine, Engine::Fruc);
        assert_eq!((s.multiplier, s.grid, s.qp, s.parallel_jobs), (4, 4, 28, 1));
        assert_eq!(
            (s.flow_quality, s.mixer, s.codec),
            (FlowQuality::Fast, Mixer::Linear, Codec::H264)
        );
        assert_eq!(s.blur_amount, 1.0);
        assert!(s.auto_mp4 && !s.keep_intermediate && s.output_same_as_source && s.low_priority);
        assert_eq!(s.output_directory, "");
        assert_eq!(
            (s.mode, s.max_samples, s.weighting, s.hud_sensitivity),
            (Mode::Balanced, 32, Weighting::Box, 0.5)
        );
        assert!(s.jitter && s.hud_protect && s.artifact_guard && !s.linear_light);
        assert!(!s.ai_masking);
        assert_eq!(s.clone().validated(), s);
    }

    #[test]
    fn serde_round_trip_uses_lowercase_names() {
        let s = Settings {
            engine: Engine::Native,
            multiplier: 16,
            flow_quality: FlowQuality::Slow,
            grid: 1,
            mixer: Mixer::Hermite,
            blur_amount: 1.75,
            codec: Codec::Av1,
            qp: 33,
            parallel_jobs: 3,
            auto_mp4: false,
            keep_intermediate: true,
            output_same_as_source: false,
            output_directory: r"D:\Renders".into(),
            device_index: 2,
            low_priority: false,
            mode: Mode::Quality,
            max_samples: 64,
            weighting: Weighting::Gaussian,
            jitter: false,
            hud_protect: false,
            hud_sensitivity: 0.25,
            ai_masking: true,
            artifact_guard: false,
            linear_light: true,
            output_fps: 60,
            double_fps: true,
            merge_audio: true,
        };
        let text = serde_json::to_string(&s).unwrap();
        assert!(text.contains(r#""engine":"native""#), "{text}");
        assert!(text.contains(r#""flow_quality":"slow""#), "{text}");
        assert!(text.contains(r#""codec":"av1""#), "{text}");
        assert!(text.contains(r#""mode":"quality""#), "{text}");
        assert!(text.contains(r#""weighting":"gaussian""#), "{text}");
        let back: Settings = serde_json::from_str(&text).unwrap();
        assert_eq!(back, s);
        assert_eq!(Settings::from_json(&s.to_json()), s);
    }

    #[test]
    fn missing_and_unknown_keys() {
        let s: Settings = serde_json::from_value(json!({"qp": 30, "appearance": "Light"})).unwrap();
        assert_eq!(
            s,
            Settings {
                qp: 30,
                ..Settings::default()
            }
        );
        for not_object in [json!(null), json!([1, 2]), json!("x"), json!(3)] {
            assert_eq!(Settings::from_json(&not_object), Settings::default());
        }
    }

    #[test]
    fn bad_values_fall_back_and_numbers_clamp() {
        let s = Settings::from_json(&json!({
            "engine": "Native",          // wrong case -> default
            "multiplier": 5,             // not allowed -> default
            "grid": 2.0,                 // float, Python wants an int -> default
            "flow_quality": 1,           // wrong type -> default
            "mixer": "hermite",
            "codec": "hevc",
            "blur_amount": 9,            // clamped to 2.0
            "qp": "35",                  // Python float("35") -> 35
            "parallel_jobs": 0,          // clamped to 1
            "device_index": 99.9,        // clamped to 15
            "auto_mp4": 1,               // not a bool -> default
            "output_directory": 5,       // not a string -> ""
            "max_samples": 40,           // not allowed -> default
            "hud_sensitivity": -1,       // clamped to 0
            "weighting": "tent",
        }));
        let d = Settings::default();
        assert_eq!(s.engine, d.engine);
        assert_eq!(s.multiplier, 4);
        assert_eq!(s.grid, 4);
        assert_eq!(s.flow_quality, FlowQuality::Fast);
        assert_eq!(s.mixer, Mixer::Hermite);
        assert_eq!(s.codec, Codec::Hevc);
        assert_eq!(s.blur_amount, 2.0);
        assert_eq!(s.qp, 35);
        assert_eq!(s.parallel_jobs, 1);
        assert_eq!(s.device_index, 15);
        assert!(s.auto_mp4);
        assert_eq!(s.output_directory, "");
        assert_eq!(s.max_samples, 32);
        assert_eq!(s.hud_sensitivity, 0.0);
        assert_eq!(s.weighting, Weighting::Tent);

        // Python int() truncates after clamping; non-numeric strings give the default.
        let s =
            Settings::from_json(&json!({"qp": 20.9, "blur_amount": "abc", "parallel_jobs": true}));
        assert_eq!((s.qp, s.blur_amount, s.parallel_jobs), (20, 1.0, 1));
        let s = Settings::from_json(&json!({"blur_amount": "nan", "qp": "inf"}));
        assert_eq!((s.blur_amount, s.qp), (1.0, 28));
    }

    #[test]
    fn validated_repairs_in_memory_values() {
        let s = Settings {
            multiplier: 7,
            grid: 3,
            blur_amount: f64::NAN,
            qp: 99,
            parallel_jobs: 0,
            device_index: 40,
            max_samples: 8,
            hud_sensitivity: 4.0,
            ..Settings::default()
        }
        .validated();
        assert_eq!((s.multiplier, s.grid, s.blur_amount), (4, 4, 1.0));
        assert_eq!((s.qp, s.parallel_jobs, s.device_index), (40, 1, 15));
        assert_eq!((s.max_samples, s.hud_sensitivity), (32, 1.0));
        let low = Settings {
            blur_amount: 0.1,
            qp: 1,
            ..Settings::default()
        }
        .validated();
        assert_eq!((low.blur_amount, low.qp), (0.25, 18));
    }

    #[test]
    fn output_fps_is_one_of_the_offered_rates() {
        assert_eq!(Settings::default().output_fps, 0);
        for (v, want) in [
            (0, 0),
            (30, 30),
            (60, 60),
            (120, 120),
            (24, 0),
            (59, 0),
            (240, 0),
        ] {
            let s = Settings {
                output_fps: v,
                ..Settings::default()
            };
            assert_eq!(s.validated().output_fps, want, "{v}");
            assert_eq!(
                Settings::from_json(&json!({ "output_fps": v })).output_fps,
                want
            );
        }
        for bad in [
            json!(60.0),
            json!("60"),
            json!(true),
            json!(-60),
            json!(null),
        ] {
            assert_eq!(
                Settings::from_json(&json!({ "output_fps": bad })).output_fps,
                0
            );
        }
        // Files written before the setting existed.
        assert_eq!(Settings::from_json(&json!({"qp": 30})).output_fps, 0);
        assert!(Settings::default().to_json().get("output_fps").is_some());
    }

    #[test]
    fn av1_qp_is_mapped_to_the_quantiser_index() {
        for qp in 0..=51 {
            assert_eq!(Codec::H264.encoder_qp(qp), qp);
            assert_eq!(Codec::Hevc.encoder_qp(qp), qp);
        }
        // The measured equivalents (within 4) over the whole slider.
        for (qp, measured) in [
            (18, 41),
            (22, 72),
            (25, 98),
            (28, 119),
            (32, 147),
            (36, 176),
            (40, 206),
        ] {
            let got = Codec::Av1.encoder_qp(qp);
            assert!(
                got.abs_diff(measured) <= 4,
                "QP {qp}: {got}, measured {measured}"
            );
        }
        assert_eq!(Codec::Av1.encoder_qp(28), 117);
        assert_eq!(
            (Codec::Av1.encoder_qp(0), Codec::Av1.encoder_qp(51)),
            (1, 255)
        );
        let mut last = 0;
        for qp in QP_RANGE.0..=QP_RANGE.1 {
            let q = Codec::Av1.encoder_qp(qp);
            assert!(q > last, "not increasing at QP {qp}");
            last = q;
        }
    }
}
