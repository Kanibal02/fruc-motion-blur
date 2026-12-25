//! What the app and its Flow blur helper say to each other, one JSON object per line.
//!
//! App -> helper (stdin): a [`Request`], later possibly the line [`CANCEL`]. Closing stdin
//! means the same as `cancel`. Helper -> app (stdout): [`Message`]s.

use std::path::PathBuf;

use fmb_native as nat;
use serde::{Deserialize, Serialize};

pub(crate) const CANCEL: &str = "cancel";

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub(crate) enum Request {
    /// `attempt` counts from 0; the test hooks act on the first one only.
    Render { attempt: u32, params: Box<Params> },
    /// Can the engine run on this device (the `device_index` setting)?
    Support { device: u32 },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "lowercase")]
pub(crate) enum Message {
    Progress {
        done: u64,
        total: u64,
        fps: f64,
    },
    Log {
        line: String,
    },
    /// `stats` is absent for a support check.
    Done {
        stats: Option<Stats>,
    },
    Error {
        message: String,
    },
}

/// The part of [`nat::Stats`] the app reports.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stats {
    pub frames: u64,
    pub source_frames: u64,
    pub width: u32,
    pub height: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub out_fps_num: u32,
    pub out_fps_den: u32,
    pub seconds: f64,
    pub fps: f64,
}

impl From<&nat::Stats> for Stats {
    fn from(s: &nat::Stats) -> Self {
        Stats {
            frames: s.frames,
            source_frames: s.source_frames,
            width: s.width,
            height: s.height,
            out_width: s.out_width,
            out_height: s.out_height,
            out_fps_num: s.out_fps_num,
            out_fps_den: s.out_fps_den,
            seconds: s.seconds,
            fps: s.fps,
        }
    }
}

/// [`nat::NativeParams`] on the wire.
#[derive(Serialize, Deserialize)]
pub(crate) struct Params(#[serde(with = "ParamsDef")] pub nat::NativeParams);

/// Mirror of [`nat::NativeParams`] (serde's "remote" derive, so the engine needs no serde).
/// A field added to the engine does not compile until it is listed here.
#[derive(Serialize, Deserialize)]
#[serde(remote = "nat::NativeParams")]
struct ParamsDef {
    #[serde(with = "wire_path")]
    input: PathBuf,
    #[serde(with = "wire_path")]
    output: PathBuf,
    #[serde(with = "wire_path")]
    ffmpeg: PathBuf,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    start: Option<f64>,
    duration: Option<f64>,
    #[serde(with = "CodecDef")]
    codec: nat::Codec,
    qp: u32,
    preset: String,
    device_index: Option<usize>,
    hwdec: bool,
    #[serde(with = "FlowQualityDef")]
    flow_quality: nat::FlowQuality,
    grid: u32,
    temporal_hints: bool,
    max_samples: u32,
    shutter: f32,
    sample_spacing: f32,
    #[serde(with = "WeightingDef")]
    weighting: nat::Weighting,
    jitter: bool,
    hud_protect: bool,
    hud_sensitivity: f32,
    ai_masking: bool,
    artifact_guard: bool,
    linear_light: bool,
    #[serde(with = "ModeDef")]
    mode: nat::Mode,
    // Debug output and a probe made by the caller: the app uses neither.
    #[serde(skip, default = "no_debug_view")]
    debug_view: nat::DebugView,
    #[serde(skip)]
    dump_frames: Vec<u64>,
    #[serde(skip)]
    dump_dir: Option<PathBuf>,
    output_fps: u32,
    double_rate: bool,
    merge_audio: bool,
    low_priority: bool,
    retry_device_lost: bool,
    #[serde(skip)]
    probe: Option<nat::io::ProbeInfo>,
}

fn no_debug_view() -> nat::DebugView {
    nat::DebugView::None
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "nat::Codec")]
enum CodecDef {
    H264,
    Hevc,
    Av1,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "nat::FlowQuality")]
enum FlowQualityDef {
    Fast,
    Medium,
    Slow,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "nat::Mode")]
enum ModeDef {
    Speed,
    Balanced,
    Quality,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "nat::Weighting")]
enum WeightingDef {
    Box,
    Tent,
    Gaussian,
}

/// Paths as text; a Windows file name that is not valid Unicode goes as its UTF-16 units.
mod wire_path {
    use std::path::{Path, PathBuf};

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(untagged)]
    enum Wire {
        Text(String),
        Wide(Vec<u16>),
    }

    pub(super) fn serialize<S: Serializer>(path: &Path, s: S) -> Result<S::Ok, S::Error> {
        match path.to_str() {
            Some(text) => Wire::Text(text.to_owned()),
            #[cfg(windows)]
            None => {
                use std::os::windows::ffi::OsStrExt;
                Wire::Wide(path.as_os_str().encode_wide().collect())
            }
            #[cfg(not(windows))]
            None => return Err(serde::ser::Error::custom("the path is not valid Unicode")),
        }
        .serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<PathBuf, D::Error> {
        match Wire::deserialize(d)? {
            Wire::Text(text) => Ok(text.into()),
            #[cfg(windows)]
            Wire::Wide(units) => {
                use std::os::windows::ffi::OsStringExt;
                Ok(std::ffi::OsString::from_wide(&units).into())
            }
            #[cfg(not(windows))]
            Wire::Wide(_) => Err(serde::de::Error::custom("a Windows path")),
        }
    }
}

/// `value` as one line, newline included.
pub(crate) fn line<T: Serialize>(value: &T) -> Result<String, String> {
    let mut s = serde_json::to_string(value).map_err(|e| e.to_string())?;
    s.push('\n');
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_survive_the_wire() {
        let mut p = nat::NativeParams::new(
            "C:\\clips\\üñí – 動画 \"x\"\n.mp4".into(),
            "out.ts".into(),
            "ffmpeg".into(),
        );
        p.codec = nat::Codec::Av1;
        p.weighting = nat::Weighting::Tent;
        p.flow_quality = nat::FlowQuality::Slow;
        p.shutter = 0.3;
        p.hud_sensitivity = 0.7;
        p.ai_masking = true;
        p.start = Some(1.25);
        p.device_index = Some(2);
        p.low_priority = true;
        p.output_fps = 60;
        p.double_rate = true;
        p.merge_audio = true;
        (p.fps_num, p.fps_den) = (120_000, 1001);
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            // an unpaired surrogate
            p.input = std::ffi::OsString::from_wide(&[0x43, 0xD800, 0x2E, 0x74]).into();
        }
        let want = format!("{p:?}");
        let text = line(&Request::Render {
            attempt: 2,
            params: Box::new(Params(p)),
        })
        .unwrap();
        assert_eq!(text.matches('\n').count(), 1);
        match serde_json::from_str(&text).unwrap() {
            Request::Render { attempt, params } => {
                assert_eq!(attempt, 2);
                assert_eq!(format!("{:?}", params.0), want);
            }
            Request::Support { .. } => panic!("wrong request"),
        }
    }

    #[test]
    fn messages_are_single_lines() {
        let all = [
            Message::Progress {
                done: 3,
                total: 9,
                fps: 12.5,
            },
            Message::Log {
                line: "two\nlines".into(),
            },
            Message::Done { stats: None },
            Message::Done {
                stats: Some(Stats {
                    frames: 7,
                    ..Stats::default()
                }),
            },
            Message::Error {
                message: "boom".into(),
            },
        ];
        for m in all {
            let text = line(&m).unwrap();
            assert_eq!(text.matches('\n').count(), 1, "{text}");
            assert_eq!(serde_json::from_str::<Message>(&text).unwrap(), m);
        }
    }
}
