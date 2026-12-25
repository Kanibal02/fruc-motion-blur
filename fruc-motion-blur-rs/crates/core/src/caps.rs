//! What the installed ffmpeg and GPU can do (the Python `detect_capabilities`).

use std::path::Path;
use std::time::Duration;

use crate::settings::{Codec, Mixer};
use crate::tools;

/// Result of the capability tests for one Vulkan device.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Capabilities {
    /// First line of `ffmpeg -version` ("ffmpeg version ..."), `"Unknown"` if missing.
    pub version: String,
    pub fruc_vulkan: bool,
    pub libplacebo: bool,
    pub vulkan_device: bool,
    /// Codecs whose Classic encoder ([`Codec::classic_encoder`]) passed the fruc pipeline
    /// test.
    pub codecs: Vec<Codec>,
    /// libplacebo frame mixers that passed a test.
    pub mixers: Vec<Mixer>,
    /// Codecs whose NVENC encoder passed a test encode (used by the native engine).
    pub nvenc: Vec<Codec>,
}

impl Capabilities {
    /// Names of what the Classic engine lacks, in the Python order and wording (except
    /// "video encoder": Python said "Vulkan video encoder", but Classic AV1 uses NVENC).
    pub fn missing(&self) -> Vec<&'static str> {
        // `codecs` only holds encoders that passed the pipeline test, so an empty list is
        // both "no encoder" and "no pipeline", exactly as in Python.
        let checks = [
            ("fruc_vulkan filter", self.fruc_vulkan),
            ("libplacebo filter", self.libplacebo),
            ("video encoder", !self.codecs.is_empty()),
            ("Vulkan device", self.vulkan_device),
            ("Vulkan FRUC/encode pipeline", !self.codecs.is_empty()),
        ];
        checks
            .into_iter()
            .filter(|(_, ok)| !ok)
            .map(|(name, _)| name)
            .collect()
    }

    /// True when the Classic engine can run.
    pub fn ready(&self) -> bool {
        self.missing().is_empty() && !self.mixers.is_empty()
    }
}

/// Runs the independent ffmpeg capability tests (in parallel) for `device_index`.
pub fn detect_capabilities(device_index: u32) -> Capabilities {
    detect_capabilities_with(crate::tools::ffmpeg_path(), device_index)
}

/// Output of `ffmpeg -hide_banner <args>`: stdout, a newline, stderr (Python `_tool_text`).
/// A process that cannot start or times out gives an empty text.
fn tool_text(ffmpeg: &Path, args: &[&str]) -> String {
    let mut cmd = tools::command(ffmpeg, false);
    cmd.arg("-hide_banner").args(args);
    match tools::run_with_timeout(&cmd, Duration::from_secs(20), "ffmpeg") {
        Ok(out) => format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(_) => String::new(),
    }
}

/// True when the command exits with code 0 within `timeout`.
fn succeeds(ffmpeg: &Path, args: &[String], timeout: u64) -> bool {
    run(ffmpeg, args, timeout).0
}

/// (exit code 0 within `timeout`, stderr); a process that cannot start or times out gives
/// (false, "").
fn run(ffmpeg: &Path, args: &[String], timeout: u64) -> (bool, String) {
    let mut cmd = tools::command(ffmpeg, false);
    cmd.args(args);
    match tools::run_with_timeout(&cmd, Duration::from_secs(timeout), "ffmpeg") {
        Ok(out) => (
            out.status.success(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ),
        Err(_) => (false, String::new()),
    }
}

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|a| (*a).to_string()).collect()
}

/// Python `_validate_vulkan`: a tiny Vulkan job, optionally through a libplacebo mixer.
fn validate_vulkan(ffmpeg: &Path, device_index: u32, mixer: Option<Mixer>) -> bool {
    let mut args = strings(&["-hide_banner", "-loglevel", "error", "-init_hw_device"]);
    args.push(format!("vulkan=vk:{device_index}"));
    args.extend(strings(&[
        "-filter_hw_device",
        "vk",
        "-f",
        "lavfi",
        "-i",
        "color=size=64x64:rate=60:duration=0.05",
    ]));
    if let Some(mixer) = mixer {
        args.push("-vf".into());
        args.push(format!(
            "format=nv12,hwupload,libplacebo=fps=60:frame_mixer={}",
            mixer.key()
        ));
    }
    args.extend(strings(&["-f", "null", "-"]));
    succeeds(ffmpeg, &args, 15)
}

/// Python `_validate_pipeline`: decode-free fruc_vulkan + libplacebo + the Classic encoder
/// of `codec` (for AV1 after `hwdownload,format=nv12` into av1_nvenc, `RULE_AV1_NVENC`; that
/// test opens an NVENC session, so it is retried like [`validate_nvenc`] while the sessions
/// are busy).
fn validate_pipeline(ffmpeg: &Path, device_index: u32, mixer: Mixer, codec: Codec) -> bool {
    let mut args = strings(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-init_hw_device",
    ]);
    args.push(format!("vulkan=vk:{device_index}"));
    args.extend(strings(&[
        "-filter_hw_device",
        "vk",
        "-f",
        "lavfi",
        "-i",
        "color=size=320x180:rate=30:duration=0.05",
        "-vf",
    ]));
    let mut graph = format!(
        "format=nv12,hwupload,fruc_vulkan=fps=source_fps*2:perf=fast:grid=4,libplacebo=fps=30:frame_mixer={}",
        mixer.key()
    );
    if codec.classic_downloads() {
        graph.push(',');
        graph.push_str(crate::command::AV1_DOWNLOAD);
    }
    args.push(graph);
    args.extend(strings(&[
        "-c:v",
        codec.classic_encoder(),
        "-qp",
        "34",
        "-f",
        "null",
        "-",
    ]));
    if codec.classic_downloads() {
        retry_when_busy(|| run(ffmpeg, &args, 20), &NVENC_BUSY_RETRIES)
    } else {
        succeeds(ffmpeg, &args, 20)
    }
}

/// NVENC encoder of each codec (used by the native engine's final encode).
fn nvenc_encoder(codec: Codec) -> &'static str {
    codec.nvenc_encoder()
}

/// Waits before the retries of an NVENC test that found the encoder sessions busy (the
/// compressor's detection: other programs holding sessions make a test fail for a moment).
const NVENC_BUSY_RETRIES: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(3)];

/// True when ffmpeg's stderr says the NVENC session limit was hit (driver text:
/// "OpenEncodeSessionEx failed: incompatible client key (21)").
fn nvenc_busy(stderr: &str) -> bool {
    stderr.contains("OpenEncodeSessionEx failed") || stderr.contains("incompatible client key")
}

/// Runs `attempt` (exit success, stderr) and retries it after 1 s and 3 s while it fails
/// because the encoder sessions are busy.
fn retry_when_busy(mut attempt: impl FnMut() -> (bool, String), waits: &[Duration]) -> bool {
    let mut waits = waits.iter();
    loop {
        let (ok, stderr) = attempt();
        if ok {
            return true;
        }
        match waits.next() {
            Some(wait) if nvenc_busy(&stderr) => std::thread::sleep(*wait),
            _ => return false,
        }
    }
}

/// A 0.2 s test encode with one NVENC encoder, retried while the sessions are busy.
fn validate_nvenc(ffmpeg: &Path, encoder: &str) -> bool {
    let args = strings(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "color=black:s=320x240:r=30:d=0.2",
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]);
    retry_when_busy(|| run(ffmpeg, &args, 20), &NVENC_BUSY_RETRIES)
}

/// [`detect_capabilities`] with an explicit ffmpeg. The Python app ran these tests one after
/// another; here every test that does not need another's result runs at the same time
/// (the mixer tests run speculatively and only count when the device test passed, which is
/// the Python result), then the pipeline tests run in parallel with the first mixer.
pub fn detect_capabilities_with(ffmpeg: &Path, device_index: u32) -> Capabilities {
    std::thread::scope(|scope| {
        let version = scope.spawn(|| tool_text(ffmpeg, &["-version"]));
        let filters = scope.spawn(|| tool_text(ffmpeg, &["-filters"]));
        let encoders = scope.spawn(|| tool_text(ffmpeg, &["-encoders"]));
        let vulkan = scope.spawn(|| validate_vulkan(ffmpeg, device_index, None));
        let mixer_tests: Vec<_> = Mixer::ALL
            .into_iter()
            .map(|m| {
                (
                    m,
                    scope.spawn(move || validate_vulkan(ffmpeg, device_index, Some(m))),
                )
            })
            .collect();
        // One NVENC test at a time, so the tests do not take each other's sessions.
        let nvenc_tests = scope.spawn(move || {
            Codec::ALL
                .into_iter()
                .filter(|c| validate_nvenc(ffmpeg, nvenc_encoder(*c)))
                .collect::<Vec<Codec>>()
        });

        let version_text = version.join().unwrap_or_default();
        let filters = filters.join().unwrap_or_default();
        let encoders = encoders.join().unwrap_or_default();
        let vulkan_device = vulkan.join().unwrap_or(false);
        let version = version_text
            .lines()
            .find(|l| l.starts_with("ffmpeg version"))
            .map_or_else(|| "Unknown".to_string(), |l| l.trim().to_string());
        let fruc_vulkan = filters.contains(" fruc_vulkan ");
        let libplacebo = filters.contains(" libplacebo ");
        let mixers: Vec<Mixer> = mixer_tests
            .into_iter()
            .filter_map(|(m, t)| {
                let ok = t.join().unwrap_or(false);
                (libplacebo && vulkan_device && ok).then_some(m)
            })
            .collect();
        let listed = |encoder: &str| encoders.contains(&format!(" {encoder} "));
        let codecs: Vec<Codec> = match mixers.first() {
            Some(&mixer) if fruc_vulkan && libplacebo && vulkan_device => {
                let tests: Vec<_> = Codec::ALL
                    .into_iter()
                    .filter(|c| listed(c.classic_encoder()))
                    .map(|c| {
                        (
                            c,
                            scope.spawn(move || validate_pipeline(ffmpeg, device_index, mixer, c)),
                        )
                    })
                    .collect();
                tests
                    .into_iter()
                    .filter_map(|(c, t)| t.join().unwrap_or(false).then_some(c))
                    .collect()
            }
            _ => Vec::new(),
        };
        let nvenc: Vec<Codec> = nvenc_tests
            .join()
            .unwrap_or_default()
            .into_iter()
            .filter(|c| listed(nvenc_encoder(*c)))
            .collect();
        Capabilities {
            version,
            fruc_vulkan,
            libplacebo,
            vulkan_device,
            codecs,
            mixers,
            nvenc,
        }
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn busy_nvenc_tests_are_retried() {
        let busy = "OpenEncodeSessionEx failed: incompatible client key (21)";
        let no_wait = [std::time::Duration::ZERO; 2];
        // Busy twice, then free: passes on the third attempt.
        let mut n = 0;
        assert!(super::retry_when_busy(
            || {
                n += 1;
                (n == 3, if n < 3 { busy.into() } else { String::new() })
            },
            &no_wait
        ));
        assert_eq!(n, 3);
        // Busy every time: three attempts, then it fails.
        let mut n = 0;
        assert!(!super::retry_when_busy(
            || {
                n += 1;
                (false, busy.into())
            },
            &no_wait
        ));
        assert_eq!(n, 3);
        // Any other failure is not retried.
        let mut n = 0;
        assert!(!super::retry_when_busy(
            || {
                n += 1;
                (false, "Unknown encoder 'av1_nvenc'".into())
            },
            &no_wait
        ));
        assert_eq!(n, 1);
    }

    use super::*;

    #[test]
    fn missing_and_ready() {
        let none = Capabilities::default();
        assert_eq!(none.missing().len(), 5);
        assert!(!none.ready());
        let all = Capabilities {
            version: "ffmpeg version x".into(),
            fruc_vulkan: true,
            libplacebo: true,
            vulkan_device: true,
            codecs: vec![Codec::H264],
            mixers: vec![Mixer::Linear],
            nvenc: vec![],
        };
        assert!(all.missing().is_empty());
        assert!(all.ready());
        assert!(
            !Capabilities {
                mixers: vec![],
                ..all
            }
            .ready()
        );
    }

    #[test]
    fn missing_ffmpeg_reports_nothing_available() {
        let caps = detect_capabilities_with(Path::new(r"C:\no\such\dir\ffmpeg.exe"), 0);
        assert_eq!(caps.version, "Unknown");
        assert_eq!(caps.missing().len(), 5);
        assert!(caps.nvenc.is_empty() && caps.mixers.is_empty());
    }
}
