//! Command line of `fmb` (docs/DESIGN.md section 5) and its mapping onto engine [`Settings`].

use std::path::PathBuf;

use clap::Parser;
use clap::builder::{PossibleValuesParser, TypedValueParser};
use fmb_core::{
    BLUR_RANGE, Codec, Config, DEVICE_RANGE, Engine, FlowQuality, GRIDS, HUD_SENSITIVITY_RANGE,
    MAX_SAMPLES, MULTIPLIERS, Mixer, Mode, OUTPUT_FPS, PARALLEL_RANGE, QP_RANGE, Settings,
    Weighting,
};

const BLUR: &str = "blur";
const FLOW: &str = "optical flow";
const NATIVE: &str = "flow-blur engine";
const ENCODER: &str = "encoder";
const PART: &str = "Only a part of the clip";
const OUTPUT: &str = "output";
const RUN: &str = "run";

/// Every setting is an `Option` (or a flag) so that only what the user typed overrides the
/// starting point: [`Settings::default`], or the saved settings with `--use-config`.
#[derive(Debug, Parser)]
#[command(
    name = "fmb",
    bin_name = "fmb",
    version,
    about = "Add motion blur to gameplay recordings (FRUC Motion Blur).",
    after_help = "Exit codes: 0 every file succeeded, 1 a file failed or an input was not found, \
                  2 usage error or nothing to do, 130 cancelled with Ctrl+C."
)]
pub struct Cli {
    /// video files or folders (folders are not searched recursively; earlier outputs of this
    /// program in them are skipped)
    #[arg(value_name = "INPUT", required_unless_present = "caps")]
    pub inputs: Vec<PathBuf>,

    /// fruc = Classic (ffmpeg fruc_vulkan + libplacebo), native = Flow blur [default: fruc]
    #[arg(long, help_heading = BLUR, value_parser = choice(&Engine::ALL, Engine::key))]
    pub engine: Option<Engine>,
    /// Classic: interpolated frames per source frame: 2, 3, 4, 6, 8, 12, 16 [default: 4]
    #[arg(short = 'm', long, help_heading = BLUR, value_parser = one_of(&MULTIPLIERS))]
    pub multiplier: Option<u32>,
    /// Classic: frame mixer [default: linear]
    #[arg(long, help_heading = BLUR, value_parser = choice(&Mixer::ALL, Mixer::key))]
    pub mixer: Option<Mixer>,
    /// shutter length, 0.25 to 2.0 [default: 1.0]
    #[arg(long, help_heading = BLUR, value_parser = float_in(BLUR_RANGE))]
    pub blur: Option<f64>,
    /// output frame rate 30, 60 or 120 for faster sources (never raised; Flow blur only by a
    /// whole factor, e.g. 120 -> 60, otherwise it keeps the source rate); 0 = same as the
    /// source [default: 0]
    #[arg(long, help_heading = BLUR, value_name = "FPS", value_parser = one_of(&OUTPUT_FPS))]
    pub fps: Option<u32>,

    /// optical-flow quality [default: fast]
    #[arg(long, help_heading = FLOW, value_parser = choice(&FlowQuality::ALL, FlowQuality::key))]
    pub quality: Option<FlowQuality>,
    /// optical-flow grid: 1 (finest detail), 2 or 4 (faster/coarser) [default: 4]
    #[arg(long, help_heading = FLOW, value_parser = one_of(&GRIDS))]
    pub grid: Option<u32>,
    /// GPU, 0 to 15. Classic: the Vulkan device index (0 = the first device). Flow blur: 0 =
    /// pick the first capable NVIDIA device automatically, 1 to 15 = force that Vulkan device
    /// [default: 0]
    #[arg(long, help_heading = FLOW, value_parser = int_in(DEVICE_RANGE))]
    pub device: Option<u32>,

    /// speed = about a third faster, a little rougher; quality = 3 to 5 times slower, with far
    /// fewer artifacts next to fast motion [default: balanced]
    #[arg(long, help_heading = NATIVE, value_parser = choice(&Mode::ALL, Mode::key))]
    pub mode: Option<Mode>,
    /// samples per output frame: 16, 24, 32, 48 or 64 [default: 32]
    #[arg(long, help_heading = NATIVE, value_parser = one_of(&MAX_SAMPLES))]
    pub samples: Option<u32>,
    /// sample weighting [default: box]
    #[arg(long, help_heading = NATIVE, value_parser = choice(&Weighting::ALL, Weighting::key))]
    pub weighting: Option<Weighting>,
    /// do not dither the sample positions
    #[arg(long, help_heading = NATIVE)]
    pub no_jitter: bool,
    /// do not keep the HUD and overlays sharp
    #[arg(long, help_heading = NATIVE)]
    pub no_hud_protect: bool,
    /// HUD detection sensitivity, 0.0 to 1.0 [default: 0.5]
    #[arg(long, help_heading = NATIVE, value_parser = float_in(HUD_SENSITIVITY_RANGE))]
    pub hud_sensitivity: Option<f64>,
    /// EXPERIMENTAL: a small neural network finds the HUD (about half as fast)
    #[arg(long, help_heading = NATIVE)]
    pub ai_masking: bool,
    /// twice the frame rate, 60 -> 120 fps: RIFE, a neural network, makes the frames in between
    /// (up to --fps, 120 without it)
    #[arg(long, help_heading = NATIVE)]
    pub double_fps: bool,
    /// mix all audio tracks of a clip (game, voice) into one instead of keeping them apart
    #[arg(long)]
    pub merge_audio: bool,
    /// do not soften unreliable motion
    #[arg(long, help_heading = NATIVE)]
    pub no_artifact_guard: bool,
    /// blend in linear light
    #[arg(long, help_heading = NATIVE)]
    pub linear_light: bool,

    /// render only the first SECONDS of each clip ("30", "0:30")
    #[arg(long, value_name = "TIME", help_heading = PART, value_parser = time, conflicts_with_all = ["last", "from", "to"])]
    pub first: Option<f64>,
    /// render only the last SECONDS of each clip
    #[arg(long, value_name = "TIME", help_heading = PART, value_parser = time, conflicts_with_all = ["from", "to"])]
    pub last: Option<f64>,
    /// render only from this time on ("31", "0:31", "1:02:03.5")
    #[arg(long, value_name = "TIME", help_heading = PART, value_parser = time)]
    pub from: Option<f64>,
    /// render only up to this time
    #[arg(long, value_name = "TIME", help_heading = PART, value_parser = time)]
    pub to: Option<f64>,

    /// output codec [default: h264]
    #[arg(long, help_heading = ENCODER, value_parser = choice(&Codec::ALL, Codec::key))]
    pub codec: Option<Codec>,
    /// constant quantiser, 18 (higher quality) to 40 [default: 28]
    #[arg(long, help_heading = ENCODER, value_parser = int_in(QP_RANGE))]
    pub qp: Option<u32>,

    /// output folder [default: next to each source]
    #[arg(short = 'o', long, help_heading = OUTPUT, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,
    /// keep the .ts / .mkv file instead of remuxing to MP4
    #[arg(long, help_heading = OUTPUT)]
    pub no_mp4: bool,
    /// keep the .ts / .mkv intermediate next to the MP4
    #[arg(long, help_heading = OUTPUT)]
    pub keep_intermediate: bool,

    /// parallel renders, 1 to 4 [default: 1]
    #[arg(short = 'j', long, help_heading = RUN, value_parser = int_in(PARALLEL_RANGE))]
    pub jobs: Option<u32>,
    /// run ffmpeg at normal instead of below-normal priority
    #[arg(long, help_heading = RUN)]
    pub normal_priority: bool,
    /// start from the settings saved by the app instead of the defaults
    #[arg(long, help_heading = RUN)]
    pub use_config: bool,
    /// only print the commands that would run
    #[arg(long, help_heading = RUN)]
    pub dry_run: bool,
    /// print what this ffmpeg and GPU can do, then exit
    #[arg(long, help_heading = RUN)]
    pub caps: bool,
}

/// A clap parser accepting exactly the settings.json strings of a settings enum.
fn choice<T: Copy + Send + Sync + 'static>(
    all: &'static [T],
    key: fn(T) -> &'static str,
) -> impl TypedValueParser<Value = T> {
    PossibleValuesParser::new(all.iter().map(|v| key(*v))).try_map(move |text| {
        all.iter()
            .copied()
            .find(|v| key(*v) == text)
            .ok_or_else(|| format!("unknown value {text:?}"))
    })
}

/// One of a fixed set of integers.
fn one_of(allowed: &'static [u32]) -> impl Fn(&str) -> Result<u32, String> + Clone {
    move |text| {
        text.trim()
            .parse::<u32>()
            .ok()
            .filter(|v| allowed.contains(v))
            .ok_or_else(|| {
                let list: Vec<String> = allowed.iter().map(u32::to_string).collect();
                format!("must be one of {}", list.join(", "))
            })
    }
}

fn int_in((low, high): (u32, u32)) -> impl Fn(&str) -> Result<u32, String> + Clone {
    move |text| {
        let v: u32 = text
            .trim()
            .parse()
            .map_err(|_| format!("{text:?} is not a whole number"))?;
        if (low..=high).contains(&v) {
            Ok(v)
        } else {
            Err(format!("must be from {low} to {high}"))
        }
    }
}

fn float_in((low, high): (f64, f64)) -> impl Fn(&str) -> Result<f64, String> + Clone {
    move |text| {
        let v: f64 = text
            .trim()
            .parse()
            .map_err(|_| format!("{text:?} is not a number"))?;
        if v.is_finite() && (low..=high).contains(&v) {
            Ok(v)
        } else {
            Err(format!("must be from {low} to {high}"))
        }
    }
}

/// What `--first`, `--last`, `--from` and `--to` take.
fn time(text: &str) -> Result<f64, String> {
    fmb_core::parse_time(text)
        .filter(|s| *s >= 0.0)
        .ok_or_else(|| "a time like 30, 0:30 or 1:02:03.5".into())
}

impl Cli {
    /// The part of every clip to render.
    pub fn part(&self) -> fmb_core::Part {
        use fmb_core::Part;
        match (self.first, self.last, self.from, self.to) {
            (Some(s), ..) => Part::First(s),
            (_, Some(s), ..) => Part::Last(s),
            (_, _, None, None) => Part::Whole,
            (_, _, from, to) => Part::Between(from.unwrap_or(0.0), to.unwrap_or(f64::MAX)),
        }
    }

    /// The settings to render with: the starting point plus the options given, validated.
    pub fn settings(&self) -> Settings {
        let base = if self.use_config {
            Config::load().settings
        } else {
            Settings::default()
        };
        self.apply(base)
    }

    /// `base` with the options the user passed on top.
    pub fn apply(&self, mut s: Settings) -> Settings {
        macro_rules! copy {
            ($($opt:ident => $field:ident),+ $(,)?) => {
                $(if let Some(v) = self.$opt {
                    s.$field = v;
                })+
            };
        }
        copy!(
            engine => engine,
            multiplier => multiplier,
            mixer => mixer,
            blur => blur_amount,
            fps => output_fps,
            quality => flow_quality,
            grid => grid,
            device => device_index,
            mode => mode,
            samples => max_samples,
            weighting => weighting,
            hud_sensitivity => hud_sensitivity,
            codec => codec,
            qp => qp,
            jobs => parallel_jobs,
        );
        if self.no_jitter {
            s.jitter = false;
        }
        if self.ai_masking {
            s.ai_masking = true;
        }
        if self.double_fps {
            s.double_fps = true;
        }
        if self.merge_audio {
            s.merge_audio = true;
        }
        if self.no_hud_protect {
            s.hud_protect = false;
        }
        if self.no_artifact_guard {
            s.artifact_guard = false;
        }
        if self.linear_light {
            s.linear_light = true;
        }
        if let Some(dir) = &self.out_dir {
            s.output_same_as_source = false;
            // ffmpeg gets absolute paths, so a relative folder means "from here".
            let dir = std::path::absolute(dir).unwrap_or_else(|_| dir.clone());
            s.output_directory = dir.to_string_lossy().into_owned();
        }
        if self.no_mp4 {
            s.auto_mp4 = false;
        }
        if self.keep_intermediate {
            s.keep_intermediate = true;
        }
        if self.normal_priority {
            s.low_priority = false;
        }
        s.validated()
    }
}

/// Number of worker threads for `files` inputs.
pub fn workers(settings: &Settings, files: usize) -> usize {
    usize::try_from(settings.parallel_jobs.max(1))
        .unwrap_or(1)
        .min(files.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn parse(args: &[&str]) -> Cli {
        let mut argv = vec!["fmb"];
        argv.extend_from_slice(args);
        match Cli::try_parse_from(argv) {
            Ok(cli) => cli,
            Err(e) => panic!("parse failed: {e}"),
        }
    }

    #[test]
    fn a_part_of_the_clip() {
        use fmb_core::Part;
        assert_eq!(parse(&["a"]).part(), Part::Whole);
        assert_eq!(parse(&["a", "--last", "30"]).part(), Part::Last(30.0));
        assert_eq!(parse(&["a", "--first", "0:20"]).part(), Part::First(20.0));
        let p = parse(&["a", "--from", "0:31", "--to", "0:52"]).part();
        assert_eq!(p, Part::Between(31.0, 52.0));
        let p = parse(&["a", "--from", "2:30"]).part();
        assert_eq!(p.cut(180.0).map(|c| (c.start, c.end)), Some((150.0, 180.0)));
        for bad in [
            &["a", "--last", "x"][..],
            &["a", "--last", "3", "--to", "5"],
        ] {
            let all = std::iter::once("fmb").chain(bad.iter().copied());
            assert!(Cli::try_parse_from(all).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn clap_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn no_options_means_engine_defaults() {
        let cli = parse(&["a.mp4"]);
        assert_eq!(cli.apply(Settings::default()), Settings::default());
        assert_eq!(cli.inputs, vec![PathBuf::from("a.mp4")]);
        assert!(!cli.dry_run && !cli.caps && !cli.use_config);
    }

    #[test]
    fn every_option() {
        let cli = parse(&[
            "a.mp4",
            "b dir",
            "--engine",
            "native",
            "-m",
            "8",
            "--mixer",
            "hermite",
            "--blur",
            "1.5",
            "--fps",
            "60",
            "--quality",
            "slow",
            "--grid",
            "2",
            "--device",
            "1",
            "--mode",
            "quality",
            "--samples",
            "64",
            "--weighting",
            "gaussian",
            "--no-jitter",
            "--no-hud-protect",
            "--hud-sensitivity",
            "0.25",
            "--ai-masking",
            "--no-artifact-guard",
            "--linear-light",
            "--codec",
            "hevc",
            "--qp",
            "20",
            "-o",
            "out dir",
            "--no-mp4",
            "--keep-intermediate",
            "-j",
            "3",
            "--normal-priority",
        ]);
        let s = cli.apply(Settings::default());
        let out = std::path::absolute("out dir").unwrap();
        let expected = Settings {
            engine: Engine::Native,
            multiplier: 8,
            mixer: Mixer::Hermite,
            blur_amount: 1.5,
            flow_quality: FlowQuality::Slow,
            grid: 2,
            device_index: 1,
            mode: Mode::Quality,
            max_samples: 64,
            weighting: Weighting::Gaussian,
            jitter: false,
            hud_protect: false,
            hud_sensitivity: 0.25,
            ai_masking: true,
            artifact_guard: false,
            linear_light: true,
            codec: Codec::Hevc,
            qp: 20,
            output_same_as_source: false,
            output_directory: out.to_string_lossy().into_owned(),
            auto_mp4: false,
            keep_intermediate: true,
            parallel_jobs: 3,
            low_priority: false,
            output_fps: 60,
            double_fps: false,
            merge_audio: false,
        };
        assert_eq!(s, expected);
        assert_eq!(workers(&s, 2), 2);
        assert_eq!(workers(&s, 10), 3);
    }

    #[test]
    fn options_override_a_saved_base() {
        let base = Settings {
            multiplier: 16,
            qp: 35,
            ..Settings::default()
        };
        let s = parse(&["a", "--qp", "19"]).apply(base);
        assert_eq!((s.multiplier, s.qp), (16, 19));
    }

    #[test]
    fn caps_needs_no_input() {
        let cli = parse(&["--caps"]);
        assert!(cli.caps && cli.inputs.is_empty());
    }

    #[test]
    fn usage_errors() {
        let bad: &[&[&str]] = &[
            &[],
            &["a", "-m", "5"],
            &["a", "--grid", "3"],
            &["a", "--qp", "17"],
            &["a", "--qp", "41"],
            &["a", "--qp", "2.5"],
            &["a", "--blur", "0.1"],
            &["a", "--blur", "NaN"],
            &["a", "--codec", "vp9"],
            &["a", "--engine", "classic"],
            &["a", "-j", "0"],
            &["a", "-j", "5"],
            &["a", "--device", "16"],
            &["a", "--samples", "8"],
            &["a", "--fps", "50"],
            &["a", "--fps", "60.0"],
            &["a", "--ss", "1"],
            &["a", "--bogus"],
        ];
        for args in bad {
            let mut argv = vec!["fmb"];
            argv.extend_from_slice(args);
            let err = Cli::try_parse_from(&argv).err();
            assert_eq!(err.map(|e| e.exit_code()), Some(2), "{args:?}");
        }
    }
}
