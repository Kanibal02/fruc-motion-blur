//! FRUC Motion Blur engine: settings, config, probing, capability detection, ffmpeg command
//! lines and the one-job runner. No UI dependencies: used by the desktop app, the queue and
//! the CLI. See `docs/DESIGN.md` section 3 for the contract.

mod caps;
mod command;
mod config;
mod error;
mod fmt;
mod job;
mod probe;
mod py;
mod rational;
mod settings;
mod tools;

pub use caps::{Capabilities, detect_capabilities, detect_capabilities_with};
pub use command::{
    DEINTERLACE, build_remux_command, build_remux_command_for, build_render_command,
    classic_notices, classic_support_error, classic_support_fix, command_text, filter_chain,
    flow_rate_notices, fps_filename_text, input_notices, merge_audio_graph, output_paths,
    output_rate, output_rate_note, output_rate_text, plan_output_paths, vulkan_decodes,
};
pub use config::{APP_NAME, CONFIG_VERSION, Config, config_dir, config_path, log_dir};
pub use error::{Error, Result};
pub use fmt::{fmt_dur, fmt_size, format_time, parse_time, time_text};
pub use job::{
    CancelToken, Event, JobRequest, JobResult, LogLevel, NativeJob, NativeRenderer, Outcome,
    Progress, Stage, ToolPaths, native_command_text, native_log_level, native_settings_text,
    parse_progress, part_text, progress_seconds, run_job, run_job_with,
};
pub use probe::{
    Cut, PART_MIN, Part, ProbeInfo, parse_fps, parse_probe_output, probe, probe_with, select_fps,
};
pub use rational::Rational;
pub use settings::{
    BLUR_RANGE, Codec, DEVICE_RANGE, Engine, FlowQuality, GRIDS, HUD_SENSITIVITY_RANGE,
    MAX_SAMPLES, MULTIPLIERS, Mixer, Mode, OUTPUT_FPS, PARALLEL_RANGE, QP_RANGE, Settings,
    Weighting,
};
pub use tools::{
    CLI_RENDER_MUTEX_NAME, Helper, HelperPipes, NamedMutex, RUNNING_MUTEX_NAME, SETUP_MUTEX_NAME,
    SETUP_WINDOW_MUTEX_NAME, ffmpeg_available, ffmpeg_output, ffmpeg_path, ffprobe_path,
    hold_cli_render_marker, hold_running_marker, named_mutex_exists, prewarm_tools, quiet_crashes,
    take_worker_pipes, which,
};

/// File extensions treated as videos when adding folders (the Python `VIDEO_EXTENSIONS`).
pub const VIDEO_EXTS: [&str; 15] = [
    ".3gp", ".avi", ".flv", ".m2ts", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".mts",
    ".ts", ".vob", ".webm", ".wmv",
];

/// True if `path` has one of [`VIDEO_EXTS`] (case-insensitive).
pub fn is_video_file(path: &std::path::Path) -> bool {
    path.extension()
        .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
        .is_some_and(|e| VIDEO_EXTS.contains(&e.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn video_files_by_extension() {
        assert!(is_video_file(Path::new(r"C:\clips\a.MP4")));
        assert!(is_video_file(Path::new("b.vob")));
        assert!(!is_video_file(Path::new("c.gif")));
        assert!(!is_video_file(Path::new("mp4")));
    }
}
