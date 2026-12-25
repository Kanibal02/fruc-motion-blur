# Golden fixtures

Written by `tools/gen_fixtures.py` from the Python app one folder above the workspace
(`fruc_app/ffmpeg.py`, `models.py`, `settings.py`), with one seeded RNG; re-running it gives
byte-identical files (checked with `PYTHONHASHSEED=0` and `=1`). Never edit these by hand:
change the generator and re-run it (`PYTHONHASHSEED=0 python tools/gen_fixtures.py` from
`fruc-motion-blur-rs`). `tests/parity.rs` compares every case exactly; deliberate differences
are named rules there and in docs/DESIGN.md section 3.

| File | Cases | What |
|---|---|---|
| filter_chain.json | 1230 | `filter_chain`: every multiplier x mixer x perf x grid, odd frame rates, blur amounts, 300 seeded |
| commands.json | 362 | `build_render_command`, `build_remux_command` (argv without the program) and `command_text` of both |
| fps.json | 612 | `select_fps` (Python `Fraction` grammar), `fps_filename_text`, `ProbeInfo.fps_text` |
| settings_load.json | 1632 | `load_settings` on raw file text (malformed values and types, NaN/Infinity, unknown keys) |
| output_paths.json | 205 | `output_paths` against small fake folders (taken names, suffixes, auto_mp4/keep_ts, other folder) |
| probe.json | 72 | `probe_media` on faked ffprobe output and exit codes, including error messages |
| progress.json | 60 | `parse_progress` and `progress_seconds` |
| misc.json | 149 | `format_time`, `subprocess.list2cmdline` |

Not covered here, because the Python engine cannot express them:
- `Settings::output_fps` (reduced output rate): hand-checked expected graphs, names and the
  "never raise / same as output_fps 0" cases are unit tests in `src/command.rs`
  (`reduced_output_graphs`, `output_rate_only_ever_reduces`,
  `output_fps_changes_nothing_when_the_source_is_not_faster`, `reduced_output_is_named_by_its_rate`).
- A video stream starting after 0 (`ProbeInfo::start_time`): `RULE_VIDEO_START_OFFSET` in
  `tests/parity.rs` replays every filter and command fixture with a 0.032031 s start.
