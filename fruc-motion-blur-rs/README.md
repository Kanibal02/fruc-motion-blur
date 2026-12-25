# FRUC Motion Blur (Rust)

The program itself. It adds motion blur to
gameplay recordings: frames are interpolated on the GPU and then mixed down to the output rate.
Windows 10+ x64 only. How it is built up: [docs/DESIGN.md](docs/DESIGN.md).

## Crates

| Crate | Binary | What |
|---|---|---|
| `crates/core` (fmb-core) | | settings, config, probe, capabilities, ffmpeg commands, process runner, one-job runner |
| `crates/queue` (fmb-queue) | | job queue used by the GUI |
| `crates/cli` (fmb-cli) | `fmb` | command-line renderer |
| `crates/gui` (fmb-gui) | `fruc-motion-blur` | the egui desktop app |
| `crates/shell` (fmb-shell) | | single instance, Explorer and clipboard helpers |
| `crates/update` (fmb-update) | | GitHub release check and verified installer download |
| `crates/flow` (fmb-flow) | | connects the flow-blur engine to fmb-core's `NativeRenderer` (settings, cancel, progress) |
| `crates/native` (fmb-native) | | the flow-blur engine. Not a workspace member: it has its own `[workspace]` table, is listed under `exclude`, and fmb-flow uses it by path |

## Engines

- **Classic** (`Engine::Fruc`, CLI `--engine fruc`). This one works. ffmpeg does all the work:
  Vulkan decode, then `fruc_vulkan` interpolation, then libplacebo `frame_mixer`, then Vulkan
  encode. The commands match those of the first version (written in Python) exactly, and golden fixtures in
  `crates/core/tests` check this. Three differences, all on purpose:
  - Sources whose video starts after 0 keep their start offset, so no black frames are added.
  - `output_fps` (`--fps 30|60|120`, GUI Encoder tab "Frame rate") renders clips recorded
    above that rate down to it.
  - AV1 is encoded with `av1_nvenc` (frames downloaded from Vulkan, as P010 for 10-bit
    sources), because av1_vulkan's files only decode on NVIDIA hardware. So Classic offers
    AV1 only on NVIDIA GPUs; AMD/Intel get H.264 and HEVC.
- **Flow blur** (`Engine::Native`, CLI `--engine native`). Our own engine in `crates/native`
  (NVIDIA hardware optical flow, `VK_NV_optical_flow`), connected by `crates/flow`. The GUI
  enables it when the engine's support check passes on the chosen device; `fmb --caps` prints
  whether it is available. It encodes with NVENC. `--mode quality` repairs difficult spots with
  RIFE, `--double-fps` doubles the frame rate with it, `--ai-masking` finds the game's UI with a
  small network. A variable-frame-rate source is made constant (frames are duplicated or dropped
  by timestamp).

Encoding is always constant QP (`qp`, 18-40). There is no bitrate or file-size target. For
AV1 the QP is converted to av1_nvenc's 0-255 scale (`Codec::encoder_qp`, about the same
quality as HEVC at that QP; 28 becomes 117).

## Build and run (development)

Requirements: a Rust toolchain for `x86_64-pc-windows-msvc`, and a GPU with Vulkan video
support for real renders.

```
cargo run -p fmb-gui --profile fast             # GUI; "fast" = optimised, quick to link
cargo run -p fmb-cli -- --caps                  # what this ffmpeg and GPU can do
cargo run -p fmb-cli -- -m 4 --codec hevc --qp 24 --out-dir out clip.mp4
cargo run -p fmb-cli -- --dry-run clip.mp4      # print the ffmpeg commands only (Flow blur:
                                                # engine in/out, settings, output, remux)
cargo build --release -p fmb-gui -p fmb-cli     # target/release/fruc-motion-blur.exe, fmb.exe
```

`fmb --help` lists every option. The CLI starts from default settings, not from the saved
ones, unless `--use-config` is given. It exits with code 0 only when every file succeeded.
Packaging (installer) lives in `packaging/` (see `packaging/README.md`).

## ffmpeg

ffmpeg and ffprobe are looked up in this order:
1. `$FMB_FFMPEG_DIR`
2. `ffmpeg\`, then `ffmpeg\bin\`, next to the exe
3. `ffmpeg\bin\` in any parent folder of the exe. In development this finds the repository's
   `ffmpeg/bin/` one level above this workspace. Git ignores that folder: put `ffmpeg.exe` and
   `ffprobe.exe` there yourself.
4. PATH

The build needs the `fruc_vulkan` filter and libplacebo, so a stock ffmpeg is not enough for the
Classic engine.

## Settings and logs

Settings are stored in `settings-v2.json`. The folder is the first that applies:
1. `$FMB_CONFIG_DIR`
2. the exe's folder, if `settings-v2.json` or `settings.json` is already there (portable mode)
3. `%LOCALAPPDATA%\FRUCMotionBlur`

The first version's `settings.json` in that folder is never written. It is read once, to migrate
settings, while no `settings-v2.json` exists. The GUI's log (`render.log`, plus `render.old.log`
once a log passes 5 MB) is in the same folder.

## Environment variables

| Variable | Effect |
|---|---|
| `FMB_CONFIG_DIR` | settings and log folder. Set it in every test and scripted run so the real settings are untouched |
| `FMB_FFMPEG_DIR` | folder containing ffmpeg.exe and ffprobe.exe |
| `FMB_LOG=debug\|info\|warn` | GUI log level |
| `FMB_NO_WARM=1` | do not start the background keeper processes |
| `FMB_GUI_POS=x,y` | open the window at this position (physical pixels), without activating it |
| `FMB_GUI_FORCE_RENDERER=gpu\|cpu\|auto` | GUI renderer choice. `FMB_FAKE_NO_GPU=1` makes every GPU adapter look unusable |
| `FMB_SELFTEST=<script>` | run a GUI self-test script. Builds with the `selftest` feature only. `FMB_SELFTEST_FILES` and `FMB_SELFTEST_ZOOM` adjust it |
| `FMB_UPDATE_TEST=installed\|portable` | point the update check at a local fake GitHub (selftest builds) |

## Tests

```
cargo test -p fmb-core -p fmb-queue -p fmb-cli -p fmb-shell -p fmb-update
cargo test -p fmb-gui --profile fast --features selftest
cargo clippy --workspace --all-targets
```

Tests marked `#[ignore]` need real hardware or ffmpeg renders. Run them with `-- --ignored`, one
at a time, because the GPU is shared.

## GUI self-tests

Build with the self-test feature, then run a script through the harness:

```
cargo build -p fmb-gui --profile fast --features selftest
powershell -NoProfile -ExecutionPolicy Bypass -File tools\gui-shots.ps1 -Script settings
```

The harness:
- opens the window on the secondary monitor (`-Pos`, default `-2500,60`) without activating it
- drives the UI only through egui's own input, never the real mouse or keyboard
- takes screenshots with PrintWindow into `compare/ui/<script>-<renderer>-<shot>.png`
- stops the app by its process id

It fails when the log contains "SELFTEST FAIL" or a panic, or when the exit code is not zero.

Scripts (see `crates/gui/src/selftest/mod.rs`):

| Script | What it does |
|---|---|
| `main` | queue selection, codec, a fake run and its dialogs |
| `tabs` | every settings tab at the default, minimum and tall sizes |
| `settings` | clicks every control and checks `settings-v2.json` |
| `shots` | row states and menus |
| `update` | the update card against the fake GitHub (`FMB_UPDATE_TEST=installed`) |
| `real` | renders `FMB_SELFTEST_FILES` with the real queue; pass `-Files` and `-FfmpegDir` |

`compare/` holds render outputs and screenshots and is not tracked by git.
