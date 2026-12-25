# Packaging

`build.ps1` builds the Windows installer of the Rust app, from the workspace folder
(`fruc-motion-blur-rs`):

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1
```

| Switch | Effect |
|---|---|
| `-SkipBuild` | use the exes already in `target\x86_64-pc-windows-msvc\release` from an earlier run of this script |
| `-SkipInstaller` | stop after staging `target\package\FRUC Motion Blur` |
| `-DynamicCrt` | test builds only: do not link the C runtime statically (the exes then need `VCRUNTIME140.dll`) |
| `-FfmpegDir <folder>` | bundle `ffmpeg.exe` / `ffprobe.exe` from this folder instead of the repository's `ffmpeg\bin` |
| `-Iscc <path>` | Inno Setup compiler to use |

What it does, in order: reads the version from the Cargo workspace (`[workspace.package] version`),
builds `fmb-gui` and `fmb-cli` in release mode with `-C target-feature=+crt-static` and an
explicit `--target x86_64-pc-windows-msvc` (so the output lands in
`target\x86_64-pc-windows-msvc\release`: switching between this and a plain `cargo build --release`
never rebuilds or overwrites `target\release`, and build scripts and proc macros are built
normally) and with `--remap-path-prefix` for the cargo home, the rustup home and the workspace
(the exes keep the source path of every panic location, which would otherwise publish the build
PC's user name and folders; they now read `/cargo/...`, `/rustup/...` and `/src/...`), checks the
exes, stages the app folder, copies FFmpeg, writes `THIRD-PARTY-NOTICES.txt`, runs `installer.iss`
through Inno Setup (`target\package\inner`), appends that installer to `fmb-setup.exe` (the window in the
look of the app, `crates\gui\src\setup`; it runs Inno Setup's installer without a window and passes its
switches on, so the updater needs nothing special) and prints the result's path, size and SHA-256.
"Uninstall" in Windows opens `FRUC Motion Blur.exe --uninstall`, which asks in the app's look and starts
`unins000.exe`. The flow-blur engine
(`crates\native`, crate `fmb-native`) is outside the workspace members but is compiled into both
exes through `fmb-flow`'s path dependency; the build needs it to compile (if another change leaves
it half-edited, wait and run again).

### What the script checks (the build stops on any of these)

| Check | How |
|---|---|
| `FRUC Motion Blur.exe` is a GUI program | PE subsystem 2 (no console window opens with it) |
| `fmb.exe` is a console program | PE subsystem 3 |
| the app has its icon and version | icon-group and version resources present (winresource needs the Windows SDK's `rc.exe`) |
| the exes are the version the installer is named after | the GUI exe's `FileVersion` (read, not run) equals the workspace version (and `fmb.exe`'s too: it has the same version resource since `crates\cli\build.rs`); with `-SkipBuild`, both exes must also be newer than `Cargo.toml` and `Cargo.lock`. Otherwise a `-SkipBuild` after a version bump would package the old exe, which keeps reporting the old version and is offered the same update forever |
| no self-test code | the `selftest` feature's strings (`FMB_UPDATE_TEST`, `FMB_SELFTEST_FILES`) are absent |
| no VC++ runtime | no `vcruntime*` / `msvcp*` import (static CRT); the exes import only Windows system DLLs |
| no developer paths | the cargo home, rustup home, workspace and user profile (with `\` and `/`) are absent in ASCII and UTF-16, and so is any `Users\<account>\` path |
| no account name | the Windows account name appears nowhere in either exe (ASCII or UTF-16), except inside the identifiers listed in `$AllowedIdentifiers`, which are reported with a warning on every build (see "Open items") |
| FFmpeg is a usable static build | `ffmpeg.exe` and `ffprobe.exe` from one folder, each over 10 MB, no `avcodec*.dll` next to them, `ffmpeg -version` runs; warnings (not errors) when Vulkan, libplacebo, NVENC or `fruc_vulkan` is missing |
| only the four FFmpeg files are shipped | the staged `ffmpeg\` holds exactly `ffmpeg.exe`, `ffprobe.exe`, `LICENSE.txt`, `README.txt` (`ffplay.exe` and FFmpeg's docs and presets are not shipped) |
| every crate has a licence text | see "Third-party notices" |
| no uncredited licence file in the source tree | every `LICENSE*` / `COPYING*` / `NOTICE*` under `crates\` (cargo `target*` folders skipped, `crates\native` included) must belong to a `$Vendored` entry |
| the installer exists under the name the updater expects | `dist\FRUC-Motion-Blur-Setup-<version>.exe` |

`CARGO_TARGET_DIR` is honoured (cargo metadata reports it), so the staged folder and the release
exes land in whatever target folder is in effect.

Installed layout (`%LOCALAPPDATA%\Programs\FRUC Motion Blur`, per-user, no admin rights):

```
FRUC Motion Blur.exe        the app (cargo builds it as fruc-motion-blur.exe; the installed
                            name must not change: the shortcuts and the installer use it)
fmb.exe                     the command line
LICENSE.txt
THIRD-PARTY-NOTICES.txt     Rust crates, adapted code, the Rust standard library
ffmpeg\ffmpeg.exe, ffprobe.exe, LICENSE.txt, README.txt
unins000.exe, unins000.dat  Inno Setup's uninstaller (the app's updater looks for unins000.exe
                            to know it is an installed copy)
```

The app finds the bundled FFmpeg in `ffmpeg\` next to the exe (DESIGN.md section 1). Settings and
logs stay in `%LOCALAPPDATA%\FRUCMotionBlur` (the Python app's folder) and are never touched by
setup or the uninstaller.

Identity, all different from the video compressor's so the two apps never interfere:

| | value |
|---|---|
| Inno Setup AppId | `{B4D7BA28-E7AA-4302-B6CF-F878404D74A2}` (new in 1.0.0; never change it) |
| running marker (`fmb_core::RUNNING_MUTEX_NAME`) | `FRUCMotionBlurRunning`: an interactive setup and the uninstaller ask to close the app while it is held |
| setup mutex | `FRUCMotionBlurSetupMutex` |
| AppUserModelID / single-instance id (`fmb_shell::APP_USER_MODEL_ID`) | `kanibal02.frucmotionblur` |
| installer asset | `FRUC-Motion-Blur-Setup-<version>.exe` (`fmb_update`'s `SETUP_PREFIX`) |
| updater download folder | `%TEMP%\FRUCMotionBlur-update` (removed by the uninstaller) |

`FRUCMotionBlurRunning` is not used as `[Setup] AppMutex`: with `/SUPPRESSMSGBOXES` that check
would cancel a silent update whenever the app has not quite exited yet. The same check runs in
`[Code] InitializeSetup` for interactive installs only, and `CloseApplications=force` closes a
straggler during a silent update.

## Third-party notices

Generated on every build from `cargo metadata`: every package reachable from the two binaries
through normal dependencies (build and dev dependencies and proc macros are left out, as they
are not linked in), with its licence expression, authors, repository and the licence files
shipped in the crate. Identical texts are printed once. Crates that ship no licence file get the
standard text from `licenses\<SPDX id>.txt`; the build fails with a clear message if a new
dependency needs a text that is not there. Code copied into `crates\` with its own licence files
must be listed in `$Vendored` in `build.ps1` (currently `crates\gui\src\host\soft`, the CPU
rasteriser adapted from egui_software_backend 0.0.3, MIT OR Apache-2.0); the build fails on any
unlisted `LICENSE*` / `COPYING*` / `NOTICE*` file under `crates\`, `crates\native` included (only
cargo's `target*` output folders are skipped).

Path packages inside the workspace folder (the workspace members and `fmb-native`, which is a path
dependency of `fmb-flow` without being a member) are this project's own MIT code and are not listed
as third-party crates; their registry dependencies are (the engine's `ash`, `naga`, `spirv`, `png`
and `windows-sys 0.101` among them, all with licence files of their own). A path dependency outside
the workspace folder stops the build.

The walk uses `cargo metadata`'s resolve graph, which unifies features more widely than the real
build, so the list can name a few crates that end up not linked; it errs on the side of crediting
too much.

`licenses\` holds unmodified standard texts: `Apache-2.0.txt` (from the serde crate),
`BSL-1.0.txt` (from the ryu crate), `MIT.txt` (the template without a copyright line; the notices
add the copyright holders from Cargo.toml).

## Publishing a release

1. Set `version` under `[workspace.package]` in `Cargo.toml`, then `cargo update --workspace`.
2. Run `build.ps1` without `-SkipBuild`. It prints the size and SHA-256 of the installer.
3. Install it on a PC, update to it from the release before, and uninstall it.
4. Make a normal GitHub release (no draft, no pre-release) with the tag `v<version>`, the title
   `FRUC Motion Blur v<version>` and exactly one asset called `FRUC-Motion-Blur-Setup-<version>.exe`.
   The app reads only the latest release and installs an update only if GitHub reports a SHA-256
   digest for the asset. Never replace an asset afterwards.
5. Add the source code of the bundled FFmpeg (GPL v3): the commit named in `ffmpeg\README.txt` and
   the build scripts of its builder.

The installer isn't signed, so Windows SmartScreen warns about it.
