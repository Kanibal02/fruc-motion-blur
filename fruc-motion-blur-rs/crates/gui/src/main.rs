//! FRUC Motion Blur, the app (see `lib.rs`).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() -> std::process::ExitCode {
    fmb_gui::app_main()
}
