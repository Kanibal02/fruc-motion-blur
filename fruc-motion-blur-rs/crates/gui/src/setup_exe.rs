//! The installer's window. `packaging\build.ps1` appends the Inno Setup installer to this exe
//! (see `setup::payload`).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() -> std::process::ExitCode {
    fmb_gui::setup_main()
}
