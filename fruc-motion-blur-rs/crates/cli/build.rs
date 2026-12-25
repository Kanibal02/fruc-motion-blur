//! Embeds the program icon and the Windows version resource (FileVersion / ProductVersion
//! from the workspace version, as for the GUI exe in crates/gui/build.rs), so Explorer, the
//! installer and the updater see which `fmb.exe` this is.

use std::path::Path;

/// The GUI's icon: one icon for both programs.
const ICON: &str = "../gui/assets/icon.ico";

fn main() {
    println!("cargo:rerun-if-changed={ICON}");
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resources(Path::new(ICON));
    }
}

/// Icon and version info. winresource fills FileVersion and ProductVersion from
/// CARGO_PKG_VERSION (the workspace `version`), the same source as the GUI's.
fn embed_resources(icon: &Path) {
    let mut res = winresource::WindowsResource::new();
    res.set_icon(&icon.to_string_lossy());
    res.set("ProductName", "FRUC Motion Blur");
    res.set("FileDescription", "FRUC Motion Blur command line");
    res.set("CompanyName", "Kanibal02");
    res.set("OriginalFilename", "fmb.exe");
    if let Err(e) = res.compile() {
        println!(
            "cargo:warning=version resource not embedded (rc.exe from the Windows SDK needed): {e}"
        );
    }
}
