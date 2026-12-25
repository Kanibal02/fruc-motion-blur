//! Windows shell integration for FRUC Motion Blur, independent of any UI toolkit (ported from
//! the owner's other program, without its shortcut / "Send to" support).
//!
//! Public API (everything is re-exported at the crate root):
//!
//! ```text
//! pub const APP_USER_MODEL_ID: &str = "kanibal02.frucmotionblur";   // taskbar id + single-instance id
//! pub fn acquire(app_id: &str, paths: &[PathBuf]) -> Result<Startup>;
//! pub enum Startup { Primary(Instance), Forwarded }
//! impl Instance {                                // keep alive for the app's lifetime
//!     pub fn try_recv(&self) -> Option<Vec<PathBuf>>;
//!     pub fn recv_timeout(&self, timeout: Duration) -> Option<Vec<PathBuf>>;
//!     pub fn drain(&self) -> impl Iterator<Item = Vec<PathBuf>> + '_;
//!     pub fn set_notify(&self, callback: impl Fn() + Send + 'static);   // runs on the listener thread
//! }
//! pub const MAX_MESSAGE_BYTES: usize;
//! pub fn bring_to_front(hwnd: isize) -> bool;            // no synthetic input; may only flash
//! pub fn reveal_in_explorer(path: &Path) -> Result<()>;  // "Show in folder": absolute, existing file
//! pub fn open_with_default_app(path: &Path) -> Result<()>;   // "Open output" / open a folder
//! pub fn open_url(url: &str) -> Result<()>;              // http(s) only
//! pub fn beep();                                         // MessageBeep(MB_OK)
//! pub fn set_app_user_model_id(id: &str) -> Result<()>;  // call before creating a window
//! pub fn is_dark_mode() -> Option<bool>;
//! pub mod clipboard {
//!     pub fn copy_text(text: &str) -> Result<()>;        // CF_UNICODETEXT ("Copy command")
//!     pub fn copy_files(paths: &[PathBuf]) -> Result<()>;   // CF_HDROP, Ctrl+V pastes the files
//! }
//! pub enum Error { Unsupported, InvalidInput(String), Os { call, code, message }, Io(io::Error),
//!                  NotResponding, Rejected, Untrusted }       // #[non_exhaustive], Display + Error
//! pub type Result<T, E = Error>;
//! ```
//!
//! The single-instance mutex is `Local\{app_id}-{sid}` and the pipe
//! `\\.\pipe\{app_id}-{session}-{sid}`, with the wire magic `FMSI`, both unique to this app, so it
//! never meets another program's single-instance channel. On other targets everything compiles and
//! returns [`Error::Unsupported`] (or `false`/`None`).
//!
//! Typical start-up:
//! ```no_run
//! # fn main() -> fmb_shell::Result<()> {
//! use fmb_shell::{APP_USER_MODEL_ID, Startup};
//! let files: Vec<std::path::PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
//! let _ = fmb_shell::set_app_user_model_id(APP_USER_MODEL_ID);
//! let instance = match fmb_shell::acquire(APP_USER_MODEL_ID, &files) {
//!     Ok(Startup::Forwarded) => return Ok(()), // the open window has the files now
//!     Ok(Startup::Primary(instance)) => Some(instance),
//!     Err(_) => None, // run standalone rather than lose the files
//! };
//! // In the UI: instance.set_notify(move || ctx.request_repaint()), then each frame
//! // `for paths in instance.drain() { queue.add_paths(&paths); bring_to_front(hwnd); }`.
//! # drop(instance); Ok(()) }
//! ```

pub mod clipboard;
mod desktop;
mod error;
mod instance;
#[cfg(windows)]
mod win;

pub use desktop::{
    APP_USER_MODEL_ID, beep, bring_to_front, is_dark_mode, open_url, open_with_default_app,
    reveal_in_explorer, set_app_user_model_id,
};
pub use error::{Error, Result};
pub use instance::{Instance, MAX_MESSAGE_BYTES, Startup, acquire};
