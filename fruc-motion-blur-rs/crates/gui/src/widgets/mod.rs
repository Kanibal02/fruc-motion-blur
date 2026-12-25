//! Reusable pieces in the app's style. Value widgets return an `egui::Response` whose
//! `changed()` is true exactly when the bound value changed, so settings code can write
//! `changed |= spin_f64(...).changed()`.

mod buttons;
mod card;
mod dialog;
mod inputs;
mod marked;
mod preset;
mod progress;
mod row;

pub use buttons::{
    Segment, check, check_enabled, icon_button, main_button, primary_button, segmented,
    segmented_fill, segmented_marked, segmented_sized, tab_strip,
};
pub use card::{
    card, enabled_ui, form_row, form_row_info, hint, info_label_width, label_width, tip,
};
pub use dialog::{DialogButton, MessageDialog, dialog_frame, message_dialog};
pub use inputs::{combo, spin_i64, text_field};
pub use marked::{changed_note, marked_slider, marked_steps};
pub use preset::{
    Picture, Shots, decode, info_button, live_picture, pictures_tip, preset_button, set_tip_edge,
};
pub use progress::{bar, status_cell, thin_bar};
pub use row::trailing_row;
