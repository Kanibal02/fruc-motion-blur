//! The queue: toolbar, the virtualised job table (selection, tooltips, context menu,
//! double-click) and the empty-queue hint. It only reads rows and returns [`QueueAction`]s;
//! the app applies them to the queue.

use crate::cutter::{self, Choice, Cutter};
use crate::fx;
use crate::theme::{self, icons};
use crate::thumbs::{Pic, STRIP_FRAMES, Thumbs, What};
use crate::widgets::{icon_button, status_cell, trailing_row};
use egui::{
    Align, Align2, Color32, FontId, Id, Key, Layout, Modifiers, Rect, RichText, Sense, Stroke,
    Vec2, pos2, vec2,
};
use egui_extras::{Column, TableBuilder};
use fmb_core::{Part, Settings, fmt_dur, fmt_size, time_text};
use fmb_queue::{JobId, JobStatus, JobView};
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

const HEADERS: [&str; 5] = ["File", "Source", "Blur plan", "Progress", "Result"];
pub const ROW_HEIGHT: f32 = 54.0;
/// Height of the picture in a row.
const PICTURE_HEIGHT: f32 = 44.0;
/// The File column takes what is left, but never less than this.
const FILE_MIN: f32 = 172.0;
/// Preferred and minimum widths of the other columns (Source .. Result).
/// Blur plan fits the longer Flow blur text ("Flow blur · 32 samples · 100% · H.264 QP 28").
/// Source is wide enough at the minimum window size for its shortest form with the flags
/// that matter ("2160p portrait HDR", `ProbeInfo::details_variants`); with these minimums
/// the table fits the queue at the minimum window size (960 x 560).
const COL_PREF: [f32; 4] = [170.0, 215.0, 150.0, 110.0];
const COL_MIN: [f32; 4] = [100.0, 78.0, 100.0, 46.0];

#[derive(Debug, Clone, PartialEq)]
pub enum QueueAction {
    AddFiles,
    AddFolder,
    ClearFinished,
    ClearAll,
    Remove(Vec<JobId>),
    RenderAgain(Vec<JobId>),
    SetPart(Vec<JobId>, Part),
    CopyText(String),
    Reveal(PathBuf),
    Open(PathBuf),
}

#[derive(Default)]
pub struct QueueView {
    selected: HashSet<JobId>,
    /// Where Shift+click / Shift+arrow ranges start.
    anchor: Option<JobId>,
    /// The other end of a range made with Shift.
    far: Option<JobId>,
    /// There was room for the viewer (and with it the cutter).
    roomy: bool,
    scroll_to: Option<usize>,
    /// The context menu opened from the keyboard (Shift+F10 / the Menu key) on this row;
    /// `true` until the row was drawn and the menu opened.
    key_menu: Option<(JobId, bool)>,
    fit: ColumnFit,
    thumbs: Option<Thumbs>,
    cutter: Cutter,
    /// The clip in the viewer.
    current: Option<JobId>,
    /// Its picture, the one before it, and when it changed (the backdrop fades from
    /// one to the other).
    shown: [Option<(JobId, Pic)>; 2],
    changed_at: f64,
}

/// What a click on a clip asked for.
#[derive(Default)]
struct Clicks {
    click: Option<(usize, Modifiers)>,
    double: Option<usize>,
    menu: Option<QueueAction>,
    /// "Cut" in the menu of this clip.
    cut: Option<JobId>,
    key_opened: bool,
    key_gone: bool,
}

/// Lays the columns out for the table's width: anew whenever it changes (egui would keep the
/// widths, clip the last column of a narrower table and leave the right part of a wider one
/// empty), except for columns the user dragged, which stay as long as they fit.
#[derive(Default)]
struct ColumnFit {
    /// Table width last frame.
    width: f32,
    /// What all columns have together.
    room: f32,
    /// Widths of the Source..Result columns as laid out last.
    planned: [f32; 4],
    /// The user's own.
    dragged: Option<[f32; 4]>,
    /// The user let go of a column: the file names get what is left.
    refit: bool,
    /// Frames since the layout changed; egui needs a few until the widths are the planned ones.
    settled: u8,
}

impl ColumnFit {
    /// Widths for the Source..Result columns that fit `width`, and whether the stored widths
    /// must be reset to them this frame.
    /// `overhead`: what the table takes besides the columns (see [`table_overhead`]).
    fn plan(&mut self, width: f32, overhead: f32) -> ([f32; 4], bool) {
        let changed = (width - self.width).abs() > 0.5 || std::mem::take(&mut self.refit);
        if !changed {
            self.settled = self.settled.saturating_add(1);
            return (self.planned, false);
        }
        let first = self.width == 0.0;
        let room = width - overhead;
        self.room = room;
        self.dragged = self
            .dragged
            .filter(|w| w.iter().sum::<f32>() <= room - FILE_MIN + 0.5);
        let file = (room * 0.31).clamp(FILE_MIN, 300.0);
        self.planned = self.dragged.unwrap_or_else(|| fit_columns(room - file));
        self.width = width;
        self.settled = 0;
        (self.planned, !first)
    }

    /// What the table actually used this frame.
    /// `held`: the mouse button is down.
    fn measured(&mut self, used: &[f32], held: bool) {
        let Some(Ok(others)) = used.get(1..).map(<[f32; 4]>::try_from) else {
            return;
        };
        let differs = |a: &[f32; 4]| a.iter().zip(others).any(|(a, b)| (a - b).abs() > 1.5);
        if self.settled > 3 && !held && differs(&self.planned) {
            // no wider than the table: the widest one gives way
            let mut others = others;
            let room: f32 = used.iter().sum::<f32>().min(self.room) - FILE_MIN;
            let over = others.iter().sum::<f32>() - room.max(0.0);
            if over > 0.0
                && let Some(w) = others.iter_mut().max_by(|a, b| a.total_cmp(b))
            {
                *w = (*w - over).max(COL_MIN[3]);
            }
            self.dragged = Some(others);
            self.refit = true;
        }
    }
}

/// Source..Result widths that add up to at most `room` (when the minimums allow): columns
/// at their minimum stay there and the others share what is left in proportion to their
/// preferred widths.
fn fit_columns(room: f32) -> [f32; 4] {
    let pref = COL_PREF.iter().sum::<f32>();
    if pref <= room {
        // With plenty of room they get a part of it; the file names the rest.
        let more = (room / pref * 0.72).clamp(1.0, 1.35);
        return COL_PREF.map(|w| (w * more).floor());
    }
    let mut at_min = [false; 4];
    let mut widths = COL_MIN;
    // Each pass pins at least one more column to its minimum, or ends.
    for _ in 0..COL_PREF.len() {
        let fixed: f32 = (0..4).filter(|&i| at_min[i]).map(|i| COL_MIN[i]).sum();
        let flexible: f32 = (0..4).filter(|&i| !at_min[i]).map(|i| COL_PREF[i]).sum();
        if flexible <= 0.0 {
            break;
        }
        let scale = ((room - fixed) / flexible).clamp(0.0, 1.0);
        let mut pinned = false;
        for i in 0..4 {
            if at_min[i] {
                widths[i] = COL_MIN[i];
            } else if COL_PREF[i] * scale < COL_MIN[i] {
                at_min[i] = true;
                pinned = true;
            } else {
                widths[i] = COL_PREF[i] * scale;
            }
        }
        if !pinned {
            break;
        }
    }
    for i in 0..4 {
        if at_min[i] {
            widths[i] = COL_MIN[i];
        }
    }
    widths.map(f32::floor)
}

/// The width a table row takes besides its columns: the scroll bar's place, the cell margins
/// and the resize lines between columns (egui_extras' own sums, so the columns never
/// overflow the frame, also when the window is at its minimum size).
fn table_overhead(ui: &egui::Ui) -> f32 {
    let v = ui.visuals();
    let n = HEADERS.len() as f32;
    ui.spacing().scroll.allocated_width()
        + v.table.cell_margin.sum().x * n
        + v.table_resize_stroke().width * (n - 1.0)
        // Rounding to whole pixels.
        + 1.0
}

impl QueueView {
    #[cfg_attr(not(feature = "selftest"), allow(dead_code))]
    pub fn selected(&self) -> &HashSet<JobId> {
        &self.selected
    }

    /// Selected jobs in row order.
    fn selected_ids(&self, rows: &[JobView]) -> Vec<JobId> {
        rows.iter()
            .filter(|j| self.selected.contains(&j.id))
            .map(|j| j.id)
            .collect()
    }

    /// Forgets selected rows that are gone.
    pub fn rows_changed(&mut self, rows: &[JobView]) {
        if self.selected.is_empty() && self.anchor.is_none() {
            return;
        }
        let ids: HashSet<JobId> = rows.iter().map(|j| j.id).collect();
        self.selected.retain(|id| ids.contains(id));
        if self.anchor.is_some_and(|a| !ids.contains(&a)) {
            self.anchor = None;
        }
    }

    pub fn select_all(&mut self, rows: &[JobView]) {
        self.selected = rows.iter().map(|j| j.id).collect();
    }

    fn click(&mut self, rows: &[JobView], idx: usize, mods: Modifiers) {
        let Some(id) = rows.get(idx).map(|j| j.id) else {
            return;
        };
        self.far = Some(id);
        let anchor_idx = self
            .anchor
            .and_then(|a| rows.iter().position(|j| j.id == a));
        if mods.shift {
            let a = anchor_idx.unwrap_or(idx);
            if !mods.command {
                self.selected.clear();
            }
            let (lo, hi) = if a <= idx { (a, idx) } else { (idx, a) };
            self.selected.extend(rows[lo..=hi].iter().map(|j| j.id));
            if anchor_idx.is_none() {
                self.anchor = Some(id);
            }
        } else if mods.command {
            if !self.selected.remove(&id) {
                self.selected.insert(id);
            }
            self.anchor = Some(id);
        } else {
            self.selected.clear();
            self.selected.insert(id);
            self.anchor = Some(id);
        }
    }

    /// Delete, Ctrl+A, the arrow keys and the menu key. Call only when no text field or
    /// dialog has the keyboard.
    pub fn handle_keys(&mut self, ctx: &egui::Context, rows: &[JobView]) -> Vec<QueueAction> {
        let mut out = Vec::new();
        let (delete, all, up, down, shift, menu) = ctx.input_mut(|i| {
            (
                i.consume_key(Modifiers::NONE, Key::Delete),
                i.consume_key(Modifiers::COMMAND, Key::A),
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::ArrowDown),
                i.modifiers.shift,
                i.consume_key(Modifiers::SHIFT, Key::F10)
                    || i.consume_key(Modifiers::NONE, Key::Menu),
            )
        });
        if menu {
            // The menu of the selection, shown at the row in focus (like Explorer).
            let target = self
                .anchor
                .filter(|a| self.selected.contains(a))
                .or_else(|| self.selected_ids(rows).first().copied());
            if let Some(id) = target
                && let Some(idx) = rows.iter().position(|j| j.id == id)
            {
                self.key_menu = Some((id, true));
                self.scroll_to = Some(idx);
            }
        }
        if delete && !self.selected.is_empty() {
            let ids: Vec<JobId> = rows
                .iter()
                .filter(|j| self.selected.contains(&j.id) && j.can_remove())
                .map(|j| j.id)
                .collect();
            if !ids.is_empty() {
                out.push(QueueAction::Remove(ids));
            }
        }
        if all {
            self.select_all(rows);
        }
        if (up || down) && !rows.is_empty() {
            let from = if shift { self.far } else { None };
            let current = from
                .filter(|f| rows.iter().any(|j| j.id == *f))
                .or(self.anchor)
                .and_then(|a| rows.iter().position(|j| j.id == a));
            let next = match (current, up) {
                (None, _) => 0,
                (Some(i), true) => i.saturating_sub(1),
                (Some(i), false) => (i + 1).min(rows.len() - 1),
            };
            if shift {
                let keep = self.anchor;
                self.click(rows, next, Modifiers::SHIFT);
                self.anchor = keep.or(self.anchor);
                // Shift+arrow moves the far end, so track it separately from the anchor.
                self.selected.insert(rows[next].id);
            } else {
                self.click(rows, next, Modifiers::NONE);
            }
            self.scroll_to = Some(next);
        }
        out
    }

    /// A time typed in the cutter that was not taken yet, and its clip.
    pub fn pending_cut(&self, ctx: &egui::Context, rows: &[JobView]) -> Option<(JobId, Part)> {
        let j = rows.iter().find(|j| Some(j.id) == self.current)?;
        let open = self.cutter.open && j.can_remove();
        Some((j.id, self.cutter.pending(ctx, j).filter(|_| open)?))
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        rows: &[JobView],
        settings: &Settings,
    ) -> Vec<QueueAction> {
        let mut out = Vec::new();
        self.viewer(ui, rows, &mut out);
        self.toolbar(ui, rows.len(), &mut out);
        ui.add_space(6.0);
        let table_rect = ui.available_rect_before_wrap();
        let id = Id::unique("empty list");
        let t = fx::enter(ui.ctx(), id, rows.is_empty(), 0.35);
        if rows.is_empty() {
            fx::slide(ui, t, vec2(0.0, 16.0), |ui| empty(ui, table_rect));
            ui.allocate_rect(table_rect, Sense::hover());
        } else {
            self.table(ui, rows, settings, &mut out);
            more_room(ui, table_rect, rows.len());
        }
        crate::probe!(ui.ctx(), table_rect, "table");
        out
    }

    /// Once per frame, before anything is drawn: which clip is in the viewer. The selected one,
    /// else the one being rendered, else the first.
    pub fn update(&mut self, ctx: &egui::Context, rows: &[JobView], rendering: bool) {
        let thumbs = self.thumbs.get_or_insert_with(|| Thumbs::new(ctx));
        // The clips below the visible ones in advance, but not next to a render.
        let ahead = if rendering { 0 } else { rows.len().min(60) };
        thumbs.update(ctx, &rows[..ahead]);
        let job = rows
            .iter()
            .find(|j| self.selected.contains(&j.id))
            .or_else(|| rows.iter().find(|j| j.status.is_active()))
            .or_else(|| rows.first());
        self.current = job.map(|j| j.id);
        let pic = match job {
            // The small one with its colour is there first; the large one takes its place.
            Some(j) => thumbs.get(j, What::Small).map(|mut p| {
                if let Some(large) = thumbs.get(j, What::Large) {
                    p.sharp = large.sharp;
                }
                (j.id, p)
            }),
            // (no clip has this number)
            None if self.shown[0].as_ref().is_some_and(|s| s.0 == JobId::MAX) => {
                self.shown[0].clone()
            }
            None => crate::thumbs::built_in(ctx).map(|p| (JobId::MAX, p)),
        };
        let same = match (&pic, &self.shown[0]) {
            (Some(a), Some(b)) => a.0 == b.0,
            // (the old picture stays until the new one was read)
            (None, Some(_)) => job.is_some(),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.shown.swap(0, 1);
            self.shown[0] = pic;
            self.changed_at = ctx.time();
        } else if pic.is_some() {
            self.shown[0] = pic;
        }
        let to = self.shown[0]
            .as_ref()
            .and_then(|(_, p)| p.smear.as_ref())
            .map_or(theme::START.accent, |(_, c)| *c);
        let id = Id::unique("accent of the clip");
        let part = |k: u8, v: u8| fx::glide(ctx, id.with(k), f32::from(v), 0.5).round() as u8;
        let now = Color32::from_rgb(part(0, to.r()), part(1, to.g()), part(2, to.b()));
        theme::set_accent(ctx, now);
    }

    /// 0 to 1 since the clip in the viewer changed.
    fn arrived(&self, ctx: &egui::Context, seconds: f64) -> f32 {
        if !fx::on() {
            return 1.0;
        }
        let t = ((ctx.time() - self.changed_at) / seconds).clamp(0.0, 1.0) as f32;
        if t < 1.0 {
            ctx.request_repaint();
        }
        egui::emath::easing::cubic_out(t)
    }

    /// The clip's smeared picture behind the whole window.
    pub fn backdrop(&self, ctx: &egui::Context, rendering: bool) {
        let p = ctx.layer_painter(egui::LayerId::background());
        let rect = ctx.content_rect();
        p.rect_filled(rect, 0.0, theme::c().bg);
        let t = self.arrived(ctx, 0.7);
        for (k, alpha) in [(1, 1.0), (0, t)] {
            if (k == 1 && t >= 1.0) || alpha <= 0.0 {
                continue;
            }
            if let Some((_, pic)) = &self.shown[k]
                && let Some((tex, _)) = &pic.smear
            {
                fx::backdrop(ctx, &p, rect, tex.id(), alpha, rendering);
            }
        }
        // calmer towards the bottom, where the list is
        fx::gradient_down(
            &p,
            rect,
            Color32::from_black_alpha(20),
            Color32::from_black_alpha(150),
        );
    }

    /// The chosen clip, large.
    fn viewer(&mut self, ui: &mut egui::Ui, rows: &[JobView], out: &mut Vec<QueueAction>) {
        let room = ui.available_size();
        let least = if self.cutter.open { 300.0 } else { 380.0 };
        self.roomy = room.y >= 300.0;
        if !self.roomy {
            // (it would show up by itself later)
            self.cutter.open = false;
        }
        if rows.is_empty() || room.y < least {
            return;
        }
        let l = theme::c();
        let h = (room.y * 0.44).clamp(150.0, 460.0).round();
        let (rect, _) = ui.allocate_exact_size(vec2(room.x, h), Sense::hover());
        crate::probe!(ui.ctx(), rect, "viewer");
        let Some(j) = rows
            .iter()
            .find(|j| self.current == Some(j.id))
            .or_else(|| rows.first())
        else {
            return;
        };
        let ctx = ui.ctx().clone();

        let t = self.arrived(&ctx, 0.45);
        // (neither the built-in picture nor, while this clip's is being read, another one's)
        let own = |s: &Option<(JobId, Pic)>| {
            s.as_ref()
                .filter(|s| s.0 != JobId::MAX)
                .map(|s| s.1.clone())
        };
        let ready = self.shown[0].as_ref().is_some_and(|s| s.0 == j.id);
        let mut now = own(&self.shown[0]).filter(|_| ready);
        // Cutting: the frame at the handle, first the one of the strip next to it
        let cutting = self.cutter.open && j.info.is_some();
        let open = fx::fade(&ctx, Id::unique("cutter opens"), cutting, 0.22);
        if cutting
            && let Some((ms, rests)) = self.cutter.showing(&ctx, j)
            && let Some(thumbs) = &mut self.thumbs
            && let Some(info) = &j.info
        {
            let k = f64::from(ms) / 1000.0 / info.duration * f64::from(STRIP_FRAMES);
            let near = thumbs.get(j, What::Strip((k as u32).min(STRIP_FRAMES - 1)));
            let exact = if rests {
                thumbs.get(j, What::At(ms))
            } else {
                None
            };
            now = exact.or(near).or(now);
        }
        let before = own(&self.shown[1]);
        let facts = facts(j);
        // Sharp on the right, dissolving into its own blur on the left; it runs past
        // the margins to the edges of the window
        let edge = Rect::from_min_max(
            pos2(rect.left() - 14.0, ui.ctx().content_rect().top()),
            rect.max + vec2(10.0, 34.0),
        );
        let p = ui.painter().with_clip_rect(edge);
        let (w, ph) = {
            let w = (edge.height() * 16.0 / 9.0).min(edge.width());
            (w, edge.height())
        };
        let place =
            |dx: f32| Rect::from_min_size(pos2(edge.right() - w + dx, edge.top()), vec2(w, ph));
        if let Some(b) = before.filter(|_| t < 1.0) {
            let r = place(-70.0 * t);
            fx::picture_from_left(&p, r, b.sharp.id(), fx::cover(r, 1.0), 0.55, 1.0 - t);
        }
        if let Some(n) = now {
            let r = place(90.0 * (1.0 - t));
            fx::picture_from_left(&p, r, n.sharp.id(), fx::cover(r, 1.0), 0.55, t);
        }
        let left = rect.left() + 4.0 + 26.0 * (1.0 - t);
        let name = j.name.rsplit_once('.').map_or(&*j.name, |n| n.0);
        let size = (h * 0.2).clamp(28.0, 52.0);
        let size = egui::lerp(size..=26.0, open).round();
        let g = title_galley(ui, name, theme::title(size), rect.width() * 0.62);
        let ink = l.text_bright.gamma_multiply(t);
        // (the cutter comes in below)
        let up = open * (cutter::HEIGHT + 4.0);
        let y = rect.bottom() - 30.0 - g.size().y - up;
        p.galley(
            pos2(left + 1.5, y + 2.0),
            g.clone(),
            Color32::from_black_alpha((90.0 * t) as u8),
        );
        p.galley(pos2(left, y), g.clone(), ink);
        let line = p.text(
            pos2(left + 2.0, rect.bottom() - 24.0 - up),
            Align2::LEFT_TOP,
            &facts,
            FontId::proportional(theme::BODY + 1.0),
            l.text.gamma_multiply(t),
        );
        if cutting {
            let area = Rect::from_min_max(
                pos2(rect.left(), rect.bottom() - cutter::HEIGHT + 10.0),
                pos2(rect.right(), rect.bottom() + 10.0),
            )
            .translate(vec2(0.0, 26.0 * (1.0 - open)));
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area));
            child.multiply_opacity(open);
            if let Some(thumbs) = &mut self.thumbs {
                let several = rows.len() > 1;
                match self.cutter.show(&mut child, area, j, thumbs, several) {
                    Some(Choice::This(id, part)) => out.push(QueueAction::SetPart(vec![id], part)),
                    Some(Choice::All(part)) => {
                        out.push(QueueAction::SetPart(
                            // (a finished clip would lose its result)
                            rows.iter()
                                .filter(|r| r.id == j.id || !r.status.is_finished())
                                .map(|r| r.id)
                                .collect(),
                            part,
                        ));
                    }
                    None => {}
                }
            }
            ui.add_space(20.0);
            return;
        }
        if j.info.is_some() {
            let at = Rect::from_center_size(
                pos2(line.right() + 66.0, line.center().y),
                vec2(100.0, 28.0),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(at)
                    .layout(Layout::left_to_right(Align::Center)),
            );
            let (icon, tip) = if j.can_remove() {
                let tip = "Render only a part of this clip, like its last 30 seconds";
                (icons::CUT, tip.to_owned())
            } else {
                (icons::LOCK, cutter::locked_text(j))
            };
            let light = Id::unique("cut button light");
            let light = fx::fade(ui.ctx(), light, j.can_remove(), 0.2);
            child.multiply_opacity(0.55 + 0.45 * light);
            let r = icon_button(&mut child, icon, "Cut", false).on_hover_text(tip);
            let r = if j.can_remove() {
                r
            } else {
                r.on_hover_cursor(egui::CursorIcon::NotAllowed)
            };
            crate::probe_ui!(ui, r, "cut");
            if r.clicked() {
                // The clip stays the one that is cut, also when others are rendered.
                self.selected = HashSet::from([j.id]);
                self.anchor = Some(j.id);
                self.cutter.open = true;
            }
        }
        ui.add_space(12.0);
    }

    fn clicks(&self) -> Clicks {
        Clicks {
            key_gone: self.key_menu.is_some_and(|(_, pending)| !pending),
            ..Default::default()
        }
    }

    /// Mouse and menu of one row.
    fn on_row(&self, r: &egui::Response, i: usize, rows: &[JobView], double: bool, c: &mut Clicks) {
        let j = &rows[i];
        let mods = r.ctx.input(|i| i.modifiers);
        if double || r.double_clicked() {
            c.double = Some(i);
        } else if r.clicked() {
            c.click = Some((i, mods));
        }
        if r.secondary_clicked() && !self.selected.contains(&j.id) {
            c.click = Some((i, Modifiers::NONE));
        }
        let mut popup = egui::Popup::context_menu(r);
        let by_key = self.key_menu.filter(|(id, _)| *id == j.id);
        if let Some((_, open_now)) = by_key {
            popup = popup.at_position(r.rect.left_bottom() + Vec2::new(24.0, 0.0));
            if open_now {
                popup = popup.open_memory(Some(egui::SetOpenCommand::Bool(true)));
                c.key_opened = true;
            }
        }
        let shown = popup.show(|ui| {
            // A right-click on an unselected row acts on that row alone (it becomes the
            // selection this frame).
            let jobs: Vec<&JobView> = if self.selected.contains(&j.id) {
                rows.iter()
                    .filter(|r| self.selected.contains(&r.id))
                    .collect()
            } else {
                vec![j]
            };
            if let Some(a) = context_menu(ui, &jobs, self.cutter.seconds, self.roomy, &mut c.cut) {
                c.menu = Some(a);
            }
            if c.menu.is_some() || c.cut.is_some() {
                ui.close();
            }
        });
        if by_key.is_some() && shown.is_some() {
            c.key_gone = false;
        }
    }

    fn apply(&mut self, c: Clicks, rows: &[JobView], out: &mut Vec<QueueAction>) {
        if c.key_opened {
            self.key_menu = self.key_menu.map(|(id, _)| (id, false));
        } else if c.key_gone {
            self.key_menu = None;
        }
        if let Some((i, m)) = c.click {
            self.click(rows, i, m);
        }
        // Double-click a finished row: show its output in Explorer.
        if let Some(i) = c.double
            && let Some(path) = output_path(&rows[i])
        {
            out.push(QueueAction::Reveal(path));
        }
        if let Some(id) = c.cut {
            self.selected = HashSet::from([id]);
            self.anchor = Some(id);
            self.cutter.open = true;
        }
        out.extend(c.menu);
    }

    fn toolbar(&mut self, ui: &mut egui::Ui, count: usize, out: &mut Vec<QueueAction>) {
        let lead = |ui: &mut egui::Ui| {
            ui.label(
                RichText::new("Clips")
                    .font(theme::title(theme::TITLE + 1.0))
                    .color(theme::c().text_bright),
            );
            let new = fx::changed(ui.ctx(), Id::unique("clip count"), count, 0.6);
            if count > 0 {
                let l = theme::c();
                ui.label(
                    RichText::new(count.to_string())
                        .color(fx::mix(l.accent_text, l.muted, new))
                        .size(theme::SMALL),
                );
            }
        };
        let some = fx::enter(ui.ctx(), Id::unique("clear buttons"), count > 0, 0.25);
        let buttons = [
            ("+ Add files", QueueAction::AddFiles, "Add videos (Ctrl+O)"),
            (
                "+ Add folder",
                QueueAction::AddFolder,
                "Add every video in a folder (not its subfolders)",
            ),
            (
                "Clear finished",
                QueueAction::ClearFinished,
                "Remove done, failed and cancelled clips",
            ),
            (
                "Clear all",
                QueueAction::ClearAll,
                "Remove every clip (only finished ones while rendering)",
            ),
        ];
        trailing_row(ui, "toolbar", lead, |ui| {
            for (label, action, tip) in buttons {
                let (icon, text) = match action {
                    QueueAction::AddFiles => (icons::ADD, "Add files"),
                    QueueAction::AddFolder => (icons::FOLDER, "Add folder"),
                    _ => ("", label),
                };
                if icon.is_empty() && count == 0 {
                    continue;
                }
                let r = ui.scope(|ui| {
                    if icon.is_empty() {
                        ui.multiply_opacity(some);
                    }
                    icon_button(ui, icon, text, icon.is_empty())
                });
                let r = r.inner;
                crate::probe_ui!(ui, r, "btn:{label}");
                if r.on_hover_text(tip).clicked() {
                    out.push(action);
                }
            }
        });
    }

    fn table(
        &mut self,
        ui: &mut egui::Ui,
        rows: &[JobView],
        settings: &Settings,
        out: &mut Vec<QueueAction>,
    ) {
        // Labels are text-selectable by default and would eat the clicks meant for the row.
        ui.style_mut().interaction.selectable_labels = false;
        // (the rows' colours are painted below, they fade)
        ui.visuals_mut().selection.bg_fill = theme::c().selection;
        ui.visuals_mut().table.selected_row_fill = Some(Color32::TRANSPARENT);
        ui.visuals_mut().table.hovered_row_fill = Some(Color32::TRANSPARENT);
        let below = ui.painter().add(egui::Shape::Noop);
        let mut fills: Vec<egui::Shape> = Vec::new();
        // No lines between the columns until the mouse is on one.
        ui.visuals_mut().widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::TRANSPARENT);
        let mut clicks = self.clicks();
        let mut thumbs = self.thumbs.take();
        let ctx = ui.ctx().clone();
        let table_width = ui.available_width();
        let list = ui.available_rect_before_wrap();
        ctx.data_mut(|d| d.insert_temp(Id::unique("list"), list));
        let (widths, reset) = self.fit.plan(table_width, table_overhead(ui));
        let mut used_widths = Vec::new();
        let scroll_to = self.scroll_to.take();

        let gap = ui.spacing().item_spacing.y;
        let mut tb = TableBuilder::new(ui)
            .id_salt("queue")
            .striped(false)
            .resizable(true)
            .sense(Sense::click())
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::remainder().at_least(FILE_MIN).clip(true));
        for (w, min) in widths.iter().zip(COL_MIN) {
            tb = tb.column(Column::initial(*w).at_least(min).clip(true));
        }
        let mut tb = tb.auto_shrink([false, false]);
        if reset {
            tb.reset();
        }
        if let Some(i) = scroll_to {
            tb = tb.scroll_to_row(i, None);
        }
        let this = &*self;
        let selected = &this.selected;
        tb.header(26.0, |mut h| {
            for (k, t) in HEADERS.into_iter().enumerate() {
                h.col(|ui| {
                    if k == 0 {
                        ui.add_space(8.0);
                    }
                    ui.label(
                        RichText::new(t)
                            .color(theme::c().muted)
                            .size(theme::SMALL)
                            .strong(),
                    );
                });
            }
        })
        .body(|body| {
            used_widths = body.widths().to_vec();
            let body_rect = body.max_rect();
            // Lays out only the visible rows.
            body.rows(ROW_HEIGHT, rows.len(), |mut row| {
                let i = row.index();
                let j = &rows[i];
                let sel = selected.contains(&j.id);
                row.set_selected(sel);
                // Muted text is too dark on the selection colour.
                let muted = if sel {
                    theme::c().muted_selected
                } else {
                    theme::c().muted
                };
                let mut doubled = false;
                let t = fx::appear(
                    &ctx,
                    Id::unique(("row", j.id)),
                    i.min(14) as f32 * 0.025,
                    0.3,
                );
                let pic = thumbs.as_mut().and_then(|t| t.get(j, What::Small));
                // When rows above it go, a row glides up into its new place.
                let pitch = ROW_HEIGHT + gap;
                let id = Id::unique(("row", j.id));
                let was = fx::glide(&ctx, id.with("place"), i as f32, 0.2);
                let by = vec2(
                    0.0,
                    ((was - i as f32) * pitch).clamp(-3.0 * pitch, 3.0 * pitch),
                );
                let cell = |ui: &mut egui::Ui, add: &mut dyn FnMut(&mut egui::Ui)| {
                    ui.multiply_opacity(t);
                    if by.y.abs() > 0.3 {
                        let by = egui::emath::TSTransform::from_translation(by);
                        ui.with_visual_transform(by, add);
                    } else {
                        ui.scope(add);
                    }
                };
                let mut pic = pic;
                let (first, r) = row.col(|ui| {
                    if t < 1.0 {
                        ui.add_space(28.0 * (1.0 - t));
                    }
                    cell(ui, &mut |ui| file_cell(ui, j, pic.take(), sel));
                });
                // its colours: chosen, under the mouse, and a flash when it is finished
                let place = Rect::from_x_y_ranges(list.x_range(), first.y_range()).translate(by);
                let place = place.intersect(body_rect);
                let l = theme::c();
                let mut fill = |color: Color32| {
                    fills.push(egui::Shape::rect_filled(place, 0.0, color));
                };
                let chosen = fx::fade(&ctx, id.with("chosen"), sel, 0.16);
                if chosen > 0.0 {
                    fill(l.selection.gamma_multiply(chosen));
                }
                let end = 1.0 - fx::changed(&ctx, id.with("status"), j.status.is_finished(), 0.9);
                if end > 0.0 && j.status.is_finished() {
                    let color = if j.status == JobStatus::Done {
                        l.done
                    } else {
                        l.failed
                    };
                    fill(color.gamma_multiply(0.30 * end));
                }
                doubled |= r.double_clicked();
                let (_, r) = row.col(|ui| cell(ui, &mut |ui| source_cell(ui, j, muted)));
                doubled |= r.double_clicked();
                let (rect, r) = row.col(|ui| cell(ui, &mut |ui| plan_cell(ui, j, settings)));
                if i < 40 {
                    crate::probe!(&ctx, rect, "plan{i}");
                }
                doubled |= r.double_clicked();
                let (rect, r) = row.col(|ui| cell(ui, &mut |ui| progress_column(ui, j, settings)));
                if i < 40 {
                    crate::probe!(&ctx, rect, "progress{i}");
                }
                doubled |= r.double_clicked();
                let (rect, r) = row.col(|ui| cell(ui, &mut |ui| result_cell(ui, j, muted)));
                if i < 40 {
                    crate::probe!(&ctx, rect, "result{i}");
                }
                doubled |= r.double_clicked();
                let r = row.response();
                if i < 40 {
                    crate::probe!(&ctx, r.rect, "row{i}");
                }
                this.on_row(&r, i, rows, doubled, &mut clicks);
            });
        });
        ui.painter().set(below, egui::Shape::Vec(fills));
        let held = ctx.input(|i| i.pointer.any_down());
        self.fit.measured(&used_widths, held);
        self.thumbs = thumbs;
        self.apply(clicks, rows, out);
    }
}

/// "2560 x 1440, 60 fps, 0:08, HEVC"
fn facts(j: &JobView) -> String {
    let Some(info) = &j.info else {
        return j.source_label();
    };
    let (w, h) = info.display_size();
    let length = match j.cut() {
        Some(c) => format!("{} of {}", time_text(c.length()), fmt_dur(info.duration)),
        None => fmt_dur(info.duration),
    };
    format!(
        "{w} \u{d7} {h}   {} fps   {length}   {}",
        info.fps_text(),
        info.codec.to_uppercase()
    )
}

fn title_galley(ui: &egui::Ui, text: &str, font: FontId, room: f32) -> Arc<egui::Galley> {
    let text = elide_middle(ui, text, &font, room).into_owned();
    ui.painter()
        .layout_no_wrap(text, font, Color32::PLACEHOLDER)
}

/// Under a short list: that more clips can be dropped there.
fn more_room(ui: &egui::Ui, table: Rect, rows: usize) {
    let used = 34.0 + rows as f32 * (ROW_HEIGHT + ui.spacing().item_spacing.y);
    let top = fx::glide(ui.ctx(), Id::unique("more room"), used, 0.2);
    let left = table
        .with_min_y(table.top() + top + 10.0)
        .shrink2(vec2(4.0, 6.0));
    let fits = left.height() >= 90.0;
    let t = fx::fade(ui.ctx(), Id::unique("more room light"), fits, 0.25);
    if t <= 0.0 || left.height() < 30.0 {
        return;
    }
    let l = theme::c();
    let p = ui.painter();
    let dash = Stroke::new(1.0, l.faint.gamma_multiply(0.45 * t));
    for (a, b) in [
        (left.left_top(), left.right_top()),
        (left.right_top(), left.right_bottom()),
        (left.right_bottom(), left.left_bottom()),
        (left.left_bottom(), left.left_top()),
    ] {
        p.extend(egui::Shape::dashed_line(&[a, b], dash, 6.0, 6.0));
    }
    p.text(
        left.center(),
        Align2::CENTER_CENTER,
        "Drop more clips here",
        FontId::proportional(theme::BODY + 1.0),
        l.muted.gamma_multiply(0.8 * t),
    );
}

/// What an empty list shows: where to drop clips.
fn empty(ui: &egui::Ui, rect: Rect) {
    let l = theme::c();
    let p = ui.painter();
    let area = rect.shrink(4.0);
    let c = area.center();
    let dash = Stroke::new(1.5, l.faint.gamma_multiply(0.7));
    let k = area.shrink(1.0);
    for (a, b) in [
        (k.left_top(), k.right_top()),
        (k.right_top(), k.right_bottom()),
        (k.right_bottom(), k.left_bottom()),
        (k.left_bottom(), k.left_top()),
    ] {
        p.extend(egui::Shape::dashed_line(&[a, b], dash, 7.0, 6.0));
    }
    p.text(
        c - vec2(0.0, 44.0),
        Align2::CENTER_CENTER,
        icons::FILM,
        theme::icon(34.0),
        l.muted,
    );
    p.text(
        c + vec2(0.0, 4.0),
        Align2::CENTER_CENTER,
        "Drop your clips here",
        theme::title(24.0),
        l.text_bright,
    );
    p.text(
        c + vec2(0.0, 32.0),
        Align2::CENTER_CENTER,
        "Videos or whole folders",
        FontId::proportional(theme::BODY),
        l.muted,
    );
}

/// The finished file of a row: the result's output, else the kept (partial or intermediate)
/// output a cancelled or failed row reports.
fn output_path(j: &JobView) -> Option<PathBuf> {
    if !j.status.is_finished() {
        return None;
    }
    match &j.result {
        Some(r) if !r.output.as_os_str().is_empty() => Some(r.output.clone()),
        _ if !j.output.is_empty() => Some(PathBuf::from(&*j.output)),
        _ => None,
    }
}

/// Render again, Show in folder, Open output, Copy command, Remove: only what applies.
/// `seconds`: what "last" and "first" take; `cut`: "Cut" was picked for this clip.
fn context_menu(
    ui: &mut egui::Ui,
    jobs: &[&JobView],
    seconds: i64,
    roomy: bool,
    cut: &mut Option<JobId>,
) -> Option<QueueAction> {
    ui.set_min_width(250.0);
    let mut choice = None;
    let item = |ui: &mut egui::Ui, label: &str| {
        let r = ui.button(label);
        crate::probe!(ui.ctx(), r.rect, "menu:{label}");
        r.clicked()
    };
    let again: Vec<JobId> = jobs
        .iter()
        .filter(|j| j.can_render_again())
        .map(|j| j.id)
        .collect();
    if !again.is_empty() && item(ui, "Render again") {
        choice = Some(QueueAction::RenderAgain(again.clone()));
    }
    let first = jobs.first();
    let output = jobs.iter().find_map(|j| output_path(j));
    if !again.is_empty() {
        ui.separator();
    }
    let free: Vec<JobId> = jobs
        .iter()
        .filter(|j| j.can_remove() && j.info.is_some())
        .map(|j| j.id)
        .collect();
    if let Some(id) = free.first() {
        let r = ui.add_enabled(roomy, egui::Button::new("Cut\u{2026}"));
        crate::probe!(ui.ctx(), r.rect, "menu:Cut\u{2026}");
        if r.on_disabled_hover_text("Make the window higher to see the clip's time line")
            .clicked()
        {
            *cut = Some(*id);
        }
        let s = seconds as f64;
        for (label, part) in [
            (format!("Only the last {seconds} s"), Part::Last(s)),
            (format!("Only the first {seconds} s"), Part::First(s)),
        ] {
            if item(ui, &label) {
                choice = Some(QueueAction::SetPart(free.clone(), part));
            }
        }
        if jobs.iter().any(|j| j.cut().is_some()) && item(ui, "Whole clip") {
            choice = Some(QueueAction::SetPart(free.clone(), Part::Whole));
        }
        ui.separator();
    } else if let Some(j) = jobs.iter().find(|j| !j.can_remove()) {
        let text = "Cut\u{2026} (when the render is done)";
        let r = ui.add_enabled(false, egui::Button::new(text));
        crate::probe!(ui.ctx(), r.rect, "menu:locked");
        r.on_disabled_hover_text(cutter::locked_text(j));
        ui.separator();
    }
    // The output's folder when there is one, else the source's.
    let folder_of = output
        .clone()
        .or_else(|| first.map(|j| j.path.to_path_buf()));
    if let Some(p) = folder_of
        && item(ui, "Show in folder")
    {
        choice = Some(QueueAction::Reveal(p));
    }
    if let Some(p) = output
        && item(ui, "Open output")
    {
        choice = Some(QueueAction::Open(p));
    }
    if let Some(j) = first.filter(|j| !j.command.is_empty())
        && item(ui, "Copy command")
    {
        choice = Some(QueueAction::CopyText(j.command.to_string()));
    }
    let removable: Vec<JobId> = jobs
        .iter()
        .filter(|j| j.can_remove())
        .map(|j| j.id)
        .collect();
    if !removable.is_empty() {
        ui.separator();
        if item(ui, "Remove") {
            choice = Some(QueueAction::Remove(removable));
        }
    }
    choice
}

/// A cell's text, elided in the middle (`Qt::ElideMiddle`), so the end of a long file name
/// (its extension) and of the other texts stays visible. Returns whether it was cut.
fn cell_label(ui: &mut egui::Ui, text: &str, color: Color32) -> (egui::Response, bool) {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let shown = elide_middle(ui, text, &font, ui.available_width());
    let cut = matches!(shown, Cow::Owned(_));
    // `truncate` as well: rounding can leave the elided text a fraction too wide.
    let r = ui.add(egui::Label::new(RichText::new(shown.as_ref()).color(color)).truncate());
    (r, cut)
}

/// `text` shortened to `max` points by cutting out its middle (`…`). Sums glyph advances in
/// one pass instead of laying out candidates: table cells call this every frame while a
/// list scrolls. Kerning is ignored, hence a small safety margin (the label also truncates).
fn elide_middle<'a>(ui: &egui::Ui, text: &'a str, font: &FontId, max: f32) -> Cow<'a, str> {
    ui.ctx().fonts_mut(|f| {
        let widths: Vec<f32> = text.chars().map(|c| f.glyph_width(font, c)).collect();
        if max <= 0.0 || widths.iter().sum::<f32>() <= max {
            return Cow::Borrowed(text);
        }
        let budget = max - f.glyph_width(font, '…') - 2.0;
        let chars: Vec<char> = text.chars().collect();
        let (mut left, mut right) = (0, chars.len());
        let mut used = 0.0;
        let mut from_left = true;
        while left < right {
            let i = if from_left { left } else { right - 1 };
            if used + widths[i] > budget {
                break;
            }
            used += widths[i];
            if from_left {
                left += 1;
            } else {
                right -= 1;
            }
            from_left = !from_left;
        }
        let mut out: String = chars[..left].iter().collect();
        out.push('…');
        out.extend(&chars[right..]);
        Cow::Owned(out)
    })
}

fn file_cell(ui: &mut egui::Ui, j: &JobView, pic: Option<Pic>, sel: bool) {
    let pic_h = PICTURE_HEIGHT;
    let l = theme::c();
    ui.add_space(8.0);
    let (r, _) = ui.allocate_exact_size(vec2((pic_h * 16.0 / 9.0).round(), pic_h), Sense::hover());
    let on = fx::fade(ui.ctx(), Id::unique(("chosen row", j.id)), sel, 0.15);
    if on > 0.0 {
        let h = (pic_h + 6.0) * on;
        let x = r.left() - 8.0;
        ui.painter().rect_filled(
            Rect::from_center_size(pos2(x, r.center().y), vec2(3.0, h)),
            1.5,
            l.accent,
        );
    }
    ui.painter().rect_filled(r, l.round.min(4), l.field);
    if let Some(pic) = pic {
        let t = fx::appear(ui.ctx(), Id::unique(("row picture", j.id)), 0.0, 0.3);
        let tint = Color32::WHITE.gamma_multiply(t);
        let round = f32::from(l.round.min(4));
        // it comes closer while the mouse is on its row
        let row = ui.max_rect().y_range();
        let list = ui.ctx().data(|d| d.get_temp::<Rect>(Id::unique("list")));
        let hot = ui
            .input(|i| i.pointer.hover_pos())
            .is_some_and(|p| row.contains(p.y) && list.is_some_and(|l| l.contains(p)));
        let near = fx::fade(ui.ctx(), Id::unique(("row near", j.id)), hot, 0.2);
        fx::picture(
            ui.painter(),
            r,
            round,
            pic.sharp.id(),
            fx::cover(r, 1.0 + 0.12 * near),
            tint,
        );
    }
    cutter::mark(ui.painter(), r, j);
    ui.add_space(4.0);
    cell_label(ui, &j.name, l.text).0.on_hover_ui(|ui| {
        ui.label(j.path.display().to_string());
    });
}

fn source_cell(ui: &mut egui::Ui, j: &JobView, muted: Color32) {
    let r = match &j.job_info() {
        // The longest of `details_variants` that fits: the duration goes first, then the
        // codec; size, "portrait" and "HDR" stay (the tooltip has everything).
        Some(info) => {
            let variants = info.details_variants();
            let font = egui::TextStyle::Body.resolve(ui.style());
            let room = ui.available_width() - 2.0;
            let fits = |t: &str| {
                ui.ctx()
                    .fonts_mut(|f| t.chars().map(|c| f.glyph_width(&font, c)).sum::<f32>())
                    <= room
            };
            let text = variants.iter().find(|t| fits(t)).unwrap_or(&variants[3]);
            cell_label(ui, text, muted).0
        }
        None => {
            let text = j.source_label();
            let text = if text.is_empty() {
                "-".to_owned()
            } else {
                text
            };
            cell_label(ui, &text, muted).0
        }
    };
    if let Some(info) = &j.info {
        r.on_hover_ui(|ui| {
            let mut tip = vec![
                format!(
                    "{}x{} @ {} fps ({})",
                    info.width,
                    info.height,
                    info.fps_text(),
                    info.fps
                ),
                format!(
                    "Video: {}{}",
                    info.codec,
                    info.pixel_format
                        .as_deref()
                        .map(|p| format!(" ({p})"))
                        .unwrap_or_default()
                ),
                format!(
                    "Audio: {}",
                    if info.audio_codecs.len() > 1 {
                        format!(
                            "{} tracks ({})",
                            info.audio_codecs.len(),
                            info.audio_codecs.join(", ")
                        )
                    } else {
                        info.audio_codec.clone().unwrap_or_else(|| "none".into())
                    }
                ),
                format!("Length: {}", fmt_dur(info.duration)),
            ];
            if let Some(c) = j.cut() {
                tip.push(format!(
                    "Only {} to {} is rendered",
                    time_text(c.start),
                    time_text(c.end)
                ));
            }
            let (dw, dh) = info.display_size();
            if info.rotation != 0 {
                tip.push(format!(
                    "Rotated {} degrees: plays as {dw}x{dh} (portrait when taller than wide)",
                    info.rotation
                ));
            }
            if info.is_hdr() {
                tip.push(format!(
                    "HDR ({}): Classic keeps it with HEVC or AV1; Flow blur tone-maps it to SDR",
                    info.color_transfer.as_deref().unwrap_or("?")
                ));
            }
            if info.interlaced() {
                tip.push("Interlaced: deinterlaced before the blur".into());
            }
            if info.variable_frame_rate {
                tip.push(format!(
                    "Irregular frame timing: rendered at {} fps",
                    info.fps_text()
                ));
            }
            if info.size_bytes > 0 {
                tip.push(format!("Size: {}", fmt_size(info.size_bytes)));
            }
            ui.label(tip.join("\n"));
        });
    }
}

/// Shorter forms of a Blur plan text (`plan_summary`), longest first, as the Source column
/// picks among `details_variants`: "samples" and "QP" go first, then "Flow blur" becomes
/// "Flow" and the rate loses " fps", then the codec goes, then the sample count (the tooltip
/// has the full text).
fn plan_variants(text: &str) -> [String; 5] {
    let v1 = text.replace(" samples", "").replace(" QP ", " ");
    let v2 = v1.replacen("Flow blur", "Flow", 1);
    let v2 = v2.strip_suffix(" fps").map_or(v2.clone(), str::to_owned);
    let (body, arrow) = match v2.split_once(" \u{2192} ") {
        Some((b, a)) => (b, format!(" \u{2192} {a}")),
        None => (v2.as_str(), String::new()),
    };
    let parts: Vec<&str> = body.split(" \u{b7} ").collect();
    let v3 = if parts.len() > 2 {
        format!("{}{arrow}", parts[..parts.len() - 1].join(" \u{b7} "))
    } else {
        v2.clone()
    };
    // Last: the engine/multiplier and the blur amount or mixer only.
    let v4 = if parts.len() > 3 {
        format!("{} \u{b7} {}{arrow}", parts[0], parts[parts.len() - 2])
    } else {
        v3.clone()
    };
    [text.to_owned(), v1, v2, v3, v4]
}

fn plan_cell(ui: &mut egui::Ui, j: &JobView, settings: &Settings) {
    let text = j.plan_label(settings);
    let variants = plan_variants(&text);
    let font = egui::TextStyle::Body.resolve(ui.style());
    let room = ui.available_width() - 2.0;
    let fits = |t: &str| {
        ui.ctx()
            .fonts_mut(|f| t.chars().map(|c| f.glyph_width(&font, c)).sum::<f32>())
            <= room
    };
    let pick = variants.iter().position(|t| fits(t)).unwrap_or(4);
    let (r, cut) = cell_label(ui, &variants[pick], theme::c().cell);
    let cut = cut || pick > 0;
    if j.run.is_some() {
        r.on_hover_text(format!("{text}\n(the settings this clip was started with)"));
    } else if cut {
        r.on_hover_text(text);
    }
}

fn progress_column(ui: &mut egui::Ui, j: &JobView, settings: &Settings) {
    // A clip the chosen engine/codec cannot render: say what to change, now, not when the
    // render starts (follows the settings as they change).
    if let Some((error, fix)) = j.support_problem(settings) {
        let short = fix.trim_start_matches("Use ");
        let id = Id::unique(("state", j.id));
        let (r, _) = status_cell(
            ui,
            id,
            icons::FAILED,
            theme::c().warn,
            None,
            &[fix, short],
            None,
        );
        r.on_hover_text(error);
        return;
    }
    let l = theme::c();
    let (icon, fraction, color) = match j.status {
        JobStatus::Rendering | JobStatus::Remuxing => ("", Some(j.progress as f32), l.accent),
        JobStatus::Done => (icons::DONE, None, l.done_text),
        JobStatus::Failed => (icons::FAILED, None, l.error),
        JobStatus::Cancelled => (icons::CANCELLED, None, l.cancelled),
        _ => (icons::WAITING, None, l.muted),
    };
    // A narrow column: the percentage and speed, or the percentage alone.
    let label = j.progress_label();
    let pace = crate::meter::pace([j], settings);
    let full = match &pace {
        Some(_) => label.split(" \u{b7} ").next().unwrap_or_default(),
        None => &label,
    };
    let mut texts = vec![full];
    let pct;
    if j.status.is_active() {
        pct = format!("{:.0}%", (j.progress.clamp(0.0, 1.0) * 100.0).floor());
        // (once with the speed, once alone)
        texts.extend([pct.as_str(), pct.as_str()]);
    }
    let id = Id::unique(("state", j.id));
    let short = pace.map(|p| move |m| p.short(m));
    let short = short
        .as_ref()
        .map(|f| f as &dyn Fn(crate::meter::Meter) -> String);
    let (r, shortened) = status_cell(ui, id, icon, color, fraction, &texts, short);
    let mut tip = Vec::new();
    if shortened {
        tip.push(label.clone());
    }
    if j.status == JobStatus::Rendering
        && let Some(eta) = j.eta
    {
        tip.push(format!("{} left", fmt_dur(eta)));
    }
    if matches!(j.status, JobStatus::Failed | JobStatus::Cancelled) && !j.error.is_empty() {
        tip.push(j.error.to_string());
    }
    if !tip.is_empty() {
        r.on_hover_text(tip.join("\n"));
    }
}

fn result_cell(ui: &mut egui::Ui, j: &JobView, muted: Color32) {
    let text = j.result_label();
    match (j.status, &j.result) {
        (JobStatus::Done, Some(r)) => {
            cell_label(ui, &text, theme::c().cell).0.on_hover_ui(|ui| {
                let mut tip = vec![format!("Output: {}", r.output.display())];
                tip.push(format!("Size: {}", fmt_size(r.size_bytes)));
                tip.push(format!(
                    "Took {} ({:.1}x realtime)",
                    fmt_dur(r.elapsed.as_secs_f64()),
                    r.speed
                ));
                ui.label(tip.join("\n"));
            });
        }
        (JobStatus::Failed, _) => {
            let (r, _) = cell_label(ui, &text, theme::c().error);
            if !j.error.is_empty() {
                r.on_hover_text(&*j.error);
            }
        }
        (JobStatus::Cancelled, _) if !j.output.is_empty() => {
            cell_label(ui, "partial", muted)
                .0
                .on_hover_text(format!("Kept what was rendered: {}", j.output));
        }
        _ => {
            cell_label(ui, &text, theme::c().cell);
        }
    }
}

#[cfg(feature = "selftest")]
impl QueueView {
    pub fn test_cutter(&mut self) -> &mut Cutter {
        &mut self.cutter
    }
    pub fn test_cutter_ref(&self) -> &Cutter {
        &self.cutter
    }
    pub fn test_current(&self) -> Option<JobId> {
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_variants_shorten_in_steps() {
        let v = plan_variants(
            "Flow blur \u{b7} 32 samples \u{b7} 100% \u{b7} H.265 QP 28 \u{2192} 60 fps",
        );
        assert_eq!(
            v[1],
            "Flow blur \u{b7} 32 \u{b7} 100% \u{b7} H.265 28 \u{2192} 60 fps"
        );
        assert_eq!(
            v[2],
            "Flow \u{b7} 32 \u{b7} 100% \u{b7} H.265 28 \u{2192} 60"
        );
        assert_eq!(v[3], "Flow \u{b7} 32 \u{b7} 100% \u{2192} 60");
        assert_eq!(v[4], "Flow \u{b7} 100% \u{2192} 60");
        let v = plan_variants("4\u{d7} \u{b7} Linear \u{b7} H.264 QP 28");
        assert_eq!(v[2], "4\u{d7} \u{b7} Linear \u{b7} H.264 28");
        assert_eq!(v[3], "4\u{d7} \u{b7} Linear");
        assert_eq!(v[4], v[3]);
    }

    #[test]
    fn columns_follow_the_window_and_the_user() {
        let mut f = ColumnFit::default();
        let sum = |w: [f32; 4]| w.iter().sum::<f32>();
        let show = |f: &mut ColumnFit, width: f32| {
            let (w, reset) = f.plan(width, 60.0);
            for _ in 0..6 {
                assert_eq!(f.plan(width, 60.0), (w, false));
                f.measured(&[width - 60.0 - sum(w), w[0], w[1], w[2], w[3]], false);
            }
            (w, reset)
        };
        assert!(!show(&mut f, 940.0).1);
        // a little narrower, wider, much wider: always within the table
        for width in [885.0, 900.0, 1380.0, 560.0, 940.0] {
            let (w, reset) = show(&mut f, width);
            assert!(
                reset && sum(w) + FILE_MIN <= width - 60.0 + 0.5,
                "{width}: {w:?}"
            );
        }
        // dragged columns stay
        let mine = [200.0, 100.0, 150.0, 110.0];
        f.measured(&[320.0, 200.0, 100.0, 150.0, 110.0], true);
        assert!(f.dragged.is_none(), "not before it is let go");
        f.measured(&[320.0, 200.0, 100.0, 150.0, 110.0], false);
        assert_eq!(f.plan(940.0, 60.0), (mine, true));
        assert_eq!(show(&mut f, 1000.0).0, mine);
        // until they no longer fit
        assert_ne!(show(&mut f, 700.0).0, mine);
    }

    #[test]
    fn columns_fit_the_room_and_keep_their_minimums() {
        assert_eq!(fit_columns(700.0), COL_PREF);
        assert!(
            fit_columns(10_000.0)
                .iter()
                .zip(COL_PREF)
                .all(|(w, p)| *w >= p)
        );
        for room in [700.0, 600.0, 450.0, 400.0, 360.0] {
            let w = fit_columns(room);
            let sum: f32 = w.iter().sum();
            assert!(sum <= room + 0.01, "{room}: {w:?} adds up to {sum}");
            for (a, min) in w.iter().zip(COL_MIN) {
                assert!(*a >= min, "{room}: {w:?} below the minimums");
            }
        }
        // Less room than the minimums: the minimums win.
        assert_eq!(fit_columns(100.0), COL_MIN);
    }
}
