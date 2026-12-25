//! Choosing the part of a clip to render, in the viewer: a strip of its frames with two handles,
//! "first" and "last" some seconds, or two times to type.

use crate::fx;
use crate::theme::{self, icons};
use crate::thumbs::{STRIP_FRAMES, Thumbs, What};
use crate::widgets::{Segment, icon_button, segmented_sized, spin_i64};
use egui::{
    Align2, Color32, CornerRadius, CursorIcon, Id, Key, Modifiers, Rect, Sense, Stroke, StrokeKind,
    TextEdit, Vec2, pos2, vec2,
};
use fmb_core::{Cut, PART_MIN, Part, parse_time, time_text};
use fmb_queue::{JobId, JobView};
use std::time::Duration;

/// Height of the controls and the strip together.
pub const HEIGHT: f32 = STRIP + 10.0 + 32.0;
const STRIP: f32 = 50.0;
/// Width of a handle.
const GRIP: f32 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Grab {
    #[default]
    Start,
    End,
    /// The part as a whole, held at this many milliseconds after its start.
    Middle(i64),
}

pub struct Cutter {
    pub open: bool,
    /// What "first" and "last" take, in seconds.
    pub seconds: i64,
    /// The handle moved last: the viewer shows its frame.
    grab: Grab,
    /// When a handle last moved, and where: the exact frame is read once it rests.
    moved: (f64, u32),
    /// What is being typed in the two time fields.
    typed: [String; 2],
    /// A time field lost the keyboard in this frame (Enter and Escape were meant for it).
    left_field: bool,
    /// When someone last tried to cut a clip that is being rendered.
    refused: f64,
}

impl Default for Cutter {
    fn default() -> Self {
        Self {
            open: false,
            seconds: 30,
            grab: Grab::Start,
            moved: (0.0, 0),
            typed: Default::default(),
            left_field: false,
            refused: f64::MIN,
        }
    }
}

/// What the cutter changed.
pub enum Choice {
    This(JobId, Part),
    All(Part),
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Whole,
    First,
    Last,
    Between,
}

impl Cutter {
    /// The time whose frame the viewer shows while the cutter is open, in milliseconds, and
    /// whether the handle rests there.
    pub fn showing(&self, ctx: &egui::Context, j: &JobView) -> Option<(u32, bool)> {
        let length = j.info.as_ref()?.duration;
        let cut = whole_or_cut(j, length);
        let frame = 1.0 / fps(j);
        let at = match self.grab {
            // the last frame that is still in it
            Grab::End => cut.end - frame,
            _ => cut.start,
        };
        let ms = (at.max(0.0) * 1000.0).round() as u32;
        let rests = ctx.time() - self.moved.0 > 0.12;
        if !rests {
            ctx.request_repaint_after(Duration::from_millis(130));
        }
        Some((ms, rests))
    }

    /// Draws the controls and the strip into `area` ([`HEIGHT`] high).
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        area: Rect,
        j: &JobView,
        thumbs: &mut Thumbs,
        several: bool,
    ) -> Option<Choice> {
        let length = j.info.as_ref()?.duration;
        let free = j.can_remove();
        // readable over any picture
        let wide = area.expand2(vec2(14.0, 0.0));
        let p = ui.painter();
        let shade = Color32::from_black_alpha(150);
        let mid = wide.top() + 16.0;
        let up = wide.with_min_y(wide.top() - 26.0).with_max_y(mid);
        fx::gradient_down(p, up, Color32::TRANSPARENT, shade);
        fx::gradient_down(p, wide.with_min_y(mid), shade, Color32::TRANSPARENT);
        let mut part = None;
        let mut all = false;
        let top = Rect::from_min_size(area.min, vec2(area.width(), 32.0));
        let mut row = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("cut controls")
                .max_rect(top)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        self.left_field = false;
        // While the clip is in a run a lock stands where the controls are.
        let id = Id::unique("cut locked");
        let shown = fx::changed(ui.ctx(), id, free, 0.25);
        row.scope(|ui| {
            ui.multiply_opacity(shown);
            if free {
                part = self.controls(ui, j, length);
            } else {
                locked(ui, &locked_text(j), self.refused);
            }
        });
        let right = egui::Layout::right_to_left(egui::Align::Center);
        row.with_layout(right, |ui| {
            let r = icon_button(ui, icons::DONE, "Done", false);
            crate::probe_ui!(ui, r, "cut:done");
            // (a menu, a dialog or a time field gets these keys first)
            let ours = !self.left_field && keys_are_ours(ui.ctx());
            let enter = ours
                && ui.input_mut(|i| {
                    i.consume_key(Modifiers::NONE, Key::Enter)
                        || i.consume_key(Modifiers::NONE, Key::Escape)
                });
            if r.clicked() || enter {
                self.open = false;
            }
            // (in a small window there is less room beside the times)
            let text = match ui.available_width() {
                w if w >= 140.0 => "Use for all clips",
                w if w >= 86.0 => "For all",
                _ => "",
            };
            if free && several && !text.is_empty() {
                let r = icon_button(ui, "", text, true)
                    .on_hover_text("Every clip in the list gets this part (\u{201c}last 30 s\u{201d} fits clips of any length)");
                crate::probe_ui!(ui, r, "cut:all");
                all = r.clicked();
            }
        });
        let strip = Rect::from_min_max(pos2(area.left(), area.bottom() - STRIP), area.max);
        if let Some(p) = self.strip(ui, strip, j, length, thumbs, free) {
            part = Some(p);
        }
        match part {
            Some(p) => Some(Choice::This(j.id, p)),
            None if all => Some(Choice::All(j.part)),
            None => None,
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, j: &JobView, length: f64) -> Option<Part> {
        let kind = match j.part {
            Part::Whole => Kind::Whole,
            Part::First(_) => Kind::First,
            Part::Last(_) => Kind::Last,
            Part::Between(..) => Kind::Between,
        };
        let cut = whole_or_cut(j, length);
        let item = |value, label, tooltip| Segment {
            value,
            label,
            tooltip,
            enabled: true,
        };
        let items = [
            item(Kind::Whole, "Whole clip", "Render all of it"),
            item(Kind::First, "First", "Render only the first seconds"),
            item(Kind::Last, "Last", "Render only the last seconds"),
            item(
                Kind::Between,
                "From \u{2013} to",
                "Render from one time to another",
            ),
        ];
        let mut out = None;
        if let Some(k) = segmented_sized(ui, Some(kind), None, &items, &[84.0, 54.0, 54.0, 84.0])
            && k != kind
        {
            let s = self.seconds as f64;
            out = Some(match k {
                Kind::Whole => Part::Whole,
                Kind::First => Part::First(s),
                Kind::Last => Part::Last(s),
                Kind::Between => Part::Between(cut.start, cut.end),
            });
            self.grab = if k == Kind::First {
                Grab::End
            } else {
                Grab::Start
            };
        }
        ui.add_space(4.0);
        // what belongs to the choice comes in with it
        let id = Id::unique("cut kind");
        let t = fx::changed(ui.ctx(), id, kind as u8, 0.2);
        ui.multiply_opacity(t);
        match kind {
            Kind::Whole => {}
            Kind::First | Kind::Last => {
                let mut s = match j.part {
                    Part::First(s) | Part::Last(s) => s.round() as i64,
                    _ => self.seconds,
                };
                // (more than the clip has is fine, and must not be taken for an edit)
                let top = (length.ceil() as i64).max(1).max(s);
                let r = spin_i64(ui, &mut s, 1..=top, 5, " s");
                crate::probe_ui!(ui, r, "cut:seconds");
                if r.changed() {
                    self.seconds = s;
                    let s = s as f64;
                    out = Some(if kind == Kind::First {
                        Part::First(s)
                    } else {
                        Part::Last(s)
                    });
                }
            }
            Kind::Between => {
                for (k, now) in [cut.start, cut.end].into_iter().enumerate() {
                    if k == 1 {
                        ui.label("to");
                    }
                    let id = Id::unique(("cut time", k));
                    if !ui.memory(|m| m.has_focus(id)) {
                        self.typed[k] = time_text(now);
                    }
                    let r = ui.add(
                        TextEdit::singleline(&mut self.typed[k])
                            .id(id)
                            .align(egui::Align2::CENTER_CENTER)
                            .desired_width(56.0),
                    );
                    crate::probe_ui!(ui, r, "cut:time{k}");
                    let r = r.on_hover_text("A time in the clip, like 0:31 or 1:02.5");
                    self.left_field |= r.lost_focus();
                    if r.lost_focus()
                        && !ui.input(|i| i.key_pressed(Key::Escape))
                        && let Some(p) = self.typed_part(k, cut, length)
                    {
                        out = Some(p);
                        self.grab = if k == 0 { Grab::Start } else { Grab::End };
                    }
                }
            }
        }
        out
    }

    /// The part with what stands in time field `k`; `None` when that is no time, not a new one,
    /// or not between the clip's start and end.
    fn typed_part(&self, k: usize, cut: Cut, length: f64) -> Option<Part> {
        let t = parse_time(&self.typed[k])?;
        let (now, part) = if k == 0 {
            (cut.start, (t, cut.end))
        } else {
            (cut.end, (cut.start, t.min(length)))
        };
        let fits = part.0 >= 0.0 && part.1 - part.0 >= PART_MIN;
        (fits && (t - now).abs() > 0.05).then_some(Part::Between(part.0, part.1))
    }

    /// A time that is typed but not taken yet (Ctrl+Enter renders without leaving the field).
    pub fn pending(&self, ctx: &egui::Context, j: &JobView) -> Option<Part> {
        let length = j.info.as_ref()?.duration;
        let k = (0..2).find(|&k| ctx.memory(|m| m.has_focus(Id::unique(("cut time", k)))))?;
        self.typed_part(k, whole_or_cut(j, length), length)
    }

    fn strip(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        j: &JobView,
        length: f64,
        thumbs: &mut Thumbs,
        free: bool,
    ) -> Option<Part> {
        let l = theme::c();
        let ctx = ui.ctx().clone();
        crate::probe!(&ctx, rect, "cut:strip");
        // the handles stand outside the frames, so both ends of the clip can be reached
        let film = rect.shrink2(vec2(GRIP, 0.0));
        let x_of = |t: f64| film.left() + film.width() * (t / length) as f32;
        let t_of = |x: f32| {
            let t = f64::from((x - film.left()) / film.width()).clamp(0.0, 1.0) * length;
            let f = fps(j);
            ((t * f).round() / f).min(length)
        };
        let cut = whole_or_cut(j, length);

        let r = ui.interact(
            rect,
            ui.scope_id().with(("cut strip", j.id)),
            Sense::click_and_drag(),
        );
        if !free && (r.clicked() || r.drag_started()) {
            self.refused = ctx.time();
        }
        let mut now = cut;
        let mut moved = false;
        if free {
            if r.drag_started() || r.clicked() {
                let at = ctx
                    .input(|i| i.pointer.press_origin())
                    .or(r.interact_pointer_pos());
                if let Some(at) = at {
                    let (a, b) = (x_of(cut.start) - GRIP / 2.0, x_of(cut.end) + GRIP / 2.0);
                    let near = GRIP + 2.0;
                    let whole = cut.start <= 0.0 && cut.end >= length;
                    self.grab = if (at.x - a).abs() <= near && (at.x - a).abs() <= (at.x - b).abs()
                    {
                        Grab::Start
                    } else if (at.x - b).abs() <= near {
                        Grab::End
                    } else if at.x > a && at.x < b && !whole && !r.clicked() {
                        Grab::Middle(((t_of(at.x) - cut.start) * 1000.0) as i64)
                    } else if (at.x - a).abs() < (at.x - b).abs() {
                        Grab::Start
                    } else {
                        Grab::End
                    };
                    moved = r.clicked();
                }
            }
            moved |= r.dragged();
            if moved && let Some(at) = r.interact_pointer_pos() {
                let t = t_of(at.x);
                match self.grab {
                    Grab::Start => now.start = t.min(cut.end - PART_MIN).max(0.0),
                    Grab::End => now.end = t.max(cut.start + PART_MIN).min(length),
                    Grab::Middle(ms) => {
                        let start = t - ms as f64 / 1000.0;
                        now.start = start.min(length - cut.length()).max(0.0);
                        now.end = now.start + cut.length();
                    }
                }
            }
            // one frame (with Shift: a second) at a time
            if keys_are_ours(&ctx) || ctx.memory(|m| m.has_focus(r.id)) {
                let step = ctx.input_mut(|i| {
                    let mut s = 0.0;
                    for (key, sign) in [(Key::ArrowLeft, -1.0), (Key::ArrowRight, 1.0)] {
                        s += sign * i.count_and_consume_key(Modifiers::NONE, key) as f64 / fps(j);
                        s += sign * i.count_and_consume_key(Modifiers::SHIFT, key) as f64;
                    }
                    s
                });
                if step != 0.0 {
                    moved = true;
                    match self.grab {
                        Grab::End => {
                            now.end = (cut.end + step).max(cut.start + PART_MIN).min(length);
                        }
                        _ => now.start = (cut.start + step).min(cut.end - PART_MIN).max(0.0),
                    }
                }
            }
        }
        let changed = moved && now != cut;
        if changed {
            self.moved = (ctx.time(), 0);
        }
        let hover = r.hover_pos();
        if let Some(h) = hover {
            let (a, b) = (x_of(now.start) - GRIP / 2.0, x_of(now.end) + GRIP / 2.0);
            let on = (h.x - a).abs() <= GRIP || (h.x - b).abs() <= GRIP;
            ctx.set_cursor_icon(if !free {
                CursorIcon::NotAllowed
            } else if on {
                CursorIcon::ResizeHorizontal
            } else {
                CursorIcon::PointingHand
            });
        }
        if r.dragged() && free {
            ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
        }

        // The handles glide to where a button or a typed time puts them.
        let held = r.dragged() || r.is_pointer_button_down_on() || moved;
        let quick = if held { 0.0 } else { 0.18 };
        let at = |t: f64, k: &str| {
            let id = Id::unique(("cut handle", k));
            film.left() + fx::glide(&ctx, id, x_of(t) - film.left(), quick)
        };
        let (a, b) = (at(now.start, "start"), at(now.end, "end"));
        let on = |x: f32| free && hover.is_some_and(|h| (h.x - x).abs() <= GRIP);
        let warm = [(a - GRIP / 2.0, "start"), (b + GRIP / 2.0, "end")]
            .map(|(x, k)| fx::fade(&ctx, Id::unique(("cut handle light", k)), on(x), 0.14));

        // the frames
        let p = ui.painter().clone();
        p.rect_filled(rect, l.round, Color32::from_black_alpha(130));
        let clip = p.with_clip_rect(film.intersect(p.clip_rect()));
        let w = film.width() / STRIP_FRAMES as f32;
        for i in 0..STRIP_FRAMES {
            let cell = Rect::from_min_size(
                pos2(film.left() + w * i as f32, film.top()),
                vec2(w + 0.5, film.height()),
            );
            if let Some(pic) = thumbs.get(j, What::Strip(i)) {
                let id = Id::unique(("strip", j.id, i));
                let t = fx::appear(&ctx, id, 0.0, 0.25);
                let tint = Color32::WHITE.gamma_multiply(t);
                fx::picture(&clip, cell, 0.0, pic.sharp.id(), fx::cover(cell, 1.0), tint);
            }
        }
        // what is left out is dark
        let dark = Color32::from_black_alpha(175);
        p.rect_filled(film.with_max_x(a), 0.0, dark);
        p.rect_filled(film.with_min_x(b), 0.0, dark);
        // nothing to take hold of while it is rendered
        let shut = fx::fade(&ctx, Id::unique("cut shut"), !free, 0.25);
        p.rect_filled(film, 0.0, Color32::from_black_alpha((120.0 * shut) as u8));
        // the part: a frame with two handles
        let color = fx::mix(l.accent, l.faint, shut);
        let frame = Rect::from_min_max(pos2(a - GRIP, rect.top()), pos2(b + GRIP, rect.bottom()));
        p.rect_stroke(frame, l.round, Stroke::new(2.5, color), StrokeKind::Inside);
        let k = l.round;
        for (x, left) in [(a - GRIP, true), (b, false)] {
            let warm = warm[usize::from(!left)];
            let color = fx::mix(color, Color32::WHITE, 0.35 * warm);
            let h = Rect::from_min_size(pos2(x, rect.top()), Vec2::new(GRIP, rect.height()));
            let h = h.expand2(vec2(1.5 * warm, 2.0 * warm));
            let round = if left {
                CornerRadius {
                    nw: k,
                    sw: k,
                    ne: 0,
                    se: 0,
                }
            } else {
                CornerRadius {
                    nw: 0,
                    sw: 0,
                    ne: k,
                    se: k,
                }
            };
            p.rect_filled(h, round, color);
            let c = h.center();
            let grip = Stroke::new(2.0, l.on_accent.gamma_multiply(1.0 - shut));
            p.vline(c.x, c.y - 8.0..=c.y + 8.0, grip);
        }
        if shut > 0.0 {
            let ink = Color32::WHITE.gamma_multiply(0.9 * shut);
            let font = theme::icon(20.0);
            p.text(film.center(), Align2::CENTER_CENTER, icons::LOCK, font, ink);
        }
        // their times
        let font = theme::semi(theme::SMALL);
        let wide = b - a > 110.0;
        for (t, x, inner) in [
            (now.start, a, Align2::LEFT_BOTTOM),
            (now.end, b, Align2::RIGHT_BOTTOM),
        ] {
            let left = inner == Align2::LEFT_BOTTOM;
            let inside = wide == left;
            let g = p.layout_no_wrap(time_text(t), font.clone(), Color32::WHITE);
            let out = GRIP + 5.0;
            let at = if inside {
                x + if left { 5.0 } else { out }
            } else {
                x - g.size().x - if left { out } else { 5.0 }
            };
            let at = at.clamp(
                film.left() + 3.0,
                (film.right() - g.size().x - 3.0).max(film.left()),
            );
            let r = Rect::from_min_size(pos2(at, rect.bottom() - g.size().y - 5.0), g.size());
            p.rect_filled(
                r.expand2(vec2(4.0, 1.5)),
                3.0,
                Color32::from_black_alpha(170),
            );
            p.galley(r.min, g, Color32::WHITE);
        }
        // the time under the mouse
        if let Some(h) = hover.filter(|_| !r.dragged()) {
            let x = h.x.clamp(film.left(), film.right());
            p.vline(
                x,
                rect.y_range(),
                Stroke::new(1.0, Color32::from_white_alpha(150)),
            );
            let text = if free {
                time_text(t_of(x))
            } else {
                locked_text(j)
            };
            r.on_hover_text_at_pointer(text);
        }
        changed.then_some(Part::Between(now.start, now.end))
    }
}

/// Why the clip can't be cut now.
pub fn locked_text(j: &JobView) -> String {
    let why = if j.status == fmb_queue::JobStatus::Queued {
        "This clip is waiting to be rendered"
    } else if j.status.is_finished() {
        "This render isn't over yet"
    } else {
        "This clip is being rendered"
    };
    format!("{why}. You can cut it when the render is done.")
}

/// The note with the lock; it jumps when someone tries anyway (`refused`: when that was).
fn locked(ui: &mut egui::Ui, text: &str, refused: f64) {
    let l = theme::c();
    let since = (ui.ctx().time() - refused) as f32;
    let shake = if fx::on() && since < 0.4 {
        ui.ctx().request_repaint();
        (since * 45.0).sin() * 7.0 * (1.0 - since / 0.4)
    } else {
        0.0
    };
    let hot = (1.0 - since / 0.8).clamp(0.0, 1.0);
    let ink = fx::mix(l.text, l.warn, hot);
    let by = egui::emath::TSTransform::from_translation(vec2(shake, 0.0));
    if hot > 0.0 {
        ui.ctx().request_repaint_after(Duration::from_millis(30));
    }
    ui.with_visual_transform(by, |ui| {
        let r = egui::Frame::new()
            .fill(Color32::from_black_alpha(120))
            .corner_radius(l.radius)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let icon = egui::RichText::new(icons::LOCK).font(theme::icon(13.0));
                ui.add(egui::Label::new(icon.color(ink)).selectable(false));
                let text = egui::RichText::new(text).color(ink);
                ui.add(egui::Label::new(text).selectable(false).truncate());
            });
        crate::probe!(ui.ctx(), r.response.rect, "cut:locked");
    });
}

/// No field, menu or dialog has the keyboard.
fn keys_are_ours(ctx: &egui::Context) -> bool {
    !egui::Popup::is_any_open(ctx)
        && ctx.memory(|m| m.focused().is_none() && m.top_modal_layer().is_none())
}

fn fps(j: &JobView) -> f64 {
    let f = j.info.as_ref().map_or(0.0, |i| i.fps.to_f64());
    if f > 1.0 { f } else { 30.0 }
}

fn whole_or_cut(j: &JobView, length: f64) -> Cut {
    j.cut().unwrap_or(Cut {
        start: 0.0,
        end: length,
    })
}

/// The part as a line under a picture `rect` in the list.
pub fn mark(p: &egui::Painter, rect: Rect, j: &JobView) {
    let (Some(cut), Some(info)) = (j.cut(), &j.info) else {
        return;
    };
    let line = Rect::from_min_max(pos2(rect.left(), rect.bottom() - 4.0), rect.max);
    let ctx = p.ctx();
    let id = Id::unique(("cut mark", j.id));
    p.rect_filled(line, 0.0, Color32::from_black_alpha(170));
    let x = |t: f64, k: &str| {
        let t = (t / info.duration) as f32;
        line.left() + line.width() * fx::glide(ctx, id.with(k), t, 0.25)
    };
    let part = Rect::from_min_max(
        pos2(x(cut.start, "a"), line.top()),
        pos2(x(cut.end, "b").max(x(cut.start, "a") + 2.0), line.bottom()),
    );
    p.rect_filled(part, 0.0, theme::c().accent);
}
