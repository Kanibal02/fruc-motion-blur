//! How fast a render goes, in one of three ways: times realtime, frames per second, or which
//! frame it is at. A click on it anywhere changes it everywhere; the new one rolls in.

use crate::fx;
use egui::{Color32, FontId, Id, Rect, Sense, pos2, vec2};
use fmb_core::Settings;
use fmb_queue::{JobStatus, JobView};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum Meter {
    #[default]
    Speed,
    Fps,
    Frame,
}

impl Meter {
    const ALL: [Meter; 3] = [Meter::Speed, Meter::Fps, Meter::Frame];

    pub fn key(self) -> &'static str {
        match self {
            Meter::Speed => "speed",
            Meter::Fps => "fps",
            Meter::Frame => "frame",
        }
    }

    pub fn from_key(k: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|m| m.key() == k)
            .unwrap_or_default()
    }

    fn step(self, by: usize) -> Self {
        let at = Self::ALL.iter().position(|m| *m == self).unwrap_or(0);
        Self::ALL[(at + by) % Self::ALL.len()]
    }
}

fn id() -> Id {
    Id::unique("render meter")
}

pub fn now(ctx: &egui::Context) -> Meter {
    ctx.data(|d| d.get_temp(id())).unwrap_or_default()
}

pub fn set(ctx: &egui::Context, m: Meter) {
    ctx.data_mut(|d| d.insert_temp(id(), m));
}

/// What can be said about one render, or several at once.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Pace {
    speed: f64,
    fps: f64,
    frame: u64,
    frames: u64,
}

/// `None` while there is nothing to measure.
pub fn pace<'a>(rows: impl IntoIterator<Item = &'a JobView>, s: &Settings) -> Option<Pace> {
    let mut p = Pace::default();
    for j in rows {
        let Some(speed) = j.speed.filter(|v| *v > 0.0) else {
            continue;
        };
        if j.status != JobStatus::Rendering {
            continue;
        }
        p.speed += speed;
        let Some(info) = &j.info else { continue };
        let rate = match &j.run {
            Some(r) => r.rate,
            None => fmb_core::output_rate(info, s).to_f64(),
        };
        let length = j.cut().map_or(info.duration, |c| c.length());
        let frames = (length * rate).round().max(1.0);
        p.fps += speed * rate;
        p.frames += frames as u64;
        p.frame += (frames * j.progress.clamp(0.0, 1.0)) as u64;
    }
    (p.speed > 0.0).then_some(p)
}

fn number(v: f64) -> String {
    if v < 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.1}")
    }
}

impl Pace {
    fn known(&self, m: Meter) -> bool {
        m == Meter::Speed || self.frames > 0
    }

    /// For a row of the list.
    pub fn short(&self, m: Meter) -> String {
        match m {
            Meter::Fps if self.known(m) => fps(self.fps),
            Meter::Frame if self.known(m) => format!("{}/{}", self.frame, self.frames),
            _ => format!("{}x", number(self.speed)),
        }
    }

    /// For the line at the bottom.
    pub fn long(&self, m: Meter) -> String {
        match m {
            Meter::Fps if self.known(m) => fps(self.fps),
            Meter::Frame if self.known(m) => format!("frame {} of {}", self.frame, self.frames),
            _ => format!("{}x realtime", number(self.speed)),
        }
    }
}

fn fps(v: f64) -> String {
    if v < 10.0 {
        format!("{v:.1} fps")
    } else {
        format!("{v:.0} fps")
    }
}

/// Paints `text(meter)` with its left centre at `at` and takes the clicks. Returns the width it
/// takes now (what stands behind it glides along).
pub fn show(
    ui: &mut egui::Ui,
    what: Id,
    at: egui::Pos2,
    font: &FontId,
    color: Color32,
    text: &dyn Fn(Meter) -> String,
) -> f32 {
    let ctx = ui.ctx().clone();
    let m = now(&ctx);
    let p = ui.painter().clone();
    let g = p.layout_no_wrap(text(m), font.clone(), color);
    let rect = Rect::from_min_size(pos2(at.x, at.y - g.size().y / 2.0), g.size());
    let r = ui.interact(
        rect.expand2(vec2(4.0, 3.0)),
        what.with("meter"),
        Sense::click(),
    );
    r.widget_info(|| {
        egui::WidgetInfo::labeled(egui::Role::Button, true, "Show speed, fps or frame")
    });
    crate::probe_ui!(ui, r, "meter");
    let t = fx::changed(&ctx, what.with("meter roll"), m, 0.28);
    let width = fx::glide(&ctx, what.with("meter width"), g.size().x, 0.18);
    // rolls up like a counter
    let clip = p.with_clip_rect(rect.expand2(vec2(60.0, 1.0)).intersect(p.clip_rect()));
    let h = rect.height();
    if t < 1.0 {
        let old = clip.layout_no_wrap(text(m.step(2)), font.clone(), Color32::PLACEHOLDER);
        let to = rect.min - vec2(0.0, h * t);
        clip.galley(to, old, color.gamma_multiply(1.0 - t));
    }
    let ink = crate::theme::c();
    let ink = fx::mix(ink.accent_text, color, t).gamma_multiply(0.2 + 0.8 * t);
    clip.galley_with_override_text_color(rect.min + vec2(0.0, h * (1.0 - t)), g, ink);
    if r.clicked() {
        set(&ctx, m.step(1));
        ctx.request_repaint();
    }
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Click to switch between speed, frames per second and the frame");
    width
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_ways_to_say_it() {
        let p = Pace {
            speed: 0.342,
            fps: 20.52,
            frame: 812,
            frames: 2700,
        };
        let all = Meter::ALL.map(|m| (p.short(m), p.long(m)));
        assert_eq!(all[0], ("0.34x".into(), "0.34x realtime".into()));
        assert_eq!(all[1], ("21 fps".into(), "21 fps".into()));
        assert_eq!(all[2], ("812/2700".into(), "frame 812 of 2700".into()));
        // no length known: only the speed
        let p = Pace {
            speed: 3.84,
            ..Pace::default()
        };
        assert_eq!(p.long(Meter::Frame), "3.8x realtime");
        for m in Meter::ALL {
            assert_eq!(Meter::from_key(m.key()), m);
            assert_eq!(m.step(1).step(2), m);
        }
        assert_eq!(Meter::from_key(""), Meter::Speed);
    }
}
