//! The app's own title bar, drawn over the top of the window: icon and name on the left, the
//! window buttons on the right. Windows is told which parts are what (`WM_NCHITTEST`), so
//! everything it does with a title bar keeps working: dragging, double-click, snapping, the
//! menu on right-click, the snap layouts over the maximise button, resizing at the edges.

use crate::theme::{self, icons};
use egui::{Align2, Color32, Rect, Sense, ViewportCommand, WidgetInfo, pos2, vec2};

pub const HEIGHT: f32 = 36.0;
const BUTTON: f32 = 46.0;

/// Draws the bar and takes its clicks. Call after the panels: it lies on top of them.
///
/// `sizable`: the window has a maximise button and edges to pull.
pub fn show(ui: &mut egui::Ui, hwnd: Option<isize>, sizable: bool) {
    let ctx = ui.ctx().clone();
    let l = theme::c();
    let window = ctx.content_rect();
    let bar = Rect::from_min_size(window.min, vec2(window.width(), HEIGHT));
    let (focused, maximised) = ctx.input(|i| {
        let v = i.viewport();
        (i.focused, v.maximized.unwrap_or(false))
    });
    let p = ui.painter().clone();
    // the clip's picture can be bright here
    crate::fx::gradient_down(
        &p,
        bar.with_max_y(bar.bottom() + 14.0),
        Color32::from_black_alpha(120),
        Color32::TRANSPARENT,
    );
    let ink = if focused { l.text } else { l.muted };
    let mark = Rect::from_center_size(pos2(bar.left() + 21.0, bar.center().y), vec2(18.0, 18.0));
    let icon = icon(&ctx);
    crate::fx::picture(
        &p,
        mark,
        0.0,
        icon.id(),
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    p.text(
        pos2(mark.right() + 9.0, bar.center().y + 1.0),
        Align2::LEFT_CENTER,
        crate::app::APP_NAME,
        theme::semi(theme::BODY - 0.5),
        ink,
    );

    let hover_max = native::over_maximise();
    let mut right = bar.right();
    let mut place = |n: &str, icon: &str, hot_from_windows: bool| {
        let rect = Rect::from_min_max(pos2(right - BUTTON, bar.top()), pos2(right, bar.bottom()));
        right -= BUTTON;
        let r = ui.interact(
            rect,
            ui.scope_id().with(("window button", n)),
            Sense::click(),
        );
        r.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, n));
        crate::probe!(&ctx, rect, "window:{n}");
        let hot = crate::fx::fade(
            &ctx,
            r.id.with("hot"),
            r.hovered() || hot_from_windows,
            0.12,
        );
        let close = n == "Close";
        let fill = if close {
            Color32::from_rgb(0xd8, 0x3b, 0x2d)
        } else {
            l.hover
        };
        p.rect_filled(rect, 0.0, fill.gamma_multiply(hot));
        let color = if close {
            crate::fx::mix(ink, Color32::WHITE, hot)
        } else {
            ink
        };
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            icon,
            theme::icon(10.0),
            color,
        );
        (rect, r.clicked())
    };
    let (_, close) = place("Close", icons::CLOSE, false);
    let (max_rect, max) = if !sizable {
        (Rect::NOTHING, false)
    } else if maximised {
        place("Restore", icons::RESTORE, hover_max)
    } else {
        place("Maximise", icons::MAXIMISE, hover_max)
    };
    let (min_rect, min) = place("Minimise", icons::MINIMISE, false);
    if close {
        ctx.send_viewport_cmd(ViewportCommand::Close);
    }
    if max {
        ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximised));
    }
    #[cfg(feature = "selftest")]
    let min = min && !crate::selftest::monkey();
    if min {
        ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
    }
    if let Some(hwnd) = hwnd {
        let k = ctx.pixels_per_point();
        let px = |v: f32| (v * k).round() as i32;
        native::parts(
            &ctx,
            hwnd,
            native::Parts {
                height: px(HEIGHT),
                buttons: px(min_rect.left()),
                maximise: if sizable {
                    [px(max_rect.left()), px(max_rect.right())]
                } else {
                    [0, 0]
                },
                edge: if maximised || !sizable {
                    0
                } else {
                    px(5.0).max(4)
                },
            },
        );
    }
}

fn icon(ctx: &egui::Context) -> egui::TextureHandle {
    let id = egui::Id::unique("title bar icon");
    if let Some(t) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(id)) {
        return t;
    }
    let i = crate::window_icon();
    let img =
        egui::ColorImage::from_rgba_unmultiplied([i.width as usize, i.height as usize], &i.rgba);
    let options = egui::TextureOptions {
        mipmap_mode: Some(egui::TextureFilter::Linear),
        ..egui::TextureOptions::LINEAR
    };
    let t = ctx.load_texture("title bar icon", img, options);
    ctx.data_mut(|d| d.insert_temp(id, t.clone()));
    t
}

#[cfg(windows)]
mod native {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetClientRect, HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT, HTCAPTION, HTLEFT, HTMAXBUTTON,
        HTRIGHT, HTTOP, HTTOPLEFT, HTTOPRIGHT, IsZoomed, SC_MAXIMIZE, SC_RESTORE, SendMessageW,
        WM_MOUSEMOVE, WM_NCDESTROY, WM_NCHITTEST, WM_NCLBUTTONDBLCLK, WM_NCLBUTTONDOWN,
        WM_NCLBUTTONUP, WM_NCMOUSELEAVE, WM_NCMOUSEMOVE, WM_SYSCOMMAND,
    };

    /// Where things are, in pixels from the window's top left corner.
    #[derive(Clone, Copy, PartialEq, Default)]
    pub struct Parts {
        pub height: i32,
        /// Left of here the bar moves the window.
        pub buttons: i32,
        pub maximise: [i32; 2],
        /// Width of the edges that resize the window.
        pub edge: i32,
    }

    static PARTS: Mutex<Option<Parts>> = Mutex::new(None);
    static OVER_MAX: AtomicBool = AtomicBool::new(false);
    static REPAINT: Mutex<Option<egui::Context>> = Mutex::new(None);
    const ID: usize = 0x464d42;

    pub fn over_maximise() -> bool {
        OVER_MAX.load(Ordering::Relaxed)
    }

    /// Tells Windows where the parts of the bar are (from the thread of the window).
    pub fn parts(ctx: &egui::Context, hwnd: isize, parts: Parts) {
        let Ok(mut p) = PARTS.lock() else { return };
        let first = p.is_none();
        *p = Some(parts);
        drop(p);
        if first {
            if let Ok(mut r) = REPAINT.lock() {
                *r = Some(ctx.clone());
            }
            // SAFETY: our own live top-level window, on its own thread; `proc` lives as long as
            // the program and takes itself off when the window goes.
            unsafe { SetWindowSubclass(hwnd as HWND, Some(proc), ID, 0) };
        }
    }

    fn over(on: bool) {
        if OVER_MAX.swap(on, Ordering::Relaxed) != on
            && let Ok(r) = REPAINT.lock()
            && let Some(ctx) = &*r
        {
            ctx.request_repaint();
        }
    }

    /// Which part of the bar or edge the point (from the client area's corner) is on.
    pub fn part_at(x: i32, y: i32, w: i32, h: i32, p: Parts) -> Option<u32> {
        let e = p.edge;
        let (left, right) = (x < e, x >= w - e);
        let (top, bottom) = (y < e, y >= h - e);
        match (left, right, top, bottom) {
            (true, _, true, _) => return Some(HTTOPLEFT),
            (_, true, true, _) => return Some(HTTOPRIGHT),
            (true, _, _, true) => return Some(HTBOTTOMLEFT),
            (_, true, _, true) => return Some(HTBOTTOMRIGHT),
            (true, ..) => return Some(HTLEFT),
            (_, true, ..) => return Some(HTRIGHT),
            (_, _, true, _) => return Some(HTTOP),
            (_, _, _, true) => return Some(HTBOTTOM),
            _ => {}
        }
        if y >= p.height {
            return None;
        }
        if (p.maximise[0]..p.maximise[1]).contains(&x) {
            return Some(HTMAXBUTTON);
        }
        (x < p.buttons).then_some(HTCAPTION)
    }

    unsafe extern "system" fn proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
        _id: usize,
        _data: usize,
    ) -> LRESULT {
        // SAFETY: called by Windows with the messages of our window; only plain structs of our
        // own are handed over.
        unsafe {
            let on_max = wparam == HTMAXBUTTON as usize;
            match msg {
                WM_NCHITTEST => {
                    let parts = PARTS.lock().ok().and_then(|p| *p);
                    if let Some(parts) = parts {
                        let mut at = POINT {
                            x: i32::from(lparam as u16 as i16),
                            y: i32::from((lparam >> 16) as u16 as i16),
                        };
                        let mut r = RECT::default();
                        ScreenToClient(hwnd, &mut at);
                        GetClientRect(hwnd, &mut r);
                        if let Some(part) = part_at(at.x, at.y, r.right, r.bottom, parts) {
                            return part as LRESULT;
                        }
                    }
                }
                WM_NCMOUSEMOVE => over(on_max),
                WM_NCMOUSELEAVE | WM_MOUSEMOVE => over(false),
                // Windows would draw its own old button here.
                WM_NCLBUTTONDOWN | WM_NCLBUTTONDBLCLK if on_max => return 0,
                WM_NCLBUTTONUP if on_max => {
                    let what = if IsZoomed(hwnd) != 0 {
                        SC_RESTORE
                    } else {
                        SC_MAXIMIZE
                    };
                    SendMessageW(hwnd, WM_SYSCOMMAND, what as usize, 0);
                    return 0;
                }
                WM_NCDESTROY => {
                    RemoveWindowSubclass(hwnd, Some(proc), ID);
                    if let Ok(mut p) = PARTS.lock() {
                        *p = None;
                    }
                }
                _ => {}
            }
            DefSubclassProc(hwnd, msg, wparam, lparam)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parts_of_the_bar() {
            let p = Parts {
                height: 45,
                buttons: 800,
                maximise: [860, 920],
                edge: 6,
            };
            let at = |x, y| part_at(x, y, 1000, 700, p);
            assert_eq!(at(300, 20), Some(HTCAPTION));
            assert_eq!(at(830, 20), None); // minimise: the app's own click
            assert_eq!(at(880, 20), Some(HTMAXBUTTON));
            assert_eq!(at(950, 20), None);
            assert_eq!(at(300, 100), None);
            assert_eq!(at(2, 2), Some(HTTOPLEFT));
            assert_eq!(at(998, 698), Some(HTBOTTOMRIGHT));
            assert_eq!(at(880, 1), Some(HTTOP));
            // maximised: no edges
            let p = Parts { edge: 0, ..p };
            assert_eq!(part_at(0, 0, 1000, 700, p), Some(HTCAPTION));
            assert_eq!(part_at(999, 699, 1000, 700, p), None);
        }
    }
}

#[cfg(not(windows))]
mod native {
    pub struct Parts {
        pub height: i32,
        pub buttons: i32,
        pub maximise: [i32; 2],
        pub edge: i32,
    }
    pub fn over_maximise() -> bool {
        false
    }
    pub fn parts(_: &egui::Context, _: isize, _: Parts) {}
}
