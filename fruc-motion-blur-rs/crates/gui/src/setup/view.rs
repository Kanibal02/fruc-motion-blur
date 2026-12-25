//! The window: a picture on the right that gets its motion blur while the files are written, the
//! questions and the progress on the left.

use super::{APP_EXE, Failure, Shortcuts, Task, VERSION, win};
use crate::host::{HostFrame, Renderer, UiApp};
use crate::theme::{self, icons};
use crate::widgets::{check, decode, icon_button, main_button};
use crate::{fx, platform};
use egui::{Color32, Id, Label, Rect, RichText, TextureHandle, Vec2, pos2, vec2};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SIZE: [f32; 2] = [900.0, 560.0];
/// The yellow of the road in the picture.
const ACCENT: Color32 = Color32::from_rgb(0xf6, 0xda, 0x8a);
const LEFT: f32 = 44.0;
const TEXT_WIDTH: f32 = 372.0;

static SHARP: &[u8] = include_bytes!("../../assets/setup/sharp.jpg");
static BLUR: &[u8] = include_bytes!("../../assets/setup/blur.jpg");

/// What `main` returns once the window is closed.
static CODE: AtomicU8 = AtomicU8::new(0);

pub fn run(task: Task, args: Vec<OsString>) -> ExitCode {
    // Cancelled, unless something else becomes of it (Inno Setup's code for that).
    CODE.store(
        if task == Task::Uninstall { 0 } else { 2 },
        Ordering::SeqCst,
    );
    // Its uninstaller waits until this window is gone.
    let mark = (task == Task::Uninstall)
        .then(|| fmb_core::NamedMutex::create(fmb_core::SETUP_WINDOW_MUTEX_NAME));
    let title = match task {
        Task::Uninstall => "Remove FRUC Motion Blur",
        _ => "FRUC Motion Blur Setup",
    };
    let window = move || {
        let vb = egui::ViewportBuilder::default()
            .with_title(title)
            .with_decorations(false)
            .with_resizable(false)
            .with_maximize_button(false)
            .with_inner_size(SIZE)
            .with_icon(crate::window_icon());
        crate::at_test_place(vb, SIZE)
    };
    let r = crate::host::startup::run(title, window, move |ctx, renderer| {
        SetupApp::new(ctx, renderer, task, args)
    });
    drop(mark);
    if let Err(e) = r {
        if crate::test_placement().is_none() {
            rfd::MessageDialog::new()
                .set_title(title)
                .set_level(rfd::MessageLevel::Error)
                .set_description(format!("Could not open the window: {e}"))
                .show();
        }
        return ExitCode::from(1);
    }
    ExitCode::from(CODE.load(Ordering::SeqCst))
}

enum Page {
    Ask,
    Work,
    Done,
    Failed(Failure),
}

impl Page {
    fn number(&self) -> u8 {
        match self {
            Page::Ask => 0,
            Page::Work => 1,
            Page::Done => 2,
            Page::Failed(_) => 3,
        }
    }
}

/// What the thread that installs has to say.
#[derive(Default)]
struct Work {
    progress: f32,
    end: Option<Result<(), Failure>>,
}

struct SetupApp {
    task: Task,
    args: Vec<OsString>,
    page: Page,
    dir: PathBuf,
    shortcuts: Shortcuts,
    settings: bool,
    installed: Option<win::Installed>,
    /// Bytes the program takes; `None`: this exe carries no installer.
    needs: Option<u64>,
    free: Option<u64>,
    writable: bool,
    /// The app (or `fmb.exe`) is open, and when that was looked up.
    open: (bool, Option<Instant>),
    work: Arc<Mutex<Work>>,
    closing: Option<Instant>,
    sharp: Option<TextureHandle>,
    blur: Option<TextureHandle>,
    shown: bool,
}

impl SetupApp {
    fn new(ctx: &egui::Context, renderer: Renderer, task: Task, args: Vec<OsString>) -> Self {
        fx::init(renderer);
        theme::init(ctx);
        fx::init_style(ctx);
        theme::set_accent(ctx, ACCENT);
        ctx.options_mut(|o| o.zoom_with_keyboard = false);
        let load = |name: &str, data| {
            let options = egui::TextureOptions::LINEAR;
            decode(data).map(|i| ctx.load_texture(name, i, options))
        };
        let installed = win::installed();
        let here = std::env::current_exe().ok();
        let payload = here.as_deref().map(super::payload::Payload::open);
        let dir = match (task, &installed) {
            (Task::Uninstall, _) => here
                .as_deref()
                .and_then(|e| e.parent())
                .map(PathBuf::from)
                .unwrap_or_default(),
            (_, Some(i)) => i.dir.clone(),
            _ => super::default_folder(),
        };
        let mut app = Self {
            task,
            args,
            page: Page::Ask,
            shortcuts: installed.as_ref().map_or(
                Shortcuts {
                    desktop: true,
                    send_to: true,
                },
                |i| Shortcuts {
                    desktop: i.desktop,
                    send_to: i.send_to,
                },
            ),
            settings: false,
            installed,
            needs: payload.and_then(Result::ok).map(|p| p.installed),
            free: None,
            writable: true,
            dir,
            open: (false, None),
            work: Arc::default(),
            closing: None,
            sharp: load("setup sharp", SHARP),
            blur: load("setup blur", BLUR),
            shown: false,
        };
        app.look_at_folder();
        app.demo();
        if app.task == Task::Update && matches!(app.page, Page::Ask) {
            app.start(ctx);
        }
        app
    }

    /// Self-test: one certain page, and nothing is ever installed.
    fn demo(&mut self) {
        #[cfg(feature = "selftest")]
        if let Ok(d) = std::env::var("FMB_SETUP_DEMO") {
            let (page, at) = d.split_once(':').unwrap_or((&d, "0"));
            self.needs = self.needs.or(Some(383_000_000));
            self.installed = None;
            if let Ok(mut w) = self.work.lock() {
                w.progress = at.parse().unwrap_or(0.0);
            }
            match page {
                "work" => self.page = Page::Work,
                "done" => self.page = Page::Done,
                "failed" => {
                    self.page = Page::Failed(Failure {
                        code: 4,
                        text: super::what_went_wrong(Some(4)),
                        log: Some("C:/setup.log".into()),
                    });
                }
                "again" => {
                    self.installed = Some(win::Installed {
                        dir: self.dir.clone(),
                        version: "1.9.0".into(),
                        desktop: true,
                        send_to: true,
                    });
                }
                "open" => self.open = (true, None),
                _ => {}
            }
        }
    }

    fn is_demo(&self) -> bool {
        cfg!(feature = "selftest") && std::env::var_os("FMB_SETUP_DEMO").is_some()
    }

    fn look_at_folder(&mut self) {
        self.free = win::free_space(&self.dir);
        self.writable = self.task == Task::Uninstall || win::can_write(&self.dir);
    }

    fn start(&mut self, ctx: &egui::Context) {
        if self.is_demo() {
            return;
        }
        let args = if self.task == Task::Update {
            self.args.clone()
        } else {
            let log = std::env::temp_dir().join("FRUCMotionBlur-setup.log");
            super::install_args(&self.dir, self.shortcuts, &log)
        };
        self.page = Page::Work;
        self.work = Arc::default();
        let (work, ctx) = (Arc::clone(&self.work), ctx.clone());
        let tell = move |f: &dyn Fn(&mut Work)| {
            if let Ok(mut w) = work.lock() {
                f(&mut w);
            }
            ctx.request_repaint();
        };
        let run = {
            let tell = tell.clone();
            move || {
                let r = super::install(&args, &|t| tell(&|w| w.progress = t));
                tell(&|w| w.end = Some(r.clone()));
            }
        };
        if let Err(e) = std::thread::Builder::new().name("setup".into()).spawn(run) {
            tell(&|w| w.end = Some(Err(std::io::Error::other(e.to_string()).into())));
        }
    }

    fn close(ctx: &egui::Context) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    // ------------------------------------------------------------------------- drawing

    fn picture(&self, ui: &egui::Ui, all: Rect, progress: f32) {
        let ctx = ui.ctx();
        let p = ui.painter();
        p.rect_filled(all, 0.0, theme::c().bg);
        let r = all.with_min_x(all.left() + 250.0);
        // it comes a little closer while the window opens
        let t = fx::appear(ctx, Id::unique("setup picture"), 0.0, 0.7);
        let uv = fx::cover(r, 1.0 + 0.05 * (1.0 - t));
        if let Some(s) = &self.sharp {
            fx::picture_from_left(p, r, s.id(), uv, 0.55, t);
        }
        let full = matches!(self.page, Page::Done);
        let at = if full { 1.0 } else { progress };
        let at = fx::glide(ctx, Id::unique("setup wipe"), at, 0.25);
        if let Some(b) = &self.blur
            && at > 0.0
        {
            // the picture is clear from about here on
            let from = r.left() + r.width() * 0.12;
            let x = egui::lerp(from..=r.right(), at);
            let done = r.with_max_x(x);
            let clip = p.with_clip_rect(done);
            fx::picture_from_left(&clip, r, b.id(), uv, 0.55, t);
            if at < 1.0 {
                let light = Rect::from_x_y_ranges(x - 70.0..=x, r.y_range());
                fx::gradient(p, light, Color32::TRANSPARENT, ACCENT.gamma_multiply(0.22));
                let line = Rect::from_x_y_ranges(x - 1.0..=x + 1.0, r.y_range());
                p.rect_filled(line, 0.0, ACCENT.gamma_multiply(0.85));
            }
        }
        // a dark foot for the picture
        let foot = all.with_min_y(all.bottom() - 90.0);
        fx::gradient_down(
            p,
            foot,
            Color32::TRANSPARENT,
            Color32::from_black_alpha(140),
        );
    }

    fn ask(&mut self, ui: &mut egui::Ui) {
        let l = theme::c();
        if self.needs.is_none() {
            note(
                ui,
                icons::FAILED,
                "This download is not complete. Please download the installer again.",
                l.error,
            );
            ui.add_space(18.0);
            if icon_button(ui, icons::DOWNLOAD, "Open the download page", false).clicked() {
                platform::open_url("https://github.com/Kanibal02/fruc-motion-blur/releases/latest");
            }
            return;
        }
        let needs = self.needs.unwrap_or_default();
        let old = self.installed.as_ref().map(|i| i.version.clone());
        small(ui, "Folder");
        ui.horizontal(|ui| {
            let text = self.dir.display().to_string();
            let room = if old.is_some() { 0.0 } else { 100.0 };
            egui::Frame::new()
                .fill(l.field)
                .corner_radius(l.radius)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.set_width(TEXT_WIDTH - room - 20.0);
                    let text = Label::new(RichText::new(&text).color(l.text)).truncate();
                    ui.add(text).on_hover_text(self.dir.display().to_string());
                });
            // (an update goes where the program is)
            if old.is_none()
                && icon_button(ui, icons::FOLDER, "Change", false).clicked()
                && !self.is_demo()
                && let Some(d) = rfd::FileDialog::new().pick_folder()
            {
                self.dir = super::install_folder(&d);
                self.look_at_folder();
            }
        });
        let fits = self.free.is_none_or(|f| f > needs + needs / 2);
        let mut line = format!("Needs {}", size(needs));
        if let Some(f) = self.free {
            line += &format!(" \u{b7} {} free", size(f));
        }
        let color = if fits { l.muted } else { l.error };
        ui.label(RichText::new(line).size(theme::SMALL).color(color));
        if !self.writable {
            note(
                ui,
                icons::LOCK,
                "Windows protects this folder. Please choose another one.",
                l.warn,
            );
        }
        ui.add_space(8.0);
        check(ui, &mut self.shortcuts.desktop, "Shortcut on the desktop");
        let r = check(
            ui,
            &mut self.shortcuts.send_to,
            "Add to \u{201c}Send to\u{201d} in the right-click menu",
        );
        r.on_hover_text("Right-click a video, Send to, FRUC Motion Blur: it opens with the clip");
        ui.add_space(18.0);
        let text = match &old {
            Some(v) if v == VERSION => "Install again",
            Some(_) => "Update",
            None => "Install",
        };
        let ready = fits && self.writable && !self.open.0;
        if main_button(ui, icons::DOWNLOAD, text, ready).clicked() {
            let ctx = ui.ctx().clone();
            self.start(&ctx);
        }
        ui.add_space(6.0);
        if self.open.0 {
            note(
                ui,
                icons::LOCK,
                "FRUC Motion Blur is open. Close it to go on.",
                l.warn,
            );
        } else if let Some(v) = old {
            small(
                ui,
                &format!("Version {v} is installed. Your settings stay as they are."),
            );
        } else {
            small(ui, "No admin rights needed. FFmpeg and RIFE are included.");
        }
    }

    fn ask_remove(&mut self, ui: &mut egui::Ui) {
        let l = theme::c();
        ui.label("Your recordings and everything you rendered stay where they are.");
        ui.add_space(10.0);
        check(ui, &mut self.settings, "Also delete my settings");
        ui.add_space(18.0);
        let there = self.dir.join(super::UNINSTALLER).is_file() || self.is_demo();
        ui.horizontal(|ui| {
            let ready = there && !self.open.0;
            if main_button(ui, icons::BIN, "Remove", ready).clicked() && !self.is_demo() {
                match super::start_uninstaller(&self.dir, self.settings) {
                    Ok(()) => Self::close(ui.ctx()),
                    Err(e) => self.page = Page::Failed(e.into()),
                }
            }
            if icon_button(ui, "", "Keep it", true).clicked() {
                Self::close(ui.ctx());
            }
        });
        ui.add_space(6.0);
        if self.open.0 {
            let text = "FRUC Motion Blur is open. Close it to go on.";
            note(ui, icons::LOCK, text, l.warn);
        } else if !there {
            let text = "This copy was not installed. You can just delete its folder.";
            note(ui, icons::FAILED, text, l.warn);
        }
    }

    fn working(&self, ui: &mut egui::Ui, progress: f32) {
        let l = theme::c();
        let at = fx::glide(ui.ctx(), Id::unique("setup number"), progress, 0.25);
        let text = RichText::new(format!("{:.0} %", at * 100.0)).font(theme::title(46.0));
        ui.add(Label::new(text.color(l.text_bright)).selectable(false));
        ui.add_space(4.0);
        let (rect, _) = ui.allocate_exact_size(vec2(TEXT_WIDTH, 5.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 2.5, l.progress_track);
        let id = Id::unique("setup bar");
        fx::trail(ui, id, rect, at, l.accent, true);
        ui.add_space(8.0);
        let text = if self.task == Task::Update {
            "The app starts again by itself."
        } else {
            "Watch the picture get its motion blur."
        };
        small(ui, text);
    }

    fn done(&self, ui: &mut egui::Ui) {
        ui.label("It is in your Start menu. Drop a clip on it and press Render.");
        ui.add_space(20.0);
        ui.horizontal(|ui| {
            if main_button(ui, icons::PLAY, "Start it", true).clicked() && !self.is_demo() {
                let r = std::process::Command::new(self.dir.join(APP_EXE))
                    .current_dir(&self.dir)
                    .spawn();
                match r {
                    Ok(_) => Self::close(ui.ctx()),
                    Err(e) => log::error!("the app did not start: {e}"),
                }
            }
            if icon_button(ui, "", "Close", true).clicked() {
                Self::close(ui.ctx());
            }
        });
    }

    fn failed(&mut self, ui: &mut egui::Ui, f: &Failure) {
        let l = theme::c();
        note(ui, icons::FAILED, &f.text, l.error);
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            if self.task == Task::Uninstall {
                if icon_button(ui, "", "Close", false).clicked() {
                    Self::close(ui.ctx());
                }
                return;
            }
            if main_button(ui, icons::DOWNLOAD, "Try again", !self.open.0).clicked() {
                let ctx = ui.ctx().clone();
                self.start(&ctx);
            }
            if let Some(log) = f.log.as_ref().filter(|l| l.is_file() || self.is_demo())
                && icon_button(ui, "", "Show the log", true).clicked()
            {
                platform::open(log);
            }
            // the update closed it
            let app = self.dir.join(APP_EXE);
            if self.task == Task::Update
                && app.is_file()
                && icon_button(ui, "", "Start the app", true).clicked()
            {
                let _ = std::process::Command::new(app)
                    .current_dir(&self.dir)
                    .spawn();
                Self::close(ui.ctx());
            }
        });
        ui.add_space(6.0);
        small(ui, &format!("Code {}", f.code));
    }

    fn title(&self) -> (&'static str, String) {
        let v = |s: &str| format!("{s}{VERSION}");
        match (&self.page, self.task) {
            (Page::Ask, Task::Uninstall) => ("Remove it?", "FRUC Motion Blur".to_owned()),
            (Page::Ask, _) => ("FRUC Motion Blur", v("Motion blur for your clips \u{b7} ")),
            (Page::Work, Task::Update) => ("Updating", v("FRUC Motion Blur ")),
            (Page::Work, _) => ("Installing", v("FRUC Motion Blur ")),
            (Page::Done, _) => ("Ready", v("FRUC Motion Blur ")),
            (Page::Failed(_), _) => ("That did not work", v("FRUC Motion Blur ")),
        }
    }
}

fn small(ui: &mut egui::Ui, text: &str) {
    let l = theme::c();
    ui.label(RichText::new(text).size(theme::SMALL).color(l.muted));
}

fn note(ui: &mut egui::Ui, icon: &str, text: &str, color: Color32) {
    ui.horizontal_top(|ui| {
        let icon = RichText::new(icon).font(theme::icon(13.0)).color(color);
        ui.add(Label::new(icon).selectable(false));
        ui.add(Label::new(RichText::new(text).color(color)).wrap());
    });
}

fn size(bytes: u64) -> String {
    let mb = bytes as f64 / 1e6;
    if mb >= 1000.0 {
        format!("{:.0} GB", mb / 1000.0)
    } else {
        format!("{mb:.0} MB")
    }
}

impl UiApp for SetupApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &HostFrame<'_>) {
        // the app may be closed (or opened) while the question stands
        const LOOK: Duration = Duration::from_millis(700);
        if matches!(self.page, Page::Ask | Page::Failed(_)) && !self.is_demo() {
            if self.open.1.is_none_or(|t| t.elapsed() >= LOOK) {
                let open = fmb_core::named_mutex_exists(fmb_core::RUNNING_MUTEX_NAME);
                self.open = (open, Some(Instant::now()));
            }
            ctx.request_repaint_after(LOOK);
        }
        let end = self.work.lock().ok().and_then(|mut w| w.end.take());
        match end {
            Some(Ok(())) => {
                CODE.store(0, Ordering::SeqCst);
                self.page = Page::Done;
                if self.task == Task::Update {
                    // the picture is finished, then the new version takes over
                    self.closing = Some(Instant::now() + Duration::from_millis(500));
                }
            }
            Some(Err(f)) => {
                log::error!("setup failed ({}): {}", f.code, f.text);
                CODE.store(f.code, Ordering::SeqCst);
                self.page = Page::Failed(f);
            }
            None => {}
        }
        if let Some(t) = self.closing {
            if Instant::now() >= t {
                Self::close(ctx);
            }
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        // half an install is worse than waiting a few seconds
        let close = ctx.input(|i| i.viewport().close_requested());
        if close && matches!(self.page, Page::Work) && !self.is_demo() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &HostFrame<'_>) {
        let ctx = ui.ctx().clone();
        let all = ctx.content_rect();
        let progress = self.work.lock().map_or(0.0, |w| w.progress);
        self.picture(ui, all, progress);
        let page = self.page.number();
        let new = fx::changed(&ctx, Id::unique("setup page"), page, 0.35);
        let first = fx::appear(&ctx, Id::unique("setup text"), 0.1, 0.45);
        let t = new.min(first);
        let by = vec2(24.0 * (1.0 - t), 0.0);
        let area = Rect::from_min_size(
            pos2(all.left() + LEFT, all.top() + 128.0),
            Vec2::new(TEXT_WIDTH, all.height() - 150.0),
        );
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area));
        fx::slide(&mut child, t, by, |ui| {
            let l = theme::c();
            let (title, under) = self.title();
            let font = theme::title(if title.len() > 12 { 44.0 } else { 52.0 });
            let title = RichText::new(title).font(font).color(l.text_bright);
            ui.add(Label::new(title).selectable(false).extend());
            ui.label(RichText::new(under).size(theme::BODY + 1.0).color(l.muted));
            ui.add_space(26.0);
            match std::mem::replace(&mut self.page, Page::Ask) {
                Page::Ask if self.task == Task::Uninstall => self.ask_remove(ui),
                Page::Ask => self.ask(ui),
                Page::Work => {
                    self.working(ui, progress);
                    self.page = Page::Work;
                }
                Page::Done => {
                    self.done(ui);
                    self.page = Page::Done;
                }
                Page::Failed(f) => {
                    self.failed(ui, &f);
                    // ("Try again" has put another page there)
                    if matches!(self.page, Page::Ask) {
                        self.page = Page::Failed(f);
                    }
                }
            }
        });
        crate::title_bar::show(ui, frame.hwnd(), false);
        crate::touch::show(&ctx);
        if !self.shown {
            self.shown = true;
            // (a test window never takes the front)
            if crate::test_placement().is_none()
                && let Some(h) = frame.hwnd()
            {
                platform::bring_to_front(h);
            }
        }
    }

    fn clear_color(&self) -> Color32 {
        theme::c().bg
    }
}
