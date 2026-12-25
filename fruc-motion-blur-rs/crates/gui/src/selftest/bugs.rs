//! Scripts that try to break the window.
use super::*;
use Step::*;

fn ex(k: &'static str, v: &'static str) -> Step {
    // (whatever it is, it only must not break anything)
    if v.trim_matches('"') == "?" {
        return Step::Do(Cmd::Log(k));
    }
    Do(Cmd::Expect(k, v, true))
}
fn key(k: Key) -> Step {
    KeyTap(k, NONE)
}

pub fn script(name: &str) -> Option<Vec<Step>> {
    let mut s = vec![Wait(0.8)];
    match name {
        "b_shift" => {
            s.extend([Do(Cmd::LoadFake(8)), Wait(0.8)]);
            s.extend(click("row1"));
            for _ in 0..3 {
                s.extend([
                    Mods(Modifiers::SHIFT),
                    Wait(0.03),
                    Do(Cmd::Note),
                    ShiftDown,
                    Wait(0.1),
                    Mods(NONE),
                ]);
            }
            s.extend([Wait(0.3), ex("view.sel_rows", "[1,2,3,4]")]);
            s.extend([key(Key::Delete), Wait(0.3), ex("view.sel_rows", "[]")]);
        }
        // FMB_FAKE_LEN=0.05
        "b_short" => {
            s.extend([Do(Cmd::LoadFake(2)), Wait(0.8)]);
            s.extend(click("row0"));
            s.extend(click("cut"));
            s.extend([
                Wait(0.5),
                log("cutter open"),
                key(Key::ArrowRight),
                Wait(0.5),
                log("still alive"),
            ]);
        }
        // the start handle dragged past the end one, then the end one clicked and an arrow key;
        // lengths from FMB_FAKE_LEN
        "b_ulp" => {
            s.extend([Do(Cmd::LoadFake(2)), Wait(0.8)]);
            s.extend(click("row0"));
            s.extend(click("cut"));
            s.push(Wait(0.4));
            s.extend([
                Press("cut:strip", 0.005, 0.5, true),
                Wait(0.05),
                Press("cut:strip", 0.5, 0.5, true),
                Wait(0.05),
                Press("cut:strip", 1.4, 3.0, true),
                Wait(0.05),
                Press("cut:strip", 1.4, 3.0, false),
                Wait(0.3),
                log("start past the end"),
                ex("view.part0", "\"?\""),
                Press("cut:strip", 0.995, 0.5, true),
                Wait(0.05),
                Press("cut:strip", 0.995, 0.5, false),
                Wait(0.3),
                ex("view.part0", "\"?\""),
                key(Key::ArrowRight),
                Wait(0.3),
                key(Key::ArrowLeft),
                Wait(0.3),
                log("still alive"),
            ]);
        }
        "b_seconds" => {
            // row0 is 8 s long, row1 45 s
            s.extend([Do(Cmd::LoadFake(4)), Wait(0.8)]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.extend(click("seg:Last"));
            s.extend(click("cut:all"));
            s.extend([
                Wait(0.2),
                ex("view.part0", "\"Last(30.0)\""),
                ex("view.cutter_seconds", "30"),
            ]);
            s.extend(click("cut:done"));
            // render row 0 only through the whole run, then open the cutter and look at it
            s.extend(click("btn:Render"));
            s.extend([
                Until(Cond::Running, 5.0),
                Until(Cond::NotRunning, 40.0),
                Wait(0.3),
                log("rendered"),
            ]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.extend([Wait(0.3), ex("view.part1", "\"Last(30.0)\"")]);
            s.extend(click("row0"));
            s.extend([
                Wait(0.4),
                log("only looked at row 0"),
                ex("view.status0", "\"Done\""),
                ex("view.part0", "\"Last(30.0)\""),
                ex("view.cutter_seconds", "30"),
            ]);
            s.extend(click("row1"));
            s.extend(click("seg:First"));
            s.extend([Wait(0.2), ex("view.part1", "\"First(30.0)\"")]);
            s.extend(shot("end"));
        }
        "b_escape" => {
            s.extend([Do(Cmd::LoadFake(4)), Wait(0.8)]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.push(ex("view.cutter_open", "true"));
            // context menu, Escape
            s.extend(right_click("row1"));
            s.extend([
                Wait(0.3),
                ExpectShown("menu:Remove", true),
                key(Key::Escape),
                Wait(0.4),
            ]);
            s.extend([
                ExpectShown("menu:Remove", false),
                ex("view.cutter_open", "true"),
                log("menu escape"),
            ]);
            s.extend(shot("menu_escape"));
            s.extend([key(Key::Escape), Wait(0.3)]);
            s.extend([Do(Cmd::CutterOpen), Wait(0.3)]);
            // quit question, Escape
            s.extend(click("btn:Render"));
            s.extend([
                Until(Cond::AnyRendering, 5.0),
                Do(Cmd::RequestClose),
                Wait(0.5),
            ]);
            s.extend(shot("dialog"));
            s.extend([
                ex("view.dialogs", "1"),
                key(Key::Escape),
                Wait(0.4),
                ex("view.dialogs", "0"),
                ex("view.cutter_open", "true"),
            ]);
            s.extend([key(Key::Escape), Wait(0.3), ex("view.dialogs", "0")]);
            s.extend([Do(Cmd::RequestClose), Wait(0.5), ex("view.dialogs", "1")]);
            s.extend([
                Until(Cond::NotRunning, 60.0),
                Wait(0.5),
                log("run over"),
                ex("view.dialogs", "0"),
            ]);
            s.extend(shot("stale_quit"));
            s.extend([key(Key::Escape), Wait(0.3)]);
        }
        "b_time" => {
            let field = |t: &'static str, end: &[Step]| {
                let mut v = click("cut:time0");
                v.extend([KeyTap(Key::A, CTRL), Text(t), Wait(0.1)]);
                v.extend(end.iter().cloned());
                v.push(Wait(0.4));
                v
            };
            s.extend([Do(Cmd::LoadFake(6)), Wait(0.8)]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.extend(click("seg:From \u{2013} to"));
            s.extend([Wait(0.2), ex("view.part1", "\"Between(0.0, 45.0)\"")]);
            s.extend(field("0:10", &[key(Key::Escape)]));
            s.extend([
                log("escape in a time field"),
                ex("view.part1", "\"Between(0.0, 45.0)\""),
                ex("view.cutter_open", "true"),
            ]);
            s.extend([Do(Cmd::CutterOpen), Wait(0.3)]);
            s.extend(field("0:12", &[key(Key::Enter)]));
            s.extend([
                log("enter in a time field"),
                ex("view.part1", "\"Between(12.0, 45.0)\""),
                ex("view.cutter_open", "true"),
            ]);
            s.extend([Do(Cmd::CutterOpen), Wait(0.3)]);
            s.extend(field("0:14", &[key(Key::Tab)]));
            s.extend([
                log("tab in a time field"),
                ex("view.part1", "\"Between(14.0, 45.0)\""),
            ]);
            for t in [
                "-5",
                "99999999999999999999999",
                "abc",
                "nan",
                "1e9",
                ":",
                "",
                "0:99",
                "\u{1f525}",
            ] {
                s.extend(field(t, &[key(Key::Tab)]));
                s.extend([log(t), ex("view.part1", "\"Between(14.0, 45.0)\"")]);
            }
            s.extend(shot("garbage"));
            // back to something normal
            s.extend(field("0:05", &[key(Key::Tab)]));
            // typed and not left, then Ctrl+Enter
            s.extend(field("0:20", &[KeyTap(Key::Enter, CTRL)]));
            s.extend([
                Until(Cond::Running, 5.0),
                Wait(0.3),
                log("ctrl enter while typing"),
                ex("view.part1", "\"Between(20.0, 45.0)\""),
            ]);
            s.extend(shot("rendering"));
            s.extend(click("btn:Stop"));
            s.push(Until(Cond::NotRunning, 10.0));
        }
        // the clip changes while a handle is held
        "b_drag" => {
            s.extend([Do(Cmd::LoadFake(6)), Wait(0.8)]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.extend([
                Wait(0.3),
                Press("cut:strip", 0.005, 0.5, true),
                Wait(0.05),
                Press("cut:strip", 0.3, 0.5, true),
                Wait(0.1),
                ex("view.part2", "\"Whole\""),
                key(Key::ArrowDown),
                Wait(0.2),
                MoveAt("cut:strip", 0.6, 0.5),
                Wait(0.1),
                MoveAt("cut:strip", 0.61, 0.5),
                Wait(0.2),
                Press("cut:strip", 0.61, 0.5, false),
                Wait(0.3),
                log("arrow down while dragging"),
                ex("view.part2", "\"Whole\""),
            ]);
        }
        // nothing selected: the viewer (and the cutter) follow the run
        "b_follow" => {
            s.extend([Do(Cmd::LoadFake(4)), Wait(0.8)]);
            s.extend(click("cut"));
            s.extend(click("seg:From \u{2013} to"));
            s.extend([Wait(0.2), ex("view.current", "0")]);
            s.extend(click("btn:Render"));
            s.extend([
                Until(Cond::AnyRendering, 5.0),
                Wait(3.8),
                log("later"),
                ex("view.current", "0"),
            ]);
            s.extend(shot("follow"));
            s.extend(click("btn:Stop"));
            s.extend([Until(Cond::NotRunning, 10.0)]);
        }
        "b_stop" => {
            s.extend([Do(Cmd::LoadFake(4)), Wait(0.8)]);
            s.extend(click("btn:Render"));
            s.extend([Until(Cond::AnyRendering, 5.0), Wait(0.5)]);
            for _ in 0..12 {
                s.extend([
                    Press("btn:Stop", 0.5, 0.5, true),
                    Wait(0.01),
                    Press("btn:Stop", 0.5, 0.5, false),
                    Wait(0.01),
                ]);
                s.extend([
                    Press("btn:Skip", 0.5, 0.5, true),
                    Wait(0.01),
                    Press("btn:Skip", 0.5, 0.5, false),
                    Wait(0.01),
                ]);
                s.extend([
                    Press("btn:Render", 0.5, 0.5, true),
                    Wait(0.01),
                    Press("btn:Render", 0.5, 0.5, false),
                    Wait(0.01),
                ]);
            }
            s.extend([Wait(0.5), log("spam 1"), Wait(0.5)]);
            s.extend(click("btn:Stop"));
            s.extend([Until(Cond::NotRunning, 10.0), Wait(0.3), log("stopped")]);
            // Stop, Skip with the frozen run would end it at once; status text after both:
            s.extend(click("btn:Clear all"));
            s.extend([
                Wait(0.5),
                log("cleared"),
                ex("view.rows", "0"),
                ex("view.overall", "0"),
            ]);
            s.extend(shot("cleared"));
            s.extend([Do(Cmd::LoadFake(1)), Wait(0.6), log("one new")]);
            s.extend(click("btn:Render"));
            s.extend([
                Until(Cond::Running, 5.0),
                Until(Cond::NotRunning, 20.0),
                Wait(0.4),
            ]);
            s.extend(click("btn:Clear all"));
            s.extend([
                Do(Cmd::LoadFake(3)),
                Wait(0.8),
                log("new clips after a finished run"),
                ex("view.overall", "0"),
            ]);
            s.extend(shot("new_after_done"));
        }
        // FMB_FAKE_INSTANT: every clip fails at once
        "b_instant" => {
            s.extend([Do(Cmd::LoadFake(3)), Wait(0.8)]);
            s.extend(click("btn:Render"));
            s.extend([
                Wait(2.0),
                log("after an instant run"),
                ex("view.backend_running", "false"),
                ex("view.running", "false"),
                ExpectEnabled("btn:Stop", false),
            ]);
            s.extend(shot("stuck"));
        }
        // the real queue; the file (a copy made for this) is moved away before Render
        "real_hdr" => {
            s.extend([
                Do(Cmd::AddFiles),
                Until(Cond::AllReady, 20.0),
                Until(Cond::CanRender, 30.0),
                Wait(0.5),
            ]);
            s.extend(click("btn:Render"));
            s.extend([
                Wait(3.0),
                log("rendered an HDR clip as H.264"),
                ex("view.backend_running", "false"),
                ex("view.running", "false"),
                ExpectEnabled("btn:Render", true),
            ]);
            s.extend(shot("hdr"));
        }
        "real_gone" => {
            s.extend([
                Do(Cmd::AddFiles),
                Until(Cond::AllReady, 20.0),
                Until(Cond::CanRender, 30.0),
                Wait(0.5),
            ]);
            s.push(Do(Cmd::MoveAway));
            s.extend(click("btn:Render"));
            s.extend([
                Wait(3.0),
                log("rendered a clip that is gone"),
                ex("view.backend_running", "false"),
                ex("view.running", "false"),
                ExpectEnabled("btn:Render", true),
            ]);
            s.extend(shot("gone"));
        }
        "real_short" => {
            s.extend([
                Do(Cmd::AddFiles),
                Until(Cond::AllReady, 20.0),
                Wait(0.5),
                log("short"),
            ]);
            s.extend(click("row0"));
            s.extend(click("cut"));
            s.extend([Wait(0.5), key(Key::ArrowRight), Wait(0.5), log("alive")]);
        }
        "b_drop" => {
            s.extend([
                DropFiles,
                Wait(0.8),
                log("dropped"),
                ex(
                    "view.status",
                    "\"Nothing new to add: no videos in there, or they are in the list already.\"",
                ),
            ]);
            s.extend(shot("dropped"));
            s.extend([DropFiles, Wait(0.6), log("again")]);
            s.extend([Do(Cmd::LoadFake(0)), Wait(0.3), ex("view.rows", "0")]);
        }
        "b_big" => {
            s.extend([
                Do(Cmd::LoadFake(500)),
                Wait(0.8),
                KeyTap(Key::A, CTRL),
                Wait(0.2),
                ex("view.selected", "500"),
            ]);
            s.extend(right_click("row2"));
            s.extend([Wait(0.3)]);
            s.extend(shot("menu500"));
            s.extend(click("menu:Only the last 30 s"));
            s.extend([Wait(0.3), Until(Cond::CanRender, 5.0)]);
            s.extend(click("btn:Render"));
            s.extend([
                Until(Cond::AnyRendering, 5.0),
                key(Key::Delete),
                Wait(0.3),
                ex("view.rows", "500"),
            ]);
            s.extend([
                Do(Cmd::LoadFake(1)),
                Wait(0.3),
                KeyTap(Key::A, CTRL),
                key(Key::Delete),
                Wait(0.3),
                ex("view.rows", "500"),
            ]);
            s.extend(click("btn:Clear all"));
            s.extend([Wait(0.3), ex("view.rows", "500")]);
            s.extend(click("btn:Stop"));
            s.extend([Until(Cond::NotRunning, 10.0), Wait(0.3), log("stopped")]);
            s.extend(click("btn:Clear all"));
            s.extend([Wait(0.4), ex("view.rows", "0")]);
        }
        "b_min" => {
            s.extend([Do(Cmd::LoadFake(12)), Do(Cmd::Resize(960, 560)), Wait(1.2)]);
            s.extend(shot("queue"));
            s.extend(right_click("row1"));
            s.push(Wait(0.4));
            s.extend(shot("menu"));
            s.extend(click("menu:Cut\u{2026}"));
            s.extend([Wait(0.6), log("cut"), ExpectShown("cut:strip", true)]);
            s.extend(click("seg:From \u{2013} to"));
            s.push(Wait(0.4));
            s.extend(shot("cutter"));
            s.extend([Do(Cmd::Resize(2400, 560)), Wait(1.0)]);
            s.extend(shot("wide"));
            s.extend([Do(Cmd::Resize(960, 1250)), Wait(1.0)]);
            s.extend(shot("tall"));
        }
        // the smallest window: a click on the end time
        "b_fields" => {
            s.extend([Do(Cmd::LoadFake(3)), Wait(0.5)]);
            for (tab, w, k) in [
                ("tab3", "parallel_jobs", "parallel_jobs"),
                ("tab1", "device_index", "device_index"),
            ] {
                s.extend(click(tab));
                for t in ["-7", "99999999999999999999", "abc", "2.6", "", "nan", "1e3"] {
                    s.extend(click(w));
                    s.extend([
                        KeyTap(Key::A, CTRL),
                        Text(t),
                        Wait(0.05),
                        key(Key::Enter),
                        Wait(0.2),
                        ex(k, "\"?\""),
                    ]);
                }
            }
            s.extend(click("tab3"));
            s.extend(click("same_dir"));
            s.extend([Wait(0.3), ex("output_same_as_source", "true")]);
            // typing in a field, keys that also belong to the list
            s.extend(click("row1"));
            s.extend(click("parallel_jobs"));
            s.extend([
                key(Key::Delete),
                key(Key::ArrowDown),
                KeyTap(Key::A, CTRL),
                key(Key::Delete),
                Wait(0.2),
                ex("view.rows", "3"),
                ex("view.selected", "1"),
                key(Key::Escape),
                Wait(0.2),
            ]);
            s.extend([Wait(1.2), Do(Cmd::Sane), Do(Cmd::CheckSaved)]);
            s.extend(shot("end"));
        }
        // the red box with the smallest window, and the cutter in it
        "b_cards" => {
            s.extend([Do(Cmd::LoadFake(4)), Do(Cmd::Resize(960, 560)), Wait(1.0)]);
            s.extend(shot("min"));
            s.extend(right_click("row1"));
            s.push(Wait(0.3));
            s.extend(click("menu:Cut\u{2026}"));
            s.extend([
                Wait(0.6),
                log("cut"),
                // (greyed out: there is no room for it)
                ex("view.cutter_open", "false"),
            ]);
            s.extend(shot("cut"));
            s.extend([
                key(Key::Escape),
                KeyTap(Key::Enter, CTRL),
                Wait(0.3),
                ex("view.running", "false"),
                log("ctrl enter"),
            ]);
        }
        "b_overlap" => {
            s.extend([Do(Cmd::LoadFake(6)), Do(Cmd::Resize(960, 560)), Wait(1.0)]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.extend(click("seg:From \u{2013} to"));
            s.extend([Wait(0.3), Do(Cmd::Sane), ex("view.part0", "\"Whole\"")]);
            s.extend(click("cut:time1"));
            s.extend([
                Wait(0.3),
                log("clicked the end time"),
                ExpectFocused("cut:time1"),
                ex("view.part0", "\"Whole\""),
            ]);
            s.extend(shot("clicked"));
        }
        "b_max" => {
            s.extend([Do(Cmd::LoadFake(12)), Wait(0.5)]);
            for i in 0..8 {
                s.extend(click(if i % 2 == 0 {
                    "window:Maximise"
                } else {
                    "window:Restore"
                }));
                s.push(Wait(0.25));
                s.push(log("zoom"));
            }
            s.extend(shot("after"));
            s.extend(click("row1"));
            s.extend(click("cut"));
            // sizes around the steps of the zoom
            for w in 0..60u16 {
                s.extend([
                    Do(Cmd::Resize(1300 + w * 8, 760 + w * 4)),
                    Wait(0.05),
                    Do(Cmd::Note),
                ]);
            }
            for _ in 0..12 {
                s.extend([Wait(0.05), Do(Cmd::Note)]);
            }
            s.extend(shot("grown"));
            s.extend([Do(Cmd::Resize(1400, 820)), Wait(0.8), ex("view.zoom", "1")]);
        }
        "b_idle" => {
            s.extend([Do(Cmd::LoadFake(12)), Wait(0.5)]);
            s.extend(click("row1"));
            s.extend(click("cut"));
            s.extend([
                Move("tab4"),
                Wait(2.0),
                Do(Cmd::Frames),
                Wait(5.0),
                Do(Cmd::Frames),
            ]);
            s.extend(click("cut:done"));
            for t in ["tab0", "tab1", "tab2", "tab3", "tab4"] {
                s.extend(click(t));
                s.extend([
                    Wait(1.5),
                    Do(Cmd::Frames),
                    Wait(3.0),
                    log(t),
                    Do(Cmd::Frames),
                ]);
            }
            s.extend(click("tab0"));
            s.extend(click("advanced"));
            s.extend([
                Move("blur_amount"),
                Wait(2.0),
                Do(Cmd::Frames),
                Wait(3.0),
                Do(Cmd::Frames),
            ]);
            s.extend([
                Move("preset:Long"),
                Wait(2.0),
                Do(Cmd::Frames),
                Wait(3.0),
                Do(Cmd::Frames),
            ]);
        }
        "b_columns" => {
            s.extend([Do(Cmd::LoadFake(12)), Wait(1.0)]);
            for (x, y) in [(-0.02, 0.9), (-0.02, -0.5), (1.02, 0.1)] {
                s.extend([
                    Move("plan0"),
                    MoveAt("plan0", x, -0.3),
                    Wait(0.1),
                    MoveAt("plan0", x, -0.31),
                    Wait(0.1),
                    Press("plan0", x, -0.3, true),
                    Wait(0.05),
                    MoveAt("table", y, 0.04),
                    Wait(0.1),
                    MoveAt("table", y, 0.041),
                    Wait(0.1),
                    Press("table", y, 0.04, false),
                    Wait(0.5),
                    log("dragged"),
                    Do(Cmd::Widths),
                ]);
                s.extend(shot(if x > 0.5 {
                    "col3"
                } else if y > 0.0 {
                    "col1"
                } else {
                    "col2"
                }));
            }
            s.extend([Do(Cmd::Resize(960, 560)), Wait(0.8)]);
            s.extend(shot("min"));
            s.extend([Do(Cmd::Resize(1500, 850)), Wait(0.8)]);
            s.extend(shot("back"));
        }
        "b_nav" => {
            // window buttons while a dialog is open
            s.extend([Do(Cmd::LoadFake(3)), Wait(0.5)]);
            s.extend(click("btn:Render"));
            s.extend([
                Until(Cond::Running, 5.0),
                Do(Cmd::RequestClose),
                Wait(0.5),
                ex("view.dialogs", "1"),
            ]);
            s.extend([
                KeyTap(Key::Enter, CTRL),
                key(Key::Delete),
                KeyTap(Key::O, CTRL),
                Wait(0.2),
            ]);
            s.extend([
                ex("view.running", "true"),
                ex("view.dialogs", "1"),
                log("keys under the dialog"),
            ]);
            s.extend([
                key(Key::ArrowDown),
                key(Key::ArrowDown),
                Wait(0.1),
                log("arrows"),
            ]);
            s.extend(click("dialog:No"));
            s.extend(click("btn:Stop"));
            s.push(Until(Cond::NotRunning, 10.0));
        }
        m if m.starts_with("b_monkey") => {
            // (the known crash of very short clips aside)
            let seed = m.trim_start_matches("b_monkey").parse().unwrap_or(1);
            s.extend([
                Do(Cmd::LoadFake(7)),
                Wait(0.6),
                Monkey(seed, 500),
                Mods(NONE),
            ]);
            s.extend([
                key(Key::Escape),
                Wait(0.3),
                key(Key::Escape),
                Wait(0.3),
                key(Key::Escape),
                Wait(1.5),
            ]);
            s.extend([
                Do(Cmd::Log("after monkey")),
                Do(Cmd::Sane),
                Do(Cmd::CheckSaved),
            ]);
            s.extend(shot("after"));
        }
        _ => return None,
    }
    s.push(log("selftest_done"));
    s.push(Do(Cmd::ForceClose));
    s.push(Wait(5.0));
    Some(s)
}
