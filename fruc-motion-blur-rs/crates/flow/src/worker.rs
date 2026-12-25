//! The helper's side: the current program started with [`WORKER_ARG`] runs one render (or
//! support check) and talks to the app over its standard streams (see `protocol`).

use std::cell::Cell;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use fmb_native as nat;

use crate::protocol::{CANCEL, Message, Request, line};

/// The hidden first argument that makes the program a Flow blur helper.
pub(crate) const WORKER_ARG: &str = "--fmb-flow-worker";

/// Set once this program has proven that its `main` calls [`worker_main`]; only such a
/// program can be started again as a helper (a test binary, say, renders in-process).
static HOST: AtomicBool = AtomicBool::new(false);

pub(crate) fn can_start() -> bool {
    HOST.load(Ordering::Relaxed)
}

/// To be called first thing in `main`: `Some(exit code)` when this process was started as a
/// Flow blur helper (and has done its work), `None` for a normal start.
pub fn worker_main() -> Option<ExitCode> {
    if std::env::args_os().nth(1).is_none_or(|a| a != WORKER_ARG) {
        HOST.store(true, Ordering::Relaxed);
        return None;
    }
    fmb_core::quiet_crashes();
    Some(match serve() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("flow worker: {e}");
            ExitCode::FAILURE
        }
    })
}

fn serve() -> Result<(), String> {
    let (input, output) = fmb_core::take_worker_pipes().map_err(|e| e.to_string())?;
    let mut input = BufReader::new(input);
    let mut first = String::new();
    input.read_line(&mut first).map_err(|e| e.to_string())?;
    let request: Request = serde_json::from_str(&first).map_err(|e| e.to_string())?;
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    // Ends with the process.
    std::thread::spawn(move || {
        let mut text = String::new();
        loop {
            text.clear();
            match input.read_line(&mut text) {
                Ok(n) if n > 0 && text.trim() != CANCEL => {}
                _ => break,
            }
        }
        flag.store(true, Ordering::Relaxed);
    });
    let out = Out {
        pipe: Mutex::new(output),
        gone: cancel.clone(),
    };
    let answer = match request {
        Request::Support { device } => match crate::support_here(device) {
            Ok(()) => Message::Done { stats: None },
            Err(message) => Message::Error { message },
        },
        Request::Render { attempt, params } => {
            let mut params = params.0;
            // the app starts a new process instead: this one's driver may hang after a reset
            params.retry_device_lost = false;
            render(&params, attempt, &cancel, &out)
        }
    };
    out.send(&answer);
    Ok(())
}

struct Out {
    pipe: Mutex<File>,
    /// set when nobody listens any more: the render is cancelled
    gone: Arc<AtomicBool>,
}

impl Out {
    fn send(&self, message: &Message) {
        let Ok(text) = line(message) else { return };
        let mut pipe = self.pipe.lock().unwrap_or_else(PoisonError::into_inner);
        if pipe
            .write_all(text.as_bytes())
            .and_then(|()| pipe.flush())
            .is_err()
        {
            self.gone.store(true, Ordering::Relaxed);
        }
    }
}

/// Failures to provoke in tests, at a frame count of the first attempt:
/// `FMB_TEST_WORKER_HANG`, `FMB_TEST_WORKER_CRASH`, `FMB_TEST_WORKER_DEVICE_LOST`.
#[derive(Default)]
struct Hooks {
    hang: Option<u64>,
    crash: Option<u64>,
    device_lost: Option<u64>,
}

impl Hooks {
    fn for_attempt(attempt: u32) -> Self {
        if attempt > 0 {
            return Self::default();
        }
        let at = |name| std::env::var(name).ok().and_then(|v| v.trim().parse().ok());
        Self {
            hang: at("FMB_TEST_WORKER_HANG"),
            crash: at("FMB_TEST_WORKER_CRASH"),
            device_lost: at("FMB_TEST_WORKER_DEVICE_LOST"),
        }
    }
}

fn render(p: &nat::NativeParams, attempt: u32, cancel: &AtomicBool, out: &Out) -> Message {
    let hooks = Hooks::for_attempt(attempt);
    let lost = Cell::new(false);
    // Progress is sent from the render thread only, never from a timer: silence is how the
    // app sees that the driver hangs.
    let mut progress = |pr: nat::Progress| {
        out.send(&Message::Progress {
            done: pr.frames_done,
            total: pr.frames_total,
            fps: pr.fps,
        });
        let reached = |at: Option<u64>| at.is_some_and(|n| pr.frames_done >= n);
        if reached(hooks.hang) {
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        }
        if reached(hooks.crash) {
            std::process::abort();
        }
        if reached(hooks.device_lost) {
            lost.set(true);
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let mut log = |l: &str| out.send(&Message::Log { line: l.to_owned() });
    let result = catch_unwind(AssertUnwindSafe(|| {
        nat::render_with_log(p, cancel, &mut progress, &mut log)
    }));
    let failed = |message: String| Message::Error { message };
    if lost.get() {
        return failed("simulated ERROR_DEVICE_LOST".into());
    }
    match result {
        Ok(Ok(st)) => Message::Done {
            stats: Some((&st).into()),
        },
        Ok(Err(e)) => failed(e.0),
        Err(_) => failed("the engine panicked".into()),
    }
}
