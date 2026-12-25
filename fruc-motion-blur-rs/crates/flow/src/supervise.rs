//! The app's side of the helper: starting it, watching that it makes progress, and starting
//! it again when the graphics driver took it down.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use fmb_core::Helper;

use crate::protocol::{CANCEL, Message, Request, Stats, line};
use crate::worker::WORKER_ARG;

/// Renders are tried this often before they fail.
pub(crate) const ATTEMPTS: u32 = 3;
pub(crate) const RESTART_WARNING: &str =
    "warning: the graphics driver reset during the render; starting this file again";
const GAVE_UP: &str = "the render stopped 3 times in a row, most likely because the graphics \
                       driver keeps resetting; restart the PC or update the graphics driver, \
                       then try again";
/// The engine's (and Vulkan's) name for a driver reset.
const DEVICE_LOST: &str = "ERROR_DEVICE_LOST";

/// Did the driver reset cause this error? It names itself, or it took ffmpeg's NVDEC / NVENC
/// process down first (seen for real: "hevc_nvenc: Failed unlocking input buffer!: generic
/// error (20)" at 40 % of a 4K render). Only after frames were rendered: an encoder that
/// refuses its settings does so at the start, and a full disk stays full.
fn is_reset(message: &str, rendered: bool) -> bool {
    message.contains(DEVICE_LOST)
        || (rendered
            && (message.contains("encoder exited") || message.contains("decoder exited"))
            && !message.contains("No space left"))
}

/// How long the helper may be silent. Generous: a slow PC still reports every few frames.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// from the start to the first progress
    pub start: Duration,
    /// between two progress messages
    pub stall: Duration,
    /// after (nearly) the last frame, while the output is completed
    pub finish: Duration,
    /// after a cancel was sent
    pub cancel: Duration,
    /// how often the cancel token is looked at
    pub poll: Duration,
}

impl Limits {
    pub(crate) const RENDER: Limits = Limits {
        start: Duration::from_secs(60),
        stall: Duration::from_secs(30),
        finish: Duration::from_secs(60),
        cancel: Duration::from_secs(3),
        poll: Duration::from_millis(50),
    };

    /// One answer within `limit`.
    pub(crate) fn answer(limit: Duration) -> Limits {
        Limits {
            start: limit,
            stall: limit,
            finish: limit,
            ..Limits::RENDER
        }
    }
}

pub(crate) enum Received {
    Message(Message),
    /// nothing within the wait
    Idle,
    /// the helper is gone; how it ended
    Closed(String),
}

/// One running helper.
pub(crate) trait Link {
    fn receive(&mut self, wait: Duration) -> Received;
    fn cancel(&mut self);
    /// After its final answer: give it a moment to exit by itself.
    fn finish(&mut self);
    /// Ends it and everything it started.
    fn kill(&mut self);
    /// The last lines it wrote to stderr.
    fn stderr_tail(&mut self) -> Vec<String>;
}

/// How one attempt ended.
#[derive(Debug, PartialEq)]
pub(crate) enum End {
    Done(Option<Stats>),
    /// an ordinary error, or cancelled: not retried
    Failed(String),
    /// the driver reset, hung or took the helper down
    Restart(String),
}

/// Follows one helper to its end. The helper is dealt with (finished or killed) on return.
pub(crate) fn follow<L: Link>(
    link: &mut L,
    limits: Limits,
    cancelled: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(u64, u64, f64),
    log: &mut dyn FnMut(&str),
) -> End {
    let mut limit = limits.start;
    // Time spent waiting since the last progress. Added up wait by wait and capped, so that
    // a PC that slept (or a suspended app) does not look like a hang.
    let mut silent = Duration::ZERO;
    let mut since_cancel = None::<Duration>;
    let cap = limits.poll * 4;
    let mut rendered = false;
    loop {
        if since_cancel.is_none() && cancelled() {
            link.cancel();
            since_cancel = Some(Duration::ZERO);
        }
        let t0 = Instant::now();
        let received = link.receive(limits.poll);
        let waited = t0.elapsed().min(cap);
        silent += waited;
        match received {
            Received::Message(Message::Progress { done, total, fps }) => {
                silent = Duration::ZERO;
                rendered |= done > 0;
                // the engine's total is an estimate: near it, the output is being completed
                limit = if total > 0 && done.saturating_mul(100) >= total.saturating_mul(95) {
                    limits.finish
                } else {
                    limits.stall
                };
                progress(done, total, fps);
            }
            Received::Message(Message::Log { line }) => log(&line),
            Received::Message(Message::Done { stats }) => {
                link.finish();
                return End::Done(stats);
            }
            Received::Message(Message::Error { message }) => {
                if is_reset(&message, rendered) && !cancelled() {
                    link.kill();
                    report_stderr(link, log);
                    return End::Restart(message);
                }
                link.finish();
                return End::Failed(message);
            }
            Received::Idle => {}
            Received::Closed(how) => {
                link.kill();
                if cancelled() {
                    return End::Failed("cancelled".into());
                }
                report_stderr(link, log);
                return End::Restart(format!("the render process ended without a result ({how})"));
            }
        }
        if let Some(t) = &mut since_cancel {
            *t += waited;
            if *t >= limits.cancel {
                link.kill();
                return End::Failed("cancelled".into());
            }
        } else if silent >= limit {
            link.kill();
            report_stderr(link, log);
            return End::Restart(format!("no progress for {} s", limit.as_secs()));
        }
    }
}

fn report_stderr<L: Link>(link: &mut L, log: &mut dyn FnMut(&str)) {
    for l in link.stderr_tail() {
        log(&format!("flow worker: {l}"));
    }
}

/// Renders with a fresh helper from `start(attempt)`, again after a driver reset or hang.
pub(crate) fn supervise<L: Link>(
    start: &mut dyn FnMut(u32) -> Result<L, String>,
    limits: Limits,
    cancelled: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(u64, u64, f64),
    log: &mut dyn FnMut(&str),
) -> Result<Option<Stats>, String> {
    for attempt in 0..ATTEMPTS {
        if cancelled() {
            return Err("cancelled".into());
        }
        let mut link = start(attempt)?;
        match follow(&mut link, limits, cancelled, progress, log) {
            End::Done(stats) => return Ok(stats),
            End::Failed(message) => return Err(message),
            End::Restart(why) => {
                if cancelled() {
                    return Err("cancelled".into());
                }
                log(&format!("flow worker: {why}"));
                if attempt + 1 < ATTEMPTS {
                    log(RESTART_WARNING);
                    progress(0, 0, 0.0);
                }
            }
        }
    }
    Err(GAVE_UP.into())
}

/// A helper process: this program started again with [`WORKER_ARG`].
pub(crate) struct ProcessLink {
    helper: Helper,
    /// lines for its stdin, written on a thread so a hung helper cannot block the app
    input: Option<Sender<String>>,
    output: Receiver<Message>,
    stderr: Arc<Mutex<VecDeque<String>>>,
    stderr_done: Receiver<()>,
    exited: Option<Instant>,
}

const STDERR_LINES: usize = 20;

impl ProcessLink {
    pub(crate) fn start(request: &Request, low_priority: bool) -> Result<Self, String> {
        let failed = |e: &dyn std::fmt::Display| format!("could not start the render process: {e}");
        let exe = std::env::current_exe().map_err(|e| failed(&e))?;
        let request = line(request).map_err(|e| failed(&e))?;
        let (helper, pipes) =
            Helper::spawn(&exe, &[WORKER_ARG], low_priority).map_err(|e| failed(&e))?;

        let (input, lines) = channel::<String>();
        let mut stdin = pipes.stdin;
        std::thread::spawn(move || {
            for l in lines {
                if stdin
                    .write_all(l.as_bytes())
                    .and_then(|()| stdin.flush())
                    .is_err()
                {
                    break;
                }
            }
        });
        let _ = input.send(request);

        let (tx, output) = channel();
        let stdout = pipes.stdout;
        std::thread::spawn(move || {
            for bytes in BufReader::new(stdout).split(b'\n') {
                let Ok(bytes) = bytes else { break };
                let message = serde_json::from_slice(&bytes).unwrap_or_else(|_| Message::Log {
                    line: String::from_utf8_lossy(&bytes).into_owned(),
                });
                if tx.send(message).is_err() {
                    break;
                }
            }
        });

        let stderr = Arc::new(Mutex::new(VecDeque::new()));
        let (done, stderr_done) = channel();
        let tail = stderr.clone();
        let errors = pipes.stderr;
        std::thread::spawn(move || {
            for bytes in BufReader::new(errors).split(b'\n') {
                let Ok(bytes) = bytes else { break };
                let text = String::from_utf8_lossy(&bytes).trim_end().to_owned();
                if text.is_empty() {
                    continue;
                }
                let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
                if tail.len() == STDERR_LINES {
                    tail.pop_front();
                }
                tail.push_back(text);
            }
            let _ = done.send(());
        });

        Ok(ProcessLink {
            helper,
            input: Some(input),
            output,
            stderr,
            stderr_done,
            exited: None,
        })
    }

    fn status(&self, wait: Duration) -> String {
        match self.helper.wait_timeout(wait) {
            Ok(Some(status)) => status.to_string(),
            _ => "it closed its output".into(),
        }
    }
}

impl Link for ProcessLink {
    fn receive(&mut self, wait: Duration) -> Received {
        match self.output.recv_timeout(wait) {
            Ok(m) => Received::Message(m),
            Err(RecvTimeoutError::Disconnected) => {
                Received::Closed(self.status(Duration::from_secs(2)))
            }
            Err(RecvTimeoutError::Timeout) => {
                // Gone, but something it started still holds the output pipe open.
                if matches!(self.helper.wait_timeout(Duration::ZERO), Ok(Some(_))) {
                    let since = *self.exited.get_or_insert_with(Instant::now);
                    if since.elapsed() > Duration::from_secs(1) {
                        return Received::Closed(self.status(Duration::ZERO));
                    }
                }
                Received::Idle
            }
        }
    }

    fn cancel(&mut self) {
        if let Some(input) = &self.input {
            let _ = input.send(format!("{CANCEL}\n"));
        }
    }

    fn finish(&mut self) {
        self.input = None;
        let _ = self.helper.wait_timeout(Duration::from_secs(3));
        self.helper.kill();
    }

    fn kill(&mut self) {
        self.helper.kill();
        self.input = None;
    }

    fn stderr_tail(&mut self) -> Vec<String> {
        let _ = self.stderr_done.recv_timeout(Duration::from_millis(500));
        let mut tail = self.stderr.lock().unwrap_or_else(PoisonError::into_inner);
        tail.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    enum Step {
        Say(Message),
        /// silence for this long
        Wait(u64),
        Die,
    }

    /// Plays `steps`, then stays silent for ever (a hang).
    struct Fake {
        steps: VecDeque<Step>,
        calls: Rc<RefCell<Vec<&'static str>>>,
        /// answers a cancel
        obeys: bool,
        cancelled: bool,
    }

    impl Link for Fake {
        fn receive(&mut self, wait: Duration) -> Received {
            if self.cancelled && self.obeys {
                return Received::Message(Message::Error {
                    message: "cancelled".into(),
                });
            }
            match self.steps.pop_front() {
                Some(Step::Say(m)) => Received::Message(m),
                Some(Step::Die) => Received::Closed("exit code: 3".into()),
                Some(Step::Wait(ms)) => {
                    std::thread::sleep(wait);
                    if let Some(left) = ms.checked_sub(wait.as_millis() as u64)
                        && left > 0
                    {
                        self.steps.push_front(Step::Wait(left));
                    }
                    Received::Idle
                }
                None => {
                    std::thread::sleep(wait);
                    Received::Idle
                }
            }
        }
        fn cancel(&mut self) {
            self.cancelled = true;
            self.calls.borrow_mut().push("cancel");
        }
        fn finish(&mut self) {
            self.calls.borrow_mut().push("finish");
        }
        fn kill(&mut self) {
            self.calls.borrow_mut().push("kill");
        }
        fn stderr_tail(&mut self) -> Vec<String> {
            Vec::new()
        }
    }

    const FAST: Limits = Limits {
        start: Duration::from_millis(300),
        stall: Duration::from_millis(150),
        finish: Duration::from_millis(600),
        cancel: Duration::from_millis(100),
        poll: Duration::from_millis(10),
    };

    fn progress(done: u64) -> Step {
        Step::Say(Message::Progress {
            done,
            total: 100,
            fps: 1.0,
        })
    }
    fn done() -> Step {
        Step::Say(Message::Done { stats: None })
    }
    fn error(message: &str) -> Step {
        Step::Say(Message::Error {
            message: message.into(),
        })
    }

    struct Ran {
        result: Result<Option<Stats>, String>,
        attempts: u32,
        calls: Vec<&'static str>,
        frames: Vec<u64>,
        warnings: usize,
    }

    /// One script per attempt; `cancel_at`: cancel once this frame count is reported.
    fn run(scripts: Vec<Vec<Step>>, obeys: bool, cancel_at: Option<u64>) -> Ran {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut scripts = VecDeque::from(scripts);
        let mut attempts = 0;
        let cancelled = Cell::new(false);
        let mut frames = Vec::new();
        let mut warnings = 0;
        let result = supervise(
            &mut |attempt| {
                assert_eq!(attempt, attempts);
                attempts += 1;
                Ok(Fake {
                    steps: scripts.pop_front().expect("one attempt too many").into(),
                    calls: calls.clone(),
                    obeys,
                    cancelled: false,
                })
            },
            FAST,
            &|| cancelled.get(),
            &mut |d, _, _| {
                frames.push(d);
                if Some(d) == cancel_at {
                    cancelled.set(true);
                }
            },
            &mut |l| warnings += usize::from(l == RESTART_WARNING),
        );
        let calls = calls.borrow().clone();
        Ran {
            result,
            attempts,
            calls,
            frames,
            warnings,
        }
    }

    #[test]
    fn normal_render() {
        let r = run(vec![vec![progress(1), progress(100), done()]], true, None);
        assert_eq!(r.result, Ok(None));
        assert_eq!((r.attempts, r.warnings), (1, 0));
        assert_eq!(r.calls, ["finish"]);
        assert_eq!(r.frames, [1, 100]);
    }

    #[test]
    fn a_reset_that_kills_ffmpeg_restarts() {
        let nvenc = "encoder exited with exit code: 0xb1b4b1ab: [hevc_nvenc] Failed unlocking \
                     input buffer!: generic error (20)";
        assert!(is_reset(nvenc, true));
        assert!(
            !is_reset(nvenc, false),
            "refused at the start: an ordinary error"
        );
        assert!(!is_reset(
            "encoder exited with 1: No space left on device",
            true
        ));
        assert!(!is_reset("the input segment has no video frames", true));
        assert!(is_reset("vkQueueSubmit2 failed: ERROR_DEVICE_LOST", false));
        let r = run(
            vec![vec![progress(10), error(nvenc)], vec![progress(10), done()]],
            true,
            None,
        );
        assert!(r.result.is_ok());
    }

    #[test]
    fn ordinary_errors_are_not_retried() {
        let r = run(vec![vec![error("decoder exited with 1")]], true, None);
        assert_eq!(r.result, Err("decoder exited with 1".into()));
        assert_eq!((r.attempts, r.warnings), (1, 0));
    }

    #[test]
    fn hang_crash_and_device_lost_restart() {
        let r = run(
            vec![
                vec![progress(1), progress(40)], // then nothing
                vec![progress(10), Step::Die],
                vec![progress(100), done()],
            ],
            true,
            None,
        );
        assert_eq!(r.result, Ok(None));
        assert_eq!((r.attempts, r.warnings), (3, 2));
        assert_eq!(r.calls, ["kill", "kill", "finish"]);
        assert_eq!(r.frames, [1, 40, 0, 10, 0, 100]);
        let r = run(
            vec![vec![error("x: ERROR_DEVICE_LOST")], vec![done()]],
            true,
            None,
        );
        assert_eq!(r.result, Ok(None));
        assert_eq!((r.attempts, r.warnings), (2, 1));
    }

    #[test]
    fn gives_up_after_three_attempts() {
        let r = run(vec![vec![Step::Die], vec![], vec![Step::Die]], true, None);
        assert_eq!(r.result, Err(GAVE_UP.into()));
        assert_eq!((r.attempts, r.warnings), (3, 2));
    }

    #[test]
    fn slow_progress_and_slow_finishing_are_not_hangs() {
        // slower than the stall limit before the first frame and after the last one
        let r = run(
            vec![vec![
                Step::Wait(200),
                progress(1),
                Step::Wait(80),
                progress(2),
                Step::Wait(80),
                progress(99),
                Step::Wait(300),
                done(),
            ]],
            true,
            None,
        );
        assert_eq!(r.result, Ok(None));
        assert_eq!(r.attempts, 1);
    }

    #[test]
    fn logs_do_not_hide_a_hang() {
        let chatter = |_| {
            [
                Step::Wait(20),
                Step::Say(Message::Log {
                    line: "decoder: x".into(),
                }),
            ]
        };
        let script = [progress(1)]
            .into_iter()
            .chain((0..20).flat_map(chatter))
            .collect();
        let r = run(vec![script, vec![done()]], true, None);
        assert_eq!(r.attempts, 2);
    }

    #[test]
    fn cancel_is_answered_or_enforced() {
        for (obeys, end) in [(true, "finish"), (false, "kill")] {
            let r = run(vec![vec![progress(5)]], obeys, Some(5));
            assert_eq!(r.result, Err("cancelled".into()), "obeys {obeys}");
            assert_eq!(r.calls, ["cancel", end]);
            assert_eq!((r.attempts, r.warnings), (1, 0));
        }
        // a crash while cancelling is not retried
        let r = run(vec![vec![progress(5), Step::Die]], false, Some(5));
        assert_eq!(r.result, Err("cancelled".into()));
        assert_eq!(r.attempts, 1);
    }
}
