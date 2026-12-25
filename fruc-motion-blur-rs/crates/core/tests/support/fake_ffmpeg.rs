//! A stand-in for ffmpeg used by `tests/process.rs`, so the process handling of `run_job`
//! (progress, stderr, graceful stop, exit codes, clean-up) is tested without a GPU.
//!
//! What it does is read from the input file: `key=value` lines prefixed with the stage
//! (`render.` when the arguments have no `-movflags`, `remux.` otherwise; run as ffprobe, the
//! input is the last argument and `render.` applies). By default the
//! render copies its input to its output, so the remux sees the same directives.
//!
//! - `exit=N` exit code (default 0)
//! - `progress=N` progress blocks printed on stdout, 1 s of output each at 2x (default 2)
//! - `stderr=N` lines printed on stderr (default 1)
//! - `wait=none|q|forever`: `q` waits for a `q` line on stdin, then writes the output and
//!   exits (ffmpeg's graceful stop); `forever` writes the output, then never exits
//! - `write=copy|none|empty` (default copy)
//! - `linger=N`: before exiting, start a copy of itself that inherits stdout and stderr and
//!   sleeps N seconds, so the pipes stay open after this process exited (as when a pipe handle
//!   leaks into an unrelated process)

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--linger") {
        let secs: u64 = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(0);
        std::thread::sleep(Duration::from_secs(secs));
        return;
    }
    let stage = if args.iter().any(|a| a == "-movflags") {
        "remux"
    } else {
        "render"
    };
    let input = args
        .iter()
        .position(|a| a == "-i")
        .and_then(|i| args.get(i + 1))
        .or(args.last()) // ffprobe: the input is the last argument
        .cloned()
        .unwrap_or_default();
    let output = args.last().cloned().unwrap_or_default();
    let text = std::fs::read(&input)
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default();
    let prefix = format!("{stage}.");
    let d: HashMap<String, String> = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix(&prefix))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let get = |k: &str, default: &str| d.get(k).cloned().unwrap_or_else(|| default.to_string());
    let exit: i32 = get("exit", "0").parse().unwrap_or(0);
    let blocks: u64 = get("progress", "2").parse().unwrap_or(2);
    let stderr_lines: u64 = get("stderr", "1").parse().unwrap_or(1);
    let wait = get("wait", "none");
    let write = get("write", "copy");

    let write_output = || match write.as_str() {
        "none" => {}
        "empty" => {
            std::fs::write(&output, b"").unwrap();
        }
        _ => {
            std::fs::copy(&input, &output).unwrap();
        }
    };

    for i in 1..=stderr_lines {
        eprintln!("fake {stage} stderr {i}");
    }
    let mut out = std::io::stdout();
    for i in 1..=blocks {
        let _ = write!(
            out,
            "frame={i}\nout_time_us={}\nspeed=2.0x\nprogress=continue\n",
            i * 1_000_000
        );
        let _ = out.flush();
        std::thread::sleep(Duration::from_millis(20));
    }
    match wait.as_str() {
        "q" => {
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                match line {
                    Ok(l) if l.trim() == "q" => break,
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            eprintln!("fake {stage} got q");
            write_output();
        }
        "forever" => {
            write_output();
            std::thread::sleep(Duration::from_secs(120));
        }
        _ => write_output(),
    }
    let _ = write!(
        out,
        "out_time_us={}\nspeed=2.0x\nprogress=end\n",
        blocks * 1_000_000
    );
    let _ = out.flush();
    let linger = get("linger", "0");
    if linger != "0"
        && let Ok(me) = std::env::current_exe()
    {
        let _ = std::process::Command::new(me)
            .args(["--linger", &linger])
            .stdin(std::process::Stdio::null())
            .spawn();
    }
    std::process::exit(exit);
}
