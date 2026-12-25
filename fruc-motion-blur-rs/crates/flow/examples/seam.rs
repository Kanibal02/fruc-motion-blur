//! Drives fmb-flow through core's `run_job` (the seam the queue and the CLI use).
//!
//!     cargo run -p fmb-flow --example seam -- <input> <out-dir> [cancel-after-ms]
//!
//! Prints every progress event and the outcome; with a cancel delay the token is cancelled
//! (as the queue's Skip does) that long after the job starts, so it does not depend on the
//! engine reporting progress.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use fmb_core::{CancelToken, Codec, Engine, Event, JobRequest, Settings, Stage, run_job};

fn main() {
    let mut args = std::env::args().skip(1);
    let input = PathBuf::from(args.next().expect("input"));
    let out = args.next().expect("out-dir");
    let cancel_ms: Option<u64> = args.next().and_then(|v| v.parse().ok());
    println!("pid {}", std::process::id());
    let settings = Settings {
        engine: Engine::Native,
        codec: Codec::Hevc,
        output_same_as_source: false,
        output_directory: out,
        ..Settings::default()
    };
    let token = CancelToken::new();
    let renderer = fmb_flow::renderer();
    let req = JobRequest {
        input: &input,
        settings: &settings,
        cancel: &token,
        remux_partial_on_cancel: true,
        native: Some(renderer.as_ref()),
        probe: None,
    };
    let t0 = Instant::now();
    if let Some(ms) = cancel_ms {
        let t = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(ms));
            println!("{:7.3}s cancelling", t0.elapsed().as_secs_f64());
            t.cancel();
        });
    }
    let mut stage = Stage::Probing;
    let outcome = run_job(&req, &mut |e| match e {
        Event::Stage(s) => stage = s,
        Event::Progress(p) => {
            println!(
                "{:7.3}s {:?} {:5.1}% processed {:.3}s speed {:?}",
                t0.elapsed().as_secs_f64(),
                stage,
                p.fraction * 100.0,
                p.processed_secs,
                p.speed
            );
        }
        Event::Log { line, .. } => println!("log: {line}"),
        _ => {}
    });
    println!("{:.3}s outcome: {outcome:?}", t0.elapsed().as_secs_f64());
}
