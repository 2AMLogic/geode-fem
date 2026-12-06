//! Shared peak-RSS sampler for the `patch_conformal_*` examples (issue
//! #1838): the `ps`-polling [`with_peak_rss`] that was triplicated across the
//! baseline, convergence and nested-DOF examples. Each example keeps its own
//! sampling period and passes it in.
//!
//! Pull it in with
//! `#[path = "../tests/common/peak_rss.rs"] mod peak_rss;`.

use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// Max of `ps -o rss=` samples (GiB) while `f` runs, sampled every `period`.
pub fn with_peak_rss<T>(period: Duration, f: impl FnOnce() -> T) -> (T, f64) {
    let pid = std::process::id().to_string();
    let stop = Arc::new(AtomicBool::new(false));
    let peak_kib = Arc::new(AtomicU64::new(0));
    let sampler = {
        let stop = Arc::clone(&stop);
        let peak_kib = Arc::clone(&peak_kib);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output()
                    && let Ok(kib) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>()
                {
                    peak_kib.fetch_max(kib, Ordering::Relaxed);
                }
                std::thread::sleep(period);
            }
        })
    };
    let out = f();
    stop.store(true, Ordering::Relaxed);
    sampler.join().expect("rss sampler");
    let gib = peak_kib.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    (out, gib)
}
