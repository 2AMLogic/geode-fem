//! Helpers shared by the p=1 and p=2 hybrid strip-line goldens
//! (`hybrid_strip_line.rs`, `hybrid_strip_line_p2.rs`): how a sweep is
//! decoded and measured, and the port options they drive it with.
//!
//! Pulled in by path, not through `common/mod.rs`, so no other test binary
//! compiles it:
//! `#[path = "common/strip_line.rs"] mod strip_line;`.

use faer::c64;
use geode_core::driven::ports::{HybridChannelReport, HybridLineReport, HybridWavePortOpts};

/// Default port options with the accuracy estimate switched off.
pub fn quiet() -> HybridWavePortOpts {
    HybridWavePortOpts {
        accuracy: None,
        ..Default::default()
    }
}

/// `e^{−jβL}`.
pub fn phase(beta: f64, len: f64) -> c64 {
    c64::new(0.0, -beta * len).exp()
}

/// Largest `σ_max(S)²` bound used here: `max_j Σ_i |S_ij|²` (column power).
pub fn max_column_power(s: &[c64], n: usize) -> f64 {
    (0..n)
        .map(|j| (0..n).map(|i| s[i * n + j].norm_sqr()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Reciprocity error `max_ij |S_ij − S_ji|` of the row-major `n × n` `S`.
pub fn max_asym(s: &[c64], n: usize) -> f64 {
    let mut w = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            w = w.max((s[i * n + j] - s[j * n + i]).norm());
        }
    }
    w
}

/// The channel's line quantities, which a strip face must report.
pub fn line(c: &HybridChannelReport) -> &HybridLineReport {
    c.line.as_ref().expect("line quantities on a strip face")
}
