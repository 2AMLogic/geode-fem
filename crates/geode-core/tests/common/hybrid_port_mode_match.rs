//! Oracle matching shared by the p=1 and p=2 hybrid port-mode goldens
//! (`hybrid_port_modes.rs`, `hybrid_port_modes_p2.rs`): the reference window
//! their completeness tests pair inside, and the strict one-to-one pairing
//! of FEM `β²` with closed-form roots.
//!
//! Pulled in by path, not through `common/mod.rs`, so no other test binary
//! compiles it:
//! `#[path = "common/hybrid_port_mode_match.rs"] mod hybrid_port_mode_match;`.
//!
//! Both suites solve the same slab-loaded guide, so the cutoff and the
//! treatment of ties live here once: a p=1 and a p=2 completeness check on
//! the same case cannot drift apart. [`assert_one_to_one`] does not depend on
//! [`oracle_window`]; each suite also pairs root lists it selected itself.

use geode_core::analytic::loaded_guide::{LoadedGuideMode, SlabLoadedGuide};

/// The oracle roots of one case inside `−K_e < β² < k₀²ε_max`.
pub struct OracleWindow {
    /// Propagating roots (`β² > 0`), all of which are in the window.
    pub n_propagating: usize,
    /// Window floor `−K_e`: the midpoint between the last evanescent root
    /// kept and the first one left out.
    pub floor: f64,
    /// The roots strictly above [`Self::floor`], by descending `β²`.
    pub roots: Vec<LoadedGuideMode>,
}

/// The window holding every propagating root of `guide` at `k0` and its
/// first `n_evanescent` evanescent ones, from a root search down to
/// `β² = −200`. Panics unless exactly those roots lie above the floor.
pub fn oracle_window(guide: &SlabLoadedGuide, k0: f64, n_evanescent: usize) -> OracleWindow {
    let all = guide.modes(k0, -200.0);
    let n_propagating = all.iter().filter(|m| m.beta_sq > 0.0).count();
    let ev: Vec<&LoadedGuideMode> = all.iter().filter(|m| m.beta_sq < 0.0).collect();
    let floor = 0.5 * (ev[n_evanescent - 1].beta_sq + ev[n_evanescent].beta_sq);
    let roots: Vec<LoadedGuideMode> = all.iter().filter(|m| m.beta_sq > floor).copied().collect();
    assert_eq!(roots.len(), n_propagating + n_evanescent);
    OracleWindow {
        n_propagating,
        floor,
        roots,
    }
}

/// One-to-one assignment check of FEM `β²` (descending) against oracle roots
/// (descending): equal counts, paired in order, and each FEM value strictly
/// nearer its own oracle root than any other root (so the bijection is the
/// nearest-neighbour one, not an artifact of sorting). Returns the worst
/// `|Δβ²|`.
pub fn assert_one_to_one(label: &str, fem: &[f64], oracle: &[LoadedGuideMode]) -> f64 {
    assert_eq!(
        fem.len(),
        oracle.len(),
        "{label}: FEM returned {} modes, oracle has {} in the window\n FEM {fem:?}\n oracle {:?}",
        fem.len(),
        oracle.len(),
        oracle.iter().map(|m| m.beta_sq).collect::<Vec<_>>()
    );
    let mut worst = 0.0_f64;
    for (i, (&g, o)) in fem.iter().zip(oracle).enumerate() {
        let d_own = (g - o.beta_sq).abs();
        for (j, other) in oracle.iter().enumerate() {
            if j != i {
                assert!(
                    d_own < (g - other.beta_sq).abs(),
                    "{label}: FEM β² {g} is not nearest its paired root {o:?} (other root {other:?})"
                );
            }
        }
        worst = worst.max(d_own);
    }
    worst
}
