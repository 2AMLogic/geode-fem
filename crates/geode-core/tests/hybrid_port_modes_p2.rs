//! Epic #836 Phase 3b (issue #1890): the **p=2** Nédélec-2 + P2-Lagrange
//! mixed `E_t`–`E_z` face pencil ([`geode_core::analytic::port_modes`],
//! `assemble_hybrid_blocks_p2` / `solve_hybrid_port_modes_p2`) against the
//! closed-form LSE/LSM dispersion of a slab-loaded rectangular guide
//! ([`geode_core::analytic::loaded_guide`]) and the empty-guide TE/TM
//! spectrum of a uniform fill. It is the p=2 counterpart of
//! `hybrid_port_modes.rs`, on the same fixture.
//!
//! Fixture: PEC guide `a = 2`, `b = 1`, slab `0 ≤ y ≤ d = b/2`, structured
//! [`rect_tri_mesh`] with `nx = 2·ny` and `ny` even so the interface lies on
//! mesh edges. "Fine" is `h = b/16`.
//!
//! Run: `cargo test -p geode-core --release --test hybrid_port_modes_p2 -- --nocapture`.
//! The numbers recorded in each test's doc comment are the measured values
//! (release, main `062c6ce5` + this change).
//!
//! The PEC masks come from [`HybridPecMasks::p2_masks`], i.e. from the same
//! boundary detection a 3-D volume PEC mask feeds at p=1, so these tests also
//! cover the p=2 mask rule (both edge DOFs and the midpoint of a PEC edge
//! eliminated, a node Dirichlet iff it touches a PEC edge).

use faer::c64;
use geode_core::analytic::loaded_guide::{LoadedGuideMode, LsFamily, SlabLoadedGuide};
use geode_core::analytic::port_mode_accuracy::{
    UniformRefinement, match_refined_modes, mode_accuracy_p2, mode_local_indicator,
};
use geode_core::analytic::port_mode_sensitivity::{
    FaceDesign, FaceModes, PortFace, PortModeSensitivityError, cluster_sensitivity, real_eps,
};
use geode_core::analytic::port_modes::{
    HybridPecMasks, HybridPecMasksP2, HybridPortMode, HybridPortModeSet, HybridPortOpts,
    NULL_BETA_SQ_TOL, assemble_hybrid_blocks_p2, assemble_hybrid_pencil, discrete_gradient_p2,
    solve_hybrid_port_modes, solve_hybrid_port_modes_p2, sparse_matvec,
    transverse_pairing_vector_p2,
};
use geode_core::analytic::waveguide::{TriMesh, rect_tri_mesh};

const A: f64 = 2.0;
const B: f64 = 1.0;
const D: f64 = 0.5;

/// Relative `β` error allowed at `h = b/16` (the issue's bar).
const BETA_TOL: f64 = 5e-3;
/// Smallest accepted `β²` convergence rate in `h`.
const RATE_MIN: f64 = 3.5;
/// Meshes of a convergence triple: `b/8`, `b/16`, `b/32`.
const TRIPLE: [usize; 3] = [8, 16, 32];

struct Fixture {
    mesh: TriMesh,
    eps_r: Vec<f64>,
    masks: HybridPecMasksP2,
}

/// Slab-loaded guide on an `(2·ny) × ny` structured mesh; `eps_slab` below
/// `y = d`, `eps_top` above (pass equal values for a uniform fill).
fn fixture(ny: usize, eps_slab: f64, eps_top: f64) -> Fixture {
    assert!(
        ny.is_multiple_of(2),
        "ny must be even so y = d is a grid line"
    );
    let mesh = rect_tri_mesh(2 * ny, ny, A, B);
    let eps_r = mesh
        .tris
        .iter()
        .map(|t| {
            let yc = t.iter().map(|&v| mesh.nodes[v as usize][1]).sum::<f64>() / 3.0;
            if yc < D { eps_slab } else { eps_top }
        })
        .collect();
    let masks = HybridPecMasks::from_mesh(&mesh, None).p2_masks(&mesh);
    assert_eq!(
        masks.interior_dof_mask.len(),
        2 * mesh.edges().len() + 2 * mesh.n_tris()
    );
    assert_eq!(
        masks.free_node_mask.len(),
        mesh.n_nodes() + mesh.edges().len()
    );
    Fixture { mesh, eps_r, masks }
}

fn solve(f: &Fixture, k0: f64, n_evanescent: usize) -> HybridPortModeSet {
    let opts = HybridPortOpts {
        n_evanescent,
        ..Default::default()
    };
    solve_hybrid_port_modes_p2(
        &f.mesh,
        &f.eps_r,
        &f.masks.interior_dof_mask,
        &f.masks.free_node_mask,
        k0,
        &opts,
    )
    .unwrap_or_else(|e| panic!("solve: {e}"))
}

#[test]
fn slab_accuracy_uses_the_matched_observed_rate() {
    let k0 = 3.0;
    let f = fixture(4, 2.25, 1.0);
    let masks = HybridPecMasks::from_mesh(&f.mesh, None);
    let face = PortFace {
        mesh: &f.mesh,
        interior_edge_mask: &masks.interior_edge_mask,
        free_node_mask: &masks.free_node_mask,
        k0,
    };
    let opts = HybridPortOpts {
        n_evanescent: 0,
        ..Default::default()
    };
    let coarse = solve(&f, k0, 0);
    let oracle = SlabLoadedGuide::new(A, B, D, 2.25).modes(k0, -60.);
    // Track the isolated LSM10 root independently by proximity to its analytic beta.
    let root = &oracle[0];
    assert_eq!((root.family, root.m, root.n), (LsFamily::Lsm, 1, 0));
    let nearest = |modes: &HybridPortModeSet| {
        modes
            .modes
            .iter()
            .min_by(|a, b| {
                (a.beta_sq - root.beta_sq)
                    .abs()
                    .total_cmp(&(b.beta_sq - root.beta_sq).abs())
            })
            .unwrap()
            .beta
    };
    let m = &coarse.modes[0];
    assert_eq!(m.beta, nearest(&coarse));
    let two_levels = mode_accuracy_p2(face, &f.eps_r, &[m], &opts, false).unwrap()[0].unwrap();
    assert_eq!(two_levels.rate, 2.0);
    let result = mode_accuracy_p2(face, &f.eps_r, &[m], &opts, true).unwrap()[0].unwrap();
    let r = UniformRefinement::new(
        &f.mesh,
        &f.eps_r,
        face.interior_edge_mask,
        face.free_node_mask,
    );
    let rr = UniformRefinement::new(&r.mesh, &r.eps_r, &r.interior_edge_mask, &r.free_node_mask);
    let matched = |r: &UniformRefinement| {
        let masks = HybridPecMasks::from_mesh(&r.mesh, None).p2_masks(&r.mesh);
        nearest(
            &solve_hybrid_port_modes_p2(
                &r.mesh,
                &r.eps_r,
                &masks.interior_dof_mask,
                &masks.free_node_mask,
                k0,
                &opts,
            )
            .unwrap(),
        )
    };
    let (mid, fine) = (matched(&r), matched(&rr));
    assert!((result.beta_refined - mid).norm() < 1e-9);
    let rate = ((m.beta - mid).norm() / (mid - fine).norm())
        .log2()
        .clamp(0.5, 4.);
    assert!(
        rate < 3.999,
        "expected a sub-fourth-order triple, got {rate}"
    );
    assert!(
        (result.rate - rate).abs() < 1e-5,
        "rate {} vs {rate}",
        result.rate
    );
    let estimate = (m.beta - mid).norm() / mid.norm() / (1. - 2_f64.powf(-rate));
    assert!((result.estimate / estimate - 1.).abs() < 1e-6);
    let ratio = result.estimate / beta_err(m.beta_sq, root.beta_sq);
    assert!(
        (0.5..=2.).contains(&ratio),
        "estimate / analytic error = {ratio}"
    );
    println!("LSM10 Richardson exponent {rate:.5}, estimate / coarse analytic error {ratio:.5}");
    let target = estimate / 8.;
    assert!(
        (result.required_h(0.25, target) - 0.25 * (target / estimate).powf(1. / rate)).abs() < 1e-6
    );
}

#[test]
fn p1_apis_reject_quadratic_modes() {
    let f = fixture(4, 2.25, 1.0);
    let k0 = 3.0;
    let quadratic = solve(&f, k0, 0);
    let coarse = &quadratic.modes[0];
    let masks = HybridPecMasks::from_mesh(&f.mesh, None);
    let face = PortFace {
        mesh: &f.mesh,
        interior_edge_mask: &masks.interior_edge_mask,
        free_node_mask: &masks.free_node_mask,
        k0,
    };
    let err = cluster_sensitivity(
        face,
        &real_eps(&f.eps_r),
        FaceModes::Real(&quadratic),
        0,
        &FaceDesign::new(&f.mesh),
    )
    .unwrap_err();
    assert!(
        matches!(err, PortModeSensitivityError::InvalidInput(msg) if msg.contains("DOF layout mismatch"))
    );

    let refinement = UniformRefinement::new(
        &f.mesh,
        &f.eps_r,
        face.interior_edge_mask,
        face.free_node_mask,
    );
    let refined = solve_hybrid_port_modes(
        &refinement.mesh,
        &refinement.eps_r,
        &refinement.interior_edge_mask,
        &refinement.free_node_mask,
        k0,
        &HybridPortOpts {
            n_evanescent: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        std::panic::catch_unwind(|| match_refined_modes(&refinement, &[coarse], &refined)).is_err()
    );
    assert!(
        std::panic::catch_unwind(|| mode_local_indicator(&refinement, coarse, &refined.modes[0]))
            .is_err()
    );
}

#[test]
#[should_panic(expected = "positive on every triangle")]
fn p2_rejects_one_negative_permittivity() {
    let mut f = fixture(4, 2.25, 1.0);
    f.eps_r[0] = -0.1;
    solve(&f, 3.0, 0);
}

#[test]
#[should_panic(expected = "positive on every triangle")]
fn p1_rejects_one_negative_permittivity() {
    let mut f = fixture(4, 2.25, 1.0);
    f.eps_r[0] = -0.1;
    let masks = HybridPecMasks::from_mesh(&f.mesh, None);
    let _ = solve_hybrid_port_modes(
        &f.mesh,
        &f.eps_r,
        &masks.interior_edge_mask,
        &masks.free_node_mask,
        3.0,
        &HybridPortOpts::default(),
    );
}

fn beta_abs(beta_sq: f64) -> f64 {
    beta_sq.abs().sqrt()
}

/// Relative `β` error of a FEM `β²` against an oracle `β²`.
fn beta_err(fem: f64, oracle: f64) -> f64 {
    (beta_abs(fem) - beta_abs(oracle)).abs() / beta_abs(oracle)
}

/// Assert the issue's bars for one mode over `[TRIPLE]`: `β` error
/// `≤ BETA_TOL` at `h = b/16` and `β²` rate `≥ RATE_MIN` on both doublings.
fn check(label: &str, vals: [f64; 3], oracle: f64) {
    let err16 = beta_err(vals[1], oracle);
    let e: [f64; 3] = vals.map(|b| (b - oracle).abs());
    let coarse = (e[0] / e[1]).log2();
    let finest = (e[1] / e[2]).log2();
    println!(
        "{label}: |Δβ²| b/8 {:#.3e} b/16 {:#.3e} b/32 {:#.3e}; β² rate b/8→b/16 {coarse:.2}, \
         b/16→b/32 {finest:.2}; β err b/16 {err16:.2e}",
        e[0], e[1], e[2],
    );
    assert!(
        err16 <= BETA_TOL,
        "{label}: β error at b/16 is {err16:.3e} > {BETA_TOL:.1e}"
    );
    assert!(
        coarse >= RATE_MIN && finest >= RATE_MIN,
        "{label}: β² rate below {RATE_MIN} on a refinement: {coarse:.2} (b/8→b/16), {finest:.2} (b/16→b/32)"
    );
}

/// Solve the convergence triple of one face.
fn triple(n_evanescent: usize, eps_slab: f64, eps_top: f64, k0: f64) -> [HybridPortModeSet; 3] {
    TRIPLE.map(|ny| solve(&fixture(ny, eps_slab, eps_top), k0, n_evanescent))
}

/// One-to-one assignment check of FEM `β²` (descending) against oracle roots
/// (descending): equal counts, paired in order, and each FEM value strictly
/// nearer its own oracle root than any other root (so the bijection is the
/// nearest-neighbour one, not an artifact of sorting). Returns the worst
/// `|Δβ²|`.
fn assert_one_to_one(label: &str, fem: &[f64], oracle: &[LoadedGuideMode]) -> f64 {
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

// ---------------------------------------------------------------------------
// 1. Dispersion golden
// ---------------------------------------------------------------------------

/// **Dispersion golden at p=2.** The dominant LSM₁₀ and the next two modes
/// at the six frequencies of the p=1 golden (`hybrid_port_modes.rs`), on
/// `h = b/8`, `b/16` and `b/32`: `β` relative error `≤ 0.5 %` on `h = b/16`
/// wherever `|β| ≥ 0.2 k₀`, and `β²` rate `≥ 3.5`.
///
/// Coverage: ε=2.25 k₀=1.5 and ε=4 k₀=1.2 have a **fast** dominant mode
/// (`β/k₀ = 0.597`, `0.333`) with the next two modes **evanescent**; ε=4
/// k₀=3 has slow propagating modes; ε=2.25 k₀=3 has fast higher modes
/// (`β/k₀ ≈ 0.78`).
///
/// Measured (`|Δβ|/|β|` at h=b/16, and the p=1 value of the
/// `hybrid_port_modes.rs` table on the same mesh; β² rate b/8 → b/16 → b/32):
///
/// | ε | k₀ | mode | β/k₀ | β err p=1 | β err p=2 | β² rate p=2 |
/// |---|---|---|---|---|---|---|
/// | 2.25 | 1.5 | LSM₁₀ | 0.597 | 5.46e-4 | 4.7e-9 | 4.24 → 4.18 |
/// | 2.25 | 1.5 | LSE₀₁ (ev) | 1.655 | 8.31e-4 | 3.9e-8 | 3.96 → 4.00 |
/// | 2.25 | 1.5 | LSM₂₀ (ev) | 1.713 | 1.00e-3 | 1.1e-7 | 3.92 → 3.97 |
/// | 2.25 | 2.0 | LSM₁₀ | 0.947 | 4.30e-5 | 5.8e-8 | 3.99 → 4.00 |
/// | 2.25 | 2.0 | LSE₀₁ (ev) | 0.896 | 1.49e-3 | 6.3e-8 | 4.08 → 4.00 |
/// | 2.25 | 2.0 | LSM₂₀ (ev) | 0.976 | 1.70e-3 | 1.6e-7 | 3.89 → 3.95 |
/// | 2.25 | 3.0 | LSM₁₀ | 1.188 | 1.79e-4 | 1.3e-7 | 3.98 → 3.99 |
/// | 2.25 | 3.0 | LSE₀₁ | 0.784 | 5.02e-4 | 4.5e-7 | 4.03 → 4.00 |
/// | 2.25 | 3.0 | LSM₂₀ | 0.768 | 7.99e-5 | 1.1e-6 | 3.98 → 4.00 |
/// | 4 | 1.2 | LSM₁₀ | 0.333 | 4.28e-3 | 1.3e-7 | 4.13 → 4.09 |
/// | 4 | 1.2 | LSE₀₁ (ev) | 2.067 | 7.97e-4 | 6.1e-9 | 4.28 → 3.98 |
/// | 4 | 1.2 | LSM₂₀ (ev) | 2.243 | 1.31e-3 | 4.8e-7 | 3.94 → 3.98 |
/// | 4 | 1.5 | LSM₁₀ | 0.949 | 2.26e-5 | 3.1e-7 | 3.99 → 4.00 |
/// | 4 | 1.5 | LSE₀₁ (ev) | 1.326 | 1.10e-3 | 1.8e-7 | 4.03 → 4.00 |
/// | 4 | 1.5 | LSM₂₀ (ev) | 1.546 | 1.86e-3 | 6.8e-7 | 3.94 → 3.97 |
/// | 4 | 3.0 | LSM₁₀ | 1.687 | 4.23e-4 | 2.8e-7 | 3.99 → 4.00 |
/// | 4 | 3.0 | LSM₂₀ | 1.422 | 1.03e-3 | 1.6e-6 | 3.97 → 3.99 |
/// | 4 | 3.0 | LSE₀₁ | 1.364 | 4.20e-4 | 4.7e-7 | 4.04 → 4.01 |
///
/// The largest p=2 error is 1.6e-6, 3000× below the bar; against p=1 on
/// the same mesh the gain runs from 600× (LSM₂₀ at ε=4 k₀=3) to 1.2e5×
/// (LSM₁₀ at ε=2.25 k₀=1.5). Every `β²` rate is 3.89–4.28. Every solve is
/// one Arnoldi pass at Krylov dimension 44–48, with no null vector in the
/// Krylov space and residuals ≤ 2e-10.
#[test]
fn p2_dispersion_golden_slab_loaded_guide() {
    let cases: [(f64, f64); 6] = [
        (2.25, 1.5),
        (2.25, 2.0),
        (2.25, 3.0),
        (4.0, 1.2),
        (4.0, 1.5),
        (4.0, 3.0),
    ];
    let mut n_asserted = 0;
    let mut saw_fast_dominant = false;
    let mut saw_evanescent = false;
    let mut worst = 0.0_f64;
    let mut max_residual = 0.0_f64;
    for &(eps, k0) in &cases {
        let oracle = SlabLoadedGuide::new(A, B, D, eps).modes(k0, -60.0);
        let sets = triple(2, eps, 1.0, k0);
        let n_prop = oracle.iter().filter(|m| m.beta_sq > 0.0).count();
        for set in &sets {
            assert_eq!(
                set.n_propagating, n_prop,
                "ε={eps} k₀={k0}: propagating count"
            );
            assert_eq!(
                set.diagnostics.null_vectors, 0,
                "deflated null space leaked"
            );
            assert_eq!(
                set.diagnostics.passes, 1,
                "ε={eps} k₀={k0}: one Arnoldi pass"
            );
            assert!(set.diagnostics.multiplicity_certified);
            for md in &set.modes {
                assert!(md.residual <= 1e-8, "residual {}", md.residual);
                max_residual = max_residual.max(md.residual);
            }
        }
        let o0 = &oracle[0];
        assert_eq!(
            (o0.family, o0.m, o0.n),
            (LsFamily::Lsm, 1, 0),
            "dominant mode is LSM10"
        );
        saw_fast_dominant |= o0.beta_sq < k0 * k0;
        for (i, o) in oracle.iter().take(3).enumerate() {
            let vals = sets.each_ref().map(|s| s.modes[i].beta_sq);
            let label = format!(
                "ε={eps} k₀={k0} {:?}{}{}{}",
                o.family,
                o.m,
                o.n,
                if o.beta_sq < 0.0 { " (ev)" } else { "" }
            );
            check(&label, vals, o.beta_sq);
            saw_evanescent |= o.beta_sq < 0.0;
            if beta_abs(o.beta_sq) / k0 >= 0.2 {
                n_asserted += 1;
                worst = worst.max(beta_err(vals[1], o.beta_sq));
            }
        }
    }
    assert!(saw_fast_dominant && saw_evanescent);
    assert_eq!(n_asserted, 18, "every golden mode has |β| ≥ 0.2 k₀");
    println!(
        "worst β error at b/16 over the 18 modes: {worst:.3e}; max residual {max_residual:.1e}"
    );
}

// ---------------------------------------------------------------------------
// 2. The modes p=1 carried poorly: LSE₂₁, LSM₂₁, TM₂₁
// ---------------------------------------------------------------------------

/// **LSE₂₁, LSM₂₁ and TM₂₁ meet the bar at p=2.** At p=1 these were the
/// hardest modes of the fixture: TM₂₁ missed 0.5 % at `h = b/16` outright
/// (1.83e-2), and the `E_z`-dominated evanescent LSE modes carried the
/// largest `|Δβ²|`. The matched P2 `E_z` removes that gap.
///
/// Slab cases (the top 8 modes, so both `m = 2` hybrids are in the window;
/// `β` error at h=b/16, `β²` rate b/8 → b/16 → b/32):
///
/// | ε | k₀ | mode | β/k₀ | β err p=2 | β² rate p=2 |
/// |---|---|---|---|---|---|
/// | 4 | 3.0 | LSE₂₁ | 0.874 | 3.6e-5 | 3.96 → 3.99 |
/// | 4 | 3.0 | LSM₂₁ (ev) | 0.485 | 5.3e-6 | 4.06 → 4.04 |
/// | 2.25 | 3.5 | LSE₂₁ | 0.361 | 1.2e-4 | 3.96 → 3.99 |
/// | 2.25 | 3.5 | LSM₂₁ (ev) | 0.330 | 1.9e-5 | 3.99 → 4.00 |
///
/// Uniform fill (`ε_r = 2.2`, `√ε k₀ = 5`). TE and TM share `β²` there, so
/// each `(TE, TM)` pair is one degenerate eigenspace and the solver returns
/// a mixed basis (transverse fractions 0.34 and 0.05 for the TM-leaning
/// members of TE₁₁/TM₁₁ and TE₂₁/TM₂₁). Both members are checked against
/// the analytic `β² = εk₀² − (mπ/a)² − (nπ/b)²`:
///
/// | pair | member | β/k₀ | β err p=1 | β err p=2 | β² rate p=2 |
/// |---|---|---|---|---|---|
/// | TE₁₁ / TM₁₁ | TE-leaning | 1.056 | — | 4.7e-7 | 3.99 → 4.00 |
/// | TE₁₁ / TM₁₁ | TM-leaning | 1.056 | 2.59e-3 | 2.3e-6 | 3.98 → 4.00 |
/// | TE₂₁ / TM₂₁ | TE-leaning | 0.680 | — | 6.9e-6 | 3.98 → 3.99 |
/// | TE₂₁ / TM₂₁ | TM-leaning | 0.680 | **1.83e-2** | 2.7e-5 | 3.97 → 3.99 |
///
/// The hardest p=1 mode of the fixture, TM₂₁, lands 180× below the bar at
/// p=2 on the same mesh.
#[test]
fn p2_golden_covers_lse21_lsm21_and_tm21() {
    for (eps, k0, n_evanescent, n_top) in [(4.0, 3.0, 1usize, 8usize), (2.25, 3.5, 2, 8)] {
        let oracle = SlabLoadedGuide::new(A, B, D, eps).modes(k0, -60.0);
        let sets = triple(n_evanescent, eps, 1.0, k0);
        assert_eq!(sets[1].modes.len(), n_top, "ε={eps} k₀={k0}: window size");
        let fem: Vec<f64> = sets[1].modes.iter().map(|m| m.beta_sq).collect();
        let worst = assert_one_to_one(&format!("ε={eps} k₀={k0} b/16"), &fem, &oracle[..n_top]);
        println!("ε={eps} k₀={k0}: {n_top} modes one-to-one at b/16, worst |Δβ²| = {worst:.3e}");
        for (family, m, n) in [(LsFamily::Lse, 2, 1), (LsFamily::Lsm, 2, 1)] {
            let i = oracle
                .iter()
                .position(|o| o.family == family && o.m == m && o.n == n)
                .unwrap_or_else(|| panic!("oracle lacks {family:?}{m}{n}"));
            assert!(
                i < n_top,
                "{family:?}{m}{n} must be inside the asserted window"
            );
            let o = &oracle[i];
            let vals = sets.each_ref().map(|s| s.modes[i].beta_sq);
            check(
                &format!(
                    "ε={eps} k₀={k0} {family:?}{m}{n}{}",
                    if o.beta_sq < 0.0 { " (ev)" } else { "" }
                ),
                vals,
                o.beta_sq,
            );
        }
    }

    // Uniform fill: both members of each degenerate (TE, TM) pair.
    let eps: f64 = 2.2;
    let k0 = 5.0 / eps.sqrt();
    let pi = std::f64::consts::PI;
    let sets = triple(2, eps, eps, k0);
    for (m, n) in [(1u32, 1u32), (2, 1)] {
        let kc_sq = (f64::from(m) * pi / A).powi(2) + (f64::from(n) * pi / B).powi(2);
        let exact = eps * k0 * k0 - kc_sq;
        for set in &sets {
            let members: Vec<&HybridPortMode> = set
                .modes
                .iter()
                .filter(|md| (md.beta_sq - exact).abs() < 0.05)
                .collect();
            assert_eq!(
                members.len(),
                2,
                "TE{m}{n}/TM{m}{n} degenerate pair at b/16-scale mesh"
            );
            assert!(
                members[0].transverse_fraction > 0.9 && members[1].transverse_fraction < 0.5,
                "the pair is returned in a mixed TE/TM basis"
            );
        }
        // The TM-leaning member is the lower eigenvalue of the pair.
        for lean in ["TE", "TM"] {
            let vals = sets.each_ref().map(|s| {
                let mut v: Vec<f64> = s
                    .modes
                    .iter()
                    .filter(|md| (md.beta_sq - exact).abs() < 0.05)
                    .map(|md| md.beta_sq)
                    .collect();
                v.sort_by(|x, y| x.total_cmp(y));
                if lean == "TM" { v[0] } else { v[1] }
            });
            check(&format!("uniform {lean}{m}{n}"), vals, exact);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Completeness and spurious-freedom
// ---------------------------------------------------------------------------

/// **Completeness / spurious-freedom at p=2.** On `h = b/16`, the returned
/// set matches the oracle root list **one-to-one** inside
/// `−K_e < β² < k₀²ε_max`, where `−K_e` is the midpoint between the
/// oracle's 4th and 5th evanescent roots: no missing modes, no extras, and
/// the solver's next eigenvalue (5th evanescent) lies below `−K_e`. Nothing
/// is returned inside the null band.
///
/// The list is the p=1 one plus **ε=2.25 k₀=2.5**, which the p=1 solver
/// cannot solve on this mesh: its LSE₁₁/LSM₁₁ evanescent pair collides into
/// a complex-conjugate pair (`|Im β²| = 0.128` at `h = b/16`, see
/// `hybrid_port_modes.rs`) and raises `HybridPortError::ComplexPair`. The
/// p=2 pencil returns the two real modes (−1.79873, −1.90125 against the
/// oracle's −1.79853, −1.90137) with opposite B-signature already at
/// `h = b/8`: the coupling that produced the collision is `O(h⁴)` here.
///
/// Measured: all eight cases match one-to-one (propagating counts
/// 0/1/1/3/1/1/5/7), one Arnoldi pass at Krylov dimension 48 each, max
/// `β²/k₀²ε_max = 0.711` (no ceiling pileup), zero null vectors in the
/// Krylov space, residuals `≤ 4e-11`. The largest `|Δβ²|` is 2.3e-3 (the
/// evanescent LSE₃₁ at ε=4 k₀=2.5), where p=1 has 1.0 on `h = b/16`.
#[test]
fn p2_mode_set_one_to_one_with_oracle() {
    let cases: [(f64, f64); 8] = [
        (2.25, 1.2),
        (2.25, 1.5),
        (2.25, 2.0),
        (2.25, 2.5),
        (4.0, 1.2),
        (4.0, 1.5),
        (4.0, 2.5),
        (4.0, 3.0),
    ];
    let k = 4;
    let mut worst_all = 0.0_f64;
    let mut worst_label = String::new();
    let mut max_rel = 0.0_f64;
    for &(eps, k0) in &cases {
        let f = fixture(16, eps, 1.0);
        let scale = k0 * k0 * eps;
        let all = SlabLoadedGuide::new(A, B, D, eps).modes(k0, -200.0);
        let n_prop = all.iter().filter(|m| m.beta_sq > 0.0).count();
        let ev: Vec<&LoadedGuideMode> = all.iter().filter(|m| m.beta_sq < 0.0).collect();
        let window_floor = 0.5 * (ev[k - 1].beta_sq + ev[k].beta_sq);
        let in_window: Vec<LoadedGuideMode> = all
            .iter()
            .filter(|m| m.beta_sq > window_floor)
            .copied()
            .collect();
        assert_eq!(in_window.len(), n_prop + k);

        let set = solve(&f, k0, k);
        let fem: Vec<f64> = set.modes.iter().map(|m| m.beta_sq).collect();
        let worst = assert_one_to_one(&format!("ε={eps} k₀={k0}"), &fem, &in_window);
        let (i_worst, o_worst) = in_window
            .iter()
            .enumerate()
            .max_by(|(ip, p), (iq, q)| {
                (fem[*ip] - p.beta_sq)
                    .abs()
                    .total_cmp(&(fem[*iq] - q.beta_sq).abs())
            })
            .unwrap();
        if worst >= worst_all {
            worst_label = format!(
                "ε={eps} k₀={k0} mode {i_worst} {:?}{}{}",
                o_worst.family, o_worst.m, o_worst.n
            );
        }
        worst_all = worst_all.max(worst);
        assert_eq!(set.n_propagating, n_prop);
        let dg = &set.diagnostics;
        max_rel = max_rel.max(dg.max_beta_sq_rel);
        assert!(
            dg.max_beta_sq_rel <= 1.0,
            "eigenvalue above the k₀²ε_max ceiling"
        );
        assert_eq!(dg.near_ceiling, 0);
        assert_eq!(dg.null_vectors, 0, "deflated null space leaked into Krylov");
        assert_eq!(dg.complex_pairs, 0, "ε={eps} k₀={k0}: complex pair at p=2");
        assert!(dg.multiplicity_certified, "ε={eps} k₀={k0}: multiplicity");
        assert!(dg.min_returned_beta_sq_rel > NULL_BETA_SQ_TOL);
        for md in &set.modes {
            assert!(md.beta_sq.abs() > NULL_BETA_SQ_TOL * scale);
            assert!(md.residual <= 1e-8);
        }
        if (eps, k0) == (2.25, 2.5) {
            let pair: Vec<&HybridPortMode> = set
                .modes
                .iter()
                .filter(|m| m.beta_sq < 0.0 && m.beta_sq > -2.0)
                .collect();
            assert_eq!(pair.len(), 2, "LSE11 / LSM11 resolved as two real modes");
            assert!(
                pair[0].norm * pair[1].norm < 0.0,
                "the resolved pair keeps opposite B-signature"
            );
        }

        // No extra eigenvalue between the K-th evanescent mode and −K_e: the
        // solver's next one (requesting K+1) is below the window floor.
        let next = solve(&f, k0, k + 1);
        let next_re = next.modes.last().unwrap().beta_sq;
        assert!(
            next_re < window_floor,
            "ε={eps} k₀={k0}: extra eigenvalue {next_re} inside the window (floor {window_floor})"
        );
        println!(
            "ε={eps} k₀={k0}: {n_prop} propagating + {k} evanescent one-to-one, worst |Δβ²| = \
             {worst:.3e}, next FEM β² {next_re:.4} < floor {window_floor:.4}; max β²/k₀²ε_max \
             {:.3}, Krylov {} ({} pass), coverage radius {:.2}, residual {:.1e}",
            dg.max_beta_sq_rel, dg.krylov, dg.passes, dg.coverage_radius, dg.max_residual
        );
    }
    println!(
        "worst |Δβ²| over all cases {worst_all:.3e} ({worst_label}), max β²/k₀²ε_max {max_rel:.3}"
    );
}

// ---------------------------------------------------------------------------
// 4. Discrete identities on a solved set
// ---------------------------------------------------------------------------

/// **B-biorthogonality, pairing identity, normalization at p=2.** Over the
/// returned set (ε=4 k₀=3, h=b/16: 7 propagating + 4 evanescent):
///
/// - `|x_mᵀBx_n| ≤ 1e-10·√|N_m N_n|` for `m ≠ n` (exact discrete
///   biorthogonality from the symmetric pencil, no Gram–Schmidt);
/// - `x_mᵀBx_n = ẽ_{t,m}ᵀ M₁ (ẽ_{t,n} + D ẽ_{z,n})` to round-off, including
///   `m = n`, with the matched gradient `D` — the form the p=2 flux vector
///   `f̂` will be built from;
/// - `N_m = x_mᵀBx_m = β_m²` for the propagating modes and `|N_m| = |β_m²|`
///   for all.
///
/// Measured: worst off-diagonal ratio 3.0e-12, pairing-identity residual
/// 2.2e-13.
#[test]
fn p2_b_biorthogonality_and_pairing_identity() {
    let (eps, k0) = (4.0, 3.0);
    let f = fixture(16, eps, 1.0);
    let set = solve(&f, k0, 4);
    assert_eq!(set.n_propagating, 7);
    let blocks = assemble_hybrid_blocks_p2(&f.mesh, &f.eps_r).unwrap();
    let d = discrete_gradient_p2(&f.mesh);
    let pencil = assemble_hybrid_pencil(
        &blocks,
        &f.masks.interior_dof_mask,
        &f.masks.free_node_mask,
        k0,
        eps,
        true,
    )
    .unwrap();
    assert_eq!(
        d.val().len(),
        5 * f.mesh.edges().len(),
        "the gradient has five entries per edge"
    );
    let n_t = pencil.layout.n_t;
    let restrict = |md: &HybridPortMode| -> Vec<f64> {
        pencil
            .free
            .iter()
            .map(|&fi| {
                if fi < n_t {
                    md.e_t[fi]
                } else {
                    md.e_z[fi - n_t]
                }
            })
            .collect()
    };
    let xs: Vec<Vec<f64>> = set.modes.iter().map(restrict).collect();
    let bxs: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| sparse_matvec(pencil.b.as_ref(), x))
        .collect();
    let ws: Vec<Vec<f64>> = set
        .modes
        .iter()
        .map(|md| transverse_pairing_vector_p2(&f.mesh, md))
        .collect();
    let m1ws: Vec<Vec<f64>> = ws
        .iter()
        .map(|w| sparse_matvec(blocks.m1.as_ref(), w))
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

    let mut worst_orth = 0.0_f64;
    let mut worst_pair = 0.0_f64;
    for (m, mm) in set.modes.iter().enumerate() {
        let nm = dot(&xs[m], &bxs[m]);
        assert!((nm - mm.norm).abs() <= 1e-12 * nm.abs());
        assert!((nm.abs() - mm.beta_sq.abs()).abs() <= 1e-10 * mm.beta_sq.abs());
        if mm.is_propagating() {
            assert!(
                (nm - mm.beta_sq).abs() <= 1e-10 * mm.beta_sq,
                "propagating N = β²"
            );
            assert_eq!(mm.pairing_scale().re, 1.0);
        }
        for n in 0..set.modes.len() {
            let mbn = dot(&xs[m], &bxs[n]);
            let nn = set.modes[n].norm;
            let pair = dot(&mm.e_t, &m1ws[n]);
            let r_pair = (mbn - pair).abs() / (nm.abs() * nn.abs()).sqrt();
            worst_pair = worst_pair.max(r_pair);
            if m != n {
                let r = mbn.abs() / (nm.abs() * nn.abs()).sqrt();
                worst_orth = worst_orth.max(r);
                assert!(r <= 1e-10, "B-orthogonality m={m} n={n}: {r:e}");
            }
        }
    }
    println!(
        "{} modes: worst |x_mᵀBx_n|/√|N_mN_n| = {worst_orth:.2e}; pairing identity residual {worst_pair:.2e}; \
         norms {:?}",
        set.modes.len(),
        set.modes.iter().map(|m| m.norm).collect::<Vec<_>>()
    );
    assert!(worst_pair <= 1e-10);
    // The p=1 pairing helper refuses a p=2 mode instead of truncating it.
    let md = HybridPortMode {
        beta_sq: 1.0,
        beta: c64::new(1.0, 0.0),
        e_t: vec![0.0; d.nrows()],
        e_z: vec![0.0; d.ncols()],
        norm: 1.0,
        residual: 0.0,
        residual_floor: 0.0,
        transverse_fraction: 1.0,
    };
    assert!(
        std::panic::catch_unwind(
            || geode_core::analytic::port_modes::transverse_pairing_vector(&f.mesh, &md)
        )
        .is_err(),
        "the p=1 pairing vector must reject a p=2 mode"
    );
}
