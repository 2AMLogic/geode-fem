//! Epic #836 Phase 3b (issue #1905): **lossy and dispersive substrates on
//! the p=2 hybrid face** — the complex-symmetric mixed `E_t`–`E_z` pencil on
//! the matched Nédélec-2 + P2-Lagrange pair
//! (`geode_core::analytic::lossy_port_modes::solve_lossy_hybrid_port_modes_p2`,
//! built by `assemble_lossy_hybrid_pencil_p2`) against the continued complex
//! LSE/LSM roots of a slab-loaded rectangular guide
//! (`geode_core::analytic::loaded_guide`) and the dense complex shift-invert
//! oracle. It is the p=2 counterpart of `hybrid_port_lossy.rs`, on the same
//! fixture and at the same bars (PR #819):
//!
//! 1. **Complex roots** of the lossy slab-loaded guide: `Re β` ≤ 0.5 %,
//!    `α = −Im β` ≤ 2 %, at `tan δ ∈ {1e-3, 2e-2}`.
//! 2. **First-order α** from the lossless p=2 mode on the same mesh vs the
//!    exact lossy solve: ≤ 1 % at `tan δ = 1e-3`.
//! 3. **Dense oracle**: the complex Arnoldi and the dense complex
//!    shift-invert agree on every returned `β²` to ≤ 1e-8.
//! 4. **Lossless regression**: with `tan δ = 0` the complex p=2 path
//!    reproduces the real p=2 modes (`hybrid_port_modes_p2.rs`).
//!
//! Fixture: PEC guide `a = 2`, `b = 1`, slab `0 ≤ y ≤ d = b/2`, structured
//! `rect_tri_mesh` with `nx = 2·ny` and `ny` even so the interface lies on
//! mesh edges. The PEC masks come from `HybridPecMasks::p2_masks` (both edge
//! DOFs and the midpoint of a wall edge eliminated, a node Dirichlet iff it
//! touches a PEC edge).
//!
//! Run: `cargo test -p geode-core --release --test hybrid_port_lossy_p2 -- --nocapture`.
//! The numbers recorded in each test's doc comment are the measured values
//! (release, main `390bf491` + this change).

use faer::{Mat, c64};
use geode_core::analytic::loaded_guide::{LsFamily, SlabLoadedGuide};
use geode_core::analytic::lossy_port_modes::{
    LossyHybridMode, LossyHybridModeSet, LossyHybridPencil, LossyRefinement,
    assemble_lossy_hybrid_pencil_p2, first_order_beta_sq_shift, first_order_beta_sq_shift_p2,
    lossy_mode_accuracy, lossy_pairing, lossy_pairing_vector, solve_lossy_hybrid_port_modes,
    solve_lossy_hybrid_port_modes_p2,
};
use geode_core::analytic::port_modes::{
    HybridPecMasks, HybridPecMasksP2, HybridPortModeSet, HybridPortOpts, NULL_BETA_SQ_TOL,
    NULL_TRANSVERSE_TOL, PAIR_DEGENERATE_TOL, assemble_hybrid_blocks, assemble_hybrid_blocks_p2,
    discrete_gradient, discrete_gradient_p2, n_dof_2d_p2_lagrange, solve_hybrid_port_modes_p2,
};
use geode_core::analytic::waveguide::{TriMesh, n_dof_2d_nedelec2, rect_tri_mesh};
use geode_core::eigen::complex::{ComplexEigenSolver, FaerComplexEigensolver};

const A: f64 = 2.0;
const B: f64 = 1.0;
const D: f64 = 0.5;

/// Relative `Re β` bar of the lossy slab golden (PR #819).
const RE_BETA_TOL: f64 = 5e-3;
/// Relative `α = −Im β` bar of the lossy slab golden (PR #819).
const ALPHA_TOL: f64 = 2e-2;
/// Relative bar of the first-order `α` against the exact lossy solve.
const FIRST_ORDER_TOL: f64 = 1e-2;
/// Relative `β²` agreement of the complex Arnoldi with the dense oracle.
const ORACLE_TOL: f64 = 1e-8;
/// Relative agreement of the lossless complex path with the real p=2 solver.
const LOSSLESS_TOL: f64 = 1e-10;
/// Relative `|x_mᵀBx_n|/√|N_m N_n|` allowed off the diagonal, and relative
/// residual of the pairing identity (the `hybrid_port_modes_p2.rs` bars).
const PAIRING_TOL: f64 = 1e-10;
/// Smallest accepted convergence rate (in `h`) of both golden-1 errors over
/// `b/16 → b/32` (the `hybrid_port_modes_p2.rs` bar).
const RATE_MIN: f64 = 3.5;

struct SlabFace {
    mesh: TriMesh,
    masks: HybridPecMasksP2,
    in_slab: Vec<bool>,
}

/// Slab face on an `(2·ny) × ny` structured mesh, with its p=2 masks and the
/// slab flags (triangle centroid below `y = d`).
fn slab_face(ny: usize) -> SlabFace {
    assert!(
        ny.is_multiple_of(2),
        "ny must be even so y = d is a grid line"
    );
    let mesh = rect_tri_mesh(2 * ny, ny, A, B);
    let masks = HybridPecMasks::from_mesh(&mesh, None).p2_masks(&mesh);
    let in_slab = mesh
        .tris
        .iter()
        .map(|t| t.iter().map(|&v| mesh.nodes[v as usize][1]).sum::<f64>() / 3.0 < D)
        .collect();
    SlabFace {
        mesh,
        masks,
        in_slab,
    }
}

impl SlabFace {
    fn eps(&self, slab: c64) -> Vec<c64> {
        self.in_slab
            .iter()
            .map(|&s| if s { slab } else { c64::new(1.0, 0.0) })
            .collect()
    }

    fn opts(n_ev: usize) -> HybridPortOpts {
        HybridPortOpts {
            n_evanescent: n_ev,
            ..Default::default()
        }
    }

    /// The lossy p=2 solve, through the p=2 entry point.
    fn solve(&self, slab: c64, k0: f64, n_ev: usize) -> LossyHybridModeSet {
        solve_lossy_hybrid_port_modes_p2(
            &self.mesh,
            &self.eps(slab),
            &self.masks.interior_dof_mask,
            &self.masks.free_node_mask,
            k0,
            &Self::opts(n_ev),
        )
        .unwrap_or_else(|e| panic!("p=2 lossy solve at k0 = {k0}, ε = {slab}: {e}"))
    }

    /// The lossy p=2 solve with the null-space deflation switched off.
    fn solve_undeflated(&self, slab: c64, k0: f64, n_ev: usize) -> LossyHybridModeSet {
        solve_lossy_hybrid_port_modes_p2(
            &self.mesh,
            &self.eps(slab),
            &self.masks.interior_dof_mask,
            &self.masks.free_node_mask,
            k0,
            &HybridPortOpts {
                deflate_null: false,
                ..Self::opts(n_ev)
            },
        )
        .unwrap_or_else(|e| panic!("undeflated p=2 lossy solve: {e}"))
    }

    /// The real p=2 solve of `hybrid_port_modes_p2.rs`.
    fn real(&self, eps_slab: f64, k0: f64, n_ev: usize) -> HybridPortModeSet {
        solve_hybrid_port_modes_p2(
            &self.mesh,
            &self
                .in_slab
                .iter()
                .map(|&s| if s { eps_slab } else { 1.0 })
                .collect::<Vec<_>>(),
            &self.masks.interior_dof_mask,
            &self.masks.free_node_mask,
            k0,
            &Self::opts(n_ev),
        )
        .unwrap_or_else(|e| panic!("real p=2 solve at k0 = {k0}: {e}"))
    }
}

fn lossy(eps: f64, tan_d: f64) -> c64 {
    c64::new(eps, -eps * tan_d)
}

/// Lossless oracle modes (descending β²) and their continued complex roots.
fn oracle(eps: f64, target: c64, k0: f64) -> Vec<(LsFamily, u32, u32, f64, c64)> {
    let g = SlabLoadedGuide::new(A, B, D, eps);
    g.modes(k0, 0.0)
        .into_iter()
        .map(|md| {
            let r = g
                .continued_root(md.family, md.m, md.n, k0, target, 0.0, 64)
                .expect("continued root");
            (md.family, md.m, md.n, md.beta_sq, r)
        })
        .collect()
}

fn outgoing(beta_sq: c64) -> c64 {
    let b = beta_sq.sqrt();
    if b.im > 0.0 { -b } else { b }
}

/// Unconjugated `aᵀb`.
fn dot_u(a: &[c64], b: &[c64]) -> c64 {
    let zero = c64::new(0.0, 0.0);
    a.iter().zip(b).fold(zero, |s, (x, y)| s + x * y)
}

/// `M·x` for a real CSC matrix and a complex vector.
fn spmv_rc(m: faer::sparse::SparseColMatRef<'_, usize, f64>, x: &[c64]) -> Vec<c64> {
    let mut y = vec![c64::new(0.0, 0.0); m.nrows()];
    let (cp, ri, v) = (m.col_ptr(), m.row_idx(), m.val());
    for j in 0..m.ncols() {
        for p in cp[j]..cp[j + 1] {
            y[ri[p]] += v[p] * x[j];
        }
    }
    y
}

/// `M·x` for a complex CSC matrix.
fn spmv_c(m: faer::sparse::SparseColMatRef<'_, usize, c64>, x: &[c64]) -> Vec<c64> {
    let mut y = vec![c64::new(0.0, 0.0); m.nrows()];
    let (cp, ri, v) = (m.col_ptr(), m.row_idx(), m.val());
    for j in 0..m.ncols() {
        for p in cp[j]..cp[j + 1] {
            y[ri[p]] += v[p] * x[j];
        }
    }
    y
}

// ---------------------------------------------------------------------------
// 1. Complex roots of the lossy slab guide at p=2
// ---------------------------------------------------------------------------

/// **Golden 1 at p=2.** FEM complex `β` of every propagating mode (`|β| ≥ 0.2
/// k₀`, the Phase 1 filter) of the lossy slab guide vs the continued complex
/// root: `Re β` ≤ 0.5 %, `α` ≤ 2 % relative, asserted on both `h = b/16` and
/// `h = b/32`, and both errors converging at rate ≥ 3.5 over `b/16 → b/32`.
///
/// Why the bars hold already at `b/16` where the p=1 golden needs `b/32`:
/// the lossless p=2 pencil is fourth-order accurate, and `α` is first order
/// in `tan δ` with the lossless mode's field weighting, so the `α` error is
/// a `tan δ`-independent fraction of `α` (the two `tan δ` columns of a mode
/// carry the same error).
///
/// Measured over the 28 modes (`Re β` error and `α` error at `b/16`, then
/// at `b/32`):
///
/// | 2.25 | 2 | 1e-3 | Lsm10 | 1.894424 | 9.4947e-4 | 5.84e-8 | 6.80e-7 | 3.66e-9 | 4.26e-8 |///
/// | 2.25 | 2 | 2e-2 | Lsm10 | 1.894448 | 1.8987e-2 | 5.81e-8 | 6.80e-7 | 3.64e-9 | 4.26e-8 |///
/// | 2.25 | 3 | 1e-3 | Lsm10 | 3.564769 | 1.9064e-3 | 1.30e-7 | 9.49e-7 | 8.18e-9 | 5.95e-8 |///
/// | 2.25 | 3 | 1e-3 | Lse01 | 2.353480 | 2.7371e-3 | 4.53e-7 | 9.68e-7 | 2.83e-8 | 6.05e-8 |///
/// | 2.25 | 3 | 1e-3 | Lsm20 | 2.303341 | 2.9505e-3 | 1.09e-6 | 2.85e-6 | 6.84e-8 | 1.80e-7 |///
/// | 2.25 | 3 | 1e-3 | Lse11 | 1.752562 | 3.6757e-3 | 8.16e-6 | 9.55e-6 | 5.12e-7 | 5.99e-7 |///
/// | 2.25 | 3 | 1e-3 | Lsm11 | 1.386090 | 2.6016e-3 | 7.25e-6 | 2.00e-6 | 4.55e-7 | 1.24e-7 |///
/// | 2.25 | 3 | 2e-2 | Lsm10 | 3.564671 | 3.8130e-2 | 1.30e-7 | 9.49e-7 | 8.18e-9 | 5.95e-8 |///
/// | 2.25 | 3 | 2e-2 | Lse01 | 2.353923 | 5.4733e-2 | 4.53e-7 | 9.69e-7 | 2.83e-8 | 6.05e-8 |///
/// | 2.25 | 3 | 2e-2 | Lsm20 | 2.303628 | 5.9004e-2 | 1.09e-6 | 2.86e-6 | 6.84e-8 | 1.80e-7 |///
/// | 2.25 | 3 | 2e-2 | Lse11 | 1.753839 | 7.3460e-2 | 8.13e-6 | 9.51e-6 | 5.10e-7 | 5.97e-7 |///
/// | 2.25 | 3 | 2e-2 | Lsm11 | 1.387801 | 5.1965e-2 | 7.23e-6 | 2.00e-6 | 4.54e-7 | 1.24e-7 |///
/// | 4 | 1.5 | 1e-3 | Lsm10 | 1.423322 | 1.1386e-3 | 3.15e-7 | 1.81e-6 | 1.97e-8 | 1.13e-7 |///
/// | 4 | 1.5 | 2e-2 | Lsm10 | 1.423274 | 2.2770e-2 | 3.14e-7 | 1.81e-6 | 1.96e-8 | 1.13e-7 |///
/// | 4 | 3 | 1e-3 | Lsm10 | 5.060942 | 3.2428e-3 | 2.79e-7 | 2.11e-7 | 1.75e-8 | 1.30e-8 |///
/// | 4 | 3 | 1e-3 | Lsm20 | 4.267427 | 3.8458e-3 | 1.65e-6 | 1.08e-6 | 1.03e-7 | 6.75e-8 |///
/// | 4 | 3 | 1e-3 | Lse01 | 4.092921 | 3.4125e-3 | 4.73e-7 | 4.02e-7 | 2.94e-8 | 2.58e-8 |///
/// | 4 | 3 | 1e-3 | Lse11 | 3.779498 | 3.6955e-3 | 2.23e-6 | 4.39e-7 | 1.40e-7 | 2.71e-8 |///
/// | 4 | 3 | 1e-3 | Lse21 | 2.623436 | 5.3240e-3 | 3.62e-5 | 2.56e-5 | 2.28e-6 | 1.62e-6 |///
/// | 4 | 3 | 1e-3 | Lsm30 | 2.423626 | 6.7716e-3 | 1.35e-5 | 4.18e-6 | 8.49e-7 | 2.60e-7 |///
/// | 4 | 3 | 1e-3 | Lsm11 | 2.298637 | 9.7843e-4 | 4.93e-6 | 1.56e-5 | 3.11e-7 | 9.86e-7 |///
/// | 4 | 3 | 2e-2 | Lsm10 | 5.061191 | 6.4857e-2 | 2.80e-7 | 2.10e-7 | 1.75e-8 | 1.29e-8 |///
/// | 4 | 3 | 2e-2 | Lsm20 | 4.267923 | 7.6912e-2 | 1.65e-6 | 1.07e-6 | 1.03e-7 | 6.75e-8 |///
/// | 4 | 3 | 2e-2 | Lse01 | 4.093277 | 6.8246e-2 | 4.74e-7 | 4.02e-7 | 2.95e-8 | 2.58e-8 |///
/// | 4 | 3 | 2e-2 | Lse11 | 3.779990 | 7.3902e-2 | 2.23e-6 | 4.41e-7 | 1.40e-7 | 2.72e-8 |///
/// | 4 | 3 | 2e-2 | Lse21 | 2.625258 | 1.0641e-1 | 3.61e-5 | 2.55e-5 | 2.27e-6 | 1.61e-6 |///
/// | 4 | 3 | 2e-2 | Lsm30 | 2.427043 | 1.3525e-1 | 1.35e-5 | 4.13e-6 | 8.46e-7 | 2.57e-7 |///
/// | 4 | 3 | 2e-2 | Lsm11 | 2.299059 | 1.9556e-2 | 4.93e-6 | 1.56e-5 | 3.10e-7 | 9.86e-7 |
///
/// The worst errors are those of LSE₂₁ at ε = 4, k₀ = 3 (the hardest mode of
/// the lossless p=2 table): `Re β` 3.6e-5 and `α` 2.6e-5 at `b/16`, 138× and
/// 780× under the bars; every other mode is within 1.6e-5. The smallest
/// convergence rate over the 28 modes is 3.99 in `Re β` and 3.96 in `α`.
#[test]
fn p2_lossy_slab_complex_roots() {
    let faces = [slab_face(16), slab_face(32)];
    let mut worst = [(0.0_f64, 0.0_f64); 2];
    let mut min_rate = (f64::INFINITY, f64::INFINITY);
    let mut n_checked = 0usize;
    println!(
        "| ε | k₀ | tan δ | mode | Re β | α | Re err b/16 | α err b/16 | Re err b/32 | α err b/32 |"
    );
    for &(eps, k0) in &[(2.25, 2.0), (2.25, 3.0), (4.0, 1.5), (4.0, 3.0)] {
        for &tan_d in &[1e-3, 2e-2] {
            let target = lossy(eps, tan_d);
            let orc = oracle(eps, target, k0);
            let n_prop = orc.iter().filter(|o| o.4.re > 0.0).count();
            let sets: Vec<LossyHybridModeSet> =
                faces.iter().map(|f| f.solve(target, k0, 2)).collect();
            for set in &sets {
                assert_eq!(set.n_propagating, n_prop, "ε {eps} k0 {k0} tanδ {tan_d}");
                assert!(
                    set.diagnostics.max_im_beta_sq_rel <= 2.0,
                    "the |Im β²| allowance of the certificate: {}",
                    set.diagnostics.max_im_beta_sq_rel
                );
            }
            for (i, o) in orc.iter().take(n_prop).enumerate() {
                let want = outgoing(o.4);
                if want.norm() < 0.2 * k0 {
                    continue;
                }
                let errs: Vec<(f64, f64)> = sets
                    .iter()
                    .map(|set| {
                        let md = &set.modes[i];
                        (
                            (md.beta.re - want.re).abs() / want.re,
                            (md.alpha() - (-want.im)).abs() / (-want.im),
                        )
                    })
                    .collect();
                println!(
                    "| {eps} | {k0} | {tan_d:.0e} | {:?}{}{} | {:.6} | {:.4e} | {:.2e} | {:.2e} | \
                     {:.2e} | {:.2e} |",
                    o.0, o.1, o.2, want.re, -want.im, errs[0].0, errs[0].1, errs[1].0, errs[1].1
                );
                for (h, e) in ["b/16", "b/32"].iter().zip(&errs) {
                    assert!(e.0 <= RE_BETA_TOL, "Re β error {} at {h}", e.0);
                    assert!(e.1 <= ALPHA_TOL, "α error {} at {h}", e.1);
                }
                for (j, e) in errs.iter().enumerate() {
                    worst[j] = (worst[j].0.max(e.0), worst[j].1.max(e.1));
                }
                let rate = |a: f64, b: f64| (a / b).log2();
                let r = (rate(errs[0].0, errs[1].0), rate(errs[0].1, errs[1].1));
                assert!(
                    r.0 >= RATE_MIN && r.1 >= RATE_MIN,
                    "ε {eps} k0 {k0} tanδ {tan_d} {:?}{}{}: convergence rates {r:?}",
                    o.0,
                    o.1,
                    o.2
                );
                min_rate = (min_rate.0.min(r.0), min_rate.1.min(r.1));
                n_checked += 1;
            }
        }
    }
    println!(
        "golden 1 (p=2): {n_checked} modes; worst at b/16: Re β {:.2e}, α {:.2e}; at b/32: Re β \
         {:.2e}, α {:.2e}; min rates {:.2} / {:.2}",
        worst[0].0, worst[0].1, worst[1].0, worst[1].1, min_rate.0, min_rate.1
    );
    assert!(n_checked >= 10);
}

// ---------------------------------------------------------------------------
// 2. First-order α (mesh-consistent)
// ---------------------------------------------------------------------------

/// **Golden 2 at p=2.** At `tan δ = 1e-3` the exact lossy FEM `α` equals the
/// first-order `α` evaluated from the **lossless** p=2 mode on the same mesh
/// (`first_order_beta_sq_shift_p2`) to 1 %: a mesh-consistent check of the
/// complex p=2 pencil, independent of the oracle.
///
/// Measured: 13 modes over the three cases, relative gaps from 2.6e-8 to
/// 3.4e-6 (worst: LSE₂₁ at ε = 4, k₀ = 3), 2900× under the bar. The
/// first-order shift is real to 7e-17 (its real part is second order in the
/// loss).
#[test]
fn p2_first_order_alpha_matches_the_lossy_solve() {
    let face = slab_face(16);
    let tan_d = 1e-3;
    let mut worst = 0.0_f64;
    let mut n = 0usize;
    for &(eps, k0) in &[(2.25, 2.0), (2.25, 3.0), (4.0, 3.0)] {
        let lossless = face.solve(c64::new(eps, 0.0), k0, 0);
        let lossy_set = face.solve(lossy(eps, tan_d), k0, 0);
        assert_eq!(lossless.n_propagating, lossy_set.n_propagating);
        let delta: Vec<c64> = face
            .in_slab
            .iter()
            .map(|&s| {
                if s {
                    c64::new(0.0, -eps * tan_d)
                } else {
                    c64::new(0.0, 0.0)
                }
            })
            .collect();
        for (m0, m1) in lossless
            .modes
            .iter()
            .zip(&lossy_set.modes)
            .take(lossless.n_propagating)
        {
            let dbs = first_order_beta_sq_shift_p2(&face.mesh, m0, &delta, k0);
            let alpha_pert = -(dbs / (2.0 * m0.beta)).im;
            // Passive fixtures: the reference attenuation is positive, so a
            // sign reversal of the first-order shift cannot hide in a signed
            // denominator.
            assert!(
                m1.alpha() > 0.0,
                "passive fixture: the lossy-solve α must be positive, got {}",
                m1.alpha()
            );
            let rel = (m1.alpha() - alpha_pert).abs() / m1.alpha().abs();
            println!(
                "ε {eps} k0 {k0}: β₀ = {:.6} α (lossy solve) = {:.6e} α (first order) = \
                 {alpha_pert:.6e} rel {rel:.2e}; Re δβ² = {:.2e}",
                m0.beta.re,
                m1.alpha(),
                dbs.re
            );
            assert!(rel <= FIRST_ORDER_TOL, "first-order α off by {rel:e}");
            worst = worst.max(rel);
            n += 1;
        }
    }
    println!("golden 2 (p=2): {n} modes, worst {worst:.2e}");
    assert!(n >= 6, "the cases carry several propagating modes");
}

// ---------------------------------------------------------------------------
// 3. Dense oracle
// ---------------------------------------------------------------------------

/// **Golden 4 at p=2.** Small lossy face (`h = b/8`, a few hundred free
/// DOFs): every `β²` returned by the complex Arnoldi equals a dense complex
/// shift-invert eigenvalue (#796) of the same p=2 pencil to ≤ 1e-8 relative,
/// one-to-one, and the dense spectrum holds no eigenvalue in the returned
/// window that the Arnoldi missed. The dense `β² = 0` cluster has the
/// dimension of the free P2-Lagrange space.
///
/// Measured (`h = b/8`, 401 free DOFs, dense null cluster of 105 = the free
/// P2-Lagrange DOFs): windows of 5, 11 and 11 modes, each certified in one
/// Arnoldi pass at Krylov dimension 48 with residuals ≤ 1.2e-13; worst
/// `|Δβ²|/|β²|` 1.9e-13, 50000× under the bar.
#[test]
fn p2_complex_arnoldi_matches_the_dense_oracle() {
    let face = slab_face(4);
    for &(eps, k0, tan_d) in &[(2.25, 2.0, 2e-2), (4.0, 3.0, 2e-2), (4.0, 3.0, 0.1)] {
        let slab = lossy(eps, tan_d);
        let set = face.solve(slab, k0, 4);
        let pencil = assemble_lossy_hybrid_pencil_p2(
            &face.mesh,
            &face.eps(slab),
            &face.masks.interior_dof_mask,
            &face.masks.free_node_mask,
            k0,
            true,
        )
        .unwrap();
        let n = pencil.free.len();
        assert_eq!(pencil.layout.n_t, n_dof_2d_nedelec2(&face.mesh));
        assert_eq!(pencil.layout.n_z, n_dof_2d_p2_lagrange(&face.mesh));
        let dense = |m: faer::sparse::SparseColMatRef<'_, usize, c64>| {
            let mut out = Mat::<c64>::zeros(n, n);
            let (cp, ri, v) = (m.col_ptr(), m.row_idx(), m.val());
            for j in 0..n {
                for p in cp[j]..cp[j + 1] {
                    out[(ri[p], j)] += v[p];
                }
            }
            out
        };
        let (da, db) = (dense(pencil.a.as_ref()), dense(pencil.b.as_ref()));
        let pairs = FaerComplexEigensolver
            .smallest_complex_pencil_pairs(da.as_ref(), db.as_ref(), n)
            .expect("dense oracle");
        let scale = k0 * k0 * eps;
        // Physical dense eigenvalues (drop the β² = 0 null cluster).
        let mut dense_bs: Vec<c64> = pairs
            .iter()
            .map(|(l, _)| -*l)
            .filter(|b| b.norm() > 1e-6 * scale)
            .collect();
        let n_null = pairs.len() - dense_bs.len();
        dense_bs.sort_by(|p, q| q.re.total_cmp(&p.re));
        let floor = set.modes.last().unwrap().beta_sq.re;
        let in_window: Vec<c64> = dense_bs
            .iter()
            .copied()
            .filter(|b| b.re >= floor - 1e-9 * scale)
            .collect();
        println!(
            "ε {eps} k0 {k0} tanδ {tan_d}: dim {n}, dense null cluster {n_null}, window {} \
             (Arnoldi {}), Krylov {} ({} pass), residual {:.1e}",
            in_window.len(),
            set.modes.len(),
            set.diagnostics.krylov,
            set.diagnostics.passes,
            set.diagnostics.max_residual
        );
        assert_eq!(in_window.len(), set.modes.len(), "one-to-one in the window");
        let mut worst = 0.0_f64;
        for (md, d) in set.modes.iter().zip(&in_window) {
            let rel = (md.beta_sq - d).norm() / d.norm();
            worst = worst.max(rel);
            assert!(rel <= ORACLE_TOL, "β² {} vs dense {d}: {rel:e}", md.beta_sq);
        }
        println!("  worst |Δβ²|/|β²| = {worst:.2e}");
        assert_eq!(
            n_null,
            face.masks.free_node_mask.iter().filter(|&&f| f).count()
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Lossless regression (2-D)
// ---------------------------------------------------------------------------

/// **Golden 7 (2-D) at p=2.** With `Im ε = 0` the complex p=2 solver
/// reproduces the real p=2 solver (`solve_hybrid_port_modes_p2`): `β²` to
/// ≤ 1e-10 relative and every field equal to `pairing_scale ×` the real field
/// (up to sign) to ≤ 1e-10, propagating and evanescent modes alike — the
/// bars of `hybrid_port_lossy.rs`.
///
/// The field mismatch is measured in the pencil's energy norm
/// `diag(M₁, k₀²ε′_max T)`. The p=1 test normalizes it by `‖ẽ_t‖₂` alone,
/// which reads the `E_z`-dominated evanescent mode β² = −5.457 of ε = 4,
/// k₀ = 3 (where `‖ẽ_z‖₂` is 19 × ‖ẽ_t‖₂`) at 1.2e-10 for a mismatch of
/// 8e-12 in field size. Two scale-invariant assertions therefore replace it:
/// the pencil's energy norm, and the #819 comparison itself with its
/// denominator corrected to `‖(ẽ_t, ẽ_z)‖₂` (both at 1e-10).
///
/// Measured: 18 modes (4 + 4 + 10); worst `|Δβ²|/|β²|` 1.0e-11 and worst
/// field mismatch 1.1e-11 (energy norm), both at the `E_z`-dominated
/// evanescent mode β² = −5.457 of ε = 4, k₀ = 3.
#[test]
fn p2_lossless_limit_reproduces_the_real_solver() {
    let face = slab_face(16);
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut n = 0usize;
    for &(eps, k0) in &[(2.25, 2.0), (4.0, 1.5), (4.0, 3.0)] {
        let real = face.real(eps, k0, 3);
        let cx = face.solve(c64::new(eps, 0.0), k0, 3);
        let pencil = assemble_lossy_hybrid_pencil_p2(
            &face.mesh,
            &face.eps(c64::new(eps, 0.0)),
            &face.masks.interior_dof_mask,
            &face.masks.free_node_mask,
            k0,
            true,
        )
        .unwrap();
        assert_eq!(real.modes.len(), cx.modes.len());
        assert_eq!(real.n_propagating, cx.n_propagating);
        for (r, c) in real.modes.iter().zip(&cx.modes) {
            let db = (c.beta_sq - r.beta_sq).norm() / r.beta_sq.abs();
            assert!(
                db <= LOSSLESS_TOL,
                "β² {} vs {}: {db:e}",
                c.beta_sq,
                r.beta_sq
            );
            assert!((c.beta - r.beta).norm() <= LOSSLESS_TOL * r.beta.norm());
            let df = field_mismatch(&pencil, r, c);
            assert!(
                df <= LOSSLESS_TOL,
                "field mismatch {df:e} at β² = {}",
                r.beta_sq
            );
            assert!((c.norm - c.beta_sq).norm() <= 1e-12 * c.beta_sq.norm());
            // The #819 comparison (`hybrid_port_lossy.rs:488-504`): whole
            // (ẽ_t, ẽ_z) mismatch over ‖ẽ_t‖₂, printed for the record. Asserted
            // below with the denominator corrected to ‖(ẽ_t, ẽ_z)‖₂, because
            // ‖ẽ_t‖₂ alone is not scale-invariant for an `E_z`-dominated mode.
            let nrm: f64 = r.e_t.iter().map(|v| v * v).sum::<f64>().sqrt();
            let nz: f64 = r.e_z.iter().map(|v| v * v).sum::<f64>().sqrt();
            let sc = r.pairing_scale();
            let d_p1 = |sign: f64| -> f64 {
                r.e_t
                    .iter()
                    .zip(&c.e_t)
                    .map(|(&x, &z)| (z - sc * (sign * x)).norm_sqr())
                    .chain(
                        r.e_z
                            .iter()
                            .zip(&c.e_z)
                            .map(|(&x, &z)| (z - sc * (sign * x)).norm_sqr()),
                    )
                    .sum::<f64>()
                    .sqrt()
            };
            let d_min = d_p1(1.0).min(d_p1(-1.0));
            let df_t = d_min / nrm;
            let df_c = d_min / (nrm * nrm + nz * nz).sqrt();
            assert!(
                df_c <= LOSSLESS_TOL,
                "#819 field comparison (scale-invariant denominator) {df_c:e} at β² = {}",
                r.beta_sq
            );
            println!(
                "  ε {eps} k0 {k0}: β² {:+.9} |Δβ²|/|β²| {db:.1e} field (energy norm) {df:.1e}; \
                 p=1 measure {df_t:.1e} (‖ẽ_z‖₂/‖ẽ_t‖₂ {:.1}, η {:.3}); residual {:.1e} / {:.1e}",
                r.beta_sq,
                nz / nrm,
                r.transverse_fraction,
                r.residual,
                c.residual
            );
            worst = (worst.0.max(db), worst.1.max(df), worst.2.max(df_t));
            n += 1;
        }
    }
    println!(
        "golden 7 (2-D, p=2): {n} modes; worst β² {:.2e}, worst field (energy norm) {:.2e}; \
         worst on the p=1 measure (over ‖ẽ_t‖₂): {:.2e}",
        worst.0, worst.1, worst.2
    );
}

// ---------------------------------------------------------------------------
// 5. Window, classifier, normalization and branch contract on the p=2 layout
// ---------------------------------------------------------------------------

/// Gather `(e_t, e_z)` on the full p=2 layouts into the free ordering of
/// `pencil` (transverse DOFs first).
fn restrict(pencil: &LossyHybridPencil, e_t: &[c64], e_z: &[c64]) -> Vec<c64> {
    let n_t = pencil.layout.n_t;
    pencil
        .free
        .iter()
        .map(|&fi| if fi < n_t { e_t[fi] } else { e_z[fi - n_t] })
        .collect()
}

/// Hermitian `aᴴb`.
fn dot_h(a: &[c64], b: &[c64]) -> c64 {
    a.iter()
        .zip(b)
        .fold(c64::new(0.0, 0.0), |s, (x, y)| s + x.conj() * y)
}

/// `‖x‖_E = sqrt(Re(xᴴ E x))` in the pencil's energy metric
/// `diag(M₁, k₀²ε′_max T)` — the solver's own scale-invariant mode norm
/// (the transverse-fraction classifier's).
fn energy_norm(pencil: &LossyHybridPencil, e_t: &[c64], e_z: &[c64]) -> f64 {
    let x = restrict(pencil, e_t, e_z);
    dot_h(&x, &spmv_rc(pencil.energy.as_ref(), &x)).re.sqrt()
}

/// Relative field mismatch of a complex mode `c` against a real mode `r`:
/// `‖c − s·pairing_scale·r‖_E / ‖r‖_E` for the sign `s ∈ {1, −1}` that
/// matches (the two solvers pin the sign independently).
fn field_mismatch(
    pencil: &LossyHybridPencil,
    r: &geode_core::analytic::port_modes::HybridPortMode,
    c: &LossyHybridMode,
) -> f64 {
    let to_c = |v: &[f64]| v.iter().map(|&x| c64::new(x, 0.0)).collect::<Vec<_>>();
    let (r_t, r_z) = (to_c(&r.e_t), to_c(&r.e_z));
    let base = energy_norm(pencil, &r_t, &r_z);
    [1.0, -1.0]
        .into_iter()
        .map(|sign| {
            let sc = sign * r.pairing_scale();
            let d_t: Vec<c64> = r_t.iter().map(|&x| sc * x).collect();
            let d_z: Vec<c64> = r_z.iter().map(|&x| sc * x).collect();
            let d_t: Vec<c64> = c.e_t.iter().zip(&d_t).map(|(&a, &b)| a - b).collect();
            let d_z: Vec<c64> = c.e_z.iter().zip(&d_z).map(|(&a, &b)| a - b).collect();
            energy_norm(pencil, &d_t, &d_z) / base
        })
        .fold(f64::INFINITY, f64::min)
}

/// **The p=1 contract, on the p=2 layout.** A lossy face (ε = 4, `tan δ =
/// 0.02`, `k₀ = 3`, `h = b/16`: 7 propagating + 4 evanescent modes) solved
/// through `solve_lossy_hybrid_port_modes_p2`:
///
/// - **Layout.** `ẽ_t` on the p=2 transverse ordering, `ẽ_z` on the
///   P2-Lagrange nodes; PEC DOFs carry exact zeros; the modes descend in
///   `Re β²` and the propagating count is the oracle's.
/// - **Branch and normalization.** `β² = β·β` with `Im β ≤ 0` (outgoing),
///   every mode propagating iff `Re β² > 0`, and `zᵀBz = β²`
///   (unconjugated) to round-off.
/// - **Pairing.** `|x_mᵀBx_n| ≤ 1e-10·√|N_m N_n|` for `m ≠ n`, and
///   `x_mᵀBx_n = ẽ_{t,m}ᵀ M₁ (ẽ_{t,n} + D ẽ_{z,n})` with the matched p=2
///   gradient `D`, to round-off, through `lossy_pairing`.
/// - **Classifier.** No null vector in the Krylov space with the deflation
///   on. With it off — on five `h = b/8` faces, the p=1 null-space fixture
///   among them — the `β² = 0` null space appears at round-off, within a
///   tenth of the `|β²|` band and a ten-thousandth of the transverse-fraction
///   band of the classifier, and the physical set is the deflated one.
/// - **Refusals.** The p=1 lossy helpers refuse a p=2 mode.
///
/// The p=2 null Ritz values sit at a higher round-off level than at p=1
/// (`|β²|/k₀²ε′` up to 6.3e-10 and `η` up to 3.2e-17 over twenty faces from
/// `b/4` to `b/32`; the p=1 test asserts `1e-12` and `1e-20` on its one
/// face), which is why the bands here are fractions of the classifier
/// constants rather than the p=1 absolute values.
///
/// Measured: 11 modes (7 propagating + 4 evanescent); `zᵀBz = β²` to
/// 3.7e-16 and `β² = β·β` to 2.2e-16; worst `|x_mᵀBx_n|/√|N_m N_n|` 5.8e-13,
/// pairing-identity residual 7.5e-14; residuals ≤ 6.4e-12. Undeflated on
/// the five `h = b/8` faces: 20 null Ritz vectors at `|β²|/k₀²ε′ ≤ 2.2e-11`
/// (bar 1e-9) and `η ≤ 2.4e-20` (bar 1e-16), with identical physical sets.
#[test]
fn p2_lossy_modes_keep_the_window_classifier_and_pairing_contract() {
    let (eps, k0, tan_d) = (4.0, 3.0, 0.02);
    let face = slab_face(16);
    let slab = lossy(eps, tan_d);
    let set = face.solve(slab, k0, 4);
    let n_prop = oracle(eps, slab, k0)
        .iter()
        .filter(|o| o.4.re > 0.0)
        .count();
    assert_eq!(set.n_propagating, n_prop);
    assert_eq!(set.modes.len(), n_prop + 4);
    let mesh = &face.mesh;
    let (n_t, n_z) = (n_dof_2d_nedelec2(mesh), n_dof_2d_p2_lagrange(mesh));
    assert_eq!(face.masks.interior_dof_mask.len(), n_t);
    assert_eq!(face.masks.free_node_mask.len(), n_z);

    // Layout, ordering, PEC zeros, branch, normalization.
    let mut worst_norm = 0.0_f64;
    let mut worst_branch = 0.0_f64;
    let mut max_residual = 0.0_f64;
    let mut prev = f64::INFINITY;
    for md in &set.modes {
        assert_eq!((md.e_t.len(), md.e_z.len()), (n_t, n_z), "p=2 layout");
        assert!(
            md.beta_sq.re <= prev,
            "descending Re β²: {} after {}",
            md.beta_sq.re,
            prev
        );
        prev = md.beta_sq.re;
        assert_eq!(md.is_propagating(), md.beta_sq.re > 0.0);
        assert!(md.beta.im <= 0.0, "outgoing branch: {}", md.beta);
        worst_branch =
            worst_branch.max((md.beta * md.beta - md.beta_sq).norm() / md.beta_sq.norm());
        assert!(
            md.conditioning > PAIR_DEGENERATE_TOL,
            "self-pairing conditioned"
        );
        assert!(!md.degenerate());
        worst_norm = worst_norm.max((md.norm - md.beta_sq).norm() / md.beta_sq.norm());
        assert!(md.beta_sq.norm() > NULL_BETA_SQ_TOL * eps * k0 * k0);
        assert!(0.0 < md.transverse_fraction && md.transverse_fraction <= 1.0);
        max_residual = max_residual.max(md.residual);
        assert!(md.residual <= 1e-8, "residual {}", md.residual);
        for (j, &free) in face.masks.interior_dof_mask.iter().enumerate() {
            assert!(
                free || md.e_t[j] == c64::new(0.0, 0.0),
                "PEC transverse DOF {j}"
            );
        }
        for (k, &free) in face.masks.free_node_mask.iter().enumerate() {
            assert!(
                free || md.e_z[k] == c64::new(0.0, 0.0),
                "Dirichlet node {k}"
            );
        }
    }
    assert!(worst_norm <= 1e-12, "zᵀBz = β²: {worst_norm:e}");
    assert!(worst_branch <= 1e-12, "β² = β·β: {worst_branch:e}");
    assert_eq!(
        set.diagnostics.null_vectors, 0,
        "deflated null space leaked"
    );
    assert!(set.diagnostics.multiplicity_certified);

    // Unconjugated B-biorthogonality and the pairing identity.
    let pencil = assemble_lossy_hybrid_pencil_p2(
        mesh,
        &face.eps(slab),
        &face.masks.interior_dof_mask,
        &face.masks.free_node_mask,
        k0,
        true,
    )
    .unwrap();
    let blocks = assemble_hybrid_blocks_p2(
        mesh,
        &face.eps(slab).iter().map(|e| e.re).collect::<Vec<_>>(),
    )
    .unwrap();
    let d = discrete_gradient_p2(mesh);
    let xs: Vec<Vec<c64>> = set
        .modes
        .iter()
        .map(|md| restrict(&pencil, &md.e_t, &md.e_z))
        .collect();
    let bxs: Vec<Vec<c64>> = xs.iter().map(|x| spmv_c(pencil.b.as_ref(), x)).collect();
    let mut worst_orth = 0.0_f64;
    let mut worst_pair = 0.0_f64;
    for (m, mm) in set.modes.iter().enumerate() {
        let nm = dot_u(&xs[m], &bxs[m]);
        assert!((nm - mm.norm).norm() <= 1e-12 * nm.norm(), "stored B-norm");
        for (n, nn) in set.modes.iter().enumerate() {
            let mbn = dot_u(&xs[m], &bxs[n]);
            let sc = (nm.norm() * nn.norm.norm()).sqrt();
            worst_pair = worst_pair.max((mbn - lossy_pairing(&blocks.m1, &d, mm, nn)).norm() / sc);
            if m != n {
                let r = mbn.norm() / sc;
                worst_orth = worst_orth.max(r);
                assert!(r <= PAIRING_TOL, "B-orthogonality m={m} n={n}: {r:e}");
            }
        }
    }
    assert!(worst_pair <= PAIRING_TOL, "pairing identity {worst_pair:e}");

    // The classifier without the deflation: the null space sits at round-off.
    let small = slab_face(8);
    let mut worst_null = (0.0_f64, 0.0_f64);
    let mut total_null = 0usize;
    for &(eps_s, k0_s, tan_s) in &[
        (4.0, 2.5, 0.05),
        (4.0, 3.0, 0.02),
        (2.25, 2.0, 0.02),
        (2.25, 3.0, 1e-3),
        (4.0, 1.5, 0.1),
    ] {
        let slab = lossy(eps_s, tan_s);
        let (on, off) = (
            small.solve(slab, k0_s, 3),
            small.solve_undeflated(slab, k0_s, 3),
        );
        assert_eq!(on.diagnostics.null_vectors, 0, "deflated null space leaked");
        assert!(
            off.diagnostics.null_vectors >= 1,
            "ε {eps_s} k0 {k0_s}: the undeflated run sees the null space"
        );
        let (rel, eta) = (
            off.diagnostics.max_null_beta_sq_rel,
            off.diagnostics.max_null_transverse_fraction,
        );
        assert!(
            rel <= 0.1 * NULL_BETA_SQ_TOL,
            "ε {eps_s} k0 {k0_s}: null |β²|/k₀²ε {rel:e}"
        );
        assert!(
            eta <= 1e-4 * NULL_TRANSVERSE_TOL,
            "ε {eps_s} k0 {k0_s}: null transverse fraction {eta:e}"
        );
        assert_eq!(off.modes.len(), on.modes.len(), "ε {eps_s} k0 {k0_s}");
        for (a, b) in off.modes.iter().zip(&on.modes) {
            assert!(
                (a.beta_sq - b.beta_sq).norm() <= 1e-9 * k0_s * k0_s * eps_s,
                "ε {eps_s} k0 {k0_s}: physical set differs without the deflation"
            );
        }
        println!(
            "  b/8 ε {eps_s} k0 {k0_s} tanδ {tan_s}: null {} at |β²|/k₀²ε {rel:.1e}, η {eta:.1e}; \
             {} physical modes, deflated and undeflated alike",
            off.diagnostics.null_vectors,
            on.modes.len()
        );
        worst_null = (worst_null.0.max(rel), worst_null.1.max(eta));
        total_null += off.diagnostics.null_vectors;
    }

    // The p=1 lossy helpers refuse a p=2 mode.
    let md = &set.modes[0];
    let delta = vec![c64::new(0.0, -0.01); mesh.n_tris()];
    let masks1 = HybridPecMasks::from_mesh(mesh, None);
    let refinement = LossyRefinement::new(
        mesh,
        &face.eps(slab),
        &masks1.interior_edge_mask,
        &masks1.free_node_mask,
    );
    let refuses = |what: &str, f: &dyn Fn()| {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(),
            "{what} must refuse a p=2 mode"
        );
    };
    refuses("first_order_beta_sq_shift", &|| {
        first_order_beta_sq_shift(mesh, md, &delta, k0);
    });
    refuses("lossy_pairing_vector with the p=1 gradient", &|| {
        lossy_pairing_vector(&discrete_gradient(mesh), md);
    });
    refuses("lossy_mode_accuracy", &|| {
        lossy_mode_accuracy(&refinement, &[md], &set, None);
    });
    // `lossy_pairing` checks both mode layouts and the mass against the
    // gradient: mixed p=1 / p=2 operands must refuse, left operand and mass
    // included (a `zip` would otherwise truncate to a finite wrong value).
    let eps_re: Vec<f64> = face.eps(slab).iter().map(|e| e.re).collect();
    let blocks1 = assemble_hybrid_blocks(mesh, &eps_re).unwrap();
    let blocks2 = assemble_hybrid_blocks_p2(mesh, &eps_re).unwrap();
    let (d1, d2) = (discrete_gradient(mesh), discrete_gradient_p2(mesh));
    let set1 = solve_lossy_hybrid_port_modes(
        mesh,
        &face.eps(slab),
        &masks1.interior_edge_mask,
        &masks1.free_node_mask,
        k0,
        &HybridPortOpts::default(),
    )
    .unwrap();
    let p1 = &set1.modes[0];
    // Matched layouts still work.
    assert!(lossy_pairing(&blocks1.m1, &d1, p1, p1).norm().is_finite());
    assert!(lossy_pairing(&blocks2.m1, &d2, md, md).norm().is_finite());
    refuses(
        "lossy_pairing, p=2 left mode with p=1 gradient/mass/right",
        &|| {
            lossy_pairing(&blocks1.m1, &d1, md, p1);
        },
    );
    refuses(
        "lossy_pairing, p=1 left mode with p=2 gradient/mass/right",
        &|| {
            lossy_pairing(&blocks2.m1, &d2, p1, md);
        },
    );
    refuses(
        "lossy_pairing, p=1 mass with p=2 modes and gradient",
        &|| {
            lossy_pairing(&blocks1.m1, &d2, md, md);
        },
    );
    println!(
        "p=2 lossy contract: {} modes; zᵀBz = β² to {worst_norm:.1e}, β² = β·β to {worst_branch:.1e}; \
         worst |x_mᵀBx_n|/√|N_mN_n| = {worst_orth:.2e}; pairing identity residual {worst_pair:.2e}; \
         max residual {max_residual:.1e}; {total_null} null Ritz vectors undeflated, worst \
         |β²|/k₀²ε {:.1e} and η {:.1e}",
        set.modes.len(),
        worst_null.0,
        worst_null.1
    );
}
