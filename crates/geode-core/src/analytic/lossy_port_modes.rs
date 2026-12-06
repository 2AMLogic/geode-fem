//! **Lossy / dispersive hybrid port modes**: the complex-symmetric mixed
//! `E_t`–`E_z` port pencil — p=1 Whitney + P1 (Epic #778 Phase 4, issue
//! #806) and the matched p=2 Nédélec-2 + P2-Lagrange pair (Epic #836
//! Phase 3b, issue #1905).
//!
//! # Why a second solver
//!
//! The Phase 1 solver ([`super::port_modes`]) takes a **real** per-triangle
//! `ε_r`. A lossy laminate (`ε = ε′(1 − j tan δ)`, a Djordjevic–Sarkar,
//! Debye or Drude fit evaluated at the sweep frequency) makes `M_ε` and the
//! P1 block `L = S − k₀²T_ε` complex. The pencil of the module docs of
//! [`super::port_modes`],
//!
//! ```text
//!   A = diag(K − k₀²M_ε, 0),     B = [[M₁, G], [Gᵀ, S − k₀²T_ε]],     A x = μ B x,  μ = −β²,
//! ```
//!
//! is then **complex symmetric** (`Aᵀ = A`, `Bᵀ = B`, no conjugation) with an
//! indefinite `B`, and every `β` is complex. This module solves it with a
//! complex **shift-invert Arnoldi** on `T = (A − σB)⁻¹B`. Arnoldi needs no
//! symmetry and tolerates the indefinite `B`; the complex-symmetric Lanczos
//! of [`crate::eigen::complex`] relies on the `B`-bilinear form and can break
//! down when `B` is indefinite, so it is not used. The dense complex
//! shift-invert ([`crate::eigen::complex::FaerComplexEigensolver`], #796) is
//! the small-face oracle in `tests/hybrid_port_lossy.rs`. The real solver is
//! untouched: a lossless face still goes through [`super::port_modes`], and
//! this module with `Im ε = 0` reproduces it to round-off (tested).
//!
//! # What carries over from the real pencil
//!
//! - **Null space.** The z-row of `A` is still identically zero, so `(0, ẽ_z)`
//!   is an exact `n_z`-dimensional eigenspace at `β² = 0` for complex `ε` too,
//!   and every `β² ≠ 0` eigenpair satisfies `(Bx)_z = 0`. The invariance of
//!   `{x : (Bx)_z = 0}` under `T` is pure algebra and does not use realness,
//!   so the same oblique deflation `P x = x − (0, L⁻¹(Bx)_z)` (one complex
//!   sparse LU of `L`) applies. Verified in the tests: without deflation the
//!   null vectors sit at `|β²|/k₀²ε′_max` at round-off with transverse
//!   fraction at round-off, exactly as for real `ε`.
//! - **Biorthogonality.** `(μ_n − μ_m) x_mᵀBx_n = 0` uses only `Aᵀ = A`,
//!   `Bᵀ = B`, so distinct modes are exactly B-orthogonal in the
//!   **unconjugated** form, and the pairing identity
//!   `x_mᵀBx_n = ẽ_{t,m}ᵀM₁(ẽ_{t,n} + Dẽ_{z,n})` still holds (the z-row is
//!   unchanged in form). So the Phase 2 port flux `f̂ = S_p(E_t − (j/β)∇_tE_z)`
//!   with `f̂ᵀE_t = 1` carries over, and with it `Sᵀ = S`.
//! - **Normalization.** Each mode is scaled by the complex factor
//!   `√(β²/zᵀBz)` so that `zᵀBz = β²` (unconjugated), the Phase 2 convention.
//!   In the lossless limit this is the real mode times the Phase 1
//!   [`super::port_modes::HybridPortMode::pairing_scale`] `∈ {1, j}`.
//!
//! # Branch, ordering and classification
//!
//! - **Branch:** the outgoing root, `Im β ≤ 0` (`exp(+jωt)`): a lossy
//!   propagating mode is `β = β′ − jα` with `α > 0`.
//! - **Ordering:** descending `Re β²`.
//! - **Propagating** (for reporting and for the Phase 2 completeness rule)
//!   means `Re β² > 0`. Since `Re β² = β′² − α²`, that is exactly
//!   `Re β > |Im β|`: the mode advances in phase faster than it decays. With
//!   loss nothing is strictly propagating; this rule reduces to `β² > 0` in
//!   the lossless limit.
//! - **Mesh-induced complex pairs.** On the real pencil, near-degenerate
//!   LSE/LSM evanescent pairs of opposite B-signature can collide into
//!   complex-conjugate pairs (Phase 1). With complex `ε` the conjugate
//!   symmetry is gone, so a collided pair is just **two complex modes** with
//!   `Re β² < 0`, each one evanescent slot, each normalized and terminated on
//!   its own. In the lossless limit the two members are the Phase 2 2×2 block
//!   `{z, z̄}`, so the treatment is continuous. Such a member can have
//!   `Im β² > 0`; [`LossySolveDiagnostics::gain_like`] counts returned modes
//!   with that sign (reported, not an error).
//!
//! # Window and coverage certificate
//!
//! As in Phase 1: one shift `σ = −k₀²ε′_max/2`, Ritz values sorted by
//! `|μ − σ|`, coverage radius `R` at the first unconverged Ritz value, Krylov
//! doubling up to [`super::port_modes::HybridPortOpts::max_krylov`], and an explicit
//! [`HybridPortError::Shortfall`] instead of a short list. With loss the
//! eigenvalues leave the real axis, so the propagating band is covered only
//! when `R` exceeds `hypot(k₀²ε′_max/2, 2k₀² max|ε″|)`: the `2k₀² max|ε″|`
//! allowance bounds `|Im β²|` (for a uniform fill `Im β² = k₀²ε″` exactly,
//! and a partial fill gives a fraction of that). The measured ratio
//! `max |Im β²| / (k₀² max|ε″|)` over every converged propagating mode is
//! reported in
//! [`LossySolveDiagnostics::max_im_beta_sq_rel`] so the allowance is checked
//! on every solve, not assumed (the tests assert it stays below 2).
//!
//! # First-order loss (perturbation check)
//!
//! For `ε → ε + δε` the unconjugated first-order shift of a mode of the
//! complex-symmetric pencil is `δμ = xᵀ(δA − μδB)x / xᵀBx`. With
//! `δA = diag(−k₀²M_δε, 0)`, `δB = diag(0, −k₀²T_δε)` and `μ = −β²`:
//!
//! ```text
//!   δβ² = k₀² (ẽ_tᵀ M_δε ẽ_t + β² ẽ_zᵀ T_δε ẽ_z) / (xᵀBx),     δβ = δβ²/(2β).
//! ```
//!
//! For a lossless mode (`ẽ_t`, `ẽ_z` real for a propagating mode) and
//! `δε = −jε′ tan δ` on the dielectric, `α = −Im δβ = (k₀² tan δ / 2β) ·
//! (ẽ_tᵀM_{ε′}ẽ_t + β²ẽ_zᵀT_{ε′}ẽ_z)_diel / xᵀBx`, the mixed-variable form of
//! `(k₀² tan δ/2β)⟨ε′|E|²⟩_diel/⟨…⟩` (recall `E_t = ẽ_t/β`, `E_z = jẽ_z`).
//! [`first_order_beta_sq_shift`] evaluates the general complex form on the
//! p=1 layout and [`first_order_beta_sq_shift_p2`] on the p=2 layout; the
//! tests compare it with the exact lossy solve on the same mesh.
//!
//! # The p=2 face pencil (Epic #836 Phase 3b, #1905)
//!
//! [`assemble_lossy_hybrid_pencil_p2`] builds the same pencil on the
//! **matched p=2 pair** of [`super::port_modes`] — Nédélec-2 transverse +
//! P2-Lagrange longitudinal, the layout of
//! [`super::port_modes::assemble_hybrid_blocks_p2`] — and
//! [`solve_lossy_hybrid_port_modes_p2`] hands it to the solver core of the
//! p=1 path. The window, the classifier, the normalization and the branch
//! contract are those of this module, unchanged: the core uses only the
//! pencil's structure (the zero `z`-row of `A`, the `β² = 0` eigenspace
//! `{(0, ẽ_z)}`, the free transverse DOFs first), never the element order.
//! Only the two `ε`-weighted masses change basis: the real blocks come from
//! the p=2 assembler and the imaginary parts `−j k₀²(M_ε″, T_ε″)` use the
//! [`super::waveguide::tri_nedelec2_local`] and
//! [`super::waveguide::tri_p2_local`] kernels on the same per-triangle DOF
//! map. A returned mode carries `ẽ_t` on the p=2 transverse layout and `ẽ_z`
//! on the P2-Lagrange nodes (vertices, then edge midpoints). The p=1 helpers
//! refuse it, and [`first_order_beta_sq_shift_p2`] is its first-order shift.
//! The `h/2` accuracy estimate ([`LossyRefinement`]) stays p=1.
//!
//! # Power-wave convention with loss (research note of #806)
//!
//! The unconjugated normalization keeps `A(ω)ᵀ = A(ω)` in the 3-D solve and
//! therefore `Sᵀ = S`. It coincides with power normalization only for a
//! lossless propagating mode: with loss the `√β` power weights are complex
//! and S is **pseudo-power-normalized** (Kurokawa's complex reference
//! impedance). `σ_max(S) ≤ 1` (passivity) is then only approximate. It is a
//! **measured, reported** quantity (`tests/hybrid_port_lossy.rs`), not an
//! invariant, and it must not be "fixed" by conjugating the pairing, which
//! would break `Sᵀ = S`. The evanescent-branch convention of Phase 2 is
//! kept unchanged.

use faer::Mat;
use faer::c64;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::Lu;
use faer::sparse::{SparseColMat, SparseColMatRef, Triplet};

use super::mixed_pencil::{ARNOLDI_BREAKDOWN_REL, ARNOLDI_NULL_NU_REL};
use super::port_mode_accuracy::{MATCH_MIN_OVERLAP, ModeAccuracy, NOMINAL_RATE, UniformRefinement};
use super::port_modes::{
    DEGENERATE_REL_TOL, FreeHybridDofs, HybridBlocks, HybridDofLayout, HybridPortError,
    HybridPortOpts, NULL_BETA_SQ_TOL, NULL_TRANSVERSE_TOL, PAIR_DEGENERATE_TOL,
    ROUNDOFF_FLOOR_FACTOR, assemble_hybrid_blocks, assemble_hybrid_blocks_p2, discrete_gradient,
    free_hybrid_dofs, n_dof_2d_p2_lagrange, p2_tri_dofs, visit_free_block,
};
use super::waveguide::{
    TriMesh, n_dof_2d_nedelec2, tri_nedelec_local, tri_nedelec2_local, tri_p1_local, tri_p2_local,
};
use crate::eigen::dense::EigenError;
use crate::eigen::lanczos::negligible;
use crate::sparse_ops::lu_solve;

/// Allowance factor on `|Im β²| ≤ IM_ALLOWANCE · k₀² max|ε″|` used by the
/// coverage certificate (module docs).
pub const IM_ALLOWANCE: f64 = 2.0;

const ZERO: c64 = c64 { re: 0.0, im: 0.0 };

/// The restricted (free-DOF) complex-symmetric hybrid pencil at one `k₀`.
#[derive(Debug, Clone)]
pub struct LossyHybridPencil {
    /// `A = diag(K − k₀²M_ε, 0)` on the free DOFs (complex symmetric).
    pub a: SparseColMat<usize, c64>,
    /// `B = [[M₁, G],[Gᵀ, S − k₀²T_ε]]` on the free DOFs (complex symmetric,
    /// indefinite).
    pub b: SparseColMat<usize, c64>,
    /// Real energy metric `diag(M₁, k₀²ε′_max T)` (transverse-fraction
    /// classifier).
    pub energy: SparseColMat<usize, f64>,
    /// Free-DOF list: reduced index → full mixed index (`< n_t` a transverse
    /// DOF, `n_t + k` the longitudinal DOF `k`).
    pub free: Vec<usize>,
    /// Number of free transverse DOFs; they come first in `free`.
    pub n_free_t: usize,
    /// Full-mesh layout: Whitney edges + P1 nodes for
    /// [`assemble_lossy_hybrid_pencil`], the layout of
    /// [`super::port_modes::assemble_hybrid_blocks_p2`] for
    /// [`assemble_lossy_hybrid_pencil_p2`].
    pub layout: HybridDofLayout,
}

fn csparse(
    n: usize,
    trips: &[Triplet<usize, usize, c64>],
    what: &str,
) -> Result<SparseColMat<usize, c64>, EigenError> {
    SparseColMat::try_new_from_triplets(n, n, trips)
        .map_err(|e| EigenError::FaerGevd(format!("lossy hybrid {what} sparse assembly: {e:?}")))
}

/// The `ε`-independent triplets of a restricted pencil: the real parts of
/// `A` and `B` and the energy metric, in the order the real solver assembles
/// them ([`super::port_modes::assemble_hybrid_pencil`]), so with `Im ε = 0`
/// the real parts of `A` and `B` equal the real pencil's entries exactly.
struct RealTriplets {
    a: Vec<Triplet<usize, usize, c64>>,
    b: Vec<Triplet<usize, usize, c64>>,
    e: Vec<Triplet<usize, usize, f64>>,
}

fn real_triplets(
    blocks: &HybridBlocks,
    renum_t: &[Option<usize>],
    renum_z: &[Option<usize>],
    k0_sq: f64,
    eps_max: f64,
    couple: bool,
) -> RealTriplets {
    let re = |v: f64| c64::new(v, 0.0);
    let mut a_tr = Vec::new();
    let mut b_tr = Vec::new();
    let mut e_tr = Vec::new();
    // Real parts in the same order as the real pencil.
    visit_free_block(blocks.k.as_ref(), renum_t, renum_t, |r, c, v| {
        a_tr.push(Triplet::new(r, c, re(v)));
    });
    visit_free_block(blocks.m_eps.as_ref(), renum_t, renum_t, |r, c, v| {
        a_tr.push(Triplet::new(r, c, re(-k0_sq * v)));
    });
    visit_free_block(blocks.m1.as_ref(), renum_t, renum_t, |r, c, v| {
        b_tr.push(Triplet::new(r, c, re(v)));
        e_tr.push(Triplet::new(r, c, v));
    });
    if couple {
        visit_free_block(blocks.g.as_ref(), renum_t, renum_z, |r, c, v| {
            b_tr.push(Triplet::new(r, c, re(v)));
            b_tr.push(Triplet::new(c, r, re(v)));
        });
    }
    visit_free_block(blocks.s.as_ref(), renum_z, renum_z, |r, c, v| {
        b_tr.push(Triplet::new(r, c, re(v)));
    });
    visit_free_block(blocks.t_eps.as_ref(), renum_z, renum_z, |r, c, v| {
        b_tr.push(Triplet::new(r, c, re(-k0_sq * v)));
    });
    visit_free_block(blocks.t1.as_ref(), renum_z, renum_z, |r, c, v| {
        e_tr.push(Triplet::new(r, c, k0_sq * eps_max * v));
    });
    RealTriplets {
        a: a_tr,
        b: b_tr,
        e: e_tr,
    }
}

/// The free-DOF renumbering a pencil's imaginary parts are scattered
/// through.
struct LossScatter<'a> {
    renum_t: &'a [Option<usize>],
    renum_z: &'a [Option<usize>],
}

impl LossScatter<'_> {
    /// Add the imaginary parts of one triangle to the `A` and `B` triplets:
    /// `j · loss · M` and `j · loss · T` with `loss = −k₀² Im ε` and `M`, `T`
    /// its two unit-mass kernels (Whitney / P1 at p=1, Nédélec-2 /
    /// P2-Lagrange at p=2). `dofs_t` are its transverse DOFs `(global index,
    /// orientation sign)` and `dofs_z` its longitudinal DOFs.
    fn push(
        &self,
        loss: f64,
        dofs_t: &[(usize, f64)],
        dofs_z: &[usize],
        m: impl Fn(usize, usize) -> f64,
        t: impl Fn(usize, usize) -> f64,
        re: &mut RealTriplets,
    ) {
        for (i, &(gi, si)) in dofs_t.iter().enumerate() {
            let Some(ri) = self.renum_t[gi] else {
                continue;
            };
            for (j, &(gj, sj)) in dofs_t.iter().enumerate() {
                let Some(rj) = self.renum_t[gj] else {
                    continue;
                };
                re.a.push(Triplet::new(
                    ri,
                    rj,
                    c64::new(0.0, loss * si * sj * m(i, j)),
                ));
            }
        }
        for (p, &gp) in dofs_z.iter().enumerate() {
            let Some(rp) = self.renum_z[gp] else {
                continue;
            };
            for (q, &gq) in dofs_z.iter().enumerate() {
                let Some(rq) = self.renum_z[gq] else {
                    continue;
                };
                re.b.push(Triplet::new(rp, rq, c64::new(0.0, loss * t(p, q))));
            }
        }
    }
}

/// Assemble the restricted pencil from its real and imaginary triplets.
fn build_pencil(
    dim: usize,
    RealTriplets { a, b, e }: RealTriplets,
    free: Vec<usize>,
    n_free_t: usize,
    layout: HybridDofLayout,
) -> Result<LossyHybridPencil, EigenError> {
    Ok(LossyHybridPencil {
        a: csparse(dim, &a, "A")?,
        b: csparse(dim, &b, "B")?,
        energy: SparseColMat::try_new_from_triplets(dim, dim, &e).map_err(|e| {
            EigenError::FaerGevd(format!("lossy hybrid energy sparse assembly: {e:?}"))
        })?,
        free,
        n_free_t,
        layout,
    })
}

/// Assemble the restricted complex-symmetric **p=1** pencil for per-triangle
/// complex `eps_r` (`Re ε > 0`; passive laminates have `Im ε ≤ 0`). The
/// masks are those of [`super::port_modes::assemble_hybrid_pencil`];
/// `couple = false` is the `G = 0` tripwire. The same pencil on the p=2
/// layouts is [`assemble_lossy_hybrid_pencil_p2`].
///
/// The `ε`-independent blocks come from
/// [`super::port_modes::assemble_hybrid_blocks`]; `M_ε` and `T_ε` are
/// assembled here with complex weights. With `Im ε = 0` the real parts of
/// `A` and `B` equal the real pencil's entries exactly.
///
/// # Panics
///
/// Panics if `eps_r.len() != mesh.n_tris()`.
pub fn assemble_lossy_hybrid_pencil(
    mesh: &TriMesh,
    eps_r: &[c64],
    interior_edge_mask: &[bool],
    free_node_mask: &[bool],
    k0: f64,
    couple: bool,
) -> Result<LossyHybridPencil, EigenError> {
    assert_eq!(
        eps_r.len(),
        mesh.n_tris(),
        "eps_r length ({}) must equal the triangle count ({})",
        eps_r.len(),
        mesh.n_tris()
    );
    let eps_re: Vec<f64> = eps_r.iter().map(|e| e.re).collect();
    let eps_max = eps_re.iter().copied().fold(f64::MIN, f64::max);
    let blocks = assemble_hybrid_blocks(mesh, &eps_re)?;
    let FreeHybridDofs {
        renum_t,
        renum_z,
        free,
        n_free_t,
    } = free_hybrid_dofs(blocks.layout, interior_edge_mask, free_node_mask)?;
    let k0_sq = k0 * k0;
    let dim = free.len();

    let mut re = real_triplets(&blocks, &renum_t, &renum_z, k0_sq, eps_max, couple);
    let scatter = LossScatter {
        renum_t: &renum_t,
        renum_z: &renum_z,
    };
    // Imaginary parts: −j k₀² (M_ε″, T_ε″), element by element.
    let tri_edges = mesh.tri_edges();
    for ((tri, row), eps) in mesh.tris.iter().zip(tri_edges.iter()).zip(eps_r) {
        if eps.im == 0.0 {
            continue;
        }
        let coords = [
            mesh.nodes[tri[0] as usize],
            mesh.nodes[tri[1] as usize],
            mesh.nodes[tri[2] as usize],
        ];
        let (_k_loc, m_loc, _) = tri_nedelec_local(&coords);
        let (_s_loc, t_loc, _) = tri_p1_local(&coords);
        let dofs_t: [(usize, f64); 3] =
            std::array::from_fn(|i| (row[i].0 as usize, f64::from(row[i].1)));
        let dofs_z: [usize; 3] = std::array::from_fn(|p| tri[p] as usize);
        scatter.push(
            -k0_sq * eps.im,
            &dofs_t,
            &dofs_z,
            |i, j| m_loc[i][j],
            |p, q| t_loc[p][q],
            &mut re,
        );
    }
    build_pencil(dim, re, free, n_free_t, blocks.layout)
}

/// Assemble the restricted complex-symmetric **p=2** pencil for per-triangle
/// complex `eps_r` (`Re ε > 0`; passive laminates have `Im ε ≤ 0`) on the
/// matched Nédélec-2 + P2-Lagrange pair (module docs, "The p=2 face
/// pencil"): the layout of [`super::port_modes::assemble_hybrid_blocks_p2`],
/// with the real blocks from that assembler and the imaginary parts
/// `−j k₀² (M_ε″, T_ε″)` from the `tri_nedelec2_local` / `tri_p2_local`
/// kernels.
///
/// - `interior_dof_mask`: free transverse DOFs on the p=2 layout (`2e`,
///   `2e + 1` per edge, then `2t`, `2t + 1` per triangle), e.g. from
///   [`super::port_modes::HybridPecMasks::p2_masks`].
/// - `free_node_mask`: free P2-Lagrange DOFs (the nodes, then the edge
///   midpoints).
///
/// `couple = false` is the `G = 0` tripwire. With `Im ε = 0` the real parts
/// of `A` and `B` equal the real p=2 pencil's entries exactly.
///
/// # Panics
///
/// Panics if `eps_r.len() != mesh.n_tris()`.
pub fn assemble_lossy_hybrid_pencil_p2(
    mesh: &TriMesh,
    eps_r: &[c64],
    interior_dof_mask: &[bool],
    free_node_mask: &[bool],
    k0: f64,
    couple: bool,
) -> Result<LossyHybridPencil, EigenError> {
    assert_eq!(
        eps_r.len(),
        mesh.n_tris(),
        "eps_r length ({}) must equal the triangle count ({})",
        eps_r.len(),
        mesh.n_tris()
    );
    let eps_re: Vec<f64> = eps_r.iter().map(|e| e.re).collect();
    let eps_max = eps_re.iter().copied().fold(f64::MIN, f64::max);
    let blocks = assemble_hybrid_blocks_p2(mesh, &eps_re)?;
    let FreeHybridDofs {
        renum_t,
        renum_z,
        free,
        n_free_t,
    } = free_hybrid_dofs(blocks.layout, interior_dof_mask, free_node_mask)?;
    let k0_sq = k0 * k0;
    let dim = free.len();

    let mut re = real_triplets(&blocks, &renum_t, &renum_z, k0_sq, eps_max, couple);
    let scatter = LossScatter {
        renum_t: &renum_t,
        renum_z: &renum_z,
    };
    // Imaginary parts: −j k₀² (M_ε″, T_ε″), element by element, on the
    // ascending-vertex triple with unit signs that the p=2 kernels use.
    for (dofs, eps) in p2_tri_dofs(mesh).into_iter().zip(eps_r) {
        if eps.im == 0.0 {
            continue;
        }
        let coords = dofs.verts.map(|n| mesh.nodes[n as usize]);
        let (_k_loc, m_loc, _) = tri_nedelec2_local(&coords);
        let (_s_loc, t_loc, _) = tri_p2_local(&coords);
        let dofs_t: Vec<(usize, f64)> = dofs.t.iter().map(|&g| (g, 1.0)).collect();
        scatter.push(
            -k0_sq * eps.im,
            &dofs_t,
            &dofs.z,
            |i, j| m_loc[i][j],
            |p, q| t_loc[p][q],
            &mut re,
        );
    }
    build_pencil(dim, re, free, n_free_t, blocks.layout)
}

// ---------------------------------------------------------------------------
// Complex linear-algebra helpers
// ---------------------------------------------------------------------------

pub(crate) use crate::sparse_ops::spmv_c_into as cmatvec;
pub(crate) use crate::sparse_ops::spmv_rc_into as rmatvec;

/// Unconjugated `aᵀb`.
pub(crate) fn dot_u(a: &[c64], b: &[c64]) -> c64 {
    a.iter().zip(b).fold(ZERO, |s, (x, y)| s + x * y)
}

/// Hermitian `aᴴb`.
fn dot_h(a: &[c64], b: &[c64]) -> c64 {
    a.iter().zip(b).fold(ZERO, |s, (x, y)| s + x.conj() * y)
}

fn cnorm(a: &[c64]) -> f64 {
    a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

fn norm1_c(a: SparseColMatRef<'_, usize, c64>) -> f64 {
    let (cp, v) = (a.col_ptr(), a.val());
    (0..a.ncols())
        .map(|j| v[cp[j]..cp[j + 1]].iter().map(|x| x.norm()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// `1/z` by Smith's algorithm (the #796 dense path's reciprocal).
fn recip(z: c64) -> c64 {
    crate::eigen::complex::dense::recip(z)
}

/// In-place projector applied to complex Krylov vectors.
pub(crate) type ComplexProjector<'a> = &'a dyn Fn(&mut [c64]);

/// One complex Ritz pair: `μ` and its Ritz vector (reduced ordering).
pub(crate) struct ComplexRitz {
    pub(crate) mu: c64,
    pub(crate) vector: Vec<c64>,
}

/// Complex shift-invert Arnoldi for `A x = μ B x` (any complex `A`, `B`):
/// `krylov` steps on `T = (A − σB)⁻¹B` with full (twice) Hermitian
/// reorthogonalization, an optional projector applied to the start vector
/// and every new Krylov vector, and an optional start vector (`None`: the
/// deterministic start of the real
/// `mixed_pencil::shift_invert_arnoldi_projected`, so a real pencil gives
/// the real Krylov space). Returns `μ = σ + 1/ν` for every Ritz value `ν` of
/// the Hessenberg matrix, with `x = V u`.
pub(crate) fn shift_invert_arnoldi_complex(
    a: SparseColMatRef<'_, usize, c64>,
    b: SparseColMatRef<'_, usize, c64>,
    sigma: c64,
    krylov: usize,
    project: Option<ComplexProjector<'_>>,
    start: Option<&[c64]>,
) -> Result<Vec<ComplexRitz>, EigenError> {
    let n = a.nrows();
    let mut trips: Vec<Triplet<usize, usize, c64>> =
        Vec::with_capacity(a.val().len() + b.val().len());
    for (mat, scale) in [(a, c64::new(1.0, 0.0)), (b, -sigma)] {
        let (cp, ri, v) = (mat.col_ptr(), mat.row_idx(), mat.val());
        for j in 0..mat.ncols() {
            for k in cp[j]..cp[j + 1] {
                trips.push(Triplet::new(ri[k], j, scale * v[k]));
            }
        }
    }
    let shifted = SparseColMat::try_new_from_triplets(n, n, &trips)
        .map_err(|e| EigenError::FaerGevd(format!("lossy shifted pencil: {e:?}")))?;
    let lu = shifted
        .as_ref()
        .sp_lu()
        .map_err(|e| EigenError::FaerGevd(format!("lossy shift-invert LU: {e:?}")))?;

    let m = krylov.min(n).max(1);
    let mut basis: Vec<Vec<c64>> = Vec::with_capacity(m + 1);
    let mut h = Mat::<c64>::zeros(m + 1, m);
    let mut v: Vec<c64> = match start {
        Some(s0) => {
            assert_eq!(s0.len(), n, "Arnoldi start vector length");
            s0.to_vec()
        }
        None => (0..n)
            .map(|i| c64::new((((i as f64) + 1.0) * 0.5432).sin(), 0.0))
            .collect(),
    };
    if let Some(p) = project {
        p(&mut v);
    }
    let nrm = cnorm(&v);
    if nrm == 0.0 {
        return Err(EigenError::FaerGevd("zero Arnoldi start vector".into()));
    }
    v.iter_mut().for_each(|x| *x /= nrm);
    basis.push(v);

    let mut bv = vec![ZERO; n];
    let mut w = vec![ZERO; n];
    let mut m_used = m;
    // Running `max |h_ij|`, the scale of `T` (issue #828), as in
    // `mixed_pencil`'s real Arnoldi.
    let mut h_scale = 0.0_f64;
    for j in 0..m {
        cmatvec(b, &basis[j], &mut bv);
        lu_solve(&lu, &bv, &mut w);
        if let Some(p) = project {
            p(&mut w);
        }
        for (i, bi) in basis.iter().enumerate().take(j + 1) {
            let hij = dot_h(bi, &w);
            h[(i, j)] = hij;
            for (wk, bik) in w.iter_mut().zip(bi.iter()) {
                *wk -= hij * bik;
            }
        }
        for (i, bi) in basis.iter().enumerate().take(j + 1) {
            let c = dot_h(bi, &w);
            h[(i, j)] += c;
            for (wk, bik) in w.iter_mut().zip(bi.iter()) {
                *wk -= c * bik;
            }
        }
        let hnext = cnorm(&w);
        h[(j + 1, j)] = c64::new(hnext, 0.0);
        for i in 0..=j {
            h_scale = h_scale.max(h[(i, j)].norm());
        }
        h_scale = h_scale.max(hnext);
        // Relative to the scale of `T` (issue #828; it was `hnext < 1e-12`).
        if negligible(hnext, h_scale, ARNOLDI_BREAKDOWN_REL) {
            m_used = j + 1;
            break;
        }
        basis.push(w.iter().map(|x| x / hnext).collect());
    }

    let hk = Mat::<c64>::from_fn(m_used, m_used, |i, jj| h[(i, jj)]);
    let evd = hk
        .as_ref()
        .eigen()
        .map_err(|e| EigenError::FaerGevd(format!("complex Arnoldi Hessenberg eigen: {e:?}")))?;
    let s = evd.S().column_vector();
    let u = evd.U();
    let mut out = Vec::with_capacity(m_used);
    for col in 0..m_used {
        let nu = s[col];
        if negligible(nu.norm(), h_scale, ARNOLDI_NULL_NU_REL)
            || !(nu.re.is_finite() && nu.im.is_finite())
        {
            continue;
        }
        let mu = sigma + recip(nu);
        let mut x = vec![ZERO; n];
        for (row, brow) in basis.iter().enumerate().take(m_used) {
            let urc = u[(row, col)];
            if urc == ZERO {
                continue;
            }
            for (xi, bri) in x.iter_mut().zip(brow.iter()) {
                *xi += urc * bri;
            }
        }
        out.push(ComplexRitz { mu, vector: x });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

/// One mode of the complex-symmetric hybrid pencil.
#[derive(Debug, Clone)]
pub struct LossyHybridMode {
    /// Complex `β²` (`Im β² < 0` for a passive propagating mode).
    pub beta_sq: c64,
    /// Outgoing root, `Im β ≤ 0` (`β = β′ − jα`).
    pub beta: c64,
    /// Scaled transverse field `ẽ_t` (complex) on the full transverse
    /// ordering of the space that produced the mode: the Whitney edges
    /// ([`TriMesh::edges`]) for [`solve_lossy_hybrid_port_modes`], the p=2
    /// layout of [`super::port_modes::assemble_hybrid_blocks_p2`] for
    /// [`solve_lossy_hybrid_port_modes_p2`].
    pub e_t: Vec<c64>,
    /// Scaled longitudinal field `ẽ_z` (complex) on the full longitudinal
    /// ordering of the same space: the P1 nodes at p=1, the P2-Lagrange nodes
    /// (vertices, then edge midpoints) at p=2; the physical `E_z = j ẽ_z`.
    pub e_z: Vec<c64>,
    /// Unconjugated B-form `zᵀBz` after normalization (`= β²` unless
    /// [`Self::degenerate`]).
    pub norm: c64,
    /// Conditioning of the self-pairing of the raw Ritz vector `z = x + jy`:
    /// `|zᵀBz| / (|xᵀBx| + |yᵀBy| + 2|xᵀBy|)` (`1` well conditioned; `0` a
    /// B-null vector that cannot be normalized).
    pub conditioning: f64,
    /// Explicit residual `‖Az − μBz‖/(|μ|‖Bz‖)` in the original pencil.
    pub residual: f64,
    /// Round-off floor of [`Self::residual`] (the Phase 1
    /// [`super::port_modes::HybridPortMode::residual_floor`] definition).
    pub residual_floor: f64,
    /// Transverse energy fraction `η` (Phase 1 definition, with `|z|²`).
    pub transverse_fraction: f64,
}

impl LossyHybridMode {
    /// `Re β² > 0`, equivalently `Re β > |Im β|` (module docs).
    pub fn is_propagating(&self) -> bool {
        self.beta_sq.re > 0.0
    }

    /// Attenuation `α = −Im β ≥ 0` (nepers per unit length).
    pub fn alpha(&self) -> f64 {
        -self.beta.im
    }

    /// The self-pairing is degenerate (`conditioning ≤`
    /// [`super::port_modes::PAIR_DEGENERATE_TOL`]): the mode cannot be
    /// normalized `zᵀBz = β²`.
    pub fn degenerate(&self) -> bool {
        self.conditioning.is_nan() || self.conditioning <= PAIR_DEGENERATE_TOL
    }
}

/// Diagnostics of [`solve_lossy_hybrid_port_modes`].
#[derive(Debug, Clone, Default)]
pub struct LossySolveDiagnostics {
    /// Shift `σ` (real, in `μ = −β²`).
    pub sigma: f64,
    /// Krylov dimension of the certifying pass.
    pub krylov: usize,
    /// Arnoldi passes (doublings + 1).
    pub passes: usize,
    /// Coverage radius `R` in `|μ − σ|`.
    pub coverage_radius: f64,
    /// Radius the propagating band needs:
    /// `hypot(k₀²ε′_max/2, IM_ALLOWANCE·k₀² max|ε″|)`.
    pub band_radius: f64,
    /// Null-space Ritz vectors inside `R` (`0` with deflation).
    pub null_vectors: usize,
    /// Largest `|β²|/k₀²ε′_max` over null-classified vectors.
    pub max_null_beta_sq_rel: f64,
    /// Largest transverse fraction over null-classified vectors.
    pub max_null_transverse_fraction: f64,
    /// Converged pairs at cutoff excluded (Phase 1 rule).
    pub near_cutoff_excluded: usize,
    /// Largest explicit residual among the returned modes.
    pub max_residual: f64,
    /// `max |Im β²| / (k₀² max|ε″|)` over the converged **propagating**
    /// (`Re β² > 0`) Ritz values inside `R` (`0` for a lossless face). The
    /// propagating-band certificate assumes it is `≤` [`IM_ALLOWANCE`].
    /// Evanescent modes are excluded on purpose: the members of a
    /// mesh-collided LSE/LSM pair carry `|Im β²| = O(h)` whatever the loss
    /// (the Phase 1 Krein collision), measured up to about 50× `k₀²ε″` at
    /// `tan δ = 1e-3`, h = b/16.
    pub max_im_beta_sq_rel: f64,
    /// Returned modes with `Im β² > 0` (collided mesh pairs, module docs).
    pub gain_like: usize,
    /// Multiplicity verification rounds (`0` when off).
    pub multiplicity_passes: usize,
    /// Missed copies of repeated eigenvalues added by the verification pass.
    pub repeated_copies: usize,
    /// The verification pass certified the multiplicities.
    pub multiplicity_certified: bool,
    /// Degenerate clusters B-orthogonalized (unconjugated).
    pub degenerate_clusters: usize,
    /// Returned modes accepted at the residual round-off floor.
    pub floor_accepted: usize,
}

/// Result of [`solve_lossy_hybrid_port_modes`].
#[derive(Debug, Clone)]
pub struct LossyHybridModeSet {
    /// All modes with `Re β² > 0`, then the first `K` with `Re β² < 0`,
    /// descending `Re β²`.
    pub modes: Vec<LossyHybridMode>,
    /// How many of `modes` are propagating (`Re β² > 0`).
    pub n_propagating: usize,
    /// Diagnostics.
    pub diagnostics: LossySolveDiagnostics,
}

enum Class {
    Null { beta_sq_rel: f64, eta: f64 },
    NearCutoff,
    Physical,
    Unconverged,
}

struct Candidate {
    dist: f64,
    mu: c64,
    class: Class,
    residual: f64,
    residual_floor: f64,
    eta: f64,
    vector: Vec<c64>,
}

struct Ctx<'a> {
    pencil: &'a LossyHybridPencil,
    sigma: c64,
    scale: f64,
    residual_tol: f64,
    a_norm1: f64,
    b_norm1: f64,
}

struct Scratch {
    ax: Vec<c64>,
    bx: Vec<c64>,
    ex: Vec<c64>,
}

fn classify(t: ComplexRitz, ctx: &Ctx<'_>, s: &mut Scratch) -> Candidate {
    let p = ctx.pencil;
    let mu = t.mu;
    let dist = (mu - ctx.sigma).norm();
    let x = t.vector;
    cmatvec(p.a.as_ref(), &x, &mut s.ax);
    cmatvec(p.b.as_ref(), &x, &mut s.bx);
    rmatvec(p.energy.as_ref(), &x, &mut s.ex);
    let r =
        s.ax.iter()
            .zip(&s.bx)
            .map(|(a, b)| (a - mu * b).norm_sqr())
            .sum::<f64>()
            .sqrt();
    let bnorm = cnorm(&s.bx);
    let denom = mu.norm() * bnorm;
    let residual = if denom > 0.0 {
        r / denom
    } else {
        f64::INFINITY
    };
    let residual_floor = if denom > 0.0 {
        ROUNDOFF_FLOOR_FACTOR * f64::EPSILON * (ctx.a_norm1 + mu.norm() * ctx.b_norm1) * cnorm(&x)
            / denom
    } else {
        0.0
    };
    let nft = p.n_free_t;
    let e_t = dot_h(&x[..nft], &s.ex[..nft]).re;
    let e_tot = dot_h(&x, &s.ex).re;
    let eta = if e_tot > 0.0 { e_t / e_tot } else { 0.0 };
    let beta_sq_rel = mu.norm() / ctx.scale;
    let class = if beta_sq_rel <= NULL_BETA_SQ_TOL {
        if eta <= NULL_TRANSVERSE_TOL {
            Class::Null { beta_sq_rel, eta }
        } else if r <= ctx.residual_tol * ctx.scale * bnorm {
            Class::NearCutoff
        } else {
            Class::Unconverged
        }
    } else if residual <= ctx.residual_tol.max(residual_floor) {
        Class::Physical
    } else {
        Class::Unconverged
    };
    Candidate {
        dist,
        mu,
        class,
        residual,
        residual_floor,
        eta,
        vector: x,
    }
}

fn coverage(cands: &[Candidate]) -> f64 {
    cands
        .iter()
        .find(|c| matches!(c.class, Class::Unconverged))
        .map_or_else(
            || cands.last().map_or(0.0, |c| c.dist * (1.0 + 1e-12)),
            |c| c.dist,
        )
}

fn is_dup(list: &[Candidate], c: &Candidate, scale: f64) -> bool {
    list.iter().any(|p| {
        (p.mu - c.mu).norm() <= 1e-10 * scale
            && dot_h(&p.vector, &c.vector).norm() >= 0.999 * cnorm(&p.vector) * cnorm(&c.vector)
    })
}

/// Normalize (`zᵀBz = β²`), sign-pin and scatter one converged mode.
fn finish(c: Candidate, p: &LossyHybridPencil, bx: &mut [c64]) -> LossyHybridMode {
    let beta_sq = -c.mu;
    let mut x = c.vector;
    cmatvec(p.b.as_ref(), &x, bx);
    let ztbz = dot_u(&x, bx);
    // Conditioning |zᵀBz| / (|xᵀBx| + |yᵀBy| + 2|xᵀBy|) for z = x + jy.
    let (xbx, yby, xby) = {
        let xr: Vec<c64> = x.iter().map(|z| c64::new(z.re, 0.0)).collect();
        let yr: Vec<c64> = x.iter().map(|z| c64::new(z.im, 0.0)).collect();
        let mut bxr = vec![ZERO; x.len()];
        let mut byr = vec![ZERO; x.len()];
        cmatvec(p.b.as_ref(), &xr, &mut bxr);
        cmatvec(p.b.as_ref(), &yr, &mut byr);
        (
            dot_u(&xr, &bxr).norm(),
            dot_u(&yr, &byr).norm(),
            dot_u(&xr, &byr).norm(),
        )
    };
    let den = xbx + yby + 2.0 * xby;
    let conditioning = if den > 0.0 { ztbz.norm() / den } else { 0.0 };
    let degenerate = conditioning.is_nan() || conditioning <= PAIR_DEGENERATE_TOL;
    let mut alpha = if degenerate {
        c64::new(1.0 / cnorm(&x).max(f64::MIN_POSITIVE), 0.0)
    } else {
        (beta_sq / ztbz).sqrt()
    };
    // Sign pin: the largest-|z_t| component has Re + Im > 0 (a real mode
    // and a j-scaled real mode both pin to their positive real form).
    let mut best = 0usize;
    let mut best_abs = -1.0_f64;
    for (i, v) in x[..p.n_free_t].iter().enumerate() {
        if v.norm() > best_abs {
            best_abs = v.norm();
            best = i;
        }
    }
    if p.n_free_t > 0 {
        let zb = alpha * x[best];
        if zb.re + zb.im < 0.0 {
            alpha = -alpha;
        }
    }
    x.iter_mut().for_each(|v| *v *= alpha);
    let norm = ztbz * alpha * alpha;
    let (n_t, n_z) = (p.layout.n_t, p.layout.n_z);
    let mut e_t = vec![ZERO; n_t];
    let mut e_z = vec![ZERO; n_z];
    for (ri, &fi) in p.free.iter().enumerate() {
        if fi < n_t {
            e_t[fi] = x[ri];
        } else {
            e_z[fi - n_t] = x[ri];
        }
    }
    LossyHybridMode {
        beta_sq,
        beta: outgoing_beta(beta_sq),
        e_t,
        e_z,
        norm,
        conditioning,
        residual: c.residual,
        residual_floor: c.residual_floor,
        transverse_fraction: c.eta,
    }
}

/// Relative size of `Im β` below which it is treated as round-off by
/// [`outgoing_beta`].
pub const OUTGOING_IM_TOL: f64 = 1e-12;

/// The outgoing root of `β²`: `Im β ≤ 0` (`exp(+jωt)`); a positive real
/// `β²` gives `+√β²`, a negative real one `−j√|β²|`.
///
/// The principal root (`Re β ≥ 0`) is negated when its imaginary part is
/// positive beyond round-off (`Im β > OUTGOING_IM_TOL·|β|`). A smaller
/// positive `Im β` is round-off on a real `β² > 0` (the complex Schur form
/// leaves `|Im β²| ~ 1e-16·|β²|` on a lossless face) and only its sign is
/// flipped, so a lossless propagating mode keeps `Re β > 0`, as on the real
/// path. Negating it instead would turn it into a backward wave.
pub fn outgoing_beta(beta_sq: c64) -> c64 {
    let b = beta_sq.sqrt();
    if b.im > OUTGOING_IM_TOL * b.norm() {
        -b
    } else if b.im > 0.0 {
        b.conj()
    } else {
        b
    }
}

fn gather(p: &LossyHybridPencil, md: &LossyHybridMode) -> Vec<c64> {
    let n_t = p.layout.n_t;
    p.free
        .iter()
        .map(|&fi| {
            if fi < n_t {
                md.e_t[fi]
            } else {
                md.e_z[fi - n_t]
            }
        })
        .collect()
}

/// Solve the complex-symmetric **p=1** hybrid pencil on a PEC-shielded face
/// with per-triangle complex `eps_r` (module docs): every mode with
/// `Re β² > 0` plus the first [`HybridPortOpts::n_evanescent`] with
/// `Re β² < 0`, descending `Re β²`. Uses [`HybridPortOpts::n_evanescent`],
/// [`HybridPortOpts::couple`], [`HybridPortOpts::deflate_null`],
/// [`HybridPortOpts::max_krylov`], [`HybridPortOpts::residual_tol`] and
/// [`HybridPortOpts::verify_multiplicity`];
/// [`HybridPortOpts::carry_complex_pairs`] has no meaning here (there are no
/// conjugate pairs; module docs). The same solve on the p=2 layouts is
/// [`solve_lossy_hybrid_port_modes_p2`].
///
/// - `interior_edge_mask` / `free_node_mask`: PEC masks on the full edge /
///   node orderings (see [`assemble_lossy_hybrid_pencil`]).
///
/// # Errors
///
/// [`HybridPortError::Shortfall`] rather than a short list;
/// [`HybridPortError::Eigen`] on an assembly / factorization failure.
///
/// # Panics
///
/// Panics if `k0 ≤ 0`, on a length mismatch, or if some `Re ε ≤ 0` or `ε`
/// is not finite.
pub fn solve_lossy_hybrid_port_modes(
    mesh: &TriMesh,
    eps_r: &[c64],
    interior_edge_mask: &[bool],
    free_node_mask: &[bool],
    k0: f64,
    opts: &HybridPortOpts,
) -> Result<LossyHybridModeSet, HybridPortError> {
    check_lossy_inputs(k0, eps_r);
    let pencil = assemble_lossy_hybrid_pencil(
        mesh,
        eps_r,
        interior_edge_mask,
        free_node_mask,
        k0,
        opts.couple,
    )?;
    solve_lossy_pencil_modes(&pencil, eps_r, k0, opts)
}

/// Solve the complex-symmetric **p=2** hybrid pencil on a PEC-shielded face
/// with per-triangle complex `eps_r`: the same window, classifier,
/// normalization and branch contract as [`solve_lossy_hybrid_port_modes`],
/// on the matched Nédélec-2 + P2-Lagrange face pencil (module docs, "The
/// p=2 face pencil"). The two entry points share the solver core; only the
/// assembled pencil differs.
///
/// - `interior_dof_mask`: free transverse DOFs on the p=2 layout of
///   [`super::port_modes::assemble_hybrid_blocks_p2`] (`2e`, `2e + 1` per
///   edge, then `2t`, `2t + 1` per triangle), e.g. from
///   [`super::port_modes::HybridPecMasks::p2_masks`].
/// - `free_node_mask`: free P2-Lagrange DOFs (`ẽ_z = 0` Dirichlet
///   elsewhere): the nodes, then the edge midpoints.
///
/// A returned mode's `e_t` lives on the p=2 transverse layout and its `e_z`
/// on the P2-Lagrange node ordering; its first-order shift is
/// [`first_order_beta_sq_shift_p2`], and the p=1 helpers refuse it.
///
/// # Errors
///
/// [`HybridPortError::Shortfall`] rather than a short list;
/// [`HybridPortError::Eigen`] on an assembly / factorization failure.
///
/// # Panics
///
/// Panics if `k0 ≤ 0`, on a length mismatch, or if some `Re ε ≤ 0` or `ε`
/// is not finite.
pub fn solve_lossy_hybrid_port_modes_p2(
    mesh: &TriMesh,
    eps_r: &[c64],
    interior_dof_mask: &[bool],
    free_node_mask: &[bool],
    k0: f64,
    opts: &HybridPortOpts,
) -> Result<LossyHybridModeSet, HybridPortError> {
    check_lossy_inputs(k0, eps_r);
    let pencil = assemble_lossy_hybrid_pencil_p2(
        mesh,
        eps_r,
        interior_dof_mask,
        free_node_mask,
        k0,
        opts.couple,
    )?;
    solve_lossy_pencil_modes(&pencil, eps_r, k0, opts)
}

fn check_lossy_inputs(k0: f64, eps_r: &[c64]) {
    assert!(k0 > 0.0, "k0 must be positive; got {k0}");
    assert!(
        eps_r
            .iter()
            .all(|e| e.re.is_finite() && e.im.is_finite() && e.re > 0.0),
        "eps_r must be finite with a positive real part"
    );
}

/// The order-agnostic solver core behind [`solve_lossy_hybrid_port_modes`]
/// (p=1) and [`solve_lossy_hybrid_port_modes_p2`] (p=2): solve the already
/// restricted `pencil` of the face with per-triangle complex `eps_r`. Only
/// the pencil's structure enters, never the element order: the `z`-row of
/// `A` is identically zero, the `β² = 0` eigenspace is `{(0, ẽ_z)}`, and the
/// free transverse DOFs come first in the restricted ordering.
fn solve_lossy_pencil_modes(
    pencil: &LossyHybridPencil,
    eps_r: &[c64],
    k0: f64,
    opts: &HybridPortOpts,
) -> Result<LossyHybridModeSet, HybridPortError> {
    let eps_max = eps_r.iter().map(|e| e.re).fold(f64::MIN, f64::max);
    let eps_im_max = eps_r.iter().map(|e| e.im.abs()).fold(0.0, f64::max);
    let scale = k0 * k0 * eps_max;
    let im_scale = k0 * k0 * eps_im_max;
    let dim = pencil.free.len();
    let sigma = c64::new(-0.5 * scale, 0.0);
    let k_ev = opts.n_evanescent;
    let n_free_t = pencil.n_free_t;
    if dim == 0 {
        return Err(HybridPortError::Shortfall {
            requested_evanescent: k_ev,
            found_evanescent: 0,
            n_propagating: 0,
            coverage_radius: 0.0,
            krylov: 0,
            dim,
        });
    }
    let band_radius = (0.5 * scale).hypot(IM_ALLOWANCE * im_scale);

    let l_lu = if opts.deflate_null {
        zz_lu(pencil)?
    } else {
        None
    };
    let b_ref = pencil.b.as_ref();
    let projector = |x: &mut [c64]| {
        if let Some(lu) = &l_lu {
            let mut bx = vec![ZERO; x.len()];
            cmatvec(b_ref, x, &mut bx);
            let nz = x.len() - n_free_t;
            let mut rhs = Mat::<c64>::from_fn(nz, 1, |i, _| bx[n_free_t + i]);
            lu.solve_in_place(rhs.as_mut());
            for i in 0..nz {
                x[n_free_t + i] -= rhs[(i, 0)];
            }
        }
    };
    let project: Option<ComplexProjector<'_>> = if l_lu.is_some() {
        Some(&projector)
    } else {
        None
    };
    let ctx = Ctx {
        pencil,
        sigma,
        scale,
        residual_tol: opts.residual_tol,
        a_norm1: norm1_c(pencil.a.as_ref()),
        b_norm1: norm1_c(pencil.b.as_ref()),
    };
    let mut scratch = Scratch {
        ax: vec![ZERO; dim],
        bx: vec![ZERO; dim],
        ex: vec![ZERO; dim],
    };
    let mut m = (2 * k_ev + 40).min(dim).min(opts.max_krylov.max(1));
    let mut passes = 0usize;
    let mut set = loop {
        passes += 1;
        let ritz = shift_invert_arnoldi_complex(
            pencil.a.as_ref(),
            pencil.b.as_ref(),
            sigma,
            m,
            project,
            None,
        )?;
        let mut cands: Vec<Candidate> = ritz
            .into_iter()
            .map(|t| classify(t, &ctx, &mut scratch))
            .collect();
        cands.sort_by(|p, q| p.dist.total_cmp(&q.dist));
        let coverage_radius = coverage(&cands);
        let mut diag = LossySolveDiagnostics {
            sigma: sigma.re,
            krylov: m,
            passes,
            coverage_radius,
            band_radius,
            ..Default::default()
        };
        let mut physical: Vec<Candidate> = Vec::new();
        for c in cands {
            if c.dist >= coverage_radius {
                continue;
            }
            match c.class {
                Class::Null { beta_sq_rel, eta } => {
                    diag.null_vectors += 1;
                    diag.max_null_beta_sq_rel = diag.max_null_beta_sq_rel.max(beta_sq_rel);
                    diag.max_null_transverse_fraction = diag.max_null_transverse_fraction.max(eta);
                }
                Class::NearCutoff => diag.near_cutoff_excluded += 1,
                Class::Physical => {
                    if im_scale > 0.0 && c.mu.re < 0.0 {
                        diag.max_im_beta_sq_rel =
                            diag.max_im_beta_sq_rel.max(c.mu.im.abs() / im_scale);
                    }
                    if !is_dup(&physical, &c, scale) {
                        physical.push(c);
                    }
                }
                Class::Unconverged => {}
            }
        }
        physical.sort_by(|p, q| p.mu.re.total_cmp(&q.mu.re)); // descending Re β²
        let n_prop = physical.iter().filter(|c| c.mu.re < 0.0).count();
        let n_ev = physical.len() - n_prop;
        let covered = coverage_radius > band_radius * (1.0 + 1e-9);
        if covered && n_ev >= k_ev {
            physical.truncate(n_prop + k_ev);
            let modes: Vec<LossyHybridMode> = physical
                .into_iter()
                .map(|c| finish(c, pencil, &mut scratch.bx))
                .collect();
            for md in &modes {
                diag.max_residual = diag.max_residual.max(md.residual);
            }
            break LossyHybridModeSet {
                modes,
                n_propagating: n_prop,
                diagnostics: diag,
            };
        }
        if m >= dim || m >= opts.max_krylov {
            return Err(HybridPortError::Shortfall {
                requested_evanescent: k_ev,
                found_evanescent: n_ev,
                n_propagating: n_prop,
                coverage_radius,
                krylov: m,
                dim,
            });
        }
        m = (2 * m).min(dim).min(opts.max_krylov);
    };

    biorthogonalize_degenerate(&mut set, pencil, scale, &mut scratch);
    if opts.verify_multiplicity {
        verify_multiplicity(&mut set, &ctx, project, opts, &mut scratch)?;
        biorthogonalize_degenerate(&mut set, pencil, scale, &mut scratch);
    }
    set.diagnostics.floor_accepted = set
        .modes
        .iter()
        .filter(|m| m.residual > opts.residual_tol)
        .count();
    set.diagnostics.gain_like = set.modes.iter().filter(|m| m.beta_sq.im > 0.0).count();
    Ok(set)
}

fn zz_lu(p: &LossyHybridPencil) -> Result<Option<Lu<usize, c64>>, EigenError> {
    let dim = p.free.len();
    let nf = p.n_free_t;
    let nz = dim - nf;
    if nz == 0 {
        return Ok(None);
    }
    let b = p.b.as_ref();
    let (cp, ri, v) = (b.col_ptr(), b.row_idx(), b.val());
    let mut trips = Vec::new();
    for j in nf..dim {
        for q in cp[j]..cp[j + 1] {
            if ri[q] >= nf {
                trips.push(Triplet::new(ri[q] - nf, j - nf, v[q]));
            }
        }
    }
    let l = csparse(nz, &trips, "L_zz")?;
    let lu = l.as_ref().sp_lu().map_err(|e| {
        EigenError::FaerGevd(format!(
            "lossy hybrid L_zz LU (k₀² on the Dirichlet ε-Laplacian spectrum?): {e:?}"
        ))
    })?;
    Ok(Some(lu))
}

/// Explicit residual of a reduced-ordering vector at `μ`.
fn residual_of(p: &LossyHybridPencil, x: &[c64], mu: c64, s: &mut Scratch) -> f64 {
    cmatvec(p.a.as_ref(), x, &mut s.ax);
    cmatvec(p.b.as_ref(), x, &mut s.bx);
    let r =
        s.ax.iter()
            .zip(&s.bx)
            .map(|(a, b)| (a - mu * b).norm_sqr())
            .sum::<f64>()
            .sqrt();
    let den = mu.norm() * cnorm(&s.bx);
    if den > 0.0 { r / den } else { f64::INFINITY }
}

/// Unconjugated B-Gram–Schmidt inside each degenerate cluster
/// (`|Δβ²| ≤ DEGENERATE_REL_TOL·k₀²ε′_max`), as in Phase 3.
fn biorthogonalize_degenerate(
    set: &mut LossyHybridModeSet,
    p: &LossyHybridPencil,
    scale: f64,
    s: &mut Scratch,
) {
    let n = set.modes.len();
    let mut clusters = 0usize;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n
            && (set.modes[j].beta_sq - set.modes[i].beta_sq).norm() <= DEGENERATE_REL_TOL * scale
        {
            j += 1;
        }
        if j - i > 1 {
            clusters += 1;
            let mut xs: Vec<Vec<c64>> = (i..j).map(|k| gather(p, &set.modes[k])).collect();
            for a in 0..xs.len() {
                for b in 0..a {
                    let mut bxb = vec![ZERO; xs[b].len()];
                    cmatvec(p.b.as_ref(), &xs[b], &mut bxb);
                    let nb = dot_u(&xs[b], &bxb);
                    if nb != ZERO {
                        let c = dot_u(&bxb, &xs[a]) / nb;
                        let xb = xs[b].clone();
                        for (v, w) in xs[a].iter_mut().zip(&xb) {
                            *v -= c * w;
                        }
                    }
                }
            }
            for (k, x) in (i..j).zip(xs) {
                let old = &set.modes[k];
                let mu = -old.beta_sq;
                let residual = residual_of(p, &x, mu, s);
                let c = Candidate {
                    dist: 0.0,
                    mu,
                    class: Class::Physical,
                    residual,
                    residual_floor: old.residual_floor,
                    eta: old.transverse_fraction,
                    vector: x,
                };
                set.modes[k] = finish(c, p, &mut s.bx);
            }
        }
        i = j;
    }
    set.diagnostics.degenerate_clusters = clusters;
}

/// Deterministic pseudo-random complex start (xorshift64*).
fn random_start(n: usize, seed: u64) -> Vec<c64> {
    let mut rng = crate::rng::Xorshift64Star::hashed(seed);
    let mut next = || rng.next_signed();
    (0..n).map(|_| c64::new(next(), next())).collect()
}

const MAX_MULTIPLICITY_ROUNDS: usize = 6;

/// The Phase 3 multiplicity verification pass on the complex pencil: an
/// independent start with the found modes deflated by the unconjugated
/// oblique projector `Q x = x − Σ (x_mᵀBx / x_mᵀBx_m) x_m` (it commutes with
/// `T` because the pencil is complex symmetric).
fn verify_multiplicity(
    set: &mut LossyHybridModeSet,
    ctx: &Ctx<'_>,
    null_project: Option<ComplexProjector<'_>>,
    opts: &HybridPortOpts,
    s: &mut Scratch,
) -> Result<(), HybridPortError> {
    let p = ctx.pencil;
    let (sigma, scale) = (ctx.sigma, ctx.scale);
    let dim = p.free.len();
    let mut m = set.diagnostics.krylov.max(1);
    let (mut rounds, mut copies, mut certified) = (0usize, 0usize, false);
    while rounds < MAX_MULTIPLICITY_ROUNDS {
        rounds += 1;
        let mut window = set.diagnostics.band_radius;
        for md in &set.modes {
            window = window.max((-md.beta_sq - sigma).norm());
        }
        let window = window * (1.0 + 1e-9);
        let basis: Vec<(Vec<c64>, Vec<c64>, c64)> = set
            .modes
            .iter()
            .map(|md| {
                let x = gather(p, md);
                let mut bx = vec![ZERO; x.len()];
                cmatvec(p.b.as_ref(), &x, &mut bx);
                let n = dot_u(&x, &bx);
                (x, bx, n)
            })
            .filter(|(_, _, n)| *n != ZERO)
            .collect();
        let deflate = |x: &mut [c64]| {
            for (xm, bxm, nm) in &basis {
                let c = dot_u(bxm, x) / nm;
                for (xi, v) in x.iter_mut().zip(xm) {
                    *xi -= c * v;
                }
            }
        };
        let both = |x: &mut [c64]| {
            if let Some(pp) = null_project {
                pp(x);
            }
            deflate(x);
        };
        let mut start = random_start(dim, 0x5eed_0806 + rounds as u64);
        both(&mut start);
        let ritz = shift_invert_arnoldi_complex(
            p.a.as_ref(),
            p.b.as_ref(),
            sigma,
            m,
            Some(&both),
            Some(&start),
        )?;
        let mut cands: Vec<Candidate> = ritz.into_iter().map(|t| classify(t, ctx, s)).collect();
        cands.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        let cov = coverage(&cands);
        let mut fresh: Vec<Candidate> = Vec::new();
        for c in cands {
            if c.dist >= window.min(cov) || !matches!(c.class, Class::Physical) {
                continue;
            }
            let mut q = c.vector.clone();
            deflate(&mut q);
            if cnorm(&q) < 0.5 * cnorm(&c.vector) {
                continue;
            }
            if !is_dup(&fresh, &c, scale) {
                fresh.push(c);
            }
        }
        if fresh.is_empty() {
            if cov > window {
                certified = true;
                break;
            }
            if m >= dim || m >= opts.max_krylov {
                break;
            }
            m = (2 * m).min(dim).min(opts.max_krylov);
            continue;
        }
        copies += fresh.len();
        for c in fresh {
            let md = finish(c, p, &mut s.bx);
            set.diagnostics.max_residual = set.diagnostics.max_residual.max(md.residual);
            set.modes.push(md);
        }
        set.modes
            .sort_by(|a, b| b.beta_sq.re.total_cmp(&a.beta_sq.re));
        let n_prop = set.modes.iter().filter(|md| md.beta_sq.re > 0.0).count();
        set.modes.truncate(n_prop + opts.n_evanescent);
        set.n_propagating = n_prop;
    }
    set.diagnostics.multiplicity_passes = rounds;
    set.diagnostics.repeated_copies = copies;
    set.diagnostics.multiplicity_certified = certified;
    Ok(())
}

// ---------------------------------------------------------------------------
// Pairing, perturbation, accuracy
// ---------------------------------------------------------------------------

/// The pairing vector `w̃ = ẽ_t + D ẽ_z` (complex) of a mode, with a prebuilt
/// discrete gradient `d` of the face: on the full transverse ordering of the
/// mode's space, which must be the gradient's —
/// [`super::port_modes::discrete_gradient`] for a p=1 mode,
/// [`super::port_modes::discrete_gradient_p2`] for a p=2 mode.
///
/// # Panics
///
/// Panics unless the mode's `ẽ_t` / `ẽ_z` and `d` share a layout.
pub fn lossy_pairing_vector(d: &SparseColMat<usize, f64>, mode: &LossyHybridMode) -> Vec<c64> {
    assert_eq!(
        mode.e_t.len(),
        d.nrows(),
        "lossy_pairing_vector: the mode's ẽ_t and the gradient must share a transverse layout"
    );
    assert_eq!(
        mode.e_z.len(),
        d.ncols(),
        "lossy_pairing_vector: the mode's ẽ_z and the gradient must share a longitudinal layout"
    );
    let mut w = vec![ZERO; d.nrows()];
    rmatvec(d.as_ref(), &mode.e_z, &mut w);
    for (wi, ti) in w.iter_mut().zip(&mode.e_t) {
        *wi += ti;
    }
    w
}

/// Unconjugated `x_mᵀ B x_n = ẽ_{t,m}ᵀ M₁ w̃_n` between two modes of the same
/// face, with the face's unit transverse mass `m1` and discrete gradient `d`
/// of the modes' own space ([`super::port_modes::assemble_hybrid_blocks`] /
/// [`super::port_modes::discrete_gradient`] at p=1,
/// [`super::port_modes::assemble_hybrid_blocks_p2`] /
/// [`super::port_modes::discrete_gradient_p2`] at p=2).
///
/// # Panics
///
/// Panics unless both modes, `m1` and `d` share a layout.
pub fn lossy_pairing(
    m1: &SparseColMat<usize, f64>,
    d: &SparseColMat<usize, f64>,
    m: &LossyHybridMode,
    n: &LossyHybridMode,
) -> c64 {
    // `dot_u` zips, so any layout mismatch below would silently truncate.
    assert_eq!(
        m.e_t.len(),
        d.nrows(),
        "lossy_pairing: the left mode's ẽ_t and the gradient must share a transverse layout"
    );
    assert_eq!(
        m.e_z.len(),
        d.ncols(),
        "lossy_pairing: the left mode's ẽ_z and the gradient must share a longitudinal layout"
    );
    assert!(
        m1.nrows() == d.nrows() && m1.ncols() == d.nrows(),
        "lossy_pairing: the transverse mass must be {0}×{0} like the gradient's rows, got {1}×{2}",
        d.nrows(),
        m1.nrows(),
        m1.ncols()
    );
    let w = lossy_pairing_vector(d, n);
    let mut m1w = vec![ZERO; w.len()];
    rmatvec(m1.as_ref(), &w, &mut m1w);
    dot_u(&m.e_t, &m1w)
}

/// Refuse a mode that is not on the p=1 layout of `mesh` (Whitney edges +
/// P1 nodes): the p=1 element loops index `e_t` by edge and `e_z` by node,
/// and a p=2 mode's longer arrays would be read at the wrong places without
/// a length check.
fn assert_p1_layout(mesh: &TriMesh, mode: &LossyHybridMode, what: &str) {
    assert_eq!(
        mode.e_t.len(),
        mesh.edges().len(),
        "{what} needs a p=1 mode (e_t on the Whitney edges)"
    );
    assert_eq!(
        mode.e_z.len(),
        mesh.n_nodes(),
        "{what} needs a p=1 mode (e_z on the nodes)"
    );
}

/// Refuse a mode that is not on the p=2 layout of `mesh`
/// ([`super::port_modes::assemble_hybrid_blocks_p2`]).
fn assert_p2_layout(mesh: &TriMesh, mode: &LossyHybridMode, what: &str) {
    assert_eq!(
        mode.e_t.len(),
        n_dof_2d_nedelec2(mesh),
        "{what} needs a p=2 mode (e_t on the p=2 transverse layout)"
    );
    assert_eq!(
        mode.e_z.len(),
        n_dof_2d_p2_lagrange(mesh),
        "{what} needs a p=2 mode (e_z on the P2-Lagrange nodes)"
    );
}

/// `ẽ_tᵀ M_δε ẽ_t` and `ẽ_zᵀ T_δε ẽ_z` on one triangle, unconjugated, for
/// its transverse DOFs `(global index, sign)`, its longitudinal DOFs and the
/// two unit-mass kernels of its space.
fn loss_weights(
    e_t: &[c64],
    e_z: &[c64],
    dofs_t: &[(usize, f64)],
    dofs_z: &[usize],
    m: impl Fn(usize, usize) -> f64,
    t: impl Fn(usize, usize) -> f64,
) -> (c64, c64) {
    let mut te = ZERO;
    for (i, &(gi, si)) in dofs_t.iter().enumerate() {
        let ui = e_t[gi] * si;
        for (j, &(gj, sj)) in dofs_t.iter().enumerate() {
            let uj = e_t[gj] * sj;
            te += ui * uj * m(i, j);
        }
    }
    let mut tz = ZERO;
    for (p, &gp) in dofs_z.iter().enumerate() {
        for (q, &gq) in dofs_z.iter().enumerate() {
            tz += e_z[gp] * e_z[gq] * t(p, q);
        }
    }
    (te, tz)
}

/// The unconjugated first-order shift `δβ²` of a **p=1** mode under
/// `ε → ε + δε` (module docs, "First-order loss"):
/// `k₀² (ẽ_tᵀM_δε ẽ_t + β² ẽ_zᵀT_δε ẽ_z) / (xᵀBx)`, with the mode's own
/// `ẽ_t`, `ẽ_z`, `β²` and stored B-norm. `delta_eps` is per triangle. The
/// p=2 counterpart is [`first_order_beta_sq_shift_p2`].
///
/// # Panics
///
/// Panics on a length mismatch, or if `mode` is not a p=1 mode of `mesh`.
pub fn first_order_beta_sq_shift(
    mesh: &TriMesh,
    mode: &LossyHybridMode,
    delta_eps: &[c64],
    k0: f64,
) -> c64 {
    assert_eq!(delta_eps.len(), mesh.n_tris(), "delta_eps per triangle");
    assert_p1_layout(mesh, mode, "first_order_beta_sq_shift");
    let tri_edges = mesh.tri_edges();
    let mut acc = ZERO;
    for ((tri, row), de) in mesh.tris.iter().zip(tri_edges.iter()).zip(delta_eps) {
        if *de == ZERO {
            continue;
        }
        let coords = [
            mesh.nodes[tri[0] as usize],
            mesh.nodes[tri[1] as usize],
            mesh.nodes[tri[2] as usize],
        ];
        let (_, m_loc, _) = tri_nedelec_local(&coords);
        let (_, t_loc, _) = tri_p1_local(&coords);
        let dofs_t: [(usize, f64); 3] =
            std::array::from_fn(|i| (row[i].0 as usize, f64::from(row[i].1)));
        let dofs_z: [usize; 3] = std::array::from_fn(|p| tri[p] as usize);
        let (te, tz) = loss_weights(
            &mode.e_t,
            &mode.e_z,
            &dofs_t,
            &dofs_z,
            |i, j| m_loc[i][j],
            |p, q| t_loc[p][q],
        );
        acc += *de * (te + mode.beta_sq * tz);
    }
    acc * (k0 * k0) / mode.norm
}

/// The unconjugated first-order shift `δβ²` of a **p=2** mode (of
/// [`solve_lossy_hybrid_port_modes_p2`]) under `ε → ε + δε`: the formula of
/// [`first_order_beta_sq_shift`] on the p=2 layouts, with the
/// `tri_nedelec2_local` / `tri_p2_local` unit-mass kernels.
///
/// # Panics
///
/// Panics on a length mismatch, or if `mode` is not a p=2 mode of `mesh`.
pub fn first_order_beta_sq_shift_p2(
    mesh: &TriMesh,
    mode: &LossyHybridMode,
    delta_eps: &[c64],
    k0: f64,
) -> c64 {
    assert_eq!(delta_eps.len(), mesh.n_tris(), "delta_eps per triangle");
    assert_p2_layout(mesh, mode, "first_order_beta_sq_shift_p2");
    let mut acc = ZERO;
    for (dofs, de) in p2_tri_dofs(mesh).into_iter().zip(delta_eps) {
        if *de == ZERO {
            continue;
        }
        let coords = dofs.verts.map(|n| mesh.nodes[n as usize]);
        let (_, m_loc, _) = tri_nedelec2_local(&coords);
        let (_, t_loc, _) = tri_p2_local(&coords);
        let dofs_t: Vec<(usize, f64)> = dofs.t.iter().map(|&g| (g, 1.0)).collect();
        let (te, tz) = loss_weights(
            &mode.e_t,
            &mode.e_z,
            &dofs_t,
            &dofs.z,
            |i, j| m_loc[i][j],
            |p, q| t_loc[p][q],
        );
        acc += *de * (te + mode.beta_sq * tz);
    }
    acc * (k0 * k0) / mode.norm
}

/// A uniformly refined (`h → h/2`) face with complex per-triangle `ε` for the
/// per-mode accuracy estimate of lossy modes (operator decision 2 of #804,
/// carried to complex modes). The geometry, masks and exact nested
/// prolongations are those of [`UniformRefinement`]; each child triangle
/// inherits its parent's complex `ε`.
#[derive(Debug, Clone)]
pub struct LossyRefinement {
    /// The real refinement (geometry, masks, prolongations; its `eps_r` is
    /// `Re ε`).
    pub refinement: UniformRefinement,
    /// Complex `ε` per refined triangle.
    pub eps_r: Vec<c64>,
}

impl LossyRefinement {
    /// Refine `mesh` once, carrying complex `eps_r` and the PEC masks.
    pub fn new(
        mesh: &TriMesh,
        eps_r: &[c64],
        interior_edge_mask: &[bool],
        free_node_mask: &[bool],
    ) -> Self {
        let re: Vec<f64> = eps_r.iter().map(|e| e.re).collect();
        let refinement = UniformRefinement::new(mesh, &re, interior_edge_mask, free_node_mask);
        // UniformRefinement emits the four children of coarse triangle t
        // at 4t..4t+4.
        let eps_f = (0..refinement.mesh.n_tris())
            .map(|i| eps_r[i / 4])
            .collect();
        Self {
            refinement,
            eps_r: eps_f,
        }
    }

    /// Refine again (`h/4`).
    pub fn refine(&self) -> Self {
        Self::new(
            &self.refinement.mesh,
            &self.eps_r,
            &self.refinement.interior_edge_mask,
            &self.refinement.free_node_mask,
        )
    }

    /// The same refinement with a new per-coarse-triangle `ε` (a dispersive
    /// face at another frequency); `coarse_eps[t]` is copied to the children
    /// of coarse triangle `t`.
    pub fn with_coarse_eps(&mut self, coarse_eps: &[c64]) {
        for (i, e) in self.eps_r.iter_mut().enumerate() {
            *e = coarse_eps[i / 4];
        }
    }

    /// Solve the lossy pencil on the refined face.
    ///
    /// # Errors
    ///
    /// As [`solve_lossy_hybrid_port_modes`].
    pub fn solve(
        &self,
        k0: f64,
        opts: &HybridPortOpts,
    ) -> Result<LossyHybridModeSet, HybridPortError> {
        solve_lossy_hybrid_port_modes(
            &self.refinement.mesh,
            &self.eps_r,
            &self.refinement.interior_edge_mask,
            &self.refinement.free_node_mask,
            k0,
            opts,
        )
    }

    fn prolong_edges_c(&self, v: &[c64]) -> Vec<c64> {
        let re: Vec<f64> = v.iter().map(|z| z.re).collect();
        let im: Vec<f64> = v.iter().map(|z| z.im).collect();
        let (pr, pi) = (
            self.refinement.prolong_edges(&re),
            self.refinement.prolong_edges(&im),
        );
        pr.into_iter()
            .zip(pi)
            .map(|(a, b)| c64::new(a, b))
            .collect()
    }
}

/// Match each coarse lossy mode to its refined counterpart by the
/// unconjugated B-pairing of the exact nested prolongation (the lossy
/// counterpart of [`super::port_mode_accuracy::match_refined_modes`]), one
/// to one: a refined mode is used at most once (greedy on the overlap).
pub fn match_refined_lossy_modes(
    refinement: &LossyRefinement,
    coarse: &[&LossyHybridMode],
    refined: &LossyHybridModeSet,
) -> Vec<Option<(usize, f64)>> {
    let mesh = &refinement.refinement.mesh;
    let re: Vec<f64> = refinement.eps_r.iter().map(|e| e.re).collect();
    let blocks = assemble_hybrid_blocks(mesh, &re).expect("refined blocks assemble");
    let d = discrete_gradient(mesh);
    let pair_vecs: Vec<Vec<c64>> = refined
        .modes
        .iter()
        .map(|m| lossy_pairing_vector(&d, m))
        .collect();
    let mut o = vec![vec![0.0_f64; refined.modes.len()]; coarse.len()];
    for (i, cm) in coarse.iter().enumerate() {
        let p_t = refinement.prolong_edges_c(&cm.e_t);
        let mut m1p = vec![ZERO; p_t.len()];
        rmatvec(blocks.m1.as_ref(), &p_t, &mut m1p);
        for (j, (fm, w)) in refined.modes.iter().zip(&pair_vecs).enumerate() {
            o[i][j] = dot_u(&m1p, w).norm() / (cm.norm.norm() * fm.norm.norm()).sqrt();
        }
    }
    let mut out = vec![None; coarse.len()];
    let mut used_r = vec![false; coarse.len()];
    let mut used_c = vec![false; refined.modes.len()];
    loop {
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, row) in o.iter().enumerate().filter(|(i, _)| !used_r[*i]) {
            for (j, &v) in row.iter().enumerate().filter(|(j, _)| !used_c[*j]) {
                if best.is_none_or(|(_, _, b)| v > b) {
                    best = Some((i, j, v));
                }
            }
        }
        match best {
            Some((i, j, v)) if v >= MATCH_MIN_OVERLAP => {
                used_r[i] = true;
                used_c[j] = true;
                out[i] = Some((j, v));
            }
            _ => break,
        }
    }
    out
}

/// Per-mode accuracy of lossy coarse modes from a refined solve (the
/// Richardson estimate of [`super::port_mode_accuracy`], on the complex `β`;
/// rate `rates[i]` or [`NOMINAL_RATE`]). See [`lossy_alpha_estimate`] for the
/// attenuation.
pub fn lossy_mode_accuracy(
    refinement: &LossyRefinement,
    coarse: &[&LossyHybridMode],
    refined: &LossyHybridModeSet,
    rates: Option<&[f64]>,
) -> Vec<Option<ModeAccuracy>> {
    match_refined_lossy_modes(refinement, coarse, refined)
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            let (j, overlap) = m?;
            let cm = coarse[i];
            let fm = &refined.modes[j];
            let rel_change = (cm.beta - fm.beta).norm() / fm.beta.norm();
            let rate = rates.map_or(NOMINAL_RATE, |r| r[i]);
            Some(ModeAccuracy {
                beta: cm.beta,
                beta_refined: fm.beta,
                match_overlap: overlap,
                rel_change,
                rate,
                estimate: rel_change / (1.0 - 2f64.powf(-rate)),
                ez_energy_fraction: 1.0 - cm.transverse_fraction,
            })
        })
        .collect()
}

/// Estimated relative error of the coarse attenuation `α = −Im β` from a
/// [`ModeAccuracy`]: `|α_h − α_{h/2}| / α_{h/2} / (1 − 2^{−p})`. `None` when
/// the refined `α` is zero (a lossless mode).
pub fn lossy_alpha_estimate(acc: &ModeAccuracy) -> Option<f64> {
    let (a_h, a_h2) = (-acc.beta.im, -acc.beta_refined.im);
    if a_h2 == 0.0 {
        return None;
    }
    Some((a_h - a_h2).abs() / a_h2.abs() / (1.0 - 2f64.powf(-acc.rate)))
}

#[cfg(test)]
mod tests {
    use super::super::port_modes::{HybridPecMasks, assemble_hybrid_pencil, discrete_gradient_p2};
    use super::*;

    /// Issue #828 regression: the complex shift-invert Arnoldi returns the
    /// same spectrum, scaled, for the pencil `(s·A, B)` at `s = 1`, `1e13`
    /// and `1e-6` (lossy diagonal `A`). With the old absolute breakdown
    /// `h_{j+1,j} < 1e-12`, the `1e13` run stopped after one step.
    #[test]
    fn complex_arnoldi_spectrum_is_mesh_unit_invariant() {
        let n = 12;
        let run = |s: f64| -> Vec<c64> {
            let a = SparseColMat::<usize, c64>::try_new_from_triplets(
                n,
                n,
                &(0..n)
                    .map(|i| {
                        Triplet::new(i, i, c64::new(s * (1.0 + i as f64), -0.01 * s * i as f64))
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let b = SparseColMat::<usize, c64>::try_new_from_triplets(
                n,
                n,
                &(0..n)
                    .map(|i| Triplet::new(i, i, c64::new(1.0, 0.0)))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut mu: Vec<c64> = shift_invert_arnoldi_complex(
                a.as_ref(),
                b.as_ref(),
                c64::new(5.5 * s, 0.0),
                n,
                None,
                None,
            )
            .unwrap()
            .iter()
            .map(|r| r.mu / s)
            .collect();
            mu.sort_by(|x, y| x.re.total_cmp(&y.re));
            mu
        };
        let reference = run(1.0);
        assert_eq!(reference.len(), n);
        for s in [1e13, 1e-6] {
            let got = run(s);
            assert_eq!(got.len(), n, "s = {s:e}: {got:?}");
            for (a, b) in got.iter().zip(&reference) {
                assert!((a - b).norm() < 1e-10 * b.norm(), "s = {s:e}: {a} vs {b}");
            }
        }
    }

    // -----------------------------------------------------------------------
    // The p=2 face pencil (#1905)
    // -----------------------------------------------------------------------

    /// A structured rectangle with jittered interior nodes, so the p=2
    /// identities are not artifacts of symmetry (the `port_modes` fixture).
    fn jittered_mesh() -> TriMesh {
        let mut mesh = super::super::waveguide::rect_tri_mesh(5, 4, 2.0, 1.0);
        for (i, p) in mesh.nodes.iter_mut().enumerate() {
            let on_wall = p[0] < 1e-12
                || (p[0] - 2.0).abs() < 1e-12
                || p[1] < 1e-12
                || (p[1] - 1.0).abs() < 1e-12;
            if !on_wall {
                p[0] += 0.03 * ((i as f64) * 1.7).sin();
                p[1] += 0.02 * ((i as f64) * 2.3).cos();
            }
        }
        mesh
    }

    /// Piecewise `ε = ε′ − jε″` per triangle: `ε′ ∈ {1, 2, 3}`, `ε″` varies
    /// and vanishes on every fifth triangle (the skipped-triangle branch).
    fn lossy_eps(mesh: &TriMesh) -> Vec<c64> {
        (0..mesh.n_tris())
            .map(|t| c64::new(1.0 + (t % 3) as f64, -0.01 * (t % 5) as f64))
            .collect()
    }

    fn dense_c(m: SparseColMatRef<'_, usize, c64>) -> Vec<Vec<c64>> {
        let mut out = vec![vec![ZERO; m.ncols()]; m.nrows()];
        let (cp, ri, v) = (m.col_ptr(), m.row_idx(), m.val());
        for j in 0..m.ncols() {
            for p in cp[j]..cp[j + 1] {
                out[ri[p]][j] += v[p];
            }
        }
        out
    }

    fn dense_r(m: SparseColMatRef<'_, usize, f64>) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; m.ncols()]; m.nrows()];
        let (cp, ri, v) = (m.col_ptr(), m.row_idx(), m.val());
        for j in 0..m.ncols() {
            for p in cp[j]..cp[j + 1] {
                out[ri[p]][j] += v[p];
            }
        }
        out
    }

    fn dense_rc(m: SparseColMatRef<'_, usize, f64>) -> Vec<Vec<c64>> {
        dense_r(m)
            .into_iter()
            .map(|row| row.into_iter().map(|v| c64::new(v, 0.0)).collect())
            .collect()
    }

    /// Unconjugated `xᵀ M x` for a real CSC matrix and a complex vector.
    fn quad_r(m: SparseColMatRef<'_, usize, f64>, x: &[c64]) -> c64 {
        let mut y = vec![ZERO; m.nrows()];
        rmatvec(m, x, &mut y);
        dot_u(x, &y)
    }

    /// Issue #1905: with `Im ε = 0` the p=2 complex pencil **is** the real p=2
    /// pencil — the same free DOFs and bit-identical real parts, no imaginary
    /// part — coupled or not.
    #[test]
    fn p2_pencil_real_parts_are_the_real_pencil() {
        let mesh = jittered_mesh();
        let eps: Vec<c64> = (0..mesh.n_tris())
            .map(|t| c64::new(1.0 + (t % 3) as f64, 0.0))
            .collect();
        let eps_re: Vec<f64> = eps.iter().map(|e| e.re).collect();
        let m2 = HybridPecMasks::from_mesh(&mesh, None).p2_masks(&mesh);
        let k0 = 1.7;
        for couple in [true, false] {
            let cx = assemble_lossy_hybrid_pencil_p2(
                &mesh,
                &eps,
                &m2.interior_dof_mask,
                &m2.free_node_mask,
                k0,
                couple,
            )
            .unwrap();
            let blocks = assemble_hybrid_blocks_p2(&mesh, &eps_re).unwrap();
            let re = assemble_hybrid_pencil(
                &blocks,
                &m2.interior_dof_mask,
                &m2.free_node_mask,
                k0,
                3.0,
                couple,
            )
            .unwrap();
            assert_eq!(cx.free, re.free);
            assert_eq!(cx.n_free_t, re.n_free_t);
            assert_eq!(cx.layout, re.layout);
            assert_eq!(cx.layout.n_t, n_dof_2d_nedelec2(&mesh));
            assert_eq!(cx.layout.n_z, n_dof_2d_p2_lagrange(&mesh));
            for (cx, re, what) in [(&cx.a, &re.a, "A"), (&cx.b, &re.b, "B")] {
                assert_eq!(cx.col_ptr(), re.col_ptr(), "{what}: column pointers");
                assert_eq!(cx.row_idx(), re.row_idx(), "{what}: row indices");
                for (c, r) in cx.val().iter().zip(re.val()) {
                    assert_eq!((c.re, c.im), (*r, 0.0), "{what}: entry differs");
                }
            }
            assert_eq!(
                dense_r(cx.energy.as_ref()),
                dense_r(re.energy.as_ref()),
                "energy metric"
            );
        }
    }

    /// Issue #1905: the p=2 pencil of `ε = ε′ − jε″` splits as
    /// `A(ε) = A(ε′) − j k₀² M_ε″`, and `B(ε) = B(ε′) − j k₀² T_ε″` on its
    /// longitudinal block, with `M_ε″`, `T_ε″` the p=2 masses the **real**
    /// assembler builds at the weights `ε″` — an assembly path independent
    /// of the per-triangle scatter under test.
    #[test]
    fn p2_pencil_imaginary_parts_are_the_eps_second_masses() {
        let mesh = jittered_mesh();
        let eps = lossy_eps(&mesh);
        let (eps_re, eps_im): (Vec<f64>, Vec<f64>) = eps
            .iter()
            .map(|e| (e.re, e.im))
            .collect::<Vec<_>>()
            .into_iter()
            .unzip();
        let m2 = HybridPecMasks::from_mesh(&mesh, None).p2_masks(&mesh);
        let (k0, eps_max) = (2.3, 3.0);
        let k0_sq = k0 * k0;
        let cx = assemble_lossy_hybrid_pencil_p2(
            &mesh,
            &eps,
            &m2.interior_dof_mask,
            &m2.free_node_mask,
            k0,
            true,
        )
        .unwrap();
        let real_pencil = |w: &[f64]| {
            assemble_hybrid_pencil(
                &assemble_hybrid_blocks_p2(&mesh, w).unwrap(),
                &m2.interior_dof_mask,
                &m2.free_node_mask,
                k0,
                eps_max,
                true,
            )
            .unwrap()
        };
        let im_blocks = assemble_hybrid_blocks_p2(&mesh, &eps_im).unwrap();
        assert!(
            eps_im.contains(&0.0) && eps_im.iter().any(|&e| e != 0.0),
            "the fixture exercises the skipped and the lossy triangle"
        );

        let n_t = cx.layout.n_t;
        let mut want_a = dense_rc(real_pencil(&eps_re).a.as_ref());
        let mut want_b = dense_rc(real_pencil(&eps_re).b.as_ref());
        let (m_im, t_im) = (
            dense_r(im_blocks.m_eps.as_ref()),
            dense_r(im_blocks.t_eps.as_ref()),
        );
        let mut touched = (0usize, 0usize);
        for (r, &fr) in cx.free.iter().enumerate() {
            for (c, &fc) in cx.free.iter().enumerate() {
                if fr < n_t && fc < n_t {
                    want_a[r][c] += c64::new(0.0, -k0_sq * m_im[fr][fc]);
                    touched.0 += 1;
                }
                if fr >= n_t && fc >= n_t {
                    want_b[r][c] += c64::new(0.0, -k0_sq * t_im[fr - n_t][fc - n_t]);
                    touched.1 += 1;
                }
            }
        }
        assert!(touched.0 > 0 && touched.1 > 0);
        for (name, got, want) in [
            ("A", dense_c(cx.a.as_ref()), want_a),
            ("B", dense_c(cx.b.as_ref()), want_b),
        ] {
            let scale = want
                .iter()
                .flatten()
                .fold(0.0_f64, |s, z| s.max(z.norm()))
                .max(f64::MIN_POSITIVE);
            let worst = got
                .iter()
                .flatten()
                .zip(want.iter().flatten())
                .map(|(g, w)| (g - w).norm() / scale)
                .fold(0.0_f64, f64::max);
            println!("p=2 {name} vs real pencil at ε′ plus ε″ masses: worst {worst:.2e}");
            assert!(worst <= 1e-13, "{name}: {worst:e}");
        }
    }

    /// A synthetic mode with smooth, non-trivial fields on an `(n_t, n_z)`
    /// layout (the shift is algebraic in the fields; no solve is needed).
    fn synthetic_mode(n_t: usize, n_z: usize) -> LossyHybridMode {
        LossyHybridMode {
            beta_sq: c64::new(3.1, -0.05),
            beta: c64::new(1.76, -0.014),
            e_t: (0..n_t)
                .map(|i| c64::new(((i + 1) as f64 * 0.37).sin(), ((i + 1) as f64 * 0.11).cos()))
                .collect(),
            e_z: (0..n_z)
                .map(|i| c64::new(((i + 1) as f64 * 0.23).cos(), ((i + 1) as f64 * 0.07).sin()))
                .collect(),
            norm: c64::new(0.7, -0.2),
            conditioning: 1.0,
            residual: 0.0,
            residual_floor: 0.0,
            transverse_fraction: 0.8,
        }
    }

    /// Issue #1905: the first-order shift is the mass derivative of the
    /// pencil on both layouts. For `δε = −j tan δ ε′`,
    /// `δβ² · xᵀBx = k₀² (ẽ_tᵀ M_δε ẽ_t + β² ẽ_zᵀ T_δε ẽ_z)`, with `M_δε`,
    /// `T_δε` read off the **full-mesh** blocks (independent of the
    /// per-triangle scatter under test).
    #[test]
    fn first_order_shift_is_the_mass_derivative_on_both_layouts() {
        let mesh = jittered_mesh();
        let eps = lossy_eps(&mesh);
        let (tan_d, k0) = (0.02, 2.3);
        let delta: Vec<c64> = eps.iter().map(|e| c64::new(0.0, -e.re * tan_d)).collect();
        let eps_re: Vec<f64> = eps.iter().map(|e| e.re).collect();

        let b1 = assemble_hybrid_blocks(&mesh, &eps_re).unwrap();
        let m1 = synthetic_mode(mesh.edges().len(), mesh.n_nodes());
        let q_t = quad_r(b1.m_eps.as_ref(), &m1.e_t);
        let q_z = quad_r(b1.t_eps.as_ref(), &m1.e_z);
        let want = c64::new(0.0, -tan_d) * (q_t + m1.beta_sq * q_z) * (k0 * k0) / m1.norm;
        let got = first_order_beta_sq_shift(&mesh, &m1, &delta, k0);
        assert!(
            (got - want).norm() <= 1e-13 * want.norm(),
            "p=1: {got} vs {want}"
        );

        let b2 = assemble_hybrid_blocks_p2(&mesh, &eps_re).unwrap();
        let m2 = synthetic_mode(n_dof_2d_nedelec2(&mesh), n_dof_2d_p2_lagrange(&mesh));
        let q_t = quad_r(b2.m_eps.as_ref(), &m2.e_t);
        let q_z = quad_r(b2.t_eps.as_ref(), &m2.e_z);
        let want = c64::new(0.0, -tan_d) * (q_t + m2.beta_sq * q_z) * (k0 * k0) / m2.norm;
        let got = first_order_beta_sq_shift_p2(&mesh, &m2, &delta, k0);
        assert!(
            (got - want).norm() <= 1e-13 * want.norm(),
            "p=2: {got} vs {want}"
        );
    }

    /// Issue #1905: with two layouts in one module, each helper refuses a
    /// mode of the other order instead of reading its arrays at the wrong
    /// places (a p=2 mode's longer `e_t` indexed by edge would not panic).
    #[test]
    fn lossy_helpers_refuse_a_mode_of_the_other_order() {
        let mesh = jittered_mesh();
        let (n_t1, n_z1) = (mesh.edges().len(), mesh.n_nodes());
        let (n_t2, n_z2) = (n_dof_2d_nedelec2(&mesh), n_dof_2d_p2_lagrange(&mesh));
        let (p1, p2) = (synthetic_mode(n_t1, n_z1), synthetic_mode(n_t2, n_z2));
        let delta = vec![c64::new(0.0, -0.01); mesh.n_tris()];
        let (d1, d2) = (discrete_gradient(&mesh), discrete_gradient_p2(&mesh));
        let k0 = 2.3;

        // Each helper accepts the order it was written for ...
        let _ = first_order_beta_sq_shift(&mesh, &p1, &delta, k0);
        let _ = first_order_beta_sq_shift_p2(&mesh, &p2, &delta, k0);
        let _ = lossy_pairing_vector(&d1, &p1);
        let _ = lossy_pairing_vector(&d2, &p2);
        // ... and refuses the other one.
        let refuses = |what: &str, f: &dyn Fn()| {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(),
                "{what} must refuse a mode of the other order"
            );
        };
        refuses("first_order_beta_sq_shift", &|| {
            first_order_beta_sq_shift(&mesh, &p2, &delta, k0);
        });
        refuses("first_order_beta_sq_shift_p2", &|| {
            first_order_beta_sq_shift_p2(&mesh, &p1, &delta, k0);
        });
        refuses("lossy_pairing_vector (p=2 mode, p=1 gradient)", &|| {
            lossy_pairing_vector(&d1, &p2);
        });
        refuses("lossy_pairing_vector (p=1 mode, p=2 gradient)", &|| {
            lossy_pairing_vector(&d2, &p1);
        });
    }
}
