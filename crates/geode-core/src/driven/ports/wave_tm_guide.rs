//! Two **opt-in** computations on the guide section of a p=2 wave port
//! (issue #955). Nothing in the crate or the CLI calls either, and the
//! interim margin law ([`tm_guard_margin`](super::tm_guard_margin), issue
//! #905) stays the default.
//!
//! - The **share-free** TM cutoff (option 3) and the guard it supports: an
//!   **honest negative**. Measured, it does not recover single-mode band
//!   safely ([`share_free_tm_cutoff`],
//!   [`PortFaceProjection::guide_tm_guard`]).
//! - The **guide-section diagnostic** (option 1): the lowest TM-like mode
//!   of the PEC-closed guide section, solved at two depths, on guides
//!   whose whole extent lies within the section reach
//!   ([`PortFaceProjection::guide_section_tm_diagnostic`]). It informs a
//!   warning: it rejects no solve and certifies no frequency band.
//!
//! # The share-free cutoff: the quantity
//!
//! [`share_free_tm_cutoff`] computes, on a guide section closed with PEC on
//! its whole boundary,
//!
//! ```text
//!   k_TM,h² = min ‖curl u‖² / ‖u·n‖²   over the discretely divergence-free
//!                                       p=2 fields u (Gᵀ M u = 0),
//! ```
//!
//! with `n` the port normal. In the continuum it is the guide's TM cutoff
//! `k_c²` at any section depth: the `β = 0` TM field attains it, and on a
//! convex section `‖curl u‖² ≥ ‖∇u‖² ≥ ‖∇_t u_n‖² ≥ k_c²‖u_n‖²` for every
//! divergence-free `u` with no tangential trace. On a structured `2 × 1`
//! guide it is TM₁₁ = 3.5124 to 0.03 %.
//!
//! **Closure at the cut: PEC**, as in option 1. The `β = 0` TM field is
//! normal to a cap, so a PEC cap admits it. A natural (free) cap does not
//! work with this constraint: orthogonality to the gradients of scalars
//! that are free on the cap imposes `u·n = 0` there, which removes that
//! field and raises the minimum.
//!
//! # What it proves, and why that is weak near the cutoff
//!
//! Every discrete resonance `(k, u)` of the section with `k > 0` is
//! `M`-orthogonal to the gradients, so it is admissible, and its quotient is
//! `k²/s` with `s = ‖u·n‖²/‖u‖²` its exact axial share. Hence
//!
//! ```text
//!   s ≤ (k / k_TM,h)²   for every resonance of the section.
//! ```
//!
//! The cutoff bounds the **share** of a mode, not its frequency. A mode at
//! `0.95·k_TM,h` may carry up to 90 % of its energy in `E·n`. A mode with
//! share at least `s₀` lies at or above `√s₀·k_TM,h`, and no higher bound
//! on its frequency follows. The tests check the bound on every row of the
//! measurement table where the section is the whole box (worst ratio 1.000,
//! reached by a pure TM mode) and on every resolved mode of the `3 × 1`
//! fixture.
//!
//! # Measured (`tests/wave_port_p2.rs`, Gmsh 4.15.2, the release build)
//!
//! The reference is the box's lowest p=2 mode whose **exact** `E_z` share
//! (volume-integrated) is at least 0.4 (issue #1041). Both tables are in
//! `benchmarks/tm_guard_955/`. They were regenerated on the release build
//! by issue #1916, which supersedes the numbers of the 4.15.2 development
//! build (`4.15.2-git`). `tm_guard_p2_measurement_table` also includes
//! representative circular (`reference/gmsh/guide_cyl.geo`) and
//! single-ridge (`reference/gmsh/guide_ridge.geo`) Gmsh rows (issue #891);
//! other non-rectangular sections are outside the measured set.
//!
//! - **The cutoff used directly is unsafe.** As `0.98·min(k_TM,h, k_face)`
//!   (the margin of option 1) it is at or above the reference on 206 of the
//!   815 rows of `tm_guard_p2_measurement_table` (worst 23.21 % above,
//!   `gmsh 3×1×4.25`, `lc` 0.9), and on 173 of the 216 long guides of
//!   `tm_guard_p2_long_guide_table` (26 modes within reach, 109 straddling
//!   the cut, 38 beyond it). The reference modes it misses on the 815-row
//!   table carry 0.43 to 0.95 of their energy in `E_z`, and the bound above
//!   lets a mode of share 0.43 sit up to 34 % below the cutoff. The lowest
//!   reference there is at `0.795·k_TM,h`.
//! - **The floor `√0.4·k_TM,h` holds on the measurement table, misses two
//!   long guides, and loses band.** It is below the reference on every row
//!   of the 815-row table, including the three rows where the interim law
//!   fails (`3 × 1`, `lc` 0.9, 3.65 to 4.3 deep), but above the box's
//!   TM-like mode on 2 of the 216 long guides (`2×1×11.75` and `3×1×11.5`
//!   at `lc` 0.9, by 166.7 % and 14.7 %), both beyond the reach. It is
//!   below the interim guard on all 130 rows with `k_c·h_n` in `[1.41, 2.5]`
//!   (median margin below the face 36.7 % against 21.3 %). On the guides of
//!   the issue's band table it gives up
//!   58.0 % of the single-mode band on the `2 × 1` guide with `h_n = b`
//!   (interim 45.4 %), 74.2 % on the `1.5 × 1` fixture at `lc` 0.92
//!   (interim 64.1 %), and 6.8 % on the `3 × 1` fixture (interim none).
//!
//! The floor is a theorem only for the exact share and for the modes of the
//! section. On a long guide the box has modes the section does not, so the
//! floor's safety on the long-guide table is measured, not proved: on the
//! two rows it misses, the mode lies entirely beyond the reach (none of its
//! `E_z` energy within it).
//!
//! Before issue #1041 the tables classified by a share sampled at five
//! points per tet without volume weights, which reads modes both above and
//! below their exact share. On the release build, with both classifiers
//! from the same eigensolves, the 815-row table changes little: the
//! reference moves up on 1 row (`coarse face over 4 layers, 2×1, face 32×1,
//! over 0.999`), down on none, and every guard misses the same rows. On
//! the long guides the sampled share both hides and adds misses. It reads a
//! lower mode of exact share 0.42 to 0.68 at 0.07 to 0.38 on 8 `1.5 × 1`
//! boxes, so option 1 (which selects its own section mode by the sampled
//! share) misses 18 rows by the exact share and 11 by the sampled one; the
//! one row only the sampled share misses is `2×1×9.75` at `lc` 0.7`. The
//! interim law fails on 3 rows by the exact share and 4 by the sampled one,
//! which adds `3×1×10`. The floor misses the same 2 rows by either.
//!
//! # The share-free guard
//!
//! [`PortFaceProjection::guide_tm_guard`] solves the section at
//! [`PortFaceProjection::guide_axial_spacing`]'s window (`reach`) and at
//! [`TM_GUIDE_SHALLOW_FRACTION`] of it, takes `k_c = min(k_deep, k_shallow)`
//! and returns the floor `√`[`TM_LIKE_AXIAL_SHARE`]` · k_c` as
//! [`GuideTmGuard::guard_k_c`], with the cutoff itself in
//! [`TmCutoffSource::ShareFree3d`]. The two depths agree to a median 0.20 %
//! on the 815-row table (second-largest spread 10.7 %, maximum 23.9 % on `gmsh 3×1×4.25` at
//! `lc` 0.9, one of the three rows where the interim law fails).
//!
//! Wherever the computation does not apply, the guard is the interim
//! [`TmCutoffEstimate::guard_k_c`] and [`TmCutoffSource::MarginLaw`] says
//! why ([`TmMarginLawReason`]): a p=1 estimate (p=1 is untouched, bit for
//! bit), an open rim, no finite face cutoff, an empty section, or a failed
//! solve.
//!
//! It **enforces nothing**: it returns a value, like the interim guard.
//! Under the operator's rule (never block a reasonable mesh) a caller that
//! warns on it should warn, not reject. It costs a sparse LU of the
//! section's saddle-point matrix and a few dozen Lanczos steps, twice per
//! port: once per port per run, outside the frequency loop. The section is
//! solved empty (geometric `k`, like the face estimate); scale by
//! `1/√(Re ε_n·μ_t)` for a filled guide.
//!
//! # The guide-section diagnostic (option 1)
//!
//! [`PortFaceProjection::guide_section_tm_diagnostic`] measures what the
//! 815-row table measures instead of bounding it. It takes the guide
//! section ([`PortFaceProjection::guide_section`]), closes it with PEC on
//! its whole boundary, solves the p=2 cavity problem
//! ([`guide_section_tm_cutoff`]) and keeps the lowest mode whose sampled
//! `|E·n|²` share is at least [`TM_LIKE_AXIAL_SHARE`], with `n` the port's
//! own normal. PEC is the closure that leaves the cutoff alone: the
//! `β = 0` TM field is normal to a cap, so it has no tangential component
//! there.
//!
//! **Two depths.** An unstructured section is cut along a jagged surface,
//! and a closed box has resonances of its own depth, so the section is
//! solved at the window depth `reach` clipped to the guide and at
//! [`TM_GUIDE_SHALLOW_FRACTION`] of it. The estimate is
//! `(1 − δ_c)·min(k_deep, k_shallow, k_face)` with `δ_c` =
//! [`TM_SECTION_MARGIN`]: never above the face estimate `k_face`, whose
//! own modal problem carries the TM mode from `k_face` on. Depths more
//! than [`TM_SECTION_MARGIN`] apart are not reported
//! ([`SectionTmFallback::DepthSensitive`]).
//!
//! **Eligibility: the guide within reach.** The section is the whole guide
//! only when every tet over the port face lies within `reach` of the port
//! plane ([`super::GuideScan::far_extent`] `≤ reach`), and only then is
//! the estimate computed. A longer guide falls back to the margin law with
//! [`SectionTmFallback::GuideBeyondReach`] and solves nothing. The reason
//! is measured (below): on a guide longer than the section the PEC cut
//! itself creates the failure, and the depth test does not detect it.
//!
//! **Measured** (`tests/wave_port_p2.rs`, Gmsh 4.15.2,
//! `benchmarks/tm_guard_955/measurement_table.toml`). The 815 rows of
//! `tm_guard_p2_measurement_table` are all boxes shorter than the reach,
//! so all eligible. There the estimate is below the box's lowest p=2
//! TM-like mode (exact `E_z` share at least 0.4, issue #1041) on every
//! row: tightest 2.00 points, median margin below the face 3.91 % against
//! 21.34 % for the interim guard (the estimate on the 718 rows where it is
//! computed, the interim guard on the 97 depth-sensitive rows). Where the
//! depths agree it recovers band the interim law gives up: on the `2 × 1`
//! guide with `h_n = b` none is lost (interim 45.4 %), and none on the
//! `3 × 1` fixture. The two `1.5 × 1` fixtures are depth-sensitive and
//! keep the interim guard (64.1 % and 57.2 % lost, as under the interim
//! law).
//!
//! **What it misses, and why it is eligible-only**
//! (`benchmarks/tm_guard_955/long_guide_table.toml`). Reproduced **without**
//! the eligibility rule on the 216 long coarse Gmsh guides of
//! `tm_guard_p2_long_guide_table` (5.5 to 12 deep, against a reach of 5.0
//! to 5.7), the same estimate is at or above the whole box's lowest p=2
//! TM-like mode on **18 rows** on the Gmsh 4.15.2 release build. On 6 the
//! mode straddles the cut and on 12 it lies beyond it (worst 301.4 % above,
//! `2×1×11.75` at `lc` 0.9). The TE₁₀ excitation study used the
//! 4.15.2-git meshes (issue #1032, `excitation_table.toml`). A PEC-capped section of a
//! longer guide does not contain the modes beyond or across the cut, and
//! its cap raises the ones it does contain, so the two depths can agree on
//! a value the guide does not have. All 18 rows lie beyond the reach, so
//! eligibility keeps them out, and the long-guide table asserts that it
//! does; 2 of its 216 rows are eligible. The interim law fails on 3 of the
//! same guides, all beyond the reach as well.
//!
//! **It is not a bound.** The evidence is a table of rectangular boxes
//! with PEC walls, shorter than the reach, meshed by Gmsh 4.15.2 or
//! structured; the classifier is a sampled share; and nothing here
//! detects a section that is not convex or not closed by conductors. A
//! diagnostic result can inform a warning. It must not reject a solve,
//! and it certifies no frequency band: the margin law
//! ([`TmCutoffEstimate::guard_k_c`]) is the value to enforce where a
//! caller enforces one.
//!
//! **Cost.** A p=2 eigensolve of the section, twice, per port: once per
//! run, outside the frequency loop. The section is solved empty
//! (geometric `k`, like the face estimate); scale by `1/√(Re ε_n·μ_t)`
//! for a filled guide.

use burn::tensor::backend::Backend;
use faer::Mat;
use faer::c64;
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};

use super::wave_face::{PortFaceProjection, TmCutoffEstimate, guide_far_extent};
use crate::assembly::hcurl_space::HcurlSpace;
use crate::driven::solve::DrivenMaterials;
use crate::eigen::hcurl_null::GradientNullSpace;
use crate::eigen::pec_cavity::{
    PecCavityError, PecCavityMaterials, PecCavitySettings, assemble_eigen_operator_p2,
    solve_pec_cavity_modes_on_space,
};
use crate::elements::ElementOrder;
use crate::mesh::TetMesh;

/// The shallower of the two section depths, as a fraction of the deeper
/// one ([`PortFaceProjection::guide_tm_guard`]).
pub const TM_GUIDE_SHALLOW_FRACTION: f64 = 2.0 / 3.0;

/// Lanczos steps [`share_free_tm_cutoff`] takes at most.
const MAX_LANCZOS_STEPS: usize = 240;

/// Relative residual `‖T x − μ x‖_K / μ` at which the largest Ritz pair of
/// [`share_free_tm_cutoff`] counts as converged.
const LANCZOS_TOL: f64 = 1e-9;

/// The share-free TM cutoff of one PEC-closed guide section
/// ([`share_free_tm_cutoff`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShareFreeCutoff {
    /// `k_TM,h = (min ‖curl u‖² / ‖u·n‖²)^{1/2}` over the discretely
    /// divergence-free fields of the section (geometric, rad / mesh unit).
    pub k_tm: f64,
    /// The next stationary value of the same quotient (the second-largest
    /// Ritz value), `∞` if the Krylov space found only one.
    pub k_tm_next: f64,
    /// `‖u·n‖² / ‖u‖²` of the minimizer `u`.
    pub axial_share: f64,
    /// `(‖curl u‖² / ‖u‖²)^{1/2}` of the minimizer: its Rayleigh `k`.
    pub k_rayleigh: f64,
    /// Lanczos steps taken.
    pub steps: usize,
    /// Relative residual of the largest Ritz pair.
    pub residual: f64,
    /// Interior (PEC-reduced) H(curl) DOFs of the section.
    pub n_dofs: usize,
    /// Gradient constraints (columns of the discrete gradient).
    pub n_constraints: usize,
}

/// Why [`share_free_tm_cutoff`] could not compute a cutoff.
#[derive(Debug, Clone, PartialEq)]
pub enum ShareFreeError {
    /// The section has no interior DOF, or no tet.
    Empty,
    /// The section's topology admits loop harmonics (curl-free fields that
    /// are not gradients), so `K` is singular on the divergence-free
    /// fields and the quotient is unbounded below.
    LoopHarmonics,
    /// Assembly or factorization failed (the message).
    Solve(String),
    /// The Lanczos iteration did not converge (steps, residual).
    NotConverged {
        /// Steps taken.
        steps: usize,
        /// Relative residual reached.
        residual: f64,
    },
}

impl std::fmt::Display for ShareFreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the guide section has no interior DOF"),
            Self::LoopHarmonics => write!(
                f,
                "the guide section is not simply connected under its PEC closure (loop \
                 harmonics)"
            ),
            Self::Solve(e) => write!(f, "{e}"),
            Self::NotConverged { steps, residual } => write!(
                f,
                "Lanczos did not converge in {steps} steps (residual {residual:.2e})"
            ),
        }
    }
}

/// The share-free TM cutoff of `section`, closed with PEC on its whole
/// boundary, at p=2 (issue #955, option 3):
///
/// ```text
///   k_TM,h² = min ‖curl u‖² / ‖u·n‖²   over u ∈ V_h, Gᵀ M u = 0,
/// ```
///
/// with `V_h` the PEC-reduced p=2 Nédélec space, `G` its discrete gradient
/// (P2 Lagrange, [`GradientNullSpace`]), `M` the mass and `n` the unit
/// `normal`. Solved as the largest eigenvalue `μ = 1/k²` of
/// `M_n x = μ K x` on the divergence-free subspace, by Lanczos in the `K`
/// inner product on the operator `T x = y`,
///
/// ```text
///   [ K     M G ] [y]   [M_n x]
///   [ GᵀM   0   ] [p] = [  0  ],
/// ```
///
/// one sparse LU of the saddle-point matrix.
///
/// # Errors
///
/// [`ShareFreeError`].
pub fn share_free_tm_cutoff<B: Backend>(
    section: &TetMesh,
    normal: [f64; 3],
    device: &B::Device,
) -> Result<ShareFreeCutoff, ShareFreeError> {
    if section.n_tets() == 0 {
        return Err(ShareFreeError::Empty);
    }
    let space = HcurlSpace::build(section, ElementOrder::P2);
    let walls = section.boundary_faces();
    let mask = space
        .pec_interior_mask(section, &[&walls])
        .map_err(|e| ShareFreeError::Solve(e.to_string()))?;
    if !mask.iter().any(|&k| k) {
        return Err(ShareFreeError::Empty);
    }
    let null = GradientNullSpace::build(&space, section, &mask, &[]);
    if null.counts().loop_harmonics_bound > 0 {
        return Err(ShareFreeError::LoopHarmonics);
    }
    let n_t = section.n_tets();
    let one = vec![c64::new(1.0, 0.0); n_t];
    let nn: [[c64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| c64::new(normal[i] * normal[j], 0.0)));
    let eye: [[c64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0))
    });
    let eps_n = vec![nn; n_t];
    let nu = vec![eye; n_t];
    let assemble = |m: DrivenMaterials<'_>| {
        assemble_eigen_operator_p2::<B>(&space, section, m, None, &mask, &[], device)
            .map_err(|e| ShareFreeError::Solve(format!("section assembly: {e}")))
    };
    let iso = assemble(DrivenMaterials::Scalar(&one))?;
    let axial = assemble(DrivenMaterials::MatchedUpml {
        epsilon_tensor: &eps_n,
        nu_tensor: &nu,
    })?;
    let n = iso.n_interior();
    // CSR-ish triplet views (the two operators share the interior pattern).
    let k_tr: Vec<(usize, usize, f64)> = iso
        .rows()
        .iter()
        .zip(iso.cols())
        .zip(iso.k_vals())
        .map(|((&r, &c), v)| (r, c, v.re))
        .collect();
    let m_tr: Vec<(usize, usize, f64)> = iso
        .rows()
        .iter()
        .zip(iso.cols())
        .zip(iso.m_vals())
        .map(|((&r, &c), v)| (r, c, v.re))
        .collect();
    let mn_tr: Vec<(usize, usize, f64)> = axial
        .rows()
        .iter()
        .zip(axial.cols())
        .zip(axial.m_vals())
        .map(|((&r, &c), v)| (r, c, v.re))
        .collect();
    let spmv = |tr: &[(usize, usize, f64)], x: &[f64]| {
        let mut y = vec![0.0; n];
        for &(r, c, v) in tr {
            y[r] += v * x[c];
        }
        y
    };

    // B = M G (n × m), column by column through M's rows.
    let m = null.dim();
    let mut m_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for &(r, c, v) in &m_tr {
        m_rows[c].push((r, v)); // M symmetric: column c of M.
    }
    let mut b_tr: Vec<(usize, usize, f64)> = Vec::new();
    let mut acc: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    for j in 0..m {
        acc.clear();
        for &(r, g) in null.column(j) {
            for &(i, v) in &m_rows[r] {
                *acc.entry(i).or_insert(0.0) += v * g;
            }
        }
        b_tr.extend(acc.iter().map(|(&i, &v)| (i, j, v)));
    }
    // Balance the blocks so the LU pivots see comparable magnitudes; the
    // scale only rescales the multiplier `p`.
    let k_max = k_tr.iter().fold(0.0_f64, |a, t| a.max(t.2.abs()));
    let b_max = b_tr.iter().fold(0.0_f64, |a, t| a.max(t.2.abs()));
    let s = if b_max > 0.0 { k_max / b_max } else { 1.0 };
    let mut kkt: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(k_tr.len() + 2 * b_tr.len());
    kkt.extend(k_tr.iter().map(|&(r, c, v)| Triplet::new(r, c, v)));
    for &(i, j, v) in &b_tr {
        kkt.push(Triplet::new(i, n + j, s * v));
        kkt.push(Triplet::new(n + j, i, s * v));
    }
    let a = SparseColMat::<usize, f64>::try_new_from_triplets(n + m, n + m, &kkt)
        .map_err(|e| ShareFreeError::Solve(format!("saddle-point assembly: {e:?}")))?;
    let lu = a
        .as_ref()
        .sp_lu()
        .map_err(|e| ShareFreeError::Solve(format!("saddle-point LU: {e:?}")))?;
    let apply_t = |x: &[f64]| -> Vec<f64> {
        let rhs = spmv(&mn_tr, x);
        let mut b = Mat::<f64>::from_fn(n + m, 1, |i, _| if i < n { rhs[i] } else { 0.0 });
        lu.solve_in_place(b.as_mut());
        (0..n).map(|i| b[(i, 0)]).collect()
    };
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();

    // Lanczos in the K inner product, full reorthogonalization. T is
    // K-self-adjoint and positive semidefinite on the divergence-free
    // fields, and every T x is divergence-free.
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let r0: Vec<f64> = (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let mut q = apply_t(&r0);
    let mut kq = spmv(&k_tr, &q);
    let nrm = dot(&q, &kq).sqrt();
    if !(nrm.is_finite() && nrm > 0.0) {
        return Err(ShareFreeError::Solve(
            "the start vector has no divergence-free component".into(),
        ));
    }
    q.iter_mut().for_each(|v| *v /= nrm);
    kq.iter_mut().for_each(|v| *v /= nrm);
    let mut qs: Vec<Vec<f64>> = vec![q];
    let mut kqs: Vec<Vec<f64>> = vec![kq];
    let (mut alpha, mut beta): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let max_steps = MAX_LANCZOS_STEPS.min(n.saturating_sub(m).max(1));
    let mut last: Option<(f64, f64, f64, Vec<f64>)> = None;
    for j in 0..max_steps {
        let mut w = apply_t(&qs[j]);
        alpha.push(dot(&kqs[j], &w));
        for _ in 0..2 {
            for (qi, kqi) in qs.iter().zip(&kqs) {
                let h = dot(kqi, &w);
                w.iter_mut().zip(qi).for_each(|(wv, qv)| *wv -= h * qv);
            }
        }
        let kw = spmv(&k_tr, &w);
        let b_j = dot(&w, &kw).max(0.0).sqrt();
        let steps = j + 1;
        let check = steps % 5 == 0 || steps == max_steps || b_j <= 1e-14 * alpha[0].abs();
        if check {
            let (mus, s_mat) = crate::eigen::lanczos::tridiag_eigenpairs(&alpha, &beta)
                .map_err(|e| ShareFreeError::Solve(e.to_string()))?;
            let top = mus.len() - 1;
            let mu = mus[top];
            let next = if top > 0 { mus[top - 1] } else { 0.0 };
            let resid = b_j * s_mat[(steps - 1, top)].abs() / mu;
            let s_col: Vec<f64> = (0..steps).map(|i| s_mat[(i, top)]).collect();
            last = Some((mu, next, resid, s_col));
            if resid <= LANCZOS_TOL || b_j <= 1e-14 * alpha[0].abs() {
                break;
            }
        }
        if steps == max_steps {
            break;
        }
        beta.push(b_j);
        let inv = 1.0 / b_j;
        qs.push(w.iter().map(|v| v * inv).collect());
        kqs.push(kw.iter().map(|v| v * inv).collect());
    }
    let (mu, next, resid, s_col) = last.expect("at least one check");
    let steps = s_col.len();
    if resid > 1e-6 {
        return Err(ShareFreeError::NotConverged {
            steps,
            residual: resid,
        });
    }
    // The minimizer u = Q s and its quadratic forms.
    let mut u = vec![0.0; n];
    for (qi, &si) in qs.iter().zip(&s_col) {
        u.iter_mut().zip(qi).for_each(|(uv, qv)| *uv += si * qv);
    }
    let uk = dot(&u, &spmv(&k_tr, &u));
    let um = dot(&u, &spmv(&m_tr, &u));
    let un = dot(&u, &spmv(&mn_tr, &u));
    Ok(ShareFreeCutoff {
        k_tm: (1.0 / mu).sqrt(),
        k_tm_next: if next > 0.0 {
            (1.0 / next).sqrt()
        } else {
            f64::INFINITY
        },
        axial_share: un / um,
        k_rayleigh: (uk / um).sqrt(),
        steps,
        residual: resid,
        n_dofs: n,
        n_constraints: m,
    })
}

/// `|E·n|²` share at and above which a mode counts as TM-like in the
/// measurement tables of issue #905 (`tests/wave_port_p2.rs`). The
/// share-free cutoff does not use it; the guard's floor
/// ([`GuideTmGuard::guard_k_c`]) does: no resonance of the section with at
/// least this exact share lies below `√share·k_TM,h` (module docs).
pub const TM_LIKE_AXIAL_SHARE: f64 = 0.4;

/// Where the TM cutoff of a [`GuideTmGuard`] comes from (issue #955).
#[derive(Debug, Clone, PartialEq)]
pub enum TmCutoffSource {
    /// The share-free cutoff of the PEC-closed guide section
    /// ([`share_free_tm_cutoff`]) at two depths.
    ShareFree3d {
        /// `min(k_deep, k_shallow)` (geometric, rad / mesh unit).
        k_c: f64,
        /// The deeper section's depth (mesh units, either side of the
        /// port plane).
        depth: f64,
        /// The deeper section's cutoff.
        k_deep: f64,
        /// The shallower section's depth.
        depth_shallow: f64,
        /// The shallower section's cutoff (`k_deep` when both depths select
        /// the same tets and one solve served both).
        k_shallow: f64,
        /// `|E·n|²` share of the minimizer at `k_c`.
        axial_share: f64,
    },
    /// The interim margin law ([`tm_guard_margin`](super::tm_guard_margin)),
    /// because the computation does not apply.
    MarginLaw {
        /// Why.
        reason: TmMarginLawReason,
    },
}

/// Why a [`GuideTmGuard`] fell back to the interim margin law.
#[derive(Debug, Clone, PartialEq)]
pub enum TmMarginLawReason {
    /// The estimate guards a p=1 solve: p=1 keeps its law, bit for bit.
    ElementOrderP1,
    /// Part of the face rim is open (not on a conductor wall), so closing
    /// the section's lateral boundary with PEC would model another guide.
    OpenRim,
    /// The face estimate has no finite TM cutoff.
    NoFaceCutoff,
    /// No tet of the mesh lies over the port face.
    EmptySection,
    /// The share-free solve failed.
    Solve(ShareFreeError),
}

/// The TM guard of a p=2 wave port from the share-free cutoff of its guide
/// section ([`PortFaceProjection::guide_tm_guard`], issue #955).
#[derive(Debug, Clone, PartialEq)]
pub struct GuideTmGuard {
    /// Where the cutoff comes from.
    pub source: TmCutoffSource,
    /// The geometric TM cutoff the guard rejects at (rad / mesh unit; scale
    /// by `1/√(Re ε_n·μ_t)` for a filled guide): the floor
    /// `√`[`TM_LIKE_AXIAL_SHARE`]` · k_c` for a share-free source, the
    /// interim guard on a fallback.
    pub guard_k_c: f64,
    /// The interim guard on the same estimate
    /// ([`TmCutoffEstimate::guard_k_c`]), for comparison.
    pub margin_law_guard_k_c: f64,
}

impl GuideTmGuard {
    /// `true` when the guard comes from the share-free cutoff (not the
    /// margin law).
    pub fn is_computed(&self) -> bool {
        matches!(self.source, TmCutoffSource::ShareFree3d { .. })
    }
}

impl PortFaceProjection {
    /// The TM guard of a **p=2** wave port from the share-free cutoff of
    /// its guide section (issue #955, option 3; module docs).
    ///
    /// `estimate` is the face estimate with its axial spacing set
    /// ([`PortFaceProjection::tm_cutoff_estimate_at_order`] at p=2 and
    /// [`TmCutoffEstimate::with_axial_spacing`]); it supplies the interim
    /// guard of the fallbacks and of [`GuideTmGuard::margin_law_guard_k_c`].
    /// `open_rim` is as in
    /// [`PortFaceProjection::lowest_tm_cutoff`]. `reach` is the deeper
    /// section's depth either side of the port plane, as for
    /// [`PortFaceProjection::guide_axial_spacing`]: use
    /// [`super::tm_guard_axial_reach`]. A depth beyond the guide's own
    /// extent over the face is clipped to it.
    ///
    /// For a p=1 estimate this returns the interim guard unchanged
    /// ([`TmMarginLawReason::ElementOrderP1`]) without touching the mesh.
    ///
    /// # Panics
    ///
    /// Panics if `open_rim` is given with a length other than
    /// `self.edges.len()`.
    pub fn guide_tm_guard<B: Backend>(
        &self,
        mesh: &TetMesh,
        estimate: &TmCutoffEstimate,
        open_rim: Option<&[bool]>,
        reach: f64,
        device: &B::Device,
    ) -> GuideTmGuard {
        let interim = estimate.guard_k_c();
        let fallback = |reason| GuideTmGuard {
            source: TmCutoffSource::MarginLaw { reason },
            guard_k_c: interim,
            margin_law_guard_k_c: interim,
        };
        if estimate.element_order != ElementOrder::P2 {
            return fallback(TmMarginLawReason::ElementOrderP1);
        }
        if let Some(o) = open_rim {
            assert_eq!(
                o.len(),
                self.edges.len(),
                "open_rim must be aligned with the port-face edges"
            );
            if o.iter()
                .zip(&self.interior_edge_mask)
                .any(|(&open, &interior)| open && !interior)
            {
                return fallback(TmMarginLawReason::OpenRim);
            }
        }
        let k_face = estimate.k_c();
        if !(k_face.is_finite() && k_face > 0.0) {
            return fallback(TmMarginLawReason::NoFaceCutoff);
        }
        let footprint = self.guide_footprint(mesh);
        if footprint.is_empty() {
            return fallback(TmMarginLawReason::EmptySection);
        }
        let span = footprint.iter().fold(0.0_f64, |m, &(_, _, d)| m.max(d));
        let depth = reach.max(0.0).min(span);
        let depth_shallow = TM_GUIDE_SHALLOW_FRACTION * depth;
        let select = |dmax: f64| -> Vec<usize> {
            footprint
                .iter()
                .filter(|&&(_, _, d)| d <= dmax)
                .map(|&(t, _, _)| t)
                .collect()
        };
        let (deep, shallow) = (select(depth), select(depth_shallow));
        let solve = |tets: &[usize]| {
            share_free_tm_cutoff::<B>(&section_mesh(mesh, tets), self.normal, device)
        };
        let c_deep = match solve(&deep) {
            Ok(c) => c,
            Err(e) => return fallback(TmMarginLawReason::Solve(e)),
        };
        let c_shallow = if shallow == deep {
            c_deep
        } else {
            match solve(&shallow) {
                Ok(c) => c,
                Err(e) => return fallback(TmMarginLawReason::Solve(e)),
            }
        };
        let low = if c_shallow.k_tm < c_deep.k_tm {
            c_shallow
        } else {
            c_deep
        };
        let k_c = low.k_tm;
        GuideTmGuard {
            source: TmCutoffSource::ShareFree3d {
                k_c,
                depth,
                k_deep: c_deep.k_tm,
                depth_shallow,
                k_shallow: c_shallow.k_tm,
                axial_share: low.axial_share,
            },
            guard_k_c: TM_LIKE_AXIAL_SHARE.sqrt() * k_c,
            margin_law_guard_k_c: interim,
        }
    }

    /// The sub-mesh of the guide section within `depth` of the port plane
    /// (either side): the tets of the guide footprint whose nearest point
    /// to the plane is within `depth` (the window of
    /// [`Self::guide_axial_spacing`]). Physical groups are not carried.
    pub fn guide_section(&self, mesh: &TetMesh, depth: f64) -> TetMesh {
        let tets: Vec<usize> = self
            .guide_footprint(mesh)
            .into_iter()
            .filter(|&(_, _, d)| d <= depth)
            .map(|(t, _, _)| t)
            .collect();
        section_mesh(mesh, &tets)
    }
}

/// The sub-mesh of `mesh` made of the tets `tets` (indices into
/// `mesh.tets`, in that order), with its nodes renumbered in ascending
/// original order.
fn section_mesh(mesh: &TetMesh, tets: &[usize]) -> TetMesh {
    let mut used = vec![false; mesh.nodes.len()];
    for &t in tets {
        for &n in &mesh.tets[t] {
            used[n as usize] = true;
        }
    }
    let mut map = vec![u32::MAX; mesh.nodes.len()];
    let mut nodes = Vec::new();
    for (i, &u) in used.iter().enumerate() {
        if u {
            map[i] = nodes.len() as u32;
            nodes.push(mesh.nodes[i]);
        }
    }
    TetMesh {
        nodes,
        tets: tets
            .iter()
            .map(|&t| mesh.tets[t].map(|n| map[n as usize]))
            .collect(),
        physical_groups: Default::default(),
    }
}

// ---------------------------------------------------------------------------
// The guide-section diagnostic (option 1)
// ---------------------------------------------------------------------------

/// Relative margin taken below a guide-section estimate
/// ([`PortFaceProjection::guide_section_tm_diagnostic`]), and the
/// tolerance within which the estimate's two section depths must agree.
///
/// It is not derived. It absorbs what the computation leaves: the
/// eigensolve tolerance and the cut, whose effect on the measured value is
/// what the two-depth test bounds. On the 815-row table the tightest row
/// sits 2.00 points below the box's TM-like mode, and that margin is all
/// of it (the section is the box there, and the estimate is `0.98` times
/// its mode). It is **not** a safety bound: the cut of a longer guide
/// moves the section's mode by far more than 2 % (module docs, "What it
/// misses").
pub const TM_SECTION_MARGIN: f64 = 0.02;

/// Largest number of section modes [`guide_section_tm_cutoff`] asks for
/// before it gives up on finding a TM-like one: 24 at first, doubling
/// (the settings of the measurement tables of issues #905 and #955).
pub const MAX_SECTION_MODES: usize = 96;

/// The barycentric points of every tet at which a section mode's axial
/// share is sampled ([`SectionTmMode::axial_share`]): the centre and four
/// points near the vertices, as in the measurement tables of issue #905.
const SHARE_SAMPLES: [[f64; 4]; 5] = [
    [0.25, 0.25, 0.25, 0.25],
    [0.55, 0.15, 0.15, 0.15],
    [0.15, 0.55, 0.15, 0.15],
    [0.15, 0.15, 0.55, 0.15],
    [0.15, 0.15, 0.15, 0.55],
];

/// The lowest TM-like resonance of a PEC-closed guide section
/// ([`guide_section_tm_cutoff`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionTmMode {
    /// `k` of the mode (geometric, rad / mesh unit).
    pub k: f64,
    /// `|E·n|² / |E|²` of the mode, with `n` the port normal, sampled at
    /// five barycentric points of every tet (the centre and four points
    /// near the vertices): at least [`TM_LIKE_AXIAL_SHARE`].
    pub axial_share: f64,
    /// Modes the solve resolved: 24 (or as many as the section has),
    /// doubling while no TM-like mode is found, up to
    /// [`MAX_SECTION_MODES`].
    pub n_modes: usize,
}

/// The lowest TM-like resonance of `section`, closed with PEC on its whole
/// boundary, at p=2 (issue #955, option 1): of the modes nearest
/// `(0.45·k_ref)²`, the lowest whose `|E·normal|²` share, sampled at five
/// barycentric points of every tet, is at least [`TM_LIKE_AXIAL_SHARE`].
/// `k_ref` is the face estimate of the TM cutoff. The first solve asks for
/// 24 modes (the settings of `tm_guard_p2_measurement_table`), and the
/// request doubles up to [`MAX_SECTION_MODES`] while no TM-like mode is
/// found and the modes still end below `k_ref`. `Ok(None)` when none is
/// found.
///
/// The field is read along `normal`, the port's own normal
/// ([`PortFaceProjection::normal`]), whatever the mesh's orientation.
///
/// # Errors
///
/// The eigensolve's, and a section whose PEC mask cannot be built.
pub fn guide_section_tm_cutoff<B: Backend>(
    section: &TetMesh,
    normal: [f64; 3],
    k_ref: f64,
    device: &B::Device,
) -> Result<Option<SectionTmMode>, PecCavityError> {
    let space = HcurlSpace::build(section, ElementOrder::P2);
    let walls = section.boundary_faces();
    let mask = space
        .pec_interior_mask(section, &[&walls])
        .map_err(|e| PecCavityError::InvalidInput(e.to_string()))?;
    let eps = vec![1.0; section.n_tets()];
    let kept: Vec<usize> = (0..space.n_dofs()).filter(|&d| mask[d]).collect();
    let mut n_modes = 24;
    let mut exhausted = false;
    loop {
        let mut settings = PecCavitySettings::new((0.45 * k_ref).powi(2), n_modes);
        settings.max_iters = 480.max(5 * n_modes);
        let modes = match solve_pec_cavity_modes_on_space::<B>(
            &space,
            section,
            &PecCavityMaterials::Isotropic(&eps),
            &mask,
            &[],
            &settings,
            device,
        ) {
            Ok(m) => m.modes.modes,
            Err(PecCavityError::TooFewModes { found, .. }) if found > 0 && found < n_modes => {
                exhausted = true;
                n_modes = found;
                continue;
            }
            Err(e) => return Err(e),
        };
        let mut shares: Vec<(f64, f64)> = modes
            .iter()
            .map(|m| {
                let mut x = vec![c64::new(0.0, 0.0); space.n_dofs()];
                for (i, &d) in kept.iter().enumerate() {
                    x[d] = c64::new(m.vector[i], 0.0);
                }
                let (mut axial, mut all) = (0.0, 0.0);
                for t in 0..section.n_tets() {
                    for bary in SHARE_SAMPLES {
                        let e = space.field_at(section, t, bary, &x);
                        let en = e[0] * normal[0] + e[1] * normal[1] + e[2] * normal[2];
                        axial += en.norm_sqr();
                        all += e[0].norm_sqr() + e[1].norm_sqr() + e[2].norm_sqr();
                    }
                }
                (m.k0, axial / all)
            })
            .collect();
        shares.sort_by(|p, q| p.0.total_cmp(&q.0));
        if let Some(&(k, axial_share)) = shares.iter().find(|m| m.1 >= TM_LIKE_AXIAL_SHARE) {
            return Ok(Some(SectionTmMode {
                k,
                axial_share,
                n_modes,
            }));
        }
        let top = shares.last().map_or(0.0, |m| m.0);
        if exhausted || shares.len() < n_modes || top >= k_ref || 2 * n_modes > MAX_SECTION_MODES {
            return Ok(None);
        }
        n_modes *= 2;
    }
}

/// Where the TM cutoff estimate of a [`GuideSectionTm`] comes from (issue
/// #955).
#[derive(Debug, Clone, PartialEq)]
pub enum SectionTmSource {
    /// Computed from the 3-D model: the lowest TM-like mode of the
    /// PEC-closed guide section at two depths that agree to within
    /// [`TM_SECTION_MARGIN`].
    Computed3d {
        /// The estimate `(1 − δ_c)·min(k_deep, k_shallow, k_face)`, geometric,
        /// rad / mesh unit, with `δ_c` = [`TM_SECTION_MARGIN`] and `k_face`
        /// the face estimate ([`TmCutoffEstimate::k_c`]).
        k_c: f64,
        /// Maximum nearest-point distance from a tet to the port plane for
        /// inclusion in the deeper section (mesh units).
        depth: f64,
        /// Lowest TM-like mode of the deeper section.
        k_deep: f64,
        /// Nearest-point distance threshold for the shallower section (mesh units).
        depth_shallow: f64,
        /// Lowest TM-like mode of the shallower section (`k_deep` when both
        /// depths select the same tets and one solve served both).
        k_shallow: f64,
        /// `|E·n|²` share of the lower of the two section modes.
        axial_share: f64,
    },
    /// The interim margin law ([`tm_guard_margin`](super::tm_guard_margin)),
    /// because the diagnostic does not apply.
    MarginLaw {
        /// Why.
        reason: SectionTmFallback,
    },
}

/// Why a [`GuideSectionTm`] fell back to the interim margin law.
#[derive(Debug, Clone, PartialEq)]
pub enum SectionTmFallback {
    /// The estimate guards a p=1 solve: p=1 keeps its law, bit for bit,
    /// and the mesh is not read.
    ElementOrderP1,
    /// Part of the face rim is open (not on a conductor wall), so closing
    /// the section's lateral boundary with PEC would model another guide.
    OpenRim,
    /// The face estimate has no finite TM cutoff.
    NoFaceCutoff,
    /// The supplied section reach is NaN.
    UndefinedReach,
    /// No tet of the mesh lies over the port face.
    EmptySection,
    /// The guide extends beyond the section reach, so a PEC-closed section
    /// is not the whole guide and its lowest TM-like mode is not the
    /// guide's (module docs, "What it misses"). Nothing is solved.
    GuideBeyondReach {
        /// How far the guide reaches from the port plane
        /// ([`super::GuideScan::far_extent`], mesh units), larger than
        /// `reach`.
        extent: f64,
        /// The section depth the diagnostic was given (mesh units, either
        /// side of the port plane).
        reach: f64,
    },
    /// The deeper section has no mode carrying [`TM_LIKE_AXIAL_SHARE`] of
    /// axial field among those resolved.
    NoTmLikeMode,
    /// The cavity eigensolve of the section failed (the message).
    Eigensolve(String),
    /// The two section depths disagree by more than
    /// [`TM_SECTION_MARGIN`], or the shallower section has no TM-like
    /// mode: the cut, or a box resonance of one depth, moves the value, so
    /// it is not the guide's.
    DepthSensitive {
        /// Nearest-point distance threshold for the deeper section (mesh units).
        depth: f64,
        /// Its lowest TM-like mode.
        k_deep: f64,
        /// Nearest-point distance threshold for the shallower section (mesh units).
        depth_shallow: f64,
        /// Its lowest TM-like mode (`∞` if it has none).
        k_shallow: f64,
    },
}

/// The guide-section TM diagnostic of a **p=2** wave port
/// ([`PortFaceProjection::guide_section_tm_diagnostic`], issue #955,
/// option 1): an estimate of the guide's TM-like cutoff measured on the
/// 3-D mesh where the guide lies within the section reach, and the
/// interim margin law everywhere else.
///
/// It **enforces nothing**. A diagnostic result can inform a warning; it
/// must not reject a solve, and it certifies no frequency band (module
/// docs, "It is not a bound").
#[derive(Debug, Clone, PartialEq)]
pub struct GuideSectionTm {
    /// Where the estimate comes from.
    pub source: SectionTmSource,
    /// The interim guard on the same estimate
    /// ([`TmCutoffEstimate::guard_k_c`], geometric, rad / mesh unit): the
    /// margin law, which stays the default and is the only value to
    /// enforce where a caller enforces one.
    pub margin_law_guard_k_c: f64,
}

impl GuideSectionTm {
    /// `true` when the estimate was computed from the 3-D model (and the
    /// two section depths agree).
    pub fn is_computed(&self) -> bool {
        matches!(self.source, SectionTmSource::Computed3d { .. })
    }

    /// The computed estimate of the geometric TM-like cutoff (rad / mesh
    /// unit; scale by `1/√(Re ε_n·μ_t)` for a filled guide), or `None` on
    /// a fallback.
    pub fn k_tm(&self) -> Option<f64> {
        match self.source {
            SectionTmSource::Computed3d { k_c, .. } => Some(k_c),
            SectionTmSource::MarginLaw { .. } => None,
        }
    }

    /// A note for a caller that reports the diagnostic: on a computed
    /// result the estimate and the interim guard; on a fallback, why the
    /// margin law applies. `None` at p=1, which has no diagnostic. A note
    /// is never a rejection: under the margin law a coarse but usable mesh
    /// loses band, it is not blocked.
    pub fn note(&self) -> Option<String> {
        let law = self.margin_law_guard_k_c;
        match &self.source {
            SectionTmSource::Computed3d {
                k_c,
                depth,
                k_deep,
                depth_shallow,
                k_shallow,
                axial_share,
            } => Some(format!(
                "the guide section's lowest TM-like p=2 mode (a diagnostic, not a bound) is \
                 estimated at k_c {k_c:.4} (tet selection thresholds {depth:.3} and {depth_shallow:.3}: \
                 {k_deep:.4} and {k_shallow:.4}; |E.n| share {axial_share:.2}); the interim \
                 margin-law guard is {law:.4}"
            )),
            SectionTmSource::MarginLaw {
                reason: SectionTmFallback::ElementOrderP1,
            } => None,
            SectionTmSource::MarginLaw { reason } => {
                let why = match reason {
                    SectionTmFallback::ElementOrderP1 => return None,
                    SectionTmFallback::OpenRim => {
                        "the port rim is not all on a conductor wall, so the guide section \
                         cannot be closed with PEC"
                            .to_string()
                    }
                    SectionTmFallback::NoFaceCutoff => {
                        "the face has no finite TM cutoff estimate".to_string()
                    }
                    SectionTmFallback::UndefinedReach => "the section reach is NaN".to_string(),
                    SectionTmFallback::EmptySection => "no tet lies over the port face".to_string(),
                    SectionTmFallback::GuideBeyondReach { extent, reach } => format!(
                        "the guide reaches {extent:.3} from the port plane, beyond the section \
                         reach {reach:.3}, and a PEC-closed section of a longer guide misses \
                         TM-like modes beyond or across the cut"
                    ),
                    SectionTmFallback::NoTmLikeMode => {
                        "no mode of the guide section carries axial field among those resolved"
                            .to_string()
                    }
                    SectionTmFallback::Eigensolve(e) => {
                        format!("the eigensolve of the guide section failed ({e})")
                    }
                    SectionTmFallback::DepthSensitive {
                        depth,
                        k_deep,
                        depth_shallow,
                        k_shallow,
                    } => format!(
                        "the guide section's TM-like mode moves with the cut ({k_deep:.4} at \
                         tet selection threshold {depth:.3}, {k_shallow:.4} at {depth_shallow:.3}: more than \
                         {:.0} % apart), so it is not the guide's",
                        100.0 * TM_SECTION_MARGIN
                    ),
                };
                Some(format!(
                    "the guide-section TM diagnostic of this p=2 port is not available; the \
                     interim margin law applies (guard k_c {law:.4}): {why}"
                ))
            }
        }
    }
}

impl PortFaceProjection {
    /// The guide-section TM diagnostic of a **p=2** wave port (issue #955,
    /// option 1; module docs, "The guide-section diagnostic").
    ///
    /// `estimate` is the face estimate with its axial spacing set
    /// ([`PortFaceProjection::tm_cutoff_estimate_at_order`] at p=2 and
    /// [`TmCutoffEstimate::with_axial_spacing`]); it supplies the interim
    /// guard, the cap `k_face` and the shift of the section eigensolve.
    /// `open_rim` is as in [`PortFaceProjection::lowest_tm_cutoff`]. `reach`
    /// is the section depth either side of the port plane, as for
    /// [`PortFaceProjection::guide_axial_spacing`]: use
    /// [`super::tm_guard_axial_reach`].
    ///
    /// **Eligible guides.** The estimate is computed only when every tet
    /// over the port face lies within `reach` of the port plane
    /// ([`super::GuideScan::far_extent`] `≤ reach`): the section is then
    /// the whole guide, closed with PEC. A longer guide falls back with
    /// [`SectionTmFallback::GuideBeyondReach`] and nothing is solved. A NaN reach gives
    /// [`SectionTmFallback::UndefinedReach`]. Positive infinity covers the whole guide.
    ///
    /// The deeper threshold is the reach clipped to the largest nearest-point
    /// distance among footprint tets. The shallower threshold is
    /// [`TM_GUIDE_SHALLOW_FRACTION`] times that value. The estimate is `(1 − δ_c)·min(k_deep, k_shallow, k_face)` with
    /// `δ_c` = [`TM_SECTION_MARGIN`]. Mode cutoffs more than
    /// [`TM_SECTION_MARGIN`] apart give [`SectionTmFallback::DepthSensitive`].
    ///
    /// For a p=1 estimate this returns the interim guard unchanged
    /// ([`SectionTmFallback::ElementOrderP1`]) without reading the mesh:
    /// p=1 is untouched, bit for bit.
    ///
    /// **Opt-in, and it enforces nothing.** Nothing calls it unless a
    /// caller asks for the diagnostic. It costs a p=2 eigensolve of the
    /// section, twice, per port: once per run, outside the frequency loop.
    /// The result informs a warning; it rejects no solve and certifies no
    /// frequency band.
    ///
    /// # Panics
    ///
    /// Panics if `open_rim` is given with a length other than
    /// `self.edges.len()`.
    pub fn guide_section_tm_diagnostic<B: Backend>(
        &self,
        mesh: &TetMesh,
        estimate: &TmCutoffEstimate,
        open_rim: Option<&[bool]>,
        reach: f64,
        device: &B::Device,
    ) -> GuideSectionTm {
        let interim = estimate.guard_k_c();
        let fallback = |reason| GuideSectionTm {
            source: SectionTmSource::MarginLaw { reason },
            margin_law_guard_k_c: interim,
        };
        if estimate.element_order != ElementOrder::P2 {
            return fallback(SectionTmFallback::ElementOrderP1);
        }
        if let Some(o) = open_rim {
            assert_eq!(
                o.len(),
                self.edges.len(),
                "open_rim must be aligned with the port-face edges"
            );
            if o.iter()
                .zip(&self.interior_edge_mask)
                .any(|(&open, &interior)| open && !interior)
            {
                return fallback(SectionTmFallback::OpenRim);
            }
        }
        let k_face = estimate.k_c();
        if !(k_face.is_finite() && k_face > 0.0) {
            return fallback(SectionTmFallback::NoFaceCutoff);
        }
        if reach.is_nan() {
            return fallback(SectionTmFallback::UndefinedReach);
        }
        let footprint = self.guide_footprint(mesh);
        if footprint.is_empty() {
            return fallback(SectionTmFallback::EmptySection);
        }
        // Eligibility, read along the port normal: the section is the whole
        // guide only if nothing of the guide reaches beyond the window.
        let extent = guide_far_extent(footprint.iter().map(|&(_, e, d)| (e, d)));
        if extent > reach {
            return fallback(SectionTmFallback::GuideBeyondReach { extent, reach });
        }
        let span = footprint.iter().fold(0.0_f64, |m, &(_, _, d)| m.max(d));
        let depth = reach.max(0.0).min(span);
        let depth_shallow = TM_GUIDE_SHALLOW_FRACTION * depth;
        let solve =
            |section: &TetMesh| guide_section_tm_cutoff::<B>(section, self.normal, k_face, device);
        let deep_mesh = self.guide_section(mesh, depth);
        let shallow_mesh = self.guide_section(mesh, depth_shallow);
        let deep = match solve(&deep_mesh) {
            Ok(Some(m)) => m,
            Ok(None) => return fallback(SectionTmFallback::NoTmLikeMode),
            Err(e) => return fallback(SectionTmFallback::Eigensolve(e.to_string())),
        };
        // The shallower section is a subset of the deeper one: of equal
        // size, it is the same section and one solve served both.
        let shallow = if shallow_mesh.n_tets() == deep_mesh.n_tets() {
            Some(deep)
        } else {
            match solve(&shallow_mesh) {
                Ok(m) => m,
                Err(e) => return fallback(SectionTmFallback::Eigensolve(e.to_string())),
            }
        };
        let depth_sensitive = |k_shallow| {
            fallback(SectionTmFallback::DepthSensitive {
                depth,
                k_deep: deep.k,
                depth_shallow,
                k_shallow,
            })
        };
        let shallow = match shallow {
            Some(m) if (deep.k - m.k).abs() <= TM_SECTION_MARGIN * deep.k.max(m.k) => m,
            Some(m) => return depth_sensitive(m.k),
            None => return depth_sensitive(f64::INFINITY),
        };
        let low = if shallow.k < deep.k { shallow } else { deep };
        GuideSectionTm {
            source: SectionTmSource::Computed3d {
                k_c: (1.0 - TM_SECTION_MARGIN) * low.k.min(k_face),
                depth,
                k_deep: deep.k,
                depth_shallow,
                k_shallow: shallow.k,
                axial_share: low.axial_share,
            },
            margin_law_guard_k_c: interim,
        }
    }
}
