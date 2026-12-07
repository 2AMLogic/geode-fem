//! Epic #836 Phase 3b (issue #1904): the **pencil-level capabilities of the
//! p=2 hybrid face pencil** ([`geode_core::analytic::port_modes`],
//! `solve_hybrid_port_modes_p2`), i.e. what the order-agnostic solver core
//! (`solve_hybrid_pencil_modes`) does around the eigensolve. They are the p=2
//! counterparts of the capability tests of `hybrid_port_modes.rs` and
//! `hybrid_port_microstrip.rs`:
//!
//! 1. oblique null-space deflation, and the classifier margins without it;
//! 2. the coverage certificate: an explicit shortfall, a window that needs a
//!    Krylov doubling, the multiplicity-verification diagnostics;
//! 3. `zᵀBz = β²` on both `pairing_scale` branches;
//! 4. a carried complex pair (#804): the p=2 collision of LSE₁₁/LSM₁₁ at
//!    their dispersion crossing;
//! 5. degenerate clusters (#817) on the homogeneous two-strip, three-strip
//!    and square-coax faces.
//!
//! Fixtures: the slab-loaded guide of `hybrid_port_modes_p2.rs` (PEC box
//! `a = 2`, `b = 1`, slab `0 ≤ y ≤ d = b/2`, structured [`rect_tri_mesh`] with
//! `nx = 2·ny`) for 1–4, the conductor faces of `hybrid_port_microstrip.rs`
//! for 5. The dispersion oracle is [`SlabLoadedGuide`].
//!
//! Run: `cargo test -p geode-core --release --test hybrid_port_pencil_p2 -- --nocapture`.
//! The numbers recorded in each test's doc comment are the measured values
//! (release, linux x86_64, main `390bf491` + this change).

use faer::Mat;
use faer::c64;
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, SparseColMatRef, Triplet};
use geode_core::analytic::loaded_guide::{LsFamily, SlabLoadedGuide};
use geode_core::analytic::microstrip::{
    ShieldedStripFace, StripFaceMesh, StripMeshOpts, square_coax_face,
};
use geode_core::analytic::port_modes::{
    DEGENERATE_REL_TOL, HybridPecMasks, HybridPecMasksP2, HybridPencil, HybridPortError,
    HybridPortMode, HybridPortModeSet, HybridPortOpts, NULL_BETA_SQ_TOL, NULL_TRANSVERSE_TOL,
    assemble_hybrid_blocks_p2, assemble_hybrid_pencil, discrete_gradient_p2,
    solve_hybrid_port_modes_p2, sparse_matvec, transverse_pairing_vector_p2,
};
use geode_core::analytic::waveguide::{TriMesh, rect_tri_mesh};

const A: f64 = 2.0;
const B: f64 = 1.0;
const D: f64 = 0.5;

struct Slab {
    mesh: TriMesh,
    eps_r: Vec<f64>,
    masks: HybridPecMasksP2,
}

/// The slab-loaded guide of `hybrid_port_modes_p2.rs` at `h = b/ny`:
/// `eps_slab` below `y = d`, `eps_top` above (equal values for a uniform fill).
fn slab(ny: usize, eps_slab: f64, eps_top: f64) -> Slab {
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
    Slab { mesh, eps_r, masks }
}

fn try_slab(
    f: &Slab,
    k0: f64,
    opts: &HybridPortOpts,
) -> Result<HybridPortModeSet, HybridPortError> {
    solve_hybrid_port_modes_p2(
        &f.mesh,
        &f.eps_r,
        &f.masks.interior_dof_mask,
        &f.masks.free_node_mask,
        k0,
        opts,
    )
}

fn slab_set(f: &Slab, k0: f64, opts: &HybridPortOpts) -> HybridPortModeSet {
    try_slab(f, k0, opts).unwrap_or_else(|e| panic!("p=2 solve at k0 = {k0}: {e}"))
}

fn face_set(f: &StripFaceMesh, k0: f64, opts: &HybridPortOpts) -> HybridPortModeSet {
    let masks = f.masks.p2_masks(&f.mesh);
    solve_hybrid_port_modes_p2(
        &f.mesh,
        &f.eps_r,
        &masks.interior_dof_mask,
        &masks.free_node_mask,
        k0,
        opts,
    )
    .unwrap_or_else(|e| panic!("p=2 solve at k0 = {k0}: {e}"))
}

fn opts(n_evanescent: usize) -> HybridPortOpts {
    HybridPortOpts {
        n_evanescent,
        ..Default::default()
    }
}

/// `y = M x` for a real sparse matrix and a complex vector.
fn c_matvec(m: SparseColMatRef<'_, usize, f64>, x: &[c64]) -> Vec<c64> {
    let (re, im): (Vec<f64>, Vec<f64>) = x.iter().map(|v| (v.re, v.im)).unzip();
    sparse_matvec(m, &re)
        .into_iter()
        .zip(sparse_matvec(m, &im))
        .map(|(r, i)| c64::new(r, i))
        .collect()
}

/// Unconjugated pairing `aᵀ M b` with a real sparse `M`.
fn c_form(m: SparseColMatRef<'_, usize, f64>, a: &[c64], b: &[c64]) -> c64 {
    a.iter()
        .zip(c_matvec(m, b))
        .fold(c64::new(0.0, 0.0), |acc, (&x, y)| acc + x * y)
}

/// Pairing vector `w = z_t + D z_z` on the p=2 trace layout, with the matched
/// gradient `D`: `z_tᵀ M₁ w = zᵀ B z` for the p=2 blocks.
fn c_pairing(mesh: &TriMesh, z_t: &[c64], z_z: &[c64]) -> Vec<c64> {
    let d = discrete_gradient_p2(mesh);
    c_matvec(d.as_ref(), z_z)
        .into_iter()
        .zip(z_t)
        .map(|(w, &t)| w + t)
        .collect()
}

/// Unconjugated B-pairing `x_aᵀ B x_b = ẽ_{t,a}ᵀ M₁ (ẽ_{t,b} + D ẽ_{z,b})`
/// of two real p=2 modes.
fn pairing(
    m1: SparseColMatRef<'_, usize, f64>,
    mesh: &TriMesh,
    a: &HybridPortMode,
    b: &HybridPortMode,
) -> f64 {
    let w = transverse_pairing_vector_p2(mesh, b);
    a.e_t
        .iter()
        .zip(sparse_matvec(m1, &w))
        .map(|(x, y)| x * y)
        .sum()
}

/// A mode on the free-DOF (reduced) ordering of `pencil`.
fn reduced(pencil: &HybridPencil, md: &HybridPortMode) -> Vec<f64> {
    let n_t = pencil.layout.n_t;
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
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Deterministic pseudo-random numbers in `[-1, 1)`.
fn pseudo_random(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed | 1;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// β²(LSE₁₁) − β²(LSM₁₁) of the oracle at `k0`: positive above the crossing.
fn lse_lsm11_gap(g: &SlabLoadedGuide, k0: f64) -> f64 {
    let modes = g.modes(k0, -40.0);
    let beta = |family: LsFamily| {
        modes
            .iter()
            .find(|m| m.family == family && m.m == 1 && m.n == 1)
            .unwrap_or_else(|| panic!("oracle lacks {family:?}11 at k0 = {k0}"))
            .beta_sq
    };
    beta(LsFamily::Lse) - beta(LsFamily::Lsm)
}

// ---------------------------------------------------------------------------
// 1. Oblique null-space deflation
// ---------------------------------------------------------------------------

/// **Oblique null-space deflation at p=2.** The `β² = 0` eigenspace of the
/// p=2 pencil is `{(0, ẽ_z)}`, `1953`-dimensional on this mesh (every free
/// P2-Lagrange DOF). Deflation projects each Krylov vector with
/// `P x = x − (0, L⁻¹ (Bx)_z)`, built here from the public blocks:
///
/// - `P` annihilates the null space (`P (0, u) = 0` to 1.6e-14), is
///   idempotent (4.7e-16), maps a pseudo-random vector onto
///   `V = {x : (Bx)_z = 0}` (`‖(BPv)_z‖/‖BPv‖ = 9e-15`) and moves it by
///   `‖Pv − v‖/‖v‖ = 0.63`: the null component really is removed;
/// - every returned mode is a fixed point: the Gauss constraint
///   `Gᵀẽ_t + Lẽ_z = 0` holds to `9.6e-14` (relative to `‖Bx‖`).
///
/// **Classifier margins without deflation** (ε=4 k₀=1.5, h=b/16, `K = 4`; the
/// p=1 analogue is `null_space_classifier_margins_without_deflation`). The
/// undeflated solve sees the null eigenspace as 10 null Ritz vectors inside
/// its coverage radius, at `|β²|/k₀²ε_max ≤ 2.7e-14` with transverse fraction
/// `η ≤ 2.6e-26`, against thresholds `1e-8` / `1e-12`; the smallest returned
/// `|β²|/k₀²ε_max` is 0.225 (p=1: 0.225). Nothing physical sits near cutoff
/// (`near_cutoff_excluded = 0`). The deflated solve sees no null vector, and
/// both sets are the same 1 + 4 modes: equal `β²`, and `|x_uᵀBx_d| = √|N_u N_d|`
/// (the sign of `N` is the mode's B-signature).
///
/// Unlike p=1 on this fixture (one Arnoldi pass), the undeflated p=2 window
/// needs a Krylov doubling (`passes = 2`, 48 → 96): see
/// [`p2_coverage_certificate_refuses_or_doubles`]. The undeflated solve runs
/// with the multiplicity pass off: it is not what is under test, and with the
/// null space left in the Krylov space it certifies only after growing to
/// 600 dimensions on this fixture.
#[test]
fn p2_null_space_deflation_matches_the_undeflated_classifier() {
    let (eps, k0, k) = (4.0, 1.5, 4usize);
    let f = slab(16, eps, 1.0);
    let scale = k0 * k0 * eps;

    let blocks = assemble_hybrid_blocks_p2(&f.mesh, &f.eps_r).unwrap();
    let pencil = assemble_hybrid_pencil(
        &blocks,
        &f.masks.interior_dof_mask,
        &f.masks.free_node_mask,
        k0,
        eps,
        true,
    )
    .unwrap();
    let dim = pencil.free.len();
    let nf = pencil.n_free_t;
    let nz = dim - nf;
    assert!(nf > 0 && nz > 0);
    let b = pencil.b.as_ref();
    let (cp, ri, v) = (b.col_ptr(), b.row_idx(), b.val());
    let l_tr: Vec<Triplet<usize, usize, f64>> = (nf..dim)
        .flat_map(|j| {
            (cp[j]..cp[j + 1])
                .filter(|p| ri[*p] >= nf)
                .map(move |p| Triplet::new(ri[p] - nf, j - nf, v[p]))
        })
        .collect();
    let lu = SparseColMat::try_new_from_triplets(nz, nz, &l_tr)
        .unwrap()
        .as_ref()
        .sp_lu()
        .unwrap();
    let project = |x: &mut [f64]| {
        let bx = sparse_matvec(b, x);
        let mut rhs = Mat::<f64>::from_fn(nz, 1, |i, _| bx[nf + i]);
        lu.solve_in_place(rhs.as_mut());
        for i in 0..nz {
            x[nf + i] -= rhs[(i, 0)];
        }
    };
    let z_fraction = |x: &[f64]| {
        let bx = sparse_matvec(b, x);
        let (mut z2, mut all2) = (0.0_f64, 0.0_f64);
        for (i, &v) in bx.iter().enumerate() {
            all2 += v * v;
            if i >= nf {
                z2 += v * v;
            }
        }
        (z2 / all2).sqrt()
    };

    let deflated = slab_set(&f, k0, &opts(k));
    let mut worst_fixed = 0.0_f64;
    for md in &deflated.modes {
        let x = reduced(&pencil, md);
        let mut px = x.clone();
        project(&mut px);
        let shift = px
            .iter()
            .zip(&x)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0_f64, f64::max)
            / norm(&x);
        worst_fixed = worst_fixed.max(z_fraction(&x)).max(shift);
        assert!(
            z_fraction(&x) <= 1e-11,
            "mode β² {}: (Bx)_z ≠ 0",
            md.beta_sq
        );
        assert!(
            shift <= 1e-11,
            "mode β² {} is not a fixed point of P",
            md.beta_sq
        );
    }

    let mut rng = pseudo_random(0x1904);
    let mut u = vec![0.0; dim];
    for ui in u[nf..].iter_mut() {
        *ui = rng();
    }
    let un = norm(&u);
    project(&mut u);
    let null_leak = norm(&u) / un;
    assert!(null_leak <= 1e-11, "P does not annihilate the null space");

    let v: Vec<f64> = (0..dim).map(|_| rng()).collect();
    let vn = norm(&v);
    let mut pv = v.clone();
    project(&mut pv);
    let onto = z_fraction(&pv);
    let mut ppv = pv.clone();
    project(&mut ppv);
    let idem = ppv
        .iter()
        .zip(&pv)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0_f64, f64::max)
        / vn;
    let removed = norm(&pv.iter().zip(&v).map(|(p, q)| p - q).collect::<Vec<_>>()) / vn;
    println!(
        "projector: modes ‖(Bx)_z‖/‖Bx‖ ≤ {worst_fixed:.2e}; null leak {null_leak:.2e}; \
         random vector: onto V {onto:.2e}, idempotent {idem:.2e}, ‖Pv − v‖/‖v‖ = {removed:.3}"
    );
    assert!(onto <= 1e-11, "P does not map onto V");
    assert!(idem <= 1e-11, "P is not idempotent");
    assert!(
        removed > 1e-2,
        "P leaves a generic vector unchanged: the null component survived"
    );

    let undeflated = slab_set(
        &f,
        k0,
        &HybridPortOpts {
            deflate_null: false,
            verify_multiplicity: false,
            ..opts(k)
        },
    );
    let dg = &undeflated.diagnostics;
    println!(
        "undeflated: {} null vectors, |β²|/k₀²ε_max ≤ {:.3e}, η ≤ {:.3e}, smallest returned {:.4}; \
         deflated: {} null vectors",
        dg.null_vectors,
        dg.max_null_beta_sq_rel,
        dg.max_null_transverse_fraction,
        dg.min_returned_beta_sq_rel,
        deflated.diagnostics.null_vectors
    );
    assert!(
        dg.null_vectors >= 1,
        "the null space must be seen without deflation"
    );
    assert!(dg.max_null_beta_sq_rel <= 1e-2 * NULL_BETA_SQ_TOL);
    assert!(dg.max_null_transverse_fraction <= 1e-3 * NULL_TRANSVERSE_TOL);
    assert!(dg.min_returned_beta_sq_rel >= 1e6 * NULL_BETA_SQ_TOL);
    assert_eq!(dg.near_cutoff_excluded, 0);
    for md in &undeflated.modes {
        assert!(md.beta_sq.abs() > NULL_BETA_SQ_TOL * scale);
        assert!(md.residual <= 1e-8, "residual {}", md.residual);
    }
    let dg = &deflated.diagnostics;
    assert_eq!(
        dg.null_vectors, 0,
        "deflated null space leaked into the Krylov space"
    );
    assert_eq!((dg.passes, dg.krylov), (1, 48));
    assert!(dg.multiplicity_certified);
    assert_eq!(undeflated.modes.len(), deflated.modes.len());
    let m1 = blocks.m1.as_ref();
    for (p, q) in undeflated.modes.iter().zip(&deflated.modes) {
        assert!((p.beta_sq - q.beta_sq).abs() <= 1e-9 * scale);
        let overlap = pairing(m1, &f.mesh, p, q) / (p.norm * q.norm).abs().sqrt();
        assert!(
            (overlap.abs() - 1.0).abs() <= 1e-9,
            "deflated and undeflated modes differ: |B-overlap| {}",
            overlap.abs()
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Coverage certificate
// ---------------------------------------------------------------------------

/// **Coverage certificate at p=2: refuse, double, verify.** ε=4 k₀=1.5,
/// h=b/16.
///
/// - **Shortfall names the Krylov dimension.** `K = 10` under
///   `max_krylov = 12` (below the starting dimension `2K + 40 = 60`) raises
///   `HybridPortError::Shortfall { krylov: 12 }`, and its message reads "at
///   Krylov dimension 12".
/// - **A window that cannot be certified under `max_krylov` is refused.**
///   Without null-space deflation the first pass stalls on an unconverged
///   null/physical mixture just below cutoff (`μ ≈ 0.009`, relative residual
///   `1e2`, far from the `1e-8` threshold), so the coverage radius stops at
///   4.51 against the 10.93 the `K = 4` window needs. With `max_krylov = 48`
///   there is no room to double:
///   `Shortfall { krylov: 48, coverage_radius: 4.5087 }`.
/// - **A window that needs a Krylov doubling certifies with `passes == 2`.**
///   With the default cap the same solve doubles once, 48 → 96, and certifies
///   with coverage radius 88.2 (8× the window). Its modes equal the deflated
///   set's.
/// - **Deflated, the same window certifies in one pass** at the starting
///   dimension 48 (coverage radius 42.8 against 10.93).
/// - **The multiplicity verification pass certifies** the deflated set
///   (`multiplicity_certified`, no copy added). The branch that adds a copy
///   is exercised on the three-strip face in
///   [`p2_repeated_eigenvalues_form_b_orthogonal_clusters`]. The undeflated
///   solves run with that pass off (not under test here; slow in an
///   undeflated Krylov space).
#[test]
fn p2_coverage_certificate_refuses_or_doubles() {
    let (eps, k0, k) = (4.0, 1.5, 4usize);
    let f = slab(16, eps, 1.0);
    let scale = k0 * k0 * eps;
    let m0 = 2 * k + 40;
    assert_eq!(m0, 48);

    let err = try_slab(
        &f,
        k0,
        &HybridPortOpts {
            n_evanescent: 10,
            max_krylov: 12,
            ..Default::default()
        },
    )
    .expect_err("12 Krylov dimensions cannot certify 10 evanescent modes");
    let HybridPortError::Shortfall {
        requested_evanescent,
        krylov,
        ..
    } = err
    else {
        panic!("{err}")
    };
    assert_eq!((requested_evanescent, krylov), (10, 12));
    assert!(err.to_string().contains("Krylov dimension 12"), "{err}");

    let deflated = slab_set(&f, k0, &opts(k));
    let dg = &deflated.diagnostics;
    assert_eq!((dg.passes, dg.krylov), (1, m0));
    let kth = deflated.modes[deflated.n_propagating + k - 1].beta_sq;
    assert!(kth < 0.0, "the window ends on an evanescent mode");
    let window = 0.5 * scale - kth;
    println!(
        "deflated: passes {} krylov {} coverage {:.4} (window {:.4}); verified {} copies {}",
        dg.passes,
        dg.krylov,
        dg.coverage_radius,
        window,
        dg.multiplicity_certified,
        dg.repeated_copies
    );
    assert!(dg.coverage_radius > window);
    assert!(dg.multiplicity_certified || dg.repeated_copies > 0);
    assert!(dg.multiplicity_certified);
    assert_eq!(dg.repeated_copies, 0);

    let undeflated = HybridPortOpts {
        deflate_null: false,
        verify_multiplicity: false,
        ..opts(k)
    };
    let err = try_slab(
        &f,
        k0,
        &HybridPortOpts {
            max_krylov: m0,
            ..undeflated
        },
    )
    .expect_err("the stalled certificate cannot be certified without doubling");
    let HybridPortError::Shortfall {
        krylov,
        coverage_radius,
        ..
    } = err
    else {
        panic!("{err}")
    };
    println!(
        "undeflated, max_krylov = {m0}: Shortfall at Krylov {krylov}, coverage radius {coverage_radius:.4} (window {window:.4})"
    );
    assert_eq!(krylov, m0);
    assert!(coverage_radius < window, "{err}");
    assert!(
        err.to_string().contains(&format!("Krylov dimension {m0}")),
        "{err}"
    );

    let doubled = slab_set(&f, k0, &undeflated);
    let dg = &doubled.diagnostics;
    println!(
        "undeflated, default cap: passes {} krylov {} coverage {:.4} ({}× the window), {} null vectors",
        dg.passes,
        dg.krylov,
        dg.coverage_radius,
        dg.coverage_radius / window,
        dg.null_vectors
    );
    assert_eq!((dg.passes, dg.krylov), (2, 2 * m0));
    assert!(dg.coverage_radius >= 2.0 * window);
    assert!(dg.null_vectors >= 1);
    assert_eq!(doubled.modes.len(), deflated.modes.len());
    for (p, q) in doubled.modes.iter().zip(&deflated.modes) {
        assert!((p.beta_sq - q.beta_sq).abs() <= 1e-9 * scale);
    }
}

// ---------------------------------------------------------------------------
// 3. zᵀBz = β² on both pairing-scale branches
// ---------------------------------------------------------------------------

/// **`zᵀBz = β²` at p=2 on both `pairing_scale` branches.** The stored
/// normalization of a real mode is `|xᵀBx| = |β²|`; the unconjugated
/// `zᵀBz = β²` that the #804 port block needs is reached with
/// `z = pairing_scale · x`, `pairing_scale ∈ {1, j}`.
/// `p2_b_biorthogonality_and_pairing_identity` (untouched here, and passing)
/// pins the real branch for propagating modes; this test pins the `j` branch
/// too, on the same slab fixture (ε=4 k₀=3, `K = 4`) and on a uniform fill
/// (ε=2.2, `√ε k₀ = 5`, `K = 2`), both at `h = b/8`:
///
/// - propagating modes: `pairing_scale = 1` exactly and `N = β²`;
/// - evanescent modes of LSM signature (`xᵀBx < 0`, e.g. the uniform-fill TM
///   members): `pairing_scale = 1`;
/// - evanescent modes of LSE / TE signature (`xᵀBx > 0`, `ẽ_z ≡ 0` for TE):
///   `pairing_scale = j`, so `j² · xᵀBx = β² < 0`;
/// - for every mode, `z_tᵀ M₁ (z_t + D z_z) = β²` with the matched p=2
///   gradient `D`, to round-off, and the scaled set stays B-biorthogonal:
///   `|z_mᵀ B z_n| ≤ 1e-10 · √|β_m² β_n²|` for `m ≠ n`.
///
/// The uniform-fill window stops at the first TE/TM pair: deeper pairs are
/// near-degenerate (gap `3e-6`, just outside `DEGENERATE_REL_TOL`), where the
/// B-orthogonality of two computed Ritz vectors is limited by
/// `residual / gap`, not by round-off.
///
/// Measured: worst normalization residual 1.8e-14, worst off-diagonal ratio
/// 4.0e-13 on the slab (7 propagating; among the evanescent modes 3 on the
/// `j` branch, 1 on the unit branch) and 7.8e-12 on the uniform fill (8
/// propagating; 1 evanescent mode on each branch).
#[test]
fn p2_pairing_scale_pins_ztbz_eq_beta_sq_on_both_branches() {
    let uniform = 2.2;
    let faces = [
        ("slab ε=4, k₀=3", slab(8, 4.0, 1.0), 3.0, 4usize),
        (
            "uniform ε=2.2",
            slab(8, uniform, uniform),
            5.0 / uniform.sqrt(),
            2,
        ),
    ];
    for (label, f, k0, k) in faces {
        let set = slab_set(&f, k0, &opts(k));
        let blocks = assemble_hybrid_blocks_p2(&f.mesh, &f.eps_r).unwrap();
        let m1 = blocks.m1.as_ref();
        let one = c64::new(1.0, 0.0);
        let j = c64::new(0.0, 1.0);
        let mut n_propagating = 0usize;
        let mut n_unit = 0usize;
        let mut n_j = 0usize;
        let mut worst_norm = 0.0_f64;
        let scaled: Vec<(Vec<c64>, Vec<c64>, c64)> = set
            .modes
            .iter()
            .map(|m| {
                let c = m.pairing_scale();
                let beta_sq = c64::new(m.beta_sq, 0.0);
                assert!(c == one || c == j, "{label}: pairing_scale {c}");
                assert!(
                    (m.norm.abs() - m.beta_sq.abs()).abs() <= 1e-10 * m.beta_sq.abs(),
                    "{label}: |N| ≠ |β²|"
                );
                let scaled_norm = c * c * c64::new(m.norm, 0.0);
                assert!(
                    (scaled_norm - beta_sq).norm() <= 1e-10 * beta_sq.norm(),
                    "{label}: pairing_scale² · N ≠ β²"
                );
                let zt: Vec<c64> = m.e_t.iter().map(|&x| c * c64::new(x, 0.0)).collect();
                let zz: Vec<c64> = m.e_z.iter().map(|&x| c * c64::new(x, 0.0)).collect();
                let w = c_pairing(&f.mesh, &zt, &zz);
                let form = c_form(m1, &zt, &w);
                worst_norm = worst_norm.max((form - beta_sq).norm() / beta_sq.norm());
                if m.is_propagating() {
                    n_propagating += 1;
                    assert_eq!(c, one, "{label}: a propagating mode on the j branch");
                    assert!(
                        (m.norm - m.beta_sq).abs() <= 1e-10 * m.beta_sq,
                        "{label}: propagating N ≠ β²"
                    );
                } else if c == j {
                    n_j += 1;
                } else {
                    n_unit += 1;
                }
                (zt, w, beta_sq)
            })
            .collect();
        let mut worst_orth = 0.0_f64;
        for (i, (zt, _, beta_i)) in scaled.iter().enumerate() {
            for (jx, (_, w, beta_j)) in scaled.iter().enumerate() {
                if i != jx {
                    let r = c_form(m1, zt, w).norm() / (beta_i.norm() * beta_j.norm()).sqrt();
                    worst_orth = worst_orth.max(r);
                    assert!(r <= 1e-10, "{label}: scaled modes {i}, {jx} pair at {r:e}");
                }
            }
        }
        println!(
            "{label}: {} modes ({n_propagating} propagating; evanescent on the j branch {n_j}, on the unit branch {n_unit}); \
             worst |zᵀBz − β²|/|β²| {worst_norm:.2e}, worst |z_mᵀBz_n|/√|β_m²β_n²| {worst_orth:.2e}",
            set.modes.len()
        );
        assert!(worst_norm <= 1e-10, "{label}: zᵀBz ≠ β²");
        assert!(
            n_j > 0 && n_unit > 0,
            "{label}: both pairing-scale branches must be exercised"
        );
        assert!(n_propagating > 0);
    }
}

// ---------------------------------------------------------------------------
// 4. Carried complex pairs (Phase 2, #804)
// ---------------------------------------------------------------------------

/// **Carried complex pair at p=2 (#804).** With `carry_complex_pairs` the
/// p=2 pencil returns a mesh-induced complex-conjugate pair instead of
/// raising, and its members have exactly the properties that make the 2×2
/// termination block reciprocal. It is the p=2 analogue of
/// `carried_complex_pair_is_biorthogonal_and_normalized`.
///
/// **Where the p=2 pencil collides (the measured search).**
///
/// - The p=1 collision fixture (ε = 2.25, k₀ = 2.5) keeps its first evanescent
///   pair real at p=2 on every mesh down to `h = b/8`: LSE₁₁/LSM₁₁ sit 0.103
///   apart there, far above the p=2 coupling. Deeper pairs still collide on
///   coarse meshes: at `h = b/8` LSE₂₁/LSM₂₁ is `−9.2552 ± 0.0163j` in slots
///   3–4 of the window, and at `h = b/16` a pair sits at `−38.86 ± 0.037j`
///   after 11 real evanescent modes.
/// - LSE₁₁ and LSM₁₁ **cross** at `k₀* = 2.4220083`, where LSE₀₁ is at
///   cutoff. At the crossing the imaginary part is the coupling itself:
///
/// | h | p=2 `|Im β²|` | p=1 `|Im β²|` (same k₀*) |
/// |---|---|---|
/// | b/4 | 6.30e-2 | 2.43e-1 |
/// | b/8 | 1.62e-2 | 2.56e-1 |
/// | b/16 | 4.09e-3 | 1.40e-1 |
/// | b/32 | 1.03e-3 | — |
///
/// The p=2 coupling falls by a factor of 3.9–4.0 per halving of h, consistent with quadratic decay.
///
/// **The fixture.** The test runs 0.008 above the crossing, at `k₀ = 2.43`,
/// off the LSE₀₁ cutoff (its `β²` is 0.067 there), on `h = b/8`: the pair is
/// `β² = −2.4055 ± 0.01548j`, straddling the oracle roots `−2.39996` (LSE₁₁)
/// and `−2.40981` (LSM₁₁), in slots 2–3 of a `K = 3` window after 2
/// propagating modes and 1 real evanescent mode. Measured: conditioning
/// 0.952, residual 3.2e-12, `|zᵀBz − β²|/|β²| = 2.2e-12`, `|z̄ᵀBz|/|β²| =
/// 2.7e-13`, `max |x_mᵀBz| / √|N_m β²| = 3.3e-13`. With `K = 4` the next pair
/// (LSE₂₁/LSM₂₁) straddles the last slot and is kept whole.
///
/// **Refinement.** At `h = b/4` the pair has `|Im β²| = 6.28e-2` (4.06× the
/// `h = b/8` value); at `h = b/16` the coupling
/// (4.1e-3) no longer reaches the 0.0099 gap and the pair resolves into two
/// real modes, `−2.40219` and `−2.40766`, of opposite B-signature — the
/// "refine the mesh" remedy the `ComplexPair` error names.
#[test]
fn p2_carried_complex_pair_is_biorthogonal_and_normalized() {
    let (eps, k0) = (2.25, 2.43);
    let scale = k0 * k0 * eps;
    let guide = SlabLoadedGuide::new(A, B, D, eps);

    let (mut lo, mut hi) = (k0 - 0.02, k0);
    assert!(
        lse_lsm11_gap(&guide, lo) < 0.0,
        "LSE₁₁ is below LSM₁₁ 0.02 lower"
    );
    assert!(
        lse_lsm11_gap(&guide, hi) > 0.0,
        "LSE₁₁ is above LSM₁₁ at k₀ = {k0}"
    );
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if lse_lsm11_gap(&guide, mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let crossing = 0.5 * (lo + hi);
    let gap = lse_lsm11_gap(&guide, k0);
    println!(
        "oracle: LSE₁₁/LSM₁₁ cross at k₀* = {crossing:.9}; gap at k₀ = {k0} is {gap:.5} \
         (collision half-width at h = b/8: 0.0162)"
    );
    assert!((crossing - k0).abs() < 0.01);
    assert!(gap > 0.0 && gap < 0.0162);

    let oracle = guide.modes(k0, -40.0);
    let root = |family: LsFamily| {
        oracle
            .iter()
            .find(|m| m.family == family && m.m == 1 && m.n == 1)
            .unwrap()
            .beta_sq
    };
    let (lse11, lsm11) = (root(LsFamily::Lse), root(LsFamily::Lsm));
    let midpoint = 0.5 * (lse11 + lsm11);

    let carry = HybridPortOpts {
        carry_complex_pairs: true,
        ..opts(3)
    };
    let f = slab(8, eps, 1.0);
    let set = slab_set(&f, k0, &carry);
    assert_eq!(set.n_propagating, 2);
    assert_eq!(set.modes.len(), 3, "2 propagating + 1 real evanescent mode");
    assert_eq!(set.complex_pairs.len(), 1, "the pair fills slots 2–3");
    let pair = &set.complex_pairs[0];
    assert_eq!(pair.real_evanescent_before, 1);
    assert!(!pair.degenerate, "conditioning {}", pair.conditioning);
    assert!(
        pair.conditioning > 0.5,
        "conditioning {}",
        pair.conditioning
    );
    assert!(pair.residual <= 1e-8, "pair residual {}", pair.residual);
    for md in &set.modes {
        assert!(md.residual <= 1e-8, "residual {}", md.residual);
    }
    let im = pair.mode.beta_sq.im;
    assert!(im < 0.0, "the member with Im β² < 0 is stored");
    assert!(
        im.abs() > 1e-2 && im.abs() > 1e-6 * scale,
        "|Im β²| = {}: not a well-developed pair",
        im.abs()
    );
    assert!((pair.mode.beta_sq.re - midpoint).abs() <= 0.01 * midpoint.abs());
    let four = slab_set(
        &f,
        k0,
        &HybridPortOpts {
            n_evanescent: 4,
            ..carry
        },
    );
    assert_eq!(
        four.complex_pairs.len(),
        2,
        "a pair straddling the last slot is kept whole"
    );

    let blocks = assemble_hybrid_blocks_p2(&f.mesh, &f.eps_r).unwrap();
    let m1 = blocks.m1.as_ref();
    let [z, zc] = pair.members();
    let (wz, wzc) = (
        c_pairing(&f.mesh, &z.e_t, &z.e_z),
        c_pairing(&f.mesh, &zc.e_t, &zc.e_z),
    );
    let n_z = c_form(m1, &z.e_t, &wz);
    let n_zc = c_form(m1, &zc.e_t, &wzc);
    let cross = c_form(m1, &zc.e_t, &wz);
    let beta_sq = z.beta_sq;
    println!(
        "h = b/8: pair β² = {beta_sq} (Im {:.5e}), conditioning {:.3}, residual {:.1e}; \
         |zᵀBz − β²|/|β²| = {:.2e}, |z̄ᵀBz|/|β²| = {:.2e}",
        im.abs(),
        pair.conditioning,
        pair.residual,
        (n_z - beta_sq).norm() / beta_sq.norm(),
        cross.norm() / beta_sq.norm()
    );
    assert!(
        (n_z - beta_sq).norm() <= 1e-10 * beta_sq.norm(),
        "zᵀBz = {n_z}"
    );
    assert!(
        (n_zc - zc.beta_sq).norm() <= 1e-10 * beta_sq.norm(),
        "z̄ᵀBz̄ = {n_zc}"
    );
    assert!(cross.norm() <= 1e-9 * beta_sq.norm(), "z̄ᵀBz = {cross}");
    let mut worst = 0.0_f64;
    for m in &set.modes {
        let e_t: Vec<c64> = m.e_t.iter().map(|&x| c64::new(x, 0.0)).collect();
        let o = c_form(m1, &e_t, &wz).norm() / (m.norm.abs() * beta_sq.norm()).sqrt();
        worst = worst.max(o);
    }
    println!("max |x_mᵀBz| / √|N_m β²| = {worst:.2e}");
    assert!(
        worst <= 1e-9,
        "pair not biorthogonal to the real modes: {worst}"
    );
    assert!((zc.beta_sq - beta_sq.conj()).norm() <= 1e-14 * beta_sq.norm());
    assert!(z.beta.im < 0.0 && zc.beta.im < 0.0, "the roots must decay");
    assert!((zc.beta + z.beta.conj()).norm() < 1e-14);
    assert!(
        (z.beta * z.beta - beta_sq).norm() <= 1e-12 * beta_sq.norm()
            && (zc.beta * zc.beta - zc.beta_sq).norm() <= 1e-12 * beta_sq.norm()
    );

    let err = try_slab(&f, k0, &opts(3)).expect_err("the default still refuses a complex pair");
    match err {
        HybridPortError::ComplexPair {
            beta_sq_re,
            beta_sq_im,
            n_propagating,
            real_evanescent_before,
        } => {
            println!("default opts: {err}");
            assert!((beta_sq_re - beta_sq.re).abs() <= 1e-9 * beta_sq.re.abs());
            assert!((beta_sq_im - im.abs()).abs() <= 1e-9 * beta_sq_im);
            assert_eq!((n_propagating, real_evanescent_before), (2, 1));
        }
        other => panic!("expected ComplexPair, got {other}"),
    }

    let mut coupling = Vec::new();
    for ny in [4usize, 8, 16] {
        let f = slab(ny, eps, 1.0);
        let set = slab_set(&f, k0, &carry);
        let hit = set
            .complex_pairs
            .iter()
            .find(|p| (p.mode.beta_sq.re - midpoint).abs() < 0.05);
        if let Some(p) = hit {
            println!(
                "h = b/{ny}: pair β² = {} ± {:.5}j",
                p.mode.beta_sq.re,
                p.mode.beta_sq.im.abs()
            );
            coupling.push(p.mode.beta_sq.im.abs());
        } else {
            assert_eq!(ny, 16, "h = b/{ny}: the LSE₁₁/LSM₁₁ pair is not complex");
            assert!(set.complex_pairs.is_empty());
            let resolved: Vec<&HybridPortMode> = set
                .modes
                .iter()
                .filter(|m| (m.beta_sq - midpoint).abs() < 0.05)
                .collect();
            println!(
                "h = b/{ny}: resolved real, β² = {:?}, norms {:?}",
                resolved.iter().map(|m| m.beta_sq).collect::<Vec<_>>(),
                resolved.iter().map(|m| m.norm).collect::<Vec<_>>()
            );
            assert_eq!(resolved.len(), 2, "LSE₁₁ and LSM₁₁ as two real modes");
            assert!((resolved[0].beta_sq - lse11).abs() <= 0.01);
            assert!((resolved[1].beta_sq - lsm11).abs() <= 0.01);
            assert!(
                resolved[0].norm * resolved[1].norm < 0.0,
                "opposite B-signature"
            );
            assert!(resolved[0].beta_sq > resolved[1].beta_sq);
        }
    }
    assert_eq!(coupling.len(), 2);
    println!(
        "coupling |Im β²| at h = b/4, b/8: {coupling:?}; ratio {:.3}",
        coupling[0] / coupling[1]
    );
    assert!(
        coupling[0] / coupling[1] >= 3.5,
        "at k₀ = 2.43, |Im β²| must drop by at least 3.5× from b/4 to b/8"
    );
}

// ---------------------------------------------------------------------------
// 5. Degenerate clusters at the pencil level (#817)
// ---------------------------------------------------------------------------

/// **Degenerate clusters at p=2 (#817).** On a face with an exactly repeated
/// eigenvalue, every copy is returned, the cluster is reported, and its
/// members are B-orthogonal with `xᵀBx = β²` each. It is the p=2 counterpart
/// of `repeated_eigenvalues_return_every_copy`, on the same faces
/// (`h_min = 0.16` for the strips: the TEM eigenvalue is exact on any mesh,
/// and the p=2 pencil has about 3.5 times the p=1 DOFs).
///
/// - **Two strips** in a homogeneous box (ε=2.2, k₀=0.3): two TEM modes at
///   exactly `β² = k₀²ε = 0.198` (measured 4e-13 and 3e-14 relative), one
///   degenerate cluster, B-pairing of the copies 3e-17.
/// - **Three strips**: a three-fold TEM eigenvalue. Whether a single start
///   finds every copy is platform-dependent (measured here: 2 of 3); the
///   verification pass adds the missed one (`repeated_copies = 1`, two
///   rounds) and then certifies, with all three copies B-orthogonal
///   (2.4e-17, 8.1e-17).
/// - **C4v square coax** (k₀=2): the TE11-like propagating pair (7.1178) and
///   an evanescent pair (−2.5561) are exactly degenerate on this mesh, on p=2
///   as on p=1: two clusters, B-pairing ≤ 1.8e-15 from a single start and
///   ≤ 7e-17 after verification. The evanescent pair has
///   `xᵀBx = −β² > 0` (LSE signature), so `pairing_scale = j` gives
///   `zᵀBz = β²`.
#[test]
fn p2_repeated_eigenvalues_form_b_orthogonal_clusters() {
    let eps = 2.2;
    let k0 = 0.3;
    let tem_sq = k0 * k0 * eps;
    let strip_faces: [(&str, Vec<[f64; 2]>, usize); 2] = [
        ("two strips", vec![[-2.0, -1.0], [1.0, 2.0]], 2),
        (
            "three strips",
            vec![[-3.5, -2.5], [-0.5, 0.5], [2.5, 3.5]],
            3,
        ),
    ];
    for (label, strips, n_tem) in strip_faces {
        let mut face = ShieldedStripFace::microstrip(10.0, 6.0, 1.0, 1.0, eps);
        face.strips = strips;
        face.eps_above = eps;
        let f = face.build(&StripMeshOpts {
            h_min: 0.16,
            h_max: 0.5,
            ratio: 1.25,
            mirror_symmetric: false,
        });
        let tem_indices = |set: &HybridPortModeSet| -> Vec<usize> {
            (0..set.modes.len())
                .filter(|&i| (set.modes[i].beta_sq / tem_sq - 1.0).abs() <= 1e-9)
                .collect()
        };
        let single = face_set(
            &f,
            k0,
            &HybridPortOpts {
                verify_multiplicity: false,
                ..opts(1)
            },
        );
        let verified = face_set(&f, k0, &opts(1));
        let (n_single, tem) = (tem_indices(&single).len(), tem_indices(&verified));
        let dg = &verified.diagnostics;
        println!(
            "{label}: {} tris; TEM copies single-start {n_single} / verified {}, copies added {}, \
             certified {}, {} verification rounds, clusters {}",
            f.mesh.n_tris(),
            tem.len(),
            dg.repeated_copies,
            dg.multiplicity_certified,
            dg.multiplicity_passes,
            dg.degenerate_clusters
        );
        assert!((1..=n_tem).contains(&n_single));
        assert_eq!(tem.len(), n_tem, "every TEM copy is returned");
        assert_eq!(
            verified.n_propagating,
            single.n_propagating + n_tem - n_single,
            "the verification pass adds exactly the missed copies"
        );
        assert_eq!(dg.repeated_copies, n_tem - n_single);
        assert!(dg.multiplicity_certified);
        assert!(!single.diagnostics.multiplicity_certified);
        assert_eq!(single.diagnostics.repeated_copies, 0);
        assert!(dg.degenerate_clusters >= 1);
        let blocks = assemble_hybrid_blocks_p2(&f.mesh, &f.eps_r).unwrap();
        let m1 = blocks.m1.as_ref();
        for (pos, &i) in tem.iter().enumerate() {
            let a = &verified.modes[i];
            assert!(
                (pairing(m1, &f.mesh, a, a) - a.beta_sq).abs() <= 1e-9 * tem_sq,
                "{label}: TEM copy {i} has xᵀBx ≠ β²"
            );
            for &j in &tem[pos + 1..] {
                let b = &verified.modes[j];
                assert!(
                    (a.beta_sq - b.beta_sq).abs() <= DEGENERATE_REL_TOL * tem_sq,
                    "{label}: the TEM cluster is not exactly repeated: Δβ² = {}",
                    (a.beta_sq - b.beta_sq).abs()
                );
                let rel = pairing(m1, &f.mesh, a, b).abs() / tem_sq;
                println!("  TEM copies {i}, {j} B-pairing {rel:.2e}");
                assert!(
                    rel <= 1e-10,
                    "{label}: copies are not B-orthogonal: {rel:e}"
                );
            }
        }
    }

    let coax = square_coax_face(1.0, 12, 4, eps);
    let k0 = 2.0;
    let scale = k0 * k0 * eps;
    for verify in [false, true] {
        let set = face_set(
            &coax,
            k0,
            &HybridPortOpts {
                verify_multiplicity: verify,
                ..opts(4)
            },
        );
        let clusters: Vec<usize> = (0..set.modes.len() - 1)
            .filter(|&i| {
                (set.modes[i].beta_sq - set.modes[i + 1].beta_sq).abs()
                    <= DEGENERATE_REL_TOL * scale
            })
            .collect();
        println!(
            "square coax verify={verify}: β² = {:?}; degenerate pairs at {clusters:?}; clusters {}, copies added {}",
            set.modes.iter().map(|m| m.beta_sq).collect::<Vec<_>>(),
            set.diagnostics.degenerate_clusters,
            set.diagnostics.repeated_copies
        );
        assert!(clusters.len() >= 2, "a propagating and an evanescent pair");
        assert!(set.diagnostics.degenerate_clusters >= 2);
        if verify {
            assert!(set.diagnostics.multiplicity_certified);
        } else {
            assert!(!set.diagnostics.multiplicity_certified);
            assert_eq!(set.diagnostics.repeated_copies, 0);
        }
        let blocks = assemble_hybrid_blocks_p2(&coax.mesh, &coax.eps_r).unwrap();
        let m1 = blocks.m1.as_ref();
        for &i in &clusters {
            let (a, b) = (&set.modes[i], &set.modes[i + 1]);
            let rel = pairing(m1, &coax.mesh, a, b).abs() / (a.norm * b.norm).abs().sqrt();
            println!("  pair at {i}: B-pairing {rel:.2e}, β² = {:e}", a.beta_sq);
            assert!(
                rel <= 1e-10,
                "degenerate copies are not B-orthogonal: {rel:e}"
            );
            for m in [a, b] {
                let diagonal = pairing(m1, &coax.mesh, m, m);
                let c = m.pairing_scale();
                assert!(
                    ((c * c * diagonal) - c64::new(m.beta_sq, 0.0)).norm()
                        <= 1e-10 * m.beta_sq.abs()
                );
            }
        }
    }
}
