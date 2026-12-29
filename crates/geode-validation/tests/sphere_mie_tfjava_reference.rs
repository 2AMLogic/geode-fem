//! Cross-backend anisotropic-UPML dielectric-sphere Mie agreement test:
//! Burn vs the TF-Java reference (issue #174, Epic #88 Phase J.5).
//!
//! Loads `reference/fixtures/sphere_mie_small/tfjava_baseline.json` — the
//! TF-Java port of the Phase J.2 NumPy Mie pipeline
//! (`reference/tf_java/sphere_mie`: per-tet diagonal complex tensor ε
//! carried as two parallel `[nTets, 3]` f64 placeholders through the
//! static graph since TF-Java 1.0.0 has no native c128 typed value,
//! `Re(M)` / `Im(M)` emitted via parallel `scatterNd` calls, fused into
//! a complex128 pencil by `reference/driver/eigensolve_from_sidecar.py
//! --problem sphere-mie` and solved with dense LAPACK ZGGEV) — and
//! asserts Burn agreement sub-stage by sub-stage, mirroring
//! `sphere_mie_jax_reference.rs`:
//!
//! 1. Schema-level: expected field set, `c128` dtype on the tensor and
//!    eigenvalue fields. (No autodiff probe — TF-Java's static graph has
//!    no `grad` surface; the Phase J.5 DX probe is instead the
//!    tensor-constitutive typed-graph friction recorded on #174/#88.)
//! 2. Constitutive: per-tet diagonal UPML tensor vs
//!    `geode_core::assembly::nedelec::build_anisotropic_pml_tensor_diag` at `1e-14` on |Δ|.
//! 3. Spectrum: Burn `FaerComplexEigensolver` vs the TF-Java-side LAPACK
//!    ZGGEV on the identical complex-symmetric tensor-ε pencil; strict
//!    cross-IR window = the mesh-split TM_1,1 triplet (#160
//!    cluster-closure convention), `Im(λ) < 0` sign scoped to this mesh
//!    (no PR #155 canonicalization — deliberate divergence from the
//!    scalar-PML TF-Java fixture).
//! 4. J.1 analytic anchor (TM_1,1 re-exported at 1e-9; the 17.0 %
//!    small-mesh error is reported, not asserted — issue #986) and the
//!    `Q > 1.5` tripwire on both sides.
//! 5. Cross-fixture consistency: the TF-Java snapshot's anchors and
//!    physical eigenvalues agree with the NumPy J.2 snapshot (the two
//!    sidecars cannot silently drift).
//!
//! All tests run under default `cargo test -p geode-validation` — the
//! small-mesh (~214-DOF) complex GEVD is well under a second (#158 /
//! #164 precedent).
//!
//! This is one of two complementary drift gates: the
//! `tfjava-cube-cavity` workflow's `sphere-mie-tfjava` job builds the
//! Maven module, runs the live JVM tensor-ε assembly end-to-end, and
//! hard-gates the resulting eigenvalues against both the NumPy J.2
//! baseline and the committed snapshot; this test exercises the
//! committed snapshot from the Burn side.
//!
//! The constitutive, anchor, scalar-drift and spectrum bodies (2–5) are
//! shared with the JAX / Julia / NumPy harnesses through
//! `common::sphere_mie_ref` (issue #2051); this file
//! keeps the TF-Java-specific schema, physical-band and sign-signature
//! checks and one thin `#[test]` per check.

mod common;

use common::sphere_mie_ref::{SphereMieBaseline, load_numpy_small_fixture};

/// Per-position absolute |Δ| gate for the TF-Java-vs-NumPy physical
/// band (matches the JAX / Julia Mie baseline tolerance and the
/// `gen_tfjava_baseline.py` generation-time assertion).
const TFJAVA_NUMPY_ABS_TOL: f64 = 1.0e-4;

const BASELINE: SphereMieBaseline = SphereMieBaseline {
    backend: "TF-Java",
    file: "tfjava_baseline.json",
    assert_golden_im_sign: false,
    check_triplet_median_q: true,
    gevd_wall_budget_secs: None,
};

// ---------------------------------------------------------------------------
// Schema-level tests (no eigensolve)
// ---------------------------------------------------------------------------

#[test]
fn tfjava_mie_fixture_loads_with_expected_schema() {
    let fixture = BASELINE.load();
    assert_eq!(fixture.schema_version, "1");
    assert_eq!(
        fixture.fixture_id,
        "sphere_mie_small/n48_aniso_upml_mie_tfjava"
    );

    for key in [
        "mesh_path",
        "sigma_0",
        "k0_ref",
        "r_sphere",
        "r_pml_inner",
        "r_buffer",
        "n_index",
        "epsilon_tensor_diag",
    ] {
        assert!(
            fixture.inputs.contains_key(key),
            "missing input field '{key}' in TF-Java Mie fixture"
        );
    }
    assert_eq!(fixture.inputs["epsilon_tensor_diag"].dtype, "c128");
    assert_eq!(
        fixture.inputs["epsilon_tensor_diag"].shape.len(),
        2,
        "epsilon_tensor_diag should be declared (n_tets, 3)"
    );
    assert_eq!(fixture.inputs["epsilon_tensor_diag"].shape[1], 3);

    // Same output contract as the JAX J.4 fixture minus the
    // JAX-specific autodiff probe fields (TF-Java's static graph has no
    // grad surface — the Phase J.5 DX record is the typed-graph
    // tensor-constitutive friction note on #174).
    for key in [
        "n_nodes",
        "n_tets",
        "n_edges",
        "n_interior_edges",
        "spurious_dim",
        "n_spurious_observed",
        "eigenvalues_lowest_complex",
        "physical_eigenvalues_complex",
        "strict_mode_window_len",
        "analytic_tm11_k",
        "lowest_physical_re_k",
        "tm11_rel_err_lowest",
        "q_factor_lowest_physical",
        "q_median_tm11_triplet",
        "sigma_zero_lowest_physical_re",
    ] {
        assert!(
            fixture.outputs.contains_key(key),
            "missing output field '{key}' in TF-Java Mie fixture"
        );
    }
    assert_eq!(fixture.outputs["eigenvalues_lowest_complex"].dtype, "c128");
    assert_eq!(
        fixture.outputs["physical_eigenvalues_complex"].dtype,
        "c128"
    );
}

// ---------------------------------------------------------------------------
// TF-Java-specific checks (no Burn eigensolve)
// ---------------------------------------------------------------------------

#[test]
fn tfjava_mie_physical_eigenvalues_agree_with_numpy_canonical() {
    // Per-position physical-band pin against the canonical NumPy J.2
    // baseline at 1e-4 absolute |Δ| — same direct (no conjugate
    // freedom) comparison the CI sphere-mie-tfjava job enforces on the
    // live JVM output. Unlike the scalar-PML TF-Java fixture there is
    // NO sign canonicalization: both fixtures carry the tensor
    // pencil's native Im(λ) < 0 on this mesh, so the diff is strict.
    let tfjava = BASELINE.load();
    let numpy = load_numpy_small_fixture();

    let tf_phys = tfjava
        .output_c128("physical_eigenvalues_complex")
        .expect("TF-Java physical_eigenvalues_complex decodes");
    let np_phys = numpy
        .output_c128("physical_eigenvalues_complex")
        .expect("NumPy physical_eigenvalues_complex decodes");

    let n_compare = std::cmp::min(tf_phys.data.len(), np_phys.data.len());
    assert!(
        n_compare > 0,
        "no physical eigenvalues to compare between TF-Java and NumPy"
    );

    let mut max_abs = 0.0_f64;
    let mut idx_max = 0usize;
    for (i, (t, n)) in tf_phys
        .data
        .iter()
        .zip(np_phys.data.iter())
        .enumerate()
        .take(n_compare)
    {
        let diff = (t - n).norm();
        if diff > max_abs {
            max_abs = diff;
            idx_max = i;
        }
        assert!(
            diff < TFJAVA_NUMPY_ABS_TOL,
            "physical[{i}]: |Δ| = {diff:.3e} exceeds {TFJAVA_NUMPY_ABS_TOL:.0e} \
             (TF-Java = {} {:+}j, NumPy = {} {:+}j)",
            t.re,
            t.im,
            n.re,
            n.im
        );
    }

    eprintln!(
        "sphere_mie_small TF-Java vs NumPy canonical agreement: max |Δ| = \
         {max_abs:.3e} at idx {idx_max} over {n_compare} physical modes \
         (tol = {TFJAVA_NUMPY_ABS_TOL:.0e})"
    );
}

#[test]
fn tfjava_mie_physical_eigenvalues_have_tensor_pencil_signature() {
    // Fixture-side sanity on the sign convention: with σ₀ > 0 the
    // anisotropic UPML tensor pencil's physical modes carry
    // Re(λ) > 0 and Im(λ) < 0 on this small mesh — the OPPOSITE
    // Im-sign of the scalar-PML TF-Java fixture (which canonicalizes
    // to Im(λ) > 0 per PR #155). A regenerated fixture that silently
    // re-applied the PR #155 flip would fail here before reaching the
    // eigensolve cross-checks.
    let fixture = BASELINE.load();

    let sigma_0 = fixture.input_f64("sigma_0");
    assert!(
        sigma_0 > 0.0,
        "canonical TF-Java Mie fixture should carry σ₀ > 0 (got {sigma_0})"
    );

    let physical = fixture
        .output_c128("physical_eigenvalues_complex")
        .expect("physical_eigenvalues_complex decodes");
    assert!(
        !physical.data.is_empty(),
        "no physical eigenvalues recorded in TF-Java Mie fixture"
    );
    for (i, lam) in physical.data.iter().enumerate() {
        assert!(
            lam.re > 0.0,
            "physical[{i}] has Re(λ) = {} ≤ 0 — should be oscillatory",
            lam.re
        );
        assert!(
            lam.im < 0.0,
            "physical[{i}] has Im(λ) = {} ≥ 0 — the small-mesh tensor \
             pencil's physical modes carry Im(λ) < 0 (no PR #155 \
             canonicalization on the Mie chain)",
            lam.im
        );
    }
}

// ---------------------------------------------------------------------------
// Shared Burn-vs-TF-Java checks (bodies in `common::sphere_mie_ref`)
// ---------------------------------------------------------------------------

#[test]
fn tfjava_mie_analytic_anchor_matches_mie_roots() {
    BASELINE.check_analytic_anchor_vs_merged_roots();
}

#[test]
fn tfjava_mie_consistent_with_numpy_small_baseline() {
    BASELINE.check_scalar_anchors_vs_numpy_snapshot();
}

#[test]
fn tfjava_mie_epsilon_tensor_decodes() {
    BASELINE.check_epsilon_tensor_vs_burn();
}

#[test]
fn tfjava_mie_small_spectrum_agrees_with_burn() {
    BASELINE.check_spectrum_vs_burn();
}
