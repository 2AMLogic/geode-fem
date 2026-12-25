//! Cross-backend anisotropic-UPML dielectric-sphere Mie agreement test:
//! Burn vs the JAX reference (issue #173, Epic #88 Phase J.4).
//!
//! Loads `reference/fixtures/sphere_mie_small/jax_baseline.json` — the
//! JAX port of the Phase J.2 NumPy Mie pipeline (`reference/jax/
//! sphere_mie.py`: tensor-ε mass kernel in c128 under `jax.vmap`/`jit`,
//! `BCOO[complex128]` global scatter, eigensolve out-of-graph on host
//! LAPACK ZGGEV) — and asserts Burn agreement sub-stage by sub-stage,
//! mirroring `sphere_mie_numpy_reference.rs`:
//!
//! 1. Schema-level: expected field set, `c128` dtype on the tensor and
//!    eigenvalue fields, and the Phase J.4 **autodiff probe verdict**
//!    fields (`autodiff_jit_ok` / `autodiff_grad_ok` /
//!    `autodiff_grad_finite`) recorded in the fixture.
//! 2. Constitutive: per-tet diagonal UPML tensor vs
//!    `geode_core::assembly::nedelec::build_anisotropic_pml_tensor_diag` at `1e-14` on |Δ|.
//! 3. Spectrum: Burn `FaerComplexEigensolver` vs the JAX-side LAPACK
//!    ZGGEV on the identical complex-symmetric tensor-ε pencil; strict
//!    cross-IR window = the mesh-split TM_1,1 triplet (#160
//!    cluster-closure convention), `Im(λ) < 0` sign scoped to this mesh.
//! 4. J.1 analytic anchor (TM_1,1 re-exported at 1e-9; the 17.0 %
//!    small-mesh error is reported, not asserted — issue #986) and the
//!    `Q > 1.5` tripwire on both sides.
//! 5. Cross-fixture consistency: the JAX snapshot's anchors agree with
//!    the NumPy J.2 snapshot (the two sidecars cannot silently drift).
//!
//! All tests run under default `cargo test -p geode-validation` — the
//! small-mesh (~214-DOF) complex GEVD is well under a second (#158 /
//! #164 precedent). The full-mesh granularity has no JAX snapshot: the
//! JAX-vs-NumPy delta lives entirely in the assembly kernels, which the
//! small mesh exercises completely (see the fixture generator docstring).
//!
//! This is one of two complementary drift gates (#159 / #165 Option A):
//! `.github/workflows/jax-sphere-mie.yml` re-runs the JAX generator and
//! diffs against the committed snapshot; this test exercises the
//! committed snapshot from the Burn side.
//!
//! The constitutive, anchor, drift and spectrum bodies (2–5) are shared
//! with the TF-Java / Julia / NumPy harnesses through
//! `common::sphere_mie_ref` (issue #2051); this file keeps the
//! JAX-specific schema and autodiff checks and one thin `#[test]` per
//! check.

mod common;

use common::sphere_mie_ref::SphereMieBaseline;

const BASELINE: SphereMieBaseline = SphereMieBaseline {
    backend: "JAX",
    file: "jax_baseline.json",
    assert_golden_im_sign: false,
    check_triplet_median_q: true,
    gevd_wall_budget_secs: None,
};

// ---------------------------------------------------------------------------
// Schema-level tests (no eigensolve)
// ---------------------------------------------------------------------------

#[test]
fn jax_mie_fixture_loads_with_expected_schema() {
    let fixture = BASELINE.load();
    assert_eq!(fixture.schema_version, "1");
    assert_eq!(
        fixture.fixture_id,
        "sphere_mie_small/n48_aniso_upml_mie_jax"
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
            "missing input field '{key}' in JAX Mie fixture"
        );
    }
    assert_eq!(fixture.inputs["epsilon_tensor_diag"].dtype, "c128");
    assert_eq!(
        fixture.inputs["epsilon_tensor_diag"].shape.len(),
        2,
        "epsilon_tensor_diag should be declared (n_tets, 3)"
    );
    assert_eq!(fixture.inputs["epsilon_tensor_diag"].shape[1], 3);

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
        // Phase J.4 autodiff probe verdict fields.
        "autodiff_jit_ok",
        "autodiff_grad_ok",
        "autodiff_grad_finite",
        "autodiff_loss_value",
        "autodiff_grad_max_abs_re",
        "autodiff_grad_max_abs_im",
    ] {
        assert!(
            fixture.outputs.contains_key(key),
            "missing output field '{key}' in JAX Mie fixture"
        );
    }
    assert_eq!(fixture.outputs["eigenvalues_lowest_complex"].dtype, "c128");
    assert_eq!(
        fixture.outputs["physical_eigenvalues_complex"].dtype,
        "c128"
    );
}

#[test]
fn jax_mie_autodiff_probe_verdict_is_clean() {
    // The Phase J.4 spec payoff: `jax.grad` must trace the TENSOR-valued
    // complex-ε assembly path with zero custom VJPs. A regression here
    // (grad_ok = 0 in a regenerated fixture) partially reverses the
    // Phase H.3 scalar-isotropic finding and must be filed on #88 + #5.
    let fixture = BASELINE.load();
    assert_eq!(
        fixture.output_scalar("autodiff_jit_ok"),
        1.0,
        "jax.jit failed to lower the tensor-ε complex assembly loss"
    );
    assert_eq!(
        fixture.output_scalar("autodiff_grad_ok"),
        1.0,
        "jax.grad failed through the tensor-ε kernel — partially reverses \
         the Phase H.3 finding; file on #88 + #5"
    );
    assert_eq!(
        fixture.output_scalar("autodiff_grad_finite"),
        1.0,
        "jax.grad gradient through the tensor-ε path contains NaN/inf"
    );
    let g_re = fixture.output_scalar("autodiff_grad_max_abs_re");
    let g_im = fixture.output_scalar("autodiff_grad_max_abs_im");
    assert!(
        g_re.is_finite() && g_re > 0.0,
        "||grad_re||_∞ = {g_re} should be finite and non-trivial"
    );
    assert!(
        g_im.is_finite() && g_im > 0.0,
        "||grad_im||_∞ = {g_im} should be finite and non-trivial \
         (the loss must be sensitive to the absorption axis)"
    );
}

// ---------------------------------------------------------------------------
// Shared Burn-vs-JAX checks (bodies in `common::sphere_mie_ref`)
// ---------------------------------------------------------------------------

#[test]
fn jax_mie_analytic_anchor_matches_mie_roots() {
    BASELINE.check_analytic_anchor_vs_merged_roots();
}

#[test]
fn jax_mie_consistent_with_numpy_small_baseline() {
    BASELINE.check_scalar_anchors_vs_numpy_snapshot();
}

#[test]
fn jax_mie_epsilon_tensor_decodes() {
    BASELINE.check_epsilon_tensor_vs_burn();
}

#[test]
fn jax_mie_small_spectrum_agrees_with_burn() {
    BASELINE.check_spectrum_vs_burn();
}
