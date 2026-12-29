//! Shared Burn-side pipelines for the `sphere_pec_*_reference.rs` (Issue #1317),
//! `sphere_mie_*_reference.rs` and `cube_cavity_*_reference.rs` (Issue #1360)
//! harnesses, and the tolerance / tensor helpers shared by the
//! `nedelec_local_numpy_reference.rs` and `p1_local_numpy_reference.rs`
//! local-element harnesses (Issue #1651).
//!
//! Each integration test is its own binary, so any item a given harness does
//! not read would warn; the module-level `allow(dead_code)` covers that.
//! `BackendTolerances` (Issue #1401) is the 4-field f64/f32 table shared by
//! the julia/onnx/tfjava harnesses. The jax harness keeps its own 4-field
//! table: it checks a different field set (`spectrum_abs` in place of
//! `symmetry_abs`) under tighter bounds, so it cannot reuse this one. The onnx
//! and tfjava harnesses (Issue #1393) also share their stage bodies here,
//! parameterised on a [`Sidecar`]; each of those files is reduced to thin
//! `#[test]` wrappers. `CubeCavityTolerances` (Issue #1656) is the 2-field
//! table shared by the cube-cavity jax/onnx baseline harnesses, whose whole
//! comparison body (`compare_burn_cube_cavity_to_baseline`) also lives here.
//! The small-mesh `sphere_mie_*_reference.rs` harnesses (jax / tfjava /
//! julia_small / numpy) likewise share their Burn-side check bodies in
//! the [`sphere_mie_ref`] submodule (Issue #2051), parameterised on a
//! [`sphere_mie_ref::SphereMieBaseline`].
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// ---- Discrete de Rham reference harness body (issue #1667) ----

/// Shared test body for `derham_numpy_reference.rs` /
/// `derham_julia_reference.rs`: canonical-schema check, cell counts,
/// bit-exact CSR cross-checks, exactness identities and the Euler
/// rank pin, parameterised by fixture file name and `fixture_id`.
pub mod derham_ref;

// ---- Small-mesh sphere-Mie reference harness bodies (issue #2051) ----

/// Shared test bodies for the `sphere_mie_jax_reference.rs` /
/// `sphere_mie_tfjava_reference.rs` / `sphere_mie_julia_small_reference.rs`
/// / `sphere_mie_numpy_reference.rs` harnesses: ε-tensor vs Burn, the
/// TM_1,1 analytic anchor, the scalar anchors vs the NumPy snapshot and
/// the spectrum vs Burn, parameterised on a [`SphereMieBaseline`].
pub mod sphere_mie_ref;

use burn::prelude::Backend;
use burn::tensor::backend::BackendTypes;
use burn::tensor::{DType, Tensor, TensorData};
use faer::Mat;
use num_complex::Complex64;

use geode_core::analytic::mie::{MiePolarisation, MieRoot};
use geode_core::assembly::nedelec::{
    assemble_global_nedelec_with_anisotropic_epsilon, assemble_global_nedelec_with_epsilon,
    build_anisotropic_pml_tensor_diag, build_epsilon_r, burn_complex_mass_to_faer,
    sphere_n_interior_nodes, sphere_pec_interior_edges, sphere_pec_node_interior_mask,
    spurious_dim_from_derham, tet_centroids,
};
use geode_core::assembly::p1::{assemble_global_p1, upload_mesh};
use geode_core::eigen::dense::{
    EigenSolver, FaerDenseEigensolver, apply_dirichlet_bc, burn_matrix_to_faer, cube_interior_mask,
};
use geode_core::mesh::{R_BUFFER, SphereFixture, cube_tet_mesh, read_sphere_fixture};
use geode_core::testing::{TestBackend, device_tolerances, test_device};
use geode_util::compare::MixedTol;
use geode_util::eigen::dense_lowest_eigenvalues;
use geode_util::fixture::{
    fixture_array_f64, fixture_array_usize, fixture_scalar_usize, flatten_numeric,
};
use geode_util::math::{frobenius_norm, symmetry_residual};
use geode_validation::{Fixture, FixtureFormat};

type B = TestBackend;

/// Per-backend tolerance envelope for the julia/onnx/tfjava sphere-PEC
/// harnesses, selected by the active device's float dtype.
#[derive(Debug, Clone, Copy)]
pub struct BackendTolerances {
    /// Relative tolerance on K_int / M_int Frobenius norms.
    pub frobenius_rel: f64,
    /// Per-entry absolute tolerance on K_int / M_int diagonals.
    pub diagonal_abs: f64,
    /// Relative tolerance on the lowest 5 physical eigenvalues (Epic #88 AC).
    pub eigenvalue_rel: f64,
    /// Per-entry absolute on symmetry residuals.
    pub symmetry_abs: f64,
}

const F64_TOLERANCES: BackendTolerances = BackendTolerances {
    frobenius_rel: 1e-4,
    diagonal_abs: 1e-5,
    eigenvalue_rel: 1e-5, // Epic #88 cross-IR floor for physical modes
    symmetry_abs: 1e-10,
};

const F32_TOLERANCES: BackendTolerances = BackendTolerances {
    frobenius_rel: 5e-4,
    diagonal_abs: 5e-5,
    eigenvalue_rel: 5e-4,
    symmetry_abs: 1e-6,
};

impl BackendTolerances {
    /// Tolerance envelope for the active backend device, selected by the
    /// device's float dtype (tight f64 on ndarray/wgpu<f64>/metal<f64>,
    /// looser f32 otherwise).
    pub fn for_device<B: Backend>(device: &B::Device) -> Self {
        device_tolerances::<B, BackendTolerances>(
            device,
            &[
                ("", DType::F64, F64_TOLERANCES),
                ("", DType::F32, F32_TOLERANCES),
            ],
        )
        .expect("a tolerance case must match the active backend dtype")
    }
}

pub struct BurnPipeline {
    pub n_nodes: usize,
    pub n_tets: usize,
    pub epsilon_r: Vec<f64>,
    pub n_edges: usize,
    pub n_interior_edges: usize,
    pub spurious_dim: usize,
    pub k_int: Mat<f64>,
    pub m_int: Mat<f64>,
}

pub fn run_burn_pipeline() -> BurnPipeline {
    let fixture = read_sphere_fixture().expect("fixture load");
    let n_nodes = fixture.mesh.n_nodes();
    let n_tets = fixture.mesh.n_tets();

    let epsilon_r = build_epsilon_r(&fixture.tet_physical_tags, 1.5);

    let edges = fixture.mesh.edges();
    let n_edges = edges.len();
    let (tet_edge_idx, tet_edge_sign) = fixture.mesh.tet_edge_tables();

    let (mask_edges, interior_mask) = sphere_pec_interior_edges(&fixture.mesh, R_BUFFER);
    assert_eq!(mask_edges.len(), n_edges, "Burn-side edge mask shape");
    let n_interior_edges = interior_mask.iter().filter(|&&b| b).count();

    let node_interior_mask = sphere_pec_node_interior_mask(&fixture.mesh, R_BUFFER);
    let spurious_dim = spurious_dim_from_derham(&fixture.mesh, &interior_mask, &node_interior_mask);

    let device = <B as BackendTypes>::Device::default();
    let (nodes_t, tets_t) = upload_mesh::<B>(&fixture.mesh, &device);
    let sys = assemble_global_nedelec_with_epsilon(
        nodes_t,
        tets_t,
        &tet_edge_idx,
        &tet_edge_sign,
        n_edges,
        &epsilon_r,
    );

    let k_full = burn_matrix_to_faer(sys.k);
    let m_full = burn_matrix_to_faer(sys.m);
    let (k_int, m_int) = apply_dirichlet_bc(k_full.as_ref(), m_full.as_ref(), &interior_mask)
        .expect("Dirichlet BC reduction");

    BurnPipeline {
        n_nodes,
        n_tets,
        epsilon_r,
        n_edges,
        n_interior_edges,
        spurious_dim,
        k_int,
        m_int,
    }
}

// ---- Burn Mie / UPML pipeline (Issue #1360) ----

pub struct BurnMiePipeline {
    pub n_nodes: usize,
    pub n_tets: usize,
    pub n_edges: usize,
    pub n_interior_edges: usize,
    pub spurious_dim: usize,
    /// Row-major flattened (tet, axis) diagonal tensor — matches the
    /// fixture's `epsilon_tensor_diag` on-disk layout.
    pub epsilon_tensor_diag_flat: Vec<Complex64>,
    pub k_int_complex: faer::Mat<faer::c64>,
    pub m_int_complex: faer::Mat<faer::c64>,
}

pub fn run_burn_mie_pipeline(
    fixture: &SphereFixture,
    sigma_0: f64,
    n_index: f64,
    k0_ref: f64,
) -> BurnMiePipeline {
    let n_nodes = fixture.mesh.n_nodes();
    let n_tets = fixture.mesh.n_tets();

    let centroids = tet_centroids(&fixture.mesh);
    let eps_aniso = build_anisotropic_pml_tensor_diag(
        &fixture.tet_physical_tags,
        &centroids,
        n_index,
        sigma_0,
        k0_ref,
    );
    let epsilon_tensor_diag_flat: Vec<Complex64> =
        geode_util::convert::flatten_complex_rows(&eps_aniso);

    let edges = fixture.mesh.edges();
    let n_edges = edges.len();
    let (tet_idx, tet_sign) = fixture.mesh.tet_edge_tables();

    let (mask_edges, interior_mask) = sphere_pec_interior_edges(&fixture.mesh, R_BUFFER);
    assert_eq!(mask_edges.len(), n_edges, "Burn-side edge mask shape");
    let n_interior_edges = interior_mask.iter().filter(|&&b| b).count();
    let spurious_dim = sphere_n_interior_nodes(&fixture.mesh, R_BUFFER);

    let device = <B as BackendTypes>::Device::default();
    let (nodes_t, tets_t) = upload_mesh::<B>(&fixture.mesh, &device);
    let sys = assemble_global_nedelec_with_anisotropic_epsilon(
        nodes_t, tets_t, &tet_idx, &tet_sign, n_edges, &eps_aniso,
    );

    let k_full = burn_matrix_to_faer(sys.k);
    let m_complex_full = burn_complex_mass_to_faer(sys.m_re, sys.m_im);

    let dummy_zero = faer::Mat::<f64>::zeros(k_full.nrows(), k_full.ncols());
    let (k_int, _) = apply_dirichlet_bc(k_full.as_ref(), dummy_zero.as_ref(), &interior_mask)
        .expect("Dirichlet BC reduction (K)");

    let interior_idx: Vec<usize> = interior_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| if b { Some(i) } else { None })
        .collect();
    let dim = interior_idx.len();
    let m_int_complex = faer::Mat::<faer::c64>::from_fn(dim, dim, |i, j| {
        m_complex_full[(interior_idx[i], interior_idx[j])]
    });
    let k_int_complex =
        faer::Mat::<faer::c64>::from_fn(dim, dim, |i, j| faer::c64::new(k_int[(i, j)], 0.0));

    BurnMiePipeline {
        n_nodes,
        n_tets,
        n_edges,
        n_interior_edges,
        spurious_dim,
        epsilon_tensor_diag_flat,
        k_int_complex,
        m_int_complex,
    }
}

// ---- Burn cube-cavity pipeline (Issue #1360) ----

/// Run the Burn cube-cavity pipeline for given `n` (programmatic mesh)
/// and `side`. Returns `(lowest_k_eigenvalues, trace(K_int),
/// trace(M_int))`.
pub fn burn_cube_cavity(n: usize, side: f64, k: usize) -> (Vec<f64>, f64, f64) {
    let device = <B as BackendTypes>::Device::default();
    let mesh = cube_tet_mesh(n, side);
    let (nodes, tets) = upload_mesh::<B>(&mesh, &device);
    let sys = assemble_global_p1(nodes, tets, mesh.n_nodes());
    let k_mat = burn_matrix_to_faer(sys.k);
    let m_mat = burn_matrix_to_faer(sys.m);
    let mask = cube_interior_mask(&mesh.nodes, side);
    let (k_int, m_int) =
        apply_dirichlet_bc(k_mat.as_ref(), m_mat.as_ref(), &mask).expect("BC reduction");

    let n_int = k_int.nrows();
    let trk: f64 = (0..n_int).map(|i| k_int[(i, i)]).sum();
    let trm: f64 = (0..n_int).map(|i| m_int[(i, i)]).sum();

    let eigvals = FaerDenseEigensolver
        .smallest_eigenvalues(k_int.as_ref(), m_int.as_ref(), k)
        .expect("eigensolve");
    (eigvals, trk, trm)
}

// ---- Cube-cavity baseline cross-check harness (Issue #1656) ----
//
// Shared verbatim by `cube_cavity_jax_reference.rs` and
// `cube_cavity_onnx_reference.rs`, which were near-verbatim mirrors
// (~120 of ~131 code lines identical). Each harness keeps only its
// fixture path, expected `fixture_id`, diff-artifact name and thin
// `#[test]` wrappers.

/// Per-backend tolerance envelope for the cube-cavity jax/onnx baseline
/// harnesses, selected by the active device's float dtype.
#[derive(Debug, Clone, Copy)]
pub struct CubeCavityTolerances {
    /// Absolute tolerance on the lowest-5 eigenvalues (n=4 JAX fixture:
    /// ~5e-5 relative at the lowest mode; n=10 ONNX fixture: ~5e-7
    /// relative), above f32 accumulation, tight enough to catch a real
    /// regression.
    pub eigvals_abs: f64,
    /// Absolute tolerance on trace(K_int) / trace(M_int) — pure assembly
    /// readbacks (Burn `upload_mesh` f32-truncation friction, whiteroom #5).
    pub trace_abs: f64,
}

const CUBE_CAVITY_F64_TOLERANCES: CubeCavityTolerances = CubeCavityTolerances {
    eigvals_abs: 5.0e-5,
    trace_abs: 1.0e-5,
};

const CUBE_CAVITY_F32_TOLERANCES: CubeCavityTolerances = CubeCavityTolerances {
    eigvals_abs: 5.0e-3,
    trace_abs: 1.0e-3,
};

impl CubeCavityTolerances {
    /// Tolerance envelope for the active backend device, selected by the
    /// device's float dtype.
    pub fn for_device<B: Backend>(device: &B::Device) -> Self {
        device_tolerances::<B, CubeCavityTolerances>(
            device,
            &[
                ("", DType::F64, CUBE_CAVITY_F64_TOLERANCES),
                ("", DType::F32, CUBE_CAVITY_F32_TOLERANCES),
            ],
        )
        .expect("a tolerance case must match the active backend dtype")
    }
}

/// Load-time smoke test shared by the cube-cavity baseline harnesses: the
/// canonical loader must accept the fixture, the `fixture_id` must match,
/// and the expected output/input fields and eigenvalue shape must be
/// present. No Burn pipeline, no faer.
pub fn assert_cube_cavity_baseline_fixture_schema(
    fixture_path: &Path,
    expected_fixture_id: &str,
    baseline_label: &str,
) {
    let fixture = Fixture::load_from(fixture_path, FixtureFormat::Json)
        .unwrap_or_else(|e| panic!("{baseline_label} baseline fixture should load: {e:?}"));
    assert_eq!(fixture.schema_version, "1");
    assert_eq!(fixture.fixture_id, expected_fixture_id);
    for field in ["eigenvalues", "k_diag_sum", "m_diag_sum"] {
        assert!(
            fixture.outputs.contains_key(field),
            "{baseline_label} baseline fixture missing output `{field}`"
        );
    }
    for field in ["n", "side"] {
        assert!(
            fixture.inputs.contains_key(field),
            "{baseline_label} baseline fixture missing input `{field}`"
        );
    }

    let eigvals = fixture
        .output_f64("eigenvalues")
        .expect("eigenvalues field");
    assert_eq!(eigvals.shape, &[5]);
    assert_eq!(eigvals.numel(), 5);
}

/// Full Burn-vs-external-baseline cross-check shared by the cube-cavity
/// jax/onnx harnesses: runs `burn_cube_cavity` at the fixture's `n` /
/// `side`, relaxes the fixture's per-field `tolerance_abs` to the
/// backend-aware envelope, compares through the canonical
/// `compare_against` path, always writes the diff artifact (pass or
/// fail) so the friction-mining loop has it even on green runs, and
/// panics with the per-field report on failure.
pub fn compare_burn_cube_cavity_to_baseline(
    fixture_path: &Path,
    baseline_label: &str,
    diff_artifact_name: &str,
) {
    let fixture = Fixture::load_from(fixture_path, FixtureFormat::Json)
        .unwrap_or_else(|e| panic!("load {}: {e:?}", fixture_path.display()));

    let n = fixture.input_i64("n") as usize;
    let side = fixture.input_f64("side");
    eprintln!(
        "{baseline_label} baseline fixture id = {}, n = {n}, side = {side}",
        fixture.fixture_id
    );

    let expected_eigvals = fixture
        .output_f64("eigenvalues")
        .expect("eigenvalues field");
    let n_eigs = expected_eigvals.numel();

    let (eigvals, trk, trm) = burn_cube_cavity(n, side, n_eigs);

    // Build the actual-outputs map for the canonical comparator. We
    // also relax the fixture's per-field `tolerance_abs` to our
    // backend-aware override before calling `compare_against` so the
    // diff artifact reflects the actually-enforced bound (the original
    // fixture tolerances target the external in-tree cross-check at
    // ~1e-13–1e-15, which Burn cannot honor through its f32 upload path).
    let mut actual = BTreeMap::new();
    actual.insert("eigenvalues".to_string(), eigvals.clone());
    actual.insert("k_diag_sum".to_string(), vec![trk]);
    actual.insert("m_diag_sum".to_string(), vec![trm]);

    let device = <B as BackendTypes>::Device::default();
    let tol = CubeCavityTolerances::for_device::<B>(&device);
    eprintln!(
        "backend = {}, eigvals_abs_tol = {:.0e}, trace_abs_tol = {:.0e}",
        B::name(&device),
        tol.eigvals_abs,
        tol.trace_abs
    );

    let mut relaxed = fixture.clone();
    if let Some(field) = relaxed.outputs.get_mut("eigenvalues") {
        field.tolerance_abs = tol.eigvals_abs;
    }
    if let Some(field) = relaxed.outputs.get_mut("k_diag_sum") {
        field.tolerance_abs = tol.trace_abs;
    }
    if let Some(field) = relaxed.outputs.get_mut("m_diag_sum") {
        field.tolerance_abs = tol.trace_abs;
    }

    let report = geode_validation::compare_against(&relaxed, &actual);

    // Always write the diff artifact (pass or fail) so the
    // friction-mining loop has the artifact even on green runs.
    let artifact_path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(diff_artifact_name);
    let _ = report.write_diff_artifact(&artifact_path);

    // Pretty-print eigenvalues for the green-run log.
    eprintln!(
        "trace(K_int): expected = {:.6e}, got = {:.6e}",
        flatten_numeric(&fixture.outputs["k_diag_sum"].data)[0],
        trk,
    );
    eprintln!(
        "trace(M_int): expected = {:.6e}, got = {:.6e}",
        flatten_numeric(&fixture.outputs["m_diag_sum"].data)[0],
        trm,
    );
    eprintln!("Eigenvalue comparison (lowest {n_eigs}):");
    for (i, (got, expected)) in eigvals.iter().zip(expected_eigvals.data.iter()).enumerate() {
        let abs_err = (got - expected).abs();
        let rel_err = abs_err / expected.abs().max(1.0);
        eprintln!(
            "  λ[{i}]  expected = {expected:.6e}  got = {got:.6e}  abs = {abs_err:.3e}  rel = {rel_err:.3e}"
        );
    }

    if !report.passed {
        panic!(
            "Burn cube-cavity disagrees with {baseline_label} baseline; \
             diff artifact at {} (n_failures = {}); \
             per-field report = {:#?}",
            artifact_path.display(),
            report.n_failures(),
            report.fields
        );
    }
}

// ---- Sidecar harness (onnx / tfjava, Issue #1393) ----

/// One reference-sidecar harness: which sidecar file to load and how to name
/// it in assertion and log messages.
#[derive(Debug, Clone, Copy)]
pub struct Sidecar {
    /// Short lowercase name, e.g. `onnx` (used in log lines).
    pub name: &'static str,
    /// Uppercase name for the printed spectrum header, e.g. `ONNX`.
    pub display: &'static str,
    /// Sidecar file under `sphere_pec/`, e.g. `onnx_sidecar.json`.
    pub file: &'static str,
    /// Expected `fixture_id` in the sidecar.
    pub fixture_id: &'static str,
}

fn numpy_fixture_path() -> PathBuf {
    geode_validation::fixture_path("sphere_pec/baseline.json")
}

fn load_numpy() -> Fixture {
    Fixture::load_from(&numpy_fixture_path(), FixtureFormat::Json)
        .expect("baseline.json should load")
}

impl Sidecar {
    fn path(&self) -> PathBuf {
        geode_validation::fixture_path(format!("sphere_pec/{}", self.file))
    }

    fn load(&self) -> Fixture {
        Fixture::load_from(&self.path(), FixtureFormat::Json)
            .unwrap_or_else(|e| panic!("{} should load: {e:?}", self.file))
    }

    /// Fixture schema validation: id, version and required structural outputs.
    pub fn check_schema(&self) {
        let fixture = self.load();
        assert_eq!(fixture.fixture_id, self.fixture_id);
        assert_eq!(fixture.schema_version, "1");

        for expected in [
            "n_nodes",
            "n_tets",
            "n_edges",
            "n_interior_edges",
            "k_int_frobenius",
            "m_int_frobenius",
        ] {
            assert!(
                fixture.outputs.contains_key(expected),
                "{} missing required output `{expected}`",
                self.file
            );
        }
    }

    /// Non-eigensolve sub-stages: mesh shape, edge count, PEC mask, compared
    /// against the structural metadata in the sidecar placeholder fixture
    /// (which echoes the NumPy baseline values).
    pub fn check_mesh_substages(&self) {
        let sidecar = self.load();
        let burn = run_burn_pipeline();

        // 1. Mesh shape — integer equality.
        let n_nodes_ref = sidecar.output_f64("n_nodes").unwrap().data[0];
        let n_tets_ref = sidecar.output_f64("n_tets").unwrap().data[0];
        assert_eq!(burn.n_nodes, n_nodes_ref as usize, "n_nodes");
        assert_eq!(burn.n_tets, n_tets_ref as usize, "n_tets");

        // 2. Global edge count.
        let n_edges_ref = sidecar.output_f64("n_edges").unwrap().data[0];
        assert_eq!(burn.n_edges, n_edges_ref as usize, "n_edges");

        // 3. Interior edge count (after PEC elimination).
        let n_int_ref = sidecar.output_f64("n_interior_edges").unwrap().data[0];
        assert_eq!(
            burn.n_interior_edges, n_int_ref as usize,
            "n_interior_edges"
        );

        eprintln!(
            "sphere_pec_{} mesh: n_nodes={}, n_tets={}, n_edges={}, n_interior_edges={}, spurious_dim={}",
            self.name,
            burn.n_nodes,
            burn.n_tets,
            burn.n_edges,
            burn.n_interior_edges,
            burn.spurious_dim
        );
    }

    /// Assembly sub-stages: K_int / M_int Frobenius norms, per-DOF diagonals
    /// and symmetry residuals, compared against the NumPy baseline (the
    /// sidecar placeholder has no matrix data).
    pub fn check_assembly_vs_numpy(&self) {
        let numpy_fixture = load_numpy();
        let burn = run_burn_pipeline();

        let device = Default::default();
        let tol = BackendTolerances::for_device::<B>(&device);

        eprintln!(
            "sphere_pec_{} assembly: backend={}, frobenius_rel={:.0e}, diagonal_abs={:.0e}",
            self.name,
            B::name(&device),
            tol.frobenius_rel,
            tol.diagonal_abs,
        );

        // 5a. Frobenius norms (compared to NumPy baseline, same cross-check
        //     target that the sidecar CI eigensolve driver uses).
        let want_kf = numpy_fixture.output_f64("k_int_frobenius").unwrap().data[0];
        let got_kf = frobenius_norm(burn.k_int.as_ref());
        let rel_kf = (got_kf - want_kf).abs() / want_kf.abs().max(1.0);
        assert!(
            rel_kf < tol.frobenius_rel,
            "K_int Frobenius: rel err {rel_kf:.3e} exceeds {:.0e} \
             (Burn={got_kf:.6e}, NumPy={want_kf:.6e})",
            tol.frobenius_rel
        );

        let want_mf = numpy_fixture.output_f64("m_int_frobenius").unwrap().data[0];
        let got_mf = frobenius_norm(burn.m_int.as_ref());
        let rel_mf = (got_mf - want_mf).abs() / want_mf.abs().max(1.0);
        assert!(
            rel_mf < tol.frobenius_rel,
            "M_int Frobenius: rel err {rel_mf:.3e} exceeds {:.0e} \
             (Burn={got_mf:.6e}, NumPy={want_mf:.6e})",
            tol.frobenius_rel
        );

        // 5b. Symmetry residuals.
        let got_k_sym = symmetry_residual(burn.k_int.as_ref());
        let got_m_sym = symmetry_residual(burn.m_int.as_ref());
        assert!(
            got_k_sym < tol.symmetry_abs,
            "K_int symmetry residual {got_k_sym:.3e} exceeds {:.0e}",
            tol.symmetry_abs
        );
        assert!(
            got_m_sym < tol.symmetry_abs,
            "M_int symmetry residual {got_m_sym:.3e} exceeds {:.0e}",
            tol.symmetry_abs
        );

        // 5c. Per-DOF diagonals (sorted; Burn and NumPy use lexicographic
        //     edge ordering so they agree directly, but we sort for
        //     robustness).
        let golden_k_diag = numpy_fixture.output_f64("k_int_diag").unwrap();
        let golden_m_diag = numpy_fixture.output_f64("m_int_diag").unwrap();
        assert_eq!(
            golden_k_diag.data.len(),
            burn.k_int.nrows(),
            "K_int diagonal length mismatch (Burn vs NumPy)"
        );

        let max_kd = sorted_diag_max_abs_err(&burn.k_int, &golden_k_diag.data);
        assert!(
            max_kd < tol.diagonal_abs,
            "K_int sorted-diagonal max-abs err {max_kd:.3e} exceeds {:.0e}",
            tol.diagonal_abs
        );

        let max_md = sorted_diag_max_abs_err(&burn.m_int, &golden_m_diag.data);
        assert!(
            max_md < tol.diagonal_abs,
            "M_int sorted-diagonal max-abs err {max_md:.3e} exceeds {:.0e}",
            tol.diagonal_abs
        );

        eprintln!(
            "Assembly agreement (Burn vs NumPy, proxy for {} gate): \
             K Frobenius rel={rel_kf:.3e}, M Frobenius rel={rel_mf:.3e}, \
             K diag max-abs={max_kd:.3e}, M diag max-abs={max_md:.3e}",
            self.display
        );
    }

    /// Eigensolve-touching: compare Burn-side physical eigenvalues against
    /// the NumPy baseline.
    pub fn check_spectrum_vs_numpy(&self) {
        let numpy_fixture = load_numpy();
        let burn = run_burn_pipeline();

        let device = Default::default();
        let tol = BackendTolerances::for_device::<B>(&device);

        eprintln!(
            "sphere_pec_{} spectrum: backend={}, eigenvalue_rel={:.0e}",
            self.name,
            B::name(&device),
            tol.eigenvalue_rel,
        );

        // Physical eigenvalues from the NumPy baseline.
        let golden_physical = numpy_fixture.output_f64("physical_eigenvalues").unwrap();
        let n_physical = golden_physical.data.len();

        // Compute Burn-side spectrum (dense QZ, faer 0.24).
        let n_request = burn.spurious_dim + 8;
        let burn_spectrum =
            dense_lowest_eigenvalues(burn.k_int.as_ref(), burn.m_int.as_ref(), n_request)
                .expect("dense eigensolve of the sphere-PEC pencil");

        // n_spurious from the NumPy baseline (algebraic d⁰-rank, Issue #124).
        let n_sp = numpy_fixture
            .output_f64("n_spurious_observed")
            .unwrap()
            .data[0] as usize;

        // Integer cross-check: Burn spurious_dim must match NumPy.
        assert_eq!(
            burn.spurious_dim, n_sp,
            "n_spurious: Burn={}, NumPy={}",
            burn.spurious_dim, n_sp
        );

        assert!(
            n_sp + n_physical <= burn_spectrum.len(),
            "spectrum too short: n_spurious={n_sp}, n_physical={n_physical}, \
             spectrum_len={}",
            burn_spectrum.len()
        );
        let burn_physical = &burn_spectrum[n_sp..n_sp + n_physical];

        // Physical eigenvalues — 1e-5 relative (Epic #88 cross-IR floor).
        for (i, (got, want)) in burn_physical
            .iter()
            .zip(golden_physical.data.iter())
            .enumerate()
        {
            let rel = (got - want).abs() / want.abs().max(1.0);
            assert!(
                rel < tol.eigenvalue_rel,
                "physical[{i}]: rel err {rel:.3e} exceeds {:.0e} \
                 (Burn={got:.8e}, NumPy={want:.8e})",
                tol.eigenvalue_rel
            );
        }

        // Spurious→physical gap diagnostic.
        if n_sp >= 1 && n_sp < burn_spectrum.len() {
            let a = burn_spectrum[n_sp - 1].abs();
            let b = burn_spectrum[n_sp].abs();
            let ratio = if a > 0.0 { b / a } else { f64::INFINITY };
            assert!(
                ratio.is_finite() && ratio >= 10.0,
                "spurious→physical ratio {ratio:.3e} below 10× floor"
            );
            eprintln!("spurious→physical gap ratio (Burn): {ratio:.3e}");
        }

        eprintln!(
            "Burn vs NumPy spectrum agreement (proxy for {} gate): \
             lowest {} physical within {:.0e} relative.",
            self.display, n_physical, tol.eigenvalue_rel
        );
        println!(
            "SPHERE_PEC_{} physical eigenvalues (Burn vs NumPy baseline):",
            self.display
        );
        for (i, (got, want)) in burn_physical
            .iter()
            .zip(golden_physical.data.iter())
            .enumerate()
        {
            let rel = (got - want).abs() / want.abs().max(1.0);
            println!("  physical[{i}]: Burn={got:.10e}  NumPy={want:.10e}  rel={rel:.2e}");
        }
    }
}

/// Max absolute error between the sorted diagonal of `mat` and the sorted
/// reference diagonal `want`.
fn sorted_diag_max_abs_err(mat: &Mat<f64>, want: &[f64]) -> f64 {
    let mut got: Vec<f64> = (0..mat.nrows()).map(|i| mat[(i, i)]).collect();
    let mut want = want.to_vec();
    got.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    want.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    got.iter()
        .zip(want.iter())
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()))
}

// ---- Local-element harness helpers (nedelec_local / p1_local, Issue #1651) ----

/// Backend-aware tolerances for the local-element harnesses, selected by
/// the device's float dtype.
pub fn active_tolerances() -> MixedTol {
    device_tolerances::<B, MixedTol>(
        &test_device(),
        &[
            // f64 path — issue #90 / #117 acceptance criterion.
            (
                "",
                DType::F64,
                MixedTol {
                    rel: 1.0e-10,
                    abs: 1.0e-12,
                },
            ),
            // f32 GPU path — looser bound per #88 dtype-honesty friction.
            (
                "",
                DType::F32,
                MixedTol {
                    rel: 5.0e-5,
                    abs: 1.0e-6,
                },
            ),
        ],
    )
    .expect("a tolerance case must match the active backend dtype")
}

/// True when the active backend stores floats as f64 (ndarray / wgpu<f64>
/// / metal<f64>); false for f32 backends (e.g. cuda). Replaces the former
/// `device_info().backend == "ndarray"` name check, which is wrong now
/// that the default test backend is f64 regardless of vendor.
pub fn device_is_f64() -> bool {
    Tensor::<B, 1>::zeros([0], &test_device()).dtype() == DType::F64
}

/// Build a `[1, 4, 3]` Burn tensor of the backend's float type from a
/// single tet's vertex array (flat `Vec<f64>` of length 12, row-major).
pub fn coords_tensor(vertices_flat: &[f64]) -> Tensor<B, 3> {
    assert_eq!(vertices_flat.len(), 12, "expected 12 f64 entries (1 tet)");
    if device_is_f64() {
        let data = TensorData::new(vertices_flat.to_vec(), [1, 4, 3]);
        Tensor::<B, 3>::from_data(data, &test_device())
    } else {
        let flat32: Vec<f32> = vertices_flat.iter().map(|&x| x as f32).collect();
        let data = TensorData::new(flat32, [1, 4, 3]);
        Tensor::<B, 3>::from_data(data, &test_device())
    }
}

/// Read a tensor of arbitrary rank back into a flat `Vec<f64>`, upcasting
/// the f32 path at readback so comparisons happen in f64 space.
pub fn tensor_to_vec_f64<const D: usize>(t: Tensor<B, D>) -> Vec<f64> {
    let data = t.into_data();
    if device_is_f64() {
        data.to_vec::<f64>().expect("readback f64")
    } else {
        data.to_vec::<f32>()
            .expect("readback f32")
            .into_iter()
            .map(f64::from)
            .collect()
    }
}

// ---- Mie resonance-catalogue join helpers (Issue #1649) ----
//
// Shared by `mie_roots_numpy_reference.rs` (Issue #170) and
// `mie_roots_julia_reference.rs` (issue #172), which each carried a
// verbatim copy of this helper set. `assert_root_maps_agree` is the
// Julia harness's general form (named left/right catalogues, returning
// the worst relative error); the NumPy harness's Burn/NumPy-hardcoded
// specialization is folded into it, so no comparison changes.

/// Cross-check contract from issues #170 / #172: ≤ 1e-10 relative. The
/// Rust bisection terminates at ~1e-12 relative half-width and brentq at
/// machine precision, so the headroom is ~100×; anything beyond this
/// is a characteristic-function or bracketing disagreement, not
/// root-finder noise.
pub const REL_TOL: f64 = 1e-10;

/// Path of the NumPy/SciPy Mie resonance catalogue,
/// `reference/fixtures/mie_roots/baseline.json`.
pub fn mie_roots_numpy_fixture_path() -> PathBuf {
    geode_validation::fixture_path("mie_roots/baseline.json")
}

/// Path of the Julia/SpecialFunctions.jl Mie resonance catalogue,
/// `reference/fixtures/mie_roots/julia_baseline.json`.
pub fn mie_roots_julia_fixture_path() -> PathBuf {
    geode_validation::fixture_path("mie_roots/julia_baseline.json")
}

/// Load the NumPy/SciPy Mie resonance catalogue as JSON.
pub fn load_mie_roots_numpy_fixture() -> Fixture {
    Fixture::load_from(&mie_roots_numpy_fixture_path(), FixtureFormat::Json)
        .expect("mie_roots/baseline.json should load")
}

/// Load the Julia Mie resonance catalogue as JSON.
pub fn load_mie_roots_julia_fixture() -> Fixture {
    Fixture::load_from(&mie_roots_julia_fixture_path(), FixtureFormat::Json)
        .expect("mie_roots/julia_baseline.json should load")
}

/// Canonical join key: `(pol_index, l, n)` with `pol_index` 0 = TE,
/// 1 = TM — matching the fixtures' `root_pol` encoding.
pub type RootKey = (u8, usize, usize);

pub fn pol_index(pol: MiePolarisation) -> u8 {
    match pol {
        MiePolarisation::TE => 0,
        MiePolarisation::TM => 1,
    }
}

pub fn pol_name(idx: u8) -> &'static str {
    MiePolarisation::from_index(idx).map_or("??", |p| p.as_str())
}

/// Load a roots fixture's catalogue as a `(pol, l, n) → k` map,
/// asserting the parallel-array invariants (equal lengths, multiplicity
/// = 2l+1, no duplicate keys).
pub fn fixture_root_map(fixture: &Fixture) -> BTreeMap<RootKey, f64> {
    let n_roots = fixture_scalar_usize(fixture, "n_roots");
    let pols = fixture_array_usize(fixture, "root_pol");
    let ls = fixture_array_usize(fixture, "root_l");
    let ns = fixture_array_usize(fixture, "root_n");
    let mults = fixture_array_usize(fixture, "root_multiplicity");
    let ks = fixture_array_f64(fixture, "root_k");

    for (name, len) in [
        ("root_pol", pols.len()),
        ("root_l", ls.len()),
        ("root_n", ns.len()),
        ("root_multiplicity", mults.len()),
        ("root_k", ks.len()),
    ] {
        assert_eq!(len, n_roots, "`{name}` length {len} != n_roots {n_roots}");
    }

    let mut map = BTreeMap::new();
    for i in 0..n_roots {
        let key: RootKey = (pols[i] as u8, ls[i], ns[i]);
        assert!(pols[i] <= 1, "root_pol[{i}] = {} not in {{0, 1}}", pols[i]);
        assert_eq!(
            mults[i],
            2 * ls[i] + 1,
            "fixture multiplicity for {key:?} should be 2l+1"
        );
        assert!(
            ks[i].is_finite() && ks[i] > 0.0,
            "fixture k for {key:?} is {}, not a positive finite root",
            ks[i]
        );
        let prev = map.insert(key, ks[i]);
        assert!(prev.is_none(), "duplicate fixture key {key:?}");
    }
    map
}

/// Project a Burn-side root list into the same `(pol, l, n) → k` map.
pub fn burn_root_map(roots: &[MieRoot]) -> BTreeMap<RootKey, f64> {
    let mut map = BTreeMap::new();
    for r in roots {
        assert_eq!(
            r.multiplicity,
            2 * r.l + 1,
            "Burn multiplicity drift: {r:?}"
        );
        let key: RootKey = (pol_index(r.pol), r.l, r.n);
        let prev = map.insert(key, r.k);
        assert!(prev.is_none(), "duplicate Burn key {key:?}");
    }
    map
}

/// Join two `(pol, l, n) → k` maps: identical key sets and per-root
/// relative error ≤ `REL_TOL`. Returns the worst relative error.
pub fn assert_root_maps_agree(
    left: &BTreeMap<RootKey, f64>,
    right: &BTreeMap<RootKey, f64>,
    left_name: &str,
    right_name: &str,
    context: &str,
) -> f64 {
    for key in left.keys() {
        assert!(
            right.contains_key(key),
            "{context}: {left_name} has root {}({}, n={}) that {right_name} lacks \
             (bracket / pole-rejection drift?)",
            pol_name(key.0),
            key.1,
            key.2
        );
    }
    for key in right.keys() {
        assert!(
            left.contains_key(key),
            "{context}: {right_name} has root {}({}, n={}) that {left_name} lacks \
             (root-window edge effect?)",
            pol_name(key.0),
            key.1,
            key.2
        );
    }

    let mut worst_rel: f64 = 0.0;
    let mut worst_key: RootKey = (0, 0, 0);
    for (key, &k_left) in left {
        let k_right = right[key];
        let rel = (k_left - k_right).abs() / k_right.abs();
        if rel > worst_rel {
            worst_rel = rel;
            worst_key = *key;
        }
        assert!(
            rel <= REL_TOL,
            "{context}: root {}(l={}, n={}) disagrees: {left_name} k = {k_left:.15}, \
             {right_name} k = {k_right:.15}, relative error {rel:.3e} > {REL_TOL:.0e}",
            pol_name(key.0),
            key.1,
            key.2
        );
    }
    println!(
        "{context}: {} roots agree ({left_name} vs {right_name}); worst relative \
         error {:.3e} at {}(l={}, n={})",
        left.len(),
        worst_rel,
        pol_name(worst_key.0),
        worst_key.1,
        worst_key.2
    );
    worst_rel
}
