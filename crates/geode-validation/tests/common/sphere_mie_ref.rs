//! Shared bodies of the small-mesh (`sphere_mie_small`) cross-backend
//! anisotropic-UPML Mie harnesses (issue #2051):
//! `sphere_mie_jax_reference.rs` (issue #173),
//! `sphere_mie_tfjava_reference.rs` (issue #174),
//! `sphere_mie_julia_small_reference.rs` (issue #172) and the small-mesh
//! half of `sphere_mie_numpy_reference.rs` (issue #171).
//!
//! The four harnesses ran the same Burn-vs-fixture checks on the
//! identical 214-DOF complex-symmetric tensor-ε pencil and differed
//! only in which fixture they load and a few per-backend knobs, which
//! [`SphereMieBaseline`] carries. Each harness keeps its own doc
//! comment, schema test, backend-only tests and thin `#[test]`
//! wrappers under their original names (the integration workflow
//! selects the binaries by `--test` name). The cross-language
//! agreement is pinned by the fixtures and the Burn pipeline, not by
//! the four bodies being textually distinct, so sharing them does not
//! weaken the cross-check.
//!
//! No absolute TM_1,1 accuracy band on the 48-node small mesh (issue
//! #986): it measures 17.0 % against the corrected root (Re k 1.38929 vs
//! 1.18710; was 6.6 % against the pre-#986 root 1.30343, inside a now-
//! removed 8 % band). The small fixtures are cross-language agreement
//! fixtures; accuracy is asserted on the full mesh only.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::time::Instant;

use num_complex::Complex64;

use geode_core::analytic::mie::{MiePolarisation, merged_roots};
use geode_core::eigen::complex::{ComplexEigenSolver, FaerComplexEigensolver};
use geode_core::mesh::{R_BUFFER, R_SPHERE};
use geode_util::eigen::{q_factor_from_lambda, re_k_from_lambda};
use geode_util::fixture::load_small_sphere_fixture;
use geode_validation::{Fixture, FixtureFormat};

use super::{load_mie_roots_numpy_fixture, run_burn_mie_pipeline};

/// Q-factor lower band for the TM_1,1 triplet — mirror of
/// `Q_LOWER_BAND_TM11` in `crates/geode-core/tests/mie_sphere.rs`.
pub const Q_LOWER_BAND_TM11: f64 = 1.5;

/// One small-mesh sphere-Mie baseline harness: which fixture to load,
/// how to name the backend in assertion and log messages, and the
/// per-backend checks the shared spectrum body adds or skips.
#[derive(Debug, Clone, Copy)]
pub struct SphereMieBaseline {
    /// Backend name for assertion and log messages, e.g. `TF-Java`.
    pub backend: &'static str,
    /// Baseline file under `sphere_mie_small/`, e.g. `jax_baseline.json`.
    pub file: &'static str,
    /// Also pin the fixture's own physical band to `Im(λ) <= 1e-10` (the
    /// Julia harness's golden-side sign assertion).
    pub assert_golden_im_sign: bool,
    /// Also check the TM_1,1-triplet median Q against the fixture's
    /// `q_median_tm11_triplet`.
    pub check_triplet_median_q: bool,
    /// Wall-time budget in seconds around the Burn eigensolve, if any.
    pub gevd_wall_budget_secs: Option<f64>,
}

/// Load the canonical NumPy J.2 small-mesh snapshot
/// (`sphere_mie_small/baseline.json`).
pub fn load_numpy_small_fixture() -> Fixture {
    let path = geode_validation::fixture_path("sphere_mie_small/baseline.json");
    Fixture::load_from(&path, FixtureFormat::Json)
        .expect("sphere_mie_small/baseline.json should load")
}

impl SphereMieBaseline {
    /// Load the harness's baseline fixture.
    pub fn load(&self) -> Fixture {
        let path = geode_validation::fixture_path(format!("sphere_mie_small/{}", self.file));
        Fixture::load_from(&path, FixtureFormat::Json)
            .unwrap_or_else(|e| panic!("sphere_mie_small/{} should load: {e:?}", self.file))
    }

    /// Constitutive: bit-exact `epsilon_tensor_diag` round-trip through
    /// `input_c128`, and Burn-side `build_anisotropic_pml_tensor_diag`
    /// agreement at the f64 floor (pure host math on both sides, no
    /// eigensolve).
    pub fn check_epsilon_tensor_vs_burn(&self) {
        let backend = self.backend;
        let fixture = self.load();
        let golden_eps = fixture
            .input_c128("epsilon_tensor_diag")
            .expect("c128 input decodes");

        let sigma_0 = fixture.input_f64("sigma_0");
        let n_index = fixture.input_f64("n_index");
        let k0_ref = fixture.input_f64("k0_ref");

        let sphere = load_small_sphere_fixture();
        let burn = run_burn_mie_pipeline(&sphere, sigma_0, n_index, k0_ref);
        assert_eq!(
            burn.epsilon_tensor_diag_flat.len(),
            golden_eps.len(),
            "tensor length mismatch (flattened (n_tets, 3))"
        );

        let mut max_abs = 0.0_f64;
        for (i, (got, want)) in burn
            .epsilon_tensor_diag_flat
            .iter()
            .zip(golden_eps.iter())
            .enumerate()
        {
            let err = (got - want).norm();
            if err > max_abs {
                max_abs = err;
            }
            assert!(
                err < 1.0e-14,
                "epsilon_tensor_diag[{i}]: |Δ| = {err:.3e} exceeds 1e-14 \
                 (Burn = {got}, {backend} = {want})"
            );
        }
        eprintln!(
            "sphere_mie_small ({backend}) epsilon_tensor_diag: Burn vs {backend} max |Δ| = {max_abs:.3e} \
             (anisotropic UPML tensor round-trips through c128 at f64 floor)"
        );
    }

    /// J.1 analytic anchor, part 1: the fixture re-exports the J.1
    /// catalogue's TM_1,1 root; pin it against the live `merged_roots`
    /// computation at `1e-9`.
    pub fn check_analytic_anchor_vs_merged_roots(&self) {
        let backend = self.backend;
        let fixture = self.load();
        let anchor = fixture.output_scalar("analytic_tm11_k");

        let n_index = fixture.input_f64("n_index");
        let analytic = merged_roots(n_index, &[1, 2, 3], R_SPHERE, R_BUFFER, 3);
        let ground = analytic
            .iter()
            .min_by(|a, b| a.k.partial_cmp(&b.k).unwrap())
            .expect("at least one analytic root");
        assert_eq!(ground.pol, MiePolarisation::TM);
        assert_eq!(ground.l, 1);
        assert_eq!(ground.n, 1);
        let err = (ground.k - anchor).abs();
        assert!(
            err < 1e-9,
            "{backend} fixture analytic_tm11_k = {anchor} vs merged_roots TM_1,1 = {} (|Δ| = {err:.3e})",
            ground.k
        );
    }

    /// J.1 analytic anchor, part 2: the same re-exported root agrees with
    /// the TM_1,1 entry of the `mie_roots/baseline.json` catalogue at
    /// `1e-12`, so the two Phase J fixtures cannot silently drift apart.
    pub fn check_analytic_anchor_vs_j1_catalogue(&self) {
        let backend = self.backend;
        let fixture = self.load();
        let anchor = fixture.output_scalar("analytic_tm11_k");

        let j1 = load_mie_roots_numpy_fixture();
        let pols = j1.output_f64("root_pol").unwrap().data.clone();
        let ls = j1.output_f64("root_l").unwrap().data.clone();
        let ns = j1.output_f64("root_n").unwrap().data.clone();
        let ks = j1.output_f64("root_k").unwrap().data.clone();
        let tm11_j1 = (0..ks.len())
            .find(|&i| {
                pols[i].round() as i64 == 1
                    && ls[i].round() as i64 == 1
                    && ns[i].round() as i64 == 1
            })
            .map(|i| ks[i])
            .expect("TM_1,1 in the J.1 catalogue");
        assert!(
            (tm11_j1 - anchor).abs() < 1e-12,
            "{backend} fixture analytic_tm11_k = {anchor} vs J.1 catalogue TM_1,1 = {tm11_j1}"
        );
    }

    /// Cross-fixture tie: this baseline and the NumPy J.2 snapshot pin
    /// the same pencil, so their scalar anchors must agree far inside the
    /// per-field tolerances. Catches the two sidecars drifting apart even
    /// if each individually still passes its own Burn gate.
    pub fn check_scalar_anchors_vs_numpy_snapshot(&self) {
        let backend = self.backend;
        let baseline = self.load();
        let numpy = load_numpy_small_fixture();

        for (field, tol) in [
            ("analytic_tm11_k", 1e-12),
            ("lowest_physical_re_k", 1e-9),
            ("sigma_zero_lowest_physical_re", 1e-9),
            ("q_factor_lowest_physical", 1e-6),
            ("q_median_tm11_triplet", 1e-6),
            ("strict_mode_window_len", 0.0),
        ] {
            let a = baseline.output_scalar(field);
            let b = numpy.output_scalar(field);
            assert!(
                (a - b).abs() <= tol,
                "{backend} vs NumPy snapshot drift on `{field}`: {a} vs {b} (tol {tol:.0e})"
            );
        }
    }

    /// Eigensolve-touching: Burn `FaerComplexEigensolver` (QZ) vs the
    /// baseline's LAPACK ZGGEV on the identical complex-symmetric
    /// tensor-ε pencil — mesh counts, the c128 comparator on the full
    /// slice and the physical band, the strict TM_1,1-triplet window
    /// (#160 cluster closure), the small-mesh `Im(λ) < 0` sign, the
    /// lowest `Re(k)` and the Q tripwire on both sides.
    pub fn check_spectrum_vs_burn(&self) {
        let backend = self.backend;
        let fixture = self.load();

        let sigma_0 = fixture.input_f64("sigma_0");
        let n_index = fixture.input_f64("n_index");
        let k0_ref = fixture.input_f64("k0_ref");

        let sphere = load_small_sphere_fixture();
        let burn = run_burn_mie_pipeline(&sphere, sigma_0, n_index, k0_ref);

        // Mesh-shape integer cross-checks.
        assert_eq!(burn.n_nodes, fixture.output_scalar("n_nodes") as usize);
        assert_eq!(burn.n_tets, fixture.output_scalar("n_tets") as usize);
        assert_eq!(burn.n_edges, fixture.output_scalar("n_edges") as usize);
        assert_eq!(
            burn.n_interior_edges,
            fixture.output_scalar("n_interior_edges") as usize
        );
        assert_eq!(
            burn.spurious_dim,
            fixture.output_scalar("spurious_dim") as usize
        );

        // Solve the complex generalized tensor-ε pencil on the Burn side.
        let n_request = burn.spurious_dim + 8;
        let solver = FaerComplexEigensolver;
        let t_start = Instant::now();
        let burn_eigvals_faer = solver
            .smallest_complex_pencil_eigenvalues(
                burn.k_int_complex.as_ref(),
                burn.m_int_complex.as_ref(),
                n_request,
            )
            .expect("Burn complex eigensolve on small Mie fixture");
        let gevd_wall = t_start.elapsed();
        if let Some(budget) = self.gevd_wall_budget_secs {
            eprintln!(
                "sphere_mie_small Burn complex GEVD on {0}×{0} pencil: {1:.3} s",
                burn.n_interior_edges,
                gevd_wall.as_secs_f64()
            );
            assert!(
                gevd_wall.as_secs_f64() < budget,
                "small-mesh Burn complex GEVD took {:.2} s, exceeds the {budget:.0} s default-CI budget",
                gevd_wall.as_secs_f64()
            );
        }
        let burn_eigvals: Vec<Complex64> = burn_eigvals_faer.to_vec();

        // Full-slice + physical-band comparison via the c128 comparator
        // (per-field tolerances from the fixture).
        let golden_full = fixture
            .output_c128("eigenvalues_lowest_complex")
            .expect("c128 output decodes");
        assert_eq!(
            burn_eigvals.len(),
            golden_full.data.len(),
            "Burn returned {} eigenvalues, {backend} baseline has {} — request mismatch",
            burn_eigvals.len(),
            golden_full.data.len()
        );

        let n_spurious_ref = fixture.output_scalar("n_spurious_observed") as usize;
        assert_eq!(
            n_spurious_ref, burn.spurious_dim,
            "n_spurious_observed in fixture should match Burn's spurious_dim"
        );
        let golden_physical = fixture
            .output_c128("physical_eigenvalues_complex")
            .expect("c128 physical decodes");
        let physical_take = golden_physical.data.len();
        assert!(
            n_spurious_ref + physical_take <= burn_eigvals.len(),
            "spectrum too short to expose {physical_take} physical modes"
        );
        let burn_physical: Vec<Complex64> =
            burn_eigvals[n_spurious_ref..n_spurious_ref + physical_take].to_vec();

        let mut actual: BTreeMap<String, Vec<Complex64>> = BTreeMap::new();
        actual.insert(
            "eigenvalues_lowest_complex".to_string(),
            burn_eigvals.clone(),
        );
        actual.insert(
            "physical_eigenvalues_complex".to_string(),
            burn_physical.clone(),
        );

        let report = geode_validation::compare_complex_against(&fixture, &actual);
        if !report.passed {
            eprintln!("sphere_mie_small ({backend}) complex-comparator report: {report:#?}");
            for f in &report.fields {
                eprintln!(
                    "  field={} passed={} tol={:.0e} max_abs={:?}",
                    f.field, f.passed, f.tolerance_abs, f.max_abs_error
                );
            }
            panic!("sphere_mie_small complex spectrum disagreed with {backend} baseline");
        }

        // Strict cross-IR window (#160 cluster closure): the TM_1,1
        // triplet, closed at a spectral gap on the Burn side too. Report
        // the measured residual on the window separately — dense-vs-dense
        // on the identical pencil should be far inside the per-field
        // tolerance.
        let window_len = fixture.output_scalar("strict_mode_window_len") as usize;
        assert!(window_len <= physical_take);
        let mut window_max = 0.0_f64;
        for (got, want) in burn_physical
            .iter()
            .zip(golden_physical.data.iter())
            .take(window_len)
        {
            let err = (got - want).norm();
            if err > window_max {
                window_max = err;
            }
        }
        let triplet_spread = burn_physical[window_len - 1].re - burn_physical[0].re;
        let gap_to_next = burn_physical[window_len].re - burn_physical[window_len - 1].re;
        assert!(
            gap_to_next > 2.0 * triplet_spread,
            "strict mode window does not end at a spectral gap on the Burn side \
             (spread = {triplet_spread:.4}, gap = {gap_to_next:.4}) — \
             cluster-closure convention (#160) violated"
        );

        // Small-mesh anisotropic-pencil sign: physical Im(λ) < 0 on the
        // Burn side (mesh-dependent; see sphere_mie_numpy_reference.rs
        // module docs), and on the baseline's own band where asked.
        for (i, lam) in burn_physical.iter().take(window_len).enumerate() {
            assert!(
                lam.im <= 1e-10,
                "Burn physical[{i}] = {lam} has Im(λ) > 0 — the anisotropic \
                 UPML pencil's physical modes carry Im(λ) < 0 on the small mesh"
            );
            if self.assert_golden_im_sign {
                let golden_lam = &golden_physical.data[i];
                assert!(
                    golden_lam.im <= 1e-10,
                    "{backend} physical[{i}] = {golden_lam:?} has Im(λ) > 0 — small-mesh \
                     anisotropic UPML pencil carries Im(λ) < 0"
                );
            }
        }

        // J.1 analytic anchor: the lowest-mode relative error vs TM_1,1 is
        // reported, not asserted (issue #986). This 48-node mesh is a
        // cross-language agreement fixture; measured 17.0 % (Re k 1.38929 vs
        // 1.18710). The accuracy band (5 %) lives on the full mesh.
        // Burn-vs-baseline Re(k) is still held to the fixture floor.
        let analytic_tm11_k = fixture.output_scalar("analytic_tm11_k");
        let burn_re_k = re_k_from_lambda(burn_physical[0]);
        let baseline_re_k = fixture.output_scalar("lowest_physical_re_k");
        let burn_rel_err = (burn_re_k - analytic_tm11_k).abs() / analytic_tm11_k;
        let baseline_rel_err = (baseline_re_k - analytic_tm11_k).abs() / analytic_tm11_k;
        let re_k_delta = (burn_re_k - baseline_re_k).abs();
        assert!(
            re_k_delta
                < fixture
                    .output_f64("lowest_physical_re_k")
                    .unwrap()
                    .tolerance_abs,
            "Burn vs {backend} lowest Re(k): |Δ| = {re_k_delta:.3e}"
        );

        // Q tripwire (Q_LOWER_BAND_TM11) on both sides + regression floor.
        let burn_q = q_factor_from_lambda(burn_physical[0]);
        let golden_q = fixture.output_f64("q_factor_lowest_physical").unwrap();
        let baseline_q = golden_q.data[0];
        assert!(
            burn_q > Q_LOWER_BAND_TM11,
            "Burn lowest-mode Q = {burn_q:.3} below band {Q_LOWER_BAND_TM11} — \
             likely PML σ₀ drift, mask break, or vacuum-gap removal"
        );
        assert!(
            baseline_q > Q_LOWER_BAND_TM11,
            "{backend} lowest-mode Q = {baseline_q:.3} below band {Q_LOWER_BAND_TM11}"
        );
        let q_err = (burn_q - baseline_q).abs();
        assert!(
            q_err < golden_q.tolerance_abs,
            "q_factor_lowest_physical: Burn = {burn_q:.4}, {backend} = {baseline_q:.4}, \
             |Δ| = {q_err:.3e} exceeds {:.0e} (note dQ/dIm(λ) ≈ Q/|Im(λ)| amplification)",
            golden_q.tolerance_abs
        );

        // Triplet median Q — mirror of mie_sphere_tm11_triplet_q_above_band.
        let mut q_median_note = String::new();
        if self.check_triplet_median_q {
            let mut qs: Vec<f64> = burn_physical[..window_len]
                .iter()
                .map(|lam| q_factor_from_lambda(*lam))
                .collect();
            qs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let burn_q_median = qs[window_len / 2];
            let golden_q_median = fixture.output_f64("q_median_tm11_triplet").unwrap();
            assert!(
                burn_q_median > Q_LOWER_BAND_TM11,
                "Burn TM_1,1 triplet median Q = {burn_q_median:.3} below band {Q_LOWER_BAND_TM11}"
            );
            let q_median_err = (burn_q_median - golden_q_median.data[0]).abs();
            assert!(
                q_median_err < golden_q_median.tolerance_abs,
                "q_median_tm11_triplet: Burn = {burn_q_median:.4}, {backend} = {:.4}, \
                 |Δ| = {q_median_err:.3e}",
                golden_q_median.data[0]
            );
            q_median_note = format!("; triplet median Q = {burn_q_median:.2}");
        }

        eprintln!(
            "sphere_mie_small Burn-vs-{backend} agreement: strict TM_1,1-triplet window \
             max |Δλ| = {window_max:.3e}; lowest Re(k): Burn {burn_re_k:.5} / {backend} \
             {baseline_re_k:.5} (analytic {analytic_tm11_k:.5}, rel err {:.2}% / {:.2}%; \
             not asserted); Q: Burn {burn_q:.2} / {backend} {baseline_q:.2} (band > \
             {Q_LOWER_BAND_TM11}){q_median_note}",
            burn_rel_err * 100.0,
            baseline_rel_err * 100.0,
        );
    }
}
