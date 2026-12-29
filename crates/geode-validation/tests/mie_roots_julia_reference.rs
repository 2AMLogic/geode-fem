//! Root-for-root cross-check of the analytic Mie resonance catalogue
//! against the Julia/SpecialFunctions.jl reference (issue #172, Epic
//! #88 Phase J.3 — Julia sibling of `mie_roots_numpy_reference.rs`).
//!
//! Loads `reference/fixtures/mie_roots/julia_baseline.json` (generated
//! by `reference/julia/gen_mie_roots_julia_baseline.jl` from
//! `reference/julia/mie_roots.jl`) and joins the Burn-side
//! `geode_core::analytic::mie::{resonance_roots, mie_roots_catalog}` output
//! against it on the exact integer key `(pol, l, n)`.
//!
//! # Why a third catalogue matters
//!
//! The Julia side computes the spherical Bessel functions via
//! **SpecialFunctions.jl half-order `besselj`/`bessely`**
//! (openspecfun/AMOS lineage) — independent of both scipy's
//! `spherical_jn`/`spherical_yn` recurrences (J.1) and the hand-rolled
//! Burn ladder. Agreement at ≤ 1e-10 relative across three Bessel
//! lineages pins the *mathematics* of the TE/TM characteristic
//! functions, not a shared special-function implementation. (Measured
//! generation-time agreement vs the J.1 SciPy catalogue: ~1.5e-15
//! worst-case relative — pinned on disk in
//! `cross_check_max_rel_vs_scipy`.)
//!
//! # What is checked
//!
//! 1. Schema conformance + geometry constants bit-exact vs Burn.
//! 2. Root-count agreement per `(l, polarisation)` window vs Burn.
//! 3. Root-for-root `(pol, l, n) → k` agreement vs Burn's
//!    `mie_roots_catalog(1.5, 4, 5)` at ≤ 1e-10 relative.
//! 4. Fixture-to-fixture join vs the J.1 SciPy catalogue at the same
//!    contract (no Burn in the loop — pure Julia-vs-NumPy), plus the
//!    pinned `cross_check_max_rel_vs_scipy` field stays ≤ 1e-10.

use geode_core::analytic::mie::{MiePolarisation, mie_roots_catalog, resonance_roots};
use geode_core::mesh::{R_BUFFER, R_SPHERE};
use geode_util::fixture::{fixture_array_usize, fixture_scalar_f64, fixture_scalar_usize};

mod common;
use common::{
    REL_TOL, assert_root_maps_agree, burn_root_map, fixture_root_map, load_mie_roots_julia_fixture,
    load_mie_roots_numpy_fixture,
};

// ---------------------------------------------------------------------------
// Catalogue parameters — mirror examples/mie_sphere.rs and the fixtures.
// ---------------------------------------------------------------------------

const N_INSIDE: f64 = 1.5;
const L_MAX: usize = 4;
const N_MAX: usize = 5;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn julia_fixture_loads_with_canonical_schema() {
    let fixture = load_mie_roots_julia_fixture();
    assert_eq!(fixture.fixture_id, "mie_roots/n15_pec_cavity_l4_n5_julia");
    assert_eq!(fixture.schema_version, "1");

    for expected in [
        "l_max",
        "n_max",
        "n_roots",
        "n_inside",
        "r_sphere",
        "r_buffer",
        "root_pol",
        "root_l",
        "root_n",
        "root_multiplicity",
        "root_k",
        "root_count_te",
        "root_count_tm",
        "cross_check_max_rel_vs_scipy",
    ] {
        assert!(
            fixture.outputs.contains_key(expected),
            "Julia fixture missing required output `{expected}`"
        );
    }

    assert_eq!(fixture_scalar_usize(&fixture, "l_max"), L_MAX);
    assert_eq!(fixture_scalar_usize(&fixture, "n_max"), N_MAX);
    assert_eq!(
        fixture_scalar_usize(&fixture, "n_roots"),
        2 * L_MAX * N_MAX,
        "full catalogue extent (2 pol × l_max × n_max)"
    );
}

#[test]
fn julia_geometry_constants_match_burn_bit_exact() {
    let fixture = load_mie_roots_julia_fixture();
    assert_eq!(fixture_scalar_f64(&fixture, "n_inside"), N_INSIDE);
    assert_eq!(fixture_scalar_f64(&fixture, "r_sphere"), R_SPHERE);
    assert_eq!(fixture_scalar_f64(&fixture, "r_buffer"), R_BUFFER);
}

#[test]
fn julia_pinned_scipy_cross_check_is_within_contract() {
    // The generator joins the Julia catalogue against the J.1 SciPy
    // catalogue at generation time and pins the worst observed relative
    // error on disk. It must sit (far) inside the 1e-10 contract —
    // measured ~1.5e-15 (three independent Bessel lineages, identical
    // bracket walk).
    let fixture = load_mie_roots_julia_fixture();
    let pinned = fixture_scalar_f64(&fixture, "cross_check_max_rel_vs_scipy");
    assert!(
        pinned.is_finite() && pinned >= 0.0,
        "pinned cross-check residual should be a finite non-negative number, got {pinned}"
    );
    assert!(
        pinned <= REL_TOL,
        "pinned Julia-vs-SciPy worst relative error {pinned:.3e} exceeds the \
         1e-10 cross-check contract — the generator gate should have caught this"
    );
}

#[test]
fn julia_root_counts_agree_per_l_and_polarisation() {
    let fixture = load_mie_roots_julia_fixture();
    let count_te = fixture_array_usize(&fixture, "root_count_te");
    let count_tm = fixture_array_usize(&fixture, "root_count_tm");
    assert_eq!(count_te.len(), L_MAX);
    assert_eq!(count_tm.len(), L_MAX);

    for l in 1..=L_MAX {
        for (pol, counts) in [
            (MiePolarisation::TE, &count_te),
            (MiePolarisation::TM, &count_tm),
        ] {
            let burn = resonance_roots(pol, N_INSIDE, l, R_SPHERE, R_BUFFER, N_MAX);
            assert_eq!(
                burn.len(),
                counts[l - 1],
                "root count mismatch for {pol:?} l = {l}: Burn found {}, \
                 Julia catalogued {}",
                burn.len(),
                counts[l - 1]
            );
        }
    }
}

#[test]
fn julia_catalog_roots_match_burn_root_for_root() {
    let fixture = load_mie_roots_julia_fixture();
    let julia = fixture_root_map(&fixture);

    let catalog = mie_roots_catalog(N_INSIDE, L_MAX, N_MAX);
    let burn = burn_root_map(&catalog);

    assert_eq!(
        burn.len(),
        fixture_scalar_usize(&fixture, "n_roots"),
        "total root count: Burn vs Julia fixture n_roots"
    );
    assert_root_maps_agree(
        &burn,
        &julia,
        "Burn",
        "Julia",
        "mie_roots_catalog(1.5, 4, 5) vs SpecialFunctions.jl",
    );
}

#[test]
fn julia_and_numpy_catalogues_agree_root_for_root() {
    // Pure fixture-to-fixture join (no Burn in the loop): the Julia
    // (SpecialFunctions.jl / AMOS) and NumPy (scipy.special) catalogues
    // must agree at the same ≤ 1e-10 relative contract. Together with
    // `julia_catalog_roots_match_burn_root_for_root` and the J.1 test,
    // this closes the three-way Burn / SciPy / Julia triangle.
    let julia_fixture = load_mie_roots_julia_fixture();
    let numpy_fixture = load_mie_roots_numpy_fixture();

    let julia = fixture_root_map(&julia_fixture);
    let numpy = fixture_root_map(&numpy_fixture);

    let worst = assert_root_maps_agree(
        &julia,
        &numpy,
        "Julia",
        "NumPy",
        "mie_roots fixture-to-fixture (J.3 vs J.1)",
    );

    // The live join must not be looser than the generation-time pin
    // (both compare the same on-disk arrays, so equality is expected;
    // a drift here means one fixture was regenerated without the other).
    let pinned = fixture_scalar_f64(&julia_fixture, "cross_check_max_rel_vs_scipy");
    assert!(
        worst <= pinned + 1e-15,
        "live Julia-vs-NumPy worst relative error {worst:.3e} exceeds the \
         generation-time pin {pinned:.3e} — one catalogue was regenerated \
         without rerunning the Julia generator's cross-check"
    );
}
