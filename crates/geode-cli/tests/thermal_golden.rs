//! Golden tests (issue #1804): `geode thermal` and `geode self-heating` on
//! a uniformly heated bar, mirroring `geode-core/tests/thermal_conduction.rs`.
//!
//! The bar `[0,LX]×[0,LY]×[0,LZ]` mesh units (mm) is built in-process from
//! the unit-cube tet mesh and written as a tagged MSH 4.1 file with end
//! surfaces `left` (`x = 0`) and `right` (`x = LX`). Both ends are held at
//! `T0`; the analytic profile is `T0 + q x(L−x)/(2k)` with `x`, `L` in
//! metres.

#[path = "support/msh.rs"]
mod msh;
#[path = "support/scratch.rs"]
mod scratch_support;

use std::path::Path;

use geode_core::mesh::{TetMesh, cube_tet_mesh};
use scratch_support::Scratch;
use serde_json::{Value, json};

const LX: f64 = 2.0;
const LY: f64 = 0.5;
const LZ: f64 = 0.5;
const UNIT_M: f64 = 1e-3;
const T0: f64 = 300.0;

#[path = "support/cli.rs"]
mod cli_support;
#[path = "support/static_spec.rs"]
mod static_spec;
use cli_support::{geode, run_report as run};

fn bar_mesh() -> TetMesh {
    let mut mesh = cube_tet_mesh(8, 1.0);
    for p in &mut mesh.nodes {
        *p = [p[0] * LX, p[1] * LY, p[2] * LZ];
    }
    mesh
}

fn spec(mesh: &Path, section: &str, body: Value) -> Value {
    json!({
        "schema_version": 1,
        "mesh": {"path": mesh.to_str().unwrap(), "length_unit_m": UNIT_M},
        section: body
    })
}

fn fixed_ends() -> Value {
    json!([
        {"surface": "left", "temperature_k": T0},
        {"surface": "right", "temperature_k": T0}
    ])
}

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

#[test]
fn heated_bar_matches_parabola_and_energy_balance() {
    let dir = Scratch::new("geode-", "thermal-bar");
    let mesh = bar_mesh();
    let path = msh::write_uniform_bar(&dir, &mesh, LX);
    let (k, q) = (40.0, 4.0e11);
    let s = spec(
        &path,
        "thermal",
        json!({
            "regions": [{"physical_group": "bar", "conductivity_w_m_k": k, "source_w_m3": q}],
            "fixed_temperatures": fixed_ends()
        }),
    );
    let r = run(&dir, "thermal", "bar", &s).expect("solve");
    assert_eq!(r["kind"], "thermal");
    assert!(r.get("stress").is_none());
    let l = LX * UNIT_M;
    let rise = q * (l / 2.0) * (l / 2.0) / (2.0 * k);
    let temps = r["temperature_k"].as_array().unwrap();
    assert_eq!(temps.len(), mesh.n_nodes());
    for (i, p) in mesh.nodes.iter().enumerate() {
        let x = p[0] * UNIT_M;
        let exact = T0 + q * x * (l - x) / (2.0 * k);
        assert!(
            (f(&temps[i]) - exact).abs() / rise < 0.01,
            "node {i}: {} vs {exact}",
            temps[i]
        );
    }
    assert!((f(&r["max_temperature_k"]) - T0 - rise).abs() / rise < 0.01);
    let vol = l * (LY * UNIT_M) * (LZ * UNIT_M);
    assert!((f(&r["source_power_w"]) - q * vol).abs() / (q * vol) < 1e-12);
    assert!(f(&r["energy_rel_mismatch"]) < 1e-8);
    let (src, out) = (f(&r["source_power_w"]), f(&r["boundary_power_w"]));
    assert!((out - src).abs() / src < 1e-8);
}

#[test]
fn missing_fixed_surface_is_a_structured_input_error() {
    let dir = Scratch::new("geode-", "thermal-missing");
    let path = msh::write_uniform_bar(&dir, &bar_mesh(), LX);
    let s = spec(
        &path,
        "thermal",
        json!({
            "regions": [{"physical_group": "bar", "conductivity_w_m_k": 40.0}],
            "fixed_temperatures": [{"surface": "nowhere", "temperature_k": T0}]
        }),
    );
    let p = dir.join("m.json");
    std::fs::write(&p, serde_json::to_vec(&s).unwrap()).unwrap();
    let out = geode(&["thermal", p.to_str().unwrap()]);
    assert!(!out.status.success());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["kind"], "error");
    assert!(
        v["error"]["message"].as_str().unwrap().contains("nowhere"),
        "{v}"
    );
}

#[test]
fn unlisted_region_and_wrong_subcommand_are_rejected() {
    let dir = Scratch::new("geode-", "thermal-bad");
    let path = msh::write_uniform_bar(&dir, &bar_mesh(), LX);
    let s = spec(
        &path,
        "thermal",
        json!({"regions": [], "fixed_temperatures": fixed_ends()}),
    );
    let e = run(&dir, "thermal", "empty", &s).expect_err("no regions");
    assert!(e.contains("regions"), "{e}");
    let s = spec(
        &path,
        "thermal",
        json!({
            "regions": [{"physical_group": "bar", "conductivity_w_m_k": 40.0}],
            "fixed_temperatures": fixed_ends()
        }),
    );
    let e = run(&dir, "self-heating", "wrong", &s).expect_err("wrong subcommand");
    assert!(e.contains("geode thermal"), "{e}");
}

#[test]
fn full_wave_sections_are_rejected_pre_mesh() {
    let dir = Scratch::new("geode-", "thermal-static");
    let mesh = Path::new("does-not-exist.msh");
    let thermal = spec(
        mesh,
        "thermal",
        json!({
            "regions": [{"physical_group": "bar", "conductivity_w_m_k": 40.0}],
            "fixed_temperatures": fixed_ends()
        }),
    );
    static_spec::assert_rejects_full_wave_sections(&dir, "thermal", &thermal);
    let self_heating = self_heating_spec(mesh, 1.0e-2, json!({}));
    static_spec::assert_rejects_full_wave_sections(&dir, "self-heating", &self_heating);
}

fn self_heating_spec(path: &Path, volts: f64, picard: Value) -> Value {
    spec(
        path,
        "self_heating",
        json!({
            "terminals": [
                {"surface": "left", "voltage_v": volts},
                {"surface": "right", "voltage_v": 0.0}
            ],
            "fixed_temperatures": fixed_ends(),
            "initial_temperature_k": T0,
            "regions": [{
                "physical_group": "bar",
                "sigma_ref_s_m": 5.8e7,
                "alpha_per_k": 4.0e-3,
                "t_ref_k": T0,
                "conductivity_w_m_k": 400.0
            }],
            "picard": picard
        }),
    )
}

fn split_bar_self_heating(sigma: [f64; 2], terminals: &[(&str, f64)]) -> Value {
    let mesh = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/eqs/two_layer.msh");
    let contacts: Vec<_> = terminals
        .iter()
        .map(|(name, voltage)| json!({"surface": name, "voltage_v": voltage}))
        .collect();
    let regions = ["layer1", "layer2"]
        .into_iter()
        .zip(sigma)
        .map(|(name, sigma)| {
            json!({
                "physical_group": name,
                "sigma_ref_s_m": sigma,
                "alpha_per_k": 0.0,
                "t_ref_k": T0,
                "conductivity_w_m_k": 40.0
            })
        })
        .collect::<Vec<_>>();
    spec(
        &mesh,
        "self_heating",
        json!({
            "terminals": contacts,
            "fixed_temperatures": [
                {"surface": "a", "temperature_k": T0},
                {"surface": "b", "temperature_k": T0}
            ],
            "initial_temperature_k": T0,
            "regions": regions
        }),
    )
}

#[test]
fn self_heating_conserves_current_at_extreme_conductivity_contrast() {
    let dir = Scratch::new("geode-", "self-heating-contrast");
    for (a, b) in [(1.0, 0.0), (0.0, 1.0)] {
        let s = split_bar_self_heating([1.0, 1e-140], &[("a", a), ("b", b)]);
        let report = run(&dir, "self-heating", "contrast", &s).unwrap();
        assert_eq!(report["termination"], "converged");
        let expected = (a - b) * 2e-142;
        let currents = report["terminal_current_a"].as_array().unwrap();
        for (measured, expected) in currents.iter().zip([expected, -expected]) {
            assert!(
                (f(measured) / expected - 1.0).abs() < 1e-10,
                "bias [{a}, {b}]: {measured} vs {expected:e}"
            );
        }
    }
}

#[test]
fn self_heating_preserves_contact_voltage_difference_under_reference_shift() {
    let dir = Scratch::new("geode-", "self-heating-contact-drop");
    let a = 1.5;
    let plate = 1.5000000000000002;
    let expected = (a - plate) * 5.8e7 / 50.0;
    for b in [0.0, 0.4] {
        let s = split_bar_self_heating([5.8e7, 1.0], &[("a", a), ("plate", plate), ("b", b)]);
        let report = run(&dir, "self-heating", "contact-drop", &s).unwrap();
        assert_eq!(report["termination"], "converged");
        let measured = f(&report["terminal_current_a"][0]);
        assert!(
            (measured / expected - 1.0).abs() < 1e-10,
            "{b}: {measured:e} vs {expected:e}"
        );
    }
}

#[test]
fn self_heating_power_is_invariant_under_a_common_contact_bias() {
    let dir = Scratch::new("geode-", "self-heating-common-bias");
    let drop = 2.0_f64.powi(-20);
    let sigma = [5.8e7, 1e-6];
    // Both layers have L/A = 50 per metre.
    let power = (sigma[0] * drop.powi(2) + sigma[1] * (drop + 1.5).powi(2)) / 50.0;
    for bias in [0.0, 1.5, -2.0] {
        let s = split_bar_self_heating(
            sigma,
            &[("a", bias), ("plate", bias + drop), ("b", bias - 1.5)],
        );
        let report = run(&dir, "self-heating", "common-bias", &s).unwrap();
        assert_eq!(report["termination"], "converged");
        let i_a = -sigma[0] * drop / 50.0;
        let i_b = -sigma[1] * (drop + 1.5) / 50.0;
        let currents = report["terminal_current_a"].as_array().unwrap();
        for (current, exact) in currents.iter().zip([i_a, -i_a - i_b, i_b]) {
            assert!(
                (f(current) / exact - 1.0).abs() < 1e-10,
                "{bias}: {current} vs {exact:e}"
            );
        }
        let measured = f(&report["source_power_w"]);
        assert!(
            (measured / power - 1.0).abs() < 1e-10,
            "{bias}: {measured:e} vs {power:e}"
        );
    }
}

// A 3 mm bar with three 1 mm layers. An optional second bar is separated
// by an air gap. Interior taps span the first bar's complete cross-section.
fn tapped_bar_spec(
    dir: &Path,
    sigma: [f64; 3],
    parallel: Option<f64>,
    voltages: [f64; 4],
) -> Value {
    use geode_core::testing::mesh::box_mesh_with;
    use std::collections::BTreeSet;

    let rows = if parallel.is_some() { 3 } else { 1 };
    let mesh = box_mesh_with(
        [12, rows, 1],
        [3.0, rows as f64, 1.0],
        [0.0; 3],
        |_, y, _| y != 1,
    );
    let names = ["first", "middle", "last", "parallel"];
    let mut tets: [Vec<_>; 4] = std::array::from_fn(|_| Vec::new());
    let mut faces = BTreeSet::new();
    for &[a, b, c, d] in &mesh.tets {
        let [x, y, _] = mesh.nodes[a as usize];
        tets[if y == 0.0 { x as usize } else { 3 }].push([a, b, c, d]);
        for mut face in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
            face.sort_unstable();
            faces.insert(face);
        }
    }
    let volumes: Vec<_> = tets
        .iter()
        .enumerate()
        .filter(|(_, tets)| !tets.is_empty())
        .map(|(i, tets)| (i as i32 + 1, names[i], tets.as_slice()))
        .collect();
    let planes = if parallel.is_none() {
        [(0.0, false), (1.0, false), (2.0, false), (3.0, false)]
    } else {
        [(0.0, false), (3.0, false), (0.0, true), (3.0, true)]
    };
    let contact_names = ["a", "b", "c", "d"];
    let surfaces: Vec<_> = planes
        .iter()
        .map(|&(x, upper)| {
            faces
                .iter()
                .copied()
                .filter(|face| {
                    face.iter().all(|&n| {
                        let [px, y, _] = mesh.nodes[n as usize];
                        px == x && (y >= 2.0) == upper
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let groups: Vec<_> = surfaces
        .iter()
        .enumerate()
        .map(|(k, faces)| (11 + k as i32, contact_names[k], faces.as_slice()))
        .collect();
    let path = dir.join("tapped.msh");
    std::fs::write(
        &path,
        msh::write_msh_volumes(&mesh.nodes, &volumes, &groups),
    )
    .unwrap();

    let regions: Vec<_> = names
        .into_iter()
        .zip(sigma.into_iter().chain(parallel))
        .map(|(name, sigma)| {
            json!({
                "physical_group": name, "sigma_ref_s_m": sigma, "alpha_per_k": 0.0,
                "t_ref_k": T0, "conductivity_w_m_k": 40.0
            })
        })
        .collect();
    let terminals: Vec<_> = contact_names
        .into_iter()
        .zip(voltages)
        .map(|(surface, voltage)| json!({"surface": surface, "voltage_v": voltage}))
        .collect();
    let fixed_surfaces: &[_] = if parallel.is_some() {
        &contact_names
    } else {
        &["a", "d"]
    };
    let fixed: Vec<_> = fixed_surfaces
        .iter()
        .map(|surface| json!({"surface": surface, "temperature_k": T0}))
        .collect();
    spec(
        &path,
        "self_heating",
        json!({
            "regions": regions, "terminals": terminals, "fixed_temperatures": fixed,
            "initial_temperature_k": T0
        }),
    )
}

#[test]
fn self_heating_power_is_invariant_under_an_independent_bar_bias() {
    let dir = Scratch::new("geode-", "self-heating-local-power");
    let delta = 2.0_f64.powi(-20);
    let (s1, s2) = (5.8e7, 4.64e7);
    for offset in [0.0, 48.0] {
        let s = tapped_bar_spec(
            &dir,
            [s1; 3],
            Some(s2),
            [2.0 * delta, 0.0, offset + delta, offset],
        );
        let report = run(&dir, "self-heating", "parallel-offset", &s).unwrap();
        assert_eq!(report["termination"], "converged");
        let i1 = s1 * UNIT_M / 3.0 * 2.0 * delta;
        let i2 = s2 * UNIT_M / 3.0 * delta;
        for (current, expected) in report["terminal_current_a"]
            .as_array()
            .unwrap()
            .iter()
            .zip([i1, -i1, i2, -i2])
        {
            assert!((f(current) / expected - 1.0).abs() < 1e-10);
        }
        let power = (2.0 * i1 + i2) * delta;
        assert!((f(&report["source_power_w"]) / power - 1.0).abs() < 1e-10);
    }
}

#[test]
fn self_heating_power_balance_with_weakly_coupled_biased_rails() {
    use geode_core::testing::mesh::box_mesh;

    let dir = Scratch::new("geode-", "self-heating-coupled-rails");
    let mesh = box_mesh([12, 3, 1], [3.0, 3.0, 1.0]);
    let names = ["lower", "coupling", "upper"];
    let contact_names = ["a", "b", "c", "d"];
    let mut bands: [Vec<_>; 3] = std::array::from_fn(|_| Vec::new());
    for &tet in &mesh.tets {
        bands[mesh.nodes[tet[0] as usize][1] as usize].push(tet);
    }
    let volumes = std::array::from_fn::<_, 3, _>(|i| (i as i32 + 1, names[i], bands[i].as_slice()));
    let faces = mesh.boundary_faces();
    let contacts = [(0.0, 0.0), (3.0, 0.0), (0.0, 2.0), (3.0, 2.0)].map(|(x, y)| {
        faces
            .iter()
            .copied()
            .filter(|face| {
                face.iter().all(|&n| {
                    let p = mesh.nodes[n as usize];
                    p[0] == x && p[1] >= y && p[1] <= y + 1.0
                })
            })
            .collect::<Vec<_>>()
    });
    let surfaces = std::array::from_fn::<_, 4, _>(|i| {
        (11 + i as i32, contact_names[i], contacts[i].as_slice())
    });
    let path = dir.join("coupled.msh");
    std::fs::write(
        &path,
        msh::write_msh_volumes(&mesh.nodes, &volumes, &surfaces),
    )
    .unwrap();

    let delta = 2.0_f64.powi(-19);
    let regions: Vec<_> = names
        .into_iter()
        .zip([5.8e7, 1e-10, 4.64e7])
        .map(|(name, sigma)| {
            json!({"physical_group": name, "sigma_ref_s_m": sigma, "alpha_per_k": 0.0,
               "t_ref_k": T0, "conductivity_w_m_k": 40.0})
        })
        .collect();
    let fixed: Vec<_> = contact_names
        .iter()
        .map(|surface| json!({"surface": surface, "temperature_k": T0}))
        .collect();
    // Independent 80-digit P1 reference: assemble the tetrahedral stiffness,
    // eliminate the pinned nodes and solve by pivoted Gaussian elimination.
    let reference = 3.382956332706451e-7;
    let reference_currents = [
        0.07375081379488333,
        -0.07375081380928333,
        0.029500325528033333,
        -0.029500325513633333,
    ];
    let voltages = [2.0 * delta, 0.0, 48.0 + delta, 48.0];
    for factor in [1.0, 3.0] {
        for order in [[0, 1, 2, 3], [3, 2, 1, 0]] {
            let terminals = order
                .map(|i| json!({"surface": contact_names[i], "voltage_v": factor * voltages[i]}));
            let s = spec(
                &path,
                "self_heating",
                json!({
                    "regions": regions, "terminals": terminals, "fixed_temperatures": fixed,
                    "initial_temperature_k": T0
                }),
            );
            let report = run(&dir, "self-heating", "coupled-rails", &s).unwrap();
            assert_eq!(report["termination"], "converged");
            let expected = reference * factor * factor;
            assert!((f(&report["source_power_w"]) / expected - 1.0).abs() < 1e-10);
            for (current, i) in report["terminal_current_a"]
                .as_array()
                .unwrap()
                .iter()
                .zip(order)
            {
                let expected = factor * reference_currents[i];
                assert!((f(current) / expected - 1.0).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn self_heating_power_uses_local_voltage_differences_between_ideal_taps() {
    let dir = Scratch::new("geode-", "self-heating-ideal-taps");
    let delta = 2.0_f64.powi(-24);
    let sigma = [1.0, 1e-14, 0.8];
    let s = tapped_bar_spec(&dir, sigma, None, [2.0 * delta, 0.0, 1.5 + delta, 1.5]);
    let report = run(&dir, "self-heating", "tapped-offset", &s).unwrap();
    assert_eq!(report["termination"], "converged");
    let drops = [2.0 * delta, -(1.5 + delta), delta];
    let [i1, i2, i3] = std::array::from_fn(|k| UNIT_M * sigma[k] * drops[k]);
    let power = i1 * drops[0] + i2 * drops[1] + i3 * drops[2];
    assert!((f(&report["source_power_w"]) / power - 1.0).abs() < 1e-10);
    for (current, expected) in report["terminal_current_a"]
        .as_array()
        .unwrap()
        .iter()
        .zip([i1, i2 - i1, i3 - i2, -i3])
    {
        assert!((f(current) / expected - 1.0).abs() < 1e-10);
    }
}

#[test]
fn self_heating_checks_current_in_each_parallel_branch() {
    let dir = Scratch::new("geode-", "self-heating-local-current");
    for independent_load in [0.0, 1.0] {
        let s = tapped_bar_spec(
            &dir,
            [1.0, 1e-80, 1.0],
            Some(1.0),
            [1.0, 0.0, independent_load, 0.0],
        );
        let path = cli_support::write_spec(&dir, "parallel-current.json", &s);
        let out = cli_support::geode_spec(&["self-heating"], &path);
        if out.status.success() {
            let report = cli_support::json(&out);
            assert_eq!(report["termination"], "converged");
            let currents = &report["terminal_current_a"];
            assert!((f(&currents[0]) / 1e-83 - 1.0).abs() < 1e-10, "{currents}");
            assert!((f(&currents[1]) / -1e-83 - 1.0).abs() < 1e-10, "{currents}");
        } else {
            let msg = cli_support::error_of(&out, "solve_failed");
            assert!(msg.contains("unresolved conduct"), "{msg}");
        }
    }
}

#[test]
fn self_heating_distinguishes_the_three_outcomes() {
    let dir = Scratch::new("geode-", "self-heating-bar");
    let path = msh::write_uniform_bar(&dir, &bar_mesh(), LX);

    // Mild heating: converges, peak above the prescribed end temperature.
    let r = run(
        &dir,
        "self-heating",
        "mild",
        &self_heating_spec(&path, 1.0e-2, json!({})),
    )
    .expect("mild");
    assert_eq!(r["kind"], "self_heating");
    assert!(r.get("stress").is_none());
    assert_eq!(r["termination"], "converged");
    assert_eq!(r["has_thermal_solution"], true);
    assert!(f(&r["peak_temperature_k"]) > T0 + 0.1, "{r}");
    assert!(f(&r["energy_rel_mismatch"]) < 1e-8);
    assert_eq!(
        r["temperature_k"].as_array().unwrap().len(),
        r["mesh"]["n_nodes"].as_u64().unwrap() as usize
    );

    // One-iteration limit: iteration exhaustion, not an error.
    let r = run(
        &dir,
        "self-heating",
        "limit",
        &self_heating_spec(&path, 1.0e-2, json!({"max_iter": 1})),
    )
    .expect("limit");
    assert_eq!(r["termination"], "not_converged");
    assert_eq!(r["iterations"], 1);
    assert_eq!(r["has_thermal_solution"], true);

    // Heating past the temperature ceiling: runaway, with a last iterate.
    let r = run(
        &dir,
        "self-heating",
        "ceiling",
        &self_heating_spec(&path, 1.0e-1, json!({"t_max_k": 320.0})),
    )
    .expect("ceiling");
    assert_eq!(r["termination"], "runaway");

    // Default ceiling crossed on the very first iteration: no thermal
    // solution is kept, but the report still carries the temperature field.
    let r = run(
        &dir,
        "self-heating",
        "first",
        &self_heating_spec(&path, 10.0, json!({})),
    )
    .expect("first");
    assert_eq!(r["termination"], "runaway");
    assert_eq!(r["has_thermal_solution"], false);
    assert!(r["energy_rel_mismatch"].is_null());
    assert!(!r["temperature_k"].as_array().unwrap().is_empty());
}

mod stress {
    use super::*;
    use cli_support::{error_of, geode_spec, ok, write_spec};
    use geode_core::assembly::thermoelastic::{
        DisplacementConstraint, ThermoelasticMaterial, solve_thermoelastic,
    };

    const E: f64 = 169e9;
    const NU: f64 = 0.3;
    const ALPHA: f64 = 2.6e-6;
    const DT: f64 = 80.0;

    fn fix(surface: &str, components: [bool; 3]) -> Value {
        json!({"surface":surface, "components":components, "value_m":0.0})
    }

    const X: [bool; 3] = [true, false, false];
    const Y: [bool; 3] = [false, true, false];
    const Z: [bool; 3] = [false, false, true];

    fn stress() -> Value {
        json!({
            "t_ref_k": T0-DT,
            "regions": [{"physical_group":"bar","youngs_modulus_pa":E,"poisson_ratio":NU,"alpha_per_k":ALPHA}],
            "constraints": [fix("left",X),fix("right",X),fix("front",Y),fix("base",Z)]
        })
    }

    fn uniform(path: &Path) -> Value {
        spec(
            path,
            "thermal",
            json!({
                "regions":[{"physical_group":"bar","conductivity_w_m_k":40.0}],
                "fixed_temperatures":fixed_ends(),
                "stress":stress()
            }),
        )
    }

    fn bar(dir: &Path, unit: f64) -> (TetMesh, std::path::PathBuf) {
        let mut mesh = cube_tet_mesh(3, 1.);
        for p in &mut mesh.nodes {
            *p = [p[0] * LX, p[1] * LY, p[2] * LZ].map(|v| v * UNIT_M / unit);
        }
        let face = |axis: usize, offset: f64| -> Vec<_> {
            mesh.boundary_faces()
                .into_iter()
                .filter(|tri| {
                    tri.iter().all(|&n| {
                        (mesh.nodes[n as usize][axis] * unit - offset * UNIT_M).abs() < 1e-14
                    })
                })
                .collect()
        };
        let path = dir.join("stress.msh");
        std::fs::write(
            &path,
            msh::write_msh_volumes(
                &mesh.nodes,
                &[(1, "bar", &mesh.tets)],
                &[
                    (11, "left", &face(0, 0.)),
                    (12, "right", &face(0, LX)),
                    (13, "front", &face(1, 0.)),
                    (14, "back", &face(1, LY)),
                    (15, "base", &face(2, 0.)),
                ],
            ),
        )
        .unwrap();
        (mesh, path)
    }

    fn export(dir: &Path, command: &str, s: &Value) -> (Value, Vec<f64>, Vec<f64>) {
        let path = write_spec(dir, "spec.json", s);
        let out = geode_spec(&[command, "--outdir", dir.to_str().unwrap()], &path);
        let report = ok(&out, command);
        let xml = std::fs::read_to_string(dir.join("stress.vtu")).unwrap();
        let read = |location: &str, name: &str, n: usize| {
            let section = xml
                .split_once(&format!("<{location}>"))
                .unwrap()
                .1
                .split_once(&format!("</{location}>"))
                .unwrap()
                .0;
            section
                .split_once(&format!("Name=\"{name}\" NumberOfComponents=\"{n}\""))
                .unwrap()
                .1
                .split_once('>')
                .unwrap()
                .1
                .split_once("</DataArray>")
                .unwrap()
                .0
                .split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect()
        };
        (
            report,
            read("PointData", "displacement_m", 3),
            read("CellData", "stress_pa", 6),
        )
    }

    #[test]
    fn restrained_expansion_matches_closed_form_in_both_units() {
        for unit in [1., 1e-6] {
            for biaxial in [false, true] {
                let dir = Scratch::new("geode-", "stress");
                let (mesh, path) = bar(&dir, unit);
                let mut s = uniform(&path);
                s["mesh"]["length_unit_m"] = json!(unit);
                if biaxial {
                    s["thermal"]["stress"]["constraints"]
                        .as_array_mut()
                        .unwrap()
                        .push(fix("back", Y));
                }
                let (r, u, sigma) = export(&dir, "thermal", &s);
                let stress = &r["stress"];
                assert_eq!(stress["status"], "evaluated");
                assert!(stress["warning"].as_str().unwrap().contains("mesh"));
                let region = &stress["regions"][0];
                let xx = -E * ALPHA * DT / if biaxial { 1. - NU } else { 1. };
                let yy = if biaxial { xx } else { 0. };
                let close = |v: f64, exact: f64| {
                    assert!((v - exact).abs() < 1e-9 * xx.abs(), "{v} vs {exact}")
                };
                assert_eq!(u.len(), 3 * mesh.n_nodes());
                assert_eq!(sigma.len(), 6 * mesh.n_tets());
                for (k, expected) in [xx, yy, 0., 0., 0., 0.].into_iter().enumerate() {
                    close(f(&region["mean_stress_pa"][k]), expected);
                    for tet in sigma.as_chunks::<6>().0 {
                        close(tet[k], expected);
                    }
                }
                for k in 0..2 {
                    close(f(&region["hydrostatic_range_pa"][k]), (xx + yy) / 3.);
                    close(f(&region["von_mises_range_pa"][k]), xx.abs());
                }
            }
        }
    }

    #[test]
    fn prescribed_motion_is_in_metres() {
        let dir = Scratch::new("geode-", "displacement");
        let (_, path) = bar(&dir, 1e-6);
        let mut s = uniform(&path);
        s["mesh"]["length_unit_m"] = json!(1e-6);
        s["thermal"]["stress"]["t_ref_k"] = json!(T0);
        s["thermal"]["stress"]["constraints"][1]["value_m"] = json!(2e-7);
        let (r, u, _) = export(&dir, "thermal", &s);
        assert!(
            u.as_chunks::<3>()
                .0
                .iter()
                .any(|p| (p[0] - 2e-7).abs() < 1e-16)
        );
        assert!(
            (f(&r["stress"]["regions"][0]["mean_stress_pa"][0]) / (E * 2e-7 / (LX * UNIT_M)) - 1.)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn self_heating_matches_core_at_reported_temperature() {
        let dir = Scratch::new("geode-", "self-stress");
        let (mut mesh, path) = bar(&dir, UNIT_M);
        let mut s = self_heating_spec(&path, 1e-2, json!({}));
        s["self_heating"]["stress"] = stress();
        let (r, u, sigma) = export(&dir, "self-heating", &s);
        let temp: Vec<_> = r["temperature_k"]
            .as_array()
            .unwrap()
            .iter()
            .map(f)
            .collect();
        for p in &mut mesh.nodes {
            *p = p.map(|x| x * UNIT_M);
        }
        let bc = |axis: usize, value: f64, components| DisplacementConstraint {
            nodes: mesh
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, p)| (p[axis] - value).abs() < 1e-14)
                .map(|(i, _)| i as u32)
                .collect(),
            components,
            value: 0.,
        };
        let mat = ThermoelasticMaterial {
            youngs_modulus: E,
            poisson_ratio: NU,
            alpha: ALPHA,
        };
        let sol = solve_thermoelastic(
            &mesh,
            &vec![mat; mesh.n_tets()],
            &temp,
            T0 - DT,
            &[
                bc(0, 0., X),
                bc(0, LX * UNIT_M, X),
                bc(1, 0., Y),
                bc(2, 0., Z),
            ],
        )
        .unwrap();
        assert_eq!(sigma.len(), 6 * mesh.n_tets());
        assert_eq!(u.len(), 3 * mesh.n_nodes());
        for (a, b) in sigma.iter().zip(sol.stress.iter().flatten()) {
            assert!((a - b).abs() < 1e-12 * E * ALPHA * DT, "{a} vs {b}");
        }
        for (a, b) in u.iter().zip(sol.displacement.iter().flatten()) {
            assert!((a - b).abs() < 1e-12 * LX * UNIT_M * ALPHA * DT);
        }
        let peak = sol
            .displacement
            .iter()
            .map(|[x, y, z]| (x * x + y * y + z * z).sqrt())
            .fold(0., f64::max);
        assert!((f(&r["stress"]["max_displacement_m"]) / peak - 1.).abs() < 1e-12);
    }

    #[test]
    fn unusable_temperatures_have_only_a_reason() {
        let dir = Scratch::new("geode-", "self-stress-skip");
        let (_, path) = bar(&dir, UNIT_M);
        for (volts, opts, reason) in [
            (1e-2, json!({"max_iter":1}), "not_converged"),
            (10., json!({}), "runaway"),
        ] {
            let mut s = self_heating_spec(&path, volts, opts);
            s["self_heating"]["stress"] = stress();
            let r = run(&dir, "self-heating", reason, &s).unwrap();
            assert_eq!(
                r["stress"],
                json!({"status":"not_evaluated","reason":reason})
            );
        }
    }

    fn reject(dir: &Path, s: &Value, code: &str, needle: &str) {
        let path = write_spec(dir, "bad.json", s);
        let msg = error_of(&geode_spec(&["thermal"], &path), code);
        assert!(msg.contains(needle), "{msg}");
    }

    #[test]
    fn invalid_materials_surfaces_and_constraints() {
        let dir = Scratch::new("geode-", "stress-bad");
        let (_, path) = bar(&dir, UNIT_M);
        for (key, value, needle) in [
            ("/regions", json!([]), "bar"),
            ("/regions/0/poisson_ratio", json!(0.5), "poisson_ratio"),
            (
                "/constraints",
                json!([fix("left", X), fix("front", Y)]),
                "translation along z",
            ),
            (
                "/constraints",
                json!([fix("left", X), fix("base", Y), fix("front", Z)]),
                "rotation",
            ),
            ("/constraints/2/components", json!(X), "translation along y"),
        ] {
            let mut s = uniform(&path);
            *s["thermal"]["stress"].pointer_mut(key).unwrap() = value;
            reject(&dir, &s, "invalid_spec", needle);
        }
        let mut s = uniform(&path);
        s["thermal"]["stress"]["constraints"][2] = fix("front", X);
        s["thermal"]["stress"]["constraints"][2]["value_m"] = json!(1e-7);
        reject(&dir, &s, "invalid_spec", "conflicting");
        s["thermal"]["stress"]["constraints"][2] = fix("missing", Y);
        reject(&dir, &s, "unresolved_physical_group", "missing");
    }

    #[test]
    fn separate_and_hinged_tets_have_independent_rigid_modes() {
        let dir = Scratch::new("geode-", "stress-hinge");
        let path = dir.join("hinge.msh");
        for shared in 0..=2 {
            let mut nodes = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
            let mut second = [0, 1, 2, 3];
            for i in shared..4 {
                second[i] = nodes.len() as u32;
                nodes.push([[0., 0., -2.], [1., 0., -2.], [0., -1., 0.], [0., 0., -1.]][i]);
            }
            std::fs::write(
                &path,
                msh::write_msh_volumes(
                    &nodes,
                    &[(1, "bar", &[[0, 1, 2, 3], second])],
                    // Node 0 is held only indirectly through the first tet.
                    &[(11, "left", &[[1, 2, 3]])],
                ),
            )
            .unwrap();
            let mut s = uniform(&path);
            s["thermal"]["fixed_temperatures"] = json!([{"surface":"left","temperature_k":T0}]);
            s["thermal"]["stress"]["constraints"] = json!([fix("left", [true; 3])]);
            reject(
                &dir,
                &s,
                "invalid_spec",
                if shared == 0 {
                    "translation"
                } else {
                    "rotation"
                },
            );
        }
    }

    fn clamped_tet_spec(
        dir: &Path,
        nodes: &[[f64; 3]],
        tets: &[[u32; 4]],
        right: [u32; 3],
    ) -> Value {
        let path = dir.join("clamped.msh");
        std::fs::write(
            &path,
            msh::write_msh_volumes(
                nodes,
                &[(1, "bar", tets)],
                &[(11, "left", &[[0, 1, 2]]), (12, "right", &[right])],
            ),
        )
        .unwrap();
        let mut s = uniform(&path);
        s["thermal"]["fixed_temperatures"] = json!([{"surface":"left","temperature_k":T0}]);
        s["thermal"]["stress"] = json!({
            "t_ref_k": T0 - 10.0,
            "regions": [{
                "physical_group": "bar",
                "youngs_modulus_pa": 1e9,
                "poisson_ratio": 0.25,
                "alpha_per_k": 1e-5
            }],
            "constraints": [fix("left", [true; 3])]
        });
        s
    }

    #[test]
    fn stress_requires_temperature_on_each_disconnected_body() {
        let nodes = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [3., 0., 0.],
            [5., 0., 0.],
            [3., 1., 0.],
            [3., 0., 1.],
        ];
        for (command, section) in [("thermal", "thermal"), ("self-heating", "self_heating")] {
            let dir = Scratch::new("geode-", "disconnected-stress");
            let thermal = clamped_tet_spec(&dir, &nodes, &[[0, 1, 2, 3], [4, 5, 6, 7]], [4, 5, 6]);
            let mut s = if section == "thermal" {
                thermal.clone()
            } else {
                self_heating_spec(&dir.join("clamped.msh"), 0., json!({}))
            };
            s[section]["fixed_temperatures"] = thermal["thermal"]["fixed_temperatures"].clone();
            s[section]["regions"][0]["conductivity_w_m_k"] = json!(40.);
            s[section]["stress"] = thermal["thermal"]["stress"].clone();
            s[section]["stress"]["t_ref_k"] = json!(T0);
            s[section]["stress"]["constraints"] =
                json!([fix("left", [true; 3]), fix("right", [true; 3])]);

            let path = write_spec(&dir, "unanchored.json", &s);
            let out = geode_spec(&[command, "--outdir", dir.to_str().unwrap()], &path);
            let msg = error_of(&out, "invalid_spec");
            assert!(msg.contains("fixed_temperatures"), "{msg}");
            assert!(!dir.join("stress.vtu").exists());

            s[section]["fixed_temperatures"] = fixed_ends();
            let (report, _, sigma) = export(&dir, command, &s);
            assert_eq!(report["stress"]["status"], "evaluated");
            assert!(sigma.iter().all(|value| value.abs() < 1e-6), "{sigma:?}");
        }
    }

    #[test]
    fn skew_edge_hinge_is_rejected_in_both_orientations() {
        let mut nodes = [
            [0., 0., 0.],
            [0.7, 0.4, 0.00001],
            [0., 1., 0.],
            [0., 0., 1.],
            [0., -1., 0.],
            [0., 0., -1.],
        ];
        for support_axis in [X, Z] {
            let dir = Scratch::new("geode-", "stress-skew-hinge");
            let mut s = clamped_tet_spec(&dir, &nodes, &[[0, 1, 2, 3], [0, 1, 4, 5]], [0, 4, 5]);
            reject(&dir, &s, "invalid_spec", "free rigid motion");

            s["thermal"]["stress"]["constraints"]
                .as_array_mut()
                .unwrap()
                .push(fix("right", support_axis));
            let report = run(&dir, "thermal", "supported-hinge", &s).expect("supported hinge");
            assert_eq!(report["stress"]["status"], "evaluated");
            nodes = nodes.map(|[x, y, z]| [y, z, x]);
        }
    }

    #[test]
    fn large_finite_stresses_give_finite_von_mises_bounds() {
        let dir = Scratch::new("geode-", "large-stress");
        let nodes = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut s = clamped_tet_spec(&dir, &nodes, &[[0, 1, 2, 3]], [1, 2, 3]);
        let youngs_modulus = 1e170;
        s["thermal"]["stress"]["regions"][0]["youngs_modulus_pa"] = json!(youngs_modulus);
        let (report, _, _) = export(&dir, "thermal", &s);
        assert_eq!(report["stress"]["status"], "evaluated");
        // Equibiaxial in-plane compression, with zero out-of-plane stress.
        let expected = youngs_modulus * 1e-5 * 10.0 / (1.0 - 0.25);
        let range = &report["stress"]["regions"][0]["von_mises_range_pa"];
        for bound in range.as_array().unwrap() {
            assert!((f(bound) / expected - 1.0).abs() < 1e-12, "{range}");
        }
    }

    #[test]
    fn non_finite_recovered_stresses_prevent_export() {
        let dir = Scratch::new("geode-", "non-finite-stress");
        let nodes = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut s = clamped_tet_spec(&dir, &nodes, &[[0, 1, 2, 3]], [1, 2, 3]);
        s["thermal"]["stress"]["constraints"]
            .as_array_mut()
            .unwrap()
            .push(fix("right", [true; 3]));
        s["thermal"]["stress"]["regions"][0]["alpha_per_k"] = json!(1e308);
        let path = write_spec(&dir, "spec.json", &s);
        let out = geode_spec(&["thermal", "--outdir", dir.to_str().unwrap()], &path);
        assert!(error_of(&out, "non_finite").contains("stress"));
        assert!(!dir.join("stress.vtu").exists());
    }
}
