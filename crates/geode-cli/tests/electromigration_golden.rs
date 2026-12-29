//! `self_heating.electromigration` (issue #2055) against the closed forms of
//! the models in `geode_core::postproc::electromigration`.
//!
//! The line is a straight bar of `LX × LY × LZ` mesh units (mm, so
//! `length_unit_m = 1e-3`) with its ends at `0` and `V` volts and both ends
//! held at `T0`. With constant `σ` the current is uniform,
//! `j = σ V / L`, and the Joule heat `σ V²/L²` gives the parabola
//! `T(x) = T0 + σ V² (x/L)(1 − x/L) / (2k)`, whose volume average is
//! `T0 + σ V² / (12 k)` and maximum `T0 + σ V² / (8 k)`.

#[path = "support/msh.rs"]
mod msh;
#[path = "support/scratch.rs"]
mod scratch_support;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use geode_core::mesh::{TetMesh, cube_tet_mesh};
use scratch_support::Scratch;
use serde_json::{Value, json};

#[path = "support/cli.rs"]
mod cli_support;
use cli_support::run_report;

const LX: f64 = 2.0;
const LY: f64 = 0.5;
const LZ: f64 = 0.5;
const UNIT_M: f64 = 1e-3;
const T0: f64 = 300.0;
const SIGMA: f64 = 5.8e7;
const K: f64 = 400.0;
/// Small enough that the rise is ~0.02 K, large enough that using `T0`
/// instead of the average temperature misses the Black tolerance.
const VOLTS: f64 = 1.0e-3;

const BLACK_A: f64 = 1.0e10;
const BLACK_N: f64 = 2.0;
const EA_EV: f64 = 0.9;
const OMEGA: f64 = 1.18e-29;
const Z_STAR: f64 = 4.0;
const SIGMA_CRIT: f64 = 4.0e8;
const DIFF: f64 = 1.0e-16;
const BULK: f64 = 1.0e11;
const LINE_M: f64 = 5.0e-5;

const K_B_J: f64 = 1.380_649e-23;
const E: f64 = 1.602_176_634e-19;

fn bar_mesh() -> TetMesh {
    let mut mesh = cube_tet_mesh(8, 1.0);
    for p in &mut mesh.nodes {
        *p = [p[0] * LX, p[1] * LY, p[2] * LZ];
    }
    mesh
}

/// The bar with the block `x ∈ (0.75, 1.25)`, `y > 0.25` cut out.
fn notched_mesh() -> TetMesh {
    let mut mesh = bar_mesh();
    let nodes = mesh.nodes.clone();
    mesh.tets.retain(|t| {
        let c = |d: usize| t.iter().map(|&n| nodes[n as usize][d]).sum::<f64>() / 4.0;
        !(c(0) > 0.75 && c(0) < 1.25 && c(1) > 0.25)
    });
    // Drop the orphaned nodes (they would make the heat matrix singular).
    let mut new_id = BTreeMap::new();
    mesh.nodes = Vec::new();
    for t in &mut mesh.tets {
        for n in t {
            *n = *new_id.entry(*n).or_insert_with(|| {
                mesh.nodes.push(nodes[*n as usize]);
                (mesh.nodes.len() - 1) as u32
            });
        }
    }
    mesh
}

fn line() -> Value {
    json!({
        "physical_group": "bar",
        "length_m": LINE_M,
        "atomic_volume_m3": OMEGA,
        "z_star": Z_STAR,
        "black": {"a": BLACK_A, "n": BLACK_N, "ea_ev": EA_EV},
        "blech": {"critical_stress_pa": SIGMA_CRIT},
        "korhonen": {
            "diffusivity_m2_s": DIFF, "bulk_modulus_pa": BULK,
            "t_end_s": 1.0e6, "n_cells": 50, "n_steps": 400
        }
    })
}

fn spec(mesh: &Path, volts: f64) -> Value {
    json!({
        "schema_version": 1,
        "mesh": {"path": mesh.to_str().unwrap(), "length_unit_m": UNIT_M},
        "self_heating": {
            "terminals": [
                {"surface": "left", "voltage_v": volts},
                {"surface": "right", "voltage_v": 0.0}
            ],
            "fixed_temperatures": [
                {"surface": "left", "temperature_k": T0},
                {"surface": "right", "temperature_k": T0}
            ],
            "initial_temperature_k": T0,
            "regions": [{
                "physical_group": "bar",
                "sigma_ref_s_m": SIGMA,
                "conductivity_w_m_k": K
            }],
            "electromigration": [line()]
        }
    })
}

struct Bar {
    dir: Scratch,
    mesh: PathBuf,
}

fn bar(tag: &str, mesh: &TetMesh) -> Bar {
    let dir = Scratch::new("geode-", tag);
    let mesh = msh::write_uniform_bar(&dir, mesh, LX);
    Bar { dir, mesh }
}

impl Bar {
    fn run(&self, name: &str, spec: &Value) -> Result<Value, String> {
        run_report(&self.dir, "self-heating", name, spec)
    }

    /// The single evaluated line of a successful run.
    fn line(&self, name: &str, spec: &Value) -> Value {
        let r = self.run(name, spec).expect("solve");
        assert_eq!(r["termination"], "converged", "{r}");
        assert_eq!(r["electromigration"]["status"], "evaluated", "{r}");
        r["electromigration"]["lines"][0].clone()
    }
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

#[track_caller]
fn close(got: &Value, want: f64, rel: f64) {
    let got = f(got);
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{got} vs {want} (rel tol {rel})"
    );
}

#[test]
fn straight_bar_matches_the_closed_forms() {
    let b = bar("em-bar", &bar_mesh());
    let l = b.line("closed", &spec(&b.mesh, VOLTS));

    let j = SIGMA * VOLTS / (LX * UNIT_M);
    let rise = SIGMA * VOLTS * VOLTS / K;
    let t_avg = T0 + rise / 12.0;
    close(&l["current_density_avg_a_m2"], j, 1e-9);
    close(&l["current_density_max_a_m2"], j, 1e-9);
    // The 8-cell P1 average of the parabola is low by 1/64 of the rise
    // (~2e-4 K).
    assert!((f(&l["temperature_avg_k"]) - t_avg).abs() < 5e-4, "{l}");
    assert!((f(&l["temperature_max_k"]) - T0 - rise / 8.0).abs() < 5e-4);
    close(&l["resistivity_ohm_m"], 1.0 / SIGMA, 1e-12);

    let k_b_ev = K_B_J / E;
    let mttf = BLACK_A * j.powf(-BLACK_N) * (EA_EV / (k_b_ev * t_avg)).exp();
    assert_eq!(l["black"]["state"], "finite");
    // 1e-4 relative: T0 in place of t_avg would be off by ~1.4e-3.
    close(&l["black"]["mttf_s"], mttf, 1e-4);

    let jl_crit = 2.0 * OMEGA * SIGMA_CRIT / (Z_STAR * E / SIGMA);
    close(&l["blech"]["jl_a_per_m"], j * LINE_M, 1e-9);
    close(&l["blech"]["critical_jl_a_per_m"], jl_crit, 1e-9);
    assert_eq!(l["blech"]["immortal"], j * LINE_M < jl_crit);

    let kappa = DIFF * BULK * OMEGA / (K_B_J * t_avg);
    close(&l["korhonen"]["kappa_m2_s"], kappa, 1e-5);
    let tau = LINE_M * LINE_M / (std::f64::consts::PI.powi(2) * kappa);
    close(&l["korhonen"]["time_constant_s"], tau, 1e-5);
    // t_end >> tau: the steady end stress G L / 2.
    assert!(1.0e6 > 30.0 * tau, "tau = {tau}");
    let g = Z_STAR * E / SIGMA * j / OMEGA;
    close(
        &l["korhonen"]["peak_tensile_stress_pa"],
        g * LINE_M / 2.0,
        1e-8,
    );
    assert_eq!(l["inputs"]["length_m"], LINE_M);
}

#[test]
fn blech_flips_across_the_critical_length() {
    let b = bar("em-blech", &bar_mesh());
    let j = SIGMA * VOLTS / (LX * UNIT_M);
    let critical_length = 2.0 * OMEGA * SIGMA_CRIT / (Z_STAR * E / SIGMA) / j;
    for (factor, immortal) in [(0.999, true), (1.001, false)] {
        let mut s = spec(&b.mesh, VOLTS);
        s["self_heating"]["electromigration"][0]["length_m"] = json!(factor * critical_length);
        let l = b.line(&format!("blech-{immortal}"), &s);
        assert_eq!(l["blech"]["immortal"], immortal, "{l}");
    }
}

#[test]
fn resistivity_is_taken_at_the_solved_temperature() {
    let b = bar("em-rho", &bar_mesh());
    let (alpha, t_ref) = (4.0e-3, 200.0);
    let mut s = spec(&b.mesh, VOLTS);
    s["self_heating"]["regions"][0]["alpha_per_k"] = json!(alpha);
    s["self_heating"]["regions"][0]["t_ref_k"] = json!(t_ref);
    let l = b.line("rho", &s);

    let t_avg = f(&l["temperature_avg_k"]);
    assert!((t_avg - T0).abs() < 0.05, "{t_avg}");
    let rho = (1.0 + alpha * (t_avg - t_ref)) / SIGMA;
    close(&l["resistivity_ohm_m"], rho, 1e-12);
    let crit = |rho: f64| 2.0 * OMEGA * SIGMA_CRIT / (Z_STAR * E * rho);
    close(&l["blech"]["critical_jl_a_per_m"], crit(rho), 1e-9);
    // Negative control: the reference resistivity is 40 % lower.
    let with_ref = crit(1.0 / SIGMA);
    assert!(f(&l["blech"]["critical_jl_a_per_m"]) < 0.8 * with_ref);
}

#[test]
fn notch_raises_the_largest_current_density_and_carries_the_note() {
    let b = bar("em-notch", &notched_mesh());
    let r = b.run("notch", &spec(&b.mesh, VOLTS)).expect("solve");
    let l = &r["electromigration"]["lines"][0];
    assert!(
        f(&l["current_density_max_a_m2"]) > 1.2 * f(&l["current_density_avg_a_m2"]),
        "{l}"
    );
    assert!(f(&l["temperature_max_k"]) > f(&l["temperature_avg_k"]));
    let note = r["electromigration"]["mesh_note"].as_str().unwrap();
    assert!(note.contains("mesh is refined"), "{note}");
}

#[test]
fn input_errors_name_the_field() {
    let b = bar("em-errors", &bar_mesh());
    let check = |name: &str, needle: &str, edit: &dyn Fn(&mut Value)| {
        let mut s = spec(&b.mesh, VOLTS);
        edit(&mut s["self_heating"]);
        let e = b.run(name, &s).expect_err(name);
        assert!(e.contains(needle), "{name}: {e}");
    };
    let remove = |v: &mut Value, key: &str| {
        v.as_object_mut().unwrap().remove(key).expect("key present");
    };
    check("zero-sigma", "sigma_ref_s_m", &|h| {
        h["regions"][0]["sigma_ref_s_m"] = json!(0.0);
    });
    check("unknown-region", "physical_group", &|h| {
        h["electromigration"][0]["physical_group"] = json!("nowhere");
    });
    for (block, key) in [
        ("black", "a"),
        ("black", "n"),
        ("black", "ea_ev"),
        ("blech", "critical_stress_pa"),
        ("korhonen", "diffusivity_m2_s"),
        ("korhonen", "bulk_modulus_pa"),
        ("korhonen", "t_end_s"),
        ("korhonen", "n_cells"),
        ("korhonen", "n_steps"),
    ] {
        check(key, &format!("`{key}`"), &|h| {
            remove(&mut h["electromigration"][0][block], key);
        });
    }
    // The shared constants, for Korhonen alone and for Blech alone.
    for other in ["blech", "korhonen"] {
        for key in ["length_m", "atomic_volume_m3", "z_star"] {
            check(&format!("{other}-{key}"), key, &|h| {
                let line = &mut h["electromigration"][0];
                remove(
                    line,
                    if other == "blech" {
                        "korhonen"
                    } else {
                        "blech"
                    },
                );
                remove(line, key);
            });
        }
    }
    check("unused-length", "length_m", &|h| {
        let line = &mut h["electromigration"][0];
        remove(line, "blech");
        remove(line, "korhonen");
    });
    check("no-model", "no model", &|h| {
        h["electromigration"] = json!([{"physical_group": "bar"}]);
    });
    check("twice", "more than once", &|h| {
        h["electromigration"] = json!([line(), line()]);
    });
}

#[test]
fn unrequested_models_and_the_section_are_absent() {
    let b = bar("em-absent", &bar_mesh());
    let mut s = spec(&b.mesh, VOLTS);
    s["self_heating"]["electromigration"] = json!([{
        "physical_group": "bar",
        "black": {"a": BLACK_A, "n": BLACK_N, "ea_ev": EA_EV}
    }]);
    let l = b.line("black-only", &s);
    let l = l.as_object().unwrap();
    assert!(l.contains_key("black"));
    assert!(
        !l.contains_key("blech") && !l.contains_key("korhonen"),
        "{l:?}"
    );

    s["self_heating"]
        .as_object_mut()
        .unwrap()
        .remove("electromigration");
    let r = b.run("none", &s).expect("solve");
    assert!(!r.as_object().unwrap().contains_key("electromigration"));
}

#[test]
fn zero_and_tiny_currents_report_an_unlimited_lifetime() {
    let b = bar("em-zero", &bar_mesh());
    let l = b.line("zero", &spec(&b.mesh, 0.0));
    assert_eq!(f(&l["current_density_avg_a_m2"]), 0.0);
    assert_eq!(
        l["black"],
        json!({"state": "unlimited", "reason": "zero_current_density"})
    );
    assert_eq!(l["blech"]["immortal"], true);
    assert_eq!(f(&l["korhonen"]["peak_tensile_stress_pa"]), 0.0);

    // |J| ~ 3e-90 A/m², so |J|⁻⁴ is beyond the double range.
    let mut s = spec(&b.mesh, 1.0e-100);
    s["self_heating"]["electromigration"][0]["black"]["n"] = json!(4.0);
    let l = b.line("tiny", &s);
    assert!(f(&l["current_density_avg_a_m2"]) > 0.0, "{l}");
    assert_eq!(
        l["black"],
        json!({"state": "unlimited", "reason": "overflow"})
    );
}

#[test]
fn unusable_runs_report_the_reason_and_no_lifetime() {
    let b = bar("em-unusable", &bar_mesh());
    for (name, volts, picard, reason) in [
        ("limit", 1.0e-2, json!({"max_iter": 1}), "not_converged"),
        ("ceiling", 1.0e-1, json!({"t_max_k": 320.0}), "runaway"),
        ("first", 10.0, json!({"t_max_k": 320.0}), "runaway"),
    ] {
        let mut s = spec(&b.mesh, volts);
        s["self_heating"]["regions"][0]["alpha_per_k"] = json!(4.0e-3);
        s["self_heating"]["picard"] = picard;
        let r = b.run(name, &s).expect("report");
        assert_eq!(r["termination"], reason, "{name}");
        assert_eq!(
            r["electromigration"],
            json!({"status": "not_evaluated", "reason": reason}),
            "{name}"
        );
    }
}
