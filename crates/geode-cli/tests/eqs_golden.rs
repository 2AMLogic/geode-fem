//! Golden tests (issue #1494): `geode eqs` on the two-layer leaky
//! capacitor (Maxwell-Wagner bar) of `crates/geode-core/tests/eqs_transient.rs`.
//!
//! The bar is built in mesh units of mm and tolerances are those of the
//! matching library assertions. Layers `layer1` / `layer2` (`x <` / `> L/2`)
//! have `C_k = eps_k A/d`, `G_k = sigma_k A/d` (d = L/2); terminals `a`
//! (`x = 0`) and `b` (`x = L`); `plate` is the mid-plane floating conductor.

#[path = "support/msh.rs"]
mod msh;
#[path = "support/scratch.rs"]
mod scratch_support;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use geode_core::mesh::cube_tet_mesh;
use scratch_support::Scratch;
use serde_json::{Value, json};

const E0: f64 = 8.854_187_812_8e-12;
const UNIT_M: f64 = 1e-3;
const L_MM: f64 = 10.0;
const L: f64 = L_MM * UNIT_M;
const AREA: f64 = L * L;
const V0: f64 = 10.0;
const EPS_R: [f64; 2] = [4.0, 2.0];

#[path = "support/cli.rs"]
mod cli_support;
#[path = "support/static_spec.rs"]
mod static_spec;
use cli_support::geode;

fn write_bar(dir: &Path) -> PathBuf {
    let mut mesh = cube_tet_mesh(4, 1.0);
    for p in &mut mesh.nodes {
        *p = [p[0] * L_MM, p[1] * L_MM, p[2] * L_MM];
    }
    let cx = |t: &[u32; 4]| t.iter().map(|&v| mesh.nodes[v as usize][0]).sum::<f64>() / 4.0;
    let (mut l1, mut l2) = (Vec::new(), Vec::new());
    for t in &mesh.tets {
        if cx(t) < 0.5 * L_MM {
            l1.push(*t);
        } else {
            l2.push(*t);
        }
    }
    let on_plane = |f: &[u32; 3], x: f64| {
        f.iter()
            .all(|&n| (mesh.nodes[n as usize][0] - x).abs() < 1e-12)
    };
    let mut faces: BTreeSet<[u32; 3]> = BTreeSet::new();
    for t in &mesh.tets {
        for skip in 0..4 {
            let mut f: Vec<u32> = (0..4).filter(|&i| i != skip).map(|i| t[i]).collect();
            f.sort_unstable();
            faces.insert([f[0], f[1], f[2]]);
        }
    }
    let at =
        |x: f64| -> Vec<[u32; 3]> { faces.iter().copied().filter(|f| on_plane(f, x)).collect() };
    let (a, mid, b) = (at(0.0), at(0.5 * L_MM), at(L_MM));
    assert!(!a.is_empty() && !mid.is_empty() && !b.is_empty());
    let text = msh::write_msh_volumes(
        &mesh.nodes,
        &[(1, "layer1", l1.as_slice()), (2, "layer2", l2.as_slice())],
        &[
            (11, "a", a.as_slice()),
            (12, "b", b.as_slice()),
            (13, "plate", mid.as_slice()),
        ],
    );
    let path = dir.join("bar.msh");
    std::fs::write(&path, text).unwrap();
    path
}

fn materials(s1: f64, s2: f64) -> Value {
    json!([
        {"physical_group": "layer1", "eps_r": [EPS_R[0], 0.0], "conductivity_s_m": s1},
        {"physical_group": "layer2", "eps_r": [EPS_R[1], 0.0], "conductivity_s_m": s2},
    ])
}

fn spec(mesh: &Path, s1: f64, s2: f64, section: &str, body: Value) -> Value {
    let mut s = json!({
        "schema_version": 1,
        "mesh": {"path": mesh.to_str().unwrap(), "length_unit_m": UNIT_M},
        "materials": materials(s1, s2),
    });
    s[section] = body;
    s
}

fn run(dir: &Path, sub: &str, name: &str, spec: &Value) -> Result<Value, String> {
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, serde_json::to_vec(spec).unwrap()).unwrap();
    let out = geode(&[sub, path.to_str().unwrap()]);
    let v: Value = serde_json::from_slice(&out.stdout).expect("JSON report");
    if out.status.success() {
        Ok(v)
    } else {
        Err(v["error"]["message"].as_str().unwrap_or("").to_string())
    }
}

struct Rc {
    c: [f64; 2],
    g: [f64; 2],
}

fn rc(s1: f64, s2: f64) -> Rc {
    let d = 0.5 * L;
    Rc {
        c: [EPS_R[0] * E0 * AREA / d, EPS_R[1] * E0 * AREA / d],
        g: [s1 * AREA / d, s2 * AREA / d],
    }
}

fn tau(r: &Rc) -> f64 {
    (r.c[0] + r.c[1]) / (r.g[0] + r.g[1])
}

/// Interface potential (Maxwell-Wagner) at time `t`, `a` at `V0`, `b` at 0.
fn phi(r: &Rc, t: f64) -> f64 {
    let p0 = V0 * r.c[0] / (r.c[0] + r.c[1]);
    let pinf = V0 * r.g[0] / (r.g[0] + r.g[1]);
    pinf + (p0 - pinf) * (-t / tau(r)).exp()
}

fn step_terminals() -> Value {
    json!([
        {"name": "a", "waveform": {"kind": "step", "t0": 0.0, "v": V0}},
        {"name": "b", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
    ])
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn floating_plate_follows_maxwell_wagner_curve() {
    let dir = Scratch::new("geode-", "eqs-plate");
    let mesh = write_bar(&dir);
    let r = rc(1e-10, 3e-10);
    let tau = tau(&r);
    let s = spec(
        &mesh,
        1e-10,
        3e-10,
        "eqs",
        json!({
            "terminals": step_terminals(),
            "floating": ["plate"],
            "transient": {"n_steps": 6000, "t_end": 6.0 * tau},
        }),
    );
    let rep = run(&dir, "eqs", "plate", &s).expect("solve");
    assert_eq!(rep["kind"], "eqs");
    assert_eq!(rep["eqs"]["mode"], "transient");
    assert!(rep.get("admittance").is_none());
    let steps = rep["transient"]["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 6001);
    let mut err: f64 = 0.0;
    let scale = r.g[0] * V0;
    for st in steps {
        let t = st["t_s"].as_f64().unwrap();
        let p = st["floating_phi_v"][0].as_f64().unwrap();
        err = err.max((p - phi(&r, t)).abs() / V0);
        if t > 0.0 {
            assert!(st["floating_current_a"][0].as_f64().unwrap().abs() < 1e-9 * scale);
            assert!(st["charge_residual"].as_f64().unwrap() < 1e-8);
        } else {
            assert!(st["charge_residual"].is_null());
        }
    }
    assert!(err < 2e-3, "floating plate max error {err}");
    assert_eq!(
        rep["transient"]["energy_quadrature"],
        "cond:trapezoid,disp:midpoint"
    );
}

#[test]
fn interface_field_and_terminal_currents_at_one_tau() {
    let dir = Scratch::new("geode-", "eqs-mw");
    let mesh = write_bar(&dir);
    let r = rc(1e-10, 3e-10);
    let tau = tau(&r);
    let s = spec(
        &mesh,
        1e-10,
        3e-10,
        "eqs",
        json!({
            "terminals": step_terminals(),
            "transient": {"n_steps": 2000, "t_end": tau},
        }),
    );
    let rep = run(&dir, "eqs", "mw", &s).expect("solve");
    assert_eq!(rep["transient"]["regions"], json!(["layer1", "layer2"]));
    let last = rep["transient"]["steps"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    let p = phi(&r, last["t_s"].as_f64().unwrap());
    // Layer-1 field = (V0 - phi)/d, in V/m.
    let e_x = (V0 - p) / (0.5 * L);
    let e1 = f64s(&last["region_e_v_m"][0]);
    assert!((e1[0] - e_x).abs() / e_x < 2e-3, "{} vs {e_x}", e1[0]);
    assert!(e1[1].abs() < 1e-6 * e_x && e1[2].abs() < 1e-6 * e_x);
    // Conduction G1 (V0 - phi); displacement -C1 dphi/dt; SI amperes.
    let pinf = V0 * r.g[0] / (r.g[0] + r.g[1]);
    let dphidt = -(p - pinf) / tau;
    let (ic, id) = (r.g[0] * (V0 - p), -r.c[0] * dphidt);
    let (mc, md) = (
        last["i_cond_a"][0].as_f64().unwrap(),
        last["i_disp_a"][0].as_f64().unwrap(),
    );
    assert!((mc - ic).abs() / ic < 3e-3, "{mc} vs {ic}");
    assert!((md - id).abs() / id.abs() < 3e-3, "{md} vs {id}");
    // Delivered energy: conduction part is positive, trapezoid reported.
    let ec = f64s(&rep["transient"]["delivered_energy_cond_j"]);
    assert!(ec[0] > 0.0 && ec[1].abs() < 1e-12, "{ec:?}");
}

#[test]
fn admittance_matches_series_layers() {
    let dir = Scratch::new("geode-", "eqs-y");
    let mesh = write_bar(&dir);
    let r = rc(1e-10, 3e-10);
    let tau = tau(&r);
    let omegas = [0.0, 1.0 / tau, 30.0 / tau];
    let freqs: Vec<f64> = omegas.iter().map(|w| w / std::f64::consts::TAU).collect();
    for floating in [json!([]), json!(["plate"])] {
        let s = spec(
            &mesh,
            1e-10,
            3e-10,
            "eqs",
            json!({
                "terminals": [{"name": "a"}, {"name": "b"}],
                "floating": floating,
                "frequencies": freqs,
            }),
        );
        let rep = run(&dir, "eqs", "y", &s).expect("solve");
        assert_eq!(rep["eqs"]["mode"], "admittance");
        assert!(rep.get("transient").is_none());
        let ys = rep["admittance"].as_array().unwrap();
        assert_eq!(ys.len(), omegas.len());
        for (y, &omega) in ys.iter().zip(&omegas) {
            let (a1, b1) = (r.g[0], omega * r.c[0]);
            let (a2, b2) = (r.g[1], omega * r.c[1]);
            let (d1, d2) = (a1 * a1 + b1 * b1, a2 * a2 + b2 * b2);
            let (zr, zi) = (a1 / d1 + a2 / d2, -b1 / d1 - b2 / d2);
            let zz = zr * zr + zi * zi;
            let (yr, yi) = (zr / zz, -zi / zz);
            let mag = yr.hypot(yi);
            let g = |k: &str, i: usize, j: usize| y[k][i][j].as_f64().unwrap();
            assert!((g("g_siemens", 0, 0) - yr).abs() < 1e-8 * mag, "re {omega}");
            assert!(
                (g("y_im_siemens", 0, 0) - yi).abs() < 1e-8 * mag,
                "im {omega}"
            );
            assert!((g("g_siemens", 0, 1) + yr).abs() < 1e-8 * mag);
            if omega == 0.0 {
                assert!(y["c_farad"].is_null());
            } else {
                // C = Im Y / omega.
                let c = y["c_farad"][0][0].as_f64().unwrap();
                assert!((c - yi / omega).abs() < 1e-8 * mag / omega);
            }
        }
    }
}

#[test]
fn sigma_zero_divider_matches_geode_capacitance() {
    let dir = Scratch::new("geode-", "eqs-cap");
    let mesh = write_bar(&dir);
    let cap = run(
        &dir,
        "capacitance",
        "cap",
        &spec(
            &mesh,
            0.0,
            0.0,
            "capacitance",
            json!({"terminals": ["a", "plate"], "ground": ["b"]}),
        ),
    )
    .expect("capacitance");
    let c = |i: usize, j: usize| cap["c_farad"][i][j].as_f64().unwrap();
    // Uncharged floating plate: Q_p = C_pa V_a + C_pp phi_p = 0.
    let want = -c(1, 0) / c(1, 1) * V0;
    let s = spec(
        &mesh,
        0.0,
        0.0,
        "eqs",
        json!({
            "terminals": step_terminals(),
            "floating": ["plate"],
            "transient": {"n_steps": 20, "t_end": 1e-3},
        }),
    );
    let rep = run(&dir, "eqs", "div", &s).expect("solve");
    for st in rep["transient"]["steps"].as_array().unwrap() {
        let p = st["floating_phi_v"][0].as_f64().unwrap();
        assert!((p - want).abs() < 1e-9 * V0, "{p} vs {want}");
        assert!(st["i_cond_a"][0].as_f64().unwrap() == 0.0);
    }
}

#[test]
fn constant_drive_settles_to_geode_conduction() {
    let dir = Scratch::new("geode-", "eqs-dc");
    let mesh = write_bar(&dir);
    let r = rc(1e-10, 3e-10);
    let tau = tau(&r);
    let dc = run(
        &dir,
        "conduction",
        "dc",
        &spec(
            &mesh,
            1e-10,
            3e-10,
            "conduction",
            json!({"terminals": ["a", "b"]}),
        ),
    )
    .expect("conduction");
    let g_aa = dc["g_siemens"][0][0].as_f64().unwrap();
    let s = spec(
        &mesh,
        1e-10,
        3e-10,
        "eqs",
        json!({
            "terminals": step_terminals(),
            "transient": {"dt": tau / 50.0, "t_end": 30.0 * tau},
        }),
    );
    let rep = run(&dir, "eqs", "dc", &s).expect("solve");
    let last = rep["transient"]["steps"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    let i = last["i_cond_a"][0].as_f64().unwrap();
    assert!(
        (i - g_aa * V0).abs() < 1e-6 * g_aa * V0,
        "{i} vs {}",
        g_aa * V0
    );
    assert!(last["i_disp_a"][0].as_f64().unwrap().abs() < 1e-6 * g_aa * V0);
}

#[test]
fn invalid_specs_are_rejected_at_check_time() {
    let dir = Scratch::new("geode-", "eqs-bad");
    let mesh = write_bar(&dir);
    let tr = |extra: Value| {
        let mut t = json!({"n_steps": 10, "t_end": 1e-3});
        for (k, v) in extra.as_object().unwrap() {
            t[k] = v.clone();
        }
        t
    };
    let eqs = |terms: Value, rest: Value| {
        let mut e = json!({"terminals": terms});
        for (k, v) in rest.as_object().unwrap() {
            e[k] = v.clone();
        }
        spec(&mesh, 1e-10, 3e-10, "eqs", e)
    };
    let bad = |name: &str, s: Value, needle: &str| {
        for sub in ["eqs", "check"] {
            let e = run(&dir, sub, name, &s).expect_err(name);
            assert!(e.contains(needle), "{sub} {name}: `{e}` lacks `{needle}`");
        }
    };
    bad(
        "unknown_terminal",
        eqs(
            json!([{"name": "nope", "waveform": {"kind": "step", "t0": 0.0, "v": 1.0}}]),
            json!({"transient": tr(json!({}))}),
        ),
        "nope",
    );
    bad(
        "neg_sigma",
        {
            let mut s = eqs(step_terminals(), json!({"transient": tr(json!({}))}));
            s["materials"] = materials(-1.0, 3e-10);
            s
        },
        "layer1",
    );
    bad(
        "both_modes",
        eqs(
            step_terminals(),
            json!({"transient": tr(json!({})), "frequencies": [1.0]}),
        ),
        "not both",
    );
    bad(
        "neither_mode",
        eqs(step_terminals(), json!({})),
        "exactly one of `transient`",
    );
    bad(
        "non_monotone_pl",
        eqs(
            json!([
                {"name": "a", "waveform": {"kind": "pl", "points": [[0.0, 0.0], [2.0, 1.0], [1.0, 0.0]]}},
                {"name": "b", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
            ]),
            json!({"transient": tr(json!({}))}),
        ),
        "terminals[a]",
    );
    bad(
        "theta_low",
        eqs(
            step_terminals(),
            json!({"transient": tr(json!({"theta": 0.3}))}),
        ),
        "theta",
    );
    bad(
        "theta_high",
        eqs(
            step_terminals(),
            json!({"transient": tr(json!({"theta": 1.5}))}),
        ),
        "theta",
    );
    bad(
        "dt_zero",
        eqs(
            step_terminals(),
            json!({"transient": {"dt": 0.0, "t_end": 1e-3}}),
        ),
        "dt",
    );
    bad(
        "dt_and_n_steps",
        eqs(
            step_terminals(),
            json!({"transient": {"dt": 1e-4, "n_steps": 10, "t_end": 1e-3}}),
        ),
        "not both",
    );
    bad(
        "missing_waveform",
        eqs(
            json!([{"name": "a"}, {"name": "b"}]),
            json!({"transient": tr(json!({}))}),
        ),
        "waveform",
    );
    bad(
        "negative_rise",
        eqs(
            json!([
                {"name": "a", "waveform": {"kind": "pulse", "delay": 0.0, "rise": -1.0, "width": 1.0, "fall": 0.0, "v": 1.0}},
                {"name": "b", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
            ]),
            json!({"transient": tr(json!({}))}),
        ),
        "rise",
    );
}

#[test]
fn full_wave_sections_are_rejected_pre_mesh() {
    let dir = Scratch::new("geode-", "eqs-static");
    let base = spec(
        Path::new("does-not-exist.msh"),
        1e-10,
        3e-10,
        "eqs",
        json!({"terminals": step_terminals(), "transient": {"n_steps": 10, "t_end": 1e-3}}),
    );
    static_spec::assert_rejects_full_wave_sections(&dir, "eqs", &base);
}

#[test]
fn cookbook_example_uses_the_golden_bar_mesh() {
    // `examples/eqs/two_layer.msh` is this test's bar, byte for byte, so
    // the README's numbers stay pinned by the tests above. Regenerate with
    // `GEODE_WRITE_EXAMPLE_MESH=1`.
    let dir = Scratch::new("geode-", "eqs-example");
    let built = std::fs::read_to_string(write_bar(&dir)).unwrap();
    let committed = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/eqs/two_layer.msh");
    if std::env::var_os("GEODE_WRITE_EXAMPLE_MESH").is_some() {
        std::fs::write(&committed, &built).unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(&committed).expect("examples/eqs/two_layer.msh"),
        built,
        "examples/eqs/two_layer.msh is stale"
    );
}

/// Lossless two-layer capacitor driven by a delayed unit pulse on `a`
/// (`b` grounded), no floating conductor (issue #1528).
fn lossless_pulse_spec(mesh: &Path, edge: f64, dt: f64, t_end: f64) -> Value {
    spec(
        mesh,
        0.0,
        0.0,
        "eqs",
        json!({
            "terminals": [
                {"name": "a", "waveform": {"kind": "pulse", "delay": 1.0, "rise": edge,
                                           "width": 2.0 - edge, "fall": edge, "v": 1.0}},
                {"name": "b", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
            ],
            "transient": {"dt": dt, "t_end": t_end},
        }),
    )
}

#[test]
fn closed_lossless_pulse_has_zero_net_displacement_work() {
    let dir = Scratch::new("geode-", "eqs-closed-pulse");
    let mesh = write_bar(&dir);
    let r = rc(0.0, 0.0);
    let c_series = r.c[0] * r.c[1] / (r.c[0] + r.c[1]);
    // (edge time, step sizes, end time): discontinuous edges, then 0.5 s ramps.
    let cases: [(f64, &[f64], f64); 2] = [
        (0.0, &[1.0, 0.5, 0.25, 0.125], 4.0),
        (0.5, &[0.25, 0.125, 0.0625, 0.03125, 0.015625], 5.0),
    ];
    for (edge, dts, t_end) in cases {
        for &dt in dts {
            let s = lossless_pulse_spec(&mesh, edge, dt, t_end);
            let rep = run(&dir, "eqs", "closed", &s).expect("solve");
            let w = f64s(&rep["transient"]["delivered_energy_disp_j"])[0];
            assert!(
                w.abs() < 1e-9 * c_series,
                "edge {edge} dt {dt}: net displacement work {w} vs C V^2 {c_series}"
            );
        }
    }
}

// ---- axisymmetric two-shell coax (issue #1977) -----------------------------

/// Coax radii `a < b < c` in mm: shell 1 = `[AX_A, AX_B]`
/// (`dielectric_inner`, on the grounded `inner` electrode), shell 2 =
/// `[AX_B, AX_C]` (`dielectric_outer`, on the driven `outer` electrode),
/// both `AX_LEN` long with insulated ends. The junction `shield`
/// (`r = AX_B`) stays unlisted: its nodes are free unknowns.
const AX_A: f64 = 1.0;
const AX_B: f64 = 1.6;
const AX_C: f64 = 2.5;
const AX_LEN: f64 = 1.0;
/// Meridian resolution: 16 + 16 radial x 4 axial divisions (256 triangles).
const AX_NR: usize = 16;
const AX_NZ: usize = 4;
/// Time step `dt = tau / AX_STEPS_PER_TAU` (backward Euler).
const AX_STEPS_PER_TAU: usize = 500;
/// Late sample time `t = AX_LATE_TAU · tau`.
const AX_LATE_TAU: usize = 10;
const AX_SIGMA: [f64; 2] = [1e-10, 3e-10];

struct AxRc {
    c: [f64; 2],
    g: [f64; 2],
}

/// `C_j = 2 pi eps_j L / ln(r_out,j / r_in,j)` (F) and
/// `G_j = 2 pi sigma_j L / ln(r_out,j / r_in,j)` (S) of the two shells.
fn ax_rc() -> AxRc {
    let k = std::f64::consts::TAU * AX_LEN * UNIT_M;
    let (l1, l2) = ((AX_B / AX_A).ln(), (AX_C / AX_B).ln());
    AxRc {
        c: [EPS_R[0] * E0 * k / l1, EPS_R[1] * E0 * k / l2],
        g: [AX_SIGMA[0] * k / l1, AX_SIGMA[1] * k / l2],
    }
}

/// `(V_init, V_inf, tau)`: `V_init = V0 C2 / (C1 + C2)`,
/// `V_inf = V0 G2 / (G1 + G2)`, `tau = (C1 + C2) / (G1 + G2)`.
fn ax_dividers(r: &AxRc) -> (f64, f64, f64) {
    (
        V0 * r.c[1] / (r.c[0] + r.c[1]),
        V0 * r.g[1] / (r.g[0] + r.g[1]),
        (r.c[0] + r.c[1]) / (r.g[0] + r.g[1]),
    )
}

/// Interface reference `V_inf + (V_init − V_inf) exp(−t / tau)`.
fn ax_phi(r: &AxRc, t: f64) -> f64 {
    let (v_init, v_inf, tau) = ax_dividers(r);
    v_inf + (v_init - v_inf) * (-t / tau).exp()
}

fn ax_spec(mesh: &Path, unit_m: f64, section: &str, body: Value) -> Value {
    let mut spec = json!({
        "schema_version": 1,
        "mesh": {
            "path": mesh.to_str().unwrap(),
            "length_unit_m": unit_m,
            "geometry": "axisymmetric"
        },
        "materials": [
            {"physical_group": "dielectric_inner", "eps_r": [EPS_R[0], 0.0],
             "conductivity_s_m": AX_SIGMA[0]},
            {"physical_group": "dielectric_outer", "eps_r": [EPS_R[1], 0.0],
             "conductivity_s_m": AX_SIGMA[1]},
        ],
    });
    spec[section] = body;
    spec
}

/// Voltage step `V0` on the driven `outer` electrode, ground on `inner`.
fn ax_step_terminals() -> Value {
    json!([
        {"name": "outer", "waveform": {"kind": "step", "t0": 0.0, "v": V0}},
        {"name": "inner", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
    ])
}

fn ax_transient(r: &AxRc) -> Value {
    json!({"n_steps": AX_LATE_TAU * AX_STEPS_PER_TAU,
           "t_end": AX_LATE_TAU as f64 * ax_dividers(r).2})
}

#[test]
fn axisymmetric_two_shell_voltage_step_reports_amperes() {
    // Mesh: a = 1 mm, b = 1.6 mm, c = 2.5 mm, L = 1 mm, 16 + 16 radial x 4
    // axial divisions. Time step dt = tau / 500, backward Euler. Samples at
    // the interface: t = 0+ (capacitive divider), t = tau and the late time
    // t = 10 tau (DC limit), each read off the terminal currents of shell 2
    // and its mean field. Metres, millimetres and micrometres must report the
    // same amperes and V/m.
    let dir = Scratch::new("geode-", "eqs-axi");
    let r = ax_rc();
    let (v_init, v_inf, tau) = ax_dividers(&r);
    assert!(v_init < v_inf && (v_init - v_inf).abs() > 0.1 * V0);
    let i_dc = V0 * r.g[0] * r.g[1] / (r.g[0] + r.g[1]);
    let samples = [
        (0usize, 0.0f64),
        (AX_STEPS_PER_TAU, tau),
        (AX_LATE_TAU * AX_STEPS_PER_TAU, AX_LATE_TAU as f64 * tau),
    ];
    let mut seen: Vec<(String, Vec<[f64; 4]>)> = Vec::new();
    for (tag, unit_m, k) in [
        ("metres", 1.0_f64, 1e-3_f64),
        ("millimetres", UNIT_M, 1.0),
        ("micrometres", 1e-6, 1e3),
    ] {
        let mesh = dir.join(format!("coax_{tag}.msh"));
        std::fs::write(
            &mesh,
            msh::coaxial_meridian_msh(
                AX_A * k,
                AX_B * k,
                AX_C * k,
                AX_LEN * k,
                AX_NR,
                AX_NR,
                AX_NZ,
            ),
        )
        .unwrap();
        let spec = ax_spec(
            &mesh,
            unit_m,
            "eqs",
            json!({
                "terminals": ax_step_terminals(),
                "transient": ax_transient(&r),
            }),
        );
        let rep = run(&dir, "eqs", tag, &spec).expect("solve");
        assert_eq!(rep["kind"], "eqs");
        assert_eq!(rep["eqs"]["mode"], "transient");
        assert_eq!(rep["eqs"]["element"], "p1_tri_axisymmetric");
        assert_eq!(rep["eqs"]["n_dof"], (2 * AX_NR + 1) * (AX_NZ + 1));
        assert_eq!(rep["eqs"]["terminals"][0]["n_lines"], AX_NZ);
        assert_eq!(rep["eqs"]["terminals"][0]["n_triangles"], 0);
        assert_eq!(rep["eqs"]["terminals"][0]["n_nodes"], AX_NZ + 1);
        assert_eq!(rep["eqs"]["floating"], json!([]));
        assert_eq!(rep["mesh"]["geometry"], "axisymmetric");
        assert_eq!(rep["mesh"]["n_tets"], 0);
        assert_eq!(rep["mesh"]["n_triangles"], 4 * AX_NR * AX_NZ);
        assert_eq!(rep["transient"]["n_steps"], AX_LATE_TAU * AX_STEPS_PER_TAU);
        assert_eq!(
            rep["transient"]["regions"],
            json!(["dielectric_inner", "dielectric_outer"])
        );
        assert!(rep.get("admittance").is_none());
        let steps = rep["transient"]["steps"].as_array().unwrap();
        assert_eq!(steps.len(), AX_LATE_TAU * AX_STEPS_PER_TAU + 1);

        let mut got = Vec::new();
        for (k, t_want) in samples {
            let st = &steps[k];
            let t = st["t_s"].as_f64().unwrap();
            assert!(
                (t - t_want).abs() < 1e-9 * tau,
                "{tag}: step {k} at t = {t}"
            );
            // Shell 2 sits between the interface (phi) and the driven
            // electrode (V0): conduction G2 (V0 - phi), displacement
            // -C2 dphi/dt, mean field Er = -2 (V0 - phi) / ((b + c) ln(c/b)).
            let d_v = V0 - ax_phi(&r, t);
            let ic = r.g[1] * d_v;
            let id = if k == 0 {
                0.0
            } else {
                r.c[1] * (v_init - v_inf) * (-t / tau).exp() / tau
            };
            let e_r = -2.0 * d_v / ((AX_B + AX_C) * (AX_C / AX_B).ln()) / UNIT_M;
            let (m_c, m_d) = (
                st["i_cond_a"][0].as_f64().unwrap(),
                st["i_disp_a"][0].as_f64().unwrap(),
            );
            let e = f64s(&st["region_e_v_m"][1]);
            let scale = r.g[0] * V0;
            assert!(
                (m_c - ic).abs() < 1e-3 * scale,
                "{tag} t = {t}: {m_c} vs {ic}"
            );
            if k == 0 {
                // The charging pulse at t = 0 is impulsive and not reported.
                assert!(m_d == 0.0 && st["charge_residual"].is_null());
            } else if k == AX_STEPS_PER_TAU {
                assert!(
                    (m_d - id).abs() < 3e-3 * id.abs(),
                    "{tag} t = {t}: {m_d} vs {id}"
                );
                assert!(st["charge_residual"].as_f64().unwrap() < 1e-8);
            } else {
                // In the tail the current is e^-10 of its t = 0+ size and
                // backward Euler's step derivative lags by t dt / (2 tau²).
                let id_scale = r.c[1] * (v_inf - v_init) / tau;
                assert!(
                    (m_d - id).abs() < 3e-3 * id_scale && m_d.abs() < 1.02 * id.abs(),
                    "{tag} t = {t}: {m_d} vs {id}"
                );
                assert!(st["charge_residual"].as_f64().unwrap() < 1e-8);
            }
            assert!(
                (e[0] - e_r).abs() < 1e-3 * e_r.abs(),
                "{tag} t = {t}: {e:?} vs {e_r}"
            );
            assert!(e[1] == 0.0 && e[2].abs() < 1e-3 * e_r.abs(), "{tag}: {e:?}");
            got.push([t, m_c, m_d, e[0]]);
        }
        let last = &steps[AX_LATE_TAU * AX_STEPS_PER_TAU];
        assert!(
            (last["i_cond_a"][0].as_f64().unwrap() - i_dc).abs() < 1e-3 * i_dc,
            "{tag}: {} vs {i_dc}",
            last["i_cond_a"][0]
        );
        assert!(last["i_disp_a"][0].as_f64().unwrap().abs() < 1e-3 * i_dc);

        // `geode check` resolves the same spec.
        let check = run(&dir, "check", tag, &spec).expect("check");
        assert_eq!(check["analysis"], "eqs");
        assert_eq!(check["mesh"]["geometry"], "axisymmetric");
        assert_eq!(check.get("resources"), Some(&Value::Null));
        seen.push((tag.to_string(), got));
    }
    // The length unit rescales the revolved metric and the gradients
    // together: identical currents (A) and fields (V/m) to round-off.
    for (tag, got) in &seen[1..] {
        for (a, b) in seen[0].1.iter().zip(got) {
            assert!(
                (a[1] - b[1]).abs() < 1e-9 * i_dc && (a[3] - b[3]).abs() < 1e-9 * a[3].abs(),
                "{tag}: {b:?} vs {a:?}"
            );
        }
    }
}

#[test]
fn axisymmetric_eqs_rejects_admittance_and_bad_conductors() {
    let dir = Scratch::new("geode-", "eqs-axi-bad");
    // 1. The admittance stays on the 3-D path: rejected before the mesh is read.
    let admittance = ax_spec(
        Path::new("does-not-exist.msh"),
        UNIT_M,
        "eqs",
        json!({"terminals": [{"name": "outer"}, {"name": "inner"}], "frequencies": [1.0]}),
    );
    for sub in ["eqs", "check"] {
        let e = run(&dir, sub, "admittance", &admittance).expect_err(sub);
        assert!(
            e.contains("axisymmetric")
                && e.contains("`eqs.transient`")
                && e.contains("frequencies"),
            "{sub}: {e}"
        );
    }
    let empty = ax_spec(
        Path::new("does-not-exist.msh"),
        UNIT_M,
        "eqs",
        json!({"terminals": [], "transient": {"n_steps": 2, "t_end": 1.0}}),
    );
    for sub in ["eqs", "check"] {
        let e = run(&dir, sub, "empty", &empty).expect_err(sub);
        assert!(
            e.contains("curve (a dimension-1 physical group)"),
            "{sub}: {e}"
        );
    }
    // 2. The other analyses are still 3-D only.
    let inductance = ax_spec(
        Path::new("does-not-exist.msh"),
        UNIT_M,
        "inductance",
        json!({"paths": [{"name": "p", "conductor": "c", "source": "a", "sink": "b"}]}),
    );
    for sub in ["inductance", "check"] {
        let e = run(&dir, sub, "inductance", &inductance).expect_err(sub);
        assert!(
            e.contains("axisymmetric") && e.contains("`capacitance`"),
            "{sub}: {e}"
        );
    }
    // 3. Unknown dim-1 group names report their dimension.
    let mesh = dir.join("coax.msh");
    std::fs::write(
        &mesh,
        msh::coaxial_meridian_msh(AX_A, AX_B, AX_C, AX_LEN, 2, 2, 2),
    )
    .unwrap();
    let e = run(
        &dir,
        "eqs",
        "missing",
        &ax_spec(
            &mesh,
            UNIT_M,
            "eqs",
            json!({
                "terminals": [
                    {"name": "nope", "waveform": {"kind": "step", "t0": 0.0, "v": V0}},
                    {"name": "inner", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}}
                ],
                "floating": ["also_missing"],
                "transient": {"n_steps": 10, "t_end": 1e-3},
            }),
        ),
    )
    .expect_err("missing groups");
    assert!(
        e.contains("`nope` (dim 1, eqs terminal)")
            && e.contains("`also_missing` (dim 1, eqs floating conductor)"),
        "{e}"
    );
    // 4. Electrodes that share a mesh node are shorted.
    let e = run(
        &dir,
        "eqs",
        "shorted",
        &ax_spec(
            &mesh,
            UNIT_M,
            "eqs",
            json!({
                "terminals": [
                    {"name": "outer", "waveform": {"kind": "step", "t0": 0.0, "v": V0}},
                    {"name": "bottom", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}}
                ],
                "transient": {"n_steps": 10, "t_end": 1e-3},
            }),
        ),
    )
    .expect_err("shorted");
    assert!(e.contains("shorted"), "{e}");
}

#[test]
fn t_end_must_be_a_multiple_of_dt() {
    let dir = Scratch::new("geode-", "eqs-t-end");
    let mesh = write_bar(&dir);
    for t_end in [1.49, 1.51] {
        let s = lossless_pulse_spec(&mesh, 0.0, 1.0, t_end);
        let err = run(&dir, "eqs", "bad_end", &s).expect_err("must be rejected");
        assert!(err.contains("integer multiple of dt"), "{err}");
        let path = dir.join("bad_end.json");
        let out = geode(&["check", path.to_str().unwrap()]);
        assert!(!out.status.success(), "check accepted t_end {t_end}");
    }
    // Exact multiples are accepted, including a floating-point one.
    for (dt, t_end) in [(0.5, 1.5), (0.1, 0.3)] {
        let s = lossless_pulse_spec(&mesh, 0.0, dt, t_end);
        run(&dir, "eqs", "ok_end", &s).expect("accepted");
    }
}

// ---- periodic pulse train (issue #1978) ------------------------------------

/// One unipolar pulse of a `pulse_train` waveform inside its period.
#[derive(Debug, Clone, Copy)]
struct Pulse {
    delay: f64,
    rise: f64,
    width: f64,
    fall: f64,
    v: f64,
}

impl Pulse {
    fn waveform(&self, period: f64) -> Value {
        json!({"kind": "pulse_train", "period": period, "delay": self.delay,
               "rise": self.rise, "width": self.width, "fall": self.fall, "v": self.v})
    }

    /// The pulse opens with an instantaneous rising edge on the period
    /// boundary, so the sampled phase `0` sits on that edge.
    fn edge_at_phase_0(&self) -> bool {
        self.delay == 0.0 && self.rise == 0.0
    }

    /// The drive at phase `t` of the period, as the CLI evaluates the
    /// waveform: right continuous at a rising edge, a falling edge at the
    /// closed end of the flat top.
    fn v_at(&self, t: f64) -> f64 {
        let u = t - self.delay;
        if u < 0.0 {
            0.0
        } else if u < self.rise {
            self.v * u / self.rise
        } else if u <= self.rise + self.width {
            self.v
        } else if u < self.rise + self.width + self.fall {
            self.v * (1.0 - (u - self.rise - self.width) / self.fall)
        } else {
            0.0
        }
    }
}

/// Two leaky layers in series between the drive and ground, as seen from
/// the interface potential:
/// `(C_d + C_g) φ' + (G_d + G_g) φ = C_d V' + G_d V`, the drive-side layer
/// `d` and the grounded one `g`.
#[derive(Debug, Clone, Copy)]
struct Ladder {
    c_d: f64,
    g_d: f64,
    c_g: f64,
    g_g: f64,
}

impl Ladder {
    fn tau(&self) -> f64 {
        (self.c_d + self.c_g) / (self.g_d + self.g_g)
    }

    /// The interface potential right after the drive jumps by `dv`: the
    /// interface charge is conserved, so `φ` takes the share
    /// `C_d / (C_d + C_g)` of the jump.
    fn jump(&self, phi: f64, dv: f64) -> f64 {
        phi + self.c_d * dv / (self.c_d + self.c_g)
    }

    /// Exact propagation over `h` of a drive that is linear in time,
    /// `V = v + s·t`: the particular solution `A t + B` of
    /// `(C_d + C_g) φ' + (G_d + G_g) φ = G_d V + C_d V'` plus the
    /// transient that meets the incoming `phi`.
    fn relax(&self, phi: f64, v: f64, s: f64, h: f64) -> f64 {
        let (c, g) = (self.c_d + self.c_g, self.g_d + self.g_g);
        let a = self.g_d * s / g;
        let b = (self.g_d * v + self.c_d * s - c * a) / g;
        a * h + b + (phi - b) * (-h / self.tau()).exp()
    }

    /// The electrostatic interface potential under a constant drive `v`.
    fn divider(&self, v: f64) -> f64 {
        v * self.c_d / (self.c_d + self.c_g)
    }

    /// The interface potential one period later at the same phase, from
    /// `phi` at phase `0`: through the off interval before the pulse, the
    /// rise, the flat top, the fall and the off interval to the period end,
    /// with the capacitive jump at every instantaneous edge. Like the
    /// waveform at phase `0`: on the far side of an instantaneous rising
    /// edge that falls on the period boundary, at both ends.
    fn cycle(&self, phi: f64, p: &Pulse, period: f64) -> f64 {
        let mut phi = phi;
        let mut t = 0.0;
        if p.delay > 0.0 {
            phi = self.relax(phi, 0.0, 0.0, p.delay);
            t = p.delay;
        }
        if p.rise > 0.0 {
            phi = self.relax(phi, 0.0, p.v / p.rise, p.rise);
            t += p.rise;
        } else if p.delay > 0.0 {
            phi = self.jump(phi, p.v);
        }
        phi = self.relax(phi, p.v, 0.0, p.width);
        t += p.width;
        if p.fall > 0.0 {
            phi = self.relax(phi, p.v, -p.v / p.fall, p.fall);
            t += p.fall;
        } else {
            phi = self.jump(phi, -p.v);
        }
        phi = self.relax(phi, 0.0, 0.0, period - t);
        if p.edge_at_phase_0() {
            phi = self.jump(phi, p.v);
        }
        phi
    }

    /// The interface potential at phase `t` of a cycle that starts at
    /// `phi` at phase `0` (right after any edge on the boundary).
    fn at(&self, mut phi: f64, p: &Pulse, t: f64) -> f64 {
        let mut now = 0.0;
        if t <= now {
            return phi;
        }
        if p.delay > 0.0 {
            let end = p.delay;
            phi = self.relax(phi, 0.0, 0.0, t.min(end) - now);
            if t <= end {
                return phi;
            }
            now = end;
        }
        if p.rise > 0.0 {
            let end = now + p.rise;
            phi = self.relax(phi, 0.0, p.v / p.rise, t.min(end) - now);
            if t <= end {
                return phi;
            }
            now = end;
        } else if p.delay > 0.0 {
            phi = self.jump(phi, p.v);
        }
        let end = now + p.width;
        phi = self.relax(phi, p.v, 0.0, t.min(end) - now);
        if t <= end {
            return phi;
        }
        now = end;
        if p.fall > 0.0 {
            let end = now + p.fall;
            phi = self.relax(phi, p.v, -p.v / p.fall, t.min(end) - now);
            if t <= end {
                return phi;
            }
            now = end;
        } else {
            phi = self.jump(phi, -p.v);
        }
        self.relax(phi, 0.0, 0.0, t - now)
    }

    /// The Joule energy (J) dissipated in both layers over one period of
    /// the limit cycle, by the trapezoid rule on a fine grid.
    fn dissipated_per_cycle(&self, x: f64, p: &Pulse, period: f64) -> f64 {
        let n = 20_000;
        let power = |t: f64| {
            let phi = self.at(x, p, t);
            self.g_g * phi * phi + self.g_d * (p.v_at(t) - phi).powi(2)
        };
        (0..n)
            .map(|i| {
                let (t0, t1) = (
                    period * i as f64 / n as f64,
                    period * (i + 1) as f64 / n as f64,
                );
                0.5 * (power(t0) + power(t1)) * (t1 - t0)
            })
            .sum()
    }

    /// The drive at phase `0` (right continuous).
    fn v_at_phase_0(p: &Pulse) -> f64 {
        if p.edge_at_phase_0() { p.v } else { 0.0 }
    }

    /// The periodic fixed point: the one-period map iterated from the
    /// electrostatic state for the drive at phase `0` until it stops moving.
    fn fixed_point(&self, p: &Pulse, period: f64) -> f64 {
        let mut x = self.divider(Self::v_at_phase_0(p));
        for _ in 0..1000 {
            let next = self.cycle(x, p, period);
            if (next - x).abs() <= 1e-15 * p.v.abs() {
                return next;
            }
            x = next;
        }
        panic!("the one-period map did not converge");
    }
}

/// The sampled interface potential at `t = k T` for `k = 0` and every
/// completed cycle, as the report lists it.
fn interface_phi(pt: &Value) -> Vec<Vec<f64>> {
    pt["interface_phi_v"]
        .as_array()
        .unwrap()
        .iter()
        .map(f64s)
        .collect()
}

#[test]
fn axisymmetric_pulse_train_converges_to_the_analytic_limit_cycle() {
    // Mesh: a = 1 mm, b = 1.6 mm, c = 2.5 mm, L = 1 mm, 16 + 16 radial x 4
    // axial divisions; `outer` driven by one unipolar pulse per period,
    // `inner` grounded, the junction `shield` sampled. The period is tau
    // and backward Euler takes 250, then 500 steps per period. Two pulses:
    // a rectangular one whose rising edge falls on the sampled phase (the
    // sample sits on the post-edge side of the jump), and a delayed
    // trapezoid with ramps that ends inside the period.
    let dir = Scratch::new("geode-", "eqs-train");
    let r = ax_rc();
    let ladder = Ladder {
        c_d: r.c[1],
        g_d: r.g[1],
        c_g: r.c[0],
        g_g: r.g[0],
    };
    let tau = ax_dividers(&r).2;
    assert!((ladder.tau() - tau).abs() < 1e-12 * tau);
    let period = tau;
    let cases = [
        (
            "edge_on_phase",
            Pulse {
                delay: 0.0,
                rise: 0.0,
                width: 0.5 * period,
                fall: 0.0,
                v: V0,
            },
        ),
        (
            "ramped",
            Pulse {
                delay: 0.25 * period,
                rise: 0.125 * period,
                width: 0.25 * period,
                fall: 0.125 * period,
                v: V0,
            },
        ),
    ];
    let mesh = dir.join("coax.msh");
    std::fs::write(
        &mesh,
        msh::coaxial_meridian_msh(AX_A, AX_B, AX_C, AX_LEN, AX_NR, AX_NR, AX_NZ),
    )
    .unwrap();
    let max_cycles = 400;
    let tol_v = 1e-9;
    for (tag, p) in cases {
        // The analytic reference: same phase, same side of the edge.
        let fixed = ladder.fixed_point(&p, period);
        let phi_0 = ladder.divider(Ladder::v_at_phase_0(&p));
        let phi_1 = ladder.cycle(phi_0, &p, period);
        assert!(
            (fixed - phi_0).abs() > 0.05 * V0,
            "{tag}: {fixed} vs {phi_0}"
        );
        let mut err = Vec::new();
        for steps_per_period in [250usize, 500] {
            let spec = ax_spec(
                &mesh,
                UNIT_M,
                "eqs",
                json!({
                    "terminals": [
                        {"name": "outer", "waveform": p.waveform(period)},
                        {"name": "inner", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
                    ],
                    "transient": {
                        "n_steps": steps_per_period,
                        "pulse_train": {
                            "samples": ["shield"], "tol_v": tol_v, "max_cycles": max_cycles
                        },
                    },
                }),
            );
            let rep = run(&dir, "eqs", tag, &spec).expect("solve");
            assert_eq!(rep["eqs"]["mode"], "transient");
            let tr = &rep["transient"];
            let pt = &tr["pulse_train"];
            assert_eq!(pt["period_s"], period);
            assert_eq!(pt["steps_per_period"], steps_per_period);
            assert_eq!(pt["tol_v"], tol_v);
            assert_eq!(pt["max_cycles"], max_cycles);
            assert_eq!(pt["samples"], json!(["shield"]));
            assert_eq!(pt["n_sample_nodes"], AX_NZ + 1);
            assert_eq!(pt["status"], "converged", "{tag}: {pt}");
            let cycles = pt["cycles"].as_u64().unwrap() as usize;
            assert!(cycles < max_cycles, "{tag}: {cycles} cycles");
            // Per-cycle maximum absolute change at matching phase: one
            // entry per cycle, shrinking geometrically, the last within tol.
            let change = f64s(&pt["cycle_max_change_v"]);
            assert_eq!(change.len(), cycles);
            assert!(change.windows(2).all(|w| w[1] < w[0]), "{tag}: {change:?}");
            assert!(
                change[..cycles - 1].iter().all(|c| *c > tol_v) && change[cycles - 1] <= tol_v,
                "{tag}: {change:?}"
            );
            // The interface potential at t = 0 and at every cycle end.
            let phi = interface_phi(pt);
            assert_eq!(phi.len(), cycles + 1);
            for row in &phi {
                assert_eq!(row.len(), AX_NZ + 1);
            }
            let mean = |row: &[f64]| row.iter().sum::<f64>() / row.len() as f64;
            let spread = |row: &[f64]| {
                row.iter()
                    .map(|x| (x - mean(row)).abs())
                    .fold(0.0_f64, f64::max)
            };
            assert!(
                (mean(&phi[0]) - phi_0).abs() < 1e-3 * V0,
                "{tag}: {:?}",
                phi[0]
            );
            // One cycle from the electrostatic state, then the fixed point.
            let e1 = (mean(&phi[1]) - phi_1).abs();
            assert!(e1 < 3e-3 * V0, "{tag}: {} vs {phi_1}", mean(&phi[1]));
            let e = (mean(&phi[cycles]) - fixed).abs();
            // The interface is an equipotential in the 1-D reference.
            assert!(spread(&phi[cycles]) < 3e-3 * V0, "{tag}: {:?}", phi[cycles]);
            err.push(e);
            // The transient block carries the last cycle, and the count of
            // steps actually taken.
            assert_eq!(tr["n_steps"], cycles * steps_per_period);
            let steps = tr["steps"].as_array().unwrap();
            assert_eq!(steps.len(), steps_per_period + 1);
            let t0 = steps[0]["t_s"].as_f64().unwrap();
            let t1 = steps[steps.len() - 1]["t_s"].as_f64().unwrap();
            assert!((t0 - (cycles - 1) as f64 * period).abs() < 1e-9 * period);
            assert!((t1 - cycles as f64 * period).abs() < 1e-9 * period);
            // Sampled at the start of the last cycle, like every cycle end.
            let v0 = steps[0]["v"][0].as_f64().unwrap();
            assert_eq!(v0, Ladder::v_at_phase_0(&p), "{tag}: drive at phase 0");
            // The reported cycle is the limit cycle: the energy its steps
            // deliver equals the Joule energy the analytic cycle dissipates
            // (the reported quadratures are first order in dt).
            let e_cond = f64s(&tr["delivered_energy_cond_j"])[0];
            let e_disp = f64s(&tr["delivered_energy_disp_j"])[0];
            let dissipated = ladder.dissipated_per_cycle(fixed, &p, period);
            assert!(
                e_cond > 0.0 && ((e_cond + e_disp) - dissipated).abs() < 2e-2 * dissipated,
                "{tag}: {e_cond} {e_disp} vs {dissipated}"
            );
            // The grounded terminal delivers no energy.
            assert_eq!(f64s(&tr["delivered_energy_cond_j"])[1], 0.0);
            assert_eq!(f64s(&tr["delivered_energy_disp_j"])[1], 0.0);
        }
        // Backward Euler is first order: the distance to the fixed point
        // halves with the step.
        assert!(
            err[1] < 2e-3 * V0,
            "{tag}: {err:?} against the fixed point {fixed}"
        );
        assert!(
            (1.6..=2.4).contains(&(err[0] / err[1])),
            "{tag}: {err:?} against the fixed point {fixed}"
        );
    }
}

#[test]
fn pulse_train_tells_convergence_from_the_cycle_limit() {
    let dir = Scratch::new("geode-", "eqs-train-limit");
    let r = ax_rc();
    let tau = ax_dividers(&r).2;
    let period = 0.5 * tau;
    let p = Pulse {
        delay: 0.0,
        rise: 0.0,
        width: 0.25 * period,
        fall: 0.0,
        v: V0,
    };
    let mesh = dir.join("coax.msh");
    std::fs::write(
        &mesh,
        msh::coaxial_meridian_msh(AX_A, AX_B, AX_C, AX_LEN, 2, 2, 2),
    )
    .unwrap();
    let steps_per_period = 50;
    let tol_v = 1e-7;
    let solve = |name: &str, max_cycles: usize| -> Value {
        let spec = ax_spec(
            &mesh,
            UNIT_M,
            "eqs",
            json!({
                "terminals": [
                    {"name": "outer", "waveform": p.waveform(period)},
                    {"name": "inner", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
                ],
                "transient": {
                    "dt": period / steps_per_period as f64,
                    "pulse_train": {
                        "samples": ["shield"], "tol_v": tol_v, "max_cycles": max_cycles
                    },
                },
            }),
        );
        run(&dir, "eqs", name, &spec).expect("solve")
    };
    // Generous limit: the run stops on the tolerance.
    let pt = solve("limit", 100)["transient"]["pulse_train"].clone();
    assert_eq!(pt["status"], "converged");
    let k = pt["cycles"].as_u64().unwrap() as usize;
    assert!(k > 2 && k < 100, "{k} cycles");
    assert_eq!(pt["steps_per_period"], steps_per_period);
    // Meeting the tolerance on the last allowed cycle still converges.
    let last = solve("exact", k)["transient"]["pulse_train"].clone();
    assert_eq!(last["status"], "converged");
    assert_eq!(last["cycles"], k);
    // One cycle short, the limit is exhausted before the tolerance is met.
    let short = solve("short", k - 1)["transient"]["pulse_train"].clone();
    assert_eq!(short["status"], "cycle_limit");
    assert_eq!(short["cycles"], k - 1);
    let change = f64s(&short["cycle_max_change_v"]);
    assert_eq!(change.len(), k - 1);
    assert!(change.iter().all(|c| *c > tol_v), "{change:?}");
    assert_eq!(interface_phi(&short).len(), k);
    assert_eq!(
        short["interface_phi_v"][k - 1],
        pt["interface_phi_v"][k - 1],
        "the cycles before the limit are the same run"
    );
    let tr = &solve("again", k - 1)["transient"];
    assert_eq!(tr["n_steps"], (k - 1) * steps_per_period);
    let steps = tr["steps"].as_array().unwrap();
    assert_eq!(steps.len(), steps_per_period + 1);
    let t0 = steps[0]["t_s"].as_f64().unwrap();
    assert!((t0 - (k - 2) as f64 * period).abs() < 1e-9 * period);
}

#[test]
fn pulse_train_waveform_alone_keeps_the_single_run() {
    // Without the `transient.pulse_train` block a `pulse_train` waveform is
    // an ordinary drive of a single run to `t_end`, and the report has no
    // `pulse_train` block — like every single-run report.
    let dir = Scratch::new("geode-", "eqs-train-single");
    let mesh = dir.join("coax.msh");
    std::fs::write(
        &mesh,
        msh::coaxial_meridian_msh(AX_A, AX_B, AX_C, AX_LEN, 2, 2, 2),
    )
    .unwrap();
    let period = 0.1;
    let p = Pulse {
        delay: 0.0,
        rise: 0.0,
        width: 0.025,
        fall: 0.0,
        v: V0,
    };
    let drive = |wave: &Value| {
        ax_spec(
            &mesh,
            UNIT_M,
            "eqs",
            json!({
                "terminals": [
                    {"name": "outer", "waveform": wave},
                    {"name": "inner", "waveform": p.waveform(2.0 * period)},
                ],
                "transient": {"dt": 0.01, "t_end": 1.0},
            }),
        )
    };
    let spec = drive(&p.waveform(period));
    run(&dir, "check", "two-periods", &spec).expect("check");
    let train = run(&dir, "eqs", "train", &spec).expect("solve");
    let tr = &train["transient"];
    assert!(tr.get("pulse_train").is_none(), "{tr}");
    let steps = tr["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 101);
    assert_eq!(steps[0]["t_s"], 0.0);
    for (k, s) in steps.iter().enumerate() {
        for (terminal, cycle_steps) in [10, 20].into_iter().enumerate() {
            let expected = if k % cycle_steps < 3 { V0 } else { 0.0 };
            assert_eq!(s["v"][terminal], expected, "step {k}, terminal {terminal}");
        }
    }
    // A 7.5-step period puts every second rising edge on the grid.
    let fractional = run(&dir, "eqs", "fractional", &drive(&p.waveform(0.075))).expect("solve");
    let steps = &fractional["transient"]["steps"];
    for k in (15..=100).step_by(15) {
        assert_eq!(steps[k - 1]["v"][0], 0.0);
        assert_eq!(steps[k]["v"][0], V0);
    }
    let step = run(
        &dir,
        "eqs",
        "step",
        &drive(&json!({"kind": "step", "t0": 0.0, "v": V0})),
    )
    .expect("solve");
    assert!(step["transient"].get("pulse_train").is_none());
}

#[test]
fn delayed_pulse_train_keeps_grid_aligned_edges_inclusive() {
    let dir = Scratch::new("geode-", "eqs-train-delayed");
    let mesh = dir.join("coax.msh");
    std::fs::write(
        &mesh,
        msh::coaxial_meridian_msh(AX_A, AX_B, AX_C, AX_LEN, 2, 2, 2),
    )
    .unwrap();
    let solve = |name: &str, period: f64, delay: f64, width: f64, transient: Value| {
        let p = Pulse {
            delay,
            rise: 0.0,
            width,
            fall: 0.0,
            v: V0,
        };
        let spec = ax_spec(
            &mesh,
            UNIT_M,
            "eqs",
            json!({
                "terminals": [
                    {"name": "outer", "waveform": p.waveform(period)},
                    {"name": "inner", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
                ],
                "transient": transient,
            }),
        );
        run(&dir, "eqs", name, &spec).expect("solve")
    };
    let check_edge = |steps: &[Value], k: usize, expected: [f64; 3]| {
        for (i, v) in (k - 1..=k + 1).zip(expected) {
            assert_eq!(steps[i]["v"][0], v, "edge at sample {k}, sample {i}");
        }
    };

    let single = solve(
        "single",
        0.125,
        0.025,
        0.04,
        json!({"dt": 0.01, "t_end": 1.0}),
    );
    let steps = single["transient"]["steps"].as_array().unwrap();
    for (rise, fall) in [(15, 19), (40, 44)] {
        check_edge(steps, rise, [0.0, V0, V0]);
        check_edge(steps, fall, [V0, V0, 0.0]);
    }

    let periodic = solve(
        "periodic",
        0.1,
        0.02,
        0.03,
        json!({
            "dt": 0.01,
            "pulse_train": {"samples": ["shield"], "tol_v": 0.0, "max_cycles": 2},
        }),
    );
    let steps = periodic["transient"]["steps"].as_array().unwrap();
    assert_eq!(steps[0]["t_s"], 0.1);
    check_edge(steps, 2, [0.0, V0, V0]);
    check_edge(steps, 5, [V0, V0, 0.0]);
}

#[test]
fn pulse_train_specs_are_rejected_at_check_time() {
    let dir = Scratch::new("geode-", "eqs-train-bad");
    let mesh = dir.join("coax.msh");
    std::fs::write(
        &mesh,
        msh::coaxial_meridian_msh(AX_A, AX_B, AX_C, AX_LEN, 2, 2, 2),
    )
    .unwrap();
    let period = 1.0e-3;
    let wave = |period: f64, delay: f64, rise: f64, width: f64, fall: f64| {
        json!({"kind": "pulse_train", "period": period, "delay": delay, "rise": rise,
               "width": width, "fall": fall, "v": V0})
    };
    let ground = json!({"name": "inner", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}});
    let block = |extra: Value| {
        let mut b = json!({"samples": ["shield"], "tol_v": 1e-6, "max_cycles": 50});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    let eqs = |terms: Value, transient: Value| {
        ax_spec(
            &mesh,
            UNIT_M,
            "eqs",
            json!({"terminals": terms, "transient": transient}),
        )
    };
    let bad = |name: &str, s: Value, needle: &str| {
        for sub in ["eqs", "check"] {
            let e = run(&dir, sub, name, &s).expect_err(name);
            assert!(e.contains(needle), "{sub} {name}: `{e}` lacks `{needle}`");
        }
    };
    let tr = |mut t: Value, extra: Value| {
        for (k, v) in extra.as_object().unwrap() {
            t[k] = v.clone();
        }
        eqs(
            json!([{"name": "outer", "waveform": wave(period, 0.0, 0.0, 4e-4, 0.0)}, ground]),
            t,
        )
    };
    bad(
        "with_t_end",
        tr(
            json!({"n_steps": 50, "t_end": 1.0}),
            json!({"pulse_train": block(json!({}))}),
        ),
        "takes no `t_end`",
    );
    bad(
        "without_waveform",
        eqs(
            json!([
                {"name": "outer", "waveform": {"kind": "step", "t0": 0.0, "v": V0}},
                ground
            ]),
            json!({"n_steps": 50, "pulse_train": block(json!({}))}),
        ),
        "needs a `pulse_train` waveform",
    );
    bad(
        "period_off_grid",
        tr(
            json!({"dt": period / 49.5, "t_end": 0.0}),
            json!({"t_end": null, "pulse_train": block(json!({}))}),
        ),
        "not an integer multiple of dt",
    );
    bad(
        "pulse_past_period",
        eqs(
            json!([{"name": "outer", "waveform": wave(period, 0.0, 0.0, 1.2 * period, 0.0)}, ground]),
            json!({"n_steps": 50, "pulse_train": block(json!({}))}),
        ),
        "after its period",
    );
    bad(
        "no_pulse_train_period",
        eqs(
            json!([{"name": "outer", "waveform": {"kind": "pulse_train", "delay": 0.0, "rise": 0.0,
                                                   "width": 4e-4, "fall": 0.0, "v": V0}}, ground]),
            json!({"n_steps": 50, "pulse_train": block(json!({}))}),
        ),
        "missing field `period`",
    );
    bad(
        "period_zero",
        eqs(
            json!([{"name": "outer", "waveform": wave(0.0, 0.0, 0.0, 4e-4, 0.0)}, ground]),
            json!({"n_steps": 50, "pulse_train": block(json!({}))}),
        ),
        "period must be finite and > 0",
    );
    bad(
        "delayed_companion",
        eqs(
            json!([
                {"name": "outer", "waveform": wave(period, 0.0, 0.0, 4e-4, 0.0)},
                {"name": "inner", "waveform": {"kind": "step", "t0": 0.5 * period, "v": 2.0}},
            ]),
            json!({"n_steps": 50, "pulse_train": block(json!({}))}),
        ),
        "a periodic run requires a pulse train or a constant bias",
    );
    bad(
        "periods_differ",
        eqs(
            json!([
                {"name": "outer", "waveform": wave(period, 0.0, 0.0, 4e-4, 0.0)},
                {"name": "inner", "waveform": wave(2.0 * period, 0.0, 0.0, 4e-4, 0.0)},
            ]),
            json!({"n_steps": 50, "pulse_train": block(json!({}))}),
        ),
        "the pulse-train driver runs one period",
    );
    bad(
        "no_samples",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"samples": []}))}),
        ),
        "at least one boundary group",
    );
    bad(
        "sample_is_terminal",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"samples": ["outer"]}))}),
        ),
        "is both an eqs terminal and an eqs sample group",
    );
    bad(
        "sample_twice",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"samples": ["shield", "shield"]}))}),
        ),
        "more than one eqs sample group",
    );
    bad(
        "negative_tol",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"tol_v": -1.0}))}),
        ),
        "tol_v must be finite and >= 0",
    );
    bad(
        "zero_cycles",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"max_cycles": 0}))}),
        ),
        "max_cycles must be in [1,",
    );
    bad(
        "too_many_steps",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"max_cycles": 30_000}))}),
        ),
        "is more than the",
    );
    bad(
        "unknown_sample",
        tr(
            json!({"n_steps": 50}),
            json!({"pulse_train": block(json!({"samples": ["nope"]}))}),
        ),
        "`nope` (dim 1, eqs sample)",
    );
    bad(
        "neither_dt_nor_steps",
        tr(json!({}), json!({"pulse_train": block(json!({}))})),
        "give exactly one of `dt` and `n_steps`",
    );
    // A single run still needs its end time.
    bad(
        "single_without_t_end",
        eqs(
            json!([{"name": "outer", "waveform": wave(period, 0.0, 0.0, 4e-4, 0.0)}, ground]),
            json!({"n_steps": 50}),
        ),
        "needs `t_end`",
    );
    // `geode check` accepts the valid form.
    let spec = tr(
        json!({"n_steps": 50}),
        json!({"pulse_train": block(json!({}))}),
    );
    let check = run(&dir, "check", "ok", &spec).expect("check");
    assert_eq!(check["analysis"], "eqs");
    let mut biased = spec;
    biased["eqs"]["terminals"][1]["waveform"]["v"] = json!(2.0);
    run(&dir, "check", "constant-bias", &biased).expect("constant bias is periodic");
}

#[test]
fn bar_pulse_train_samples_the_layer_interface_in_3d() {
    // The two-layer bar driven at `a` (the `layer1` side) by one pulse per
    // period, `plate` left floating-free and sampled: its 25 nodes are the
    // interface unknowns on the 3-D path.
    let dir = Scratch::new("geode-", "eqs-train-bar");
    let mesh = write_bar(&dir);
    let r = rc(1e-10, 3e-10);
    let ladder = Ladder {
        c_d: r.c[0],
        g_d: r.g[0],
        c_g: r.c[1],
        g_g: r.g[1],
    };
    let tau = tau(&r);
    let p = Pulse {
        delay: 0.0,
        rise: 0.0,
        width: 0.5 * tau,
        fall: 0.0,
        v: V0,
    };
    let fixed = ladder.fixed_point(&p, tau);
    let s = spec(
        &mesh,
        1e-10,
        3e-10,
        "eqs",
        json!({
            "terminals": [
                {"name": "a", "waveform": p.waveform(tau)},
                {"name": "b", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
            ],
            "transient": {
                "n_steps": 500,
                "pulse_train": {"samples": ["plate"], "tol_v": 1e-9, "max_cycles": 400},
            },
        }),
    );
    let rep = run(&dir, "eqs", "bar", &s).expect("solve");
    let tr = &rep["transient"];
    assert_eq!(tr["pulse_train"]["status"], "converged");
    assert_eq!(tr["pulse_train"]["samples"], json!(["plate"]));
    assert_eq!(tr["pulse_train"]["n_sample_nodes"], 25);
    assert_eq!(
        tr["n_steps"],
        tr["pulse_train"]["cycles"].as_u64().unwrap() * 500
    );
    let phi = interface_phi(&tr["pulse_train"]);
    let last = phi.last().unwrap();
    assert_eq!(last.len(), 25);
    assert!(
        last.iter().all(|x| (x - fixed).abs() < 4e-3 * V0),
        "{last:?} against the fixed point {fixed}"
    );
    assert!(
        phi[0]
            .iter()
            .all(|x| (x - ladder.divider(V0)).abs() < 1e-3 * V0),
        "{:?}",
        phi[0]
    );
    let check = run(&dir, "check", "bar", &s).expect("check");
    assert_eq!(check["analysis"], "eqs");
}

#[test]
fn unresolved_3d_groups_are_reported_together_in_spec_order() {
    // A 3-D EQS spec naming a material region, a terminal, a floating
    // conductor and a pulse-train sample the bar does not define: one
    // `unresolved_physical_group` error lists every miss with its 3-D
    // dimension, in spec order, and still lists what the mesh defines.
    let dir = Scratch::new("geode-", "eqs-unresolved");
    let mesh = write_bar(&dir);
    let mut s = spec(
        &mesh,
        1e-10,
        3e-10,
        "eqs",
        json!({
            "terminals": [
                {"name": "nope_terminal",
                 "waveform": {"kind": "pulse_train", "period": 1e-3, "delay": 0.0, "rise": 0.0,
                              "width": 2e-4, "fall": 0.0, "v": V0}},
                {"name": "b", "waveform": {"kind": "step", "t0": 0.0, "v": 0.0}},
            ],
            "floating": ["nope_floating"],
            "transient": {
                "n_steps": 50,
                "pulse_train": {"samples": ["nope_sample"], "tol_v": 1e-6, "max_cycles": 50},
            },
        }),
    );
    s["materials"][0]["physical_group"] = json!("nope_layer");
    for sub in ["eqs", "check"] {
        let (code, msg) = cli_support::run_err_in(&dir, sub, "unresolved", s.clone());
        assert_eq!(code, "unresolved_physical_group", "{sub}: {msg}");
        let mut rest = msg.as_str();
        for miss in [
            "`nope_layer` (dim 3, material)",
            "`nope_terminal` (dim 2, eqs terminal)",
            "`nope_floating` (dim 2, eqs floating conductor)",
            "`nope_sample` (dim 2, eqs sample)",
        ] {
            rest = rest
                .split_once(miss)
                .unwrap_or_else(|| panic!("{sub}: `{msg}` lacks {miss} in spec order"))
                .1;
        }
        for available in [
            "`a` (dim 2)",
            "`b` (dim 2)",
            "`plate` (dim 2)",
            "`layer1` (dim 3)",
            "`layer2` (dim 3)",
        ] {
            assert!(msg.contains(available), "{sub}: `{msg}` lacks {available}");
        }
    }
}
