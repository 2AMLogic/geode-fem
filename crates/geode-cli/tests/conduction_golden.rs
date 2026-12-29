//! Golden test (issue #1479): `geode conduction` on a uniform bar.
//!
//! The bar `[0,LX]×[0,LY]×[0,LZ]` mesh units (mm) is built in-process from
//! the unit-cube tet mesh and written as a tagged MSH 4.1 file with
//! terminals `left` (`x = 0`) and `right` (`x = LX`); the P1 solution of a
//! uniform bar is exactly linear, so `R = L/(σA)` holds to round-off.

#[path = "support/msh.rs"]
mod msh;
#[path = "support/scratch.rs"]
mod scratch_support;

use std::path::Path;

use geode_core::mesh::cube_tet_mesh;
use scratch_support::Scratch;
use serde_json::{Value, json};

const LX: f64 = 4.0;
const LY: f64 = 1.0;
const LZ: f64 = 2.0;
const UNIT_M: f64 = 1e-3;
const SIGMA: f64 = 5.8e7;
const TOL: f64 = 1e-9;

#[path = "support/cli.rs"]
mod cli_support;
#[path = "support/static_spec.rs"]
mod static_spec;
use cli_support::{geode, run_report as run};

/// Write the bar mesh; returns its path.
fn write_bar(dir: &Path) -> std::path::PathBuf {
    let mut mesh = cube_tet_mesh(4, 1.0);
    for p in &mut mesh.nodes {
        *p = [p[0] * LX, p[1] * LY, p[2] * LZ];
    }
    msh::write_uniform_bar(dir, &mesh, LX)
}

fn spec(mesh: &Path, extra: Value) -> Value {
    let mut s = json!({
        "schema_version": 1,
        "mesh": {"path": mesh.to_str().unwrap(), "length_unit_m": UNIT_M},
        "materials": [{"physical_group": "bar", "conductivity_s_m": SIGMA}],
        "conduction": {"terminals": ["left", "right"]}
    });
    for (k, v) in extra.as_object().unwrap() {
        s[k] = v.clone();
    }
    s
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn uniform_bar_conductance_matches_sigma_a_over_l() {
    let dir = Scratch::new("geode-", "conduction-bar");
    let mesh = write_bar(&dir);
    let r = run(&dir, "conduction", "bar", &spec(&mesh, json!({}))).expect("solve");
    assert_eq!(r["kind"], "conduction");
    assert_eq!(r["terminals"], json!(["left", "right"]));
    // G = σ A / L in SI.
    let g = SIGMA * (LY * UNIT_M) * (LZ * UNIT_M) / (LX * UNIT_M);
    let m = &r["g_siemens"];
    let e = |i: usize, j: usize| m[i][j].as_f64().unwrap();
    assert!(rel(e(0, 0), g) < TOL, "G00 {} vs {g}", e(0, 0));
    assert!(rel(e(1, 1), g) < TOL);
    assert!(rel(-e(0, 1), g) < TOL);
    assert!(r["max_rel_asymmetry"].as_f64().unwrap() < TOL);
    assert!(r["max_rel_row_sum"].as_f64().unwrap() < TOL);
    // Operating point: left at 1 V, right at 0 V.
    assert_eq!(r["conduction"]["operating_point_v"], json!([1.0, 0.0]));
    let i0 = r["terminal_current_a"][0].as_f64().unwrap();
    assert!(rel(i0, g) < 1e-6, "I0 {i0} vs {g}");
    assert!(rel(r["total_power_w"].as_f64().unwrap(), g) < 1e-6);
    assert!(r["power_balance_rel_error"].as_f64().unwrap() < 1e-6);
    assert!(r["solver"]["max_rel_residual"].as_f64().unwrap() < 1e-10);
    // |J| = σ V / L (uniform).
    let j = r["max_current_density_a_m2"].as_f64().unwrap();
    assert!(rel(j, SIGMA / (LX * UNIT_M)) < 1e-6);
}

#[test]
fn r_ext_adds_in_series() {
    let dir = Scratch::new("geode-", "conduction-rext");
    let mesh = write_bar(&dir);
    let r_bar = (LX * UNIT_M) / (SIGMA * (LY * UNIT_M) * (LZ * UNIT_M));
    let r_ext = 2.0 * r_bar;
    let s = spec(
        &mesh,
        json!({"conduction": {"terminals": ["left", "right"], "r_ext": {"left": r_ext}}}),
    );
    let r = run(&dir, "conduction", "rext", &s).expect("solve");
    let g = 1.0 / (r_bar + r_ext);
    assert!(rel(r["g_siemens"][0][0].as_f64().unwrap(), g) < 1e-6);
    assert!(rel(r["terminal_current_a"][0].as_f64().unwrap(), g) < 1e-6);
    assert!(rel(-r["terminal_current_a"][1].as_f64().unwrap(), g) < 1e-6);
    assert!(rel(r["total_power_w"].as_f64().unwrap(), g) < 1e-6);
    assert!(r["power_balance_rel_error"].as_f64().unwrap() < 1e-6);
    let j = g / ((LY * UNIT_M) * (LZ * UNIT_M));
    assert!(rel(r["max_current_density_a_m2"].as_f64().unwrap(), j) < 1e-6);
    assert!(rel(r["max_joule_density_w_m3"].as_f64().unwrap(), j * j / SIGMA) < 1e-6);
}

#[test]
fn invalid_specs_are_rejected() {
    let dir = Scratch::new("geode-", "conduction-bad");
    let mesh = write_bar(&dir);
    let bad = |name: &str, s: Value, needle: &str| {
        let e = run(&dir, "conduction", name, &s).expect_err(name);
        assert!(e.contains(needle), "{name}: `{e}` lacks `{needle}`");
    };
    bad(
        "neg_sigma",
        spec(
            &mesh,
            json!({"materials": [{"physical_group": "bar", "conductivity_s_m": -1.0}]}),
        ),
        "conductivity_s_m",
    );
    bad(
        "no_sigma",
        spec(&mesh, json!({"materials": [{"physical_group": "bar"}]})),
        "conductivity_s_m",
    );
    bad(
        "no_terminals",
        spec(&mesh, json!({"conduction": {"terminals": []}})),
        "at least one terminal",
    );
    bad(
        "dup_terminal",
        spec(
            &mesh,
            json!({"conduction": {"terminals": ["left", "left"]}}),
        ),
        "more than one",
    );
    bad(
        "unknown_terminal",
        spec(
            &mesh,
            json!({"conduction": {"terminals": ["left", "nope"]}}),
        ),
        "nope",
    );
    bad(
        "r_ext_unknown",
        spec(
            &mesh,
            json!({"conduction": {"terminals": ["left"], "r_ext": {"right": 1.0}}}),
        ),
        "not in conduction.terminals",
    );
    bad(
        "r_ext_zero",
        spec(
            &mesh,
            json!({"conduction": {"terminals": ["left"], "r_ext": {"left": 0.0}}}),
        ),
        "r_ext",
    );
    bad(
        "two_sections",
        spec(
            &mesh,
            json!({"capacitance": {"terminals": ["left"], "ground": ["right"]}}),
        ),
        "one analysis",
    );
}

#[test]
fn meridian_conduction_rejects_invalid_contacts_and_anisotropy() {
    let dir = Scratch::new("geode-", "conduction-invalid-meridian");
    let path = dir.join("boundary.msh");
    let mesh = include_str!("fixtures/conduction_annulus.msh");
    let mut spec = json!({
        "schema_version": 1,
        "mesh": {"path": path, "geometry": "axisymmetric", "length_unit_m": UNIT_M},
        "materials": [{"physical_group": "annulus", "conductivity_s_m": 2.0}],
        "conduction": {"terminals": ["inner", "outer"]}
    });
    for (name, changed, expected) in [
        (
            "axis",
            mesh.replace("\n1 0 0\n", "\n0 0 0\n")
                .replace("\n1 3 0\n", "\n0 3 0\n"),
            "zero revolved area",
        ),
        (
            "mixed-tag",
            mesh.replace("1 1 0 0 1 3 0 1 1 0", "1 1 0 0 1 3 0 2 1 2 0"),
            "multiple physical groups",
        ),
    ] {
        std::fs::write(&path, changed).unwrap();
        let err = run(&dir, "conduction", name, &spec).unwrap_err();
        assert!(err.contains(expected), "{name}: {err}");
    }
    std::fs::write(&path, mesh).unwrap();
    spec["materials"][0]["eps_r_diag"] = json!({"xx":[1,0], "yy":[2,0], "zz":[3,0]});
    assert!(
        run(&dir, "conduction", "anisotropy", &spec)
            .unwrap_err()
            .contains("eps_r_diag")
    );
}

#[test]
fn meridian_conduction_reports_every_missing_group_in_its_dimension() {
    // A region and a contact the annulus does not define: one error names
    // both with their meridian dimensions (dim 2 = region, dim 1 = curve)
    // and lists what the mesh defines.
    let dir = Scratch::new("geode-", "conduction-unresolved-meridian");
    let path = dir.join("boundary.msh");
    std::fs::write(&path, include_str!("fixtures/conduction_annulus.msh")).unwrap();
    let s = json!({
        "schema_version": 1,
        "mesh": {"path": path, "geometry": "axisymmetric", "length_unit_m": UNIT_M},
        "materials": [{"physical_group": "nope_region", "conductivity_s_m": 2.0}],
        "conduction": {"terminals": ["nope_contact", "outer"]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "conduction", "unresolved", s);
    assert_eq!(code, "unresolved_physical_group", "{msg}");
    let misses = msg
        .split("; the mesh defines: ")
        .next()
        .unwrap()
        .to_string();
    assert!(
        misses.contains("`nope_region` (dim 2, material)")
            && misses.contains("`nope_contact` (dim 1, conduction terminal)"),
        "{msg}"
    );
    assert!(
        msg.contains("`annulus` (dim 2)") && msg.contains("`outer` (dim 1)"),
        "{msg}"
    );
}

#[test]
fn full_wave_sections_are_rejected_pre_mesh() {
    let dir = Scratch::new("geode-", "conduction-static");
    let base = spec(Path::new("does-not-exist.msh"), json!({}));
    static_spec::assert_rejects_full_wave_sections(&dir, "conduction", &base);
}

/// Numbers of the `DataArray` whose tag line contains `needle`.
fn vtu_array(text: &str, needle: &str) -> Vec<f64> {
    let start = text
        .find(needle)
        .unwrap_or_else(|| panic!("array {needle} missing"));
    let body = &text[start..];
    let body = &body[body.find('>').unwrap() + 1..];
    body[..body.find("</DataArray>").unwrap()]
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect()
}

#[test]
fn field_export_writes_cell_data_consistent_with_report() {
    let dir = Scratch::new("geode-", "conduction-export");
    let mesh = write_bar(&dir);
    let spec_path = dir.join("bar.json");
    std::fs::write(
        &spec_path,
        serde_json::to_vec(&spec(&mesh, json!({}))).unwrap(),
    )
    .unwrap();
    let outdir = dir.join("fields");

    // Without --outdir: nothing is written and no file is referenced.
    let plain = geode(&["conduction", spec_path.to_str().unwrap()]);
    let plain: Value = serde_json::from_slice(&plain.stdout).unwrap();
    assert!(plain.get("fields_file").is_none());
    assert!(
        plain["per_element_fields"]
            .as_str()
            .unwrap()
            .starts_with("not_exported")
    );
    assert!(!outdir.exists());

    let out = geode(&[
        "conduction",
        spec_path.to_str().unwrap(),
        "--outdir",
        outdir.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(
        r["per_element_fields"]
            .as_str()
            .unwrap()
            .starts_with("exported")
    );
    let name = r["fields_file"]["path"].as_str().unwrap();
    assert_eq!(r["fields_file"]["sha256"].as_str().unwrap().len(), 64);
    let text = std::fs::read_to_string(outdir.join(name)).unwrap();

    // Round trip: one cell per tet, same maxima as the report.
    let conn = vtu_array(&text, "Name=\"connectivity\"");
    let n_tets = conn.len() / 4;
    assert_eq!(n_tets, 6 * 4 * 4 * 4, "cube_tet_mesh(4) has 6*4^3 tets");
    let j = vtu_array(&text, "Name=\"J\"");
    let joule = vtu_array(&text, "Name=\"joule_density\"");
    let sigma = vtu_array(&text, "Name=\"sigma\"");
    assert_eq!(
        (j.len(), joule.len(), sigma.len()),
        (3 * n_tets, n_tets, n_tets)
    );
    let max_j = j
        .chunks(3)
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0, f64::max);
    let max_q = joule.iter().copied().fold(0.0, f64::max);
    assert!(rel(max_j, r["max_current_density_a_m2"].as_f64().unwrap()) < 1e-12);
    assert!(rel(max_q, r["max_joule_density_w_m3"].as_f64().unwrap()) < 1e-12);
    assert!(sigma.iter().all(|&s| s == SIGMA));
    // Uniform bar: J = σ V / L along x.
    let j_ref = SIGMA / (LX * UNIT_M);
    assert!(rel(j[0], j_ref) < 1e-6 && j[1].abs() < 1e-6 * j_ref);

    // The volume integral of the exported Joule density is V² G (V = 1,
    // no r_ext, so the lumped-resistor power is zero), with the tet
    // volumes recomputed from the exported points (mesh units → m).
    let pts = vtu_array(&text, "NumberOfComponents=\"3\" format=\"ascii\"");
    let vol: f64 = conn
        .chunks(4)
        .zip(&joule)
        .map(|(t, q)| {
            let p = |i: usize| {
                let k = 3 * t[i] as usize;
                [pts[k], pts[k + 1], pts[k + 2]]
            };
            let (a, b, c, d) = (p(0), p(1), p(2), p(3));
            let u = |x: [f64; 3]| [x[0] - a[0], x[1] - a[1], x[2] - a[2]];
            let (u1, u2, u3) = (u(b), u(c), u(d));
            let det = u1[0] * (u2[1] * u3[2] - u2[2] * u3[1])
                - u1[1] * (u2[0] * u3[2] - u2[2] * u3[0])
                + u1[2] * (u2[0] * u3[1] - u2[1] * u3[0]);
            q * det.abs() / 6.0 * UNIT_M.powi(3)
        })
        .sum();
    let g = r["g_siemens"][0][0].as_f64().unwrap();
    assert!(rel(vol, g) < 1e-6, "∫q dV {vol} vs V²G {g}");
}

#[test]
fn meridian_coax_reports_revolved_current_and_resistance_in_si() {
    let dir = Scratch::new("geode-", "conduction-coax");
    let mesh = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conduction_annulus.msh");
    let mut spec = json!({
        "schema_version": 1,
        "mesh": {"path": mesh, "geometry": "axisymmetric", "length_unit_m": UNIT_M},
        "materials": [{"physical_group": "annulus", "conductivity_s_m": 2.0}],
        "conduction": {"terminals": ["inner", "outer"]}
    });
    // a=1, b=2, L=3 mm. Eight radial cells, one axial cell (16 triangles).
    // The coarse radial P1 discretization agrees within 0.1%.
    let analytic = 2.0_f64.ln() / (std::f64::consts::TAU * 2.0 * 3.0 * UNIT_M);
    for series in [0.0, 10.0] {
        if series > 0.0 {
            spec["conduction"]["r_ext"] = json!({"inner": series});
        }
        let r = run(&dir, "conduction", "coax", &spec).unwrap();
        assert_eq!(r["conduction"]["element"], "p1_tri_axisymmetric");
        assert_eq!(r["mesh"]["n_triangles"], 16);
        assert_eq!(r["conduction"]["terminals"][0]["n_lines"], 1);
        assert!(rel(r["resistance_ohm"].as_f64().unwrap(), analytic + series) < 1e-3);
        let source = r["terminal_current_a"][0].as_f64().unwrap();
        assert!(rel(source, 1.0 / (analytic + series)) < 1e-3);
        assert!(rel(-r["terminal_current_a"][1].as_f64().unwrap(), source) < 1e-10);
        assert!(rel(r["total_power_w"].as_f64().unwrap(), source) < 1e-10);
    }
    spec["conduction"]["terminals"][1] = json!("annulus");
    assert!(
        run(&dir, "conduction", "wrong-dimension", &spec)
            .unwrap_err()
            .contains("dim 1")
    );
}

#[test]
fn meridian_open_circuit_omits_resistance_in_both_terminal_orders() {
    let dir = Scratch::new("geode-", "conduction-open");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conduction_annulus.msh");
    let text = std::fs::read_to_string(&src).unwrap();
    // Drop triangles 9 and 10 (one full radial strip) so the annulus is cut.
    let cut = text
        .replace("3 18 1 18\n", "3 16 1 18\n")
        .replace("2 1 2 16\n", "2 1 2 14\n")
        .replace("9 4 5 14\n10 4 14 13\n", "");
    assert_ne!(cut, text);
    let mesh = dir.join("cut.msh");
    std::fs::write(&mesh, cut).unwrap();
    for terminals in [["inner", "outer"], ["outer", "inner"]] {
        let spec = json!({
            "schema_version": 1,
            "mesh": {"path": mesh, "geometry": "axisymmetric", "length_unit_m": UNIT_M},
            "materials": [{"physical_group": "annulus", "conductivity_s_m": 2.0}],
            "conduction": {"terminals": terminals}
        });
        let r = run(&dir, "conduction", "cut", &spec).unwrap();
        assert_eq!(r["mesh"]["n_triangles"], 14);
        assert!(
            r.get("resistance_ohm").is_none_or(|v| v.is_null()),
            "{terminals:?}: {}",
            r["resistance_ohm"]
        );
    }
    // A connected but very resistive path keeps a finite resistance.
    let spec = json!({
        "schema_version": 1,
        "mesh": {"path": src, "geometry": "axisymmetric", "length_unit_m": UNIT_M},
        "materials": [{"physical_group": "annulus", "conductivity_s_m": 1e-12}],
        "conduction": {"terminals": ["inner", "outer"]}
    });
    let r = run(&dir, "conduction", "resistive", &spec).unwrap();
    let analytic = 2.0_f64.ln() / (std::f64::consts::TAU * 1e-12 * 3.0 * UNIT_M);
    assert!(rel(r["resistance_ohm"].as_f64().unwrap(), analytic) < 1e-3);
}

/// The EQS example is a 10 mm cube split into equal layers. Request
/// derivatives in reverse tag order to check the parameter mapping.
fn split_bar() -> Value {
    let mesh = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/eqs/two_layer.msh");
    spec(
        &mesh,
        json!({
            "conduction": {"terminals":["a","b"]},
            "materials": [{"physical_group":"layer2","conductivity_s_m":2.0},
                          {"physical_group":"layer1","conductivity_s_m":5.0}],
            "sensitivity":{"parameters":[{"physical_group":"layer2","kind":"sigma"},
                                         {"physical_group":"layer1","kind":"sigma"}],
                           "fd_check":{"relative_step":1e-5,"tolerance":1e-6}}
        }),
    )
}

#[test]
fn conduction_sensitivity_series_bar_in_si() {
    let dir = Scratch::new("geode-", "conduction-gradient");
    let mut s = split_bar();
    for series in [0.0, 120.0] {
        if series > 0.0 {
            s["conduction"]["r_ext"] = json!({"a":series});
        }
        let report = run(&dir, "conduction", "series", &s).unwrap();
        let length_over_area = 0.5 / (10.0 * UNIT_M);
        let r = length_over_area * (0.5 + 0.2) + series;
        assert!(rel(report["resistance_ohm"].as_f64().unwrap(), r) < 1e-11);
        let g = &report["sensitivities"];
        let resistance = &report["resistance_sensitivities"];
        assert_eq!(g["observable"], "g_siemens");
        assert_eq!(g["entries"].as_array().unwrap().len(), 8);
        assert_eq!(g["fd_check"]["n_forward_solves"], 4);
        assert_eq!(resistance["fd_check"]["n_forward_solves"], 0);
        for (k, sigma) in [2.0, 5.0].into_iter().enumerate() {
            assert_eq!(g["parameters"][k]["unit"], "S/m");
            let dr = -length_over_area / (sigma * sigma);
            let entry = &resistance["entries"][k];
            assert!(rel(entry["gradient"].as_f64().unwrap(), dr) < 1e-11);
            assert!(rel(entry["fd_gradient"].as_f64().unwrap(), dr) < 1e-6);
            for c in 0..4 {
                let entry = &g["entries"][4 * k + c];
                assert_eq!(entry["parameter"], k);
                assert_eq!(entry["index"], json!([c / 2, c % 2]));
                let expected = if c == 0 || c == 3 { -dr } else { dr } / (r * r);
                assert!(rel(entry["gradient"].as_f64().unwrap(), expected) < 1e-11);
                assert!(rel(entry["fd_gradient"].as_f64().unwrap(), expected) < 1e-6);
            }
        }
    }
    s["sensitivity"].as_object_mut().unwrap().remove("fd_check");
    let analytic = run(&dir, "conduction", "analytic", &s).unwrap();
    assert!(analytic["sensitivities"].get("fd_check").is_none());
    assert!(analytic["resistance_sensitivities"]["entries"][0]["gradient"].is_number());
    s.as_object_mut().unwrap().remove("sensitivity");
    let plain = run(&dir, "conduction", "plain", &s).unwrap();
    assert!(plain.get("sensitivities").is_none());
    assert!(plain.get("resistance_sensitivities").is_none());
}

#[test]
fn underflowing_energy_cannot_certify_zero_resistance_derivative() {
    let dir = Scratch::new("geode-", "conduction-underflow");
    let mut s = split_bar();
    s["materials"][0]["conductivity_s_m"] = json!(1e-162);
    s["materials"][1]["conductivity_s_m"] = json!(1.0);
    // Rescale the shipped mesh by a power of two without changing its
    // physical size. The energy is normal in mesh units at the large scale,
    // but remains unrepresentable in SI.
    let original = Path::new(s["mesh"]["path"].as_str().unwrap());
    let tagged = geode_core::mesh::read_tagged_tet_mesh(&std::fs::read(original).unwrap()).unwrap();
    let factor = 2.0_f64.powi(54);
    let nodes: Vec<_> = tagged
        .mesh
        .nodes
        .iter()
        .map(|p| p.map(|x| x * factor))
        .collect();
    let tets = [1, 2].map(|tag| {
        tagged
            .tets_with_tag(tag)
            .iter()
            .map(|&i| tagged.mesh.tets[i as usize])
            .collect::<Vec<_>>()
    });
    let surfaces = [11, 12, 13].map(|tag| tagged.triangles_with_tag(tag));
    let scaled_path = dir.join("scaled.msh");
    std::fs::write(
        &scaled_path,
        msh::write_msh_volumes(
            &nodes,
            &[(1, "layer1", &tets[0]), (2, "layer2", &tets[1])],
            &[
                (11, "a", &surfaces[0]),
                (12, "b", &surfaces[1]),
                (13, "plate", &surfaces[2]),
            ],
        ),
    )
    .unwrap();
    for scaled in [false, true] {
        if scaled {
            s["mesh"]["path"] = json!(scaled_path);
            s["mesh"]["length_unit_m"] = json!(UNIT_M / factor);
        }
        for fd in [false, true] {
            s["sensitivity"] = json!({
                "parameters": [{"physical_group": "layer1", "kind": "sigma"}]
            });
            if fd {
                s["sensitivity"]["fd_check"] = json!({});
            }
            for terminals in [["a", "b"], ["b", "a"]] {
                s["conduction"]["terminals"] = json!(terminals);
                s["materials"][0]["conductivity_s_m"] = json!(1e-162);
                let (code, msg) =
                    cli_support::run_err_in(&dir, "conduction", "underflow", s.clone());
                assert_eq!(code, "solve_failed", "{msg}");
                assert!(msg.contains("energy underflow"), "{msg}");
                if scaled {
                    assert!(msg.contains("in SI"), "{msg}");
                }

                // A representable high-contrast derivative must remain
                // accurate in both sets of units.
                s["materials"][0]["conductivity_s_m"] = json!(1e-140);
                let report = run(&dir, "conduction", "representable", &s).unwrap();
                let resistance = 50.0 * (1.0 + 1e140);
                assert!(rel(report["resistance_ohm"].as_f64().unwrap(), resistance) < 1e-10);
                let dr = report["resistance_sensitivities"]["entries"][0]["gradient"]
                    .as_f64()
                    .unwrap();
                assert!(rel(dr, -50.0) < 1e-10, "{dr:e}");
                let dg = 50.0 / (resistance * resistance);
                for (entry, expected) in report["sensitivities"]["entries"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip([dg, -dg, -dg, dg])
                {
                    let actual = entry["gradient"].as_f64().unwrap();
                    assert!(rel(actual, expected) < 1e-10, "{actual:e} vs {expected:e}");
                }
            }
        }
    }
}

#[test]
fn high_contrast_layer_gradient_matches_series_resistance_in_both_terminal_orders() {
    let dir = Scratch::new("geode-", "conduction-high-contrast");
    let mut s = split_bar();
    for weak in [1e-16, 1e-140] {
        s["materials"][0]["conductivity_s_m"] = json!(weak);
        s["materials"][1]["conductivity_s_m"] = json!(1.0);
        s["sensitivity"] = json!({
            "parameters": [{"physical_group": "layer1", "kind": "sigma"}],
            "fd_check": {}
        });
        // R = (L/A) (1/σ₁ + 1/σ₂), with L/A = 50 m⁻¹ for each layer.
        let r = 50.0 * (1.0 + 1.0 / weak);
        let dg = 50.0 / (r * r);
        for terminals in [["a", "b"], ["b", "a"]] {
            s["conduction"]["terminals"] = json!(terminals);
            let mut plain_gradient = s.clone();
            plain_gradient["sensitivity"]
                .as_object_mut()
                .unwrap()
                .remove("fd_check");
            for request in [&plain_gradient, &s] {
                let report = run(&dir, "conduction", "contrast", request).unwrap();
                assert!(rel(report["resistance_ohm"].as_f64().unwrap(), r) < 1e-10);
                let current_density = report["max_current_density_a_m2"].as_f64().unwrap();
                assert!(rel(current_density, 1.0 / (r * 1e-4)) < 1e-10);
                let dr = report["resistance_sensitivities"]["entries"][0]["gradient"]
                    .as_f64()
                    .unwrap();
                assert!(rel(dr, -50.0) < 1e-10, "{terminals:?}: dR/dσ₁ = {dr}");
                let entries = report["sensitivities"]["entries"].as_array().unwrap();
                assert_eq!(entries.len(), 4);
                for (entry, expected) in entries.iter().zip([dg, -dg, -dg, dg]) {
                    let actual = entry["gradient"].as_f64().unwrap();
                    assert!(
                        rel(actual, expected) < 1e-10,
                        "{terminals:?}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn conduction_sensitivity_open_circuit_and_invalid_parameters() {
    let dir = Scratch::new("geode-", "conduction-sensitivity-errors");
    let mut s = split_bar();
    s["materials"].as_array_mut().unwrap().pop();
    s["sensitivity"]["parameters"].as_array_mut().unwrap().pop();
    s["materials"][0]["conductivity_s_m"] = json!(1e-6);
    s["sensitivity"]["fd_check"] = json!({});
    for series in [json!({}), json!({"b": 0.001})] {
        let mut open_spec = s.clone();
        open_spec["conduction"]["r_ext"] = series;
        let open = run(&dir, "conduction", "open", &open_spec).unwrap();
        assert!(open["resistance_ohm"].is_null());
        assert!(open["resistance_sensitivities"].is_null());
        for entry in open["sensitivities"]["entries"].as_array().unwrap() {
            for key in ["value", "gradient", "fd_gradient"] {
                assert_eq!(entry[key].as_f64(), Some(0.0), "{entry}");
            }
        }
    }
    let mut rounded = s.clone();
    rounded["sensitivity"]["fd_check"]["relative_step"] = json!(1e-18);
    let msg = run(&dir, "conduction", "rounded-step", &rounded).unwrap_err();
    assert!(msg.contains("distinct finite perturbations"), "{msg}");

    for (group, kind, why) in [
        ("layer1", "sigma", "insulating"),
        ("absent", "sigma", "absent"),
        ("layer2", "shape", "shape"),
        ("layer2", "sigma", "insulating"),
    ] {
        if group == "layer2" && kind == "sigma" {
            s["materials"][0]["conductivity_s_m"] = json!(0.0);
        }
        s["sensitivity"]["parameters"][0] = json!({"physical_group":group,"kind":kind});
        let msg = run(&dir, "conduction", "invalid", &s).unwrap_err();
        assert!(msg.contains(why), "{msg}");
        let mut axis = s.clone();
        axis["mesh"]["geometry"] = json!("axisymmetric");
        axis["mesh"]["path"] = json!(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conduction_annulus.msh")
        );
        axis["conduction"]["terminals"] = json!(["inner", "outer"]);
        let msg = run(&dir, "conduction", "axis", &axis).unwrap_err();
        assert!(
            msg.contains("axisymmetric") && msg.contains("sensitivity"),
            "{msg}"
        );
    }
}

#[test]
fn insulated_layer_behind_series_contact_has_zero_gradient() {
    let dir = Scratch::new("geode-", "conduction-internal-plate");
    let mut s = split_bar();
    for material in s["materials"].as_array_mut().unwrap() {
        material["conductivity_s_m"] = json!(1.0);
    }
    s["conduction"]["r_ext"] = json!({"plate": 50.0});
    for terminals in [["a", "plate"], ["plate", "a"]] {
        s["conduction"]["terminals"] = json!(terminals);
        for insulated_sigma in [1.0, 1e16] {
            s["materials"][0]["conductivity_s_m"] = json!(insulated_sigma);
            let report = run(&dir, "conduction", "plate", &s).unwrap();
            assert!(rel(report["resistance_ohm"].as_f64().unwrap(), 100.0) < 1e-10);
            let dr = &report["resistance_sensitivities"]["entries"];
            for key in ["gradient", "fd_gradient"] {
                assert_eq!(dr[0][key].as_f64(), Some(0.0));
                assert!(rel(dr[1][key].as_f64().unwrap(), -50.0) < 1e-6);
                for entry in &report["sensitivities"]["entries"].as_array().unwrap()[..4] {
                    assert_eq!(entry[key].as_f64(), Some(0.0));
                }
            }
        }
    }
}

#[test]
fn refined_parallel_bar_rejects_unresolved_gradient_in_both_terminal_orders() {
    let dir = Scratch::new("geode-", "conduction-refined");
    let path = write_parallel_bars(&dir, 160, 5.0, 1.0, true, |x, y| match (y, x) {
        (0, 1) => "first",
        (0, 3) => "second",
        _ => "bulk",
    });

    // The uniform branch dominates G and masks the error in the FD check.
    for terminals in [["a", "b"], ["b", "a"]] {
        let mut s = json!({
            "schema_version": 1,
            "mesh": {"path": path, "length_unit_m": UNIT_M},
            "materials": [
                {"physical_group": "bulk", "conductivity_s_m": 1.0},
                {"physical_group": "first", "conductivity_s_m": 1e-13},
                {"physical_group": "second", "conductivity_s_m": 1e-13}
            ],
            "conduction": {"terminals": terminals},
            "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "first"}]}
        });
        for fd in [false, true] {
            if fd {
                s["sensitivity"]["fd_check"] = json!({});
            }
            let (code, msg) = cli_support::run_err_in(&dir, "conduction", "refined", s.clone());
            assert_eq!(code, "solve_failed", "{msg}");
            assert!(msg.contains("unresolved conduct"), "{msg}");
        }
    }
}

#[test]
fn parallel_bar_does_not_hide_an_unresolved_end_layer_gradient() {
    let dir = Scratch::new("geode-", "conduction-parallel-end-layers");
    let path = write_parallel_bars(&dir, 12, 3.0, 1.0, true, |x, y| match (y, x) {
        (0, 0) => "first",
        (0, 1) => "weak",
        (0, 2) => "last",
        _ => "parallel",
    });
    for terminals in [["a", "b"], ["b", "a"]] {
        let mut s = spec(
            &path,
            json!({
                "materials": [
                    {"physical_group": "first", "conductivity_s_m": 1e-75},
                    {"physical_group": "weak", "conductivity_s_m": 1e-150},
                    {"physical_group": "last", "conductivity_s_m": 1e-75},
                    {"physical_group": "parallel", "conductivity_s_m": 1e-75}
                ],
                "conduction": {"terminals": terminals},
                "sensitivity": {"parameters": [
                    {"kind": "sigma", "physical_group": "first"},
                    {"kind": "sigma", "physical_group": "last"}
                ]}
            }),
        );
        for fd in [false, true] {
            if fd {
                s["sensitivity"]["fd_check"] = json!({});
            }
            let path = cli_support::write_spec(&dir, "end-layers.json", &s);
            let out = cli_support::geode_spec(&["conduction"], &path);
            if out.status.success() {
                let report = cli_support::json(&out);
                let dr = &report["resistance_sensitivities"]["entries"];
                let dg = &report["sensitivities"]["entries"];
                for k in 0..2 {
                    let actual = dr[k]["gradient"].as_f64().unwrap();
                    assert!(
                        rel(actual, -9000.0) < TOL,
                        "{terminals:?}, fd={fd}: {actual}"
                    );
                    let transfer = dg[4 * k + 1]["gradient"].as_f64().unwrap();
                    assert!(rel(transfer, -1e-153) < TOL, "transfer {transfer:e}");
                }
            } else {
                let msg = cli_support::error_of(&out, "solve_failed");
                assert!(msg.contains("unresolved conduct"), "{msg}");
            }
        }
    }
}

/// Two unit-cross-section bars separated by one millimetre, with common
/// end contacts or with the upper bar electrically isolated.
fn write_parallel_bars(
    dir: &Path,
    nx: usize,
    length: f64,
    thickness: f64,
    contact_upper_bar: bool,
    material: impl Fn(usize, usize) -> &'static str,
) -> std::path::PathBuf {
    use geode_core::testing::mesh::box_mesh_with;
    use std::collections::BTreeMap;

    let mesh = box_mesh_with([nx, 3, 1], [length, 3.0, thickness], [0.0; 3], |_, y, _| {
        y != 1
    });
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for &tet in &mesh.tets {
        // All six tetrahedra start at the cell's lower corner.
        let [x, y, _] = mesh.nodes[tet[0] as usize];
        groups
            .entry(material(x as usize, y as usize))
            .or_default()
            .push(tet);
    }
    let volumes: Vec<_> = groups
        .iter()
        .enumerate()
        .map(|(i, (&name, tets))| (i as i32 + 1, name, tets.as_slice()))
        .collect();
    let end_faces = |x| {
        mesh.boundary_faces()
            .into_iter()
            .filter(|face| {
                face.iter().all(|&n| {
                    let [px, y, _] = mesh.nodes[n as usize];
                    px == x && (contact_upper_bar || y <= 1.0)
                })
            })
            .collect::<Vec<_>>()
    };
    let path = dir.join("parallel.msh");
    std::fs::write(
        &path,
        msh::write_msh_volumes(
            &mesh.nodes,
            &volumes,
            &[(11, "a", &end_faces(0.0)), (12, "b", &end_faces(length))],
        ),
    )
    .unwrap();
    path
}

#[test]
fn resistance_fd_rejects_large_finite_derivatives_that_disagree() {
    let dir = Scratch::new("geode-", "resistance-fd-large");
    let path = write_parallel_bars(&dir, 1, 1.0, 1.0, true, |_, y| {
        if y == 0 { "design" } else { "fixed" }
    });
    let sigma = 1.6e-153;
    let mut s = spec(
        &path,
        json!({
            "materials": [
                {"physical_group": "design", "conductivity_s_m": sigma},
                {"physical_group": "fixed", "conductivity_s_m": sigma}
            ],
            "conduction": {"terminals": ["a", "b"]},
            "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "design"}]}
        }),
    );
    let result = run(&dir, "conduction", "analytic", &s).unwrap();
    let gradient = result["resistance_sensitivities"]["entries"][0]["gradient"]
        .as_f64()
        .unwrap();
    assert!(rel(gradient, -9.765625e307) < TOL);
    s["sensitivity"]["fd_check"] = json!({"relative_step": 0.1, "tolerance": 3e-3});
    let result = run(&dir, "conduction", "loose-check", &s).unwrap();
    let entry = &result["resistance_sensitivities"]["entries"][0];
    assert!(rel(entry["fd_rel_error"].as_f64().unwrap(), 2.5e-3) < TOL);
    s["sensitivity"]["fd_check"]["tolerance"] = json!(1e-6);
    let (code, message) = cli_support::run_err_in(&dir, "conduction", "strict-check", s);
    assert_eq!(code, "solve_failed", "{message}");
    assert!(message.contains("resistance_ohm"), "{message}");
}

#[test]
fn resistance_sensitivity_checks_the_fixed_parallel_branch() {
    let dir = Scratch::new("geode-", "conduction-resistance-parallel");
    let path = write_parallel_bars(&dir, 40, 5.0, 1.0, true, |x, y| match (y, x) {
        (2, _) => "design",
        (0, 1 | 3) => "weak",
        _ => "stiff",
    });
    // Both branches are nominally 2 GΩ. The fixed branch drifts in the
    // assembled matrix, which must not bias R or dR/dσ.
    for terminals in [["a", "b"], ["b", "a"]] {
        let mut s = json!({
            "schema_version": 1,
            "mesh": {"path": path, "length_unit_m": UNIT_M},
            "materials": [
                {"physical_group": "design", "conductivity_s_m": 2.5e-6},
                {"physical_group": "weak", "conductivity_s_m": 1e-6},
                {"physical_group": "stiff", "conductivity_s_m": 1e7}
            ],
            "conduction": {"terminals": terminals},
            "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "design"}]}
        });
        for fd in [false, true] {
            if fd {
                s["sensitivity"]["fd_check"] = json!({});
            }
            // Parallel branch resistances in mesh units: 2/1e-6 + 3/1e7
            // (fixed) and 5/2.5e-6 (design), with unit cross sections.
            let fixed = (2.0 / 1e-6 + 3.0 / 1e7) / 1.0;
            let design = 5.0 / 2.5e-6;
            let r = (1.0_f64 / fixed + 1.0 / design).recip();
            let dr = -r * r * 0.2;
            let report = run(&dir, "conduction", "fixed-branch", &s).unwrap();
            let actual = report["resistance_ohm"].as_f64().unwrap();
            assert!(rel(actual, r * 1000.0) < 1e-9, "{actual}");
            let actual = report["resistance_sensitivities"]["entries"][0]["gradient"]
                .as_f64()
                .unwrap();
            assert!(rel(actual, dr * 1000.0) < 1e-9, "{actual}");
        }
    }
}

#[test]
fn shared_design_material_includes_only_the_contacted_bar_energy() {
    let dir = Scratch::new("geode-", "conduction-isolated-material");
    let path = write_parallel_bars(&dir, 2, 2.0, 1.0, false, |_, _| "metal");
    for terminals in [["a", "b"], ["b", "a"]] {
        let mut s = json!({
            "schema_version": 1,
            "mesh": {"path": path, "length_unit_m": UNIT_M},
            "materials": [{"physical_group": "metal", "conductivity_s_m": 1.0}],
            "conduction": {"terminals": terminals},
            "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "metal"}]}
        });
        for fd in [false, true] {
            if fd {
                s["sensitivity"]["fd_check"] = json!({});
            }
            let report = run(&dir, "conduction", "isolated-metal", &s).unwrap();
            assert!(rel(report["resistance_ohm"].as_f64().unwrap(), 2000.0) < TOL);
            let entry = &report["resistance_sensitivities"]["entries"][0];
            assert!(rel(entry["gradient"].as_f64().unwrap(), -2000.0) < TOL);
            if fd {
                assert!(rel(entry["fd_gradient"].as_f64().unwrap(), -2000.0) < 1e-6);
            }
            for (entry, expected) in report["sensitivities"]["entries"]
                .as_array()
                .unwrap()
                .iter()
                .zip([5e-4, -5e-4, -5e-4, 5e-4])
            {
                assert!(rel(entry["gradient"].as_f64().unwrap(), expected) < TOL);
            }
        }
    }
}

#[test]
fn series_contact_can_hide_a_design_drop_under_both_drives() {
    let dir = Scratch::new("geode-", "conduction-series-drop");
    for (thickness, weak) in [(1.0, 1e-16), (0.01, 1e-13)] {
        let path = write_parallel_bars(&dir, 2, 2.0, thickness, true, |x, y| match (y, x) {
            (0, 0) => "design",
            (0, 1) => "weak",
            _ => "bulk",
        });
        for terminals in [["a", "b"], ["b", "a"]] {
            let mut s = json!({
                "schema_version": 1,
                "mesh": {"path": path, "length_unit_m": UNIT_M},
                "materials": [
                    {"physical_group": "design", "conductivity_s_m": 1.0},
                    {"physical_group": "weak", "conductivity_s_m": weak},
                    {"physical_group": "bulk", "conductivity_s_m": 1.0}
                ],
                "conduction": {"terminals": terminals, "r_ext": {"a": 2000.0 / thickness}},
                "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "design"}]}
            });
            for fd in [false, true] {
                if fd {
                    s["sensitivity"]["fd_check"] = json!({});
                }
                // Branch resistances behind the contact, times thickness:
                // 1 + 1/weak (design and weak cells) and 2 (bulk).
                let branch = 1.0 + 1.0 / weak;
                let parallel = 2.0 * branch / (2.0 + branch);
                let dr = -(2.0_f64 / (2.0 + branch)).powi(2) / thickness;
                let report = run(&dir, "conduction", "series-drop", &s).unwrap();
                let r = report["resistance_ohm"].as_f64().unwrap();
                assert!(rel(r, (2000.0 + parallel * 1000.0) / thickness) < TOL);
                let actual = report["resistance_sensitivities"]["entries"][0]["gradient"]
                    .as_f64()
                    .unwrap();
                assert!(rel(actual, dr * 1000.0) < 1e-6, "{actual} vs {dr}");
            }

            // At a resolvable contrast the same contact and mesh have the
            // derivative of two parallel resistors behind the fixed contact.
            s["materials"][1]["conductivity_s_m"] = json!(1e-2);
            s["sensitivity"].as_object_mut().unwrap().remove("fd_check");
            let report = run(&dir, "conduction", "resolved-series-drop", &s).unwrap();
            let dr = -1000.0 / thickness * (2.0_f64 / (2.0 + 101.0)).powi(2);
            let r = (2000.0 + (1.0_f64 / 2000.0 + 1.0 / 101_000.0).recip()) / thickness;
            let actual = report["resistance_sensitivities"]["entries"][0]["gradient"]
                .as_f64()
                .unwrap();
            assert!(rel(actual, dr) < TOL, "{terminals:?}: {actual} vs {dr}");
            let transfer = report["sensitivities"]["entries"][1]["gradient"]
                .as_f64()
                .unwrap();
            assert!(rel(transfer, dr / r.powi(2)) < TOL);
        }
    }
}

#[test]
fn series_contact_design_gradient_requires_resolved_fields() {
    let dir = Scratch::new("geode-", "conduction-lost-field");
    let path = write_parallel_bars(&dir, 2, 2.0, 1.0, true, |x, y| match (y, x) {
        (0, 0) => "design",
        (0, 1) => "weak",
        _ => "bulk",
    });
    for terminals in [["a", "b"], ["b", "a"]] {
        // The layered branch carries a fraction ~2σ_design of the current.
        // dR/dsigma_design is therefore about -4000, independent of r_ext.
        // Without a resolution check the last two cases gave -4009.4 and zero.
        for sigma in [1e-16, 1e-30, 1e-36] {
            let s = spec(
                &path,
                json!({
                    "materials": [
                        {"physical_group": "design", "conductivity_s_m": sigma},
                        {"physical_group": "weak", "conductivity_s_m": sigma * sigma},
                        {"physical_group": "bulk", "conductivity_s_m": sigma}
                    ],
                    "conduction": {"terminals": terminals, "r_ext": {"a": 1600.0 / sigma}},
                    "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "design"}], "fd_check": {}}
                }),
            );
            if sigma == 1e-16 {
                let report = run(&dir, "conduction", "resolved-field", &s).unwrap();
                let gradient = report["resistance_sensitivities"]["entries"][0]["gradient"]
                    .as_f64()
                    .unwrap();
                assert!(rel(gradient, -4000.0) < 1e-7, "{gradient}");
                continue;
            }
            let (code, message) = cli_support::run_err_in(&dir, "conduction", "lost-field", s);
            assert_eq!(code, "solve_failed", "{message}");
            assert!(
                message.contains("unresolved conductivity sensitivity"),
                "{message}"
            );
        }
    }
}

#[test]
fn blind_branch_tip_does_not_obscure_whole_material_sensitivity() {
    use geode_core::testing::mesh::box_mesh_with;
    let mesh = box_mesh_with([3, 25, 1], [3.0, 25.0, 1.0], [0.0; 3], |x, y, _| {
        y == 0 || x == 1
    });
    let dir = Scratch::new("geode-", "conduction-blind-tip");
    let path = msh::write_uniform_bar(&dir, &mesh, 3.0);
    for terminals in [["left", "right"], ["right", "left"]] {
        let mut s = spec(
            &path,
            json!({
                "materials": [{"physical_group": "bar", "conductivity_s_m": 1.0}],
                "conduction": {"terminals": terminals},
                "sensitivity": {"parameters": [{"kind": "sigma", "physical_group": "bar"}]}
            }),
        );
        for fd in [false, true] {
            if fd {
                s["sensitivity"]["fd_check"] = json!({});
            }
            let report = run(&dir, "conduction", "blind-tip", &s).unwrap();
            // With one material and ideal contacts, R scales exactly as 1/sigma.
            let resistance = report["resistance_ohm"].as_f64().unwrap();
            assert!(rel(resistance, 2639.530868) < TOL);
            let entry = &report["resistance_sensitivities"]["entries"][0];
            assert!(rel(entry["gradient"].as_f64().unwrap(), -resistance) < TOL);
            if fd {
                assert!(rel(entry["fd_gradient"].as_f64().unwrap(), -resistance) < 1e-6);
            }
        }
    }
}

/// The 1 mm layers H,L,H,L,H,H have a piecewise-linear series solution.
#[test]
fn layered_bar_uses_the_same_forward_for_currents_gradients_and_fd() {
    let dir = Scratch::new("geode-", "conduction-layered-forward");
    let mesh = geode_core::testing::mesh::box_mesh([48, 1, 1], [6.0, 1.0, 1.0]);
    let (weak, stiff): (Vec<_>, Vec<_>) = mesh
        .tets
        .iter()
        .copied()
        .partition(|tet| matches!(mesh.nodes[tet[0] as usize][0] as usize, 1 | 3));
    let plane = |x| {
        mesh.faces()
            .into_iter()
            .filter(|face| face.iter().all(|&n| mesh.nodes[n as usize][0] == x))
            .collect::<Vec<_>>()
    };
    let path = dir.join("layered.msh");
    std::fs::write(
        &path,
        msh::write_msh_volumes(
            &mesh.nodes,
            &[(1, "weak", &weak), (2, "stiff", &stiff)],
            &[
                (11, "a", &plane(0.0)),
                (12, "b", &plane(5.0)),
                (13, "c", &plane(6.0)),
            ],
        ),
    )
    .unwrap();
    let low = 1e-6;
    let high = 1e7;
    let mut s = spec(
        &path,
        json!({
            "materials": [{"physical_group":"weak","conductivity_s_m":low},
                          {"physical_group":"stiff","conductivity_s_m":high}],
            "conduction":{"terminals":["a","b","c"]},
            "sensitivity":{"parameters":[{"physical_group":"weak","kind":"sigma"},
                                         {"physical_group":"stiff","kind":"sigma"}]}
        }),
    );
    let three = run(&dir, "conduction", "three", &s).unwrap();
    let g_ab = three["g_siemens"][0][1].as_f64().unwrap();
    let entries = &three["sensitivities"]["entries"];
    let weighted = low * entries[1]["gradient"].as_f64().unwrap()
        + high * entries[10]["gradient"].as_f64().unwrap();
    assert!(rel(g_ab, -UNIT_M / (2.0 / low + 3.0 / high)) < TOL);
    assert!(rel(weighted, g_ab) < 1e-13, "{weighted} vs {g_ab}");
    s["conduction"]["terminals"] = json!(["a", "c"]);
    s["sensitivity"]["parameters"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    s["sensitivity"]["fd_check"] = json!({"relative_step":1e-4});
    let two = run(&dir, "conduction", "two", &s).unwrap();
    let g = UNIT_M / (2.0 / low + 4.0 / high);
    assert!(rel(two["g_siemens"][0][0].as_f64().unwrap(), g) < TOL);
    for (i, expected) in [g, -g].into_iter().enumerate() {
        assert!(rel(two["terminal_current_a"][i].as_f64().unwrap(), expected) < TOL);
    }
    let entry = &two["resistance_sensitivities"]["entries"][0];
    assert!(
        rel(
            entry["gradient"].as_f64().unwrap(),
            -2.0 / (UNIT_M * low * low)
        ) < TOL
    );
    s.as_object_mut().unwrap().remove("sensitivity");
    let plain = run(&dir, "conduction", "plain", &s).unwrap();
    for key in [
        "g_siemens",
        "resistance_ohm",
        "terminal_current_a",
        "total_power_w",
    ] {
        assert_eq!(plain[key], two[key], "{key}");
    }
    let mut resistance = |sigma| {
        s["materials"][0]["conductivity_s_m"] = json!(sigma);
        run(&dir, "conduction", "perturbed", &s).unwrap()["resistance_ohm"]
            .as_f64()
            .unwrap()
    };
    let h = low * 1e-4;
    let (plus, minus) = (low + h, low - h);
    let fd = (resistance(plus) - resistance(minus)) / (plus - minus);
    assert!(rel(entry["fd_gradient"].as_f64().unwrap(), fd) < 1e-11);
}

#[test]
fn strip_gradient_survives_energy_underflow_in_distant_elements() {
    let dir = Scratch::new("geode-", "conduction-strip-underflow");
    let mesh = geode_core::testing::mesh::box_mesh([40, 1, 1], [40.0, 1.0, 0.01]);
    let faces = mesh.boundary_faces();
    let contact = |z, xmax| {
        faces
            .iter()
            .copied()
            .filter(|face| {
                face.iter().all(|&n| {
                    let [x, _, height] = mesh.nodes[n as usize];
                    height == z && x <= xmax
                })
            })
            .collect::<Vec<_>>()
    };
    let path = dir.join("strip.msh");
    std::fs::write(
        &path,
        msh::write_msh_volumes(
            &mesh.nodes,
            &[(1, "strip", &mesh.tets)],
            &[
                (11, "pad", &contact(0.01, 1.0)),
                (12, "ground", &contact(0.0, 40.0)),
            ],
        ),
    )
    .unwrap();
    let mut s = spec(
        &path,
        json!({
            "materials":[{"physical_group":"strip","conductivity_s_m":1.0}],
            "conduction":{"terminals":["pad","ground"]},
            "sensitivity":{"parameters":[{"physical_group":"strip","kind":"sigma"}],
                           "fd_check":{}}
        }),
    );
    for terminals in [["pad", "ground"], ["ground", "pad"]] {
        s["conduction"]["terminals"] = json!(terminals);
        let report = run(&dir, "conduction", "strip", &s).unwrap();
        let r = report["resistance_ohm"].as_f64().unwrap();
        assert!(rel(r, 6.666444464) < TOL);
        let entry = &report["resistance_sensitivities"]["entries"][0];
        assert!(rel(entry["gradient"].as_f64().unwrap(), -r) < 1e-12);
        assert!(rel(entry["fd_gradient"].as_f64().unwrap(), -r) < 1e-6);
    }
}

#[test]
fn rotated_uniform_conductor_checks_roundoff_scale_transfer_entries() {
    let dir = Scratch::new("geode-", "conduction-rotated-corners");
    let mut mesh = geode_core::testing::mesh::box_mesh([3, 3, 1], [3.0, 3.0, 1.0]);
    let contacts = [(0., 0.), (2., 0.), (0., 2.), (2., 2.)].map(|(x, y)| {
        mesh.faces()
            .into_iter()
            .filter(|face| {
                let z = mesh.nodes[face[0] as usize][2];
                face.iter().all(|&node| {
                    let p = mesh.nodes[node as usize];
                    p[2] == z && (x..=x + 1.0).contains(&p[0]) && (y..=y + 1.0).contains(&p[1])
                })
            })
            .collect::<Vec<_>>()
    });
    for p in &mut mesh.nodes {
        let [x, y, z] = *p;
        *p = [0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y, z];
    }
    let path = dir.join("corners.msh");
    std::fs::write(
        &path,
        msh::write_msh_volumes(
            &mesh.nodes,
            &[(1, "bar", &mesh.tets)],
            &[
                (11, "a", &contacts[0]),
                (12, "b", &contacts[1]),
                (13, "c", &contacts[2]),
                (14, "d", &contacts[3]),
            ],
        ),
    )
    .unwrap();
    let s = spec(
        &path,
        json!({
            "materials":[{"physical_group":"bar","conductivity_s_m":1.0}],
            "conduction":{"terminals":["a","b","c","d"]},
            "sensitivity":{"parameters":[{"physical_group":"bar","kind":"sigma"}],"fd_check":{}}
        }),
    );
    let report = run(&dir, "conduction", "corners", &s).unwrap();
    let entries = report["sensitivities"]["entries"].as_array().unwrap();
    assert!(entries[3]["gradient"].as_f64().unwrap().abs() < 1e-16);
    assert!((entries[0]["gradient"].as_f64().unwrap() - 0.003).abs() < 1e-15);
}

#[test]
fn cancellation_in_transfer_fd_is_insensitive_to_tetrahedron_order() {
    const LAYERS: usize = 192;
    const TETS_PER_LAYER: usize = 54;
    let dir = Scratch::new("geode-", "conduction-ordered-corners");
    let mut mesh = geode_core::testing::mesh::box_mesh([3, 3, LAYERS], [3.0, 3.0, LAYERS as f64]);
    let contacts = [(0., 0.), (2., 0.), (0., 2.), (2., 2.)].map(|(x, y)| {
        mesh.faces()
            .into_iter()
            .filter(|face| {
                let row = mesh.nodes[face[0] as usize][1];
                (y..=y + 1.0).contains(&row)
                    && face.iter().all(|&node| {
                        let p = mesh.nodes[node as usize];
                        p[1] == row && (x..=x + 1.0).contains(&p[0])
                    })
            })
            .collect::<Vec<_>>()
    });
    // The central quadrilateral is cyclic. Its two contributions to the
    // transfer entry across the a–d diagonal cancel in the exact integral.
    for p in &mut mesh.nodes {
        let x = if p[1] < 2.0 {
            [-1., 0., 3., 4.]
        } else {
            [-1., 1., 2., 4.]
        };
        p[0] = x[p[0] as usize];
    }
    let by_position: Vec<_> = (0..TETS_PER_LAYER)
        .flat_map(|t| (0..LAYERS).map(move |z| z * TETS_PER_LAYER + t))
        .map(|i| mesh.tets[i])
        .collect();
    for (name, tets) in [("by-layer", &mesh.tets), ("by-position", &by_position)] {
        let path = dir.join(format!("{name}.msh"));
        std::fs::write(
            &path,
            msh::write_msh_volumes(
                &mesh.nodes,
                &[(1, "bar", tets)],
                &[
                    (11, "a", &contacts[0]),
                    (12, "b", &contacts[1]),
                    (13, "c", &contacts[2]),
                    (14, "d", &contacts[3]),
                ],
            ),
        )
        .unwrap();
        let s = spec(
            &path,
            json!({
                "materials":[{"physical_group":"bar","conductivity_s_m":1.0}],
                "conduction":{"terminals":["a","b","c","d"]},
                "sensitivity":{"parameters":[{"physical_group":"bar","kind":"sigma"}],"fd_check":{}}
            }),
        );
        let report = run(&dir, "conduction", name, &s).unwrap();
        let entry = &report["sensitivities"]["entries"][3];
        assert!(
            entry["gradient"].as_f64().unwrap().abs() < 1e-16,
            "{name}: {entry}"
        );
        assert!(
            entry["fd_gradient"].as_f64().unwrap().abs() < 1e-13,
            "{name}: {entry}"
        );
    }
}
