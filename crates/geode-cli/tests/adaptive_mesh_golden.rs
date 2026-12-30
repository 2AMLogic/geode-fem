//! Goldens for the `adaptive_mesh` spec block (issue #1267, Epic #835
//! Phase 6), through the real `geode` binary.
//!
//! The fixture is the synthetic rectangular box of
//! `geode_core::driven::ports::extruded_rect_waveguide_mesh` written as
//! MSH in a scratch directory: PEC walls and a PEC far end, with a lumped
//! port on the near end face (a boundary face, which the adaptive loop
//! requires) for the driven tests, or every face PEC for the eigen test.
//!
//! * the final mesh round-trips: re-solving the exported mesh **without**
//!   `adaptive_mesh` reproduces the adaptive run's S to round-off;
//! * the loop reaches `target_met` and the report carries `history[]`;
//! * a budget stop (`max_iterations`, `max_dofs`) warns and names the
//!   reason;
//! * `adaptive_mesh` on unsupported analyses / goals / values is
//!   `invalid_spec` before any mesh work;
//! * an S-parameter goal (`goal = {"s_param": [i, j]}`, Epic #835 Phase 4)
//!   refines the two-port box for the off-diagonal `S21`, reports each
//!   level's `S21` and estimator, selects one adaptation frequency of an
//!   output sweep, and leaves the final sweep the ordinary one;
//! * a hybrid wave port (Epic #835 Phase 5, issue #1898) reaches the loop,
//!   which refines the tets behind its face from the port's own `β` /
//!   `Z₀` accuracy estimates; `goal = {"z0": port}` names one and is
//!   reported as `z0`. A geometric port, a zero-thickness strip sheet and
//!   a `z0` goal on a port without a line impedance are `invalid_spec`
//!   once the mesh is read;
//! * `geode check` reports the worst-case resources and initial kh / PPW
//!   without solving;
//! * with `--outdir`, an adaptive run's field `.vtu` (`E_*.vtu` driven,
//!   `E_mode_*.vtu` eigen) carries the final level's per-tet `eta` cell
//!   array (one finite value per tet), and a non-adaptive run's does not;
//! * golden 3 (release tier, `--ignored`; CI runs it in the
//!   `geode-cli-release` job): an end-to-end `adaptive_mesh` run on a
//!   `geode mesh` spiral layout, whose lumped port is an interior sheet
//!   (needs Gmsh).

use std::path::{Path, PathBuf};
use std::process::Output;

use geode_core::analytic::microstrip::{ShieldedStripFace, StripMeshOpts};
use geode_core::driven::ports::{extruded_rect_waveguide_mesh, strip_line_section};

#[path = "support/msh.rs"]
mod msh;
#[path = "support/scratch.rs"]
mod scratch_support;

use scratch_support::Scratch;
use serde_json::{Value, json};

const A: f64 = 2.0;
const B_DIM: f64 = 1.0;
const LEN: f64 = 1.2;
/// Metres per mesh unit (a 2 cm × 1 cm box).
const LENGTH_UNIT_M: f64 = 1e-2;

#[path = "support/cli.rs"]
mod cli_support;
use cli_support::{f64_at, geode, json, write_spec};
#[path = "support/gmsh.rs"]
mod gmsh;
use gmsh::gmsh_or_skip;
#[path = "support/two_port_box.rs"]
mod two_port_box;

/// Write the box with a port face (`port`), PEC `walls` and `far` end.
fn write_box(dir: &Path) -> PathBuf {
    let g = extruded_rect_waveguide_mesh(6, 3, 3, A, B_DIM, LEN);
    let text = msh::write_msh_volumes(
        &g.mesh.nodes,
        &[(1, "air", &g.mesh.tets)],
        &[
            (11, "port", &g.port1_faces),
            (12, "far", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
        ],
    );
    let path = dir.join("box.msh");
    std::fs::write(&path, text).unwrap();
    path
}

fn driven_spec(mesh: &Path, adaptive: Option<Value>) -> Value {
    let mut v = json!({
        "schema_version": 1,
        "mesh": {"path": mesh, "length_unit_m": LENGTH_UNIT_M},
        "boundary_conditions": {"pec": ["walls", "far"]},
        "ports": [{"physical_group": "port", "e_hat": [0.0, 1.0, 0.0], "resistance_ohm": 50.0}],
        "frequencies": {"unit": "ghz", "values": [4.0]},
        "solver": {"mode": "direct"},
    });
    if let Some(a) = adaptive {
        v["adaptive_mesh"] = a;
    }
    v
}

fn eigen_spec(mesh: &Path, adaptive: Option<Value>) -> Value {
    let mut v = json!({
        "schema_version": 1,
        "mesh": {"path": mesh, "length_unit_m": LENGTH_UNIT_M},
        "boundary_conditions": {"pec": ["port", "walls", "far"]},
        // TE101 of the 2 × 1 × 1.2 box: k0 = π √(1/4 + 1/1.44) ≈ 3.05.
        "eigen": {"n_modes": 1, "unit": "k0", "shift": 2.8},
    });
    if let Some(a) = adaptive {
        v["adaptive_mesh"] = a;
    }
    v
}

/// Substrate `ε_r` of the microstrip fixture (FR-4-like).
const EPS_SUB: f64 = 4.4;
/// `ε_r` of the slab-loaded guide's filled half.
const EPS_SLAB: f64 = 2.2;
/// Metres per mesh unit of the strip fixtures (mm).
const MM: f64 = 1e-3;

/// The coarse `8h × 5h` shielded microstrip of `geode-core`'s
/// `tests/adapt_loop.rs` Golden 5h (`w/h = 1.91`, `ε_r = 4.4`, `h = 1`):
/// the strip `thickness` thick, extruded through two slabs of length `h`
/// into a section in `dir` (mm). Volumes `substrate` / `air`, PEC groups
/// `shield` (the box walls) and `strip`, and the two end faces as
/// `port_in` / `port_out`. With a thickness the strip is **carved out**
/// of the mesh (a tunnel whose walls are boundary faces, as a `geode mesh`
/// layout produces it); with `0` it is a zero-thickness PEC **sheet**
/// (`strip` holds interior faces).
fn write_microstrip(dir: &Path, thickness: f64) -> PathBuf {
    let mut geometry = ShieldedStripFace::microstrip(8.0, 5.0, 1.0, 1.91, EPS_SUB);
    geometry.thickness = thickness;
    let face = geometry.build(&StripMeshOpts {
        h_min: 0.4,
        h_max: 1.0,
        ratio: 1.5,
        mirror_symmetric: true,
    });
    let ex = &strip_line_section(&face, 2, 1.0).extruded;
    let (mut substrate, mut air) = (Vec::new(), Vec::new());
    for (t, &tet) in ex.mesh.tets.iter().enumerate() {
        if face.eps_r[ex.tet_source_tri[t]] > 1.0 {
            substrate.push(tet);
        } else {
            air.push(tet);
        }
    }
    let edges = face.mesh.edges();
    let (mut shield, mut strip) = (Vec::new(), Vec::new());
    for (e, &pec) in face.masks.pec_edges.iter().enumerate() {
        if !pec {
            continue;
        }
        // An edge off the box rim is the strip's (its sheet, or the rim
        // of its tunnel); the box rim itself is the shield.
        let on_rim = edges[e].iter().all(|&n| face.shield_nodes[n as usize]);
        let group = if on_rim { &mut shield } else { &mut strip };
        for slab in 0..ex.n_slabs() {
            group.extend(ex.lateral_triangles(e, slab));
        }
    }
    let text = msh::write_msh_volumes(
        &ex.mesh.nodes,
        &[(1, "substrate", &substrate), (2, "air", &air)],
        &[
            (11, "port_in", &ex.port1_faces),
            (12, "port_out", &ex.port2_faces),
            (13, "shield", &shield),
            (14, "strip", &strip),
        ],
    );
    let path = dir.join("strip.msh");
    std::fs::write(&path, text).unwrap();
    path
}

/// The slab-loaded guide (`left` filled with [`EPS_SLAB`]) in `dir`: an
/// inhomogeneous face **without** a conductor, so a hybrid port with no
/// line impedance.
fn write_slab_guide(dir: &Path) -> PathBuf {
    let g = extruded_rect_waveguide_mesh(8, 4, 4, A, B_DIM, LEN);
    let (left, right): (Vec<[u32; 4]>, Vec<[u32; 4]>) =
        g.mesh.tets.iter().partition(|t| {
            t.iter().map(|&n| g.mesh.nodes[n as usize][0]).sum::<f64>() / 4.0 < A / 2.0
        });
    let text = msh::write_msh_volumes(
        &g.mesh.nodes,
        &[(1, "left", &left), (2, "right", &right)],
        &[
            (11, "port_in", &g.port1_faces),
            (12, "port_out", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
        ],
    );
    let path = dir.join("slab.msh");
    std::fs::write(&path, text).unwrap();
    path
}

/// A two-port hybrid spec on a strip section (substrate [`EPS_SUB`], mm),
/// with `adaptive` under `adaptive_mesh` when given.
fn strip_spec(mesh: &Path, adaptive: Option<Value>) -> Value {
    let mut v = json!({
        "schema_version": 1,
        "mesh": {"path": mesh, "length_unit_m": MM},
        "materials": [{"physical_group": "substrate", "eps_r": [EPS_SUB, 0.0]}],
        "boundary_conditions": {"pec": ["shield", "strip"]},
        "wave_ports": [{"physical_group": "port_in"}, {"physical_group": "port_out"}],
        "frequencies": {"unit": "ghz", "values": [2.0]},
        "solver": {"mode": "direct"},
    });
    if let Some(a) = adaptive {
        v["adaptive_mesh"] = a;
    }
    v
}

/// `(n_free_edges, n_free_nodes, mesh_size)` of every wave port's hybrid
/// face in report `v`: the size of the port face the report was built on.
fn face_sizes(v: &Value) -> Vec<(u64, u64, f64)> {
    v["wave_ports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| {
            let h = &w["hybrid"];
            (
                h["n_free_edges"].as_u64().unwrap(),
                h["n_free_nodes"].as_u64().unwrap(),
                f64_at(&h["mesh_size"]),
            )
        })
        .collect()
}

fn run(cmd: &str, spec: &Path) -> Output {
    geode(&[cmd, spec.to_str().unwrap()])
}

/// Every number of `v`, depth-first.
fn numbers(v: &Value, out: &mut Vec<f64>) {
    match v {
        Value::Number(n) => out.push(n.as_f64().unwrap()),
        Value::Array(a) => a.iter().for_each(|x| numbers(x, out)),
        Value::Object(o) => o.values().for_each(|x| numbers(x, out)),
        _ => {}
    }
}

fn ok_report(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "geode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    json(out)
}

/// The `[re, im]` pair `v`.
fn complex(v: &Value) -> [f64; 2] {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("not a [re, im] pair: {v}"));
    [f64_at(&a[0]), f64_at(&a[1])]
}

fn invalid_spec(out: &Output) -> String {
    assert!(!out.status.success(), "expected failure");
    let v = json(out);
    assert_eq!(v["kind"], "error", "report: {v:#}");
    assert_eq!(v["error"]["code"], "invalid_spec", "report: {v:#}");
    let msg = v["error"]["message"].as_str().unwrap().to_string();
    assert!(!msg.contains("  "), "stray whitespace: {msg:?}");
    msg
}

/// Golden 2 + 3: the loop reaches `target_met`, the estimate falls, the
/// refinement never exceeds the budget, and re-solving the exported mesh
/// **without** `adaptive_mesh` reproduces the adaptive run's S to
/// round-off.
#[test]
fn driven_reaches_target_and_exported_mesh_reproduces_s() {
    let dir = Scratch::new("geode-adaptive-", "driven");
    let mesh = write_box(&dir);
    let adaptive = json!({
        "target_error": 0.9, "max_iterations": 8, "export_mesh": "final.msh",
    });
    let spec = write_spec(&dir, "spec.json", &driven_spec(&mesh, Some(adaptive)));
    let v = ok_report(&run("driven", &spec));

    let am = &v["adaptive_mesh"];
    assert_eq!(am["stop_reason"], "target_met", "report: {am:#}");
    assert_eq!(am["goal"], "energy");
    assert!(am.get("warnings").is_none(), "no warning when met: {am:#}");
    let hist = am["history"].as_array().unwrap();
    assert!(hist.len() >= 2, "target is not met on the initial mesh");
    for (i, it) in hist.iter().enumerate() {
        assert_eq!(it["level"], i);
        for k in [
            "n_tets",
            "n_dofs",
            "estimate",
            "goal_value",
            "min_dihedral_deg",
            "wall_s",
        ] {
            assert!(it[k].is_number(), "history[{i}].{k} missing: {it:#}");
        }
        // `energy`: the goal value is the relative estimate, and an
        // energy history carries no S-goal fields.
        assert_eq!(it["goal_value"], it["estimate"]);
        assert!(
            it.get("goal_value_complex").is_none() && it.get("estimator").is_none(),
            "history[{i}]: {it:#}"
        );
        let last = i + 1 == hist.len();
        assert_eq!(it["marked_fraction"].is_null(), last, "history[{i}]");
    }
    let est = |i: usize| hist[i]["estimate"].as_f64().unwrap();
    assert!(
        est(hist.len() - 1) <= 0.9,
        "target met => last estimate <= target"
    );
    assert!(est(hist.len() - 1) < est(0), "the estimate falls overall");
    assert!(
        hist.windows(2)
            .all(|w| w[1]["n_tets"].as_u64() > w[0]["n_tets"].as_u64()),
        "every level refines"
    );
    let n_tets = v["mesh"]["n_tets"].as_u64();
    assert_eq!(am["final_n_tets"].as_u64(), n_tets);
    assert_eq!(hist.last().unwrap()["n_tets"].as_u64(), n_tets);
    assert!(hist[0]["n_tets"].as_u64() < n_tets, "the mesh was refined");

    // The exported mesh, solved with no `adaptive_mesh`.
    let exported = dir.join("final.msh");
    assert!(exported.is_file(), "export_mesh wrote the mesh");
    assert_eq!(am["mesh_file"]["path"], "final.msh");
    let plain = write_spec(&dir, "plain.json", &driven_spec(&exported, None));
    let w = ok_report(&run("driven", &plain));
    assert!(w.get("adaptive_mesh").is_none());
    assert_eq!(w["mesh"]["n_tets"].as_u64(), n_tets);
    assert_eq!(w["mesh"]["sha256"], am["mesh_file"]["sha256"]);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    numbers(&v["results"], &mut a);
    numbers(&w["results"], &mut b);
    assert_eq!(a.len(), b.len());
    assert!(a.len() >= 8, "S/Z/Y entries were compared");
    let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = a
        .iter()
        .zip(&b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        worst <= 1e-12 * scale,
        "S differs by {worst:e} (scale {scale:e})"
    );

    // The same run without `export_mesh` needs no temporary directory
    // (issue #2093): this child's points at a regular file.
    let not_a_dir = dir.join("not-a-dir");
    std::fs::write(&not_a_dir, "").unwrap();
    let adaptive = json!({"target_error": 0.9, "max_iterations": 8});
    let spec = write_spec(&dir, "mem.json", &driven_spec(&mesh, Some(adaptive)));
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_geode"))
        .arg("driven")
        .arg(&spec)
        .env("TMPDIR", &not_a_dir)
        .env("TMP", &not_a_dir)
        .env("TEMP", &not_a_dir)
        .output()
        .expect("spawn geode");
    let u = ok_report(&out);
    assert!(u["adaptive_mesh"].get("mesh_file").is_none(), "{u:#}");
    assert_eq!(
        u["mesh"]["path"],
        format!("<adaptive final mesh of {}>", mesh.display())
    );
    assert_eq!(u["mesh"]["sha256"], am["mesh_file"]["sha256"]);
    assert_eq!(u["mesh"]["n_tets"].as_u64(), n_tets);
    let mut c = Vec::new();
    numbers(&u["results"], &mut c);
    assert_eq!(a.len(), c.len());
    let worst = a
        .iter()
        .zip(&c)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        worst <= 1e-12 * scale,
        "unexported S differs by {worst:e} (scale {scale:e})"
    );
}

#[test]
fn driven_budget_stops_warn_and_name_the_reason() {
    let dir = Scratch::new("geode-adaptive-", "budget");
    let mesh = write_box(&dir);
    let budget = |a: Value| {
        let spec = write_spec(&dir, "b.json", &driven_spec(&mesh, Some(a)));
        ok_report(&run("driven", &spec))["adaptive_mesh"].clone()
    };

    let am = budget(json!({"target_error": 0.01, "max_iterations": 2}));
    assert_eq!(am["stop_reason"], "max_iterations");
    assert_eq!(am["history"].as_array().unwrap().len(), 2);
    assert!(
        am["warnings"][0]
            .as_str()
            .unwrap()
            .contains("max_iterations")
    );

    // 525 DOFs on the initial mesh; the second refinement does not fit.
    let am = budget(json!({"target_error": 0.01, "max_iterations": 10, "max_dofs": 600}));
    assert_eq!(am["stop_reason"], "max_dofs");
    assert!(am["warnings"][0].as_str().unwrap().contains("max_dofs"));
    for it in am["history"].as_array().unwrap() {
        assert!(
            it["n_dofs"].as_u64().unwrap() <= 600,
            "budget exceeded: {it:#}"
        );
    }
}

#[test]
fn eigen_tracks_the_mode_and_reports_the_eigenfrequency() {
    let dir = Scratch::new("geode-adaptive-", "eigen");
    let mesh = write_box(&dir);
    let adaptive = json!({
        "target_error": 0.01, "max_iterations": 3, "goal": "eigenfrequency",
    });
    let spec = write_spec(&dir, "e.json", &eigen_spec(&mesh, Some(adaptive)));
    let v = ok_report(&run("eigen", &spec));
    let am = &v["adaptive_mesh"];
    assert_eq!(am["goal"], "eigenfrequency");
    assert_eq!(am["stop_reason"], "max_iterations");
    assert!(!am["warnings"].as_array().unwrap().is_empty());
    // TE101 of the 2 × 1 × 1.2 cm box: f = c/2 √(1/2² + 1/1.2²) ≈ 14.58 GHz.
    let f_exact = 299_792_458.0 / 2.0 * (0.25_f64 + 1.0 / 1.44).sqrt() / LENGTH_UNIT_M;
    let f_mode = v["modes"][0]["frequency_hz"].as_f64().unwrap();
    assert!(
        (f_mode / f_exact - 1.0).abs() < 0.02,
        "{f_mode} vs {f_exact}"
    );
    let hist = am["history"].as_array().unwrap();
    let f_last = hist.last().unwrap()["goal_value"].as_f64().unwrap();
    // `goal_value` is the tracked eigenfrequency of the final level, i.e.
    // the reported mode (same mesh, same pencil).
    assert!((f_last / f_mode - 1.0).abs() < 1e-9, "{f_last} vs {f_mode}");
    // An eigenfrequency history carries no S-goal fields either.
    for it in hist {
        assert!(
            it.get("goal_value_complex").is_none() && it.get("estimator").is_none(),
            "{it:#}"
        );
    }
    assert!(
        hist[0]["estimate"].as_f64() > hist.last().unwrap()["estimate"].as_f64(),
        "the estimate falls"
    );
}

/// Epic #835 Phase 4: `goal = {"s_param": [1, 0]}` refines the two-port
/// box for the off-diagonal `S21`. The report names the goal after the
/// core, every level carries the linear magnitude and the complex pair of
/// its `S21` and the estimator that ranked its tets (`dwr-p2`), and the
/// last level's `S21` is the sweep's on the same (final) mesh.
#[test]
fn driven_s_param_goal_refines_for_the_off_diagonal_s() {
    let dir = Scratch::new("geode-adaptive-", "s-param");
    let mesh = two_port_box::write(&dir);
    let adaptive = json!({"target_error": 0.01, "max_iterations": 3, "goal": {"s_param": [1, 0]}});
    let spec = write_spec(
        &dir,
        "spec.json",
        &two_port_box::spec(
            &mesh,
            json!({"unit": "ghz", "values": [4.0]}),
            Some(adaptive),
        ),
    );
    let v = ok_report(&run("driven", &spec));

    let am = &v["adaptive_mesh"];
    assert_eq!(am["goal"], "s21", "report: {am:#}");
    let hist = am["history"].as_array().unwrap();
    assert_eq!(
        hist.len(),
        3,
        "an unmet target stops at max_iterations: {am:#}"
    );
    assert_eq!(am["stop_reason"], "max_iterations");
    for (i, it) in hist.iter().enumerate() {
        assert_eq!(it["estimator"], "dwr-p2", "history[{i}]: {it:#}");
        let [re, im] = complex(&it["goal_value_complex"]);
        let mag = f64_at(&it["goal_value"]);
        assert!(
            re.is_finite() && im.is_finite() && mag > 0.0,
            "history[{i}]: {it:#}"
        );
        assert!(
            ((re * re + im * im).sqrt() - mag).abs() <= 1e-12 * mag,
            "history[{i}]: |{re} {im}i| vs goal_value {mag}"
        );
        // The energy estimate still rides along, and it is what the loop
        // stops on.
        assert!(f64_at(&it["estimate"]) > 0.01, "history[{i}]: {it:#}");
        let last = i + 1 == hist.len();
        assert_eq!(it["marked_fraction"].is_null(), last, "history[{i}]");
    }
    assert!(
        hist.windows(2)
            .all(|w| w[1]["n_tets"].as_u64() > w[0]["n_tets"].as_u64()),
        "every level refines: {am:#}"
    );
    let n_tets = v["mesh"]["n_tets"].as_u64();
    assert_eq!(hist.last().unwrap()["n_tets"].as_u64(), n_tets);
    assert!(hist[0]["n_tets"].as_u64() < n_tets, "refined at least once");

    // The last level is solved on the final mesh, so its S21 is the one
    // the sweep reports, both components.
    let last = complex(&hist.last().unwrap()["goal_value_complex"]);
    let s21 = complex(&v["results"][0]["s"][1][0]);
    for (a, b) in last.into_iter().zip(s21) {
        assert!(
            (a - b).abs() <= 1e-9,
            "last level S21 {last:?} vs the sweep's {s21:?}"
        );
    }
}

/// The adaptation operators carry the bulk conduction loss the final sweep
/// applies (`materials[].conductivity_s_m`): on a conducting two-port box
/// the last history `S21` (both components) is the sweep's `S21`, already
/// on the initial mesh (`max_iterations = 1`), where leaving the loss out
/// of the adaptation differs from the sweep by O(0.4).
#[test]
fn driven_s_param_goal_includes_bulk_conductivity() {
    let dir = Scratch::new("geode-adaptive-", "s-param-sigma");
    let mesh = two_port_box::write(&dir);
    let adaptive = json!({"target_error": 0.01, "max_iterations": 1, "goal": {"s_param": [1, 0]}});
    let mut s = two_port_box::spec(
        &mesh,
        json!({"unit": "ghz", "values": [4.0]}),
        Some(adaptive),
    );
    s["materials"] = json!([
        {"physical_group": "air", "eps_r": [1.0, 0.0], "conductivity_s_m": 1.0}
    ]);
    let spec = write_spec(&dir, "spec.json", &s);
    let v = ok_report(&run("driven", &spec));

    let hist = v["adaptive_mesh"]["history"].as_array().unwrap();
    let last = complex(&hist.last().unwrap()["goal_value_complex"]);
    let s21 = complex(&v["results"][0]["s"][1][0]);
    for (a, b) in last.into_iter().zip(s21) {
        assert!(
            (a - b).abs() <= 1e-9,
            "last level S21 {last:?} vs the conducting sweep's {s21:?}"
        );
    }
}

/// Epic #835 Phase 4: an S goal selects one adaptation frequency of a
/// multi-point output sweep through `adapt_frequencies`. At that frequency
/// the last level's `S21` is the sweep's `results[k].s[1][0]`, both
/// components. The sweep is the ordinary per-port one with the spec's
/// excitations (not the adaptation's, which drives the input port alone):
/// a plain solve of the exported mesh reproduces its S-matrix at every
/// frequency.
#[test]
fn driven_s_param_goal_selects_one_frequency_of_a_sweep() {
    let dir = Scratch::new("geode-adaptive-", "s-param-sweep");
    let mesh = two_port_box::write(&dir);
    let adaptive = json!({
        "target_error": 0.01,
        "max_iterations": 2,
        "export_mesh": "final.msh",
        "goal": {"s_param": [1, 0]},
        "adapt_frequencies": {"unit": "ghz", "values": [4.0]},
    });
    let frequencies = json!({"unit": "ghz", "values": [3.0, 4.0, 5.0]});
    let mut s = two_port_box::spec(&mesh, frequencies.clone(), Some(adaptive));
    // Neither port keeps the default excitation: the adaptation zeroes
    // every port but the goal's input, the final sweep keeps them all.
    s["ports"][0]["v_inc"] = json!([0.0, 2.0]);
    s["ports"][1]["v_inc"] = json!([3.0, 0.0]);
    let spec = write_spec(&dir, "spec.json", &s);
    let v = ok_report(&run("driven", &spec));

    // The output sweep is the whole `frequencies` list.
    let results = v["results"].as_array().unwrap();
    assert_eq!(results.len(), 3, "{:#}", v["results"]);
    let k = results
        .iter()
        .position(|r| (f64_at(&r["frequency_hz"]) / 4.0e9 - 1.0).abs() < 1e-12)
        .expect("the adaptation frequency is swept");
    let hist = v["adaptive_mesh"]["history"].as_array().unwrap();
    assert_eq!(hist.len(), 2, "{:#}", v["adaptive_mesh"]);
    for it in hist {
        assert_eq!(it["estimator"], "dwr-p2", "{it:#}");
    }
    let last = complex(&hist.last().unwrap()["goal_value_complex"]);
    let s21 = complex(&results[k]["s"][1][0]);
    for (a, b) in last.into_iter().zip(s21) {
        assert!(
            (a - b).abs() <= 1e-9,
            "last level S21 {last:?} vs results[{k}].s[1][0] {s21:?}"
        );
    }

    // A plain solve of the exported mesh reproduces the S-matrix of every
    // frequency.
    let exported = dir.join("final.msh");
    let plain = write_spec(
        &dir,
        "plain.json",
        &two_port_box::spec(&exported, frequencies, None),
    );
    let w = ok_report(&run("driven", &plain));
    assert!(w.get("adaptive_mesh").is_none());
    assert_eq!(
        w["mesh"]["sha256"],
        v["adaptive_mesh"]["mesh_file"]["sha256"]
    );
    let other = w["results"].as_array().unwrap();
    assert_eq!(other.len(), results.len());
    let mut scale = 0.0_f64;
    for (a, b) in results.iter().zip(other) {
        for row in 0..2 {
            for col in 0..2 {
                let (x, y) = (complex(&a["s"][row][col]), complex(&b["s"][row][col]));
                scale = scale.max(x[0].abs()).max(x[1].abs());
                for (p, q) in x.into_iter().zip(y) {
                    assert!(
                        (p - q).abs() <= 1e-12,
                        "S{}{} differs by {:e}",
                        row + 1,
                        col + 1,
                        (p - q).abs()
                    );
                }
            }
        }
    }
    assert!(
        scale > 0.1,
        "S entries of a useful size were compared: {scale}"
    );
}

/// Epic #835 Phase 5 (issue #1898): the CLI hands a `driven` spec's hybrid
/// wave ports to the adaptive loop. On the coarse shielded microstrip
/// (its strip carved out of the mesh) the quasi-TEM mode's `Z₀` accuracy
/// estimate is over its 1 % threshold, so the loop refines the tets
/// behind the port faces until the faces themselves grow, while the
/// volume estimate stays zero (a level's volume solve carries no port
/// termination and the spec has no volume source), and the report
/// records the `z0` goal.
#[test]
fn driven_hybrid_ports_refine_near_the_port_and_report_the_z0_goal() {
    let dir = Scratch::new("geode-adaptive-", "hybrid-z0");
    let mesh = write_microstrip(&dir, 0.25);
    // The coarse faces, without the accuracy estimate (no h/2 solves).
    let mut plain = strip_spec(&mesh, None);
    for w in plain["wave_ports"].as_array_mut().unwrap() {
        w["hybrid"] = json!({ "accuracy": false });
    }
    let before = face_sizes(&ok_report(&run(
        "check",
        &write_spec(&dir, "check.json", &plain),
    )));
    assert_eq!(before.len(), 2, "{before:?}");

    let adaptive = json!({
        "target_error": 0.1,
        "max_iterations": 3,
        "goal": {"z0": "port_in"},
    });
    let spec = write_spec(&dir, "spec.json", &strip_spec(&mesh, Some(adaptive)));
    let v = ok_report(&run("driven", &spec));

    let am = &v["adaptive_mesh"];
    assert_eq!(am["goal"], "z0", "report: {am:#}");
    for w in v["wave_ports"].as_array().unwrap() {
        assert_eq!(w["route"], "hybrid", "{w:#}");
        assert!(
            w["hybrid"]["impedance_accuracy_threshold"].is_number(),
            "the ports keep their Z₀ threshold: {w:#}"
        );
    }
    let hist = am["history"].as_array().unwrap();
    assert_eq!(
        hist.len(),
        3,
        "an unmet port accuracy runs to max_iterations: {am:#}"
    );
    assert_eq!(am["stop_reason"], "max_iterations");
    for (i, it) in hist.iter().enumerate() {
        // The goal value is the volume estimate, as for `energy`: a `z0`
        // goal's history carries no S-goal fields.
        assert_eq!(it["goal_value"], it["estimate"], "history[{i}]");
        assert!(
            it.get("goal_value_complex").is_none() && it.get("estimator").is_none(),
            "history[{i}]: {it:#}"
        );
        let last = i + 1 == hist.len();
        assert_eq!(it["marked_fraction"].is_null(), last, "history[{i}]");
    }
    assert!(
        hist.windows(2)
            .all(|w| w[1]["n_tets"].as_u64() > w[0]["n_tets"].as_u64()),
        "every level refines: {am:#}"
    );
    let n_tets = v["mesh"]["n_tets"].as_u64();
    assert_eq!(hist.last().unwrap()["n_tets"].as_u64(), n_tets);
    assert_eq!(am["final_n_tets"].as_u64(), n_tets);
    assert!(hist[0]["n_tets"].as_u64() < n_tets, "refined at least once");
    // Every level met the volume target; a port estimate kept the loop
    // going.
    let over: Vec<&Value> = am["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|w| {
            w.as_str()
                .is_some_and(|s| s.contains("a port-accuracy estimate is over its threshold"))
        })
        .collect();
    assert_eq!(over.len(), hist.len(), "{:#}", am["warnings"]);
    assert!(
        !am["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().is_some_and(|s| s.contains("incomplete")))
    );
    // The refinement went to the ports: both faces grew (the sweep's
    // port faces are the final mesh's).
    let after = face_sizes(&v);
    eprintln!("hybrid z0: faces {before:?} -> {after:?}");
    for k in 0..2 {
        assert!(
            after[k].0 > before[k].0 && after[k].1 > before[k].1,
            "port {k}'s face was not refined: {before:?} -> {after:?}"
        );
    }
    // The sweep ran on the final mesh and is physical: a through line of
    // two like ports transmits.
    assert_eq!(v["results"].as_array().unwrap().len(), 1);
    let s21 = complex(&v["results"][0]["s"][1][0]);
    let s21 = (s21[0] * s21[0] + s21[1] * s21[1]).sqrt();
    assert!(s21.is_finite() && (s21 - 1.0).abs() < 0.05, "|S21| = {s21}");
}

/// Epic #835 Phase 5 (issue #1898, slice 3c): `adaptive_mesh.port_grading_depth`
/// is accepted and grades the port marks along the feed (the first level
/// marks at least as many tets as depth 0, strictly more here), and the
/// port-accuracy warnings of the final-mesh sweep say what the loop did
/// ("auto-refined port …") while the same spec without `adaptive_mesh`
/// keeps the v0.8 "refine the port face" text.
#[test]
fn port_grading_depth_and_auto_refined_warnings() {
    let dir = Scratch::new("geode-adaptive-", "hybrid-grading");
    let mesh = write_microstrip(&dir, 0.25);
    let marked_at = |depth: Option<u64>| {
        let mut a = json!({
            "target_error": 0.1, "max_iterations": 2, "goal": {"z0": "port_in"},
        });
        if let Some(d) = depth {
            a["port_grading_depth"] = json!(d);
        }
        let spec = write_spec(&dir, "g.json", &strip_spec(&mesh, Some(a)));
        let v = ok_report(&run("driven", &spec));
        let h = &v["adaptive_mesh"]["history"];
        (h[0]["marked_fraction"].as_f64().expect("level 0 marked"), v)
    };
    let (m0, v0) = marked_at(None);
    let (m2, _) = marked_at(Some(2));
    assert!(m2 > m0, "depth 2 marks more than depth 0: {m2} vs {m0}");

    // Reworded only with `adaptive_mesh` on.
    let auto: Vec<&str> = v0["warnings"]
        .as_array()
        .map(|a| a.as_slice())
        .unwrap_or_default()
        .iter()
        .filter_map(|w| w["message"].as_str())
        .filter(|m| m.contains("auto-refined port"))
        .collect();
    assert!(
        !auto.is_empty(),
        "no reworded warning: {:#}",
        v0["warnings"]
    );
    for m in &auto {
        assert!(
            m.contains(" from h=") && m.contains(" to h=") && m.contains("final "),
            "{m}"
        );
        assert!(!m.contains("refine the port face"), "{m}");
    }
    let plain = write_spec(&dir, "plain.json", &strip_spec(&mesh, None));
    let v = ok_report(&run("driven", &plain));
    let texts: Vec<&str> = v["warnings"]
        .as_array()
        .map(|a| a.as_slice())
        .unwrap_or_default()
        .iter()
        .filter_map(|w| w["message"].as_str())
        .collect();
    assert!(
        texts.iter().any(|m| m.contains("refine the port face")),
        "{texts:?}"
    );
    assert!(
        texts.iter().all(|m| !m.contains("auto-refined")),
        "{texts:?}"
    );
}

/// The `adaptive_mesh` rules that need the routed wave ports (issue
/// #1898): a geometric wave port has no port-accuracy estimate to mark
/// from, a hybrid port's conductor must be carved out of the mesh (the
/// loop classifies boundary faces only), and a `z0` goal names a hybrid
/// port with a line impedance. Each is `invalid_spec` once the mesh is
/// read; without `adaptive_mesh` the same specs load.
#[test]
fn adaptive_mesh_rejects_geometric_sheet_and_lineless_ports() {
    let dir = Scratch::new("geode-adaptive-", "hybrid-invalid");
    let base = json!({"target_error": 0.1});

    // A geometric wave port: homogeneously filled, no conductor.
    let mesh = write_box(&dir);
    let mut v = driven_spec(&mesh, Some(base.clone()));
    v["boundary_conditions"]["pec"] = json!(["walls"]);
    v["wave_ports"] = json!([{ "physical_group": "far" }]);
    let m = invalid_spec(&run("driven", &write_spec(&dir, "g.json", &v)));
    assert!(
        m.contains("`wave_ports` on the geometric route") && m.contains("`far`"),
        "{m}"
    );

    // A zero-thickness strip sheet: the loop neither eliminates the sheet
    // in its level solves nor sees the conductor it makes on the face.
    let sheet = write_microstrip(&dir, 0.0);
    let spec = write_spec(&dir, "s.json", &strip_spec(&sheet, Some(base.clone())));
    let m = invalid_spec(&run("driven", &spec));
    assert!(
        m.contains("zero-thickness PEC sheet") && m.contains("`port_in`"),
        "{m}"
    );
    // Without `adaptive_mesh` it is the ordinary hybrid path.
    let mut plain = strip_spec(&sheet, None);
    for w in plain["wave_ports"].as_array_mut().unwrap() {
        w["hybrid"] = json!({ "accuracy": false });
    }
    let v = ok_report(&run("check", &write_spec(&dir, "p.json", &plain)));
    for w in v["wave_ports"].as_array().unwrap() {
        assert_eq!(w["route"], "hybrid", "{w:#}");
        assert_eq!(w["hybrid"]["conductors"].as_array().unwrap().len(), 1);
    }

    // `z0` on a hybrid port without a conductor: no line impedance.
    let slab = write_slab_guide(&dir);
    let mut v = strip_spec(
        &slab,
        Some(json!({
            "target_error": 0.1, "goal": {"z0": "port_in"},
        })),
    );
    v["mesh"]["length_unit_m"] = json!(LENGTH_UNIT_M);
    v["materials"] = json!([{ "physical_group": "left", "eps_r": [EPS_SLAB, 0.0] }]);
    v["boundary_conditions"]["pec"] = json!(["walls"]);
    v["frequencies"] = json!({"unit": "k0", "values": [1.6]});
    let m = invalid_spec(&run("driven", &write_spec(&dir, "z.json", &v)));
    assert!(
        m.contains("`z0`") && m.contains("`port_in`") && m.contains("without a floating conductor"),
        "{m}"
    );
}

/// `invalid_spec` cases, all rejected before the mesh is read.
#[test]
fn adaptive_mesh_misuse_is_invalid_spec() {
    let dir = Scratch::new("geode-adaptive-", "invalid");
    let mesh = write_box(&dir);
    let driven = |a: Value| {
        let p = write_spec(&dir, "d.json", &driven_spec(&mesh, Some(a)));
        invalid_spec(&run("driven", &p))
    };
    let base = || json!({"target_error": 0.1});

    // The `z0` goal names a `wave_ports` entry (Epic #835 Phase 5): not a
    // lumped port, and not on an `eigen` spec.
    let mut a = base();
    a["goal"] = json!({"z0": "port"});
    let m = driven(a);
    assert!(m.contains("`z0`") && m.contains("`wave_ports`"), "{m}");
    let mut e = eigen_spec(&mesh, Some(base()));
    e["adaptive_mesh"]["goal"] = json!({"z0": "port"});
    let m = invalid_spec(&run("eigen", &write_spec(&dir, "e.json", &e)));
    assert!(
        m.contains("`z0`") && m.contains("`driven`") && m.contains("`eigen`"),
        "{m}"
    );

    // The S-parameter goal (Epic #835 Phase 4) on a spec that cannot
    // deliver it. Every case is rejected before the mesh is read, so the
    // mesh path is bogus.
    let bogus = dir.join("does-not-exist.msh");
    let port = |group: &str| json!({"physical_group": group, "e_hat": [0.0, 1.0, 0.0], "resistance_ohm": 50.0});
    // `n_ports` lumped ports on the single-port driven spec, refined for
    // `s_param: [1, 0]`.
    let s_goal = |n_ports: usize| {
        let mut v = driven_spec(
            &bogus,
            Some(json!({"target_error": 0.1, "goal": {"s_param": [1, 0]}})),
        );
        v["ports"] = Value::Array([port("port"), port("far")][..n_ports].to_vec());
        v
    };

    // A non-driven analysis.
    let e = eigen_spec(
        &bogus,
        Some(json!({"target_error": 0.1, "goal": {"s_param": [0, 0]}})),
    );
    let m = invalid_spec(&run("eigen", &write_spec(&dir, "e.json", &e)));
    assert!(
        m.contains("s_param") && m.contains("`driven`") && m.contains("`eigen`"),
        "{m}"
    );
    // An index outside the lumped-port array.
    let m = invalid_spec(&run("driven", &write_spec(&dir, "d.json", &s_goal(1))));
    assert!(
        m.contains("s_param")
            && m.contains("[1, 0]")
            && m.contains("`ports`")
            && m.contains("number of lumped ports (1)"),
        "{m}"
    );
    let m = invalid_spec(&run("driven", &write_spec(&dir, "d.json", &s_goal(0))));
    assert!(m.contains("number of lumped ports (0)"), "{m}");
    // Several effective adaptation frequencies: the output sweep (a
    // `start` / `stop` / `count` one here) without `adapt_frequencies` ...
    let mut v = s_goal(2);
    v["frequencies"] = json!({"unit": "ghz", "start": 3.0, "stop": 5.0, "count": 3});
    let m = invalid_spec(&run("driven", &write_spec(&dir, "d.json", &v)));
    assert!(m.contains("adapt_frequencies"), "{m}");
    // ... and a multi-point `adapt_frequencies`.
    v["adaptive_mesh"]["adapt_frequencies"] = json!({"unit": "ghz", "values": [4.0, 5.0]});
    let m = invalid_spec(&run("driven", &write_spec(&dir, "d.json", &v)));
    assert!(m.contains("adapt_frequencies"), "{m}");
    let mut a = base();
    a["goal"] = json!("eigenfrequency");
    assert!(driven(a).contains("eigenfrequency"));
    for theta in [0.0, 1.5, -0.1] {
        let mut a = base();
        a["marking_fraction"] = json!(theta);
        assert!(driven(a).contains("marking_fraction"), "theta {theta}");
    }
    let mut a = base();
    a["max_iterations"] = json!(0);
    assert!(driven(a).contains("max_iterations"));
    let mut a = base();
    a["max_dofs"] = json!(0);
    assert!(driven(a).contains("max_dofs"));
    let mut a = base();
    a["target_error"] = json!(-1.0);
    assert!(driven(a).contains("target_error"));
    // Unknown goal / key: rejected by the parser (`deny_unknown_fields`).
    for (key, val) in [("goal", json!("nonsense")), ("frobnicate", json!(1))] {
        let mut a = base();
        a[key] = val;
        let p = write_spec(&dir, "d.json", &driven_spec(&mesh, Some(a)));
        let out = run("driven", &p);
        assert!(!out.status.success());
        let v = json(&out);
        assert_eq!(v["error"]["code"], "spec_parse", "{key}: {v:#}");
    }

    // The wrong analysis, named, with the mesh never read (path is bogus).
    let bogus = dir.join("does-not-exist.msh");
    for (cmd, section) in [
        (
            "capacitance",
            json!({"capacitance": {"terminals": ["port"], "ground": ["walls"]}}),
        ),
        (
            "inductance",
            json!({"inductance": {"paths": [{"name": "p", "conductor": "air", "source": "port", "sink": "far"}]}}),
        ),
        ("extract", json!({"extract": {}})),
    ] {
        let mut v = json!({
            "schema_version": 1,
            "mesh": {"path": bogus, "length_unit_m": LENGTH_UNIT_M},
            "adaptive_mesh": {"target_error": 0.1},
        });
        for (k, x) in section.as_object().unwrap() {
            v[k] = x.clone();
        }
        let p = write_spec(&dir, "w.json", &v);
        let m = invalid_spec(&run(cmd, &p));
        assert!(
            m.contains(&format!("`{cmd}`")) && m.contains("adaptive_mesh"),
            "{m}"
        );
    }

    // Eigen-only / driven-only keys on the wrong analysis.
    let mut v = eigen_spec(&mesh, Some(json!({"target_error": 0.1})));
    v["adaptive_mesh"]["adapt_frequencies"] = json!({"unit": "ghz", "values": [4.0]});
    let m = invalid_spec(&run("eigen", &write_spec(&dir, "e.json", &v)));
    assert!(m.contains("adapt_frequencies"), "{m}");
    // The grading depth of a hybrid port's marks (issue #1964): rejected
    // by every subcommand that validates the spec, mesh never read.
    let mut v = eigen_spec(&bogus, Some(base()));
    v["adaptive_mesh"]["port_grading_depth"] = json!(4);
    for cmd in ["eigen", "check"] {
        let m = invalid_spec(&run(cmd, &write_spec(&dir, "e.json", &v)));
        assert!(
            m.contains("adaptive_mesh.port_grading_depth") && m.contains("`driven`"),
            "{cmd}: {m}"
        );
    }

    // Unsupported features are rejected rather than silently ignored.
    let mut v = driven_spec(&mesh, Some(base()));
    v["absorbing_regions"] = json!([{"physical_group": "air", "thickness": 1.0, "sigma_0": 1.0}]);
    let m = invalid_spec(&run("driven", &write_spec(&dir, "u.json", &v)));
    assert!(m.contains("absorbing_regions"), "{m}");
}

/// `adaptive_mesh.port_grading_depth` off its documented scope (issue
/// #1964). The analysis half of "read only by a `driven` spec with a
/// hybrid `wave_ports` entry" is enforced like `adapt_frequencies` (a
/// non-zero depth on an `eigen` spec is `invalid_spec`, in
/// `adaptive_mesh_misuse_is_invalid_spec`) and `0` is still accepted on
/// an `eigen` spec. The hybrid-port half is not checked before the mesh is read
/// (a port's route is known once the mesh is), so on a `driven` spec
/// without a hybrid port a non-zero depth validates and has no effect:
/// the loop grades port marks only and this spec has none, so its
/// refinement history is that of the same spec without the key.
#[test]
fn port_grading_depth_is_inert_without_a_hybrid_port() {
    let dir = Scratch::new("geode-adaptive-", "grading-scope");
    let mesh = write_box(&dir);

    let mut e = eigen_spec(&mesh, Some(json!({"target_error": 0.1})));
    e["adaptive_mesh"]["port_grading_depth"] = json!(0);
    let v = ok_report(&run("check", &write_spec(&dir, "e.json", &e)));
    assert_eq!(v["kind"], "check");

    let base = json!({"target_error": 0.01, "max_iterations": 2});
    let history = |depth: Option<u64>| {
        let mut a = base.clone();
        if let Some(d) = depth {
            a["port_grading_depth"] = json!(d);
        }
        let spec = write_spec(&dir, "d.json", &driven_spec(&mesh, Some(a)));
        ok_report(&run("driven", &spec))["adaptive_mesh"].clone()
    };
    let (plain, graded) = (history(None), history(Some(4)));
    assert_eq!(plain["stop_reason"], "max_iterations", "{plain:#}");
    let levels = plain["history"].as_array().unwrap().as_slice();
    let graded_levels = graded["history"].as_array().unwrap().as_slice();
    assert_eq!(levels.len(), 2, "{plain:#}");
    assert_eq!(graded_levels.len(), levels.len(), "{graded:#}");
    for (p, g) in levels.iter().zip(graded_levels) {
        // The mesh, the marking and the mesh quality: exact. The solves'
        // floats: to round-off. Only `wall_s`, a timing, may differ.
        for k in [
            "level",
            "n_tets",
            "n_dofs",
            "marked_fraction",
            "min_dihedral_deg",
            "pre_asymptotic",
        ] {
            assert_eq!(g[k], p[k], "{k}: {g:#}");
        }
        for k in ["estimate", "goal_value"] {
            let (x, y) = (f64_at(&p[k]), f64_at(&g[k]));
            assert!(
                (x - y).abs() <= 1e-12 * x.abs().max(y.abs()),
                "{k}: {x:e} vs {y:e}"
            );
        }
    }
}

/// Golden 4: `geode check` never solves or refines; it reports the
/// worst-case resources at `max_dofs` and the initial kh / PPW.
#[test]
fn check_reports_worst_case_resources_without_solving() {
    let dir = Scratch::new("geode-adaptive-", "check");
    let mesh = write_box(&dir);
    let max_dofs = 100_000;
    let adaptive = json!({"target_error": 0.01, "max_dofs": max_dofs});
    let spec = write_spec(&dir, "c.json", &driven_spec(&mesh, Some(adaptive)));
    let v = ok_report(&run("check", &spec));
    assert_eq!(v["kind"], "check");
    assert!(v.get("results").is_none(), "check never solves");
    let am = &v["adaptive_mesh"];
    let n_dofs = v["mesh"]["n_edges"].as_f64().unwrap();
    assert_eq!(am["max_dofs"], max_dofs);
    assert_eq!(am["initial_n_dofs"].as_f64().unwrap(), n_dofs);
    assert_eq!(am["initial_over_budget"], false);
    let scale = max_dofs as f64 / n_dofs;
    assert!((am["scale_to_max_dofs"].as_f64().unwrap() / scale - 1.0).abs() < 1e-12);
    // nnz scales with the DOF count; so does the (linear-in-nnz) memory.
    let (r0, r1) = (&v["resources"], &am["resources_at_max_dofs"]);
    let nnz_ratio = r1["nnz_a"].as_f64().unwrap() / r0["nnz_a"].as_f64().unwrap();
    assert!(
        (nnz_ratio / scale - 1.0).abs() < 1e-3,
        "{nnz_ratio} vs {scale}"
    );
    let mem_ratio = r1["peak_memory_gb"].as_f64().unwrap() / r0["peak_memory_gb"].as_f64().unwrap();
    assert!(
        (mem_ratio / scale - 1.0).abs() < 1e-3,
        "{mem_ratio} vs {scale}"
    );
    // kh = k0 h_max (vacuum) at 4 GHz; h_max is the box's longest edge.
    let k0 = 2.0 * std::f64::consts::PI * 4.0e9 * LENGTH_UNIT_M / 299_792_458.0;
    let kh = am["initial_kh"].as_f64().unwrap();
    let ppw = am["initial_points_per_wavelength"].as_f64().unwrap();
    assert!((ppw * kh / (2.0 * std::f64::consts::PI) - 1.0).abs() < 1e-12);
    let h = kh / k0;
    let diag = (A * A / 36.0 + B_DIM * B_DIM / 9.0 + LEN * LEN / 9.0).sqrt();
    assert!(h > 0.1 && h <= diag * 1.5, "h_max = {h}");

    // A budget below the initial mesh is flagged.
    let tiny = json!({"target_error": 0.01, "max_dofs": 10});
    let spec = write_spec(&dir, "t.json", &driven_spec(&mesh, Some(tiny)));
    let v = ok_report(&run("check", &spec));
    assert_eq!(v["adaptive_mesh"]["initial_over_budget"], true);
}

/// The `eta` `CellData` array of a `.vtu`, if present.
fn vtu_eta(path: &Path) -> Option<Vec<f64>> {
    let text = std::fs::read_to_string(path).unwrap();
    let (_, rest) = text.split_once("<CellData>")?;
    let (cell, _) = rest.split_once("</CellData>")?;
    let (_, arr) = cell.split_once("Name=\"eta\"")?;
    let (_, body) = arr.split_once('>')?;
    let (body, _) = body.split_once("</DataArray>")?;
    Some(
        body.split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect(),
    )
}

/// `NumberOfCells` of a `.vtu`.
fn vtu_cells(path: &Path) -> usize {
    let text = std::fs::read_to_string(path).unwrap();
    let (_, rest) = text.split_once("NumberOfCells=\"").unwrap();
    rest.split_once('"').unwrap().0.parse().unwrap()
}

/// The field `.vtu` of an adaptive driven run carries one finite, non-negative
/// `eta` value per tet of the final mesh; a non-adaptive run's has none.
#[test]
fn adaptive_field_vtu_carries_the_per_tet_eta() {
    let dir = Scratch::new("geode-adaptive-", "eta");
    let mesh = write_box(&dir);
    let adaptive = json!({"target_error": 0.9, "max_iterations": 8});
    let spec = write_spec(&dir, "spec.json", &driven_spec(&mesh, Some(adaptive)));
    let out = dir.join("out");
    let r = geode(&[
        "driven",
        spec.to_str().unwrap(),
        "--outdir",
        out.to_str().unwrap(),
    ]);
    let v = ok_report(&r);
    let vtu = out.join(v["results"][0]["field_file"]["path"].as_str().unwrap());
    let eta = vtu_eta(&vtu).expect("adaptive run writes an `eta` cell array");
    assert_eq!(eta.len(), vtu_cells(&vtu));
    assert_eq!(eta.len() as u64, v["mesh"]["n_tets"].as_u64().unwrap());
    assert!(eta.iter().all(|e| e.is_finite() && *e >= 0.0));
    assert!(eta.iter().any(|e| *e > 0.0), "indicators are not all zero");

    // Non-adaptive run on the same mesh: unchanged, no cell data.
    let plain = write_spec(&dir, "plain.json", &driven_spec(&mesh, None));
    let out2 = dir.join("out_plain");
    let r = geode(&[
        "driven",
        plain.to_str().unwrap(),
        "--outdir",
        out2.to_str().unwrap(),
    ]);
    let w = ok_report(&r);
    let vtu2 = out2.join(w["results"][0]["field_file"]["path"].as_str().unwrap());
    assert!(vtu_eta(&vtu2).is_none());
    assert!(
        !std::fs::read_to_string(&vtu2)
            .unwrap()
            .contains("<CellData>")
    );
}

/// The `E_mode_*.vtu` of an adaptive eigen run likewise carries one finite,
/// non-negative `eta` value per tet of the final mesh (the worst-case
/// indicator over the tracked modes); a non-adaptive run's has none. The
/// loop refines once (`max_iterations: 2`, an unmet `target_error`), so the
/// final mesh is **not** the initial one and the indicators are pinned to
/// the final level, not level 0.
#[test]
fn adaptive_eigen_field_vtu_carries_the_per_tet_eta() {
    let dir = Scratch::new("geode-adaptive-", "eta-eigen");
    let mesh = write_box(&dir);
    let adaptive = json!({"target_error": 0.01, "max_iterations": 2});
    let spec = write_spec(&dir, "spec.json", &eigen_spec(&mesh, Some(adaptive)));
    let out = dir.join("out");
    let r = geode(&[
        "eigen",
        spec.to_str().unwrap(),
        "--outdir",
        out.to_str().unwrap(),
    ]);
    let v = ok_report(&r);
    let am = &v["adaptive_mesh"];
    assert_eq!(am["goal"], "energy");
    assert_eq!(am["stop_reason"], "max_iterations");
    let hist = am["history"].as_array().unwrap();
    assert_eq!(hist.len(), 2, "one refinement: {am:#}");
    let n0 = hist[0]["n_tets"].as_u64().unwrap();
    let n_final = am["final_n_tets"].as_u64().unwrap();
    assert!(n_final > n0, "the final mesh is refined: {n_final} vs {n0}");
    let vtu = out.join(v["modes"][0]["field_file"]["path"].as_str().unwrap());
    assert!(
        vtu.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("E_mode_")
    );
    let eta = vtu_eta(&vtu).expect("adaptive run writes an `eta` cell array");
    assert_eq!(eta.len() as u64, n_final);
    assert_eq!(eta.len(), vtu_cells(&vtu));
    assert_eq!(eta.len() as u64, v["mesh"]["n_tets"].as_u64().unwrap());
    assert!(eta.iter().all(|e| e.is_finite() && *e >= 0.0));
    assert!(eta.iter().any(|e| *e > 0.0), "indicators are not all zero");

    // Non-adaptive run on the same mesh: unchanged, no cell data.
    let plain = write_spec(&dir, "plain.json", &eigen_spec(&mesh, None));
    let out2 = dir.join("out_plain");
    let r = geode(&[
        "eigen",
        plain.to_str().unwrap(),
        "--outdir",
        out2.to_str().unwrap(),
    ]);
    let w = ok_report(&r);
    let vtu2 = out2.join(w["modes"][0]["field_file"]["path"].as_str().unwrap());
    assert!(vtu_eta(&vtu2).is_none());
    assert!(
        !std::fs::read_to_string(&vtu2)
            .unwrap()
            .contains("<CellData>")
    );
}

/// Golden 3 (release tier, `--ignored`; CI runs it in the
/// `geode-cli-release` job, which installs Gmsh and sets
/// `GEODE_REQUIRE_GMSH=1`): an end-to-end `adaptive_mesh` run on a
/// `geode mesh` layout reaches `target_met`.
///
/// The layout is the spiral inductor, whose lumped port is an interior
/// sheet (#1340). The target is 0.85, not a round 0.5, because the layout
/// converges slowly: measured in release on Gmsh 4.12.2, `eta_rel` runs
/// 1.472 → 1.178 → 1.009 → 0.899 → 0.790 → 0.685 over levels 0-5 while
/// the DOFs grow ×1.7 per level (16.5k → 212k), about `N^-0.26`. That is
/// the quasi-static field at the thin PEC shells' edges, not the port: the
/// tets touching the sheet hold 0.04 % (level 0) to 0.08 % (level 4) of
/// `Ση²`. 0.5 would need ~1M DOFs; 0.85 is met at level 4 (122k DOFs,
/// ~40 s and ~6 GB on 4 threads).
#[test]
#[ignore = "heavy in debug (~1 min in release: 5 spiral driven solves, the last at 122k DOFs); CI runs it in release with --ignored"]
fn mesh_layout_reaches_target_met() {
    if !gmsh_or_skip("mesh_layout_reaches_target_met") {
        return;
    }
    let dir = Scratch::new("geode-adaptive-", "layout");
    let layout =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/mesh/spiral_inductor.layout.json");
    let (mesh, spec) = (dir.join("spiral.msh"), dir.join("spiral.spec.json"));
    let m = geode(&[
        "mesh",
        layout.to_str().unwrap(),
        "--analysis",
        "driven",
        "--mesh-out",
        mesh.to_str().unwrap(),
        "--spec-out",
        spec.to_str().unwrap(),
    ]);
    assert!(
        m.status.success(),
        "geode mesh failed: {}",
        String::from_utf8_lossy(&m.stderr)
    );
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&spec).unwrap()).unwrap();
    v["adaptive_mesh"] = json!({"target_error": 0.85, "max_iterations": 6});
    let spec = write_spec(&dir, "adaptive.json", &v);
    let r = ok_report(&run("driven", &spec));
    let am = &r["adaptive_mesh"];
    assert_eq!(am["stop_reason"], "target_met", "report: {:#}", am);
    let hist = am["history"].as_array().expect("history[]");
    let eta: Vec<f64> = hist.iter().map(|h| f64_at(&h["estimate"])).collect();
    assert!(
        hist.len() >= 3,
        "the target was met only after refining: {eta:?}"
    );
    assert!(
        eta.windows(2).all(|w| w[1] < w[0]),
        "the estimate falls on every level: {eta:?}"
    );
}
