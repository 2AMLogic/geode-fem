//! Golden test (issue #705, Epic #702 Phase 3): `geode capacitance`
//! re-expresses the `benchmarks/electrostatic` coax oracle through the
//! real binary, on a committed tagged Gmsh mesh
//! (`reference/gmsh/coax_capacitance.geo` →
//! `crates/geode-core/tests/fixtures/coax_capacitance{_smoke,}.msh`).
//!
//! The mesh is a **triaxial** coax — PEC cylinders at `r = a = 1`,
//! `m = 1.6`, `b = 2.5` (mesh units = mm), length `L = 1`, natural
//! (zero normal flux) end caps so the 2-D field extends exactly along z —
//! with the two annuli as separate volume groups and `r = m` an interior
//! surface. Two specs share it:
//!
//! * **coax** (`capacitance_coax_*.json`): terminal `inner`, ground
//!   `outer`, vacuum, `shield` unlisted (just interior faces) — exactly
//!   the benchmark's coax (`a = 1`, `b = 2.5`):
//!   `C = 2π ε₀ L / ln(b/a)`, held to the benchmark's **≤ 1 %** bar
//!   (`benchmarks/electrostatic/results.toml`, `[oracles.coax]`).
//! * **triax** (`capacitance_triax_*.toml`, TOML on purpose): terminals
//!   `inner` + `shield`, ground `outer`, `ε_r = 2` in the inner annulus —
//!   a genuine 2×2 Maxwell matrix with an off-diagonal,
//!   `C = [[C1, −C1], [−C1, C1 + C2]]`, `C1 = 2π ε₀·2·L / ln(m/a)`,
//!   `C2 = 2π ε₀ L / ln(b/m)`, every entry within the same 1 % bar.
//!
//! Tiers:
//!
//! 1. **Smoke** (default `cargo test`, well under a second of solve in
//!    debug; 1 074 nodes): the smoke mesh already resolves the 1 % bar
//!    (coax 0.32 %, triax ≤ 0.40 % when committed), so the oracle band is
//!    asserted here too — plus CLI-vs-library parity (≤ 1e-9: the same
//!    matrix from `geode_core::assembly::electrostatic` driven directly
//!    from the named groups), the report contract, `ε_r` linearity, and
//!    `geode check` on the same spec.
//! 2. **Benchmark** (5 613 nodes): the finer mesh at the same 1 % bar
//!    (coax 0.14 %, triax ≤ 0.19 %), monotone convergence (fine error <
//!    smoke error for every entry), the flux cross-check inside 10 %, and
//!    library parity. The static scalar solve is cheap (~5 s for the whole
//!    file in debug, < 1 s release), so unlike the driven / eigen golden
//!    tests this tier is **not** `#[ignore]`d — it runs in default CI.
//!
//! Spec validation (wrong subcommand pre-mesh, rejected driven-only
//! features, shorted conductors, …) is covered at the bottom.

use std::path::{Path, PathBuf};

use geode_core::assembly::electrostatic::{
    EPS_0, Electrode, assemble_electrostatic, extract_capacitance,
};
use geode_core::assembly::electrostatic_2d::{
    assemble_electrostatic_axisymmetric, extract_capacitance_2d,
};
use geode_core::mesh::{read_tagged_tet_mesh, read_tagged_tri_mesh};

/// `benchmarks/electrostatic/results.toml` acceptance bar (coax /
/// concentric spheres): relative error `≤ 1e-2`.
const ORACLE_REL_TOL: f64 = 1e-2;
/// CLI-vs-library parity: the same operator and solves, only the CLI's
/// spec → node-set wiring and SI scaling in between.
const PARITY_REL_TOL: f64 = 1e-9;
/// Surface-flux diagonal cross-check (a piecewise-constant field fluxed
/// through the conductor triangles): a looser, slower-converging sanity
/// signal — the library's own coax band is ~8 %; the coarse smoke mesh
/// sits at ~15 %.
const FLUX_SMOKE_REL_TOL: f64 = 0.2;
const FLUX_BENCH_REL_TOL: f64 = 0.1;

const A: f64 = 1.0;
const M: f64 = 1.6;
const B: f64 = 2.5;
const LEN: f64 = 1.0;
const LENGTH_UNIT_M: f64 = 1e-3;
const EPS_INNER: f64 = 2.0;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[path = "support/cli.rs"]
mod cli_support;
#[path = "support/scratch.rs"]
mod scratch_support;
#[path = "support/static_spec.rs"]
mod static_spec;
use cli_support::geode;
use scratch_support::Scratch;

fn run_ok(sub: &str, spec: &Path) -> serde_json::Value {
    let out = geode(&[sub, spec.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "geode {sub} failed ({}):\nstderr: {}\nstdout: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    serde_json::from_slice(&out.stdout).expect("report is JSON")
}

fn c_matrix(report: &serde_json::Value) -> Vec<Vec<f64>> {
    report["c_farad"]
        .as_array()
        .expect("c_farad")
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect()
}

/// `2π ε₀ ε_r L / ln(r_out / r_in)` in farads.
fn coax_c(eps_r: f64, r_in: f64, r_out: f64) -> f64 {
    2.0 * std::f64::consts::PI * EPS_0 * eps_r * LEN * LENGTH_UNIT_M / (r_out / r_in).ln()
}

fn coax_exact() -> Vec<Vec<f64>> {
    vec![vec![coax_c(1.0, A, B)]]
}

fn triax_exact() -> Vec<Vec<f64>> {
    let c1 = coax_c(EPS_INNER, A, M);
    let c2 = coax_c(1.0, M, B);
    vec![vec![c1, -c1], vec![-c1, c1 + c2]]
}

/// Per-entry relative error vs the analytic matrix, asserted `≤ tol`.
fn assert_oracle(what: &str, got: &[Vec<f64>], want: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    assert_eq!(got.len(), want.len(), "{what}: matrix order");
    let mut rel = vec![vec![0.0; want.len()]; want.len()];
    for (i, (g_row, w_row)) in got.iter().zip(want).enumerate() {
        for (j, (g, w)) in g_row.iter().zip(w_row).enumerate() {
            let r = (g - w).abs() / w.abs();
            eprintln!("{what}: C[{i}][{j}] = {g:.6e} F vs {w:.6e} F analytic: {r:.3e}");
            assert!(r <= tol, "{what}: C[{i}][{j}] rel err {r:.3e} > {tol:.0e}");
            rel[i][j] = r;
        }
    }
    rel
}

/// Report-contract checks shared by every successful capacitance report.
fn assert_contract(report: &serde_json::Value, terminals: &[&str]) {
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["kind"], "capacitance");
    assert_eq!(report["status"], "ok");
    assert_eq!(report["solver"]["method"], "energy");
    assert_eq!(report["solver"]["inner"], "direct_lu");
    let cap = &report["capacitance"];
    assert_eq!(cap["conductor_model"], "non_driven_grounded");
    assert_eq!(cap["element"], "p1_tet");
    assert_eq!(cap["n_solves"], terminals.len());
    let names: Vec<&str> = report["terminals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(names, terminals);
    for (t, name) in cap["terminals"].as_array().unwrap().iter().zip(terminals) {
        assert_eq!(t["physical_group"], *name);
    }
    assert_eq!(cap["ground"][0]["physical_group"], "outer");
    // Free DOFs = nodes − every pinned (terminal + ground) node.
    let pinned: u64 = cap["terminals"]
        .as_array()
        .unwrap()
        .iter()
        .chain(cap["ground"].as_array().unwrap())
        .map(|c| c["n_nodes"].as_u64().unwrap())
        .sum();
    assert_eq!(cap["n_dof"], report["mesh"]["n_nodes"]);
    assert_eq!(
        cap["n_free_dof"].as_u64().unwrap(),
        cap["n_dof"].as_u64().unwrap() - pinned
    );
    // Structural: symmetric, Maxwell sign pattern, c_sigma = row sums.
    let c = c_matrix(report);
    assert_eq!(report["max_rel_asymmetry"], 0.0);
    assert_eq!(report["maxwell_sign_structure"], true);
    for (i, row) in c.iter().enumerate() {
        let sigma = report["c_sigma_farad"][i].as_f64().unwrap();
        let sum: f64 = row.iter().sum();
        assert!(
            (sigma - sum).abs() <= 1e-12 * row[i].abs(),
            "c_sigma row {i}"
        );
        for (j, v) in row.iter().enumerate() {
            assert_eq!(*v, c[j][i], "symmetric");
        }
    }
    // Every region is real (no loss in electrostatics).
    for r in report["regions"].as_array().unwrap() {
        assert_eq!(r["eps_r"][1], 0.0);
    }
}

/// The capacitance matrix computed straight from the library on the
/// spec's mesh, with the terminals / ground bound by name here (not via
/// the CLI's `problem` module), scaled to farads.
fn library_matrix(msh: &str, terminals: &[&str], eps_inner: f64) -> Vec<Vec<f64>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../geode-core/tests/fixtures")
        .join(msh);
    let tagged = read_tagged_tet_mesh(&std::fs::read(path).unwrap()).unwrap();
    let nodes_of = |name: &str| -> Vec<u32> {
        let tag = tagged.physical_group_tag(2, name).expect(name);
        let mut n: Vec<u32> = tagged
            .triangles_with_tag(tag)
            .into_iter()
            .flatten()
            .collect();
        n.sort_unstable();
        n.dedup();
        n
    };
    let inner_tag = tagged.physical_group_tag(3, "dielectric_inner").unwrap();
    let eps_r: Vec<f64> = tagged
        .tet_physical_tags
        .iter()
        .map(|&t| if t == inner_tag { eps_inner } else { 1.0 })
        .collect();
    let electrodes: Vec<Electrode> = terminals
        .iter()
        .map(|&name| Electrode {
            name: name.to_string(),
            nodes: nodes_of(name),
            voltage: 0.0,
        })
        .collect();
    let ground = nodes_of("outer");
    let rho = vec![0.0; tagged.mesh.n_tets()];
    let sys = assemble_electrostatic(&tagged.mesh, &eps_r, &rho, &electrodes, &ground).unwrap();
    let c = extract_capacitance(&sys, &tagged.mesh, &eps_r, &electrodes, &ground, &[]).unwrap();
    assert_eq!(c.names, terminals);
    c.c.iter()
        .map(|row| row.iter().map(|v| v * LENGTH_UNIT_M).collect())
        .collect()
}

fn assert_parity(got: &[Vec<f64>], lib: &[Vec<f64>]) {
    for (g_row, l_row) in got.iter().zip(lib) {
        for (g, l) in g_row.iter().zip(l_row) {
            let r = (g - l).abs() / l.abs();
            assert!(r <= PARITY_REL_TOL, "CLI {g:e} vs library {l:e}: {r:e}");
        }
    }
}

#[test]
fn coax_smoke_matches_benchmark_oracle_and_library() {
    let report = run_ok(
        "capacitance",
        &fixtures().join("capacitance_coax_smoke.json"),
    );
    assert_contract(&report, &["inner"]);
    let c = c_matrix(&report);
    assert_oracle("coax smoke", &c, &coax_exact(), ORACLE_REL_TOL);
    assert_parity(
        &c,
        &library_matrix("coax_capacitance_smoke.msh", &["inner"], 1.0),
    );
    // `inner` is on the mesh boundary (conductor interior not meshed):
    // the one-sided flux cross-check is defined, within its looser band.
    let flux = report["c_flux_diag_farad"][0].as_f64().expect("flux");
    let rel = (flux - coax_exact()[0][0]).abs() / coax_exact()[0][0];
    eprintln!("coax smoke flux cross-check: {rel:.3e}");
    assert!(rel <= FLUX_SMOKE_REL_TOL, "flux rel {rel}");
}

#[test]
fn triax_smoke_matches_analytic_2x2_and_library() {
    let report = run_ok(
        "capacitance",
        &fixtures().join("capacitance_triax_smoke.toml"),
    );
    assert_contract(&report, &["inner", "shield"]);
    let c = c_matrix(&report);
    assert_oracle("triax smoke", &c, &triax_exact(), ORACLE_REL_TOL);
    assert_parity(
        &c,
        &library_matrix(
            "coax_capacitance_smoke.msh",
            &["inner", "shield"],
            EPS_INNER,
        ),
    );
    // `inner` is one-sided (flux defined); `shield` is an interior sheet
    // with dielectric on both sides (one-sided flux undefined → null).
    assert!(report["c_flux_diag_farad"][0].is_f64());
    assert!(report["c_flux_diag_farad"][1].is_null());
    // `inner` couples only to `shield` (it is fully enclosed): its row
    // sum — its capacitance to ground — is ~0.
    let sigma0 = report["c_sigma_farad"][0].as_f64().unwrap();
    assert!(sigma0.abs() <= 1e-9 * c[0][0], "screened: {sigma0:e}");
    // Material binding by name: eps_r = 2 applied to the inner annulus.
    let regions = report["regions"].as_array().unwrap();
    let inner = regions
        .iter()
        .find(|r| r["physical_group"] == "dielectric_inner")
        .unwrap();
    assert_eq!(inner["eps_r"][0], EPS_INNER);
    assert_eq!(inner["eps_r_source"], "spec");
}

#[test]
fn eps_r_scales_capacitance_linearly() {
    // Same coax with eps_r = 2.25 on both annuli: C must scale by exactly
    // 2.25 (the operator is linear in ε) — a units / binding tripwire.
    let dir = Scratch::new("geode-capacitance-", "eps-linear");
    let spec = dir.join("coax_eps.json");
    let mut v: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("capacitance_coax_smoke.json")).unwrap(),
    )
    .unwrap();
    v["mesh"]["path"] = smoke_mesh().into();
    v["materials"] = serde_json::json!([
        {"physical_group": "dielectric_inner", "eps_r": [2.25, 0.0]},
        {"physical_group": "dielectric_outer", "eps_r": [2.25, 0.0]}
    ]);
    std::fs::write(&spec, v.to_string()).unwrap();
    let scaled = c_matrix(&run_ok("capacitance", &spec))[0][0];
    let base = c_matrix(&run_ok(
        "capacitance",
        &fixtures().join("capacitance_coax_smoke.json"),
    ))[0][0];
    let r = (scaled / base - 2.25).abs() / 2.25;
    assert!(r <= 1e-9, "eps scaling {}", scaled / base);
}

#[test]
fn check_reports_capacitance_summary_without_fabricated_estimate() {
    let spec = fixtures().join("capacitance_triax_smoke.toml");
    let check = run_ok("check", &spec);
    assert_eq!(check["kind"], "check");
    assert_eq!(check["analysis"], "capacitance");
    assert!(
        check["resources"].is_null(),
        "no H(curl)-calibrated estimate"
    );
    assert!(check["eigen"].is_null() && check["extract"].is_null());
    let run = run_ok("capacitance", &spec);
    assert_eq!(check["capacitance"], run["capacitance"]);
    let n_nodes = check["mesh"]["n_nodes"].as_u64().unwrap();
    let n_edges = check["mesh"]["n_edges"].as_u64().unwrap();
    assert_eq!(check["capacitance"]["nnz_k"], n_nodes + 2 * n_edges);
    assert!(check["ports"].as_array().unwrap().is_empty());
    assert!(check["frequencies"].as_array().unwrap().is_empty());
}

#[test]
fn benchmark_tier_holds_oracle_and_converges() {
    for (spec_smoke, spec_bench, exact) in [
        (
            "capacitance_coax_smoke.json",
            "capacitance_coax_benchmark.json",
            coax_exact(),
        ),
        (
            "capacitance_triax_smoke.toml",
            "capacitance_triax_benchmark.toml",
            triax_exact(),
        ),
    ] {
        let smoke = c_matrix(&run_ok("capacitance", &fixtures().join(spec_smoke)));
        let bench_report = run_ok("capacitance", &fixtures().join(spec_bench));
        let bench = c_matrix(&bench_report);
        let rel_smoke = assert_oracle(spec_smoke, &smoke, &exact, ORACLE_REL_TOL);
        let rel_bench = assert_oracle(spec_bench, &bench, &exact, ORACLE_REL_TOL);
        for (rs, rb) in rel_smoke.iter().flatten().zip(rel_bench.iter().flatten()) {
            assert!(rb < rs, "not converging: fine {rb:e} vs smoke {rs:e}");
        }
        let flux = bench_report["c_flux_diag_farad"][0].as_f64().unwrap();
        let rel = (flux - exact[0][0]).abs() / exact[0][0];
        eprintln!("{spec_bench} flux cross-check: {rel:.3e}");
        assert!(rel <= FLUX_BENCH_REL_TOL, "flux rel {rel}");
    }
    let bench = c_matrix(&run_ok(
        "capacitance",
        &fixtures().join("capacitance_triax_benchmark.toml"),
    ));
    assert_parity(
        &bench,
        &library_matrix("coax_capacitance.msh", &["inner", "shield"], EPS_INNER),
    );
}

// ---- validation ----------------------------------------------------------

/// [`cli_support::run_err_in`] bound to this file's scratch directory.
fn run_err(sub: &str, name: &str, spec: serde_json::Value) -> (String, String) {
    let dir = Scratch::new("geode-capacitance-", name);
    cli_support::run_err_in(&dir, sub, name, spec)
}

fn smoke_mesh() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../geode-core/tests/fixtures/coax_capacitance_smoke.msh")
        .to_str()
        .unwrap()
        .to_string()
}

/// A valid capacitance spec on the smoke mesh (or on `mesh`).
fn cap_spec(mesh: &str) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "mesh": {"path": mesh, "length_unit_m": 1e-3},
        "capacitance": {"terminals": ["inner"], "ground": ["outer"]}
    })
}

#[test]
fn wrong_subcommand_is_rejected_before_the_mesh_is_read() {
    // The mesh path does not exist: an `invalid_spec` (not `io`) proves
    // the rejection happens before the mesh is touched.
    let spec = cap_spec("does-not-exist.msh");
    for sub in ["driven", "eigen", "extract"] {
        let (code, msg) = run_err(sub, &format!("wrong-{sub}"), spec.clone());
        assert_eq!(code, "invalid_spec", "{sub}: {msg}");
        assert!(msg.contains("geode capacitance"), "{sub}: {msg}");
    }
    let driven = serde_json::json!({
        "schema_version": 1,
        "mesh": {"path": "does-not-exist.msh", "length_unit_m": 1e-3},
        "ports": [{"physical_group": "p", "e_hat": [0, 0, 1], "resistance_ohm": 50}],
        "frequencies": {"unit": "ghz", "values": [1]}
    });
    let (code, msg) = run_err("capacitance", "wrong-cap", driven);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("driven spec"), "{msg}");
}

#[test]
fn static_solve_rejects_frequency_domain_features_pre_mesh() {
    let base = cap_spec("does-not-exist.msh");
    static_spec::assert_rejects_full_wave_sections(
        &Scratch::new("geode-capacitance-", "full-wave"),
        "capacitance",
        &base,
    );
    let with = |key: &str, val: serde_json::Value| {
        let mut v = base.clone();
        v[key] = val;
        v
    };
    let cases: Vec<(&str, serde_json::Value, &str)> = vec![
        (
            "leontovich",
            with(
                "boundary_conditions",
                serde_json::json!({"leontovich": [{"physical_group": "l",
                                                     "conductivity_s_m": 5.8e7}]}),
            ),
            "Leontovich",
        ),
        (
            "silver-muller",
            with(
                "boundary_conditions",
                serde_json::json!({"silver_muller": ["s"]}),
            ),
            "Silver-Müller",
        ),
        (
            "pec",
            with("boundary_conditions", serde_json::json!({"pec": ["outer"]})),
            "capacitance.ground",
        ),
        (
            "lossy",
            with(
                "materials",
                serde_json::json!([{"physical_group": "dielectric_inner",
                                     "eps_r": [4.4, -0.08]}]),
            ),
            "Im != 0",
        ),
        (
            "eigen-too",
            with(
                "eigen",
                serde_json::json!({"n_modes": 1, "unit": "k0", "shift": 1}),
            ),
            "more than one",
        ),
        (
            "no-terminals",
            with(
                "capacitance",
                serde_json::json!({"terminals": [], "ground": ["outer"]}),
            ),
            "at least one conductor",
        ),
        (
            "no-ground",
            with("capacitance", serde_json::json!({"terminals": ["inner"]})),
            "capacitance.ground",
        ),
        (
            "terminal-is-ground",
            with(
                "capacitance",
                serde_json::json!({"terminals": ["inner"], "ground": ["inner"]}),
            ),
            "both a capacitance terminal and a capacitance ground",
        ),
        (
            "duplicate-terminal",
            with(
                "capacitance",
                serde_json::json!({"terminals": ["inner", "inner"], "ground": ["outer"]}),
            ),
            "more than one capacitance terminal",
        ),
    ];
    for (name, spec, needle) in cases {
        let (code, msg) = run_err("capacitance", name, spec);
        assert_eq!(code, "invalid_spec", "{name}: {msg}");
        assert!(msg.contains(needle), "{name}: {msg:?} lacks {needle:?}");
    }
}

#[test]
fn mesh_level_conductor_errors() {
    // `end_caps` touches both `inner` and `outer`: grounding it shorts
    // the terminal — rejected, never a silently wrong matrix.
    let mut shorted = cap_spec(&smoke_mesh());
    shorted["capacitance"]["ground"] = serde_json::json!(["outer", "end_caps"]);
    let (code, msg) = run_err("capacitance", "shorted", shorted);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("shorted") && msg.contains("`inner`"), "{msg}");

    let mut two = cap_spec(&smoke_mesh());
    two["capacitance"] = serde_json::json!({"terminals": ["inner", "end_caps"],
                                             "ground": ["outer"]});
    let (code, msg) = run_err("capacitance", "shorted-terminals", two);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("`inner` and `end_caps`"), "{msg}");

    // Unknown group names (and a volume group used as a terminal).
    let mut missing = cap_spec(&smoke_mesh());
    missing["capacitance"] = serde_json::json!({"terminals": ["nope"],
                                                 "ground": ["dielectric_outer"]});
    let (code, msg) = run_err("capacitance", "missing", missing);
    assert_eq!(code, "unresolved_physical_group", "{msg}");
    assert!(
        msg.contains("`nope` (dim 2, capacitance terminal)")
            && msg.contains("`dielectric_outer` (dim 2, capacitance ground)"),
        "{msg}"
    );
}

// ---- axisymmetric meridian capacitance (issue #1975) ---------------------

/// Serialize a tagged 2-D `(r, z)` meridian triangle mesh (dim-2 regions,
/// dim-1 boundary curves) as Gmsh MSH 4.1 ASCII (`z_gmsh = 0`).
fn write_meridian_msh(
    nodes: &[[f64; 2]],
    regions: &[(i32, &str, &[[u32; 3]])],
    curves: &[(i32, &str, &[[u32; 2]])],
) -> String {
    use std::fmt::Write as _;
    let mut s = String::from("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n");
    let _ = writeln!(s, "{}", curves.len() + regions.len());
    for (tag, name, _) in curves {
        let _ = writeln!(s, "1 {tag} \"{name}\"");
    }
    for (tag, name, _) in regions {
        let _ = writeln!(s, "2 {tag} \"{name}\"");
    }
    s.push_str("$EndPhysicalNames\n");
    let _ = writeln!(s, "$Entities\n0 {} {} 0", curves.len(), regions.len());
    for (i, (tag, _, _)) in curves.iter().enumerate() {
        let _ = writeln!(s, "{} 0 0 0 1 1 0 1 {tag} 0", i + 1);
    }
    for (i, (tag, _, _)) in regions.iter().enumerate() {
        let _ = writeln!(s, "{} 0 0 0 1 1 0 1 {tag} 0", i + 1);
    }
    s.push_str("$EndEntities\n");
    let n = nodes.len();
    let _ = writeln!(s, "$Nodes\n1 {n} 1 {n}\n2 1 0 {n}");
    for i in 1..=n {
        let _ = writeln!(s, "{i}");
    }
    for p in nodes {
        let _ = writeln!(s, "{:.17e} {:.17e} 0.0", p[0], p[1]);
    }
    let n_lines: usize = curves.iter().map(|(_, _, l)| l.len()).sum();
    let n_tris: usize = regions.iter().map(|(_, _, t)| t.len()).sum();
    let n_el = n_lines + n_tris;
    let _ = writeln!(
        s,
        "$EndNodes\n$Elements\n{} {n_el} 1 {n_el}",
        curves.len() + regions.len()
    );
    let mut id = 1;
    for (i, (_, _, lines)) in curves.iter().enumerate() {
        let _ = writeln!(s, "1 {} 1 {}", i + 1, lines.len());
        for l in *lines {
            let _ = writeln!(s, "{id} {} {}", l[0] + 1, l[1] + 1);
            id += 1;
        }
    }
    for (i, (_, _, tris)) in regions.iter().enumerate() {
        let _ = writeln!(s, "2 {} 2 {}", i + 1, tris.len());
        for t in *tris {
            let _ = writeln!(s, "{id} {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
            id += 1;
        }
    }
    s.push_str("$EndElements\n");
    s
}

/// Structured meridian mesh of a two-shell coaxial annulus `[a, m] ∪ [m, b]`
/// of axial length `len` (`z ∈ [0, len]`), with `nr_inner` + `nr_outer`
/// radial divisions and `nz` axial divisions. Tagged regions:
/// `dielectric_inner` (dim 2, tag 10), `dielectric_outer` (dim 2, tag 11).
/// Tagged boundary lines: `inner` at `r = a` (tag 1), `shield` at `r = m`
/// (tag 2), `outer` at `r = b` (tag 3), `bottom` at `z = 0` (tag 4).
fn coaxial_meridian_msh(
    a: f64,
    m: f64,
    b: f64,
    len: f64,
    nr_inner: usize,
    nr_outer: usize,
    nz: usize,
) -> String {
    let nr = nr_inner + nr_outer;
    let mut rs = Vec::with_capacity(nr + 1);
    for i in 0..=nr_inner {
        rs.push(a + (m - a) * i as f64 / nr_inner as f64);
    }
    for i in 1..=nr_outer {
        rs.push(m + (b - m) * i as f64 / nr_outer as f64);
    }
    let mut nodes = Vec::with_capacity((nr + 1) * (nz + 1));
    for j in 0..=nz {
        let z = len * j as f64 / nz as f64;
        for &r in &rs {
            nodes.push([r, z]);
        }
    }
    let id = |i: usize, j: usize| (j * (nr + 1) + i) as u32;
    let mut inner_tris = Vec::with_capacity(2 * nr_inner * nz);
    let mut outer_tris = Vec::with_capacity(2 * nr_outer * nz);
    for j in 0..nz {
        for i in 0..nr {
            let t0 = [id(i, j), id(i + 1, j), id(i + 1, j + 1)];
            let t1 = [id(i, j), id(i + 1, j + 1), id(i, j + 1)];
            if i < nr_inner {
                inner_tris.push(t0);
                inner_tris.push(t1);
            } else {
                outer_tris.push(t0);
                outer_tris.push(t1);
            }
        }
    }
    let col_lines =
        |col: usize| -> Vec<[u32; 2]> { (0..nz).map(|j| [id(col, j), id(col, j + 1)]).collect() };
    let inner_lines = col_lines(0);
    let shield_lines = col_lines(nr_inner);
    let outer_lines = col_lines(nr);
    let bottom_lines: Vec<[u32; 2]> = (0..nr).map(|i| [id(i, 0), id(i + 1, 0)]).collect();
    write_meridian_msh(
        &nodes,
        &[
            (10, "dielectric_inner", &inner_tris),
            (11, "dielectric_outer", &outer_tris),
        ],
        &[
            (1, "inner", &inner_lines),
            (2, "shield", &shield_lines),
            (3, "outer", &outer_lines),
            (4, "bottom", &bottom_lines),
        ],
    )
}

#[test]
fn axisymmetric_coax_matches_analytic_and_is_unit_invariant() {
    // Coaxial annulus: a = 1 mm, m = 1.6 mm, b = 2.5 mm, L = 1 mm, eps_r = 2.25.
    // Meridian mesh resolution: nr = 32 (16 inner + 16 outer) x nz = 4 (256 P1
    // triangles). Numerical tolerance: 1e-3 relative error against
    // C = 2 pi eps_0 eps_r L / ln(b / a).
    let dir = Scratch::new("geode-capacitance-", "axi-coax");
    let eps_r = 2.25;
    let exact = coax_c(eps_r, A, B);
    let axi_rel_tol = 1e-3;

    let mut results_f = Vec::new();
    for (tag, unit_m, coord_scale) in [
        ("metres", 1.0_f64, LENGTH_UNIT_M),
        ("millimetres", LENGTH_UNIT_M, 1.0_f64),
        ("micrometres", 1e-6_f64, 1e3_f64),
    ] {
        let msh_path = dir.join(format!("coax_{tag}.msh"));
        let msh = coaxial_meridian_msh(
            A * coord_scale,
            M * coord_scale,
            B * coord_scale,
            LEN * coord_scale,
            16,
            16,
            4,
        );
        std::fs::write(&msh_path, msh).unwrap();

        let spec_path = dir.join(format!("coax_{tag}.json"));
        let spec = serde_json::json!({
            "schema_version": 1,
            "mesh": {
                "path": msh_path.file_name().unwrap().to_str().unwrap(),
                "length_unit_m": unit_m,
                "geometry": "axisymmetric"
            },
            "materials": [
                {"physical_group": "dielectric_inner", "eps_r": [eps_r, 0.0]},
                {"physical_group": "dielectric_outer", "eps_r": [eps_r, 0.0]}
            ],
            "capacitance": {
                "terminals": ["inner"],
                "ground": ["outer"]
            }
        });
        std::fs::write(&spec_path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();

        let report = run_ok("capacitance", &spec_path);
        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["kind"], "capacitance");
        assert_eq!(report["status"], "ok");
        assert_eq!(report["mesh"]["geometry"], "axisymmetric");
        assert_eq!(report["mesh"]["n_tets"], 0);
        assert_eq!(report["mesh"]["n_triangles"], 256);
        assert_eq!(report["capacitance"]["element"], "p1_tri_axisymmetric");
        assert_eq!(report["capacitance"]["terminals"][0]["n_lines"], 4);
        assert_eq!(report["capacitance"]["ground"][0]["n_lines"], 4);
        assert!(report["c_flux_diag_farad"][0].is_null());

        let c = c_matrix(&report);
        assert_oracle(
            &format!("axi coax ({tag})"),
            &c,
            &[vec![exact]],
            axi_rel_tol,
        );
        results_f.push((tag, c[0][0]));

        // `geode check` reports the same capacitance settings summary.
        let check = run_ok("check", &spec_path);
        assert_eq!(check["analysis"], "capacitance");
        assert_eq!(check["mesh"]["geometry"], "axisymmetric");
        assert_eq!(check["capacitance"], report["capacitance"]);
        assert!(check["resources"].is_null());
    }

    // Coordinates in metres, millimetres and micrometres must produce the same
    // capacitance in farads to round-off.
    let c_m = results_f[0].1;
    for &(tag, c_val) in &results_f[1..] {
        let rel = (c_val - c_m).abs() / c_m;
        assert!(
            rel < 1e-12,
            "unit conversion mismatch ({tag} vs metres): {c_val:.12e} vs {c_m:.12e} (rel {rel:.3e})"
        );
    }
}

#[test]
fn axisymmetric_triax_resolves_multi_region_materials_and_lines() {
    let dir = Scratch::new("geode-capacitance-", "axi-triax");
    let msh_path = dir.join("triax.msh");
    let msh = coaxial_meridian_msh(A, M, B, LEN, 16, 16, 4);
    std::fs::write(&msh_path, msh).unwrap();

    let spec_path = dir.join("triax.json");
    let spec = serde_json::json!({
        "schema_version": 1,
        "mesh": {
            "path": "triax.msh",
            "length_unit_m": LENGTH_UNIT_M,
            "geometry": "axisymmetric"
        },
        "materials": [
            {"physical_group": "dielectric_inner", "eps_r": [EPS_INNER, 0.0]}
        ],
        "capacitance": {
            "terminals": ["inner", "shield"],
            "ground": ["outer"]
        }
    });
    std::fs::write(&spec_path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();

    let report = run_ok("capacitance", &spec_path);
    let c = c_matrix(&report);
    assert_oracle("axi triax", &c, &triax_exact(), 1e-3);
    assert_eq!(report["maxwell_sign_structure"], true);

    // Direct CLI-vs-library parity on the same tagged meridian mesh.
    let tagged = read_tagged_tri_mesh(&std::fs::read(&msh_path).unwrap()).unwrap();
    let inner_tag = tagged.physical_group_tag(2, "dielectric_inner").unwrap();
    let eps_r: Vec<f64> = tagged
        .tri_physical_tags
        .iter()
        .map(|&t| if t == inner_tag { EPS_INNER } else { 1.0 })
        .collect();
    let electrodes = ["inner", "shield"]
        .iter()
        .map(|&name| {
            let tag = tagged.physical_group_tag(1, name).unwrap();
            Electrode {
                name: name.to_string(),
                nodes: tagged.nodes_on_line_tag(tag),
                voltage: 0.0,
            }
        })
        .collect::<Vec<_>>();
    let outer_tag = tagged.physical_group_tag(1, "outer").unwrap();
    let ground = tagged.nodes_on_line_tag(outer_tag);
    let rho = vec![0.0; tagged.mesh.n_tris()];
    let sys = assemble_electrostatic_axisymmetric(&tagged.mesh, &eps_r, &rho, &electrodes, &ground)
        .unwrap();
    let lib_c: Vec<Vec<f64>> = extract_capacitance_2d(&sys, &electrodes, &ground)
        .unwrap()
        .c
        .iter()
        .map(|row| row.iter().map(|v| v * LENGTH_UNIT_M).collect())
        .collect();
    assert_parity(&c, &lib_c);

    let regions = report["regions"].as_array().unwrap();
    let inner = regions
        .iter()
        .find(|r| r["physical_group"] == "dielectric_inner")
        .unwrap();
    let outer = regions
        .iter()
        .find(|r| r["physical_group"] == "dielectric_outer")
        .unwrap();
    assert_eq!(inner["eps_r"][0], EPS_INNER);
    assert_eq!(inner["eps_r_source"], "spec");
    assert_eq!(inner["n_triangles"], 128);
    assert_eq!(outer["eps_r"][0], 1.0);
    assert_eq!(outer["eps_r_source"], "default_vacuum");
    assert_eq!(outer["n_triangles"], 128);
}

#[test]
fn axisymmetric_cli_rejects_multiple_physical_groups_in_either_order() {
    let dir = Scratch::new("geode-capacitance-", "axi-multi-tag");
    let msh = write_meridian_msh(
        &[
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 1.0],
            [1.0, 1.0],
        ],
        &[(
            10,
            "dielectric",
            &[[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]],
        )],
        &[
            (1, "bottom", &[[0, 1], [1, 2]]),
            (2, "top", &[[3, 4]]),
            (3, "auxiliary", &[[4, 5]]),
        ],
    )
    .replace(
        "$PhysicalNames\n4\n",
        "$PhysicalNames\n5\n2 11 \"domain\"\n",
    )
    .replace("3 0 0 0 1 1 0 1 3 0", "3 0 0 0 1 1 0 1 2 0");
    let mesh_path = dir.join("cylinder.msh");
    let spec = serde_json::json!({
        "schema_version": 1,
        "mesh": {
            "path": mesh_path.to_str().unwrap(),
            "length_unit_m": 1.0,
            "geometry": "axisymmetric"
        },
        "materials": [{"physical_group": "dielectric", "eps_r": [4.0, 0.0]}],
        "capacitance": {"terminals": ["top"], "ground": ["bottom"]}
    });
    std::fs::write(&mesh_path, &msh).unwrap();
    let spec_path = dir.join("cylinder.json");
    std::fs::write(&spec_path, serde_json::to_string(&spec).unwrap()).unwrap();
    let report = run_ok("capacitance", &spec_path);
    assert_eq!(report["capacitance"]["terminals"][0]["n_lines"], 2);
    assert_oracle(
        "unit cylinder",
        &c_matrix(&report),
        &[vec![4.0 * std::f64::consts::PI * EPS_0]],
        1e-11,
    );

    // Change only the surface or only the outer half of the top electrode.
    for (name, row, row_with_groups, entity) in [
        (
            "region-first",
            "1 0 0 0 1 1 0 1 10 0",
            "1 0 0 0 1 1 0 2 10 11 0",
            "surface entity 1",
        ),
        (
            "region-second",
            "1 0 0 0 1 1 0 1 10 0",
            "1 0 0 0 1 1 0 2 11 10 0",
            "surface entity 1",
        ),
        (
            "terminal-first",
            "3 0 0 0 1 1 0 1 2 0",
            "3 0 0 0 1 1 0 2 2 3 0",
            "curve entity 3",
        ),
        (
            "terminal-second",
            "3 0 0 0 1 1 0 1 2 0",
            "3 0 0 0 1 1 0 2 3 2 0",
            "curve entity 3",
        ),
    ] {
        std::fs::write(&mesh_path, msh.replace(row, row_with_groups)).unwrap();
        let (code, msg) = cli_support::run_err_in(&dir, "capacitance", name, spec.clone());
        assert_eq!(code, "mesh", "{name}: {msg}");
        assert!(
            msg.contains(entity) && msg.contains("multiple physical groups"),
            "{name}: {msg}"
        );
    }
}

#[test]
fn axisymmetric_cli_rejects_conductor_edges_on_the_symmetry_axis() {
    let dir = Scratch::new("geode-capacitance-", "axi-conductor-area");
    let mesh_path = dir.join("cylinder.msh");
    // The upper axis segment is disjoint from the bottom plate, so these
    // cases cannot be rejected by the shorted-conductor check.
    for (case, edges, terminal, ground, role) in [
        (
            "plate-and-axis",
            &[[4, 5], [2, 4]][..],
            "upper",
            "bottom",
            "terminal",
        ),
        ("axis-only", &[[2, 4]][..], "bottom", "upper", "ground"),
    ] {
        let msh = write_meridian_msh(
            &[[0., 0.], [1., 0.], [0., 0.5], [1., 0.5], [0., 1.], [1., 1.]],
            &[(10, "vacuum", &[[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])],
            &[(1, "bottom", &[[0, 1]]), (2, "upper", edges)],
        );
        std::fs::write(&mesh_path, msh).unwrap();
        let spec = serde_json::json!({
            "schema_version": 1,
            "mesh": {"path": mesh_path, "length_unit_m": 1.0, "geometry": "axisymmetric"},
            "capacitance": {"terminals": [terminal], "ground": [ground]}
        });
        let (code, msg) = cli_support::run_err_in(&dir, "capacitance", case, spec);
        assert_eq!(code, "invalid_spec", "{case}: {msg}");
        assert!(
            msg.contains(&format!("{role} boundary `upper`")) && msg.contains("zero revolved area"),
            "{case}: {msg}"
        );
    }
}

#[test]
fn axisymmetric_cli_rejects_invalid_radii_and_unsupported_combinations() {
    let dir = Scratch::new("geode-capacitance-", "axi-errors");

    // 1. Negative radius in meridian mesh is rejected.
    let neg_msh = dir.join("neg.msh");
    std::fs::write(&neg_msh, coaxial_meridian_msh(-0.2, 0.5, 1.0, 1.0, 2, 2, 2)).unwrap();
    let neg_spec = serde_json::json!({
        "schema_version": 1,
        "mesh": {
            "path": neg_msh.to_str().unwrap(),
            "length_unit_m": 1e-3,
            "geometry": "axisymmetric"
        },
        "capacitance": {"terminals": ["inner"], "ground": ["outer"]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "capacitance", "neg-r", neg_spec);
    assert_eq!(code, "mesh", "{msg}");
    assert!(msg.contains("negative"), "{msg}");

    // 2. Shorted boundary lines (bottom touches both inner and outer).
    let ok_msh = dir.join("ok.msh");
    std::fs::write(&ok_msh, coaxial_meridian_msh(1.0, 1.6, 2.5, 1.0, 4, 4, 2)).unwrap();
    let shorted = serde_json::json!({
        "schema_version": 1,
        "mesh": {
            "path": ok_msh.to_str().unwrap(),
            "length_unit_m": 1e-3,
            "geometry": "axisymmetric"
        },
        "capacitance": {"terminals": ["inner"], "ground": ["outer", "bottom"]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "capacitance", "shorted", shorted);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("shorted"), "{msg}");

    // 3. Unresolved dim-1 / dim-2 physical groups report expected dimensions.
    let missing = serde_json::json!({
        "schema_version": 1,
        "mesh": {
            "path": ok_msh.to_str().unwrap(),
            "length_unit_m": 1e-3,
            "geometry": "axisymmetric"
        },
        "materials": [{"physical_group": "missing_mat", "eps_r": [2.0, 0.0]}],
        "capacitance": {"terminals": ["missing_term"], "ground": ["dielectric_outer"]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "capacitance", "missing", missing);
    assert_eq!(code, "unresolved_physical_group", "{msg}");
    assert!(
        msg.contains("`missing_mat` (dim 2, material)")
            && msg.contains("`missing_term` (dim 1, capacitance terminal)")
            && msg.contains("`dielectric_outer` (dim 1, capacitance ground)"),
        "{msg}"
    );

    // 4. Unsupported analysis / features with mesh.geometry = "axisymmetric".
    let axi_driven = serde_json::json!({
        "schema_version": 1,
        "mesh": {"path": "does-not-exist.msh", "length_unit_m": 1e-3, "geometry": "axisymmetric"},
        "ports": [{"physical_group": "p", "e_hat": [0, 0, 1], "resistance_ohm": 50}],
        "frequencies": {"unit": "ghz", "values": [1]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "driven", "axi-driven", axi_driven);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("axisymmetric"), "{msg}");

    let axi_aniso = serde_json::json!({
        "schema_version": 1,
        "mesh": {"path": "does-not-exist.msh", "length_unit_m": 1e-3, "geometry": "axisymmetric"},
        "materials": [{"physical_group": "d", "eps_r_diag": {"xx": [2, 0], "yy": [2, 0], "zz": [3, 0]}}],
        "capacitance": {"terminals": ["inner"], "ground": ["outer"]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "capacitance", "axi-aniso", axi_aniso);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("eps_r_diag"), "{msg}");

    let axi_sens = serde_json::json!({
        "schema_version": 1,
        "mesh": {"path": "does-not-exist.msh", "length_unit_m": 1e-3, "geometry": "axisymmetric"},
        "capacitance": {"terminals": ["inner"], "ground": ["outer"]},
        "sensitivity": {"parameters": [{"kind": "eps_r", "physical_group": "dielectric_inner"}]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "capacitance", "axi-sens", axi_sens);
    assert_eq!(code, "invalid_spec", "{msg}");
    assert!(msg.contains("axisymmetric"), "{msg}");

    // 5. Passing a 3-D tetrahedral mesh with mesh.geometry = "axisymmetric" is rejected.
    let axi_tet = serde_json::json!({
        "schema_version": 1,
        "mesh": {"path": smoke_mesh(), "length_unit_m": 1e-3, "geometry": "axisymmetric"},
        "capacitance": {"terminals": ["inner"], "ground": ["outer"]}
    });
    let (code, msg) = cli_support::run_err_in(&dir, "capacitance", "axi-tet", axi_tet);
    assert_eq!(code, "mesh", "{msg}");
    assert!(msg.contains("unsupported gmsh element type"), "{msg}");
}
