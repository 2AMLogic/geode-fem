//! `geode driven` with **wave ports** (issue #683, Epic #680 Phase 3) on a
//! synthetic tagged rectangular waveguide, plus the mesh-dependent
//! open-boundary validation (UPML shell geometry, non-planar wave-port
//! faces).
//!
//! The fixture is geode-core's extruded `2 × 1 × 1.2` waveguide section
//! (`extruded_rect_waveguide_mesh`, 8 × 4 × 4 cells) written out as a Gmsh
//! MSH 4.1 file with named physical groups (`guide`, `port_in`,
//! `port_out`, `walls`) — the same round trip as geode-core's
//! `tests/wave_port_from_tags.rs`, which validates the projection
//! primitive itself (cutoffs vs the hand-built and analytic ones, the
//! straight-section `S₂₁ ≈ e^{−jβL}` acceptance). Here the CLI's report
//! must reproduce an in-process
//! [`geode_core::driven::ports::solve_wave_port_sweep`] over
//! [`geode_core::driven::ports::wave_port_from_faces`] ports to round-off,
//! and report the TE₁₀ cutoff consistently in `k₀` and Hz.

#[path = "support/msh.rs"]
mod msh;
#[path = "support/scratch.rs"]
mod scratch_support;
#[path = "support/touchstone.rs"]
mod touchstone_support;
use touchstone_support::sigma_max_2x2;
#[path = "support/two_port_box.rs"]
mod two_port_box;

use scratch_support::{Scratch, ScratchFile};
use std::path::PathBuf;
use std::process::Output;

use geode_core::driven::ports::{ExtrudedWaveguideMesh, extruded_rect_waveguide_mesh};

const A: f64 = 2.0;
const B_DIM: f64 = 1.0;
const LEN: f64 = 1.2;
/// Metres per mesh unit: a 2 cm × 1 cm guide (TE₁₀ cutoff ≈ 7.49 GHz).
const LENGTH_UNIT_M: f64 = 1e-2;

#[path = "support/cli.rs"]
mod cli_support;
use cli_support::{f64_at, geode};

/// Fresh scratch dir for one test, removed on drop (also on panic).
fn scratch(name: &str) -> Scratch {
    Scratch::new("geode-cli-wave-", name)
}

/// Serialize a tet mesh + named surface groups as Gmsh MSH 4.1 ASCII
/// (one volume entity `guide`, one surface entity per group).
fn write_msh(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    surfaces: &[(i32, &str, &[[u32; 3]])],
) -> String {
    msh::write_msh_volumes(nodes, &[(1, "guide", tets)], surfaces)
}

/// Write the tagged waveguide mesh (plus a `bent` group = port face + one
/// sidewall triangle, deliberately non-planar) into `dir`.
fn write_waveguide(dir: &std::path::Path) -> PathBuf {
    let g = extruded_rect_waveguide_mesh(8, 4, 4, A, B_DIM, LEN);
    let mut bent = g.port1_faces.clone();
    bent.push(g.sidewall_faces[0]);
    let msh = write_msh(
        &g.mesh.nodes,
        &g.mesh.tets,
        &[
            (11, "port_in", &g.port1_faces),
            (12, "port_out", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
            (14, "bent", &bent),
        ],
    );
    let path = dir.join("waveguide.msh");
    std::fs::write(&path, msh).unwrap();
    path
}

/// A two-port wave-port driven spec on the synthetic guide, `edit`ed.
fn spec(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> ScratchFile {
    let dir = scratch(name);
    let mesh = write_waveguide(&dir);
    let mut v = serde_json::json!({
        "schema_version": 1,
        "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
        "boundary_conditions": { "pec": ["walls"] },
        "wave_ports": [
            { "physical_group": "port_in" },
            { "physical_group": "port_out" }
        ],
        "frequencies": { "unit": "k0", "values": [2.5] }
    });
    edit(&mut v);
    ScratchFile::write_in(dir, "spec.json", serde_json::to_string_pretty(&v).unwrap())
}

fn json(out: &Output) -> serde_json::Value {
    assert!(
        out.status.success(),
        "geode failed ({}):\nstderr: {}\nstdout: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    serde_json::from_slice(&out.stdout).expect("report is JSON")
}

fn error_message(out: &Output, cmd: &str, code: &str) -> String {
    assert!(!out.status.success(), "expected failure");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("error JSON");
    assert_eq!(v["kind"], "error");
    assert_eq!(v["command"], cmd);
    assert_eq!(v["error"]["code"], code, "{v:#}");
    let msg = v["error"]["message"].as_str().unwrap().to_string();
    // No lost-`\`-continuation whitespace in any `invalid_spec` message
    // (issue #684 regression guard; cf. `tests/cli.rs::assert_error`).
    if code == "invalid_spec" {
        assert!(!msg.contains("  "), "stray whitespace: {msg:?}");
    }
    msg
}

#[test]
fn check_echoes_wave_port_cross_sections_without_solving() {
    let v = json(&geode(&["check", spec("check", |_| {}).to_str().unwrap()]));
    assert_eq!(v["analysis"], "driven");
    assert_eq!(v["ports"].as_array().unwrap().len(), 0);
    let wp = v["wave_ports"].as_array().unwrap();
    assert_eq!(wp.len(), 2);
    let p = &wp[0];
    assert_eq!(p["physical_group"], "port_in");
    assert_eq!(p["n_triangles"], 64);
    assert_eq!(p["n_modes"], 1);
    assert_eq!(p["a_inc"], serde_json::json!([[1.0, 0.0]]));
    assert!((f64_at(&p["area"]) - A * B_DIM).abs() < 1e-12);
    assert!((f64_at(&p["normal"][2]).abs() - 1.0).abs() < 1e-12);
    // 8 × 4 grid: 3·32 + 8 + 4 = 108 edges, rim 2·(8 + 4) = 24.
    assert_eq!(p["n_port_edges"], 108);
    assert_eq!(p["n_interior_port_edges"], 84);
    assert!(p["modes"].is_null(), "check does no modal solve");
    // New sections are always present in the check report.
    assert_eq!(v["silver_muller"], serde_json::json!([]));
    assert_eq!(v["absorbing_regions"], serde_json::json!([]));
}

#[test]
fn wave_port_driven_matches_library_and_reports_cutoffs() {
    // Run with --outdir: wave-port field / NTFF export is out of scope
    // (issue #684) — the rows carry no export fields and nothing is
    // written (the directory itself is created up front).
    let outdir_dir = scratch("driven-outdir");
    let outdir = outdir_dir.join("fields");
    // Bound (not a temporary): the library-parity check below re-reads
    // the mesh the report points at, inside this spec's scratch dir.
    let spec_file = spec("driven", |_| {});
    let out = geode(&[
        "driven",
        spec_file.to_str().unwrap(),
        "--outdir",
        outdir.to_str().unwrap(),
    ]);
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("not supported for wave-port specs"),
        "stderr notes the skipped export"
    );
    let v = json(&out);
    assert_eq!(v["kind"], "driven");
    for r in v["results"].as_array().unwrap() {
        assert!(r.get("field_file").is_none() && r.get("far_field").is_none());
    }
    assert_eq!(std::fs::read_dir(&outdir).unwrap().count(), 0);

    // Solved modes: TE10 cutoff in k0 and Hz (k0 is linear in f).
    let wp = v["wave_ports"].as_array().unwrap();
    let m = &wp[1]["modes"][0];
    assert_eq!(m["channel"], 1);
    let k_c = f64_at(&m["k_c"]);
    let f_c = f64_at(&m["cutoff_hz"]);
    let c = geode_core::constants::C_M_PER_S;
    let want_f_c = k_c * c / (2.0 * std::f64::consts::PI * LENGTH_UNIT_M);
    assert!(
        (f_c - want_f_c).abs() / want_f_c < 1e-12,
        "{f_c} vs {want_f_c}"
    );
    assert!(
        (k_c - std::f64::consts::PI / A).abs() / k_c < 0.01,
        "TE10 k_c = {k_c}"
    );

    let r = &v["results"][0];
    assert_eq!(f64_at(&r["k0"]), 2.5);
    assert_eq!(r["z_ohm"], serde_json::json!([]), "no port impedance");
    assert!(r["y_s"].is_null());
    assert_eq!(r["ports"], serde_json::json!([]));
    let ch = r["wave_channels"].as_array().unwrap();
    assert_eq!(ch.len(), 2);
    assert_eq!(ch[0]["propagating"], true);
    let beta = f64_at(&ch[0]["beta"][0]);
    assert!((beta - (2.5_f64.powi(2) - k_c * k_c).sqrt()).abs() < 1e-12);
    let s = |i: usize, j: usize| faer::c64::new(f64_at(&r["s"][i][j][0]), f64_at(&r["s"][i][j][1]));
    // The straight-section acceptance of geode-core's tests/wave_port.rs.
    let want = faer::c64::new((-beta * LEN).cos(), (-beta * LEN).sin());
    eprintln!(
        "CLI wave-port S11 = {}, S21 = {} (e^-jβL = {want})",
        s(0, 0),
        s(1, 0)
    );
    assert!(s(0, 0).norm() < 0.5);
    assert!((s(1, 0) - want).norm() < 0.1);
    assert!((s(0, 1) - s(1, 0)).norm() < 1e-8, "reciprocity");

    assert_library_parity(&v);
}

/// The CLI's S-matrix equals an in-process tag-built wave-port sweep.
#[cfg(not(any(feature = "wgpu", feature = "cuda", feature = "metal")))]
fn assert_library_parity(v: &serde_json::Value) {
    use faer::c64;
    use geode_core::driven::ports::{solve_wave_port_sweep, wave_port_from_faces};
    use geode_core::driven::solve::{DrivenBcs, DrivenMaterials};
    use geode_core::mesh::{pec_interior_mask_from_triangles, read_tagged_tet_mesh};

    type B = burn::backend::NdArray<f64, i32>;
    let path = v["mesh"]["path"].as_str().unwrap();
    let tagged = read_tagged_tet_mesh(&std::fs::read(path).unwrap()).unwrap();
    let edges = tagged.mesh.edges();
    let tri = |name: &str| tagged.triangles_with_tag(tagged.physical_group_tag(2, name).unwrap());
    let ports: Vec<_> = ["port_in", "port_out"]
        .iter()
        .map(|n| {
            wave_port_from_faces(&tagged.mesh, &edges, &tri(n), &[c64::new(1.0, 0.0)]).unwrap()
        })
        .collect();
    let walls = tri("walls");
    let mask = pec_interior_mask_from_triangles(&edges, &[walls.as_slice()]);
    let eps = vec![c64::new(1.0, 0.0); tagged.mesh.n_tets()];
    let pt = solve_wave_port_sweep::<B>(
        &tagged.mesh,
        DrivenMaterials::Scalar(&eps),
        None,
        &DrivenBcs {
            pec_interior_mask: &mask,
        },
        &ports,
        &[2.5],
        &Default::default(),
    )
    .unwrap()
    .remove(0);
    let r = &v["results"][0]["s"];
    for i in 0..2 {
        for j in 0..2 {
            let cli = c64::new(f64_at(&r[i][j][0]), f64_at(&r[i][j][1]));
            let lib = pt.s[i * 2 + j];
            assert!(
                (cli - lib).norm() < 1e-12,
                "S[{i}][{j}]: CLI {cli} vs library {lib}"
            );
        }
    }
}

#[cfg(any(feature = "wgpu", feature = "cuda", feature = "metal"))]
fn assert_library_parity(_: &serde_json::Value) {}

#[test]
fn mesh_dependent_open_boundary_errors_are_invalid_spec() {
    // A non-planar wave-port face.
    let out = geode(&[
        "check",
        spec("bent", |v| {
            v["wave_ports"][0]["physical_group"] = "bent".into();
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(
        msg.contains("`bent`") && msg.contains("not planar"),
        "{msg}"
    );

    // A UPML shell thicker than half the mesh extent leaves no interior.
    let out = geode(&[
        "check",
        spec("upml-thick", |v| {
            v["absorbing_regions"] =
                serde_json::json!([{ "physical_group": "guide", "thickness": 0.6, "sigma_0": 25.0 }]);
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(msg.contains("leaves no interior"), "{msg}");

    // A shell whose tets all sit inside the derived inner wall is a no-op.
    let out = geode(&[
        "check",
        spec("upml-noop", |v| {
            v["absorbing_regions"] =
                serde_json::json!([{ "physical_group": "guide", "thickness": 0.01, "sigma_0": 25.0 }]);
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(msg.contains("no tet beyond its inner wall"), "{msg}");

    // A wave port on a group that is not in the mesh.
    let out = geode(&[
        "check",
        spec("missing", |v| {
            v["wave_ports"][1]["physical_group"] = "nowhere".into();
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "unresolved_physical_group");
    assert!(msg.contains("`nowhere` (dim 2, wave_port)"), "{msg}");

    // More modes than the cross-section resolves fails the solve loudly.
    let out = geode(&[
        "driven",
        spec("too-many-modes", |v| {
            v["wave_ports"][0]["n_modes"] = 200.into();
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "driven", "solve_failed");
    assert!(msg.contains("wave port `port_in`"), "{msg}");
}

#[test]
fn touchstone_is_rejected_for_wave_ports_before_solving() {
    // Issues #703 / #775: a wave-port S-matrix is referenced to each
    // mode's own frequency-dependent Z_TE, so `--touchstone` without a
    // `wave_ports[].reference_ohm` to renormalize to must fail fast with
    // `invalid_spec` and never write a placeholder-reference file.
    let ts_dir = scratch("touchstone");
    let ts = ts_dir.join("guide.s2p");
    let out = geode(&[
        "driven",
        spec("touchstone", |_| {}).to_str().unwrap(),
        "--touchstone",
        ts.to_str().unwrap(),
    ]);
    let msg = error_message(&out, "driven", "invalid_spec");
    assert!(
        msg.contains("--touchstone") && msg.contains("reference_ohm is required"),
        "{msg}"
    );
    assert!(!ts.exists(), "no file written");

    // `check`'s resource estimate counts the SMW column solves too.
    let v = json(&geode(&[
        "check",
        spec("ts-check", |_| {}).to_str().unwrap(),
    ]));
    let r = &v["resources"];
    let n_channels: u64 = v["wave_ports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["n_modes"].as_u64().unwrap())
        .sum();
    assert_eq!(r["n_rhs_per_frequency"].as_u64().unwrap(), 2 * n_channels);
    assert_eq!(r["solver_mode"], "direct");
    assert!(r["peak_memory_gb"].as_f64().unwrap() > 0.0);
}

#[test]
fn iterative_recursive_residual_drift_fails_with_solve_failed() {
    // Issue #744: with a tolerance below the f64 rounding floor, COCG's
    // *recursive* residual crosses `tol` (it keeps shrinking
    // geometrically) while the explicitly recomputed residual stalls
    // above it. That near-miss used to be accepted as converged and an
    // S-matrix reported with `status: ok`; through the wave-port sweep's
    // `back_solve` it must now be `solve_failed`. The budget is generous,
    // so this is the drift path, not `max_iters` exhaustion (which has its
    // own message).
    let s = spec("drift", |v| {
        // Jacobi pinned: the drift fixture was established with Jacobi, and
        // the default preconditioner resolves to AMS since issue #930.
        v["solver"] = serde_json::json!({
            "mode": "iterative", "tol": 1e-30, "max_iters": 20000, "preconditioner": "jacobi"
        });
    });
    let msg = error_message(
        &geode(&["driven", s.to_str().unwrap()]),
        "driven",
        "solve_failed",
    );
    assert!(
        msg.contains("explicitly recomputed residual"),
        "expected the recursive-residual drift error, got: {msg}"
    );
}

// ---------------------------------------------------------------------
// Mixed lumped + wave ports (issue #759, Epic #756 Phase 8c)
// ---------------------------------------------------------------------

/// Fraction `8/π²` of a TE₁₀ field (`E_y ∝ sin(πx/a)`) that a full-face
/// uniform lumped port's voltage `V = (1/w)∫E·ŷ dS` carries.
const TE10_UNIFORM_FRACTION: f64 = 8.0 / (std::f64::consts::PI * std::f64::consts::PI);

/// TE₁₀ wave impedance `Z_TE = k₀/β` in units of η₀ (analytic cutoff).
fn z_te(k0: f64) -> f64 {
    let kc = std::f64::consts::PI / A;
    k0 / (k0 * k0 - kc * kc).sqrt()
}

/// A **mixed** spec: `port_in` a TE₁₀ wave port, `port_out` (the whole
/// `z = L` end face) a lumped port across the `b` gap (`ê = ŷ`, `l = b`,
/// `w = a`) of resistance `r_ohm` — a uniform resistive sheet terminating
/// the guide — then `edit`ed.
fn mixed_spec(
    name: &str,
    r_ohm: f64,
    k0s: &[f64],
    edit: impl FnOnce(&mut serde_json::Value),
) -> ScratchFile {
    spec(name, |v| {
        v["wave_ports"] = serde_json::json!([{ "physical_group": "port_in" }]);
        v["ports"] = serde_json::json!([{
            "physical_group": "port_out",
            "e_hat": [0.0, 1.0, 0.0],
            "resistance_ohm": r_ohm,
            "width": A,
            "length": B_DIM
        }]);
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": k0s });
        edit(v);
    })
}

fn s_matrix(row: &serde_json::Value) -> (Vec<faer::c64>, usize) {
    let s = row["s"].as_array().unwrap();
    let n = s.len();
    let flat = s
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter())
        .map(|z| faer::c64::new(f64_at(&z[0]), f64_at(&z[1])))
        .collect();
    (flat, n)
}

/// `max |S_ij − S_ji| / max |S|`.
fn reciprocity_err(s: &[faer::c64], n: usize) -> f64 {
    let max = s.iter().map(|z| z.norm()).fold(0.0, f64::max);
    let mut err = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            err = err.max((s[i * n + j] - s[j * n + i]).norm());
        }
    }
    err / max
}

/// The committed copy of the tagged guide (groups `guide`, `port_in`,
/// `port_out`, `walls`; no `bent`) that the mixed cookbook example and
/// its fixture `tests/fixtures/waveguide_mixed_smoke.json` read.
fn committed_waveguide_mesh() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../geode-core/tests/fixtures/waveguide_2x1_smoke.msh")
}

#[test]
fn committed_waveguide_mesh_matches_its_generator() {
    let g = extruded_rect_waveguide_mesh(8, 4, 4, A, B_DIM, LEN);
    let msh = write_msh(
        &g.mesh.nodes,
        &g.mesh.tets,
        &[
            (11, "port_in", &g.port1_faces),
            (12, "port_out", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
        ],
    );
    let path = committed_waveguide_mesh();
    if std::env::var_os("GEODE_BLESS_WAVEGUIDE_MSH").is_some() {
        std::fs::write(&path, &msh).unwrap();
    }
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        committed == msh,
        "{} drifted from extruded_rect_waveguide_mesh(8, 4, 4, 2, 1, 1.2); regenerate with \
         GEODE_BLESS_WAVEGUIDE_MSH=1 cargo test -p geode-cli --test wave_port_driven \
         committed_waveguide_mesh",
        path.display()
    );
}

#[test]
fn mixed_wave_and_lumped_sheet_follow_closed_form_across_sweep() {
    // The cookbook fixture: `port_in` a TE₁₀ wave port, `port_out` a
    // full-face lumped sheet whose resistance matches TE₁₀ at k₀ = 2.5:
    // Z_s = R·w/l = Z_TE·η₀  ⇒  R = η₀·(k₀/β)·(b/a) ≈ 242.1 Ω.
    let eta0 = geode_core::constants::ETA_0_OHM;
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/waveguide_mixed_smoke.json");
    let fixture_spec: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let r_ohm = f64_at(&fixture_spec["ports"][0]["resistance_ohm"]);
    assert!(
        (r_ohm - eta0 * z_te(2.5) * B_DIM / A).abs() < 0.1,
        "R = {r_ohm}"
    );
    let spec_file = fixture;
    let outdir_dir = scratch("mixed-outdir");
    let outdir = outdir_dir.join("fields");
    let out = geode(&[
        "driven",
        spec_file.to_str().unwrap(),
        "--outdir",
        outdir.to_str().unwrap(),
    ]);
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("not supported for wave-port specs"),
        "mixed specs export nothing either"
    );
    let v = json(&out);
    assert_eq!(std::fs::read_dir(&outdir).unwrap().count(), 0);

    // Port order: lumped first, then the wave channels (offset by N_l = 1).
    assert_eq!(v["ports"].as_array().unwrap().len(), 1);
    assert_eq!(v["wave_ports"][0]["modes"][0]["channel"], 1);
    let z_s = r_ohm / eta0 * A / B_DIM;
    for r in v["results"].as_array().unwrap() {
        assert_eq!(
            r["z_ohm"],
            serde_json::json!([]),
            "no Z for a mixed network"
        );
        assert!(r["y_s"].is_null());
        assert_eq!(r["ports"], serde_json::json!([]));
        let ch = &r["wave_channels"][0];
        assert_eq!(ch["channel"], 1);
        assert_eq!(ch["port"], 0);
        assert!(f64_at(&r["residual_rel"]) < 1e-9);
        let (s, n) = s_matrix(r);
        assert_eq!(n, 2);
        let k0 = f64_at(&r["k0"]);
        // Closed form of a uniform sheet on TE₁₀ (Z_TE from the reported
        // β, so the FEM cutoff error does not enter the oracle).
        let z_te = k0 / f64_at(&ch["beta"][0]);
        let gamma = ((z_s - z_te) / (z_s + z_te)).abs();
        let s_ww = s[3].norm();
        // The uniform-port power wave carries 8/π² of the transmitted
        // TE₁₀ power (the rest dissipates in the sheet's non-uniform field).
        let t2 = s[1].norm_sqr();
        let want_t2 = TE10_UNIFORM_FRACTION * (1.0 - gamma * gamma);
        let sig = sigma_max_2x2(&s);
        eprintln!(
            "k0 = {k0}: |S_ww| = {s_ww:.4} vs |Γ| = {gamma:.4}; |S_lw|² = {t2:.4} vs \
             {want_t2:.4}; σ_max = {sig:.6}"
        );
        assert!((s_ww - gamma).abs() < 0.03, "|S_ww| {s_ww} vs {gamma}");
        assert!((t2 - want_t2).abs() < 0.03, "|S_lw|² {t2} vs {want_t2}");
        assert!(reciprocity_err(&s, n) < 1e-8, "reciprocity");
        assert!(sig <= 1.0 + 1e-6, "passivity: σ_max = {sig}");
        assert_eq!(f64_at(&ch["s"][0]), s[3].re, "wave_channels[].s = S_kk");
    }
    // Matched at k₀ = 2.5: the wave is absorbed (the pure-wave straight
    // section's discretization floor is ~0.012).
    let (s, _) = s_matrix(&v["results"][1]);
    assert!(s[3].norm() < 0.05, "matched |S_ww| = {}", s[3].norm());

    assert_mixed_library_parity(&v, r_ohm);
}

/// The CLI's mixed S-matrix equals an in-process
/// `solve_mixed_port_sweep_with_mode` over tag-built ports.
#[cfg(not(any(feature = "wgpu", feature = "cuda", feature = "metal")))]
fn assert_mixed_library_parity(v: &serde_json::Value, r_ohm: f64) {
    use faer::c64;
    use geode_core::driven::ports::{
        LumpedPort, solve_mixed_port_sweep_with_mode, wave_port_from_faces,
    };
    use geode_core::driven::solve::{DrivenBcs, DrivenMaterials, SolverMode};
    use geode_core::mesh::{pec_interior_mask_from_triangles, read_tagged_tet_mesh};

    type B = burn::backend::NdArray<f64, i32>;
    let path = v["mesh"]["path"].as_str().unwrap();
    let tagged = read_tagged_tet_mesh(&std::fs::read(path).unwrap()).unwrap();
    let edges = tagged.mesh.edges();
    let tri = |name: &str| tagged.triangles_with_tag(tagged.physical_group_tag(2, name).unwrap());
    let wave = [
        wave_port_from_faces(&tagged.mesh, &edges, &tri("port_in"), &[c64::new(1.0, 0.0)]).unwrap(),
    ];
    let out_faces = tri("port_out");
    let lumped = [LumpedPort {
        faces: &out_faces,
        e_hat: [0.0, 1.0, 0.0],
        resistance: r_ohm / geode_core::constants::ETA_0_OHM,
        width: A,
        length: B_DIM,
        v_inc: c64::new(1.0, 0.0),
    }];
    let walls = tri("walls");
    let mask = pec_interior_mask_from_triangles(&edges, &[walls.as_slice()]);
    let eps = vec![c64::new(1.0, 0.0); tagged.mesh.n_tets()];
    let k0s: Vec<f64> = v["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| f64_at(&r["k0"]))
        .collect();
    let pts = solve_mixed_port_sweep_with_mode::<B>(
        &tagged.mesh,
        DrivenMaterials::Scalar(&eps),
        None,
        &DrivenBcs {
            pec_interior_mask: &mask,
        },
        &lumped,
        &wave,
        &[],
        &k0s,
        SolverMode::Direct,
        &Default::default(),
    )
    .unwrap();
    for (r, pt) in v["results"].as_array().unwrap().iter().zip(&pts) {
        let (s, _) = s_matrix(r);
        for (k, (cli, lib)) in s.iter().zip(&pt.s).enumerate() {
            assert!(
                (cli - lib).norm() < 1e-12,
                "S[{k}]: CLI {cli} vs library {lib}"
            );
        }
    }
}

#[cfg(any(feature = "wgpu", feature = "cuda", feature = "metal"))]
fn assert_mixed_library_parity(_: &serde_json::Value, _: f64) {}

#[test]
fn mixed_lossy_fill_is_strictly_passive_and_two_modes_are_reciprocal() {
    let r_ohm = 0.3 * geode_core::constants::ETA_0_OHM;
    // Lossy fill: σ_max(S) < 1 strictly.
    let v = json(&geode(&[
        "driven",
        mixed_spec("mixed-lossy", r_ohm, &[2.5], |v| {
            v["materials"] =
                serde_json::json!([{ "physical_group": "guide", "eps_r": [1.0, -0.1] }]);
        })
        .to_str()
        .unwrap(),
    ]));
    let (s, n) = s_matrix(&v["results"][0]);
    let sig = sigma_max_2x2(&s);
    eprintln!("lossy mixed: σ_max = {sig:.6}");
    assert!(
        sig < 1.0 - 1e-3,
        "lossy fill must be strictly passive: {sig}"
    );
    assert!(reciprocity_err(&s, n) < 1e-8);

    // Two-mode wave port (TE₁₀ propagating, TE₂₀ evanescent at k₀ = 2.5)
    // plus the sheet: 3 × 3, channels 1 and 2, Sᵀ = S across the
    // evanescent cross blocks.
    let v = json(&geode(&[
        "driven",
        mixed_spec("mixed-2mode", r_ohm, &[2.5], |v| {
            v["wave_ports"][0]["n_modes"] = 2.into();
        })
        .to_str()
        .unwrap(),
    ]));
    let modes = v["wave_ports"][0]["modes"].as_array().unwrap();
    assert_eq!(modes[0]["channel"], 1);
    assert_eq!(modes[1]["channel"], 2);
    let r = &v["results"][0];
    let ch = r["wave_channels"].as_array().unwrap();
    assert_eq!(
        (ch[0]["channel"].as_u64(), ch[1]["channel"].as_u64()),
        (Some(1), Some(2))
    );
    assert_eq!(ch[0]["propagating"], true);
    assert_eq!(ch[1]["propagating"], false);
    let (s, n) = s_matrix(r);
    assert_eq!(n, 3);
    let err = reciprocity_err(&s, n);
    eprintln!("two-mode mixed: reciprocity {err:.2e}");
    assert!(err < 1e-8, "reciprocity {err}");
    assert!(s.iter().all(|z| z.norm() > 0.0), "every block coupled");

    // `check`: N_w SMW columns + (N_l + N_w) excitations per frequency.
    let c = json(&geode(&[
        "check",
        mixed_spec("mixed-check", r_ohm, &[2.5], |v| {
            v["wave_ports"][0]["n_modes"] = 2.into();
        })
        .to_str()
        .unwrap(),
    ]));
    assert_eq!(c["resources"]["n_rhs_per_frequency"], 2 + (1 + 2));
}

#[test]
fn mixed_dispersive_fill_matches_constant_eps_at_its_frequency() {
    // A dispersive (Djordjevic-Sarkar) fill takes the per-frequency path;
    // at f_ref its ε_r is exactly ε′(1 − j tan δ), so the mixed S-matrix
    // must equal the constant-ε_r run's.
    let r_ohm = 0.6 * geode_core::constants::ETA_0_OHM;
    let k0 = 2.5;
    let c = geode_core::constants::C_M_PER_S;
    let f_ref = k0 * c / (2.0 * std::f64::consts::PI * LENGTH_UNIT_M);
    let disp = json(&geode(&[
        "driven",
        mixed_spec("mixed-ds", r_ohm, &[k0], |v| {
            v["materials"] = serde_json::json!([{
                "physical_group": "guide",
                "dispersion": {
                    "model": "djordjevic_sarkar", "eps_r": 1.5, "tan_delta": 0.02,
                    "f_ref_hz": f_ref
                }
            }]);
        })
        .to_str()
        .unwrap(),
    ]));
    let constant = json(&geode(&[
        "driven",
        mixed_spec("mixed-const", r_ohm, &[k0], |v| {
            v["materials"] =
                serde_json::json!([{ "physical_group": "guide", "eps_r": [1.5, -0.03] }]);
        })
        .to_str()
        .unwrap(),
    ]));
    let row = &disp["results"][0];
    assert_eq!(row["materials"][0]["physical_group"], "guide");
    let (sd, n) = s_matrix(row);
    let (sc, _) = s_matrix(&constant["results"][0]);
    for (k, (a, b)) in sd.iter().zip(&sc).enumerate() {
        assert!(
            (a - b).norm() < 1e-8,
            "S[{k}]: dispersive {a} vs constant {b}"
        );
    }
    assert!(reciprocity_err(&sd, n) < 1e-8);

    // Off f_ref the port medium follows ε_r(f) per frequency (issue #777):
    // each row's β is the filled β at that row's reported ε_r. The top
    // point is k0 = 2.7 (it was 3.0): wave ports carry TE modes only, and
    // the ε_r ≈ 1.5 fill puts the TM guard's limit at
    // (1 − 0.05)·TM₁₁/√1.5 ≈ 2.72 (TM₁₁ = 3.512 extrapolated from this
    // 8 × 4 port face; issue #808: a sweep at or above it is
    // `invalid_spec`). In this straight, uniformly filled guide nothing
    // couples TE₁₀ to TM₁₁, so the old k0 = 3.0 row was not numerically
    // damaged, but it was past the TM₁₁ cutoff.
    let sweep = json(&geode(&[
        "driven",
        mixed_spec("mixed-ds-sweep", r_ohm, &[2.0, 2.7], |v| {
            v["materials"] = serde_json::json!([{
                "physical_group": "guide",
                "dispersion": {
                    "model": "djordjevic_sarkar", "eps_r": 1.5, "tan_delta": 0.02,
                    "f_ref_hz": f_ref
                }
            }]);
        })
        .to_str()
        .unwrap(),
    ]));
    let k_c = f64_at(&sweep["wave_ports"][0]["modes"][0]["k_c"]);
    let mut eps_seen = Vec::new();
    for r in sweep["results"].as_array().unwrap() {
        let k0 = f64_at(&r["k0"]);
        let e = &r["materials"][0]["eps_r"];
        let eps = faer::c64::new(f64_at(&e[0]), f64_at(&e[1]));
        let want = geode_core::analytic::waveguide::beta_outgoing_filled(k0, eps, 1.0, 1.0, k_c);
        let b = &r["wave_channels"][0]["beta"];
        let got = faer::c64::new(f64_at(&b[0]), f64_at(&b[1]));
        assert!((got - want).norm() < 1e-12, "k0 = {k0}: β {got} vs {want}");
        eps_seen.push(eps);
    }
    assert!((eps_seen[0] - eps_seen[1]).norm() > 1e-6, "ε_r(f) varies");
}

#[test]
fn mixed_anisotropic_fill_runs_through_the_material_tensors() {
    // Diagonal anisotropy (issue #760) in a mixed guide takes the
    // full-tensor assembly: an isotropic `eps_r_diag` / unit `mu_r_diag`
    // must reproduce the scalar `eps_r` run to round-off, and a genuinely
    // anisotropic (slightly lossy) fill stays reciprocal and passive.
    let r_ohm = 0.6 * geode_core::constants::ETA_0_OHM;
    let k0 = 2.5;
    let run = |name: &str, materials: serde_json::Value| {
        json(&geode(&[
            "driven",
            mixed_spec(name, r_ohm, &[k0], |v| v["materials"] = materials)
                .to_str()
                .unwrap(),
        ]))
    };
    let scalar = run(
        "mixed-aniso-scalar",
        serde_json::json!([{ "physical_group": "guide", "eps_r": [1.5, -0.03] }]),
    );
    let iso = run(
        "mixed-aniso-iso",
        serde_json::json!([{
            "physical_group": "guide",
            "eps_r_diag": { "xx": [1.5, -0.03], "yy": [1.5, -0.03], "zz": [1.5, -0.03] },
            "mu_r_diag": { "xx": 1.0, "yy": 1.0, "zz": 1.0 }
        }]),
    );
    let (ss, n) = s_matrix(&scalar["results"][0]);
    let (si, _) = s_matrix(&iso["results"][0]);
    for (k, (a, b)) in si.iter().zip(&ss).enumerate() {
        assert!(
            (a - b).norm() < 1e-8,
            "S[{k}]: isotropic tensor {a} vs scalar {b}"
        );
    }

    // Transverse-isotropic (issue #777: a wave port needs ε_xx = ε_yy on
    // its z-normal face; the old xx = 1.2 / yy = 1.6 case is now an
    // `invalid_spec`, see `wave_port_fill_rejections_are_invalid_spec`),
    // with ε_zz and μ_zz off the transverse values.
    let aniso = run(
        "mixed-aniso",
        serde_json::json!([{
            "physical_group": "guide",
            "eps_r_diag": { "xx": [1.4, -0.01], "yy": [1.4, -0.01], "zz": [1.0, -0.01] },
            "mu_r_diag": { "xx": 1.0, "yy": 1.0, "zz": 1.3 }
        }]),
    );
    let (sa, _) = s_matrix(&aniso["results"][0]);
    let sig = sigma_max_2x2(&sa);
    eprintln!("anisotropic mixed: σ_max = {sig:.6}");
    assert!(reciprocity_err(&sa, n) < 1e-8, "reciprocity");
    assert!(sig < 1.0, "lossy anisotropic fill must be passive: {sig}");
    assert!(
        (sa[1] - ss[1]).norm() > 1e-3,
        "the anisotropy must actually change the network"
    );
    // The port takes the transverse ε / μ and the axial μ:
    // β² = k₀²ε_tμ_t − (μ_t/μ_n)k_c², with the solver's k_c.
    let medium = &aniso["wave_ports"][0]["medium"];
    assert_eq!(medium["eps_r_t"], serde_json::json!([1.4, -0.01]));
    assert_eq!(
        (f64_at(&medium["mu_r_t"]), f64_at(&medium["mu_r_n"])),
        (1.0, 1.3)
    );
    let k_c = f64_at(&aniso["wave_ports"][0]["modes"][0]["k_c"]);
    let want = faer::c64::new(k0 * k0 * 1.4 - k_c * k_c / 1.3, -k0 * k0 * 0.01).sqrt();
    let beta = &aniso["results"][0]["wave_channels"][0]["beta"];
    let got = faer::c64::new(f64_at(&beta[0]), f64_at(&beta[1]));
    assert!((got - want).norm() < 1e-12, "β {got} vs {want}");
    assert!(got.im < 0.0, "lossy fill: decaying outgoing branch");
}

// ---------------------------------------------------------------------
// Filled wave ports (issue #777)
// ---------------------------------------------------------------------

/// Relative permittivity of the filled-guide tests.
const EPS_FILL: f64 = 2.2;

/// Filled TE₁₀ `β = √(ε_r k₀² − (π/a)²)` (analytic cutoff).
fn beta_filled(k0: f64) -> f64 {
    let kc = std::f64::consts::PI / A;
    (EPS_FILL * k0 * k0 - kc * kc).sqrt()
}

#[test]
fn dielectric_filled_wave_ports_follow_the_filled_beta() {
    // An ε_r = 2.2 guide between two wave ports, single-mode over k₀ ∈
    // {1.3, 1.6, 1.9} (filled TE₁₀ cutoff ≈ 1.059, TE₂₀ / TE₀₁ ≈ 2.118).
    // At k₀ = 1.3 a vacuum port is below its own cutoff (π/2), so this
    // fails on the pre-#777 vacuum ports.
    let fill = |v: &mut serde_json::Value| {
        v["materials"] =
            serde_json::json!([{ "physical_group": "guide", "eps_r": [EPS_FILL, 0.0] }]);
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [1.3, 1.6, 1.9] });
    };
    let v = json(&geode(&["driven", spec("filled", fill).to_str().unwrap()]));
    let wp = &v["wave_ports"][0];
    assert_eq!(
        wp["medium"]["physical_groups"],
        serde_json::json!(["guide"])
    );
    assert_eq!(wp["medium"]["eps_r_t"], serde_json::json!([EPS_FILL, 0.0]));
    // The reported cutoff is the filled one, k_c/√ε_r.
    let m = &wp["modes"][0];
    let k_c = f64_at(&m["k_c"]);
    let c = geode_core::constants::C_M_PER_S;
    let want_f_c = k_c / EPS_FILL.sqrt() * c / (2.0 * std::f64::consts::PI * LENGTH_UNIT_M);
    let f_c = f64_at(&m["cutoff_hz"]);
    assert!(
        (f_c - want_f_c).abs() / want_f_c < 1e-12,
        "{f_c} vs {want_f_c}"
    );

    for r in v["results"].as_array().unwrap() {
        let k0 = f64_at(&r["k0"]);
        let ch = &r["wave_channels"][0];
        assert_eq!(ch["propagating"], true);
        let beta = f64_at(&ch["beta"][0]);
        assert_eq!(f64_at(&ch["beta"][1]), 0.0, "lossless fill: real β");
        assert!((beta - (k0 * k0 * EPS_FILL - k_c * k_c).sqrt()).abs() < 1e-12);
        let (s, _) = s_matrix(r);
        let want = faer::c64::new((-beta * LEN).cos(), (-beta * LEN).sin());
        eprintln!(
            "filled k0 = {k0}: β = {beta:.5} (analytic {:.5}), |S11| = {:.4e}, |S21| = {:.5}, \
             |S21 − e^(−jβL)| = {:.3e}",
            beta_filled(k0),
            s[0].norm(),
            s[2].norm(),
            (s[2] - want).norm()
        );
        assert!((beta - beta_filled(k0)).abs() / beta_filled(k0) < 0.05);
        assert!((s[2].norm() - 1.0).abs() < 0.02, "|S21| = {}", s[2].norm());
        assert!(s[0].norm() < 0.03, "|S11| = {}", s[0].norm());
        assert!((s[2] - want).norm() < 0.05, "S21 {} vs {want}", s[2]);
        assert!(reciprocity_err(&s, 2) < 1e-8);
    }

    // A transverse-isotropic tensor fill (ε = diag(1.4, 1.4, 1.0), μ =
    // diag(1.2, 1.2, 1.5) on the z-normal ports): ε_zz does not enter,
    // μ_zz does through β² = k₀²ε_tμ_t − (μ_t/μ_n)k_c², and the port is
    // matched through the admittance β/μ_t.
    let v = json(&geode(&[
        "driven",
        spec("filled-tensor", |v| {
            v["materials"] = serde_json::json!([{
                "physical_group": "guide",
                "eps_r_diag": { "xx": [1.4, 0.0], "yy": [1.4, 0.0], "zz": [1.0, 0.0] },
                "mu_r_diag": { "xx": 1.2, "yy": 1.2, "zz": 1.5 }
            }]);
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [1.6] });
        })
        .to_str()
        .unwrap(),
    ]));
    let medium = &v["wave_ports"][1]["medium"];
    assert_eq!(medium["eps_r_t"], serde_json::json!([1.4, 0.0]));
    assert_eq!(
        (f64_at(&medium["mu_r_t"]), f64_at(&medium["mu_r_n"])),
        (1.2, 1.5)
    );
    let r = &v["results"][0];
    let beta = f64_at(&r["wave_channels"][0]["beta"][0]);
    let kc = std::f64::consts::PI / A;
    let want_beta = (1.6_f64 * 1.6 * 1.4 * 1.2 - 1.2 / 1.5 * kc * kc).sqrt();
    let (s, _) = s_matrix(r);
    let want = faer::c64::new((-beta * LEN).cos(), (-beta * LEN).sin());
    eprintln!(
        "tensor fill: β = {beta:.5} (analytic {want_beta:.5}), |S11| = {:.4e}, |S21| = {:.5}",
        s[0].norm(),
        s[2].norm()
    );
    assert!((beta - want_beta).abs() / want_beta < 0.05);
    assert!((s[2].norm() - 1.0).abs() < 0.02, "|S21| = {}", s[2].norm());
    assert!(s[0].norm() < 0.03, "|S11| = {}", s[0].norm());
    assert!((s[2] - want).norm() < 0.05, "S21 {} vs {want}", s[2]);
}

#[test]
fn dielectric_filled_mixed_sheet_follows_closed_form() {
    // Wave port in, full-face lumped sheet out, ε_r = 2.2 throughout:
    // the sheet matches the filled TE₁₀ at k₀ = 1.6, R = η₀·(k₀μ_t/β)·(b/a).
    let eta0 = geode_core::constants::ETA_0_OHM;
    let r_ohm = eta0 * (1.6 / beta_filled(1.6)) * B_DIM / A;
    let v = json(&geode(&[
        "driven",
        mixed_spec("mixed-filled", r_ohm, &[1.3, 1.6, 1.9], |v| {
            v["materials"] =
                serde_json::json!([{ "physical_group": "guide", "eps_r": [EPS_FILL, 0.0] }]);
        })
        .to_str()
        .unwrap(),
    ]));
    let z_s = r_ohm / eta0 * A / B_DIM;
    for r in v["results"].as_array().unwrap() {
        let k0 = f64_at(&r["k0"]);
        let ch = &r["wave_channels"][0];
        assert_eq!(ch["propagating"], true);
        // Z_TE = k₀μ_t/β from the reported (filled) β.
        let z_te = k0 / f64_at(&ch["beta"][0]);
        let gamma = ((z_s - z_te) / (z_s + z_te)).abs();
        let (s, n) = s_matrix(r);
        let s_ww = s[3].norm();
        let t2 = s[1].norm_sqr();
        let want_t2 = TE10_UNIFORM_FRACTION * (1.0 - gamma * gamma);
        let sig = sigma_max_2x2(&s);
        eprintln!(
            "filled mixed k0 = {k0}: |S_ww| = {s_ww:.4} vs |Γ| = {gamma:.4}; |S_lw|² = \
             {t2:.4} vs {want_t2:.4}; σ_max = {sig:.6}"
        );
        assert!((s_ww - gamma).abs() < 0.03, "|S_ww| {s_ww} vs {gamma}");
        assert!((t2 - want_t2).abs() < 0.03, "|S_lw|² {t2} vs {want_t2}");
        assert!(reciprocity_err(&s, n) < 1e-8, "reciprocity");
        assert!(sig <= 1.0 + 1e-6, "passivity: σ_max = {sig}");
    }
    let (s, _) = s_matrix(&v["results"][1]);
    assert!(s[3].norm() < 0.05, "matched |S_ww| = {}", s[3].norm());
}

/// The synthetic guide with its tets split at `x = a/2` into volume
/// groups `left` / `right`, as a two-wave-port spec `edit`ed.
fn split_spec(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> ScratchFile {
    let dir = scratch(name);
    let g = extruded_rect_waveguide_mesh(8, 4, 4, A, B_DIM, LEN);
    let (left, right): (Vec<[u32; 4]>, Vec<[u32; 4]>) =
        g.mesh.tets.iter().partition(|t| {
            t.iter().map(|&n| g.mesh.nodes[n as usize][0]).sum::<f64>() / 4.0 < A / 2.0
        });
    let msh = msh::write_msh_volumes(
        &g.mesh.nodes,
        &[(1, "left", &left), (2, "right", &right)],
        &[
            (11, "port_in", &g.port1_faces),
            (12, "port_out", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
        ],
    );
    let mesh = dir.join("split.msh");
    std::fs::write(&mesh, msh).unwrap();
    let mut v = serde_json::json!({
        "schema_version": 1,
        "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
        "boundary_conditions": { "pec": ["walls"] },
        "wave_ports": [
            { "physical_group": "port_in" },
            { "physical_group": "port_out" }
        ],
        "frequencies": { "unit": "k0", "values": [1.6] }
    });
    edit(&mut v);
    ScratchFile::write_in(dir, "spec.json", serde_json::to_string_pretty(&v).unwrap())
}

#[test]
fn wave_port_fill_rejections_are_invalid_spec() {
    // (a) An inhomogeneous port face (a partially filled guide) is no
    // longer rejected (it was `invalid_spec` naming #778): it is routed to
    // the hybrid path (Epic #778 Phase 5, issue #807), solved, and its β is
    // within 0.5 % of the closed-form slab-loaded-guide oracle, with
    // `eps_eff` reported. (`tests/hybrid_wave_port.rs` holds the full
    // hybrid goldens.)
    let split = split_spec("split-inhomogeneous", |v| {
        v["materials"] =
            serde_json::json!([{ "physical_group": "left", "eps_r": [EPS_FILL, 0.0] }]);
    });
    let v = json(&geode(&["check", split.to_str().unwrap()]));
    let wp = &v["wave_ports"][0];
    assert_eq!(wp["route"], "hybrid");
    assert_eq!(wp["hybrid"]["reason"], "inhomogeneous");
    assert_eq!(
        wp["hybrid"]["physical_groups"],
        serde_json::json!(["left", "right"])
    );
    let v = json(&geode(&["driven", split.to_str().unwrap()]));
    let ch = &v["results"][0]["wave_channels"][0];
    let beta = f64_at(&ch["beta"][0]);
    let k0 = 1.6;
    // The oracle's layering axis is its `y`: layered along our `x` (width
    // a, `left` = 0 ≤ x ≤ a/2 filled), uniform along our `y`.
    let oracle =
        geode_core::analytic::loaded_guide::SlabLoadedGuide::new(B_DIM, A, A / 2.0, EPS_FILL)
            .modes(k0, 0.0)[0]
            .beta_sq
            .sqrt();
    let rel = (beta - oracle).abs() / oracle;
    eprintln!("split guide (8 × 4 face): β = {beta:.6}, oracle {oracle:.6}, rel {rel:.2e}");
    assert!(rel <= 5e-3, "β vs the slab-loaded-guide oracle: {rel}");
    assert!((f64_at(&ch["eps_eff"]) - (beta / k0).powi(2)).abs() <= 1e-12);
    // ... but two groups with the same material by value are one fill.
    let v = json(&geode(&[
        "check",
        split_spec("split-same", |v| {
            v["materials"] = serde_json::json!([
                { "physical_group": "left", "eps_r": [EPS_FILL, 0.0] },
                { "physical_group": "right", "eps_r": [EPS_FILL, 0.0] }
            ]);
        })
        .to_str()
        .unwrap(),
    ]));
    let medium = &v["wave_ports"][0]["medium"];
    assert_eq!(
        medium["physical_groups"],
        serde_json::json!(["left", "right"])
    );
    assert_eq!(medium["eps_r_t"], serde_json::json!([EPS_FILL, 0.0]));

    // (b) Unequal transverse tensor components on a z-normal port (the
    // pre-#777 `mixed_anisotropic_fill…` case), for ε and for μ.
    for (what, material) in [
        (
            "eps_r_diag.xx and eps_r_diag.yy",
            serde_json::json!({
                "physical_group": "guide",
                "eps_r_diag": { "xx": [1.2, -0.01], "yy": [1.6, -0.01], "zz": [1.0, -0.01] },
                "mu_r_diag": { "xx": 1.0, "yy": 1.0, "zz": 1.3 }
            }),
        ),
        (
            "mu_r_diag.xx and mu_r_diag.yy",
            serde_json::json!({
                "physical_group": "guide",
                "mu_r_diag": { "xx": 1.0, "yy": 1.2, "zz": 1.0 }
            }),
        ),
    ] {
        let out = geode(&[
            "check",
            spec("aniso-transverse", |v| {
                v["materials"] = serde_json::json!([material])
            })
            .to_str()
            .unwrap(),
        ]);
        let msg = error_message(&out, "check", "invalid_spec");
        assert!(
            msg.contains("`port_in`") && msg.contains(what) && msg.contains("normal to z"),
            "{msg}"
        );
    }

    // (c) A port face on an absorbing region's stretched shell.
    let out = geode(&[
        "check",
        spec("port-on-upml", |v| {
            v["absorbing_regions"] =
                serde_json::json!([{ "physical_group": "guide", "thickness": 0.3, "sigma_0": 25.0 }]);
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(
        msg.contains("`port_in`") && msg.contains("absorbing region `guide`"),
        "{msg}"
    );

    // (d) A plasma-like fill (Re ε_t·μ_n ≤ 0): no propagating mode, and
    // the filled cutoff k_c/√(Re ε_t·μ_n) would be NaN (`cutoff_hz:
    // null` against a `number` schema). The judge's repro first.
    let out = geode(&[
        "check",
        spec("plasma-const", |v| {
            v["materials"] =
                serde_json::json!([{ "physical_group": "guide", "eps_r": [-1.0, -0.1] }]);
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(
        msg.contains("`port_in`")
            && msg.contains("Re ε_t·μ_n")
            && msg.contains("plasma-like")
            && msg.contains("#781"),
        "{msg}"
    );
    // A Drude fill whose Re ε(f) = ε∞ − ω_p²/(ω² + γ²) crosses zero
    // inside the sweep: with ω_p at k₀ = 2.2, Re ε ≈ 1 − (2.2/k₀)² is
    // −0.8906 at k₀ = 1.6 but +0.23 / +0.46 at k₀ = 2.5 / 3.0. Every sweep
    // frequency is checked ...
    let c = geode_core::constants::C_M_PER_S;
    let omega_p = 2.2 * c / LENGTH_UNIT_M;
    let drude = serde_json::json!([{
        "physical_group": "guide",
        "dispersion": {
            "model": "drude", "eps_inf": 1.0,
            "omega_p_rad_s": omega_p, "gamma_rad_s": 1e-3 * omega_p
        }
    }]);
    let out = geode(&[
        "check",
        spec("plasma-drude-crossing", |v| {
            v["materials"] = drude.clone();
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [3.0, 2.5, 1.6] });
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(
        msg.contains("`port_in`")
            && msg.contains("plasma-like")
            && msg.contains("Re ε_t·μ_n = -8.906")
            && msg.contains(" Hz ")
            && msg.contains("#781"),
        "{msg}"
    );
    // ... and the same Drude fill is accepted over a sweep that stays
    // above its zero crossing.
    let v = json(&geode(&[
        "check",
        spec("plasma-drude-above", |v| {
            v["materials"] = drude.clone();
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [2.5, 3.0] });
        })
        .to_str()
        .unwrap(),
    ]));
    assert_eq!(
        v["wave_ports"][0]["medium"]["physical_groups"],
        serde_json::json!(["guide"])
    );
}

#[test]
fn mixed_specs_need_reference_ohm_for_touchstone_and_accept_adaptive() {
    // `--touchstone` without `wave_ports[].reference_ohm` (issue #775)
    // fails before solving; with it, it composes with `sweep.adaptive`
    // (issue #774): interpolated rows go through the same report path.
    let r_ohm = 0.6 * geode_core::constants::ETA_0_OHM;
    let ts_dir = scratch("mixed-touchstone");
    let ts = ts_dir.join("mixed.s2p");
    let out = geode(&[
        "driven",
        mixed_spec("mixed-ts", r_ohm, &[2.5], |_| {})
            .to_str()
            .unwrap(),
        "--touchstone",
        ts.to_str().unwrap(),
    ]);
    let msg = error_message(&out, "driven", "invalid_spec");
    assert!(
        msg.contains("--touchstone")
            && msg.contains("wave_ports[port_in]")
            && msg.contains("reference_ohm"),
        "{msg}"
    );
    assert!(!ts.exists(), "no file written");

    // `sweep.adaptive` with wave ports is supported since issue #774
    // (adaptive-vs-dense goldens: `tests/adaptive_sweep_golden.rs`), and
    // writes Touchstone once the wave port has a reference.
    let out = geode(&[
        "driven",
        mixed_spec("mixed-adaptive", r_ohm, &[2.0, 2.25, 2.5, 2.75, 3.0], |v| {
            v["sweep"] = serde_json::json!({ "adaptive": {} });
            v["wave_ports"][0]["reference_ohm"] = serde_json::json!(50.0);
        })
        .to_str()
        .unwrap(),
        "--touchstone",
        ts.to_str().unwrap(),
    ]);
    let v = json(&out);
    assert!(v["solver"]["adaptive"].is_object(), "{v}");
    let n_rows = v["results"].as_array().unwrap().len();
    assert_eq!(n_rows, 5);
    let text = std::fs::read_to_string(&ts).expect("touchstone written");
    assert!(text.contains("[Number of Ports] 2"), "{text}");
    assert!(text.contains("[Number of Frequencies] 5"), "{text}");
}

// ---------------------------------------------------------------------
// Conducting fills (issue #2024)
// ---------------------------------------------------------------------

/// Conductivity (S/m) of the conducting-fill specs: `σ_nat = σ·η₀·L ≈
/// 0.377`, i.e. `Im ε_eff = −σ_nat/k₀ ≈ −0.19` at k₀ = 2.
const SIGMA_FILL_S_M: f64 = 0.1;

/// The bar of issue #2024: a fill given as `conductivity_s_m` and as its
/// equivalent complex `eps_r` agree in `β` and `S` to this (absolute;
/// `|S| ≤ 1` and `β ~ k₀`).
const SIGMA_EQUIV_TOL: f64 = 1e-8;

/// The complex `eps_r` that `sigma` (S/m) is equivalent to at `k0`: the
/// volume's own `ε_r − jσ_nat/k₀` with `σ_nat = σ·η₀·L_unit`.
fn eps_r_of_sigma(sigma_s_m: f64, k0: f64) -> serde_json::Value {
    let im = -(sigma_s_m * geode_core::constants::ETA_0_OHM * LENGTH_UNIT_M) / k0;
    serde_json::json!([1.0, im])
}

/// The two-wave-port spec on the committed fixture (the issue's case:
/// `length_unit_m = 0.01`, PEC `walls`, one mode per port) with
/// `materials`, `edit`ed.
fn conducting_spec(
    name: &str,
    k0s: &[f64],
    materials: serde_json::Value,
    edit: impl FnOnce(&mut serde_json::Value),
) -> ScratchFile {
    let dir = scratch(name);
    let mut v = serde_json::json!({
        "schema_version": 1,
        "mesh": { "path": committed_waveguide_mesh().display().to_string(),
                  "length_unit_m": LENGTH_UNIT_M },
        "boundary_conditions": { "pec": ["walls"] },
        "materials": materials,
        "wave_ports": [
            { "physical_group": "port_in" },
            { "physical_group": "port_out" }
        ],
        "frequencies": { "unit": "k0", "values": k0s }
    });
    edit(&mut v);
    ScratchFile::write_in(dir, "spec.json", serde_json::to_string_pretty(&v).unwrap())
}

fn sigma_material(sigma_s_m: f64) -> serde_json::Value {
    serde_json::json!([{ "physical_group": "guide", "eps_r": [1.0, 0.0], "conductivity_s_m": sigma_s_m }])
}

/// The filled TE₁₀ `β = √(k₀²ε − k_c²)` on the solver's outgoing branch.
fn beta_in(k0: f64, eps: faer::c64, k_c: f64) -> faer::c64 {
    geode_core::analytic::waveguide::beta_outgoing_filled(k0, eps, 1.0, 1.0, k_c)
}

/// Asserts, row by row, that the σ run's `β` is the filled `β` of the
/// complex `eps_r` equivalent at that row's own `k₀`, and that its `β` and
/// S match the complex-ε runs' (one per frequency) within
/// [`SIGMA_EQUIV_TOL`]; prints the worst differences.
fn assert_same_as_complex_eps(
    sigma_run: &serde_json::Value,
    complex_runs: &[&serde_json::Value],
    what: &str,
) {
    let k_c = f64_at(&sigma_run["wave_ports"][0]["modes"][0]["k_c"]);
    let rows = sigma_run["results"].as_array().unwrap();
    assert_eq!(
        rows.len(),
        complex_runs.len(),
        "{what}: one complex-ε run per frequency"
    );
    let (mut worst_beta, mut worst_s) = (0.0_f64, 0.0_f64);
    for (r, cx) in rows.iter().zip(complex_runs) {
        let k0 = f64_at(&r["k0"]);
        let e = eps_r_of_sigma(SIGMA_FILL_S_M, k0);
        let eps = faer::c64::new(f64_at(&e[0]), f64_at(&e[1]));
        assert_eq!(
            f64_at(&cx["results"][0]["k0"]),
            k0,
            "{what}: frequencies match"
        );
        let got = faer::c64::new(
            f64_at(&r["wave_channels"][0]["beta"][0]),
            f64_at(&r["wave_channels"][0]["beta"][1]),
        );
        assert!(
            (got - beta_in(k0, eps, k_c)).norm() < 1e-12,
            "{what}: k0 = {k0}: β {got} vs the filled β"
        );
        let (s, _) = s_matrix(r);
        let (sc, _) = s_matrix(&cx["results"][0]);
        let beta_cx = faer::c64::new(
            f64_at(&cx["results"][0]["wave_channels"][0]["beta"][0]),
            f64_at(&cx["results"][0]["wave_channels"][0]["beta"][1]),
        );
        worst_beta = worst_beta.max((got - beta_cx).norm());
        for (a, b) in s.iter().zip(&sc) {
            worst_s = worst_s.max((a - b).norm());
        }
    }
    eprintln!("{what}: σ vs complex ε → max |Δβ| = {worst_beta:.2e}, max |ΔS| = {worst_s:.2e}");
    assert!(
        worst_beta < SIGMA_EQUIV_TOL,
        "{what}: |Δβ| = {worst_beta:.2e}"
    );
    assert!(worst_s < SIGMA_EQUIV_TOL, "{what}: |ΔS| = {worst_s:.2e}");
}

#[test]
fn conducting_fill_matches_the_equivalent_complex_eps() {
    // (a) The issue's reproduction: k₀ = 2 (the complex-ε row's
    // β = 1.276813 − 0.295055j) and a second frequency, each against the
    // complex `eps_r` of its own k₀. Before the fix the port returned the
    // vacuum β = 1.242253 at k₀ = 2 (|S11| 0.17 against 0.0042).
    let k0s = [2.0, 2.5];
    let sigma_run = json(&geode(&[
        "driven",
        conducting_spec(
            "conducting-sigma",
            &k0s,
            sigma_material(SIGMA_FILL_S_M),
            |_| {},
        )
        .to_str()
        .unwrap(),
    ]));
    let complex_runs: Vec<serde_json::Value> = k0s
        .iter()
        .map(|&k0| {
            let materials = serde_json::json!([{ "physical_group": "guide", "eps_r": eps_r_of_sigma(SIGMA_FILL_S_M, k0) }]);
            json(&geode(&[
                "driven",
                conducting_spec(&format!("conducting-eps-{k0}"), &[k0], materials, |_| {})
                    .to_str()
                    .unwrap(),
            ]))
        })
        .collect();
    let refs: Vec<&serde_json::Value> = complex_runs.iter().collect();
    assert_same_as_complex_eps(&sigma_run, &refs, "dense");
    let beta = &sigma_run["results"][0]["wave_channels"][0]["beta"];
    assert!(
        (f64_at(&beta[0]) - 1.276813).abs() < 1e-5 && (f64_at(&beta[1]) + 0.295055).abs() < 1e-5,
        "β at k₀ = 2: {beta:?}"
    );
    // A conducting port is a lossy one: its rows carry the measured σ_max.
    for r in sigma_run["results"].as_array().unwrap() {
        assert!(r["sigma_max"].is_number(), "{r}");
        assert_eq!(r["wave_channels"][0]["propagating"], true);
    }
    // `check` echoes the fill as the material it is written as.
    let c = json(&geode(&[
        "check",
        conducting_spec(
            "conducting-check",
            &k0s,
            sigma_material(SIGMA_FILL_S_M),
            |_| {},
        )
        .to_str()
        .unwrap(),
    ]));
    let medium = &c["wave_ports"][1]["medium"];
    assert_eq!(medium["physical_groups"], serde_json::json!(["guide"]));
    assert_eq!(medium["eps_r_t"], serde_json::json!([1.0, 0.0]));

    // (b) `sweep.adaptive`: the port fill is `ε_t − jσ/ω` at every row's
    // own frequency, not the first one's, and the reduced rows are the
    // dense rows.
    let grid = [2.0, 2.1, 2.2, 2.3, 2.4, 2.5];
    let dense = json(&geode(&[
        "driven",
        conducting_spec(
            "conducting-dense",
            &grid,
            sigma_material(SIGMA_FILL_S_M),
            |_| {},
        )
        .to_str()
        .unwrap(),
    ]));
    let adaptive = json(&geode(&[
        "driven",
        conducting_spec(
            "conducting-adaptive",
            &grid,
            sigma_material(SIGMA_FILL_S_M),
            |v| {
                v["sweep"] = serde_json::json!({ "adaptive": {} });
            },
        )
        .to_str()
        .unwrap(),
    ]));
    let stats = &adaptive["solver"]["adaptive"];
    assert!(
        stats["n_interpolated"].as_u64().unwrap() > 0,
        "rows went through the ROM: {stats}"
    );
    let k_c = f64_at(&adaptive["wave_ports"][0]["modes"][0]["k_c"]);
    let (mut worst_beta, mut worst_s) = (0.0_f64, 0.0_f64);
    for (ra, rd) in adaptive["results"]
        .as_array()
        .unwrap()
        .iter()
        .zip(dense["results"].as_array().unwrap())
    {
        let k0 = f64_at(&ra["k0"]);
        let e = eps_r_of_sigma(SIGMA_FILL_S_M, k0);
        let eps = faer::c64::new(f64_at(&e[0]), f64_at(&e[1]));
        let b = &ra["wave_channels"][0]["beta"];
        let got = faer::c64::new(f64_at(&b[0]), f64_at(&b[1]));
        assert!(
            (got - beta_in(k0, eps, k_c)).norm() < 1e-12,
            "adaptive k0 = {k0}: β {got}"
        );
        worst_beta = worst_beta.max((got - beta_in(k0, eps, k_c)).norm());
        assert!(ra["residual_rel"].as_f64().unwrap() <= 1e-6);
        let (sa, _) = s_matrix(ra);
        let (sd, _) = s_matrix(rd);
        for (a, d) in sa.iter().zip(&sd) {
            worst_s = worst_s.max((a - d).norm());
        }
    }
    eprintln!("adaptive vs dense: max |Δβ| = {worst_beta:.2e}, max |ΔS| = {worst_s:.2e}");
    assert!(
        worst_s <= 1e-6,
        "adaptive rows are the dense rows: |ΔS| = {worst_s:.2e}"
    );
}

#[test]
fn a_port_face_whose_tets_differ_only_in_sigma_takes_the_hybrid_path() {
    // `left` conducts, `right` does not: the same ε on every tet, so the
    // face used to read as one fill and took a single tet's material.
    let k0s = [2.0, 2.5];
    let k0 = k0s[0];
    let conducting = serde_json::json!({ "physical_group": "left", "eps_r": [1.0, 0.0], "conductivity_s_m": SIGMA_FILL_S_M });
    let split = |name: &str, materials: serde_json::Value| {
        split_spec(name, |v| {
            v["materials"] = materials;
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": k0s });
        })
    };
    let check = |name: &str, materials: serde_json::Value| {
        json(&geode(&["check", split(name, materials).to_str().unwrap()]))
    };
    let plain = serde_json::json!({ "physical_group": "right", "eps_r": [1.0, 0.0] });
    let preview = check("sigma-split", serde_json::json!([conducting, plain]));
    let swapped = check(
        "sigma-split-swapped",
        serde_json::json!([
            { "physical_group": "left", "eps_r": [1.0, 0.0] },
            { "physical_group": "right", "eps_r": [1.0, 0.0], "conductivity_s_m": SIGMA_FILL_S_M }
        ]),
    );
    for (c, port) in [(&preview, 0), (&swapped, 1)] {
        let wp = &c["wave_ports"][port];
        assert_eq!(wp["route"], "hybrid");
        assert_eq!(wp["hybrid"]["reason"], "inhomogeneous");
        assert_eq!(wp["hybrid"]["lossy"], true);
        assert!(wp["medium"].is_null(), "no single medium: {}", wp["medium"]);
    }

    // The hybrid face sees each tet's own `ε − jσ/ω`: the same β and S as
    // the complex-ε description of the split guide.
    let sigma_run = json(&geode(&[
        "driven",
        split("sigma-split-driven", serde_json::json!([conducting, plain]))
            .to_str()
            .unwrap(),
    ]));
    for (i, expected_k0) in k0s.iter().enumerate() {
        let point = &preview["wave_ports"][0]["hybrid"]["frequencies"][i];
        let row = &sigma_run["results"][i];
        assert_eq!(f64_at(&point["k0"]), *expected_k0);
        assert_eq!(f64_at(&row["k0"]), *expected_k0);
        let checked = &point["channels"][0]["beta"];
        let driven = &row["wave_channels"][0]["beta"];
        assert!(f64_at(&driven[1]) < 0.0);
        for j in 0..2 {
            assert!(
                (f64_at(&checked[j]) - f64_at(&driven[j])).abs() < SIGMA_EQUIV_TOL,
                "k0 = {expected_k0}: check β = {checked}, driven β = {driven}"
            );
        }
    }
    let complex_run = json(&geode(&[
        "driven",
        split_spec("eps-split-driven", |v| {
            v["materials"] = serde_json::json!([
                { "physical_group": "left", "eps_r": eps_r_of_sigma(SIGMA_FILL_S_M, k0) },
                { "physical_group": "right", "eps_r": [1.0, 0.0] }
            ]);
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [k0] });
        })
        .to_str()
        .unwrap(),
    ]));
    let r = &sigma_run["results"][0];
    assert!(
        r["sigma_max"].is_number(),
        "a conducting hybrid face is lossy: {r}"
    );
    let row_err = |a: &serde_json::Value, b: &serde_json::Value| -> f64 {
        let c = |v: &serde_json::Value| faer::c64::new(f64_at(&v[0]), f64_at(&v[1]));
        let (sa, _) = s_matrix(a);
        let (sb, _) = s_matrix(b);
        sa.iter()
            .zip(&sb)
            .map(|(x, y)| (x - y).norm())
            .chain(std::iter::once(
                (c(&a["wave_channels"][0]["beta"]) - c(&b["wave_channels"][0]["beta"])).norm(),
            ))
            .fold(0.0, f64::max)
    };
    let err = row_err(r, &complex_run["results"][0]);
    eprintln!("σ-split hybrid vs complex-ε hybrid: max |Δ| = {err:.2e}");
    assert!(err < SIGMA_EQUIV_TOL, "hybrid σ vs complex ε: {err:.2e}");

    // ... while the same σ on both groups is one fill by value.
    let c = check(
        "sigma-same",
        serde_json::json!([
            { "physical_group": "left", "eps_r": [1.0, 0.0], "conductivity_s_m": SIGMA_FILL_S_M },
            { "physical_group": "right", "eps_r": [1.0, 0.0], "conductivity_s_m": SIGMA_FILL_S_M }
        ]),
    );
    let wp = &c["wave_ports"][0];
    assert_eq!(wp["route"], "geometric");
    assert_eq!(
        wp["medium"]["physical_groups"],
        serde_json::json!(["left", "right"])
    );
    assert_eq!(wp["medium"]["eps_r_t"], serde_json::json!([1.0, 0.0]));
}

// ---------------------------------------------------------------------
// Vacuum parity with the pre-#777 solver (issue #777)
// ---------------------------------------------------------------------

/// `to_bits` of every `S` entry (row-major, `[re, im]`) then every
/// `wave_channels[].beta` (`[re, im]`) of every report row.
fn report_bits(v: &serde_json::Value) -> Vec<u64> {
    let mut bits = Vec::new();
    for r in v["results"].as_array().unwrap() {
        let (s, _) = s_matrix(r);
        for z in s {
            bits.push(z.re.to_bits());
            bits.push(z.im.to_bits());
        }
        for ch in r["wave_channels"].as_array().unwrap() {
            bits.push(f64_at(&ch["beta"][0]).to_bits());
            bits.push(f64_at(&ch["beta"][1]).to_bits());
        }
    }
    bits
}

/// Relative tolerance of the vacuum golden comparison: normwise, i.e.
/// `|got − golden| ≤ 1e-10 · max_k |golden_k|` over one golden vector
/// (`S` entries are unit-bounded and `β ~ k₀`, so the scale is O(1)).
/// The goldens were recorded on macOS/aarch64; Linux x86_64 CI differs
/// by up to 1.35e-12 normwise (3.2e-12 absolute on the evanescent
/// channel's self-term, CI run 36934282686), which comes from the
/// platform's LU/SIMD stack. A filled-medium bug moves these entries by
/// O(1e-2) or more, so 1e-10 keeps ~8 orders of separation. Bit-exact
/// vacuum arithmetic is pinned platform-independently by the
/// geode-core unit test
/// `vacuum_medium_is_bit_identical_to_the_pre_fill_formulas`.
const VACUUM_GOLDEN_RTOL: f64 = 1e-10;

fn assert_matches_golden(name: &str, got: &[u64], want: &[u64]) {
    if std::env::var_os("GEODE_PRINT_VACUUM_GOLDEN").is_some() {
        eprintln!("const {name}: [u64; {}] = {got:#018x?};", got.len());
        return;
    }
    assert_eq!(got.len(), want.len(), "{name}: entry count");
    let scale = want
        .iter()
        .map(|&w| f64::from_bits(w).abs())
        .fold(0.0, f64::max);
    assert!(scale > 0.0, "{name}: all-zero golden");
    // Report the worst entry (not the first over tolerance) so a CI
    // failure shows the full platform spread.
    let (k, g, w) = got
        .iter()
        .zip(want)
        .enumerate()
        .map(|(k, (&g, &w))| (k, f64::from_bits(g), f64::from_bits(w)))
        .max_by(|a, b| (a.1 - a.2).abs().total_cmp(&(b.1 - b.2).abs()))
        .expect("non-empty golden");
    let worst = (g - w).abs() / scale;
    eprintln!("{name}: worst normwise deviation {worst:e} at [{k}]");
    assert!(
        worst <= VACUUM_GOLDEN_RTOL,
        "{name}[{k}]: {g} vs golden {w} (normwise |Δ|/scale = {worst:e} > {VACUUM_GOLDEN_RTOL:e})"
    );
}

#[test]
fn vacuum_wave_and_mixed_ports_match_the_pre_fill_solver() {
    // Goldens recorded on main @ 2843250 (macOS/aarch64), before the
    // filled-port medium (issue #777) existed: a vacuum port must
    // reproduce the pre-#777 S-parameters and β. PURE_WAVE_BITS was
    // re-recorded from converged port modes for issue #798 (see its doc). Compared to a tight
    // normwise relative tolerance (not `to_bits`) because the recorded
    // low-order bits depend on the platform's LU/SIMD stack; the
    // bit-exact vacuum-arithmetic guarantee lives in geode-core
    // (`vacuum_medium_is_bit_identical_to_the_pre_fill_formulas`).
    let pure = json(&geode(&[
        "driven",
        spec("bits-pure", |v| {
            v["wave_ports"][0]["n_modes"] = 2.into();
            v["wave_ports"][1]["n_modes"] = 2.into();
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [2.0, 2.5] });
        })
        .to_str()
        .unwrap(),
    ]));
    assert_matches_golden("PURE_WAVE_BITS", &report_bits(&pure), &PURE_WAVE_BITS);
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/waveguide_mixed_smoke.json");
    let mixed = json(&geode(&["driven", fixture.to_str().unwrap()]));
    assert_matches_golden("MIXED_BITS", &report_bits(&mixed), &MIXED_BITS);
}

/// Recorded with `GEODE_PRINT_VACUUM_GOLDEN=1`. First recorded on main @ 2843250
/// (pre-#777). Re-recorded for issue #798, which deliberately converges the
/// port-mode solve; the vacuum arithmetic is unchanged. The old bits recorded
/// an unconverged second port mode of the 8×4 face (the near-degenerate
/// TE₂₀/TE₀₁ pair) from a single unchecked Lanczos pass: relative residual
/// `3.595e-4`, eigenvalue `6.8e-10` (relative) off the full-Krylov reference.
/// That tail was wrong but deterministic, so every platform reproduced it.
/// The residual-checked solve converges the mode, which moves S by up to
/// `6e-9` normwise on every platform, so a converged solver cannot reproduce
/// the old bits at `1e-10`. The #777 guarantee this golden protects still
/// holds: `MIXED_BITS` is untouched (within `1.8e-15`), the tolerance is
/// unchanged, and `vacuum_medium_is_bit_identical_to_the_pre_fill_formulas`
/// in geode-core does not touch the mode solve.
///
/// Re-recorded again for issue #888 (the canonical wave-port mode gauge).
/// Port mode 2 of the 8×4 face is the TE₂₀ member of the TE₂₀ / TE₀₁ pair,
/// which is degenerate in the continuum (`k_c = π` for both on a `2 × 1`
/// guide) and split by the discretization (relative gap `6.5e-4` in `k_c²`
/// at p=1, `3.9e-8` in the p=2 solve of the same face, so the gauge
/// confirms the pair as one cluster; #892). The members of a degenerate cluster now share its mean cutoff,
/// so the port's modal term over the cluster does not depend on the basis
/// the gauge picks inside it. That moves this mode's `k_c²` from the lower
/// discrete value 9.69543 to the pair mean 9.69859, its evanescent `β` by
/// `3.6e-4` relative (`−1.85619j → −1.85704j` at `k₀ = 2.5`,
/// `−2.38651j → −2.38717j` at `k₀ = 2`), and its own reflection `|S₂₂|` from
/// `2.394e-2` to `2.380e-2` (`1.775e-2 → 1.753e-2`). Every other S entry
/// moves by at most `9.1e-7` (the mode-2 port-1 → port-2 entry, `0.1126628 →
/// 0.1126637` at `k₀ = 2.5`), and **no sign changed**: on this mesh both ports' TE₂₀ already matched
/// the canonical reference. The old value of this mode was not wrong, but
/// it was one arbitrary member of a split pair. `MIXED_BITS` (TE₁₀ only) is
/// unchanged to `8e-16`.
#[rustfmt::skip]
const PURE_WAVE_BITS: [u64; 80] = [
    0x3f6da8404153f400,
    0x3f3428e79dacee83,
    0xbf38a723206f6e5c,
    0xbf64dc31ce482928,
    0x3fb5ac8f21a45061,
    0xbfefe2885a54533a,
    0xbf43a663a3254a99,
    0x3f6489214bc8985a,
    0xbf38a723206f72bc,
    0xbf64dc31ce482d7e,
    0xbf985ecf10183b20,
    0xbedbd3e6a15b0aa5,
    0x3f43a663a3255de8,
    0xbf6489214bc88e77,
    0x3faf07242a019cb4,
    0x3ed9d3d04b00f94c,
    0x3fb5ac8f21a450a3,
    0xbfefe2885a545330,
    0x3f43a663a32554eb,
    0xbf6489214bc88bb5,
    0x3f6da8404153dc00,
    0x3f3428e79dafe86b,
    0x3f38a723206f4db0,
    0x3f64dc31ce4834f4,
    0xbf43a663a3255ae6,
    0x3f6489214bc88f92,
    0x3faf07242a019cb3,
    0x3ed9d3d04b00eb30,
    0x3f38a723206f61f4,
    0x3f64dc31ce482e36,
    0xbf985ecf10183ce0,
    0xbedbd3e6a15b1b65,
    0x3ff3e045303f78c6,
    0x0000000000000000,
    0x0000000000000000,
    0xc00318ed3bb7f897,
    0x3ff3e045303f78c6,
    0x0000000000000000,
    0x0000000000000000,
    0xc00318ed3bb7f897,
    0x3f81fe6742739980,
    0xbf8132e2b50f3cf1,
    0xbf691f252d550aa9,
    0xbf669a14dc4f8541,
    0xbfe61be716f463c8,
    0xbfe72186452db266,
    0xbf368bebbfd5c248,
    0x3f710097cae64b78,
    0xbf691f252d550a64,
    0xbf669a14dc4f86c4,
    0xbf91f220f05142c0,
    0xbef20466d20e304e,
    0x3f368bebbfd60c70,
    0xbf710097cae64c2d,
    0x3fbcd7874c56a695,
    0x3ee5ce245958b42e,
    0xbfe61be716f463d5,
    0xbfe72186452db261,
    0x3f368bebbfd60734,
    0xbf710097cae64c7c,
    0x3f81fe674273a200,
    0xbf8132e2b50f38a3,
    0x3f691f252d5502cd,
    0x3f669a14dc4f898d,
    0xbf368bebbfd61d84,
    0x3f710097cae6475f,
    0x3fbcd7874c56a688,
    0x3ee5ce245958a9ca,
    0x3f691f252d5506de,
    0x3f669a14dc4f83ce,
    0xbf91f220f05143e0,
    0xbef20466d20e2b26,
    0x3fff296b87009bc0,
    0x0000000000000000,
    0x0000000000000000,
    0xbffdb66c74a5e3af,
    0x3fff296b87009bc0,
    0x0000000000000000,
    0x0000000000000000,
    0xbffdb66c74a5e3af,
];
/// Recorded on main @ 2843250 (pre-#777): `tests/fixtures/waveguide_mixed_smoke.json`.
#[rustfmt::skip]
const MIXED_BITS: [u64; 30] = [
    0xbfb72eed02368c6f,
    0x3facb5a4f315ea1d,
    0x3fb342cabc9a0b52,
    0xbfec53f4d4f8e143,
    0x3fb342cabc9a0b40,
    0xbfec53f4d4f8e150,
    0x3fbd35d7243ad611,
    0x3f93b6d0c97136b1,
    0x3ff3e045303f78cf,
    0x0000000000000000,
    0xbfc5235bfee29fd7,
    0x3fb030c5dbd6fe9f,
    0xbfe3c5c493af052b,
    0xbfe4b07dba75813a,
    0xbfe3c5c493af0509,
    0xbfe4b07dba758140,
    0x3f8210ff9396aa80,
    0xbf7f9ff5b3822e47,
    0x3fff296b87009bc6,
    0x0000000000000000,
    0xbfc88a225c625020,
    0x3fb4e400e869692d,
    0xbfec83e33f67a4c5,
    0xbfafd5f430f974b6,
    0xbfec83e33f67a4c6,
    0xbfafd5f430f97463,
    0x3fa7570c0b887e21,
    0x3f70ae1587a6f6cc,
    0x400476b740d472a3,
    0x0000000000000000,
];

// ---------------------------------------------------------------------
// Wave ports with Leontovich / rough / Silver-Müller walls (issue #776)
// ---------------------------------------------------------------------

/// The lossy wall of the conductor-attenuation goldens: σ = 10⁴ S/m
/// (`δ ≈ 50 µm ≪ h = 2.5 mm`, and `α_c L ≈ 0.016` sits far above the
/// lossless guide's `|S11|²` floor). See geode-core's
/// `tests/wave_port_impedance_walls.rs` for the 16 × 8 × 8 tier.
const SIGMA_LOSSY_S_M: f64 = 1e4;
/// Hammerstad RMS roughness ≈ δ(9.54 GHz) of the lossy wall.
const RMS_M: f64 = 51.5e-6;

/// The two-port guide with every sidewall (`walls`) a Leontovich
/// conductor of `SIGMA_LOSSY_S_M` (and `roughness`, if given) — no PEC —
/// swept at k₀ ∈ {2.0, 2.5}, then `edit`ed.
fn lossy_spec(
    name: &str,
    roughness: Option<serde_json::Value>,
    edit: impl FnOnce(&mut serde_json::Value),
) -> ScratchFile {
    spec(name, |v| {
        let mut wall = serde_json::json!({
            "physical_group": "walls",
            "conductivity_s_m": SIGMA_LOSSY_S_M
        });
        if let Some(r) = roughness {
            wall["roughness"] = r;
        }
        v["boundary_conditions"] = serde_json::json!({ "pec": [], "leontovich": [wall] });
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [2.0, 2.5] });
        edit(v);
    })
}

fn sigma_lossy_nat() -> f64 {
    SIGMA_LOSSY_S_M * geode_core::constants::ETA_0_OHM * LENGTH_UNIT_M
}

/// `(k₀, α̂_21, α̂_pb)` of a two-port row (natural units, per mesh unit),
/// asserting reciprocity and passivity.
fn row_alphas(r: &serde_json::Value) -> (f64, f64, f64) {
    let (s, n) = s_matrix(r);
    assert_eq!(n, 2);
    let k0 = f64_at(&r["k0"]);
    let recip = (s[1] - s[2]).norm() / s[2].norm();
    assert!(recip <= 1e-10, "k0 = {k0}: |S12 − S21|/|S21| = {recip:e}");
    let p = s[0].norm_sqr() + s[2].norm_sqr();
    assert!(p < 1.0, "k0 = {k0}: lossy walls are passive (P = {p})");
    (k0, -s[2].norm().ln() / LEN, -p.ln() / (2.0 * LEN))
}

#[test]
fn leontovich_walled_guide_follows_te10_alpha_c() {
    use geode_core::analytic::waveguide::te10_conductor_attenuation;
    let v = json(&geode(&[
        "driven",
        lossy_spec("leon", None, |_| {}).to_str().unwrap(),
    ]));
    for r in v["results"].as_array().unwrap() {
        assert!(r.get("roughness_k").is_none(), "smooth wall reports no K");
        let (k0, a21, apb) = row_alphas(r);
        let want = te10_conductor_attenuation(A, B_DIM, k0, 1.0, sigma_lossy_nat());
        let (e21, epb) = (a21 / want - 1.0, apb / want - 1.0);
        eprintln!(
            "8×4×4 smooth k0 = {k0}: α̂_21 {:+.2}%, α̂_pb {:+.2}% vs Pozar 3.96",
            100.0 * e21,
            100.0 * epb
        );
        assert!(e21.abs() <= 0.07 && epb.abs() <= 0.07);
    }
}

#[test]
fn filled_leontovich_walled_guide_follows_te10_alpha_c() {
    // A lossless ε_r = 2.2 fill (filled wave ports, #777) composes with
    // the lossy walls; α_c depends on ε through k, η and β. 7 / 8 GHz.
    use geode_core::analytic::waveguide::te10_conductor_attenuation;
    let file = lossy_spec("leon-filled", None, |v| {
        v["materials"] =
            serde_json::json!([{ "physical_group": "guide", "eps_r": [EPS_FILL, 0.0] }]);
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [1.467, 1.677] });
    });
    let out = json(&geode(&["driven", file.to_str().unwrap()]));
    for r in out["results"].as_array().unwrap() {
        let (k0, a21, apb) = row_alphas(r);
        let want = te10_conductor_attenuation(A, B_DIM, k0, EPS_FILL, sigma_lossy_nat());
        let (e21, epb) = (a21 / want - 1.0, apb / want - 1.0);
        eprintln!(
            "8×4×4 smooth ε_r = 2.2 k0 = {k0}: α̂_21 {:+.2}%, α̂_pb {:+.2}% vs Pozar 3.96",
            100.0 * e21,
            100.0 * epb
        );
        assert!(e21.abs() <= 0.07 && epb.abs() <= 0.07);
    }
}

#[test]
fn rough_walled_guide_scales_alpha_by_the_reported_k() {
    use geode_core::analytic::waveguide::te10_conductor_attenuation;
    use geode_core::driven::solve::SurfaceRoughness;
    let smooth = json(&geode(&[
        "driven",
        lossy_spec("smooth", None, |_| {}).to_str().unwrap(),
    ]));
    let rough = json(&geode(&[
        "driven",
        lossy_spec(
            "rough",
            Some(serde_json::json!({ "model": "hammerstad", "rms_m": RMS_M })),
            |_| {},
        )
        .to_str()
        .unwrap(),
    ]));
    let model = SurfaceRoughness::HammerstadJensen {
        rms: RMS_M / LENGTH_UNIT_M,
    };
    let rows = smooth["results"]
        .as_array()
        .unwrap()
        .iter()
        .zip(rough["results"].as_array().unwrap());
    let mut ks = Vec::new();
    for (s, r) in rows {
        // K(f) is echoed per row, evaluated at that row's frequency.
        let rk = r["roughness_k"].as_array().expect("roughness_k");
        assert_eq!(rk.len(), 1);
        assert_eq!(rk[0]["physical_group"], "walls");
        let k = f64_at(&rk[0]["k"]);
        let (k0, _, a_s) = row_alphas(s);
        let want_k = model.loss_factor(k0, sigma_lossy_nat());
        assert!((k - want_k).abs() <= 1e-15 * want_k, "K = {k} vs {want_k}");
        ks.push(k);
        let (_, r21, r_pb) = row_alphas(r);
        let want = k * te10_conductor_attenuation(A, B_DIM, k0, 1.0, sigma_lossy_nat());
        let ratio = (r_pb / a_s) / k - 1.0;
        eprintln!(
            "8×4×4 rough k0 = {k0}: K = {k:.4}; α̂_21 {:+.2}%, α̂_pb {:+.2}% vs K·α_c; \
             α̂_rough/α̂_smooth vs K {:+.2}%",
            100.0 * (r21 / want - 1.0),
            100.0 * (r_pb / want - 1.0),
            100.0 * ratio
        );
        assert!(ratio.abs() <= 0.02);
        assert!((r21 / want - 1.0).abs() <= 0.07 && (r_pb / want - 1.0).abs() <= 0.07);
    }
    assert!(ks[1] > ks[0] + 0.03, "K(f) per frequency: {ks:?}");
}

#[test]
fn silver_muller_end_cap_loads_te10_analytically() {
    // PEC walls, one TE10 port on `port_in`, a Silver-Müller (Z_s = η₀)
    // cap on `port_out`: |S11| = |(1 − Z_TE)/(1 + Z_TE)|, independent of
    // L. The cap shares no edge with the port rim, so it is accepted.
    let file = spec("sm-cap", |v| {
        v["wave_ports"] = serde_json::json!([{ "physical_group": "port_in" }]);
        v["boundary_conditions"]["silver_muller"] = serde_json::json!(["port_out"]);
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [2.0, 2.5] });
    });
    json(&geode(&["check", file.to_str().unwrap()]));
    let v = json(&geode(&["driven", file.to_str().unwrap()]));
    for r in v["results"].as_array().unwrap() {
        let (s, n) = s_matrix(r);
        assert_eq!(n, 1);
        let k0 = f64_at(&r["k0"]);
        let want = ((1.0 - z_te(k0)) / (1.0 + z_te(k0))).abs();
        let e = s[0].norm() / want - 1.0;
        eprintln!(
            "8×4×4 SM end cap k0 = {k0}: |S11| = {:.4} vs {want:.4} ({:+.2}%)",
            s[0].norm(),
            100.0 * e
        );
        assert!(e.abs() <= 0.08);
    }
}

#[test]
fn silver_muller_wall_on_a_wave_port_rim_is_invalid_spec() {
    // SM sidewalls touch both port rims: the PEC-rim port mode is not a
    // model of an open aperture, so the mesh-level rule rejects it.
    let out = geode(&[
        "check",
        spec("sm-rim", |v| {
            v["boundary_conditions"] = serde_json::json!({ "pec": [], "silver_muller": ["walls"] });
        })
        .to_str()
        .unwrap(),
    ]);
    let msg = error_message(&out, "check", "invalid_spec");
    assert!(
        msg.contains("Silver-Müller wall `walls`")
            && msg.contains("wave port `port_in`")
            && msg.contains("rim"),
        "{msg}"
    );
    // (SM on a cap that touches no port rim is accepted: see
    // `silver_muller_end_cap_loads_te10_analytically`.)
}

#[test]
fn mixed_ports_compose_with_leontovich_walls() {
    // The mixed path always took `surfaces`; this proves the validation
    // no longer blocks it: solves, reciprocal, passive.
    let file = mixed_spec("mixed-leon", 242.1, &[2.0, 2.5], |v| {
        v["boundary_conditions"] = serde_json::json!({
            "pec": [],
            "leontovich": [{ "physical_group": "walls", "conductivity_s_m": SIGMA_LOSSY_S_M }]
        });
    });
    let v = json(&geode(&["driven", file.to_str().unwrap()]));
    for r in v["results"].as_array().unwrap() {
        let (s, n) = s_matrix(r);
        assert_eq!(n, 2);
        assert!(reciprocity_err(&s, n) < 1e-8, "reciprocity");
        let sig = sigma_max_2x2(&s);
        assert!(sig < 1.0, "passivity: σ_max = {sig}");
    }
}

// ---------------------------------------------------------------------
// TM cutoff guard (issue #808): wave ports carry TE modes only
// ---------------------------------------------------------------------

/// Analytic TM₁₁ of the `A × B_DIM` guide (k₀ per mesh unit).
fn tm11() -> f64 {
    use std::f64::consts::PI;
    ((PI / A).powi(2) + (PI / B_DIM).powi(2)).sqrt()
}

/// k₀ → Hz on the `LENGTH_UNIT_M` mesh.
fn k0_hz(k0: f64) -> f64 {
    k0 * geode_core::constants::C_M_PER_S / (2.0 * std::f64::consts::PI * LENGTH_UNIT_M)
}

/// The number (Hz) right after `prefix` in `msg`.
fn hz_after(msg: &str, prefix: &str) -> f64 {
    let rest = &msg[msg
        .find(prefix)
        .unwrap_or_else(|| panic!("no `{prefix}` in {msg}"))
        + prefix.len()..];
    let end = rest
        .find(" Hz")
        .unwrap_or_else(|| panic!("no Hz after `{prefix}` in {msg}"));
    rest[..end]
        .parse()
        .unwrap_or_else(|e| panic!("`{}`: {e}", &rest[..end]))
}

/// The message of a rejected TM sweep names the port, the TM limit in Hz,
/// the first offending frequency in Hz and the TM / hybrid issues.
fn assert_tm_rejection(msg: &str, port: &str, cut_hz: f64, offending_k0: f64) {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
    assert!(
        msg.contains(&format!("wave port `{port}`"))
            && close(hz_after(msg, "the port's TM limit "), cut_hz)
            && close(hz_after(msg, "the sweep frequency "), k0_hz(offending_k0))
            && msg.contains("TE modes only")
            && msg.contains("#778")
            && msg.contains("#804"),
        "{msg}\n(want limit {cut_hz:e} Hz, offending k0 = {offending_k0})"
    );
}

/// The guard's margin `δ` (`geode_core::driven::ports::TM_GUARD_MARGIN`).
const TM_MARGIN: f64 = 0.05;

#[test]
fn check_reports_the_tm_cutoff_and_accepts_a_sweep_below_it() {
    // The default spec (k0 = 2.5) sits below TM11 = 3.512: accepted, and
    // `check` echoes the face's P1 value (3.661 on this coarse 8 × 4 face,
    // a Rayleigh-Ritz upper bound), its extrapolation to the continuum
    // (≈ TM11) and the sweep limit (1 − δ)·k_c^TM.
    let v = json(&geode(&[
        "check",
        spec("tm-below", |_| {}).to_str().unwrap(),
    ]));
    for p in v["wave_ports"].as_array().unwrap() {
        let k_face = f64_at(&p["tm_k_c_face"]);
        assert!((k_face - 3.6611).abs() < 1e-4, "face k_c^TM = {k_face}");
        let k_c = f64_at(&p["tm_k_c"]);
        assert!((k_c - tm11()).abs() < 1e-3 * tm11(), "k_c^TM = {k_c}");
        let hz = f64_at(&p["tm_limit_hz"]);
        let want = k0_hz((1.0 - TM_MARGIN) * k_c);
        assert!(
            (hz - want).abs() < 1e-9 * want,
            "vacuum: limit {hz} vs {want}"
        );
    }
    // A filled guide reports the filled limit (1 − δ)·k_c^TM/√ε.
    let filled = json(&geode(&[
        "check",
        spec("tm-below-filled", |v| {
            v["materials"] =
                serde_json::json!([{ "physical_group": "guide", "eps_r": [2.2, 0.0] }]);
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [1.6] });
        })
        .to_str()
        .unwrap(),
    ]));
    let p = &filled["wave_ports"][0];
    let want = k0_hz((1.0 - TM_MARGIN) * f64_at(&p["tm_k_c"]) / 2.2_f64.sqrt());
    assert!((f64_at(&p["tm_limit_hz"]) - want).abs() < 1e-9 * want);
}

#[test]
fn a_sweep_reaching_tm11_is_invalid_spec_in_check_and_driven() {
    let probe = json(&geode(&[
        "check",
        spec("tm-probe", |_| {}).to_str().unwrap(),
    ]));
    let cut_hz = f64_at(&probe["wave_ports"][0]["tm_limit_hz"]);
    let limit_k0 = (1.0 - TM_MARGIN) * f64_at(&probe["wave_ports"][0]["tm_k_c"]);
    // Below / exactly at / above the TM limit: the first offending
    // frequency (in sweep order) is named, here the 2nd entry.
    let k0s = [2.5, 4.0, 3.0, 4.5];
    for cmd in ["check", "driven"] {
        let file = spec(&format!("tm-cross-{cmd}"), |v| {
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": k0s });
        });
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert_tm_rejection(&msg, "port_in", cut_hz, 4.0);
    }
    // At the limit itself (`≥`): rejected.
    let file = spec("tm-at", |v| {
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [limit_k0] });
    });
    let msg = error_message(
        &geode(&["check", file.to_str().unwrap()]),
        "check",
        "invalid_spec",
    );
    assert!(msg.contains("TM limit"), "{msg}");
    // Just below it: accepted.
    let file = spec("tm-just-below", |v| {
        v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [0.999 * limit_k0] });
    });
    json(&geode(&["check", file.to_str().unwrap()]));
}

/// Judge, PR #811: the face P1 value (3.661 on this 8 × 4 face) is above
/// the 3-D lowest-order Nédélec model's own TM₁₁ cutoff — 3.349 for one
/// tet layer of 0.5, 3.494 for two, against the analytic 3.512
/// (`geode-core` `tests/wave_port.rs`,
/// `tm_guard_sits_below_the_3d_nedelec_tm11_cutoff`). The first guard
/// accepted every k0 < 3.661, so k0 = 3.4 — where the 3-D model's TM₁₁
/// already propagates — passed. The limit is now
/// `(1 − δ)·k_extrapolated` ≈ 3.337, below every measured 3-D value.
#[test]
fn a_sweep_between_the_3d_and_face_tm_cutoffs_is_now_rejected() {
    let k0 = 3.4;
    assert!(k0 > 3.349 * 1.01 && k0 < 3.6611);
    let probe = json(&geode(&[
        "check",
        spec("tm-gap-probe", |_| {}).to_str().unwrap(),
    ]));
    let p = &probe["wave_ports"][0];
    assert!(
        f64_at(&p["tm_k_c_face"]) > k0,
        "the old guard admitted {k0}"
    );
    let limit_k0 = (1.0 - TM_MARGIN) * f64_at(&p["tm_k_c"]);
    assert!(
        limit_k0 < 3.349,
        "limit {limit_k0} above the 3-D TM11 3.349"
    );
    for cmd in ["check", "driven"] {
        let file = spec(&format!("tm-gap-{cmd}"), |v| {
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [2.5, k0] });
        });
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert_tm_rejection(&msg, "port_in", f64_at(&p["tm_limit_hz"]), k0);
    }
}

/// A two-port spec on an `nx × ny` face over `nz` tet layers of a
/// `2 × 1 × len` guide (issue #824: a fine face over a coarse axial mesh).
fn axial_spec(
    name: &str,
    (nx, ny, nz, len): (usize, usize, usize, f64),
    k0: &[f64],
) -> ScratchFile {
    guide_spec(
        name,
        &extruded_rect_waveguide_mesh(nx, ny, nz, A, B_DIM, len),
        k0,
    )
}

/// The two-port spec of [`axial_spec`] on the guide mesh `g`.
fn guide_spec(name: &str, g: &ExtrudedWaveguideMesh, k0: &[f64]) -> ScratchFile {
    let dir = scratch(name);
    let msh = write_msh(
        &g.mesh.nodes,
        &g.mesh.tets,
        &[
            (11, "port_in", &g.port1_faces),
            (12, "port_out", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
        ],
    );
    let mesh = dir.join("waveguide.msh");
    std::fs::write(&mesh, msh).unwrap();
    two_port_spec(dir, &mesh, k0)
}

/// The two-port spec of [`guide_spec`] on the guide mesh file `mesh`
/// (groups `port_in`, `port_out`, `walls`), sweeping `k0`.
fn two_port_spec(dir: Scratch, mesh: &std::path::Path, k0: &[f64]) -> ScratchFile {
    let v = serde_json::json!({
        "schema_version": 1,
        "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
        "boundary_conditions": { "pec": ["walls"] },
        "wave_ports": [
            { "physical_group": "port_in" },
            { "physical_group": "port_out" }
        ],
        "frequencies": { "unit": "k0", "values": k0 }
    });
    ScratchFile::write_in(dir, "spec.json", serde_json::to_string_pretty(&v).unwrap())
}

/// `g` with both port faces refined `rounds` times (`0`: `g` itself),
/// written as `name.msh` with the groups of [`guide_spec`] (Epic #835
/// Phase 5, issue #1898). Each round bisects, with its closure, every tet
/// behind a face triangle of either port — the port-accuracy marks of the
/// adaptive loop (`geode_core::adapt::port_marking::PortFaceOwners`) —
/// through the core's bisection, and the result goes through the writer of
/// an `adaptive_mesh` run's final mesh. A geometric wave port cannot take
/// an `adaptive_mesh` spec (it has no port-accuracy estimate to mark from),
/// so this is how its face gets refined for the TM-guard golden.
fn write_face_refined_guide(
    dir: &std::path::Path,
    name: &str,
    g: &ExtrudedWaveguideMesh,
    rounds: usize,
) -> PathBuf {
    use geode_core::adapt::port_marking::PortFaceOwners;
    use geode_core::adapt::refine::{RefineOpts, refine};
    use geode_core::mesh::{TaggedTetMesh, write_tagged_tet_mesh};

    let tags = |tris: &[[u32; 3]], tag: i32| std::iter::repeat_n(tag, tris.len());
    let mut mesh = TaggedTetMesh {
        mesh: g.mesh.clone(),
        tet_physical_tags: vec![1; g.mesh.n_tets()],
        boundary_triangles: g
            .port1_faces
            .iter()
            .chain(&g.port2_faces)
            .chain(&g.sidewall_faces)
            .copied()
            .collect(),
        triangle_physical_tags: tags(&g.port1_faces, 11)
            .chain(tags(&g.port2_faces, 12))
            .chain(tags(&g.sidewall_faces, 13))
            .collect(),
    };
    mesh.mesh.physical_groups = [
        (3, 1, "guide"),
        (2, 11, "port_in"),
        (2, 12, "port_out"),
        (2, 13, "walls"),
    ]
    .into_iter()
    .map(|(dim, tag, name)| ((dim, tag), name.to_string()))
    .collect();
    for _ in 0..rounds {
        let mut marks = Vec::new();
        for tag in [11, 12] {
            let owners = PortFaceOwners::new(&mesh.mesh, &mesh.triangles_with_tag(tag)).unwrap();
            marks.extend_from_slice(owners.tet_of_tri());
        }
        marks.sort_unstable();
        marks.dedup();
        mesh = refine(&mesh, &marks, &RefineOpts::default()).unwrap().mesh;
    }
    let path = dir.join(format!("{name}.msh"));
    let text = write_tagged_tet_mesh(&mesh).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// The number right after `prefix` in `msg` (up to the next space).
fn number_after(msg: &str, prefix: &str) -> f64 {
    let rest = &msg[msg
        .find(prefix)
        .unwrap_or_else(|| panic!("no `{prefix}` in {msg}"))
        + prefix.len()..];
    let end = rest.find(' ').unwrap_or(rest.len());
    rest[..end]
        .parse()
        .unwrap_or_else(|e| panic!("`{}`: {e}", &rest[..end]))
}

/// Issue #824 (Judge, PR #811 re-review): the 3-D model's TM cutoff is
/// set by the axial spacing `k_c·h_z`, not the axial / in-face ratio. A
/// 16 × 8 face over tet layers of `h_z = 0.5` has a 3-D TM₁₁₀ of 3.318
/// (`geode-core` `tests/wave_port.rs`,
/// `mesh_aware_tm_guard_covers_fine_faces_over_a_coarse_axial_mesh`),
/// below the fixed-5 % limit 3.337. The margin now reads `h_n` off the
/// guide near the port: `0.025·(3.512·0.5)²` = 7.7 %, limit 3.24.
#[test]
fn a_fine_face_over_a_coarse_axial_mesh_widens_the_tm_margin() {
    let mesh = (16, 8, 2, 1.0);
    let probe = geode(&[
        "check",
        axial_spec("axial-probe", mesh, &[2.5]).to_str().unwrap(),
    ]);
    // k·h_n = 1.25 at the top frequency: no warning.
    assert!(
        !String::from_utf8_lossy(&probe.stderr).contains("warning:"),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe = json(&probe);
    let p = &probe["wave_ports"][0];
    assert!(p.get("tm_warning").is_none(), "{p:#}");
    assert!(
        (f64_at(&p["tm_axial_spacing"]) - 0.5).abs() < 1e-12,
        "{p:#}"
    );
    let k_c = f64_at(&p["tm_k_c"]);
    let margin = f64_at(&p["tm_margin"]);
    assert!(
        (margin - 0.025 * (k_c * 0.5).powi(2)).abs() < 1e-12,
        "margin {margin}"
    );
    let limit_hz = f64_at(&p["tm_limit_hz"]);
    let limit_k0 = (1.0 - margin) * k_c;
    assert!((limit_hz - k0_hz(limit_k0)).abs() <= 1e-12 * limit_hz);
    // Below the measured 3-D TM110 of this face and spacing (3.318) —
    // where the fixed 5 % was not.
    assert!(
        limit_k0 < 3.318 && (1.0 - TM_MARGIN) * k_c > 3.318,
        "{limit_k0}"
    );

    // k0 = 3.33 (inside the old window [3.318, 3.337)): rejected, with
    // the axial spacing that would admit it.
    let k0 = 3.33;
    for cmd in ["check", "driven"] {
        let file = axial_spec(&format!("axial-gap-{cmd}"), mesh, &[2.5, k0]);
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert_tm_rejection(&msg, "port_in", limit_hz, k0);
        assert!(
            msg.contains("widened from 5 % because the tets of the guide within")
                && msg.contains("span up to h_n = 0.5"),
            "{msg}"
        );
        // (1 − 0.025·(k_c·h)²)·k_c = k0.
        let want_h = ((1.0 - k0 / k_c) / 0.025).sqrt() / k_c;
        let h = number_after(
            &msg,
            "refine the mesh along the guide feeding port `port_in` to h ≤ ",
        );
        assert!(msg.contains("not only at the face"), "{msg}");
        assert!((h - want_h).abs() < 1e-5 && h < 0.5, "h ≤ {h} vs {want_h}");
    }
    // Above the base 5 % limit no axial refinement helps: lower the sweep.
    let file = axial_spec("axial-above", mesh, &[3.4]);
    let msg = error_message(
        &geode(&["check", file.to_str().unwrap()]),
        "check",
        "invalid_spec",
    );
    assert_tm_rejection(&msg, "port_in", limit_hz, 3.4);
    assert!(msg.contains("restores the 5 % margin"), "{msg}");
    assert!(!msg.contains("to raise the limit above"), "{msg}");
}

/// Issue #824: a sweep the widened guard admits but whose top frequency
/// spans `k·h_n > √(0.05/0.025)` ≈ 1.41 per axial cell is run, with a
/// warning on stderr and in `wave_ports[].tm_warning` naming the spacing
/// to refine to. The re-review's three faces over one layer of 0.5 all
/// get it, and their limit sits below their 3-D TM₁₁₀ (3.327 / 3.318 /
/// 3.312).
#[test]
fn a_coarse_axial_mesh_at_the_top_sweep_frequency_warns_with_the_refinement() {
    let k0 = 3.2;
    let want_h = 2f64.sqrt() / k0;
    for ((nx, ny), k3d) in [((12, 6), 3.327), ((16, 8), 3.318), ((24, 12), 3.312)] {
        let file = axial_spec(&format!("axial-warn-{nx}"), (nx, ny, 1, 0.5), &[2.5, k0]);
        let out = geode(&["check", file.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let v = json(&out);
        for (i, p) in v["wave_ports"].as_array().unwrap().iter().enumerate() {
            let port = ["port_in", "port_out"][i];
            assert!(f64_at(&p["tm_limit_hz"]) < k0_hz(k3d), "{nx}x{ny}: {p:#}");
            let w = p["tm_warning"].as_str().expect("tm_warning");
            assert!(
                stderr.contains(&format!("warning: {w}")),
                "{nx}x{ny}: {stderr}"
            );
            assert!(w.starts_with(&format!("wave port `{port}`: coarse mesh along the guide")));
            assert!(w.contains("h_n = 0.5"), "{w}");
            let h = number_after(
                w,
                &format!("Refine the mesh along the guide feeding port `{port}` to h ≤ "),
            );
            assert!(w.contains("not only at the face"), "{w}");
            assert!((h - want_h).abs() < 1e-6, "{w}");
            assert!(
                (hz_after(w, "TM limit ") - f64_at(&p["tm_limit_hz"])).abs()
                    < 1e-9 * f64_at(&p["tm_limit_hz"]),
                "{w}"
            );
        }
    }
    // `driven` runs it and warns the same way.
    let file = axial_spec("axial-warn-driven", (12, 6, 1, 0.5), &[2.5, k0]);
    let out = geode(&["driven", file.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let v = json(&out);
    assert_eq!(v["results"].as_array().unwrap().len(), 2);
    let w = v["wave_ports"][0]["tm_warning"]
        .as_str()
        .expect("tm_warning");
    assert!(stderr.contains(&format!("warning: {w}")), "{stderr}");
}

/// The long-coarse-guide warning of the `i`-th wave port in `v`'s report,
/// if any (issue #1005): its line of `wave_ports[].tm_warning`.
fn long_guide_warning(v: &serde_json::Value, i: usize) -> Option<String> {
    v["wave_ports"][i]["tm_warning"]
        .as_str()
        .and_then(|w| w.lines().find(|l| l.contains("long, coarse guide")))
        .map(str::to_string)
}

/// Issue #1005 (operator ruling: warn, do not reject): a `2 × 1` guide 6
/// mesh units long, beyond the guard's window of `3·2π/k_c` ≈ 5.37, in
/// tet layers of 0.75 (`k_c·h_n` ≈ 2.6 > 2.5), is run by `driven` with a
/// warning that the TM limit is not a bound there, on stderr and in
/// `wave_ports[].tm_warning`. The top sweep wavenumber keeps `k·h_n` below
/// 1.41, so this is the only warning.
#[test]
fn a_long_coarse_guide_warns_that_the_tm_limit_is_not_a_bound_and_still_solves() {
    let k0 = [1.7, 1.8];
    let spec = (8, 4, 8, 6.0);
    for cmd in ["check", "driven"] {
        let file = axial_spec(&format!("long-coarse-1005-{cmd}"), spec, &k0);
        let out = geode(&[cmd, file.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let v = json(&out);
        if cmd == "driven" {
            assert_eq!(v["results"].as_array().unwrap().len(), k0.len(), "{v:#}");
        }
        for (i, port) in ["port_in", "port_out"].into_iter().enumerate() {
            let p = &v["wave_ports"][i];
            let k_c = f64_at(&p["tm_k_c"]);
            let h_n = f64_at(&p["tm_axial_spacing"]);
            assert!((h_n - 0.75).abs() < 1e-12, "{p:#}");
            assert!(k_c * h_n > 2.5, "{p:#}");
            // The only warning: no coarse-at-the-top-frequency one.
            let all = p["tm_warning"].as_str().expect("tm_warning");
            let w = long_guide_warning(&v, i).expect("long-guide warning");
            assert_eq!(all, w, "{cmd}: {all}");
            assert!(stderr.contains(&format!("warning: {w}")), "{stderr}");
            assert!(
                w.starts_with(&format!("wave port `{port}`: long, coarse guide")),
                "{w}"
            );
            assert!(w.contains("h_n = 0.75"), "{w}");
            assert!(w.contains("above 2.5"), "{w}");
            assert!(w.contains("the TM limit is not a bound"), "{w}");
            assert!(w.contains("not a predicted failure"), "{w}");
            assert!(w.contains("re-checked the 2.5 threshold"), "{w}");
            let far = number_after(&w, "the mesh over the port face extends ");
            assert!((far - 6.0).abs() < 1e-9, "{w}");
            let reach = number_after(&w, "the tets of the guide within ");
            assert!(reach < 6.0, "{w}");
            let h = number_after(
                &w,
                &format!(
                    "To leave the regime, refine the mesh along the whole guide feeding port \
                     `{port}` to h ≤ "
                ),
            );
            assert!((h - 2.5 / k_c).abs() < 1e-6, "{w}");
        }
    }
}

/// Issue #1005: the long-coarse-guide warning needs both a coarse window
/// and a guide beyond it. The same layers of 0.75 on a guide 4.5 long
/// (inside the window) and a 6-long guide in layers of 0.25 (`k_c·h_n` ≈
/// 0.9) do not get it.
#[test]
fn a_short_or_fine_guide_does_not_get_the_long_guide_warning() {
    for (name, spec) in [
        ("short-coarse-1005", (8, 4, 6, 4.5)),
        ("long-fine-1005", (8, 4, 24, 6.0)),
    ] {
        let file = axial_spec(name, spec, &[1.7, 1.8]);
        let v = json(&geode(&["check", file.to_str().unwrap()]));
        for i in 0..2 {
            if name.starts_with("short") {
                // Coarse enough that only the short guide keeps it quiet.
                let p = &v["wave_ports"][i];
                let kh = f64_at(&p["tm_k_c"]) * f64_at(&p["tm_axial_spacing"]);
                assert!(kh > 2.5, "{name}: {p:#}");
            }
            assert!(long_guide_warning(&v, i).is_none(), "{name}: {v:#}");
        }
    }
}

/// Issue #824 (Judge, PR #827 review): a fine tet layer at the port over
/// a coarse one behind it (16 × 8 face of the `2 × 1` guide, layers 0.15
/// and 0.6). The 3-D TM₁₁₀ is 3.3019 (`geode-core` `tests/wave_port.rs`,
/// `a_fine_layer_at_the_port_does_not_hide_the_coarse_guide_behind_it`).
/// Reading `h_n` off the face-adjacent tets (0.15) gave a guard of 3.337,
/// above it, so `k0 = 3.32` was admitted with a propagating TM mode. `h_n`
/// is now read over the guide near the port (0.6), the limit is
/// below 3.3019, and the rejection says to refine the whole guide.
#[test]
fn a_fine_layer_at_the_port_does_not_hide_a_coarse_guide_from_the_tm_guard() {
    let mut g = extruded_rect_waveguide_mesh(16, 8, 2, A, B_DIM, 1.0);
    let zs = [0.0, 0.15, 0.75];
    for p in &mut g.mesh.nodes {
        p[2] = zs[(2.0 * p[2]).round() as usize];
    }
    // k·h_n = 1.2 at the top frequency: no warning.
    let probe = json(&geode(&[
        "check",
        guide_spec("stepped-probe", &g, &[2.0]).to_str().unwrap(),
    ]));
    for p in probe["wave_ports"].as_array().unwrap() {
        assert!(
            (f64_at(&p["tm_axial_spacing"]) - 0.6).abs() < 1e-12,
            "{p:#}"
        );
        assert!(p.get("tm_warning").is_none(), "{p:#}");
        assert!(f64_at(&p["tm_limit_hz"]) < k0_hz(3.3019), "{p:#}");
    }
    let k_c = f64_at(&probe["wave_ports"][0]["tm_k_c"]);
    // Where the face-only reading put the limit.
    assert!((1.0 - TM_MARGIN) * k_c > 3.32, "{k_c}");
    for cmd in ["check", "driven"] {
        let file = guide_spec(&format!("stepped-gap-{cmd}"), &g, &[2.0, 3.32]);
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert!(msg.contains("span up to h_n = 0.6"), "{msg}");
        let h = number_after(
            &msg,
            "refine the mesh along the guide feeding port `port_in` to h ≤ ",
        );
        assert!(h < 0.6, "{msg}");
        assert!(msg.contains("not only at the face"), "{msg}");
    }
}

/// A `2 × 1` guide (16 × 8 face) of tet layers `(count, thickness)` from
/// `port_in` to `port_out` (the Judge's probe of PR #827, issue #845).
fn layered_guide(layers: &[(usize, f64)]) -> ExtrudedWaveguideMesh {
    let mut zs = vec![0.0];
    for &(n, h) in layers {
        for _ in 0..n {
            zs.push(zs.last().unwrap() + h);
        }
    }
    let nz = zs.len() - 1;
    let mut g = extruded_rect_waveguide_mesh(16, 8, nz, A, B_DIM, nz as f64);
    for p in &mut g.mesh.nodes {
        p[2] = zs[p[2].round() as usize];
    }
    g
}

/// Issue #845 (Judge, PR #827 re-review): a coarse section just beyond
/// one wavelength (fine layers of 0.15 out to 1.65 / 2.25 / 3.0 mesh
/// units, 0.92 / 1.26 / 1.68 λ_c, then layers of 0.6). The one-wavelength,
/// centroid-tested window read `h_n = 0.15` at `port_in` and put the
/// limit at 3.3368, above the lowest TM-like 3-D mode (3.2735 / 3.2717 /
/// 3.2691; `geode-core` `tests/wave_port.rs`,
/// `a_coarse_section_beyond_one_wavelength_does_not_slip_under_the_tm_guard`).
/// Over three TM-cutoff wavelengths, by nearest vertex, it reads 0.6: the
/// limit is below the 3-D mode and `k0 = 3.30` is rejected with the
/// refinement.
#[test]
fn a_coarse_section_beyond_one_wavelength_is_seen_by_the_tm_guard() {
    for (nf, k_tm) in [(11, 3.2735), (15, 3.2717), (20, 3.2691)] {
        let g = layered_guide(&[(nf, 0.15), (5, 0.6)]);
        let probe = json(&geode(&[
            "check",
            guide_spec(&format!("beyond-probe-{nf}"), &g, &[2.0])
                .to_str()
                .unwrap(),
        ]));
        let p = &probe["wave_ports"][0];
        assert!(
            (f64_at(&p["tm_axial_spacing"]) - 0.6).abs() < 1e-12,
            "{nf}: {p:#}"
        );
        assert!(p.get("tm_warning").is_none(), "{p:#}");
        assert!(f64_at(&p["tm_limit_hz"]) < k0_hz(k_tm), "{p:#}");
        // Where the old window put the limit.
        assert!((1.0 - TM_MARGIN) * f64_at(&p["tm_k_c"]) > 3.30);
        let file = guide_spec(&format!("beyond-gap-{nf}"), &g, &[2.0, 3.30]);
        let msg = error_message(
            &geode(&["check", file.to_str().unwrap()]),
            "check",
            "invalid_spec",
        );
        assert!(msg.contains("span up to h_n = 0.6"), "{msg}");
        assert!(msg.contains("(the guard's window)"), "{msg}");
        assert!(
            msg.contains(&format!(
                "the tets coarser than that start {:.6} mesh units from the port",
                nf as f64 * 0.15
            )),
            "{msg}"
        );
        let h = number_after(
            &msg,
            "refine the mesh along the guide feeding port `port_in` to h ≤ ",
        );
        assert!(h < 0.6, "{msg}");
    }
}

/// Issue #845: a coarse section beyond the guard's window (fine layers of
/// 0.15 out to 6.0 mesh units from either port, past 3 λ_c = 5.37, with
/// five layers of 0.6 between) is
/// not read into `h_n`, so the sweep is not rejected for it; but its TM
/// mode lies below a top sweep frequency close to the guard, and the
/// leak through the evanescent fine section, `exp(−√(g² − k²)·d)`, is
/// then large: `k0 = 3.33` warns (≈ 28 %) with where and how far to
/// refine, `k0 = 3.24` (leak < 1 %) and `k0 = 2.5` (the coarse section's
/// own guard is above it) do not.
#[test]
fn a_coarse_section_beyond_the_tm_window_warns_when_its_leak_is_large() {
    let g = layered_guide(&[(40, 0.15), (5, 0.6), (40, 0.15)]);
    let far = "coarser mesh further along the guide";
    for (k0, warns) in [(3.33, true), (3.24, false), (2.5, false)] {
        let out = geode(&[
            "check",
            guide_spec(&format!("far-{k0}"), &g, &[2.0, k0])
                .to_str()
                .unwrap(),
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let v = json(&out);
        for (i, p) in v["wave_ports"].as_array().unwrap().iter().enumerate() {
            let port = ["port_in", "port_out"][i];
            assert!(
                (f64_at(&p["tm_axial_spacing"]) - 0.15).abs() < 1e-12,
                "{p:#}"
            );
            let w = p["tm_warning"].as_str().unwrap_or("");
            assert_eq!(w.contains(far), warns, "k0 = {k0}: {w}");
            assert_eq!(stderr.contains(far), warns, "k0 = {k0}: {stderr}");
            if !warns {
                continue;
            }
            assert!(stderr.contains(&format!("warning: {w}")), "{stderr}");
            assert!(
                w.starts_with(&format!("wave port `{port}`: coarser mesh")),
                "{w}"
            );
            assert!(w.contains("from 6.000000 mesh units from the port"), "{w}");
            assert!(w.contains("span up to h = 0.600000"), "{w}");
            let leak = number_after(w, "at up to ~");
            assert!((leak - 27.9).abs() < 1.0, "{w}");
            let h = number_after(w, "refine it to h ≤ ");
            let k_c = f64_at(&p["tm_k_c"]);
            let want_h = ((1.0 - k0 / k_c) / 0.025).sqrt() / k_c;
            assert!((h - want_h).abs() < 1e-5, "{w}");
            // Below the frequency the warning names, the leak is under 1 %.
            let below = hz_after(w, "keep the sweep below ");
            assert!(below > k0_hz(3.24) && below < k0_hz(k0), "{w}");
        }
    }
}

#[test]
fn a_filled_guide_is_rejected_at_its_filled_tm_cutoff() {
    // ε_r = 2.2: TM limit (1 − δ)·k_c^TM/√2.2 ≈ 2.25, so k0 = 2.6 is above it
    // — while the same k0 is far below the vacuum TM cutoff (accepted).
    let at = |name: &str, materials: Option<serde_json::Value>, k0: f64| {
        spec(name, |v| {
            if let Some(m) = materials {
                v["materials"] = m;
            }
            v["frequencies"] = serde_json::json!({ "unit": "k0", "values": [1.6, k0] });
        })
    };
    json(&geode(&[
        "check",
        at("tm-vac-2.6", None, 2.6).to_str().unwrap(),
    ]));
    let iso = serde_json::json!([{ "physical_group": "guide", "eps_r": [2.2, -0.01] }]);
    let probe = json(&geode(&[
        "check",
        at("tm-fill-probe", Some(iso.clone()), 1.7)
            .to_str()
            .unwrap(),
    ]));
    let cut_hz = f64_at(&probe["wave_ports"][0]["tm_limit_hz"]);
    // (1 − δ)·3.512/√2.2 ≈ 2.25.
    assert!(cut_hz < k0_hz(2.3) && cut_hz > k0_hz(2.2), "{cut_hz:e}");
    let msg = error_message(
        &geode(&["check", at("tm-fill", Some(iso), 2.6).to_str().unwrap()]),
        "check",
        "invalid_spec",
    );
    assert_tm_rejection(&msg, "port_in", cut_hz, 2.6);
    assert!(msg.contains("in the fill `guide`"), "{msg}");

    // Uniaxial fill: the TE modes see ε_t (and μ), the TM cutoff the
    // axial ε_n — ε_zz = 3.0 pulls the limit to 0.95·k_c^TM/√3 ≈ 1.93 < 2.5 although
    // ε_t = 1.4 (the accepted `mixed_anisotropic_fill...` case has ε_zz = 1).
    let uniaxial = |zz: [f64; 2]| {
        serde_json::json!([{
            "physical_group": "guide",
            "eps_r_diag": { "xx": [1.4, 0.0], "yy": [1.4, 0.0], "zz": zz },
            "mu_r_diag": { "xx": 1.0, "yy": 1.0, "zz": 1.0 }
        }])
    };
    json(&geode(&[
        "check",
        at("tm-uni-ok", Some(uniaxial([1.0, 0.0])), 2.5)
            .to_str()
            .unwrap(),
    ]));
    let msg = error_message(
        &geode(&[
            "check",
            at("tm-uni", Some(uniaxial([3.0, 0.0])), 2.5)
                .to_str()
                .unwrap(),
        ]),
        "check",
        "invalid_spec",
    );
    assert!(
        msg.contains("TM limit") && msg.contains("ε_n = 3e0"),
        "{msg}"
    );
    // A hyperbolic fill (Re ε_n < 0) has no TM cutoff at all.
    let msg = error_message(
        &geode(&[
            "check",
            at("tm-hyper", Some(uniaxial([-1.0, 0.0])), 1.7)
                .to_str()
                .unwrap(),
        ]),
        "check",
        "invalid_spec",
    );
    assert!(
        msg.contains("Re ε_n·μ_t") && msg.contains("no TM cutoff") && msg.contains("#778"),
        "{msg}"
    );
}

#[test]
fn mixed_and_adaptive_specs_go_through_the_tm_guard() {
    let r_ohm = 242.1;
    let probe = json(&geode(&[
        "check",
        mixed_spec("tm-mixed-probe", r_ohm, &[2.5], |_| {})
            .to_str()
            .unwrap(),
    ]));
    let cut_hz = f64_at(&probe["wave_ports"][0]["tm_limit_hz"]);
    for cmd in ["check", "driven"] {
        // Mixed lumped + wave (issue #759).
        let file = mixed_spec(&format!("tm-mixed-{cmd}"), r_ohm, &[2.5, 4.0], |_| {});
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert_tm_rejection(&msg, "port_in", cut_hz, 4.0);
        // Adaptive band (issue #774) crossing TM11, pure wave and mixed.
        let band = serde_json::json!({ "unit": "k0", "start": 2.0, "stop": 4.0, "count": 9 });
        let wave = spec(&format!("tm-adaptive-{cmd}"), |v| {
            v["frequencies"] = band.clone();
            v["sweep"] = serde_json::json!({ "adaptive": {} });
        });
        let msg = error_message(&geode(&[cmd, wave.to_str().unwrap()]), cmd, "invalid_spec");
        // The first band point at or above the cutoff is named.
        let first = (0..9)
            .map(|i| 2.0 + 0.25 * i as f64)
            .find(|&k0| k0_hz(k0) >= cut_hz)
            .unwrap();
        assert_tm_rejection(&msg, "port_in", cut_hz, first);
        let mixed = mixed_spec(&format!("tm-adaptive-mixed-{cmd}"), r_ohm, &[2.0], |v| {
            v["frequencies"] = band.clone();
            v["sweep"] = serde_json::json!({ "adaptive": {} });
        });
        let msg = error_message(&geode(&[cmd, mixed.to_str().unwrap()]), cmd, "invalid_spec");
        assert_tm_rejection(&msg, "port_in", cut_hz, first);
    }
}

/// Epic #835 Phase 5 (issue #1898, slice 4b): the TE-only TM guard gives
/// the same verdict before and after a port face is refined.
///
/// The guard's threshold is the face's TM cutoff Richardson-extrapolated
/// over two face refinements (`tm_k_c`), less the margin `tm_margin`, which
/// the axial mesh of the guide sets (`tm_axial_spacing`). The face value
/// `tm_k_c_face` is a Rayleigh-Ritz upper bound that moves towards the
/// continuum under refinement (3.661 on the 8 × 4 face, 4.2 % over TM₁₁),
/// so a guard reading the face value alone would move with the face mesh.
/// On the guide with both port faces refined three times
/// ([`write_face_refined_guide`]: 64 → 256 face triangles, the tets behind
/// them bisected, the guide's axial spacing unchanged at 0.3; measured
/// 2026-12-08) the extrapolated estimate moves by 3e-5 (relative):
///
/// - `tm_k_c` and `tm_limit_hz` are the same before and after (to 1e-4),
///   `tm_margin` and `tm_axial_spacing` are unchanged, the face value is
///   lower but still above TM₁₁, and neither mesh warns;
/// - the same sweeps are admitted and rejected: 2.5 and 0.999 times the
///   coarse limit (admitted), 1.001 times the limit, 3.4 (between the 3-D
///   model's TM₁₁ and the coarse face value) and 4.0 (rejected, in `check`
///   and `driven`), each rejection naming its mesh's limit;
/// - the refined face is a working port: `driven` solves it at the admitted
///   sweep and gives the coarse run's `S21` within 0.02 (measured 5e-4).
///
/// A refinement whose closure thins the guide's axial mesh moves the limit
/// by design: the margin reads that mesh (issue #824), and refining the
/// guide is what a rejection tells the user to do. On the `16 × 8` face
/// over two layers of 0.5 the same three rounds leave the face at 256
/// triangles but take the axial spacing to 0.25, the margin from 7.7 % to
/// 5 % and the limit up 2.9 %, so that fixture is not a face refinement.
#[test]
fn the_tm_guard_gives_the_same_verdict_before_and_after_face_refinement() {
    let dir = scratch("tm-face");
    let g = extruded_rect_waveguide_mesh(8, 4, 4, A, B_DIM, LEN);
    let coarse_mesh = write_face_refined_guide(&dir, "coarse", &g, 0);
    let refined_mesh = write_face_refined_guide(&dir, "refined", &g, 3);

    // The guard's reading of each mesh, on a sweep it admits.
    let reading = |mesh: &std::path::Path| -> Vec<serde_json::Value> {
        json(&geode(&[
            "check",
            two_port_spec(scratch("tm-face-reading"), mesh, &[2.5])
                .to_str()
                .unwrap(),
        ]))["wave_ports"]
            .as_array()
            .unwrap()
            .clone()
    };
    let before = reading(&coarse_mesh);
    let after = reading(&refined_mesh);
    assert_eq!(before.len(), 2, "{before:#?}");
    let close = |x: f64, y: f64, rel: f64| (x - y).abs() <= rel * x.abs().max(y.abs());
    for (b, a) in before.iter().zip(&after) {
        assert_eq!(b["physical_group"], a["physical_group"]);
        let (nb, na) = (
            b["n_triangles"].as_u64().unwrap(),
            a["n_triangles"].as_u64().unwrap(),
        );
        assert!(na > nb, "the face was not refined: {nb} -> {na}");
        let (fb, fa) = (f64_at(&b["tm_k_c_face"]), f64_at(&a["tm_k_c_face"]));
        assert!(
            fa < fb && fa > tm11(),
            "face value {fb} -> {fa}, TM11 {}",
            tm11()
        );
        assert!(
            close(f64_at(&b["tm_k_c"]), f64_at(&a["tm_k_c"]), 1e-4),
            "tm_k_c {} vs {}",
            b["tm_k_c"],
            a["tm_k_c"]
        );
        assert_eq!(b["tm_margin"], a["tm_margin"], "{b:#}{a:#}");
        assert!(
            close(
                f64_at(&b["tm_axial_spacing"]),
                f64_at(&a["tm_axial_spacing"]),
                1e-9
            ),
            "tm_axial_spacing {} vs {}",
            b["tm_axial_spacing"],
            a["tm_axial_spacing"]
        );
        assert!(
            close(f64_at(&b["tm_limit_hz"]), f64_at(&a["tm_limit_hz"]), 1e-4),
            "tm_limit_hz {} vs {}",
            b["tm_limit_hz"],
            a["tm_limit_hz"]
        );
        assert!(
            b.get("tm_warning").is_none() && a.get("tm_warning").is_none(),
            "{b:#}{a:#}"
        );
        eprintln!(
            "tm guard, port {}: {} -> {} face triangles; face value {fb} -> {fa}; k_c {} -> {}; \
             limit {} -> {} Hz",
            b["physical_group"],
            nb,
            na,
            b["tm_k_c"],
            a["tm_k_c"],
            b["tm_limit_hz"],
            a["tm_limit_hz"]
        );
    }

    // The verdicts: the same sweeps admitted and rejected on both meshes.
    let verdict = |mesh: &std::path::Path, k0: f64, cmd: &str| -> Result<(), String> {
        let out = geode(&[
            cmd,
            two_port_spec(scratch("tm-face-verdict"), mesh, &[k0])
                .to_str()
                .unwrap(),
        ]);
        if out.status.success() {
            Ok(())
        } else {
            Err(error_message(&out, cmd, "invalid_spec"))
        }
    };
    let limit_k0 = (1.0 - f64_at(&before[0]["tm_margin"])) * f64_at(&before[0]["tm_k_c"]);
    for (k0, admitted, cmds) in [
        (2.5, true, &["check"][..]),
        (0.999 * limit_k0, true, &["check"][..]),
        (1.001 * limit_k0, false, &["check", "driven"][..]),
        (3.4, false, &["check", "driven"][..]),
        (4.0, false, &["check", "driven"][..]),
    ] {
        for (mesh, reading) in [(&coarse_mesh, &before), (&refined_mesh, &after)] {
            for cmd in cmds {
                let v = verdict(mesh, k0, cmd);
                assert_eq!(
                    v.is_ok(),
                    admitted,
                    "{mesh:?} at k0 = {k0}: {:?}",
                    v.as_ref().err()
                );
                if let Err(m) = &v {
                    assert_tm_rejection(m, "port_in", f64_at(&reading[0]["tm_limit_hz"]), k0);
                }
            }
        }
    }

    // The refined face is a working port: `driven` solves it at the
    // admitted sweep and gives the coarse run's `S21` within 0.02
    // (measured 5e-4).
    let s21 = |mesh: &std::path::Path| -> faer::c64 {
        let v = json(&geode(&[
            "driven",
            two_port_spec(scratch("tm-face-driven"), mesh, &[2.5])
                .to_str()
                .unwrap(),
        ]));
        let (s, n) = s_matrix(&v["results"][0]);
        s[n]
    };
    let (s_coarse, s_refined) = (s21(&coarse_mesh), s21(&refined_mesh));
    eprintln!("tm guard: S21 {s_coarse} on the coarse faces, {s_refined} on the refined faces");
    assert!(
        (s_coarse.norm() - 1.0).abs() < 0.02,
        "|S21| = {}",
        s_coarse.norm()
    );
    assert!(
        (s_refined - s_coarse).norm() < 0.02,
        "S21 moved by {}",
        (s_refined - s_coarse).norm()
    );
}

/// A wave port's modes are solved with a PEC rim, so the rim must lie
/// entirely on `pec` / `leontovich` walls (Judge, PR #811). A Leontovich
/// rim is a conductor rim (same TM estimate as PEC); a rim on any other
/// surface is `invalid_spec` in `check` and `driven`, naming the port, the
/// open edge count and the surface group.
#[test]
fn a_port_rim_off_every_conductor_is_invalid_spec() {
    let pec = json(&geode(&[
        "check",
        spec("tm-rim-pec", |_| {}).to_str().unwrap(),
    ]));
    let leon = json(&geode(&[
        "check",
        spec("tm-rim-leon", |v| {
            v["boundary_conditions"] = serde_json::json!({
                "pec": [],
                "leontovich": [{ "physical_group": "walls", "conductivity_s_m": 5.8e7 }]
            });
        })
        .to_str()
        .unwrap(),
    ]));
    for key in ["tm_k_c", "tm_k_c_face", "tm_limit_hz"] {
        assert_eq!(
            pec["wave_ports"][0][key], leon["wave_ports"][0][key],
            "{key}: Leontovich rim = PEC rim"
        );
    }
    // No wall at all: the `walls` group is a natural boundary, so every
    // rim edge of both ports is open; the first port is named.
    for cmd in ["check", "driven"] {
        let file = spec(&format!("tm-rim-open-{cmd}"), |v| {
            v["boundary_conditions"] = serde_json::json!({ "pec": [] });
        });
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert!(
            msg.contains("wave port `port_in`")
                && msg.contains("24 of its 24 rim edges are on no `pec` or `leontovich` wall")
                // The fixture's `bent` test group holds one wall triangle.
                && msg.contains("they lie on `bent`, `walls`")
                && msg.contains("PEC rim")
                && msg.contains("#778")
                && msg.contains("#804"),
            "{msg}"
        );
    }
}

// ---------------------------------------------------------------------
// Issue #888: the canonical mode gauge through the CLI and Touchstone
// ---------------------------------------------------------------------

/// A transformation of a port's triangle list (its order and winding).
type FaceEdit = fn(&[[u32; 3]]) -> Vec<[u32; 3]>;

/// The committed Gmsh guide `guide_box_lc030.msh` (`2 × 0.9 × 1`,
/// unstructured, from geode-core's fixtures) written with `port_in` /
/// `port_out` / `walls` groups taken from its boundary faces, `port_out`
/// transformed by `edit` (its order and winding).
fn write_gmsh_guide(dir: &std::path::Path, edit: FaceEdit) -> PathBuf {
    write_gmsh_fixture_guide(dir, "guide_box_lc030.msh", edit)
}

/// [`write_gmsh_guide`] for any committed geode-core Gmsh guide of unit
/// length along `z` (`guide_box_lc*.msh`, `guide_coax_lc018_015.msh`).
fn write_gmsh_fixture_guide(dir: &std::path::Path, fixture: &str, edit: FaceEdit) -> PathBuf {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../geode-core/tests/fixtures")
        .join(fixture);
    let mesh = geode_core::mesh::read_tagged_tet_mesh(&std::fs::read(src).unwrap())
        .unwrap()
        .mesh;
    let bf = mesh.boundary_faces();
    let on = |f: &[u32; 3], z: f64| {
        f.iter()
            .all(|&n| (mesh.nodes[n as usize][2] - z).abs() < 1e-9)
    };
    let port_in: Vec<_> = bf.iter().copied().filter(|f| on(f, 0.0)).collect();
    let port_out: Vec<_> = edit(
        &bf.iter()
            .copied()
            .filter(|f| on(f, 1.0))
            .collect::<Vec<_>>(),
    );
    let walls: Vec<_> = bf
        .iter()
        .copied()
        .filter(|f| !on(f, 0.0) && !on(f, 1.0))
        .collect();
    let msh = write_msh(
        &mesh.nodes,
        &mesh.tets,
        &[
            (11, "port_in", &port_in),
            (12, "port_out", &port_out),
            (13, "walls", &walls),
        ],
    );
    let path = dir.join("gmsh_guide.msh");
    std::fs::write(&path, msh).unwrap();
    path
}

/// Issue #888 through the CLI: on the unstructured Gmsh guide where `main`
/// before #888 turned TE₁₀'s `S21` by 180° (`+178.3°`), the report's `S21`
/// and the Touchstone file's (reference = the mode's `Z_TE`, so the file is
/// the modal S) carry `e^{−jβL}`, and re-winding / reordering the
/// `port_out` triangles in the `.msh` file changes neither.
#[test]
fn gmsh_guide_s21_has_the_transmission_phase_in_the_report_and_touchstone() {
    let k0 = 2.5;
    let len = 1.0;
    let variants: [(&str, FaceEdit); 2] = [
        ("as listed", |f| f.to_vec()),
        ("reordered and re-wound", |f| {
            let mut p: Vec<[u32; 3]> = f.iter().rev().map(|t| [t[0], t[2], t[1]]).collect();
            p.rotate_left(5);
            p
        }),
    ];
    let mut first: Option<serde_json::Value> = None;
    for (label, edit) in variants {
        let dir = scratch("gauge-888");
        let mesh = write_gmsh_guide(&dir, edit);
        let base = serde_json::json!({
            "schema_version": 1,
            "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
            "boundary_conditions": { "pec": ["walls"] },
            "wave_ports": [
                { "physical_group": "port_in" },
                { "physical_group": "port_out" }
            ],
            "frequencies": { "unit": "k0", "values": [k0] }
        });
        let probe_path = dir.join("probe.json");
        std::fs::write(&probe_path, base.to_string()).unwrap();
        let probe = json(&geode(&["driven", probe_path.to_str().unwrap()]));
        let z_te = |port: usize| {
            let k_c = f64_at(&probe["wave_ports"][port]["modes"][0]["k_c"]);
            geode_core::constants::ETA_0_OHM * k0 / (k0 * k0 - k_c * k_c).sqrt()
        };
        let mut spec = base.clone();
        spec["wave_ports"][0]["reference_ohm"] = z_te(0).into();
        spec["wave_ports"][1]["reference_ohm"] = z_te(1).into();
        let spec_path = dir.join("spec.json");
        std::fs::write(&spec_path, spec.to_string()).unwrap();
        let ts = dir.join("guide.s2p");
        let v = json(&geode(&[
            "driven",
            spec_path.to_str().unwrap(),
            "--touchstone",
            ts.to_str().unwrap(),
        ]));
        let row = &v["results"][0];
        let (s, n) = s_matrix(row);
        assert_eq!(n, 2);
        let beta = f64_at(&row["wave_channels"][0]["beta"][0]);
        let want = faer::c64::new((-beta * len).cos(), (-beta * len).sin());
        let phase = |z: faer::c64| {
            let r = z / want;
            r.im.atan2(r.re).to_degrees()
        };
        let (_, _, rows) = touchstone_support::parse(&std::fs::read_to_string(&ts).unwrap());
        let file_s21 = faer::c64::new(rows[0].1[1][0][0], rows[0].1[1][0][1]);
        eprintln!(
            "{label}: report arg(S21/e^-jβL) {:+.2}°, Touchstone {:+.2}°",
            phase(s[2]),
            phase(file_s21)
        );
        assert!(phase(s[2]).abs() < 10.0, "{label}: report S21 {}", s[2]);
        assert!(
            (file_s21 - s[2]).norm() < 1e-9,
            "{label}: file S21 {file_s21} vs {}",
            s[2]
        );
        match &first {
            None => first = Some(row["s"].clone()),
            Some(s0) => {
                let (a, _) = s_matrix(&serde_json::json!({ "s": s0 }));
                let d = a
                    .iter()
                    .zip(&s)
                    .map(|(x, y)| (x - y).norm())
                    .fold(0.0, f64::max);
                assert!(d < 1e-9, "{label}: S moved by {d:e}");
            }
        }
    }
}

// ---------------------------------------------------------------------
// Issue #923: the #896 / #918 degeneracy notes as `geode driven` warnings
// ---------------------------------------------------------------------

const AMBIGUOUS: &str = "wave_port_degeneracy_ambiguous";
const NEAR_DEGENERATE: &str = "wave_port_degeneracy_near_degenerate";

/// `geode driven` on a committed Gmsh guide with `n_modes` modes on both
/// ports at `k0 = 2.5` (below every `2 × 0.9` TM cutoff, so the TE-only
/// guard admits it): the report and the run's stderr.
fn driven_gmsh_guide(fixture: &str, n_modes: usize) -> (serde_json::Value, String) {
    run_gmsh_guide("driven", fixture, n_modes, |_| {})
}

/// `geode check` on the spec of [`driven_gmsh_guide`] (issue #959).
fn check_gmsh_guide(fixture: &str, n_modes: usize) -> (serde_json::Value, String) {
    run_gmsh_guide("check", fixture, n_modes, |_| {})
}

/// `geode <cmd>` on the spec of [`driven_gmsh_guide`], `edit`ed: the
/// report (the run must succeed) and the run's stderr.
fn run_gmsh_guide(
    cmd: &str,
    fixture: &str,
    n_modes: usize,
    edit: impl FnOnce(&mut serde_json::Value),
) -> (serde_json::Value, String) {
    let dir = scratch(&format!("degeneracy-{cmd}"));
    let mesh = write_gmsh_fixture_guide(&dir, fixture, |f| f.to_vec());
    let mut spec = serde_json::json!({
        "schema_version": 1,
        "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
        "boundary_conditions": { "pec": ["walls"] },
        "wave_ports": [
            { "physical_group": "port_in", "n_modes": n_modes },
            { "physical_group": "port_out", "n_modes": n_modes }
        ],
        "frequencies": { "unit": "k0", "values": [2.5] }
    });
    edit(&mut spec);
    let path = dir.join("spec.json");
    std::fs::write(&path, spec.to_string()).unwrap();
    let out = geode(&[cmd, path.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (json(&out), stderr)
}

/// The report's degeneracy warnings as `(kind, wave_port, message)`, after
/// checking each one's shape: a `wave_port_degeneracy_*` kind, its port
/// index and group, a message naming that group, and the same text on
/// stderr as a `warning: …` line.
fn degeneracy_warnings(v: &serde_json::Value, stderr: &str) -> Vec<(String, u64, String)> {
    let Some(all) = v.get("warnings") else {
        return Vec::new();
    };
    all.as_array()
        .expect("warnings[]")
        .iter()
        .filter(|w| {
            w["kind"]
                .as_str()
                .unwrap()
                .starts_with("wave_port_degeneracy")
        })
        .map(|w| {
            let kind = w["kind"].as_str().unwrap().to_string();
            let port = w["wave_port"].as_u64().expect("wave_port index");
            let group = ["port_in", "port_out"][port as usize];
            let msg = w["message"].as_str().unwrap().to_string();
            assert_eq!(w["physical_group"], group, "{w:#}");
            assert!(msg.starts_with(&format!("wave port `{group}`: ")), "{msg}");
            assert!(
                stderr.lines().any(|l| l == format!("warning: {msg}")),
                "not on stderr: {msg}\nstderr: {stderr}"
            );
            (kind, port, msg)
        })
        .collect()
}

/// The number that follows `prefix` in `msg`.
fn value_after(msg: &str, prefix: &str) -> f64 {
    let rest = msg
        .split_once(prefix)
        .unwrap_or_else(|| panic!("no `{prefix}` in {msg}"))
        .1;
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(rest.len());
    rest[..end].trim_end_matches('.').parse().unwrap()
}

/// Issue #923, ambiguous ratio: the TE₂₁ / TE₃₀ pair (modes 4 / 5) of the
/// Gmsh `2 × 0.9` guide has a p=1 / p=2 gap ratio inside `[0.3, 0.8]` on
/// both ports at `lc = 0.30` (library: 0.47 / 0.48, decided one cluster)
/// and at `lc = 0.22` (0.56 / 0.66, decided distinct). `geode driven` with
/// six modes reports one `wave_port_degeneracy_ambiguous` warning per port,
/// naming the pair, the ratio, the decision and the refinement.
#[test]
fn driven_reports_an_ambiguous_degenerate_pair_on_both_ports() {
    for (fixture, decision) in [
        ("guide_box_lc030.msh", "one degenerate cluster"),
        ("guide_box_lc022.msh", "two distinct modes"),
    ] {
        let (v, stderr) = driven_gmsh_guide(fixture, 6);
        assert_eq!(v["status"], "ok");
        let ws = degeneracy_warnings(&v, &stderr);
        eprintln!("{fixture}: {ws:#?}");
        let ambiguous: Vec<_> = ws.iter().filter(|w| w.0 == AMBIGUOUS).collect();
        assert_eq!(
            ambiguous.iter().map(|w| w.1).collect::<Vec<_>>(),
            [0, 1],
            "{fixture}: one ambiguous warning per port, in port order"
        );
        for (_, port, msg) in ambiguous {
            assert!(
                msg.contains("port-face modes 4 / 5 (relative k_c² gap")
                    && msg.contains("at p=1)")
                    && msg.contains("ambiguous band [0.3, 0.8]")
                    && msg.contains(&format!("(decided: {decision})"))
                    && msg.contains("Refine the port faces"),
                "{fixture} port {port}: {msg}"
            );
            let ratio = value_after(msg, "gap ratio ");
            assert!(
                (0.3..=0.8).contains(&ratio),
                "{fixture} port {port}: ratio {ratio}"
            );
        }
        // A pair decided one cluster is never a "distinct pair"; the
        // `lc = 0.22` pair, decided distinct on a face that does not
        // resolve it, carries the near-degenerate note as well.
        let near: Vec<u64> = ws
            .iter()
            .filter(|w| w.0 == NEAR_DEGENERATE)
            .map(|w| w.1)
            .collect();
        if decision == "one degenerate cluster" {
            assert!(near.is_empty(), "{fixture}: {ws:#?}");
        } else {
            assert_eq!(near, [0, 1], "{fixture}: {ws:#?}");
        }
        assert_eq!(ws.len(), 2 + near.len(), "{fixture}: {ws:#?}");
    }
}

/// Issue #923, near-degenerate distinct pair: at `lc = 0.18` the same pair
/// is decided distinct at a clear ratio (library: 1.21 / 1.33) but the
/// face's p=1 / p=2 cutoff error is over 0.1 of its p=2 gap, the case whose
/// measured cross-mode `|S21|` is 0.20 (#896). `geode driven` reports one
/// `wave_port_degeneracy_near_degenerate` warning per port and no
/// ambiguous one.
#[test]
fn driven_reports_a_near_degenerate_distinct_pair_on_both_ports() {
    let (v, stderr) = driven_gmsh_guide("guide_box_lc018.msh", 6);
    assert_eq!(v["status"], "ok");
    let ws = degeneracy_warnings(&v, &stderr);
    eprintln!("lc 0.18: {ws:#?}");
    assert_eq!(
        ws.iter().map(|w| (w.0.as_str(), w.1)).collect::<Vec<_>>(),
        [(NEAR_DEGENERATE, 0), (NEAR_DEGENERATE, 1)]
    );
    for (_, port, msg) in &ws {
        assert!(
            msg.contains("port-face modes 4 / 5 (relative k_c² gap")
                && msg.contains("a near-degenerate distinct pair")
                && msg.contains("cross-mode S-parameters of modes 4 / 5 are not mesh-stable")
                && msg.contains("Refine the port face until its discretization error is under")
                && !msg.contains("ambiguous band"),
            "port {port}: {msg}"
        );
        // The measured fraction: error ≥ 0.1 of the p=2 gap.
        let gap = value_after(msg, "whose p=2 gap ");
        let err = value_after(msg, "estimated discretization error ");
        assert!(err >= 0.1 * gap && gap > 0.0, "port {port}: {err} vs {gap}");
    }
}

/// Issue #923, the clean rectangular guide: a warning is about the modes
/// the port **reports**. The `lc = 0.30` guide whose modes 4 / 5 are
/// ambiguous (the control: five modes report mode 4, so it warns) carries
/// no degeneracy warning as a single-mode TE₁₀ guide, nor with four modes
/// (0 … 3, none of the pair): no `warnings` key and nothing on stderr.
#[test]
fn a_single_mode_rectangular_guide_reports_no_degeneracy_warning() {
    for n_modes in [1, 4] {
        let (v, stderr) = driven_gmsh_guide("guide_box_lc030.msh", n_modes);
        assert_eq!(v["status"], "ok");
        assert!(
            v.get("warnings").is_none(),
            "{n_modes} mode(s): {:#}",
            v["warnings"]
        );
        assert!(!stderr.contains("warning:"), "{n_modes} mode(s): {stderr}");
    }
    let (v, stderr) = driven_gmsh_guide("guide_box_lc030.msh", 5);
    let ws = degeneracy_warnings(&v, &stderr);
    assert_eq!(
        ws.iter().map(|w| (w.0.as_str(), w.1)).collect::<Vec<_>>(),
        [(AMBIGUOUS, 0), (AMBIGUOUS, 1)],
        "control: mode 4 reported"
    );
}

/// Issue #923, the coax: through `geode driven` its face (a floating inner
/// conductor) is routed to the **hybrid** path, which the geometric
/// degeneracy notes skip, so the run reports no `wave_port_degeneracy_*`
/// warning for its
/// degenerate TE₁₁ pair (channels 1 / 2 after the TEM mode). That the
/// coax's geometric face itself gets no note, its clusters being truly
/// degenerate, is the unit test
/// `driven::tests::a_truly_degenerate_cluster_gets_no_degeneracy_warning`.
#[test]
fn a_coax_guide_routes_hybrid_and_gets_no_geometric_degeneracy_warning() {
    let (v, stderr) = driven_gmsh_guide("guide_coax_lc018_015.msh", 3);
    assert_eq!(v["status"], "ok");
    for port in 0..2 {
        assert_eq!(v["wave_ports"][port]["route"], "hybrid");
        assert_eq!(v["wave_ports"][port]["n_modes"], 3);
    }
    assert!(
        degeneracy_warnings(&v, &stderr).is_empty(),
        "{:#}",
        v["warnings"]
    );
    assert!(!stderr.contains("degenera"), "{stderr}");
    eprintln!("coax warnings: {:#}", v["warnings"]);
}

/// Issue #953, on the same coax spec: the TE11 channels (modes 1 and 2 of
/// each port) carry no net conductor current, so they report
/// `line.no_net_current = true`, `null` `z_pi_ohm` / `z_vi_ohm` /
/// `z_line_ohm` / `z_line_accuracy` (before: `Z_PI` about `1e31 Ω`), one
/// `no_net_conductor_current` warning each (also on stderr) with no refine
/// guidance, and no `impedance_accuracy_*` warning. The TEM channel (mode 0)
/// keeps its `Z_PI` (62.735 Ω / 62.882 Ω) and its 1.84 % / 1.25 %
/// `impedance_accuracy_above_threshold` warning, unchanged.
#[test]
fn a_coax_guide_te_channels_report_no_line_impedance() {
    let (v, stderr) = driven_gmsh_guide("guide_coax_lc018_015.msh", 3);
    assert_eq!(v["status"], "ok");
    let warnings = v["warnings"].as_array().expect("warnings[]");
    let about = |port: usize, ch: usize| -> Vec<&serde_json::Value> {
        let tag = format!("hybrid wave port {port} channel {ch}:");
        warnings
            .iter()
            .filter(|w| w["wave_port"] == port && w["message"].as_str().unwrap().contains(&tag))
            .collect()
    };
    for (port, z_tem, err_tem) in [(0usize, "62.735", "1.84 %"), (1, "62.882", "1.25 %")] {
        let chans: Vec<&serde_json::Value> = v["results"][0]["wave_channels"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["port"] == port)
            .collect();
        assert_eq!(chans.len(), 3);
        // TEM: Z unchanged, its accuracy warning unchanged.
        let tem = &chans[0]["hybrid"];
        assert_eq!(tem["line"]["no_net_current"], false);
        let z = tem["z_line_ohm"][0].as_f64().expect("a TEM Z_line");
        assert_eq!(format!("{z:.3}"), z_tem);
        assert_eq!(tem["z_line_ohm"], tem["line"]["z_pi_ohm"]);
        let w = about(port, 0);
        assert_eq!(w.len(), 1, "{w:#?}");
        assert_eq!(w[0]["kind"], "impedance_accuracy_above_threshold");
        let msg = w[0]["message"].as_str().unwrap();
        assert!(
            msg.contains(err_tem) && msg.contains(&format!("Z_PI = {z_tem} Ω")),
            "{msg}"
        );
        // TE11: no line impedance, one accurate warning, no refine advice.
        for (mode, ch) in chans.iter().enumerate().skip(1) {
            let h = &ch["hybrid"];
            assert_eq!(ch["propagating"], true);
            assert_eq!(h["line"]["no_net_current"], true, "port {port} mode {mode}");
            assert!(h["line"]["z_pi_ohm"].is_null());
            assert!(h["line"]["z_vi_ohm"].is_null());
            assert!(h["z_line_ohm"].is_null());
            assert!(h["z_line_accuracy"].is_null());
            let w = about(port, mode);
            assert_eq!(w.len(), 1, "{w:#?}");
            assert_eq!(w[0]["kind"], "no_net_conductor_current");
            let msg = w[0]["message"].as_str().unwrap();
            assert!(msg.contains("no net conductor current"), "{msg}");
            assert!(!msg.contains("refine"), "{msg}");
            assert!(stderr.contains(msg), "{stderr}");
        }
    }
    assert!(
        !warnings
            .iter()
            .any(|w| w["kind"] == "impedance_accuracy_unavailable"),
        "{warnings:#?}"
    );
}

/// Issue #953: `--touchstone` on the coax spec cannot renormalize a TE11
/// channel (no line impedance), so it fails with an `invalid_spec` error
/// naming the cause and the remedies (sweep below the cutoff, or the modal
/// `results[].s`) — never writing a ~1e31 Ω reference — while the same
/// guide below the TE11 cutoff (`k₀ = 1`, `n_modes = 1`, TEM only) writes
/// the file.
#[test]
fn a_coax_guide_touchstone_rejects_te_channels_with_no_line_impedance() {
    let dir = scratch("touchstone-953");
    let mesh = write_gmsh_fixture_guide(&dir, "guide_coax_lc018_015.msh", |f| f.to_vec());
    let run = |n_modes: usize, k0: f64| {
        let spec = serde_json::json!({
            "schema_version": 1,
            "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
            "boundary_conditions": { "pec": ["walls"] },
            "wave_ports": [
                { "physical_group": "port_in", "n_modes": n_modes, "reference_ohm": 50.0 },
                { "physical_group": "port_out", "n_modes": n_modes, "reference_ohm": 50.0 }
            ],
            "frequencies": { "unit": "k0", "values": [k0] }
        });
        let path = dir.join(format!("spec-{n_modes}.json"));
        std::fs::write(&path, spec.to_string()).unwrap();
        let ts = dir.join(format!("coax-{n_modes}.s2p"));
        let out = geode(&[
            "driven",
            path.to_str().unwrap(),
            "--touchstone",
            ts.to_str().unwrap(),
        ]);
        (out, ts)
    };
    let (out, ts) = run(3, 2.5);
    assert!(!out.status.success(), "expected failure");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("report is JSON");
    assert_eq!(v["status"], "error");
    assert_eq!(v["error"]["code"], "invalid_spec", "{v:#}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("no net conductor current")
            && msg.contains("below its cutoff")
            && msg.contains("results[].s"),
        "{msg}"
    );
    assert!(!ts.exists());
    let (out, ts) = run(1, 1.0);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(ts.exists());
}

/// Issue #953 (Judge review of PR #984): a `z0` sensitivity observable on
/// a coax TE11 channel (`port_in` mode 1, no net conductor current) is an
/// `invalid_spec` error naming the port, the mode and the remedies, raised
/// from the face sweep before the 3-D solve — never `status: ok` with a
/// ~1e31 Ω value whose report `z_line_ohm` is `null`. The same spec's TEM
/// channel (`port_in` mode 0) still differentiates its `z0`.
#[test]
fn a_coax_guide_z0_sensitivity_rejects_te_channels_with_no_line_impedance() {
    let dir = scratch("sensitivity-953");
    let mesh = write_gmsh_fixture_guide(&dir, "guide_coax_lc018_015.msh", |f| f.to_vec());
    let run = |mode: usize| {
        let spec = serde_json::json!({
            "schema_version": 1,
            "mesh": { "path": mesh.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
            "boundary_conditions": { "pec": ["walls"] },
            "wave_ports": [
                { "physical_group": "port_in", "n_modes": 3 },
                { "physical_group": "port_out", "n_modes": 3 }
            ],
            "frequencies": { "unit": "k0", "values": [2.5] },
            "sensitivity": {
                "parameters": [{ "kind": "eps_r", "physical_group": "guide" }],
                "observables": [{ "quantity": "z0", "wave_port": "port_in", "mode": mode }]
            }
        });
        let path = dir.join(format!("spec-z0-{mode}.json"));
        std::fs::write(&path, spec.to_string()).unwrap();
        let out = geode(&["driven", path.to_str().unwrap()]);
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("report is JSON");
        (out, v)
    };
    let (out, v) = run(1);
    assert!(!out.status.success(), "expected failure: {v:#}");
    assert_eq!(v["status"], "error");
    assert_eq!(v["error"]["code"], "invalid_spec", "{v:#}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("no net conductor current")
            && msg.contains("`port_in` mode 1")
            && msg.contains("no line impedance")
            && msg.contains("eps_eff"),
        "{msg}"
    );
    let (out, v) = run(0);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(v["status"], "ok");
    let z = v["results"][0]["wave_channels"][0]["hybrid"]["z_line_ohm"][0]
        .as_f64()
        .expect("a TEM Z_line");
    let e = &v["sensitivities"]["entries"][0];
    let value = e["value"].as_f64().expect("a value");
    assert!(
        (value - z).abs() <= 1e-6 * z.abs(),
        "value {value} vs z {z}"
    );
    assert!(e["gradient"].as_f64().expect("a gradient").is_finite());
}

// ---------------------------------------------------------------------
// Issue #959: `geode check` reports the same degeneracy warnings
// ---------------------------------------------------------------------

/// The report's `warnings[]` as `(kind, wave_port, physical_group,
/// message)`, in order (empty when the key is omitted).
fn all_warnings(
    v: &serde_json::Value,
) -> Vec<(String, serde_json::Value, serde_json::Value, String)> {
    v.get("warnings")
        .map(|all| {
            all.as_array()
                .expect("warnings[]")
                .iter()
                .map(|w| {
                    (
                        w["kind"].as_str().unwrap().to_string(),
                        w["wave_port"].clone(),
                        w["physical_group"].clone(),
                        w["message"].as_str().unwrap().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Issue #959: on the three Gmsh guides whose modes 4 / 5 `geode driven`
/// warns about (six modes per port), `geode check` exits 0 with
/// `status: "ok"` and reports the same degeneracy warnings — the same
/// kinds, ports, groups and messages, byte for byte, in the same order,
/// each also a `warning: …` line on its stderr: `lc = 0.30` ambiguous on
/// both ports, `lc = 0.22` ambiguous and near-degenerate on both,
/// `lc = 0.18` near-degenerate on both. Its whole `warnings[]` equals
/// `driven`'s.
#[test]
fn check_reports_the_same_degeneracy_warnings_as_driven() {
    for (fixture, kinds) in [
        ("guide_box_lc030.msh", &[(AMBIGUOUS, 0), (AMBIGUOUS, 1)][..]),
        (
            "guide_box_lc022.msh",
            &[
                (AMBIGUOUS, 0),
                (NEAR_DEGENERATE, 0),
                (AMBIGUOUS, 1),
                (NEAR_DEGENERATE, 1),
            ][..],
        ),
        (
            "guide_box_lc018.msh",
            &[(NEAR_DEGENERATE, 0), (NEAR_DEGENERATE, 1)][..],
        ),
    ] {
        let (check, check_err) = check_gmsh_guide(fixture, 6);
        let (driven, driven_err) = driven_gmsh_guide(fixture, 6);
        assert_eq!(check["kind"], "check", "{fixture}");
        assert_eq!(check["status"], "ok", "{fixture}");
        let from_check = degeneracy_warnings(&check, &check_err);
        let from_driven = degeneracy_warnings(&driven, &driven_err);
        assert_eq!(
            from_check
                .iter()
                .map(|w| (w.0.as_str(), w.1))
                .collect::<Vec<_>>(),
            kinds,
            "{fixture}: {from_check:#?}"
        );
        assert_eq!(from_check, from_driven, "{fixture}");
        assert_eq!(all_warnings(&check), all_warnings(&driven), "{fixture}");
    }
}

/// Issue #959: where `geode driven` reports no degeneracy warning,
/// neither does `geode check`, and both exit 0 with `status: "ok"`: the
/// single-mode and four-mode `lc = 0.30` guide (the pair's lower mode is
/// not reported) and the coax (its ports route to the hybrid path, whose
/// own warnings are unchanged and equal `driven`'s).
#[test]
fn check_reports_no_degeneracy_warning_where_driven_reports_none() {
    for (fixture, n_modes) in [
        ("guide_box_lc030.msh", 1),
        ("guide_box_lc030.msh", 4),
        ("guide_coax_lc018_015.msh", 3),
    ] {
        let (check, check_err) = check_gmsh_guide(fixture, n_modes);
        let (driven, driven_err) = driven_gmsh_guide(fixture, n_modes);
        let label = format!("{fixture} × {n_modes}");
        assert_eq!(check["status"], "ok", "{label}");
        assert!(
            degeneracy_warnings(&check, &check_err).is_empty(),
            "{label}"
        );
        assert!(
            degeneracy_warnings(&driven, &driven_err).is_empty(),
            "{label}"
        );
        assert!(!check_err.contains("degenera"), "{label}: {check_err}");
        assert_eq!(all_warnings(&check), all_warnings(&driven), "{label}");
    }
}

/// Issue #959, the order of `check`'s `warnings[]`, as in `driven`: the
/// `preconditioner_fallback` note first, then the geometric ports'
/// degeneracy notes in port order. The five-mode `lc = 0.30` guide (which
/// warns on modes 4 / 5 of both ports) gains a floating PEC `island`, one
/// interior triangle touching no wall, so the default `auto`
/// preconditioner of an iterative spec falls back to `jacobi`.
#[test]
fn check_lists_the_preconditioner_fallback_before_the_degeneracy_warnings() {
    let dir = scratch("degeneracy-order-959");
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../geode-core/tests/fixtures/guide_box_lc030.msh");
    let mesh = geode_core::mesh::read_tagged_tet_mesh(&std::fs::read(src).unwrap())
        .unwrap()
        .mesh;
    let bf = mesh.boundary_faces();
    let z_is = |f: &[u32; 3], z: f64| {
        f.iter()
            .all(|&n| (mesh.nodes[n as usize][2] - z).abs() < 1e-9)
    };
    let port_in: Vec<_> = bf.iter().copied().filter(|f| z_is(f, 0.0)).collect();
    let port_out: Vec<_> = bf.iter().copied().filter(|f| z_is(f, 1.0)).collect();
    let walls: Vec<_> = bf
        .iter()
        .copied()
        .filter(|f| !z_is(f, 0.0) && !z_is(f, 1.0))
        .collect();
    let on_boundary: std::collections::HashSet<u32> = bf.iter().flatten().copied().collect();
    let tet = mesh
        .tets
        .iter()
        .find(|t| t.iter().all(|n| !on_boundary.contains(n)))
        .expect("an interior tet");
    let island = [[tet[0], tet[1], tet[2]]];
    let msh = write_msh(
        &mesh.nodes,
        &mesh.tets,
        &[
            (11, "port_in", &port_in),
            (12, "port_out", &port_out),
            (13, "walls", &walls),
            (14, "island", &island),
        ],
    );
    let mesh_path = dir.join("gmsh_guide.msh");
    std::fs::write(&mesh_path, msh).unwrap();
    let spec = serde_json::json!({
        "schema_version": 1,
        "mesh": { "path": mesh_path.display().to_string(), "length_unit_m": LENGTH_UNIT_M },
        "boundary_conditions": { "pec": ["walls", "island"] },
        "wave_ports": [
            { "physical_group": "port_in", "n_modes": 5 },
            { "physical_group": "port_out", "n_modes": 5 }
        ],
        "frequencies": { "unit": "k0", "values": [2.5] },
        "solver": { "mode": "iterative" }
    });
    let path = dir.join("spec.json");
    std::fs::write(&path, spec.to_string()).unwrap();
    let out = geode(&["check", path.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let v = json(&out);
    assert_eq!(v["status"], "ok");
    let kinds: Vec<_> = all_warnings(&v)
        .into_iter()
        .map(|(kind, port, _, _)| (kind, port.as_u64()))
        .collect();
    assert_eq!(
        kinds,
        [
            ("preconditioner_fallback".to_string(), None),
            (AMBIGUOUS.to_string(), Some(0)),
            (AMBIGUOUS.to_string(), Some(1)),
        ],
        "{stderr}"
    );
    let fallback = stderr.find("fell back to `jacobi`").expect("on stderr");
    let degeneracy = stderr.find("wave port `port_in`").expect("on stderr");
    assert!(fallback < degeneracy, "{stderr}");
}

// ---------------------------------------------------------------------------
// Element order 2 (issue #2007, Epic #836 Phase 5a)
// ---------------------------------------------------------------------------

/// The spec file of `base` with `edit` applied, in a scratch dir of its
/// own. `base` (whose scratch dir holds the mesh) stays bound in the
/// caller: the mesh path in the spec is absolute.
fn edited_base(
    name: &str,
    base: &ScratchFile,
    edit: impl FnOnce(&mut serde_json::Value),
) -> ScratchFile {
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(base.to_str().unwrap()).unwrap()).unwrap();
    edit(&mut v);
    ScratchFile::write("geode-cli-wave-", name, "spec.json", v.to_string())
}

/// [`edited_base`] with `element_order = 2`.
fn order_two_spec(name: &str, base: &ScratchFile) -> ScratchFile {
    edited_base(name, base, |v| {
        v["element_order"] = serde_json::json!(2);
    })
}

/// A fine short guide (`h_n = 0.2`, `k_c^TM·h_n ≈ 0.7`: the TM guard's
/// base margin) of 64 cells: small enough for an order-2 solve in the
/// default test tier.
const P2_MESH: (usize, usize, usize, f64) = (8, 4, 2, 0.4);

/// [`edited_base`] making `port_in` a TE₁₀ wave port and `port_out` (the
/// whole end face) a lumped sheet of resistance `r_ohm` across the `b` gap
/// (`ê = ŷ`, `l = b`, `w = a`, as [`mixed_spec`]), at order 2.
fn p2_mixed_edit(r_ohm: f64) -> impl FnOnce(&mut serde_json::Value) {
    move |v| {
        v["element_order"] = serde_json::json!(2);
        v["wave_ports"] = serde_json::json!([{ "physical_group": "port_in" }]);
        v["ports"] = serde_json::json!([{
            "physical_group": "port_out",
            "e_hat": [0.0, 1.0, 0.0],
            "resistance_ohm": r_ohm,
            "width": A,
            "length": B_DIM
        }]);
    }
}

/// The `tm_guard` warnings of report `v` about wave port `i`.
fn tm_guard_warnings(v: &serde_json::Value, i: usize) -> Vec<String> {
    v["warnings"]
        .as_array()
        .unwrap_or(&Vec::new())
        .iter()
        .filter(|w| w["kind"] == "tm_guard" && w["wave_port"] == i)
        .map(|w| w["message"].as_str().unwrap().to_string())
        .collect()
}

/// The CLI's order-2 S-matrix equals the library's order-pluggable spec
/// sweep on the same mesh, p=2 space and PEC mask
/// (`solve_wave_port_spec_sweep_on_space` over both ports, or
/// `solve_mixed_port_spec_sweep_on_space` with the lumped sheet `r_ohm`),
/// so the CLI adds no numerics of its own at p=2 (issue #2007).
#[cfg(not(any(feature = "wgpu", feature = "cuda", feature = "metal")))]
fn assert_p2_library_parity(v: &serde_json::Value, lumped_sheet: Option<f64>) {
    use burn::tensor::backend::BackendTypes;
    use geode_core::assembly::hcurl_space::HcurlSpace;
    use geode_core::driven::ports::{
        LumpedPort, WavePortSpec, solve_mixed_port_spec_sweep_on_space,
        solve_wave_port_spec_sweep_on_space, wave_port_from_faces_on_space,
    };
    use geode_core::driven::solve::{DrivenBcs, DrivenMaterials, SolverMode};
    use geode_core::elements::ElementOrder;
    use geode_core::mesh::read_tagged_tet_mesh;

    type B = burn::backend::NdArray<f64, i32>;
    let tagged =
        read_tagged_tet_mesh(&std::fs::read(v["mesh"]["path"].as_str().unwrap()).unwrap()).unwrap();
    let space = HcurlSpace::build(&tagged.mesh, ElementOrder::P2);
    let tri = |name: &str| tagged.triangles_with_tag(tagged.physical_group_tag(2, name).unwrap());
    let port = |name: &str| {
        WavePortSpec::Geometric(
            wave_port_from_faces_on_space(
                &space,
                &tagged.mesh,
                &tri(name),
                &[faer::c64::new(1.0, 0.0)],
            )
            .unwrap(),
        )
    };
    let wave: Vec<WavePortSpec> = match lumped_sheet {
        None => vec![port("port_in"), port("port_out")],
        Some(_) => vec![port("port_in")],
    };
    let out_faces = tri("port_out");
    let lumped = lumped_sheet.map(|r_ohm| {
        [LumpedPort {
            faces: &out_faces,
            e_hat: [0.0, 1.0, 0.0],
            resistance: r_ohm / geode_core::constants::ETA_0_OHM,
            width: A,
            length: B_DIM,
            v_inc: faer::c64::new(1.0, 0.0),
        }]
    });
    let walls = tri("walls");
    let mask = space
        .pec_interior_mask(&tagged.mesh, &[walls.as_slice()])
        .unwrap();
    let eps = vec![faer::c64::new(1.0, 0.0); tagged.mesh.n_tets()];
    let k0s: Vec<f64> = v["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| f64_at(&r["k0"]))
        .collect();
    let bcs = DrivenBcs {
        pec_interior_mask: &mask,
    };
    let device = <B as BackendTypes>::Device::default();
    let s: Vec<Vec<faer::c64>> = match &lumped {
        None => solve_wave_port_spec_sweep_on_space::<B>(
            &space,
            &tagged.mesh,
            DrivenMaterials::Scalar(&eps),
            None,
            &bcs,
            &wave,
            &[],
            &k0s,
            SolverMode::Direct,
            &device,
        )
        .unwrap()
        .points
        .into_iter()
        .map(|pt| pt.s)
        .collect(),
        Some(lumped) => solve_mixed_port_spec_sweep_on_space::<B>(
            &space,
            &tagged.mesh,
            DrivenMaterials::Scalar(&eps),
            None,
            &bcs,
            lumped,
            &wave,
            &[],
            &k0s,
            SolverMode::Direct,
            &device,
        )
        .unwrap()
        .points
        .into_iter()
        .map(|pt| pt.s)
        .collect(),
    };
    for (r, lib) in v["results"].as_array().unwrap().iter().zip(&s) {
        let (cli, _) = s_matrix(r);
        assert_eq!(cli.len(), lib.len());
        for (k, (c, l)) in cli.iter().zip(lib.iter()).enumerate() {
            assert!((c - l).norm() < 1e-12, "S[{k}]: CLI {c} vs library {l}");
        }
    }
}

#[cfg(any(feature = "wgpu", feature = "cuda", feature = "metal"))]
fn assert_p2_library_parity(_: &serde_json::Value, _: Option<f64>) {}

/// A `driven` spec with geometric wave ports at `element_order = 2` runs
/// the order-2 sweep: exit 0, the report states order 2 and the p=2 DOF
/// count, the solved port cutoffs are the p=2 face values (closer to the
/// analytic TE₁₀ than the p=1 ones), S is reciprocal and passive, and it
/// equals the library's `*_spec_sweep_on_space` result on the same mesh
/// (issue #2007).
#[test]
fn geometric_wave_ports_at_order_two_run_the_library_on_space_sweep() {
    let base = axial_spec("p2-geometric", P2_MESH, &[2.5, 2.0]);
    let file = order_two_spec("p2-geometric-order2", &base);
    let v = json(&geode(&["driven", file.to_str().unwrap()]));
    assert_eq!(v["kind"], "driven");
    assert_eq!(v["mesh"]["element_order"], 2);
    let n_edges = v["mesh"]["n_edges"].as_u64().unwrap();
    let n_dofs = v["mesh"]["n_dofs"].as_u64().unwrap();
    assert!(
        n_dofs > 2 * n_edges && n_dofs.is_multiple_of(2),
        "{n_dofs} vs {n_edges}"
    );
    assert!(v["accuracy"].is_null(), "no |ΔS| estimate for wave ports");
    assert!(
        tm_guard_warnings(&v, 0).is_empty() && v["wave_ports"][0].get("tm_warning").is_none(),
        "a fine guide below its TM limit: no guard note\n{v:#}"
    );

    // Order 1 of the same mesh: its own DOF count and the p=1 cutoffs.
    let p1 = json(&geode(&[
        "driven",
        axial_spec("p2-geometric-order1", P2_MESH, &[2.5])
            .to_str()
            .unwrap(),
    ]));
    assert_eq!(p1["mesh"]["element_order"], 1);
    assert_eq!(p1["mesh"]["n_dofs"], n_edges);
    assert_eq!(
        v["wave_ports"][0]["n_port_edges"], p1["wave_ports"][0]["n_port_edges"],
        "same mesh"
    );

    let k_te10 = std::f64::consts::PI / A;
    let k_c_p2 = f64_at(&v["wave_ports"][0]["modes"][0]["k_c"]);
    let k_c_p1 = f64_at(&p1["wave_ports"][0]["modes"][0]["k_c"]);
    assert!(
        (k_c_p2 - k_te10).abs() < (k_c_p1 - k_te10).abs(),
        "p=2 cutoff {k_c_p2} vs p=1 {k_c_p1} (TE10 {k_te10})"
    );
    assert!(
        (k_c_p2 - k_te10).abs() < 2e-3 * k_te10,
        "p=2 TE10 k_c = {k_c_p2}"
    );

    for row in v["results"].as_array().unwrap() {
        let (s, n) = s_matrix(row);
        assert_eq!(n, 2);
        assert!(reciprocity_err(&s, n) < 1e-8, "reciprocity");
        assert!(
            sigma_max_2x2(&s) <= 1.0 + 1e-8,
            "passive: {}",
            sigma_max_2x2(&s)
        );
        let ch = &row["wave_channels"][0];
        let beta = f64_at(&ch["beta"][0]);
        assert!(
            (beta - (f64_at(&row["k0"]).powi(2) - k_te10 * k_te10).sqrt()).abs() < 0.02,
            "β {beta}"
        );
        assert_eq!(ch["normalization"], "power");
        assert!(
            ch["hybrid"].is_null(),
            "a geometric port has no hybrid block"
        );
    }
    assert_p2_library_parity(&v, None);
}

/// A mixed spec (one TE₁₀ wave port, one lumped sheet) at order 2 runs the
/// order-generic `solve_mixed_port_spec_sweep_on_space`: the lumped port
/// leads the S-matrix, the closed form of the order-1 cookbook test holds,
/// and the CLI's S equals the library's. The guide is the cookbook's length
/// (`L = 1.2`, so the sheet's evanescent field has decayed at the port) on
/// a `4 × 2` face over 4 layers, 32 cells for the default test tier.
#[test]
fn a_mixed_wave_and_lumped_spec_at_order_two_matches_the_library() {
    let r_ohm = z_te(2.5) * geode_core::constants::ETA_0_OHM;
    let base = axial_spec("p2-mixed", (4, 2, 4, 1.2), &[2.5]);
    let file = edited_base("p2-mixed-order2", &base, p2_mixed_edit(r_ohm));
    let v = json(&geode(&["driven", file.to_str().unwrap()]));
    assert_eq!(v["mesh"]["element_order"], 2);
    assert_eq!(v["ports"].as_array().unwrap().len(), 1);
    assert_eq!(v["wave_ports"].as_array().unwrap().len(), 1);
    let row = &v["results"][0];
    let (s, n) = s_matrix(row);
    assert_eq!(n, 2);
    assert!(reciprocity_err(&s, n) < 1e-8, "reciprocity");
    assert!(
        sigma_max_2x2(&s) <= 1.0 + 1e-8,
        "passive: {}",
        sigma_max_2x2(&s)
    );
    assert_eq!(row["wave_channels"][0]["channel"], 1, "lumped port leads");
    assert_eq!(row["wave_channels"][0]["port"], 0);
    assert!(f64_at(&row["residual_rel"]) < 1e-9);
    // The closed form of a uniform sheet on TE₁₀ (Z_TE from the reported
    // β), as the order-1 cookbook test: the matched sheet reflects little,
    // and the uniform lumped port carries 8/π² of the transmitted power.
    let z_s = r_ohm / geode_core::constants::ETA_0_OHM * A / B_DIM;
    let z_te = f64_at(&row["k0"]) / f64_at(&row["wave_channels"][0]["beta"][0]);
    let gamma = ((z_s - z_te) / (z_s + z_te)).abs();
    let s_ww = s[3].norm();
    let t2 = s[1].norm_sqr();
    let want_t2 = TE10_UNIFORM_FRACTION * (1.0 - gamma * gamma);
    eprintln!(
        "p=2 k0 = 2.5: |S_ww| = {s_ww:.4} vs |Γ| = {gamma:.4}; |S_lw|² = {t2:.4} vs {want_t2:.4}"
    );
    assert!((s_ww - gamma).abs() < 0.05, "|S_ww| {s_ww} vs {gamma}");
    assert!((t2 - want_t2).abs() < 0.05, "|S_lw|² {t2} vs {want_t2}");
    assert_p2_library_parity(&v, Some(r_ohm));
}

/// The p=2 TM guard is warn-only (the #905 / #958 ruling, carried by
/// issue #2007): a sweep the order-1 guard rejects — at or above the
/// port's TM limit on a coarse axial guide — solves at order 2 (exit 0)
/// and carries, per geometric port, the guard's note and the library's
/// `p2_resolution_warning` in `warnings[]` (kind `tm_guard`) and in
/// `wave_ports[].tm_warning`. The estimate itself is the P2 face value.
#[test]
fn the_tm_guard_at_order_two_warns_and_the_sweep_solves() {
    let mesh = (8, 4, 1, 0.5);
    let k0s = [2.5, 3.4];
    // Order 1: rejected, as before.
    for cmd in ["check", "driven"] {
        let file = axial_spec(&format!("p2-tm-order1-{cmd}"), mesh, &k0s);
        let msg = error_message(&geode(&[cmd, file.to_str().unwrap()]), cmd, "invalid_spec");
        assert!(
            msg.contains("TM limit") && !msg.contains("element_order"),
            "{msg}"
        );
    }
    // Order 2: the same spec is a warning.
    for cmd in ["check", "driven"] {
        let base = axial_spec(&format!("p2-tm-{cmd}"), mesh, &k0s);
        let file = order_two_spec(&format!("p2-tm-order2-{cmd}"), &base);
        let out = geode(&[cmd, file.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(out.status.success(), "{cmd}: {stderr}");
        let v = json(&out);
        assert_eq!(v["mesh"]["element_order"], 2);
        // The P2 face value: within 0.1 % of the analytic TM11 (the P1
        // face value of this 8 × 4 face is 3.661, 1.4 % above).
        assert!(
            (f64_at(&v["wave_ports"][0]["tm_k_c_face"]) - tm11()).abs() < 1e-3 * tm11(),
            "{v:#}"
        );
        for (i, port) in ["port_in", "port_out"].iter().enumerate() {
            let ws = tm_guard_warnings(&v, i);
            assert_eq!(ws.len(), 2, "{port}: {ws:#?}\n{v:#}");
            let mine: Vec<_> = v["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|w| w["kind"] == "tm_guard" && w["wave_port"] == i)
                .collect();
            assert!(mine.iter().all(|w| w["physical_group"] == *port), "{v:#}");
            let [guard, note] = [ws[0].as_str(), ws[1].as_str()];
            assert!(
                guard.starts_with(&format!("wave port `{port}`: the sweep frequency ")),
                "{guard}"
            );
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
            assert!(
                close(hz_after(guard, "the sweep frequency "), k0_hz(3.4))
                    && close(
                        hz_after(guard, "the port's TM limit "),
                        f64_at(&v["wave_ports"][i]["tm_limit_hz"])
                    )
                    && guard.contains("is at or above the port's TM limit")
                    && guard.contains("element_order = 2")
                    && guard.contains("warning, not an error")
                    && guard.contains("at risk of an unterminated TM mode")
                    && guard.contains("does not show that one propagates")
                    && guard.contains("keep every sweep frequency below"),
                "{guard}"
            );
            assert!(
                note.contains("the TM guard margin is")
                    && note.contains("the second-order element does not narrow it")
                    && note.contains("refine the guide's axial mesh below"),
                "{note}"
            );
            assert!(
                !note.contains("P1 face estimate"),
                "the estimate is the P2 face value: {note}"
            );
            let tm_warning = v["wave_ports"][i]["tm_warning"]
                .as_str()
                .unwrap_or_else(|| panic!("{v:#}"));
            for w in [guard, note] {
                assert!(stderr.contains(&format!("warning: {w}")), "{stderr}");
                assert!(tm_warning.contains(w), "{v:#}");
            }
        }
        if cmd == "driven" {
            assert_eq!(v["results"].as_array().unwrap().len(), k0s.len());
        }
    }
}

/// `--touchstone` classifies wave channels on the order-1 port-face modes
/// (no order-2 classification path exists), so at order 2 it is rejected
/// rather than mixing p=1 cutoffs into a p=2 file.
#[test]
fn touchstone_with_wave_ports_is_rejected_at_order_two() {
    let ts_dir = scratch("p2-touchstone");
    let ts = ts_dir.join("p2.s2p");
    let base = axial_spec("p2-touchstone", P2_MESH, &[2.5]);
    let file = edited_base("p2-touchstone-order2", &base, |v| {
        v["element_order"] = serde_json::json!(2);
        v["wave_ports"] = serde_json::json!([
            {"physical_group": "port_in", "reference_ohm": 50.0},
            {"physical_group": "port_out", "reference_ohm": 50.0}
        ]);
    });
    let out = geode(&[
        "driven",
        file.to_str().unwrap(),
        "--touchstone",
        ts.to_str().unwrap(),
    ]);
    let msg = error_message(&out, "driven", "invalid_spec");
    assert!(
        msg.contains("element_order = 2")
            && msg.contains("--touchstone")
            && msg.contains("wave port"),
        "{msg}"
    );
    assert!(!ts.exists(), "nothing is written");
    // A lumped-port spec at order 2 still writes its Touchstone file.
    let dir = scratch("p2-touchstone-lumped");
    let mesh = two_port_box::write(&dir);
    let mut v = two_port_box::spec(
        &mesh,
        serde_json::json!({ "unit": "ghz", "values": [1.0] }),
        None,
    );
    v["element_order"] = serde_json::json!(2);
    let file = ScratchFile::write_in(dir, "spec.json", v.to_string());
    let ts_dir = scratch("p2-touchstone-lumped-out");
    let ts = ts_dir.join("lumped.s2p");
    let out = geode(&[
        "driven",
        file.to_str().unwrap(),
        "--touchstone",
        ts.to_str().unwrap(),
    ]);
    let v = json(&out);
    assert_eq!(v["mesh"]["element_order"], 2);
    assert!(ts.is_file(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn outdir_with_wave_ports_is_rejected_at_order_two() {
    let dir = scratch("p2-wave-outdir");
    let outdir = dir.join("fields");
    let base = axial_spec("p2-wave-outdir", P2_MESH, &[2.5]);
    let file = edited_base("p2-wave-outdir-order2", &base, |v| {
        v["element_order"] = serde_json::json!(2);
    });
    let out = geode(&[
        "driven",
        file.to_str().unwrap(),
        "--outdir",
        outdir.to_str().unwrap(),
    ]);
    let msg = error_message(&out, "driven", "invalid_spec");
    assert!(
        msg.contains("element_order = 2") && msg.contains("--outdir"),
        "{msg}"
    );
    assert!(!outdir.exists());
}

/// The degeneracy warnings come from the face modes of the run's element
/// order (issue #2007): on the `2 × 2` face of a unit-square guide the p=2
/// modes 5 and 6 are an ambiguous pair that the p=1 modes do not flag.
#[test]
fn degeneracy_warnings_follow_the_element_order() {
    let g = extruded_rect_waveguide_mesh(2, 2, 1, 1.0, 1.0, 0.5);
    for (order, k0, warned) in [(1, 2.0, false), (2, 9.5, true)] {
        let base = guide_spec(&format!("degeneracy-base-p{order}"), &g, &[k0]);
        let file = edited_base(&format!("degeneracy-p{order}"), &base, |v| {
            v["element_order"] = serde_json::json!(order);
            for w in v["wave_ports"].as_array_mut().unwrap() {
                w["n_modes"] = serde_json::json!(6);
            }
        });
        for cmd in ["check", "driven"] {
            // Order 1 only needs `check`: its six-mode sweep is not at issue.
            if order == 1 && cmd == "driven" {
                continue;
            }
            let v = json(&geode(&[cmd, file.to_str().unwrap()]));
            let ambiguous: Vec<_> = v["warnings"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|w| {
                    w["kind"]
                        .as_str()
                        .is_some_and(|k| k.starts_with("wave_port_degeneracy"))
                })
                .collect();
            assert_eq!(!ambiguous.is_empty(), warned, "p={order} {cmd}: {v:#}");
            if warned {
                assert!(
                    ambiguous
                        .iter()
                        .any(|w| w["wave_port"] == 0
                            && w["kind"] == "wave_port_degeneracy_ambiguous"),
                    "{cmd}: {v:#}"
                );
            }
        }
    }
}
