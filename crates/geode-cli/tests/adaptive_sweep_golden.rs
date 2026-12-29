//! Golden tests for the adaptive frequency sweep, JSONL progress and
//! parallel frequency points (issue #708, Epic #702 Phase 6a), run
//! through the real `geode driven` binary.
//!
//! * **Spiral smoke** (`spiral_golden_smoke.json`, Leontovich copper —
//!   the reduced-order model projects the impedance-surface mass once and
//!   re-evaluates its `√ω` coefficient per frequency): a 16-point
//!   1–20 GHz sweep with `sweep.adaptive` (tolerance `1e-6`) against the
//!   dense direct sweep (`--jobs 2`) at the same points. At least one
//!   interpolated (`solved: false`) row; every `Z` / `S` within the
//!   tolerance; `--touchstone` writes every row; `--progress` emits the
//!   documented JSONL events.
//! * **Patch smoke, Silver-Müller variant** (`patch_extract_smoke.json`
//!   with the UPML shell removed and the PEC outer wall swapped for a
//!   first-order Silver-Müller wall — the UPML itself is re-assembled per
//!   frequency and stays on the dense sweep): an 11-point 2.0–3.0 GHz
//!   adaptive sweep against the dense sweep; and (default tier) a 4-point
//!   dense sweep with `--jobs 2 --threads 4 --progress` bit-identical to
//!   `--jobs 1 --threads 2` (same per-factorization thread count).
//! * **Exhausted snapshot budget** (default tier, issue #747): the patch
//!   smoke at three points with `max_snapshots = 1` — one interpolated
//!   row, one exact full-order fallback row, `--outdir` fields for the
//!   solved rows only.
//! * **Wave and mixed ports** (default tier, issue #774): the
//!   `waveguide_mixed_smoke.json` guide (mixed) and its pure-wave variant,
//!   adaptive vs dense over an 11-point band and a cutoff-crossing band
//!   (`|ΔS_ij| ≤ TOL` on every entry, `β` bit-equal), a grid point exactly
//!   at cutoff failing like the dense sweep, an exhausted budget whose
//!   fallback row is the dense row, a dispersive fill rejected, and
//!   (issue #776 walls) Leontovich sidewalls on the pure-wave and mixed
//!   guides plus a Silver-Müller end cap. See
//!   the section header below for the measured numbers.
//! * **`sweep.adaptive` + `sensitivity` bypass** (issue #1627, Epic #841
//!   Phase 4, `#[ignore]`d like the comparisons above): on the spiral
//!   sensitivity smoke fixture the bypass run's gradients equal the dense
//!   run's, the report carries the full-order / cost / ROM-parity
//!   warnings, `forward_parity` reports the ROM delta non-fatally, and
//!   `--check-gradient` passes with its FD solves forced dense.
//!
//! * **`sensitivity.rom_gradient`** (default tier, issue #2090):
//!   reduced-order gradients against the full-order N-port adjoint on the
//!   two-port lumped guide, FD checks, fallback flags and the `invalid_spec`
//!   prerequisites. See the section header below.
//!
//! The two adaptive-vs-dense comparisons are `#[ignore]`d — slow in a
//! debug build (the per-frequency assembly runs unoptimized) — and run in
//! release in CI:
//!
//! ```sh
//! cargo test -p geode-cli --release --test adaptive_sweep_golden -- --ignored
//! ```
//!
//! The `Z` bound is `10 × tolerance` relative: the tolerance bounds the
//! relative **residual**, and the error exceeds it by the conditioning of
//! `A(ω)` — measured on these fixtures (release, issue #708): spiral
//! 40-point sweep `|ΔZ|/|Z| ≤ 4e-12` at tolerance 1e-6, patch 41-point
//! `|ΔZ|/|Z| = 1.0e-6` at tolerance 1e-6 (≈ 1.5 × its worst indicator
//! 6.5e-7). `|ΔS|` is held to the tolerance itself.

#[path = "support/scratch.rs"]
mod scratch_support;

use std::path::{Path, PathBuf};
use std::process::Command;

use scratch_support::Scratch;
use serde_json::Value;

#[path = "support/cli.rs"]
mod cli_support;
use cli_support::manifest_dir;

/// `fixture` with its mesh path made absolute and `edit` applied,
/// written to `dir/name`.
fn spec_from(
    fixture: &str,
    mesh: &str,
    dir: &Path,
    name: &str,
    edit: impl FnOnce(&mut Value),
) -> PathBuf {
    let raw = std::fs::read_to_string(manifest_dir().join("tests/fixtures").join(fixture)).unwrap();
    let mut v: Value = serde_json::from_str(&raw).unwrap();
    let mesh = manifest_dir()
        .join("../geode-core/tests/fixtures")
        .join(mesh)
        .canonicalize()
        .expect("fixture mesh");
    v["mesh"]["path"] = mesh.display().to_string().into();
    edit(&mut v);
    let path = dir.join(name);
    std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    path
}

/// Run `geode driven <spec> <extra…>`: the JSON report and stderr.
fn driven(spec: &Path, extra: &[&str]) -> (Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_geode"))
        .arg("driven")
        .arg(spec)
        .args(extra)
        .output()
        .expect("spawn geode");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "geode driven failed ({}):\nstderr: {stderr}\nstdout: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout)
    );
    (
        serde_json::from_slice(&out.stdout).expect("report is JSON"),
        stderr,
    )
}

/// The JSONL progress events in `stderr` (every `{`-line must parse).
fn events(stderr: &str) -> Vec<Value> {
    stderr
        .lines()
        .filter(|l| l.starts_with('{'))
        .map(|l| serde_json::from_str(l).expect("progress line is JSON"))
        .collect()
}

/// Sorted `index` of every `point` event.
fn point_indices(events: &[Value]) -> Vec<u64> {
    let mut indices: Vec<u64> = events
        .iter()
        .filter(|e| e["event"] == "point")
        .map(|e| {
            assert!(e["frequency_hz"].is_f64() && e["residual_rel"].is_f64());
            assert!(e["solved"].is_boolean());
            e["index"].as_u64().unwrap()
        })
        .collect();
    indices.sort_unstable();
    indices
}

fn c(v: &Value) -> (f64, f64) {
    (v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Compare an adaptive report against the dense one at the same
/// frequencies; return `(n_interpolated, max |ΔZ|/|Z|, max |ΔS|)` over
/// every row, after checking the `solved` flags against the reported
/// snapshot / fallback lists.
fn compare(dense: &Value, adaptive: &Value, tol: f64) -> (usize, f64, f64) {
    let stats = &adaptive["solver"]["adaptive"];
    assert_eq!(stats["tolerance"].as_f64().unwrap(), tol);
    let full: Vec<f64> = stats["snapshot_frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .chain(stats["fallback_frequencies_hz"].as_array().unwrap())
        .map(|f| f.as_f64().unwrap())
        .collect();
    let (d, a) = (
        dense["results"].as_array().unwrap(),
        adaptive["results"].as_array().unwrap(),
    );
    assert_eq!(d.len(), a.len());
    let (mut n_interp, mut ez, mut es) = (0, 0.0_f64, 0.0_f64);
    for (rd, ra) in d.iter().zip(a) {
        let f = ra["frequency_hz"].as_f64().unwrap();
        assert_eq!(f, rd["frequency_hz"].as_f64().unwrap());
        // Dense rows carry no `solved` flag; adaptive rows always do.
        assert!(rd.get("solved").is_none());
        let solved = ra["solved"].as_bool().expect("adaptive row has `solved`");
        assert_eq!(solved, full.contains(&f), "solved flag at {f} Hz");
        if !solved {
            n_interp += 1;
            assert!(ra["residual_rel"].as_f64().unwrap() <= tol);
        }
        let zd = c(&rd["z_ohm"][0][0]);
        ez = ez.max(dist(c(&ra["z_ohm"][0][0]), zd) / zd.0.hypot(zd.1));
        es = es.max(dist(c(&ra["s"][0][0]), c(&rd["s"][0][0])));
    }
    assert_eq!(n_interp, stats["n_interpolated"].as_u64().unwrap() as usize);
    assert_eq!(
        d.len() - n_interp,
        stats["n_solved"].as_u64().unwrap() as usize
    );
    (n_interp, ez, es)
}

const TOL: f64 = 1e-6;

#[test]
#[ignore = "heavy in debug (~2 min: 25 spiral factorizations); CI runs it in release with --ignored"]
fn spiral_smoke_adaptive_sweep_matches_dense_sweep() {
    let dir = Scratch::new("geode-cli-adaptive-", "spiral");
    let band = serde_json::json!({ "unit": "ghz", "start": 1.0, "stop": 20.0, "count": 16 });
    let dense_spec = spec_from(
        "spiral_golden_smoke.json",
        "spiral_3p5_smoke.msh",
        &dir,
        "dense.json",
        |v| v["frequencies"] = band.clone(),
    );
    let adaptive_spec = spec_from(
        "spiral_golden_smoke.json",
        "spiral_3p5_smoke.msh",
        &dir,
        "adaptive.json",
        |v| {
            v["frequencies"] = band.clone();
            v["sweep"] = serde_json::json!({ "adaptive": { "tolerance": TOL } });
        },
    );
    let (dense, _) = driven(&dense_spec, &["--jobs", "2"]);
    assert_eq!(dense["solver"]["jobs"], 2);
    assert!(dense["solver"].get("adaptive").is_none());
    let s1p = dir.join("spiral.s1p");
    let (adaptive, stderr) = driven(
        &adaptive_spec,
        &["--progress", "--touchstone", s1p.to_str().unwrap()],
    );

    let stats = &adaptive["solver"]["adaptive"];
    let (n_interp, ez, es) = compare(&dense, &adaptive, TOL);
    println!(
        "spiral: {} factorizations for 16 points ({n_interp} interpolated, reduced order {}), \
         converged = {}, worst η = {:.3e}; max |ΔZ|/|Z| = {ez:.3e}, max |ΔS11| = {es:.3e}; \
         wall dense (--jobs 2) = {:.2} s, adaptive = {:.2} s",
        stats["n_factorizations"],
        stats["reduced_order"],
        stats["converged"],
        stats["worst_residual"].as_f64().unwrap(),
        dense["solver"]["wall_time_s"].as_f64().unwrap(),
        adaptive["solver"]["wall_time_s"].as_f64().unwrap(),
    );
    assert_eq!(stats["converged"], true);
    assert!(n_interp >= 1, "no interpolated row in the comparison");
    assert!(ez <= 10.0 * TOL, "max |ΔZ|/|Z| = {ez:.3e}");
    assert!(es <= TOL, "max |ΔS11| = {es:.3e}");

    // Touchstone: every requested frequency is a data row.
    let text = std::fs::read_to_string(&s1p).unwrap();
    let data_rows = text
        .lines()
        .filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .count();
    assert_eq!(data_rows, 16, "{text}");
    assert!(adaptive["touchstone_file"]["sha256"].is_string());

    // JSONL progress: sweep_start, one snapshot per factorization, one
    // point per row, sweep_done.
    let events = events(&stderr);
    let kinds: Vec<&str> = events
        .iter()
        .map(|e| e["event"].as_str().unwrap())
        .collect();
    assert_eq!(kinds.first(), Some(&"sweep_start"));
    assert_eq!(kinds.last(), Some(&"sweep_done"));
    assert_eq!(events[0]["method"], "adaptive");
    assert_eq!(events[0]["command"], "driven");
    assert_eq!(events[0]["n_frequencies"], 16);
    let n_snap = kinds.iter().filter(|k| **k == "snapshot").count();
    assert_eq!(n_snap as u64, stats["n_factorizations"].as_u64().unwrap());
    assert_eq!(point_indices(&events), (0..16).collect::<Vec<_>>());
    let done = events.last().unwrap();
    assert_eq!(done["n_interpolated"].as_u64().unwrap(), n_interp as u64);
    let mut last = 0.0;
    for e in &events {
        let t = e["elapsed_s"].as_f64().unwrap();
        assert!(t >= last, "elapsed_s is monotone on a serial sweep");
        last = t;
    }
}

/// The `sweep.adaptive` + `sensitivity` bypass (Epic #841 Phase 4, issue
/// #1627) on the spiral sensitivity smoke fixture (one lumped port, `eps_r`
/// parameters), where the combination used to be `invalid_spec`:
///
/// * **Legacy `|S11|²` path** (no `sensitivity.frequencies`): the run
///   succeeds, the gradients equal the dense run's (both are the path's
///   own full-order solves, independent of the sweep), the report carries
///   the full-order + cost warnings, and `--check-gradient` passes (its
///   FD solves are forced dense);
/// * **N-port path** (`sensitivity.frequencies` named): same gradient
///   equality; `forward_parity` reports the ROM-vs-full-order delta at
///   the differentiated frequencies as a non-fatal diagnostic, with
///   warning `sensitivity_forward_parity` but no cost note; a dense run's
///   `forward_parity` stays at round-off (its hard `1e-8` bound
///   unchanged).
#[test]
#[ignore = "heavy (~2.5 min in release: 4 spiral driven runs with FD checks); CI runs it in release with --ignored"]
fn adaptive_sweep_with_sensitivity_runs_full_order_gradients() {
    let dir = Scratch::new("geode-cli-adaptive-", "sens-bypass");
    let dense_empty_warnings = |r: &Value| {
        r["sensitivities"]
            .get("warnings")
            .is_none_or(|w| w.as_array().unwrap().is_empty())
    };
    let grad_scale = |s: &Value| -> f64 {
        s["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["gradient"].as_f64().unwrap().abs())
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE)
    };
    let max_grad_delta = |a: &Value, b: &Value| -> f64 {
        let (ea, eb) = (
            a["entries"].as_array().unwrap(),
            b["entries"].as_array().unwrap(),
        );
        assert_eq!(ea.len(), eb.len());
        let scale = grad_scale(a);
        ea.iter()
            .zip(eb)
            .map(|(x, y)| {
                (x["gradient"].as_f64().unwrap() - y["gradient"].as_f64().unwrap()).abs() / scale
            })
            .fold(0.0, f64::max)
    };
    let kinds = |s: &Value| -> Vec<String> {
        s["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["kind"].as_str().unwrap().to_string())
            .collect()
    };

    // The legacy one-lumped-port |S11|² path.
    let legacy_dense = spec_from(
        "driven_spiral_sensitivity_smoke.json",
        "spiral_3p5_smoke.msh",
        &dir,
        "legacy-dense.json",
        |_| {},
    );
    let legacy_bypass = spec_from(
        "driven_spiral_sensitivity_smoke.json",
        "spiral_3p5_smoke.msh",
        &dir,
        "legacy-bypass.json",
        |v| v["sweep"] = serde_json::json!({ "adaptive": { "tolerance": TOL } }),
    );
    let (rd, _) = driven(&legacy_dense, &["--jobs", "2"]);
    let (ra, _) = driven(&legacy_bypass, &["--check-gradient"]);
    assert!(rd["sensitivities"]["observable"] == "s11_mag_sq");
    assert!(dense_empty_warnings(&rd), "dense run gains no warnings");
    assert!(ra["solver"].get("adaptive").is_some());
    let ka = kinds(&ra["sensitivities"]);
    assert!(
        ka.iter().any(|k| k == "sensitivity_full_order_gradients"),
        "{ka:?}"
    );
    assert!(
        ka.iter().any(|k| k == "sensitivity_full_order_cost"),
        "{ka:?}"
    );
    let d = max_grad_delta(&rd["sensitivities"], &ra["sensitivities"]);
    assert!(d < 1e-12, "legacy gradients drifted under the ROM: {d:.3e}");

    // The N-port path (`sensitivity.frequencies` named), on a 4-point
    // band whose 2-snapshot ROM (seeds 1 and 12 GHz) keeps both
    // differentiated frequencies interpolated (their residual indicators
    // sit near 0.6, so tolerance 0.9 leaves the worst-case ROM error in
    // place; the run must still succeed with the non-fatal diagnostic).
    let band = serde_json::json!({ "unit": "ghz", "values": [1.0, 5.0, 12.0, 20.0] });
    let nport_edit = |v: &mut Value| {
        v["frequencies"] = band.clone();
        v["sensitivity"]["frequencies"] =
            serde_json::json!({ "unit": "ghz", "values": [5.0, 20.0] });
    };
    let nport_dense = spec_from(
        "driven_spiral_sensitivity_smoke.json",
        "spiral_3p5_smoke.msh",
        &dir,
        "nport-dense.json",
        nport_edit,
    );
    let nport_bypass = spec_from(
        "driven_spiral_sensitivity_smoke.json",
        "spiral_3p5_smoke.msh",
        &dir,
        "nport-bypass.json",
        |v| {
            nport_edit(v);
            v["sweep"] =
                serde_json::json!({ "adaptive": { "tolerance": 0.9, "max_snapshots": 2 } });
        },
    );
    let (nd, _) = driven(&nport_dense, &["--jobs", "2"]);
    let (na, _) = driven(&nport_bypass, &["--check-gradient"]);
    assert!(nd["sensitivities"]["observable"] == "driven_observables");
    let pd = nd["sensitivities"]["forward_parity"].as_f64().unwrap();
    assert!(pd <= 1e-8, "dense forward_parity regressed: {pd:.3e}");
    // The dense run's hard parity bound is unchanged: no bypass warnings.
    assert!(dense_empty_warnings(&nd));
    let d = max_grad_delta(&nd["sensitivities"], &na["sensitivities"]);
    assert!(d < 1e-12, "N-port gradients drifted under the ROM: {d:.3e}");
    let n_interp = na["solver"]["adaptive"]["n_interpolated"].as_u64().unwrap();
    let pa = na["sensitivities"]["forward_parity"].as_f64().unwrap();
    println!("bypass N-port: n_interpolated = {n_interp}, forward_parity = {pa:.3e}");
    assert!(
        pa.is_finite(),
        "the non-fatal ROM delta must still be reported"
    );
    assert!(
        n_interp >= 1,
        "no interpolated row at a differentiated frequency"
    );
    assert!(
        n_interp >= 1,
        "no interpolated row at a differentiated frequency"
    );
    assert!(
        pa > 1e-12,
        "an interpolated row's ROM delta must be a real, non-fatal diagnostic"
    );
    let kn = kinds(&na["sensitivities"]);
    assert!(
        kn.iter().any(|k| k == "sensitivity_full_order_gradients"),
        "{kn:?}"
    );
    assert!(
        kn.iter().any(|k| k == "sensitivity_forward_parity"),
        "{kn:?}"
    );
    assert!(
        !kn.iter().any(|k| k == "sensitivity_full_order_cost"),
        "{kn:?}"
    );
}

/// The patch smoke as a Silver-Müller driven spec (UPML shell removed,
/// PEC outer wall → first-order Silver-Müller wall) over `count` points
/// in 2.0–3.0 GHz, optionally with `sweep.adaptive`.
fn patch_spec(dir: &Path, name: &str, count: usize, adaptive: bool) -> PathBuf {
    spec_from(
        "patch_extract_smoke.json",
        "patch_2g4_smoke.msh",
        dir,
        name,
        |v| {
            let o = v.as_object_mut().unwrap();
            o.remove("absorbing_regions");
            o.remove("extract");
            v["boundary_conditions"] = serde_json::json!({
                "pec": ["patch", "ground"],
                "silver_muller": ["outer_boundary"]
            });
            v["frequencies"] =
                serde_json::json!({ "unit": "ghz", "start": 2.0, "stop": 3.0, "count": count });
            if adaptive {
                v["sweep"] = serde_json::json!({ "adaptive": { "tolerance": TOL } });
            }
        },
    )
}

/// Default tier: `--jobs 2` on a dense sweep is bit-identical to the
/// serial sweep at the same per-factorization thread count (`--jobs 2
/// --threads 4` splits into two 2-thread LUs, issue #747), in frequency
/// order, and `--progress` emits one `point`
/// per row (in completion order) between `sweep_start` / `sweep_done`.
#[test]
fn patch_smoke_parallel_dense_sweep_is_deterministic_with_progress() {
    let dir = Scratch::new("geode-cli-adaptive-", "patch-jobs");
    let spec = patch_spec(&dir, "dense.json", 4, false);
    let (serial, stderr) = driven(&spec, &["--threads", "2"]);
    assert!(events(&stderr).is_empty(), "no progress without --progress");
    let (parallel, stderr) = driven(&spec, &["--jobs", "2", "--threads", "4", "--progress"]);
    assert_eq!(serial["results"], parallel["results"]);
    assert!(serial["solver"].get("jobs").is_none());
    assert_eq!(parallel["solver"]["jobs"], 2);
    assert!(parallel["results"][0].get("solved").is_none());
    let events = events(&stderr);
    assert_eq!(events.first().unwrap()["event"], "sweep_start");
    assert_eq!(events[0]["method"], "dense");
    assert_eq!(events[0]["jobs"], 2);
    assert_eq!(events.last().unwrap()["event"], "sweep_done");
    assert_eq!(events.last().unwrap()["n_interpolated"], 0);
    assert!(
        events
            .iter()
            .filter(|e| e["event"] == "point")
            .all(|e| e["solved"] == true)
    );
    assert_eq!(point_indices(&events), vec![0, 1, 2, 3]);
}

#[test]
#[ignore = "heavy in debug (~40 s: 17 patch factorizations); CI runs it in release with --ignored"]
fn patch_smoke_silver_muller_adaptive_sweep_matches_dense_sweep() {
    let dir = Scratch::new("geode-cli-adaptive-", "patch");
    let (dense, _) = driven(&patch_spec(&dir, "dense.json", 11, false), &["--jobs", "2"]);
    let (adaptive, _) = driven(&patch_spec(&dir, "adaptive.json", 11, true), &[]);
    let stats = &adaptive["solver"]["adaptive"];
    let (n_interp, ez, es) = compare(&dense, &adaptive, TOL);
    println!(
        "patch (Silver-Müller): {} factorizations for 11 points ({n_interp} interpolated), \
         worst η = {:.3e}; max |ΔZ|/|Z| = {ez:.3e}, max |ΔS11| = {es:.3e}",
        stats["n_factorizations"],
        stats["worst_residual"].as_f64().unwrap(),
    );
    assert_eq!(stats["converged"], true);
    assert!(n_interp >= 1, "no interpolated row in the comparison");
    assert!(ez <= 10.0 * TOL, "max |ΔZ|/|Z| = {ez:.3e}");
    assert!(es <= TOL, "max |ΔS11| = {es:.3e}");
}

/// Default tier (issue #747): an adaptive sweep whose snapshot budget is
/// exhausted sends the unconverged frequencies to the exact full-order
/// fallback. Patch smoke at 2 GHz, 2.00001 GHz and 3 GHz with
/// `max_snapshots = 1`: the single snapshot (2 GHz) interpolates its
/// close neighbour within `tolerance = 1e-3` (indicator ~1e-4), while
/// 3 GHz (indicator ~0.9) is a fallback row. The fallback row is
/// `solved: true` and bit-identical to the dense sweep at that point,
/// `n_factorizations` counts snapshots + fallbacks, and `--outdir`
/// exports fields for exactly the solved rows.
#[test]
fn patch_smoke_exhausted_budget_falls_back_to_exact_solves() {
    let dir = Scratch::new("geode-cli-adaptive-", "patch-fallback");
    let spec = |name: &str, values: &[f64], adaptive: bool| {
        let values = values.to_vec();
        spec_from(
            "patch_extract_smoke.json",
            "patch_2g4_smoke.msh",
            &dir,
            name,
            move |v| {
                let o = v.as_object_mut().unwrap();
                o.remove("absorbing_regions");
                o.remove("extract");
                v["boundary_conditions"] = serde_json::json!({
                    "pec": ["patch", "ground"],
                    "silver_muller": ["outer_boundary"]
                });
                v["frequencies"] = serde_json::json!({ "unit": "ghz", "values": values });
                if adaptive {
                    v["sweep"] = serde_json::json!({
                        "adaptive": { "tolerance": 1e-3, "max_snapshots": 1 }
                    });
                }
            },
        )
    };
    let outdir = dir.join("fields");
    let (adaptive, stderr) = driven(
        &spec("adaptive.json", &[2.0, 2.00001, 3.0], true),
        &["--progress", "--outdir", outdir.to_str().unwrap()],
    );
    let stats = &adaptive["solver"]["adaptive"];
    assert_eq!(stats["converged"], false, "{stats}");
    assert_eq!(stats["max_snapshots"], 1);
    assert_eq!(stats["snapshot_frequencies_hz"], serde_json::json!([2.0e9]));
    assert_eq!(stats["fallback_frequencies_hz"], serde_json::json!([3.0e9]));
    assert_eq!(stats["n_solved"], 2);
    assert_eq!(stats["n_interpolated"], 1);
    assert_eq!(stats["n_factorizations"], 2);

    let rows = adaptive["results"].as_array().unwrap();
    let solved: Vec<bool> = rows
        .iter()
        .map(|r| r["solved"].as_bool().unwrap())
        .collect();
    assert_eq!(solved, [true, false, true]);
    let interp = rows[1]["residual_rel"].as_f64().unwrap();
    assert!(
        interp > 0.0 && interp <= 1e-3,
        "interpolated η = {interp:e}"
    );
    // The fallback row is a full-order direct solve: residual at machine
    // precision, and bit-identical to the dense sweep at the same point.
    let fallback = &rows[2];
    assert!(fallback["residual_rel"].as_f64().unwrap() < 1e-10);
    let (dense, _) = driven(&spec("dense.json", &[3.0], false), &[]);
    let d = &dense["results"][0];
    assert_eq!(fallback["frequency_hz"], d["frequency_hz"]);
    assert_eq!(fallback["z_ohm"], d["z_ohm"]);
    assert_eq!(fallback["s"], d["s"]);
    assert_eq!(fallback["residual_rel"], d["residual_rel"]);

    // --outdir: a field file for each solved row only, plus the note.
    for (row, solved) in rows.iter().zip(&solved) {
        assert_eq!(row["field_file"].is_object(), *solved, "{row}");
    }
    let mut files: Vec<String> = std::fs::read_dir(&outdir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".vtu"))
        .collect();
    files.sort();
    assert_eq!(files, ["E_0000.vtu", "E_0002.vtu"]);
    assert!(stderr.contains("exports fields only for its 2 full-order rows"));

    // Progress: one snapshot event per snapshot, one point per row.
    let events = events(&stderr);
    let n_snap = events.iter().filter(|e| e["event"] == "snapshot").count();
    assert_eq!(n_snap, 1);
    assert_eq!(point_indices(&events), vec![0, 1, 2]);
}

// =====================================================================
// Wave-port and mixed lumped + wave adaptive sweeps (issue #774)
// =====================================================================
//
// Fixture: `waveguide_mixed_smoke.json` (the committed `2 × 1 × 1.2`
// guide mesh, 768 tets; TE₁₀ wave port `port_in`, full-face resistive
// sheet `port_out`) and its pure-wave variant (both faces wave ports).
// No `Z` exists for a wave channel, so the bar is `|ΔS_ij| ≤ TOL` over
// **every** entry, with each channel's reported `β` bit-equal to the dense
// sweep (the same library call). All default tier (each run ≈ 1–2 s in
// debug).
//
// Measured (tolerance 1e-6, macOS arm64, issue #774):
//
// | sweep | points | snapshots | fallbacks | interpolated | worst η | max |ΔS| |
// |---|---|---|---|---|---|---|
// | mixed, k0 2.0–3.0 | 11 | 7 | 0 | 4 | 8.0e-8 | 1.9e-9 |
// | pure wave, k0 2.0–3.0 | 11 | 6 | 0 | 5 | 1.4e-7 | 8.3e-14 |
// | mixed, k0 1.2–2.4 (crosses cutoff) | 13 | 6 | 0 | 7 | 8.4e-7 | 8.4e-9 |
// | pure wave, k0 1.2–2.4 (crosses cutoff) | 13 | 5 | 0 | 8 | 4.2e-7 | 1.3e-13 |
// | pure wave, Leontovich walls (#776), k0 2.0–3.0 | 11 | 8 | 0 | 3 | 2.4e-8 | 3.1e-10 |
// | mixed, Leontovich walls, k0 2.0–3.0 | 11 | 7 | 0 | 4 | 6.1e-7 | 1.5e-8 |
// | one wave port + Silver-Müller cap, k0 2.0–3.0 | 11 | 7 | 0 | 4 | 1.8e-7 | 2.1e-8 |
//
// `|ΔS|/η ≲ 1e-2` throughout: at a ≥ 2 % margin from the FEM cutoff
// (`k_c,h = 1.5674`; nearest grid points 1.5 and 1.6) the near-cutoff
// conditioning (module docs of `geode_core::driven::rom`) does not bite,
// so no tolerance is tightened.

/// The wave fixture over `frequencies`, optionally pure-wave (lumped
/// `ports` removed, both end faces wave ports) and adaptive.
fn guide_spec(
    dir: &Path,
    name: &str,
    pure_wave: bool,
    frequencies: Value,
    adaptive: Option<Value>,
) -> PathBuf {
    guide_spec_with(dir, name, pure_wave, frequencies, adaptive, |_| {})
}

/// [`guide_spec`], then `edit` (e.g. the walls, issue #776).
fn guide_spec_with(
    dir: &Path,
    name: &str,
    pure_wave: bool,
    frequencies: Value,
    adaptive: Option<Value>,
    edit: impl FnOnce(&mut Value),
) -> PathBuf {
    spec_from(
        "waveguide_mixed_smoke.json",
        "waveguide_2x1_smoke.msh",
        dir,
        name,
        move |v| {
            if pure_wave {
                v.as_object_mut().unwrap().remove("ports");
                v["wave_ports"] = serde_json::json!([
                    { "physical_group": "port_in" },
                    { "physical_group": "port_out" }
                ]);
            }
            v["frequencies"] = frequencies;
            if let Some(a) = adaptive {
                v["sweep"] = serde_json::json!({ "adaptive": a });
            }
            edit(v);
        },
    )
}

/// Row `r`'s S-matrix, row-major, and its size.
fn s_entries(r: &Value) -> (Vec<(f64, f64)>, usize) {
    let rows = r["s"].as_array().unwrap();
    let n = rows.len();
    (
        rows.iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(c))
            .collect(),
        n,
    )
}

/// Channel-aware [`compare`]: `solved` flags against the snapshot /
/// fallback lists, interpolated rows within the tolerance, every
/// channel's `β` bit-equal; returns `(n_interpolated, max |ΔS_ij|)` over
/// every entry of every row.
fn compare_channels(dense: &Value, adaptive: &Value, tol: f64) -> (usize, f64) {
    let stats = &adaptive["solver"]["adaptive"];
    assert_eq!(stats["tolerance"].as_f64().unwrap(), tol);
    let full: Vec<f64> = stats["snapshot_frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .chain(stats["fallback_frequencies_hz"].as_array().unwrap())
        .map(|f| f.as_f64().unwrap())
        .collect();
    let (d, a) = (
        dense["results"].as_array().unwrap(),
        adaptive["results"].as_array().unwrap(),
    );
    assert_eq!(d.len(), a.len());
    let (mut n_interp, mut es) = (0, 0.0_f64);
    for (rd, ra) in d.iter().zip(a) {
        let f = ra["frequency_hz"].as_f64().unwrap();
        assert_eq!(f, rd["frequency_hz"].as_f64().unwrap());
        assert!(rd.get("solved").is_none());
        let solved = ra["solved"].as_bool().expect("adaptive row has `solved`");
        assert_eq!(solved, full.contains(&f), "solved flag at {f} Hz");
        if !solved {
            n_interp += 1;
            assert!(ra["residual_rel"].as_f64().unwrap() <= tol);
        }
        let (wd, wa) = (
            rd["wave_channels"].as_array().unwrap(),
            ra["wave_channels"].as_array().unwrap(),
        );
        assert_eq!(wd.len(), wa.len());
        for (cd, ca) in wd.iter().zip(wa) {
            assert_eq!(cd["beta"], ca["beta"], "β at {f} Hz");
            assert_eq!(cd["propagating"], ca["propagating"]);
        }
        let ((sd, n), (sa, m)) = (s_entries(rd), s_entries(ra));
        assert_eq!(n, m);
        for (x, y) in sd.iter().zip(&sa) {
            es = es.max(dist(*x, *y));
        }
    }
    assert_eq!(n_interp, stats["n_interpolated"].as_u64().unwrap() as usize);
    assert_eq!(
        d.len() - n_interp,
        stats["n_solved"].as_u64().unwrap() as usize
    );
    (n_interp, es)
}

/// Dense vs adaptive over `frequencies` on the mixed fixture or its
/// pure-wave variant: converged, ≥ 1 interpolated row, `|ΔS_ij| ≤ TOL`,
/// `β` bit-equal. Returns the adaptive report.
fn wave_adaptive_matches_dense(name: &str, pure_wave: bool, frequencies: Value) -> Value {
    wave_adaptive_matches_dense_with(name, pure_wave, frequencies, |_| {})
}

/// [`wave_adaptive_matches_dense`] with both specs `edit`ed alike (e.g.
/// the walls, issue #776).
fn wave_adaptive_matches_dense_with(
    name: &str,
    pure_wave: bool,
    frequencies: Value,
    edit: impl Fn(&mut Value),
) -> Value {
    let dir = Scratch::new("geode-cli-adaptive-", name);
    let (dense, _) = driven(
        &guide_spec_with(
            &dir,
            "dense.json",
            pure_wave,
            frequencies.clone(),
            None,
            &edit,
        ),
        &[],
    );
    let (adaptive, stderr) = driven(
        &guide_spec_with(
            &dir,
            "adaptive.json",
            pure_wave,
            frequencies,
            Some(serde_json::json!({ "tolerance": TOL })),
            &edit,
        ),
        &["--progress"],
    );
    let stats = &adaptive["solver"]["adaptive"];
    let (n_interp, es) = compare_channels(&dense, &adaptive, TOL);
    eprintln!(
        "{name}: {} points, {} snapshots, {} fallbacks, {n_interp} interpolated, worst η = {:.2e}, \
         max |ΔS| = {es:.2e}",
        dense["results"].as_array().unwrap().len(),
        stats["snapshot_frequencies_hz"].as_array().unwrap().len(),
        stats["fallback_frequencies_hz"].as_array().unwrap().len(),
        stats["worst_residual"].as_f64().unwrap(),
    );
    assert_eq!(stats["converged"], true, "{stats}");
    assert!(n_interp >= 1, "no interpolated row: {stats}");
    assert!(es <= TOL, "{name}: max |ΔS| = {es:.3e}");
    // The progress stream: `adaptive` method, a snapshot event per
    // snapshot, one point per row.
    let events = events(&stderr);
    assert_eq!(events[0]["event"], "sweep_start");
    assert_eq!(events[0]["method"], "adaptive");
    let n_snap = events.iter().filter(|e| e["event"] == "snapshot").count();
    assert_eq!(
        n_snap,
        stats["snapshot_frequencies_hz"].as_array().unwrap().len()
    );
    let n = adaptive["results"].as_array().unwrap().len() as u64;
    assert_eq!(point_indices(&events), (0..n).collect::<Vec<_>>());
    adaptive
}

/// Mixed lumped + wave fixture over an 11-point band (the fixture's own
/// three points are exactly the three seeds, which would interpolate
/// nothing).
#[test]
fn waveguide_mixed_adaptive_sweep_matches_dense_sweep() {
    let adaptive = wave_adaptive_matches_dense(
        "wave-mixed-band",
        false,
        serde_json::json!({ "unit": "k0", "start": 2.0, "stop": 3.0, "count": 11 }),
    );
    assert_eq!(adaptive["results"][0]["s"].as_array().unwrap().len(), 2);
}

/// Pure-wave variant over the same band; interpolated rows are
/// reciprocal (`S₂₁ = S₁₂`) to 1e-10.
#[test]
fn waveguide_pure_wave_adaptive_sweep_matches_dense_sweep() {
    let adaptive = wave_adaptive_matches_dense(
        "wave-pure-band",
        true,
        serde_json::json!({ "unit": "k0", "start": 2.0, "stop": 3.0, "count": 11 }),
    );
    for r in adaptive["results"].as_array().unwrap() {
        assert!(r["ports"].as_array().unwrap().is_empty());
        if r["solved"] == false {
            let (s, n) = s_entries(r);
            assert_eq!(n, 2);
            assert!(dist(s[1], s[2]) <= 1e-10, "reciprocity {:?}", (s[1], s[2]));
        }
    }
}

/// Wave ports with walls (issue #776) under `sweep.adaptive`: the ROM's
/// base operator assembles the same `impedance_walls` as the dense sweep
/// and re-evaluates each wall's coefficient per frequency. Three legs on
/// the 11-point band, each `|ΔS_ij| ≤ TOL` with `β` bit-equal:
///
/// * pure wave, every sidewall a Leontovich conductor (σ = 10⁴ S/m, no
///   PEC — the #776 lossy-guide configuration);
/// * mixed lumped + wave, the same Leontovich walls;
/// * one wave port on `port_in`, PEC sidewalls, a Silver-Müller cap on
///   `port_out` (an SM wall away from every port rim; on a rim it is
///   `invalid_spec`, see `wave_port_driven.rs`).
///
/// The lossy legs are strictly passive.
#[test]
fn waveguide_walls_adaptive_sweep_matches_dense_sweep() {
    let band = serde_json::json!({ "unit": "k0", "start": 2.0, "stop": 3.0, "count": 11 });
    let leontovich = |v: &mut Value| {
        v["boundary_conditions"] = serde_json::json!({
            "pec": [],
            "leontovich": [{ "physical_group": "walls", "conductivity_s_m": 1e4 }]
        });
    };
    for (name, pure) in [
        ("wave-pure-leontovich", true),
        ("wave-mixed-leontovich", false),
    ] {
        let adaptive = wave_adaptive_matches_dense_with(name, pure, band.clone(), leontovich);
        for r in adaptive["results"].as_array().unwrap() {
            let (s, n) = s_entries(r);
            assert_eq!(n, 2);
            // Column 0 power: |S11|² + |S21|² visibly < 1 — the walls
            // are really lossy (a PEC guide is unitary to ~1e-12).
            let p = s[0].0.powi(2) + s[0].1.powi(2) + s[2].0.powi(2) + s[2].1.powi(2);
            assert!(p < 1.0 - 1e-4, "{name}: wall loss, P = {p}");
        }
    }
    let adaptive = wave_adaptive_matches_dense_with("wave-sm-cap", true, band, |v| {
        v["wave_ports"] = serde_json::json!([{ "physical_group": "port_in" }]);
        v["boundary_conditions"]["silver_muller"] = serde_json::json!(["port_out"]);
    });
    assert_eq!(adaptive["results"][0]["s"].as_array().unwrap().len(), 1);
}

/// A band crossing the TE₁₀ cutoff (k0 1.2–2.4, 13 points), mixed and
/// pure-wave: evanescent rows below, propagating above, no grid point
/// within 2 % of the reported FEM cutoff.
#[test]
fn waveguide_cutoff_crossing_adaptive_sweep_matches_dense_sweep() {
    let freqs = serde_json::json!({ "unit": "k0", "start": 1.2, "stop": 2.4, "count": 13 });
    for (name, pure) in [("wave-mixed-cutoff", false), ("wave-pure-cutoff", true)] {
        let adaptive = wave_adaptive_matches_dense(name, pure, freqs.clone());
        let k_c = adaptive["wave_ports"][0]["modes"][0]["k_c"]
            .as_f64()
            .unwrap();
        let rows = adaptive["results"].as_array().unwrap();
        let mut propagating = Vec::new();
        for r in rows {
            let k0 = r["k0"].as_f64().unwrap();
            assert!(
                (k0 / k_c - 1.0).abs() >= 0.02,
                "k0 = {k0} within 2 % of k_c = {k_c}"
            );
            propagating.push(r["wave_channels"][0]["propagating"].as_bool().unwrap());
        }
        assert!(propagating.contains(&true) && propagating.contains(&false));
    }
}

/// A grid point **exactly** at the FEM cutoff (`y = 0`): the dense sweep
/// fails with `non_finite`, and so does the adaptive sweep (its reduced
/// S column is non-finite there, so the row goes to the dense fallback,
/// which fails identically) — it never reports an interpolated value.
#[test]
fn waveguide_exactly_at_cutoff_fails_like_the_dense_sweep() {
    let dir = Scratch::new("geode-cli-adaptive-", "wave-at-cutoff");
    let (probe, _) = driven(
        &guide_spec(
            &dir,
            "probe.json",
            false,
            serde_json::json!({ "unit": "k0", "values": [2.0] }),
            None,
        ),
        &[],
    );
    let k_c = probe["wave_ports"][0]["modes"][0]["k_c"].as_f64().unwrap();
    let freqs = serde_json::json!({ "unit": "k0", "values": [1.2, k_c, 2.0, 2.4] });
    let fail = |name: &str, adaptive: Option<Value>| -> (String, String) {
        let spec = guide_spec(&dir, name, false, freqs.clone(), adaptive);
        let out = Command::new(env!("CARGO_BIN_EXE_geode"))
            .arg("driven")
            .arg(&spec)
            .output()
            .expect("spawn geode");
        assert!(!out.status.success(), "{name}: expected failure");
        let v: Value = serde_json::from_slice(&out.stdout).expect("error report");
        (
            v["error"]["code"].as_str().unwrap().to_string(),
            v["error"]["message"].as_str().unwrap().to_string(),
        )
    };
    let dense = fail("dense.json", None);
    let adaptive = fail(
        "adaptive.json",
        Some(serde_json::json!({ "tolerance": TOL })),
    );
    assert_eq!(dense.0, "non_finite", "{}", dense.1);
    assert_eq!(adaptive, dense);
}

/// Exhausted budget on the mixed fixture (`max_snapshots = 1`,
/// tolerance 1e-3): the snapshot (k0 = 2) interpolates its close
/// neighbour, and k0 = 3 is a fallback row **bit-identical** to the dense
/// sweep's row there.
#[test]
fn waveguide_mixed_exhausted_budget_falls_back_to_exact_solves() {
    let dir = Scratch::new("geode-cli-adaptive-", "wave-fallback");
    let (adaptive, _) = driven(
        &guide_spec(
            &dir,
            "adaptive.json",
            false,
            serde_json::json!({ "unit": "k0", "values": [2.0, 2.0001, 3.0] }),
            Some(serde_json::json!({ "tolerance": 1e-3, "max_snapshots": 1 })),
        ),
        &[],
    );
    let stats = &adaptive["solver"]["adaptive"];
    assert_eq!(stats["converged"], false, "{stats}");
    assert_eq!(stats["n_solved"], 2);
    assert_eq!(stats["n_interpolated"], 1);
    assert_eq!(stats["n_factorizations"], 2);
    assert_eq!(stats["reduced_order"], 2);
    let rows = adaptive["results"].as_array().unwrap();
    let solved: Vec<bool> = rows
        .iter()
        .map(|r| r["solved"].as_bool().unwrap())
        .collect();
    assert_eq!(solved, [true, false, true]);
    assert_eq!(
        stats["fallback_frequencies_hz"][0], rows[2]["frequency_hz"],
        "{stats}"
    );
    let interp = rows[1]["residual_rel"].as_f64().unwrap();
    assert!(interp > 0.0 && interp <= 1e-3, "η = {interp:e}");

    let (dense, _) = driven(
        &guide_spec(
            &dir,
            "dense.json",
            false,
            serde_json::json!({ "unit": "k0", "values": [3.0] }),
            None,
        ),
        &[],
    );
    let (fb, d) = (&rows[2], &dense["results"][0]);
    for key in [
        "frequency_hz",
        "s",
        "residual_rel",
        "iterations",
        "wave_channels",
    ] {
        assert_eq!(fb[key], d[key], "fallback row `{key}`");
    }
}

/// A dispersive (Djordjevic-Sarkar) guide fill stays rejected with
/// `sweep.adaptive`: the fill's `ε(f)` makes the volume `M` frequency
/// dependent.
#[test]
fn waveguide_dispersive_fill_with_adaptive_sweep_is_invalid_spec() {
    let dir = Scratch::new("geode-cli-adaptive-", "wave-dispersive");
    let spec = spec_from(
        "waveguide_mixed_smoke.json",
        "waveguide_2x1_smoke.msh",
        &dir,
        "dispersive.json",
        |v| {
            v["materials"] = serde_json::json!([{
                "physical_group": "guide",
                "dispersion": {
                    "model": "djordjevic_sarkar", "eps_r": 1.5, "tan_delta": 0.02,
                    "f_ref_hz": 1e10
                }
            }]);
            v["sweep"] = serde_json::json!({ "adaptive": {} });
        },
    );
    let out = Command::new(env!("CARGO_BIN_EXE_geode"))
        .arg("driven")
        .arg(&spec)
        .output()
        .expect("spawn geode");
    assert!(!out.status.success());
    let v: Value = serde_json::from_slice(&out.stdout).expect("error report");
    assert_eq!(v["error"]["code"], "invalid_spec", "{v}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("dispersi") && msg.contains("sweep.adaptive"),
        "{msg}"
    );
}

// ---------------------------------------------------------------------------
// `sensitivity.rom_gradient` (issue #2090, Epic #841 Phase 4): reduced-order
// S gradients off the sweep's one adjoint-enriched ROM. The dense comparison
// against the full-order N-port adjoint on the same mesh and grid is the
// Phase 4 accuracy gate.
//
// Mesh: `waveguide_2x1_smoke.msh` (a 2×1 PEC-walled guide, one volume
// `guide`, `length_unit_m = 0.01`) with a lumped port on each end face,
// `eps_r = 2 − 0.02j`, `σ = 0.05 S/m`, 11 points k0 = 1.0 … 2.0, default
// `sweep.adaptive` (tolerance 1e-6, budget 20). Measured (release): 6
// snapshots, 5 interpolated rows, max indicator 4.5e-7, and per parameter
// max |Δgradient| / max |reference gradient| = 2.6e-10 (`eps_r`), 1.4e-10
// (`sigma`), against the 1e-4 bound.
// ---------------------------------------------------------------------------

/// The two-port lumped guide spec, `edit` applied.
fn rom_spec(dir: &Path, name: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    spec_from(
        "waveguide_mixed_smoke.json",
        "waveguide_2x1_smoke.msh",
        dir,
        name,
        |v| {
            v.as_object_mut().unwrap().remove("wave_ports");
            let port = |group: &str, r: f64| {
                serde_json::json!({
                    "physical_group": group, "e_hat": [0.0, 1.0, 0.0],
                    "resistance_ohm": r, "width": 2.0, "length": 1.0
                })
            };
            v["ports"] = serde_json::json!([port("port_in", 242.1), port("port_out", 180.0)]);
            v["materials"] = serde_json::json!([{
                "physical_group": "guide", "eps_r": [2.0, -0.02], "conductivity_s_m": 0.05
            }]);
            v["frequencies"] = serde_json::json!({
                "unit": "k0",
                "values": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
            });
            v["sweep"] = serde_json::json!({ "adaptive": {} });
            v["sensitivity"] = serde_json::json!({
                "rom_gradient": true,
                "parameters": [
                    { "kind": "eps_r", "physical_group": "guide" },
                    { "kind": "sigma", "physical_group": "guide" }
                ]
            });
            edit(v);
        },
    )
}

/// `geode driven` expected to fail: `(error code, message)`.
fn driven_error(spec: &Path) -> (String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_geode"))
        .arg("driven")
        .arg(spec)
        .output()
        .expect("spawn geode");
    assert!(!out.status.success(), "{}", spec.display());
    let v: Value = serde_json::from_slice(&out.stdout).expect("error report");
    let get = |k: &str| v["error"][k].as_str().unwrap().to_string();
    (get("code"), get("message"))
}

fn warning_kinds(r: &Value) -> Vec<String> {
    r["sensitivities"]["warnings"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .map(|w| w["kind"].as_str().unwrap().to_string())
        .collect()
}

/// Per parameter: `max |g − g_ref| / max |g_ref|`, matching entries by
/// (parameter, observable, frequency); every ROM entry must have a reference.
fn gradient_errors(rom: &Value, reference: &Value) -> Vec<f64> {
    let entries = |r: &Value| r["sensitivities"]["entries"].as_array().unwrap().clone();
    let reference = entries(reference);
    let n = rom["sensitivities"]["parameters"].as_array().unwrap().len();
    (0..n)
        .map(|k| {
            let scale = reference
                .iter()
                .filter(|e| e["parameter"] == k)
                .map(|e| e["gradient"].as_f64().unwrap().abs())
                .fold(0.0, f64::max);
            assert!(scale > 0.0, "parameter {k} has a zero reference gradient");
            entries(rom)
                .iter()
                .filter(|e| e["parameter"] == k)
                .map(|e| {
                    let r = reference
                        .iter()
                        .find(|r| {
                            ["parameter", "observable", "frequency_hz"]
                                .iter()
                                .all(|key| r[key] == e[key])
                        })
                        .expect("a reference entry");
                    let f = |v: &Value, key: &str| v[key].as_f64().unwrap();
                    assert!((f(e, "value") - f(r, "value")).abs() <= 1e-6);
                    (f(e, "gradient") - f(r, "gradient")).abs() / scale
                })
                .fold(0.0, f64::max)
        })
        .collect()
}

/// The report's ROM block against its own contract.
fn check_rom_report(r: &Value, expected_indices: &[u64]) {
    let s = &r["sensitivities"];
    assert_eq!(s["method"], "rom_adjoint");
    let points = s["rom_gradient"]["points"].as_array().unwrap();
    let indices: Vec<u64> = points
        .iter()
        .map(|q| q["index"].as_u64().unwrap())
        .collect();
    assert_eq!(indices, expected_indices);
    let mut max = 0.0_f64;
    for q in points {
        let index = q["index"].as_u64().unwrap() as usize;
        assert_eq!(q["frequency_hz"], r["results"][index]["frequency_hz"]);
        let eta = q["indicator"].as_f64().unwrap();
        assert!(eta.is_finite() && eta >= 0.0);
        max = max.max(eta);
    }
    assert_eq!(s["rom_gradient"]["max_indicator"].as_f64().unwrap(), max);
    let mut frequencies: Vec<u64> = s["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["index"][0].as_u64().unwrap())
        .collect();
    frequencies.sort_unstable();
    frequencies.dedup();
    assert_eq!(
        frequencies, expected_indices,
        "gradients at exactly the selection"
    );
    let kinds = warning_kinds(r);
    assert!(kinds.iter().any(|k| k == "sensitivity_rom_indicator"));
    assert!(
        !kinds
            .iter()
            .any(|k| k.starts_with("sensitivity_full_order") || k == "sensitivity_forward_parity"),
        "{kinds:?}"
    );
}

fn report_validator() -> jsonschema::Validator {
    let raw = std::fs::read_to_string(manifest_dir().join("schemas/report.schema.json")).unwrap();
    jsonschema::draft202012::new(&serde_json::from_str(&raw).unwrap()).unwrap()
}

#[test]
fn rom_gradients_match_the_full_order_adjoint() {
    let dir = Scratch::new("geode-cli-adaptive-", "rom-gradient");
    let subset = |v: &mut Value| {
        // k0 = 1.9 and 1.1: resolved to grid order, as on the full-order path.
        v["sensitivity"]["frequencies"] = serde_json::json!({ "unit": "k0", "values": [1.9, 1.1] });
    };
    let dense = rom_spec(&dir, "dense.json", |v| {
        v.as_object_mut().unwrap().remove("sweep");
        v["sensitivity"]["rom_gradient"] = false.into();
    });
    let (dense, _) = driven(&dense, &[]);

    // Opted out (explicitly or by omission) under `sweep.adaptive`: the
    // full-order path, its method and its warnings (issue #1627).
    let explicit = rom_spec(&dir, "off.json", |v| {
        v["sensitivity"]["rom_gradient"] = false.into();
    });
    let omitted = rom_spec(&dir, "omitted.json", |v| {
        v["sensitivity"]
            .as_object_mut()
            .unwrap()
            .remove("rom_gradient");
    });
    let (off, _) = driven(&explicit, &[]);
    let (omitted, _) = driven(&omitted, &[]);
    assert_eq!(
        off["sensitivities"]["entries"],
        omitted["sensitivities"]["entries"]
    );
    assert_eq!(off["sensitivities"]["method"], "adjoint_s_matrix");
    assert!(off["sensitivities"].get("rom_gradient").is_none());
    let kinds = warning_kinds(&off);
    for k in [
        "sensitivity_full_order_gradients",
        "sensitivity_full_order_cost",
    ] {
        assert!(kinds.iter().any(|x| x == k), "{kinds:?}");
    }
    let off_subset = rom_spec(&dir, "off-subset.json", |v| {
        v["sensitivity"]["rom_gradient"] = false.into();
        subset(v);
    });
    let kinds = warning_kinds(&driven(&off_subset, &[]).0);
    assert!(
        kinds
            .iter()
            .any(|k| k == "sensitivity_full_order_gradients")
    );
    assert!(!kinds.iter().any(|k| k == "sensitivity_full_order_cost"));

    // Opted in, whole grid and subset.
    let all: Vec<u64> = (0..11).collect();
    for (name, selected) in [("all.json", all), ("subset.json", vec![1, 9])] {
        let spec = rom_spec(&dir, name, |v| {
            if selected.len() == 2 {
                subset(v);
            }
        });
        let (rom, _) = driven(&spec, &[]);
        check_rom_report(&rom, &selected);
        let errors: Vec<String> = report_validator()
            .iter_errors(&rom)
            .map(|e| e.to_string())
            .collect();
        assert!(errors.is_empty(), "{errors:?}");

        // Snapshot training is the only full-order work: no fallback, and
        // at least one differentiated point is interpolated.
        let a = &rom["solver"]["adaptive"];
        let n_snapshots = a["snapshot_frequencies_hz"].as_array().unwrap().len();
        assert_eq!(
            a["n_factorizations"].as_u64().unwrap() as usize,
            n_snapshots
        );
        assert!(
            selected
                .iter()
                .any(|&i| rom["results"][i as usize]["solved"] == false)
        );
        assert!(rom["sensitivities"]["forward_parity"].as_f64().unwrap() <= 1e-8);

        // Parameter order and every |S_ij|², off-diagonal included.
        assert_eq!(
            rom["sensitivities"]["parameters"],
            dense["sensitivities"]["parameters"]
        );
        assert_eq!(
            rom["sensitivities"]["observables"],
            dense["sensitivities"]["observables"]
        );
        assert_eq!(
            rom["sensitivities"]["entries"].as_array().unwrap().len(),
            2 * 4 * selected.len()
        );
        let errors = gradient_errors(&rom, &dense);
        println!(
            "{name}: snapshots {n_snapshots}, interpolated {}, max indicator {}, \
             gradient errors {errors:?}",
            a["n_interpolated"], rom["sensitivities"]["rom_gradient"]["max_indicator"]
        );
        assert!(errors.iter().all(|&e| e <= 1e-4), "{errors:?}");
    }
}

/// One lumped port, `eps_r` only (the legacy `|S11|²` case): opting in keeps
/// the squared magnitude and its values.
#[test]
fn rom_gradient_on_the_single_port_case_keeps_the_squared_magnitude() {
    let dir = Scratch::new("geode-cli-adaptive-", "rom-one-port");
    let one_port = |v: &mut Value| {
        v["ports"].as_array_mut().unwrap().truncate(1);
        v["materials"] = serde_json::json!([{ "physical_group": "guide", "eps_r": [2.0, -0.02] }]);
        v["sensitivity"]["parameters"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
    };
    let legacy = rom_spec(&dir, "legacy.json", |v| {
        one_port(v);
        v["sensitivity"]["rom_gradient"] = false.into();
    });
    let rom = rom_spec(&dir, "rom.json", one_port);
    let (legacy, _) = driven(&legacy, &[]);
    let (rom, _) = driven(&rom, &[]);
    assert_eq!(legacy["sensitivities"]["method"], "adjoint_port_loaded");
    assert_eq!(legacy["sensitivities"]["observable"], "s11_mag_sq");
    check_rom_report(&rom, &(0..11).collect::<Vec<_>>());
    assert_eq!(
        rom["sensitivities"]["observables"][0]["label"],
        "|S[0,0]|^2"
    );
    let e = |r: &Value| r["sensitivities"]["entries"].as_array().unwrap().clone();
    let scale = e(&legacy)
        .iter()
        .map(|x| x["gradient"].as_f64().unwrap().abs())
        .fold(0.0, f64::max);
    assert_eq!(e(&rom).len(), e(&legacy).len());
    for (a, b) in e(&rom).iter().zip(e(&legacy)) {
        let f = |v: &Value, key: &str| v[key].as_f64().unwrap();
        assert!((f(a, "value") - f(&b, "value")).abs() <= 1e-6);
        assert!((f(a, "gradient") - f(&b, "gradient")).abs() <= 1e-4 * scale);
    }
}

/// `--check-gradient` and `sensitivity.fd_check` difference perturbed
/// full-order forwards; a too-tight tolerance fails; a σ = 0 parameter takes
/// the one-sided difference off a full-order base.
#[test]
fn rom_gradient_fd_checks() {
    let dir = Scratch::new("geode-cli-adaptive-", "rom-fd");
    let spec = rom_spec(&dir, "check.json", |_| {});
    let (r, _) = driven(&spec, &["--check-gradient"]);
    let fd = &r["sensitivities"]["fd_check"];
    assert_eq!(fd["tolerance"].as_f64().unwrap(), 1e-4);
    // Two perturbed sweeps per parameter plus the dense reference.
    assert_eq!(fd["n_forward_solves"], 5);
    assert!(fd["max_rel_error"].as_f64().unwrap() <= 1e-4);
    // The sweep-time gradient evaluation is charged to the sensitivity
    // (the report assembly alone takes microseconds).
    assert!(r["sensitivities"]["wall_time_s"].as_f64().unwrap() > 1e-3);

    let lossless = rom_spec(&dir, "one-sided.json", |v| {
        v["materials"][0]["conductivity_s_m"] = 0.0.into();
        v["sensitivity"]["fd_check"] = serde_json::json!({});
    });
    let (r, _) = driven(&lossless, &[]);
    assert!(r["sensitivities"]["fd_check"]["max_rel_error"].is_f64());
    assert_eq!(r["sensitivities"]["fd_check"]["n_forward_solves"], 5);

    let tight = rom_spec(&dir, "tight.json", |v| {
        v["sensitivity"]["fd_check"] = serde_json::json!({ "tolerance": 1e-13 });
    });
    assert_eq!(driven_error(&tight).0, "solve_failed");
}

/// An exhausted snapshot budget: the dense fallback rows are flagged.
#[test]
fn rom_gradient_flags_dense_fallback_rows() {
    let dir = Scratch::new("geode-cli-adaptive-", "rom-fallback");
    let spec = rom_spec(&dir, "fallback.json", |v| {
        v["sweep"]["adaptive"] = serde_json::json!({ "tolerance": 1e-12, "max_snapshots": 3 });
    });
    let (r, stderr) = driven(&spec, &[]);
    for w in r["sensitivities"]["warnings"].as_array().unwrap() {
        let line = format!("warning: {}", w["message"].as_str().unwrap());
        assert!(stderr.contains(&line), "{line} not in {stderr}");
    }
    check_rom_report(&r, &(0..11).collect::<Vec<_>>());
    let fallback = r["solver"]["adaptive"]["fallback_frequencies_hz"]
        .as_array()
        .unwrap();
    assert!(!fallback.is_empty());
    for q in r["sensitivities"]["rom_gradient"]["points"]
        .as_array()
        .unwrap()
    {
        assert_eq!(
            q["forward_dense_fallback"].as_bool().unwrap(),
            fallback.contains(&q["frequency_hz"])
        );
    }
    assert!(
        warning_kinds(&r)
            .iter()
            .any(|k| k == "sensitivity_rom_forward_fallback")
    );
}

#[test]
fn rom_gradient_prerequisites_are_invalid_spec() {
    let dir = Scratch::new("geode-cli-adaptive-", "rom-invalid");
    type Edit = fn(&mut Value);
    // (case, edit, what the message must name)
    let cases: [(&str, Edit, &[&str]); 12] = [
        (
            "dense",
            |v| {
                v.as_object_mut().unwrap().remove("sweep");
            },
            &["rom_gradient", "sweep.adaptive"],
        ),
        (
            "no-parameters",
            |v| v["sensitivity"]["parameters"] = serde_json::json!([]),
            &["sensitivity.parameters"],
        ),
        (
            "p2",
            |v| v["element_order"] = 2.into(),
            &["element_order", "sensitivity"],
        ),
        (
            "iterative",
            |v| v["solver"] = serde_json::json!({ "mode": "iterative" }),
            &["rom_gradient", "solver.mode"],
        ),
        (
            "wave",
            |v| {
                v["ports"] = serde_json::json!([]);
                v["wave_ports"] = serde_json::json!([{ "physical_group": "port_in" }]);
            },
            &["rom_gradient", "wave_ports"],
        ),
        (
            "mixed",
            |v| {
                v["ports"].as_array_mut().unwrap().remove(0);
                v["wave_ports"] = serde_json::json!([{ "physical_group": "port_in" }]);
            },
            &["rom_gradient", "wave_ports"],
        ),
        (
            "unexcited",
            |v| v["ports"][1]["v_inc"] = serde_json::json!([0.0, 0.0]),
            &["v_inc"],
        ),
        (
            "upml",
            |v| {
                v["absorbing_regions"] = serde_json::json!([{
                    "physical_group": "guide", "thickness": 0.1, "sigma_0": 25.0
                }]);
            },
            &["absorbing_regions"],
        ),
        (
            "eps-diag",
            |v| {
                v["materials"] = serde_json::json!([{
                    "physical_group": "guide",
                    "eps_r_diag": { "xx": [2.0, 0.0], "yy": [2.0, 0.0], "zz": [2.0, 0.0] }
                }]);
            },
            &["rom_gradient", "eps_r_diag"],
        ),
        (
            "dispersion",
            |v| {
                v["materials"] = serde_json::json!([{
                    "physical_group": "guide",
                    "dispersion": {
                        "model": "djordjevic_sarkar", "eps_r": 1.5, "tan_delta": 0.02,
                        "f_ref_hz": 1e10
                    }
                }]);
            },
            &["dispersion", "sweep.adaptive"],
        ),
        (
            "tan-delta",
            |v| v["sensitivity"]["parameters"][0]["kind"] = "tan_delta".into(),
            &["rom_gradient", "tan_delta"],
        ),
        (
            "eps-imag",
            |v| v["sensitivity"]["parameters"][0]["kind"] = "eps_r_imag".into(),
            &["rom_gradient", "eps_r_imag"],
        ),
    ];
    for (name, edit, needles) in cases {
        let (code, message) = driven_error(&rom_spec(&dir, &format!("{name}.json"), edit));
        assert_eq!(code, "invalid_spec", "{name}: {message}");
        for needle in needles {
            assert!(message.contains(needle), "{name}: {message}");
        }
    }
    // Shape, wall and dispersion-model parameters.
    for (name, parameter) in [
        (
            "shape",
            serde_json::json!({
                "kind": "shape", "physical_group": "port_out",
                "motion": "translate", "axis": [0.0, 0.0, 1.0]
            }),
        ),
        (
            "wall",
            serde_json::json!({ "kind": "wall_sigma", "physical_group": "walls" }),
        ),
        (
            "model",
            serde_json::json!({
                "kind": "dispersion", "physical_group": "guide", "model_parameter": "eps_r"
            }),
        ),
    ] {
        let spec = rom_spec(&dir, &format!("{name}.json"), |v| {
            v["sensitivity"]["parameters"] = serde_json::json!([parameter]);
        });
        let (code, message) = driven_error(&spec);
        assert_eq!(code, "invalid_spec", "{name}: {message}");
        assert!(message.contains("rom_gradient"), "{name}: {message}");
    }
}
