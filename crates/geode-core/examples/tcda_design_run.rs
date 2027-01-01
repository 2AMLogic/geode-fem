//! **Design A adjoint min-max run** (issue #1579, Epic #1252 Phase 4c,
//! child 2 of #1537): the MMA epigraph run of the Design A element on the
//! Phase-4 kill-criterion grid, and the record the kill-criterion verdict
//! is read from.
//!
//! This is an **example**, not a test, on purpose: the full run is
//! minutes-to-hours long, and no `cargo test` invocation — not even
//! `--include-ignored` — can reach an example. The cheap regression pin of
//! the recorded result lives in `tests/tcda_design.rs`.
//!
//! # What it runs
//!
//! * The driver of #1578 (`tests/common/tcda_design.rs`), included by
//!   `#[path]` exactly as `tests/tcda_design.rs` includes it.
//! * `ScanGrid::phase4(PI, 0.2, 5)` — the 50-point recorded grid of #1536
//!   (`θ ∈ {0,15,30,45,60}° × φ ∈ {0°,90°} × 5 frequencies over a 20 %
//!   band`), the same `z_ref = 0.15` and the same lumped delta-gap feed.
//! * The superstrate stays fixed (`layers: vec![]`), so `θ₀` **is** the
//!   recorded baseline and the design is outline-only: `4·n_edge`
//!   millimetre displacements of the copper outline at equal footprint
//!   (same pitch, same stack heights).
//!
//! # Honesty: the cost is measured before the budget is fixed
//!
//! The run always times one 50-point forward pass and one adjoint pass at
//! `θ₀` **first**, prints the projected per-iteration cost, and writes both
//! into the record. `TCDA_DESIGN_TIMING_ONLY=1` stops there. The iteration
//! budget is then a stated number, not a guess, and a budget-limited stop
//! is a recorded outcome (`Status::MaxIterations`), not a failure.
//!
//! # The recorded design is the best feasible iterate, not the last one
//!
//! MMA is not monotone. It re-expands its asymptotes after a run of small
//! steps, and a budget-limited run can therefore stop on an iterate the
//! optimizer had already improved past — in the first run of this example
//! iteration 13 reached −6.28 dB and iteration 14 stepped back to −5.2 dB.
//! Recording the *last* iterate would then understate the method by a
//! decibel for no reason other than where the clock fell.
//!
//! So the observer keeps the **best** iterate: the one with the lowest true
//! worst case `max_k a_k` among the iterates whose #1535 manufacturability
//! rows are feasible. Both quantities are already in the evaluation MMA
//! performed, so the tracking costs no solve. The record states which
//! iteration it came from (`[run].best_iteration`) and the full `t` history
//! is committed beside it, so the choice is auditable rather than implicit.
//! If no iterate is feasible the run records the last one and says so.
//!
//! # Forward re-solve of a recorded design (#1581)
//!
//! `TCDA_DESIGN_FORWARD_FROM=<record>` skips the MMA loop: the design vector
//! and the grid are read from the source record (e.g. `results.toml`), the cell is
//! assembled at `TCDA_DESIGN_ORDER`, and **one** sweep of that grid is
//! written as a record in the same layout (`results_p2.toml` at p=2), with
//! a `[shift]` table against the record it started from. No design variable
//! moves: the run answers "what does the recorded design read at this
//! order", which is the p=2 half of #1581. A re-centre at p=2 is not this
//! mode: the re-centre is the restartable MMA loop below.
//!
//! The sweep is **resumable**. Each solved point is appended to a journal
//! beside the record (`results_p2.points.toml`) as soon as it is solved, and
//! a restart reuses those and solves only the rest; the record is written
//! once every point is there. One p=2 factorization of this mesh is minutes,
//! so the 50-point sweep can outlast the session running it.
//!
//! A reproduction therefore re-solves into a **fresh, empty** output
//! directory. The default one holds the committed journal, so a p=2 command
//! run there solves nothing and overwrites the committed record. The
//! directory must already exist: the journal is opened before the first
//! solve, and the directory itself is created only when the record is
//! written. `mktemp -d` makes one and prints its path; keep that path, since
//! a restart with it is what resumes an interrupted sweep.
//!
//! # Knobs (environment)
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `TCDA_DESIGN_N_EDGE` | `13` | spline coefficients per outline edge; `4·n_edge` design variables (13 → 52, inside the 50–200 of #1579) |
//! | `TCDA_DESIGN_GRID` | `phase4` | `phase4` = the recorded 50-point #1536 grid (the #1579 run); `reduced` = the 18-point comparison grid of #1580 (`ScanGrid::reduced_comparison`), so an adjoint row of the #1580 comparison sees the same grid as its CMA-ES counterpart |
//! | `TCDA_DESIGN_ORDER` | `1` | element order (`1` or `2`); `2` is the restartable MMA loop below, `1` the uncheckpointed #1579 run unless that loop is asked for |
//! | `TCDA_DESIGN_FORWARD_FROM` | unset | a record to re-solve forward (path to its TOML file); unset = the MMA run |
//! | `TCDA_DESIGN_MAX_ITER` | `40` | MMA iteration budget |
//! | `TCDA_DESIGN_BUDGET_S` | `0` | wall-clock budget in seconds for the MMA loop (`0` = none); the uncheckpointed run stops at the first iteration boundary past it, the restartable one before a solve it cannot fit (below) |
//! | `TCDA_DESIGN_ACTIVE_MARGIN` | unset | epigraph active margin in `|Γ|²`; unset = exact (every point gets its adjoint) |
//! | `TCDA_DESIGN_BOUND_MM` | `1.0` | outline displacement box, millimetres |
//! | `TCDA_DESIGN_TIMING_ONLY` | `0` | stop after the timing probe |
//! | `TCDA_DESIGN_DIR` | `benchmarks/tcda_design` | where the record is written (`results.toml`; `results_p<order>.toml` and its `results_p<order>.points.toml` journal in a forward re-solve). It must exist, and a journal already there is resumed |
//!
//! ```sh
//! # cost probe first (minutes)
//! TCDA_DESIGN_TIMING_ONLY=1 cargo run --release -j2 -p geode-core --example tcda_design_run
//! # then the run, with a budget read off the probe
//! TCDA_DESIGN_MAX_ITER=40 TCDA_DESIGN_BUDGET_S=7200 \
//!     cargo run --release -j2 -p geode-core --example tcda_design_run
//! # a fresh, empty run directory for the forward re-solves, created once; its path is printed
//! RUN_DIR=$(mktemp -d)
//! echo "$RUN_DIR"
//! # the #1581 p=2 forward re-solve of the recorded design (one sweep, hours)
//! TCDA_DESIGN_FORWARD_FROM=benchmarks/tcda_design/results.toml TCDA_DESIGN_ORDER=2 \
//!     TCDA_DESIGN_DIR="$RUN_DIR" \
//!     cargo run --release -j2 -p geode-core --example tcda_design_run
//! # after an interruption, rerun the same command with the same RUN_DIR and the same
//! # TCDA_DESIGN_FORWARD_FROM string: the journal in it holds the solved points.
//! # TCDA_DESIGN_ORDER=1 in the same directory is the 4-minute p=1 check.
//! ```
//!
//! # Re-centre at p=2: the restartable MMA loop (#2006)
//!
//! The recorded #1579 design reads -6.27 dB at p=1 and -3.86 dB at p=2
//! (`benchmarks/tcda_design/README.md`), so the Phase-4 floor is missed at
//! p=2 and the design has to be re-centred there (#1928). The adjoint
//! already runs at p=2 (`floquet_sensitivity`, issue #1683); what the
//! loop needed was to survive its own cost. One p=2 iteration is about the
//! length of a session — a 50-point forward pass is 7279 s and an adjoint
//! 145 s per point on the recorded grid — so the restartable loop makes
//! every solve durable and resumes from what it finds:
//!
//! * **`solves.journal`** — one line per solve, appended and flushed as it
//!   completes, keyed by the exact design vector and the point index: the
//!   complex `Γ` of every forward point (the final tables are read from it)
//!   and the gradient of every adjoint. A design whose every point is on
//!   record is not assembled; a point asked for again at the same design is
//!   answered from the record. A torn last line is cut off on load; nothing
//!   before it is lost. Its header binds it to the SHA-256 of the full run
//!   identity, checked even before the first checkpoint. No factorization
//!   is persisted — only its result.
//! * **`checkpoint.json`** — the optimizer's own `checkpoint_json` (full
//!   MMA state and options, bit-exact) after initialization and after every
//!   completed iteration, with the best feasible iterate and the logical
//!   adjoint count beside it. Written through a temporary file and a
//!   rename, so a kill mid-write leaves the previous complete checkpoint.
//! * **`run.json`** — the run identity, written before the first solve and
//!   compared on resume: order, grid, mesh and parameterization, start
//!   vector and its source record, box, active margin, `TCDA_DESIGN_MAX_ITER`
//!   and the MMA options, backend. A mismatch is refused, and nothing is
//!   solved. An optimizer checkpoint whose MMA options differ from the
//!   invocation's is refused too.
//!
//! A pause inside an iteration — the budget, or `TCDA_DESIGN_STOP_AFTER_SOLVES`
//! — surfaces as an evaluation error MMA backs off from, in memory only:
//! that state is never checkpointed. The next invocation reloads the last
//! checkpoint, replays the interrupted iteration from the journal (the same
//! checkpoint gives the same trial vectors, bit for bit) and solves only
//! what is missing. The logical counters (`n_evals`, failed evaluations,
//! adjoint passes) come out as the uninterrupted run's; the record states
//! separately how many solves were new in the final invocation and how many
//! were replayed.
//!
//! **The budget is per invocation and soft.** `TCDA_DESIGN_BUDGET_S` covers
//! the whole invocation — probe, initialization, iterations and the final
//! sweep — and is checked before every solve: the budget must fit one more
//! solve of the longest length seen so far plus the checkpoint margin. The
//! first solve of a fresh run has no length on record and can overrun,
//! but the five-second checkpoint margin applies even to that solve. A
//! paused invocation exits with code 3 and publishes nothing. Retry the
//! same command with a larger budget if a pause makes no solve progress.
//! Solver time in the record and the probe is measured when each solve ran,
//! never the time a replay took to read it back.
//!
//! **Timing-only resumes too.** `TCDA_DESIGN_TIMING_ONLY=1` stops after the
//! probe, which is itself journaled: an interrupted probe is finished by the
//! next invocation, and a fully replayed probe reports the first
//! invocation's measurements, labelled as replayed.
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `TCDA_DESIGN_START_FROM` | unset | a record whose `[run].final_theta_mm` is the start vector (#1928: the #1579 `results.toml`); count, parameterization, units and the box are checked; unset = `θ₀ = 0` |
//! | `TCDA_DESIGN_RESTARTABLE` | `0` | `1` = the restartable loop at p=1 from `θ₀ = 0` (implied by `TCDA_DESIGN_ORDER=2` or `TCDA_DESIGN_START_FROM`) |
//! | `TCDA_DESIGN_STOP_AFTER_SOLVES` | unset | pause after this many new solves in this invocation: a controlled stop for tests and diagnostics |
//!
//! The restartable loop needs a **dedicated** `TCDA_DESIGN_DIR`: named
//! explicitly, not under `benchmarks/` (its TOMLs would be unclassified
//! there), and not holding a forward re-solve's record. Its result is
//! `optimizer_p<order>.toml` in that directory — the #1579 record's layout
//! so a forward re-solve can start from it, plus an `[optimize]` table
//! naming the order, the start vector and its source, and the solve
//! accounting — written once MMA has finished and the final sweep is
//! complete, never partially.
//!
//! ```sh
//! RUN_DIR=$(mktemp -d)   # once; keep the printed path for every resume
//! # the p=2 cost probe for #1928's budget (hours; resumable)
//! TCDA_DESIGN_TIMING_ONLY=1 TCDA_DESIGN_ORDER=2 TCDA_DESIGN_START_FROM=benchmarks/tcda_design/results.toml \
//!     TCDA_DESIGN_MAX_ITER=40 TCDA_DESIGN_DIR="$RUN_DIR" \
//!     cargo run --release -j2 -p geode-core --example tcda_design_run
//! # the re-centre: start from the #1579 design; resume with the same command
//! TCDA_DESIGN_ORDER=2 TCDA_DESIGN_START_FROM=benchmarks/tcda_design/results.toml \
//!     TCDA_DESIGN_MAX_ITER=40 TCDA_DESIGN_BUDGET_S=9000 TCDA_DESIGN_DIR="$RUN_DIR" \
//!     cargo run --release -j2 -p geode-core --example tcda_design_run
//! # the p=1 reduced-grid check of the restart machinery (minutes)
//! P1_DIR=$(mktemp -d)
//! TCDA_DESIGN_RESTARTABLE=1 TCDA_DESIGN_GRID=reduced TCDA_DESIGN_DIR="$P1_DIR" \
//!     cargo run --release -j2 -p geode-core --example tcda_design_run
//! ```

#[path = "../tests/common/periodic_fixtures.rs"]
mod fixtures;
#[path = "../tests/common/tcda_baseline.rs"]
mod tcda_baseline;
#[path = "../tests/common/tcda_design.rs"]
mod tcda_design;

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use faer::c64;
use geode_core::elements::ElementOrder;
use geode_core::shape::min_tet_volume_ratio;
use geode_core::testing::{TestBackend, test_device};
use geode_optimize::{
    Bounds, Control, MinMaxPoints, Mma, MmaOptions, MmaState, Optimizer, StopCriteria,
};
use geode_util::fixture::BackendInfo;

use tcda_baseline::{GridPoint, RECORDED as P, ScanGrid, WorstCase, Z_REF, max_gamma_active};
use tcda_design::{
    ConstrainedEpigraph, MM_PER_UNIT, ParamSpec, ScanPoint, TcdaDesign, grid_points,
};

/// The recorded baseline worst case (`benchmarks/tcda_baseline/README.md`).
const BASELINE_WORST_DB: f64 = -3.50;
/// The Phase-4 kill criterion: at least 1 dB better than the baseline.
const KILL_FLOOR_DB: f64 = -4.50;
/// The epic's starting-point target.
const EPIC_TARGET_DB: f64 = -10.0;
/// Feasibility tolerance on the manufacturability rows, matching
/// `StopCriteria::feas_tol`.
const FEAS_TOL: f64 = 1e-6;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .map(|v| {
            v.trim()
                .parse()
                .unwrap_or_else(|e| panic!("{key}={v:?} is not a non-negative integer: {e}"))
        })
        .unwrap_or(default)
}

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .map(|v| {
            v.trim()
                .parse()
                .unwrap_or_else(|e| panic!("{key}={v:?} is not a number: {e}"))
        })
        .unwrap_or(default)
}

fn secs(d: Duration) -> f64 {
    d.as_secs_f64()
}

/// `20·log10|Γ|` from `a = |Γ|²`.
fn db_of_sq(a: f64) -> f64 {
    10.0 * a.max(f64::MIN_POSITIVE).log10()
}

/// The per-point table in the recorded layout: rows `ω/π` ascending,
/// columns `θ = 0,15,30,45,60`, for one `φ` plane.
fn plane_table(wc: &WorstCase, grid: &ScanGrid, phi_index: usize) -> Vec<Vec<f64>> {
    let n_phi = grid.phis.len();
    let n_theta = grid.thetas.len();
    (0..grid.omegas.len())
        .map(|i| {
            (0..n_theta)
                .map(|j| wc.points[(i * n_theta + j) * n_phi + phi_index].db())
                .collect()
        })
        .collect()
}

fn toml_table(rows: &[Vec<f64>]) -> String {
    let mut s = String::from("[\n");
    for r in rows {
        let cells: Vec<String> = r.iter().map(|v| format!("{v:.2}")).collect();
        let _ = writeln!(s, "  [{}],", cells.join(", "));
    }
    s.push(']');
    s
}

fn describe(p: &GridPoint) -> String {
    format!(
        "omega_over_pi = {:.2}, theta_deg = {:.0}, phi_deg = {:.0}",
        p.omega / PI,
        p.theta.to_degrees(),
        p.phi.to_degrees()
    )
}

const BUILD_REVISION: &str = env!("GEODE_GIT_SHA");

/// Builds a driver on `grid` with `n_edge` outline coefficients per edge,
/// the cell assembled at `order`.
fn build(n_edge: usize, grid: &ScanGrid, order: ElementOrder) -> TcdaDesign {
    TcdaDesign::new_at_order(
        &P,
        MM_PER_UNIT,
        ParamSpec {
            layers: Vec::new(),
            n_edge,
            n_samples: 4,
            beta: 20.0,
        },
        Z_REF,
        grid,
        order,
    )
    .expect("the scaled baseline element is well formed")
}

/// A number (integer or float) of a record, named `what` in the panic.
fn scalar(v: &toml::Value, what: &str) -> f64 {
    v.as_float()
        .or_else(|| v.as_integer().map(|i| i as f64))
        .unwrap_or_else(|| panic!("{what} is not a number in the record"))
}

/// A number field of a TOML table (integer or float).
fn num(v: &toml::Value, key: &str) -> f64 {
    scalar(&v[key], key)
}

/// The record a forward re-solve starts from.
fn read_record(path: &str) -> toml::Value {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("reading the record {path}: {e}"));
    toml::from_str(&raw).unwrap_or_else(|e| panic!("{path} is not valid TOML: {e}"))
}

/// The scan grid a record tabulates. Angles are listed in degrees, as
/// integers or floats.
fn grid_of(doc: &toml::Value) -> ScanGrid {
    let list = |key: &str| -> Vec<f64> {
        doc["grid"][key]
            .as_array()
            .unwrap_or_else(|| panic!("[grid].{key}"))
            .iter()
            .map(|v| scalar(v, key))
            .collect()
    };
    let grid = ScanGrid {
        omegas: list("omega_over_pi").into_iter().map(|w| w * PI).collect(),
        thetas: list("theta_deg")
            .into_iter()
            .map(|t| t.to_radians())
            .collect(),
        phis: list("phi_deg")
            .into_iter()
            .map(|p| p.to_radians())
            .collect(),
    };
    assert_eq!(
        grid.n_points(),
        num(&doc["grid"], "n_points") as usize,
        "[grid].n_points"
    );
    grid
}

/// An integer field of a TOML table.
fn doc_usize(v: &toml::Value, key: &str) -> usize {
    v.get(key)
        .and_then(|x| x.as_integer())
        .unwrap_or_else(|| panic!("{key} is not an integer in the record")) as usize
}

/// A floating-point array field of a record, at `path`.
fn float_list(doc: &toml::Value, path: &[&str]) -> Vec<f64> {
    let mut v = doc;
    for key in path {
        v = &v[*key];
    }
    v.as_array()
        .unwrap_or_else(|| panic!("{} is not an array in the record", path.join(".")))
        .iter()
        .map(|x| scalar(x, &path.join(".")))
        .collect()
}

/// A grid axis as a record lists it: `f` formats each value.
fn grid_list<T>(axis: &[T], f: impl Fn(&T) -> String) -> String {
    axis.iter().map(f).collect::<Vec<_>>().join(", ")
}

/// The per-point journal of a forward sweep: every solved grid point as
/// soon as it is solved, so an interrupted sweep resumes instead of starting
/// over. One p=2 factorization is minutes on a shared host and the sweep
/// is 50 of them, which outlasts a session; without the journal the next
/// attempt loses the whole run.
struct Journal {
    /// `Γ_active` per grid point in the evaluator's order (`None`: not
    /// solved yet).
    solved: Vec<Option<c64>>,
    file: fs::File,
}

impl Journal {
    /// Load `out_dir/results_p<degree>.points.toml`, or start it. A journal
    /// written for another source record, order, design vector or grid is
    /// refused: its points would not belong to this sweep.
    fn load(out_dir: &Path, record: &str, degree: u8, theta: &[f64], grid: &ScanGrid) -> Self {
        let path = journal_path(out_dir, degree);
        let mut solved = vec![None; grid.n_points()];
        let exists = path.exists();
        if exists {
            let doc = read_record(&path.display().to_string());
            let expect = |what: &str, ok: bool| {
                assert!(
                    ok,
                    "the journal {} was written for another {what}; remove it to start over",
                    path.display()
                )
            };
            expect(
                "source record",
                doc["meta"]["source_record"].as_str() == Some(record),
            );
            expect(
                "element order",
                doc_usize(&doc["meta"], "order") == degree as usize,
            );
            expect(
                "design vector",
                float_list(&doc, &["design", "final_theta_mm"]) == theta,
            );
            for (key, axis) in [
                ("omega_over_pi", &grid.omegas),
                ("theta_deg", &grid.thetas),
                ("phi_deg", &grid.phis),
            ] {
                let to_degrees = key == "theta_deg" || key == "phi_deg";
                expect(
                    "grid",
                    float_list(&doc, &["grid", key])
                        == axis
                            .iter()
                            .map(|v| if to_degrees { v.to_degrees() } else { v / PI })
                            .collect::<Vec<_>>(),
                );
            }
            let points = grid_points(grid);
            for entry in doc["points"].as_array().into_iter().flatten() {
                let k = doc_usize(entry, "index");
                let at = &points[k];
                let same = (num(entry, "omega_over_pi") - at.omega / PI).abs() < 1e-9
                    && (num(entry, "theta_deg") - at.theta.to_degrees()).abs() < 1e-9
                    && (num(entry, "phi_deg") - at.phi.to_degrees()).abs() < 1e-9;
                assert!(
                    same,
                    "journal point {k} is not grid point {k} ({}), it is omega_over_pi = {}, \
                     theta_deg = {}, phi_deg = {}",
                    describe(&GridPoint {
                        omega: at.omega,
                        theta: at.theta,
                        phi: at.phi,
                        gamma: c64::new(0.0, 0.0),
                    }),
                    num(entry, "omega_over_pi"),
                    num(entry, "theta_deg"),
                    num(entry, "phi_deg"),
                );
                solved[k] = Some(c64::new(num(entry, "gamma_re"), num(entry, "gamma_im")));
            }
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("opening the journal {}: {e}", path.display()));
        let mut journal = Self { solved, file };
        if !exists {
            journal.header(record, degree, theta, grid);
        }
        println!(
            "journal: {} of {} points already solved ({})",
            journal.solved.iter().flatten().count(),
            grid.n_points(),
            path.display()
        );
        journal
    }

    fn write(&mut self, text: String) {
        self.file
            .write_all(text.as_bytes())
            .and_then(|()| self.file.sync_all())
            .unwrap_or_else(|e| panic!("appending to the journal: {e}"));
    }

    fn header(&mut self, record: &str, degree: u8, theta: &[f64], grid: &ScanGrid) {
        let design_list = theta
            .iter()
            .map(|v| format!("{v:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.write(format!(
            "# Per-point journal of the Design A forward re-solve at p={degree} (issue #1581).\n\
             # Written by `TCDA_DESIGN_FORWARD_FROM={record} TCDA_DESIGN_ORDER={degree} cargo run --release -j2 -p geode-core --example tcda_design_run`.\n\
             # One entry per solved grid point, appended as soon as it is solved: an interrupted\n\
             # sweep resumes from it. `results_p{degree}.toml` is derived from it once every point is here.\n\n\
             [meta]\n\
             source_record = \"{record}\"\n\
             order = {degree}\n\
             generated_at_commit = \"{head}\"\n\
             n_points = {n_points}\n\n\
             [design]\n\
             final_theta_mm = [{design_list}]\n\n\
             [grid]\n\
             omega_over_pi = [{omega_list}]\n\
             theta_deg = [{theta_deg_list}]\n\
             phi_deg = [{phi_deg_list}]\n",
            head = BUILD_REVISION,
            n_points = grid.n_points(),
            omega_list = grid_list(&grid.omegas, |w| format!("{:?}", w / PI)),
            theta_deg_list = grid_list(&grid.thetas, |t| format!("{:?}", t.to_degrees())),
            phi_deg_list = grid_list(&grid.phis, |p| format!("{:?}", p.to_degrees())),
        ));
    }

    /// Record grid point `k` as solved with `gamma` (took `seconds`).
    fn push(&mut self, k: usize, pt: ScanPoint, gamma: c64, seconds: f64) {
        self.write(format!(
            "\n[[points]]\n\
             index = {k}\n\
             omega_over_pi = {:?}\n\
             theta_deg = {:?}\n\
             phi_deg = {:?}\n\
             gamma_re = {:?}\n\
             gamma_im = {:?}\n\
             seconds = {seconds:.1}\n",
            pt.omega / PI,
            pt.theta.to_degrees(),
            pt.phi.to_degrees(),
            gamma.re,
            gamma.im,
        ));
        self.solved[k] = Some(gamma);
    }
}

fn journal_path(out_dir: &Path, degree: u8) -> PathBuf {
    out_dir.join(format!("results_p{degree}.points.toml"))
}

/// The #1581 forward re-solve: one sweep of `record`'s grid at `order`,
/// for the design `record` names, written to `out_dir` as a record in that
/// record's layout plus the shift against it (module docs).
fn forward_resolve(record: &str, order: ElementOrder, out_dir: &Path) {
    let source = read_record(record);
    let source_order = match source["design"].get("order") {
        None => 1,
        Some(order) => match order.as_integer() {
            Some(1) => 1,
            Some(2) => 2,
            _ => panic!("the source record's [design].order must be 1 or 2"),
        },
    };
    let n_edge = doc_usize(&source["design"], "n_edge");
    let theta: Vec<f64> = float_list(&source, &["run", "final_theta_mm"]);
    assert_eq!(theta.len(), 4 * n_edge, "the record's design vector");
    let grid = grid_of(&source);
    let n_points = grid.n_points();
    let degree = order.degree();

    println!("# Design A forward re-solve at p={degree} (#1581)");
    println!("record: {record}");
    let t_build = Instant::now();
    let mut d = build(n_edge, &grid, order);
    let t_build = t_build.elapsed();
    println!(
        "mesh: {} tets, {} nodes; H(curl) p={degree}: {} DOFs",
        d.parts().mesh.n_tets(),
        d.parts().mesh.n_nodes(),
        d.parts().mask.len()
    );
    println!("grid: {n_points} points, z_ref={Z_REF}");
    println!("build: {:.1} s", secs(t_build));

    let (cell, mesh, _) = d
        .assemble(&theta)
        .expect("the recorded design is a valid mesh");
    let vol_ratio = min_tet_volume_ratio(&d.parts().mesh, &mesh);
    drop(mesh);
    let t_fwd = Instant::now();
    let mut reused = 0usize;
    let mut journal = Journal::load(out_dir, record, degree, &theta, &grid);
    let mut done = 0usize;
    let wc = max_gamma_active(&grid, |w, t, p| {
        let k = done;
        done += 1;
        let pt = ScanPoint {
            omega: w,
            theta: t,
            phi: p,
        };
        if let Some(g) = journal.solved[k] {
            reused += 1;
            return Ok(g);
        }
        let t_point = Instant::now();
        let g = d.gamma_at(&cell, pt);
        if let Ok(g) = &g {
            journal.push(k, pt, *g, secs(t_point.elapsed()));
            println!(
                "  point {done}/{n_points} ({}): {:.2} dB  [{} s]",
                describe(&GridPoint {
                    omega: w,
                    theta: t,
                    phi: p,
                    gamma: *g,
                }),
                20.0 * g.norm().log10(),
                secs(t_point.elapsed()).round()
            );
        }
        g.map_err(|e| e.message)
    })
    .expect("the forward sweep");
    let t_fwd = t_fwd.elapsed();
    let factorizations = cell.factorization_count();
    println!(
        "forward ({n_points} points, {reused} from the journal): {:.1} s, {factorizations} factorizations -> worst {:.2} dB at {}",
        secs(t_fwd),
        wc.worst_db,
        describe(&wc.worst_point)
    );

    // The same sampled constraints the source record states for this design.
    let cons = d
        .param()
        .constraints_sampled(&theta)
        .expect("the sampled constraints");
    let max_abs_gamma = wc.points.iter().fold(0.0_f64, |m, p| m.max(p.gamma.norm()));

    // ------------------------------------------------- shift from the record
    let source_worst_db = num(&source["run"], "final_worst_db");
    let source_worst = &source["run"]["final_worst_point"];
    let same_point = (wc.worst_point.omega / PI - num(source_worst, "omega_over_pi")).abs() < 1e-9
        && (wc.worst_point.theta.to_degrees() - num(source_worst, "theta_deg")).abs() < 1e-9
        && (wc.worst_point.phi.to_degrees() - num(source_worst, "phi_deg")).abs() < 1e-9;
    // Per-point change against the record's own tables, grid order `(ω, θ, φ)`.
    let n_phi = grid.phis.len();
    let n_theta = grid.thetas.len();
    let plane = |phi_index: usize| {
        if phi_index == 0 {
            "table_e_plane_db"
        } else {
            "table_h_plane_db"
        }
    };
    let source_db = |k: usize| -> f64 {
        let table = &source["run"][plane(k % n_phi)];
        table[k / (n_phi * n_theta)][(k / n_phi) % n_theta]
            .as_float()
            .unwrap_or_else(|| panic!("the record's per-point table at index {k}"))
    };
    let (k_max, max_abs_db) = wc
        .points
        .iter()
        .enumerate()
        .map(|(k, p)| (k, (p.db() - source_db(k)).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("a non-empty grid");

    let gate_passes = wc.worst_db <= KILL_FLOOR_DB;
    println!(
        "p={source_order} record: worst {source_worst_db:.2} dB; shift {:+.2} dB, worst point {}",
        wc.worst_db - source_worst_db,
        if same_point { "unchanged" } else { "moved" }
    );
    println!(
        "largest per-point change: {max_abs_db:.2} dB at {}",
        describe(&wc.points[k_max])
    );
    println!(
        "gate ({KILL_FLOOR_DB:.2} dB): {}, {:+.2} dB",
        if gate_passes { "pass" } else { "miss" },
        wc.worst_db - KILL_FLOOR_DB
    );

    // --------------------------------------------------------- record
    let backend = BackendInfo::of::<TestBackend>(&test_device());
    let e_plane = plane_table(&wc, &grid, 0);
    let h_plane = plane_table(&wc, &grid, 1);
    let worst_e = e_plane
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let worst_h = h_plane
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let theta_toml: Vec<String> = theta.iter().map(|v| format!("{v:?}")).collect();
    let mut toml = String::new();
    let _ = write!(
        toml,
        r#"# Design A forward re-solve at p={degree} of a p={source_order} record (issue #1581, Epic #1252 Phase 4c).
# Written by `TCDA_DESIGN_FORWARD_FROM={record} TCDA_DESIGN_ORDER={degree} cargo run --release -j2 -p geode-core --example tcda_design_run`.
# The design vector is the record's, re-solved: nothing was re-optimized. See README.md.

[meta]
description = "Epic #1252 Phase 4c child 4 (#1581): the Design A record at p={source_order} re-solved at element order {degree} on its own grid — same design vector, mesh, materials and lumped delta-gap feed — with the shift against that p={source_order} record."
backend = "{backend}"
float_dtype = "{dtype}"
generated_at_commit = "{head}"
driver = "crates/geode-core/tests/common/tcda_design.rs (#1578)"
baseline = "benchmarks/tcda_baseline (#1536)"
source_record = "{record}"
source_order = {source_order}
points_journal = "{journal}"   # the per-point output this record is derived from

[design]
n_edge = {n_edge}
n_params = {n_params}
parameterization = "outline-only: 4*n_edge spline coefficients (right, left, top, bottom), millimetres"
superstrate = "fixed at the baseline eps_r = 2.0 (layers = []), so theta0 IS the recorded baseline"
bound_mm = {bound_mm}
z_ref = {Z_REF}
mm_per_unit = {mm_per_unit:.7}
mesh = "{n_tets} tets, {n_nodes} nodes (the #1536 baseline mesh, scaled)"
order = {degree}

[grid]
omega_over_pi = [{grid_omega_list}]
theta_deg = [{grid_theta_list}]
phi_deg = [{grid_phi_list}]
n_points = {n_points}
source = "{grid_source}"

[cost]
build_s = {build_s:.1}
forward_pass_s = {fwd_s:.2}          # this invocation: {n_solved} solved, {reused} reused from the journal
n_dofs = {n_dofs}             # H(curl) DOFs at p={degree}, before the periodic constraint

[run]
final_worst_db = {final_db:.2}
final_worst_point = {{ {worst_pt} }}
worst_e_plane_db = {worst_e:.2}
worst_h_plane_db = {worst_h:.2}
passive = {passive}                  # all |Gamma| <= 1 + 1e-6
max_abs_gamma = {max_abs_gamma:.6}
min_tet_volume_ratio = {vol_ratio:?}   # > 0: no tet inverted at this design
manufacturable = {manufacturable}    # ElementConstraints::is_violated() == false (sampled, #1535)
max_constraint_violation_mm = {max_violation:.3e}

# Per-point |Gamma| (dB), rows omega ascending; columns theta ascending.
# Same layout as the p={source_order} record.
table_e_plane_db = {e_table}
table_h_plane_db = {h_table}

# The design vector re-solved, in the parameterization's own order
# (right, left, top, bottom edges, n_edge coefficients each), millimetres.
final_theta_mm = [{theta_list}]

[shift]
# This record against the p={source_order} record it started from, same design and grid.
p{source_order}_worst_db = {source_worst_db:.2}
worst_db = {worst_shift:+.2}           # p={degree} worst minus p={source_order} worst; > 0: worse here
worst_point_moved = {moved}
max_abs_db = {max_abs_db:.2}           # largest per-point change on the grid
max_abs_point = {{ {max_pt} }}

[gate]
kill_floor_db = {KILL_FLOOR_DB:.2}
worst_db = {final_db:.2}
passes = {gate_passes}                 # worst_db <= kill_floor_db
epic_target_db = {EPIC_TARGET_DB:.2}
distance_to_epic_db = {to_epic:.2}
"#,
        record = record,
        degree = degree,
        journal = journal_path(Path::new(""), degree).display(),
        backend = backend.name,
        dtype = backend.float_dtype,
        head = BUILD_REVISION,
        n_edge = n_edge,
        n_params = theta.len(),
        bound_mm = num(&source["design"], "bound_mm"),
        mm_per_unit = MM_PER_UNIT,
        n_tets = d.parts().mesh.n_tets(),
        n_nodes = d.parts().mesh.n_nodes(),
        grid_omega_list = grid_list(&grid.omegas, |w| {
            let s = format!("{:.2}", w / PI);
            s.strip_suffix('0').unwrap_or(&s).to_string()
        }),
        grid_theta_list = grid_list(&grid.thetas, |t| format!("{:.0}", t.to_degrees())),
        grid_phi_list = grid_list(&grid.phis, |p| format!("{:.0}", p.to_degrees())),
        n_points = n_points,
        grid_source = source["grid"]["source"].as_str().expect("[grid].source"),
        build_s = secs(t_build),
        fwd_s = secs(t_fwd),
        n_solved = factorizations,
        reused = reused,
        n_dofs = d.parts().mask.len(),
        final_db = wc.worst_db,
        worst_pt = describe(&wc.worst_point),
        worst_e = worst_e,
        worst_h = worst_h,
        passive = wc.passive,
        max_abs_gamma = max_abs_gamma,
        vol_ratio = vol_ratio,
        manufacturable = !cons.is_violated(),
        max_violation = cons.max_violation(),
        e_table = toml_table(&e_plane),
        h_table = toml_table(&h_plane),
        theta_list = theta_toml.join(", "),
        source_worst_db = source_worst_db,
        worst_shift = wc.worst_db - source_worst_db,
        moved = !same_point,
        max_abs_db = max_abs_db,
        max_pt = describe(&wc.points[k_max]),
        gate_passes = gate_passes,
        to_epic = wc.worst_db - EPIC_TARGET_DB,
    );

    fs::create_dir_all(out_dir).expect("the output directory");
    let path = out_dir.join(format!("results_p{degree}.toml"));
    fs::write(&path, toml).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
    println!("wrote {}", path.display());
}

// ============================================ restartable optimization (#2006)
//
// The p=2 re-centre of #1928 is this MMA loop at `TCDA_DESIGN_ORDER=2`, from
// the #1579 vector in `[run].final_theta_mm`. One p=2 iteration is about the
// length of a session (the README's cost table), so the run is restartable:
// every solve is journaled as it completes, the MMA state is checkpointed
// after initialization and after every iteration, and a budget pause exits
// cleanly to be resumed by the same command in the same dedicated directory.

/// The run identity, written before the first solve and compared on resume.
const RUN_IDENTITY_FILE: &str = "run.json";
/// The MMA state after initialization and after each completed iteration.
const CHECKPOINT_FILE: &str = "checkpoint.json";
/// Every solve, appended as it completes (`tcda_design::SolveJournal`).
const SOLVES_FILE: &str = tcda_design::SOLVE_JOURNAL_FILE;
const RUN_FORMAT: &str = "tcda-design-restartable/2";
/// `main`'s exit code for a paused invocation: the run is not finished, so
/// a wrapper can loop on the same command until it exits 0.
const EXIT_PAUSED: i32 = 3;

/// Where a restartable run starts.
#[derive(Debug, Clone)]
enum Start {
    /// `θ₀ = 0`: the recorded baseline, the #1579 start.
    Baseline,
    /// `[run].final_theta_mm` of a record: #1928's re-centre.
    Record { path: String, theta: Vec<f64> },
}

impl Start {
    fn theta(&self, n: usize) -> Vec<f64> {
        match self {
            Start::Baseline => vec![0.0; n],
            Start::Record { theta, .. } => theta.clone(),
        }
    }

    fn describe(&self) -> String {
        match self {
            Start::Baseline => "the recorded baseline (theta0 = 0)".to_string(),
            Start::Record { path, .. } => format!("the recorded design in {path}"),
        }
    }
}

/// Everything a restartable run needs. `main` reads it from the
/// environment; the tests build it directly.
#[derive(Debug, Clone)]
struct Restartable {
    n_edge: usize,
    grid_kind: String,
    grid: ScanGrid,
    /// The `[grid].source` string the record carries.
    grid_source: String,
    order: ElementOrder,
    start: Start,
    max_iter: usize,
    /// Wall-clock budget of one invocation in seconds (`0`: none).
    budget_s: f64,
    bound_mm: f64,
    active_margin: Option<f64>,
    timing_only: bool,
    /// Pause after this many new solves in this invocation.
    stop_after_solves: Option<usize>,
    /// A dedicated, empty directory of this run's own.
    out_dir: PathBuf,
}

/// How an invocation ended.
#[derive(Debug, Clone)]
enum Outcome {
    /// Stopped at a point boundary before an evaluation could run; the
    /// journal and the last checkpoint are complete and nothing partial
    /// was published.
    Paused {
        reason: tcda_design::Pause,
        new_solves: usize,
        replayed: usize,
    },
    /// `TCDA_DESIGN_TIMING_ONLY=1`: the probe is in the journal, no MMA ran.
    TimingOnly {
        new_solves: usize,
        replayed: usize,
        forward_solver_s: f64,
        adjoint_solver_s: f64,
    },
    /// MMA finished and the optimizer record is written.
    Complete { record: PathBuf },
}

/// The scan grid `TCDA_DESIGN_GRID` names, and the `[grid].source` string
/// the record carries.
fn scan_grid(kind: &str) -> (ScanGrid, String) {
    match kind {
        "phase4" => (
            ScanGrid::phase4(PI, 0.2, 5),
            "ScanGrid::phase4(PI, 0.2, 5), the recorded grid of #1536".to_string(),
        ),
        "reduced" => (
            ScanGrid::reduced_comparison(PI),
            "ScanGrid::reduced_comparison(PI), the 18-point comparison grid of #1580".to_string(),
        ),
        other => panic!("TCDA_DESIGN_GRID={other:?} is not phase4 or reduced"),
    }
}

/// A record, parsed, as a `Result`.
fn parse_record(path: &str) -> Result<toml::Value, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("reading the record {path}: {e}"))?;
    toml::from_str(&raw).map_err(|e| format!("{path} is not valid TOML: {e}"))
}

/// The start vector a re-centre takes from a record: `[run].final_theta_mm`,
/// checked against the parameterization this driver builds. Count, order
/// (outline-only, `4·n_edge`), units (the record's scale and `z_ref`), and
/// the box (`TCDA_DESIGN_BOUND_MM`) must all agree, or the start is refused.
fn start_from_record(record: &str, n_edge: usize, bound_mm: f64) -> Result<Vec<f64>, String> {
    let err = |what: &str| format!("TCDA_DESIGN_START_FROM={record}: {what}");
    let doc = parse_record(record).map_err(|e| err(&e))?;
    let n = 4 * n_edge;
    let design = &doc["design"];
    let int = |key: &str| -> Result<i64, String> {
        design[key]
            .as_integer()
            .ok_or_else(|| err(&format!("[design].{key} is not an integer")))
    };
    if int("n_edge")? != n_edge as i64 || int("n_params")? != n as i64 {
        return Err(err(&format!(
            "the record is n_edge = {}, n_params = {}; TCDA_DESIGN_N_EDGE={n_edge} builds \
             {n} outline variables, and the re-centre keeps the #1579 parameterization",
            int("n_edge")?,
            int("n_params")?
        )));
    }
    match design["parameterization"].as_str() {
        Some(
            "outline-only: 4*n_edge spline coefficients (right, left, top, bottom), millimetres",
        ) => {}
        _ => {
            return Err(err(
                "[design].parameterization is not the outline-only one this driver optimizes",
            ));
        }
    }
    if !num(design, "mm_per_unit").is_finite()
        || (num(design, "mm_per_unit") - MM_PER_UNIT).abs() > 1e-6 * MM_PER_UNIT
    {
        return Err(err(&format!(
            "[design].mm_per_unit = {} vs the driver's {MM_PER_UNIT:.7}: the vector is not in \
             this driver's millimetres",
            num(design, "mm_per_unit")
        )));
    }
    if !num(design, "z_ref").is_finite() || (num(design, "z_ref") - Z_REF).abs() > 1e-12 {
        return Err(err(&format!(
            "[design].z_ref = {} vs the driver's {Z_REF}",
            num(design, "z_ref")
        )));
    }
    let theta: Vec<f64> = float_list(&doc, &["run", "final_theta_mm"]);
    if theta.len() != n {
        return Err(err(&format!(
            "[run].final_theta_mm has {} entries, the parameterization has {n}",
            theta.len()
        )));
    }
    if let Some(i) = theta.iter().position(|v| !v.is_finite()) {
        return Err(err(&format!("[run].final_theta_mm[{i}] is not finite")));
    }
    if let Some(i) = theta.iter().position(|v| v.abs() > bound_mm) {
        return Err(err(&format!(
            "[run].final_theta_mm[{i}] = {} lies outside the TCDA_DESIGN_BOUND_MM={bound_mm} box",
            theta[i]
        )));
    }
    Ok(theta)
}

/// A restartable optimization writes journals and checkpoints beside its
/// record and refuses to mix with anything else: the directory must be
/// named explicitly, must not be the committed `benchmarks/tcda_design`
/// (or anywhere under `benchmarks/`, where a stray TOML fails
/// `benchmark_provenance`), and must not hold a forward re-solve's record.
fn lock_dedicated_dir(out_dir: &Path) -> Result<fs::File, String> {
    let default = Path::new("benchmarks/tcda_design");
    if out_dir == Path::new(".") || out_dir == default {
        return Err(format!(
            "a restartable optimization needs a dedicated output directory: TCDA_DESIGN_DIR={}",
            out_dir.display()
        ));
    }
    let benchmarks = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks")
        .canonicalize()
        .map_err(|e| format!("resolving benchmarks/: {e}"))?;
    let absolute =
        std::path::absolute(out_dir).map_err(|e| format!("resolving output path: {e}"))?;
    // Resolve the nearest existing ancestor, including symlinks to the
    // benchmark tree, before creating any missing run directories.
    let existing = absolute
        .ancestors()
        .find(|p| p.exists())
        .ok_or_else(|| format!("cannot resolve {}", out_dir.display()))?;
    let resolved = existing
        .canonicalize()
        .map_err(|e| format!("resolving {}: {e}", existing.display()))?;
    if resolved.starts_with(&benchmarks) {
        return Err(format!(
            "TCDA_DESIGN_DIR={} is under benchmarks/: a restartable run's TOMLs are unclassified \
             there. Use a directory outside the repository",
            out_dir.display()
        ));
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("creating {}: {e}", out_dir.display()))?;
    if out_dir
        .canonicalize()
        .map_err(|e| e.to_string())?
        .starts_with(&benchmarks)
    {
        return Err(format!("{} is under benchmarks/", out_dir.display()));
    }
    // Never unlink the lock file. A contender must always open the same inode.
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(out_dir.join("run.lock"))
        .map_err(|e| format!("opening run.lock: {e}"))?;
    lock.try_lock()
        .map_err(|e| format!("locking {}: {e}", out_dir.display()))?;
    if let Ok(entries) = fs::read_dir(out_dir) {
        let foreign: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|f| {
                (f.starts_with("results") && f.ends_with(".toml"))
                    || (f.starts_with("optimizer_") && f.ends_with(".toml"))
            })
            .collect();
        if !foreign.is_empty() {
            return Err(format!(
                "TCDA_DESIGN_DIR={} already holds a record ({}) and is not a dedicated run \
                 directory; use an empty one",
                out_dir.display(),
                foreign.join(", ")
            ));
        }
    }
    Ok(lock)
}

fn exact_list(v: &[f64]) -> Vec<String> {
    v.iter().map(|x| format!("{x:?}")).collect()
}

/// Everything two invocations of one run must agree on. Floats are written
/// in Rust's round-trip form as strings: `serde_json`'s default parser is
/// not exact, and a resumed run continues from these values bit for bit.
fn identity_json(
    r: &Restartable,
    theta_start: &[f64],
    probe: &TcdaDesign,
    mma_options: &MmaOptions,
    backend: &BackendInfo,
) -> serde_json::Value {
    let deg = |axis: &[f64]| exact_list(&axis.iter().map(|v| v.to_degrees()).collect::<Vec<_>>());
    use sha2::{Digest, Sha256};
    // The constructed inputs include the actual coordinates, connectivity,
    // materials, boundary conditions, feed and spline geometry. A changed
    // representation conservatively invalidates the journal.
    let parts = probe.parts();
    let inputs = format!("{parts:?} {:?}", probe.param());
    let fingerprint = Sha256::digest(inputs.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    serde_json::json!({
        "format": RUN_FORMAT,
        "source_revision": BUILD_REVISION,
        "order": r.order.degree(),
        "n_edge": r.n_edge,
        "n_params": theta_start.len(),
        "n_points": r.grid.n_points(),
        "grid": {
            "kind": r.grid_kind,
            "omega_over_pi": exact_list(&r.grid.omegas.iter().map(|w| w / PI).collect::<Vec<_>>()),
            "theta_deg": deg(&r.grid.thetas),
            "phi_deg": deg(&r.grid.phis),
        },
        "mesh": {
            "n_tets": parts.mesh.n_tets(),
            "n_nodes": parts.mesh.n_nodes(),
            "inputs_sha256": fingerprint,
            "parameterization": "outline-only: 4*n_edge spline coefficients (right, left, top, bottom), millimetres",
            "mm_per_unit": format!("{:?}", MM_PER_UNIT),
            "z_ref": format!("{Z_REF:?}"),
        },
        "start": {
            "kind": match r.start { Start::Baseline => "baseline", Start::Record { .. } => "record" },
            "source_record": match &r.start { Start::Record { path, .. } => Some(path), Start::Baseline => None },
            "theta_mm": exact_list(theta_start),
        },
        "bound_mm": format!("{:?}", r.bound_mm),
        "active_margin": r.active_margin.map(|m| format!("{m:?}")),
        "max_iter": r.max_iter,
        "mma_options": serde_json::to_string(mma_options).expect("MmaOptions serialize"),
        "backend": { "name": backend.name, "float_dtype": backend.float_dtype },
    })
}

/// The leaf paths at which `old` and `now` differ.
fn identity_diff(old: &serde_json::Value, now: &serde_json::Value, path: &str) -> Vec<String> {
    match (old, now) {
        (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
            let mut out = Vec::new();
            for (k, v) in a {
                match b.get(k) {
                    Some(w) => out.extend(identity_diff(v, w, &format!("{path}.{k}"))),
                    None => out.push(format!(
                        "{path}.{k} is in the directory's run but not this invocation's"
                    )),
                }
            }
            for k in b.keys().filter(|k| !a.contains_key(*k)) {
                out.push(format!(
                    "{path}.{k} is in this invocation but not the directory's run"
                ));
            }
            out
        }
        (a, b) if a == b => Vec::new(),
        (a, b) => vec![format!("{path}: {} in the directory's run, {b} now", a)],
    }
}

/// The driver's part of a checkpoint, saved beside the MMA state.
#[derive(Debug, Clone, Default)]
struct RunState {
    /// `(worst case, iteration, design)` of the best feasible iterate.
    best: Option<(f64, usize, Vec<f64>)>,
    /// Adjoint requests the objective answered, replays included: the
    /// logical count the record states, cumulative over invocations.
    n_gradient_calls: usize,
}

/// What this invocation solved and replayed. The probe, the objective and
/// the final sweep hold the journal in turn and its counters only grow, so
/// each look at it adds what changed since the last; a journal loaded
/// afresh (the final sweep's) starts the tally over with [`Self::new_journal`].
#[derive(Debug, Default, Clone, Copy)]
struct Session {
    new_solves: usize,
    new_adjoint: usize,
    replayed: usize,
    replayed_adjoint: usize,
    /// The journal counters as last seen.
    seen: [usize; 4],
}

impl Session {
    fn absorb(&mut self, j: &tcda_design::SolveJournal) {
        let now = [j.n_new, j.n_new_adjoint, j.n_replayed, j.n_replayed_adjoint];
        let [a, b, c, d] = std::array::from_fn(|i| now[i].saturating_sub(self.seen[i]));
        self.new_solves += a;
        self.new_adjoint += b;
        self.replayed += c;
        self.replayed_adjoint += d;
        self.seen = now;
    }

    fn new_journal(&mut self) {
        self.seen = [0; 4];
    }
}

/// Writes `path` through a temporary file and a rename, so a kill mid-write
/// leaves the previous complete file in place and only a stray
/// `*.tmp` beside it.
fn atomic_write(path: &Path, text: &str) -> Result<(), String> {
    let tmp = path.with_added_extension("tmp");
    let write = || -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        #[cfg(unix)]
        if let Some(dir) = path.parent()
            && let Ok(d) = fs::File::open(dir)
        {
            let _ = d.sync_all();
        }
        Ok(())
    };
    write().map_err(|e| format!("writing {}: {e}", path.display()))
}

fn parse_exact_list(v: &serde_json::Value, what: &str) -> Result<Vec<f64>, String> {
    v.as_array()
        .ok_or_else(|| format!("{what} is not an array"))?
        .iter()
        .map(|x| {
            x.as_str()
                .ok_or_else(|| format!("{what} holds a non-string"))?
                .parse::<f64>()
                .map_err(|e| format!("{what} holds an invalid float: {e}"))
        })
        .collect()
}

/// Checkpoints name the exact bytes already committed. Later rows belong to
/// the next iteration and remain available for replay.
fn journal_prefix(dir: &Path, required_bytes: Option<u64>) -> Result<serde_json::Value, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let path = dir.join(SOLVES_FILE);
    let file = fs::File::open(&path).map_err(|e| format!("opening {}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut reader = file.take(required_bytes.unwrap_or(u64::MAX));
    let mut buffer = [0; 8192];
    let mut bytes = 0u64;
    loop {
        let n = reader
            .read(&mut buffer)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        bytes += n as u64;
    }
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok(serde_json::json!({"bytes": bytes, "sha256": digest}))
}

/// The checkpoint at `dir`: the MMA checkpoint JSON and the driver's state
/// beside it. `None` when there is none; an interrupted write (the
/// temporary file without the rename) is swept away and the last complete
/// checkpoint is what loads.
fn load_checkpoint(
    dir: &Path,
    identity: &serde_json::Value,
) -> Result<Option<(String, RunState)>, String> {
    let path = dir.join(CHECKPOINT_FILE);
    let tmp = path.with_added_extension("tmp");
    if !path.exists() {
        if tmp.exists() {
            fs::remove_file(&tmp).map_err(|e| format!("removing {}: {e}", tmp.display()))?;
        }
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let root: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        format!(
            "{} is not a complete checkpoint ({e}); it cannot be resumed",
            path.display()
        )
    })?;
    let format_ok = root["format"].as_str() == Some(RUN_FORMAT);
    if !format_ok {
        return Err(format!(
            "{} is a {} checkpoint, not {RUN_FORMAT}",
            path.display(),
            root["format"].as_str().unwrap_or("<no format>")
        ));
    }
    if &root["identity"] != identity {
        return Err("the checkpoint belongs to a different run identity".into());
    }
    let bytes = root["journal_prefix"]["bytes"]
        .as_u64()
        .ok_or("missing checkpoint journal prefix length")?;
    if journal_prefix(dir, Some(bytes))? != root["journal_prefix"] {
        return Err("the solve journal does not match the checkpoint journal prefix".into());
    }
    let best = match &root["best"] {
        serde_json::Value::Null => None,
        b => {
            let iter = b["iter"]
                .as_u64()
                .ok_or_else(|| "the checkpoint's best.iter".to_string())?;
            let worst = b["worst"]
                .as_str()
                .ok_or_else(|| "the checkpoint's best.worst".to_string())?
                .parse::<f64>()
                .map_err(|e| format!("the checkpoint's best.worst: {e}"))?;
            let x = parse_exact_list(&b["x"], "the checkpoint's best.x")?;
            Some((worst, iter as usize, x))
        }
    };
    let n_gradient_calls = root["n_gradient_calls"]
        .as_u64()
        .ok_or_else(|| "the checkpoint's n_gradient_calls".to_string())?
        as usize;
    Ok(Some((
        root["mma"].to_string(),
        RunState {
            best,
            n_gradient_calls,
        },
    )))
}

fn write_checkpoint(
    dir: &Path,
    identity: &serde_json::Value,
    mma: &Mma,
    state: &MmaState,
    run: &RunState,
) -> Result<(), String> {
    let mma_json = mma
        .checkpoint_json(state)
        .map_err(|e| format!("serializing the MMA checkpoint: {e}"))?;
    // The MMA checkpoint's floats are strings already (`geode_optimize::exact`),
    // so passing them through a `Value` is exact.
    let root = serde_json::json!({
        "format": RUN_FORMAT,
        "identity": identity,
        "journal_prefix": journal_prefix(dir, None)?,
        "iteration": state.progress.iter,
        "mma": serde_json::from_str::<serde_json::Value>(&mma_json)
            .map_err(|e| format!("re-reading the MMA checkpoint: {e}"))?,
        "best": run.best.as_ref().map(|(worst, iter, x)| serde_json::json!({
            "worst": format!("{worst:?}"), "iter": iter, "x": exact_list(x),
        })),
        "n_gradient_calls": run.n_gradient_calls,
    });
    atomic_write(
        &dir.join(CHECKPOINT_FILE),
        &serde_json::to_string_pretty(&root).map_err(|e| e.to_string())?,
    )
}

/// The true worst case at an iterate and whether its manufacturability rows
/// are feasible, both read off the evaluation MMA already did: the first
/// `k_rows` rows are `a_k − t`, the rest are the #1535 rows.
fn probe_iteration(p: &geode_optimize::Progress, k_rows: usize) -> (f64, f64) {
    let n = p.x.len() - 1;
    let worst = p.constraints[..k_rows]
        .iter()
        .fold(f64::NEG_INFINITY, |m, &g| m.max(g))
        + p.x[n];
    let manuf = p.constraints[k_rows..]
        .iter()
        .fold(f64::NEG_INFINITY, |m, &g| m.max(g));
    (worst, manuf)
}

/// An evaluation error is a pause when the journal says so; the in-memory
/// MMA state it interrupted is discarded and the run resumes from the
/// checkpoint. Anything else is the run's own failure.
fn paused_or_err(
    j: Option<&tcda_design::SolveJournal>,
    e: geode_optimize::EvalError,
    session: &mut Session,
) -> Result<Outcome, String> {
    if let Some(j) = j {
        session.absorb(j);
    }
    match j.and_then(|j| j.paused) {
        Some(reason) => Ok(Outcome::Paused {
            reason,
            new_solves: session.new_solves,
            replayed: session.replayed,
        }),
        None => Err(format!("the evaluation failed: {}", e.message)),
    }
}

/// The restartable MMA run (module docs).
fn restartable_optimize(r: Restartable) -> Result<Outcome, String> {
    let started = Instant::now();
    if !r.bound_mm.is_finite() || r.bound_mm <= 0.0 {
        return Err("TCDA_DESIGN_BOUND_MM must be finite and positive".into());
    }
    if r.active_margin.is_some_and(|m| m.is_nan() || m < 0.0) {
        return Err("TCDA_DESIGN_ACTIVE_MARGIN must be non-negative".into());
    }
    if Duration::try_from_secs_f64(r.budget_s)
        .ok()
        .and_then(|d| started.checked_add(d))
        .is_none()
    {
        return Err(
            "TCDA_DESIGN_BUDGET_S must be a finite, non-negative, representable duration".into(),
        );
    }
    let degree = r.order.degree();
    let n = 4 * r.n_edge;
    let k_points = r.grid.n_points();
    let theta_start = r.start.theta(n);
    let _run_lock = lock_dedicated_dir(&r.out_dir)?;
    let mma_options = MmaOptions {
        stop: StopCriteria {
            max_iter: r.max_iter,
            ..Default::default()
        },
        ..Default::default()
    };
    let backend = BackendInfo::of::<TestBackend>(&test_device());
    let limits = tcda_design::InvocationLimits {
        started,
        budget_s: (r.budget_s > 0.0).then_some(r.budget_s),
        stop_after_solves: r.stop_after_solves,
    };

    println!("# Design A restartable min-max run at p={degree} (#2006)");
    println!("run directory: {}", r.out_dir.display());
    println!("start: {}", r.start.describe());

    // -------------------------------------------------------- identity
    // The mesh is built before anything is solved so the identity can name
    // it; it is written before the first solve and compared on resume.
    let t_build = Instant::now();
    let mut probe = build(r.n_edge, &r.grid, r.order);
    let t_build = t_build.elapsed();
    assert_eq!(probe.dim(), n, "outline-only design");
    let mesh = (probe.parts().mesh.n_tets(), probe.parts().mesh.n_nodes());
    if BUILD_REVISION == "unknown" || BUILD_REVISION.is_empty() {
        return Err("restartable runs require a build with a known source revision".into());
    }
    let identity = identity_json(&r, &theta_start, &probe, &mma_options, &backend);
    let id_path = r.out_dir.join(RUN_IDENTITY_FILE);
    let journal_path = r.out_dir.join(SOLVES_FILE);
    let fresh = !id_path.exists();
    if fresh {
        let orphans: Vec<String> = [
            journal_path.as_path(),
            r.out_dir.join(CHECKPOINT_FILE).as_path(),
        ]
        .into_iter()
        .filter(|p| p.exists())
        .map(|p| p.display().to_string())
        .collect();
        if !orphans.is_empty() {
            return Err(format!(
                "{} holds run state without {RUN_IDENTITY_FILE} ({}); remove the directory to \
                 start over",
                r.out_dir.display(),
                orphans.join(", ")
            ));
        }
        atomic_write(
            &id_path,
            &serde_json::to_string_pretty(&identity).map_err(|e| e.to_string())?,
        )?;
        println!("fresh run: identity written to {}", id_path.display());
    } else {
        let old: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(&id_path)
                .map_err(|e| format!("reading {}: {e}", id_path.display()))?,
        )
        .map_err(|e| format!("{} is not valid JSON: {e}", id_path.display()))?;
        let diff = identity_diff(&old, &identity, "run");
        if !diff.is_empty() {
            return Err(format!(
                "{} holds another run: {}. Resume it with the options it was started with, or \
                 use a new dedicated directory",
                r.out_dir.display(),
                diff.join("; ")
            ));
        }
        println!(
            "resuming: the run identity in {} matches",
            id_path.display()
        );
    }

    let checkpoint = load_checkpoint(&r.out_dir, &identity)?;

    // --------------------------------------------------------- journal
    let journal =
        tcda_design::SolveJournal::load(&journal_path, degree, n, k_points, &identity, limits)?;
    println!(
        "journal: {} forward and {} adjoint solves on record ({}); budget {}",
        journal.n_recorded(tcda_design::SolveKind::Forward),
        journal.n_recorded(tcda_design::SolveKind::Adjoint),
        journal_path.display(),
        if r.budget_s > 0.0 {
            format!("{} s for this invocation", r.budget_s)
        } else {
            "none".to_string()
        }
    );
    probe.set_journal(journal);
    let mut session = Session::default();

    // ----------------------------------------------------------- probe
    println!(
        "mesh: {} tets, {} nodes; H(curl) p={degree}: {} DOFs",
        mesh.0,
        mesh.1,
        probe.parts().mask.len()
    );
    println!(
        "design: n_edge={} -> {n} outline variables, superstrate fixed",
        r.n_edge
    );
    println!("grid: {k_points} points, z_ref={Z_REF}");
    let a0 = MinMaxPoints::values(&mut probe, &theta_start);
    let worst0_sq = a0
        .as_ref()
        .map(|a| a.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v)))
        .unwrap_or(f64::NEG_INFINITY);
    let k_worst = a0
        .as_ref()
        .ok()
        .and_then(|a| {
            a.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
        })
        .unwrap_or(0);
    let swept =
        a0.and_then(|_| MinMaxPoints::gradient(&mut probe, k_worst, &theta_start).map(|_| ()));
    if let Err(e) = swept {
        return paused_or_err(probe.journal(), e, &mut session);
    }
    session.absorb(probe.journal().expect("the probe holds the journal"));
    // Solver time, measured when each solve ran: the start design's own
    // records, so a replayed probe reads the first invocation's numbers
    // and never the time the replay took.
    let (n_fwd, fwd_solver_s) = probe
        .journal()
        .expect("the probe holds the journal")
        .design_solves(&theta_start, tcda_design::SolveKind::Forward);
    let adj_solver_s = probe
        .journal()
        .expect("the probe holds the journal")
        .point_seconds(&theta_start, tcda_design::SolveKind::Adjoint, k_worst)
        .expect("the worst-point adjoint was just evaluated");
    let per_iter = fwd_solver_s + k_points as f64 * adj_solver_s;
    println!(
        "forward ({k_points} points, {n_fwd} on record): {fwd_solver_s:.1} s solver time -> worst {:.2} dB at point {k_worst} (recorded {BASELINE_WORST_DB:.2}); {} solved now, {} replayed",
        db_of_sq(worst0_sq),
        session.new_solves - session.new_adjoint,
        session.replayed - session.replayed_adjoint,
    );
    println!(
        "adjoint (1 point): {adj_solver_s:.1} s solver time ({}); projected: {per_iter:.1} s per MMA iteration ({k_points} adjoint passes at the exact margin), {:.2} h for {} iterations",
        if session.new_adjoint == 1 {
            "solved now"
        } else {
            "replayed"
        },
        per_iter * r.max_iter as f64 / 3600.0,
        r.max_iter
    );
    if r.timing_only {
        println!("TCDA_DESIGN_TIMING_ONLY=1: stopping after the probe");
        return Ok(Outcome::TimingOnly {
            new_solves: session.new_solves,
            replayed: session.replayed,
            forward_solver_s: fwd_solver_s,
            adjoint_solver_s: adj_solver_s,
        });
    }

    // ------------------------------------------------------ the objective
    // The journal moves from the probe to the objective: the probe's
    // forward pass is the starting evaluation's, so `initial_design` and
    // `Mma::start` read it back and only the start's other adjoints solve.
    let journal = probe.take_journal().expect("the probe holds the journal");
    let mut d = build(r.n_edge, &r.grid, r.order);
    d.set_journal(journal);
    let mut obj = match r.active_margin {
        Some(m) => ConstrainedEpigraph::with_active_margin(d, m),
        None => ConstrainedEpigraph::new(d),
    }
    .map_err(|e| format!("the scaled baseline is not manufacturable: {e}"))?;
    let n_element = obj.n_element_constraints();
    println!("constraints: {k_points} worst-case rows + {n_element} manufacturability rows",);

    let (mma, mut state, mut run, restored_calls) = match checkpoint {
        Some((mma_json, run)) => {
            let (mma, state) =
                Mma::resume_json(&mma_json).map_err(|e| format!("the checkpoint: {e}"))?;
            if mma.options() != &mma_options {
                return Err(format!(
                    "the checkpoint's MMA options differ from this invocation's \
                     (TCDA_DESIGN_MAX_ITER={} now); resume with the options the run started with",
                    r.max_iter
                ));
            }
            println!(
                "resuming from the checkpoint after iteration {} ({:?})",
                state.progress.iter, state.progress.status
            );
            (mma, state, run.clone(), run.n_gradient_calls)
        }
        None => {
            let d0 = match obj.initial_design(&theta_start) {
                Ok(d0) => d0,
                Err(e) => return paused_or_err(obj.points().journal(), e, &mut session),
            };
            let worst0 = d0[n];
            let mut lo = vec![-r.bound_mm; n];
            let mut hi = vec![r.bound_mm; n];
            lo.push(0.0);
            hi.push(4.0 * worst0.max(1e-3));
            let bounds = Bounds::new(lo, hi).expect("a well-formed box");
            let mma = Mma::from_options(mma_options.clone());
            let state = match mma.start(&mut obj, &d0, &bounds) {
                Ok(s) => s,
                Err(geode_optimize::OptimizeError::InitialEvaluation(e)) => {
                    return paused_or_err(obj.points().journal(), e, &mut session);
                }
                Err(e) => return Err(format!("the starting evaluation: {e}")),
            };
            let (worst, manuf) = probe_iteration(&state.progress, k_points);
            let run = RunState {
                best: (manuf <= FEAS_TOL).then(|| (worst, 0, state.progress.x.clone())),
                n_gradient_calls: obj.points().n_gradient_calls,
            };
            write_checkpoint(&r.out_dir, &identity, &mma, &state, &run)?;
            println!(
                "initialized: t = {:.6} ({:.2} dB); checkpoint written",
                state.progress.x[n],
                db_of_sq(state.progress.x[n])
            );
            (mma, state, run, 0)
        }
    };
    // What the checkpoint restored of the logical adjoint count; this
    // invocation's own requests are added to it at every write, so the
    // count carries across invocations without counting a request twice.

    // ------------------------------------------------------------ loop
    // One `step` is one iteration. A pause inside it ends the step as a
    // failed trial in memory only; the state is then dropped, not
    // checkpointed, and the next invocation replays the iteration from the
    // last checkpoint with every journaled solve read back.
    let t_run = Instant::now();
    let mut paused: Option<tcda_design::Pause> = None;
    if state.progress.status.is_finished() {
        println!(
            "MMA finished in the checkpoint ({:?}): going to the final sweep",
            state.progress.status
        );
    } else {
        loop {
            if state.progress.status.is_finished() {
                break;
            }
            mma.step(&mut obj, &mut state)
                .map_err(|e| format!("the MMA step: {e}"))?;
            if let Some(reason) = obj.points().journal().and_then(|j| j.paused) {
                paused = Some(reason);
                break;
            }
            let p = &state.progress;
            let (worst, manuf) = probe_iteration(p, k_points);
            if manuf <= FEAS_TOL && run.best.as_ref().is_none_or(|(b, _, _)| worst < *b) {
                run.best = Some((worst, p.iter, p.x.clone()));
            }
            println!(
                "  iter {:>3}: t = {:.6} ({:.2} dB)  worst = {:.2} dB  max_g = {:+.3e}  step = {:.3e}  evals = {}  [{:.1} s]",
                p.iter,
                p.x[n],
                db_of_sq(p.x[n]),
                db_of_sq(worst),
                p.constraints
                    .iter()
                    .fold(f64::NEG_INFINITY, |m, &v| m.max(v)),
                p.history.last().map_or(0.0, |h| h.step_norm),
                p.n_evals,
                secs(t_run.elapsed()),
            );
            run.n_gradient_calls = restored_calls + obj.points().n_gradient_calls;
            write_checkpoint(&r.out_dir, &identity, &mma, &state, &run)?;
        }
    }
    session.absorb(
        obj.points()
            .journal()
            .expect("the objective holds the journal"),
    );
    if let Some(reason) = paused {
        return Ok(Outcome::Paused {
            reason,
            new_solves: session.new_solves,
            replayed: session.replayed,
        });
    }
    run.n_gradient_calls = restored_calls + obj.points().n_gradient_calls;
    let (best_iteration, best_design, stop_reason) = match &run.best {
        Some((worst, iter, x)) => {
            println!(
                "best feasible iterate: #{iter} at {:.2} dB (last iterate {:.2} dB)",
                db_of_sq(*worst),
                db_of_sq(probe_iteration(&state.progress, k_points).0)
            );
            (
                format!("{iter}"),
                x.clone(),
                format!("{:?}", state.progress.status),
            )
        }
        None => {
            println!("no iterate had feasible manufacturability rows: recording the last one");
            (
                "\"none feasible: the last iterate was recorded\"".to_string(),
                state.x().to_vec(),
                format!("{:?}", state.progress.status),
            )
        }
    };
    let theta: Vec<f64> = best_design[..n].to_vec();
    let n_evals = state.progress.n_evals;
    let n_failed = state.progress.n_failed_evals;
    let iters = state.progress.iter;
    let t_run = t_run.elapsed();
    println!("stopped after {iters} iterations: {stop_reason}");

    // ---------------------------------------------------- the final design
    // A fresh driver on the recorded design, so the table is one solve per
    // point at exactly that vector: the journal's, if the design was an
    // iterate, or solved now. It pauses at a point boundary like any other
    // pass; the record is written only once every point is there.
    drop(obj);
    session.new_journal();
    let journal = tcda_design::SolveJournal::load(
        &journal_path,
        degree,
        n,
        k_points,
        &identity,
        tcda_design::InvocationLimits {
            stop_after_solves: r
                .stop_after_solves
                .map(|s| s.saturating_sub(session.new_solves)),
            ..limits
        },
    )?;
    let mut final_d = build(r.n_edge, &r.grid, r.order);
    final_d.set_journal(journal);
    let swept = MinMaxPoints::values(&mut final_d, &theta);
    if let Err(e) = swept {
        return paused_or_err(final_d.journal(), e, &mut session);
    }
    session.absorb(
        final_d
            .journal()
            .expect("the final driver holds the journal"),
    );
    // `max_gamma_active` walks `grid_points` in order, which is the
    // journal's index order, so the sweep's Γ is read back by index.
    let mut next = 0usize;
    let wc = max_gamma_active(&r.grid, |_, _, _| {
        let k = next;
        next += 1;
        final_d
            .journal()
            .and_then(|j| j.forward(&theta, k))
            .ok_or_else(|| "not journaled".to_string())
    })
    .expect("every point of the final design is journaled after its sweep");
    let journal = final_d
        .journal()
        .expect("the final driver holds the journal");

    // Mesh quality and manufacturability at the final design (AC 2 of
    // #1579), the same no-solve checks the p=1 record states.
    let (nodes, _) = final_d.morph(&theta).expect("the final morph");
    let mut moved = final_d.parts().mesh.clone();
    moved.nodes.copy_from_slice(&nodes);
    let vol_ratio = min_tet_volume_ratio(&final_d.parts().mesh, &moved);
    let cons = final_d
        .param()
        .constraints_sampled(&theta)
        .expect("the sampled constraints");
    let max_abs_gamma = wc.points.iter().fold(0.0_f64, |m, p| m.max(p.gamma.norm()));

    let improvement = BASELINE_WORST_DB - wc.worst_db;
    let verdict = if improvement < 1.0 { "kill" } else { "pass" };
    println!(
        "final worst case: {:.2} dB (baseline {BASELINE_WORST_DB:.2}, improvement {improvement:.2} dB) -> {verdict}",
        wc.worst_db
    );
    println!(
        "cost: {iters} iterations, {n_evals} evaluations ({n_failed} failed), {} adjoint passes, {:.1} s of MMA this invocation",
        run.n_gradient_calls,
        secs(t_run)
    );
    println!(
        "solves: {} forward + {} adjoint on record ({} this invocation, {} replayed); {:.1} s of solver time in all",
        journal.n_recorded(tcda_design::SolveKind::Forward),
        journal.n_recorded(tcda_design::SolveKind::Adjoint),
        session.new_solves,
        session.replayed,
        journal.solver_seconds(tcda_design::SolveKind::Forward)
            + journal.solver_seconds(tcda_design::SolveKind::Adjoint)
    );

    // --------------------------------------------------------- record
    // The p=1 record's layout, so a forward re-solve can start from it,
    // plus `[optimize]`: what makes this run a re-centre rather than #1579.
    let e_plane = plane_table(&wc, &r.grid, 0);
    let h_plane = plane_table(&wc, &r.grid, 1);
    let worst_e = e_plane
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let worst_h = h_plane
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let theta_toml: Vec<String> = theta.iter().map(|v| format!("{v:?}")).collect();
    let start_toml: Vec<String> = theta_start.iter().map(|v| format!("{v:?}")).collect();
    let history: Vec<String> = state
        .progress
        .history
        .iter()
        .map(|h| {
            format!(
                "  {{ iter = {}, t = {:.8}, t_db = {:.3}, max_violation = {:.3e}, step_norm = {:.3e}, n_evals = {} }},",
                h.iter,
                h.x[n],
                db_of_sq(h.x[n]),
                h.max_violation,
                h.step_norm,
                h.n_evals
            )
        })
        .collect();
    let grid_source = r.grid_source.clone();
    let source_record = match &r.start {
        Start::Record { path, .. } => {
            format!("\"{}\"", path.replace('\\', "\\\\").replace('"', "\\\""))
        }
        Start::Baseline => "\"\"".to_string(),
    };
    let start_kind = match r.start {
        Start::Baseline => "baseline",
        Start::Record { .. } => "record",
    };
    let mut toml = String::new();
    let _ = write!(
        toml,
        r#"# Design A restartable MMA min-max run at element order {degree} (issue #2006, Epic #1252 Phase 4c).
# Written by `TCDA_DESIGN_ORDER={degree} TCDA_DESIGN_DIR=<run directory> cargo run --release -j2 -p geode-core --example tcda_design_run`
# from {start_kind}. Re-run and resume: see README.md.

[meta]
description = "Epic #1252 Phase 4c (#2006): restartable MMA epigraph min-max run of the Design A element at element order {degree}, from {start_kind}, on the selected grid, with the #1578 lumped-feed adjoint and the #1535 manufacturability constraints; the driver of the #1928 re-centre."
backend = "{backend}"
float_dtype = "{dtype}"
generated_at_commit = "{head}"
driver = "crates/geode-core/tests/common/tcda_design.rs (#1578), journal and checkpoints (#2006)"
baseline = "benchmarks/tcda_baseline (#1536)"

[design]
n_edge = {n_edge}
n_params = {n}
parameterization = "outline-only: 4*n_edge spline coefficients (right, left, top, bottom), millimetres"
superstrate = "fixed at the baseline eps_r = 2.0 (layers = []), so theta0 IS the recorded baseline"
bound_mm = {bound_mm}
z_ref = {Z_REF}
mm_per_unit = {mm_per_unit:.7}
mesh = "{n_tets} tets, {n_nodes} nodes (the #1536 baseline mesh, scaled)"
order = {degree}

[grid]
omega_over_pi = [{grid_omega_list}]
theta_deg = [{grid_theta_list}]
phi_deg = [{grid_phi_list}]
n_points = {n_points}
source = "{grid_source}"

[cost]
# Solver time is measured when each solve ran and read from the journal;
# a replayed solve contributes its original time, never the time of the replay.
build_s = {build_s:.1}
forward_pass_s = {fwd_s:.2}          # the start design's {n_points} forward solves
adjoint_pass_s = {adj_s:.2}          # the start design's worst point: assembly + factorization + transpose back-solve
projected_s_per_iteration = {per_iter:.1}
wall_clock_s = {wall_s:.1}           # this invocation's MMA loop, replays included
solver_seconds_total = {solver_total:.1}   # every solve on record, forward and adjoint
iterations = {iters}
evaluations = {n_evals}
failed_evaluations = {n_failed}
adjoint_passes = {n_gradients}       # logical: every adjoint the epigraph asked for, replays included
active_margin = {margin}

[run]
stop_reason = "{stop_reason}"
best_iteration = {best_iteration}   # the recorded design is the best feasible iterate, not the last
max_iter_budget = {max_iter}
wall_clock_budget_s = {budget_s}
initial_worst_db = {init_db:.2}
final_worst_db = {final_db:.2}
final_worst_point = {{ {worst_pt} }}
worst_e_plane_db = {worst_e:.2}
worst_h_plane_db = {worst_h:.2}
passive = {passive}                  # all |Gamma| <= 1 + 1e-6
min_tet_volume_ratio = {vol_ratio:?}   # > 0: no tet inverted at the final design
manufacturable = {manufacturable}    # ElementConstraints::is_violated() == false (sampled, #1535)
max_constraint_violation_mm = {max_violation:.3e}
max_abs_gamma = {max_abs_gamma:.6}

# Per-point |Gamma| (dB) at the final design, rows omega ascending;
# columns theta ascending. Same layout as benchmarks/tcda_baseline.
table_e_plane_db = {e_table}
table_h_plane_db = {h_table}

# The final design vector, in the parameterization's own order
# (right, left, top, bottom edges, n_edge coefficients each), millimetres.
final_theta_mm = [{theta_list}]

[optimize]
mode = "restartable"                 # every solve journaled, MMA state checkpointed per iteration
order = {degree}                     # the element order this run solved at
start_kind = "{start_kind}"          # "baseline": theta0 = 0; "record": [optimize].source_record's design
source_record = {source_record}
start_theta_mm = [{start_list}]
journal = "{solves_file}"            # one line per solve, appended as it completed
checkpoint = "{checkpoint_file}"     # the MMA state after the last completed iteration
solves_forward = {n_fwd_total}
solves_adjoint = {n_adj_total}
solves_total = {n_solves_total}
solver_seconds_total = {solver_total:.1}
sessions_new_solves = {session_new}          # this invocation
sessions_replayed_solves = {session_replayed}  # this invocation, read back from the journal

[verdict]
baseline_worst_db = {BASELINE_WORST_DB:.2}
kill_floor_db = {KILL_FLOOR_DB:.2}
epic_target_db = {EPIC_TARGET_DB:.2}
improvement_db = {improvement:.2}
distance_to_epic_db = {to_epic:.2}
kill_criterion = "{verdict}"

[history]
# One row per MMA iteration (0 = the starting point).
iterations = [
{history}
]
"#,
        backend = backend.name,
        dtype = backend.float_dtype,
        head = identity["source_revision"]
            .as_str()
            .expect("validated identity revision"),
        n_edge = r.n_edge,
        n = n,
        bound_mm = r.bound_mm,
        mm_per_unit = MM_PER_UNIT,
        n_tets = mesh.0,
        n_nodes = mesh.1,
        grid_omega_list = grid_list(&r.grid.omegas, |w| {
            let s = format!("{:.2}", w / PI);
            s.strip_suffix('0').unwrap_or(&s).to_string()
        }),
        grid_theta_list = grid_list(&r.grid.thetas, |t| format!("{:.0}", t.to_degrees())),
        grid_phi_list = grid_list(&r.grid.phis, |p| format!("{:.0}", p.to_degrees())),
        n_points = k_points,
        grid_source = grid_source,
        build_s = secs(t_build),
        fwd_s = fwd_solver_s,
        adj_s = adj_solver_s,
        per_iter = per_iter,
        wall_s = secs(t_run),
        solver_total = journal.solver_seconds(tcda_design::SolveKind::Forward)
            + journal.solver_seconds(tcda_design::SolveKind::Adjoint),
        iters = iters,
        n_evals = n_evals,
        n_failed = n_failed,
        n_gradients = run.n_gradient_calls,
        margin = r
            .active_margin
            .map_or("\"exact (infinite)\"".to_string(), |m| format!("{m}")),
        stop_reason = stop_reason.replace('\\', "\\\\").replace('"', "\\\""),
        best_iteration = best_iteration,
        max_iter = r.max_iter,
        budget_s = r.budget_s,
        init_db = db_of_sq(worst0_sq),
        final_db = wc.worst_db,
        worst_pt = describe(&wc.worst_point),
        worst_e = worst_e,
        worst_h = worst_h,
        passive = wc.passive,
        vol_ratio = vol_ratio,
        manufacturable = !cons.is_violated(),
        max_violation = cons.max_violation(),
        max_abs_gamma = max_abs_gamma,
        e_table = toml_table(&e_plane),
        h_table = toml_table(&h_plane),
        theta_list = theta_toml.join(", "),
        solves_file = SOLVES_FILE,
        checkpoint_file = CHECKPOINT_FILE,
        n_fwd_total = journal.n_recorded(tcda_design::SolveKind::Forward),
        n_adj_total = journal.n_recorded(tcda_design::SolveKind::Adjoint),
        n_solves_total = journal.n_recorded(tcda_design::SolveKind::Forward)
            + journal.n_recorded(tcda_design::SolveKind::Adjoint),
        session_new = session.new_solves,
        session_replayed = session.replayed,
        start_list = start_toml.join(", "),
        source_record = source_record,
        start_kind = start_kind,
        improvement = improvement,
        to_epic = wc.worst_db - EPIC_TARGET_DB,
        verdict = verdict,
        history = history.join("\n"),
    );

    let path = r.out_dir.join(format!("optimizer_p{degree}.toml"));
    atomic_write(&path, &toml)?;
    println!("wrote {}", path.display());
    Ok(Outcome::Complete { record: path })
}

fn main() {
    let n_edge = env_usize("TCDA_DESIGN_N_EDGE", 13);
    let max_iter = env_usize("TCDA_DESIGN_MAX_ITER", 40);
    let budget_s = env_f64("TCDA_DESIGN_BUDGET_S", 0.0);
    let bound_mm = env_f64("TCDA_DESIGN_BOUND_MM", 1.0);
    let active_margin = std::env::var("TCDA_DESIGN_ACTIVE_MARGIN")
        .ok()
        .map(|v| v.trim().parse::<f64>().expect("TCDA_DESIGN_ACTIVE_MARGIN"));
    let timing_only = env_usize("TCDA_DESIGN_TIMING_ONLY", 0) != 0;
    let out_dir = PathBuf::from(
        std::env::var("TCDA_DESIGN_DIR").unwrap_or_else(|_| "benchmarks/tcda_design".into()),
    );
    let order = match env_usize("TCDA_DESIGN_ORDER", 1) {
        1 => ElementOrder::P1,
        2 => ElementOrder::P2,
        other => panic!("TCDA_DESIGN_ORDER={other} is not 1 or 2"),
    };
    let forward_from = std::env::var("TCDA_DESIGN_FORWARD_FROM").ok();
    let start_from = std::env::var("TCDA_DESIGN_START_FROM").ok();
    let restartable = env_usize("TCDA_DESIGN_RESTARTABLE", 0) != 0;
    let stop_after_solves = std::env::var("TCDA_DESIGN_STOP_AFTER_SOLVES")
        .ok()
        .map(|v| {
            v.trim()
                .parse::<usize>()
                .expect("TCDA_DESIGN_STOP_AFTER_SOLVES")
        });

    if let Some(record) = &forward_from {
        assert!(
            start_from.is_none() && !restartable,
            "TCDA_DESIGN_FORWARD_FROM is the forward re-solve; TCDA_DESIGN_START_FROM and \
             TCDA_DESIGN_RESTARTABLE belong to the MMA loop"
        );
        forward_resolve(record, order, &out_dir);
        return;
    }

    // The restartable loop: p=2 (the #1928 re-centre, #2006), a start from
    // a recorded design, or on request at p=1.
    if order == ElementOrder::P2 || start_from.is_some() || restartable {
        let grid_kind = std::env::var("TCDA_DESIGN_GRID").unwrap_or_else(|_| "phase4".to_string());
        let (grid, grid_source) = scan_grid(&grid_kind);
        let k_points = grid.n_points();
        let start = match &start_from {
            Some(record) => Start::Record {
                path: record.clone(),
                theta: start_from_record(record, n_edge, bound_mm)
                    .unwrap_or_else(|e| panic!("{e}")),
            },
            None => Start::Baseline,
        };
        let r = Restartable {
            n_edge,
            grid_kind,
            grid,
            grid_source,
            order,
            start,
            max_iter,
            budget_s,
            bound_mm,
            active_margin,
            timing_only,
            stop_after_solves,
            out_dir,
        };
        match restartable_optimize(r) {
            Ok(Outcome::Complete { record }) => {
                println!("done: the optimizer record is {}", record.display());
            }
            Ok(Outcome::TimingOnly {
                new_solves,
                replayed,
                forward_solver_s,
                adjoint_solver_s,
            }) => {
                println!(
                    "probe in the journal: {new_solves} solves measured, {replayed} replayed; one \
                     iteration at the exact margin projects to {:.1} s",
                    forward_solver_s + k_points as f64 * adjoint_solver_s
                );
            }
            Ok(Outcome::Paused {
                reason,
                new_solves,
                replayed,
            }) => {
                println!(
                    "paused ({reason}) after {new_solves} new solves and {replayed} replays: the \
                     journal and the last checkpoint are complete, and no partial result was \
                     published. Rerun the same command with the same TCDA_DESIGN_DIR to resume."
                );
                std::process::exit(EXIT_PAUSED);
            }
            Err(e) => {
                eprintln!("tcda_design_run: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    assert!(
        order == ElementOrder::P1,
        "the uncheckpointed loop is the p=1 #1579 run; TCDA_DESIGN_ORDER=2 is the restartable \
         MMA loop and needs a dedicated TCDA_DESIGN_DIR"
    );

    let grid_kind = std::env::var("TCDA_DESIGN_GRID").unwrap_or_else(|_| "phase4".to_string());
    let (grid, grid_source) = scan_grid(&grid_kind);
    assert_eq!(grid.n_points(), if grid_kind == "phase4" { 50 } else { 18 });

    // ------------------------------------------------------- cost probe
    let t_build = Instant::now();
    let mut probe = build(n_edge, &grid, order);
    let t_build = t_build.elapsed();
    let n = probe.dim();
    assert_eq!(n, 4 * n_edge, "outline-only design");
    assert!(
        (50..=200).contains(&n),
        "#1579 asks for 50-200 parameters, n_edge={n_edge} gives {n}"
    );
    let theta0 = probe.initial_theta();
    assert!(
        theta0.iter().all(|&v| v == 0.0),
        "theta0 must be the baseline itself"
    );

    println!("# Design A min-max run (#1579)");
    println!(
        "mesh: {} tets, {} nodes",
        probe.parts().mesh.n_tets(),
        probe.parts().mesh.n_nodes()
    );
    println!("design: n_edge={n_edge} -> {n} outline variables, superstrate fixed");
    println!("grid: {} points, z_ref={Z_REF}", grid.n_points());
    println!("build: {:.1} s", secs(t_build));

    let t_fwd = Instant::now();
    let a0 = MinMaxPoints::values(&mut probe, &theta0).expect("the baseline forward pass");
    let t_fwd = t_fwd.elapsed();
    let worst0_sq = a0.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let k_worst = a0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(k, _)| k)
        .expect("a non-empty grid");
    println!(
        "forward ({} points): {:.1} s  -> worst {:.2} dB at point {k_worst} (recorded {BASELINE_WORST_DB:.2})",
        grid.n_points(),
        secs(t_fwd),
        db_of_sq(worst0_sq)
    );

    let t_adj = Instant::now();
    let g0 = MinMaxPoints::gradient(&mut probe, k_worst, &theta0).expect("the baseline adjoint");
    let t_adj = t_adj.elapsed();
    assert_eq!(g0.len(), n);
    let gnorm = g0.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    println!(
        "adjoint (1 point): {:.1} s  -> |grad|_inf = {gnorm:.3e} per mm",
        secs(t_adj)
    );

    // One MMA iteration = one forward pass over the grid + one adjoint per
    // point whose gradient is asked for (every point at the exact margin).
    let n_grad_per_iter = grid.n_points();
    let per_iter = secs(t_fwd) + n_grad_per_iter as f64 * secs(t_adj);
    println!(
        "projected: {:.1} s per MMA iteration ({} adjoint passes), {:.2} h for {max_iter} iterations",
        per_iter,
        n_grad_per_iter,
        per_iter * max_iter as f64 / 3600.0
    );

    if timing_only {
        println!("TCDA_DESIGN_TIMING_ONLY=1: stopping after the probe");
        return;
    }

    // ------------------------------------------------------------- run
    let d = build(n_edge, &grid, order);
    let mut obj = match active_margin {
        Some(m) => ConstrainedEpigraph::with_active_margin(d, m),
        None => ConstrainedEpigraph::new(d),
    }
    .expect("the scaled baseline is manufacturable");
    let n_element = obj.n_element_constraints();
    println!(
        "constraints: {} worst-case rows + {n_element} manufacturability rows",
        grid.n_points()
    );

    let d0 = obj.initial_design(&theta0).expect("the starting design");
    let worst0 = d0[n];

    let mut lo = vec![-bound_mm; n];
    let mut hi = vec![bound_mm; n];
    lo.push(0.0);
    hi.push(4.0 * worst0.max(1e-3));
    let bounds = Bounds::new(lo, hi).expect("a well-formed box");

    let mma = Mma::from_options(MmaOptions {
        stop: StopCriteria {
            max_iter,
            ..Default::default()
        },
        ..Default::default()
    });
    let t_run = Instant::now();
    let mut state = mma
        .start(&mut obj, &d0, &bounds)
        .expect("the starting evaluation");

    // The true worst case at an iterate and whether its manufacturability
    // rows are feasible, both read off the evaluation MMA already did:
    // the first `K` rows are `a_k - t`, the rest are the #1535 rows.
    let k_rows = grid.n_points();
    let probe = |p: &geode_optimize::Progress| -> (f64, f64) {
        let worst = p.constraints[..k_rows]
            .iter()
            .fold(f64::NEG_INFINITY, |m, &g| m.max(g))
            + p.x[n];
        let manuf = p.constraints[k_rows..]
            .iter()
            .fold(f64::NEG_INFINITY, |m, &g| m.max(g));
        (worst, manuf)
    };
    // (worst case, iteration, design) of the best feasible iterate so far.
    let mut best: Option<(f64, usize, Vec<f64>)> = {
        let p = &state.progress;
        let (worst, manuf) = probe(p);
        (manuf <= FEAS_TOL).then(|| (worst, p.iter, p.x.clone()))
    };

    let budget = (budget_s > 0.0).then(|| Duration::from_secs_f64(budget_s));
    let mut budget_hit = false;
    let status = mma
        .run(&mut obj, &mut state, &mut |st| {
            let p = &st.progress;
            let (worst, manuf) = probe(p);
            if manuf <= FEAS_TOL && best.as_ref().is_none_or(|(b, _, _)| worst < *b) {
                best = Some((worst, p.iter, p.x.clone()));
            }
            println!(
                "  iter {:>3}: t = {:.6} ({:.2} dB)  worst = {:.2} dB  max_g = {:+.3e}  step = {:.3e}  evals = {}  [{:.1} s]",
                p.iter,
                p.x[n],
                db_of_sq(p.x[n]),
                db_of_sq(worst),
                p.constraints.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v)),
                p.history.last().map_or(0.0, |h| h.step_norm),
                p.n_evals,
                secs(t_run.elapsed()),
            );
            match budget {
                Some(b) if t_run.elapsed() >= b => {
                    budget_hit = true;
                    println!("  wall-clock budget of {budget_s:.0} s reached: stopping");
                    Control::Stop
                }
                _ => Control::Continue,
            }
        })
        .expect("the MMA run");
    let t_run = t_run.elapsed();

    // The recorded design is the best feasible iterate (see the module
    // docs), falling back to the last one if none was feasible.
    let (best_iteration, best_design) = match &best {
        Some((worst, iter, x)) => {
            println!(
                "best feasible iterate: #{iter} at {:.2} dB (last iterate {:.2} dB)",
                db_of_sq(*worst),
                db_of_sq(probe(&state.progress).0)
            );
            (format!("{iter}"), x.clone())
        }
        None => {
            println!("no iterate had feasible manufacturability rows: recording the last one");
            (
                "\"none feasible: the last iterate was recorded\"".to_string(),
                state.x().to_vec(),
            )
        }
    };
    let theta: Vec<f64> = best_design[..n].to_vec();
    let n_gradients = obj.n_gradients();
    let n_evals = state.progress.n_evals;
    let n_failed = state.progress.n_failed_evals;
    let iters = state.progress.iter;
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let stop_reason = if budget_hit {
        format!("wall_clock_budget ({budget_s:.0} s); optimizer status {status:?}")
    } else {
        format!("{status:?}")
    };
    println!("stopped after {iters} iterations: {stop_reason}");

    // ------------------------------------------------- the final design
    // A fresh driver on the final design, so the recorded table is the
    // product of one assembly the record can be re-run against.
    let mut final_d = build(n_edge, &grid, order);
    let (cell, mesh, _) = final_d
        .assemble(&theta)
        .expect("the final design is a valid mesh");
    let vol_ratio = min_tet_volume_ratio(&final_d.parts().mesh, &mesh);
    drop(mesh);
    let wc = max_gamma_active(&grid, |w, t, p| {
        final_d
            .gamma_at(
                &cell,
                ScanPoint {
                    omega: w,
                    theta: t,
                    phi: p,
                },
            )
            .map_err(|e| e.message)
    })
    .expect("the final 50-point sweep");

    // Manufacturability at the final design (AC 2), sampled, not folded.
    let cons = final_d
        .param()
        .constraints_sampled(&theta)
        .expect("the sampled constraints");
    let violated = cons.is_violated();
    let max_violation = cons.max_violation();

    let improvement = BASELINE_WORST_DB - wc.worst_db;
    let verdict = if improvement < 1.0 { "kill" } else { "pass" };
    println!(
        "final worst case: {:.2} dB (baseline {BASELINE_WORST_DB:.2}, improvement {improvement:.2} dB) -> {verdict}",
        wc.worst_db
    );
    println!(
        "passive = {}, min_tet_volume_ratio = {vol_ratio:.4}, manufacturable = {}",
        wc.passive, !violated
    );
    println!(
        "cost: {iters} iterations, {n_evals} evaluations ({n_failed} failed), {n_gradients} adjoint passes, {:.1} s wall clock",
        secs(t_run)
    );

    // --------------------------------------------------------- record
    let backend = BackendInfo::of::<TestBackend>(&test_device());
    let e_plane = plane_table(&wc, &grid, 0);
    let h_plane = plane_table(&wc, &grid, 1);
    let worst_e = e_plane
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let worst_h = h_plane
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));

    let theta_toml: Vec<String> = theta.iter().map(|v| format!("{v:.6}")).collect();
    let history: Vec<String> = state
        .progress
        .history
        .iter()
        .map(|h| {
            format!(
                "  {{ iter = {}, t = {:.8}, t_db = {:.3}, max_violation = {:.3e}, step_norm = {:.3e}, n_evals = {} }},",
                h.iter,
                h.x[n],
                db_of_sq(h.x[n]),
                h.max_violation,
                h.step_norm,
                h.n_evals
            )
        })
        .collect();

    let mut toml = String::new();
    let (header_tag, description) = if grid_kind == "phase4" {
        (
            "(issue #1579, Epic #1252 Phase 4c)",
            "Epic #1252 Phase 4c child 2 (#1579): MMA epigraph min-max run of the Design A \
             element on the recorded Phase-4 grid, from the #1536 baseline at equal \
             footprint, with the #1578 lumped-feed adjoint and the #1535 manufacturability \
             constraints."
                .to_string(),
        )
    } else {
        (
            "for the #1580 CMA-ES comparison",
            "Issue #1580 (Epic #1252 Phase 4c child 3): the adjoint row of the MMA-vs-CMA-ES \
             comparison — the same #1579 run on the reduced comparison grid ([grid].source \
             below, validated in one evaluation against the recorded full-grid design), same \
             start theta0 = 0, same +-1 mm box, same #1535 manufacturability constraints and \
             #1578 lumped-feed adjoint."
                .to_string(),
        )
    };
    let _ = write!(
        toml,
        r#"# Design A adjoint min-max run {header_tag}.
# Written by `cargo run --release -j2 -p geode-core --example tcda_design_run`.
# Re-run and the regression pin: see README.md.

[meta]
description = "{description}"
backend = "{backend}"
float_dtype = "{dtype}"
generated_at_commit = "{head}"
driver = "crates/geode-core/tests/common/tcda_design.rs (#1578)"
baseline = "benchmarks/tcda_baseline (#1536)"

[design]
n_edge = {n_edge}
n_params = {n}
parameterization = "outline-only: 4*n_edge spline coefficients (right, left, top, bottom), millimetres"
superstrate = "fixed at the baseline eps_r = 2.0 (layers = []), so theta0 IS the recorded baseline"
bound_mm = {bound_mm}
z_ref = {Z_REF}
mm_per_unit = {mm_per_unit:.7}
mesh = "{n_tets} tets, {n_nodes} nodes (the #1536 baseline mesh, scaled)"

[grid]
omega_over_pi = [{grid_omega_list}]
theta_deg = [{grid_theta_list}]
phi_deg = [{grid_phi_list}]
n_points = {n_points}
source = "{grid_source}"

[cost]
# Measured on this host before the budget was fixed (the run always probes
# first; see the example's module docs).
build_s = {build_s:.1}
forward_pass_s = {fwd_s:.2}          # one assembly + {n_points} factorizations
adjoint_pass_s = {adj_s:.2}          # one point: assembly + factorization + transpose back-solve
projected_s_per_iteration = {per_iter:.1}
wall_clock_s = {wall_s:.1}
iterations = {iters}
evaluations = {n_evals}
failed_evaluations = {n_failed}
adjoint_passes = {n_gradients}       # ConstrainedEpigraph::n_gradients()
active_margin = {margin}

[run]
stop_reason = "{stop_reason_esc}"
best_iteration = {best_iteration}   # the recorded design is the best feasible iterate, not the last
max_iter_budget = {max_iter}
wall_clock_budget_s = {budget_s}
initial_worst_db = {init_db:.2}
final_worst_db = {final_db:.2}
final_worst_point = {{ {worst_pt} }}
worst_e_plane_db = {worst_e:.2}
worst_h_plane_db = {worst_h:.2}
passive = {passive}                  # all |Gamma| <= 1 + 1e-6
min_tet_volume_ratio = {vol_ratio:.6}   # > 0: no tet inverted at the final design
manufacturable = {manufacturable}    # ElementConstraints::is_violated() == false (sampled, #1535)
max_constraint_violation_mm = {max_violation:.3e}

# Per-point |Gamma| (dB) at the final design, rows omega ascending;
# columns theta ascending. Same layout as benchmarks/tcda_baseline.
table_e_plane_db = {e_table}
table_h_plane_db = {h_table}

# The final design vector, in the parameterization's own order
# (right, left, top, bottom edges, n_edge coefficients each), millimetres.
final_theta_mm = [{theta_list}]

[verdict]
baseline_worst_db = {BASELINE_WORST_DB:.2}
kill_floor_db = {KILL_FLOOR_DB:.2}
epic_target_db = {EPIC_TARGET_DB:.2}
improvement_db = {improvement:.2}
distance_to_epic_db = {to_epic:.2}
kill_criterion = "{verdict}"

[history]
# One row per MMA iteration (0 = the starting point).
iterations = [
{history}
]
"#,
        stop_reason_esc = esc(&stop_reason),
        best_iteration = best_iteration,
        backend = backend.name,
        dtype = backend.float_dtype,
        head = BUILD_REVISION,
        mm_per_unit = MM_PER_UNIT,
        n_tets = final_d.parts().mesh.n_tets(),
        n_nodes = final_d.parts().mesh.n_nodes(),
        n_points = grid.n_points(),
        grid_source = grid_source,
        grid_omega_list = grid
            .omegas
            .iter()
            .map(|&w| {
                let s = format!("{:.2}", w / PI);
                s.strip_suffix('0').unwrap_or(&s).to_string()
            })
            .collect::<Vec<_>>()
            .join(", "),
        grid_theta_list = grid
            .thetas
            .iter()
            .map(|t| format!("{:.0}", t.to_degrees()))
            .collect::<Vec<_>>()
            .join(", "),
        grid_phi_list = grid
            .phis
            .iter()
            .map(|p| format!("{:.0}", p.to_degrees()))
            .collect::<Vec<_>>()
            .join(", "),
        build_s = secs(t_build),
        fwd_s = secs(t_fwd),
        adj_s = secs(t_adj),
        per_iter = per_iter,
        wall_s = secs(t_run),
        margin = active_margin.map_or("\"exact (infinite)\"".to_string(), |m| format!("{m}")),
        budget_s = budget_s,
        init_db = db_of_sq(worst0),
        final_db = wc.worst_db,
        worst_pt = describe(&wc.worst_point),
        passive = wc.passive,
        manufacturable = !violated,
        e_table = toml_table(&e_plane),
        h_table = toml_table(&h_plane),
        theta_list = theta_toml.join(", "),
        to_epic = wc.worst_db - EPIC_TARGET_DB,
        history = history.join("\n"),
    );

    fs::create_dir_all(&out_dir).expect("the output directory");
    let path = out_dir.join("results.toml");
    fs::write(&path, toml).expect("writing results.toml");
    println!("wrote {}", path.display());
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcda_design::{InvocationLimits, Pause, SolveJournal, SolveKind};

    /// The smoke test's grid — the band-top scan angle in both planes, two
    /// points — with `n_edge = 1`: the smallest run that still has a
    /// probe, a start evaluation, trial evaluations and a final sweep.
    fn tiny(out_dir: PathBuf, max_iter: usize) -> Restartable {
        Restartable {
            n_edge: 1,
            grid_kind: "test".into(),
            grid: ScanGrid {
                omegas: vec![1.1 * PI],
                thetas: vec![60f64.to_radians()],
                phis: vec![0.0, PI / 2.0],
            },
            grid_source: "the two-point test grid of tcda_design_run".into(),
            order: ElementOrder::P1,
            start: Start::Baseline,
            max_iter,
            budget_s: 0.0,
            bound_mm: 1.0,
            active_margin: None,
            timing_only: false,
            stop_after_solves: None,
            out_dir,
        }
    }

    fn record_of(outcome: Outcome) -> PathBuf {
        match outcome {
            Outcome::Complete { record } => record,
            other => panic!("expected a complete run, got {other:?}"),
        }
    }

    /// The record without what may differ between two runs of the same
    /// options: measured times and this invocation's replay accounting.
    fn comparable(record: &Path) -> toml::Value {
        let text = fs::read_to_string(record).expect("the record");
        let mut doc: toml::Value = toml::from_str(&text).expect("the record is TOML");
        for key in [
            "build_s",
            "forward_pass_s",
            "adjoint_pass_s",
            "projected_s_per_iteration",
            "wall_clock_s",
            "solver_seconds_total",
        ] {
            doc["cost"].as_table_mut().unwrap().remove(key);
        }
        let optimize = doc["optimize"].as_table_mut().unwrap();
        for key in [
            "solver_seconds_total",
            "sessions_new_solves",
            "sessions_replayed_solves",
        ] {
            optimize.remove(key);
        }
        doc
    }

    /// Solve records in the journal: `F` and `A` lines, not the design
    /// lines that precede them.
    fn journal_lines(dir: &Path) -> usize {
        fs::read_to_string(dir.join(SOLVES_FILE))
            .map(|t| {
                t.lines()
                    .filter(|l| l.starts_with("F ") || l.starts_with("A "))
                    .count()
            })
            .unwrap_or(0)
    }

    /// The checkpoint's completed-iteration count, `None` without one.
    fn checkpoint_iteration(dir: &Path) -> Option<usize> {
        let text = fs::read_to_string(dir.join(CHECKPOINT_FILE)).ok()?;
        let v: serde_json::Value = serde_json::from_str(&text).ok()?;
        v["iteration"].as_u64().map(|i| i as usize)
    }

    /// **The #2006 equivalence.** A run stopped after every single solve —
    /// in the probe, in the start evaluation's adjoints, in trial
    /// evaluations of both iterations and wherever else a solve falls —
    /// resumes each time from the journal and the last checkpoint, and
    /// ends with the uninterrupted run's history, best feasible design,
    /// final grid values and logical counters. Only timings and the replay
    /// accounting may differ, so they are the only things not compared.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "direct solves are slow in debug; runs in release CI"
    )]
    fn a_run_stopped_after_every_solve_resumes_to_the_uninterrupted_result() {
        let full_dir = tempfile::tempdir().unwrap();
        let full = record_of(restartable_optimize(tiny(full_dir.path().to_path_buf(), 2)).unwrap());
        let reference = comparable(&full);

        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().to_path_buf();
        let mut invocations = 0usize;
        let mut from_a_completed_iteration = 0usize;
        let record = loop {
            invocations += 1;
            assert!(
                invocations < 80,
                "one solve per invocation does not finish the run"
            );
            if checkpoint_iteration(&out_dir).is_some_and(|i| i >= 1) {
                from_a_completed_iteration += 1;
            }
            let mut r = tiny(out_dir.clone(), 2);
            r.stop_after_solves = Some(1);
            match restartable_optimize(r).unwrap() {
                Outcome::Complete { record } => break record,
                Outcome::Paused {
                    reason,
                    new_solves,
                    replayed,
                } => {
                    assert_eq!(reason, Pause::StopAfter);
                    assert_eq!(new_solves, 1, "exactly one new solve per invocation");
                    eprintln!("invocation {invocations}: 1 new solve, {replayed} replayed");
                }
                other => panic!("unexpected outcome {other:?}"),
            }
        };
        assert!(
            invocations >= 6,
            "the run must have been stopped several times, including inside iterations"
        );
        assert!(
            from_a_completed_iteration >= 1,
            "an invocation must resume from a completed iteration's checkpoint: {}",
            from_a_completed_iteration
        );
        assert_eq!(
            journal_lines(&out_dir),
            reference["optimize"]["solves_total"].as_integer().unwrap() as usize,
            "every physical solve is one journal line"
        );
        assert_eq!(
            comparable(&record),
            reference,
            "the resumed run must end where the uninterrupted one did"
        );
    }

    #[test]
    fn checkpoint_requires_matching_identity_and_journal_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SOLVES_FILE);
        let identity = serde_json::json!({"source_revision": BUILD_REVISION, "start": [0]});
        fs::write(&path, b"first row\n").unwrap();
        let checkpoint = serde_json::json!({
            "format": RUN_FORMAT,
            "identity": identity,
            "journal_prefix": journal_prefix(dir.path(), None).unwrap(),
            "n_gradient_calls": 0,
        });
        fs::write(dir.path().join(CHECKPOINT_FILE), checkpoint.to_string()).unwrap();
        let other = serde_json::json!({"source_revision": BUILD_REVISION, "start": [1]});
        assert!(
            load_checkpoint(dir.path(), &other)
                .unwrap_err()
                .contains("identity")
        );
        for invalid in ["", "other row\n"] {
            fs::write(&path, invalid).unwrap();
            assert!(
                load_checkpoint(dir.path(), &identity)
                    .unwrap_err()
                    .contains("prefix")
            );
        }
        fs::write(&path, b"first row\nlater row\n").unwrap();
        assert!(load_checkpoint(dir.path(), &identity).unwrap().is_some());
    }

    #[test]
    fn a_partial_probe_requires_the_matching_journal_identity() {
        let dir = tempfile::tempdir().unwrap();
        let foreign = tempfile::tempdir().unwrap();
        let options = || {
            let mut r = tiny(dir.path().to_owned(), 1);
            r.timing_only = true;
            r.stop_after_solves = Some(0);
            r
        };
        assert!(matches!(
            restartable_optimize(options()).unwrap(),
            Outcome::Paused { .. }
        ));
        let path = dir.path().join(SOLVES_FILE);
        let identity: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.path().join(RUN_IDENTITY_FILE)).unwrap())
                .unwrap();
        let theta = [0.0; 4];
        let seed = |path: &Path, identity: &serde_json::Value| {
            let mut journal =
                SolveJournal::load(path, 1, 4, 2, identity, InvocationLimits::none()).unwrap();
            journal.record_forward(&theta, 0, c64::new(0.5, 0.0), 100.0);
            journal.record_forward(&theta, 1, c64::new(0.9, 0.0), 100.0);
        };
        seed(&path, &identity);
        let matching = fs::read_to_string(&path).unwrap();
        let foreign_path = foreign.path().join(SOLVES_FILE);
        let mut other = identity.clone();
        other["source_revision"] = serde_json::json!("another-revision");
        seed(&foreign_path, &other);
        let foreign_journal = fs::read_to_string(&foreign_path).unwrap();
        let rows = matching.split_once('\n').unwrap().1;
        // A copied journal, a legacy dimensions-only header, and a missing
        // header must all be rejected before the first checkpoint or replay.
        for invalid in [
            foreign_journal,
            format!("# geode-tcda-solve-journal 1 order=1 n_params=4 n_points=2\n{rows}"),
            rows.to_owned(),
        ] {
            fs::write(&path, &invalid).unwrap();
            let err = restartable_optimize(options()).unwrap_err();
            assert!(err.contains("run identity header"), "{err}");
            assert_eq!(fs::read_to_string(&path).unwrap(), invalid);
            assert!(!dir.path().join(CHECKPOINT_FILE).exists());
        }
        fs::write(&path, &matching).unwrap();
        // The cached forward pass fits the budget, but the missing adjoint
        // (reserved from the longest recorded solve) does not.
        let mut resume = options();
        resume.stop_after_solves = None;
        resume.budget_s = 60.0;
        assert!(matches!(
            restartable_optimize(resume).unwrap(),
            Outcome::Paused {
                reason: Pause::Budget,
                new_solves: 0,
                replayed: 2,
            }
        ));
        assert_eq!(fs::read_to_string(&path).unwrap(), matching);
    }

    /// A budget that is spent before the first solve pauses cleanly:
    /// identity written, nothing solved, no checkpoint, no partial record.
    /// The pause is not an MMA failure — the resumed run's failed-evaluation
    /// count is the uninterrupted run's, which the equivalence above pins
    /// at the same value — and a torn journal tail and a checkpoint write
    /// that never completed are both survived without losing a solve.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "direct solves are slow in debug; runs in release CI"
    )]
    fn a_spent_budget_pauses_cleanly_and_a_damaged_tail_is_survived() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().to_path_buf();

        let mut r = tiny(out_dir.clone(), 1);
        r.budget_s = 1e-3;
        let outcome = restartable_optimize(r).unwrap();
        match outcome {
            Outcome::Paused {
                reason: Pause::Budget,
                new_solves: 0,
                replayed: 0,
            } => {}
            other => panic!("a spent budget must pause before any solve, got {other:?}"),
        }
        assert!(
            out_dir.join(RUN_IDENTITY_FILE).exists(),
            "identity precedes the first solve"
        );
        assert!(
            !out_dir.join(CHECKPOINT_FILE).exists(),
            "nothing to checkpoint yet"
        );
        assert!(
            !out_dir.join("optimizer_p1.toml").exists(),
            "no partial result is published"
        );
        assert_eq!(journal_lines(&out_dir), 0);

        // One solve, then a torn journal tail, a leftover checkpoint
        // temporary and a corrupt line that is not the last one.
        let mut r = tiny(out_dir.clone(), 1);
        r.stop_after_solves = Some(1);
        match restartable_optimize(r).unwrap() {
            Outcome::Paused { new_solves: 1, .. } => {}
            other => panic!("expected a controlled stop, got {other:?}"),
        }
        {
            use std::io::Write as _;
            let mut j = fs::OpenOptions::new()
                .append(true)
                .open(out_dir.join(SOLVES_FILE))
                .unwrap();
            write!(j, "F 0 1 0.5 0.0 1").unwrap();
            fs::write(out_dir.join("checkpoint.json.tmp"), "{\"format\": \"tcda").unwrap();
        }
        let mut r = tiny(out_dir.clone(), 1);
        r.stop_after_solves = Some(1);
        match restartable_optimize(r).unwrap() {
            Outcome::Paused {
                new_solves: 1,
                replayed: 1,
                ..
            } => {}
            other => panic!("the torn tail is dropped and the first solve reused, got {other:?}"),
        }

        // A corrupt line in the middle of the journal is not a torn tail.
        let journal = fs::read_to_string(out_dir.join(SOLVES_FILE)).unwrap();
        let mut lines: Vec<String> = journal.lines().map(str::to_owned).collect();
        lines.insert(1, "F 99 0 0.0 0.0 1.0".to_owned());
        fs::write(out_dir.join(SOLVES_FILE), lines.join("\n") + "\n").unwrap();
        let err = restartable_optimize(tiny(out_dir.clone(), 1)).unwrap_err();
        assert!(
            err.contains("corrupt"),
            "a corrupt journal is refused: {err}"
        );

        // Back to the intact journal: the run completes with the first solve
        // still on record.
        fs::write(out_dir.join(SOLVES_FILE), journal).unwrap();
        let record = record_of(restartable_optimize(tiny(out_dir.clone(), 1)).unwrap());
        let doc: toml::Value =
            toml::from_str(&fs::read_to_string(&record).unwrap()).expect("the record is TOML");
        let total = doc["optimize"]["solves_total"].as_integer().unwrap() as usize;
        assert!(
            total >= 8,
            "probe, start and one trial evaluation at least: {total}"
        );
        assert_eq!(total, journal_lines(&out_dir), "one journal line per solve");
        assert!(
            out_dir.join(CHECKPOINT_FILE).exists() && !out_dir.join("checkpoint.json.tmp").exists(),
            "the checkpoint write that never completed left the complete one in use"
        );
        assert_eq!(
            doc["cost"]["failed_evaluations"].as_integer().unwrap(),
            0,
            "a budget pause is not a failed evaluation"
        );
    }

    /// An incompatible resume is refused — order, start vector, grid and
    /// optimization options are all part of the identity — and the refusal
    /// changes nothing: the original options still resume to a record.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "direct solves are slow in debug; runs in release CI"
    )]
    fn an_incompatible_resume_is_refused_and_the_state_survives() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().to_path_buf();
        let mut first = tiny(out_dir.clone(), 2);
        first.stop_after_solves = Some(2);
        match restartable_optimize(first).unwrap() {
            Outcome::Paused { new_solves: 2, .. } => {}
            other => panic!("expected a controlled stop, got {other:?}"),
        }
        let before = fs::read_to_string(out_dir.join(SOLVES_FILE)).unwrap();

        let refused = |r: Restartable, what: &str| {
            let err = restartable_optimize(r).unwrap_err();
            assert!(err.contains(what), "refusing {what:?}: {err}");
        };
        let mut r = tiny(out_dir.clone(), 2);
        r.order = ElementOrder::P2;
        refused(r, "run.order");
        let mut r = tiny(out_dir.clone(), 2);
        r.start = Start::Record {
            path: "elsewhere.toml".into(),
            theta: vec![0.1, 0.0, 0.0, 0.0],
        };
        refused(r, "run.start");
        let mut r = tiny(out_dir.clone(), 2);
        r.grid.thetas = vec![30f64.to_radians()];
        refused(r, "run.grid");
        let mut r = tiny(out_dir.clone(), 3);
        refused(r, "run.max_iter");
        let mut r = tiny(out_dir.clone(), 2);
        r.active_margin = Some(0.15);
        refused(r, "run.active_margin");
        let mut r = tiny(out_dir.clone(), 2);
        r.bound_mm = 0.5;
        refused(r, "run.bound_mm");

        assert_eq!(
            fs::read_to_string(out_dir.join(SOLVES_FILE)).unwrap(),
            before,
            "a refused resume solves nothing"
        );
        let record = record_of(restartable_optimize(tiny(out_dir.clone(), 2)).unwrap());
        assert!(record.exists());
    }

    /// The start vector a record offers is checked against the driver:
    /// parameter count, parameterization, units and box. No solve.
    #[test]
    fn a_start_record_is_checked_against_the_parameterization() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("record.toml");
        let write = |design: &str, theta: &str| {
            let text = format!("[design]\n{design}\n[run]\nfinal_theta_mm = [{theta}]\n");
            fs::write(&path, text).unwrap();
            path.display().to_string()
        };
        let good = "n_edge = 1\nn_params = 4\nparameterization = \"outline-only: 4*n_edge spline coefficients (right, left, top, bottom), millimetres\"\nmm_per_unit = 14.9896229\nz_ref = 0.15\nbound_mm = 1.0";
        assert_eq!(
            start_from_record(&write(good, "0.1, -0.2, 0.0, 0.3"), 1, 1.0).unwrap(),
            vec![0.1, -0.2, 0.0, 0.3]
        );
        let err = |design: &str, theta: &str| {
            start_from_record(&write(design, theta), 1, 1.0).unwrap_err()
        };
        assert!(
            err(&good.replace("n_params = 4", "n_params = 52"), "0, 0, 0, 0").contains("n_params")
        );
        assert!(err(&good.replace("n_edge = 1", "n_edge = 13"), "0, 0, 0, 0").contains("n_edge"));
        assert!(
            err(
                &good.replace("outline-only", "outline and superstrate"),
                "0, 0, 0, 0"
            )
            .contains("parameterization")
        );
        assert!(err(&good.replace("14.9896229", "1.0"), "0, 0, 0, 0").contains("mm_per_unit"));
        assert!(err(&good.replace("z_ref = 0.15", "z_ref = 0.5"), "0, 0, 0, 0").contains("z_ref"));
        assert!(
            err(&good.replace("right, left", "left, right"), "0, 0, 0, 0")
                .contains("parameterization")
        );
        assert!(err(&good.replace("14.9896229", "nan"), "0, 0, 0, 0").contains("mm_per_unit"));
        assert!(err(&good.replace("0.15", "nan"), "0, 0, 0, 0").contains("z_ref"));
        assert!(err(good, "0, 0, 0").contains("3 entries"));
        assert!(err(good, "0, 0, 0, 2.0").contains("outside"));
        let on_bound = write(good, "0, 0, 0, 1.0");
        assert!(start_from_record(&on_bound, 1, 1.0).is_ok());
        assert!(
            start_from_record(&on_bound, 1, 0.9999999995)
                .unwrap_err()
                .contains("outside")
        );
        assert!(err(good, "0, 0, 0, nan").contains("finite"));
    }

    /// A restartable run writes journals and checkpoints, so its directory
    /// is its own: never the default, never under `benchmarks/`, never one
    /// that already holds a record. No solve.
    #[test]
    fn a_restartable_run_needs_a_dedicated_directory() {
        let err = |dir: &Path| lock_dedicated_dir(dir).unwrap_err();
        assert!(err(Path::new("benchmarks/tcda_design")).contains("dedicated"));
        assert!(err(Path::new(".")).contains("dedicated"));
        let scratch = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks")
            .canonicalize()
            .unwrap()
            .join("scratch/run");
        assert!(err(&scratch).contains("under benchmarks/"));
        let dir = tempfile::tempdir().unwrap();
        let lock = lock_dedicated_dir(dir.path()).unwrap();
        assert!(err(dir.path()).contains("locking"));
        assert!(!dir.path().join(RUN_IDENTITY_FILE).exists());
        drop(lock);
        fs::write(dir.path().join("results.toml"), "").unwrap();
        assert!(err(dir.path()).contains("results.toml"));
    }

    #[test]
    fn invalid_numeric_options_leave_no_run_state() {
        let dir = tempfile::tempdir().unwrap();
        for value in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            let mut r = tiny(dir.path().join("run"), 1);
            r.bound_mm = value;
            assert!(restartable_optimize(r).unwrap_err().contains("BOUND_MM"));
        }
        for value in [f64::NAN, -1.0, f64::NEG_INFINITY] {
            let mut r = tiny(dir.path().join("run"), 1);
            r.active_margin = Some(value);
            assert!(
                restartable_optimize(r)
                    .unwrap_err()
                    .contains("ACTIVE_MARGIN")
            );
        }
        for value in [f64::NAN, -1.0, f64::INFINITY, f64::MAX] {
            let mut r = tiny(dir.path().join("run"), 1);
            r.budget_s = value;
            assert!(restartable_optimize(r).unwrap_err().contains("BUDGET_S"));
        }
        assert!(!dir.path().join("run").exists());
    }

    /// The saved design must assemble at exactly the geometry evaluated by
    /// the optimizer, even when rounding one coefficient would invert a tet.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "direct solves are slow in debug; runs in release CI"
    )]
    fn near_inverted_design_round_trips_through_optimizer_and_forward_records() {
        let dir = tempfile::tempdir().unwrap();
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/tcda_design/results.toml");
        let source = source.to_str().unwrap();
        let mut theta = start_from_record(source, 13, 1.0).unwrap();
        theta[5] = -0.4040001984147668;
        let mut r = tiny(dir.path().join("optimize"), 0);
        r.n_edge = 13;
        r.start = Start::Record {
            path: source.to_string(),
            theta: theta.clone(),
        };
        let d = build(r.n_edge, &r.grid, r.order);
        let ratio = d.min_vol_ratio(&theta).unwrap();
        assert!(ratio > 0.0 && ratio < 1e-8, "ratio = {ratio:e}");
        let mut rounded = theta.clone();
        rounded[5] = -0.404000;
        assert!(d.min_vol_ratio(&rounded).unwrap() < 0.0);
        drop(d);

        let record = record_of(restartable_optimize(r).unwrap());
        let doc = read_record(record.to_str().unwrap());
        assert_eq!(float_list(&doc, &["optimize", "start_theta_mm"]), theta);
        assert_eq!(float_list(&doc, &["run", "final_theta_mm"]), theta);
        assert_eq!(num(&doc["run"], "min_tet_volume_ratio"), ratio);

        let out = dir.path().join("forward");
        fs::create_dir(&out).unwrap();
        forward_resolve(record.to_str().unwrap(), ElementOrder::P1, &out);
        let doc = read_record(out.join("results_p1.toml").to_str().unwrap());
        assert_eq!(float_list(&doc, &["run", "final_theta_mm"]), theta);
        assert_eq!(num(&doc["run"], "min_tet_volume_ratio"), ratio);
    }

    #[test]
    fn forwarding_a_record_reports_its_source_order() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.toml");
        let record = source.to_str().unwrap();
        for (declared_order, expected_order) in [("", 1), ("order = 2", 2)] {
            fs::write(
                &source,
                format!(
                    r#"[design]
n_edge = 1
bound_mm = 1.0
{declared_order}
[grid]
omega_over_pi = [1.1]
theta_deg = [60]
phi_deg = [0, 90]
n_points = 2
source = "test grid"
[run]
final_theta_mm = [0.0, 0.0, 0.0, 0.0]
final_worst_db = -6.0
final_worst_point = {{ omega_over_pi = 1.1, theta_deg = 60, phi_deg = 90 }}
table_e_plane_db = [[-10.0]]
table_h_plane_db = [[-6.0]]
"#
                ),
            )
            .unwrap();
            let out = dir.path().join(format!("from_p{expected_order}"));
            fs::create_dir(&out).unwrap();
            let grid = grid_of(&read_record(record));
            let mut journal = Journal::load(&out, record, 1, &[0.0; 4], &grid);
            for (k, point) in grid_points(&grid).into_iter().enumerate() {
                journal.push(k, point, c64::new(0.5, 0.0), 1.0);
            }
            drop(journal);
            forward_resolve(record, ElementOrder::P1, &out);
            let doc = read_record(out.join("results_p1.toml").to_str().unwrap());
            assert_eq!(
                doc["meta"]["source_order"].as_integer(),
                Some(expected_order)
            );
            let reference_key = format!("p{expected_order}_worst_db");
            assert_eq!(doc["shift"][&reference_key].as_float(), Some(-6.0));
            let other_key = format!("p{}_worst_db", 3 - expected_order);
            assert!(doc["shift"].get(&other_key).is_none());
        }
    }

    #[test]
    fn an_unterminated_parseable_journal_row_is_never_committed() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SOLVES_FILE);
        let theta = [0.0; 4];
        let identity = serde_json::json!({"test": "torn row"});
        let mut journal =
            SolveJournal::load(&path, 1, 4, 2, &identity, InvocationLimits::none()).unwrap();
        journal.record_forward(&theta, 0, c64::new(0.5, 0.0), 2.0);
        drop(journal);
        let intact = fs::read(&path).unwrap();

        // Each is a valid numeric prefix of a longer, interrupted record.
        for truncated in ["D 1 0 0 0 1", "F 0 1 0.9 0 1", "A 0 1 0 0 0 0 1"] {
            let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
            write!(file, "{truncated}").unwrap();
            drop(file);
            let mut journal =
                SolveJournal::load(&path, 1, 4, 2, &identity, InvocationLimits::none()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), intact);
            assert_eq!(journal.forward(&theta, 0), Some(c64::new(0.5, 0.0)));
            assert!(journal.forward(&theta, 1).is_none());
            assert!(journal.adjoint(&theta, 1).is_none());
            journal.record_adjoint(&theta, 1, &[0.0; 4], 197.147);
            assert_eq!(
                journal.design_solves(&theta, SolveKind::Adjoint),
                (1, 197.147)
            );
            drop(journal);
            fs::write(&path, &intact).unwrap();
        }
    }

    #[test]
    fn a_cached_probe_uses_only_the_worst_point_adjoint_time() {
        let dir = tempfile::tempdir().unwrap();
        let options = || {
            let mut r = tiny(dir.path().to_owned(), 1);
            r.timing_only = true;
            r
        };
        let mut r = options();
        r.stop_after_solves = Some(0);
        assert!(matches!(
            restartable_optimize(r).unwrap(),
            Outcome::Paused { .. }
        ));
        let theta = [0.0; 4];
        let path = dir.path().join(SOLVES_FILE);
        let identity =
            serde_json::from_str(&fs::read_to_string(dir.path().join(RUN_IDENTITY_FILE)).unwrap())
                .unwrap();
        let mut j =
            SolveJournal::load(&path, 1, 4, 2, &identity, InvocationLimits::none()).unwrap();
        for (k, value) in [0.1, 0.9].into_iter().enumerate() {
            j.record_forward(&theta, k, c64::new(value, 0.0), 1.0);
            j.record_adjoint(&theta, k, &[0.0; 4], [33.0, 7.0][k]);
        }
        drop(j);
        let mut r = options();
        r.budget_s = 10.0;
        match restartable_optimize(r).unwrap() {
            Outcome::TimingOnly {
                new_solves,
                replayed,
                forward_solver_s,
                adjoint_solver_s,
            } => {
                assert_eq!((new_solves, replayed), (0, 3));
                assert_eq!((forward_solver_s, adjoint_solver_s), (2.0, 7.0));
            }
            other => panic!("expected a replay of the cached probe, got {other:?}"),
        }
    }

    /// The journal round-trips exactly, keys a design by its bits, and
    /// folds `-0.0` into `0.0`; a replay counts as one and solves nothing.
    #[test]
    fn the_journal_round_trips_exactly_and_replays_by_design_bits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SOLVES_FILE);
        let theta = vec![0.1, 0.0, 1e-9, 3.0];
        let grad = vec![-1.5e-7, 0.0, 2.25, -4.0];
        let gamma = c64::new(0.123456789012345, -0.9876543210987);
        let identity = serde_json::json!({"test": "round trip"});
        {
            let mut j =
                SolveJournal::load(&path, 1, 4, 2, &identity, InvocationLimits::none()).unwrap();
            assert!(j.forward_values(&theta).is_none());
            j.record_forward(&theta, 1, gamma, 4.5);
            j.record_adjoint(&theta, 0, &grad, 5.25);
            assert_eq!(j.n_new, 2);
            assert_eq!(j.n_new_adjoint, 1);
        }
        let mut j =
            SolveJournal::load(&path, 1, 4, 2, &identity, InvocationLimits::none()).unwrap();
        assert_eq!(j.forward(&theta, 1), Some(gamma));
        assert_eq!(j.adjoint(&theta, 0), Some(grad.as_slice()));
        assert!(
            j.forward(&theta, 0).is_none(),
            "point 0 was not solved forward"
        );
        assert!(j.forward_values(&theta).is_none());
        let mut minus_zero = theta.clone();
        minus_zero[1] = -0.0;
        j.record_forward(&minus_zero, 0, c64::new(1.0, 0.0), 1.0);
        assert!(
            j.forward_values(&theta).is_some(),
            "-0.0 and 0.0 are one design"
        );
        assert_eq!(j.design_solves(&theta, SolveKind::Forward), (2, 5.5));
        assert_eq!(j.design_solves(&theta, SolveKind::Adjoint), (1, 5.25));
        assert!(SolveJournal::load(&path, 2, 4, 2, &identity, InvocationLimits::none()).is_err());
        assert!(SolveJournal::load(&path, 1, 52, 2, &identity, InvocationLimits::none()).is_err());
    }
}
