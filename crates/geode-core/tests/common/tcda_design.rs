//! **Design A min-max driver** (Epic #1252 Phase 4c, issue #1578): the
//! piece that joins the two merged prerequisites of #1537 so an MMA run
//! can be posed at all.
//!
//! Pulled in with `#[path = "common/tcda_design.rs"] mod tcda_design;`, and
//! needs `common/periodic_fixtures.rs` (as `fixtures`) and
//! `common/tcda_baseline.rs` (as `tcda_baseline`) in scope of the
//! including test binary. #1579 (the design run) and #1580 (the CMA-ES
//! comparison) include it the same way.
//!
//! # What it joins
//!
//! * The **baseline** of #1536 is a lumped delta-gap element in the repo's
//!   normalized units (`λ₀ = 2` at `ω₀ = π`, pitch 0.9), and its recorded
//!   worst case (−3.50 dB) and the Phase-4 kill criterion are defined on
//!   `Γ = (Z − z_ref)/(Z + z_ref)` with `Z = edge_scan_impedance`.
//! * The **parameterization** of #1535 (`FloquetElementParam`) is in
//!   millimetres: its `MIN_TRACE_MM = MIN_GAP_MM = 0.15` compare against
//!   the same lengths the outline columns are built from.
//! * The **adjoint** of #1578 (`floquet_edge_gamma_vjp`) differentiates
//!   exactly the baseline's figure of merit.
//!
//! The join is by **scale, not by changing either**: the baseline mesh is
//! built with every length multiplied by [`MM_PER_UNIT`] and the solve runs
//! at `ω/MM_PER_UNIT` (`tcda_baseline::build_cell_scaled`). The scan
//! impedance is exactly scale-invariant in this unit system, so the
//! recorded numbers reproduce (asserted by
//! `tcda_design::baseline_reproduces_at_zero_displacement`). Without the
//! scale the limits would be nonsense: in normalized units the baseline's
//! coupling gap is `0.9 − 2·0.39 = 0.12`, already below a "0.15" read as a
//! normalized length.
//!
//! [`MM_PER_UNIT`] is pinned by **one** choice: the frequency at which the
//! `STANDARD_STACK` permittivities are quoted, 10 GHz. `λ₀ = 2` normalized
//! units must then be `c/10 GHz = 29.9792458 mm`, so one normalized unit is
//! 14.9896229 mm and the element is a 13.49 mm cell — a plausible X-band
//! TCDA pitch (0.45 λ₀). Any documented value works; this one makes the
//! laminate table apply at face value.
//!
//! # The driver
//!
//! [`TcdaDesign`] is the `MinMaxPoints` implementation: `values` is one
//! assembly plus one factorization per grid point, `gradient` is one
//! `floquet_edge_gamma_vjp` (one factorization, one transpose back-solve)
//! for the point asked for. The design vector is `FloquetElementParam`'s:
//! `θ = [ε′ per layer | right | left | top | bottom]`, and the adjoint
//! returns its gradient in exactly that order (the material block comes
//! first in both). [`ParamSpec`] groups the parameterization knobs;
//! `ParamSpec::default()` is the no-material-layer shape the reproduction
//! and smoke runs use.
//!
//! [`ConstrainedEpigraph`] stacks the #1535 trace / gap / stack rows under
//! the epigraph's worst-case rows, so MMA sees the manufacturability
//! constraints and the min-max constraints as one problem.
//!
//! # Honesty clause
//!
//! `values` returns an `EvalError`, not a number, when the morphed mesh has
//! an inverted tet (`min_tet_volume_ratio ≤ 0`): a solve on an inverted
//! mesh is meaningless, and MMA backs the step off instead of optimizing a
//! fiction (the #589 rule).
//!
//! # The solve journal (issue #2006)
//!
//! A p=2 factorization of this mesh is minutes, so an MMA run at p=2
//! outlasts any session that starts it. [`SolveJournal`] makes every solve
//! boundary durable: attached to a [`TcdaDesign`] with
//! [`TcdaDesign::set_journal`], it answers `values` and `gradient` from what
//! it already holds — keyed by the exact design vector and the point index —
//! and appends each new solve to `solves.journal` as soon as it completes.
//! A design whose every forward point is journaled is not assembled at all.
//! It also carries the invocation's limits ([`InvocationLimits`]): at every
//! point boundary it pauses ([`Pause`]) with an [`EvalError`] when the
//! wall-clock budget cannot fit one more solve, which MMA sees as a failed
//! trial in memory only — the run's durable state is the journal and the
//! driver's per-iteration checkpoint, never that memory.
#![allow(dead_code)] // each test binary uses a subset

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use faer::c64;

use geode_core::driven::floquet::FloquetCell;
use geode_core::driven::floquet_sensitivity::{
    FloquetDesign, FloquetGeometry, FloquetSensitivityOptions, floquet_edge_gamma_vjp,
};
use geode_core::elements::ElementOrder;
use geode_core::mesh::TetMesh;
use geode_core::shape::floquet_element::{
    ElementGeometry, FloquetElementParam, StackLayer, StandardMaterial,
};
use geode_core::shape::min_tet_volume_ratio;
use geode_optimize::{Epigraph, EvalError, Evaluation, MinMaxPoints, Objective};

use super::tcda_baseline::{BaselineParams, BaselineParts, ScanGrid, build_parts_ordered};

/// Speed of light in mm/ns, i.e. mm · GHz.
const C_MM_GHZ: f64 = 299.792_458;
/// The frequency the `STANDARD_STACK` permittivities are quoted at (GHz).
pub const STACK_FREQ_GHZ: f64 = 10.0;
/// Millimetres per normalized unit: `λ₀ = 2` units is `c/f` at
/// [`STACK_FREQ_GHZ`] (module docs). About 14.99 mm, a 13.49 mm cell.
pub const MM_PER_UNIT: f64 = C_MM_GHZ / STACK_FREQ_GHZ / 2.0;

/// One `(ω, θ, φ)` point of the driver's grid. `omega` is **normalized**
/// (`ω₀ = π`); the driver converts it with the build scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanPoint {
    pub omega: f64,
    pub theta: f64,
    pub phi: f64,
}

/// The points of `grid` in the order `tcda_baseline::max_gamma_active`
/// walks them (`ω` outer, `φ` fastest), so a driver index and a `WorstCase`
/// index name the same point.
pub fn grid_points(grid: &ScanGrid) -> Vec<ScanPoint> {
    let mut out = Vec::with_capacity(grid.n_points());
    for &omega in &grid.omegas {
        for &theta in &grid.thetas {
            for &phi in &grid.phis {
                out.push(ScanPoint { omega, theta, phi });
            }
        }
    }
    out
}

// ------------------------------------------------------ the solve journal

/// The journal's file name inside a run directory.
pub const SOLVE_JOURNAL_FILE: &str = "solves.journal";

/// Seconds a point-boundary check keeps free for the checkpoint write that
/// ends an iteration. One solve may overrun the budget (the soft limit), but
/// the iteration it completed is still written.
pub const PERSIST_MARGIN_S: f64 = 5.0;

/// Why an invocation of a restartable run stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pause {
    /// The wall-clock budget cannot fit one more solve and a checkpoint.
    Budget,
    /// [`InvocationLimits::stop_after_solves`] asked for a controlled stop.
    StopAfter,
}

impl fmt::Display for Pause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Pause::Budget => "wall-clock budget",
            Pause::StopAfter => "controlled stop after a point",
        })
    }
}

/// What one invocation of a restartable run may spend. The budget covers the
/// whole invocation — probe, initialization, MMA iterations and the final
/// sweep — and is checked at every point boundary.
#[derive(Debug, Clone, Copy)]
pub struct InvocationLimits {
    /// When the invocation started.
    pub started: Instant,
    /// Wall-clock budget in seconds (`None`: none).
    pub budget_s: Option<f64>,
    /// Pause after this many new solves in this invocation (`None`: never).
    /// A controlled stop for tests and diagnostics: the budget's path
    /// without a clock.
    pub stop_after_solves: Option<usize>,
}

impl InvocationLimits {
    /// No budget, no controlled stop.
    #[must_use]
    pub fn none() -> Self {
        Self {
            started: Instant::now(),
            budget_s: None,
            stop_after_solves: None,
        }
    }
}

/// Which pass a journaled solve belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolveKind {
    /// One `Γ_active(ω_k, θ_k, φ_k)` at a design.
    Forward,
    /// One `floquet_edge_gamma_vjp` at a design and point.
    Adjoint,
}

/// A journaled solve.
#[derive(Debug, Clone)]
pub struct RecordedSolve {
    /// `Γ_active` of a forward solve.
    pub gamma: Option<c64>,
    /// `∇ₓ |Γ_active|²` of an adjoint solve, in the parameterization's order.
    pub grad: Option<Vec<f64>>,
    /// How long the solve took, seconds.
    pub seconds: f64,
}

/// Every solve of a restartable run, appended as it completes and replayed
/// on resume (module docs).
///
/// The file is one record per line, floats in Rust's round-trip form, so a
/// torn last line is dropped and everything before it is kept:
///
/// ```text
/// # geode-tcda-solve-journal 1 order=1 n_params=4 n_points=2
/// D 0 0.0 0.0 0.0 0.0                      # design vector, journal id 0
/// F 0 0 -0.123 0.456 4.5                   # forward: id, point k, Γ, seconds
/// A 0 1 0.1 -0.2 0.3 0.4 5.1               # adjoint: id, k, ∂a_k/∂θ, seconds
/// ```
///
/// A design is keyed by its exact bit pattern, so a replayed MMA trial —
/// the same checkpoint, the same dual solve — hits, and a miss only costs a
/// solve. Nothing is journaled for a design that fails to assemble or
/// solve: that evaluation fails the same way again on resume.
pub struct SolveJournal {
    file: fs::File,
    path: PathBuf,
    order: u8,
    n_params: usize,
    n_points: usize,
    /// The design vectors by journal id.
    designs: Vec<Vec<f64>>,
    /// Exact design bits → journal id.
    ids: HashMap<Vec<u64>, usize>,
    /// `(design id, kind, point)` → the solve.
    solves: HashMap<(usize, SolveKind, usize), RecordedSolve>,
    started: Instant,
    deadline: Option<Instant>,
    /// The longest solve on record: what one more point is expected to cost.
    reserve_s: f64,
    stop_after_solves: Option<usize>,
    /// Solves performed in this invocation.
    pub n_new: usize,
    /// Adjoint solves performed in this invocation.
    pub n_new_adjoint: usize,
    /// Journaled solves replayed in this invocation.
    pub n_replayed: usize,
    /// Adjoint solves replayed in this invocation.
    pub n_replayed_adjoint: usize,
    /// Set once an invocation is to stop; no further solve runs.
    pub paused: Option<Pause>,
}

fn write_exact(v: f64) -> String {
    format!("{v:?}")
}

/// The journal key of a design vector: its bits, with `-0.0` folded into
/// `0.0` so the two spellings of "no displacement" are one design.
fn design_key(theta: &[f64]) -> Vec<u64> {
    theta.iter().map(|v| (*v + 0.0).to_bits()).collect()
}

fn parse_f64(s: &str, what: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|e| format!("{what} {s:?} is not a float: {e}"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{what} {s:?} is not finite"))
    }
}

fn open_append(path: &Path) -> Result<fs::File, String> {
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("opening {}: {e}", path.display()))
}

fn usize_field(f: &[&str], i: usize) -> Result<usize, String> {
    f.get(i)
        .ok_or_else(|| format!("record has {} fields, expected at least {}", f.len(), i + 1))?
        .parse::<usize>()
        .map_err(|e| format!("field {i} is not an index: {e}"))
}

impl SolveJournal {
    /// The pause as the evaluation error MMA backs off from. It is never
    /// journaled or checkpointed: the run resumes from its durable state.
    fn pause_error(pause: Pause) -> EvalError {
        EvalError::new(format!("paused before the solve: {pause}"))
    }

    /// Opens the journal at `path`, loading what is there, for a run with
    /// `n_params` design variables, `n_points` grid points at element order
    /// `order`, under `limits`.
    ///
    /// # Errors
    ///
    /// The file is for another `order`, `n_params` or `n_points`, a line
    /// other than a torn last one is malformed, or it cannot be opened.
    pub fn load(
        path: &Path,
        order: u8,
        n_params: usize,
        n_points: usize,
        limits: InvocationLimits,
    ) -> Result<Self, String> {
        let mut journal = Self {
            file: open_append(path)?,
            path: path.to_path_buf(),
            order,
            n_params,
            n_points,
            designs: Vec::new(),
            ids: HashMap::new(),
            solves: HashMap::new(),
            started: limits.started,
            deadline: limits
                .budget_s
                .filter(|b| *b > 0.0)
                .map(|b| limits.started + Duration::from_secs_f64(b)),
            reserve_s: 0.0,
            stop_after_solves: limits.stop_after_solves,
            n_new: 0,
            n_new_adjoint: 0,
            n_replayed: 0,
            n_replayed_adjoint: 0,
            paused: None,
        };
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("reading {}: {e}", path.display())),
        };
        let lines: Vec<&str> = text.lines().collect();
        // Byte offset just past the last intact record. An append is one
        // `write`, so a kill can only lose the file's tail; that tail is
        // cut off here, before anything is appended after it, or it would
        // come back as a corrupt line in the middle of the file.
        let mut intact_end = 0usize;
        let mut offset = 0usize;
        for (i, line) in lines.iter().enumerate() {
            let next = offset + line.len() + 1;
            match journal.apply_line(line) {
                Ok(()) => intact_end = next.min(text.len()),
                Err(e) if i + 1 == lines.len() => {
                    eprintln!(
                        "journal: dropping a torn last line ({}); the solve it held is redone",
                        e
                    );
                }
                Err(e) => {
                    return Err(format!(
                        "{} is corrupt at line {}: {e}; it cannot be resumed",
                        path.display(),
                        i + 1
                    ));
                }
            }
            offset = next;
        }
        if intact_end < text.len() {
            journal
                .file
                .set_len(intact_end as u64)
                .and_then(|()| journal.file.sync_all())
                .map_err(|e| format!("truncating {}: {e}", path.display()))?;
        } else if !text.is_empty() && !text.ends_with('\n') {
            // Intact, but its newline was lost: keep the next append off it.
            journal.write_line("\n".to_string())?;
        }
        if lines.is_empty() {
            journal.write_line(format!(
                "# geode-tcda-solve-journal 1 order={order} n_params={n_params} n_points={n_points}\n"
            ))?;
        }
        Ok(journal)
    }

    fn apply_line(&mut self, line: &str) -> Result<(), String> {
        let f: Vec<&str> = line.split_whitespace().collect();
        let Some(tag) = f.first().copied() else {
            return Ok(());
        };
        if tag == "#" {
            let get = |key: &str| -> Result<usize, String> {
                let prefix = format!("{key}=");
                f.iter()
                    .find_map(|t| t.strip_prefix(&prefix))
                    .ok_or_else(|| format!("the header has no {key}"))?
                    .parse::<usize>()
                    .map_err(|e| format!("{key}: {e}"))
            };
            let (o, n, k) = (get("order")?, get("n_params")?, get("n_points")?);
            let want = (self.order as usize, self.n_params, self.n_points);
            return if (o, n, k) == want {
                Ok(())
            } else {
                Err(format!(
                    "the journal is for order {o}, n_params {n}, n_points {k}; this run is order {}, \
                     n_params {}, n_points {}",
                    self.order, self.n_params, self.n_points
                ))
            };
        }
        let id = usize_field(&f, 1)?;
        let k = usize_field(&f, 2).ok();
        match tag {
            "D" => {
                if id != self.designs.len() {
                    return Err(format!(
                        "design id {id} out of order, expected {}",
                        self.designs.len()
                    ));
                }
                let theta = f[2..]
                    .iter()
                    .map(|s| parse_f64(s, "design entry"))
                    .collect::<Result<Vec<_>, _>>()?;
                if theta.len() != self.n_params {
                    return Err(format!(
                        "design {id} has {} entries, the run has {}",
                        theta.len(),
                        self.n_params
                    ));
                }
                self.ids.insert(design_key(&theta), id);
                self.designs.push(theta);
            }
            "F" => {
                let k = k.ok_or("a forward record has no point index")?;
                self.check_target(id, k)?;
                if f.len() != 6 {
                    return Err(format!(
                        "a forward record has {} fields, expected 6",
                        f.len()
                    ));
                }
                let gamma = c64::new(parse_f64(f[3], "Γ.re")?, parse_f64(f[4], "Γ.im")?);
                let seconds = parse_f64(f[5], "seconds")?;
                self.solves.insert(
                    (id, SolveKind::Forward, k),
                    RecordedSolve {
                        gamma: Some(gamma),
                        grad: None,
                        seconds,
                    },
                );
                self.reserve_s = self.reserve_s.max(seconds);
            }
            "A" => {
                let k = k.ok_or("an adjoint record has no point index")?;
                self.check_target(id, k)?;
                if f.len() != self.n_params + 4 {
                    return Err(format!(
                        "an adjoint record has {} fields, expected {}",
                        f.len(),
                        self.n_params + 4
                    ));
                }
                let grad = f[3..3 + self.n_params]
                    .iter()
                    .map(|s| parse_f64(s, "gradient entry"))
                    .collect::<Result<Vec<_>, _>>()?;
                let seconds = parse_f64(f[3 + self.n_params], "seconds")?;
                self.solves.insert(
                    (id, SolveKind::Adjoint, k),
                    RecordedSolve {
                        gamma: None,
                        grad: Some(grad),
                        seconds,
                    },
                );
                self.reserve_s = self.reserve_s.max(seconds);
            }
            other => return Err(format!("unknown record {other:?}")),
        }
        Ok(())
    }

    fn check_target(&self, id: usize, k: usize) -> Result<(), String> {
        if id >= self.designs.len() {
            return Err(format!("solve names design {id}, which is not journaled"));
        }
        if k >= self.n_points {
            return Err(format!(
                "grid point {k} is off the {}-point grid",
                self.n_points
            ));
        }
        Ok(())
    }

    fn write_line(&mut self, line: String) -> Result<(), String> {
        self.file
            .write_all(line.as_bytes())
            .and_then(|()| self.file.sync_all())
            .map_err(|e| format!("appending to {}: {e}", self.path.display()))
    }

    /// The journal id of `theta`, appending the design if it is new.
    fn design_id(&mut self, theta: &[f64]) -> usize {
        let key = design_key(theta);
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }
        let id = self.designs.len();
        let list = theta
            .iter()
            .map(|v| write_exact(*v + 0.0))
            .collect::<Vec<_>>()
            .join(" ");
        self.write_line(format!("D {id} {list}\n"))
            .expect("the journal is writable");
        self.ids.insert(key, id);
        self.designs.push(theta.iter().map(|v| *v + 0.0).collect());
        id
    }

    /// Checked at every point boundary. Pauses when the invocation must
    /// stop: already paused, at the controlled stop, or when the budget
    /// cannot fit one more solve of the length seen so far plus the
    /// checkpoint margin. The limit is soft by design: before the first
    /// solve nothing is known about its length, so that one always runs.
    ///
    /// # Errors
    ///
    /// [`EvalError`] once the invocation is to stop.
    fn boundary(&mut self, needs_solve: bool) -> Result<(), EvalError> {
        if let Some(p) = self.paused {
            return Err(Self::pause_error(p));
        }
        if self.stop_after_solves.is_some_and(|n| self.n_new >= n) {
            self.paused = Some(Pause::StopAfter);
            return Err(Self::pause_error(Pause::StopAfter));
        }
        let need = if needs_solve {
            Duration::from_secs_f64(self.reserve_s + PERSIST_MARGIN_S)
        } else {
            Duration::ZERO
        };
        if let Some(deadline) = self.deadline
            && Instant::now() + need >= deadline
        {
            self.paused = Some(Pause::Budget);
            return Err(Self::pause_error(Pause::Budget));
        }
        Ok(())
    }

    /// The journaled `Γ_active` of forward point `k` at `theta`, if any.
    #[must_use]
    pub fn forward(&self, theta: &[f64], k: usize) -> Option<c64> {
        let id = *self.ids.get(&design_key(theta))?;
        self.solves.get(&(id, SolveKind::Forward, k))?.gamma
    }

    /// `|Γ_active|²` of every point at `theta` once all of them are
    /// journaled, else `None`.
    #[must_use]
    pub fn forward_values(&self, theta: &[f64]) -> Option<Vec<f64>> {
        let id = *self.ids.get(&design_key(theta))?;
        (0..self.n_points)
            .map(|k| {
                self.solves
                    .get(&(id, SolveKind::Forward, k))?
                    .gamma
                    .map(|g| g.norm_sqr())
            })
            .collect()
    }

    /// The journaled `∇ₓ |Γ_active|²` of point `k` at `theta`, if any.
    #[must_use]
    pub fn adjoint(&self, theta: &[f64], k: usize) -> Option<&[f64]> {
        let id = *self.ids.get(&design_key(theta))?;
        self.solves
            .get(&(id, SolveKind::Adjoint, k))?
            .grad
            .as_deref()
    }

    pub fn count_replays(&mut self, kind: SolveKind, n: usize) {
        for _ in 0..n {
            match kind {
                SolveKind::Forward => self.n_replayed += 1,
                SolveKind::Adjoint => {
                    self.n_replayed += 1;
                    self.n_replayed_adjoint += 1;
                }
            }
        }
    }

    /// Records forward point `k` at `theta`: `Γ_active`, which took
    /// `seconds`. Appended and flushed before the caller goes on.
    pub fn record_forward(&mut self, theta: &[f64], k: usize, gamma: c64, seconds: f64) {
        let id = self.design_id(theta);
        self.write_line(format!(
            "F {id} {k} {} {} {seconds:.3}\n",
            write_exact(gamma.re),
            write_exact(gamma.im)
        ))
        .expect("the journal is writable");
        self.solves.insert(
            (id, SolveKind::Forward, k),
            RecordedSolve {
                gamma: Some(gamma),
                grad: None,
                seconds,
            },
        );
        self.reserve_s = self.reserve_s.max(seconds);
        self.n_new += 1;
    }

    /// Records the adjoint of point `k` at `theta`: its gradient, which
    /// took `seconds`. Appended and flushed before the caller goes on.
    pub fn record_adjoint(&mut self, theta: &[f64], k: usize, grad: &[f64], seconds: f64) {
        let id = self.design_id(theta);
        let list = grad
            .iter()
            .map(|v| write_exact(*v))
            .collect::<Vec<_>>()
            .join(" ");
        self.write_line(format!("A {id} {k} {list} {seconds:.3}\n"))
            .expect("the journal is writable");
        self.solves.insert(
            (id, SolveKind::Adjoint, k),
            RecordedSolve {
                gamma: None,
                grad: Some(grad.to_vec()),
                seconds,
            },
        );
        self.reserve_s = self.reserve_s.max(seconds);
        self.n_new += 1;
        self.n_new_adjoint += 1;
    }

    /// Solves of `kind` on record, from every invocation.
    #[must_use]
    pub fn n_recorded(&self, kind: SolveKind) -> usize {
        self.solves.keys().filter(|(_, s, _)| *s == kind).count()
    }

    /// Solver seconds of `kind` on record: measured when each solve ran,
    /// never the time a replay took to read it back.
    #[must_use]
    pub fn solver_seconds(&self, kind: SolveKind) -> f64 {
        self.solves
            .iter()
            .filter(|((_, s, _), _)| *s == kind)
            .map(|(_, r)| r.seconds)
            .sum()
    }

    /// Solves of `kind` on record at `theta`, and their solver seconds —
    /// measured when each ran. `(0, 0.0)` for a design nothing is journaled
    /// for.
    #[must_use]
    pub fn design_solves(&self, theta: &[f64], kind: SolveKind) -> (usize, f64) {
        let Some(id) = self.ids.get(&design_key(theta)).copied() else {
            return (0, 0.0);
        };
        self.solves
            .iter()
            .filter(|((d, s, _), _)| *d == id && *s == kind)
            .fold((0, 0.0), |(n, t), (_, r)| (n + 1, t + r.seconds))
    }

    /// Solver time recorded for one point, independent of later adjoints.
    pub fn point_seconds(&self, theta: &[f64], kind: SolveKind, k: usize) -> Option<f64> {
        let id = *self.ids.get(&design_key(theta))?;
        Some(self.solves.get(&(id, kind, k))?.seconds)
    }

    /// Seconds this invocation has run so far.
    #[must_use]
    pub fn elapsed(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
}

/// The knobs of the #1535 parameterization the driver builds, grouped so
/// [`TcdaDesign::new`] stays a short call.
///
/// [`Self::default`] is the shape the reproduction and smoke runs use: no
/// material block (the baseline superstrate stays at its `ε′ = 2.0`, which
/// is not a standard laminate), one spline coefficient per outline edge, so
/// four design variables.
#[derive(Debug, Clone)]
pub struct ParamSpec {
    /// Superstrate material block. `vec![]` keeps the baseline stack fixed;
    /// one layer tunes the whole slab as a single `ε′` region. More than one
    /// is rejected (the baseline superstrate is one slab).
    pub layers: Vec<StackLayer>,
    /// Spline coefficients per outline edge (`4·n_edge` outline variables).
    pub n_edge: usize,
    /// Constraint samples per edge (`≥ 2`).
    pub n_samples: usize,
    /// KS sharpness of the folded trace / gap constraints (1/mm).
    pub beta: f64,
}

impl Default for ParamSpec {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            n_edge: 1,
            n_samples: 4,
            beta: 20.0,
        }
    }
}

/// The min-max driver: `a_k(θ) = |Γ_active(ω_k, θ_k, φ_k)|²` of the scaled
/// baseline element under `FloquetElementParam`, with the lumped-feed
/// adjoint for the gradient. See the module docs.
pub struct TcdaDesign {
    parts: BaselineParts,
    param: FloquetElementParam,
    /// `∂X/∂θ_outline` on the **base** mesh: the exact Jacobian of the
    /// linear map `X(θ) = X₀ + Vθ`, so it is built once and never remorphed.
    design: FloquetDesign,
    /// Number of `ε′` layers (0 or 1); the leading block of `θ`.
    n_layers: usize,
    z_ref: f64,
    grid: Vec<ScanPoint>,
    /// Factorizations the gradient pass has performed.
    pub n_factorizations: usize,
    /// Cells the driver has assembled (forward + adjoint passes).
    pub n_assemblies: usize,
    /// The solve journal of a restartable run (module docs); `None` solves
    /// every time.
    journal: Option<SolveJournal>,
    /// Adjoint requests answered, a journaled replay included: the logical
    /// count an uninterrupted run would show, where `n_factorizations` is
    /// the physical one of this instance.
    pub n_gradient_calls: usize,
}

impl TcdaDesign {
    /// Build the driver over the scaled baseline cell of `p`, with the
    /// parameterization of `spec` and the scan grid `grid`.
    ///
    /// # Errors
    ///
    /// A string message if `spec` asks for more than one layer (the
    /// baseline superstrate is a single slab; banding it is #1579's
    /// business), if `z_ref` is not positive, if the grid is empty, or if
    /// `FloquetElementParam` / the adjoint design rejects the element.
    pub fn new(
        p: &BaselineParams,
        scale: f64,
        spec: ParamSpec,
        z_ref: f64,
        grid: &ScanGrid,
    ) -> Result<Self, String> {
        Self::new_at_order(p, scale, spec, z_ref, grid, ElementOrder::P1)
    }

    /// [`Self::new`] with the cell's H(curl) space at `order` (issue
    /// #1581): the PEC mask, and so the assembled cell, follow the order.
    /// `ElementOrder::P1` is [`Self::new`].
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn new_at_order(
        p: &BaselineParams,
        scale: f64,
        spec: ParamSpec,
        z_ref: f64,
        grid: &ScanGrid,
        order: ElementOrder,
    ) -> Result<Self, String> {
        let ParamSpec {
            layers,
            n_edge,
            n_samples,
            beta,
        } = spec;
        if layers.len() > 1 {
            return Err(format!(
                "the baseline superstrate is one slab, so this driver takes 0 or 1 layer (got {})",
                layers.len()
            ));
        }
        if !(z_ref > 0.0 && z_ref.is_finite()) {
            return Err(format!("z_ref must be finite and positive (got {z_ref})"));
        }
        let points = grid_points(grid);
        if points.is_empty() {
            return Err("the scan grid is empty".into());
        }
        let parts = build_parts_ordered(p, scale, order);
        let g = parts.geom;
        let n_layers = layers.len();
        let param = FloquetElementParam::new(
            ElementGeometry {
                period: [g.pitch, g.pitch],
                z_range: [0.0, g.h_top],
                z_copper: g.h_dip,
                patch_x: g.patch_x,
                patch_y: g.patch_y,
            },
            layers,
            n_edge,
            n_samples,
            beta,
        )
        .map_err(|e| e.to_string())?;
        // One ε′ region covering the whole superstrate, or none.
        let layer_of_tet: Vec<Option<usize>> = parts
            .superstrate
            .iter()
            .map(|&inside| (inside && n_layers > 0).then_some(0))
            .collect();
        let design = param
            .design(&parts.mesh, layer_of_tet)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            parts,
            param,
            design,
            n_layers,
            z_ref,
            grid: points,
            n_factorizations: 0,
            n_assemblies: 0,
            journal: None,
            n_gradient_calls: 0,
        })
    }

    /// Answers `values` and `gradient` from `journal` where it has the
    /// solve, appends what it does not, and pauses at a point boundary the
    /// journal says to (module docs).
    pub fn set_journal(&mut self, journal: SolveJournal) {
        self.journal = Some(journal);
    }

    /// Takes the journal back out, to hand it to another driver on the same
    /// run directory.
    #[must_use]
    pub fn take_journal(&mut self) -> Option<SolveJournal> {
        self.journal.take()
    }

    /// The journal, for the run's accounting: how much this invocation
    /// solved, replayed, and whether it is to pause.
    #[must_use]
    pub fn journal(&self) -> Option<&SolveJournal> {
        self.journal.as_ref()
    }

    /// The parameterization (for the constraints and `n_params`).
    pub fn param(&self) -> &FloquetElementParam {
        &self.param
    }

    /// The baseline parts the driver morphs.
    pub fn parts(&self) -> &BaselineParts {
        &self.parts
    }

    /// The element order the cell is assembled at.
    pub fn order(&self) -> ElementOrder {
        self.parts.order
    }

    /// The grid, in driver index order.
    pub fn points(&self) -> &[ScanPoint] {
        &self.grid
    }

    /// The feed-line reference impedance.
    pub fn z_ref(&self) -> f64 {
        self.z_ref
    }

    /// `θ₀`: the baseline element itself — zero outline displacement, and
    /// (if a layer is declared) its `ε′` at the midpoint of the laminate's
    /// range, as `FloquetElementParam::initial_theta`.
    pub fn initial_theta(&self) -> Vec<f64> {
        self.param.initial_theta()
    }

    /// The morphed node coordinates and per-tet `ε` at `theta`.
    ///
    /// # Errors
    ///
    /// [`EvalError`] on a wrong `θ` length or an inverted tet (module docs:
    /// the honesty clause).
    pub fn morph(&self, theta: &[f64]) -> Result<(Vec<[f64; 3]>, Vec<c64>), EvalError> {
        let nodes = self.morphed_nodes(theta)?;
        // The guard of #589: an inverted tet is an evaluation error, never a
        // number (`min_tet_volume_ratio` keeps the base orientation).
        let mut moved = self.parts.mesh.clone();
        moved.nodes.copy_from_slice(&nodes);
        let ratio = min_tet_volume_ratio(&self.parts.mesh, &moved);
        if ratio <= 0.0 || !ratio.is_finite() {
            return Err(EvalError::new(format!(
                "the morphed mesh has an inverted or degenerate tet: min signed-volume ratio \
                 {ratio:.3e} ≤ 0"
            )));
        }
        let eps: Vec<c64> = if self.n_layers == 0 {
            self.parts.eps.clone()
        } else {
            self.parts
                .superstrate
                .iter()
                .map(|&inside| c64::new(if inside { theta[0] } else { 1.0 }, 0.0))
                .collect()
        };
        Ok((nodes, eps))
    }

    /// The mesh morphed to `theta`: length and finiteness checked, the
    /// outline columns applied — **no** inversion check. [`Self::morph`]
    /// adds the #589 honesty clause on top; [`Self::min_vol_ratio`] reads
    /// the raw ratio a caller needs to report an infeasible design.
    fn morphed_nodes(&self, theta: &[f64]) -> Result<Vec<[f64; 3]>, EvalError> {
        if theta.len() != self.param.n_params() {
            return Err(EvalError::new(format!(
                "θ has {} entries, the parameterization has {}",
                theta.len(),
                self.param.n_params()
            )));
        }
        if let Some(i) = theta.iter().position(|v| !v.is_finite()) {
            return Err(EvalError::new(format!("θ[{i}] is not finite")));
        }
        let shape = self
            .design
            .shape
            .as_ref()
            .ok_or_else(|| EvalError::new("the design has no outline columns"))?;
        let off = self.param.outline_offset();
        let mut nodes = self.parts.mesh.nodes.clone();
        for c in 0..shape.n_columns() {
            let t = theta[off + c];
            if t == 0.0 {
                continue;
            }
            for (node, v) in shape.column(c).iter().enumerate() {
                for k in 0..3 {
                    nodes[node][k] += t * v[k];
                }
            }
        }
        Ok(nodes)
    }

    /// The minimum signed-tet-volume ratio of the mesh morphed to `theta`,
    /// **without** the [`EvalError`] [`Self::morph`] raises on a non-positive
    /// one: `≤ 0` means an inverted or degenerate tet, and a caller that
    /// answers *infeasible* designs over a protocol (the #1580 eval server)
    /// needs the quantity, not a panic. Length and finiteness of `theta`
    /// remain errors.
    pub fn min_vol_ratio(&self, theta: &[f64]) -> Result<f64, EvalError> {
        let nodes = self.morphed_nodes(theta)?;
        let mut moved = self.parts.mesh.clone();
        moved.nodes.copy_from_slice(&nodes);
        Ok(min_tet_volume_ratio(&self.parts.mesh, &moved))
    }

    /// The cell at `theta` together with the mesh it was assembled on (the
    /// adjoint needs both).
    ///
    /// # Errors
    ///
    /// As [`Self::morph`], plus a stringified assembly failure.
    pub fn assemble(
        &mut self,
        theta: &[f64],
    ) -> Result<(FloquetCell, TetMesh, Vec<c64>), EvalError> {
        let (nodes, eps) = self.morph(theta)?;
        let cell = self.parts.assemble(&nodes, &eps).map_err(EvalError::new)?;
        self.n_assemblies += 1;
        let mut mesh = self.parts.mesh.clone();
        mesh.nodes.copy_from_slice(&nodes);
        Ok((cell, mesh, eps))
    }

    /// `Γ_active` of `cell` at one grid point, at the mesh's own `ω`.
    ///
    /// # Errors
    ///
    /// The Floquet solve error, stringified.
    pub fn gamma_at(&self, cell: &FloquetCell, pt: ScanPoint) -> Result<c64, EvalError> {
        let z = cell
            .edge_scan_impedance(
                self.parts.omega_of(pt.omega),
                pt.theta,
                pt.phi,
                self.parts.feed_edge,
            )
            .map_err(|e| EvalError::new(e.to_string()))?;
        let zr = c64::new(self.z_ref, 0.0);
        Ok((z - zr) / (z + zr))
    }

    /// `FloquetEdgeVjp` at one grid point of the design `theta`: the raw
    /// adjoint result, for the FD check.
    ///
    /// # Errors
    ///
    /// As [`Self::assemble`], plus the adjoint's own errors (stringified).
    pub fn vjp_at(
        &mut self,
        k: usize,
        theta: &[f64],
    ) -> Result<geode_core::driven::floquet_sensitivity::FloquetEdgeVjp, EvalError> {
        let pt = *self
            .grid
            .get(k)
            .ok_or_else(|| EvalError::new(format!("grid point {k} is out of range")))?;
        let (cell, mesh, eps) = self.assemble(theta)?;
        let geo = FloquetGeometry {
            mesh: &mesh,
            map: &self.parts.map,
            eps_r: &eps,
            sigma: None,
        };
        let vjp = floquet_edge_gamma_vjp(
            &cell,
            &geo,
            self.parts.omega_of(pt.omega),
            pt.theta,
            pt.phi,
            self.parts.feed_edge,
            self.z_ref,
            &self.design,
            &FloquetSensitivityOptions::default(),
        )
        .map_err(|e| EvalError::new(e.to_string()))?;
        self.n_factorizations += vjp.n_factorizations;
        Ok(vjp)
    }
}

impl MinMaxPoints for TcdaDesign {
    fn dim(&self) -> usize {
        self.param.n_params()
    }

    fn n_points(&self) -> usize {
        self.grid.len()
    }

    fn values(&mut self, x: &[f64]) -> Result<Vec<f64>, EvalError> {
        // The journal is taken out for the pass: the solves below borrow the
        // rest of `self`, and it goes back whichever way they end.
        let mut journal = self.journal.take();
        let r = self.solve_values(x, journal.as_mut());
        self.journal = journal;
        r
    }

    fn gradient(&mut self, k: usize, x: &[f64]) -> Result<Vec<f64>, EvalError> {
        self.n_gradient_calls += 1;
        let mut journal = self.journal.take();
        let r = self.solve_gradient(k, x, journal.as_mut());
        self.journal = journal;
        r
    }
}

impl TcdaDesign {
    /// One assembly plus one solve per point the journal does not have.
    /// A design whose every point is journaled is not assembled: it solved
    /// once already, so its mesh was valid and its `Γ` is on record.
    fn solve_values(
        &mut self,
        x: &[f64],
        mut journal: Option<&mut SolveJournal>,
    ) -> Result<Vec<f64>, EvalError> {
        if let Some(j) = journal.as_deref_mut() {
            if let Some(a) = j.forward_values(x) {
                j.boundary(false)?;
                j.count_replays(SolveKind::Forward, self.grid.len());
                return Ok(a);
            }
            j.boundary(true)?;
        }
        let (cell, _, _) = self.assemble(x)?;
        let mut out = Vec::with_capacity(self.grid.len());
        for i in 0..self.grid.len() {
            let pt = self.grid[i];
            let gamma = match journal.as_deref_mut() {
                Some(j) => {
                    if let Some(g) = j.forward(x, i) {
                        j.count_replays(SolveKind::Forward, 1);
                        g
                    } else {
                        j.boundary(true)?;
                        let t = Instant::now();
                        let g = self.gamma_at(&cell, pt)?;
                        j.record_forward(x, i, g, t.elapsed().as_secs_f64());
                        g
                    }
                }
                None => self.gamma_at(&cell, pt)?,
            };
            out.push(gamma.norm_sqr());
        }
        Ok(out)
    }

    /// One adjoint, or the journal's gradient at exactly this design.
    fn solve_gradient(
        &mut self,
        k: usize,
        x: &[f64],
        mut journal: Option<&mut SolveJournal>,
    ) -> Result<Vec<f64>, EvalError> {
        if let Some(j) = journal.as_deref_mut() {
            if let Some(g) = j.adjoint(x, k) {
                let g = g.to_vec();
                j.boundary(false)?;
                j.count_replays(SolveKind::Adjoint, 1);
                return Ok(g);
            }
            j.boundary(true)?;
        }
        let t = Instant::now();
        let vjp = self.vjp_at(k, x)?;
        if let Some(j) = journal {
            j.record_adjoint(x, k, &vjp.grad, t.elapsed().as_secs_f64());
        }
        if vjp.grad.len() != self.param.n_params() {
            return Err(EvalError::new(format!(
                "the adjoint returned {} columns, θ has {}",
                vjp.grad.len(),
                self.param.n_params()
            )));
        }
        Ok(vjp.grad)
    }
}

/// [`Epigraph`] over a [`TcdaDesign`] with the #1535 manufacturability
/// constraints stacked underneath: the `K` worst-case rows `a_k − t ≤ 0`
/// first, then the KS-folded trace / gap rows and the per-layer `ε′` bounds
/// (flat in the epigraph variable `t`).
pub struct ConstrainedEpigraph {
    inner: Epigraph<TcdaDesign>,
    param: FloquetElementParam,
    n_element: usize,
}

impl ConstrainedEpigraph {
    /// Wrap `points`; `n_element` is read off the parameterization.
    ///
    /// # Errors
    ///
    /// A stringified `FloquetElementParam::constraints` failure at `θ₀`.
    pub fn new(points: TcdaDesign) -> Result<Self, String> {
        Self::build(points, None)
    }

    /// As [`Self::new`], but the epigraph computes a gradient only for the
    /// points with `a_k ≥ max(t, max_j a_j) − margin`
    /// ([`Epigraph::with_active_margin`]). The manufacturability rows are
    /// unaffected: they are analytic and cost no solve.
    ///
    /// This is the cost knob #1579's run record names. It is a **trade**,
    /// not a free saving — see the `Epigraph` module docs: a skipped point
    /// is linearized as constant in `θ` for that iteration, so a step can
    /// raise it above the band, and the optimizer only sees that at the
    /// next evaluation. The default ([`Self::new`]) is exact.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_active_margin(points: TcdaDesign, margin: f64) -> Result<Self, String> {
        Self::build(points, Some(margin))
    }

    fn build(points: TcdaDesign, margin: Option<f64>) -> Result<Self, String> {
        let param = points.param().clone();
        let n_element = param
            .constraints(&param.initial_theta())
            .map_err(|e| e.to_string())?
            .g
            .len();
        let inner = Epigraph::new(points);
        let inner = match margin {
            Some(m) => inner.with_active_margin(m),
            None => inner,
        };
        Ok(Self {
            inner,
            param,
            n_element,
        })
    }

    /// The starting design `[θ, max_k a_k(θ)]` (see `Epigraph`).
    ///
    /// # Errors
    ///
    /// The forward pass failed at `theta`.
    pub fn initial_design(&mut self, theta: &[f64]) -> Result<Vec<f64>, EvalError> {
        self.inner.initial_design(theta)
    }

    /// Per-point gradients (adjoint solves) computed so far.
    pub fn n_gradients(&self) -> usize {
        self.inner.n_gradients()
    }

    /// The wrapped driver.
    pub fn points(&self) -> &TcdaDesign {
        self.inner.points()
    }

    /// The number of manufacturability rows under the worst-case rows.
    pub fn n_element_constraints(&self) -> usize {
        self.n_element
    }
}

impl Objective for ConstrainedEpigraph {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn n_constraints(&self) -> usize {
        self.inner.n_constraints() + self.n_element
    }

    fn evaluate(&mut self, d: &[f64]) -> Result<Evaluation, EvalError> {
        let n = self.inner.dim() - 1;
        if d.len() != n + 1 {
            return Err(EvalError::new(format!(
                "design has {} entries, expected {}",
                d.len(),
                n + 1
            )));
        }
        let mut ev = self.inner.evaluate(d)?;
        let ec = self
            .param
            .constraints(&d[..n])
            .map_err(|e| EvalError::new(e.to_string()))?;
        for (g, mut row) in ec.g.into_iter().zip(ec.jac) {
            row.push(0.0); // the manufacturability rows do not involve t
            ev.constraints.push(g);
            ev.jacobian.push(row);
        }
        Ok(ev)
    }
}

/// The `STANDARD_STACK` entry of `material`, for a test that wants to state
/// a layer's allowed `ε′` range.
pub fn standard(material: usize) -> &'static StandardMaterial {
    &geode_core::shape::floquet_element::STANDARD_STACK[material]
}

// ---------------------------------------------------------- the eval server

/// **Design A eval server** (issue #1580): the JSON-lines protocol
/// `patch_conformal_nested_dof --eval-server` introduced (#1130), answered
/// from a [`TcdaDesign`] so
/// `benchmarks/patch_antenna_conformal/scripts/cma_loop.py` can drive this
/// problem unmodified. Each stdin line is `f x1 … xn` (forward: feasibility,
/// objective, worst case) or `v x1 … xn` (the whole grid with per-point
/// complex `Γ_active`, the verification sweep); each answer is one JSON line
/// on `out`. `q` quits.
///
/// Feasibility is the Design A rule, decided here before any solve: no
/// inverted tet ([`TcdaDesign::min_vol_ratio`] `> 0`) and the sampled #1535
/// manufacturability rows not violated. An infeasible design is answered
/// without a solve, exactly like the paper-1 volume guard. `solves` is the
/// cumulative count of factorizations on the `cma_loop.py` rule: one per
/// grid point of every forward or verification sweep. A mid-sweep solver
/// error is *not* answered: it propagates with `?` out of `assemble` (the
/// `v` branch) or `values` (the `f` branch) as a [`std::io::Error`] wrapped
/// by [`std::io::Error::other`], so this server returns `Err` and the
/// hosting example (`crates/geode-core/examples/tcda_design_cma.rs`)
/// panics. The driver's `Server.ask` then raises `RuntimeError("eval-server
/// exited; see its log")`, and since `cma_loop.py` writes its TOML only
/// after the optimizer loop and the verification sweep, the whole run's
/// record is lost — a solver failure costs the cell, it is not a
/// per-design rejection.
///
/// The objective of a feasible design is `max_k |Γ_active(k)|²` — the true
/// min-max value, the same quantity the #1579 epigraph's worst-case rows
/// minimize — so a CMA-ES run on it is directly comparable with the adjoint
/// run at equal solves. A `v` sweep is answered for any *meshable* design
/// (manufacturability aside), the paper-1 semantics; an inverted mesh has no
/// sweep to answer with.
///
/// # Errors
///
/// Propagates [`std::io::Error`] from `input`/`out` and from the solver: an
/// `assemble`/`values` failure surfaces as [`std::io::Error::other`] (see
/// above). Malformed protocol lines and designs panic, like the paper-1
/// server.
pub fn run_eval_server(
    drv: &mut TcdaDesign,
    input: &mut dyn std::io::BufRead,
    out: &mut dyn std::io::Write,
) -> std::io::Result<()> {
    use std::f64::consts::PI;
    use std::fmt::Write as _;
    use std::time::Instant;

    use geode_core::testing::{TestBackend, test_device};
    use geode_util::fixture::BackendInfo;

    let n = drv.dim();
    let pts: Vec<ScanPoint> = drv.points().to_vec();
    let k = pts.len();
    let backend = BackendInfo::of::<TestBackend>(&test_device());
    let list = |vs: &[f64]| {
        vs.iter()
            .map(|v| format!("{v:.9}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        out,
        "{{\"ready\": true, \"n_dofs\": {n}, \"grid\": {{\"omega_over_pi\": [{}], \
         \"theta_deg\": [{}], \"phi_deg\": [{}]}}, \"external\": false, \
         \"backend\": \"{}\", \"float_dtype\": \"{}\", \"generated_at_commit\": \"{}\"}}",
        list(&pts.iter().map(|p| p.omega / PI).collect::<Vec<_>>()),
        list(&pts.iter().map(|p| p.theta.to_degrees()).collect::<Vec<_>>()),
        list(&pts.iter().map(|p| p.phi.to_degrees()).collect::<Vec<_>>()),
        backend.name,
        backend.float_dtype,
        geode_util::repo::current_commit(),
    );
    out.flush()?;
    let num = |v: f64| {
        if v.is_finite() {
            format!("{v:.12e}")
        } else {
            "null".to_string()
        }
    };
    let mut solves = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let mut it = line.split_whitespace();
        let Some(kind) = it.next() else { continue };
        if kind == "q" {
            break;
        }
        assert!(
            matches!(kind, "f" | "v"),
            "tcda eval-server: line must start with f, v or q"
        );
        let x: Vec<f64> = it.map(|v| v.parse().expect("design value")).collect();
        assert_eq!(x.len(), n, "eval-server: expected {n} design values");
        let t0 = Instant::now();
        // Feasibility first — neither check costs a solve. The ratio is
        // clamped finite for the JSON (no NaN in JSON); a non-finite ratio
        // is an inverted mesh a fortiori and -1.0 ranks it last.
        let vr_raw = drv.min_vol_ratio(&x).expect("a checked design vector");
        let vr = if vr_raw.is_finite() { vr_raw } else { -1.0 };
        let meshable = vr > 0.0;
        let mut t = format!("{{\"min_vol_ratio\": {}", num(vr));
        if !meshable {
            let _ = write!(t, ", \"feasible\": false, \"reason\": \"inverted tet\"");
        } else if kind == "v" {
            // Verification sweep: the whole grid, per-point complex Γ,
            // manufacturability aside (the paper-1 semantics).
            let (cell, _, _) = drv
                .assemble(&x)
                .map_err(|e| std::io::Error::other(e.message))?;
            let mut point = Vec::with_capacity(k);
            let mut g = Vec::with_capacity(k);
            let mut gamma = Vec::with_capacity(k);
            for pt in &pts {
                let gam = drv.gamma_at(&cell, *pt).expect("a meshable sweep");
                point.push(format!(
                    "[{:.9}, {:.9}, {:.9}]",
                    pt.omega / PI,
                    pt.theta.to_degrees(),
                    pt.phi.to_degrees()
                ));
                g.push(num(gam.norm_sqr()));
                gamma.push(format!("[{}, {}]", num(gam.re), num(gam.im)));
            }
            solves += k;
            let _ = write!(
                t,
                ", \"point\": [{}], \"g\": [{}], \"gamma\": [{}]",
                point.join(", "),
                g.join(", "),
                gamma.join(", ")
            );
        } else {
            let cons = drv
                .param()
                .constraints_sampled(&x)
                .expect("a checked design vector");
            if cons.is_violated() {
                let _ = write!(
                    t,
                    ", \"feasible\": false, \"reason\": \"manufacturability\", \
                     \"constraint_violation_mm\": {}",
                    num(cons.max_violation())
                );
            } else {
                let a = drv
                    .values(&x)
                    .map_err(|e| std::io::Error::other(e.message))?;
                assert_eq!(a.len(), k);
                let worst = a.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
                solves += k;
                let _ = write!(
                    t,
                    ", \"feasible\": true, \"objective\": {}, \"worst_db\": {}, \"a\": [{}]",
                    num(worst),
                    num(10.0 * worst.max(f64::MIN_POSITIVE).log10()),
                    a.iter().map(|&v| num(v)).collect::<Vec<_>>().join(", ")
                );
            }
        }
        let _ = writeln!(
            t,
            ", \"solves\": {}, \"wall_s\": {:.3}}}",
            solves,
            t0.elapsed().as_secs_f64()
        );
        out.write_all(t.as_bytes())?;
        out.flush()?;
    }
    Ok(())
}
