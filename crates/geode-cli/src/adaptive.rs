//! Adaptive mesh refinement for `driven` and `eigen` specs (issue #1267,
//! Epic #835 Phase 6).
//!
//! [`load`] is the single entry point both subcommands use instead of
//! [`problem::load`]. Without an `adaptive_mesh` section it is
//! `problem::load`. With one it
//!
//! 1. loads the spec as written (validation, boundary and material
//!    resolution),
//! 2. runs [`geode_core::adapt::driver::adapt_driven`] / `adapt_eigen` on
//!    that problem,
//! 3. writes the final mesh as MSH 4.1 ([`write_tagged_tet_mesh`]) and
//!    loads the spec again on it with `adaptive_mesh` removed,
//!
//! so the report's S-parameters / modes are, by construction, those of an
//! ordinary run on the exported mesh (the writer round-trips exactly).
//! Nothing here re-implements the loop (Phase 3, #868).
//!
//! `goal = {"s_param": [i, j]}` (Epic #835 Phase 4) steers a driven run
//! by a lumped-port S-parameter instead: the loop marks by the core's
//! goal-oriented DWR estimate of `S_ij` ([`Marking::Goal`]), its levels
//! solve for the excitation of the input port alone, and the history
//! reports each level's `S_ij` and the estimator that ranked the tets.
//! The final-mesh sweep is the ordinary one, with the spec's excitations.
//!
//! `goal = {"z0": port}` (Epic #835 Phase 5, issue #1898) names a hybrid
//! wave port: the spec's hybrid ports are handed to the loop
//! ([`DrivenAdaptSpec::hybrid_ports`], their tagged faces classified
//! [`FaceBc::HybridPort`]), which rebuilds each on every level and refines
//! the tets behind it from the port's own `β` / `Z₀` accuracy estimates.
//! The volume indicator stays the energy norm and the report names the
//! goal `z0`; a geometric wave port has no estimate and is rejected at
//! load.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::tensor::backend::BackendTypes;
use faer::c64;
use geode_core::adapt::driver::{
    AdaptError, AdaptIteration, AdaptOptions, AdaptReport, DrivenAdaptSpec, DrivenGoal,
    EigenAdaptSpec, FaceBc, FaceCtx, GoalLevelData, LevelQuantities, LumpedPortSpec, Marking,
    StopReason, TetCtx, WallTimes, adapt_driven, adapt_eigen,
};
use geode_core::constants::{C_M_PER_S, ETA_0_OHM};
use geode_core::driven::ports::HybridWavePortOpts;
use geode_core::driven::solve::SurfaceImpedanceModel;
use geode_core::mesh::write_tagged_tet_mesh;
use sha2::{Digest, Sha256};

use crate::backend::CompiledBackend;
use crate::driven::{impedance_walls, solver_mode};
use crate::error::CliError;
use crate::problem::{self, Problem, to_frequency};
use crate::report::{AdaptiveIteration, AdaptiveMeshReport, FileRef};
use crate::spec::{AdaptiveGoal, AdaptiveMeshSpec, Analysis};

type B = CompiledBackend;

/// Load the spec at `spec_path` for `analysis`; run the adaptive loop first
/// when the spec has an `adaptive_mesh` section.
pub fn load(
    spec_path: &Path,
    analysis: Analysis,
) -> Result<(Problem, Option<AdaptiveMeshReport>), CliError> {
    let spec = problem::read_spec(spec_path)?;
    let spec_dir = spec_path.parent().unwrap_or_else(|| Path::new("."));
    let Some(am) = spec.adaptive_mesh.clone() else {
        return Ok((problem::load_parsed(spec, spec_dir, Some(analysis))?, None));
    };
    // The spec as written: validates `adaptive_mesh` against the analysis
    // before the mesh is read.
    let p0 = problem::load_parsed(spec.clone(), spec_dir, Some(analysis))?;
    p0.print_load_warnings();

    let opts = AdaptOptions {
        target_rel_error: am.target_error,
        max_iterations: am.max_iterations,
        max_dofs: am.max_dofs,
        marking: marking_of(&am),
        port_grading_depth: am.port_grading_depth,
        ..AdaptOptions::default()
    };
    let final_eta: Option<Vec<f64>>;
    let (report, final_mesh, goal_name, goal_of) = match analysis {
        Analysis::Driven => {
            let r = run_driven(&p0, &am, &opts)?;
            final_eta = per_tet_eta(&r.estimates);
            let name = driven_goal_name(&am, &r.report);
            (r.report, r.mesh, name, GoalValue::EtaRel)
        }
        Analysis::Eigen => {
            let r = run_eigen(&p0, &am, &opts)?;
            final_eta = per_tet_eta(r.modes.iter().map(|m| &m.estimate));
            let goal = match am.goal {
                AdaptiveGoal::Eigenfrequency => GoalValue::EigenfrequencyHz {
                    length_unit_m: p0.length_unit_m(),
                },
                _ => GoalValue::EtaRel,
            };
            let name = match am.goal {
                AdaptiveGoal::Eigenfrequency => "eigenfrequency",
                _ => "energy",
            };
            (r.report, r.mesh, name.to_string(), goal)
        }
        other => unreachable!("validated: adaptive_mesh on a `{}` spec", other.name()),
    };

    // Write the final mesh: to `export_mesh`, else to a private temp file
    // that is removed once the problem is loaded from it.
    let text = write_tagged_tet_mesh(&final_mesh).map_err(|err| CliError::Mesh {
        path: PathBuf::from("<adaptive final mesh>"),
        err,
    })?;
    let (mesh_file, mesh_path, temp) = match &am.export_mesh {
        Some(rel) => {
            let path = if rel.is_absolute() {
                rel.clone()
            } else {
                spec_dir.join(rel)
            };
            std::fs::write(&path, &text).map_err(|err| CliError::Io {
                path: path.clone(),
                err,
            })?;
            let file = FileRef {
                path: rel.display().to_string(),
                sha256: Sha256::digest(text.as_bytes())
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
            };
            (
                Some(file),
                std::path::absolute(&path).unwrap_or(path),
                false,
            )
        }
        None => {
            let path = std::env::temp_dir().join(format!(
                "geode-adaptive-{}-{:x}.msh",
                std::process::id(),
                Sha256::digest(text.as_bytes())
                    .iter()
                    .take(6)
                    .fold(0u64, |a, b| (a << 8) | u64::from(*b))
            ));
            std::fs::write(&path, &text).map_err(|err| CliError::Io {
                path: path.clone(),
                err,
            })?;
            (None, path, true)
        }
    };

    let mut final_spec = spec;
    final_spec.adaptive_mesh = None;
    final_spec.mesh.path = mesh_path.clone();
    let loaded = problem::load_parsed(final_spec, spec_dir, Some(analysis));
    if temp {
        let _ = std::fs::remove_file(&mesh_path);
    }
    let mut p = loaded?;
    if temp {
        p.mesh_path = PathBuf::from(format!(
            "<adaptive final mesh of {}>",
            p0.mesh_path.display()
        ));
    }
    // Keep the section on the resolved problem so `Problem::spec` still
    // describes what the user asked for.
    p.spec.adaptive_mesh = Some(am);
    // The port faces of the spec's own mesh, for the reworded accuracy
    // warnings of the final-mesh sweep ("auto-refined from h=…").
    p.adaptive_port_h0 = p0
        .wave_ports
        .iter()
        .map(|w| {
            w.hybrid
                .as_ref()
                .map(|h| (h.face.mesh_size(), h.face.max_modes()))
        })
        .collect();
    // The exported mesh round-trips exactly, so the final level's per-tet
    // indicators are parallel to the reloaded mesh's tets.
    p.adaptive_eta = final_eta.filter(|e| e.len() == p.tagged.mesh.n_tets());

    let mut out = build_report(&report, goal_name, goal_of, &p);
    out.mesh_file = mesh_file;
    for w in &out.warnings {
        eprintln!("warning: adaptive_mesh: {w}");
    }
    Ok((p, Some(out)))
}

/// The S-parameter goal of an [`AdaptiveMeshSpec`], when it is one (Epic
/// #835 Phase 4): `S_{i+1,j+1}` of the lumped ports for
/// `goal = {"s_param": [i, j]}`.
fn s_param_goal(am: &AdaptiveMeshSpec) -> Option<DrivenGoal> {
    match am.goal {
        AdaptiveGoal::SParam([i, j]) => Some(DrivenGoal {
            output_port: i,
            input_port: j,
        }),
        _ => None,
    }
}

/// The marking strategy of an [`AdaptiveMeshSpec`], with its bulk fraction
/// θ: goal-oriented Dörfler marking on an S-parameter goal's estimate,
/// energy-norm Dörfler marking otherwise.
fn marking_of(am: &AdaptiveMeshSpec) -> Marking {
    let theta = am.marking_fraction;
    if s_param_goal(am).is_some() {
        Marking::Goal { theta }
    } else {
        Marking::Dorfler { theta }
    }
}

/// The core's name of the S goal `g` of `report` (for example `"s21"`),
/// as every level's goal data records it.
fn s_param_name(report: &AdaptReport, g: DrivenGoal) -> String {
    report
        .history
        .iter()
        .rev()
        .find_map(|it| it.goal.as_ref().map(|goal| goal.name.clone()))
        .unwrap_or_else(|| format!("s{}{}", g.output_port + 1, g.input_port + 1))
}

/// The report's name of a driven run's goal
/// (`AdaptiveMeshReport::goal`): the core's name of an S goal, `z0` for
/// the line-impedance goal (Epic #835 Phase 5, issue #1898), `energy`
/// otherwise.
fn driven_goal_name(am: &AdaptiveMeshSpec, report: &AdaptReport) -> String {
    match s_param_goal(am) {
        Some(g) => s_param_name(report, g),
        None if matches!(am.goal, AdaptiveGoal::Z0(_)) => Z0_GOAL.to_string(),
        None => "energy".to_string(),
    }
}

/// How the report names `adaptive_mesh.goal = {"z0": port}`.
const Z0_GOAL: &str = "z0";

/// The per-tag relative permittivity the adaptation operators assemble.
///
/// The core's adaptation material callback carries `ε_r` only, so a
/// conducting region's bulk loss (`materials[].conductivity_s_m`, which the
/// final sweep applies through `Problem::sigma`) is folded in as the
/// equivalent complex permittivity `ε_r − jσ/k₀` (`σ` in natural units, as
/// `Problem::sigma_tet`) at the adaptation frequency. That is exact for a
/// single adaptation frequency, which is every S goal; with several
/// frequencies one frequency-independent value cannot represent the
/// conduction term, so `ε_r` is used as written (the previous behaviour).
fn adaptation_eps_by_tag(p: &Problem, omegas: &[f64]) -> BTreeMap<i32, c64> {
    let mut eps_by_tag: BTreeMap<i32, c64> = p.regions.iter().map(|r| (r.tag, r.eps_r)).collect();
    if let ([k0], Some(sigma)) = (omegas, p.sigma()) {
        let mut sigma_by_tag: BTreeMap<i32, f64> = BTreeMap::new();
        for (tag, &s) in p.tagged.tet_physical_tags.iter().zip(sigma) {
            sigma_by_tag.entry(*tag).or_insert(s);
        }
        for (tag, s) in sigma_by_tag {
            if s > 0.0 {
                let e = eps_by_tag.entry(tag).or_insert(c64::new(1.0, 0.0));
                *e -= c64::new(0.0, s / k0);
            }
        }
    }
    eps_by_tag
}

fn run_driven(
    p: &Problem,
    am: &AdaptiveMeshSpec,
    opts: &AdaptOptions,
) -> Result<geode_core::adapt::driver::DrivenAdaptResult, CliError> {
    let lu = p.length_unit_m();
    let omegas: Vec<f64> = match &am.adapt_frequencies {
        Some(f) => f
            .expand()
            .map_err(CliError::InvalidSpec)?
            .into_iter()
            .map(|v| to_frequency(v, f.unit, lu).k0)
            .collect(),
        None => p.frequencies.iter().map(|f| f.k0).collect(),
    };
    let eps_by_tag = adaptation_eps_by_tag(p, &omegas);
    let eps = move |t: &TetCtx| {
        eps_by_tag
            .get(&t.tag)
            .copied()
            .unwrap_or(c64::new(1.0, 0.0))
    };

    // Face classification by physical tag. Impedance walls are indexed
    // like `impedance_walls` (Leontovich, then Silver-Müller).
    let mut by_tag: BTreeMap<i32, FaceBc> = BTreeMap::new();
    for s in &p.pec {
        by_tag.insert(s.tag, FaceBc::Pec);
    }
    let n_leont = p.leontovich.len();
    for (i, l) in p.leontovich.iter().enumerate() {
        by_tag.insert(l.surface.tag, FaceBc::Impedance(i));
    }
    for (j, s) in p.silver_muller.iter().enumerate() {
        by_tag.insert(s.tag, FaceBc::Impedance(n_leont + j));
    }
    for (i, port) in p.ports.iter().enumerate() {
        by_tag.insert(port.surface.tag, FaceBc::LumpedPort(i));
    }
    // The hybrid wave ports, indexed like `spec.hybrid_ports` below: the
    // loop rebuilds each from the faces tagged as its own on every level
    // and marks them from the port's own accuracy estimates. Every wave
    // port is hybrid here (a geometric one is rejected at load).
    let mut hybrid_ports: Vec<HybridWavePortOpts> = Vec::new();
    for w in &p.wave_ports {
        if let Some(h) = &w.hybrid {
            by_tag.insert(w.surface.tag, FaceBc::HybridPort(hybrid_ports.len()));
            hybrid_ports.push(h.opts);
        }
    }
    let boundary = move |f: &FaceCtx| {
        f.tag
            .and_then(|t| by_tag.get(&t).copied())
            .unwrap_or(FaceBc::Natural)
    };
    let zero_j = |_: &TetCtx, _: [f64; 3]| [c64::new(0.0, 0.0); 3];
    let zero_div = |_: &TetCtx, _: [f64; 3]| c64::new(0.0, 0.0);

    let goal = s_param_goal(am);
    let mut spec = DrivenAdaptSpec::new(
        p.tagged.clone(),
        omegas.first().copied().unwrap_or(0.0),
        &eps,
        &boundary,
        &zero_j,
        &zero_div,
    );
    spec.omegas = omegas;
    spec.surfaces = impedance_walls(p)
        .into_iter()
        .map(|w| -> SurfaceImpedanceModel { w.model })
        .collect();
    spec.lumped_ports = p
        .ports
        .iter()
        .enumerate()
        .map(|(k, port)| LumpedPortSpec {
            e_hat: port.e_hat,
            resistance: port.resistance_ohm / ETA_0_OHM,
            width: port.width,
            length: port.length,
            // An S goal's level solution is the excitation of its input
            // port alone; every other port is a passive termination. This
            // is the adaptation spec only: the final sweep below loads
            // the spec as written, with every `v_inc`.
            v_inc: if goal.is_some_and(|g| g.input_port != k) {
                c64::new(0.0, 0.0)
            } else {
                port.v_inc
            },
        })
        .collect();
    spec.hybrid_ports = hybrid_ports;
    spec.goal = goal;
    spec.solver = solver_mode(p);
    let device = <B as BackendTypes>::Device::default();
    adapt_driven::<B>(&spec, opts, &device).map_err(adapt_error)
}

fn run_eigen(
    p: &Problem,
    am: &AdaptiveMeshSpec,
    opts: &AdaptOptions,
) -> Result<geode_core::adapt::driver::EigenAdaptResult, CliError> {
    let _ = am;
    let target = p.eigen.expect("eigen spec has a resolved eigen section");
    let eps_by_tag: BTreeMap<i32, f64> = p.regions.iter().map(|r| (r.tag, r.eps_r.re)).collect();
    let eps = move |t: &TetCtx| eps_by_tag.get(&t.tag).copied().unwrap_or(1.0);
    let pec_tags: Vec<i32> = p.pec.iter().map(|s| s.tag).collect();
    let boundary = move |f: &FaceCtx| match f.tag {
        Some(t) if pec_tags.contains(&t) => FaceBc::Pec,
        _ => FaceBc::Natural,
    };
    let mut spec = EigenAdaptSpec::new(
        p.tagged.clone(),
        target.sigma(),
        target.n_modes,
        &eps,
        &boundary,
    );
    spec.settings.max_iters = target.max_iters;
    spec.settings.tol = target.tol;
    spec.settings.residual_tol = target.residual_tol;
    let device = <B as BackendTypes>::Device::default();
    adapt_eigen::<B>(&spec, opts, &device).map_err(adapt_error)
}

/// Per-tet `η_T` of the final level: `sqrt(η_T²)`, the maximum over the
/// level's estimates (the worst-case indicator the loop refines on: one per
/// adaptation frequency for a driven run, one per tracked mode for an eigen
/// run). `None` when there is no estimate.
fn per_tet_eta<'a>(
    estimates: impl IntoIterator<Item = &'a geode_core::adapt::estimator::ErrorEstimate>,
) -> Option<Vec<f64>> {
    let mut estimates = estimates.into_iter();
    let first = estimates.next()?;
    let mut eta = vec![0.0_f64; first.eta_t2.len()];
    for e in std::iter::once(first).chain(estimates) {
        for (slot, t2) in eta.iter_mut().zip(&e.eta_t2) {
            *slot = slot.max(t2.max(0.0).sqrt());
        }
    }
    Some(eta)
}

fn adapt_error(e: AdaptError) -> CliError {
    match e {
        AdaptError::AtLevel { source, .. } => adapt_error(*source),
        AdaptError::InvalidOptions(_)
        | AdaptError::InvalidSpec(_)
        | AdaptError::Unsupported(_)
        | AdaptError::InitialMeshOverBudget { .. } => {
            CliError::InvalidSpec(format!("adaptive_mesh: {e}"))
        }
        other => CliError::AdaptiveMesh(other.to_string()),
    }
}

/// How an iteration's `goal_value` is read off the loop's level data.
#[derive(Clone, Copy)]
enum GoalValue {
    EtaRel,
    EigenfrequencyHz { length_unit_m: f64 },
}

/// One solved level of the report. An S goal's level carries its goal
/// data: `goal_value` is the linear magnitude of `S_ij`,
/// `goal_value_complex` the pair and `estimator` the label the core
/// reports for it. Every other level reports `goal_of` and omits both.
fn iteration_of(it: &AdaptIteration, goal_of: GoalValue) -> AdaptiveIteration {
    let s = it.goal.as_ref();
    let goal_value = match s {
        Some(g) => g.value.norm(),
        None => match (goal_of, &it.quantities) {
            (GoalValue::EigenfrequencyHz { length_unit_m }, LevelQuantities::Eigen(modes)) => {
                modes.first().map_or(f64::NAN, |m| {
                    m.lambda.max(0.0).sqrt() * C_M_PER_S
                        / (2.0 * std::f64::consts::PI * length_unit_m)
                })
            }
            _ => it.eta_rel,
        },
    };
    AdaptiveIteration {
        level: it.level,
        n_tets: it.n_tets,
        n_dofs: it.n_dofs,
        estimate: it.eta_rel,
        goal_value,
        goal_value_complex: s.map(|g| [g.value.re, g.value.im]),
        estimator: s.map(|g| g.estimator),
        marked_fraction: it.refinement.as_ref().map(|s| s.marked_fraction),
        min_dihedral_deg: it.min_dihedral_deg,
        pre_asymptotic: it.pre_asymptotic,
        wall_s: it.wall.total_s,
    }
}

fn build_report(
    r: &AdaptReport,
    goal: String,
    goal_of: GoalValue,
    final_p: &Problem,
) -> AdaptiveMeshReport {
    let history: Vec<AdaptiveIteration> = r
        .history
        .iter()
        .map(|it| iteration_of(it, goal_of))
        .collect();
    let mut warnings: Vec<String> = Vec::new();
    if r.stop_reason != StopReason::TargetMet {
        let last = r.last();
        warnings.push(format!(
            "target_error {} not met: stopped with stop_reason `{}` at estimate {:.3e} \
             ({} tets, {} DOFs)",
            r.options.target_rel_error,
            r.stop_reason.name(),
            last.eta_rel,
            last.n_tets,
            last.n_dofs
        ));
    }
    warnings.extend(r.warnings.iter().map(ToString::to_string));
    AdaptiveMeshReport {
        goal,
        history,
        stop_reason: r.stop_reason.name(),
        final_n_tets: final_p.tagged.mesh.n_tets(),
        final_n_dofs: final_p.edges.len(),
        mesh_file: None,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh_spec(goal: AdaptiveGoal) -> AdaptiveMeshSpec {
        AdaptiveMeshSpec {
            target_error: 0.1,
            max_iterations: 2,
            max_dofs: 1_000,
            marking_fraction: 0.3,
            goal,
            adapt_frequencies: None,
            port_grading_depth: 0,
            export_mesh: None,
        }
    }

    #[test]
    fn s_param_goal_marks_by_the_goal_estimate_with_the_requested_fraction() {
        let am = mesh_spec(AdaptiveGoal::SParam([1, 0]));
        assert_eq!(
            s_param_goal(&am),
            Some(DrivenGoal {
                output_port: 1,
                input_port: 0,
            })
        );
        assert_eq!(marking_of(&am), Marking::Goal { theta: 0.3 });
    }

    #[test]
    fn other_goals_mark_by_the_energy_norm() {
        for goal in [
            AdaptiveGoal::Energy,
            AdaptiveGoal::Eigenfrequency,
            AdaptiveGoal::Z0("port".into()),
        ] {
            let am = mesh_spec(goal.clone());
            assert_eq!(s_param_goal(&am), None, "{goal:?}");
            assert_eq!(marking_of(&am), Marking::Dorfler { theta: 0.3 }, "{goal:?}");
        }
    }

    /// A report of `history`, stopped on `max_iterations`.
    fn report(history: Vec<AdaptIteration>) -> AdaptReport {
        AdaptReport {
            history,
            stop_reason: StopReason::MaxIterations,
            warnings: Vec::new(),
            options: AdaptOptions::default(),
            estimator: "energy-norm",
        }
    }

    #[test]
    fn the_z0_goal_and_the_energy_goal_are_named_in_the_report() {
        let am = mesh_spec(AdaptiveGoal::Z0("port_in".into()));
        assert_eq!(driven_goal_name(&am, &report(Vec::new())), "z0");
        let am = mesh_spec(AdaptiveGoal::Energy);
        assert_eq!(driven_goal_name(&am, &report(Vec::new())), "energy");
    }

    #[test]
    fn an_s_goal_is_named_after_the_core_else_after_its_indices() {
        let am = mesh_spec(AdaptiveGoal::SParam([0, 1]));
        let named = GoalLevelData {
            name: "s21".into(),
            ..goal_data("dwr-p2")
        };
        assert_eq!(
            driven_goal_name(&am, &report(vec![level(None), level(Some(named))])),
            "s21"
        );
        assert_eq!(driven_goal_name(&am, &report(vec![level(None)])), "s12");
    }

    fn level(goal: Option<GoalLevelData>) -> AdaptIteration {
        AdaptIteration {
            level: 0,
            n_tets: 324,
            n_dofs: 525,
            eta: 0.5,
            eta_rel: 0.5,
            eta_rel_bracket: None,
            pre_asymptotic: false,
            min_points_per_wavelength: 10.0,
            coverage_complete: true,
            min_dihedral_deg: 60.0,
            quantities: LevelQuantities::Driven(Vec::new()),
            goal,
            refinement: None,
            wall: WallTimes::default(),
        }
    }

    fn goal_data(estimator: &'static str) -> GoalLevelData {
        GoalLevelData {
            name: "s21".to_string(),
            estimator,
            heuristic: estimator == "dwr-product",
            value: c64::new(-3.0, 4.0),
            signed: None,
            eta_sum: 0.1,
        }
    }

    #[test]
    fn s_goal_levels_report_the_magnitude_the_pair_and_the_estimator() {
        for estimator in ["dwr-p2", "dwr-product"] {
            let it = iteration_of(&level(Some(goal_data(estimator))), GoalValue::EtaRel);
            assert!(
                (it.goal_value - 5.0).abs() < 1e-12,
                "{estimator}: {}",
                it.goal_value
            );
            assert_eq!(it.goal_value_complex, Some([-3.0, 4.0]), "{estimator}");
            assert_eq!(it.estimator, Some(estimator));
        }
    }

    #[test]
    fn levels_without_goal_data_carry_no_s_goal_fields() {
        let it = iteration_of(&level(None), GoalValue::EtaRel);
        assert_eq!(it.goal_value, 0.5);
        assert_eq!((it.goal_value_complex, it.estimator), (None, None));
    }
}
