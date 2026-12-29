//! `geode thermal` and `geode self-heating`: steady heat conduction and
//! electro-thermal Joule self-heating (issue #1804).
//!
//! Wraps [`geode_core::assembly::thermal`]. Unlike the other static
//! commands, the mesh coordinates are converted to **metres** before the
//! core is called (`mesh.length_unit_m`), so conductivities (W/m/K, S/m),
//! sources (W/m³), voltages and every integrated power are plain SI with
//! no per-quantity length factors.

use std::f64::consts::FRAC_1_SQRT_2;
use std::path::Path;
use std::time::Instant;

use geode_core::assembly::conduction::ConductionTerminal;
use geode_core::assembly::electrostatic::tet_p1_local;
use geode_core::assembly::thermal::{
    PicardOptions, PicardStatus, ThermalDirichlet, ThermalOptions, solve_self_heating,
    solve_thermal,
};
use geode_core::assembly::thermoelastic::solve_thermoelastic;
use geode_core::mesh::TetMesh;

use crate::check::{conductor_summaries, mesh_summary};
use crate::electromigration;
use crate::error::CliError;
use crate::export::OutDir;
use crate::problem::stress::StressTarget;
use crate::problem::{self, FixedTemperature, HeatRegion, Problem};
use crate::report::{
    ElectromigrationSummary, FixedTemperatureSummary, HeatRegionSummary, HeatSolverStats,
    Provenance, RegionStress, SelfHeatingReport, SelfHeatingSettingsSummary, StressSummary,
    ThermalReport, ThermalSettingsSummary,
};
use crate::spec::Analysis;

/// The tet mesh with node coordinates converted from mesh units to metres.
fn mesh_in_metres(p: &Problem) -> TetMesh {
    let scale = p.length_unit_m();
    let mut mesh = p.tagged.mesh.clone();
    for n in &mut mesh.nodes {
        *n = [n[0] * scale, n[1] * scale, n[2] * scale];
    }
    mesh
}

fn dirichlet(fixed: &[FixedTemperature]) -> Vec<ThermalDirichlet> {
    fixed
        .iter()
        .map(|f| ThermalDirichlet {
            nodes: f.conductor.nodes.clone(),
            temperature: f.temperature_k,
        })
        .collect()
}

fn fixed_summaries(fixed: &[FixedTemperature]) -> Vec<FixedTemperatureSummary> {
    fixed
        .iter()
        .map(|f| FixedTemperatureSummary {
            physical_group: f.conductor.surface.name.clone(),
            tag: f.conductor.surface.tag,
            n_triangles: f.conductor.surface.triangles.len(),
            n_nodes: f.conductor.nodes.len(),
            temperature_k: f.temperature_k,
        })
        .collect()
}

fn region_summaries(regions: &[HeatRegion]) -> Vec<HeatRegionSummary> {
    regions
        .iter()
        .map(|r| HeatRegionSummary {
            physical_group: r.name.clone(),
            tag: r.tag,
            n_tets: r.n_tets,
        })
        .collect()
}

/// Distinct nodes pinned by the fixed-temperature surfaces.
fn n_pinned(fixed: &[FixedTemperature]) -> usize {
    let mut nodes: Vec<u32> = fixed
        .iter()
        .flat_map(|f| f.conductor.nodes.iter().copied())
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes.len()
}

/// `geode thermal`: load, solve and report.
pub fn run(
    spec_path: &Path,
    provenance: Provenance,
    outdir: Option<&Path>,
) -> Result<ThermalReport, CliError> {
    let p = problem::load(spec_path, Some(Analysis::Thermal))?;
    let target = p
        .thermal
        .as_ref()
        .expect("thermal spec has a resolved thermal section");
    let mesh = mesh_in_metres(&p);
    let n_nodes = mesh.n_nodes();

    let t0 = Instant::now();
    let sol = solve_thermal(
        &mesh,
        &target.k_w_m_k,
        &target.q_w_m3,
        &dirichlet(&target.fixed),
        ThermalOptions::default(),
    )?;
    let min = sol
        .temperature
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max = sol
        .temperature
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let stress = target
        .stress
        .as_ref()
        .map(|s| evaluate_stress(s, &mesh, &target.regions, &sol.temperature, outdir))
        .transpose()?;
    let wall_time_s = t0.elapsed().as_secs_f64();
    Ok(ThermalReport {
        stress,
        provenance,
        kind: "thermal",
        status: "ok",
        mesh: mesh_summary(&p),
        regions: region_summaries(&target.regions),
        thermal: ThermalSettingsSummary {
            fixed_temperatures: fixed_summaries(&target.fixed),
            element: "p1_tet",
            n_dof: n_nodes,
            n_free_dof: n_nodes - n_pinned(&target.fixed),
        },
        min_temperature_k: min,
        max_temperature_k: max,
        source_power_w: sol.power_source,
        boundary_power_w: sol.boundary_heat,
        energy_rel_mismatch: sol.energy_rel_mismatch,
        temperature_k: sol.temperature,
        solver: HeatSolverStats {
            method: "p1_galerkin",
            inner: "direct_lu",
            max_rel_residual: Some(sol.residual),
            wall_time_s,
        },
    })
}

/// `geode self-heating`: load, iterate and report.
pub fn run_self_heating(
    spec_path: &Path,
    provenance: Provenance,
    outdir: Option<&Path>,
) -> Result<SelfHeatingReport, CliError> {
    let p = problem::load(spec_path, Some(Analysis::SelfHeating))?;
    let target = p
        .self_heating
        .as_ref()
        .expect("self-heating spec has a resolved self_heating section");
    let picard = &p
        .spec
        .self_heating
        .as_ref()
        .expect("self-heating spec has a self_heating section")
        .picard;
    let mesh = mesh_in_metres(&p);
    let n_nodes = mesh.n_nodes();

    let defaults = PicardOptions::default();
    let opts = PicardOptions {
        relaxation: picard.relaxation.unwrap_or(defaults.relaxation),
        tol: picard.tol_k.unwrap_or(defaults.tol),
        max_iter: picard.max_iter.unwrap_or(defaults.max_iter),
        runaway_growth_iters: picard
            .runaway_growth_iters
            .unwrap_or(defaults.runaway_growth_iters),
        t_max: picard.t_max_k.unwrap_or(defaults.t_max),
        ..defaults
    };

    let terminals: Vec<ConductionTerminal> = target
        .terminals
        .iter()
        .map(|t| ConductionTerminal {
            name: t.surface.name.clone(),
            nodes: t.nodes.clone(),
            r_ext: None,
        })
        .collect();
    let laws = &target.sigma_law;
    let kk = &target.k_w_m_k;
    // `σ = σ_ref / (1 + α (T − T_ref))`; a non-positive denominator is a
    // non-physical law, reported as the core's non-finite-σ runaway.
    let sigma_of_t = |t: usize, temp: f64| {
        let l = &laws[t];
        let d = 1.0 + l.alpha_per_k * (temp - l.t_ref_k);
        if d > 0.0 {
            l.sigma_ref_s_m / d
        } else {
            f64::INFINITY
        }
    };
    let k_of_t = |t: usize, _temp: f64, _sigma: f64| kk[t];

    let t0 = Instant::now();
    let res = solve_self_heating(
        &mesh,
        &terminals,
        &target.voltages_v,
        &dirichlet(&target.fixed),
        target.t_initial_k,
        sigma_of_t,
        k_of_t,
        opts,
    )?;
    let termination = match res.status {
        PicardStatus::Converged => "converged",
        PicardStatus::NotConverged => "not_converged",
        PicardStatus::Runaway => "runaway",
    };
    let peak = res
        .temperature
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let lines = &p
        .spec
        .self_heating
        .as_ref()
        .expect("self-heating spec has a self_heating section")
        .electromigration;
    let electromigration = if lines.is_empty() {
        None
    } else {
        // Only a converged run is usable: the core also returns a
        // conduction solution (the last finite iterate) on the other two.
        Some(match (res.status, res.conduction.as_ref()) {
            (PicardStatus::Converged, Some(c)) => electromigration::evaluate(
                &mesh,
                &p.tagged.tet_physical_tags,
                target,
                lines,
                &c.j,
                &res.temperature,
            )?,
            _ => ElectromigrationSummary::NotEvaluated {
                reason: termination,
            },
        })
    };
    let stress = match &target.stress {
        None => None,
        Some(s) if matches!(res.status, PicardStatus::Converged) => Some(evaluate_stress(
            s,
            &mesh,
            &target.regions,
            &res.temperature,
            outdir,
        )?),
        Some(_) => Some(StressSummary::NotEvaluated {
            reason: termination,
        }),
    };
    let wall_time_s = t0.elapsed().as_secs_f64();
    Ok(SelfHeatingReport {
        stress,
        provenance,
        kind: "self_heating",
        status: "ok",
        mesh: mesh_summary(&p),
        regions: region_summaries(&target.regions),
        self_heating: SelfHeatingSettingsSummary {
            terminals: conductor_summaries(&target.terminals),
            voltages_v: target.voltages_v.clone(),
            fixed_temperatures: fixed_summaries(&target.fixed),
            initial_temperature_k: target.t_initial_k,
            relaxation: opts.relaxation,
            tol_k: opts.tol,
            max_iter: opts.max_iter,
            runaway_growth_iters: opts.runaway_growth_iters,
            t_max_k: opts.t_max,
            element: "p1_tet",
            n_dof: n_nodes,
        },
        termination,
        iterations: res.iterations,
        update_history_k: res.history,
        has_thermal_solution: res.thermal.is_some(),
        peak_temperature_k: peak,
        source_power_w: res.thermal.as_ref().map(|t| t.power_source),
        boundary_power_w: res.thermal.as_ref().map(|t| t.boundary_heat),
        energy_rel_mismatch: res.thermal.as_ref().map(|t| t.energy_rel_mismatch),
        terminal_current_a: res.conduction.as_ref().map(|c| c.terminal_current.clone()),
        electromigration,
        temperature_k: res.temperature,
        solver: HeatSolverStats {
            method: "picard_p1_galerkin",
            inner: "direct_lu",
            max_rel_residual: res.thermal.as_ref().map(|t| t.residual),
            wall_time_s,
        },
    })
}

fn evaluate_stress(
    target: &StressTarget,
    mesh: &TetMesh,
    regions: &[HeatRegion],
    temperature: &[f64],
    outdir: Option<&Path>,
) -> Result<StressSummary, CliError> {
    let sol = solve_thermoelastic(
        mesh,
        &target.materials,
        temperature,
        target.t_ref_k,
        &target.constraints,
    )?;
    let mut stats: Vec<_> = regions
        .iter()
        .map(|r| RegionStress {
            physical_group: r.name.clone(),
            mean_stress_pa: [0.; 6],
            hydrostatic_range_pa: [f64::INFINITY, f64::NEG_INFINITY],
            von_mises_range_pa: [f64::INFINITY, f64::NEG_INFINITY],
        })
        .collect();
    let mut volumes = vec![0.; regions.len()];
    for (i, tet) in mesh.tets.iter().enumerate() {
        let region = target.region_index[i];
        let r = &mut stats[region];
        let (_, _, vol) = tet_p1_local(&tet.map(|n| mesh.nodes[n as usize]));
        volumes[region] += vol;
        let stress = sol.stress[i];
        check_finite(stress, "stress tensor at tetrahedron", i)?;
        for (sum, value) in r.mean_stress_pa.iter_mut().zip(stress) {
            *sum += vol * value;
        }
        for (range, v, quantity) in [
            (
                &mut r.hydrostatic_range_pa,
                sol.hydrostatic_stress[i],
                "hydrostatic stress",
            ),
            (
                &mut r.von_mises_range_pa,
                von_mises(stress),
                "von Mises stress",
            ),
        ] {
            check_finite([v], quantity, i)?;
            range[0] = range[0].min(v);
            range[1] = range[1].max(v);
        }
    }
    for (i, (r, vol)) in stats.iter_mut().zip(volumes).enumerate() {
        for v in &mut r.mean_stress_pa {
            *v /= vol;
        }
        check_finite(r.mean_stress_pa, "mean stress in region", i)?;
    }
    let mut max_displacement_m = 0.0_f64;
    for (i, &[x, y, z]) in sol.displacement.iter().enumerate() {
        let magnitude = x.hypot(y).hypot(z);
        check_finite([x, y, z, magnitude], "displacement at node", i)?;
        max_displacement_m = max_displacement_m.max(magnitude);
    }
    let fields_file = OutDir::create_opt(outdir)?
        .map(|dir| dir.write_stress(mesh, &sol.displacement, &sol.stress))
        .transpose()?;
    Ok(StressSummary::Evaluated {
        max_displacement_m,
        regions: stats,
        warning: "Pointwise maxima at re-entrant corners or material edges depend on the mesh.",
        fields_file,
    })
}

fn check_finite(
    values: impl IntoIterator<Item = f64>,
    quantity: &'static str,
    index: usize,
) -> Result<(), CliError> {
    if values.into_iter().all(f64::is_finite) {
        Ok(())
    } else {
        Err(CliError::NonFiniteThermoelastic { quantity, index })
    }
}

fn von_mises([xx, yy, zz, yz, xz, xy]: [f64; 6]) -> f64 {
    let normal = |a: f64, b: f64| {
        let diff = a - b;
        if diff.is_finite() {
            diff * FRAC_1_SQRT_2
        } else {
            // Even an overflowing difference can have a finite weighted value.
            a * FRAC_1_SQRT_2 - b * FRAC_1_SQRT_2
        }
    };
    let shear = 3.0_f64.sqrt();
    // hypot scales its arguments before squaring to avoid intermediate
    // overflow and underflow.
    [
        normal(xx, yy),
        normal(yy, zz),
        normal(zz, xx),
        shear * yz,
        shear * xz,
        shear * xy,
    ]
    .into_iter()
    .fold(0.0, f64::hypot)
}
