//! `geode conduction`: DC terminal conductance matrix between named
//! terminal surfaces (issue #1479).
//!
//! Wraps [`geode_core::assembly::conduction`]: each `conduction.terminals`
//! physical group's tagged faces (3-D) or lines (meridian) form a Dirichlet node set (or, with
//! `conduction.r_ext`, a node set held through a lumped resistance), the
//! per-element conductivity comes from `materials[].conductivity_s_m`
//! (unlisted regions are insulating), and one unit-voltage solve per
//! terminal gives `G` (`I_i = Σ_j G_ij V_j`).
//!
//! **Operating point.** The reported terminal currents, total power and
//! power balance are for the **first terminal at 1 V and every other
//! terminal at 0 V**.
//!
//! Units: the library integrates in mesh units with `σ` in S/m, so `G`,
//! currents and power carry one factor of the mesh length unit `L`
//! (multiplied back in here); an `r_ext` of `R` Ω enters the library as
//! `R·L`. `J` scales by `1/L` and the Joule density by `1/L²`.

use std::path::Path;
use std::time::Instant;

use geode_core::assembly::conduction::{
    ConductionOptions, ConductionTerminal, assemble_conduction, assemble_conduction_axisymmetric,
};
use geode_core::postproc::peak_field::{
    ConductionWindowPeak as CoreWindowPeak, conduction_window_peaks,
};

use crate::check::{conductor_summaries, mesh_summary, region_summaries};
use crate::error::{CliError, scaled_matrix};
use crate::export::OutDir;
use crate::problem;
use crate::report::{
    ConductionReport, ConductionSettingsSummary, ConductionSolverStats, ConductionWindowPeak,
    ConductionWindowedPeaks, Provenance,
};
use crate::spec::Analysis;

/// Name of the per-element field file written under `--outdir`.
pub const FIELDS_FILE_NAME: &str = "conduction_fields.vtu";

/// Optional windowed-peak inputs (`--window-edge-m` plus its two
/// references, issue #1496): all three come as a group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowOpts {
    /// Cube edge of the averaging window, metres.
    pub edge_m: f64,
    /// Reference current density (A/m²) for the current-density ratios.
    pub j_ref_a_m2: f64,
    /// Reference Joule density (W/m³) for the Joule ratio.
    pub joule_ref_w_m3: f64,
}

/// Load, solve and report.
pub fn run(
    spec_path: &Path,
    provenance: Provenance,
    outdir: Option<&Path>,
    window: Option<WindowOpts>,
) -> Result<ConductionReport, CliError> {
    // Create `--outdir` up front so an unwritable path fails before the solve.
    let out = OutDir::create_opt(outdir)?;
    let p = problem::load(spec_path, Some(Analysis::Conduction))?;
    let target = p
        .conduction
        .as_ref()
        .expect("conduction spec has a resolved conduction section");
    let mesh = &p.tagged.mesh;
    let scale = p.length_unit_m();

    let terminals: Vec<ConductionTerminal> = target
        .terminals
        .iter()
        .zip(&target.r_ext)
        .map(|(t, r)| ConductionTerminal {
            name: t.surface.name.clone(),
            nodes: t.nodes.clone(),
            r_ext: r.map(|r| r * scale),
        })
        .collect();

    let t0 = Instant::now();
    let opts = ConductionOptions::default();
    let (gm, sol, gradients) = if let Some(tri) = &p.tagged_tri {
        if window.is_some() || out.is_some() {
            return Err(CliError::InvalidSpec(
                "--window-edge-m and --outdir require a 3-D conduction mesh".into(),
            ));
        }
        let (gm, sol) =
            assemble_conduction_axisymmetric(&tri.mesh, &target.sigma_s_m, &terminals, opts)?
                .conductance_matrix_with_first_solution(&tri.mesh)?;
        (gm, sol, None)
    } else {
        let sys = assemble_conduction(mesh, &target.sigma_s_m, &terminals, opts)?;
        if let Some(sens) = &p.sensitivity {
            // Label only the requested regions, in parameter order.
            let mut labels = vec![None; sens.n_regions];
            for (k, prm) in sens.parameters.iter().enumerate() {
                labels[prm.region] = Some(k);
            }
            let regions: Vec<_> = sens.region_of_tet.iter().map(|&r| labels[r]).collect();
            let result = if terminals.len() == 2 {
                sys.conductance_sensitivity_for_resistance(mesh, &regions, sens.parameters.len())?
            } else {
                sys.conductance_sensitivity(mesh, &regions, sens.parameters.len())?
            };
            (result.matrix, result.first, Some((sens, result.dg_dsigma)))
        } else {
            let (gm, sol) = sys.conductance_matrix_with_first_solution(mesh)?;
            (gm, sol, None)
        }
    };
    let wall_time_s = t0.elapsed().as_secs_f64();

    let mut v = vec![0.0; terminals.len()];
    v[0] = 1.0;

    let g_siemens = scaled_matrix(&gm.g, scale, "conductance")?;
    // Report a resistance only when a conducting path links the two
    // terminals. With no path the transfer conductance is zero while the
    // diagonal can hold a roundoff-level positive residue whose
    // reciprocal is a meaningless finite "resistance".
    let resistance_ohm = (terminals.len() == 2
        && g_siemens[0][0] > 0.0
        && -0.5 * (g_siemens[0][1] + g_siemens[1][0]) > 1e-9 * g_siemens[0][0])
        .then(|| g_siemens[0][0].recip())
        .filter(|r| r.is_finite());
    let (sensitivities, resistance_sensitivities) = if let Some((sens, dg)) = gradients {
        let (g, r) =
            crate::sensitivity::conduction(&p, sens, &terminals, &g_siemens, resistance_ohm, &dg)?;
        (Some(g), r)
    } else {
        (None, None)
    };
    let terminal_current_a: Vec<f64> = sol.terminal_current.iter().map(|i| i * scale).collect();
    let n_nodes = p.n_mesh_nodes();
    let n_pinned: usize = target
        .terminals
        .iter()
        .zip(&target.r_ext)
        .filter(|(_, r)| r.is_none())
        .map(|(t, _)| t.nodes.len())
        .sum();
    let settings = ConductionSettingsSummary {
        terminals: conductor_summaries(&target.terminals),
        r_ext_ohm: target.r_ext.clone(),
        operating_point_v: v,
        element: if p.is_axisymmetric() {
            "p1_tri_axisymmetric"
        } else {
            "p1_tet"
        },
        n_dof: n_nodes,
        n_free_dof: n_nodes - n_pinned,
        n_solves: terminals.len(),
    };
    let max_j_a_m2 = sol
        .j
        .iter()
        .map(|j| (j[0] * j[0] + j[1] * j[1] + j[2] * j[2]).sqrt())
        .fold(0.0, f64::max)
        / scale;
    let max_joule_w_m3 = sol.joule_density.iter().copied().fold(0.0, f64::max) / (scale * scale);

    let fields_file = out
        .as_ref()
        .map(|o| {
            let j_si: Vec<[f64; 3]> = sol
                .j
                .iter()
                .map(|j| [j[0] / scale, j[1] / scale, j[2] / scale])
                .collect();
            let joule_si: Vec<f64> = sol
                .joule_density
                .iter()
                .map(|q| q / (scale * scale))
                .collect();
            o.write_cell_fields(FIELDS_FILE_NAME, mesh, &j_si, &joule_si, &target.sigma_s_m)
        })
        .transpose()?;

    let windowed_peaks = window
        .map(|w| {
            if !(w.edge_m.is_finite() && w.edge_m > 0.0) {
                return Err(CliError::InvalidSpec(format!(
                    "--window-edge-m must be finite and > 0, got {}",
                    w.edge_m
                )));
            }
            for (name, r, unit) in [
                ("--j-ref-a-m2", w.j_ref_a_m2, "A/m^2"),
                ("--joule-ref-w-m3", w.joule_ref_w_m3, "W/m^3"),
            ] {
                if !(r.is_finite() && r > 0.0) {
                    return Err(CliError::InvalidSpec(format!(
                        "{name} must be finite and > 0 {unit}, got {r}"
                    )));
                }
            }
            // The window is physical and fixed across refinements: metres
            // in, mesh units for the library observable.
            let conducting: Vec<bool> = target.sigma_s_m.iter().map(|&s| s > 0.0).collect();
            let peaks = conduction_window_peaks(
                mesh,
                &sol.j,
                &sol.joule_density,
                &conducting,
                w.edge_m / scale,
            )
            .map_err(|e| CliError::InvalidSpec(format!("windowed peaks: {e}")))?;
            let peak = |metric, wp: CoreWindowPeak, unit_scale: f64, r: f64| {
                let value = wp.value / unit_scale;
                ConductionWindowPeak {
                    metric,
                    reference_ratio: value / r,
                    value,
                    location_m: [
                        wp.location[0] * scale,
                        wp.location[1] * scale,
                        wp.location[2] * scale,
                    ],
                    conducting_volume_fraction: wp.coverage_fraction,
                    undersampled: wp.undersampled,
                }
            };
            Ok(ConductionWindowedPeaks {
                window_edge_m: w.edge_m,
                normalization: "conductor_intersection",
                j_ref_a_m2: w.j_ref_a_m2,
                joule_ref_w_m3: w.joule_ref_w_m3,
                peaks: vec![
                    peak("vector_mean", peaks.vector_mean, scale, w.j_ref_a_m2),
                    peak("magnitude_mean", peaks.magnitude_mean, scale, w.j_ref_a_m2),
                    peak("magnitude_rms", peaks.magnitude_rms, scale, w.j_ref_a_m2),
                    peak(
                        "joule_mean",
                        peaks.joule_mean,
                        scale * scale,
                        w.joule_ref_w_m3,
                    ),
                ],
            })
        })
        .transpose()?;

    Ok(ConductionReport {
        provenance,
        kind: "conduction",
        status: "ok",
        mesh: mesh_summary(&p),
        regions: region_summaries(&p),
        conduction: settings,
        terminals: gm.names.clone(),
        resistance_ohm,
        sensitivities,
        resistance_sensitivities,
        g_siemens,
        max_rel_asymmetry: gm.max_rel_asymmetry(),
        max_rel_row_sum: gm.max_rel_row_sum(),
        terminal_current_a,
        total_power_w: sol.power_volume * scale + sol.power_resistors * scale,
        power_balance_rel_error: sol.power_rel_mismatch,
        max_current_density_a_m2: max_j_a_m2,
        max_joule_density_w_m3: max_joule_w_m3,
        per_element_fields: if fields_file.is_some() {
            "exported: see `fields_file`"
        } else if p.is_axisymmetric() {
            "not_exported: axisymmetric meridian fields"
        } else {
            "not_exported: pass `--outdir DIR` to write the per-element fields"
        },
        fields_file,
        windowed_peaks,
        solver: ConductionSolverStats {
            method: "gradient_energy",
            inner: "direct_lu_jacobi_scaled",
            max_rel_residual: gm.max_residual,
            wall_time_s,
        },
    })
}
