//! `geode eqs`: electro-quasi-static transient or small-signal admittance
//! between named terminals, with optional floating conductors (issue
//! #1494).
//!
//! Wraps [`geode_core::assembly::eqs_transient`]: per-tet `eps` (from
//! `materials[].eps_r`) and `sigma` (`materials[].conductivity_s_m`),
//! terminals as pinned node sets, floating conductors as equipotential
//! unknowns. Exactly one mode per spec: `transient` (θ-method response to
//! the terminal waveforms) or `frequencies` (`Y = G + jωC`).
//!
//! With `mesh.geometry = "axisymmetric"` (issue #1977) a **transient** runs
//! on the tagged 2-D `(r, z)` meridian triangle mesh instead:
//! [`assemble_eqs_axisymmetric`] weighs both the permittivity and the
//! conductance operator by `2π r dr dz`, shell materials come from the
//! dim-2 triangle regions and electrode nodes from the dim-1 boundary
//! curves. The admittance mode stays on the 3-D tetrahedral path (rejected
//! at validation for an axisymmetric mesh).
//!
//! An opt-in periodic pulse-train driver (`transient.pulse_train`, issue
//! #1978) steps a `pulse_train` waveform cycle by cycle, keeps the state
//! across periods and reports whether the sampled interface potential has
//! reached a periodic limit cycle (`transient.pulse_train` in the report).
//!
//! Units: the library integrates in mesh units with `ε` in F/m and `σ` in
//! S/m, so `C` and `K` — hence every current, `G`, `C` and `Y` — carry one
//! factor of the mesh length unit `L` (multiplied back in here); on the
//! meridian mesh the same factor rescales the revolved metric `2π r dr dz`
//! and the gradients `1/L` together. Time and `dt` are in seconds and need
//! no scaling; potentials are in volts; the region-mean `E` scales by
//! `1/L` (cylindrical `[E_r, 0, E_z]` components on a meridian mesh).

use std::path::Path;
use std::time::Instant;

use geode_core::assembly::eqs_transient::{
    EqsCycle, EqsFloating, EqsHistory, EqsOptions, EqsPeriodicHistory, EqsPeriodicOptions,
    EqsRegion, EqsStep, EqsTerminal, assemble_eqs, assemble_eqs_axisymmetric, eqs_admittance,
};

use crate::check::{conductor_summaries, mesh_summary, region_summaries};
use crate::error::{CliError, scaled_matrix};
use crate::problem::EqsPulseTrainTarget;
use crate::problem::{self, EqsMode};
use crate::report::{
    EqsAdmittanceReport, EqsPulseTrainReport, EqsReport, EqsSettingsSummary, EqsSolverStats,
    EqsStepReport, EqsTransientReport, Provenance,
};
use crate::spec::Analysis;

/// Trapezoid `∫ V I dt` over the reported steps, per terminal.
fn trapezoid(t: &[f64], v: &[Vec<f64>], i: &[Vec<f64>], terminal: usize) -> f64 {
    (1..t.len())
        .map(|k| {
            let p0 = v[k - 1][terminal] * i[k - 1][terminal];
            let p1 = v[k][terminal] * i[k][terminal];
            0.5 * (p0 + p1) * (t[k] - t[k - 1])
        })
        .sum()
}

/// Midpoint `∫ V I dt` for the displacement channel: the mean of the two
/// step-end voltages times the step's displacement charge increment
/// `I_disp[k] · Δt` (the solver defines `I_disp[k] = ΔQ_k / Δt` for any θ).
/// Unlike an end-of-step `V I` product, a closed lossless pulse nets to
/// round-off, including for discontinuous edges.
fn midpoint_disp(t: &[f64], v: &[Vec<f64>], i: &[Vec<f64>], terminal: usize) -> f64 {
    (1..t.len())
        .map(|k| {
            let vm = 0.5 * (v[k - 1][terminal] + v[k][terminal]);
            vm * i[k][terminal] * (t[k] - t[k - 1])
        })
        .sum()
}

/// The cycle data of a periodic run that the report carries.
struct Cycles {
    sample_phi_0: Vec<f64>,
    cycles: Vec<EqsCycle>,
    converged: bool,
}

/// Split a periodic history into its step records, region names and cycle
/// data.
fn cycles_of(h: EqsPeriodicHistory) -> (Vec<EqsStep>, Vec<String>, Option<Cycles>) {
    let EqsPeriodicHistory {
        steps,
        region_names,
        sample_phi_0,
        cycles,
        converged,
        ..
    } = h;
    (
        steps,
        region_names,
        Some(Cycles {
            sample_phi_0,
            cycles,
            converged,
        }),
    )
}

/// One time level of the core history in SI units.
fn step_report(s: &EqsStep, scale: f64) -> EqsStepReport {
    EqsStepReport {
        t_s: s.t,
        v: s.v.clone(),
        floating_phi_v: s.floating_phi.clone(),
        i_cond_a: s.i_cond.iter().map(|x| x * scale).collect(),
        i_disp_a: s.i_disp.iter().map(|x| x * scale).collect(),
        floating_current_a: s.floating_current.iter().map(|x| x * scale).collect(),
        region_e_v_m: s
            .region_e
            .iter()
            .map(|e| [e[0] / scale, e[1] / scale, e[2] / scale])
            .collect(),
        charge_residual: s.charge_residual,
    }
}

/// Load, solve and report.
pub fn run(spec_path: &Path, provenance: Provenance) -> Result<EqsReport, CliError> {
    let p = problem::load(spec_path, Some(Analysis::Eqs))?;
    let target = p.eqs.as_ref().expect("eqs spec has a resolved eqs section");
    let mesh = &p.tagged.mesh;
    let scale = p.length_unit_m();
    let element = if p.is_axisymmetric() {
        "p1_tri_axisymmetric"
    } else {
        "p1_tet"
    };

    let terminals: Vec<EqsTerminal> = target
        .terminals
        .iter()
        .map(|c| EqsTerminal {
            name: c.surface.name.clone(),
            nodes: c.nodes.clone(),
        })
        .collect();
    let floating: Vec<EqsFloating> = target
        .floating
        .iter()
        .map(|c| EqsFloating {
            name: c.surface.name.clone(),
            nodes: c.nodes.clone(),
        })
        .collect();

    let t0 = Instant::now();
    let (transient, admittance, method) = match &target.mode {
        EqsMode::Transient {
            dt,
            n_steps,
            theta,
            pulse_train,
        } => {
            let opts = EqsOptions {
                dt: *dt,
                theta: *theta,
            };
            let waveforms: Vec<&crate::spec::WaveformSpec> = target
                .waveforms
                .iter()
                .map(|w| w.as_ref().expect("transient terminals have waveforms"))
                .collect();
            let drive = |t: f64| -> Vec<f64> { waveforms.iter().map(|w| w.eval(t, *dt)).collect() };
            let regions: Vec<EqsRegion> = target
                .regions
                .iter()
                .filter(|r| !r.tets.is_empty())
                .map(|r| EqsRegion {
                    name: r.name.clone(),
                    tets: r.tets.clone(),
                })
                .collect();
            // A single run, or the periodic driver (issue #1978): the same
            // waveform stepped cycle by cycle without resetting the state.
            let periodic = |pt: &EqsPulseTrainTarget| EqsPeriodicOptions {
                steps_per_period: pt.steps_per_period,
                sample_nodes: pt.sample_nodes.clone(),
                tol: pt.tol_v,
                max_cycles: pt.max_cycles,
            };
            let single = |h: EqsHistory| (h.steps, h.region_names, None);
            let (steps, region_names, cycles) = match &p.tagged_tri {
                None => {
                    let sys = assemble_eqs(
                        mesh,
                        &target.eps_f_m,
                        &target.sigma_s_m,
                        &terminals,
                        &floating,
                        opts,
                    )?;
                    match pulse_train {
                        None => single(sys.run(mesh, &drive, *n_steps, &regions)?),
                        Some(pt) => {
                            cycles_of(sys.run_periodic(mesh, &drive, periodic(pt), &regions)?)
                        }
                    }
                }
                Some(tri) => {
                    let sys = assemble_eqs_axisymmetric(
                        &tri.mesh,
                        &target.eps_f_m,
                        &target.sigma_s_m,
                        &terminals,
                        &floating,
                        opts,
                    )?;
                    match pulse_train {
                        None => {
                            single(sys.run_axisymmetric(&tri.mesh, &drive, *n_steps, &regions)?)
                        }
                        Some(pt) => cycles_of(sys.run_periodic_axisymmetric(
                            &tri.mesh,
                            &drive,
                            periodic(pt),
                            &regions,
                        )?),
                    }
                }
            };
            let steps: Vec<EqsStepReport> = steps.iter().map(|s| step_report(s, scale)).collect();
            let finite = |x: &f64| x.is_finite();
            for (k, s) in steps.iter().enumerate() {
                let ok = s.i_cond_a.iter().all(finite)
                    && s.i_disp_a.iter().all(finite)
                    && s.floating_phi_v.iter().all(finite);
                if !ok {
                    return Err(CliError::NonFinite {
                        index: k,
                        what: format!("transient step {k} has a non-finite value"),
                    });
                }
            }
            let t: Vec<f64> = steps.iter().map(|s| s.t_s).collect();
            let v: Vec<Vec<f64>> = steps.iter().map(|s| s.v.clone()).collect();
            let ic: Vec<Vec<f64>> = steps.iter().map(|s| s.i_cond_a.clone()).collect();
            let id: Vec<Vec<f64>> = steps.iter().map(|s| s.i_disp_a.clone()).collect();
            let nt = terminals.len();
            let steps_done = match &cycles {
                Some(c) => {
                    c.cycles.len()
                        * pulse_train
                            .as_ref()
                            .expect("a periodic run has a pulse-train target")
                            .steps_per_period
                }
                None => *n_steps,
            };
            let mut report = EqsTransientReport {
                dt_s: *dt,
                n_steps: steps_done,
                theta: *theta,
                regions: region_names,
                delivered_energy_cond_j: (0..nt).map(|i| trapezoid(&t, &v, &ic, i)).collect(),
                delivered_energy_disp_j: (0..nt).map(|i| midpoint_disp(&t, &v, &id, i)).collect(),
                energy_quadrature: "cond:trapezoid,disp:midpoint",
                steps,
                pulse_train: None,
            };
            if let (Some(pt), Some(c)) = (pulse_train.as_ref(), cycles) {
                report.pulse_train = Some(EqsPulseTrainReport {
                    period_s: pt.period,
                    steps_per_period: pt.steps_per_period,
                    samples: pt.samples.iter().map(|s| s.name.clone()).collect(),
                    n_sample_nodes: pt.sample_nodes.len(),
                    tol_v: pt.tol_v,
                    max_cycles: pt.max_cycles,
                    status: if c.converged {
                        "converged"
                    } else {
                        "cycle_limit"
                    },
                    cycles: c.cycles.len(),
                    cycle_max_change_v: c.cycles.iter().map(|c| c.max_change).collect(),
                    interface_phi_v: std::iter::once(c.sample_phi_0)
                        .chain(c.cycles.iter().map(|c| c.sample_phi.clone()))
                        .collect(),
                });
            }
            (Some(report), None, "theta_method")
        }
        EqsMode::Frequencies(freqs) => {
            if p.tagged_tri.is_some() {
                return Err(CliError::InvalidSpec(
                    "mesh.geometry = \"axisymmetric\" supports only `eqs.transient`: the \
                     small-signal admittance (`eqs.frequencies`) is a 3-D tetrahedral path"
                        .into(),
                ));
            }
            let mut out = Vec::with_capacity(freqs.len());
            for &f in freqs {
                let omega = 2.0 * std::f64::consts::PI * f;
                let y = eqs_admittance(
                    mesh,
                    &target.eps_f_m,
                    &target.sigma_s_m,
                    &terminals,
                    &floating,
                    omega,
                )?;
                let g = scaled_matrix(&y.y_re, scale, "admittance")?;
                let y_im = scaled_matrix(&y.y_im, scale, "admittance")?;
                let c_farad = (omega > 0.0).then(|| {
                    y_im.iter()
                        .map(|row| row.iter().map(|x| x / omega).collect())
                        .collect()
                });
                out.push(EqsAdmittanceReport {
                    frequency_hz: f,
                    omega_rad_s: omega,
                    g_siemens: g,
                    y_im_siemens: y_im,
                    c_farad,
                });
            }
            (None, Some(out), "complex_block")
        }
    };
    let wall_time_s = t0.elapsed().as_secs_f64();

    Ok(EqsReport {
        provenance,
        kind: "eqs",
        status: "ok",
        mesh: mesh_summary(&p),
        regions: region_summaries(&p),
        eqs: EqsSettingsSummary {
            terminals: conductor_summaries(&target.terminals),
            floating: conductor_summaries(&target.floating),
            mode: if transient.is_some() {
                "transient"
            } else {
                "admittance"
            },
            element,
            n_dof: p.n_mesh_nodes(),
        },
        terminals: target
            .terminals
            .iter()
            .map(|c| c.surface.name.clone())
            .collect(),
        floating: target
            .floating
            .iter()
            .map(|c| c.surface.name.clone())
            .collect(),
        transient,
        admittance,
        solver: EqsSolverStats {
            method,
            inner: "direct_lu",
            wall_time_s,
        },
    })
}
