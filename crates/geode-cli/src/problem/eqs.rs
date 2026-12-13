//! EQS-spec validation and resolution (issue #1494).

use super::*;
use crate::spec::{EqsPulseTrainSpec, EqsSpec, EqsTransientSpec, WaveformSpec};

/// Upper bound on `transient` steps (the history is held in memory).
const MAX_EQS_STEPS: usize = 1_000_000;
/// Relative tolerance for `t_end` being an integer multiple of `dt`.
const END_TIME_REL_TOL: f64 = 1e-9;

fn finite_nonneg(what: &str, x: f64) -> Result<(), CliError> {
    if x.is_finite() && x >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{what} must be finite and >= 0 (got {x})")))
    }
}

/// The five pulse-shape fields shared by the `pulse` and `pulse_train`
/// waveform kinds: times finite and `>= 0`, level finite.
fn validate_pulse_shape(
    at: &str,
    delay: f64,
    rise: f64,
    width: f64,
    fall: f64,
    v: f64,
) -> Result<(), CliError> {
    finite_nonneg(&format!("{at}.delay"), delay)?;
    finite_nonneg(&format!("{at}.rise"), rise)?;
    finite_nonneg(&format!("{at}.width"), width)?;
    finite_nonneg(&format!("{at}.fall"), fall)?;
    if !v.is_finite() {
        return Err(invalid(format!("{at}.v must be finite (got {v})")));
    }
    Ok(())
}

fn validate_waveform(terminal: &str, w: &WaveformSpec) -> Result<(), CliError> {
    let at = format!("eqs.terminals[{terminal}].waveform");
    match w {
        WaveformSpec::Step { t0, v } => {
            finite_nonneg(&format!("{at}.t0"), *t0)?;
            if !v.is_finite() {
                return Err(invalid(format!("{at}.v must be finite (got {v})")));
            }
        }
        WaveformSpec::Pulse {
            delay,
            rise,
            width,
            fall,
            v,
        } => validate_pulse_shape(&at, *delay, *rise, *width, *fall, *v)?,
        WaveformSpec::PulseTrain {
            period,
            delay,
            rise,
            width,
            fall,
            v,
        } => {
            if !(period.is_finite() && *period > 0.0) {
                return Err(invalid(format!(
                    "{at}.period must be finite and > 0 (got {period})"
                )));
            }
            validate_pulse_shape(&at, *delay, *rise, *width, *fall, *v)?;
            let end = delay + rise + width + fall;
            if end > period * (1.0 + END_TIME_REL_TOL) {
                return Err(invalid(format!(
                    "{at}: the pulse ends at {end} s, after its period {period} s — shorten the \
                     pulse or lengthen the period so one period holds the whole pulse"
                )));
            }
        }
        WaveformSpec::Pl { points } => {
            if points.is_empty() {
                return Err(invalid(format!("{at}.points must have at least one point")));
            }
            for (i, p) in points.iter().enumerate() {
                if !(p[0].is_finite() && p[1].is_finite()) {
                    return Err(invalid(format!(
                        "{at}.points[{i}] must be finite (got [{}, {}])",
                        p[0], p[1]
                    )));
                }
                if i > 0 && p[0] <= points[i - 1][0] {
                    return Err(invalid(format!(
                        "{at}.points times must be strictly increasing: points[{i}] has t = {} \
                         after t = {}",
                        p[0],
                        points[i - 1][0]
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Validate the drives for a limit-cycle run and return their common period.
fn pulse_train_period(e: &EqsSpec, t: &EqsTransientSpec) -> Result<Option<f64>, CliError> {
    if t.pulse_train.is_none() {
        return Ok(None);
    }
    let mut first: Option<(&str, f64)> = None;
    for term in &e.terminals {
        if let Some(WaveformSpec::PulseTrain { period, .. }) = &term.waveform {
            match first {
                Some((name, p0)) if p0 != *period => {
                    return Err(invalid(format!(
                        "eqs.terminals[{name}] and eqs.terminals[{}] have `pulse_train` periods \
                         {p0} and {period}: the pulse-train driver runs one period",
                        term.name
                    )));
                }
                Some(_) => {}
                None => first = Some((&term.name, *period)),
            }
        }
    }
    let (_, period) = first.ok_or_else(needs_pulse_train_waveform)?;
    for term in &e.terminals {
        let periodic = match &term.waveform {
            Some(WaveformSpec::PulseTrain { .. }) => true,
            Some(WaveformSpec::Step { t0, v }) => *t0 == 0.0 || *v == 0.0,
            Some(WaveformSpec::Pulse { v, .. }) => *v == 0.0,
            Some(WaveformSpec::Pl { points }) => points.windows(2).all(|p| p[0][1] == p[1][1]),
            None => false,
        };
        if !periodic {
            return Err(invalid(format!(
                "eqs.terminals[{}]: a periodic run requires a pulse train or a constant bias",
                term.name
            )));
        }
    }
    Ok(Some(period))
}

/// The rejection of a `transient.pulse_train` block without a
/// `pulse_train` waveform to drive it.
fn needs_pulse_train_waveform() -> CliError {
    invalid(
        "eqs.transient.pulse_train needs a `pulse_train` waveform on a terminal: its `period` \
         is the driver's period",
    )
}

/// Steps per cycle of a `pulse_train` transient: `n_steps`, or
/// `round(period / dt)`. `None` when the step is missing or ambiguous, which
/// the caller's own `dt` / `n_steps` rules report.
fn steps_per_period(t: &EqsTransientSpec, period: f64) -> Option<usize> {
    match (t.dt, t.n_steps) {
        (Some(dt), _) => Some((period / dt).round() as usize),
        (None, Some(n)) => Some(n),
        (None, None) => None,
    }
}

/// Rules of the `transient.pulse_train` block (issue #1978): the time grid
/// puts every cycle end on a time level, and the sample set, tolerance and
/// cycle limit are usable.
fn validate_pulse_train(
    period: f64,
    t: &EqsTransientSpec,
    p: &EqsPulseTrainSpec,
) -> Result<(), CliError> {
    let at = "eqs.transient.pulse_train";
    if t.t_end.is_some() {
        return Err(invalid(format!(
            "{at} takes no `t_end`: the run ends when the per-cycle change is within `tol_v`, or \
             after `max_cycles`"
        )));
    }
    if p.samples.is_empty() {
        return Err(invalid(format!(
            "{at}.samples must name at least one boundary group whose free nodes are sampled"
        )));
    }
    if !(p.tol_v.is_finite() && p.tol_v >= 0.0) {
        return Err(invalid(format!(
            "{at}.tol_v must be finite and >= 0 (got {})",
            p.tol_v
        )));
    }
    if !(1..=MAX_EQS_STEPS).contains(&p.max_cycles) {
        return Err(invalid(format!(
            "{at}.max_cycles must be in [1, {MAX_EQS_STEPS}] (got {})",
            p.max_cycles
        )));
    }
    if let Some(n) = steps_per_period(t, period)
        && n.saturating_mul(p.max_cycles) > MAX_EQS_STEPS
    {
        return Err(invalid(format!(
            "{at}: {n} steps per cycle x max_cycles = {} is more than the {MAX_EQS_STEPS} steps \
             a transient may take",
            p.max_cycles
        )));
    }
    Ok(())
}

/// EQS-spec rules (scalar, before the mesh is read): the solve is a
/// real-material quasi-static one, so anything that only has meaning for a
/// full-wave solve is rejected rather than silently ignored.
pub(super) fn validate_eqs(spec: &ProblemSpec) -> Result<(), CliError> {
    let e = spec.eqs.as_ref().expect("eqs spec has an eqs section");
    if e.terminals.is_empty() {
        let boundary = match spec.mesh.geometry {
            MeshGeometry::ThreeD => "surface (a dimension-2 physical group)",
            MeshGeometry::Axisymmetric => "curve (a dimension-1 physical group)",
        };
        return Err(invalid(format!(
            "eqs.terminals must name at least one driven terminal {boundary}"
        )));
    }
    let mut seen: Vec<&str> = Vec::new();
    for n in e
        .terminals
        .iter()
        .map(|t| t.name.as_str())
        .chain(e.floating.iter().map(String::as_str))
    {
        if seen.contains(&n) {
            return Err(invalid(format!(
                "eqs: `{n}` appears more than once among terminals / floating conductors"
            )));
        }
        seen.push(n);
    }
    match (&e.transient, &e.frequencies) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "eqs must have exactly one of `transient` and `frequencies`, not both",
            ));
        }
        (None, None) => {
            return Err(invalid(
                "eqs needs a mode: give exactly one of `transient` (time domain) and \
                 `frequencies` (small-signal admittance)",
            ));
        }
        (Some(t), None) => {
            for term in &e.terminals {
                match &term.waveform {
                    Some(w) => validate_waveform(&term.name, w)?,
                    None => {
                        return Err(invalid(format!(
                            "eqs.terminals[{}] has no `waveform`: a transient needs a drive \
                             waveform on every terminal",
                            term.name
                        )));
                    }
                }
            }
            let period = pulse_train_period(e, t)?;
            if let Some(t_end) = t.t_end {
                if !(t_end.is_finite() && t_end > 0.0) {
                    return Err(invalid(format!(
                        "eqs.transient.t_end must be finite and > 0 (got {t_end})"
                    )));
                }
            } else if t.pulse_train.is_none() {
                return Err(invalid(
                    "eqs.transient needs `t_end` (the end time in seconds, > 0) for a single run",
                ));
            }
            // The time a single run (`t_end`) or one cycle (the `pulse_train`
            // period) spans; both must be an integer number of steps.
            let (span, what) = match (t.t_end, period) {
                (Some(t_end), _) => (t_end, "t_end"),
                (None, Some(period)) => (period, "the `pulse_train` period"),
                (None, None) => unreachable!("rejected above"),
            };
            match (t.dt, t.n_steps) {
                (Some(_), Some(_)) => {
                    return Err(invalid(
                        "eqs.transient takes exactly one of `dt` and `n_steps`, not both",
                    ));
                }
                (None, None) => {
                    return Err(invalid(
                        "eqs.transient needs a step: give exactly one of `dt` and `n_steps`",
                    ));
                }
                (Some(dt), None) => {
                    if !(dt.is_finite() && dt > 0.0) {
                        return Err(invalid(format!(
                            "eqs.transient.dt must be finite and > 0 (got {dt})"
                        )));
                    }
                    let ratio = span / dt;
                    let n = ratio.round();
                    if (ratio - n).abs() > END_TIME_REL_TOL * ratio.max(1.0) {
                        let (unit, hint) = if t.pulse_train.is_some() {
                            ("period lengths", "so every cycle ends on a time level")
                        } else {
                            ("end times", "so the run reaches the requested end time")
                        };
                        return Err(invalid(format!(
                            "eqs.transient: {what} = {span} is not an integer multiple of dt = \
                             {dt} ({what} / dt = {ratio}; nearest {unit} {} and {}) — adjust it \
                             or dt {hint}",
                            ratio.floor() * dt,
                            ratio.ceil() * dt
                        )));
                    }
                    if !(1.0..=MAX_EQS_STEPS as f64).contains(&n) {
                        return Err(invalid(format!(
                            "eqs.transient: {what} / dt = {ratio} steps is outside \
                             [1, {MAX_EQS_STEPS}]"
                        )));
                    }
                }
                (None, Some(n)) => {
                    if !(1..=MAX_EQS_STEPS).contains(&n) {
                        return Err(invalid(format!(
                            "eqs.transient.n_steps must be in [1, {MAX_EQS_STEPS}] (got {n})"
                        )));
                    }
                }
            }
            if !(0.5..=1.0).contains(&t.theta) {
                return Err(invalid(format!(
                    "eqs.transient.theta must be in [0.5, 1] (got {}); 1 is backward Euler, 0.5 \
                     Crank-Nicolson",
                    t.theta
                )));
            }
            if let (Some(p), Some(period)) = (&t.pulse_train, period) {
                validate_pulse_train(period, t, p)?;
            }
        }
        (None, Some(f)) => {
            if f.is_empty() {
                return Err(invalid("eqs.frequencies must list at least one frequency"));
            }
            if spec.mesh.geometry == MeshGeometry::Axisymmetric {
                return Err(invalid(
                    "mesh.geometry = \"axisymmetric\" supports only `eqs.transient`: the \
                     small-signal admittance (`eqs.frequencies`) is a 3-D tetrahedral path — \
                     give `transient` instead, or mesh in 3-D",
                ));
            }
            if let Some(x) = f.iter().find(|x| !(x.is_finite() && **x >= 0.0)) {
                return Err(invalid(format!(
                    "eqs.frequencies must be finite and >= 0 Hz (got {x})"
                )));
            }
            if let Some(t) = e.terminals.iter().find(|t| t.waveform.is_some()) {
                return Err(invalid(format!(
                    "eqs.terminals[{}] has a `waveform`, which only applies to `transient` (the \
                     admittance drives each terminal with 1 V in turn)",
                    t.name
                )));
            }
        }
    }
    let static_only = |what: &str, why: &str| {
        invalid(format!(
            "an eqs spec cannot have {what}: {why} (`geode eqs` is a quasi-static scalar-potential \
             solve)"
        ))
    };
    if !spec.ports.is_empty() {
        return Err(static_only(
            "`ports`",
            "lumped ports are full-wave excitations; name the electrodes in `eqs.terminals`",
        ));
    }
    if !spec.wave_ports.is_empty() {
        return Err(static_only(
            "`wave_ports`",
            "wave ports are frequency-domain modal boundaries",
        ));
    }
    if spec.frequencies.is_some() {
        return Err(static_only(
            "a top-level `frequencies`",
            "give the frequencies as `eqs.frequencies`",
        ));
    }
    if !spec.absorbing_regions.is_empty() {
        return Err(static_only(
            "`absorbing_regions`",
            "UPML is a full-wave absorber",
        ));
    }
    let bcs = &spec.boundary_conditions;
    if !bcs.leontovich.is_empty() || !bcs.silver_muller.is_empty() || !bcs.pec.is_empty() {
        return Err(static_only(
            "`boundary_conditions` (pec / leontovich / silver_muller)",
            "terminals and floating conductors are the only conductor surfaces; every other \
             boundary is insulating",
        ));
    }
    if let SolverSpec::Iterative { .. } = spec.solver {
        return Err(invalid(
            "an eqs spec supports only `solver.mode = \"direct\"` (sparse LU)",
        ));
    }
    for m in &spec.materials {
        let g = &m.physical_group;
        if m.conductivity_s_m.is_none() {
            return Err(invalid(format!(
                "materials[{g}] has no `conductivity_s_m`: every material of an eqs spec needs \
                 its conductivity in S/m (0 for a pure dielectric)"
            )));
        }
        if m.dispersion.is_some() || m.eps_r_diag.is_some() || m.mu_r_diag.is_some() {
            return Err(invalid(format!(
                "materials[{g}]: `dispersion` / `eps_r_diag` / `mu_r_diag` are not supported by \
                 `geode eqs` (scalar real eps_r and conductivity_s_m only)"
            )));
        }
        if m.eps_r[1] != 0.0 {
            return Err(invalid(format!(
                "materials[{g}].eps_r has Im != 0; put the loss in `conductivity_s_m` (eps_r = \
                 [re, 0])"
            )));
        }
        if m.eps_r[0] <= 0.0 {
            return Err(invalid(format!(
                "materials[{g}].eps_r must have Re > 0 for the EQS solve"
            )));
        }
    }
    Ok(())
}

/// Bind the EQS terminals / floating conductors to their tagged boundary
/// elements (dim-2 triangles in 3-D, dim-1 lines in 2-D axisymmetric) and
/// node sets and build the per-element material arrays. Conductors that
/// share a mesh node are electrically shorted and rejected.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_eqs(
    e: &EqsSpec,
    terminal_tags: &[i32],
    floating_tags: &[i32],
    sample_tags: &[i32],
    eps_f_m: Vec<f64>,
    sigma_s_m: Vec<f64>,
    regions: Vec<EqsRegionTarget>,
    surface: &dyn Fn(&str, i32, &str) -> Result<Surface, CliError>,
) -> Result<EqsTarget, CliError> {
    let conductor = |name: &str, tag: i32, role: &str| -> Result<Conductor, CliError> {
        let surface = surface(name, tag, role)?;
        let nodes = surface.distinct_nodes();
        Ok(Conductor { surface, nodes })
    };
    let terminals = e
        .terminals
        .iter()
        .zip(terminal_tags)
        .map(|(t, &tag)| conductor(&t.name, tag, "eqs terminal"))
        .collect::<Result<Vec<_>, _>>()?;
    let floating = e
        .floating
        .iter()
        .zip(floating_tags)
        .map(|(n, &tag)| conductor(n, tag, "eqs floating conductor"))
        .collect::<Result<Vec<_>, _>>()?;
    let all: Vec<&Conductor> = terminals.iter().chain(floating.iter()).collect();
    for (i, t) in all.iter().enumerate() {
        for u in &all[i + 1..] {
            let n = t
                .nodes
                .iter()
                .filter(|x| u.nodes.binary_search(x).is_ok())
                .count();
            if n > 0 {
                return Err(invalid(format!(
                    "eqs conductors `{}` and `{}` share {n} mesh node(s): touching conductors are \
                     electrically shorted — merge them into one or separate them in the mesh",
                    t.surface.name, u.surface.name
                )));
            }
        }
    }
    let waveforms = e.terminals.iter().map(|t| t.waveform.clone()).collect();
    let mode = match (&e.transient, &e.frequencies) {
        (Some(t), _) => {
            let period = pulse_train_period(e, t)?;
            let span = match (t.t_end, period) {
                (Some(t_end), _) => t_end,
                (None, Some(period)) => period,
                (None, None) => unreachable!("validated"),
            };
            let (dt, steps) = match (t.dt, t.n_steps) {
                (Some(dt), _) => (dt, (span / dt).round() as usize),
                (None, Some(n)) => (span / n as f64, n),
                (None, None) => unreachable!("validated"),
            };
            let pulse_train = match (&t.pulse_train, period) {
                (Some(p), Some(period)) => {
                    let is_conductor =
                        |n: &u32| all.iter().any(|c| c.nodes.binary_search(n).is_ok());
                    let samples: Vec<EqsSampleSet> = p
                        .samples
                        .iter()
                        .zip(sample_tags)
                        .map(|(name, &tag)| {
                            let nodes: Vec<u32> = surface(name, tag, "eqs sample")?
                                .distinct_nodes()
                                .into_iter()
                                .filter(|n| !is_conductor(n))
                                .collect();
                            if nodes.is_empty() {
                                return Err(invalid(format!(
                                    "eqs.transient.pulse_train: every node of sample group \
                                     `{name}` belongs to a terminal or floating conductor; sample an \
                                     interface with free nodes"
                                )));
                            }
                            Ok(EqsSampleSet {
                                name: name.clone(),
                                nodes,
                            })
                        })
                        .collect::<Result<_, CliError>>()?;
                    let mut sample_nodes: Vec<u32> = samples
                        .iter()
                        .flat_map(|s| s.nodes.iter().copied())
                        .collect();
                    sample_nodes.sort_unstable();
                    sample_nodes.dedup();
                    Some(EqsPulseTrainTarget {
                        period,
                        steps_per_period: steps,
                        samples,
                        sample_nodes,
                        tol_v: p.tol_v,
                        max_cycles: p.max_cycles,
                    })
                }
                (None, _) => None,
                (Some(_), None) => unreachable!("validated: `pulse_train` needs a waveform"),
            };
            let n_steps = match &pulse_train {
                Some(p) => p.steps_per_period * p.max_cycles,
                None => steps,
            };
            EqsMode::Transient {
                dt,
                n_steps,
                theta: t.theta,
                pulse_train,
            }
        }
        (None, Some(f)) => EqsMode::Frequencies(f.clone()),
        (None, None) => unreachable!("validated"),
    };
    Ok(EqsTarget {
        terminals,
        floating,
        waveforms,
        eps_f_m,
        sigma_s_m,
        regions,
        mode,
    })
}
