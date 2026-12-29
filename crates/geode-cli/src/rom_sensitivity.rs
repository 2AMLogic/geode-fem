//! Reduced-order S-parameter gradients of `sensitivity.rom_gradient` (issue
//! #2090, Epic #841 Phase 4): the CLI half of
//! [`geode_core::driven::rom::gradient`]. The adaptive sweep's one
//! adjoint-enriched ROM ([`DrivenRom::build_with_adjoints`]) serves the
//! reported rows and, here, `S` and `∂S` at the differentiated frequencies
//! with reduced solves only. [`crate::s_sensitivity::driven`] turns them into
//! the report, exactly as it does the full-order sweep's points.

use std::time::Instant;

use burn::tensor::backend::BackendTypes;
use faer::c64;
use geode_core::driven::extraction::SMatrix;
use geode_core::driven::rom::DrivenRom;
use geode_core::driven::s_sensitivity::SParam;
use geode_core::driven::solve::DrivenBcs;

use crate::backend::CompiledBackend;
use crate::error::CliError;
use crate::problem::{Problem, SensitivityTarget};
use crate::report::{RomGradientPointReport, RomGradientReport, WarningResult};
use crate::spec::SensitivityParameterKind;

/// One differentiated frequency of the reduced model.
pub(crate) struct RomPoint {
    /// Row-major `N × N` reduced-order S matrix.
    pub(crate) s: Vec<c64>,
    /// `∂S/∂θ`, in the library's flat parameter order
    /// ([`crate::s_sensitivity::design`]).
    pub(crate) ds: Vec<Vec<c64>>,
    indicator: f64,
    /// The reported row at this frequency is a full-order fallback solve.
    pub(crate) forward_dense_fallback: bool,
}

/// The reduced-order gradients, one point per
/// [`SensitivityTarget::frequency_indices`] entry (same order).
pub(crate) struct RomSensitivity {
    pub(crate) points: Vec<RomPoint>,
    /// Wall time of [`evaluate`], seconds: gradient work done during the
    /// sweep, reported in `sensitivities.wall_time_s`.
    pub(crate) wall_time_s: f64,
}

/// Evaluate `rom` (built with adjoints on `p`'s operator) at the selected
/// frequencies. `fallback` holds the frequency indices whose reported rows
/// were solved full-order. `validate_rom_gradient` has restricted the
/// parameters to `eps_r` and `sigma`.
pub(crate) fn evaluate(
    p: &Problem,
    sens: &SensitivityTarget,
    rom: &DrivenRom<'_>,
    fallback: &[usize],
) -> Result<RomSensitivity, CliError> {
    let t0 = Instant::now();
    type B = CompiledBackend;
    let device = <B as BackendTypes>::Device::default();
    let design = crate::s_sensitivity::design(p, sens)?;
    let material = design
        .sdesign
        .material
        .as_ref()
        .expect("eps_r / sigma parameters");
    let bcs = DrivenBcs {
        pec_interior_mask: &p.pec_mask,
    };
    // One projected mass per requested region: `eps_r` and `sigma` differ
    // only by a frequency factor.
    let regions = (0..material.n_regions())
        .map(|region| {
            rom.prepare_gradient::<B>(
                &p.tagged.mesh,
                &bcs,
                material,
                SParam::EpsPrime { region },
                &device,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let has = |kind| sens.parameters.iter().any(|q| q.kind == kind);
    let need_prime = has(SensitivityParameterKind::EpsR);
    let need_sigma = has(SensitivityParameterKind::Sigma);

    let n = p.ports.len();
    let z0: Vec<f64> = (0..n)
        .map(|k| p.ports[k].resistance_ohm / geode_core::constants::ETA_0_OHM)
        .collect();
    let points = sens
        .frequency_indices
        .iter()
        .map(|&fi| {
            let f = &p.frequencies[fi];
            let failed = |what: String| {
                CliError::SensitivitySolve(format!(
                    "reduced-order sensitivity at {} Hz: {what} — raise \
                     sweep.adaptive.max_snapshots, or remove `sensitivity.rom_gradient`",
                    f.hz
                ))
            };
            let (z, _) =
                crate::driven::reduced_z(rom.evaluate_excitations(f.k0), f64::INFINITY, n)?
                    .ok_or_else(|| failed("the reduced forward solve is singular".into()))?;
            let s = SMatrix::from_z_matrix(&z, &z0).s;
            let mut d_eps = Vec::with_capacity(regions.len());
            let mut indicator = 0.0_f64;
            for region in &regions {
                let pt = region.evaluate(f.k0).map_err(|e| failed(e.to_string()))?;
                if !(pt.indicator.is_finite() && pt.indicator >= 0.0) {
                    return Err(failed(format!("the error indicator is {}", pt.indicator)));
                }
                indicator = indicator.max(pt.indicator);
                d_eps.push(pt.ds);
            }
            // ∂A/∂σ = jω M and ∂A/∂ε = −ω² M ⇒ ∂S/∂σ = (−j/ω) ∂S/∂ε.
            let to_sigma = c64::new(0.0, -1.0 / f.k0);
            let mut ds = Vec::new();
            if need_prime {
                ds.extend(d_eps.iter().cloned());
            }
            if need_sigma {
                ds.extend(
                    d_eps
                        .iter()
                        .map(|d| d.iter().map(|&x| to_sigma * x).collect()),
                );
            }
            Ok(RomPoint {
                s,
                ds,
                indicator,
                forward_dense_fallback: fallback.contains(&fi),
            })
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    Ok(RomSensitivity {
        points,
        wall_time_s: t0.elapsed().as_secs_f64(),
    })
}

impl RomSensitivity {
    /// The report's `sensitivities.rom_gradient` block.
    pub(crate) fn report(&self, p: &Problem, sens: &SensitivityTarget) -> RomGradientReport {
        let points: Vec<RomGradientPointReport> = sens
            .frequency_indices
            .iter()
            .zip(&self.points)
            .map(|(&index, q)| RomGradientPointReport {
                index,
                frequency_hz: p.frequencies[index].hz,
                indicator: q.indicator,
                forward_dense_fallback: q.forward_dense_fallback,
            })
            .collect();
        let max_indicator = points.iter().map(|q| q.indicator).fold(0.0, f64::max);
        RomGradientReport {
            points,
            max_indicator,
        }
    }

    /// The heuristic-indicator warning, plus one naming any differentiated
    /// frequency whose reported row is a dense fallback.
    pub(crate) fn warnings(&self, p: &Problem, sens: &SensitivityTarget) -> Vec<WarningResult> {
        let warning = |kind, message| WarningResult {
            kind,
            wave_port: None,
            physical_group: None,
            message,
        };
        let max = self.points.iter().map(|q| q.indicator).fold(0.0, f64::max);
        let mut out = vec![warning(
            "sensitivity_rom_indicator",
            format!(
                "`sensitivity.rom_gradient`: the gradients are reduced-order. The reported \
                 indicator (max {max:.3e}) is the dimensionless sum of the worst relative primal \
                 and dual residuals, a heuristic without a certified error bound — check against \
                 full-order gradients (`rom_gradient = false`) or `--check-gradient`"
            ),
        )];
        let fallback: Vec<String> = sens
            .frequency_indices
            .iter()
            .zip(&self.points)
            .filter(|(_, q)| q.forward_dense_fallback)
            .map(|(&fi, _)| format!("{}", p.frequencies[fi].hz))
            .collect();
        if !fallback.is_empty() {
            out.push(warning(
                "sensitivity_rom_forward_fallback",
                format!(
                    "`sensitivity.rom_gradient`: the `results` rows at {} Hz are full-order \
                     fallback solves, while the sensitivity values and gradients there are \
                     reduced-order — raise sweep.adaptive.max_snapshots",
                    fallback.join(", ")
                ),
            ));
        }
        out
    }
}
