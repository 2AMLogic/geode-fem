//! The `self_heating.electromigration` section (issue #2055): feed the
//! converged `|J|` and `T` of a line's region to the models of
//! [`geode_core::postproc::electromigration`].

use geode_core::mesh::TetMesh;
use geode_core::postproc::electromigration::{
    KorhonenLine, Waveform, black_mttf, blech_critical_jl, blech_is_immortal, korhonen_evolve,
    korhonen_kappa,
};

use crate::error::CliError;
use crate::problem::SelfHeatingTarget;
use crate::report::{
    BlackLifetime, BlechResult, ElectromigrationLine, ElectromigrationSummary, KorhonenResult,
};
use crate::spec::ElectromigrationLineSpec;

const MESH_NOTE: &str = "current_density_max_a_m2 is the largest per-element value: at a \
     re-entrant corner it grows as the mesh is refined and must not be read as a converged \
     number. Every model uses the volume averages.";

/// Volume averages and maxima of `|J|` and `T` over one region.
struct RegionFields {
    j_avg: f64,
    j_max: f64,
    t_avg: f64,
    t_max: f64,
}

/// `mesh` is in metres, `j` is per tet and `temperature` per node. The
/// region has at least one tet (checked when the spec is resolved).
fn region_fields(
    mesh: &TetMesh,
    tet_tags: &[i32],
    tag: i32,
    j: &[[f64; 3]],
    temperature: &[f64],
) -> RegionFields {
    let (mut volume, mut j_int, mut t_int) = (0.0, 0.0, 0.0);
    let (mut j_max, mut t_max) = (0.0_f64, f64::NEG_INFINITY);
    for (i, tet) in mesh.tets.iter().enumerate() {
        if tet_tags[i] != tag {
            continue;
        }
        let p = tet.map(|n| mesh.nodes[n as usize]);
        let [a, b, c] = [1, 2, 3].map(|k| [0, 1, 2].map(|d| p[k][d] - p[0][d]));
        let v = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            .abs()
            / 6.0;
        let jm = j[i][0].hypot(j[i][1]).hypot(j[i][2]);
        let t = tet.map(|n| temperature[n as usize]);
        volume += v;
        j_int += jm * v;
        // Exact for the P1 temperature: the mean of the vertex values.
        t_int += t.iter().sum::<f64>() / 4.0 * v;
        j_max = j_max.max(jm);
        t_max = t.into_iter().fold(t_max, f64::max);
    }
    RegionFields {
        j_avg: j_int / volume,
        j_max,
        t_avg: t_int / volume,
        t_max,
    }
}

/// Evaluate every line on a converged solution.
pub fn evaluate(
    mesh: &TetMesh,
    tet_tags: &[i32],
    target: &SelfHeatingTarget,
    lines: &[ElectromigrationLineSpec],
    j: &[[f64; 3]],
    temperature: &[f64],
) -> Result<ElectromigrationSummary, CliError> {
    let lines = lines
        .iter()
        .map(|line| {
            let tag = target
                .regions
                .iter()
                .find(|r| r.name == line.physical_group)
                .expect("validated: a line names a listed region")
                .tag;
            // The region's law, taken from any of its tets.
            let first = tet_tags
                .iter()
                .position(|&t| t == tag)
                .expect("validated: a line's region has tets");
            let law = target.sigma_law[first];
            let f = region_fields(mesh, tet_tags, tag, j, temperature);
            // Positive: every tet temperature of a converged run satisfies
            // the law's positive-denominator condition, hence so does the
            // average.
            let rho = (1.0 + law.alpha_per_k * (f.t_avg - law.t_ref_k)) / law.sigma_ref_s_m;
            evaluate_line(line, &f, rho)
        })
        .collect::<Result<_, _>>()?;
    Ok(ElectromigrationSummary::Evaluated {
        mesh_note: MESH_NOTE,
        lines,
    })
}

fn evaluate_line(
    line: &ElectromigrationLineSpec,
    f: &RegionFields,
    rho: f64,
) -> Result<ElectromigrationLine, CliError> {
    let at = format!("self_heating.electromigration[{}]", line.physical_group);
    let fail = |e: &dyn std::fmt::Display| CliError::InvalidSpec(format!("{at}: {e}"));
    // Extreme constants can leave the double range; JSON cannot carry that.
    let finite = |field: &str, v: f64| {
        if v.is_finite() {
            Ok(v)
        } else {
            Err(fail(&format!("{field} is not finite for these constants")))
        }
    };
    let black = match &line.black {
        None => None,
        Some(b) => {
            let mttf_s = black_mttf(b.a, b.n, b.ea_ev, f.j_avg, f.t_avg).map_err(|e| fail(&e))?;
            Some(if mttf_s.is_finite() {
                BlackLifetime::Finite { mttf_s }
            } else if f.j_avg == 0.0 {
                BlackLifetime::Unlimited {
                    reason: "zero_current_density",
                }
            } else {
                BlackLifetime::Unlimited { reason: "overflow" }
            })
        }
    };
    let shared = || {
        (
            line.length_m.expect("validated: length_m"),
            line.atomic_volume_m3.expect("validated: atomic_volume_m3"),
            line.z_star.expect("validated: z_star"),
        )
    };
    let blech = match &line.blech {
        None => None,
        Some(b) => {
            let (length, omega, z_star) = shared();
            let sigma_crit = b.critical_stress_pa;
            let critical =
                blech_critical_jl(omega, sigma_crit, z_star, rho).map_err(|e| fail(&e))?;
            Some(BlechResult {
                jl_a_per_m: finite("jL", f.j_avg * length)?,
                critical_jl_a_per_m: finite("(jL)_crit", critical)?,
                immortal: blech_is_immortal(f.j_avg, length, omega, sigma_crit, z_star, rho)
                    .map_err(|e| fail(&e))?,
            })
        }
    };
    let korhonen = match &line.korhonen {
        None => None,
        Some(k) => {
            let (length, omega, z_star) = shared();
            let kappa = korhonen_kappa(k.diffusivity_m2_s, k.bulk_modulus_pa, omega, f.t_avg)
                .map_err(|e| fail(&e))?;
            let model = KorhonenLine {
                length,
                kappa,
                omega,
                z_star,
                resistivity: rho,
            };
            let profile = korhonen_evolve(
                &model,
                &Waveform::Dc(f.j_avg),
                k.t_end_s,
                k.n_cells,
                k.n_steps,
            )
            .map_err(|e| fail(&e))?;
            // `peak_tensile` uses `f64::max`, which would hide a NaN end.
            finite("stress at x = 0", profile.sigma_at_0)?;
            finite("stress at x = L", profile.sigma_at_l)?;
            Some(KorhonenResult {
                kappa_m2_s: kappa,
                peak_tensile_stress_pa: profile.peak_tensile(),
                time_constant_s: finite("time constant", model.time_constant())?,
            })
        }
    };
    Ok(ElectromigrationLine {
        inputs: line.clone(),
        current_density_avg_a_m2: f.j_avg,
        current_density_max_a_m2: f.j_max,
        temperature_avg_k: f.t_avg,
        temperature_max_k: f.t_max,
        resistivity_ohm_m: rho,
        black,
        blech,
        korhonen,
    })
}
