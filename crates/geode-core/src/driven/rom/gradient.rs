//! Opt-in, fixed-basis derivatives of power-wave S for lumped ports.
//!
//! Write w_q for the real voltage functional, b_q = d_q w_q with
//! d_q = 2jω V_inc,q / R_q, and a_p = V_inc,p / √R_p. The readout is
//! (w_qᵀ x_p − δ_qp V_inc,p)/(√R_q a_p). For Aᵀ = A, the transpose
//! adjoint solving Aᵀ λ_q = w_q is x_q / d_q.
//!
//! After projection, A_r = Vᴴ A V. Differentiating the reduced solve
//! gives −z_qᵀ (Vᴴ ∂A V) y_p / (√R_q a_p), where A_r y_p = Vᴴ b_p
//! and A_rᵀ z_q = Vᵀ w_q. Thus the lifted adjoint is conj(V) z_q.
//! Interpolating both fields requires **conjugated** snapshots in V.
//! Taking real and imaginary columns spans exactly that space and makes
//! V real, so A_rᵀ = A_r and z_q = y_q / d_q. On a generic complex
//! forward-only basis this substitution would change the derivative.
//!
//! The greedy tolerance still controls the forward residual. Compare
//! against the full-order adjoint before relying on off-snapshot accuracy.

use super::*;
use crate::driven::s_sensitivity::{MaterialDesign, SParam};
use crate::driven::solve::ElementOrder;

/// A region mass projected once for a sweep on a fixed basis.
pub struct RomGradient<'r, 'a> {
    rom: &'r DrivenRom<'a>,
    param: SParam,
    mass: Vec<Vec<c64>>,
}

/// One frequency of the reduced S derivative.
#[derive(Debug)]
pub struct RomGradientPoint {
    /// Row-major, output port first, as in the full-order sensitivity sweep.
    pub ds: Vec<c64>,
    /// Sum of worst relative primal and dual residuals. Each dual residual
    /// and RHS scale by the same 1/d_q, so this is twice the worst primal
    /// residual. Dimensionless relative-error indicator, **not a bound**:
    /// conditioning and cancellation in the gradient can amplify errors.
    pub indicator: f64,
}

impl<'a> DrivenRom<'a> {
    /// Greedy per-port ROM with conjugate snapshots for [`Self::prepare_gradient`].
    /// Each snapshot costs one sparse factorization and one back-solve per
    /// port, and adds at most twice the port count in basis columns.
    pub fn build_with_adjoints(
        op: &'a DrivenOperator,
        omegas: &[f64],
        settings: &RomSettings,
        on_snapshot: &mut dyn FnMut(f64),
    ) -> Result<Self, RomError> {
        if op.order() != ElementOrder::P1 {
            return Err(RomError::InvalidParameter(
                "ROM gradients require p=1".into(),
            ));
        }
        if op.rhs_re().iter().chain(op.rhs_im()).any(|&v| v != 0.0) {
            return Err(RomError::InvalidParameter(
                "S gradients require zero volume source".into(),
            ));
        }
        Self::build_lumped(op, omegas, settings, RomDrive::PerPort, true, on_snapshot)
    }

    /// Project the unit mass for one [`SParam::EpsPrime`] or [`SParam::Sigma`]
    /// region. Supply the same volume mesh and PEC elimination used to
    /// assemble the operator. Only region membership is read from `design`.
    pub fn prepare_gradient<B: Backend>(
        &self,
        mesh: &TetMesh,
        bcs: &DrivenBcs<'_>,
        design: &MaterialDesign,
        param: SParam,
        device: &B::Device,
    ) -> Result<RomGradient<'_, 'a>, RomError> {
        if self.modal.is_some() {
            return Err(RomError::InvalidParameter(
                "wave-port gradients require the full-order adjoint".into(),
            ));
        }
        if !self.with_adjoints {
            return Err(RomError::InvalidParameter(
                "S gradients require per-port drives and conjugate snapshots (build_with_adjoints)"
                    .into(),
            ));
        }
        let mass = self.project_mass::<B>(mesh, bcs, design, param, device)?;
        Ok(RomGradient {
            rom: self,
            param,
            mass,
        })
    }

    fn project_mass<B: Backend>(
        &self,
        mesh: &TetMesh,
        bcs: &DrivenBcs<'_>,
        design: &MaterialDesign,
        param: SParam,
        device: &B::Device,
    ) -> Result<Vec<Vec<c64>>, RomError> {
        let region = match param {
            SParam::EpsPrime { region } | SParam::Sigma { region } => region,
            _ => {
                return Err(RomError::InvalidParameter(format!(
                    "unsupported ROM gradient {param:?}, expected EpsPrime or Sigma"
                )));
            }
        };
        if region >= design.n_regions() || design.region_of_tet().len() != mesh.n_tets() {
            return Err(RomError::InvalidParameter(format!(
                "invalid region {region} or tet count for ROM gradient"
            )));
        }
        let indicator: Vec<_> = design
            .region_of_tet()
            .iter()
            .map(|&r| c64::new(if r == Some(region) { 1.0 } else { 0.0 }, 0.0))
            .collect();
        let mass = DrivenOperator::assemble::<B>(
            mesh,
            DrivenMaterials::Scalar(&indicator),
            None,
            bcs,
            &[],
            &[],
            &CurrentSource {
                j_tet: vec![[c64::default(); 3]; mesh.n_tets()],
            },
            device,
        )?;
        if mass.interior_to_full() != self.interior_to_full || mass.rhs_re().len() != self.n_edges {
            return Err(RomError::InvalidParameter(
                "gradient mesh or PEC elimination differs from ROM".into(),
            ));
        }
        // Store columns of Vᴴ M_region V.
        Ok(self
            .basis
            .iter()
            .map(|v| {
                let mv = triplet_matvec_c(mass.rows(), mass.cols(), mass.m_vals(), v, self.n);
                self.basis.iter().map(|u| dot_h(u, &mv)).collect()
            })
            .collect())
    }

    fn gradient_scale(&self, omega: f64, q: usize, p: usize) -> c64 {
        let r = self.op.port_resistance(q);
        let d = c64::new(0.0, 2.0 * omega / r) * self.op.port_v_inc(q);
        let a = self.op.port_v_inc(p) / self.op.port_resistance(p).sqrt();
        -1.0 / (d * r.sqrt() * a)
    }
}

impl RomGradient<'_, '_> {
    /// Evaluate all port pairs with reduced solves and cached residual products.
    pub fn evaluate(&self, omega: f64) -> Result<RomGradientPoint, RomError> {
        if !omega.is_finite() || omega <= 0.0 {
            return Err(RomError::InvalidParameter(
                "gradient frequency must be finite and positive".into(),
            ));
        }
        let rom = self.rom;
        let coeffs = rom.surface_coefficients(omega)?;
        let ys =
            rom.try_reduced_solve(omega, &coeffs, &[])
                .ok_or(RomError::ReducedSolveSingular {
                    order: rom.reduced_order(),
                    omega,
                })?;
        let indicator = 2.0 * rom.residual_indicator(omega, &coeffs, &[], &ys);
        let factor = match self.param {
            SParam::EpsPrime { .. } => c64::new(-omega * omega, 0.0),
            SParam::Sigma { .. } => c64::new(0.0, omega),
            _ => unreachable!("validated by project_mass"),
        };
        let n = ys.len();
        let mut ds = vec![c64::default(); n * n];
        for (p, y) in ys.iter().enumerate() {
            let mut my = vec![c64::default(); y.len()];
            for (col, &yj) in self.mass.iter().zip(y) {
                for (out, &m) in my.iter_mut().zip(col) {
                    *out += m * yj;
                }
            }
            for (q, z) in ys.iter().enumerate() {
                ds[q * n + p] = rom.gradient_scale(omega, q, p) * factor * dot_t(z, &my);
            }
        }
        Ok(RomGradientPoint { ds, indicator })
    }
}

#[cfg(test)]
mod tests;
