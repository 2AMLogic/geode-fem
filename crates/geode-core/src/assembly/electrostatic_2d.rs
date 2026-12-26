//! Host-side **2-D scalar electrostatic** assembly and Maxwell
//! capacitance-matrix extraction on a [`TriMesh`] (P1), the planar and
//! axisymmetric `(r, z)` meridian sibling of
//! [`crate::assembly::electrostatic`] (issues #1362, #1975).
//!
//! It solves `−∇·(ε₀ ε_r ∇φ) = ρ` on a 2-D triangle mesh with the same
//! contract as the 3-D path: per-triangle scalar `ε_r` and `ρ`, named
//! Dirichlet [`Electrode`] node sets, a ground node set, `Result`-returning
//! errors (no panics on bad input), per-triangle `E = −∇φ` recovery, and the
//! Maxwell capacitance matrix by the energy method `C_ij = φ⁽ⁱ⁾ᵀ K φ⁽ʲ⁾`.
//!
//! Two coordinate geometries are supported via [`Geometry2d`]:
//!
//! * [`Geometry2d::Planar`] (default in [`assemble_electrostatic_2d`]):
//!   coordinates are `(x, y)` integrated with `dx dy`. Units are per unit
//!   out-of-plane length (`ρ` in C/m², capacitance in F/m).
//! * [`Geometry2d::Axisymmetric`] (opt-in via
//!   [`assemble_electrostatic_axisymmetric`] or
//!   [`assemble_electrostatic_2d_with_geometry`]): coordinates are meridian
//!   `(r, z)` revolved around `r = 0` and integrated with `2π r dr dz`.
//!   Units are full 3-D totals (`ρ` in C/m³, capacitance in F). Every node
//!   radius `r` must be finite and `>= 0`; triangles touching the symmetry
//!   axis `r = 0` are supported with natural (zero radial flux) axis
//!   conditions.
//!
//! The returned [`ElectrostaticSystem`] and [`CapacitanceMatrix`] are the
//! 3-D types, so [`ElectrostaticSystem::solve`] and every
//! [`CapacitanceMatrix`] accessor work unchanged. The surface-flux
//! cross-check is not available in 2-D, so `c_flux_diag` is all `None`.
//!
//! [`Geometry2d`], [`TriP1Local`], [`validate_mesh_2d`] and
//! [`tri_p1_local_2d`] are exported for reuse by axisymmetric DC conduction
//! and electro-quasi-static transient assemblers.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use faer::sparse::Triplet;

use crate::analytic::waveguide::{TriMesh, tri_bary_grads};
use crate::assembly::electrostatic::{
    CapacitanceMatrix, EPS_0, Electrode, ElectrostaticError, ElectrostaticSystem,
    finish_electrostatic_assembly,
};
use crate::assembly::sparsity::SparsityPattern;
use crate::sparse_ops::bilinear_form;

/// Coordinate system and volume measure for 2-D scalar P1 assembly on a
/// [`TriMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Geometry2d {
    /// Planar `(x, y)` cross-section with area measure `dx dy`. Integral
    /// quantities are per unit out-of-plane length (e.g. capacitance in F/m,
    /// charge density `ρ` in C/m²).
    #[default]
    Planar,
    /// Axisymmetric `(r, z)` meridian plane revolved around `r = 0` with
    /// volume measure `2π r dr dz`. Integral quantities are full 3-D totals
    /// (e.g. capacitance in F, charge density `ρ` in C/m³). Requires every
    /// node radius `r` to be finite and `>= 0`.
    Axisymmetric,
}

/// Exact local P1 element matrices and geometry on one triangle of a
/// [`TriMesh`], reusable across scalar planar and axisymmetric assemblers
/// (electrostatic, DC conduction, and EQS transient).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriP1Local {
    /// Constant barycentric gradients `∇λ_p = (∂λ_p/∂x₀, ∂λ_p/∂x₁)` on the
    /// triangle (`(∂/∂r, ∂/∂z)` for [`Geometry2d::Axisymmetric`]).
    pub grads: [[f64; 2]; 3],
    /// Local stiffness `∫_T (∇λ_p · ∇λ_q) dμ` (`dμ = dx dy` planar,
    /// `dμ = 2π r dr dz` axisymmetric).
    pub k_local: [[f64; 3]; 3],
    /// Local consistent mass `∫_T λ_p λ_q dμ` (`dμ = dx dy` planar,
    /// `dμ = 2π r dr dz` axisymmetric).
    pub m_local: [[f64; 3]; 3],
    /// Unsigned planar triangle area `|T|` in the 2-D coordinate plane.
    pub area: f64,
    /// Integrated element measure `∫_T dμ`: equals `area` for
    /// [`Geometry2d::Planar`] and the revolved 3-D volume `2π r̄ |T|` for
    /// [`Geometry2d::Axisymmetric`].
    pub measure: f64,
}

/// Reject any node index at or beyond `n_nodes` (returns `Err`, never panics).
fn check_nodes(what: &str, nodes: &[u32], n_nodes: usize) -> Result<(), ElectrostaticError> {
    match nodes.iter().find(|&&g| (g as usize) >= n_nodes) {
        Some(g) => Err(ElectrostaticError::ShapeMismatch(format!(
            "{what} node index {g} out of range for {n_nodes} nodes"
        ))),
        None => Ok(()),
    }
}

fn check_terminals(
    electrodes: &[Electrode],
    ground: &[u32],
    n_nodes: usize,
) -> Result<(), ElectrostaticError> {
    for e in electrodes {
        if e.nodes.is_empty() {
            return Err(ElectrostaticError::EmptyElectrode(e.name.clone()));
        }
        check_nodes(&format!("electrode '{}'", e.name), &e.nodes, n_nodes)?;
    }
    check_nodes("ground", ground, n_nodes)
}

fn sparsity_from_tris(tris: &[[u32; 3]]) -> SparsityPattern {
    let mut set: BTreeSet<(u32, u32)> = BTreeSet::new();
    for tri in tris {
        for &a in tri {
            for &b in tri {
                set.insert((a, b));
            }
        }
    }
    let (rows, cols) = set.into_iter().unzip();
    SparsityPattern { rows, cols }
}

/// Vertex coordinates `[v0, v1, v2]` of a triangle in a [`TriMesh`].
pub fn tri_coords_2d(mesh: &TriMesh, tri: &[u32; 3]) -> [[f64; 2]; 3] {
    [
        mesh.nodes[tri[0] as usize],
        mesh.nodes[tri[1] as usize],
        mesh.nodes[tri[2] as usize],
    ]
}

/// Check every triangle references existing nodes.
pub(super) fn check_connectivity(mesh: &TriMesh) -> Result<(), ElectrostaticError> {
    let n = mesh.n_nodes();
    for tri in &mesh.tris {
        check_nodes("triangle", tri, n)?;
    }
    Ok(())
}

/// Validate a [`TriMesh`] for scalar 2-D assembly under `geometry`.
///
/// Checks triangle connectivity and finite node coordinates for both
/// geometries. For [`Geometry2d::Axisymmetric`], additionally rejects any
/// node with negative radial coordinate `r < 0` and any degenerate triangle
/// (zero area or zero mean radius), while accepting valid triangles that
/// touch the symmetry axis `r = 0` at one or two vertices.
///
/// # Errors
///
/// [`ElectrostaticError::ShapeMismatch`] on out-of-range node indices,
/// non-finite coordinates, negative radii (axisymmetric), or degenerate
/// triangles.
pub fn validate_mesh_2d(mesh: &TriMesh, geometry: Geometry2d) -> Result<(), ElectrostaticError> {
    check_connectivity(mesh)?;
    for (i, &[c0, c1]) in mesh.nodes.iter().enumerate() {
        if !(c0.is_finite() && c1.is_finite()) {
            return Err(ElectrostaticError::ShapeMismatch(format!(
                "node {i} has non-finite coordinates [{c0}, {c1}]"
            )));
        }
        if geometry == Geometry2d::Axisymmetric && c0 < 0.0 {
            return Err(ElectrostaticError::ShapeMismatch(format!(
                "node {i} has negative radial coordinate r = {c0} (axisymmetric geometry requires r >= 0)"
            )));
        }
    }
    for (t, tri) in mesh.tris.iter().enumerate() {
        let coords = tri_coords_2d(mesh, tri);
        let (_grads, _gram, _signed_area, area_abs) = tri_bary_grads(&coords);
        if !(area_abs.is_finite() && area_abs > 0.0) {
            return Err(ElectrostaticError::ShapeMismatch(format!(
                "triangle {t} is degenerate (area = {area_abs})"
            )));
        }
        if geometry == Geometry2d::Axisymmetric {
            let r_mean = (coords[0][0] + coords[1][0] + coords[2][0]) / 3.0;
            if !(r_mean.is_finite() && r_mean > 0.0) {
                return Err(ElectrostaticError::ShapeMismatch(format!(
                    "triangle {t} has invalid mean radius r_mean = {r_mean}"
                )));
            }
        }
    }
    Ok(())
}

/// Compute exact local P1 stiffness, consistent mass, barycentric gradients,
/// planar area, and integrated measure on a single triangle for `geometry`.
///
/// For [`Geometry2d::Planar`]:
///
/// ```text
///   K_pq = |T| · (∇λ_p · ∇λ_q)
///   M_pq = (|T| / 12) · (1 + δ_pq)
///   measure = |T|
/// ```
///
/// For [`Geometry2d::Axisymmetric`] with vertex coordinates `(r_k, z_k)`,
/// `r(x) = Σ r_k λ_k` is affine and `∇λ_p` is constant on `T`, so both
/// integrals against `2π r dr dz` admit exact closed forms (including when
/// one or two vertices lie on `r = 0`):
///
/// ```text
///   r̄ = (r_0 + r_1 + r_2) / 3
///   measure = 2π r̄ |T|
///   K_pq = measure · (∇λ_p · ∇λ_q)
///   M_pq = (2π |T| / 60) · (1 + δ_pq) · (r_p + r_q + r_0 + r_1 + r_2)
/// ```
///
/// # Errors
///
/// [`ElectrostaticError::ShapeMismatch`] if any vertex coordinate is
/// non-finite, if `geometry == Geometry2d::Axisymmetric` and any `r_k < 0`,
/// or if the triangle is degenerate (zero area or non-positive mean radius).
pub fn tri_p1_local_2d(
    coords: &[[f64; 2]; 3],
    geometry: Geometry2d,
) -> Result<TriP1Local, ElectrostaticError> {
    for (v, &[c0, c1]) in coords.iter().enumerate() {
        if !(c0.is_finite() && c1.is_finite()) {
            return Err(ElectrostaticError::ShapeMismatch(format!(
                "triangle vertex {v} has non-finite coordinates [{c0}, {c1}]"
            )));
        }
        if geometry == Geometry2d::Axisymmetric && c0 < 0.0 {
            return Err(ElectrostaticError::ShapeMismatch(format!(
                "triangle vertex {v} has negative radial coordinate r = {c0} (axisymmetric geometry requires r >= 0)"
            )));
        }
    }

    let (grads, gram, _signed_area, area) = tri_bary_grads(coords);
    if !(area.is_finite() && area > 0.0) {
        return Err(ElectrostaticError::ShapeMismatch(format!(
            "degenerate triangle (area = {area})"
        )));
    }

    let mut k_local = [[0.0_f64; 3]; 3];
    let mut m_local = [[0.0_f64; 3]; 3];
    let measure = match geometry {
        Geometry2d::Planar => {
            for p in 0..3 {
                for q in 0..3 {
                    let delta = if p == q { 1.0 } else { 0.0 };
                    k_local[p][q] = area * gram[p][q];
                    m_local[p][q] = (area / 12.0) * (1.0 + delta);
                }
            }
            area
        }
        Geometry2d::Axisymmetric => {
            let r_sum = coords[0][0] + coords[1][0] + coords[2][0];
            let r_mean = r_sum / 3.0;
            if !(r_mean.is_finite() && r_mean > 0.0) {
                return Err(ElectrostaticError::ShapeMismatch(format!(
                    "triangle has invalid mean radius r_mean = {r_mean}"
                )));
            }
            let volume = 2.0 * PI * r_mean * area;
            let mass_coeff = 2.0 * PI * area / 60.0;
            for p in 0..3 {
                for q in 0..3 {
                    let delta = if p == q { 1.0 } else { 0.0 };
                    k_local[p][q] = volume * gram[p][q];
                    m_local[p][q] =
                        mass_coeff * (1.0 + delta) * (coords[p][0] + coords[q][0] + r_sum);
                }
            }
            volume
        }
    };

    Ok(TriP1Local {
        grads,
        k_local,
        m_local,
        area,
        measure,
    })
}

/// Assemble the reduced SPD 2-D electrostatic system for
/// `−∇·(ε₀ ε_r ∇φ) = ρ` under the selected [`Geometry2d`], with
/// multi-conductor Dirichlet electrodes and a ground node set pinned to
/// `φ = 0`. The full pre-elimination stiffness is retained on the returned
/// system for the energy method.
///
/// * `geometry` — [`Geometry2d::Planar`] (per-unit-length F/m, `ρ` in C/m²)
///   or [`Geometry2d::Axisymmetric`] (revolved total F, `ρ` in C/m³).
/// * `eps_r`, `rho` — per-triangle, length `mesh.n_tris()`.
/// * `electrodes` — named conductor node sets (`voltage` used by a bare
///   forward [`ElectrostaticSystem::solve`]).
/// * `ground` — node indices pinned to `φ = 0`.
///
/// # Errors
///
/// [`ElectrostaticError::ShapeMismatch`] on a length mismatch, out-of-range
/// node index, non-finite coordinate, negative axisymmetric radius, or
/// degenerate triangle; [`ElectrostaticError::EmptyElectrode`] for an
/// electrode with no nodes; [`ElectrostaticError::Factorization`] if no
/// Dirichlet node exists at all (singular system);
/// [`ElectrostaticError::Assembly`] if faer rejects the triplets.
pub fn assemble_electrostatic_2d_with_geometry(
    mesh: &TriMesh,
    geometry: Geometry2d,
    eps_r: &[f64],
    rho: &[f64],
    electrodes: &[Electrode],
    ground: &[u32],
) -> Result<ElectrostaticSystem, ElectrostaticError> {
    let n_nodes = mesh.n_nodes();
    let n_tris = mesh.n_tris();
    if eps_r.len() != n_tris {
        return Err(ElectrostaticError::ShapeMismatch(format!(
            "eps_r length {} != triangle count {n_tris}",
            eps_r.len()
        )));
    }
    if rho.len() != n_tris {
        return Err(ElectrostaticError::ShapeMismatch(format!(
            "rho length {} != triangle count {n_tris}",
            rho.len()
        )));
    }
    validate_mesh_2d(mesh, geometry)?;
    check_terminals(electrodes, ground, n_nodes)?;
    if ground.is_empty() && electrodes.is_empty() {
        return Err(ElectrostaticError::Factorization(
            "no Dirichlet node (empty ground and no electrodes): system is singular".into(),
        ));
    }

    let mut trips: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_tris * 9);
    let mut b_full = vec![0.0_f64; n_nodes];
    for (t, tri) in mesh.tris.iter().enumerate() {
        let local = tri_p1_local_2d(&tri_coords_2d(mesh, tri), geometry)?;
        let eps_t = EPS_0 * eps_r[t];
        for p in 0..3 {
            let gp = tri[p] as usize;
            for q in 0..3 {
                b_full[gp] += local.m_local[p][q] * rho[t];
                trips.push(Triplet::new(
                    gp,
                    tri[q] as usize,
                    eps_t * local.k_local[p][q],
                ));
            }
        }
    }

    finish_electrostatic_assembly(
        n_nodes,
        sparsity_from_tris(&mesh.tris),
        trips,
        b_full,
        electrodes,
        ground,
    )
}

/// Assemble the reduced SPD **planar** 2-D electrostatic system (per unit
/// length, F/m) for `−∇·(ε₀ ε_r ∇φ) = ρ`.
///
/// Equivalent to [`assemble_electrostatic_2d_with_geometry`] with
/// [`Geometry2d::Planar`].
///
/// # Errors
///
/// See [`assemble_electrostatic_2d_with_geometry`].
pub fn assemble_electrostatic_2d(
    mesh: &TriMesh,
    eps_r: &[f64],
    rho: &[f64],
    electrodes: &[Electrode],
    ground: &[u32],
) -> Result<ElectrostaticSystem, ElectrostaticError> {
    assemble_electrostatic_2d_with_geometry(
        mesh,
        Geometry2d::Planar,
        eps_r,
        rho,
        electrodes,
        ground,
    )
}

/// Assemble the reduced SPD **axisymmetric** `(r, z)` meridian electrostatic
/// system (total 3-D capacitance in farads, `ρ` in C/m³) weighted by
/// `2π r dr dz`.
///
/// Equivalent to [`assemble_electrostatic_2d_with_geometry`] with
/// [`Geometry2d::Axisymmetric`].
///
/// # Errors
///
/// See [`assemble_electrostatic_2d_with_geometry`].
pub fn assemble_electrostatic_axisymmetric(
    mesh: &TriMesh,
    eps_r: &[f64],
    rho: &[f64],
    electrodes: &[Electrode],
    ground: &[u32],
) -> Result<ElectrostaticSystem, ElectrostaticError> {
    assemble_electrostatic_2d_with_geometry(
        mesh,
        Geometry2d::Axisymmetric,
        eps_r,
        rho,
        electrodes,
        ground,
    )
}

/// Per-triangle `E = −∇φ` from a full-length nodal potential (P1, so `E` is
/// constant on each triangle; `[E_x, E_y]` for planar and `[E_r, E_z]` for
/// axisymmetric `(r, z)` meshes).
///
/// # Errors
///
/// [`ElectrostaticError::ShapeMismatch`] if `phi.len() != mesh.n_nodes()` or
/// the mesh connectivity references a missing node.
pub fn recover_e_field_2d(
    mesh: &TriMesh,
    phi: &[f64],
) -> Result<Vec<[f64; 2]>, ElectrostaticError> {
    if phi.len() != mesh.n_nodes() {
        return Err(ElectrostaticError::ShapeMismatch(format!(
            "phi length {} != node count {}",
            phi.len(),
            mesh.n_nodes()
        )));
    }
    check_connectivity(mesh)?;
    Ok(mesh
        .tris
        .iter()
        .map(|tri| {
            let (grads, _gram, _signed, _abs) = tri_bary_grads(&tri_coords_2d(mesh, tri));
            let mut g = [0.0_f64; 2];
            for p in 0..3 {
                let ap = phi[tri[p] as usize];
                g[0] += ap * grads[p][0];
                g[1] += ap * grads[p][1];
            }
            [-g[0], -g[1]]
        })
        .collect())
}

/// Maxwell capacitance matrix by the energy method from `N` unit-voltage
/// solves on an assembled 2-D system: conductor *i* at 1 V, every other
/// conductor and the ground at 0 V, `C_ij = φ⁽ⁱ⁾ᵀ K φ⁽ʲ⁾`.
///
/// Returns F/m for a [`Geometry2d::Planar`] system and total farads (F) for
/// a [`Geometry2d::Axisymmetric`] system (when coordinates are in metres).
///
/// `conductors` and `ground` must be the sets given to
/// [`assemble_electrostatic_2d`] / [`assemble_electrostatic_axisymmetric`].
///
/// # Errors
///
/// [`ElectrostaticError::EmptyElectrode`] / [`ElectrostaticError::ShapeMismatch`]
/// for an empty or out-of-range terminal;
/// [`ElectrostaticError::Factorization`] if a solve fails.
pub fn extract_capacitance_2d(
    sys: &ElectrostaticSystem,
    conductors: &[Electrode],
    ground: &[u32],
) -> Result<CapacitanceMatrix, ElectrostaticError> {
    let n = conductors.len();
    check_terminals(conductors, ground, sys.n_nodes)?;

    let mut phis: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut pinned_value = vec![0.0_f64; sys.n_nodes];
        for (k, c) in conductors.iter().enumerate() {
            let v = if k == i { 1.0 } else { 0.0 };
            for &node in &c.nodes {
                pinned_value[node as usize] = v;
            }
        }
        phis.push(sys.solve_with_pinned(&pinned_value)?);
    }

    let mut c = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let v = bilinear_form(sys.k_full.as_ref(), &phis[i], &phis[j]);
            c[i][j] = v;
            c[j][i] = v;
        }
    }

    Ok(CapacitanceMatrix {
        names: conductors.iter().map(|c| c.name.clone()).collect(),
        c,
        c_flux_diag: vec![None; n],
    })
}
