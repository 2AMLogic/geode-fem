//! Steady DC **current conduction** on tetrahedral and axisymmetric meridian meshes.
//!
//! Solves `∇·(σ ∇φ) = 0` with a per-element conductivity `σ` (S/m), Dirichlet
//! terminals and insulating (natural, `σ ∂φ/∂n = 0`) boundaries. The scalar P1 stiffness uses
//! the tetrahedral volume or the full revolved meridian volume `2π r dr dz`.
//!
//! # Outputs
//!
//! * [`ConductionSystem::conductance_matrix`] — the N×N terminal conductance
//!   matrix `G` (S): N solves sharing one LU; symmetric; rows sum to zero.
//! * [`ConductionSystem::solve`] — one operating point: potential, per-element
//!   current density `J = σE`, Joule density `σ|∇φ|²`, terminal currents,
//!   total dissipated power and its balance against `Σ V_i I_i`, and the
//!   solver residual.
//!
//! # Conditioning for 12+ decades of contrast
//!
//! Normalise `σ` by its maximum on the retained conducting elements and
//! Jacobi-scale the reduced matrix `D^-1/2 K D^-1/2` before the sparse
//! LU. The solver checks the unscaled relative residual `‖K u − b‖/‖b‖`
//! against [`ConductionOptions::residual_tol`]. Matrix evaluations also
//! check the accuracy of local fields used in the energy integrals.
//!
//! Quantities that would suffer cancellation when `φ` is nearly constant over
//! a highly conducting region are evaluated **element-wise from gradients**:
//! `G_ij = Σ_t σ_t V_t ∇φ_i·∇φ_j` (symmetric by construction) rather than
//! from `φᵀKφ`. Ideal-contact currents are independent nodal reactions
//! integrated from these fields against the contact's basis gradients.
//!
//! # Lumped external resistance
//!
//! A terminal with `r_ext = Some(R)` becomes **one equipotential unknown**
//! `u_i` tied to its applied voltage `V_i` through `g = 1/R`. `r_ext = None`
//! keeps the Dirichlet pin. `G` then describes the network including the
//! series resistors, with terminal `i` at the external side of `R`.
//!
//! # Conductivity derivatives
//!
//! For unit drives i and j the bilinear energy is
//! `G_ij = Σ_t σ_t V_t ∇φ_i·∇φ_j + Σ_k g_k (δ_ik − u_ik)(δ_jk − u_jk)`,
//! where u is the metal potential and g the fixed series conductance.
//! Varying φ_i gives `Σ_t σ_t V_t ∇δφ_i·∇φ_j − Σ_k g_k δu_ik(δ_jk − u_jk)`.
//! This vanishes by the weak equation for drive j, since the variation
//! vanishes on pinned nodes and is constant on each resistor contact.
//! Likewise for φ_j. Thus only the explicit σ dependence remains:
//! `∂G_ij/∂σ_r = Σ_{t in r} V_t ∇φ_i·∇φ_j`. Weighting all derivatives
//! by their conductivities recovers G minus the resistor energy.
//!
//! Each matrix evaluation uses the terminal fields for both the forward
//! observables and any requested derivatives. Unit-drive residuals are
//! evaluated on the unmerged element couplings in double-double precision.
//! Resolved fields need no refinement. Otherwise corrections use the same LU.
//!
//! # Zero conductivity
//!
//! A node touched only by `σ = 0` tets carries no current and is dropped
//! from the unknowns (`φ = 0` is reported there). A conducting island joined
//! to no terminal has an arbitrary constant potential. It contributes no
//! field or energy, so it is eliminated and its potential is set to zero.

use faer::Mat;
use faer::sparse::{SparseColMat, Triplet};

#[cfg(feature = "tensor")]
use crate::analytic::waveguide::TriMesh;
use crate::assembly::electrostatic::{ElectrostaticError, coords_of, tet_bary_grads};
#[cfg(feature = "tensor")]
use crate::assembly::electrostatic_2d::{
    Geometry2d, recover_e_field_2d, tri_coords_2d, tri_p1_local_2d, validate_mesh_2d,
};
use crate::elements::nedelec_p2::tet_barycentric_gradients;
use crate::mesh::TetMesh;
use crate::sparse_ops::{norm2, spmv};
use crate::vec3::dot3;

/// A conduction terminal: a named node set, either pinned (`r_ext = None`)
/// or held through a lumped resistance (Ω).
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionTerminal {
    /// Terminal name (for the named accessors on [`ConductanceMatrix`]).
    pub name: String,
    /// 0-based node indices (into the mesh node array); must be non-empty and
    /// disjoint from every other terminal.
    pub nodes: Vec<u32>,
    /// Lumped series resistance (Ω, finite and `> 0`) to the applied voltage.
    pub r_ext: Option<f64>,
}

/// Solver tolerances for [`assemble_conduction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConductionOptions {
    /// Relative residual threshold for `solve`. The unit-drive matrix solver
    /// also uses this tolerance for its field error bound.
    pub refine_above: f64,
    /// Maximum residual refinement steps for an individual `solve`.
    pub max_refine: usize,
    /// Fail with `NotConverged` if the final relative residual exceeds this.
    pub residual_tol: f64,
}

impl Default for ConductionOptions {
    fn default() -> Self {
        Self {
            refine_above: 1e-13,
            max_refine: 5,
            residual_tol: 1e-10,
        }
    }
}

/// An assembled, factored conduction problem.
#[derive(Debug)]
pub struct ConductionSystem<M = TetMesh> {
    n_nodes: usize,
    volumes: Vec<f64>,
    field: FieldRecovery<M>,
    dimensions: fn(&M) -> (usize, usize),
    element_nodes: fn(&M, usize) -> &[u32],
    names: Vec<String>,
    nodes: Vec<Vec<u32>>,
    /// Normalised `1/R` (conductance, in units of `σ_max·m`) per terminal.
    g_hat: Vec<Option<f64>>,
    /// Reduced DOF of a node: `None` for pinned or inactive nodes.
    dof_of_node: Vec<Option<usize>>,
    /// Conducting elements with a constant potential enforced by connectivity.
    equipotential: Vec<bool>,
    /// Unmerged element couplings `(a, b, σ̂ k_ab)`. The unit-drive
    /// solve forms its residual from these, so that contact cancellation
    /// and sub-ulp parallel paths are not lost in the assembled matrix.
    couplings: Vec<(u32, u32, Dd)>,
    /// Connected blocks of the reduced system. A pinned contact can isolate
    /// a well-conditioned branch from an almost floating one.
    block_of_dof: Vec<usize>,
    n_blocks: usize,
    /// h²/(σ̂ volume) bounds the squared voltage drop across each element
    /// per unit field energy. Zero denotes an eliminated element.
    element_resistance_bound: Vec<f64>,
    path_resistance_bound: f64,
    /// Integral of -∇N for contact test functions on incident elements.
    reactions: Vec<(usize, usize, [f64; 3])>,
    #[cfg(test)]
    back_solves: std::sync::atomic::AtomicUsize,
    /// Reduced DOF of each r_ext terminal.
    dof_of_terminal: Vec<Option<usize>>,
    sigma: Vec<f64>,
    sigma_max: f64,
    /// Full normalised stiffness (`σ/σ_max`), `n_nodes × n_nodes`.
    k_full: SparseColMat<usize, f64>,
    /// Reduced normalised matrix (with `g` on r_ext diagonals), unscaled.
    k_red: SparseColMat<usize, f64>,
    scale: Vec<f64>,
    lu: faer::sparse::linalg::solvers::Lu<usize, f64>,
    n_dof: usize,
    opts: ConductionOptions,
}

/// Conductance and its derivatives from the same unit-voltage solves.
#[derive(Debug, Clone)]
pub struct ConductanceSensitivity {
    /// Forward matrix.
    pub matrix: ConductanceMatrix,
    /// Operating point with only the first terminal excited.
    pub first: ConductionSolution,
    /// `dg_dsigma[region][i][j]` in mesh length units.
    pub dg_dsigma: Vec<Vec<Vec<f64>>>,
}

/// Fields and contact drops after applying the unit-drive superposition
/// identity. All terminal observables contract this same set of fields.
struct UnitSolutions {
    fields: Vec<Vec<[f64; 3]>>,
    drops: Vec<Vec<f64>>,
    first_phi: Vec<f64>,
    first_residual: f64,
    max_residual: f64,
    voltage_sum: Vec<f64>,
    resolved_blocks: Vec<bool>,
}

/// Terminal conductance matrix `G` (S): `I_i = Σ_j G_ij V_j`.
#[derive(Debug, Clone)]
pub struct ConductanceMatrix {
    /// Terminal names in row/column order.
    pub names: Vec<String>,
    /// `G[i][j]` (S).
    pub g: Vec<Vec<f64>>,
    /// Worst relative residual over the N solves.
    pub max_residual: f64,
}

impl ConductanceMatrix {
    /// Index of a named terminal.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// `max |G_ij − G_ji| / max(|G_ij|, |G_ji|)` over off-diagonal pairs.
    pub fn max_rel_asymmetry(&self) -> f64 {
        let n = self.names.len();
        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let (a, b) = (self.g[i][j], self.g[j][i]);
                let d = a.abs().max(b.abs());
                if d > 0.0 {
                    worst = worst.max((a - b).abs() / d);
                }
            }
        }
        worst
    }

    /// `max_i |Σ_j G_ij| / G_ii`: zero when no terminal drains to ground.
    pub fn max_rel_row_sum(&self) -> f64 {
        self.g
            .iter()
            .enumerate()
            .map(|(i, r)| r.iter().sum::<f64>().abs() / self.g[i][i].abs().max(f64::MIN_POSITIVE))
            .fold(0.0, f64::max)
    }
}

/// One operating point of the conduction problem.
#[derive(Debug, Clone)]
pub struct ConductionSolution {
    /// Nodal potential (V), length `n_nodes`. An r_ext terminal's nodes carry
    /// its internal potential `u_i`.
    pub phi: Vec<f64>,
    /// Current density `J = σE` (A/m²) per element. Meridian components are `[radial, axial, 0]`.
    pub j: Vec<[f64; 3]>,
    /// Joule heat density `σ|∇φ|²` (W/m³) per element.
    pub joule_density: Vec<f64>,
    /// Current (A) entering the network at each terminal's external side.
    pub terminal_current: Vec<f64>,
    /// `Σ_t σ_t |∇φ|² V_t` (W): dissipation in the mesh.
    pub power_volume: f64,
    /// `Σ g (V_i − u_i)²` (W): dissipation in the lumped resistors.
    pub power_resistors: f64,
    /// `Σ V_i I_i` (W) from the terminal currents.
    pub power_terminals: f64,
    /// `|P_volume + P_resistors − Σ V_i I_i| / max(|Σ V_i I_i|, tiny)`.
    pub power_rel_mismatch: f64,
    /// Relative residual `‖K u − b‖/‖b‖` of the unscaled reduced system.
    pub residual: f64,
}

fn shape(msg: String) -> ElectrostaticError {
    ElectrostaticError::ShapeMismatch(msg)
}

/// Assemble and factor the conduction problem.
///
/// `sigma` is the per-tet conductivity (S/m, finite, `≥ 0`, not all zero).
///
/// # Errors
///
/// [`ElectrostaticError::ShapeMismatch`] for a bad `sigma`, a node index out
/// of range, overlapping terminals or an invalid `r_ext`;
/// [`ElectrostaticError::EmptyElectrode`] for a terminal with no nodes;
/// [`ElectrostaticError::Assembly`] / [`ElectrostaticError::Factorization`]
/// from faer.
pub fn assemble_conduction(
    mesh: &TetMesh,
    sigma: &[f64],
    terminals: &[ConductionTerminal],
    opts: ConductionOptions,
) -> Result<ConductionSystem, ElectrostaticError> {
    assemble_elements(
        mesh,
        &mesh.tets,
        sigma,
        terminals,
        opts,
        ElementGeometry {
            dimensions: |m| (m.n_nodes(), m.n_tets()),
            element_nodes: |m, t| &m.tets[t],
            local: |m, tet| {
                let coords = coords_of(m, tet);
                let (grads, signed_volume) = tet_barycentric_gradients(&coords);
                Ok(LocalElement {
                    grads,
                    measure: signed_volume.abs(),
                    diameter_sq: diameter_squared(&coords),
                })
            },
            field: |m, phi| {
                Ok(m.tets
                    .iter()
                    .map(|tet| grad_of(&coords_of(m, tet), tet, phi).map(|g| -g))
                    .collect())
            },
        },
    )
}

/// Assemble scalar DC conduction on an (r,z) meridian, integrating the full
/// revolved volume. Conductivity is per triangle. SI outputs assume metres.
///
/// Requires the `tensor` feature.
///
/// # Errors
/// Rejects invalid meridian geometry and the same material and terminal
/// errors as [`assemble_conduction`].
#[cfg(feature = "tensor")]
pub fn assemble_conduction_axisymmetric(
    mesh: &TriMesh,
    sigma: &[f64],
    terminals: &[ConductionTerminal],
    opts: ConductionOptions,
) -> Result<ConductionSystem<TriMesh>, ElectrostaticError> {
    validate_mesh_2d(mesh, Geometry2d::Axisymmetric)?;
    assemble_elements(
        mesh,
        &mesh.tris,
        sigma,
        terminals,
        opts,
        ElementGeometry {
            dimensions: |m| (m.n_nodes(), m.n_tris()),
            element_nodes: |m, t| &m.tris[t],
            local: |m, tri| {
                let coords = tri_coords_2d(m, tri);
                let local = tri_p1_local_2d(&coords, Geometry2d::Axisymmetric)?;
                Ok(LocalElement {
                    grads: local.grads.map(|[r, z]| [r, z, 0.0]),
                    measure: local.measure,
                    diameter_sq: diameter_squared(&coords),
                })
            },
            field: |m, phi| {
                Ok(recover_e_field_2d(m, phi)?
                    .into_iter()
                    .map(|[r, z]| [r, z, 0.0])
                    .collect())
            },
        },
    )
}

type FieldRecovery<M> = fn(&M, &[f64]) -> Result<Vec<[f64; 3]>, ElectrostaticError>;

struct LocalElement<const N: usize> {
    grads: [[f64; 3]; N],
    measure: f64,
    diameter_sq: f64,
}

fn diameter_squared<const D: usize>(coords: &[[f64; D]]) -> f64 {
    let mut largest = 0.0_f64;
    for (i, a) in coords.iter().enumerate() {
        for b in &coords[..i] {
            largest = largest.max(a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum());
        }
    }
    largest
}

struct ElementGeometry<M, const N: usize> {
    dimensions: fn(&M) -> (usize, usize),
    element_nodes: fn(&M, usize) -> &[u32],
    local: fn(&M, &[u32; N]) -> Result<LocalElement<N>, ElectrostaticError>,
    field: FieldRecovery<M>,
}

/// Cut the conducting mesh at each equipotential contact. Components incident
/// to zero or one contact have identically zero field energy. A floating
/// component can be grounded arbitrarily. A component touching one contact
/// follows that contact, including an unknown potential behind a resistor.
fn eliminate_equipotential_regions<const N: usize>(
    elements: &[[u32; N]],
    sigma: &[f64],
    owner: &mut [Option<usize>],
    contacts: &mut [Vec<u32>],
) -> Vec<bool> {
    let mut incident = vec![Vec::new(); owner.len()];
    for (t, nodes) in elements.iter().enumerate() {
        if sigma[t] > 0.0 {
            for &node in nodes {
                if owner[node as usize].is_none() {
                    incident[node as usize].push(t);
                }
            }
        }
    }
    let mut visited = vec![false; elements.len()];
    let mut equipotential = vec![false; elements.len()];
    let mut component = Vec::new();
    for seed in 0..elements.len() {
        if visited[seed] || sigma[seed] == 0.0 {
            continue;
        }
        component.clear();
        component.push(seed);
        visited[seed] = true;
        let mut cursor = 0;
        while cursor < component.len() {
            for &node in &elements[component[cursor]] {
                for next in incident[node as usize].drain(..) {
                    if !visited[next] {
                        visited[next] = true;
                        component.push(next);
                    }
                }
            }
            cursor += 1;
        }
        let mut boundary = component
            .iter()
            .flat_map(|&t| &elements[t])
            .filter_map(|&n| owner[n as usize]);
        let terminal = boundary.next();
        if boundary.any(|t| Some(t) != terminal) {
            continue;
        }
        for &t in &component {
            equipotential[t] = true;
            if let Some(terminal) = terminal {
                for &node in &elements[t] {
                    if owner[node as usize].replace(terminal).is_none() {
                        contacts[terminal].push(node);
                    }
                }
            }
        }
    }
    equipotential
}

fn assemble_elements<M, const N: usize>(
    mesh: &M,
    elements: &[[u32; N]],
    sigma: &[f64],
    terminals: &[ConductionTerminal],
    opts: ConductionOptions,
    geometry: ElementGeometry<M, N>,
) -> Result<ConductionSystem<M>, ElectrostaticError> {
    let (n_nodes, n_elements) = (geometry.dimensions)(mesh);
    if sigma.len() != n_elements {
        return Err(shape(format!(
            "sigma length {} != element count {n_elements}",
            sigma.len()
        )));
    }
    if let Some(s) = sigma.iter().find(|s| !s.is_finite() || **s < 0.0) {
        return Err(shape(format!("sigma must be finite and >= 0, got {s}")));
    }
    if sigma.iter().all(|&s| s == 0.0) {
        return Err(shape("sigma is zero everywhere".into()));
    }
    if terminals.is_empty() {
        return Err(shape("no terminals".into()));
    }

    // Terminal bookkeeping: owner of each node.
    let mut owner: Vec<Option<usize>> = vec![None; n_nodes];
    for (ti, t) in terminals.iter().enumerate() {
        if t.nodes.is_empty() {
            return Err(ElectrostaticError::EmptyElectrode(t.name.clone()));
        }
        if let Some(r) = t.r_ext
            && !(r.is_finite() && r > 0.0)
        {
            return Err(shape(format!(
                "terminal {}: r_ext must be finite and > 0, got {r}",
                t.name
            )));
        }
        for &n in &t.nodes {
            let n = n as usize;
            if n >= n_nodes {
                return Err(shape(format!(
                    "terminal {}: node {n} >= node count {n_nodes}",
                    t.name
                )));
            }
            if owner[n].is_some_and(|o| o != ti) {
                return Err(shape(format!(
                    "node {n} belongs to more than one terminal ({})",
                    t.name
                )));
            }
            owner[n] = Some(ti);
        }
    }

    let mut nodes: Vec<_> = terminals.iter().map(|t| t.nodes.clone()).collect();
    let equipotential = eliminate_equipotential_regions(elements, sigma, &mut owner, &mut nodes);

    // A dead-end region contributes neither stiffness nor a conductivity scale.
    // In an open circuit only the (possibly empty) resistor system remains.
    let sigma_max = sigma
        .iter()
        .zip(&equipotential)
        .filter_map(|(&s, &constant)| (!constant && s > 0.0).then_some(s))
        .reduce(f64::max)
        .unwrap_or(1.0);

    let mut active = vec![false; n_nodes];
    for (t, nodes) in elements.iter().enumerate() {
        if sigma[t] / sigma_max > 0.0 && !equipotential[t] {
            for &node in nodes {
                active[node as usize] = true;
            }
        }
    }

    // Reduced DOFs: active non-terminal nodes are unknowns; Dirichlet
    // terminal nodes are pinned; r_ext terminals share one DOF.
    let mut dof_of_node: Vec<Option<usize>> = vec![None; n_nodes];
    let mut dof_of_terminal: Vec<Option<usize>> = vec![None; terminals.len()];
    let mut n_dof = 0usize;
    for (ti, t) in terminals.iter().enumerate() {
        if t.r_ext.is_some() {
            dof_of_terminal[ti] = Some(n_dof);
            for &n in &nodes[ti] {
                dof_of_node[n as usize] = Some(n_dof);
            }
            n_dof += 1;
        }
    }
    for n in 0..n_nodes {
        if owner[n].is_none() && active[n] {
            dof_of_node[n] = Some(n_dof);
            n_dof += 1;
        }
    }

    let g_hat: Vec<Option<f64>> = terminals
        .iter()
        .map(|t| t.r_ext.map(|r| 1.0 / (r * sigma_max)))
        .collect();

    // Full normalised stiffness.
    let mut trips: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_elements * N * N);
    let mut couplings = Vec::new();
    let mut reactions = Vec::new();
    let mut element_resistance_bound = vec![0.0; n_elements];
    let mut volumes = Vec::with_capacity(n_elements);
    for (t, element) in elements.iter().enumerate() {
        let LocalElement {
            measure: volume,
            grads,
            diameter_sq,
        } = (geometry.local)(mesh, element)?;
        volumes.push(volume);
        let s = sigma[t] / sigma_max;
        if s == 0.0 || equipotential[t] {
            continue;
        }
        element_resistance_bound[t] = diameter_sq / (s * volume);
        for (p, &node) in element.iter().enumerate() {
            let row = node as usize;
            if let Some(contact) = owner[row]
                && g_hat[contact].is_none()
            {
                reactions.push((contact, t, grads[p].map(|g| -g * volume)));
            }
            for q in 0..N {
                let col = element[q] as usize;
                let stiffness = volume * dot3(grads[p], grads[q]);
                trips.push(Triplet::new(row, col, s * stiffness));
                if p < q && stiffness != 0.0 {
                    couplings.push((element[p], element[q], Dd::product(s, stiffness)));
                }
            }
        }
    }
    let k_full = SparseColMat::<usize, f64>::try_new_from_triplets(n_nodes, n_nodes, &trips)
        .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))?;

    let mut red: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(trips.len());
    let kr = k_full.as_ref();
    let (cp, ri, kv) = (kr.col_ptr(), kr.row_idx(), kr.val());
    for j in 0..n_nodes {
        let Some(dj) = dof_of_node[j] else { continue };
        for k in cp[j]..cp[j + 1] {
            if let Some(di) = dof_of_node[ri[k]] {
                red.push(Triplet::new(di, dj, kv[k]));
            }
        }
    }
    for (ti, g) in g_hat.iter().enumerate() {
        if let (Some(g), Some(d)) = (g, dof_of_terminal[ti]) {
            red.push(Triplet::new(d, d, *g));
        }
    }
    let k_red = SparseColMat::<usize, f64>::try_new_from_triplets(n_dof, n_dof, &red)
        .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))?;

    // Jacobi scaling D^-1/2 K D^-1/2 and LU of the scaled matrix.
    let mut diag = vec![0.0_f64; n_dof];
    {
        let r = k_red.as_ref();
        let (cp, ri, v) = (r.col_ptr(), r.row_idx(), r.val());
        for j in 0..n_dof {
            for k in cp[j]..cp[j + 1] {
                if ri[k] == j {
                    diag[j] += v[k];
                }
            }
        }
    }
    if let Some(d) = diag.iter().find(|d| d.is_nan() || **d <= 0.0) {
        return Err(ElectrostaticError::Factorization(format!(
            "non-positive reduced diagonal {d}"
        )));
    }
    let scale: Vec<f64> = diag.iter().map(|d| 1.0 / d.sqrt()).collect();
    let mut scaled: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(red.len());
    {
        let r = k_red.as_ref();
        let (cp, ri, v) = (r.col_ptr(), r.row_idx(), r.val());
        for j in 0..n_dof {
            for k in cp[j]..cp[j + 1] {
                scaled.push(Triplet::new(ri[k], j, v[k] * scale[ri[k]] * scale[j]));
            }
        }
    }
    let k_scaled = SparseColMat::<usize, f64>::try_new_from_triplets(n_dof, n_dof, &scaled)
        .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))?;
    let lu = k_scaled
        .as_ref()
        .sp_lu()
        .map_err(|e| ElectrostaticError::Factorization(format!("{e:?}")))?;

    let mut block_of_dof = vec![usize::MAX; n_dof];
    let mut n_blocks = 0;
    let mut stack = Vec::new();
    for seed in 0..n_dof {
        if block_of_dof[seed] != usize::MAX {
            continue;
        }
        stack.push(seed);
        block_of_dof[seed] = n_blocks;
        while let Some(d) = stack.pop() {
            for next in k_red.as_ref().row_idx_of_col(d) {
                if block_of_dof[next] == usize::MAX {
                    block_of_dof[next] = n_blocks;
                    stack.push(next);
                }
            }
        }
        n_blocks += 1;
    }
    // An active node has a simple path to an applied voltage. It crosses
    // each element at most once and at most one external resistor.
    let path_resistance_bound = element_resistance_bound.iter().sum::<f64>()
        + g_hat
            .iter()
            .flatten()
            .map(|g| g.recip())
            .fold(0.0, f64::max);
    Ok(ConductionSystem {
        element_resistance_bound,
        path_resistance_bound,
        reactions,
        block_of_dof,
        n_blocks,
        #[cfg(test)]
        back_solves: std::sync::atomic::AtomicUsize::new(0),
        n_nodes,
        volumes,
        field: geometry.field,
        dimensions: geometry.dimensions,
        element_nodes: geometry.element_nodes,
        couplings,
        names: terminals.iter().map(|t| t.name.clone()).collect(),
        nodes,
        g_hat,
        dof_of_node,
        dof_of_terminal,
        sigma: sigma.to_vec(),
        sigma_max,
        equipotential,
        k_full,
        k_red,
        scale,
        lu,
        n_dof,
        opts,
    })
}

impl<M> ConductionSystem<M> {
    /// Number of terminals.
    pub fn n_terminals(&self) -> usize {
        self.names.len()
    }

    fn back_solve(&self, rhs: &[f64]) -> Vec<f64> {
        use faer::linalg::solvers::Solve;
        #[cfg(test)]
        self.back_solves
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut m = Mat::from_fn(self.n_dof, 1, |i, _| rhs[i] * self.scale[i]);
        self.lu.solve_in_place(m.as_mut());
        (0..self.n_dof).map(|i| m[(i, 0)] * self.scale[i]).collect()
    }

    /// Solve the reduced system for `b`; returns `(u, relative residual)`.
    fn solve_reduced(&self, b: &[f64]) -> Result<(Vec<f64>, f64), ElectrostaticError> {
        let bn = stable_norm(b);
        if bn == 0.0 {
            return Ok((vec![0.0; self.n_dof], 0.0));
        }
        let mut u = self.back_solve(b);
        let mut rel = 0.0;
        for step in 0..=self.opts.max_refine {
            let ku = spmv(self.k_red.as_ref(), &u);
            let r: Vec<f64> = b.iter().zip(&ku).map(|(b, k)| b - k).collect();
            rel = stable_norm(&r) / bn;
            if rel <= self.opts.refine_above || step == self.opts.max_refine {
                break;
            }
            for (ui, di) in u.iter_mut().zip(self.back_solve(&r)) {
                *ui += di;
            }
        }
        if rel.is_nan() || rel > self.opts.residual_tol {
            return Err(ElectrostaticError::NotConverged(format!(
                "conduction relative residual {rel:.3e} > {:.3e}",
                self.opts.residual_tol
            )));
        }
        Ok((u, rel))
    }

    /// Full potential, internal terminal potentials and residual for
    /// applied terminal voltages.
    fn potential(&self, v: &[f64]) -> Result<(Vec<f64>, f64), ElectrostaticError> {
        if v.len() != self.n_terminals() {
            return Err(shape(format!(
                "voltages length {} != terminal count {}",
                v.len(),
                self.n_terminals()
            )));
        }
        if let Some(x) = v.iter().find(|x| !x.is_finite()) {
            return Err(shape(format!("non-finite terminal voltage {x}")));
        }
        let mut phi = vec![0.0_f64; self.n_nodes];
        for (ti, nodes) in self.nodes.iter().enumerate() {
            if self.g_hat[ti].is_none() {
                for &n in nodes {
                    phi[n as usize] = v[ti];
                }
            }
        }
        // b = -K[free, pinned] V_pinned + g V on r_ext DOFs.
        let mut b = vec![0.0_f64; self.n_dof];
        let kr = self.k_full.as_ref();
        let (cp, ri, kv) = (kr.col_ptr(), kr.row_idx(), kr.val());
        for (ti, nodes) in self.nodes.iter().enumerate() {
            if self.g_hat[ti].is_some() || v[ti] == 0.0 {
                continue;
            }
            for &n in nodes {
                let j = n as usize;
                for k in cp[j]..cp[j + 1] {
                    if let Some(di) = self.dof_of_node[ri[k]] {
                        b[di] -= kv[k] * v[ti];
                    }
                }
            }
        }
        for (ti, g) in self.g_hat.iter().enumerate() {
            if let (Some(g), Some(d)) = (g, self.dof_of_terminal[ti]) {
                b[d] += g * v[ti];
            }
        }
        let (u, rel) = self.solve_reduced(&b)?;
        for (n, d) in self.dof_of_node.iter().enumerate() {
            if let Some(d) = d {
                phi[n] = u[*d];
            }
        }
        Ok((phi, rel))
    }

    /// Bound the error using the *unassembled* residual. Along a path to
    /// a voltage pin, Cauchy-Schwarz gives |e_node|² ≤ R_path (eᵀKe).
    /// Since eᵀKe = eᵀr, its square root is at most √R_path ‖r‖₁.
    /// Compare that global bound to a lower bound on each element's field
    /// energy norm (its nodal voltage span divided by √R_element), and to
    /// each external resistor's energy norm. An ordinary, resolved forward
    /// drive can therefore finish after its first back-solve.
    fn fields_resolved(&self, mesh: &M, drive: usize, phi: &[Dd], residual_l1: f64) -> bool {
        let error = self.path_resistance_bound.sqrt() * residual_l1;
        let tol = self.opts.refine_above.min(1e-13);
        if !error.is_finite() || tol <= 0.0 {
            return false;
        }
        for (t, &resistance) in self.element_resistance_bound.iter().enumerate() {
            if resistance == 0.0 {
                continue;
            }
            let nodes = (self.element_nodes)(mesh, t);
            let origin = phi[nodes[0] as usize];
            let (mut min, mut max) = (0.0_f64, 0.0_f64);
            for &node in &nodes[1..] {
                let drop = (phi[node as usize] - origin).hi;
                min = min.min(drop);
                max = max.max(drop);
            }
            if error > tol * ((max - min) / resistance.sqrt()) {
                return false;
            }
        }
        self.g_hat.iter().enumerate().all(|(k, g)| {
            g.is_none_or(|g| {
                let drop = Dd::from(f64::from(k == drive)) - phi[self.nodes[k][0] as usize];
                error <= tol * (drop.hi.abs() * g.sqrt())
            })
        })
    }

    /// Unit-voltage forward solve on the existing LU. Form Kφ from local
    /// differences before summing at shared DOFs. This retains parallel
    /// couplings and contact drops that can disappear in the assembled K.
    fn unit_potential(&self, mesh: &M, drive: usize) -> Result<UnitPotential, ElectrostaticError> {
        let mut phi = vec![Dd::default(); self.n_nodes];
        if self.g_hat[drive].is_none() {
            for &node in &self.nodes[drive] {
                phi[node as usize] = Dd::from(1.0);
            }
        }
        let mut u = vec![Dd::default(); self.n_dof];
        let mut active = vec![true; self.n_blocks];
        let mut last = vec![f64::INFINITY; self.n_blocks];
        let mut rhs_norm = 0.0;
        const MAX_REFINEMENT_STEPS: usize = 60;
        let mut step = 0;
        loop {
            let mut r = vec![Dd::default(); self.n_dof];
            for &(a, b, w) in &self.couplings {
                let flux = w * (phi[b as usize] - phi[a as usize]);
                if let Some(d) = self.dof_of_node[a as usize] {
                    r[d] = r[d] - flux;
                }
                if let Some(d) = self.dof_of_node[b as usize] {
                    r[d] = r[d] + flux;
                }
            }
            for (k, g) in self.g_hat.iter().enumerate() {
                if let (Some(g), Some(d)) = (g, self.dof_of_terminal[k]) {
                    let voltage = f64::from(k == drive);
                    r[d] = r[d] + Dd::from(*g) * (Dd::from(voltage) - u[d]);
                }
            }
            let mut rhs: Vec<_> = r.iter().map(|x| x.hi).collect();
            let norm = stable_norm(&rhs);
            if step == 0 {
                rhs_norm = norm;
            }
            let residual = if rhs_norm == 0.0 {
                norm
            } else {
                norm / rhs_norm
            };
            let certified = step > 0
                && residual <= self.opts.residual_tol
                && self.fields_resolved(mesh, drive, &phi, rhs.iter().map(|x| x.abs()).sum());
            for (x, &block) in rhs.iter_mut().zip(&self.block_of_dof) {
                if !active[block] {
                    *x = 0.0;
                }
            }
            if certified || step == MAX_REFINEMENT_STEPS || rhs.iter().all(|&x| x == 0.0) {
                if !residual.is_finite() || residual > self.opts.residual_tol {
                    return Err(ElectrostaticError::NotConverged(format!(
                        "unresolved conductivity sensitivity: unit-drive relative residual {residual:.3e}"
                    )));
                }
                // A zero residual on an active block needs no correction.
                let resolved = last
                    .iter()
                    .enumerate()
                    .map(|(k, &correction)| {
                        certified
                            || (active[k] && step < MAX_REFINEMENT_STEPS)
                            || correction <= 1e-18
                    })
                    .collect();
                return Ok(UnitPotential {
                    hi: phi.iter().map(|x| x.hi).collect(),
                    lo: phi.iter().map(|x| x.lo).collect(),
                    residual,
                    resolved,
                });
            }
            let delta = self.back_solve(&rhs);
            if delta.iter().any(|d| !d.is_finite()) {
                return Err(ElectrostaticError::NotConverged(
                    "unresolved conductivity sensitivity: non-finite potential correction".into(),
                ));
            }
            let mut size = vec![0.0_f64; self.n_blocks];
            for ((ui, &di), &block) in u.iter_mut().zip(&delta).zip(&self.block_of_dof) {
                if active[block] {
                    size[block] = size[block].max(di.abs());
                    *ui = *ui + Dd::from(di);
                }
            }
            for (value, d) in phi.iter_mut().zip(&self.dof_of_node) {
                if let Some(d) = d {
                    *value = u[*d];
                }
            }
            for (k, running) in active.iter_mut().enumerate() {
                if *running {
                    // Stop each independent block at stagnation. The last
                    // correction measures whether its fields can be used.
                    *running = size[k] != 0.0 && (step < 2 || size[k] < 0.5 * last[k]);
                    last[k] = size[k];
                }
            }
            step += 1;
        }
    }

    fn electric_field(&self, mesh: &M, phi: &[f64]) -> Result<Vec<[f64; 3]>, ElectrostaticError> {
        let mut field = (self.field)(mesh, phi)?;
        for (value, &constant) in field.iter_mut().zip(&self.equipotential) {
            if constant {
                *value = [0.0; 3];
            }
        }
        Ok(field)
    }

    fn field_from_parts(
        &self,
        mesh: &M,
        hi: &[f64],
        lo: &[f64],
    ) -> Result<Vec<[f64; 3]>, ElectrostaticError> {
        let mut field = self.electric_field(mesh, hi)?;
        if lo.iter().any(|&x| x != 0.0) {
            for (e, de) in field.iter_mut().zip(self.electric_field(mesh, lo)?) {
                for (a, b) in e.iter_mut().zip(de) {
                    *a += b;
                }
            }
        }
        Ok(field)
    }

    /// External minus internal voltage at each equipotential contact.
    fn terminal_drops(&self, phi: &[f64], v: &[f64]) -> Vec<f64> {
        self.nodes
            .iter()
            .zip(v)
            .map(|(nodes, voltage)| voltage - phi[nodes[0] as usize])
            .collect()
    }

    /// Solve for the applied terminal voltages `v` (V, one per terminal).
    ///
    /// # Errors
    ///
    /// [`ElectrostaticError::ShapeMismatch`] on a length mismatch or
    /// non-finite voltage; [`ElectrostaticError::NotConverged`] if the
    /// residual exceeds [`ConductionOptions::residual_tol`].
    pub fn solve(&self, mesh: &M, v: &[f64]) -> Result<ConductionSolution, ElectrostaticError> {
        if (self.dimensions)(mesh) != (self.n_nodes, self.volumes.len()) {
            return Err(shape("mesh differs from the assembled system".into()));
        }
        let (phi, residual) = self.potential(v)?;
        let field = self.electric_field(mesh, &phi)?;
        let drops = self.terminal_drops(&phi, v);
        Ok(self.solution_from_potential(&field, v, &drops, phi, residual))
    }

    fn solution_from_potential(
        &self,
        field: &[[f64; 3]],
        v: &[f64],
        drops: &[f64],
        phi: Vec<f64>,
        residual: f64,
    ) -> ConductionSolution {
        let mut j = Vec::with_capacity(field.len());
        let mut joule = Vec::with_capacity(field.len());
        let mut power_volume = 0.0;
        for ((e, &s), vol) in field.iter().zip(&self.sigma).zip(&self.volumes) {
            let current_density = e.map(|v| s * v);
            j.push(current_density);
            let q = dot3(current_density, *e);
            joule.push(q);
            power_volume += q * vol;
        }

        // Test the same field against each ideal contact's nodal basis.
        // Applying the assembled K to rounded nodal voltages would lose
        // small reactions on highly conductive elements near a driven pin.
        let mut terminal_current = vec![0.0; self.n_terminals()];
        for &(contact, element, weight) in &self.reactions {
            terminal_current[contact] += dot3(weight, j[element]);
        }
        let mut power_resistors = 0.0;
        for (ti, g) in self.g_hat.iter().enumerate() {
            if let Some(g) = g {
                let current = g * self.sigma_max * drops[ti];
                terminal_current[ti] = current;
                power_resistors += current * drops[ti];
            }
        }
        let power_terminals: f64 = v.iter().zip(&terminal_current).map(|(a, b)| a * b).sum();
        let power_rel_mismatch = (power_volume + power_resistors - power_terminals).abs()
            / power_terminals.abs().max(f64::MIN_POSITIVE);

        ConductionSolution {
            phi,
            j,
            joule_density: joule,
            terminal_current,
            power_volume,
            power_resistors,
            power_terminals,
            power_rel_mismatch,
            residual,
        }
    }

    /// The N×N terminal conductance matrix from N unit-voltage solves.
    ///
    /// `G_ij = Σ_t σ_t V_t ∇φ_i·∇φ_j + Σ_k g_k (δ_ki − u_k^i)(δ_kj − u_k^j)`
    /// (the second term only for r_ext terminals): symmetric by construction
    /// and free of the cancellation that `φᵀKφ` suffers at high contrast.
    ///
    /// # Errors
    ///
    /// As [`solve`](Self::solve).
    pub fn conductance_matrix(&self, mesh: &M) -> Result<ConductanceMatrix, ElectrostaticError> {
        Ok(self.matrix_from_fields(&self.unit_solutions(mesh)?))
    }

    /// Compute the matrix and the operating point with the first terminal at
    /// 1 V and the others grounded, using one potential solve per terminal.
    ///
    /// # Errors
    ///
    /// As [`solve`](Self::solve).
    pub fn conductance_matrix_with_first_solution(
        &self,
        mesh: &M,
    ) -> Result<(ConductanceMatrix, ConductionSolution), ElectrostaticError> {
        Ok(self.matrix_and_first(self.unit_solutions(mesh)?))
    }

    fn check_sensitivity_fields(
        &self,
        mesh: &M,
        regions: &[Option<usize>],
        check_full_matrix: bool,
        drives: &UnitSolutions,
    ) -> Result<(), ElectrostaticError> {
        let stiffness = self.k_red.as_ref();
        let mut needed = vec![check_full_matrix; self.n_blocks];
        for (t, label) in regions.iter().enumerate() {
            if label.is_some() && !self.equipotential[t] {
                for &node in (self.element_nodes)(mesh, t) {
                    if let Some(d) = self.dof_of_node[node as usize] {
                        needed[self.block_of_dof[d]] = true;
                    }
                }
            }
        }
        if needed
            .iter()
            .zip(&drives.resolved_blocks)
            .any(|(&need, &ok)| need && !ok)
        {
            return Err(ElectrostaticError::NotConverged(
                "unresolved conductivity sensitivity: unit-drive refinement stalled".into(),
            ));
        }
        let required = |d: usize| needed[self.block_of_dof[d]];
        let mut stack = Vec::new();
        let observable = if check_full_matrix {
            "conductivity sensitivity of the resistance"
        } else {
            "conductivity sensitivity"
        };

        // A stiff cluster with only roundoff-scale links to prescribed
        // voltages can drift almost freely. That drift corrupts fields in
        // adjoining elements even when the residual and their voltage
        // differences look fine. Follow links from the prescribed voltages,
        // testing each link against the destination's reduced diagonal.
        // This admits a weak region next to a well-anchored stiff one.
        const ANCHOR_TOL: f64 = 64.0 * f64::EPSILON;
        let mut anchored = vec![false; self.n_dof];
        let mut visit = |d: usize, link: f64, stack: &mut Vec<usize>| {
            if required(d)
                && !anchored[d]
                && link.abs() * self.scale[d] * self.scale[d] > ANCHOR_TOL
            {
                anchored[d] = true;
                stack.push(d);
            }
        };

        let full = self.k_full.as_ref();
        for (ti, nodes) in self.nodes.iter().enumerate() {
            if let (Some(d), Some(g)) = (self.dof_of_terminal[ti], self.g_hat[ti]) {
                visit(d, g, &mut stack);
            } else {
                for &node in nodes {
                    let col = node as usize;
                    for (row, &link) in full.row_idx_of_col(col).zip(full.val_of_col(col)) {
                        if let Some(d) = self.dof_of_node[row] {
                            visit(d, link, &mut stack);
                        }
                    }
                }
            }
        }
        while let Some(d) = stack.pop() {
            for (next, &link) in stiffness.row_idx_of_col(d).zip(stiffness.val_of_col(d)) {
                visit(next, link, &mut stack);
            }
        }
        for (d, &ok) in anchored.iter().enumerate() {
            if required(d) && !ok {
                return Err(ElectrostaticError::NotConverged(format!(
                    "unresolved {observable}: coupled DOF {d} has no terminal anchoring above roundoff"
                )));
            }
        }
        // Applying 1 V to every terminal gives a constant potential, even
        // with series contacts. A path of individually resolved links can
        // still leave a stiff cluster nearly floating on a refined mesh.
        // Check the actual superposition before using it to recover fields.
        // Allow roughly half the working precision for accumulated error
        // in the unit solves. This is an absolute tolerance in volts.
        let tolerance = f64::EPSILON.sqrt();
        for (node, &sum) in drives.voltage_sum.iter().enumerate() {
            if let Some(d) = self.dof_of_node[node]
                && required(d)
                && (!sum.is_finite() || (sum - 1.0).abs() > tolerance)
            {
                return Err(ElectrostaticError::NotConverged(format!(
                    "unresolved {observable}: unit terminal potentials at coupled DOF {d} \
                     sum to {sum:.9e} V instead of 1 V"
                )));
            }
        }
        Ok(())
    }

    /// Differentiate G with respect to a uniform conductivity increment
    /// in each design region. Label each element with its region index
    /// or `None` to hold it fixed (required for insulating elements).
    ///
    /// # Errors
    ///
    /// As for [`Self::conductance_matrix`], or for invalid design labels.
    /// Returns [`ElectrostaticError::NotConverged`] if a coupled
    /// potential unknown lacks a path to a prescribed voltage above roundoff
    /// or the unit terminal potentials fail to sum to 1 V within √ε.
    /// Also fails when iterative refinement cannot resolve the potentials,
    /// or a region's energy underflows. Potentials are refined beyond
    /// double precision, so near-zero entries (balanced bridges) carry
    /// only an absolute error.
    pub fn conductance_sensitivity(
        &self,
        mesh: &M,
        regions: &[Option<usize>],
        n_regions: usize,
    ) -> Result<ConductanceSensitivity, ElectrostaticError> {
        self.compute_sensitivity(mesh, regions, n_regions, false)
    }

    /// Compute conductivity derivatives when the caller will also use the
    /// total conductance to differentiate two-terminal resistance. The
    /// returned matrix and operating point come from the refined potentials.
    ///
    /// # Errors
    ///
    /// As for [`Self::conductance_sensitivity`]. The anchoring and voltage
    /// superposition checks also cover branches outside the design regions,
    /// since the resistance derivative uses the total conductance.
    pub fn conductance_sensitivity_for_resistance(
        &self,
        mesh: &M,
        regions: &[Option<usize>],
        n_regions: usize,
    ) -> Result<ConductanceSensitivity, ElectrostaticError> {
        if self.n_terminals() != 2 {
            return Err(shape(
                "resistance sensitivity requires two terminals".into(),
            ));
        }
        self.compute_sensitivity(mesh, regions, n_regions, true)
    }

    fn compute_sensitivity(
        &self,
        mesh: &M,
        regions: &[Option<usize>],
        n_regions: usize,
        check_full_matrix: bool,
    ) -> Result<ConductanceSensitivity, ElectrostaticError> {
        if regions.len() != self.sigma.len() {
            return Err(shape("expected one region label per element".into()));
        }
        for (t, &region) in regions.iter().enumerate() {
            if let Some(r) = region {
                if r >= n_regions {
                    return Err(shape(format!(
                        "element {t}: region {r} outside 0..{n_regions}"
                    )));
                }
                if self.sigma[t] == 0.0 {
                    return Err(shape(format!("region {r} contains insulating element {t}")));
                }
            }
        }
        let drives = self.unit_solutions(mesh)?;
        self.check_sensitivity_fields(mesh, regions, check_full_matrix, &drives)?;
        let dg_dsigma = self.region_integrals(&drives.fields, regions, n_regions)?;
        let (matrix, first) = self.matrix_and_first(drives);
        Ok(ConductanceSensitivity {
            matrix,
            first,
            dg_dsigma,
        })
    }

    fn unit_solutions(&self, mesh: &M) -> Result<UnitSolutions, ElectrostaticError> {
        if (self.dimensions)(mesh) != (self.n_nodes, self.volumes.len()) {
            return Err(shape("mesh differs from the assembled system".into()));
        }
        let n = self.n_terminals();
        let mut fields: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
        let mut contact_drops: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut max_residual = 0.0_f64;
        let mut first_phi = Vec::new();
        let mut first_residual = 0.0;
        let mut largest = vec![(0, Dd::default()); self.n_nodes];
        let mut others = vec![Dd::default(); self.n_nodes];
        let mut resolved = vec![true; self.n_blocks];
        for i in 0..n {
            let mut v = vec![0.0; n];
            v[i] = 1.0;
            let unit = self.unit_potential(mesh, i)?;
            let phi = unit.hi;
            let rel = unit.residual;
            max_residual = max_residual.max(rel);
            let field = self.field_from_parts(mesh, &phi, &unit.lo)?;
            let mut drops = self.terminal_drops(&phi, &v);
            for (drop, nodes) in drops.iter_mut().zip(&self.nodes) {
                *drop -= unit.lo[nodes[0] as usize];
            }
            for (node, (&hi, &lo)) in phi.iter().zip(&unit.lo).enumerate() {
                let value = Dd { hi, lo };
                if hi > largest[node].1.hi {
                    others[node] = others[node] + largest[node].1;
                    largest[node] = (i, value);
                } else {
                    others[node] = others[node] + value;
                }
            }
            for (ok, good) in resolved.iter_mut().zip(unit.resolved) {
                *ok &= good;
            }
            contact_drops.push(drops);
            if i == 0 {
                first_phi = phi;
                first_residual = rel;
            }
            fields.push(field);
        }
        // Unit potentials sum to one. Near a driven pin, recover the field
        // from the other potentials near ground. Sum potentials *before*
        // differentiating: adding rounded opposing fields from two grounded
        // drives could erase a small, resolved bridge imbalance.
        let other_hi: Vec<_> = others.iter().map(|p| p.hi).collect();
        let other_lo: Vec<_> = others.iter().map(|p| p.lo).collect();
        let complement = self.field_from_parts(mesh, &other_hi, &other_lo)?;
        for (t, field) in complement.into_iter().enumerate() {
            if self.sigma[t] == 0.0 || self.equipotential[t] {
                continue;
            }
            let nodes = (self.element_nodes)(mesh, t);
            let drive = largest[nodes[0] as usize].0;
            if nodes.iter().all(|&node| {
                let (i, p) = largest[node as usize];
                i == drive && p.hi > 0.5
            }) {
                fields[drive][t] = field.map(|x| -x);
            }
        }
        for (k, g) in self.g_hat.iter().enumerate() {
            let node = self.nodes[k][0] as usize;
            if g.is_some() && largest[node].0 == k && largest[node].1.hi > 0.5 {
                contact_drops[k][k] = others[node].hi;
            }
        }
        let voltage_sum = largest
            .iter()
            .zip(others)
            .map(|(&(_, p), q)| (p + q).hi)
            .collect();
        Ok(UnitSolutions {
            fields,
            drops: contact_drops,
            first_phi,
            first_residual,
            max_residual,
            voltage_sum,
            resolved_blocks: resolved,
        })
    }

    fn matrix_and_first(&self, drives: UnitSolutions) -> (ConductanceMatrix, ConductionSolution) {
        let matrix = self.matrix_from_fields(&drives);
        let mut v = vec![0.0; self.n_terminals()];
        v[0] = 1.0;
        let first = self.solution_from_potential(
            &drives.fields[0],
            &v,
            &drives.drops[0],
            drives.first_phi,
            drives.first_residual,
        );
        (matrix, first)
    }

    fn matrix_from_fields(&self, drives: &UnitSolutions) -> ConductanceMatrix {
        let n = self.n_terminals();
        let mut g = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut total = 0.0;
                for (t, &volume) in self.volumes.iter().enumerate() {
                    let a = drives.fields[i][t];
                    let b = drives.fields[j][t];
                    total += volume * dot3(a.map(|x| x * self.sigma[t]), b);
                }
                for (k, gk) in self.g_hat.iter().enumerate() {
                    if let Some(gk) = gk {
                        total += gk * self.sigma_max * drives.drops[i][k] * drives.drops[j][k];
                    }
                }
                g[i][j] = total;
                g[j][i] = total;
            }
        }
        ConductanceMatrix {
            names: self.names.clone(),
            g,
            max_residual: drives.max_residual,
        }
    }

    fn region_integrals(
        &self,
        fields: &[Vec<[f64; 3]>],
        regions: &[Option<usize>],
        n_regions: usize,
    ) -> Result<Vec<Vec<Vec<f64>>>, ElectrostaticError> {
        let n = fields.len();
        let mut dg = vec![vec![vec![0.0; n]; n]; n_regions];
        let mut elements = vec![Vec::new(); n_regions];
        for (t, &label) in regions.iter().enumerate() {
            if let Some(r) = label {
                elements[r].push(t);
            }
        }
        for (r, tets) in elements.iter().enumerate() {
            // Scale before taking products. Individual tets can square to
            // zero even when the complete regional integral is resolved.
            let scales: Vec<_> = fields
                .iter()
                .map(|field| {
                    tets.iter()
                        .flat_map(|&t| field[t])
                        .map(f64::abs)
                        .fold(0.0, f64::max)
                })
                .collect();
            for i in 0..n {
                for j in i..n {
                    let (si, sj) = (scales[i], scales[j]);
                    if si == 0.0 || sj == 0.0 {
                        continue;
                    }
                    let sum: f64 = tets
                        .iter()
                        .map(|&t| {
                            self.volumes[t]
                                * dot3(fields[i][t].map(|x| x / si), fields[j][t].map(|x| x / sj))
                        })
                        .sum();
                    let integral = (sum * si.min(sj)) * si.max(sj);
                    if i == j && integral < f64::MIN_POSITIVE {
                        return Err(ElectrostaticError::NotConverged(format!(
                            "unresolved conductivity sensitivity in region {r}: energy underflow"
                        )));
                    }
                    if !integral.is_finite() {
                        return Err(ElectrostaticError::NotConverged(format!(
                            "unresolved conductivity sensitivity in region {r}, drives ({i}, {j}): non-finite integral"
                        )));
                    }
                    dg[r][i][j] = integral;
                    dg[r][j][i] = integral;
                }
            }
        }
        Ok(dg)
    }
}

struct UnitPotential {
    hi: Vec<f64>,
    lo: Vec<f64>,
    residual: f64,
    resolved: Vec<bool>,
}

fn stable_norm(values: &[f64]) -> f64 {
    let norm = norm2(values);
    // Use the ordinary norm while its sum of squares is normal. A weak
    // excitation can otherwise disappear, or a finite large norm overflow.
    if norm.is_finite() && norm >= f64::MIN_POSITIVE.sqrt() {
        norm
    } else {
        values.iter().fold(0.0, |norm, &x| norm.hypot(x))
    }
}

/// Unevaluated sum `hi + lo` (double-double), for refinement residuals.
#[derive(Debug, Clone, Copy, Default)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    /// `hi + lo` renormalised; needs `|hi| >= |lo|` or `hi == 0`.
    fn quick(hi: f64, lo: f64) -> Self {
        let s = hi + lo;
        Self {
            hi: s,
            lo: lo - (s - hi),
        }
    }

    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        (s, (a - (s - v)) + (b - v))
    }

    /// The exact product of two doubles.
    fn product(a: f64, b: f64) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }
}

impl From<f64> for Dd {
    fn from(hi: f64) -> Self {
        Self { hi, lo: 0.0 }
    }
}

impl std::ops::Add for Dd {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        let (s, e) = Self::two_sum(self.hi, o.hi);
        let (t, f) = Self::two_sum(self.lo, o.lo);
        let x = Self::quick(s, e + t);
        Self::quick(x.hi, x.lo + f)
    }
}

impl std::ops::Sub for Dd {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self + Self {
            hi: -o.hi,
            lo: -o.lo,
        }
    }
}

impl std::ops::Mul for Dd {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let p = Self::product(self.hi, o.hi);
        Self::quick(p.hi, p.lo + self.hi * o.lo + self.lo * o.hi)
    }
}

/// `∇φ` on one tet from nodal values.
fn grad_of(c: &[[f64; 3]; 4], tet: &[u32; 4], phi: &[f64]) -> [f64; 3] {
    let bg = tet_bary_grads(c);
    let mut g = [0.0_f64; 3];
    // Barycentric gradients sum to zero; subtract the common offset first.
    for p in 1..4 {
        let a = phi[tet[p] as usize] - phi[tet[0] as usize];
        for d in 0..3 {
            g[d] += a * bg[p][d];
        }
    }
    g
}

#[cfg(all(test, feature = "testing", feature = "tensor"))]
mod tests {
    use super::*;
    use crate::testing::mesh::box_mesh;
    use std::sync::atomic::Ordering;

    #[test]
    fn conductivity_contraction_adds_no_lu_back_solves() {
        let mesh = box_mesh([2, 1, 1], [2.0, 1.0, 1.0]);
        let terminals = [0.0, 2.0].map(|x| ConductionTerminal {
            name: x.to_string(),
            nodes: mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(n, p)| (p[0] == x).then_some(n as u32))
                .collect(),
            r_ext: None,
        });
        let labels = vec![Some(0); mesh.n_tets()];
        // Count at the actual LU invocation. Include an extreme contrast
        // whose forward solve needs refinement as well as an ordinary bar.
        for weak in [1.0, 1e-140] {
            let sigma: Vec<_> = mesh
                .tets
                .iter()
                .map(|t| {
                    if mesh.nodes[t[0] as usize][0] == 0.0 {
                        1.0
                    } else {
                        weak
                    }
                })
                .collect();
            let sys = assemble_conduction(&mesh, &sigma, &terminals, ConductionOptions::default())
                .unwrap();
            let (plain, _) = sys.conductance_matrix_with_first_solution(&mesh).unwrap();
            let count = sys.back_solves.swap(0, Ordering::Relaxed);
            if weak == 1.0 {
                assert_eq!(count, terminals.len());
            }
            let gradient = sys
                .conductance_sensitivity_for_resistance(&mesh, &labels, 1)
                .unwrap();
            assert_eq!(sys.back_solves.load(Ordering::Relaxed), count);
            assert_eq!(gradient.matrix.g, plain.g);
        }
    }
}
