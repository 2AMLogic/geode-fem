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
use crate::analytic::waveguide::{TriMesh, tri_bary_grads};
use crate::assembly::electrostatic::{ElectrostaticError, coords_of, tet_bary_grads};
#[cfg(feature = "tensor")]
use crate::assembly::electrostatic_2d::{
    Geometry2d, check_connectivity, tri_coords_2d, tri_p1_local_2d, validate_mesh_2d,
};
use crate::elements::nedelec_p2::tet_barycentric_gradients;
use crate::mesh::TetMesh;
use crate::sparse_ops::norm2;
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
    /// Relative field-error target for a forward solve, capped at 1e-13.
    pub refine_above: f64,
    /// Maximum correction solves after the initial solve for each drive.
    pub max_refine: usize,
    /// Relative residual limit. Current and power balance use the same
    /// tolerance with a roundoff floor, including for matrix unit drives.
    /// For power the absolute roundoff allowance scales with the work
    /// terms before cancellation.
    pub residual_tol: f64,
}

impl Default for ConductionOptions {
    fn default() -> Self {
        Self {
            refine_above: 1e-13,
            // Allow up to 60 back-solves including the initial unit drive.
            // Resolved drives stop as soon as their fields settle.
            max_refine: 59,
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
    /// √volume times the sum of the free-node basis gradient norms. Maps
    /// a nodal voltage error to an element L² field error.
    field_error_weight: Vec<f64>,
    /// Balance group per conducting element. Groups beyond the reduced
    /// blocks contain a single element with only prescribed voltages.
    element_block: Vec<Option<usize>>,
    sqrt_path_resistance: Vec<f64>,
    block_terminals: Vec<Vec<usize>>,
    /// Terminal with the largest estimated anchoring conductance in each block.
    block_anchor: Vec<Option<usize>>,
    /// Block-local contact index, incident element, and integral of -∇N.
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
    /// Estimated L² field resolution for each element, across the unit drives.
    field_error: Vec<f64>,
    max_residual: f64,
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
    /// Net supplied power (W), summed from work relative to a contact in each block.
    pub power_terminals: f64,
    /// `|P_volume + P_resistors − Σ V_i I_i| / max(|Σ V_i I_i|, tiny)`.
    /// The reported mismatch includes roundoff from cancelling work terms.
    pub power_rel_mismatch: f64,
    /// Relative residual of the applied drive, or the largest unit-drive
    /// residual when the solution accompanies a conductance matrix.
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
                    .map(|tet| field_from_drops(&tet_bary_grads(&coords_of(m, tet)), tet, phi))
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
                check_connectivity(m)?;
                Ok(m.tris
                    .iter()
                    .map(|tri| {
                        let (grads, _, _, _) = tri_bary_grads(&tri_coords_2d(m, tri));
                        field_from_drops(&grads.map(|[r, z]| [r, z, 0.0]), tri, phi)
                    })
                    .collect())
            },
        },
    )
}

type FieldRecovery<M> = fn(&M, &[Dd]) -> Result<Vec<[f64; 3]>, ElectrostaticError>;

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
    let mut field_error_weight = vec![0.0; n_elements];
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
        field_error_weight[t] = volume.sqrt()
            * element
                .iter()
                .zip(grads)
                .filter(|(node, _)| dof_of_node[**node as usize].is_some())
                .map(|(_, [x, y, z])| x.hypot(y).hypot(z))
                .sum::<f64>();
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
    let mut path_resistance_bound = vec![0.0_f64; n_blocks];
    let mut direct_conductance = vec![0.0_f64; n_dof];
    let mut block_terminals = vec![Vec::new(); n_blocks];
    let mut block_anchor = vec![None; n_blocks];
    let mut anchor_strength = vec![0.0; n_blocks];
    let mut consider_anchor = |block: usize, terminal, strength| {
        if block_anchor[block].is_none() || strength > anchor_strength[block] {
            anchor_strength[block] = strength;
            block_anchor[block] = Some(terminal);
        }
    };
    for (k, g) in g_hat.iter().enumerate() {
        if let (Some(g), Some(d)) = (g, dof_of_terminal[k]) {
            let block = block_of_dof[d];
            path_resistance_bound[block] = path_resistance_bound[block].max(g.recip());
            block_terminals[block].push(k);
            direct_conductance[d] = *g;
            consider_anchor(block, k, *g);
        }
    }
    let mut element_block = vec![None; n_elements];
    for (t, element) in elements.iter().enumerate() {
        if element_resistance_bound[t] == 0.0 {
            continue;
        }
        // Every pair of free nodes of this element occurs in k_red. An
        // all-pinned element has no solve block but still supplies reactions.
        let contacts = element.iter().filter_map(|&node| owner[node as usize]);
        let Some(d) = element.iter().find_map(|&n| dof_of_node[n as usize]) else {
            element_block[t] = Some(block_terminals.len());
            block_terminals.push(contacts.collect());
            continue;
        };
        let block = block_of_dof[d];
        element_block[t] = Some(block);
        path_resistance_bound[block] += element_resistance_bound[t];
        let mut touches_pin = false;
        for k in contacts {
            block_terminals[block].push(k);
            if g_hat[k].is_none() {
                touches_pin = true;
                consider_anchor(block, k, element_resistance_bound[t].recip());
            }
        }
        // For every incident element with a pinned node, e_d² / R_t
        // is bounded by the error energy in that element. These
        // energies add, giving parallel paths to the prescribed voltage.
        if touches_pin {
            for &node in element {
                let node = node as usize;
                if owner[node].is_none()
                    && let Some(d) = dof_of_node[node]
                {
                    direct_conductance[d] =
                        (direct_conductance[d] + element_resistance_bound[t].recip()).min(f64::MAX);
                }
            }
        }
    }
    for terminals in &mut block_terminals {
        terminals.sort_unstable();
        terminals.dedup();
    }
    for (contact, element, _) in &mut reactions {
        let block = element_block[*element].unwrap();
        *contact = block_terminals[block].binary_search(contact).unwrap();
    }
    Ok(ConductionSystem {
        field_error_weight,
        element_resistance_bound,
        element_block,
        sqrt_path_resistance: direct_conductance
            .iter()
            .zip(&block_of_dof)
            .map(|(direct, &block)| direct.recip().min(path_resistance_bound[block]).sqrt())
            .collect(),
        block_terminals,
        block_anchor,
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

    /// Bound the error using the *unassembled* residual. Along a path to
    /// a voltage pin, Cauchy-Schwarz gives |e_node|² ≤ R_path (eᵀKe).
    /// Since eᵀKe = eᵀr, its square root is at most Σᵢ √R_path,i |rᵢ|.
    /// Compare that bound to a lower bound on each element and external
    /// resistor's energy norm. A resolved drive can finish after its initial solve.
    fn fields_resolved(
        &self,
        mesh: &M,
        voltages: &[Dd],
        references: &[f64],
        value: impl Fn(u32, usize) -> Dd,
        rhs: &[f64],
    ) -> bool {
        let mut errors = vec![0.0; self.n_blocks];
        for ((&residual, &block), &factor) in rhs
            .iter()
            .zip(&self.block_of_dof)
            .zip(&self.sqrt_path_resistance)
        {
            if residual != 0.0 {
                errors[block] += residual.abs() * factor;
            }
        }
        let node_error = |node: u32| {
            self.dof_of_node[node as usize].map_or(0.0, |d| errors[self.block_of_dof[d]])
        };
        let tol = self.opts.refine_above.min(1e-13);
        if errors.iter().any(|e| !e.is_finite()) || tol <= 0.0 {
            return false;
        }
        for (t, &resistance) in self.element_resistance_bound.iter().enumerate() {
            let Some(block) = self.element_block[t].filter(|&block| block < errors.len()) else {
                continue;
            };
            let error = errors[block];
            let nodes = (self.element_nodes)(mesh, t);
            let origin = value(nodes[0], block);
            let (mut min, mut max) = (0.0_f64, 0.0_f64);
            for &node in &nodes[1..] {
                let drop = (value(node, block) - origin).hi;
                min = min.min(drop);
                max = max.max(drop);
            }
            if error > tol * ((max - min) / resistance.sqrt()) {
                return false;
            }
        }
        self.g_hat.iter().enumerate().all(|(k, g)| {
            g.is_none_or(|g| {
                let node = self.nodes[k][0];
                let block = self.dof_of_terminal[k].map_or(0, |d| self.block_of_dof[d]);
                let drop = voltages[k] - Dd::from(references[block]) - value(node, block);
                node_error(self.nodes[k][0]) <= tol * (drop.hi.abs() * g.sqrt())
            })
        })
    }

    /// Forward solve on the existing LU. Form Kφ from local
    /// differences before summing at shared DOFs. This retains parallel
    /// couplings and contact drops that can disappear in the assembled K.
    ///
    /// Each block's unknowns are measured from its own entry in
    /// `references`, so a bias on one block cannot cost another precision.
    /// In the returned potential, unknowns keep that local reference and
    /// ideal contacts hold their applied voltage; see [`Self::referenced`].
    fn potential(
        &self,
        mesh: &M,
        voltages: &[Dd],
        references: &[f64],
    ) -> Result<Potential, ElectrostaticError> {
        if (self.dimensions)(mesh) != (self.n_nodes, self.volumes.len()) {
            return Err(shape("mesh differs from the assembled system".into()));
        }
        // Inactive nodes retain the physical zero potential.
        let mut contact = vec![None; self.n_nodes];
        for (k, g) in self.g_hat.iter().enumerate() {
            if g.is_none() {
                for &node in &self.nodes[k] {
                    contact[node as usize] = Some(k);
                }
            }
        }
        let local = |k: usize, block: usize| voltages[k] - Dd::from(references[block]);
        let value_at = |u: &[Dd], node: u32, block: usize| match (
            self.dof_of_node[node as usize],
            contact[node as usize],
        ) {
            (Some(d), _) => u[d],
            (None, Some(k)) => local(k, block),
            (None, None) => Dd::from(-references[block]),
        };
        let mut u = vec![Dd::default(); self.n_dof];
        // Start each block at its strongest prescribed anchor. In a stiff
        // region this forms the small exciting residual directly, avoiding
        // subtraction of large LU corrections to recover a tiny field.
        let initial: Vec<_> = self
            .block_anchor
            .iter()
            .enumerate()
            .map(|(block, anchor)| anchor.map_or(Dd::default(), |k| local(k, block)))
            .collect();
        let correction_tol: Vec<_> = self
            .block_terminals
            .iter()
            .zip(&initial)
            .enumerate()
            .map(|(block, (contacts, &anchor))| {
                contacts
                    .iter()
                    .map(|&k| (local(k, block) - anchor).hi.abs() * 1e-18)
                    .fold(0.0, f64::max)
            })
            .collect();
        for (value, &block) in u.iter_mut().zip(&self.block_of_dof) {
            *value = initial[block];
        }
        let mut active = vec![true; self.n_blocks];
        let mut last = vec![f64::INFINITY; self.n_blocks];
        let mut rhs_norm = 0.0;
        let mut step = 0;
        loop {
            let mut r = vec![Dd::default(); self.n_dof];
            for &(a, b, w) in &self.couplings {
                let Some(block) = self.dof_of_node[a as usize]
                    .or(self.dof_of_node[b as usize])
                    .map(|d| self.block_of_dof[d])
                else {
                    continue;
                };
                let flux = w * (value_at(&u, b, block) - value_at(&u, a, block));
                if let Some(d) = self.dof_of_node[a as usize] {
                    r[d] = r[d] - flux;
                }
                if let Some(d) = self.dof_of_node[b as usize] {
                    r[d] = r[d] + flux;
                }
            }
            for (k, g) in self.g_hat.iter().enumerate() {
                if let (Some(g), Some(d)) = (g, self.dof_of_terminal[k]) {
                    r[d] = r[d] + Dd::from(*g) * (local(k, self.block_of_dof[d]) - u[d]);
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
                && self.fields_resolved(
                    mesh,
                    voltages,
                    references,
                    |node, block| value_at(&u, node, block),
                    &rhs,
                );
            for (x, &block) in rhs.iter_mut().zip(&self.block_of_dof) {
                if !active[block] {
                    *x = 0.0;
                }
            }
            if certified || step > self.opts.max_refine || rhs.iter().all(|&x| x == 0.0) {
                if !residual.is_finite() || residual > self.opts.residual_tol {
                    return Err(ElectrostaticError::NotConverged(format!(
                        "unresolved conduction: relative residual {residual:.3e}"
                    )));
                }
                // Every block contributes to the forward matrix and operating point.
                // A stopped block still needs an accuracy check even if the design
                // material lies entirely in a different block.
                let unresolved = last
                    .iter()
                    .zip(&active)
                    .zip(&correction_tol)
                    .any(|((&size, &running), &tol)| !running && size > tol)
                    || r.iter().zip(&self.block_of_dof).any(|(value, &block)| {
                        value.hi != 0.0 && last[block] > correction_tol[block]
                    });
                if !certified && unresolved {
                    let reason = if step > self.opts.max_refine {
                        format!("exhausted its correction budget ({})", self.opts.max_refine)
                    } else {
                        "stalled".into()
                    };
                    return Err(ElectrostaticError::NotConverged(format!(
                        "unresolved conduction: potential refinement {reason}"
                    )));
                }
                // Keep the defect before masking stalled blocks. Scaling by
                // the local diagonal gives its voltage scale at each unknown.
                let voltage_defect = r
                    .iter()
                    .zip(&self.scale)
                    .map(|(residual, &scale)| residual.hi.abs() * scale * scale)
                    .collect();
                let phi = (0..self.n_nodes)
                    .map(|node| match (self.dof_of_node[node], contact[node]) {
                        (Some(d), _) => u[d],
                        (None, Some(k)) => voltages[k],
                        (None, None) => Dd::default(),
                    })
                    .collect();
                return Ok(Potential {
                    phi,
                    residual,
                    voltage_defect,
                });
            }
            let delta = self.back_solve(&rhs);
            if delta.iter().any(|d| !d.is_finite()) {
                return Err(ElectrostaticError::NotConverged(
                    "unresolved conduction: non-finite potential correction".into(),
                ));
            }
            let mut size = vec![0.0_f64; self.n_blocks];
            for ((ui, &di), &block) in u.iter_mut().zip(&delta).zip(&self.block_of_dof) {
                if active[block] {
                    size[block] = size[block].max(di.abs());
                    *ui = *ui + Dd::from(di);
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

    fn electric_field(&self, mesh: &M, phi: &[Dd]) -> Result<Vec<[f64; 3]>, ElectrostaticError> {
        let mut field = (self.field)(mesh, phi)?;
        for (value, &constant) in field.iter_mut().zip(&self.equipotential) {
            if constant {
                *value = [0.0; 3];
            }
        }
        Ok(field)
    }

    /// Every node's potential measured from `reference`, given a
    /// [`Self::potential`] computed with the block `references`.
    fn referenced(&self, phi: &[Dd], references: &[f64], reference: f64) -> Vec<Dd> {
        phi.iter()
            .zip(&self.dof_of_node)
            .map(|(&value, dof)| {
                let base = dof.map_or(0.0, |d| references[self.block_of_dof[d]]);
                value + (Dd::from(base) - Dd::from(reference))
            })
            .collect()
    }

    /// External minus internal voltage at each equipotential contact.
    fn terminal_drops(&self, phi: &[Dd], v: &[Dd]) -> Vec<f64> {
        self.nodes
            .iter()
            .zip(v)
            .map(|(nodes, &voltage)| (voltage - phi[nodes[0] as usize]).hi)
            .collect()
    }

    /// Solve for the applied terminal voltages `v` (V, one per terminal).
    ///
    /// # Errors
    ///
    /// [`ElectrostaticError::ShapeMismatch`] on a length mismatch or
    /// non-finite voltage; [`ElectrostaticError::NotConverged`] if the applied drive
    /// has unresolved fields or fails the residual, current or power checks.
    pub fn solve(&self, mesh: &M, v: &[f64]) -> Result<ConductionSolution, ElectrostaticError> {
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
        // A block's lowest contact defines the same relative drive after a
        // bias shift. Use zero if the full voltage span would overflow.
        let references: Vec<f64> = self
            .block_terminals
            .iter()
            .map(|contacts| {
                let values = contacts.iter().map(|&k| v[k]);
                let low = values.clone().fold(f64::INFINITY, f64::min);
                let high = values.fold(f64::NEG_INFINITY, f64::max);
                if (high - low).is_finite() { low } else { 0.0 }
            })
            .collect();
        let applied: Vec<_> = v.iter().map(|&x| Dd::from(x)).collect();
        let potential = self.potential(mesh, &applied, &references)?;
        // Elements outside every block carry no current. Recover their
        // fields from unshifted potentials, then each block's from its own.
        let absolute = self.referenced(&potential.phi, &references, 0.0);
        let mut field = self.electric_field(mesh, &absolute)?;
        let mut distinct = references.clone();
        distinct.sort_by(f64::total_cmp);
        distinct.dedup();
        for reference in distinct {
            let shifted = self.referenced(&potential.phi, &references, reference);
            let local = self.electric_field(mesh, &shifted)?;
            for ((value, local), block) in field.iter_mut().zip(local).zip(&self.element_block) {
                if block.is_some_and(|b| references[b] == reference) {
                    *value = local;
                }
            }
        }
        // Only external-resistor contacts have a drop; their DOF has a block.
        let drops: Vec<f64> = (0..self.n_terminals())
            .map(|k| {
                self.dof_of_terminal[k].map_or(0.0, |d| {
                    let reference = Dd::from(references[self.block_of_dof[d]]);
                    let node = self.nodes[k][0] as usize;
                    (applied[k] - reference - potential.phi[node]).hi
                })
            })
            .collect();
        let phi = absolute.iter().map(|p| p.hi).collect();
        self.solution_from_potential(&field, &applied, &drops, phi, potential.residual)
    }

    fn balance_tolerance(&self) -> f64 {
        self.opts.residual_tol.max(64.0 * f64::EPSILON)
    }

    fn check_balance(
        &self,
        block: usize,
        currents: &[Dd],
        dissipated: Dd,
        supplied: Dd,
        work_roundoff: f64,
    ) -> Result<(), ElectrostaticError> {
        // Normalize before summing so that an independent load cannot hide
        // a current defect in a weak branch.
        let scale = currents.iter().map(|i| i.hi.abs()).fold(0.0, f64::max);
        let imbalance = if scale == 0.0 {
            0.0
        } else {
            currents
                .iter()
                .map(|i| Dd::from(i.hi / scale))
                .sum::<Dd>()
                .hi
                .abs()
        };
        let tol = self.balance_tolerance();
        // The independent reactions are recovered from binary64 fields and
        // geometry. A small net work can be a difference of much larger
        // terms even within a single connected block. Allow rounding at
        // that absolute work scale, while keeping the residual tolerance
        // relative to the net power and the current check independent.
        let power_error = (dissipated - supplied).hi.abs();
        let power_scale = supplied.hi.abs().max(f64::MIN_POSITIVE);
        let power_rel_mismatch = power_error / power_scale;
        let power_limit = tol * power_scale + work_roundoff;
        if currents.iter().any(|i| !i.hi.is_finite())
            || !imbalance.is_finite()
            || imbalance > tol
            || !power_rel_mismatch.is_finite()
            || !power_limit.is_finite()
            || power_error > power_limit
        {
            return Err(ElectrostaticError::NotConverged(format!(
                "unresolved conduction in electrical block {block}: \
                 relative terminal current imbalance {imbalance:.3e}, \
                 relative power mismatch {power_rel_mismatch:.3e}"
            )));
        }
        Ok(())
    }

    /// Integrate each reduced block's boundary reactions independently.
    /// Ideal taps separate these blocks even if they are in the same circuit.
    fn terminal_balance(
        &self,
        field: &[[f64; 3]],
        drops: &[f64],
        voltages: &[Dd],
    ) -> Result<TerminalBalance, ElectrostaticError> {
        let mut local_currents: Vec<_> = self
            .block_terminals
            .iter()
            .map(|contacts| vec![Dd::default(); contacts.len()])
            .collect();
        let mut local_volume_power = vec![Dd::default(); local_currents.len()];
        for (t, block) in self.element_block.iter().enumerate() {
            if let Some(block) = *block {
                let j = field[t].map(|e| self.sigma[t] * e);
                local_volume_power[block] =
                    local_volume_power[block] + Dd::from(dot3(j, field[t]) * self.volumes[t]);
            }
        }
        for &(contact, element, weight) in &self.reactions {
            // Preserve the low parts of the reaction products through the
            // terminal-work contraction, which can amplify their rounding.
            let reaction = weight
                .iter()
                .zip(field[element])
                .map(|(&w, e)| Dd::product(self.sigma[element], e) * Dd::from(w))
                .sum::<Dd>();
            let current = &mut local_currents[self.element_block[element].unwrap()][contact];
            *current = *current + reaction;
        }

        let mut balance = TerminalBalance {
            currents: vec![Dd::default(); self.n_terminals()],
            power_volume: local_volume_power.iter().copied().sum(),
            power_resistors: Dd::default(),
            power_terminals: Dd::default(),
        };
        for (block, (contacts, local)) in self
            .block_terminals
            .iter()
            .zip(&mut local_currents)
            .enumerate()
        {
            let mut resistor_power = Dd::default();
            for (&k, current) in contacts.iter().zip(local.iter_mut()) {
                if let Some(g) = self.g_hat[k] {
                    *current = Dd::product(g * self.sigma_max, drops[k]);
                    resistor_power = resistor_power + *current * Dd::from(drops[k]);
                }
                balance.currents[k] = balance.currents[k] + *current;
            }
            // A block's reference can be removed because its own reactions
            // must balance. Subtract before multiplying by a reaction: a
            // distant bias at another block would amplify local roundoff.
            let reference = contacts
                .iter()
                .zip(local.iter())
                .max_by(|(_, a), (_, b)| a.hi.abs().total_cmp(&b.hi.abs()))
                .map_or(Dd::default(), |(&k, _)| voltages[k]);
            let mut supplied = Dd::default();
            let mut work_roundoff = 0.0;
            for (&k, &current) in contacts.iter().zip(local.iter()) {
                let drop = voltages[k] - reference;
                let work = if drop.hi.is_finite() {
                    drop * current
                } else {
                    // Opposite finite biases can have an unrepresentable span.
                    voltages[k] * current - reference * current
                };
                supplied = supplied + work;
                // Scale each term before summing to keep the error bound
                // finite even if the sum of absolute work would overflow.
                work_roundoff += (64.0 * f64::EPSILON) * work.hi.abs();
            }
            self.check_balance(
                block,
                local,
                local_volume_power[block] + resistor_power,
                supplied,
                work_roundoff,
            )?;
            balance.power_resistors = balance.power_resistors + resistor_power;
            balance.power_terminals = balance.power_terminals + supplied;
        }
        if balance.currents.iter().any(|i| !i.hi.is_finite())
            || !(balance.power_volume + balance.power_resistors)
                .hi
                .is_finite()
            || !balance.power_terminals.hi.is_finite()
        {
            return Err(ElectrostaticError::NotConverged(
                "unresolved conduction: non-finite combined current or power".into(),
            ));
        }
        Ok(balance)
    }

    fn solution_from_potential(
        &self,
        field: &[[f64; 3]],
        v: &[Dd],
        drops: &[f64],
        phi: Vec<f64>,
        residual: f64,
    ) -> Result<ConductionSolution, ElectrostaticError> {
        let mut j = Vec::with_capacity(field.len());
        let mut joule = Vec::with_capacity(field.len());
        for (e, &s) in field.iter().zip(&self.sigma) {
            let current_density = e.map(|v| s * v);
            j.push(current_density);
            joule.push(dot3(current_density, *e));
        }
        let balance = self.terminal_balance(field, drops, v)?;
        let power_rel_mismatch = relative_power_mismatch(
            balance.power_volume + balance.power_resistors,
            balance.power_terminals,
        );

        Ok(ConductionSolution {
            phi,
            j,
            joule_density: joule,
            terminal_current: balance.currents.into_iter().map(|i| i.hi).collect(),
            power_volume: balance.power_volume.hi,
            power_resistors: balance.power_resistors.hi,
            power_terminals: balance.power_terminals.hi,
            power_rel_mismatch,
            residual,
        })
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
        self.matrix_from_fields(&self.unit_solutions(mesh)?)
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
        self.matrix_and_first(self.unit_solutions(mesh)?)
    }

    fn check_sensitivity_fields(
        &self,
        mesh: &M,
        regions: &[Option<usize>],
        check_full_matrix: bool,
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
    /// the regional field is unresolved at double-double precision, or its
    /// energy underflows. Potentials are refined beyond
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
    /// As for [`Self::conductance_sensitivity`]. The anchoring check also
    /// covers branches outside the design regions,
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
        self.check_sensitivity_fields(mesh, regions, check_full_matrix)?;
        let dg_dsigma = self.region_integrals(mesh, &drives, regions, n_regions)?;
        let (matrix, first) = self.matrix_and_first(drives)?;
        Ok(ConductanceSensitivity {
            matrix,
            first,
            dg_dsigma,
        })
    }

    fn first_drive(&self) -> Vec<Dd> {
        let mut v = vec![Dd::default(); self.n_terminals()];
        v[0] = Dd::from(1.0);
        v
    }

    fn unit_solutions(&self, mesh: &M) -> Result<UnitSolutions, ElectrostaticError> {
        let n = self.n_terminals();
        let mut fields: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
        let mut contact_drops: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut max_residual = 0.0_f64;
        let mut first_phi = Vec::new();
        let mut largest = vec![(0, Dd::default(), 0.0); self.n_nodes];
        let mut others = vec![Dd::default(); self.n_nodes];
        let mut other_error = vec![0.0; self.n_nodes];
        // Unit drives are already referenced to ground in every block.
        let grounded = vec![0.0; self.block_terminals.len()];
        for i in 0..n {
            let mut v = vec![Dd::default(); n];
            v[i] = Dd::from(1.0);
            let unit = self.potential(mesh, &v, &grounded)?;
            let drops = self.terminal_drops(&unit.phi, &v);
            max_residual = max_residual.max(unit.residual);
            let field = self.electric_field(mesh, &unit.phi)?;
            for (node, &value) in unit.phi.iter().enumerate() {
                // A double-double potential of magnitude V has roundoff
                // scale ε² |V|. Include the local remaining residual
                // defect, since a small net terminal residual can hide it.
                let error = self.dof_of_node[node].map_or(0.0, |d| {
                    f64::EPSILON.powi(2) * value.hi.abs() + unit.voltage_defect[d]
                });
                let (other, error) = if value.hi > largest[node].1.hi {
                    let (_, other, error) =
                        std::mem::replace(&mut largest[node], (i, value, error));
                    (other, error)
                } else {
                    (value, error)
                };
                others[node] = others[node] + other;
                other_error[node] += error;
            }
            if i == 0 {
                first_phi = unit.phi.into_iter().map(|p| p.hi).collect();
            }
            contact_drops.push(drops);
            fields.push(field);
        }
        // A nearly floating cluster can drift even with a small residual.
        // Check the unit-drive identity on every coupled node before using
        // it to recover fields for the forward problem.
        let tolerance = f64::EPSILON.sqrt();
        for (node, (&(_, potential, _), &other)) in largest.iter().zip(&others).enumerate() {
            let sum = (potential + other).hi;
            if let Some(d) = self.dof_of_node[node]
                && (!sum.is_finite() || (sum - 1.0).abs() > tolerance)
            {
                return Err(ElectrostaticError::NotConverged(format!(
                    "unresolved conduction: unit terminal potentials at coupled DOF {d} \
                     sum to {sum:.9e} V instead of 1 V"
                )));
            }
        }

        // Unit potentials sum to one. Near a driven pin, recover the field
        // from the other potentials near ground. Sum potentials *before*
        // differentiating: adding rounded opposing fields from two grounded
        // drives could erase a small, resolved bridge imbalance.
        let complement = self.electric_field(mesh, &others)?;
        let mut field_error = vec![0.0; self.volumes.len()];
        for (t, field) in complement.into_iter().enumerate() {
            if self.sigma[t] == 0.0 || self.equipotential[t] {
                continue;
            }
            let nodes = (self.element_nodes)(mesh, t);
            let drive = largest[nodes[0] as usize].0;
            let use_complement = nodes.iter().all(|&node| {
                let (i, p, _) = largest[node as usize];
                i == drive && p.hi > 0.5
            });
            if use_complement {
                fields[drive][t] = field.map(|x| -x);
            }
            // Only the potentials actually differentiated matter. The
            // uncertainty of a recovered field comes from the other drives.
            let voltage_error = nodes
                .iter()
                .map(|&node| {
                    let node = node as usize;
                    if use_complement {
                        other_error[node]
                    } else {
                        largest[node].2.max(other_error[node])
                    }
                })
                .fold(0.0, f64::max);
            field_error[t] = self.field_error_weight[t] * voltage_error;
        }
        for (k, g) in self.g_hat.iter().enumerate() {
            let node = self.nodes[k][0] as usize;
            if g.is_some() && largest[node].0 == k && largest[node].1.hi > 0.5 {
                contact_drops[k][k] = others[node].hi;
            }
        }
        Ok(UnitSolutions {
            field_error,
            fields,
            drops: contact_drops,
            first_phi,
            max_residual,
        })
    }

    fn matrix_and_first(
        &self,
        drives: UnitSolutions,
    ) -> Result<(ConductanceMatrix, ConductionSolution), ElectrostaticError> {
        let matrix = self.matrix_from_fields(&drives)?;
        let first = self.solution_from_potential(
            &drives.fields[0],
            &self.first_drive(),
            &drives.drops[0],
            drives.first_phi,
            drives.max_residual,
        )?;
        Ok((matrix, first))
    }

    fn matrix_from_fields(
        &self,
        drives: &UnitSolutions,
    ) -> Result<ConductanceMatrix, ElectrostaticError> {
        let n = self.n_terminals();
        let mut g = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in i..n {
                // Transfer energies can cancel nearly exactly. Keep the
                // summation error below the finite-difference roundoff scale.
                let mut total = Dd::default();
                for (t, &volume) in self.volumes.iter().enumerate() {
                    let a = drives.fields[i][t];
                    let b = drives.fields[j][t];
                    total = total + Dd::from(volume * dot3(a.map(|x| x * self.sigma[t]), b));
                }
                for (k, gk) in self.g_hat.iter().enumerate() {
                    if let Some(gk) = gk {
                        let energy = gk * self.sigma_max * drives.drops[i][k] * drives.drops[j][k];
                        total = total + Dd::from(energy);
                    }
                }
                g[i][j] = total.hi;
                g[j][i] = total.hi;
            }
            // Unit drive i supplies I_i watts. Its independently integrated
            // reactions should also reproduce every transfer entry G_ki.
            let mut voltage = vec![Dd::default(); n];
            voltage[i] = Dd::from(1.0);
            let currents = self
                .terminal_balance(&drives.fields[i], &drives.drops[i], &voltage)?
                .currents;
            let scale = currents.iter().map(|i| i.hi.abs()).fold(0.0, f64::max);
            let tolerance = self.balance_tolerance() * scale;
            for (k, (&entry, reaction)) in g[i].iter().zip(&currents).enumerate() {
                let current = reaction.hi;
                if !entry.is_finite() || (entry - current).abs() > tolerance {
                    return Err(ElectrostaticError::NotConverged(format!(
                        "unresolved conduction: unit drive {i}, terminal {k} reaction {current:.3e} disagrees with conductance {entry:.3e}"
                    )));
                }
            }
        }
        Ok(ConductanceMatrix {
            names: self.names.clone(),
            g,
            max_residual: drives.max_residual,
        })
    }

    /// Split `tets` into sets joined through shared potential unknowns.
    /// Ideal contacts hold a fixed voltage and so do not join them.
    fn connected_pieces(&self, mesh: &M, tets: &[usize]) -> Vec<Vec<usize>> {
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut parent: Vec<usize> = (0..tets.len()).collect();
        let mut owner = vec![None; self.n_dof];
        for (i, &t) in tets.iter().enumerate() {
            for &node in (self.element_nodes)(mesh, t) {
                let Some(d) = self.dof_of_node[node as usize] else {
                    continue;
                };
                match owner[d] {
                    None => owner[d] = Some(i),
                    Some(j) => {
                        let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                        parent[a] = b;
                    }
                }
            }
        }
        let mut pieces = vec![Vec::new(); tets.len()];
        for (i, &t) in tets.iter().enumerate() {
            pieces[root(&mut parent, i)].push(t);
        }
        pieces.retain(|piece| !piece.is_empty());
        pieces
    }

    fn region_integrals(
        &self,
        mesh: &M,
        drives: &UnitSolutions,
        regions: &[Option<usize>],
        n_regions: usize,
    ) -> Result<Vec<Vec<Vec<f64>>>, ElectrostaticError> {
        let fields = &drives.fields;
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
                    let sum = tets
                        .iter()
                        .map(|&t| {
                            Dd::from(
                                self.volumes[t]
                                    * dot3(
                                        fields[i][t].map(|x| x / si),
                                        fields[j][t].map(|x| x / sj),
                                    ),
                            )
                        })
                        .sum::<Dd>()
                        .hi;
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
            // A nearly constant voltage can lose the entire regional field
            // while another parallel path still balances terminal current.
            // Compare L² norms over each connected piece of the material, so
            // a strong field in one branch cannot vouch for a lost field in
            // another. An isolated bad element or a balanced bridge under
            // one drive need not spoil a piece.
            for piece in self.connected_pieces(mesh, tets) {
                if piece.iter().all(|&t| self.equipotential[t]) {
                    continue;
                }
                let error = piece
                    .iter()
                    .fold(0.0_f64, |e, &t| e.hypot(drives.field_error[t]));
                let field_norm = fields
                    .iter()
                    .map(|field| {
                        piece.iter().fold(0.0_f64, |norm, &t| {
                            let weight = self.volumes[t].sqrt();
                            field[t]
                                .iter()
                                .fold(norm, |norm, &e| norm.hypot(weight * e))
                        })
                    })
                    .fold(0.0_f64, f64::max);
                // Require the strongest drive to retain at least half of
                // binary64's significant bits above the estimated error.
                if !error.is_finite() || field_norm * f64::EPSILON.sqrt() <= error {
                    return Err(ElectrostaticError::NotConverged(format!(
                        "unresolved conductivity sensitivity in region {r}: unit-drive field norm {field_norm:.3e} is unresolved at regional field error {error:.3e}"
                    )));
                }
            }
        }
        Ok(dg)
    }
}

struct TerminalBalance {
    currents: Vec<Dd>,
    power_volume: Dd,
    power_resistors: Dd,
    power_terminals: Dd,
}

fn relative_power_mismatch(dissipated: Dd, supplied: Dd) -> f64 {
    (dissipated - supplied).hi.abs() / supplied.hi.abs().max(f64::MIN_POSITIVE)
}

struct Potential {
    phi: Vec<Dd>,
    residual: f64,
    voltage_defect: Vec<f64>,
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

impl std::iter::Sum for Dd {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), std::ops::Add::add)
    }
}

/// Recover the electric field by taking local voltage differences before
/// rounding to f64. A reference shift can put the drop entirely in the
/// low parts of two nodal potentials.
fn field_from_drops<const N: usize>(
    grads: &[[f64; 3]; N],
    nodes: &[u32; N],
    phi: &[Dd],
) -> [f64; 3] {
    let mut field = [0.0; 3];
    let origin = phi[nodes[0] as usize];
    for (&node, grad) in nodes[1..].iter().zip(&grads[1..]) {
        let drop = (origin - phi[node as usize]).hi;
        for (e, &g) in field.iter_mut().zip(grad) {
            *e += drop * g;
        }
    }
    field
}

#[cfg(all(test, feature = "testing", feature = "tensor"))]
mod tests {
    use super::*;
    use crate::testing::mesh::box_mesh;
    use std::sync::atomic::Ordering;

    #[test]
    fn power_roundoff_allowance_preserves_balance_checks() {
        let mesh = box_mesh([1, 1, 1], [1.0, 1.0, 1.0]);
        let terminals = [0.0, 1.0].map(|x| ConductionTerminal {
            name: x.to_string(),
            nodes: mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(n, p)| (p[0] == x).then_some(n as u32))
                .collect(),
            r_ext: None,
        });
        let sys = assemble_conduction(
            &mesh,
            &vec![1.0; mesh.n_tets()],
            &terminals,
            ConductionOptions::default(),
        )
        .unwrap();
        let balanced = [1.0, -1.0].map(Dd::from);
        let supplied = Dd::from(1.0);
        let dissipated = Dd::from(1.0 + 3e-10);
        // This mismatch exceeds the ordinary relative tolerance but is
        // within the rounding budget of a cancelling work sum.
        assert!(
            sys.check_balance(0, &balanced, dissipated, supplied, 0.0)
                .is_err()
        );
        assert!(
            sys.check_balance(0, &balanced, dissipated, supplied, 4e-10)
                .is_ok()
        );
        assert!(
            sys.check_balance(0, &balanced, Dd::from(1.0 + 1e-6), supplied, 4e-10)
                .is_err()
        );
        // The power allowance cannot relax the independent current check.
        let imbalanced = [1.0, -1.0 + 3e-10].map(Dd::from);
        assert!(
            sys.check_balance(0, &imbalanced, dissipated, supplied, 4e-10)
                .is_err()
        );
    }

    #[test]
    fn forward_solver_respects_zero_refinement_budget() {
        let mesh = box_mesh([8, 3, 3], [5.0, 1.0, 1.0]);
        let terminals = [0.0, 5.0].map(|x| ConductionTerminal {
            name: x.to_string(),
            nodes: mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(n, p)| (p[0] == x).then_some(n as u32))
                .collect(),
            r_ext: None,
        });
        let options = ConductionOptions {
            max_refine: 0,
            ..ConductionOptions::default()
        };
        let system =
            assemble_conduction(&mesh, &vec![1.0; mesh.n_tets()], &terminals, options).unwrap();
        let result = system.conductance_matrix_with_first_solution(&mesh);
        let count = system.back_solves.load(Ordering::Relaxed);
        match result {
            Ok((matrix, _)) => {
                assert_eq!(count, terminals.len());
                assert!((matrix.g[0][0] - 0.2).abs() < 1e-13);
            }
            Err(ElectrostaticError::NotConverged(message)) => {
                assert!(count > 0 && count <= terminals.len());
                assert!(message.contains("correction budget (0)"), "{message}");
            }
            Err(error) => panic!("{error}"),
        }
    }

    #[test]
    fn uniform_bar_independent_intervals_stop_after_initial_solve() {
        let mesh = box_mesh([30, 2, 2], [15.0, 1.0, 1.0]);
        let terminals: Vec<_> = (0..=15)
            .map(|x| ConductionTerminal {
                name: x.to_string(),
                nodes: mesh
                    .nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| (p[0] == f64::from(x)).then_some(i as u32))
                    .collect(),
                r_ext: None,
            })
            .collect();
        let sys = assemble_conduction(
            &mesh,
            &vec![1.0; mesh.n_tets()],
            &terminals,
            ConductionOptions::default(),
        )
        .unwrap();
        let (matrix, _) = sys.conductance_matrix_with_first_solution(&mesh).unwrap();
        assert!((matrix.g[0][0] - 1.0).abs() < 1e-13);
        assert_eq!(sys.back_solves.swap(0, Ordering::Relaxed), terminals.len());
        let mut drive = vec![0.0; 16];
        drive[15] = 1.0;
        let point = sys.solve(&mesh, &drive).unwrap();
        assert!((point.terminal_current[15] - 1.0).abs() < 1e-13);
        assert_eq!(sys.back_solves.load(Ordering::Relaxed), 1);
    }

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
            for drive in [[1.0, 0.0], [0.0, 1.0]] {
                let point = sys.solve(&mesh, &drive).unwrap();
                let current = (drive[0] - drive[1]) * weak / (1.0 + weak);
                for (measured, expected) in point.terminal_current.iter().zip([current, -current]) {
                    assert!(
                        (measured / expected - 1.0).abs() < 1e-10,
                        "{drive:?}: {measured:e} vs {expected:e}"
                    );
                }
            }
        }
    }
}
