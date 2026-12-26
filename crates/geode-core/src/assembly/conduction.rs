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
//! LU. The **unscaled** relative
//! residual `‖K u − b‖/‖b‖` is evaluated; a few steps of iterative
//! refinement run only if it exceeds [`ConductionOptions::refine_above`], and
//! the solve fails with [`ElectrostaticError::NotConverged`] if it still
//! exceeds [`ConductionOptions::residual_tol`].
//!
//! Quantities that would suffer cancellation when `φ` is nearly constant over
//! a highly conducting region are evaluated **element-wise from gradients**:
//! `G_ij = Σ_t σ_t V_t ∇φ_i·∇φ_j` (symmetric by construction) rather than
//! from `φᵀKφ`. The terminal currents of [`ConductionSolution`] are nodal
//! reactions `(Kφ)_n`, an independent quantity for the power-balance check;
//! these do cancel, so for contrasts above ~8 decades their accuracy (and
//! hence the balance) degrades while `G` stays accurate.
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
//! The fields are differentiated from potentials refined on the same LU
//! factorization, with double-double residuals built from the unmerged
//! element couplings: an assembled `f64` matrix loses voltage drops to
//! contact cancellation that no after-the-fact estimate bounds reliably.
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
use crate::assembly::electrostatic::{ElectrostaticError, coords_of, tet_bary_grads, tet_p1_local};
#[cfg(feature = "tensor")]
use crate::assembly::electrostatic_2d::{
    Geometry2d, recover_e_field_2d, tri_coords_2d, tri_p1_local_2d, validate_mesh_2d,
};
use crate::mesh::TetMesh;
use crate::sparse_ops::{norm2, spmv};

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
    /// Run iterative refinement while the relative residual exceeds this.
    pub refine_above: f64,
    /// Maximum refinement steps.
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
    /// Unmerged element couplings `(a, b, σ̂ k_ab)`. The sensitivity
    /// solve forms its residual from these, so that contact cancellation
    /// and sub-ulp parallel paths are not lost in the assembled matrix.
    couplings: Vec<(u32, u32, Dd)>,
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

struct RegionGradients<'a> {
    labels: &'a [Option<usize>],
    voltage_sum: Vec<f64>,
    required: Vec<bool>,
    /// Element fields and contact drops of each drive's refined potential.
    fields: Vec<Vec<[f64; 3]>>,
    drops: Vec<Vec<f64>>,
    check_full_matrix: bool,
    dg: Vec<Vec<Vec<f64>>>,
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
            stiffness: |m, tet| {
                let (k, _, volume) = tet_p1_local(&coords_of(m, tet));
                Ok((k, volume))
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
            stiffness: |m, tri| {
                let local = tri_p1_local_2d(&tri_coords_2d(m, tri), Geometry2d::Axisymmetric)?;
                Ok((local.k_local, local.measure))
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
type LocalStiffness<M, const N: usize> =
    fn(&M, &[u32; N]) -> Result<([[f64; N]; N], f64), ElectrostaticError>;

struct ElementGeometry<M, const N: usize> {
    dimensions: fn(&M) -> (usize, usize),
    element_nodes: fn(&M, usize) -> &[u32],
    stiffness: LocalStiffness<M, N>,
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
    let mut volumes = Vec::with_capacity(n_elements);
    for (t, element) in elements.iter().enumerate() {
        let (k_local, volume) = (geometry.stiffness)(mesh, element)?;
        volumes.push(volume);
        let s = sigma[t] / sigma_max;
        if s == 0.0 || equipotential[t] {
            continue;
        }
        for p in 0..N {
            let row = element[p] as usize;
            for q in 0..N {
                let col = element[q] as usize;
                let stiffness = k_local[p][q];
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

    Ok(ConductionSystem {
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

    /// Solve the reduced system for `b`; returns `(u, relative residual)`.
    fn solve_reduced(&self, b: &[f64]) -> Result<(Vec<f64>, f64), ElectrostaticError> {
        use faer::linalg::solvers::Solve;
        let bn = norm2(b);
        if bn == 0.0 {
            return Ok((vec![0.0; self.n_dof], 0.0));
        }
        let apply = |rhs: &[f64]| -> Vec<f64> {
            let mut m: Mat<f64> = Mat::from_fn(self.n_dof, 1, |i, _| rhs[i] * self.scale[i]);
            self.lu.solve_in_place(m.as_mut());
            (0..self.n_dof).map(|i| m[(i, 0)] * self.scale[i]).collect()
        };
        let mut u = apply(b);
        let mut rel = 0.0;
        for step in 0..=self.opts.max_refine {
            let ku = spmv(self.k_red.as_ref(), &u);
            let r: Vec<f64> = b.iter().zip(&ku).map(|(b, k)| b - k).collect();
            rel = norm2(&r) / bn;
            if rel <= self.opts.refine_above || step == self.opts.max_refine {
                break;
            }
            for (ui, di) in u.iter_mut().zip(apply(&r)) {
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

    /// Potential as an unevaluated sum `hi + lo`, for differentiation.
    ///
    /// Iterative refinement on the existing factorization, with the
    /// residual accumulated in double-double arithmetic from the element
    /// couplings. Voltage differences then keep their digits even when the
    /// assembled matrix loses them to cancellation.
    fn refined_potential(
        &self,
        v: &[f64],
        required: &[bool],
    ) -> Result<(Vec<f64>, Vec<f64>), ElectrostaticError> {
        use faer::linalg::solvers::Solve;
        const MAX_STEPS: usize = 60;
        // Corrections are relative to the 1 V excitation.
        const ACCEPT: f64 = 1e-18;
        let max_abs = |x: &[f64]| x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut phi = vec![Dd::default(); self.n_nodes];
        for (ti, nodes) in self.nodes.iter().enumerate() {
            if self.g_hat[ti].is_none() {
                for &n in nodes {
                    phi[n as usize] = Dd::from(v[ti]);
                }
            }
        }
        let mut u = vec![Dd::default(); self.n_dof];
        let (mut first_norm, mut previous) = (0.0, f64::INFINITY);
        let mut rel = 0.0;
        // Blocks separated by ideal pins do not interact: leave the ones no
        // derivative needs at zero, however badly conditioned they are.
        for step in 0..MAX_STEPS {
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
            for (ti, g) in self.g_hat.iter().enumerate() {
                if let (Some(g), Some(d)) = (g, self.dof_of_terminal[ti]) {
                    r[d] = r[d] + Dd::from(*g) * (Dd::from(v[ti]) - u[d]);
                }
            }
            let rhs: Vec<f64> = r
                .iter()
                .zip(required)
                .map(|(x, &needed)| if needed { x.hi } else { 0.0 })
                .collect();
            // Max norms: a squared norm underflows for a weak excitation.
            let norm = max_abs(&rhs);
            if step == 0 {
                first_norm = norm;
            }
            if norm == 0.0 {
                rel = 0.0;
                previous = 0.0;
                break;
            }
            rel = norm / first_norm;
            let mut m: Mat<f64> = Mat::from_fn(self.n_dof, 1, |i, _| rhs[i] * self.scale[i]);
            self.lu.solve_in_place(m.as_mut());
            let delta: Vec<f64> = (0..self.n_dof)
                .map(|i| {
                    if required[i] {
                        m[(i, 0)] * self.scale[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            if delta.iter().any(|d| !d.is_finite()) {
                previous = f64::INFINITY;
                break;
            }
            for (ui, &d) in u.iter_mut().zip(&delta) {
                *ui = *ui + Dd::from(d);
            }
            for (value, d) in phi.iter_mut().zip(&self.dof_of_node) {
                if let Some(d) = d {
                    *value = u[*d];
                }
            }
            let size = max_abs(&delta);
            let stalled = size > 0.5 * previous;
            previous = size;
            // Run to stagnation rather than a fixed tolerance: a drop of
            // 1e-140 V beside a 1 V contact still has digits to gain in `lo`.
            if size == 0.0 || (step >= 2 && stalled) {
                break;
            }
        }
        if previous.is_nan() || previous > ACCEPT || rel > self.opts.residual_tol {
            return Err(ElectrostaticError::NotConverged(format!(
                "unresolved conductivity sensitivity: refinement stopped at a \
                 potential correction of {previous:.3e} V"
            )));
        }
        Ok((
            phi.iter().map(|x| x.hi).collect(),
            phi.iter().map(|x| x.lo).collect(),
        ))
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
            j.push(e.map(|v| s * v));
            let q = s * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            joule.push(q);
            power_volume += q * vol;
        }

        // Terminal currents: nodal reactions (K phi) of the physical K.
        let kphi = spmv(self.k_full.as_ref(), &phi);
        let mut terminal_current = Vec::with_capacity(self.n_terminals());
        let mut power_resistors = 0.0;
        for (ti, nodes) in self.nodes.iter().enumerate() {
            if let Some(g) = self.g_hat[ti] {
                let g_phys = g * self.sigma_max;
                let d = drops[ti];
                terminal_current.push(g_phys * d);
                power_resistors += g_phys * d * d;
            } else {
                let sum: f64 = nodes.iter().map(|&n| kphi[n as usize]).sum();
                terminal_current.push(sum * self.sigma_max);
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
        Ok(self.compute_conductance_matrix(mesh, false, None)?.0)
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
        let (matrix, first) = self.compute_conductance_matrix(mesh, true, None)?;
        Ok((
            matrix,
            first.expect("assembly requires at least one terminal"),
        ))
    }

    /// DOFs whose potentials enter a requested derivative.
    fn required_dofs(&self, mesh: &M, gradients: &RegionGradients<'_>) -> Vec<bool> {
        let stiffness = self.k_red.as_ref();
        let mut required = vec![gradients.check_full_matrix; self.n_dof];
        let mut stack = Vec::new();
        if !gradients.check_full_matrix {
            // The derivative depends on the whole stiffness block containing
            // a design element. Ideal pins separate independent blocks.
            for (t, label) in gradients.labels.iter().enumerate() {
                if label.is_some() && !self.equipotential[t] {
                    for &node in (self.element_nodes)(mesh, t) {
                        if let Some(d) = self.dof_of_node[node as usize]
                            && !required[d]
                        {
                            required[d] = true;
                            stack.push(d);
                        }
                    }
                }
            }
            while let Some(d) = stack.pop() {
                for next in stiffness.row_idx_of_col(d) {
                    if !required[next] {
                        required[next] = true;
                        stack.push(next);
                    }
                }
            }
        }
        required
    }

    fn check_sensitivity_fields(
        &self,
        mesh: &M,
        gradients: &RegionGradients<'_>,
    ) -> Result<(), ElectrostaticError> {
        let stiffness = self.k_red.as_ref();
        let required = self.required_dofs(mesh, gradients);
        if !required.contains(&true) {
            return Ok(());
        }
        let mut stack = Vec::new();
        let observable = if gradients.check_full_matrix {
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
            if required[d]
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
        for (d, &needed) in required.iter().enumerate() {
            if needed && !anchored[d] {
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
        for (node, &sum) in gradients.voltage_sum.iter().enumerate() {
            if let Some(d) = self.dof_of_node[node]
                && required[d]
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
        if (self.dimensions)(mesh) != (self.n_nodes, self.volumes.len()) {
            return Err(shape("mesh differs from the assembled system".into()));
        }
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
        let n = self.n_terminals();
        let mut gradients = RegionGradients {
            labels: regions,
            voltage_sum: vec![0.0; self.n_nodes],
            required: Vec::new(),
            fields: Vec::with_capacity(n),
            drops: Vec::with_capacity(n),
            check_full_matrix,
            dg: vec![vec![vec![0.0; n]; n]; n_regions],
        };
        gradients.required = self.required_dofs(mesh, &gradients);
        let (matrix, first) = self.compute_conductance_matrix(mesh, true, Some(&mut gradients))?;
        Ok(ConductanceSensitivity {
            matrix,
            first: first.expect("assembly requires at least one terminal"),
            dg_dsigma: gradients.dg,
        })
    }

    fn compute_conductance_matrix(
        &self,
        mesh: &M,
        include_first_solution: bool,
        mut sensitivity: Option<&mut RegionGradients<'_>>,
    ) -> Result<(ConductanceMatrix, Option<ConductionSolution>), ElectrostaticError> {
        if (self.dimensions)(mesh) != (self.n_nodes, self.volumes.len()) {
            return Err(shape("mesh differs from the assembled system".into()));
        }
        let n = self.n_terminals();
        let mut fields: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
        let mut dv: Vec<Vec<f64>> = Vec::with_capacity(n); // resistor drops
        let mut max_residual = 0.0_f64;
        let mut first = None;
        let mut dominant_drive = vec![None; self.volumes.len()];
        for i in 0..n {
            let mut v = vec![0.0; n];
            v[i] = 1.0;
            let (phi, rel) = self.potential(&v)?;
            max_residual = max_residual.max(rel);
            let field = self.electric_field(mesh, &phi)?;
            let drops = self.terminal_drops(&phi, &v);
            if let Some(gradients) = &mut sensitivity {
                // Differentiate from potentials refined beyond double
                // precision; `lo` carries the digits below `hi`.
                let (hi, lo) = self.refined_potential(&v, &gradients.required)?;
                let mut refined = self.electric_field(mesh, &hi)?;
                for (e, de) in refined.iter_mut().zip(self.electric_field(mesh, &lo)?) {
                    for (a, b) in e.iter_mut().zip(de) {
                        *a += b;
                    }
                }
                let mut refined_drops = self.terminal_drops(&hi, &v);
                for (drop, nodes) in refined_drops.iter_mut().zip(&self.nodes) {
                    *drop -= lo[nodes[0] as usize];
                }
                for (node, total) in gradients.voltage_sum.iter_mut().enumerate() {
                    *total += hi[node] + lo[node];
                }
                gradients.fields.push(refined);
                gradients.drops.push(refined_drops);
            }
            for (t, drive) in dominant_drive.iter_mut().enumerate() {
                if self.sigma[t] == 0.0 || self.equipotential[t] {
                    continue;
                }
                let nodes = (self.element_nodes)(mesh, t);
                if nodes.iter().all(|&node| phi[node as usize] > 0.5) {
                    *drive = Some(i);
                }
            }
            dv.push(drops);
            if i == 0 && include_first_solution {
                first = Some((v, phi, rel));
            }
            fields.push(field);
        }
        if let Some(gradients) = &sensitivity {
            self.check_sensitivity_fields(mesh, gradients)?;
        }
        // Unit terminal potentials sum to one on the conductor, so their
        // fields sum to zero. Where one drive is near 1 V, its tiny local
        // differences lose precision. Recover its field from the other
        // drives, which resolve those differences near ground. An island
        // touching just one terminal then has exactly zero field.
        for (t, drive) in dominant_drive.into_iter().enumerate() {
            if let Some(i) = drive {
                let mut complement = [0.0; 3];
                for (j, field) in fields.iter().enumerate() {
                    if j != i {
                        for (sum, e) in complement.iter_mut().zip(field[t]) {
                            *sum -= e;
                        }
                    }
                }
                fields[i][t] = complement;
            }
        }
        // The same identity holds for each contact's voltage drops. The
        // grounded drives directly resolve a tiny drop across a stiff contact.
        for (k, gk) in self.g_hat.iter().enumerate() {
            if gk.is_some() && dv[k][k].abs() < 0.5 {
                dv[k][k] = -dv
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != k)
                    .map(|(_, drops)| drops[k])
                    .sum::<f64>();
            }
        }
        // The resistance derivative multiplies by R², so take the total
        // conductance from the refined potentials as well: assembled-matrix
        // drift on a fixed branch must not bias it. Every DOF is required.
        if let Some(gradients) = &sensitivity
            && gradients.check_full_matrix
        {
            fields.clone_from(&gradients.fields);
            dv.clone_from(&gradients.drops);
        }
        let first = first.map(|(v, phi, residual)| {
            self.solution_from_potential(&fields[0], &v, &dv[0], phi, residual)
        });
        let wv: Vec<f64> = self
            .volumes
            .iter()
            .enumerate()
            .map(|(t, v)| {
                if self.equipotential[t] {
                    0.0
                } else {
                    v * self.sigma[t]
                }
            })
            .collect();
        let mut g = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut s = 0.0;
                for (t, w) in wv.iter().enumerate() {
                    let (a, b) = (fields[i][t], fields[j][t]);
                    s += w * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
                    if let Some(gradients) = &mut sensitivity
                        && let Some(r) = gradients.labels[t]
                    {
                        let (a, b) = (gradients.fields[i][t], gradients.fields[j][t]);
                        let contribution =
                            self.volumes[t] * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
                        // A subnormal energy can lose significant digits that
                        // are magnified by the subsequent R² conversion.
                        if i == j && contribution < f64::MIN_POSITIVE && a != [0.0; 3] {
                            return Err(ElectrostaticError::NotConverged(format!(
                                "unresolved conductivity sensitivity in region {r}: energy underflow"
                            )));
                        }
                        gradients.dg[r][i][j] += contribution;
                    }
                }
                for (k, gk) in self.g_hat.iter().enumerate() {
                    if let Some(gk) = gk {
                        s += gk * self.sigma_max * dv[i][k] * dv[j][k];
                    }
                }
                if let Some(gradients) = &mut sensitivity {
                    for (r, d) in gradients.dg.iter_mut().enumerate() {
                        if !d[i][j].is_finite() {
                            return Err(ElectrostaticError::NotConverged(format!(
                                "unresolved conductivity sensitivity in region {r}, drives ({i}, {j}): non-finite integral"
                            )));
                        }
                        d[j][i] = d[i][j];
                    }
                }
                g[i][j] = s;
                g[j][i] = s;
            }
        }
        Ok((
            ConductanceMatrix {
                names: self.names.clone(),
                g,
                max_residual,
            },
            first,
        ))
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
