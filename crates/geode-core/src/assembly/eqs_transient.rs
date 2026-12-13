//! Electro-quasi-static (EQS) transient and small-signal solves on a
//! tetrahedral mesh (issue #1478), and a transient on a 2-D axisymmetric
//! `(r, z)` meridian triangle mesh (issue #1977).
//!
//! Solves `∇·(σ∇φ + ∂ₜ(ε∇φ)) = 0` for structures that carry both a
//! permittivity `ε` (F/m) and a small conductivity `σ` (S/m), on the same
//! scalar P1 kernel as [`crate::assembly::electrostatic`] and
//! [`crate::assembly::conduction`] ([`tet_p1_local`]): the semi-discrete
//! system is `C φ̇ + K φ = 0`, with `C` the permittivity stiffness and `K`
//! the conductance stiffness.
//!
//! # Terminals and floating conductors
//!
//! * A **driven terminal** is a named node set pinned to a prescribed
//!   waveform `V_i(t)`.
//! * A **floating conductor** is a named node set merged into one equipotential
//!   unknown whose *total* current (conduction + displacement) is zero. Its
//!   initial charge is zero.
//!
//! # Time stepping
//!
//! The θ-method, `(C/Δt + θK) φⁿ⁺¹ = (C/Δt − (1−θ)K) φⁿ`, with
//! `θ = 1` (backward Euler, first order, L-stable) the default and `θ = ½`
//! (Crank–Nicolson, second order) available. Any `θ ∈ [½, 1]` is
//! unconditionally stable. The matrix is constant for fixed `Δt`, so it is
//! factored once. Explicit stepping is not offered: the system is stiff.
//!
//! The initial state is the **electrostatic** solution for the waveform at
//! `t = 0` (`C φ = 0` with the floating conductors uncharged). Applying a
//! step at `t = 0` therefore starts from the capacitive divider; as
//! `t → ∞` with constant drive the solution tends to the DC conduction
//! solution of [`crate::assembly::conduction`].
//!
//! # Outputs
//!
//! [`EqsHistory`] holds, per step: the terminal voltages, floating-conductor
//! potentials, terminal currents split into conduction (`Σ (Kφ)`) and
//! displacement (`Σ C Δφ/Δt`) parts (A, positive into the network), the
//! volume-averaged `E` in each named region, and a charge-conservation
//! residual. At `t = 0` the displacement current is impulsive and is
//! reported as zero.
//!
//! # Frequency domain
//!
//! [`eqs_admittance`] solves `(K + jωC) φ = 0` per frequency (as a real
//! `2n × 2n` block system) and returns the terminal admittance
//! `Y = G + jωC`, the complex-permittivity form `ε − jσ/ω`.
//!
//! # Axisymmetric meridian meshes
//!
//! With the `tensor` feature, `assemble_eqs_axisymmetric` is the `(r, z)`
//! sibling of [`assemble_eqs`] on a `TriMesh` for bodies of revolution.
//! Both the permittivity and conductance operators use the `2π r dr dz` weighting of
//! `tri_p1_local_2d` under `Geometry2d::Axisymmetric`, so
//! `C φ̇ + K φ = 0` is the same semi-discrete system and
//! `EqsSystem::run_axisymmetric` steps it with the same θ-method.
//! Materials are per triangle, terminals and floating conductors are node
//! sets of the meridian mesh, and a region's `E = −∇φ` is averaged over its
//! revolved volume and reported in cylindrical components `[E_r, 0, E_z]`.
//! With coordinates in metres the operators are in F and S and the currents
//! in A; in a mesh unit of `u` metres every capacitance, conductance and
//! current carries one factor of `u`, exactly as in 3-D. The small-signal
//! admittance ([`eqs_admittance`]) stays on the 3-D tetrahedral path.
//!
//! # Periodic drives
//!
//! [`EqsSystem::run_periodic`] steps a `T`-periodic drive period by period
//! **without resetting the state** (issue #1978): each period is
//! `steps_per_period` steps of `Δt`, and at every cycle end `t = k T` the
//! potential at the sampled nodes is compared with the previous cycle's.
//! The waveform is evaluated at the phase within the period (`j·Δt`, the
//! cycle end being phase `0` exactly), so every period sees the same drive
//! values at the same phase whatever `k T` rounds to. An
//! [`EqsPeriodicHistory`] reports the per-cycle change
//! `max_i |φ_i(kT) − φ_i((k−1)T)|`, whether the run stopped on the
//! tolerance (`converged`) or on the cycle limit, and the steps of the last
//! cycle.

use faer::sparse::{SparseColMat, Triplet};

#[cfg(feature = "tensor")]
use crate::analytic::waveguide::TriMesh;
use crate::assembly::electrostatic::{ElectrostaticError, coords_of, tet_bary_grads, tet_p1_local};
#[cfg(feature = "tensor")]
use crate::assembly::electrostatic_2d::{
    Geometry2d, tri_coords_2d, tri_p1_local_2d, validate_mesh_2d,
};
use crate::mesh::TetMesh;
use crate::sparse_ops::{lu_solve as sparse_lu_solve, spmv};

type Csc = SparseColMat<usize, f64>;
type Lu = faer::sparse::linalg::solvers::Lu<usize, f64>;

/// A driven terminal: a named node set pinned to a prescribed waveform.
#[derive(Debug, Clone, PartialEq)]
pub struct EqsTerminal {
    /// Terminal name.
    pub name: String,
    /// 0-based node indices; non-empty and disjoint from every other
    /// terminal and floating conductor.
    pub nodes: Vec<u32>,
}

/// A floating (isolated, initially uncharged) conductor.
#[derive(Debug, Clone, PartialEq)]
pub struct EqsFloating {
    /// Conductor name.
    pub name: String,
    /// 0-based node indices; same constraints as [`EqsTerminal::nodes`].
    pub nodes: Vec<u32>,
}

/// A named set of elements over which the mean field is reported.
#[derive(Debug, Clone, PartialEq)]
pub struct EqsRegion {
    /// Region name.
    pub name: String,
    /// Element indices: tets of a 3-D mesh, triangles of an axisymmetric
    /// meridian mesh. Non-empty.
    pub tets: Vec<usize>,
}

/// Time-integration parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqsOptions {
    /// Time step (s), finite and `> 0`.
    pub dt: f64,
    /// θ-method weight in `[0.5, 1]`; `1` is backward Euler.
    pub theta: f64,
}

impl Default for EqsOptions {
    fn default() -> Self {
        Self {
            dt: 1.0,
            theta: 1.0,
        }
    }
}

/// One time level of an [`EqsHistory`].
#[derive(Debug, Clone)]
pub struct EqsStep {
    /// Time (s).
    pub t: f64,
    /// Applied terminal voltages (V).
    pub v: Vec<f64>,
    /// Potential (V) of each floating conductor.
    pub floating_phi: Vec<f64>,
    /// Conduction current (A) into the network at each driven terminal.
    pub i_cond: Vec<f64>,
    /// Displacement current (A) into the network at each driven terminal
    /// (zero at `t = 0`, where it is impulsive).
    pub i_disp: Vec<f64>,
    /// Total (conduction + displacement) current into each floating
    /// conductor (A); zero up to solver round-off for `t > 0`.
    pub floating_current: Vec<f64>,
    /// Volume-averaged `E = −∇φ` (V/m) per requested region: Cartesian
    /// components on a 3-D mesh, cylindrical `[E_r, 0, E_z]` on an
    /// axisymmetric one.
    pub region_e: Vec<[f64; 3]>,
    /// `|Σ_terminals I + Σ_floating I| / max|I|` for `t > 0`; `None` at
    /// `t = 0`.
    pub charge_residual: Option<f64>,
}

/// Result of [`EqsSystem::run`].
#[derive(Debug, Clone)]
pub struct EqsHistory {
    /// Terminal names in column order.
    pub terminal_names: Vec<String>,
    /// Floating-conductor names.
    pub floating_names: Vec<String>,
    /// Region names.
    pub region_names: Vec<String>,
    /// `steps[0]` is `t = 0`; `steps[n]` is `t = n·Δt`.
    pub steps: Vec<EqsStep>,
    /// Final nodal potential (V).
    pub phi_final: Vec<f64>,
}

/// Settings of the periodic driver of [`EqsSystem::run_periodic`].
#[derive(Debug, Clone, PartialEq)]
pub struct EqsPeriodicOptions {
    /// Time steps per period, `≥ 1` (the period is `steps_per_period · Δt`).
    pub steps_per_period: usize,
    /// Sampled mesh nodes, non-empty: the per-cycle change is the maximum
    /// over them. A pinned terminal node simply echoes the drive.
    pub sample_nodes: Vec<u32>,
    /// Convergence tolerance (V), finite and `≥ 0`: the run stops once the
    /// per-cycle change is `≤ tol`.
    pub tol: f64,
    /// Cycle limit, `≥ 1`: the run stops after this many periods whatever
    /// the per-cycle change is.
    pub max_cycles: usize,
}

/// One completed period of an [`EqsPeriodicHistory`].
#[derive(Debug, Clone)]
pub struct EqsCycle {
    /// Cycle index `k`: the period `[(k − 1) T, k T]`.
    pub k: usize,
    /// Time `t = k T` (s).
    pub t: f64,
    /// Potential (V) of each sample node at `t = k T`.
    pub sample_phi: Vec<f64>,
    /// `max_i |φ_i(kT) − φ_i((k−1)T)|` (V) over the sample nodes.
    pub max_change: f64,
}

/// Result of [`EqsSystem::run_periodic`]: a periodic drive stepped cycle by
/// cycle from the electrostatic state, without resetting it in between.
#[derive(Debug, Clone)]
pub struct EqsPeriodicHistory {
    /// Terminal names in column order.
    pub terminal_names: Vec<String>,
    /// Floating-conductor names.
    pub floating_names: Vec<String>,
    /// Region names.
    pub region_names: Vec<String>,
    /// Potential (V) of each sample node at `t = 0`.
    pub sample_phi_0: Vec<f64>,
    /// One entry per completed cycle, in order.
    pub cycles: Vec<EqsCycle>,
    /// The steps of the last cycle: `steps[0]` is the state at its start
    /// `t = (K − 1) T` and `steps[j]` the state `j` steps later, with
    /// absolute times (`K` the number of completed cycles). The first entry
    /// of the first cycle is the initial record (`i_disp` zero, no charge
    /// residual); afterwards it is the step that ended the previous cycle.
    pub steps: Vec<EqsStep>,
    /// Whether the last cycle's change is within `EqsPeriodicOptions::tol`;
    /// `false` when the cycle limit ended the run first.
    pub converged: bool,
    /// Final nodal potential (V) at `t = K T`.
    pub phi_final: Vec<f64>,
}

/// The element kind an [`Ops`] was assembled on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EqsGeometry {
    /// 3-D tetrahedra.
    Tet,
    /// Axisymmetric `(r, z)` meridian triangles.
    #[cfg(feature = "tensor")]
    Axisymmetric,
}

impl EqsGeometry {
    fn name(self) -> &'static str {
        match self {
            Self::Tet => "3-D tetrahedral",
            #[cfg(feature = "tensor")]
            Self::Axisymmetric => "axisymmetric meridian",
        }
    }
}

/// The mesh an [`EqsSystem`] is stepped on.
enum EqsMesh<'a> {
    /// The 3-D tetrahedral mesh.
    Tet(&'a TetMesh),
    /// The axisymmetric `(r, z)` meridian triangle mesh.
    #[cfg(feature = "tensor")]
    Tri(&'a TriMesh),
}

impl EqsMesh<'_> {
    fn geometry(&self) -> EqsGeometry {
        match self {
            Self::Tet(_) => EqsGeometry::Tet,
            #[cfg(feature = "tensor")]
            Self::Tri(_) => EqsGeometry::Axisymmetric,
        }
    }

    fn size(&self) -> (usize, usize) {
        match self {
            Self::Tet(m) => (m.n_nodes(), m.n_tets()),
            #[cfg(feature = "tensor")]
            Self::Tri(m) => (m.n_nodes(), m.n_tris()),
        }
    }
}

/// Shared assembled operators.
#[derive(Debug)]
struct Ops {
    n_nodes: usize,
    /// Tet or triangle count, whichever the operators were assembled on.
    n_elems: usize,
    geometry: EqsGeometry,
    term_names: Vec<String>,
    term_nodes: Vec<Vec<u32>>,
    float_names: Vec<String>,
    float_nodes: Vec<Vec<u32>>,
    dof_of_node: Vec<Option<usize>>,
    n_dof: usize,
    c: Csc,
    k: Csc,
}

fn shape(msg: String) -> ElectrostaticError {
    ElectrostaticError::ShapeMismatch(msg)
}

fn combine(a: &Csc, ca: f64, b: &Csc, cb: f64) -> Result<Csc, ElectrostaticError> {
    let n = a.nrows();
    let mut t: Vec<Triplet<usize, usize, f64>> = Vec::new();
    for (m, c) in [(a, ca), (b, cb)] {
        let r = m.as_ref();
        let (cp, ri, v) = (r.col_ptr(), r.row_idx(), r.val());
        for j in 0..n {
            for k in cp[j]..cp[j + 1] {
                t.push(Triplet::new(ri[k], j, c * v[k]));
            }
        }
    }
    Csc::try_new_from_triplets(n, n, &t).map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))
}

/// Allocating form of the shared sparse LU solve.
fn lu_solve(lu: &Lu, b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; b.len()];
    sparse_lu_solve(lu, b, &mut out);
    out
}

fn factor(a: &Csc) -> Result<Lu, ElectrostaticError> {
    a.as_ref()
        .sp_lu()
        .map_err(|e| ElectrostaticError::Factorization(format!("{e:?}")))
}

fn check_finite(x: &[f64], what: &str) -> Result<(), ElectrostaticError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(ElectrostaticError::Factorization(format!(
            "{what}: non-finite solution (singular system, e.g. an isolated \
             conductor with neither ε nor σ)"
        )));
    }
    Ok(())
}

/// Per-element material check: one finite value `>= 0` per element.
fn check_materials(
    what: &str,
    eps: &[f64],
    sigma: &[f64],
    n_elems: usize,
) -> Result<(), ElectrostaticError> {
    for (name, v) in [("eps", eps), ("sigma", sigma)] {
        if v.len() != n_elems {
            return Err(shape(format!(
                "{name} length {} != {what} count {n_elems}",
                v.len()
            )));
        }
        if let Some(x) = v.iter().find(|x| !x.is_finite() || **x < 0.0) {
            return Err(shape(format!("{name} must be finite and >= 0, got {x}")));
        }
    }
    Ok(())
}

/// Which conductor (`0..terminals` driven, then floating) owns each node
/// (`None` for a free node). A node owned by two conductors is an error.
fn conductor_owner(
    n_nodes: usize,
    terminals: &[EqsTerminal],
    floating: &[EqsFloating],
) -> Result<Vec<Option<usize>>, ElectrostaticError> {
    if terminals.is_empty() {
        return Err(shape("no driven terminals".into()));
    }
    let mut owner: Vec<Option<usize>> = vec![None; n_nodes];
    let sets = terminals
        .iter()
        .map(|t| (&t.name, &t.nodes))
        .chain(floating.iter().map(|f| (&f.name, &f.nodes)));
    for (gi, (name, nodes)) in sets.enumerate() {
        if nodes.is_empty() {
            return Err(ElectrostaticError::EmptyElectrode(name.clone()));
        }
        for &n in nodes {
            let n = n as usize;
            if n >= n_nodes {
                return Err(shape(format!("{name}: node {n} >= node count {n_nodes}")));
            }
            if owner[n].is_some_and(|o| o != gi) {
                return Err(shape(format!(
                    "node {n} belongs to more than one conductor ({name})"
                )));
            }
            owner[n] = Some(gi);
        }
    }
    Ok(owner)
}

/// Add one element's `eps · K` and `sigma · K` to the permittivity and
/// conductance triplets; a zero material contributes nothing.
fn scatter_element(
    eps_t: f64,
    sigma_t: f64,
    nodes: &[u32],
    k_local: &[impl AsRef<[f64]>],
    tc: &mut Vec<Triplet<usize, usize, f64>>,
    tk: &mut Vec<Triplet<usize, usize, f64>>,
) {
    for p in 0..nodes.len() {
        let kp = k_local[p].as_ref();
        for q in 0..nodes.len() {
            let (i, j) = (nodes[p] as usize, nodes[q] as usize);
            if eps_t != 0.0 {
                tc.push(Triplet::new(i, j, eps_t * kp[q]));
            }
            if sigma_t != 0.0 {
                tk.push(Triplet::new(i, j, sigma_t * kp[q]));
            }
        }
    }
}

impl Ops {
    fn build(
        mesh: &TetMesh,
        eps: &[f64],
        sigma: &[f64],
        terminals: &[EqsTerminal],
        floating: &[EqsFloating],
    ) -> Result<Self, ElectrostaticError> {
        let n_nodes = mesh.n_nodes();
        let n_tets = mesh.n_tets();
        check_materials("tet", eps, sigma, n_tets)?;
        let owner = conductor_owner(n_nodes, terminals, floating)?;
        let mut tc: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_tets * 16);
        let mut tk: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_tets * 16);
        for (t, tet) in mesh.tets.iter().enumerate() {
            let (kl, _m, _v) = tet_p1_local(&coords_of(mesh, tet));
            scatter_element(eps[t], sigma[t], tet, &kl, &mut tc, &mut tk);
        }
        Self::finish(
            EqsGeometry::Tet,
            (n_nodes, n_tets),
            tc,
            tk,
            &owner,
            terminals,
            floating,
        )
    }

    /// [`Ops::build`] on an axisymmetric `(r, z)` meridian triangle mesh.
    #[cfg(feature = "tensor")]
    fn build_axisymmetric(
        mesh: &TriMesh,
        eps: &[f64],
        sigma: &[f64],
        terminals: &[EqsTerminal],
        floating: &[EqsFloating],
    ) -> Result<Self, ElectrostaticError> {
        validate_mesh_2d(mesh, Geometry2d::Axisymmetric)?;
        let n_nodes = mesh.n_nodes();
        let n_tris = mesh.n_tris();
        check_materials("triangle", eps, sigma, n_tris)?;
        let owner = conductor_owner(n_nodes, terminals, floating)?;
        let mut tc: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_tris * 9);
        let mut tk: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_tris * 9);
        for (t, tri) in mesh.tris.iter().enumerate() {
            let local = tri_p1_local_2d(&tri_coords_2d(mesh, tri), Geometry2d::Axisymmetric)?;
            scatter_element(eps[t], sigma[t], tri, &local.k_local, &mut tc, &mut tk);
        }
        Self::finish(
            EqsGeometry::Axisymmetric,
            (n_nodes, n_tris),
            tc,
            tk,
            &owner,
            terminals,
            floating,
        )
    }

    /// Assemble the full operators from the element triplets and number the
    /// unknowns: one per floating conductor, then one per free node. `size`
    /// is the mesh's (nodes, elements).
    fn finish(
        geometry: EqsGeometry,
        (n_nodes, n_elems): (usize, usize),
        tc: Vec<Triplet<usize, usize, f64>>,
        tk: Vec<Triplet<usize, usize, f64>>,
        owner: &[Option<usize>],
        terminals: &[EqsTerminal],
        floating: &[EqsFloating],
    ) -> Result<Self, ElectrostaticError> {
        let c = Csc::try_new_from_triplets(n_nodes, n_nodes, &tc)
            .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))?;
        let k = Csc::try_new_from_triplets(n_nodes, n_nodes, &tk)
            .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))?;

        let mut dof_of_node: Vec<Option<usize>> = vec![None; n_nodes];
        let mut n_dof = 0usize;
        for f in floating {
            for &n in &f.nodes {
                dof_of_node[n as usize] = Some(n_dof);
            }
            n_dof += 1;
        }
        for n in 0..n_nodes {
            if owner[n].is_none() {
                dof_of_node[n] = Some(n_dof);
                n_dof += 1;
            }
        }
        Ok(Self {
            n_nodes,
            n_elems,
            geometry,
            term_names: terminals.iter().map(|t| t.name.clone()).collect(),
            term_nodes: terminals.iter().map(|t| t.nodes.clone()).collect(),
            float_names: floating.iter().map(|f| f.name.clone()).collect(),
            float_nodes: floating.iter().map(|f| f.nodes.clone()).collect(),
            dof_of_node,
            n_dof,
            c,
            k,
        })
    }

    fn check_mesh(&self, mesh: &EqsMesh<'_>) -> Result<(), ElectrostaticError> {
        if mesh.geometry() != self.geometry {
            return Err(shape(format!(
                "a {} mesh was passed to an EQS system assembled on an {} mesh",
                mesh.geometry().name(),
                self.geometry.name()
            )));
        }
        let (n_nodes, n_elems) = mesh.size();
        if n_nodes != self.n_nodes || n_elems != self.n_elems {
            return Err(shape("mesh differs from the assembled system".into()));
        }
        Ok(())
    }

    /// Drop pinned rows/cols and merge floating nodes (sums duplicates).
    fn reduce_matrix(&self, a: &Csc) -> Result<Csc, ElectrostaticError> {
        let r = a.as_ref();
        let (cp, ri, v) = (r.col_ptr(), r.row_idx(), r.val());
        let mut t = Vec::with_capacity(v.len());
        for j in 0..self.n_nodes {
            let Some(dj) = self.dof_of_node[j] else {
                continue;
            };
            for k in cp[j]..cp[j + 1] {
                if let Some(di) = self.dof_of_node[ri[k]] {
                    t.push(Triplet::new(di, dj, v[k]));
                }
            }
        }
        Csc::try_new_from_triplets(self.n_dof, self.n_dof, &t)
            .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))
    }

    fn reduce_vec(&self, full: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_dof];
        for (n, d) in self.dof_of_node.iter().enumerate() {
            if let Some(d) = d {
                out[*d] += full[n];
            }
        }
        out
    }

    /// Pinned-node vector: terminal voltages on terminal nodes, 0 elsewhere.
    fn pinned(&self, v: &[f64]) -> Vec<f64> {
        let mut w = vec![0.0; self.n_nodes];
        for (ti, nodes) in self.term_nodes.iter().enumerate() {
            for &n in nodes {
                w[n as usize] = v[ti];
            }
        }
        w
    }

    /// Pinned values plus the reduced unknowns spread back to all nodes.
    fn expand(&self, u: &[f64], w: &[f64]) -> Vec<f64> {
        let mut phi = w.to_vec();
        for (n, d) in self.dof_of_node.iter().enumerate() {
            if let Some(d) = d {
                phi[n] = u[*d];
            }
        }
        phi
    }

    fn sum_over(nodes: &[u32], x: &[f64]) -> f64 {
        nodes.iter().map(|&n| x[n as usize]).sum()
    }

    /// `x` at the sample nodes.
    fn sample(x: &[f64], nodes: &[u32]) -> Vec<f64> {
        nodes.iter().map(|&n| x[n as usize]).collect()
    }
}

/// An assembled and factored EQS transient problem.
#[derive(Debug)]
pub struct EqsSystem {
    ops: Ops,
    opts: EqsOptions,
    a_full: Csc,
    b_full: Csc,
    lu_a: Lu,
    lu_c: Lu,
}

fn check_options(opts: &EqsOptions) -> Result<(), ElectrostaticError> {
    if !(opts.dt.is_finite() && opts.dt > 0.0) {
        return Err(shape(format!("dt must be finite and > 0, got {}", opts.dt)));
    }
    if !(0.5..=1.0).contains(&opts.theta) {
        return Err(shape(format!(
            "theta must be in [0.5, 1], got {}",
            opts.theta
        )));
    }
    Ok(())
}

/// Factor the θ-method operators `C/Δt + θK` and `C` of assembled `ops`.
fn factor_transient(ops: Ops, opts: EqsOptions) -> Result<EqsSystem, ElectrostaticError> {
    let inv = 1.0 / opts.dt;
    let a_full = combine(&ops.c, inv, &ops.k, opts.theta)?;
    let b_full = combine(&ops.c, inv, &ops.k, -(1.0 - opts.theta))?;
    let lu_a = factor(&ops.reduce_matrix(&a_full)?)?;
    let lu_c = factor(&ops.reduce_matrix(&ops.c)?)?;
    Ok(EqsSystem {
        ops,
        opts,
        a_full,
        b_full,
        lu_a,
        lu_c,
    })
}

/// Assemble and factor the EQS transient problem on a 3-D tetrahedral mesh.
///
/// `eps` is the per-tet absolute permittivity (F/m) and `sigma` the per-tet
/// conductivity (S/m); both finite and `≥ 0`. Material `ε` should be `> 0`
/// wherever the initial electrostatic state must be defined.
///
/// # Errors
///
/// [`ElectrostaticError::ShapeMismatch`] for bad lengths, values, indices,
/// overlapping conductors, `dt <= 0` or `θ ∉ [0.5, 1]`;
/// [`ElectrostaticError::EmptyElectrode`]; [`ElectrostaticError::Assembly`] /
/// [`ElectrostaticError::Factorization`] from faer.
pub fn assemble_eqs(
    mesh: &TetMesh,
    eps: &[f64],
    sigma: &[f64],
    terminals: &[EqsTerminal],
    floating: &[EqsFloating],
    opts: EqsOptions,
) -> Result<EqsSystem, ElectrostaticError> {
    check_options(&opts)?;
    let ops = Ops::build(mesh, eps, sigma, terminals, floating)?;
    factor_transient(ops, opts)
}

/// Assemble and factor the EQS transient problem on an axisymmetric
/// `(r, z)` meridian triangle mesh.
///
/// The 3-D contract of [`assemble_eqs`] with `eps` and `sigma` per triangle
/// and every integral weighted by `2π r dr dz`, so both the permittivity
/// operator `C` and the conductance operator `K` are the revolved 3-D ones
/// (F and S in metre coordinates). Step the result with
/// [`EqsSystem::run_axisymmetric`].
///
/// # Errors
///
/// As [`assemble_eqs`], plus [`ElectrostaticError::ShapeMismatch`] from
/// [`validate_mesh_2d`] for a node of negative radius, a non-finite
/// coordinate or a degenerate triangle.
#[cfg(feature = "tensor")]
pub fn assemble_eqs_axisymmetric(
    mesh: &TriMesh,
    eps: &[f64],
    sigma: &[f64],
    terminals: &[EqsTerminal],
    floating: &[EqsFloating],
    opts: EqsOptions,
) -> Result<EqsSystem, ElectrostaticError> {
    check_options(&opts)?;
    let ops = Ops::build_axisymmetric(mesh, eps, sigma, terminals, floating)?;
    factor_transient(ops, opts)
}

impl EqsSystem {
    /// Number of driven terminals.
    pub fn n_terminals(&self) -> usize {
        self.ops.term_names.len()
    }

    /// Electrostatic state (`C φ = 0`, uncharged floating conductors) for
    /// terminal voltages `v`.
    ///
    /// # Errors
    ///
    /// [`ElectrostaticError::ShapeMismatch`] on a length mismatch;
    /// [`ElectrostaticError::Factorization`] if the capacitive system is
    /// singular.
    pub fn electrostatic_state(&self, v: &[f64]) -> Result<Vec<f64>, ElectrostaticError> {
        if v.len() != self.n_terminals() {
            return Err(shape(format!(
                "voltages length {} != terminal count {}",
                v.len(),
                self.n_terminals()
            )));
        }
        let w = self.ops.pinned(v);
        let rhs: Vec<f64> = self
            .ops
            .reduce_vec(&spmv(self.ops.c.as_ref(), &w))
            .iter()
            .map(|x| -x)
            .collect();
        let u = lu_solve(&self.lu_c, &rhs);
        check_finite(&u, "electrostatic initial state")?;
        Ok(self.ops.expand(&u, &w))
    }

    /// Advance `n_steps` steps of `Δt` under `waveform(t) -> V_i` on the
    /// 3-D tetrahedral mesh the system was assembled on.
    ///
    /// # Errors
    ///
    /// [`ElectrostaticError::ShapeMismatch`] for a mesh mismatch, a waveform
    /// of the wrong length or non-finite value, or a bad region;
    /// [`ElectrostaticError::Factorization`] for a singular initial state.
    pub fn run(
        &self,
        mesh: &TetMesh,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        n_steps: usize,
        regions: &[EqsRegion],
    ) -> Result<EqsHistory, ElectrostaticError> {
        self.step_through(EqsMesh::Tet(mesh), waveform, n_steps, regions)
    }

    /// [`EqsSystem::run`] on the axisymmetric `(r, z)` meridian triangle
    /// mesh the system was assembled on: the same θ-method, with each
    /// region's mean field over its revolved volume.
    ///
    /// # Errors
    ///
    /// As [`EqsSystem::run`], plus [`ElectrostaticError::ShapeMismatch`] for
    /// a mesh of the other kind.
    #[cfg(feature = "tensor")]
    pub fn run_axisymmetric(
        &self,
        mesh: &TriMesh,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        n_steps: usize,
        regions: &[EqsRegion],
    ) -> Result<EqsHistory, ElectrostaticError> {
        self.step_through(EqsMesh::Tri(mesh), waveform, n_steps, regions)
    }

    /// Step a `T`-periodic `waveform` cycle by cycle on the 3-D
    /// tetrahedral mesh the system was assembled on, keeping the state
    /// across periods, until the per-cycle change of the sampled potential
    /// is within `opts.tol` or `opts.max_cycles` periods are done.
    ///
    /// `opts.steps_per_period` steps of `Δt` make a period. As in
    /// [`EqsSystem::run`], the run starts from the electrostatic state for
    /// `waveform(0)`. The waveform, which must be `T`-periodic, is
    /// evaluated at the phase within the period, the cycle end being phase
    /// `0`: a drive edge on the period boundary is therefore taken on the
    /// same side at every cycle end, as in the initial state.
    ///
    /// # Errors
    ///
    /// As [`EqsSystem::run`], plus [`ElectrostaticError::ShapeMismatch`] for
    /// a zero `steps_per_period` or `max_cycles`, a non-finite or negative
    /// `tol`, an empty `sample_nodes` or a sample node out of range.
    pub fn run_periodic(
        &self,
        mesh: &TetMesh,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        opts: EqsPeriodicOptions,
        regions: &[EqsRegion],
    ) -> Result<EqsPeriodicHistory, ElectrostaticError> {
        self.step_periodic(EqsMesh::Tet(mesh), waveform, &opts, regions)
    }

    /// [`EqsSystem::run_periodic`] on the axisymmetric `(r, z)` meridian
    /// triangle mesh the system was assembled on.
    ///
    /// # Errors
    ///
    /// As [`EqsSystem::run_periodic`], plus [`ElectrostaticError::ShapeMismatch`] for
    /// a mesh of the other kind.
    #[cfg(feature = "tensor")]
    pub fn run_periodic_axisymmetric(
        &self,
        mesh: &TriMesh,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        opts: EqsPeriodicOptions,
        regions: &[EqsRegion],
    ) -> Result<EqsPeriodicHistory, ElectrostaticError> {
        self.step_periodic(EqsMesh::Tri(mesh), waveform, &opts, regions)
    }

    fn step_through(
        &self,
        mesh: EqsMesh<'_>,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        n_steps: usize,
        regions: &[EqsRegion],
    ) -> Result<EqsHistory, ElectrostaticError> {
        self.check_run(&mesh, regions)?;
        let dt = self.opts.dt;
        let v0 = self.volt(waveform, 0.0)?;
        let mut phi = self.electrostatic_state(&v0)?;
        let mut steps = Vec::with_capacity(n_steps + 1);
        steps.push(self.initial_step(&mesh, &phi, v0, regions)?);
        for s in 1..=n_steps {
            let t = s as f64 * dt;
            let v = self.volt(waveform, t)?;
            let (new, step) = self.advance(&mesh, &phi, &v, t, regions)?;
            steps.push(step);
            phi = new;
        }
        Ok(EqsHistory {
            terminal_names: self.ops.term_names.clone(),
            floating_names: self.ops.float_names.clone(),
            region_names: regions.iter().map(|r| r.name.clone()).collect(),
            steps,
            phi_final: phi,
        })
    }

    /// Advance a `T`-periodic `waveform` cycle by cycle, keeping the state
    /// across periods, and stop on the per-cycle change or the cycle limit.
    fn step_periodic(
        &self,
        mesh: EqsMesh<'_>,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        opts: &EqsPeriodicOptions,
        regions: &[EqsRegion],
    ) -> Result<EqsPeriodicHistory, ElectrostaticError> {
        self.check_run(&mesh, regions)?;
        check_periodic_options(opts, self.ops.n_nodes)?;
        let n = opts.steps_per_period;
        let dt = self.opts.dt;
        let v0 = self.volt(waveform, 0.0)?;
        let mut phi = self.electrostatic_state(&v0)?;
        let sample_phi_0 = Ops::sample(&phi, &opts.sample_nodes);
        // The samples at the start of the cycle in progress.
        let mut first = sample_phi_0.clone();
        // The records of the cycle in progress, its starting state first.
        let mut window = vec![self.initial_step(&mesh, &phi, v0, regions)?];
        let mut cycles = Vec::new();
        let mut converged = false;
        for k in 1..=opts.max_cycles {
            if k > 1 {
                // The cycle starts where the previous one ended; the other
                // records are dropped, so memory stays at one cycle.
                let start = window.pop().expect("a cycle has at least one step");
                window.clear();
                window.push(start);
            }
            for j in 1..=n {
                // The drive of level `j` at its phase within the period;
                // the cycle end is phase 0 exactly, like the initial state.
                let phase = if j == n { 0.0 } else { j as f64 * dt };
                let v = self.volt(waveform, phase)?;
                let t = ((k - 1) * n + j) as f64 * dt;
                let (new, step) = self.advance(&mesh, &phi, &v, t, regions)?;
                phi = new;
                window.push(step);
            }
            let sample_phi = Ops::sample(&phi, &opts.sample_nodes);
            let max_change = sample_phi
                .iter()
                .zip(&first)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let t = window.last().expect("a cycle has at least one step").t;
            cycles.push(EqsCycle {
                k,
                t,
                sample_phi,
                max_change,
            });
            if max_change <= opts.tol {
                converged = true;
                break;
            }
            first = cycles.last().expect("just pushed").sample_phi.clone();
        }
        Ok(EqsPeriodicHistory {
            terminal_names: self.ops.term_names.clone(),
            floating_names: self.ops.float_names.clone(),
            region_names: regions.iter().map(|r| r.name.clone()).collect(),
            sample_phi_0,
            cycles,
            steps: window,
            converged,
            phi_final: phi,
        })
    }

    /// Check the mesh and the requested regions against the assembled system.
    fn check_run(
        &self,
        mesh: &EqsMesh<'_>,
        regions: &[EqsRegion],
    ) -> Result<(), ElectrostaticError> {
        self.ops.check_mesh(mesh)?;
        for r in regions {
            if r.tets.is_empty() || r.tets.iter().any(|&t| t >= self.ops.n_elems) {
                return Err(shape(format!(
                    "region {}: empty or element index out of range",
                    r.name
                )));
            }
        }
        Ok(())
    }

    /// The drive `waveform(t)`, checked against the terminal count.
    fn volt(
        &self,
        waveform: &dyn Fn(f64) -> Vec<f64>,
        t: f64,
    ) -> Result<Vec<f64>, ElectrostaticError> {
        let v = waveform(t);
        let nt = self.n_terminals();
        if v.len() != nt {
            return Err(shape(format!(
                "waveform length {} != terminal count {nt}",
                v.len()
            )));
        }
        if let Some(x) = v.iter().find(|x| !x.is_finite()) {
            return Err(shape(format!("non-finite waveform value {x}")));
        }
        Ok(v)
    }

    /// The record of a state `phi` under drive `v` that no step leads into
    /// (the start of a run): conduction currents only, no displacement
    /// current and no charge residual.
    fn initial_step(
        &self,
        mesh: &EqsMesh<'_>,
        phi: &[f64],
        v: Vec<f64>,
        regions: &[EqsRegion],
    ) -> Result<EqsStep, ElectrostaticError> {
        let ops = &self.ops;
        let kphi = spmv(ops.k.as_ref(), phi);
        let i_cond: Vec<f64> = ops
            .term_nodes
            .iter()
            .map(|n| Ops::sum_over(n, &kphi))
            .collect();
        let floating_current: Vec<f64> = ops
            .float_nodes
            .iter()
            .map(|n| Ops::sum_over(n, &kphi))
            .collect();
        Ok(EqsStep {
            t: 0.0,
            v,
            floating_phi: ops.float_nodes.iter().map(|n| phi[n[0] as usize]).collect(),
            i_disp: vec![0.0; ops.term_nodes.len()],
            i_cond,
            floating_current,
            region_e: region_fields(mesh, phi, regions)?,
            charge_residual: None,
        })
    }

    /// One θ-method step from `phi` under the drive `v` of the new time
    /// level `t`: the new nodal potential and its record.
    fn advance(
        &self,
        mesh: &EqsMesh<'_>,
        phi: &[f64],
        v: &[f64],
        t: f64,
        regions: &[EqsRegion],
    ) -> Result<(Vec<f64>, EqsStep), ElectrostaticError> {
        let th = self.opts.theta;
        let ops = &self.ops;
        let w = ops.pinned(v);
        let bphi = spmv(self.b_full.as_ref(), phi);
        let aw = spmv(self.a_full.as_ref(), &w);
        let rhs_full: Vec<f64> = bphi.iter().zip(&aw).map(|(b, a)| b - a).collect();
        let u = lu_solve(&self.lu_a, &ops.reduce_vec(&rhs_full));
        check_finite(&u, "time step")?;
        let new = ops.expand(&u, &w);

        let dt = self.opts.dt;
        let k_new = spmv(ops.k.as_ref(), &new);
        let k_old = spmv(ops.k.as_ref(), phi);
        let dphi: Vec<f64> = new.iter().zip(phi).map(|(a, b)| (a - b) / dt).collect();
        let cd = spmv(ops.c.as_ref(), &dphi);
        let cond: Vec<f64> = k_new
            .iter()
            .zip(&k_old)
            .map(|(a, b)| th * a + (1.0 - th) * b)
            .collect();
        let i_cond: Vec<f64> = ops
            .term_nodes
            .iter()
            .map(|n| Ops::sum_over(n, &cond))
            .collect();
        let i_disp: Vec<f64> = ops
            .term_nodes
            .iter()
            .map(|n| Ops::sum_over(n, &cd))
            .collect();
        let floating_current: Vec<f64> = ops
            .float_nodes
            .iter()
            .map(|n| Ops::sum_over(n, &cond) + Ops::sum_over(n, &cd))
            .collect();
        let tot_terms: f64 = i_cond.iter().zip(&i_disp).map(|(a, b)| a + b).sum();
        let tot_float: f64 = floating_current.iter().sum();
        let scale = i_cond
            .iter()
            .zip(&i_disp)
            .map(|(a, b)| (a + b).abs())
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);
        let floating_phi: Vec<f64> = ops.float_nodes.iter().map(|n| new[n[0] as usize]).collect();
        let region_e = region_fields(mesh, &new, regions)?;
        Ok((
            new,
            EqsStep {
                t,
                v: v.to_vec(),
                floating_phi,
                i_cond,
                i_disp,
                floating_current,
                region_e,
                charge_residual: Some((tot_terms + tot_float).abs() / scale),
            },
        ))
    }
}

/// Validate the periodic-driver options against a mesh of `n_nodes` nodes.
fn check_periodic_options(
    opts: &EqsPeriodicOptions,
    n_nodes: usize,
) -> Result<(), ElectrostaticError> {
    if opts.steps_per_period == 0 {
        return Err(shape("steps_per_period must be >= 1".into()));
    }
    if opts.max_cycles == 0 {
        return Err(shape("max_cycles must be >= 1".into()));
    }
    if opts.max_cycles.checked_mul(opts.steps_per_period).is_none() {
        return Err(shape(format!(
            "max_cycles x steps_per_period = {} x {} overflows",
            opts.max_cycles, opts.steps_per_period
        )));
    }
    if !(opts.tol.is_finite() && opts.tol >= 0.0) {
        return Err(shape(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    if opts.sample_nodes.is_empty() {
        return Err(shape("sample_nodes must not be empty".into()));
    }
    if let Some(&n) = opts.sample_nodes.iter().find(|&&n| n as usize >= n_nodes) {
        return Err(shape(format!("sample node {n} >= node count {n_nodes}")));
    }
    Ok(())
}

/// Volume-averaged `E = −∇φ` per region, over the 3-D tets or the revolved
/// meridian triangles of the region.
fn region_fields(
    mesh: &EqsMesh<'_>,
    phi: &[f64],
    regions: &[EqsRegion],
) -> Result<Vec<[f64; 3]>, ElectrostaticError> {
    match mesh {
        EqsMesh::Tet(mesh) => Ok(tet_region_fields(mesh, phi, regions)),
        #[cfg(feature = "tensor")]
        EqsMesh::Tri(mesh) => tri_region_fields(mesh, phi, regions),
    }
}

/// Volume-averaged `E = −∇φ` per region of a tet mesh (Cartesian).
fn tet_region_fields(mesh: &TetMesh, phi: &[f64], regions: &[EqsRegion]) -> Vec<[f64; 3]> {
    regions
        .iter()
        .map(|r| {
            let mut acc = [0.0_f64; 3];
            let mut vol_sum = 0.0;
            for &t in &r.tets {
                let tet = &mesh.tets[t];
                let c = coords_of(mesh, tet);
                let vol = tet_p1_local(&c).2;
                let bg = tet_bary_grads(&c);
                for p in 0..4 {
                    for d in 0..3 {
                        acc[d] -= vol * phi[tet[p] as usize] * bg[p][d];
                    }
                }
                vol_sum += vol;
            }
            [acc[0] / vol_sum, acc[1] / vol_sum, acc[2] / vol_sum]
        })
        .collect()
}

/// Volume-averaged `E = −∇φ` per region of an axisymmetric meridian mesh,
/// each triangle weighted by its revolved volume `2π r̄ |T|` and reported in
/// cylindrical components `[E_r, 0, E_z]`.
#[cfg(feature = "tensor")]
fn tri_region_fields(
    mesh: &TriMesh,
    phi: &[f64],
    regions: &[EqsRegion],
) -> Result<Vec<[f64; 3]>, ElectrostaticError> {
    regions
        .iter()
        .map(|r| {
            let mut acc = [0.0_f64; 2];
            let mut vol_sum = 0.0;
            for &t in &r.tets {
                let tri = &mesh.tris[t];
                let local = tri_p1_local_2d(&tri_coords_2d(mesh, tri), Geometry2d::Axisymmetric)?;
                for p in 0..3 {
                    for d in 0..2 {
                        acc[d] -= local.measure * phi[tri[p] as usize] * local.grads[p][d];
                    }
                }
                vol_sum += local.measure;
            }
            Ok([acc[0] / vol_sum, 0.0, acc[1] / vol_sum])
        })
        .collect()
}

/// Small-signal terminal admittance at one angular frequency.
#[derive(Debug, Clone)]
pub struct EqsAdmittance {
    /// Terminal names in row/column order.
    pub names: Vec<String>,
    /// Angular frequency (rad/s).
    pub omega: f64,
    /// `Re Y_ij` (S): `I_i = Σ_j Y_ij V_j`, current into the network.
    pub y_re: Vec<Vec<f64>>,
    /// `Im Y_ij` (S), `= ω C_ij` for a lossless dielectric.
    pub y_im: Vec<Vec<f64>>,
}

/// Terminal admittance matrix `Y = G + jωC` from `(K + jωC) φ = 0`.
///
/// Floating conductors carry zero net current. `omega` must be finite and
/// `≥ 0`.
///
/// # Errors
///
/// As [`assemble_eqs`] for the inputs; [`ElectrostaticError::Factorization`]
/// if the complex system is singular.
pub fn eqs_admittance(
    mesh: &TetMesh,
    eps: &[f64],
    sigma: &[f64],
    terminals: &[EqsTerminal],
    floating: &[EqsFloating],
    omega: f64,
) -> Result<EqsAdmittance, ElectrostaticError> {
    if !(omega.is_finite() && omega >= 0.0) {
        return Err(shape(format!("omega must be finite and >= 0, got {omega}")));
    }
    let ops = Ops::build(mesh, eps, sigma, terminals, floating)?;
    let m = ops.n_dof;
    let kr = ops.reduce_matrix(&ops.k)?;
    let cr = ops.reduce_matrix(&ops.c)?;
    let mut t: Vec<Triplet<usize, usize, f64>> = Vec::new();
    for (mat, row0, col0, coef) in [
        (&kr, 0, 0, 1.0),
        (&kr, m, m, 1.0),
        (&cr, 0, m, -omega),
        (&cr, m, 0, omega),
    ] {
        let r = mat.as_ref();
        let (cp, ri, v) = (r.col_ptr(), r.row_idx(), r.val());
        for j in 0..m {
            for k in cp[j]..cp[j + 1] {
                t.push(Triplet::new(row0 + ri[k], col0 + j, coef * v[k]));
            }
        }
    }
    let big = Csc::try_new_from_triplets(2 * m, 2 * m, &t)
        .map_err(|e| ElectrostaticError::Assembly(format!("{e:?}")))?;
    let lu = factor(&big)?;

    let n = terminals.len();
    let zero = vec![0.0; ops.n_nodes];
    let mut y_re = vec![vec![0.0; n]; n];
    let mut y_im = vec![vec![0.0; n]; n];
    for j in 0..n {
        let mut v = vec![0.0; n];
        v[j] = 1.0;
        let w = ops.pinned(&v);
        let mut rhs = Vec::with_capacity(2 * m);
        rhs.extend(ops.reduce_vec(&spmv(ops.k.as_ref(), &w)).iter().map(|x| -x));
        rhs.extend(
            ops.reduce_vec(&spmv(ops.c.as_ref(), &w))
                .iter()
                .map(|x| -omega * x),
        );
        let u = lu_solve(&lu, &rhs);
        check_finite(&u, "admittance solve")?;
        let re = ops.expand(&u[..m], &w);
        let im = ops.expand(&u[m..], &zero);
        let (k_re, k_im) = (spmv(ops.k.as_ref(), &re), spmv(ops.k.as_ref(), &im));
        let (c_re, c_im) = (spmv(ops.c.as_ref(), &re), spmv(ops.c.as_ref(), &im));
        for i in 0..n {
            let nodes = &ops.term_nodes[i];
            y_re[i][j] = Ops::sum_over(nodes, &k_re) - omega * Ops::sum_over(nodes, &c_im);
            y_im[i][j] = omega * Ops::sum_over(nodes, &c_re) + Ops::sum_over(nodes, &k_im);
        }
    }
    Ok(EqsAdmittance {
        names: ops.term_names,
        omega,
        y_re,
        y_im,
    })
}
