//! **Line-impedance accuracy estimate** of hybrid wave ports (Phase 5, #807
//! review).
//!
//! The per-mode `β` estimate ([`crate::analytic::port_mode_accuracy`]) is the
//! wrong proxy for a line impedance. `ε_eff = C/C₀` is a ratio, so most of the
//! strip-edge singular error cancels in `β`. `Z = 1/(c√(C·C₀))` keeps all of
//! it. On the cookbook microstrip the `β` estimate is `1.8e-3` while `Z_PI`
//! is about 4 % low from the mesh alone. And the error converges in `h` at
//! the singular rate, not `O(h²)`: measured about 0.9 in the strip-edge cell
//! size for a zero-thickness strip (an `r^{−1/2}` edge field gives an
//! `O(h)` energy, hence `C`, error on a quasi-uniform mesh).
//!
//! # Estimator
//!
//! The line quantities are re-evaluated on the same uniformly refined
//! (`h/2`) face the `β` estimate already solves. The refined conductor of a
//! coarse conductor is its coarse nodes plus the midpoints of its PEC edges.
//! Its voltage path is the coarse path through the edge midpoints. With the
//! matched refined mode (the `β` estimator's nested-prolongation match):
//!
//! ```text
//!   est = |Z_h − Z_{h/2}| / |Z_{h/2}| / (1 − 2^{−p})
//! ```
//!
//! per impedance (`Z_PI`, `Z_PV`, `Z_VI`). The rate `p` is **observed** from
//! a third level `h/4` at the first frequency
//! (`log₂(|Z_h − Z_{h/2}| / |Z_{h/2} − Z_{h/4}|)`), the `h/4` solve the `β`
//! rate already runs. It is clamped to `[0.5, 2]`: P1/Whitney energies
//! converge at most `O(h²)`, so a larger observed ratio is pre-asymptotic
//! noise that would understate the error. When the rate cannot be observed
//! (rate observation off, the `h/4` solve failed, or a difference at
//! round-off), the conservative singular rate [`SINGULAR_IMPEDANCE_RATE`]
//! (`p = 1`) is used. Assuming `p = 2` would understate the cookbook error
//! about 4–8×.
//!
//! The estimate is of **discretization** error only. A shielded line's
//! impedance depends on the shield. A small box lowers `Z₀` (about −3.3 %
//! for an `8h × 5h` box at `w/h = 1.9`, `ε_r = 4.4`). That is physics, so
//! no refinement removes it and this estimate does not flag it.
//!
//! # p=2 (Epic #836 Phase 3b, issue #1908)
//!
//! [`LineGeom::new_p2`] is the same operators on the p=2 face layout, for the
//! line-impedance estimate of a p=2 hybrid wave port: the p=2 blocks and
//! matched gradient, each conductor at its P2-Lagrange nodes and each
//! voltage path as the Whitney line integrals of its mesh-edge steps. The
//! localisation below and the lossy evaluation read the P1 layout and stay
//! p=1.
//!
//! # Localisation (Epic #835 Phase 5b, issue #1898)
//!
//! The same two line evaluations also say **where** on the coarse face the
//! error of a selected impedance lives ([`impedance_local_indicator`]). Every
//! impedance is a ratio `Z = n/d` of two per-triangle sums: `Z_PI = 2P/Q`
//! with `Q = Σ_c I_c²`, `Z_PV = V²/(2P)` with `V² = Σ_c V_c²`, and
//! `Z_VI = √(V²/Q)`. The conductor currents and path voltages are split into
//! per-triangle shares that add up to them ([`TriangleLines`]); on the `h/2`
//! face the four children of a coarse triangle are one share. The power is
//! not: the modes are B-normalised, so `P = β/(2k₀η₀)` on every level and its
//! change between the levels is a global scale, which is attributed to each
//! triangle in proportion to the refined power density. With
//! `δn_T = n_{h,T} − n_{h/2,T}` (likewise `d`),
//!
//! ```text
//!   Z_h − Z_{h/2} = Σ_T g_T,    g_T = (d_{h/2} δn_T − n_{h/2} δd_T) / (d_h d_{h/2}) / s,
//! ```
//!
//! exactly (`s = 1`; for `Z_VI`, whose difference of square roots is
//! rationalised, `s = Z_h + Z_{h/2}`). The signed contributions `g_T` are the
//! localisation; the indicator handed to the Dörfler rule is
//! `η_T = |g_T| / |Z_{h/2}|`, whose sum bounds the measured relative change
//! from above. The shares are taken in the modes' own normalization, the one
//! the line reports are computed in.
//!
//! The adaptive loop's marking ([`crate::adapt::port_marking`]) takes its
//! `Z₀` estimate from here but refines on the mode's field indicator
//! instead: under refinement the signed contributions largely cancel, so
//! their magnitudes do not locate the error.

use std::collections::HashMap;

use faer::c64;
use faer::sparse::{SparseColMat, SparseColMatRef};

use super::hybrid::HybridPortFace;
use super::hybrid_report::{
    HybridComplexLineReport, HybridLineReport, PortAccuracyOpts, PortWarning, PortWarningKind,
};
use crate::analytic::lossy_port_modes::{LossyHybridMode, dot_u, lossy_pairing_vector, rmatvec};
use crate::analytic::port_mode_accuracy::UniformRefinement;
use crate::analytic::port_modes::{
    HybridBlocks, HybridPortMode, assemble_hybrid_blocks, assemble_hybrid_blocks_p2,
    conductor_nodes_p2, discrete_gradient, discrete_gradient_p2, n_dof_2d_p2_lagrange,
    sparse_matvec,
};
use crate::analytic::waveguide::{
    TRI_LOCAL_EDGES, TriMesh, n_dof_2d_nedelec2, tri_bary_grads, tri_nedelec_local, tri_p1_local,
};

const ZERO: c64 = c64 { re: 0.0, im: 0.0 };

/// Default [`super::PortAccuracyOpts::impedance_threshold`]: 1 % relative
/// line-impedance error.
///
/// A Touchstone file renormalized to a line impedance off by `δ` has a
/// spurious reflection `|Γ| ≈ δ/2` on a matched line. At 1 % that is
/// `|Γ| ≈ 0.005` (−46 dB), below a typical VNA calibration floor (−40 dB).
/// The `β` threshold (0.5 %) is tighter, but `β` converges at `O(h²)` and
/// `Z` only at the singular rate (about `O(h)` at a strip edge), so the
/// same bar on `Z` would ask for a much finer face than a design needs.
pub const DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD: f64 = 1e-2;

/// Rate used when the impedance convergence rate cannot be observed: the
/// singular strip-edge rate `p = 1` (conservative: a lower rate gives a
/// larger estimate). Module docs.
pub const SINGULAR_IMPEDANCE_RATE: f64 = 1.0;

/// Largest observed impedance rate accepted (module docs).
pub const MAX_IMPEDANCE_RATE: f64 = 2.0;

/// Smallest observed impedance rate accepted (module docs).
pub const MIN_IMPEDANCE_RATE: f64 = 0.5;

/// A line-impedance definition of a hybrid channel ([`HybridLineReport`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineImpedance {
    /// `Z_PI = 2P / Σ|I|²` (contour-independent; the default).
    #[default]
    PowerCurrent,
    /// `Z_PV = Σ|V|² / 2P` (path-dependent).
    PowerVoltage,
    /// `Z_VI = √(Z_PI · Z_PV)` (path-dependent).
    VoltageCurrent,
}

impl LineImpedance {
    /// Short label (`Z_PI`, `Z_PV`, `Z_VI`).
    pub fn label(self) -> &'static str {
        match self {
            Self::PowerCurrent => "Z_PI",
            Self::PowerVoltage => "Z_PV",
            Self::VoltageCurrent => "Z_VI",
        }
    }
}

/// Accuracy estimate of one line impedance of one channel (module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpedanceEstimate {
    /// Coarse (reported) impedance; real faces have `im = 0`.
    pub z: c64,
    /// The same impedance on the refined (`h/2`) face.
    pub z_refined: c64,
    /// `|Z_h − Z_{h/2}| / |Z_{h/2}|`.
    pub rel_change: f64,
    /// Rate `p` of the Richardson factor.
    pub rate: f64,
    /// `true` when [`Self::rate`] was observed from `h, h/2, h/4`;
    /// `false`: the conservative [`SINGULAR_IMPEDANCE_RATE`].
    pub rate_observed: bool,
    /// Estimated relative error of the coarse impedance:
    /// `rel_change / (1 − 2^{−p})`.
    pub estimate: f64,
}

impl ImpedanceEstimate {
    /// The estimate of `z` against its refined value `z_refined`, with the
    /// Richardson rate `rate` ([`observed_impedance_rate`]; `None`: the
    /// conservative singular rate).
    pub(crate) fn new(z: c64, z_refined: c64, rate: Option<f64>) -> Self {
        let rel_change = (z - z_refined).norm() / z_refined.norm();
        let (rate, rate_observed) = match rate {
            Some(p) => (p, true),
            None => (SINGULAR_IMPEDANCE_RATE, false),
        };
        Self {
            z,
            z_refined,
            rel_change,
            rate,
            rate_observed,
            estimate: rel_change / (1.0 - 2f64.powf(-rate)),
        }
    }

    /// The uniform refinement factor `(estimate / threshold)^{1/p}` (≥ 1)
    /// that brings the estimate down to `threshold`: every face cell,
    /// in particular the conductor-edge cells, must shrink by it.
    pub fn refine_factor(&self, threshold: f64) -> f64 {
        if self.estimate <= threshold || self.estimate <= 0.0 {
            return 1.0;
        }
        (self.estimate / threshold).powf(1.0 / self.rate)
    }
}

/// Per-channel line-impedance accuracy of a hybrid port (each impedance the
/// channel has; #807 review).
///
/// The `β` estimate is the wrong proxy for a line impedance: `ε_eff = C/C₀`
/// is a ratio, so the strip-edge singular error largely cancels in `β`, while
/// `Z = 1/(c√(C·C₀))` keeps it, and converges only at the singular rate
/// (about `O(h)` in the edge cell size). So the line quantities are
/// re-evaluated on the `h/2` face the `β` estimate solves (refined conductor:
/// the coarse conductor nodes plus the midpoints of its PEC edges; voltage
/// path through the edge midpoints) on the matched refined mode, and
///
/// ```text
///   est = |Z_h − Z_{h/2}| / |Z_{h/2}| / (1 − 2^{−p}),
/// ```
///
/// with `p` observed per channel and impedance over `h, h/2, h/4` at the
/// first frequency, clamped to [[`MIN_IMPEDANCE_RATE`],
/// [`MAX_IMPEDANCE_RATE`]], or [`SINGULAR_IMPEDANCE_RATE`] when it cannot be
/// observed. A `p = 2` assumption would understate the error several-fold.
///
/// Discretization error only: a shielded line's impedance also depends on
/// the shield (a small box lowers `Z₀`; physics), which this does not flag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpedanceAccuracy {
    /// `Z_PI`.
    pub z_pi: ImpedanceEstimate,
    /// `Z_PV` (`None` without a voltage path).
    pub z_pv: Option<ImpedanceEstimate>,
    /// `Z_VI` (`None` without a voltage path).
    pub z_vi: Option<ImpedanceEstimate>,
}

impl ImpedanceAccuracy {
    /// The estimate of impedance `which`.
    pub fn get(&self, which: LineImpedance) -> Option<&ImpedanceEstimate> {
        match which {
            LineImpedance::PowerCurrent => Some(&self.z_pi),
            LineImpedance::PowerVoltage => self.z_pv.as_ref(),
            LineImpedance::VoltageCurrent => self.z_vi.as_ref(),
        }
    }
}

/// The three impedances of a line report as complex numbers
/// (`[Z_PI, Z_PV, Z_VI]`).
pub(super) type LineZ = [Option<c64>; 3];

pub(super) fn line_z(l: &HybridLineReport) -> LineZ {
    let r = |x: f64| c64::new(x, 0.0);
    [Some(r(l.z_pi)), l.z_pv.map(r), l.z_vi.map(r)]
}

pub(super) fn line_z_c(l: &HybridComplexLineReport) -> LineZ {
    [Some(l.z_pi), l.z_pv, l.z_vi]
}

/// Observed impedance rate from three nested levels (module docs); `None`
/// when a difference is at round-off.
pub(super) fn observed_impedance_rate(z_h: c64, z_h2: c64, z_h4: c64) -> Option<f64> {
    let d1 = (z_h - z_h2).norm();
    let d2 = (z_h2 - z_h4).norm();
    let floor = 1e-12 * z_h4.norm().max(1e-300);
    if d1 <= floor || d2 <= floor {
        return None;
    }
    Some(
        (d1 / d2)
            .log2()
            .clamp(MIN_IMPEDANCE_RATE, MAX_IMPEDANCE_RATE),
    )
}

/// Per-quantity observed rates of one channel from its three-level line
/// impedances.
pub(super) fn observed_rates(h: &LineZ, h2: &LineZ, h4: &LineZ) -> [Option<f64>; 3] {
    std::array::from_fn(|q| match (h[q], h2[q], h4[q]) {
        (Some(a), Some(b), Some(c)) => observed_impedance_rate(a, b, c),
        _ => None,
    })
}

/// The [`ImpedanceAccuracy`] of a channel from its coarse and refined line
/// impedances and the per-quantity rates; `None` if `Z_PI` is missing on
/// either level.
pub(super) fn impedance_accuracy(
    coarse: &LineZ,
    refined: &LineZ,
    rates: &[Option<f64>; 3],
) -> Option<ImpedanceAccuracy> {
    let est = |q: usize| match (coarse[q], refined[q]) {
        (Some(a), Some(b)) if b.norm() > 0.0 && a.is_finite() && b.is_finite() => {
            Some(ImpedanceEstimate::new(a, b, rates[q]))
        }
        _ => None,
    };
    Some(ImpedanceAccuracy {
        z_pi: est(0)?,
        z_pv: est(1),
        z_vi: est(2),
    })
}

/// Conductor node masks and voltage node paths of one refinement level.
#[derive(Debug, Clone)]
pub(super) struct LineLevel {
    conductors: Vec<Vec<bool>>,
    paths: Vec<Vec<u32>>,
}

impl LineLevel {
    /// The coarse level of `face`.
    pub(super) fn of_face(face: &HybridPortFace) -> Self {
        Self {
            conductors: face.conductors.iter().map(|c| c.nodes.clone()).collect(),
            paths: face
                .conductors
                .iter()
                .map(|c| c.voltage_path.clone())
                .collect(),
        }
    }

    /// The level on the uniform refinement of `coarse` (node `n₀ + e` is the
    /// midpoint of coarse edge `e` of `coarse.edges()`, the
    /// [`crate::analytic::port_mode_accuracy::UniformRefinement`] layout):
    /// a midpoint is on a conductor iff its edge is PEC
    /// (`interior_edge_mask[e] == false`) with both ends on it; a path runs
    /// through the midpoints of its edges.
    pub(super) fn refine(&self, coarse: &TriMesh, interior_edge_mask: &[bool]) -> Self {
        let edges = coarse.edges();
        let n0 = coarse.n_nodes() as u32;
        let idx: HashMap<(u32, u32), u32> = edges
            .iter()
            .enumerate()
            .map(|(i, e)| ((e[0], e[1]), i as u32))
            .collect();
        let conductors = self
            .conductors
            .iter()
            .map(|c| {
                let mut f = c.clone();
                f.extend(
                    edges
                        .iter()
                        .zip(interior_edge_mask)
                        .map(|(e, &free)| !free && c[e[0] as usize] && c[e[1] as usize]),
                );
                f
            })
            .collect();
        let paths = self
            .paths
            .iter()
            .map(|p| {
                let mut out = Vec::with_capacity(2 * p.len());
                for w in p.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    out.push(a);
                    out.push(n0 + idx[&(a.min(b), a.max(b))]);
                }
                out.extend(p.last());
                out
            })
            .collect();
        Self { conductors, paths }
    }
}

/// The line-quantity operators of one face level.
pub(super) struct LineGeom {
    mesh: TriMesh,
    eps_r: Vec<f64>,
    blocks: HybridBlocks,
    d: SparseColMat<usize, f64>,
    conductors: Vec<Vec<bool>>,
    paths: Vec<Vec<(usize, f64)>>,
    /// `true` on the p=2 layout ([`Self::new_p2`]): P2-Lagrange conductor
    /// masks and the localisation / lossy evaluations, which read the P1
    /// layout, are unavailable.
    p2: bool,
}

impl LineGeom {
    /// The operators of `level` on `mesh` with real per-triangle `eps_r`
    /// (`Re ε` on a lossy face; the lossy path applies the full complex
    /// `ε` itself). `None` if the blocks do not assemble.
    pub(super) fn new(mesh: &TriMesh, eps_r: &[f64], level: &LineLevel) -> Option<Self> {
        let blocks = assemble_hybrid_blocks(mesh, eps_r).ok()?;
        let idx: HashMap<(u32, u32), usize> = mesh
            .edges()
            .iter()
            .enumerate()
            .map(|(i, e)| ((e[0], e[1]), i))
            .collect();
        let paths = level
            .paths
            .iter()
            .map(|p| signed_path(p, &idx))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            mesh: mesh.clone(),
            eps_r: eps_r.to_vec(),
            d: discrete_gradient(mesh),
            blocks,
            conductors: level.conductors.clone(),
            paths,
            p2: false,
        })
    }

    /// [`Self::new`] on the **p=2** layout of `level` (issue #1908): the
    /// p=2 blocks and matched gradient, each conductor at its P2-Lagrange
    /// nodes ([`conductor_nodes_p2`]: its vertices and the midpoints of the
    /// PEC edges `!pec_edges` with both ends on it) and each voltage path as
    /// the Whitney DOFs of its mesh-edge steps — the line integrals of the
    /// p=2 field, exact on every mesh edge, so the refined level's path
    /// through the edge midpoints is read the same way. `None` if the blocks
    /// do not assemble or a path step is not a mesh edge.
    pub(super) fn new_p2(
        mesh: &TriMesh,
        eps_r: &[f64],
        level: &LineLevel,
        pec_edges: &[bool],
    ) -> Option<Self> {
        let blocks = assemble_hybrid_blocks_p2(mesh, eps_r).ok()?;
        let idx: HashMap<(u32, u32), usize> = mesh
            .edges()
            .iter()
            .enumerate()
            .map(|(i, e)| ((e[0], e[1]), i))
            .collect();
        let paths = level
            .paths
            .iter()
            .map(|p| signed_path_at(p, &idx, 2))
            .collect::<Option<Vec<_>>>()?;
        let conductors = level
            .conductors
            .iter()
            .map(|c| conductor_nodes_p2(mesh, c, pec_edges))
            .collect();
        Some(Self {
            mesh: mesh.clone(),
            eps_r: eps_r.to_vec(),
            d: discrete_gradient_p2(mesh),
            blocks,
            conductors,
            paths,
            p2: true,
        })
    }

    /// `true` when `m` lives on this level's lossless layout: at p=1 one
    /// `ẽ_t` coefficient per mesh edge and one `ẽ_z` coefficient per node;
    /// at p=2 the Nédélec-2 trace layout and the P2-Lagrange nodes. A mode
    /// of the other order would index past these operators.
    pub(super) fn fits(&self, m: &HybridPortMode) -> bool {
        if self.p2 {
            m.e_t.len() == n_dof_2d_nedelec2(&self.mesh)
                && m.e_z.len() == n_dof_2d_p2_lagrange(&self.mesh)
        } else {
            m.e_t.len() == self.mesh.edges().len() && m.e_z.len() == self.mesh.n_nodes()
        }
    }

    /// [`line_real`] on this level.
    pub(super) fn line(&self, m: &HybridPortMode, k0: f64) -> Option<HybridLineReport> {
        line_real(&self.blocks, &self.d, &self.conductors, &self.paths, m, k0)
    }

    /// [`line_complex`] on this level with per-triangle complex `eps`.
    ///
    /// # Panics
    ///
    /// Panics in debug builds on a p=2 level (the lossy path is p=1).
    pub(super) fn line_lossy(
        &self,
        m: &LossyHybridMode,
        k0: f64,
        eps: &[c64],
    ) -> Option<HybridComplexLineReport> {
        debug_assert!(!self.p2, "the lossy line evaluation reads the P1 layout");
        line_complex(
            &self.blocks,
            &self.d,
            &self.mesh,
            &self.conductors,
            &self.paths,
            m,
            k0,
            eps,
        )
    }

    /// The per-triangle shares of `m`'s line quantities on this level
    /// ([`TriangleLines`]), which add up to the quantities of [`Self::line`].
    /// `None` as there: without conductors or for `β² ≤ 0`; also `None` on a
    /// p=2 level (the shares are evaluated on the P1 layout).
    pub(super) fn triangle_lines(&self, m: &HybridPortMode, k0: f64) -> Option<TriangleLines> {
        if self.p2 || self.conductors.is_empty() || !m.is_propagating() {
            return None;
        }
        let beta = m.beta.re;
        let eta = crate::constants::ETA_0_OHM;
        let n_tris = self.mesh.n_tris();
        let mut w = sparse_matvec(self.d.as_ref(), &m.e_z);
        for (wi, &t) in w.iter_mut().zip(&m.e_t) {
            *wi += t;
        }
        let tri_edges = self.mesh.tri_edges();
        // How many triangles contain each edge: a path edge's line integral
        // belongs to the edge, so it is split equally among them.
        let mut containing: HashMap<u32, usize> = HashMap::with_capacity(m.e_t.len());
        for row in &tri_edges {
            for (e, _) in row {
                *containing.entry(*e).or_default() += 1;
            }
        }
        let mut out = TriangleLines {
            power: vec![0.0; n_tris],
            currents: vec![vec![0.0; n_tris]; self.conductors.len()],
            voltages: vec![vec![0.0; n_tris]; self.paths.len()],
        };
        let points = |tri: [u32; 3]| tri.map(|n| self.mesh.nodes[n as usize]);
        for (t, ((tri, row), &eps)) in self
            .mesh
            .tris
            .iter()
            .zip(&tri_edges)
            .zip(&self.eps_r)
            .enumerate()
        {
            let coords = points(*tri);
            let (_, m_loc, _) = tri_nedelec_local(&coords);
            let e_t = row.map(|(e, s)| f64::from(s) * m.e_t[e as usize]);
            let d = row.map(|(e, s)| f64::from(s) * w[e as usize]);
            out.power[t] = (0..3)
                .map(|i| (0..3).map(|j| e_t[i] * m_loc[i][j] * d[j]).sum::<f64>())
                .sum::<f64>()
                / (2.0 * k0 * eta * beta);

            // This triangle's share of the nodal Ampère sum, at its nodes.
            let (s_loc, t_loc, _) = tri_p1_local(&coords);
            let (_, gram, _, area) = tri_bary_grads(&coords);
            let q: [f64; 3] = std::array::from_fn(|k| {
                (0..3)
                    .map(|i| {
                        let (a, b) = TRI_LOCAL_EDGES[i];
                        let (e, s) = row[i];
                        f64::from(s) * (area / 3.0) * (gram[b][k] - gram[a][k]) * m.e_t[e as usize]
                    })
                    .chain((0..3).map(|p| {
                        (s_loc[k][p] - k0 * k0 * eps * t_loc[k][p]) * m.e_z[tri[p] as usize]
                    }))
                    .sum()
            });
            for (shares, mask) in out.currents.iter_mut().zip(&self.conductors) {
                shares[t] = -q
                    .iter()
                    .zip(tri)
                    .filter(|(_, k)| mask[**k as usize])
                    .map(|(x, _)| x)
                    .sum::<f64>()
                    / (k0 * eta);
            }
            for (shares, path) in out.voltages.iter_mut().zip(&self.paths) {
                shares[t] = row
                    .iter()
                    .filter_map(|(e, _)| {
                        path.iter()
                            .find(|(p, _)| *p == *e as usize)
                            .map(|&(_, sg)| sg * m.e_t[*e as usize] / containing[e] as f64)
                    })
                    .sum::<f64>()
                    / beta;
            }
        }
        Some(out)
    }
}

/// Per-triangle shares of a mode's line quantities on one face level
/// (module docs, *Localisation*): each adds up to the quantity of
/// [`line_real`].
#[derive(Debug, Clone, PartialEq)]
pub(super) struct TriangleLines {
    power: Vec<f64>,
    currents: Vec<Vec<f64>>,
    voltages: Vec<Vec<f64>>,
}

impl TriangleLines {
    /// Triangles of the level.
    fn n_tris(&self) -> usize {
        self.power.len()
    }

    /// The shares of the coarse triangles of a uniformly refined level: each
    /// `per` consecutive triangles (the children of one coarse triangle) are
    /// one share.
    fn folded(&self, per: usize) -> Self {
        let fold = |v: &[f64]| v.chunks(per).map(|c| c.iter().sum()).collect::<Vec<f64>>();
        Self {
            power: fold(&self.power),
            currents: self.currents.iter().map(|c| fold(c)).collect(),
            voltages: self.voltages.iter().map(|c| fold(c)).collect(),
        }
    }

    /// Per triangle, the share of `Q = Σ_c I_c²`: `Q_T = Σ_c I_{c,T} I_c`.
    fn current_squared(&self, currents: &[f64]) -> Vec<f64> {
        (0..self.n_tris())
            .map(|t| {
                self.currents
                    .iter()
                    .zip(currents)
                    .map(|(shares, &i)| shares[t] * i)
                    .sum()
            })
            .collect()
    }

    /// Per triangle, the share of `V² = Σ_c V_c²`: `V²_T = Σ_c V_{c,T} V_c`;
    /// `None` where a conductor has no voltage.
    fn voltage_squared(&self, voltages: &[Option<f64>]) -> Option<Vec<f64>> {
        (0..self.n_tris())
            .map(|t| {
                self.voltages
                    .iter()
                    .zip(voltages)
                    .map(|(shares, v)| Some(shares[t] * (*v)?))
                    .sum()
            })
            .collect()
    }

    /// The power density of the level ([`PowerDensity`]).
    fn density(&self) -> PowerDensity {
        let total = self.power.iter().sum();
        PowerDensity {
            share: self.power.iter().map(|p| p / total).collect(),
            total,
        }
    }
}

/// The power of one level over its triangles: the share `w_T = P_T / P` of
/// each triangle, which sums to one (module docs, *Localisation*).
struct PowerDensity {
    share: Vec<f64>,
    total: f64,
}

impl PowerDensity {
    /// A level's power `total` attributed to the triangles by the density:
    /// `total · w_T`.
    fn spread(&self, total: f64) -> Vec<f64> {
        self.share.iter().map(|&w| total * w).collect()
    }
}

/// A node path as signed edges (`+1` along the edge's `lo → hi`).
pub(super) fn signed_path(
    p: &[u32],
    idx: &HashMap<(u32, u32), usize>,
) -> Option<Vec<(usize, f64)>> {
    signed_path_at(p, idx, 1)
}

/// [`signed_path`] with the Whitney DOF of an edge at `stride · e` (the p=2
/// transverse layout puts it at `2e`): the line integral over the edge.
fn signed_path_at(
    p: &[u32],
    idx: &HashMap<(u32, u32), usize>,
    stride: usize,
) -> Option<Vec<(usize, f64)>> {
    p.windows(2)
        .map(|w| {
            let (a, b) = (w[0], w[1]);
            let e = *idx.get(&(a.min(b), a.max(b)))?;
            Some((stride * e, if a < b { 1.0 } else { -1.0 }))
        })
        .collect()
}

/// Unit round-off `u = 2⁻⁵³` of `f64` (Higham's `u`; `f64::EPSILON / 2`).
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// Higham's `γ_n = n·u / (1 − n·u)`: the relative error bound of a chain of
/// `n` floating-point roundings (`+∞` once `n·u ≥ 1`).
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * UNIT_ROUNDOFF;
    if nu >= 1.0 {
        f64::INFINITY
    } else {
        nu / (1.0 - nu)
    }
}

/// Per-conductor **round-off bound** of the discrete-Ampère sums
/// `q_c = Σ_{k∈c} (Gᵀẽ_t + Sẽ_z − k₀²T_εẽ_z)_k` (issue #953), from the
/// moduli of the mode's DOFs (`e_t_abs`, `e_z_abs`) and the displacement
/// term's per-node `(Σ |T_ε,kl|·|ẽ_z,l|, number of products)` (`t_abs`; the
/// lossy path assembles its complex `T_ε` per triangle, so the caller
/// supplies it).
///
/// `q_c` is a sum of `N_c` products (`N_c` = the stored entries of the
/// conductor's `G` columns and `S`, `T_ε` rows); `A_c` is the sum of the
/// products' moduli. However the sum is ordered, every product passes
/// through at most `N_c − 1` additions and `rounds` multiplicative
/// roundings, so the classic a-priori bound (Higham, *Accuracy and
/// Stability of Numerical Algorithms*, Thm 3.1 / eq. 3.5) is
/// `|fl(q_c) − q_c| ≤ γ_{N_c+rounds} · A_c`. On the real path `rounds = 3`
/// (the matrix entry, `k₀·k₀`, and `k₀²` times the `T_ε` row). On the lossy
/// path the `T_ε` term `ẽ_z·(ε·T_loc)` is a complex × complex product,
/// which costs `√2·γ₂` (Higham Lemma 3.5) instead of `γ₁`, so `rounds = 4`.
/// The bound always carries the `√2`; a real × complex product and a
/// complex addition round componentwise and need no more.
///
/// So a computed `|q_c|` at or below this bound is **indistinguishable from
/// zero** in floating point: the conductor carries no net current. It is
/// scale-free (it moves with the mode's normalization, `k₀` and the mesh
/// unit) and has no tuned constant. A conductor carrying a genuinely small
/// current (a mode near its cutoff) has `|q_c| / A_c` set by the physics,
/// many orders above `N_c·u`, and is not caught.
///
/// The bound covers the evaluation only, treating the mode and the blocks
/// as given. On the coax guide of #953 the TE₁₁ sums sit at 0.005–0.15 of
/// it and the TEM sum 12 orders above. A mode whose currents cancel only to
/// the eigensolver tolerance, not to round-off, would fall above the bound
/// and keep the numeric `Z_PI` and its accuracy warning, as before #953.
/// The test fails toward the old reporting, never toward hiding a line
/// impedance.
fn ampere_roundoff_bound(
    blocks: &HybridBlocks,
    t_abs: (&[f64], &[usize]),
    conductors: &[Vec<bool>],
    e_t_abs: &[f64],
    e_z_abs: &[f64],
    k0: f64,
    rounds: usize,
) -> Vec<f64> {
    // Per node: Σ|products| and the number of products.
    let (mut a, mut cnt) = abs_matvec(blocks.s.as_ref(), e_z_abs);
    let g = blocks.g.as_ref();
    let (cp, ri, v) = (g.col_ptr(), g.row_idx(), g.val());
    for k in 0..a.len() {
        for p in cp[k]..cp[k + 1] {
            a[k] += v[p].abs() * e_t_abs[ri[p]];
        }
        cnt[k] += cp[k + 1] - cp[k] + t_abs.1[k];
        a[k] += k0 * k0 * t_abs.0[k];
    }
    conductors
        .iter()
        .map(|c| {
            let (sum, terms) = (0..c.len())
                .filter(|&k| c[k])
                .fold((0.0, 0usize), |(s, t), k| (s + a[k], t + cnt[k]));
            std::f64::consts::SQRT_2 * gamma(terms + rounds) * sum
        })
        .collect()
}

/// `(|A|·x, products per row)` of a sparse matrix and a non-negative `x`.
fn abs_matvec(a: SparseColMatRef<'_, usize, f64>, x: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut y = vec![0.0; a.nrows()];
    let mut cnt = vec![0usize; a.nrows()];
    let (cp, ri, v) = (a.col_ptr(), a.row_idx(), a.val());
    for (j, &xj) in x.iter().enumerate() {
        for p in cp[j]..cp[j + 1] {
            y[ri[p]] += v[p].abs() * xj;
            cnt[ri[p]] += 1;
        }
    }
    (y, cnt)
}

/// `true` when **every** conductor's net current is at round-off
/// ([`ampere_roundoff_bound`]): the channel carries no net conductor current
/// (a TE / TM waveguide mode of the face, such as a coax TE₁₁), so a
/// current-based line impedance (`Z_PI`, `Z_VI`) is undefined. Tested per
/// conductor, not on `Σ I_c`: an odd mode of a coupled pair has opposite but
/// non-zero currents. `false` without conductors.
fn no_net_current(q_abs: &[f64], bound: &[f64]) -> bool {
    !q_abs.is_empty() && q_abs.iter().zip(bound).all(|(q, b)| q <= b)
}

/// Signed discrete-Ampère conductor currents of a real mode at `k0`:
/// `I_c = −(1/k₀η₀) Σ_{k∈c} (Gᵀẽ_t + Sẽ_z − k₀²T_εẽ_z)_k`.
pub(super) fn currents_real(
    blocks: &HybridBlocks,
    conductors: &[Vec<bool>],
    m: &HybridPortMode,
    k0: f64,
) -> Vec<f64> {
    if conductors.is_empty() {
        return Vec::new();
    }
    let g = blocks.g.as_ref();
    let (cp, ri, v) = (g.col_ptr(), g.row_idx(), g.val());
    let mut zrow = vec![0.0; g.ncols()];
    for (j, o) in zrow.iter_mut().enumerate() {
        for p in cp[j]..cp[j + 1] {
            *o += v[p] * m.e_t[ri[p]];
        }
    }
    let s_ez = sparse_matvec(blocks.s.as_ref(), &m.e_z);
    let t_ez = sparse_matvec(blocks.t_eps.as_ref(), &m.e_z);
    let eta = crate::constants::ETA_0_OHM;
    conductors
        .iter()
        .map(|c| {
            let q: f64 = (0..c.len())
                .filter(|&k| c[k])
                .map(|k| zrow[k] + s_ez[k] - k0 * k0 * t_ez[k])
                .sum();
            -q / (k0 * eta)
        })
        .collect()
}

/// [`HybridLineReport`] of a propagating real mode (`None` without
/// conductors or for `β² ≤ 0`).
pub(crate) fn line_real(
    blocks: &HybridBlocks,
    d: &SparseColMat<usize, f64>,
    conductors: &[Vec<bool>],
    paths: &[Vec<(usize, f64)>],
    m: &HybridPortMode,
    k0: f64,
) -> Option<HybridLineReport> {
    if conductors.is_empty() || !m.is_propagating() {
        return None;
    }
    let beta = m.beta.re;
    let eta = crate::constants::ETA_0_OHM;
    let mut w = sparse_matvec(d.as_ref(), &m.e_z);
    for (wi, ti) in w.iter_mut().zip(&m.e_t) {
        *wi += ti;
    }
    let m1w = sparse_matvec(blocks.m1.as_ref(), &w);
    let xbx: f64 = m.e_t.iter().zip(&m1w).map(|(a, b)| a * b).sum();
    let power = xbx / (2.0 * k0 * eta * beta);
    let currents = currents_real(blocks, conductors, m, k0);
    let voltages: Vec<Option<f64>> = paths
        .iter()
        .map(|p| {
            (!p.is_empty()).then(|| p.iter().map(|&(e, sg)| sg * m.e_t[e]).sum::<f64>() / beta)
        })
        .collect();
    let e_t_abs: Vec<f64> = m.e_t.iter().map(|x| x.abs()).collect();
    let e_z_abs: Vec<f64> = m.e_z.iter().map(|x| x.abs()).collect();
    let (t_a, t_n) = abs_matvec(blocks.t_eps.as_ref(), &e_z_abs);
    let bound = ampere_roundoff_bound(blocks, (&t_a, &t_n), conductors, &e_t_abs, &e_z_abs, k0, 3);
    let q_abs: Vec<f64> = currents.iter().map(|i| i.abs() * (k0 * eta)).collect();
    let no_net_current = no_net_current(&q_abs, &bound);
    let i2: f64 = currents.iter().map(|i| i * i).sum();
    let z_pi = 2.0 * power / i2;
    let v2: Option<f64> = voltages.iter().map(|v| v.map(|v| v * v)).sum();
    let z_pv = v2.map(|v2| v2 / (2.0 * power));
    Some(HybridLineReport {
        power,
        currents,
        voltages,
        z_pi,
        z_pv,
        z_vi: z_pv.map(|z| (z * z_pi).sqrt()),
        no_net_current,
    })
}

/// [`HybridComplexLineReport`] of a propagating lossy mode on per-triangle
/// complex `eps` at `k0` (`None` without conductors or for `Re β² ≤ 0`).
/// The displacement term of the currents uses the full complex `T_ε` of
/// `eps` (so a dispersive face's `Re ε(ω)` is honoured).
#[allow(clippy::too_many_arguments)]
pub(crate) fn line_complex(
    blocks: &HybridBlocks,
    d: &SparseColMat<usize, f64>,
    mesh: &TriMesh,
    conductors: &[Vec<bool>],
    paths: &[Vec<(usize, f64)>],
    m: &LossyHybridMode,
    k0: f64,
    eps: &[c64],
) -> Option<HybridComplexLineReport> {
    if conductors.is_empty() || !m.is_propagating() {
        return None;
    }
    let eta = crate::constants::ETA_0_OHM;
    // q = Gᵀẽ_t + Sẽ_z − k₀² T_ε ẽ_z (complex), I = −q/(k₀η₀).
    let g = blocks.g.as_ref();
    let (cp, ri, v) = (g.col_ptr(), g.row_idx(), g.val());
    let mut q = vec![ZERO; g.ncols()];
    for (j, o) in q.iter_mut().enumerate() {
        for p in cp[j]..cp[j + 1] {
            *o += m.e_t[ri[p]] * v[p];
        }
    }
    let mut s_ez = vec![ZERO; q.len()];
    rmatvec(blocks.s.as_ref(), &m.e_z, &mut s_ez);
    let mut t_ez = vec![ZERO; q.len()];
    // Its round-off scale (`|ε|·|T_loc|·|ẽ_z|` per node, and the count).
    let mut t_a = vec![0.0; q.len()];
    let mut t_n = vec![0usize; q.len()];
    for (tri, e) in mesh.tris.iter().zip(eps) {
        let coords = tri.map(|n| mesh.nodes[n as usize]);
        let (_s, t_loc, _) = tri_p1_local(&coords);
        for p in 0..3 {
            for r in 0..3 {
                let ez = m.e_z[tri[r] as usize];
                t_ez[tri[p] as usize] += ez * (*e * t_loc[p][r]);
                t_a[tri[p] as usize] += e.norm() * t_loc[p][r].abs() * ez.norm();
                t_n[tri[p] as usize] += 1;
            }
        }
    }
    for ((o, s), t) in q.iter_mut().zip(&s_ez).zip(&t_ez) {
        *o += *s - *t * (k0 * k0);
    }
    let currents: Vec<c64> = conductors
        .iter()
        .map(|c| {
            let s = (0..c.len())
                .filter(|&k| c[k])
                .fold(ZERO, |acc, k| acc + q[k]);
            -s / (k0 * eta)
        })
        .collect();
    let w = lossy_pairing_vector(d, m);
    let mut m1w = vec![ZERO; w.len()];
    rmatvec(blocks.m1.as_ref(), &w, &mut m1w);
    let xbx = dot_u(&m.e_t, &m1w);
    let power = xbx / (c64::new(2.0 * k0 * eta, 0.0) * m.beta);
    let voltages: Vec<Option<c64>> = paths
        .iter()
        .map(|p| {
            (!p.is_empty())
                .then(|| p.iter().fold(ZERO, |acc, &(e, sg)| acc + m.e_t[e] * sg) / m.beta)
        })
        .collect();
    let e_t_abs: Vec<f64> = m.e_t.iter().map(|x| x.norm()).collect();
    let e_z_abs: Vec<f64> = m.e_z.iter().map(|x| x.norm()).collect();
    let bound = ampere_roundoff_bound(blocks, (&t_a, &t_n), conductors, &e_t_abs, &e_z_abs, k0, 4);
    let q_abs: Vec<f64> = currents.iter().map(|i| i.norm() * (k0 * eta)).collect();
    let no_net_current = no_net_current(&q_abs, &bound);
    let i2: c64 = currents.iter().map(|i| i * i).sum();
    let z_pi = c64::new(2.0, 0.0) * power / i2;
    let v2: Option<c64> = voltages.iter().map(|v| v.map(|v| v * v)).sum();
    let z_pv = v2.map(|v2| v2 / (c64::new(2.0, 0.0) * power));
    Some(HybridComplexLineReport {
        power,
        currents,
        voltages,
        z_pi,
        z_pv,
        z_vi: z_pv.map(|z| (z * z_pi).sqrt()),
        no_net_current,
    })
}

/// The impedance estimate of one channel at one frequency.
pub(super) enum ZOutcome {
    /// No line impedance (no conductor, not propagating, or no net
    /// conductor current, #953).
    NotApplicable,
    /// The estimate.
    Estimate(ImpedanceAccuracy),
    /// The channel has a line impedance but no estimate, and why.
    Unavailable(String),
}

impl ZOutcome {
    /// The estimate, if any.
    pub(super) fn accuracy(&self) -> Option<ImpedanceAccuracy> {
        match self {
            Self::Estimate(a) => Some(*a),
            _ => None,
        }
    }
}

/// The outcome of every channel when its refined (`h/2`) solve failed (`why`):
/// [`ZOutcome::Unavailable`] for a channel with a coarse line impedance
/// (`coarse_z[c]` is `Some`), [`ZOutcome::NotApplicable`] for the rest.
pub(super) fn unavailable_z(coarse_z: &[Option<LineZ>], why: &str) -> Vec<ZOutcome> {
    coarse_z
        .iter()
        .map(|l| {
            l.as_ref().map_or(ZOutcome::NotApplicable, |_| {
                ZOutcome::Unavailable(why.to_string())
            })
        })
        .collect()
}

/// The [`ZOutcome`] of every channel of one frequency from its coarse line
/// impedances `coarse_z[c]` (`None`: no line impedance — no conductor, not
/// propagating, or no net conductor current, #953), its degenerate
/// `cluster_sizes[c]`, its refined (`h/2`) counterpart `matched[c]`, the `h/2`
/// line operators `z_h2` (`None`: they failed to assemble), the observed
/// impedance rates `z_rates`, and `refined_line(g2, j)`: the refined line
/// impedances of counterpart `j` on `g2` (`None`: it is not propagating).
pub(super) fn channel_z_outcomes(
    coarse_z: &[Option<LineZ>],
    cluster_sizes: &[usize],
    matched: &[Option<(usize, f64)>],
    z_h2: Option<&LineGeom>,
    z_rates: Option<&[[Option<f64>; 3]]>,
    mut refined_line: impl FnMut(&LineGeom, usize) -> Option<LineZ>,
) -> Vec<ZOutcome> {
    coarse_z
        .iter()
        .enumerate()
        .map(|(c, l1)| {
            let Some(l1) = l1 else {
                return ZOutcome::NotApplicable;
            };
            let Some(g2) = z_h2 else {
                return ZOutcome::Unavailable(
                    "the refined (h/2) line operators did not assemble".into(),
                );
            };
            if cluster_sizes[c] > 1 {
                return ZOutcome::Unavailable(format!(
                    "the channel is one of an exactly degenerate cluster of {} modes, whose \
                     refined counterpart is not unique",
                    cluster_sizes[c]
                ));
            }
            let Some((j, _)) = matched[c] else {
                return ZOutcome::Unavailable("no refined (h/2) counterpart matched".into());
            };
            let Some(l2) = refined_line(g2, j) else {
                return ZOutcome::Unavailable(
                    "the refined (h/2) counterpart is not propagating".into(),
                );
            };
            let rates = z_rates.map_or([None; 3], |r| r[c]);
            match impedance_accuracy(l1, &l2, &rates) {
                Some(a) => ZOutcome::Estimate(a),
                None => ZOutcome::Unavailable("a refined line impedance is not finite".into()),
            }
        })
        .collect()
}

/// The error of one line impedance of a matched mode pair, and where it
/// lives on the coarse face ([`impedance_local_indicator`]; module docs,
/// *Localisation*).
#[derive(Debug, Clone, PartialEq)]
pub struct ImpedanceLocalisation {
    /// The estimate that is localised.
    pub estimate: ImpedanceEstimate,
    /// Per coarse triangle `T`, the share `η_T = |g_T| / |Z_{h/2}|` of the
    /// impedance's change `Z_h − Z_{h/2} = Σ_T g_T`: the signed contributions
    /// in magnitude, relative to the refined impedance. `Σ_T η_T` bounds
    /// [`ImpedanceEstimate::rel_change`] from above.
    pub eta_t: Vec<f64>,
}

impl ImpedanceLocalisation {
    /// From the line evaluation (`l`) and the per-triangle shares (`t`) of
    /// the pair on the coarse (`h`) and refined (`r`) level, with the
    /// estimate at `rate` ([`ImpedanceEstimate`]). `None` when either mode
    /// carries no net conductor current (#953), when `which` needs a voltage
    /// a conductor of either level lacks, when the refined impedance or a
    /// denominator is not a finite positive number, or when the coarse
    /// impedance is not finite and non-negative. A coarse impedance of
    /// exactly zero is kept, as [`impedance_accuracy`] keeps it.
    fn new(
        which: LineImpedance,
        coarse: (&HybridLineReport, &TriangleLines),
        refined: (&HybridLineReport, &TriangleLines),
        rate: Option<f64>,
    ) -> Option<Self> {
        let ((l_h, t_h), (l_r, t_r)) = (coarse, refined);
        if l_h.no_net_current || l_r.no_net_current || t_h.n_tris() != t_r.n_tris() {
            return None;
        }
        let density = t_r.density();
        let r_h = ratio(which, l_h, t_h, &density)?;
        let r_r = ratio(which, l_r, t_r, &density)?;
        let (z_h, z_r) = (r_h.z, r_r.z);
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !(z_h.is_finite() && z_h >= 0.0)
            || ![z_r, r_h.d, r_r.d, density.total].into_iter().all(positive)
        {
            return None;
        }
        let eta_t = contributions(&r_h, &r_r, which)
            .into_iter()
            .map(|g| g.abs() / z_r)
            .collect();
        Some(Self {
            estimate: ImpedanceEstimate::new(c64::new(z_h, 0.0), c64::new(z_r, 0.0), rate),
            eta_t,
        })
    }
}

/// Per triangle, the signed share `g_T` of `Z_h − Z_{h/2}` (module docs,
/// *Localisation*) of `which`, from the two levels' ratios.
fn contributions(r_h: &Ratio, r_r: &Ratio, which: LineImpedance) -> Vec<f64> {
    let scale = match which {
        LineImpedance::VoltageCurrent => r_h.z + r_r.z,
        _ => 1.0,
    };
    (0..r_h.n_t.len())
        .map(|t| {
            (r_r.d * (r_h.n_t[t] - r_r.n_t[t]) - r_r.n * (r_h.d_t[t] - r_r.d_t[t]))
                / (r_h.d * r_r.d)
                / scale
        })
        .collect()
}

/// One impedance on one level as the ratio `Z = n/d` of two per-triangle
/// sums: the totals, the shares `n_T`, `d_T`, and `Z`.
struct Ratio {
    n: f64,
    d: f64,
    n_t: Vec<f64>,
    d_t: Vec<f64>,
    z: f64,
}

/// [`Ratio`] of `which` from the level's line report and shares, the power
/// spread over the triangles by the refined `density` (module docs); `None`
/// when `which` needs a voltage a conductor lacks.
fn ratio(
    which: LineImpedance,
    l: &HybridLineReport,
    t: &TriangleLines,
    density: &PowerDensity,
) -> Option<Ratio> {
    let power = |total: f64| density.spread(total);
    let current = t.current_squared(&l.currents);
    let q: f64 = l.currents.iter().map(|i| i * i).sum();
    let voltage = || {
        Some((
            l.voltages
                .iter()
                .map(|v| v.map(|v| v * v))
                .sum::<Option<f64>>()?,
            t.voltage_squared(&l.voltages)?,
        ))
    };
    let (n, d, n_t, d_t, z) = match which {
        LineImpedance::PowerCurrent => (2.0 * l.power, q, power(2.0 * l.power), current, l.z_pi),
        LineImpedance::PowerVoltage => {
            let (v2, v2_t) = voltage()?;
            (v2, 2.0 * l.power, v2_t, power(2.0 * l.power), l.z_pv?)
        }
        LineImpedance::VoltageCurrent => {
            let (v2, v2_t) = voltage()?;
            (v2, q, v2_t, current, l.z_vi?)
        }
    };
    Some(Ratio { n, d, n_t, d_t, z })
}

/// Where the error of `which` lives on the coarse face: the localisation of
/// the line impedance of a **matched** mode pair (module docs,
/// *Localisation*).
///
/// `coarse` is the face's own mode and `refined` its counterpart on
/// `refinement` ([`match_refined_modes`]), both at `k₀`; the line operators
/// of the two levels are built as the sweep builds them. `rate` is the
/// Richardson rate of the estimate ([`ImpedanceEstimate`]; `None`: the
/// conservative singular rate).
///
/// Returns `None` when the pair has no localisable impedance: a level's line
/// operators do not assemble (or a voltage path leaves its mesh), a mode is
/// not propagating, the face has no conductor, a mode carries no net
/// conductor current (#953), or `which` needs a voltage path a conductor of
/// either level does not have, or either mode is not on the lossless **P1**
/// layout of the face (a [`solve_hybrid_port_modes_p2`] mode has more edge
/// and node coefficients than the P1 line operators index).
///
/// [`solve_hybrid_port_modes_p2`]: crate::analytic::port_modes::solve_hybrid_port_modes_p2
/// [`match_refined_modes`]: crate::analytic::port_mode_accuracy::match_refined_modes
pub fn impedance_local_indicator(
    which: LineImpedance,
    rate: Option<f64>,
    face: &HybridPortFace,
    coarse: &HybridPortMode,
    refinement: &UniformRefinement,
    refined: &HybridPortMode,
    k0: f64,
) -> Option<ImpedanceLocalisation> {
    let mesh = &face.projection.tri_mesh;
    let level = LineLevel::of_face(face);
    let g_h = LineGeom::new(mesh, &face.eps_r, &level)?;
    let g_r = LineGeom::new(
        &refinement.mesh,
        &refinement.eps_r,
        &level.refine(mesh, &face.interior_edge_mask),
    )?;
    impedance_indicator(which, rate, (&g_h, coarse), (&g_r, refined), k0)
}

/// [`impedance_local_indicator`] on line operators the caller already holds:
/// the sweep's own `h/2` operators need not be assembled a second time.
pub(super) fn impedance_indicator(
    which: LineImpedance,
    rate: Option<f64>,
    coarse: (&LineGeom, &HybridPortMode),
    refined: (&LineGeom, &HybridPortMode),
    k0: f64,
) -> Option<ImpedanceLocalisation> {
    let ((g_h, m_h), (g_r, m_r)) = (coarse, refined);
    if !g_h.fits(m_h) || !g_r.fits(m_r) {
        return None;
    }
    let l_h = g_h.line(m_h, k0)?;
    let l_r = g_r.line(m_r, k0)?;
    let t_h = g_h.triangle_lines(m_h, k0)?;
    let t_r = g_r.triangle_lines(m_r, k0)?.folded(4);
    ImpedanceLocalisation::new(which, (&l_h, &t_h), (&l_r, &t_r), rate)
}

/// Pending impedance warnings of one port over a sweep: the worst
/// above-threshold estimate, the first unavailable one and the first
/// no-net-current one (#953) per channel.
pub(super) struct ZWarnings {
    above: Vec<Option<PortWarningKind>>,
    unavailable: Vec<Option<PortWarningKind>>,
    no_current: Vec<Option<PortWarningKind>>,
}

impl ZWarnings {
    pub(super) fn new(k: usize) -> Self {
        Self {
            above: vec![None; k],
            unavailable: vec![None; k],
            no_current: vec![None; k],
        }
    }

    /// Record that channel `c`'s line at `omega` carries no net conductor
    /// current ([`HybridLineReport::no_net_current`]; issue #953), with or
    /// without the accuracy estimate: the first frequency is kept.
    pub(super) fn record_no_current(&mut self, c: usize, omega: f64) {
        if self.no_current[c].is_none() {
            self.no_current[c] = Some(PortWarningKind::NoNetConductorCurrent { channel: c, omega });
        }
    }

    /// Record channel `c`'s outcome at `omega` (`h`, `h_min`: the face's
    /// largest and smallest edge).
    pub(super) fn record(
        &mut self,
        c: usize,
        omega: f64,
        outcome: &ZOutcome,
        acc: &PortAccuracyOpts,
        h: f64,
        h_min: f64,
    ) {
        match outcome {
            ZOutcome::NotApplicable => {}
            ZOutcome::Unavailable(reason) => {
                if self.unavailable[c].is_none() {
                    self.unavailable[c] = Some(PortWarningKind::ImpedanceAccuracyUnavailable {
                        channel: c,
                        omega,
                        reason: reason.clone(),
                    });
                }
            }
            ZOutcome::Estimate(a) => {
                let Some(thr) = acc.impedance_threshold else {
                    return;
                };
                let Some(e) = a.get(acc.impedance) else {
                    if self.unavailable[c].is_none() {
                        self.unavailable[c] = Some(PortWarningKind::ImpedanceAccuracyUnavailable {
                            channel: c,
                            omega,
                            reason: format!("{} needs a voltage path", acc.impedance.label()),
                        });
                    }
                    return;
                };
                if e.estimate <= thr {
                    return;
                }
                let worse = match &self.above[c] {
                    Some(PortWarningKind::ImpedanceAccuracyAboveThreshold { estimate, .. }) => {
                        e.estimate > *estimate
                    }
                    _ => true,
                };
                if worse {
                    let f = e.refine_factor(thr);
                    self.above[c] = Some(PortWarningKind::ImpedanceAccuracyAboveThreshold {
                        channel: c,
                        omega,
                        impedance: acc.impedance,
                        z: e.z,
                        estimate: e.estimate,
                        threshold: thr,
                        rate: e.rate,
                        rate_observed: e.rate_observed,
                        refine_factor: f,
                        h,
                        h_required: h / f,
                        h_min,
                        h_min_required: h_min / f,
                    });
                }
            }
        }
    }

    /// The port's impedance warnings.
    pub(super) fn into_warnings(self, p_idx: usize) -> Vec<PortWarning> {
        let mut out = Vec::new();
        for kind in self.above.into_iter().flatten() {
            let PortWarningKind::ImpedanceAccuracyAboveThreshold {
                channel,
                omega,
                impedance,
                z,
                estimate,
                threshold,
                rate,
                rate_observed,
                refine_factor,
                h,
                h_required,
                h_min,
                h_min_required,
            } = &kind
            else {
                unreachable!()
            };
            let z_s = if z.im == 0.0 {
                format!("{:.3} Ω", z.re)
            } else {
                format!("{:.3}{:+.3}j Ω", z.re, z.im)
            };
            let rate_s = if *rate_observed {
                format!("observed convergence rate p = {rate:.2}")
            } else {
                format!("conservative singular rate p = {rate:.2} (rate not observed)")
            };
            out.push(PortWarning {
                port: p_idx,
                message: format!(
                    "hybrid wave port {p_idx} channel {channel}: estimated {} error {:.2} % at \
                     ω = {omega} exceeds {:.2} % ({} = {z_s}; {rate_s}). Line impedances \
                     converge slowly (the conductor-edge field is singular): refine the port \
                     face about {refine_factor:.1}×, grading toward the conductor edges — edge \
                     cells ≤ {h_min_required:.4e} (now {h_min:.4e}), largest cells ≤ \
                     {h_required:.4e} (now {h:.4e}). This estimate covers discretization only: \
                     a shielded line's impedance also depends on the shield box, which no \
                     refinement changes",
                    impedance.label(),
                    100.0 * estimate,
                    100.0 * threshold,
                    impedance.label(),
                ),
                kind,
            });
        }
        for kind in self.unavailable.into_iter().flatten() {
            let PortWarningKind::ImpedanceAccuracyUnavailable {
                channel,
                omega,
                reason,
            } = &kind
            else {
                unreachable!()
            };
            out.push(PortWarning {
                port: p_idx,
                message: format!(
                    "hybrid wave port {p_idx} channel {channel}: line-impedance accuracy \
                     estimate unavailable at ω = {omega} ({reason}); the line impedance is \
                     reported without an error estimate"
                ),
                kind,
            });
        }
        for kind in self.no_current.into_iter().flatten() {
            let PortWarningKind::NoNetConductorCurrent { channel, omega } = &kind else {
                unreachable!()
            };
            out.push(PortWarning {
                port: p_idx,
                message: format!(
                    "hybrid wave port {p_idx} channel {channel}: the mode carries no net \
                     conductor current (from ω = {omega}: every conductor's current cancels to \
                     floating-point round-off) — a TE/TM waveguide mode of the port face, not a \
                     line mode — so Z_PI and Z_VI are undefined and no line impedance or \
                     line-impedance accuracy is reported for it. This is not a mesh problem; \
                     its modal S is still valid"
                ),
                kind,
            });
        }
        out
    }
}

/// Smallest edge length of a 2-D mesh (the conductor-edge cell size of a
/// graded face).
pub(super) fn min_edge(mesh: &TriMesh) -> f64 {
    mesh.edges()
        .iter()
        .map(|e| {
            let (p, q) = (mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]);
            (q[0] - p[0]).hypot(q[1] - p[1])
        })
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_uses_the_rate_and_falls_back_to_the_singular_rate() {
        let z = c64::new(46.0, 0.0);
        let z2 = c64::new(48.0, 0.0);
        let e = ImpedanceEstimate::new(z, z2, None);
        assert!(!e.rate_observed);
        assert_eq!(e.rate, SINGULAR_IMPEDANCE_RATE);
        // p = 1: twice the h → h/2 change.
        assert!((e.estimate - 2.0 * 2.0 / 48.0).abs() < 1e-14);
        let e2 = ImpedanceEstimate::new(z, z2, Some(2.0));
        assert!((e2.estimate - (2.0 / 48.0) / 0.75).abs() < 1e-14);
        // Refine factor: (est/τ)^{1/p}.
        assert!((e.refine_factor(e.estimate / 4.0) - 4.0).abs() < 1e-12);
        assert_eq!(e.refine_factor(1.0), 1.0);
    }

    #[test]
    fn gamma_is_the_higham_bound_and_saturates() {
        assert_eq!(gamma(0), 0.0);
        let u = f64::EPSILON / 2.0;
        assert!((gamma(100) / (100.0 * u) - 1.0).abs() < 1e-12);
        assert_eq!(gamma(usize::MAX), f64::INFINITY);
    }

    /// #953: the channel has no net current only when **every** conductor
    /// is at or below its round-off bound; an odd coupled pair (opposite,
    /// non-zero currents, which cancel in `Σ I`) and a pair with one
    /// carrying conductor are kept; no conductors is never flagged.
    #[test]
    fn no_net_current_needs_every_conductor_at_round_off() {
        assert!(no_net_current(&[1e-14], &[1e-13]));
        assert!(no_net_current(&[1e-14, 0.0], &[1e-13, 1e-13]));
        assert!(!no_net_current(&[6.0], &[1e-12]));
        assert!(!no_net_current(&[1.0, 1.0], &[1e-13, 1e-13]));
        assert!(!no_net_current(&[1e-14, 1e-3], &[1e-13, 1e-13]));
        assert!(!no_net_current(&[], &[]));
    }

    #[test]
    fn observed_rate_is_clamped_and_round_off_is_unobserved() {
        let r = |a: f64, b: f64, c: f64| {
            observed_impedance_rate(c64::new(a, 0.0), c64::new(b, 0.0), c64::new(c, 0.0))
        };
        // Differences 2, 1: rate 1.
        assert!((r(46.0, 48.0, 49.0).unwrap() - 1.0).abs() < 1e-12);
        // Differences 2, 0.01: clamped to 2.
        assert_eq!(r(46.0, 48.0, 48.01), Some(MAX_IMPEDANCE_RATE));
        // Diverging: clamped to 0.5.
        assert_eq!(r(46.0, 48.0, 52.0), Some(MIN_IMPEDANCE_RATE));
        assert_eq!(r(48.0, 48.0, 49.0), None);
    }

    /// #953: a channel without a line impedance is never unavailable, and a
    /// failed refined solve leaves every other channel without an estimate.
    #[test]
    fn unavailable_z_needs_a_line_impedance() {
        let line = [Some(c64::new(46.0, 0.0)), None, None];
        let out = unavailable_z(&[Some(line), None], "the refined (h/2) solve failed");
        assert!(matches!(
            &out[0],
            ZOutcome::Unavailable(reason) if reason == "the refined (h/2) solve failed"
        ));
        assert!(matches!(out[1], ZOutcome::NotApplicable));
    }

    /// Every way an estimate is ruled out, in the order
    /// [`channel_z_outcomes`] rules them out, then the estimate itself with
    /// the counterpart's index and the observed rate passed through.
    #[test]
    fn channel_z_outcomes_rule_out_in_order() {
        let mesh = TriMesh {
            nodes: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            tris: vec![[0, 1, 2]],
        };
        let geom = LineGeom::new(
            &mesh,
            &[1.0],
            &LineLevel {
                conductors: Vec::new(),
                paths: Vec::new(),
            },
        )
        .unwrap();
        let line = |re: f64| Some([Some(c64::new(re, 0.0)), None, None]);
        let matched = Some((0, 0.9));

        let outcome = |coarse, cluster, matched, z_h2, refined| {
            channel_z_outcomes(&[coarse], &[cluster], &[matched], z_h2, None, |_, _| {
                refined
            })
            .pop()
            .unwrap()
        };
        let refined = line(48.0);
        assert!(matches!(
            outcome(None, 1, matched, Some(&geom), refined),
            ZOutcome::NotApplicable
        ));
        assert!(matches!(
            outcome(line(46.0), 1, matched, None, refined),
            ZOutcome::Unavailable(r) if r == "the refined (h/2) line operators did not assemble"
        ));
        assert!(matches!(
            outcome(line(46.0), 2, matched, Some(&geom), refined),
            ZOutcome::Unavailable(r) if r
                == "the channel is one of an exactly degenerate cluster of 2 modes, whose \
                    refined counterpart is not unique"
        ));
        assert!(matches!(
            outcome(line(46.0), 1, None, Some(&geom), refined),
            ZOutcome::Unavailable(r) if r == "no refined (h/2) counterpart matched"
        ));
        assert!(matches!(
            outcome(line(46.0), 1, matched, Some(&geom), None),
            ZOutcome::Unavailable(r) if r == "the refined (h/2) counterpart is not propagating"
        ));
        assert!(matches!(
            outcome(line(46.0), 1, matched, Some(&geom), line(f64::NAN)),
            ZOutcome::Unavailable(r) if r == "a refined line impedance is not finite"
        ));

        // Only counterpart 3 has a refined line: its index must arrive.
        let outcomes = channel_z_outcomes(
            &[line(46.0)],
            &[1],
            &[Some((3, 0.9))],
            Some(&geom),
            Some(&[[Some(1.5); 3]]),
            |_, j| (j == 3).then(|| line(48.0).unwrap()),
        );
        // p = 1.5: est = (2/48) / (1 − 2^-1.5).
        let want = (2.0 / 48.0) / (1.0 - 2f64.powf(-1.5));
        assert!(matches!(
            &outcomes[0],
            ZOutcome::Estimate(ImpedanceAccuracy {
                z_pi: ImpedanceEstimate { rate, rate_observed: true, estimate, .. },
                ..
            }) if *rate == 1.5 && (*estimate - want).abs() < 1e-12
        ));
    }

    /// A line report over two conductors from its quantities, the way
    /// [`line_real`] derives the impedances.
    fn line(power: f64, currents: [f64; 2], voltages: Option<[f64; 2]>) -> HybridLineReport {
        let v2 = voltages.map(|v| v.iter().map(|x| x * x).sum::<f64>());
        let z_pi = 2.0 * power / currents.iter().map(|i| i * i).sum::<f64>();
        let z_pv = v2.map(|v2| v2 / (2.0 * power));
        HybridLineReport {
            power,
            currents: currents.to_vec(),
            voltages: voltages.map_or_else(
                || vec![None, None],
                |v| v.iter().map(|&x| Some(x)).collect(),
            ),
            z_pi,
            z_pv,
            z_vi: z_pv.map(|z| (z * z_pi).sqrt()),
            no_net_current: false,
        }
    }

    /// Per-triangle shares of two triangles that add up to the given
    /// quantities.
    fn shares(
        power: [f64; 2],
        currents: [[f64; 2]; 2],
        voltages: Option<[[f64; 2]; 2]>,
    ) -> TriangleLines {
        TriangleLines {
            power: power.to_vec(),
            currents: currents.iter().map(|c| c.to_vec()).collect(),
            voltages: voltages
                .unwrap_or([[0.0; 2]; 2])
                .iter()
                .map(|c| c.to_vec())
                .collect(),
        }
    }

    /// The signed contributions of every impedance add up to its change
    /// between the two levels, and their magnitudes bound the measured
    /// relative change from above. A mode with no net conductor current has
    /// no localisation, and neither has a voltage-based impedance without a
    /// voltage.
    #[test]
    fn localisation_adds_up_to_the_impedance_change() {
        let l_h = line(2.0, [3.0, 1.5], Some([4.0, 2.0]));
        let l_r = line(2.1, [3.1, 1.4], Some([4.2, 1.9]));
        let t_h = shares(
            [1.2, 0.8],
            [[1.0, 2.0], [0.5, 1.0]],
            Some([[1.5, 2.5], [0.7, 1.3]]),
        );
        let t_r = shares(
            [1.3, 0.8],
            [[1.1, 2.0], [0.6, 0.8]],
            Some([[1.6, 2.6], [0.6, 1.3]]),
        );
        for which in [
            LineImpedance::PowerCurrent,
            LineImpedance::PowerVoltage,
            LineImpedance::VoltageCurrent,
        ] {
            let loc = ImpedanceLocalisation::new(which, (&l_h, &t_h), (&l_r, &t_r), None)
                .expect("every quantity is present");
            let (z_h, z_r) = (loc.estimate.z.re, loc.estimate.z_refined.re);
            let density = t_r.density();
            let (r_h, r_r) = (
                ratio(which, &l_h, &t_h, &density).unwrap(),
                ratio(which, &l_r, &t_r, &density).unwrap(),
            );
            let change: f64 = contributions(&r_h, &r_r, which).into_iter().sum();
            assert!(
                (change - (z_h - z_r)).abs() <= 1e-12 * z_r.abs(),
                "{which:?}: Σ g_T = {change} vs Z_h − Z_r = {}",
                z_h - z_r
            );
            let total: f64 = loc.eta_t.iter().sum();
            assert!(
                total >= loc.estimate.rel_change * (1.0 - 1e-12),
                "{which:?}"
            );
            assert_eq!(loc.eta_t.len(), 2);
        }

        let mut no_current = l_h.clone();
        no_current.no_net_current = true;
        assert!(
            ImpedanceLocalisation::new(
                LineImpedance::PowerCurrent,
                (&no_current, &t_h),
                (&l_r, &t_r),
                None
            )
            .is_none()
        );

        let (l_h, l_r) = (line(2.0, [3.0, 1.5], None), line(2.1, [3.1, 1.4], None));
        let (t_h, t_r) = (
            shares([1.2, 0.8], [[1.0, 2.0], [0.5, 1.0]], None),
            shares([1.3, 0.8], [[1.1, 2.0], [0.6, 0.8]], None),
        );
        assert!(
            ImpedanceLocalisation::new(
                LineImpedance::PowerCurrent,
                (&l_h, &t_h),
                (&l_r, &t_r),
                None
            )
            .is_some()
        );
        for which in [LineImpedance::PowerVoltage, LineImpedance::VoltageCurrent] {
            assert!(
                ImpedanceLocalisation::new(which, (&l_h, &t_h), (&l_r, &t_r), None).is_none(),
                "{which:?}"
            );
        }
    }
}
