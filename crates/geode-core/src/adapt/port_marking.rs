//! **Port-accuracy-driven marking** of the tets behind wave / hybrid port
//! faces (Epic #835 Phase 5, issue #1898).
//!
//! Phase 2 refines port faces compatibly (tags kept, planar faces planar),
//! but the volume estimator of [`super::driver`] does not see a port face,
//! so before Phase 5 a port whose accuracy estimate was too coarse only
//! raised the "refine port face to h ≤ …" warning. Phase 5 makes the
//! estimate **drive** the refinement instead. This module is the marking
//! step for the lossless hybrid port face, built from four pieces that
//! already exist:
//!
//! 1. **Whether.** Per propagating mode, the relative `β` estimate of the
//!    `h/2` re-solve ([`ModeAccuracy`]) decides: above the port's configured
//!    threshold the face is marked, at or below it nothing is.
//! 2. **Where.** The per-triangle indicator energies `η_T²`
//!    ([`mode_local_indicator`]) go through the loop's own bulk rule
//!    ([`dorfler_mark`]): the smallest set of face triangles that carries
//!    `θ` of the indicator, in rank order.
//! 3. **Whom.** Each selected face triangle is mapped to the volume tet it
//!    bounds ([`face_to_tet_map`]): the depth-zero layer of the feed. The
//!    owners are listed once each across the modes of a face and the faces
//!    of a level ([`PortMarks`]).
//! 4. **How far.** [`PortMarks::graded`] extends the owners along the feed:
//!    layer `k + 1` is every tet sharing a face with a tet of layer `k`, up
//!    to the requested depth. The 3-D field next to the port is then
//!    resolved like the refined mode instead of dropping to the coarse size
//!    at the port plane. The walk reads the face connectivity of the current
//!    mesh only ([`TetAdjacency`]), which a refined mesh keeps: refinement
//!    turns an extruded fixture into a plain `TaggedTetMesh`.
//!
//! A mode without an estimate (no refined counterpart matched, or the
//! refined solve failed) is reported as such and never marked: a **missing**
//! measurement stays distinct from a measured zero error, which is a mode
//! at or below the threshold.
//!
//! The line impedance is marked the same way, on its own estimate
//! ([`PortMarks::mark_impedance`], issue #1898): the `β` estimate is the
//! wrong proxy for `Z₀` (`ε_eff` is a ratio, so the strip-edge error cancels
//! in it), so a channel is marked for its selected impedance's relative
//! estimate against the port's impedance threshold, and **whom** as above.
//! **Where** is the one piece the caller of `mark_impedance` supplies, and
//! the built-in composition ([`PortMarks::mark_hybrid_face`]) refines an
//! over-threshold channel on its mode's field indicator `η_T²`, like a mode
//! over its `β` threshold — not on the impedance localisation
//! ([`impedance_local_indicator`]). The signed per-triangle contributions
//! of `Z_h − Z_{h/2}` largely cancel: on the microstrip fixture of
//! `tests/adapt_loop.rs` their magnitudes sum to ten times the change they
//! add up to on the coarse face, and to thirty times or more under the
//! loop. A bulk set taken on them therefore refines wherever the conductor
//! current *changes* between the levels rather than where its error is,
//! and the estimate stalls near 3 %. On the field indicator the refinement
//! stays at the conductor corners and the estimate is under its 1 %
//! threshold in 14 levels. The two estimates mark independently and share
//! one mark set, so a face is refined for whichever of them is over its
//! threshold, and its feed is graded once.
//!
//! [`super::driver`] joins the marks to the volume marks of the level: a
//! [`LevelSolver`](super::driver::LevelSolver) reports them through
//! [`port_level`](super::driver::LevelSolver::port_level), the loop grades them
//! by [`AdaptOptions::port_grading_depth`][super::driver::AdaptOptions::port_grading_depth]
//! and unions them with the volume marks before the budget cap, and the faces
//! with an estimate stop counting as uncovered. The built-in driven solver
//! rebuilds a hybrid port on every level's mesh and marks it from its own
//! estimates ([`PortMarks::mark_hybrid_face`]; issue #1898, slice 3a), and the
//! CLI exposes the grading depth (`adaptive_mesh.port_grading_depth`). The
//! lossy twin and the Phase 5 goldens that remain open are tracked on #1898.
//!
//! [`mode_local_indicator`]: crate::analytic::port_mode_accuracy::mode_local_indicator
//! [`impedance_local_indicator`]: crate::driven::ports::impedance_local_indicator

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::adapt::driver::dorfler_mark;
use crate::analytic::port_mode_accuracy::{
    ModeAccuracy, match_refined_modes, mode_accuracy_from_matches, mode_local_indicator,
    solve_refined,
};
use crate::analytic::port_modes::{
    HybridPortError, HybridPortMode, HybridPortModeSet, HybridPortOpts, krylov_start,
};
use crate::assembly::electrostatic::face_to_tet_map;
use crate::driven::ports::{
    HybridPortFace, HybridWavePortOpts, ImpedanceEstimate, ImpedanceLocalisation, PortFaceError,
    impedance_local_indicator,
};
use crate::mesh::{TET_LOCAL_FACES, TetMesh};
use crate::vec3::sorted3;

/// Evanescent modes solved next to the propagating ones by
/// [`PortMarks::mark_hybrid_face`]: the window the refined counterpart of a
/// propagating mode is matched in (a pair on the refined face takes two).
const HYBRID_FACE_EXTRA_EVANESCENT: usize = 2;

/// The volume tets behind one port face: for every face triangle, the tet
/// it bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortFaceOwners {
    tet_of_tri: Vec<usize>,
}

impl PortFaceOwners {
    /// Resolve each triangle of `faces` to the tet of `volume` it bounds.
    ///
    /// `faces` lists triangles of `volume` in the order the face's modes
    /// are indexed, i.e. the order the face was projected from
    /// ([`PortFaceProjection::faces`]). A port face lies on the boundary of
    /// the volume, so each of its triangles bounds exactly one tet.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::Face`] wrapping [`PortFaceError::Empty`] when
    /// `faces` is empty, or [`PortFaceError::NoAdjacentTet`] for a triangle
    /// that bounds no tet of `volume`.
    ///
    /// [`PortFaceProjection::faces`]: crate::driven::ports::PortFaceProjection::faces
    pub fn new(volume: &TetMesh, faces: &[[u32; 3]]) -> Result<Self, PortMarkingError> {
        if faces.is_empty() {
            return Err(PortFaceError::Empty.into());
        }
        let face_to_tet = face_to_tet_map(volume, None);
        let tet_of_tri = faces
            .iter()
            .enumerate()
            .map(|(index, tri)| {
                face_to_tet
                    .get(&sorted3(*tri))
                    .copied()
                    .ok_or(PortFaceError::NoAdjacentTet { index })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { tet_of_tri })
    }

    /// Number of face triangles.
    pub fn n_tris(&self) -> usize {
        self.tet_of_tri.len()
    }

    /// The tet behind each face triangle, in face-triangle order.
    pub fn tet_of_tri(&self) -> &[usize] {
        &self.tet_of_tri
    }
}

/// Which tets share a face: the face adjacency of a tetrahedral mesh, over
/// which port marks are graded along the feed ([`PortMarks::graded`]).
///
/// A port face lies on the boundary, so no tet lies behind it for the walk
/// to cross to. The walk needs no extrusion bookkeeping, which a refinement
/// loses: any [`TetMesh`] carries the connectivity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TetAdjacency {
    /// Per tet, in [`TET_LOCAL_FACES`] order, the tet across each of its
    /// four faces; `None` on the boundary.
    across: Vec<[Option<usize>; 4]>,
}

impl TetAdjacency {
    /// Resolve the face neighbours of every tet of `volume`.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::NonManifoldFace`] when three or more tets share
    /// a face: the layers cannot be walked across such a face.
    pub fn new(volume: &TetMesh) -> Result<Self, PortMarkingError> {
        let mut across = vec![[None; 4]; volume.n_tets()];
        let mut first: HashMap<[u32; 3], (usize, usize)> =
            HashMap::with_capacity(2 * volume.n_tets());
        for (t, tet) in volume.tets.iter().enumerate() {
            for (f, lf) in TET_LOCAL_FACES.iter().enumerate() {
                let face = sorted3([tet[lf[0]], tet[lf[1]], tet[lf[2]]]);
                match first.entry(face) {
                    Entry::Vacant(slot) => {
                        slot.insert((t, f));
                    }
                    Entry::Occupied(slot) => {
                        let &(u, g) = slot.get();
                        if across[u][g].is_some() {
                            return Err(PortMarkingError::NonManifoldFace { face, tet: t });
                        }
                        across[u][g] = Some(t);
                        across[t][f] = Some(u);
                    }
                }
            }
        }
        Ok(Self { across })
    }

    /// The tets within `depth` face-adjacency layers of `seeds`, ascending
    /// and each once: the seeds, then `depth` times over every tet sharing
    /// a face with a tet of the layer before that no layer holds yet. The
    /// walk stops early when a layer adds nothing.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::UnknownTet`] for a seed that is not a tet of the
    /// mesh the adjacency was built from.
    fn within(&self, seeds: &[usize], depth: usize) -> Result<Vec<usize>, PortMarkingError> {
        let n_tets = self.across.len();
        if let Some(&tet) = seeds.iter().find(|&&t| t >= n_tets) {
            return Err(PortMarkingError::UnknownTet { tet, n_tets });
        }
        let mut reached = vec![false; n_tets];
        let mut layer: Vec<usize> = Vec::new();
        for &t in seeds {
            if !reached[t] {
                reached[t] = true;
                layer.push(t);
            }
        }
        for _ in 0..depth {
            let mut next = Vec::new();
            for t in layer {
                for neighbour in self.across[t].into_iter().flatten() {
                    if !reached[neighbour] {
                        reached[neighbour] = true;
                        next.push(neighbour);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            layer = next;
        }
        Ok((0..n_tets).filter(|&t| reached[t]).collect())
    }
}

/// One mode of a port face, as [`PortMarks::mark_face`] reads it.
#[derive(Debug, Clone, Copy)]
pub struct ModeMarkInput<'a> {
    /// `true` for a propagating mode (`β² > 0`): only those drive marking.
    pub propagating: bool,
    /// The mode's relative `β` error estimate. `None` when no refined
    /// counterpart matched, or the refined solve failed.
    pub accuracy: Option<&'a ModeAccuracy>,
    /// The mode's per-triangle indicator energies `η_T²`, in face-triangle
    /// order. Read only for a propagating matched mode above the threshold.
    pub eta_t: &'a [f64],
}

/// What the accuracy estimate says about one mode of a port face.
#[derive(Debug, Clone, PartialEq)]
pub enum ModeMarking {
    /// An evanescent mode: its estimate never drives marking.
    Evanescent {
        /// The estimate, when a refined counterpart matched.
        estimate: Option<f64>,
    },
    /// A propagating mode **without** an estimate: no refined counterpart
    /// reached
    /// [`MATCH_MIN_OVERLAP`](crate::analytic::port_mode_accuracy::MATCH_MIN_OVERLAP),
    /// or the refined solve failed. A missing measurement, not a measured
    /// zero error ([`Self::WithinThreshold`]); nothing is marked.
    NoEstimate,
    /// A propagating, matched mode whose estimate is at or below the
    /// threshold: nothing to mark.
    WithinThreshold {
        /// The estimate.
        estimate: f64,
    },
    /// A propagating, matched mode whose estimate exceeds the threshold.
    /// `tris` is the Dörfler bulk set of its indicator energies in rank
    /// order (largest `η_T²` first). It is empty when the indicator is
    /// identically zero: an `E_z`-dominated mode, which the transverse-only
    /// indicator cannot locate.
    AboveThreshold {
        /// The estimate.
        estimate: f64,
        /// Marked face triangles.
        tris: Vec<usize>,
    },
}

impl ModeMarking {
    /// The marked face triangles of an [`Self::AboveThreshold`] marking.
    fn tris(&self) -> Option<&[usize]> {
        match self {
            Self::AboveThreshold { tris, .. } => Some(tris),
            _ => None,
        }
    }
}

/// What the line-impedance accuracy says about one channel of a port face,
/// as [`ImpedanceMarkInput`] carries it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImpedanceStatus<'a> {
    /// The channel has no line impedance: no conductor, not propagating, or
    /// no net conductor current. Nothing to estimate.
    NotApplicable,
    /// The channel has a line impedance but no usable estimate, and why (no
    /// refined counterpart, a degenerate cluster, the selected impedance
    /// needs a voltage path, ...). A missing measurement, not a measured
    /// zero error ([`Self::Measured`] at or below the threshold); nothing
    /// is marked.
    Unavailable(&'a str),
    /// The selected impedance's estimate of the channel.
    Measured(&'a ImpedanceEstimate),
}

/// One channel of a port face, as [`PortMarks::mark_impedance`] reads it.
#[derive(Debug, Clone, Copy)]
pub struct ImpedanceMarkInput<'a> {
    /// The channel's line-impedance accuracy.
    pub status: ImpedanceStatus<'a>,
    /// Per-triangle indicator in face-triangle order that selects where an
    /// over-threshold channel is refined: the caller's choice (the built-in
    /// composition gives the channel's mode indicator, module docs). Read
    /// only for a measured estimate above the threshold.
    pub eta_t: &'a [f64],
}

/// What the line-impedance accuracy says about one channel (module docs).
#[derive(Debug, Clone, PartialEq)]
pub enum ImpedanceMarking {
    /// No line impedance: the estimate never drives marking.
    NotApplicable,
    /// A line impedance **without** an estimate, and why; nothing is marked.
    Unavailable {
        /// Why there is no estimate.
        reason: String,
    },
    /// The estimate is at or below the threshold: nothing to mark.
    WithinThreshold {
        /// The estimate.
        estimate: f64,
    },
    /// The estimate exceeds the threshold. `tris` is the Dörfler bulk set of
    /// the indicator given for the channel in rank order (largest `η_T`
    /// first), empty when it is identically zero.
    AboveThreshold {
        /// The estimate.
        estimate: f64,
        /// Marked face triangles.
        tris: Vec<usize>,
    },
}

impl ImpedanceMarking {
    /// The marked face triangles of an [`Self::AboveThreshold`] marking.
    fn tris(&self) -> Option<&[usize]> {
        match self {
            Self::AboveThreshold { tris, .. } => Some(tris),
            _ => None,
        }
    }
}

/// Why port-accuracy-driven marking could not run.
#[derive(Debug, thiserror::Error)]
pub enum PortMarkingError {
    /// The port face is not a face of the volume mesh.
    #[error(transparent)]
    Face(#[from] PortFaceError),
    /// The hybrid port face's own mode solve failed
    /// ([`PortMarks::mark_hybrid_face`]).
    #[error(transparent)]
    Solve(#[from] HybridPortError),
    /// The Dörfler fraction is not in `(0, 1]`.
    #[error("Dörfler theta must be in (0, 1] (got {0})")]
    InvalidTheta(f64),
    /// The port accuracy threshold is not finite and positive.
    #[error("the port accuracy threshold must be finite and > 0 (got {0})")]
    InvalidThreshold(f64),
    /// The indicator of an over-threshold mode does not have one entry per
    /// face triangle.
    #[error("mode {mode}: {n} indicator entries for {n_tris} face triangles")]
    IndicatorLength {
        /// The offending mode, in the order given to [`PortMarks::mark_face`].
        mode: usize,
        /// Indicator entries given.
        n: usize,
        /// Triangles of the face.
        n_tris: usize,
    },
    /// The indicator of an over-threshold channel does not have one entry
    /// per face triangle.
    #[error("channel {channel}: {n} indicator entries for {n_tris} face triangles")]
    ImpedanceIndicatorLength {
        /// The offending channel, in the order given to
        /// [`PortMarks::mark_impedance`].
        channel: usize,
        /// Localisation entries given.
        n: usize,
        /// Triangles of the face.
        n_tris: usize,
    },
    /// Three or more tets share a face ([`TetAdjacency::new`]): the feed
    /// layers cannot be walked across it.
    #[error("face {face:?} is shared by more than two tets (tet {tet} is the third)")]
    NonManifoldFace {
        /// The face, node IDs ascending.
        face: [u32; 3],
        /// The first tet found that overfills the face.
        tet: usize,
    },
    /// A marked tet is not a tet of the mesh the adjacency was built from.
    #[error("marked tet {tet} is not a tet of the mesh ({n_tets} tets)")]
    UnknownTet {
        /// The offending index.
        tet: usize,
        /// Tets in that mesh.
        n_tets: usize,
    },
}

/// Port-accuracy-driven marks of one adaptive level, accumulated across the
/// modes of a face and the faces of the level.
#[derive(Debug, Clone, PartialEq)]
pub struct PortMarks {
    theta: f64,
    /// Tets to refine: the owners of the selected face triangles, ascending,
    /// each once.
    pub tets: Vec<usize>,
    /// One outcome per mode, in the order the faces were marked.
    pub modes: Vec<ModeMarking>,
    /// One outcome per channel whose impedance was marked, in the order the
    /// faces were marked.
    pub impedances: Vec<ImpedanceMarking>,
}

impl PortMarks {
    /// An empty mark set using the loop's Dörfler fraction `theta ∈ (0, 1]`.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::InvalidTheta`] when the fraction is outside this range.
    pub fn new(theta: f64) -> Result<Self, PortMarkingError> {
        if !(theta.is_finite() && theta > 0.0 && theta <= 1.0) {
            return Err(PortMarkingError::InvalidTheta(theta));
        }
        Ok(Self {
            theta,
            tets: Vec::new(),
            modes: Vec::new(),
            impedances: Vec::new(),
        })
    }

    /// Apply this port's relative β error threshold to its face.
    /// `owners` gives the tet behind each triangle, and `modes` lists the
    /// modes in the order the caller tracks them. Every mode's outcome
    /// is appended to [`Self::modes`], and the owners of its marked
    /// triangles to [`Self::tets`]. On an error nothing is marked: the face
    /// leaves `self` as it was.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::InvalidThreshold`] unless the threshold is finite and positive.
    /// [`PortMarkingError::IndicatorLength`] when an over-threshold mode's
    /// indicator does not have one entry per face triangle.
    pub fn mark_face(
        &mut self,
        owners: &PortFaceOwners,
        threshold: f64,
        modes: &[ModeMarkInput<'_>],
    ) -> Result<(), PortMarkingError> {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(PortMarkingError::InvalidThreshold(threshold));
        }
        let markings = modes
            .iter()
            .enumerate()
            .map(|(m, mode)| {
                mode_marking(mode, threshold, self.theta, owners.n_tris()).map_err(|n| {
                    PortMarkingError::IndicatorLength {
                        mode: m,
                        n,
                        n_tris: owners.n_tris(),
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.mark_owners(owners, marked_tris(&markings, |m| m.tris()));
        self.modes.extend(markings);
        Ok(())
    }

    /// Apply this port's relative line-impedance threshold to the channels of
    /// its face, on the selected impedance's estimate (module docs).
    /// `owners` and `channels` are as for [`Self::mark_face`]; a channel's
    /// indicator `η_T` is read only when its estimate is over the threshold.
    /// The outcomes are appended to [`Self::impedances`] and the owners of
    /// the marked triangles join [`Self::tets`], where they meet the mode
    /// marks: each tet once, graded together by [`Self::graded`].
    /// On an error nothing is marked.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::InvalidThreshold`] unless the threshold is finite and positive.
    /// [`PortMarkingError::ImpedanceIndicatorLength`] when an over-threshold
    /// channel's indicator does not have one entry per face triangle.
    pub fn mark_impedance(
        &mut self,
        owners: &PortFaceOwners,
        threshold: f64,
        channels: &[ImpedanceMarkInput<'_>],
    ) -> Result<(), PortMarkingError> {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(PortMarkingError::InvalidThreshold(threshold));
        }
        let markings = channels
            .iter()
            .enumerate()
            .map(|(c, channel)| {
                impedance_marking(channel, threshold, self.theta, owners.n_tris()).map_err(|n| {
                    PortMarkingError::ImpedanceIndicatorLength {
                        channel: c,
                        n,
                        n_tris: owners.n_tris(),
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.mark_owners(owners, marked_tris(&markings, |c| c.tris()));
        self.impedances.extend(markings);
        Ok(())
    }

    /// Mark the hybrid port face `port` from its **own** accuracy estimates
    /// at `k₀`, on the lossless face `port` was built from `volume` (module
    /// docs; issue #1898): the composition a
    /// [`LevelSolver`](super::driver::LevelSolver)
    /// ([`LevelSolver::port_level`](super::driver::LevelSolver::port_level))
    /// runs on every level for a
    /// port rebuilt from the level's tagged face triangles. One coarse and
    /// one uniformly refined (`h/2`) face solve:
    ///
    /// - **`β`:** every mode's relative estimate against its refined
    ///   counterpart ([`mode_accuracy_from_matches`], at the nominal rate)
    ///   is handed to [`Self::mark_face`] against `accuracy.threshold` with
    ///   its [`mode_local_indicator`] energies;
    /// - **`Z₀`:** the selected impedance `accuracy.impedance` of every
    ///   channel is estimated ([`impedance_local_indicator`], at the
    ///   conservative singular rate) and handed to [`Self::mark_impedance`]
    ///   against `accuracy.impedance_threshold`, with the **same** field
    ///   indicator `η_T²` selecting its bulk set: the channel is refined
    ///   where its mode's field is wrong, not where its signed impedance
    ///   contributions cancel (module docs).
    ///
    /// No estimator is added: both are the sweep's (`hybrid_state` /
    /// `hybrid_z`). The outcomes are appended to [`Self::modes`] and
    /// [`Self::impedances`], and the owners of the marked triangles to
    /// [`Self::tets`].
    ///
    /// Each face attempts its evanescent window once, at the solver's
    /// starting Krylov size ([`solve_window`]): the marking reads the
    /// propagating modes and their counterparts, so a face whose window does
    /// not converge there keeps its propagating modes instead of spending
    /// the caller's whole budget on the window, level after level. A
    /// propagating mode left without a counterpart by that is looked up once
    /// more in the full window.
    ///
    /// Returns whether the face's discretisation error is **estimated**: the
    /// refined solve succeeded and every propagating mode of the face matched
    /// its refined counterpart. `false` when `opts.accuracy` is off, and for
    /// a failed refined solve, which marks nothing and records every
    /// propagating mode `NoEstimate` and every channel `Unavailable` (the
    /// sweep's "a failed refined solve is a diagnostic" rule) — a caller then
    /// reports the face as uncovered ([`super::driver::PortLevel::covered`]).
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::Solve`] when the coarse face solve fails;
    /// [`PortMarkingError::Face`] when a face triangle bounds no tet of
    /// `volume`; otherwise as [`Self::mark_face`] and [`Self::mark_impedance`].
    pub fn mark_hybrid_face(
        &mut self,
        volume: &TetMesh,
        port: &HybridPortFace,
        k0: f64,
        opts: &HybridWavePortOpts,
    ) -> Result<bool, PortMarkingError> {
        let Some(acc) = opts.accuracy else {
            return Ok(false);
        };
        let owners = PortFaceOwners::new(volume, &port.projection.faces)?;
        let face_opts = HybridPortOpts {
            n_evanescent: opts.n_termination_evanescent + HYBRID_FACE_EXTRA_EVANESCENT,
            couple: true,
            deflate_null: true,
            max_krylov: opts.max_krylov,
            residual_tol: opts.residual_tol,
            carry_complex_pairs: true,
            verify_multiplicity: opts.verify_multiplicity,
        };
        let coarse = solve_face(port, k0, face_opts)?;
        let propagating = |m: &HybridPortMode| m.beta_sq > 0.0;
        let has_line = !port.conductors.is_empty();
        let refined = port.refine();
        let Ok(mut set_h2) = solve_window(&face_opts, |o| solve_refined(&refined, k0, o)) else {
            let no_estimate: Vec<ModeMarkInput<'_>> = coarse
                .modes
                .iter()
                .map(|m| ModeMarkInput {
                    propagating: propagating(m),
                    accuracy: None,
                    eta_t: &[],
                })
                .collect();
            self.mark_face(&owners, acc.threshold, &no_estimate)?;
            if let Some(threshold) = acc.impedance_threshold {
                let unavailable: Vec<ImpedanceMarkInput<'_>> = coarse
                    .modes
                    .iter()
                    .map(|m| ImpedanceMarkInput {
                        status: if propagating(m) && has_line {
                            ImpedanceStatus::Unavailable("the refined (h/2) solve failed")
                        } else {
                            ImpedanceStatus::NotApplicable
                        },
                        eta_t: &[],
                    })
                    .collect();
                self.mark_impedance(&owners, threshold, &unavailable)?;
            }
            return Ok(false);
        };
        let modes: Vec<&HybridPortMode> = coarse.modes.iter().collect();
        let mut matched = match_refined_modes(&refined, &modes, &set_h2);
        // A propagating mode without a counterpart in a set that carries no
        // evanescent modes may have it there (a mode near cutoff): look once
        // in the full window before reporting the estimate missing.
        if set_h2.modes.len() == set_h2.n_propagating
            && (0..coarse.n_propagating).any(|m| matched[m].is_none())
            && let Ok(windowed) = solve_refined(&refined, k0, &face_opts)
        {
            set_h2 = windowed;
            matched = match_refined_modes(&refined, &modes, &set_h2);
        }
        let accuracy = mode_accuracy_from_matches(&modes, &set_h2, &matched, None);
        let mut eta: Vec<Vec<f64>> = Vec::with_capacity(modes.len());
        let mut localisation: Vec<Option<ImpedanceLocalisation>> = Vec::with_capacity(modes.len());
        for (mode, &counterpart) in modes.iter().zip(&matched) {
            if !propagating(mode) {
                eta.push(Vec::new());
                localisation.push(None);
                continue;
            }
            let Some((j, _)) = counterpart else {
                eta.push(Vec::new());
                localisation.push(None);
                continue;
            };
            let fine = &set_h2.modes[j];
            eta.push(mode_local_indicator(&refined, mode, fine));
            localisation.push(impedance_local_indicator(
                acc.impedance,
                None,
                port,
                mode,
                &refined,
                fine,
                k0,
            ));
        }
        let mut inputs: Vec<ModeMarkInput<'_>> = Vec::with_capacity(modes.len());
        for ((mode, a), e) in modes.iter().zip(&accuracy).zip(&eta) {
            inputs.push(ModeMarkInput {
                propagating: propagating(mode),
                accuracy: a.as_ref(),
                eta_t: e,
            });
        }
        self.mark_face(&owners, acc.threshold, &inputs)?;
        if let Some(threshold) = acc.impedance_threshold {
            let mut channels: Vec<ImpedanceMarkInput<'_>> = Vec::with_capacity(modes.len());
            for (m, (mode, counterpart)) in modes.iter().zip(&matched).enumerate() {
                let status = if !propagating(mode) || !has_line {
                    ImpedanceStatus::NotApplicable
                } else {
                    match (counterpart, &localisation[m]) {
                        (Some(_), Some(l)) => ImpedanceStatus::Measured(&l.estimate),
                        (Some(_), None) => ImpedanceStatus::Unavailable(
                            "the channel's line impedance does not localise (no net conductor \
                             current, no voltage path, or the line operators did not assemble)",
                        ),
                        (None, _) => {
                            ImpedanceStatus::Unavailable("no refined (h/2) counterpart matched")
                        }
                    }
                };
                channels.push(ImpedanceMarkInput {
                    status,
                    eta_t: &eta[m],
                });
            }
            self.mark_impedance(&owners, threshold, &channels)?;
        }
        Ok((0..coarse.n_propagating).all(|m| matched[m].is_some()))
    }

    /// Add the owners of face triangles `tris` to the marks, ascending, each
    /// tet once.
    fn mark_owners(&mut self, owners: &PortFaceOwners, tris: impl IntoIterator<Item = usize>) {
        let mut marked: Vec<usize> = tris.into_iter().map(|t| owners.tet_of_tri[t]).collect();
        if !marked.is_empty() {
            self.tets.append(&mut marked);
            self.tets.sort_unstable();
            self.tets.dedup();
        }
    }

    /// These marks extended `depth` layers along the feed: ascending, each
    /// tet once.
    ///
    /// Layer 0 is [`Self::tets`], the owners of the marked face triangles,
    /// so depth 0 returns them as they are. Layer `k + 1` adds every tet
    /// sharing a face with a tet of layer `k` that no earlier layer holds.
    /// The refined band behind the marked triangles is then `depth + 1`
    /// layers thick instead of stopping at the port plane; being a walk
    /// over faces, it also spreads sideways as it goes. A port face bounds
    /// the mesh, so nothing lies behind it to cross to. [`Self::tets`] is
    /// left as it was.
    ///
    /// # Errors
    ///
    /// [`PortMarkingError::UnknownTet`] when a mark is not a tet of the
    /// mesh `adjacency` was built from.
    pub fn graded(
        &self,
        adjacency: &TetAdjacency,
        depth: usize,
    ) -> Result<Vec<usize>, PortMarkingError> {
        adjacency.within(&self.tets, depth)
    }

    /// `true` when no tet is marked.
    pub fn is_empty(&self) -> bool {
        self.tets.is_empty()
    }
}

/// Solve the hybrid modes of `port` at `k₀` with `opts`, its evanescent
/// window attempted as [`solve_window`] does.
fn solve_face(
    port: &HybridPortFace,
    k0: f64,
    opts: HybridPortOpts,
) -> Result<HybridPortModeSet, HybridPortError> {
    solve_window(&opts, |opts| port.solve_modes(k0, opts))
}

/// Solve a marking face through `solve` with the evanescent window of `opts`
/// attempted **once**, at the solver's starting Krylov size
/// ([`krylov_start`]), and without the window when that does not certify
/// it.
///
/// The marking reads a face's propagating modes and their refined
/// counterparts; the evanescent modes beside them are only reported
/// ([`ModeMarking::Evanescent`]). A small or coarse face that holds fewer
/// evanescent modes than asked is solved again with the ones it certified
/// (the whole pencil was searched, so that count is final). A face whose
/// window merely does not converge at the start — a large one, or a graded
/// one with cells of very different sizes — is solved for its propagating
/// modes alone, in the caller's full `max_krylov`: on the loop's refined
/// faces the window costs seconds per solve and level at the larger Krylov
/// sizes, to be dropped anyway. Such a face then records its evanescent
/// modes without an estimate. An error other than the shortfall is returned
/// as it is, and `opts.n_evanescent == 0` is one solve.
fn solve_window(
    opts: &HybridPortOpts,
    solve: impl Fn(&HybridPortOpts) -> Result<HybridPortModeSet, HybridPortError>,
) -> Result<HybridPortModeSet, HybridPortError> {
    let propagating = HybridPortOpts {
        n_evanescent: 0,
        ..*opts
    };
    if opts.n_evanescent == 0 {
        return solve(&propagating);
    }
    let attempt = HybridPortOpts {
        max_krylov: opts.max_krylov.min(krylov_start(opts.n_evanescent)),
        ..*opts
    };
    match solve(&attempt) {
        Err(HybridPortError::Shortfall {
            found_evanescent,
            krylov,
            dim,
            ..
        }) if krylov >= dim => solve(&HybridPortOpts {
            n_evanescent: found_evanescent,
            ..*opts
        }),
        Err(HybridPortError::Shortfall { .. }) => solve(&propagating),
        other => other,
    }
}

/// The outcome for one mode (module docs). The `Err` is the indicator length
/// when an over-threshold mode's indicator does not fit the face.
fn mode_marking(
    mode: &ModeMarkInput<'_>,
    threshold: f64,
    theta: f64,
    n_tris: usize,
) -> Result<ModeMarking, usize> {
    if !mode.propagating {
        return Ok(ModeMarking::Evanescent {
            estimate: mode.accuracy.map(|a| a.estimate),
        });
    }
    let Some(accuracy) = mode.accuracy else {
        return Ok(ModeMarking::NoEstimate);
    };
    if accuracy.estimate > threshold {
        if mode.eta_t.len() != n_tris {
            return Err(mode.eta_t.len());
        }
        return Ok(ModeMarking::AboveThreshold {
            estimate: accuracy.estimate,
            tris: dorfler_mark(mode.eta_t, theta, None),
        });
    }
    Ok(ModeMarking::WithinThreshold {
        estimate: accuracy.estimate,
    })
}

/// The face triangles the over-threshold `markings` selected (`tris`: the
/// marked triangles of one marking, `None` when it marked none).
fn marked_tris<'a, M>(
    markings: &'a [M],
    tris: impl Fn(&'a M) -> Option<&'a [usize]> + 'a,
) -> impl Iterator<Item = usize> + 'a {
    markings.iter().filter_map(tris).flatten().copied()
}

/// The outcome for one channel (module docs). The `Err` is the indicator
/// length when an over-threshold channel's indicator does not fit the face.
fn impedance_marking(
    channel: &ImpedanceMarkInput<'_>,
    threshold: f64,
    theta: f64,
    n_tris: usize,
) -> Result<ImpedanceMarking, usize> {
    Ok(match channel.status {
        ImpedanceStatus::NotApplicable => ImpedanceMarking::NotApplicable,
        ImpedanceStatus::Unavailable(why) => ImpedanceMarking::Unavailable {
            reason: why.to_string(),
        },
        ImpedanceStatus::Measured(e) if e.estimate > threshold => {
            if channel.eta_t.len() != n_tris {
                return Err(channel.eta_t.len());
            }
            ImpedanceMarking::AboveThreshold {
                estimate: e.estimate,
                tris: dorfler_mark(channel.eta_t, theta, None),
            }
        }
        ImpedanceStatus::Measured(e) => ImpedanceMarking::WithinThreshold {
            estimate: e.estimate,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic::port_mode_accuracy::NOMINAL_RATE;
    use crate::driven::ports::DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD;
    use faer::c64;

    /// Two tets, `[0, 1, 2, 3]` and `[1, 2, 3, 4]`, sharing the face
    /// `{1, 2, 3}`.
    fn two_tets() -> TetMesh {
        TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
            physical_groups: Default::default(),
        }
    }

    /// A matched propagating mode with the given estimate.
    fn accuracy(estimate: f64) -> ModeAccuracy {
        ModeAccuracy {
            beta: c64::new(1.0, 0.0),
            beta_refined: c64::new(1.0 + estimate, 0.0),
            match_overlap: 1.0,
            rel_change: estimate / 4.0,
            rate: NOMINAL_RATE,
            estimate,
            ez_energy_fraction: 0.0,
        }
    }

    fn matched<'a>(accuracy: &'a ModeAccuracy, eta_t: &'a [f64]) -> ModeMarkInput<'a> {
        ModeMarkInput {
            propagating: true,
            accuracy: Some(accuracy),
            eta_t,
        }
    }

    /// Winding is the caller's (the lookup goes by sorted node IDs), an
    /// empty face list is rejected, and so is a triangle that is not a face
    /// of any tet, at its own index.
    #[test]
    fn owners_are_the_tets_behind_each_face_triangle() {
        let mesh = two_tets();
        let owners = PortFaceOwners::new(&mesh, &[[0, 2, 1], [1, 2, 4]]).unwrap();
        assert_eq!(owners.n_tris(), 2);
        assert_eq!(owners.tet_of_tri(), [0, 1]);

        let empty = PortFaceOwners::new(&mesh, &[]).unwrap_err();
        assert!(
            matches!(empty, PortMarkingError::Face(PortFaceError::Empty)),
            "{empty}"
        );
        for (faces, index) in [
            (vec![[0, 1, 4]], 0),
            (vec![[0, 2, 1], [1, 3, 4], [0, 1, 4]], 2),
        ] {
            let err = PortFaceOwners::new(&mesh, &faces).unwrap_err();
            assert!(
                matches!(
                    err,
                    PortMarkingError::Face(PortFaceError::NoAdjacentTet { index: i }) if i == index
                ),
                "{err}"
            );
        }
    }

    /// Four boundary triangles: three of tet 0, one of tet 1.
    fn owners() -> PortFaceOwners {
        PortFaceOwners::new(&two_tets(), &[[0, 2, 1], [0, 1, 3], [0, 2, 3], [1, 2, 4]]).unwrap()
    }

    /// The `dorfler_mark` example (`4 + 4 = 8 ≥ 0.5 · 10`) marks triangles
    /// 1 and 3, owned by tets 0 and 1. A zero indicator locates nothing, but
    /// the mode is still over the threshold.
    #[test]
    fn over_threshold_mode_marks_the_doerfler_set_and_its_owners() {
        let eta = [1.0, 4.0, 0.5, 4.0];
        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_face(&owners(), 0.005, &[matched(&accuracy(0.05), &eta)])
            .unwrap();
        assert_eq!(
            marks.modes,
            vec![ModeMarking::AboveThreshold {
                estimate: 0.05,
                tris: vec![1, 3]
            }]
        );
        assert_eq!(marks.tets, [0, 1], "triangles 1 and 3 are owned by 0 and 1");
        assert!(!marks.is_empty());

        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_face(&owners(), 0.005, &[matched(&accuracy(0.05), &[0.0; 4])])
            .unwrap();
        assert_eq!(
            marks.modes,
            vec![ModeMarking::AboveThreshold {
                estimate: 0.05,
                tris: vec![]
            }]
        );
        assert!(marks.is_empty());
    }

    /// Mode `a` marks triangle 0 (tet 0) and mode `b` triangles 0 and 3.
    /// The same modes at a second frequency, then a second face whose
    /// triangles are all owned by tet 0, add no entry twice.
    #[test]
    fn owners_are_listed_once_across_modes_and_faces() {
        let (eta_a, eta_b) = ([4.0, 1.0, 1.0, 0.0], [4.0, 0.0, 0.0, 4.0]);
        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_face(
                &owners(),
                0.005,
                &[
                    matched(&accuracy(0.05), &eta_a),
                    matched(&accuracy(0.05), &eta_b),
                ],
            )
            .unwrap();
        assert_eq!(marks.tets, [0, 1]);

        let far = PortFaceOwners::new(&two_tets(), &[[0, 1, 3], [0, 2, 3]]).unwrap();
        marks
            .mark_face(
                &owners(),
                0.005,
                &[
                    matched(&accuracy(0.05), &eta_a),
                    matched(&accuracy(0.05), &eta_b),
                ],
            )
            .unwrap();
        marks
            .mark_face(&far, 0.005, &[matched(&accuracy(0.05), &[1.0, 1.0])])
            .unwrap();
        assert_eq!(marks.tets, [0, 1]);
        assert_eq!(marks.modes.len(), 5);
        assert!(
            marks
                .modes
                .iter()
                .all(|m| matches!(m, ModeMarking::AboveThreshold { .. }))
        );
    }

    /// With threshold 0.005, estimates 0.01, 0.005, 0.001 and 0 are over, at,
    /// below the threshold, and a measured zero error; only the first marks.
    /// A missing estimate stays `NoEstimate` under any threshold, and an
    /// evanescent mode is reported as such with or without an estimate.
    #[test]
    fn threshold_gates_marking_and_a_missing_estimate_is_not_a_zero() {
        let eta = [4.0, 1.0, 1.0, 0.0];
        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_face(
                &owners(),
                0.005,
                &[
                    matched(&accuracy(0.01), &eta),
                    matched(&accuracy(0.005), &eta),
                    matched(&accuracy(0.001), &eta),
                    matched(&accuracy(0.0), &eta),
                ],
            )
            .unwrap();
        assert_eq!(
            marks.modes,
            vec![
                ModeMarking::AboveThreshold {
                    estimate: 0.01,
                    tris: vec![0]
                },
                ModeMarking::WithinThreshold { estimate: 0.005 },
                ModeMarking::WithinThreshold { estimate: 0.001 },
                ModeMarking::WithinThreshold { estimate: 0.0 },
            ]
        );
        assert_eq!(marks.tets, [0]);

        let missing = ModeMarkInput {
            propagating: true,
            accuracy: None,
            eta_t: &[],
        };
        let mut marks = PortMarks::new(0.5).unwrap();
        marks.mark_face(&owners(), 1e-12, &[missing]).unwrap();
        assert_eq!(marks.modes, vec![ModeMarking::NoEstimate]);
        assert!(marks.is_empty());

        for estimate in [Some(0.05), None] {
            let acc = estimate.map(accuracy);
            let evanescent = ModeMarkInput {
                propagating: false,
                accuracy: acc.as_ref(),
                eta_t: &[],
            };
            let mut marks = PortMarks::new(0.5).unwrap();
            marks.mark_face(&owners(), 0.005, &[evanescent]).unwrap();
            assert_eq!(marks.modes, vec![ModeMarking::Evanescent { estimate }]);
            assert!(marks.is_empty());
        }
    }

    #[test]
    fn each_face_uses_its_own_threshold() {
        let mesh = two_tets();
        let first = PortFaceOwners::new(&mesh, &[[0, 1, 2]]).unwrap();
        let second = PortFaceOwners::new(&mesh, &[[1, 2, 4]]).unwrap();
        let estimate = 0.0075;
        let acc = accuracy(estimate);
        let modes = [matched(&acc, &[1.0])];
        let mut marks = PortMarks::new(0.5).unwrap();
        marks.mark_face(&first, 0.005, &modes).unwrap();
        marks.mark_face(&second, 0.01, &modes).unwrap();
        assert_eq!(
            marks.modes,
            [
                ModeMarking::AboveThreshold {
                    estimate,
                    tris: vec![0]
                },
                ModeMarking::WithinThreshold { estimate },
            ]
        );
        assert_eq!(marks.tets, [0]);
    }

    #[test]
    fn a_misfit_indicator_leaves_the_marks_untouched() {
        let mut marks = PortMarks::new(0.5).unwrap();
        let err = marks
            .mark_face(
                &owners(),
                0.005,
                &[
                    matched(&accuracy(0.001), &[]),
                    matched(&accuracy(0.05), &[1.0, 4.0]),
                ],
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                PortMarkingError::IndicatorLength {
                    mode: 1,
                    n: 2,
                    n_tris: 4
                }
            ),
            "{err}"
        );
        assert!(marks.modes.is_empty() && marks.is_empty());
    }

    #[test]
    fn invalid_options_are_rejected() {
        for theta in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                PortMarks::new(theta),
                Err(PortMarkingError::InvalidTheta(t)) if t == theta || t.is_nan()
            ));
        }
        let mut marks = PortMarks::new(1.0).unwrap();
        let owners = owners();
        let acc = accuracy(0.05);
        let modes = [matched(&acc, &[4.0, 1.0, 1.0, 0.0])];
        marks.mark_face(&owners, f64::MIN_POSITIVE, &modes).unwrap();
        let before = marks.clone();
        for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                marks.mark_face(&owners, threshold, &modes),
                Err(PortMarkingError::InvalidThreshold(t)) if t == threshold || t.is_nan()
            ));
            assert_eq!(marks, before);
        }
    }

    /// `Z_PI` measured on the coarse and refined face: at the singular rate
    /// `p = 1` the estimate is twice the relative change.
    fn impedance(z: f64, z_refined: f64) -> ImpedanceEstimate {
        ImpedanceEstimate::new(c64::new(z, 0.0), c64::new(z_refined, 0.0), None)
    }

    /// The estimate of `e` as the marking reads it, with indicator `eta_t`.
    fn measured<'a>(e: &'a ImpedanceEstimate, eta_t: &'a [f64]) -> ImpedanceMarkInput<'a> {
        ImpedanceMarkInput {
            status: ImpedanceStatus::Measured(e),
            eta_t,
        }
    }

    /// The same `dorfler_mark` example as for the modes: a `Z_PI` estimate
    /// of 10 % against the 1 % default marks triangles 1 and 3, whose owners
    /// are tets 0 and 1. Together with the mode marks of triangle 0 (tet 0)
    /// every tet is still listed once, and each kind keeps its own outcomes.
    #[test]
    fn over_threshold_impedance_marks_the_owners_of_its_indicator() {
        let e = impedance(52.5, 50.0);
        assert!((e.estimate - 0.1).abs() < 1e-12, "estimate {}", e.estimate);
        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_impedance(
                &owners(),
                DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD,
                &[measured(&e, &[1.0, 4.0, 0.5, 4.0])],
            )
            .unwrap();
        assert_eq!(
            marks.impedances,
            vec![ImpedanceMarking::AboveThreshold {
                estimate: e.estimate,
                tris: vec![1, 3]
            }]
        );
        assert_eq!(marks.tets, [0, 1], "triangles 1 and 3 are owned by 0 and 1");

        marks
            .mark_face(
                &owners(),
                0.005,
                &[matched(&accuracy(0.05), &[4.0, 1.0, 1.0, 0.0])],
            )
            .unwrap();
        assert_eq!(marks.tets, [0, 1]);
        assert_eq!(marks.modes.len(), 1);
        assert_eq!(
            marks
                .graded(&TetAdjacency::new(&two_tets()).unwrap(), 0)
                .unwrap(),
            [0, 1]
        );
    }

    /// Against the 1 % default, estimates of 4 %, 1 % and 0 are over, at and
    /// below the threshold; only the first marks, whatever localisation the
    /// others carry. A channel with no usable estimate keeps its reason and a
    /// channel with no line impedance stays inapplicable: neither marks, and
    /// neither is a measured zero.
    #[test]
    fn impedance_threshold_gates_marking_and_a_missing_estimate_keeps_its_reason() {
        let (over, at, zero) = (
            impedance(51.0, 50.0),
            impedance(50.25, 50.0),
            impedance(50.0, 50.0),
        );
        assert_eq!(over.estimate, 0.04);
        assert_eq!(at.estimate, DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD);
        assert_eq!(zero.estimate, 0.0);

        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_impedance(
                &owners(),
                DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD,
                &[
                    measured(&over, &[4.0, 1.0, 1.0, 0.0]),
                    measured(&at, &[4.0, 1.0, 1.0, 0.0]),
                    measured(&zero, &[]),
                    ImpedanceMarkInput {
                        status: ImpedanceStatus::Unavailable(
                            "no refined (h/2) counterpart matched",
                        ),
                        eta_t: &[],
                    },
                    ImpedanceMarkInput {
                        status: ImpedanceStatus::NotApplicable,
                        eta_t: &[],
                    },
                ],
            )
            .unwrap();
        assert_eq!(
            marks.impedances,
            vec![
                ImpedanceMarking::AboveThreshold {
                    estimate: 0.04,
                    tris: vec![0]
                },
                ImpedanceMarking::WithinThreshold {
                    estimate: DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD
                },
                ImpedanceMarking::WithinThreshold { estimate: 0.0 },
                ImpedanceMarking::Unavailable {
                    reason: "no refined (h/2) counterpart matched".into()
                },
                ImpedanceMarking::NotApplicable,
            ]
        );
        assert_eq!(marks.tets, [0]);
    }

    /// A misfit indicator leaves the marks untouched and names the channel,
    /// and the threshold is checked like the mode's.
    #[test]
    fn a_misfit_impedance_indicator_leaves_the_marks_untouched() {
        let mut marks = PortMarks::new(0.5).unwrap();
        let err = marks
            .mark_impedance(
                &owners(),
                DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD,
                &[
                    measured(&impedance(50.0, 50.0), &[]),
                    measured(&impedance(52.0, 50.0), &[1.0, 4.0]),
                ],
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                PortMarkingError::ImpedanceIndicatorLength {
                    channel: 1,
                    n: 2,
                    n_tris: 4
                }
            ),
            "{err}"
        );
        assert!(marks.impedances.is_empty() && marks.is_empty());

        let owners = owners();
        let e = impedance(52.0, 50.0);
        let channels = [measured(&e, &[4.0; 4])];
        marks
            .mark_impedance(&owners, f64::MIN_POSITIVE, &channels)
            .unwrap();
        let before = marks.clone();
        for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                marks.mark_impedance(&owners, threshold, &channels),
                Err(PortMarkingError::InvalidThreshold(t)) if t == threshold || t.is_nan()
            ));
            assert_eq!(marks, before);
        }
    }

    /// A chain of three tets, `[0, 1, 2, 3]`, `[1, 2, 3, 4]` and
    /// `[2, 3, 4, 5]`: consecutive tets share a face, the first and the
    /// last only the edge `{2, 3}`.
    fn three_tets() -> TetMesh {
        TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [2.0, 0.0, 0.0],
            ],
            tets: vec![[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]],
            physical_groups: Default::default(),
        }
    }

    /// A mark set of exactly `tets`: the marking itself is not under test.
    fn marked_with(tets: &[usize]) -> PortMarks {
        PortMarks {
            theta: 0.5,
            tets: tets.to_vec(),
            modes: Vec::new(),
            impedances: Vec::new(),
        }
    }

    /// Tets 0 and 1 of `two_tets` share `{1, 2, 3}`: local face 0 of tet 0
    /// and local face 3 of tet 1. Every other face is on the boundary.
    #[test]
    fn tets_across_a_shared_face_are_neighbours_and_boundary_faces_have_none() {
        let adjacency = TetAdjacency::new(&two_tets()).unwrap();
        assert_eq!(
            adjacency.across,
            [[Some(1), None, None, None], [None, None, None, Some(0)]]
        );
    }

    /// Every depth adds the tets across a face: along the chain `0 – 1 – 2`.
    /// The walk stops when a layer is empty, and empty marks stay empty.
    #[test]
    fn grading_adds_one_face_layer_per_depth() {
        let adjacency = TetAdjacency::new(&three_tets()).unwrap();
        for (depth, expected) in [
            (0usize, vec![0]),
            (1, vec![0, 1]),
            (2, vec![0, 1, 2]),
            (3, vec![0, 1, 2]),
            (usize::MAX, vec![0, 1, 2]),
        ] {
            assert_eq!(
                marked_with(&[0]).graded(&adjacency, depth).unwrap(),
                expected,
                "depth {depth}"
            );
        }
        assert_eq!(
            marked_with(&[1]).graded(&adjacency, 1).unwrap(),
            [0, 1, 2],
            "from the middle of the chain both ends are one face away"
        );
        assert_eq!(
            marked_with(&[2, 0, 2]).graded(&adjacency, 0).unwrap(),
            [0, 2],
            "seeds are listed once, in whatever order they come"
        );
        assert!(marked_with(&[]).graded(&adjacency, 3).unwrap().is_empty());
    }

    /// A mark that is not a tet of the mesh the adjacency was built from is
    /// rejected before anything is graded.
    #[test]
    fn a_mark_of_another_mesh_is_rejected() {
        let adjacency = TetAdjacency::new(&two_tets()).unwrap();
        let err = marked_with(&[0, 7]).graded(&adjacency, 1).unwrap_err();
        assert!(
            matches!(err, PortMarkingError::UnknownTet { tet: 7, n_tets: 2 }),
            "{err}"
        );
    }

    /// A face shared by three tets cannot be walked across: the third tet
    /// on the face is named.
    #[test]
    fn a_face_shared_by_three_tets_is_rejected() {
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
            tets: vec![[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]],
            physical_groups: Default::default(),
        };
        let err = TetAdjacency::new(&mesh).unwrap_err();
        assert!(
            matches!(
                err,
                PortMarkingError::NonManifoldFace {
                    face: [0, 1, 2],
                    tet: 2
                }
            ),
            "{err}"
        );
    }

    /// A solved face: `n` propagating modes, nothing else.
    fn solved(n_propagating: usize) -> HybridPortModeSet {
        HybridPortModeSet {
            modes: Vec::new(),
            n_propagating,
            complex_pairs: Vec::new(),
            diagnostics: Default::default(),
        }
    }

    /// `solve_window` on a scripted solve: what it returns (the propagating
    /// count, or the error) and the `(n_evanescent, max_krylov)` of every
    /// call it made.
    fn window(
        max_krylov: usize,
        n_evanescent: usize,
        script: Vec<Result<usize, HybridPortError>>,
    ) -> (Result<usize, HybridPortError>, Vec<(usize, usize)>) {
        let calls = std::cell::RefCell::new(Vec::new());
        let mut script = script;
        script.reverse();
        let script = std::cell::RefCell::new(script);
        let opts = HybridPortOpts {
            n_evanescent,
            max_krylov,
            ..Default::default()
        };
        let out = solve_window(&opts, |o| {
            calls.borrow_mut().push((o.n_evanescent, o.max_krylov));
            script
                .borrow_mut()
                .pop()
                .unwrap_or_else(|| panic!("one more solve than the script has"))
                .map(solved)
        });
        (out.map(|s| s.n_propagating), calls.into_inner())
    }

    /// The solver's shortfall with the certified counts of a scripted face.
    fn shortfall(found_evanescent: usize, krylov: usize, dim: usize) -> HybridPortError {
        HybridPortError::Shortfall {
            requested_evanescent: 2,
            found_evanescent,
            n_propagating: 1,
            coverage_radius: 0.0,
            krylov,
            dim,
        }
    }

    /// A window that certifies at the solver's start is one solve, with the
    /// window and no more than that size (or the caller's smaller cap); a
    /// face without a window is one solve in the caller's budget; an error
    /// that is not a shortfall is returned after that one attempt.
    #[test]
    fn a_window_certified_at_the_start_is_one_solve() {
        for (calls, max_krylov, n_evanescent, n_propagating) in [
            (vec![(2, 44)], 600, 2, 1),
            (vec![(2, 24)], 24, 2, 1),
            (vec![(0, 600)], 600, 0, 3),
        ] {
            let (out, made) = window(max_krylov, n_evanescent, vec![Ok(n_propagating)]);
            assert_eq!(out.ok(), Some(n_propagating));
            assert_eq!(made, calls);
        }
        let (out, made) = window(
            600,
            2,
            vec![Err(HybridPortError::ComplexPair {
                beta_sq_re: -1.0,
                beta_sq_im: 1e-3,
                n_propagating: 1,
                real_evanescent_before: 0,
            })],
        );
        assert!(matches!(out, Err(HybridPortError::ComplexPair { .. })));
        assert_eq!(made, vec![(2, 44)]);
    }

    /// A window that does not certify at the start is dropped: the face is
    /// solved for its propagating modes in the caller's budget. A face that
    /// holds fewer evanescent modes than asked (the whole pencil was
    /// searched) is solved again with the ones it has, and its own shortfall
    /// is returned.
    #[test]
    fn a_window_not_certified_at_the_start_is_dropped_and_a_small_face_keeps_what_it_has() {
        let (out, made) = window(600, 2, vec![Err(shortfall(0, 44, 10_000)), Ok(1)]);
        assert_eq!(out.ok(), Some(1));
        assert_eq!(made, vec![(2, 44), (0, 600)]);
        let (out, made) = window(600, 2, vec![Err(shortfall(1, 40, 40)), Ok(2)]);
        assert_eq!(out.ok(), Some(2));
        assert_eq!(made, vec![(2, 44), (1, 600)]);
        let (out, made) = window(
            600,
            2,
            vec![Err(shortfall(1, 40, 40)), Err(shortfall(0, 80, 40))],
        );
        assert!(matches!(
            out,
            Err(HybridPortError::Shortfall { krylov: 80, .. })
        ));
        assert_eq!(made, vec![(2, 44), (1, 600)]);
    }
}
