//! **Port-accuracy-driven marking** of the tets behind wave / hybrid port
//! faces (Epic #835 Phase 5, issue #1898).
//!
//! Phase 2 refines port faces compatibly (tags kept, planar faces planar),
//! but [`super::driver`] marks on the volume estimator alone, so a port
//! whose accuracy estimate is too coarse only raises the "refine port face
//! to h ≤ …" warning. Phase 5 makes the estimate **drive** the refinement
//! instead. This module is the marking step for the lossless hybrid port
//! face, built from three pieces that already exist:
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
//!
//! A mode without an estimate (no refined counterpart matched, or the
//! refined solve failed) is reported as such and never marked: a **missing**
//! measurement stays distinct from a measured zero error, which is a mode
//! at or below the threshold.
//!
//! Not yet wired into [`super::driver`]: the union with the volume marks,
//! the feed grading depth, the Z₀ estimate and the lossy twin are the
//! remaining Phase 5 slices.
//!
//! [`mode_local_indicator`]: crate::analytic::port_mode_accuracy::mode_local_indicator

use crate::adapt::driver::dorfler_mark;
use crate::analytic::port_mode_accuracy::ModeAccuracy;
use crate::assembly::electrostatic::face_to_tet_map;
use crate::driven::ports::PortFaceError;
use crate::mesh::TetMesh;
use crate::vec3::sorted3;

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

/// Why port-accuracy-driven marking could not run.
#[derive(Debug, thiserror::Error)]
pub enum PortMarkingError {
    /// The port face is not a face of the volume mesh.
    #[error(transparent)]
    Face(#[from] PortFaceError),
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
        let marked: Vec<usize> = markings
            .iter()
            .filter_map(|marking| match marking {
                ModeMarking::AboveThreshold { tris, .. } => Some(tris),
                _ => None,
            })
            .flatten()
            .map(|&t| owners.tet_of_tri[t])
            .collect();
        self.modes.extend(markings);
        if !marked.is_empty() {
            self.tets.extend(marked);
            self.tets.sort_unstable();
            self.tets.dedup();
        }
        Ok(())
    }

    /// `true` when no tet is marked.
    pub fn is_empty(&self) -> bool {
        self.tets.is_empty()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic::port_mode_accuracy::NOMINAL_RATE;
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
}
