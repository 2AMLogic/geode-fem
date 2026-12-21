//! Resolve a [`ProblemSpec`] against its mesh into solver-ready inputs.
//!
//! This is the shared front half of `check`, `driven`, `eigen`,
//! `extract`, `capacitance` and `inductance`: parse the spec, validate it for the analysis it describes
//! ([`crate::spec::Analysis`]), load the tagged mesh
//! ([`geode_core::mesh::read_tagged_tet_mesh`]), bind every named physical
//! group, convert SI inputs to the solver's natural units, build the
//! PEC edge mask, derive the box-UPML inner walls and project wave-port
//! faces into their 2-D cross-sections (no modal solve) and, for a
//! capacitance spec, the terminal / ground conductor node sets, for an
//! inductance spec the current paths (conductor tets + source / sink
//! faces). `check` stops here; `driven` and `extract` hand the result to
//! the frequency sweep, `eigen` to the cavity eigensolve, `capacitance`
//! to the electrostatic solve, `inductance` to the magnetostatic solve.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use faer::c64;
use geode_core::assembly::current_path::triangle_node_components;
use geode_core::assembly::electrostatic::face_to_tet_map;
use geode_core::assembly::hcurl_space::HcurlSpace;
use geode_core::assembly::nedelec::tet_centroids;
use geode_core::constants::{C_M_PER_S, ETA_0_OHM};
use geode_core::driven::ports::{
    DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD, GuideAxialMesh, GuideScan, HybridPortFace,
    HybridWavePortOpts, LineImpedance, PortAccuracyOpts, PortFaceProjection, PortMedium,
    TM_GUARD_AXIAL_COEFF, TM_GUARD_LONG_GUIDE_KH, TM_GUARD_MARGIN, TM_GUARD_MEASURED_KH,
    TmCutoffEstimate, project_port_face, tm_evanescent_leak, tm_guard_axial_reach,
};
use geode_core::driven::solve::{SurfaceImpedanceModel, SurfaceRoughness};
use geode_core::elements::ElementOrder;
use geode_core::mesh::patch::box_upml_tensors;
use geode_core::mesh::periodic::{
    PeriodicMap, PeriodicMatchOptions, PeriodicPair, PeriodicTransform,
};
use geode_core::mesh::{
    TaggedTetMesh, TaggedTriMesh, pec_interior_mask_from_triangles, read_tagged_tet_mesh,
    tagged_tri::read_axisymmetric_tri_mesh,
};
use sha2::{Digest, Sha256};

use crate::dispersion::DispersionModel;
use crate::error::CliError;
use crate::spec::{
    Analysis, BlochPathSpec, BlochPointSpec, BlochSpec, DEFAULT_N_TERMINATION_EVANESCENT,
    DEFAULT_SENSITIVITY_MIN_REL_GAP, FrequencyUnit, ImpedanceDefinition, LumpedPortSpec,
    MeshGeometry, ProblemSpec, RoughnessSpec, SPEC_SCHEMA_VERSION, SensitivityParameterKind,
    ShapeMotion, SolverSpec, WavePortSpec,
};

/// How a volume region's permittivity was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialSource {
    /// Listed in the spec's `materials`.
    Spec,
    /// Not listed: vacuum `ε_r = 1`.
    DefaultVacuum,
    /// Listed with a `dispersion` model (issues #757, #761): the region's
    /// [`Region::eps_r`] is the model at its reference frequency (the
    /// Djordjevic–Sarkar `f_ref_hz`; the first solved frequency for Debye
    /// / Drude), and the solve uses `ε_r(f)` per frequency
    /// ([`Problem::eps_at`]).
    Dispersion,
}

/// A volume region with a frequency-dependent permittivity (issue #757).
#[derive(Debug, Clone)]
pub struct DispersiveRegion {
    /// Physical-group name.
    pub name: String,
    /// Numeric physical tag.
    pub tag: i32,
    /// The fitted model.
    pub model: DispersionModel,
    /// The spec block as given.
    pub spec: crate::spec::DispersionSpec,
}

/// One volume (3-D) or meridian surface (2-D axisymmetric) region after
/// resolution.
#[derive(Debug, Clone)]
pub struct Region {
    /// Physical-group name (or `"<untagged>"` for tag 0).
    pub name: String,
    /// Numeric physical tag.
    pub tag: i32,
    /// Tets in the region (`0` for 2-D triangle regions).
    pub n_tets: usize,
    /// Triangles in the region (`Some` for 2-D triangle regions, `None` for
    /// 3-D tet regions).
    pub n_triangles: Option<usize>,
    /// Applied complex relative permittivity (for a dispersive region,
    /// the model at its reference frequency `f_ref_hz`; for an
    /// anisotropic region the isotropic mean `tr(ε)/3` — the tensor is
    /// [`Region::eps_r_diag`]).
    pub eps_r: c64,
    /// Applied real relative permeability (`1` unless listed; for an
    /// anisotropic region the mean `tr(μ)/3` — see [`Region::mu_r_diag`]).
    pub mu_r: f64,
    /// Where `eps_r` / `mu_r` came from.
    pub source: MaterialSource,
    /// Diagonal anisotropic `ε_r` `[xx, yy, zz]` (issue #760), if given.
    pub eps_r_diag: Option<[c64; 3]>,
    /// Diagonal anisotropic `μ_r` `[xx, yy, zz]` (issue #760), if given.
    pub mu_r_diag: Option<[f64; 3]>,
    /// Volumetric conductivity in S/m (issue #1254; `0` unless listed).
    pub sigma_s_m: f64,
}

/// A resolved boundary group: tagged triangles (dim 2 in 3-D) or tagged line
/// elements (dim 1 in 2-D axisymmetric).
#[derive(Debug, Clone)]
pub struct Surface {
    /// Physical-group name.
    pub name: String,
    /// Numeric physical tag.
    pub tag: i32,
    /// Tagged triangles (populated for 3-D meshes).
    pub triangles: Vec<[u32; 3]>,
    /// Tagged boundary line elements (populated for 2-D axisymmetric meshes).
    pub lines: Vec<[u32; 2]>,
}

impl Surface {
    /// Sorted, deduplicated node indices belonging to this boundary (from its
    /// triangles in 3-D or its line elements in 2-D axisymmetric).
    pub fn distinct_nodes(&self) -> Vec<u32> {
        let mut nodes: Vec<u32> = self
            .triangles
            .iter()
            .flatten()
            .chain(self.lines.iter().flatten())
            .copied()
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        nodes
    }
}

/// One resolved periodic master/slave pair (Epic #837 Phase 4a).
#[derive(Debug, Clone)]
pub struct PeriodicPairSetup {
    /// The master face.
    pub master: Surface,
    /// The slave face.
    pub slave: Surface,
}

/// The resolved periodic boundary conditions: the pairs and the matched
/// map built at load time (so `check` and the solve see the same pairing
/// and the same snapped mesh).
#[derive(Debug, Clone)]
pub struct PeriodicSetup {
    /// The pairs, in spec order.
    pub pairs: Vec<PeriodicPairSetup>,
    /// The matched node / edge / face map.
    pub map: PeriodicMap,
}

impl PeriodicSetup {
    /// Whether the lattice has a nonzero translation component along each
    /// axis (`x`, `y`, `z`).
    pub fn periodic_axes(&self) -> [bool; 3] {
        let mut axes = [false; 3];
        for r in &self.map.report().pairs {
            for (a, d) in axes.iter_mut().zip(r.translation) {
                *a |= d.abs() > 1e-9 * norm3(r.translation);
            }
        }
        axes
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// One resolved Floquet port (Epic #837 Phase 4b).
#[derive(Debug, Clone)]
pub struct FloquetPortDef {
    /// The open face.
    pub surface: Surface,
    /// Real relative permittivity of the half-space beyond it.
    pub eps_r: f64,
    /// Evanescent termination rings.
    pub n_evanescent: usize,
}

/// The resolved Floquet-port analysis: the two ports and the incidence
/// angles to solve.
#[derive(Debug, Clone)]
pub struct FloquetSetup {
    /// The two open faces, in spec order.
    pub ports: [FloquetPortDef; 2],
    /// `(theta_deg, phi_deg)` per solved angle, in spec order (a scan is
    /// theta-major).
    pub angles: Vec<[f64; 2]>,
    /// Incident polarizations solved at every point.
    pub pols: Vec<geode_core::driven::floquet::FloquetPolarization>,
    /// Whether the spec is an `incidence` (single angle) or a `scan`.
    pub is_scan: bool,
    /// The fixed transverse wave vector of a `fixed_k_t` spec (then
    /// `angles` is empty).
    pub fixed_k_t: Option<[f64; 3]>,
}

/// A resolved `eigen.bloch` request.
#[derive(Debug, Clone, PartialEq)]
pub enum BlochTarget {
    /// One wave vector (rad per mesh length unit).
    Point([f64; 3]),
    /// A labelled k-path.
    Path {
        /// Labelled vertices.
        vertices: Vec<(String, [f64; 3])>,
        /// Samples per segment.
        points_per_segment: usize,
    },
}

/// A resolved Leontovich wall.
#[derive(Debug, Clone)]
pub struct Leontovich {
    /// The wall surface.
    pub surface: Surface,
    /// Conductivity in S/m (as given).
    pub sigma_s_m: f64,
    /// Conductivity in natural units `σ·η₀·L_unit` (1/length).
    pub sigma_natural: f64,
    /// Surface roughness as given (SI), if any (issue #758).
    pub roughness: Option<RoughnessSpec>,
    /// The roughness model in natural units (lengths `/ L_unit`, areas
    /// `/ L_unit²`), if any.
    pub roughness_natural: Option<SurfaceRoughness>,
}

impl Leontovich {
    /// The wall's surface-impedance model: [`SurfaceImpedanceModel::GoodConductor`]
    /// when smooth, [`SurfaceImpedanceModel::RoughConductor`] with a
    /// roughness block.
    pub fn model(&self) -> SurfaceImpedanceModel {
        match self.roughness_natural {
            None => SurfaceImpedanceModel::GoodConductor {
                sigma: self.sigma_natural,
            },
            Some(roughness) => SurfaceImpedanceModel::RoughConductor {
                sigma: self.sigma_natural,
                roughness,
            },
        }
    }

    /// The roughness loss factor `K` at a frequency (natural `k₀`), `None`
    /// for a smooth wall.
    pub fn roughness_k(&self, k0: f64) -> Option<f64> {
        self.roughness_natural
            .map(|r| r.loss_factor(k0, self.sigma_natural))
    }
}

/// Convert a spec roughness block (SI) to the solver's natural units.
pub(crate) fn roughness_natural(r: RoughnessSpec, length_unit_m: f64) -> SurfaceRoughness {
    match r {
        RoughnessSpec::Hammerstad { rms_m } => SurfaceRoughness::HammerstadJensen {
            rms: rms_m / length_unit_m,
        },
        RoughnessSpec::Huray {
            ball_radius_m,
            n_balls,
            tile_area_m2,
        } => SurfaceRoughness::Huray {
            ball_radius: ball_radius_m / length_unit_m,
            n_balls,
            tile_area: tile_area_m2 / (length_unit_m * length_unit_m),
        },
    }
}

/// A resolved matched box-UPML shell (`absorbing_regions` entry).
#[derive(Debug, Clone)]
pub struct UpmlRegion {
    /// Physical-group name.
    pub name: String,
    /// Numeric physical tag.
    pub tag: i32,
    /// Tets in the group.
    pub n_tets: usize,
    /// Tets of the group whose centroid lies beyond the inner wall (the
    /// ones actually stretched; `≥ 1`).
    pub n_tets_stretched: usize,
    /// Shell thickness (mesh units).
    pub thickness: f64,
    /// UPML strength σ₀ (natural units).
    pub sigma_0: f64,
    /// Inner-wall (air-box) low corner (mesh units).
    pub air_lo: [f64; 3],
    /// Inner-wall (air-box) high corner (mesh units).
    pub air_hi: [f64; 3],
}

/// A resolved wave port: the tagged face and its 2-D cross-section (the
/// modal solve happens at solve time).
#[derive(Debug, Clone)]
pub struct WavePortDef {
    /// The port surface.
    pub surface: Surface,
    /// The face projected into its local 2-D cross-section.
    pub projection: PortFaceProjection,
    /// Per-mode incident amplitudes (length = number of modes).
    pub a_inc: Vec<c64>,
    /// The homogeneous medium filling the guide at the face (issue #777).
    pub fill: PortFill,
    /// The TE-only guard's estimate of the face's lowest **TM** cutoff
    /// (geometric, rad per mesh length unit; issue #808). Wave ports carry
    /// TE modes only, so at order 1 `load` rejects any sweep frequency at
    /// or above the filled limit [`Problem::port_tm_limit_k0`], built on
    /// [`TmCutoffEstimate::guard_k_c`]; at order 2 the same limit is a
    /// warning (issue #2007) and the face value is the P2 one. Set by
    /// `load` (`None` only while it runs, and for a hybrid port).
    pub tm: Option<TmCutoffEstimate>,
    /// The TE-only guard's notes, one per line, set by `load`. At order 1
    /// (issues #824, #845): when the top sweep frequency resolves its
    /// wavelength in the fill with
    /// `k·h_n > √(TM_GUARD_MARGIN/TM_GUARD_AXIAL_COEFF)` along the guide
    /// (`h_n` the largest axial extent of a tet of the guide within three
    /// TM-cutoff wavelengths of the port,
    /// `PortFaceProjection::guide_axial_spacing`), the guard has widened
    /// its margin; when a coarser section of the guide beyond that window
    /// can carry a TM mode below the top sweep frequency, its evanescent
    /// leak at the port exceeds `TM_FAR_LEAK_WARN`. Each message says how
    /// far to refine. At order 2 (issue #2007) they are the guard's
    /// warn-only notes instead: a sweep at or above the TM limit, and
    /// [`TmCutoffEstimate::p2_resolution_warning`]. `geode check` /
    /// `driven` print each line on stderr and echo them in
    /// `wave_ports[].tm_warning`; at order 2 they are also in the
    /// report's `warnings[]` ([`Problem::tm_guard_warnings`]).
    pub tm_warning: Option<String>,
    /// `--touchstone` reference impedance in ohms (issue #775); validated
    /// finite and `> 0` when given, required only by `--touchstone`.
    pub reference_ohm: Option<f64>,
    /// The **hybrid** route of this port (issue #807): `Some` for an
    /// inhomogeneous face or a face with a floating conductor, whose modes
    /// are re-solved per frequency by the mixed `E_t`–`E_z` pencil; `None`
    /// for a geometric (homogeneous TE) port. Set by `load`.
    pub hybrid: Option<HybridPortDef>,
}

/// Why a wave port is routed to the hybrid path (issue #807).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridRoute {
    /// The face touches more than one material.
    Inhomogeneous,
    /// The face carries a floating conductor (strip, sheet or carved hole)
    /// whose quasi-TEM mode the TE-only geometric path cannot represent.
    InteriorConductor,
    /// Both.
    InhomogeneousWithInteriorConductor,
}

impl HybridRoute {
    /// The report spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::Inhomogeneous => "inhomogeneous",
            Self::InteriorConductor => "interior_conductor",
            Self::InhomogeneousWithInteriorConductor => "inhomogeneous_with_interior_conductor",
        }
    }
}

/// A wave port on the hybrid path (issue #807): its face (per-triangle `ε`
/// from the tets it bounds, the volume PEC mask applied) and solver
/// options, resolved by `load`.
#[derive(Debug, Clone)]
pub struct HybridPortDef {
    /// Why the port is hybrid.
    pub route: HybridRoute,
    /// The port face, built from the volume: real `ε` for a lossless fixed
    /// fill, complex `ε` (at the reference frequency for a dispersive fill)
    /// otherwise.
    pub face: HybridPortFace,
    /// Some face triangle bounds a lossy tet (`Im ε_r ≠ 0`), or a
    /// dispersive one: the complex-symmetric port pencil.
    pub lossy: bool,
    /// Some face triangle bounds a dispersive tet: the face `ε(ω)` is
    /// re-read from the volume at every frequency.
    pub dispersive: bool,
    /// Solver options, with the CLI defaults applied
    /// ([`crate::spec::HybridPortSpec`]).
    pub opts: HybridWavePortOpts,
    /// `true` when the default termination count was reduced to fit the
    /// face (`opts.n_termination_evanescent` holds the value used).
    pub termination_clamped: bool,
    /// The line-impedance definition of the channels; `None` on a face
    /// without a floating conductor (no line impedance exists).
    pub impedance_definition: Option<ImpedanceDefinition>,
    /// Some conductor of the face is a zero-thickness PEC **sheet** (an
    /// interior face made PEC through the volume's edge mask), not a
    /// carved-out boundary: the face has fewer conductors without the
    /// interior PEC. The adaptive loop classifies boundary faces only, so
    /// it can neither eliminate the sheet nor rebuild this conductor
    /// (issue #1898).
    pub sheet_conductor: bool,
}

/// The homogeneous medium filling a wave port's guide (issue #777),
/// resolved from every volume tet touching the port face: all of them
/// share one material (by value), its transverse `ε` / `μ` blocks are
/// isotropic, and none is a stretched `absorbing_regions` tet. Evaluate
/// it with [`Problem::port_medium`] / [`Problem::port_medium_at`].
#[derive(Debug, Clone)]
pub struct PortFill {
    /// A tet touching the face (every touching tet has its material).
    pub tet: usize,
    /// Physical groups of the touching tets, sorted.
    pub groups: Vec<String>,
    /// For an anisotropic fill, the global axis along the port normal
    /// (the other two diagonal components are the equal transverse ones);
    /// `None` when `ε` and `μ` are isotropic.
    pub normal_axis: Option<usize>,
    /// The touching tets differ in material (issue #807): the face is
    /// inhomogeneous and the port goes to the hybrid path; [`Self::tet`] is
    /// then just one of them (every touching tet is isotropic with
    /// `μ_r = 1` and `Re ε_r > 0` over the sweep).
    pub inhomogeneous: bool,
}

/// A resolved lumped port.
#[derive(Debug, Clone)]
pub struct Port {
    /// The port surface.
    pub surface: Surface,
    /// Unit gap direction.
    pub e_hat: [f64; 3],
    /// Port width (mesh units).
    pub width: f64,
    /// Gap length (mesh units).
    pub length: f64,
    /// `true` if width/length were derived from the tagged faces.
    pub geometry_derived: bool,
    /// Resistance in ohms.
    pub resistance_ohm: f64,
    /// Incident voltage.
    pub v_inc: c64,
}

/// One frequency point in both SI and natural units.
#[derive(Debug, Clone, Copy)]
pub struct Frequency {
    /// Frequency in Hz.
    pub hz: f64,
    /// Natural-unit `k₀ = ω/c` in rad per mesh length unit (the solver ω).
    pub k0: f64,
}

/// A resolved `eigen` section.
#[derive(Debug, Clone, Copy)]
pub struct EigenTarget {
    /// Physical modes requested.
    pub n_modes: usize,
    /// The shift frequency in SI and natural units.
    pub shift: Frequency,
    /// Lanczos basis size.
    pub max_iters: usize,
    /// Lanczos tolerance.
    pub tol: f64,
    /// Per-mode relative-residual acceptance bound.
    pub residual_tol: f64,
}

impl EigenTarget {
    /// The Lanczos shift `σ = k₀²` in `(rad / mesh length unit)²`.
    pub fn sigma(&self) -> f64 {
        self.shift.k0 * self.shift.k0
    }
}

/// Where the `L₀` anchors of an extract spec come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorSource {
    /// The spec's `frequencies` (no `extract.anchor_frequencies`).
    Frequencies,
    /// `extract.anchor_frequencies`.
    AnchorFrequencies,
}

impl AnchorSource {
    /// Spec field name, as used in reports.
    pub fn name(self) -> &'static str {
        match self {
            AnchorSource::Frequencies => "frequencies",
            AnchorSource::AnchorFrequencies => "anchor_frequencies",
        }
    }
}

/// A resolved `extract` section.
#[derive(Debug, Clone)]
pub struct ExtractTarget {
    /// Indices into [`Problem::frequencies`] of the distinct `L₀` anchor
    /// frequencies, ascending (`≥ 2`).
    pub anchors: Vec<usize>,
    /// Where the anchors came from.
    pub source: AnchorSource,
    /// Optional relative convergence gate on the `L₀` consistency
    /// estimate.
    pub l0_rel_tol: Option<f64>,
}

/// One conductor of a capacitance spec (a terminal or a ground surface).
#[derive(Debug, Clone)]
pub struct Conductor {
    /// The conductor surface.
    pub surface: Surface,
    /// The distinct mesh nodes of its triangles, ascending (the Dirichlet
    /// node set of the electrostatic solve).
    pub nodes: Vec<u32>,
}

/// A resolved `capacitance` section.
#[derive(Debug, Clone)]
pub struct CapacitanceTarget {
    /// Terminals, in spec (= matrix row/column) order.
    pub terminals: Vec<Conductor>,
    /// Ground (0 V reference) surfaces, in spec order.
    pub ground: Vec<Conductor>,
    /// Union of every ground surface's nodes, ascending.
    pub ground_nodes: Vec<u32>,
}

impl CapacitanceTarget {
    /// Number of distinct Dirichlet-pinned nodes (terminals + ground;
    /// pairwise disjoint by construction).
    pub fn n_pinned(&self) -> usize {
        self.ground_nodes.len() + self.terminals.iter().map(|t| t.nodes.len()).sum::<usize>()
    }
}

/// A resolved `conduction` section (issue #1479).
#[derive(Debug, Clone)]
pub struct ConductionTarget {
    /// Terminals, in spec (= matrix row/column) order.
    pub terminals: Vec<Conductor>,
    /// Optional lumped series resistance (Ω) per terminal.
    pub r_ext: Vec<Option<f64>>,
    /// Per-element conductivity (S/m), zero in unlisted (insulating) regions.
    pub sigma_s_m: Vec<f64>,
}

/// A fixed-temperature surface of a thermal / self-heating spec.
#[derive(Debug, Clone)]
pub struct FixedTemperature {
    /// The surface and its distinct nodes (the Dirichlet node set).
    pub conductor: Conductor,
    /// Prescribed temperature (K).
    pub temperature_k: f64,
}

/// One resolved volume region of a thermal / self-heating spec.
#[derive(Debug, Clone)]
pub struct HeatRegion {
    /// Physical-group name.
    pub name: String,
    /// Numeric physical tag.
    pub tag: i32,
    /// Number of tets.
    pub n_tets: usize,
}

/// A resolved `thermal` section (issue #1804).
#[derive(Debug, Clone)]
pub struct ThermalTarget {
    /// Fixed-temperature surfaces, in spec order.
    pub fixed: Vec<FixedTemperature>,
    /// Volume regions, in spec order.
    pub regions: Vec<HeatRegion>,
    /// Per-tet thermal conductivity (W/m/K).
    pub k_w_m_k: Vec<f64>,
    /// Per-tet volumetric heat source (W/m³).
    pub q_w_m3: Vec<f64>,
}

/// Per-tet resistivity law `σ = σ_ref / (1 + α (T − T_ref))`.
#[derive(Debug, Clone, Copy)]
pub struct SigmaLaw {
    /// Conductivity at `t_ref_k` (S/m).
    pub sigma_ref_s_m: f64,
    /// Resistivity temperature coefficient (1/K).
    pub alpha_per_k: f64,
    /// Reference temperature (K).
    pub t_ref_k: f64,
}

/// A resolved `self_heating` section (issue #1804).
#[derive(Debug, Clone)]
pub struct SelfHeatingTarget {
    /// Voltage-driven terminals, in spec order.
    pub terminals: Vec<Conductor>,
    /// Terminal voltages (V), parallel to `terminals`.
    pub voltages_v: Vec<f64>,
    /// Fixed-temperature surfaces, in spec order.
    pub fixed: Vec<FixedTemperature>,
    /// Uniform initial temperature (K).
    pub t_initial_k: f64,
    /// Volume regions, in spec order.
    pub regions: Vec<HeatRegion>,
    /// Per-tet conductivity law.
    pub sigma_law: Vec<SigmaLaw>,
    /// Per-tet thermal conductivity (W/m/K).
    pub k_w_m_k: Vec<f64>,
}

/// A named volume region (`materials[]` group) of an `eqs` spec, over which
/// the mean field is reported (issue #1494).
#[derive(Debug, Clone)]
pub struct EqsRegionTarget {
    /// Material physical-group name.
    pub name: String,
    /// Element indices: tets in 3-D, triangles on an axisymmetric meridian
    /// mesh.
    pub tets: Vec<usize>,
}

/// Time-domain or frequency-domain mode of a resolved `eqs` section.
#[derive(Debug, Clone)]
pub enum EqsMode {
    /// θ-method transient with `n_steps` steps of `dt` seconds.
    Transient {
        /// Time step (s).
        dt: f64,
        /// Number of steps (the most a pulse-train run takes).
        n_steps: usize,
        /// θ-method weight.
        theta: f64,
        /// The periodic pulse-train driver, when `transient.pulse_train`
        /// is given (issue #1978).
        pulse_train: Option<EqsPulseTrainTarget>,
    },
    /// Small-signal admittance at these frequencies (Hz).
    Frequencies(Vec<f64>),
}

/// A resolved `eqs` section (issue #1494).
#[derive(Debug, Clone)]
pub struct EqsTarget {
    /// Driven terminals, in spec (= report) order.
    pub terminals: Vec<Conductor>,
    /// Floating conductors, in spec order.
    pub floating: Vec<Conductor>,
    /// Drive waveform per terminal (`Some` in transient mode).
    pub waveforms: Vec<Option<crate::spec::WaveformSpec>>,
    /// Per-element (tet, or axisymmetric meridian triangle) absolute
    /// permittivity (F/m; vacuum in unlisted regions).
    pub eps_f_m: Vec<f64>,
    /// Per-element conductivity (S/m); `0` in unlisted regions.
    pub sigma_s_m: Vec<f64>,
    /// `materials[]` volume groups, for the per-region field report.
    pub regions: Vec<EqsRegionTarget>,
    /// Transient or admittance (admittance: 3-D meshes only, issue #1977).
    pub mode: EqsMode,
}

/// One sampled boundary group of a `transient.pulse_train` block: its
/// free nodes are the interface sample nodes (issue #1978).
#[derive(Debug, Clone)]
pub struct EqsSampleSet {
    /// Physical-group name.
    pub name: String,
    /// Sorted, deduplicated free nodes of the group.
    pub nodes: Vec<u32>,
}

/// A resolved `transient.pulse_train` block (issue #1978).
#[derive(Debug, Clone)]
pub struct EqsPulseTrainTarget {
    /// Period `T` (s): that of the terminals' `pulse_train` waveforms.
    pub period: f64,
    /// Time steps per period.
    pub steps_per_period: usize,
    /// Sampled boundary groups, in spec order.
    pub samples: Vec<EqsSampleSet>,
    /// Sorted, deduplicated free nodes of every sampled group, in the
    /// order the core samples them.
    pub sample_nodes: Vec<u32>,
    /// Convergence tolerance (V) on the per-cycle change.
    pub tol_v: f64,
    /// Cycle limit.
    pub max_cycles: usize,
}

/// One resolved open current path of an inductance spec.
#[derive(Debug, Clone)]
pub struct CurrentPath {
    /// Path name (matrix row/column label).
    pub name: String,
    /// Conductor volume physical-group name.
    pub conductor_group: String,
    /// Conductor volume physical tag.
    pub conductor_tag: i32,
    /// Per-tet membership of the conductor volume (length `n_tets`).
    pub conductor: Vec<bool>,
    /// Tets in the conductor volume.
    pub n_conductor_tets: usize,
    /// Source (current-in) face.
    pub source: Surface,
    /// Sink (current-out) face.
    pub sink: Surface,
    /// Distinct source-face nodes, ascending.
    pub source_nodes: Vec<u32>,
    /// Distinct sink-face nodes, ascending.
    pub sink_nodes: Vec<u32>,
}

/// A resolved `inductance` section.
#[derive(Debug, Clone)]
pub struct InductanceTarget {
    /// Current paths, in spec (= matrix row/column) order.
    pub paths: Vec<CurrentPath>,
}

/// One resolved sensitivity design parameter (issue #707).
#[derive(Debug, Clone)]
pub struct SensitivityParameter {
    /// Volume physical-group name.
    pub physical_group: String,
    /// Which material property.
    pub kind: SensitivityParameterKind,
    /// Index into [`Problem::regions`] (= the design-region label of
    /// [`SensitivityTarget::region_of_tet`]).
    pub region: usize,
    /// The parameter's value at which the gradient is taken (`Re ε_r`,
    /// `ε″ = −Im ε_r`, `tan δ`, `ν_r = 1/μ_r` or `μ_r` of the region; a
    /// shape parameter's value in metres).
    pub value: f64,
    /// Shape parameters (issue #883): the motion (`region` is then
    /// `usize::MAX` and `physical_group` the moving groups, comma-joined).
    pub shape: Option<ShapeParameterDef>,
    /// Wall parameters (issue #1330): the Leontovich wall and its
    /// parameter (`region` is then `usize::MAX`, `physical_group` the
    /// wall's group; `value` is in SI).
    pub wall: Option<WallParameterDef>,
    /// Dispersion-model parameters (issue #1259): which parameter of the
    /// group's `dispersion` model (`value` is its value in the model's own
    /// unit).
    pub dispersion: Option<DispersionParameterDef>,
}

/// A resolved `kind = "dispersion"` sensitivity parameter (issue #1259).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispersionParameterDef {
    /// The model parameter.
    pub param: crate::spec::DispersionParameter,
    /// Debye pole index (`delta_eps` / `tau_s`); `0` otherwise.
    pub pole: usize,
}

/// The resolved `sensitivity` section (issue #707).
#[derive(Debug, Clone)]
pub struct SensitivityTarget {
    /// Design parameters, in spec order.
    pub parameters: Vec<SensitivityParameter>,
    /// Per-tet design-region label: the tet's index into
    /// [`Problem::regions`] (regions sorted by tag), so every volume
    /// region is a design region and the library's per-region gradient
    /// vector is indexed like `regions`.
    pub region_of_tet: Vec<usize>,
    /// Number of design regions (`regions.len()`).
    pub n_regions: usize,
    /// Eigen specs: mode indices to differentiate (empty otherwise).
    pub modes: Vec<usize>,
    /// Eigen specs: simple-eigenvalue gap threshold.
    pub min_rel_gap: f64,
    /// `(relative_step, tolerance)` of the FD self-check, if requested.
    pub fd_check: Option<(f64, f64)>,
    /// Driven specs: the N-port S-matrix path (issue #883) rather than the
    /// legacy one-lumped-port `|S11|²` one.
    pub n_port: bool,
    /// N-port path: the differentiated observables, in spec order.
    pub observables: Vec<ObservableDef>,
    /// Driven specs: indices into [`Problem::frequencies`] to differentiate
    /// (ascending; every frequency by default).
    pub frequency_indices: Vec<usize>,
}

/// A resolved shape parameter (issue #883).
#[derive(Debug, Clone)]
pub struct ShapeParameterDef {
    /// Report name.
    pub name: String,
    /// The library motion (unit axis).
    pub motion: geode_core::driven::s_sensitivity::GroupMotion,
    /// The spec motion.
    pub shape_motion: ShapeMotion,
    /// Pinned groups.
    pub pinned: Vec<String>,
    /// Length scale of the FD step (mesh units): the stretch extent, else
    /// the moving nodes' bounding-box size.
    pub fd_length: f64,
}

/// A resolved Leontovich-wall parameter (issue #1330).
#[derive(Debug, Clone)]
pub struct WallParameterDef {
    /// Index into [`Problem::leontovich`] (= the library's wall index,
    /// [`crate::driven::impedance_walls`] lists those walls first).
    pub wall: usize,
    /// The library parameter.
    pub param: geode_core::driven::solve::WallParam,
    /// `dθ_natural/dθ_SI`: the factor taking the library's natural-unit
    /// derivative to the reported SI one (`η₀·L_unit` for `σ`, `1/L_unit`
    /// for a length, `L_unit²` for the sphere density).
    pub si_factor: f64,
    /// Unit of the parameter in the report.
    pub unit: &'static str,
}

/// One resolved driven observable (issue #883).
#[derive(Debug, Clone)]
pub struct ObservableDef {
    /// What is differentiated.
    pub quantity: crate::spec::ObservableQuantity,
    /// The S entries (`[i, j]`): one for `s`, the summed ones for
    /// `s_sum_sq`; empty for a port-mode quantity.
    pub entries: Vec<[usize; 2]>,
    /// The real form of the complex value (`mag_sq` for `s_sum_sq`).
    pub form: crate::spec::ObservableForm,
    /// Port-mode quantities: the wave-port index.
    pub wave_port: Option<usize>,
    /// Port-mode quantities: the port's reported channel.
    pub mode: usize,
    /// Report label.
    pub label: String,
    /// Unit of the value.
    pub unit: &'static str,
}

/// A fully resolved problem, ready for `check` reporting or a solve.
#[derive(Debug, Clone)]
pub struct Problem {
    /// Spec as parsed.
    pub spec: ProblemSpec,
    /// The spec's solver with the default `solver.preconditioner = "auto"`
    /// resolved to `ams` or `jacobi` (issue #930); [`Problem::solver`].
    pub resolved_solver: SolverSpec,
    /// The warning raised when `"auto"` resolved to `jacobi` rather than
    /// `ams` (issue #930): why, and the preconditioner used. Reported in
    /// `warnings[]` (kind `"preconditioner_fallback"`) and on stderr.
    pub preconditioner_fallback: Option<String>,
    /// Absolute-or-as-given path of the mesh file actually read.
    pub mesh_path: PathBuf,
    /// Hex SHA-256 of the mesh file bytes.
    pub mesh_sha256: String,
    /// Tagged 3-D tetrahedral mesh (empty when `tagged_tri` is `Some`).
    pub tagged: TaggedTetMesh,
    /// Tagged 2-D axisymmetric `(r, z)` meridian triangle mesh (`Some` when
    /// `spec.mesh.geometry == MeshGeometry::Axisymmetric`, `None` for 3-D).
    pub tagged_tri: Option<TaggedTriMesh>,
    /// Global edge table (`mesh.edges()`).
    pub edges: Vec<[u32; 2]>,
    /// Per-edge PEC interior mask (`true` = kept DOF). For an inductance
    /// spec it also eliminates the current paths' source / sink faces
    /// (PEC contacts).
    pub pec_mask: Vec<bool>,
    /// The order-1 per-edge PEC interior mask on the same mesh. Equals
    /// [`Problem::pec_mask`] at order 1; at order 2 it is the edge mask the
    /// order-1 comparison solve (`accuracy.order_estimate`, issue #1265)
    /// needs, since `pec_mask` is then over the p=2 DOFs.
    pub pec_mask_p1: Vec<bool>,
    /// Element order actually solved (issue #1265). At order 2 `pec_mask`
    /// is the kept-DOF mask over [`Problem::hcurl_space`] (length
    /// `2·n_edges + 2·n_faces`), not an edge mask.
    pub element_order: ElementOrder,
    /// The order-2 H(curl) space (`None` at order 1).
    pub hcurl_space: Option<HcurlSpace>,
    /// Per-tet complex relative permittivity (dispersive regions at their
    /// reference frequency; the solve uses [`Problem::eps_at`]).
    pub eps: Vec<c64>,
    /// Per-tet volumetric conductivity in natural units `σ·η₀·L_unit`
    /// (1/length; issue #1254). **Empty** when no material lists a
    /// positive `conductivity_s_m` — see [`Problem::sigma`].
    pub sigma_tet: Vec<f64>,
    /// Dispersive regions, in spec order (issue #757; empty when every
    /// material is constant).
    pub dispersion: Vec<DispersiveRegion>,
    /// Per-tet real relative permeability (all `1` unless an inductance
    /// spec lists `mu_r`; the mean `tr(μ)/3` in a `mu_r_diag` region).
    pub mu_r: Vec<f64>,
    /// Per-tet diagonal `ε_r` of `eps_r_diag` regions (issue #760; `None`
    /// elsewhere, where [`Problem::eps`] applies). Empty when no material
    /// has `eps_r_diag`. [`Problem::eps`] holds `tr(ε)/3` for these tets
    /// (reporting / field export only).
    pub eps_diag: Vec<Option<[c64; 3]>>,
    /// Per-tet diagonal `μ_r` of `mu_r_diag` regions (issue #760; `None`
    /// elsewhere). Empty when no material has `mu_r_diag`.
    pub mu_diag: Vec<Option<[f64; 3]>>,
    /// Volume regions, sorted by tag.
    pub regions: Vec<Region>,
    /// PEC surfaces.
    pub pec: Vec<Surface>,
    /// Leontovich walls.
    pub leontovich: Vec<Leontovich>,
    /// Silver-Müller absorbing walls.
    pub silver_muller: Vec<Surface>,
    /// Matched box-UPML shells, in spec order.
    pub upml: Vec<UpmlRegion>,
    /// Per-tet index into [`Problem::upml`] (`None` = not in any shell).
    /// Empty when there is no UPML.
    pub upml_of_tet: Vec<Option<usize>>,
    /// Lumped ports, in spec order.
    pub ports: Vec<Port>,
    /// Wave ports, in spec order.
    pub wave_ports: Vec<WavePortDef>,
    /// Frequencies to solve: spec order for a driven spec; for an
    /// extract spec the ascending union of `frequencies` and
    /// `extract.anchor_frequencies` with duplicates collapsed; empty for
    /// an eigen spec.
    pub frequencies: Vec<Frequency>,
    /// Which analysis the spec describes.
    pub analysis: Analysis,
    /// The resolved `eigen` section (eigen specs only).
    pub eigen: Option<EigenTarget>,
    /// The resolved `extract` section (extract specs only).
    pub extract: Option<ExtractTarget>,
    /// The resolved `capacitance` section (capacitance specs only).
    pub capacitance: Option<CapacitanceTarget>,
    /// The resolved `inductance` section (inductance specs only).
    pub inductance: Option<InductanceTarget>,
    /// The resolved `conduction` section (conduction specs only).
    pub conduction: Option<ConductionTarget>,
    /// The resolved `eqs` section (eqs specs only).
    pub eqs: Option<EqsTarget>,
    /// The resolved `thermal` section (thermal specs only).
    pub thermal: Option<ThermalTarget>,
    /// The resolved `self_heating` section (self-heating specs only).
    pub self_heating: Option<SelfHeatingTarget>,
    /// The resolved `sensitivity` section, if present (issue #707).
    pub sensitivity: Option<SensitivityTarget>,
    /// Final-level per-tet error indicator `η_T`, parallel to
    /// `tagged.mesh.tets`, set only by an `adaptive_mesh` driven run
    /// (issue #1267); exported as the `eta` cell array of the field `.vtu`.
    pub adaptive_eta: Option<Vec<f64>>,
    /// Per wave port, the mesh size and `max_modes` of its hybrid face on
    /// the spec's own (pre-adaptation) mesh; empty unless an `adaptive_mesh` run built
    /// this problem. Drives the "auto-refined port" wording of the
    /// port-accuracy warnings (Epic #835 Phase 5).
    pub adaptive_port_h0: Vec<Option<(f64, usize)>>,
    /// The resolved periodic boundary pairs (`boundary_conditions.periodic`;
    /// `None` when the spec lists none).
    pub periodic: Option<PeriodicSetup>,
    /// The resolved `eigen.bloch` request (`None` for a cavity eigen
    /// spec).
    pub bloch: Option<BlochTarget>,
    /// The resolved Floquet-port analysis (`None` without
    /// `floquet_ports`).
    pub floquet: Option<FloquetSetup>,
}

impl Problem {
    /// Number of edge DOFs kept after PEC elimination.
    pub fn n_interior(&self) -> usize {
        self.pec_mask.iter().filter(|&&keep| keep).count()
    }

    /// Solver selection from the spec, with the default
    /// `solver.preconditioner = "auto"` resolved (issue #930): never
    /// [`crate::spec::PreconditionerSpec::Auto`].
    pub fn solver(&self) -> SolverSpec {
        self.resolved_solver
    }

    /// The `"preconditioner_fallback"` report warning (issue #930), if the
    /// default `"auto"` preconditioner resolved to `jacobi`, printed on
    /// stderr as `warning: …` like every report warning.
    pub fn preconditioner_warnings(&self) -> Vec<crate::report::WarningResult> {
        self.preconditioner_fallback
            .iter()
            .map(|message| {
                eprintln!("warning: {message}");
                crate::report::WarningResult {
                    kind: "preconditioner_fallback",
                    wave_port: None,
                    physical_group: None,
                    message: message.clone(),
                }
            })
            .collect()
    }

    /// Metres per mesh length unit.
    pub fn length_unit_m(&self) -> f64 {
        self.spec.mesh.length_unit_m
    }

    /// `true` when this problem uses a 2-D axisymmetric `(r, z)` meridian
    /// triangle mesh (`mesh.geometry = "axisymmetric"`).
    pub fn is_axisymmetric(&self) -> bool {
        self.tagged_tri.is_some()
    }

    /// Node count of the active mesh (3-D tet mesh or 2-D triangle mesh).
    pub fn n_mesh_nodes(&self) -> usize {
        self.tagged_tri
            .as_ref()
            .map_or_else(|| self.tagged.mesh.n_nodes(), |t| t.mesh.n_nodes())
    }

    /// Whether the frequency-domain Nédélec operator of this problem is
    /// complex — a lossy `ε_r` (`Im ≠ 0`) or `absorbing_regions`. For an
    /// eigen spec this selects the complex-symmetric (lossy / open)
    /// quasi-mode pencil over the real symmetric lossless one (issue #706).
    pub fn has_complex_materials(&self) -> bool {
        !self.upml.is_empty()
            || self.eps.iter().any(|e| e.im != 0.0)
            || self
                .eps_diag
                .iter()
                .flatten()
                .flatten()
                .any(|e| e.im != 0.0)
    }

    /// Whether any material is diagonal-anisotropic (`eps_r_diag` /
    /// `mu_r_diag`, issue #760).
    pub fn is_anisotropic(&self) -> bool {
        !self.eps_diag.is_empty() || !self.mu_diag.is_empty()
    }

    /// Whether the wave (Nédélec) operator needs per-tet constitutive
    /// tensors ([`Problem::material_tensors`]) rather than the scalar
    /// `ε_r`: `absorbing_regions` and / or an anisotropic material.
    pub fn needs_tensor_materials(&self) -> bool {
        !self.upml.is_empty() || self.is_anisotropic()
    }

    /// Per-tet real diagonal `(ε, ν = 1/μ)` for the lossless eigen pencil
    /// of an anisotropic spec (`Re ε_r` of scalar tets on all three axes,
    /// `ν = 1` outside `mu_r_diag` regions).
    #[allow(clippy::type_complexity)]
    pub fn real_diagonal_materials(&self) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let eps = (0..self.eps.len())
            .map(|t| match self.eps_diag.get(t).copied().flatten() {
                Some(d) => d.map(|e| e.re),
                None => [self.eps[t].re; 3],
            })
            .collect();
        let nu = (0..self.eps.len())
            .map(|t| match self.mu_diag.get(t).copied().flatten() {
                Some(m) => m.map(|m| 1.0 / m),
                None => [1.0 / self.mu_r[t]; 3],
            })
            .collect();
        (eps, nu)
    }

    /// Per-tet diagonal `μ_r` (`[μ_r; 3]` outside `mu_r_diag` regions) for
    /// the anisotropic magnetostatic assembly.
    pub fn mu_r_diagonal(&self) -> Vec<[f64; 3]> {
        (0..self.mu_r.len())
            .map(|t| {
                self.mu_diag
                    .get(t)
                    .copied()
                    .flatten()
                    .unwrap_or([self.mu_r[t]; 3])
            })
            .collect()
    }

    /// Whether the driven operator's materials depend on frequency —
    /// `absorbing_regions` (the stretch carries `1/k₀`) or a dispersive
    /// material (issue #757) — so the sweep re-assembles it per frequency.
    pub fn is_frequency_dependent(&self) -> bool {
        !self.upml.is_empty() || !self.dispersion.is_empty()
    }

    /// The per-tet natural-unit conductivity the driven operator takes
    /// (`None` when no material is conducting, so a σ-free spec calls the
    /// library exactly as before).
    pub fn sigma(&self) -> Option<&[f64]> {
        (!self.sigma_tet.is_empty()).then_some(self.sigma_tet.as_slice())
    }

    /// Per-tet complex relative permittivity at `hz` (Hz): borrows
    /// [`Problem::eps`] when no material is dispersive, else a copy with
    /// every dispersive region's tets set to its model's `ε_r(hz)`.
    pub fn eps_at(&self, hz: f64) -> Cow<'_, [c64]> {
        if self.dispersion.is_empty() {
            return Cow::Borrowed(&self.eps);
        }
        let mut eps = self.eps.clone();
        for d in &self.dispersion {
            let e = d.model.eps(hz);
            for (slot, &t) in eps.iter_mut().zip(&self.tagged.tet_physical_tags) {
                if t == d.tag {
                    *slot = e;
                }
            }
        }
        Cow::Owned(eps)
    }

    /// The [`PortMedium`] filling wave port `w` at `hz` (issue #777): the
    /// fill's transverse `ε_t` (its dispersive model at `hz`, else the
    /// constant `ε_r`), transverse `μ_t` and axial `μ_n`. A vacuum fill
    /// is exactly [`PortMedium::VACUUM`].
    pub fn port_medium_at(&self, w: &WavePortDef, hz: f64) -> PortMedium {
        self.port_medium_impl(w, Some(hz))
    }

    /// [`Problem::port_medium_at`] with a dispersive fill at its
    /// reference frequency (the `ε_r` that [`Problem::eps`] and
    /// `regions[].eps_r` hold).
    pub fn port_medium(&self, w: &WavePortDef) -> PortMedium {
        self.port_medium_impl(w, None)
    }

    /// Print the load-time warnings (issues #824, #845: a wave port's
    /// coarse axial mesh; issue #2007: the order-2 TM guard) on stderr, one
    /// `warning: …` line each.
    pub fn print_load_warnings(&self) {
        for w in &self.wave_ports {
            for m in w.tm_warning.iter().flat_map(|m| m.lines()) {
                eprintln!("warning: {m}");
            }
        }
    }

    /// The TE-only guard's notes at `element_order = 2` (issue #2007) as
    /// report warnings, one `tm_guard` entry per line of a geometric
    /// port's [`WavePortDef::tm_warning`]: a sweep at or above the port's
    /// TM limit, which the order-1 guard rejects, and the library's p=2
    /// resolution note. The guard is warn-only at order 2 (the #905 / #958
    /// ruling), so the notes belong in `warnings[]`. Empty at order 1,
    /// where the guard's notes stay in `wave_ports[].tm_warning` and its
    /// limit is an error. Already printed by [`Self::print_load_warnings`].
    pub fn tm_guard_warnings(&self) -> Vec<crate::report::WarningResult> {
        if self.hcurl_space.is_none() {
            return Vec::new();
        }
        self.wave_ports
            .iter()
            .enumerate()
            .filter_map(|(i, w)| {
                let lines = w.tm.as_ref().and(w.tm_warning.as_deref())?;
                Some(lines.lines().map(move |m| crate::report::WarningResult {
                    kind: "tm_guard",
                    wave_port: Some(i),
                    physical_group: Some(w.surface.name.clone()),
                    message: m.to_string(),
                }))
            })
            .flatten()
            .collect()
    }

    /// The TE-only guard's filled TM limit `k₀` of wave port `w` (issue
    /// #808) with a dispersive fill at its reference frequency (as
    /// [`Problem::port_medium`]): [`TmCutoffEstimate::guard_k_c`]` /
    /// √(Re ε_n·μ_t)`, i.e. the guard margin (`TM_GUARD_MARGIN`, widened
    /// on a coarse axial mesh at the port, issue #824) below the
    /// estimated filled TM cutoff. `None` when the face carries no TM mode (no free `E_z`
    /// node); `load` has already rejected a fill without a TM cutoff and,
    /// at order 1, any sweep reaching the limit (a warning at order 2).
    pub fn port_tm_limit_k0(&self, w: &WavePortDef) -> Option<f64> {
        let k_c = w.tm?.guard_k_c();
        if !k_c.is_finite() {
            return None;
        }
        let t = w.fill.tet;
        let eps_n = match self.eps_diag.get(t).copied().flatten() {
            Some(d) => transverse_and_normal(d, w.fill.normal_axis).1,
            None => self.eps[t],
        };
        self.port_medium(w).tm_cutoff_k0(eps_n, k_c)
    }

    fn port_medium_impl(&self, w: &WavePortDef, hz: Option<f64>) -> PortMedium {
        let t = w.fill.tet;
        let tag = self.tagged.tet_physical_tags[t];
        let eps_t = match self.eps_diag.get(t).copied().flatten() {
            Some(d) => transverse_and_normal(d, w.fill.normal_axis).0,
            None => match (hz, self.dispersion.iter().find(|d| d.tag == tag)) {
                (Some(hz), Some(d)) => d.model.eps(hz),
                _ => self.eps[t],
            },
        };
        let (mu_t, mu_n) = match self.mu_diag.get(t).copied().flatten() {
            Some(m) => transverse_and_normal(m, w.fill.normal_axis),
            None => (self.mu_r[t], self.mu_r[t]),
        };
        PortMedium { eps_t, mu_t, mu_n }
    }

    /// Rebuild every hybrid wave port's face from the current mesh nodes and
    /// [`Problem::eps`] (issue #883): the finite-difference self-check of a
    /// sensitivity moves nodes / changes a region's `ε_r` and re-runs the
    /// shipped forward, whose hybrid faces must follow — exactly as
    /// [`load`] builds them (lossy when a face tet is lossy or dispersive).
    ///
    /// # Errors
    ///
    /// `invalid_spec` if a face no longer builds (a degenerate morph).
    pub fn rebuild_hybrid_faces(&mut self) -> Result<(), CliError> {
        let mesh = &self.tagged.mesh;
        for w in &mut self.wave_ports {
            let Some(h) = &mut w.hybrid else { continue };
            let faces = &w.surface.triangles;
            let lossy = h.dispersive
                || h.face
                    .tet_of_tri
                    .iter()
                    .flatten()
                    .any(|&t| self.eps[t].im != 0.0);
            let face = if lossy {
                HybridPortFace::from_volume_lossy(mesh, faces, &self.eps)
            } else {
                let re: Vec<f64> = self.eps.iter().map(|e| e.re).collect();
                HybridPortFace::from_volume(mesh, faces, &re)
            }
            .and_then(|f| f.with_interior_pec(&self.edges, &self.pec_mask_p1))
            .map_err(|e| {
                invalid(format!(
                    "wave port `{}`: hybrid port face (rebuilt for the sensitivity check): {e}",
                    w.surface.name
                ))
            })?;
            h.face = face;
            h.lossy = lossy;
        }
        Ok(())
    }

    /// Each dispersive region's `(name, ε_r(hz))`, in spec order.
    pub fn dispersive_eps(&self, hz: f64) -> Vec<(&str, c64)> {
        self.dispersion
            .iter()
            .map(|d| (d.name.as_str(), d.model.eps(hz)))
            .collect()
    }

    /// Per-tet constitutive tensors `(ε, ν)` at natural frequency `k0`
    /// for [`DrivenMaterials::MatchedUpml`] / the tensor eigen pencils:
    /// `ε = ε_r·Λ`, `ν = Λ⁻¹·μ_r⁻¹` with the box stretch `Λ` of the tet's
    /// `absorbing_regions` shell ([`box_upml_tensors`]) and `Λ = I`
    /// elsewhere — the formula of
    /// `geode_core::mesh::PatchFixture::matched_upml_materials`, keyed by
    /// the spec's regions instead of a fixed tag. `ε_r` is the tet's
    /// `eps_r_diag` (issue #760) or else the scalar `eps[t]` (`eps` is the
    /// per-tet `ε_r` at this frequency, [`Problem::eps_at`]); `μ_r` is the
    /// tet's `mu_r_diag` or `1`. `Λ` is diagonal, so the products are
    /// diagonal-times-diagonal (the uniaxial PML of an anisotropic medium,
    /// exactly). `centroids` is `tet_centroids(&self.tagged.mesh)` — only
    /// read for tets in a shell, so it may be empty without UPML (`k0` is
    /// then unused too).
    ///
    /// [`DrivenMaterials::MatchedUpml`]: geode_core::driven::solve::DrivenMaterials::MatchedUpml
    #[allow(clippy::type_complexity)]
    pub fn material_tensors(
        &self,
        eps: &[c64],
        centroids: &[[f64; 3]],
        k0: f64,
    ) -> (Vec<[[c64; 3]; 3]>, Vec<[[c64; 3]; 3]>) {
        let zero = c64::new(0.0, 0.0);
        let one = c64::new(1.0, 0.0);
        let mut identity = [[zero; 3]; 3];
        for (k, row) in identity.iter_mut().enumerate() {
            row[k] = one;
        }
        let n = eps.len();
        let mut eps_t = Vec::with_capacity(n);
        let mut nu_t = Vec::with_capacity(n);
        for (t, &eps_r) in eps.iter().enumerate() {
            let (lam, lam_inv) = match self.upml_of_tet.get(t).copied().flatten() {
                Some(i) => {
                    let r = &self.upml[i];
                    box_upml_tensors(centroids[t], r.air_lo, r.air_hi, r.thickness, r.sigma_0, k0)
                }
                None => (identity, identity),
            };
            eps_t.push(match self.eps_diag.get(t).copied().flatten() {
                None => lam.map(|row| row.map(|v| v * eps_r)),
                Some(d) => std::array::from_fn(|i| std::array::from_fn(|j| d[i] * lam[i][j])),
            });
            nu_t.push(match self.mu_diag.get(t).copied().flatten() {
                None => lam_inv,
                Some(m) => {
                    std::array::from_fn(|i| std::array::from_fn(|j| lam_inv[i][j] * (1.0 / m[j])))
                }
            });
        }
        (eps_t, nu_t)
    }
}

/// Parse a spec file: `.toml` → TOML, anything else → JSON.
pub fn read_spec(path: &Path) -> Result<ProblemSpec, CliError> {
    let raw = std::fs::read_to_string(path).map_err(|err| CliError::Io {
        path: path.to_path_buf(),
        err,
    })?;
    let is_toml = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
    let parsed: Result<ProblemSpec, String> = if is_toml {
        toml::from_str(&raw).map_err(|e| e.to_string())
    } else {
        serde_json::from_str(&raw).map_err(|e| e.to_string())
    };
    let spec = parsed.map_err(|message| CliError::SpecParse {
        path: path.to_path_buf(),
        message,
    })?;
    if spec.schema_version != SPEC_SCHEMA_VERSION {
        return Err(CliError::SchemaVersion(spec.schema_version));
    }
    Ok(spec)
}

fn invalid(msg: impl Into<String>) -> CliError {
    CliError::InvalidSpec(msg.into())
}

/// Whether an analysis kind has an order-2 path in the CLI (issue #1265).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2Support {
    /// Order 2 runs (subject to the per-feature rejections of
    /// [`validate_element_order`]).
    Supported,
    /// Order 2 is rejected; the string names the feature and what unblocks it.
    Unsupported(&'static str),
}

/// The single order-2 support table: one entry per [`Analysis`] kind. The
/// match is exhaustive, so a new analysis cannot be added without choosing.
pub fn p2_support(analysis: Analysis) -> P2Support {
    match analysis {
        Analysis::Driven | Analysis::Eigen => P2Support::Supported,
        Analysis::Extract => P2Support::Unsupported(
            "`extract` specs are not wired to the order-2 driven sweep yet (Epic #836 Phase 5 follow-up)",
        ),
        Analysis::Capacitance => P2Support::Unsupported(
            "`capacitance` specs have no CLI order-2 path: the electrostatic solve is scalar P1 \
             (the scalar P2 kernels exist in the library but are not wired to the CLI)",
        ),
        Analysis::Conduction => P2Support::Unsupported(
            "`conduction` specs have no CLI order-2 path: the DC conduction solve is scalar P1",
        ),
        Analysis::Eqs => P2Support::Unsupported(
            "`eqs` specs have no CLI order-2 path: the EQS solve is scalar P1",
        ),
        Analysis::Thermal | Analysis::SelfHeating => P2Support::Unsupported(
            "`thermal` / `self_heating` specs have no CLI order-2 path: the heat solve is scalar P1",
        ),
        Analysis::Inductance => P2Support::Unsupported(
            "`inductance` specs have no CLI order-2 path: the magnetostatic P2 kernels are not \
             wired to the CLI",
        ),
    }
}

/// Every physical group a spec names, resolved to its mesh tag.
///
/// The columns hold plain `i32`: [`resolve_group_tags`] returns `Err`
/// unless every one of them resolved, so nothing downstream has to unwrap.
///
/// `sensitivity` is the sole exception, and its `None` is a value rather
/// than a failure: a shape or wall parameter binds no volume group, so
/// there is no name to resolve. `resolve_sensitivity` returns early for
/// those kinds, and the column stays `Option<i32>` to carry the
/// distinction.
struct GroupTags {
    material: Vec<i32>,
    pec: Vec<i32>,
    leontovich: Vec<i32>,
    port: Vec<i32>,
    silver_muller: Vec<i32>,
    wave: Vec<i32>,
    periodic: Vec<[i32; 2]>,
    upml: Vec<i32>,
    floquet: Vec<i32>,
    capacitance_terminal: Vec<i32>,
    capacitance_ground: Vec<i32>,
    conduction_terminal: Vec<i32>,
    eqs_terminal: Vec<i32>,
    eqs_floating: Vec<i32>,
    eqs_sample: Vec<i32>,
    heat_region: Vec<i32>,
    heat_fixed: Vec<i32>,
    heat_terminal: Vec<i32>,
    inductance_path: Vec<[i32; 3]>,
    sensitivity: Vec<Option<i32>>,
}

/// The resolved material tables: the per-tet vectors the assembler reads,
/// the dispersive regions, the per-region summary the report prints, and
/// the per-tag conductivity the conduction / EQS phases index.
struct MaterialTables {
    eps: Vec<c64>,
    mu_r: Vec<f64>,
    sigma_tet: Vec<f64>,
    eps_diag: Vec<Option<[c64; 3]>>,
    mu_diag: Vec<Option<[f64; 3]>>,
    dispersion: Vec<DispersiveRegion>,
    regions: Vec<Region>,
    sigma_by_tag: BTreeMap<i32, f64>,
}

/// Per-tet SI conductivity (S/m), zero outside every conducting region.
///
/// Both the conduction and the EQS phase assemble from this; a spec
/// describes one analysis, so only ever one of them calls it.
fn sigma_si_per_tet(tet_physical_tags: &[i32], sigma_by_tag: &BTreeMap<i32, f64>) -> Vec<f64> {
    sigma_si_per_tag(tet_physical_tags, sigma_by_tag)
}

/// Per-element SI conductivity (S/m) from the element's physical tag: the
/// listed value, `0` for an unlisted (insulating) region.
fn sigma_si_per_tag(element_tags: &[i32], sigma_by_tag: &BTreeMap<i32, f64>) -> Vec<f64> {
    element_tags
        .iter()
        .map(|t| sigma_by_tag.get(t).copied().unwrap_or(0.0))
        .collect()
}

/// The PEC mask and, at order 2, the H(curl) space it is taken over.
///
/// A current path's source and sink are PEC contacts too — the current
/// enters and leaves through the return conductor there — so they join the
/// spec's own PEC surfaces in the mask.
struct PecMask {
    edges: Vec<[u32; 2]>,
    /// The edge mask at order 1; at order 2 the kept-DOF mask over
    /// [`PecMask::hcurl_space`] (issue #1265).
    pec_mask: Vec<bool>,
    /// The edge mask, whatever the order.
    pec_mask_p1: Vec<bool>,
    element_order: ElementOrder,
    hcurl_space: Option<HcurlSpace>,
}

/// Parse, validate and resolve the spec at `spec_path` (no solve).
///
/// The spec is validated for the analysis it describes
/// ([`ProblemSpec::analysis`]); `expect` (the running subcommand's
/// analysis, `None` for `check`) must match it — checked before the
/// mesh is read.
pub fn load(spec_path: &Path, expect: Option<Analysis>) -> Result<Problem, CliError> {
    let spec = read_spec(spec_path)?;
    let spec_dir = spec_path.parent().unwrap_or_else(|| Path::new("."));
    load_parsed(spec, spec_dir, expect)
}

/// [`load`] for an already-parsed spec (`geode mesh` validates its
/// starter spec this way, issue #720): a relative `mesh.path` is resolved
/// against `spec_dir`.
pub fn load_parsed(
    spec: ProblemSpec,
    spec_dir: &Path,
    expect: Option<Analysis>,
) -> Result<Problem, CliError> {
    if spec.schema_version != SPEC_SCHEMA_VERSION {
        return Err(CliError::SchemaVersion(spec.schema_version));
    }
    let sections: Vec<&str> = [
        ("eigen", spec.eigen.is_some()),
        ("extract", spec.extract.is_some()),
        ("capacitance", spec.capacitance.is_some()),
        ("inductance", spec.inductance.is_some()),
        ("conduction", spec.conduction.is_some()),
        ("eqs", spec.eqs.is_some()),
        ("thermal", spec.thermal.is_some()),
        ("self_heating", spec.self_heating.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, present)| present.then_some(name))
    .collect();
    if sections.len() > 1 {
        return Err(invalid(format!(
            "a spec describes one analysis: it cannot have more than one of the `eigen` / \
             `extract` / `capacitance` / `inductance` / `conduction` / `eqs` / `thermal` / `self_heating` sections (found `{}`)",
            sections.join("` and `")
        )));
    }
    let analysis = spec.analysis();
    if let Some(want) = expect
        && want != analysis
    {
        return Err(invalid(wrong_subcommand(want, analysis)));
    }
    validate_element_order(&spec)?;

    // `adaptive_mesh` is rejected on the wrong analysis before any mesh
    // work (issue #1267).
    validate_adaptive_mesh(&spec, analysis)?;

    // ---- scalar validation (before touching the mesh) ----------------
    let axisymmetric_ok = matches!(
        analysis,
        Analysis::Capacitance | Analysis::Conduction | Analysis::Eqs
    );
    if spec.mesh.geometry == MeshGeometry::Axisymmetric && !axisymmetric_ok {
        return Err(invalid(format!(
            "mesh.geometry = \"axisymmetric\" is currently supported only for `capacitance`, \
             `conduction` and transient `eqs` specs (got a `{}` spec)",
            analysis.name()
        )));
    }
    let lu = spec.mesh.length_unit_m;
    if !(lu.is_finite() && lu > 0.0) {
        return Err(invalid(format!(
            "mesh.length_unit_m must be finite and > 0 (got {lu})"
        )));
    }
    validate_materials(&spec, analysis)?;
    validate_leontovich(&spec)?;
    match analysis {
        Analysis::Driven | Analysis::Extract => validate_driven(&spec, analysis)?,
        Analysis::Eigen => validate_eigen(&spec)?,
        Analysis::Capacitance => validate_capacitance(&spec)?,
        Analysis::Inductance => validate_inductance(&spec)?,
        Analysis::Conduction => validate_conduction(&spec)?,
        Analysis::Eqs => validate_eqs(&spec)?,
        Analysis::Thermal | Analysis::SelfHeating => validate_heat(&spec)?,
    }
    validate_sensitivity(&spec, analysis)?;
    validate_sweep(&spec, analysis)?;
    validate_open_boundaries(&spec)?;
    validate_floquet(&spec, analysis)?;
    let bloch = validate_periodic(&spec, analysis)?;
    validate_surface_roles(&spec)?;
    // Duplicate / conflicting surface roles were rejected above
    // (`validate_surface_roles`).
    validate_lumped_ports(&spec)?;
    let raw_freqs = match &spec.frequencies {
        Some(f) => f.expand().map_err(invalid)?,
        None => Vec::new(),
    };
    // Frequencies to solve (SI + natural units) and, for an extract spec,
    // the resolved L₀ anchors — all scalar, before the mesh is read.
    let mut frequencies: Vec<Frequency> = match &spec.frequencies {
        Some(fs) => raw_freqs
            .iter()
            .map(|&f| to_frequency(f, fs.unit, lu))
            .collect(),
        None => Vec::new(),
    };
    let extract = match &spec.extract {
        Some(x) => {
            let (target, solved) = resolve_extract(x, frequencies, lu)?;
            frequencies = solved;
            Some(target)
        }
        None => None,
    };
    let ams_material_conflict = validate_ams_materials(&spec, &frequencies)?;
    let eigen = spec.eigen.as_ref().map(|e| EigenTarget {
        n_modes: e.n_modes,
        shift: to_frequency(e.shift, e.unit, lu),
        max_iters: e.max_iters,
        tol: e.tol,
        residual_tol: e.residual_tol,
    });

    // ---- mesh --------------------------------------------------------
    let mesh_path = if spec.mesh.path.is_absolute() {
        spec.mesh.path.clone()
    } else {
        spec_dir.join(&spec.mesh.path)
    };
    let bytes = std::fs::read(&mesh_path).map_err(|err| CliError::Io {
        path: mesh_path.clone(),
        err,
    })?;
    let mesh_sha256 = hex(&Sha256::digest(&bytes));
    if spec.mesh.geometry == MeshGeometry::Axisymmetric {
        return load_axisymmetric_problem(spec, analysis, mesh_path, mesh_sha256, &bytes);
    }
    let mut tagged = read_tagged_tet_mesh(&bytes).map_err(|err| CliError::Mesh {
        path: mesh_path.clone(),
        err,
    })?;

    // ---- resolve every named group, collecting all failures ----------
    let tags = resolve_group_tags(&spec, &tagged)?;

    // ---- periodic pairs (Epic #837 Phase 4a) -------------------------
    // Matched before anything reads node coordinates: a near match snaps
    // the slave nodes onto the exact translated images (the mesh is then
    // exactly periodic; the warning reaches the report), and a mismatch
    // fails here for `check` and the solve alike.
    let periodic = if spec.boundary_conditions.periodic.is_empty() {
        None
    } else {
        Some(build_periodic(
            &spec.boundary_conditions.periodic,
            &tags.periodic,
            &mut tagged,
        )?)
    };

    // Faces (sorted node triples) of the tet mesh, built on first use.
    let tet_faces = std::cell::OnceCell::new();
    let surface = |name: &str, tag: i32, role: &str| -> Result<Surface, CliError> {
        let triangles = tagged.triangles_with_tag(tag);
        if triangles.is_empty() {
            return Err(invalid(format!(
                "{role} surface `{name}` has no tagged triangles in the mesh"
            )));
        }
        // Surface integrals (Leontovich, Silver-Müller, ports) need every
        // triangle to be a face of the tet mesh; a dangling one has no
        // edges in the global edge table (issue #721). A PEC triangle
        // only masks edges, so a dangling one is a no-op, not an error.
        if role != "pec" {
            let faces = tet_faces.get_or_init(|| sorted_tet_faces(&tagged.mesh.tets));
            let dangling = triangles
                .iter()
                .filter(|t| !faces.contains(&sorted3(t)))
                .count();
            if dangling > 0 {
                return Err(invalid(format!(
                    "{role} surface `{name}`: {dangling} of its {} triangles are not a face \
                     of any tet (a surface dangling outside the meshed volume)",
                    triangles.len()
                )));
            }
        }
        Ok(Surface {
            name: name.to_string(),
            tag,
            triangles,
            lines: Vec::new(),
        })
    };

    // ---- materials ---------------------------------------------------
    let MaterialTables {
        eps,
        mu_r,
        sigma_tet,
        eps_diag,
        mu_diag,
        dispersion,
        regions,
        sigma_by_tag,
    } = resolve_materials(&spec, &tags.material, &tagged, &frequencies, lu)?;

    // ---- boundary conditions -----------------------------------------
    let pec = spec
        .boundary_conditions
        .pec
        .iter()
        .zip(&tags.pec)
        .map(|(n, t)| surface(n, *t, "pec"))
        .collect::<Result<Vec<_>, _>>()?;
    let leontovich = spec
        .boundary_conditions
        .leontovich
        .iter()
        .zip(&tags.leontovich)
        .map(|(l, t)| {
            Ok(Leontovich {
                surface: surface(&l.physical_group, *t, "leontovich")?,
                sigma_s_m: l.conductivity_s_m,
                sigma_natural: l.conductivity_s_m * ETA_0_OHM * lu,
                roughness: l.roughness,
                roughness_natural: l.roughness.map(|r| roughness_natural(r, lu)),
            })
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    let silver_muller = spec
        .boundary_conditions
        .silver_muller
        .iter()
        .zip(&tags.silver_muller)
        .map(|(n, t)| surface(n, *t, "silver_muller"))
        .collect::<Result<Vec<_>, _>>()?;

    // ---- matched box-UPML shells -------------------------------------
    let (upml, upml_of_tet) = resolve_upml(&spec, &tags.upml, &tagged)?;

    // ---- ports -------------------------------------------------------
    let ports = resolve_lumped_ports(&spec.ports, &tags.port, &tagged, &surface)?;

    let floquet = resolve_floquet(&spec, &tags.floquet, &surface)?;

    let port_materials = PortMaterials {
        tagged: &tagged,
        eps: &eps,
        eps_diag: &eps_diag,
        mu_diag: &mu_diag,
        mu_r: &mu_r,
        sigma_tet: &sigma_tet,
        dispersion: &dispersion,
        frequencies: &frequencies,
        upml: &upml,
        upml_of_tet: &upml_of_tet,
    };
    let conductor_edges = conductor_edge_set(&pec, &leontovich);
    let mut wave_ports = resolve_wave_ports(
        &spec.wave_ports,
        spec.element_order,
        &tags.wave,
        &port_materials,
        &surface,
    )?;

    // ---- capacitance conductors --------------------------------------
    let capacitance = match &spec.capacitance {
        Some(c) => Some(resolve_capacitance(
            c,
            &tags.capacitance_terminal,
            &tags.capacitance_ground,
            &surface,
        )?),
        None => None,
    };

    // ---- conduction terminals ----------------------------------------
    let conduction = match &spec.conduction {
        Some(c) => {
            let sigma = sigma_si_per_tet(&tagged.tet_physical_tags, &sigma_by_tag);
            Some(resolve_conduction(
                c,
                &tags.conduction_terminal,
                sigma,
                &surface,
            )?)
        }
        None => None,
    };

    // ---- eqs terminals / floating conductors ---------------------------
    let eqs = match &spec.eqs {
        Some(e) => {
            let eps_f_m: Vec<f64> = eps
                .iter()
                .map(|x| x.re * geode_core::assembly::electrostatic::EPS_0)
                .collect();
            let sigma = sigma_si_per_tet(&tagged.tet_physical_tags, &sigma_by_tag);
            let regions: Vec<EqsRegionTarget> = spec
                .materials
                .iter()
                .zip(&tags.material)
                .map(|(m, tag)| {
                    let tag = *tag;
                    EqsRegionTarget {
                        name: m.physical_group.clone(),
                        tets: tagged
                            .tet_physical_tags
                            .iter()
                            .enumerate()
                            .filter_map(|(i, t)| (*t == tag).then_some(i))
                            .collect(),
                    }
                })
                .collect();
            Some(resolve_eqs(
                e,
                &tags.eqs_terminal,
                &tags.eqs_floating,
                &tags.eqs_sample,
                eps_f_m,
                sigma,
                regions,
                &surface,
            )?)
        }
        None => None,
    };

    // ---- thermal / self-heating regions and surfaces -----------------
    let thermal = match &spec.thermal {
        Some(t) => Some(resolve_thermal(t, &tags, &tagged, &surface)?),
        None => None,
    };
    let self_heating = match &spec.self_heating {
        Some(h) => Some(resolve_self_heating(h, &tags, &tagged, &surface)?),
        None => None,
    };

    // ---- inductance current paths ------------------------------------
    let inductance = match &spec.inductance {
        Some(ind) => Some(resolve_inductance(
            ind,
            &tags.inductance_path,
            &tagged,
            &pec,
            &surface,
        )?),
        None => None,
    };

    // ---- PEC mask ----------------------------------------------------
    let PecMask {
        edges,
        pec_mask,
        pec_mask_p1,
        element_order,
        hcurl_space,
    } = build_pec_mask(&spec, &tagged, &pec, inductance.as_ref())?;
    // The port routing reads the PEC set per edge: the order-1 edge mask,
    // which is `pec_mask` itself at order 1 (the p=2 mask at order 2 is
    // over the space's DOFs; its edge entries say the same thing, issue
    // #2007).
    route_wave_ports(
        &spec,
        &mut wave_ports,
        &port_materials,
        &silver_muller,
        &edges,
        &pec_mask_p1,
        &conductor_edges,
    )?;
    if let SolverSpec::Iterative {
        preconditioner: crate::spec::PreconditionerSpec::Ams,
        ..
    } = spec.solver
    {
        check_ams_floating_pec(&tagged.mesh.nodes, &pec)?;
    }
    let (resolved_solver, preconditioner_fallback) =
        resolve_auto_preconditioner(spec.solver, ams_material_conflict, !upml.is_empty(), || {
            check_ams_floating_pec(&tagged.mesh.nodes, &pec).is_err()
        });

    // ---- sensitivity design parameters -------------------------------
    let sensitivity = match &spec.sensitivity {
        Some(sens) => Some(resolve_sensitivity(
            sens,
            &tags.sensitivity,
            &regions,
            &tagged,
            spec.analysis(),
            &SensitivityContext {
                n_port: is_n_port_sensitivity(&spec),
                n_lumped: ports.len(),
                wave_ports: &wave_ports,
                frequencies: &frequencies,
                length_unit_m: spec.mesh.length_unit_m,
                leontovich: &leontovich,
                dispersion: &dispersion,
            },
        )?),
        None => None,
    };

    Ok(Problem {
        spec,
        resolved_solver,
        preconditioner_fallback,
        mesh_path,
        mesh_sha256,
        tagged,
        tagged_tri: None,
        edges,
        pec_mask,
        pec_mask_p1,
        element_order,
        hcurl_space,
        eps,
        sigma_tet,
        dispersion,
        mu_r,
        eps_diag,
        mu_diag,
        regions,
        pec,
        leontovich,
        silver_muller,
        upml,
        upml_of_tet,
        ports,
        wave_ports,
        frequencies,
        analysis,
        eigen,
        extract,
        capacitance,
        inductance,
        conduction,
        eqs,
        thermal,
        self_heating,
        sensitivity,
        adaptive_eta: None,
        adaptive_port_h0: Vec::new(),
        periodic,
        bloch,
        floquet,
    })
}

/// Resolve an axisymmetric (`mesh.geometry = "axisymmetric"`) spec against a
/// tagged 2-D `(r, z)` meridian triangle mesh: dim-2 triangle regions carry
/// materials and dim-1 boundary curves carry terminals / ground electrodes.
///
/// Designed to be shared across axisymmetric scalar analyses (`capacitance`,
/// `conduction` and transient `eqs`).
fn load_axisymmetric_problem(
    spec: ProblemSpec,
    analysis: Analysis,
    mesh_path: PathBuf,
    mesh_sha256: String,
    bytes: &[u8],
) -> Result<Problem, CliError> {
    let tagged_tri = read_axisymmetric_tri_mesh(bytes).map_err(|err| CliError::Mesh {
        path: mesh_path.clone(),
        err,
    })?;

    // Resolve every named physical group (dim 2 = material regions,
    // dim 1 = boundary curves), collecting all misses in one error.
    let mut missing: Vec<String> = Vec::new();
    let mut resolve = |dim: i32, name: &str, role: &str| -> Option<i32> {
        let tag = tagged_tri.physical_group_tag(dim, name);
        if tag.is_none() {
            missing.push(format!("`{name}` (dim {dim}, {role})"));
        }
        tag
    };
    let material_tags: Vec<Option<i32>> = spec
        .materials
        .iter()
        .map(|m| resolve(2, &m.physical_group, "material"))
        .collect();
    let (cap_terminal_tags, cap_ground_tags): (Vec<Option<i32>>, Vec<Option<i32>>) =
        match &spec.capacitance {
            Some(c) => (
                c.terminals
                    .iter()
                    .map(|n| resolve(1, n, "capacitance terminal"))
                    .collect(),
                c.ground
                    .iter()
                    .map(|n| resolve(1, n, "capacitance ground"))
                    .collect(),
            ),
            None => (Vec::new(), Vec::new()),
        };
    let (eqs_terminal_tags, eqs_floating_tags, eqs_sample_tags) = match &spec.eqs {
        Some(e) => (
            e.terminals
                .iter()
                .map(|t| resolve(1, &t.name, "eqs terminal"))
                .collect::<Vec<Option<i32>>>(),
            e.floating
                .iter()
                .map(|n| resolve(1, n, "eqs floating conductor"))
                .collect::<Vec<Option<i32>>>(),
            e.transient
                .iter()
                .filter_map(|t| t.pulse_train.as_ref())
                .flat_map(|p| &p.samples)
                .map(|n| resolve(1, n, "eqs sample"))
                .collect::<Vec<Option<i32>>>(),
        ),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let conduction_tags = spec
        .conduction
        .iter()
        .flat_map(|c| &c.terminals)
        .map(|name| resolve(1, name, "conduction terminal"))
        .collect();
    if !missing.is_empty() {
        let available = tagged_tri
            .physical_groups
            .iter()
            .map(|((dim, _), name)| format!("`{name}` (dim {dim})"))
            .collect();
        return Err(CliError::UnresolvedGroups { missing, available });
    }
    let resolved = |tags: Vec<Option<i32>>| -> Vec<i32> {
        tags.into_iter()
            .map(|t| t.expect("every unresolved group was collected into `missing` above"))
            .collect()
    };
    let material_tags = resolved(material_tags);
    let cap_terminal_tags = resolved(cap_terminal_tags);
    let cap_ground_tags = resolved(cap_ground_tags);
    let eqs_terminal_tags = resolved(eqs_terminal_tags);
    let eqs_floating_tags = resolved(eqs_floating_tags);
    let eqs_sample_tags = resolved(eqs_sample_tags);

    // Resolve per-triangle materials (dim-2 physical groups; unlisted default to vacuum).
    let mut eps_by_tag: BTreeMap<i32, c64> = BTreeMap::new();
    let mut sigma_by_tag: BTreeMap<i32, f64> = BTreeMap::new();
    for (m, &tag) in spec.materials.iter().zip(&material_tags) {
        if let Some(s) = m.conductivity_s_m.filter(|&s| s > 0.0) {
            sigma_by_tag.insert(tag, s);
        }
        let eps = c64::new(m.eps_r[0], m.eps_r[1]);
        if eps_by_tag.insert(tag, eps).is_some() {
            return Err(invalid(format!(
                "material for `{}` listed more than once",
                m.physical_group
            )));
        }
    }
    let vacuum = c64::new(1.0, 0.0);
    let eps: Vec<c64> = tagged_tri
        .tri_physical_tags
        .iter()
        .map(|t| eps_by_tag.get(t).copied().unwrap_or(vacuum))
        .collect();
    let mu_r = vec![1.0; tagged_tri.mesh.n_tris()];

    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &t in &tagged_tri.tri_physical_tags {
        *counts.entry(t).or_default() += 1;
    }
    let regions: Vec<Region> = counts
        .into_iter()
        .map(|(tag, n_tris)| {
            let name = tagged_tri
                .physical_groups
                .get(&(2, tag))
                .cloned()
                .unwrap_or_else(|| "<untagged>".to_string());
            let (eps_r, source) = match eps_by_tag.get(&tag) {
                Some(&e) => (e, MaterialSource::Spec),
                None => (vacuum, MaterialSource::DefaultVacuum),
            };
            Region {
                name,
                tag,
                n_tets: 0,
                n_triangles: Some(n_tris),
                eps_r,
                mu_r: 1.0,
                source,
                eps_r_diag: None,
                mu_r_diag: None,
                sigma_s_m: sigma_by_tag.get(&tag).copied().unwrap_or(0.0),
            }
        })
        .collect();

    // Resolve dim-1 boundary curves, checking every line belongs to a triangle edge.
    let boundary = |name: &str, tag: i32, role: &str| -> Result<Surface, CliError> {
        let lines = tagged_tri.lines_with_tag(tag);
        if lines.is_empty() {
            return Err(invalid(format!(
                "{role} boundary `{name}` has no tagged line elements in the mesh"
            )));
        }
        let dangling = tagged_tri.dangling_lines(&lines);
        if dangling > 0 {
            return Err(invalid(format!(
                "{role} boundary `{name}`: {dangling} of its {} line element(s) are not an edge \
                 of any triangle (a boundary dangling outside the meshed region)",
                lines.len()
            )));
        }
        if lines.iter().any(|line| {
            line.iter()
                .all(|&node| tagged_tri.mesh.nodes[node as usize][0] == 0.0)
        }) {
            return Err(invalid(format!(
                "{role} boundary `{name}` contains a line on the symmetry axis with zero revolved area"
            )));
        }
        Ok(Surface {
            name: name.to_string(),
            tag,
            triangles: Vec::new(),
            lines,
        })
    };

    let capacitance = match &spec.capacitance {
        Some(c) => Some(resolve_capacitance(
            c,
            &cap_terminal_tags,
            &cap_ground_tags,
            &boundary,
        )?),
        None => None,
    };

    // ---- eqs terminals / floating conductors ---------------------------
    let eqs = match &spec.eqs {
        Some(e) => {
            let eps_f_m: Vec<f64> = eps
                .iter()
                .map(|x| x.re * geode_core::assembly::electrostatic::EPS_0)
                .collect();
            let sigma = sigma_si_per_tag(&tagged_tri.tri_physical_tags, &sigma_by_tag);
            let regions: Vec<EqsRegionTarget> = spec
                .materials
                .iter()
                .zip(&material_tags)
                .map(|(m, &tag)| EqsRegionTarget {
                    name: m.physical_group.clone(),
                    tets: tagged_tri
                        .tri_physical_tags
                        .iter()
                        .enumerate()
                        .filter_map(|(i, t)| (*t == tag).then_some(i))
                        .collect(),
                })
                .collect();
            Some(resolve_eqs(
                e,
                &eqs_terminal_tags,
                &eqs_floating_tags,
                &eqs_sample_tags,
                eps_f_m,
                sigma,
                regions,
                &boundary,
            )?)
        }
        None => None,
    };

    let conduction = match &spec.conduction {
        Some(c) => {
            let sigma = tagged_tri
                .tri_physical_tags
                .iter()
                .map(|tag| sigma_by_tag.get(tag).copied().unwrap_or(0.0))
                .collect();
            Some(resolve_conduction(
                c,
                &resolved(conduction_tags),
                sigma,
                &boundary,
            )?)
        }
        None => None,
    };

    let edges = tagged_tri.mesh.edges();
    let resolved_solver = spec.solver;

    Ok(Problem {
        spec,
        resolved_solver,
        preconditioner_fallback: None,
        mesh_path,
        mesh_sha256,
        tagged: TaggedTetMesh::default(),
        tagged_tri: Some(tagged_tri),
        edges,
        pec_mask: Vec::new(),
        pec_mask_p1: Vec::new(),
        element_order: ElementOrder::P1,
        hcurl_space: None,
        eps,
        sigma_tet: Vec::new(),
        dispersion: Vec::new(),
        mu_r,
        eps_diag: Vec::new(),
        mu_diag: Vec::new(),
        regions,
        pec: Vec::new(),
        leontovich: Vec::new(),
        silver_muller: Vec::new(),
        upml: Vec::new(),
        upml_of_tet: Vec::new(),
        ports: Vec::new(),
        wave_ports: Vec::new(),
        frequencies: Vec::new(),
        analysis,
        eigen: None,
        extract: None,
        capacitance,
        inductance: None,
        conduction,
        eqs,
        thermal: None,
        self_heating: None,
        sensitivity: None,
        adaptive_eta: None,
        adaptive_port_h0: Vec::new(),
        periodic: None,
        bloch: None,
        floquet: None,
    })
}

/// The `invalid_spec` message for running a spec under the wrong
/// subcommand.
fn wrong_subcommand(want: Analysis, got: Analysis) -> String {
    let what = match got {
        Analysis::Driven => {
            "a driven spec (no `eigen`, `extract`, `capacitance` or `inductance` section)"
        }
        Analysis::Eigen => "an eigen spec (it has an `eigen` section)",
        Analysis::Extract => "an extract spec (it has an `extract` section)",
        Analysis::Capacitance => "a capacitance spec (it has a `capacitance` section)",
        Analysis::Inductance => "an inductance spec (it has an `inductance` section)",
        Analysis::Conduction => "a conduction spec (it has a `conduction` section)",
        Analysis::Eqs => "an eqs spec (it has an `eqs` section)",
        Analysis::Thermal => "a thermal spec (it has a `thermal` section)",
        Analysis::SelfHeating => "a self-heating spec (it has a `self_heating` section)",
    };
    let fix = match want {
        Analysis::Driven => "drop the analysis section for a plain driven sweep",
        Analysis::Eigen => "`geode eigen` needs an `eigen` section",
        Analysis::Extract => {
            "`geode extract` needs an `extract` section (`\"extract\": {}` for the defaults)"
        }
        Analysis::Capacitance => {
            "`geode capacitance` needs a `capacitance` section (`terminals` + `ground`) and no \
             ports / frequencies"
        }
        Analysis::Eqs => {
            "`geode eqs` needs an `eqs` section (`terminals` + exactly one of `transient` / \
             `frequencies`), materials with `eps_r` and `conductivity_s_m` and no ports"
        }
        Analysis::Thermal => {
            "`geode thermal` needs a `thermal` section (`regions` + `fixed_temperatures`), no \
             `materials` and no ports / frequencies"
        }
        Analysis::SelfHeating => {
            "`geode self-heating` needs a `self_heating` section (`terminals`, \
             `fixed_temperatures`, `initial_temperature_k`, `regions`), no `materials` and no \
             ports / frequencies"
        }
        Analysis::Conduction => {
            "`geode conduction` needs a `conduction` section (`terminals`), materials with \
             `conductivity_s_m` and no ports / frequencies"
        }
        Analysis::Inductance => {
            "`geode inductance` needs an `inductance` section (`paths`), a \
             `boundary_conditions.pec` wall and no ports / frequencies"
        }
    };
    format!(
        "this is {what}; run it with `geode {}`, or: {fix} — see crates/geode-cli/README.md",
        got.name()
    )
}

/// Relative tolerance for treating two requested frequencies as the
/// same point (they may be given in different units).
const SAME_FREQUENCY_REL: f64 = 1e-12;

fn same_frequency(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME_FREQUENCY_REL * a.abs().max(b.abs())
}

/// The first material that breaks the AMS SPD-proxy rule of
/// [`validate_ams_materials`], as `(invalid_spec message for an explicit
/// "ams", short reason for the "auto" fallback warning)`.
fn ams_material_conflict(
    spec: &ProblemSpec,
    frequencies: &[Frequency],
) -> Option<(String, String)> {
    let remedy = "use `solver.mode = \"direct\"` or the `jacobi` / `ilu0` preconditioner";
    for m in &spec.materials {
        let constant: Vec<(&str, f64)> = match (&m.dispersion, &m.eps_r_diag) {
            (Some(_), _) => Vec::new(),
            (None, Some(d)) => ["xx", "yy", "zz"]
                .into_iter()
                .zip(d.components())
                .map(|(axis, [re, _])| (axis, re))
                .collect(),
            (None, None) => vec![("", m.eps_r[0])],
        };
        if let Some((axis, re)) = constant.into_iter().find(|&(_, re)| re <= 0.0) {
            let field = if axis.is_empty() {
                "eps_r".to_string()
            } else {
                format!("eps_r_diag.{axis}")
            };
            return Some((
                format!(
                    "materials[{}].{field} has Re = {re} <= 0: `solver.preconditioner = \"ams\"` \
                     builds its V-cycle on the real proxy Re K + w^2 Re M(eps), which is not \
                     positive definite with a non-positive Re eps — {remedy}",
                    m.physical_group
                ),
                format!(
                    "materials[{}].{field} has Re = {re} <= 0, where the AMS SPD proxy is not \
                     positive definite",
                    m.physical_group
                ),
            ));
        }
        let Some(d) = &m.dispersion else { continue };
        let model = DispersionModel::from_spec(d).expect("validated above");
        let bad: Vec<(f64, c64)> = frequencies
            .iter()
            .map(|f| (f.hz, model.eps(f.hz)))
            .filter(|(_, e)| e.re <= 0.0)
            .collect();
        let Some(&(hz, e)) = bad.first() else {
            continue;
        };
        let crossover = match &model {
            DispersionModel::Drude(dr) => dr
                .re_eps_zero_hz()
                .map(|f0| format!(" (Re eps_r < 0 below {f0:.6e} Hz)"))
                .unwrap_or_default(),
            _ => String::new(),
        };
        return Some((
            format!(
                "materials[{}].dispersion ({}) has Re eps_r(f) <= 0 at {} of the {} solved \
                 frequencies{crossover}, first {hz:.6e} Hz with eps_r = [{}, {}]: \
                 `solver.preconditioner = \"ams\"` builds its V-cycle on the real proxy \
                 Re K + w^2 Re M(eps), which is not positive definite there — use \
                 `solver.mode = \"direct\"` or the `jacobi` / `ilu0` preconditioner, or sweep \
                 only where Re eps_r > 0",
                m.physical_group,
                model.name(),
                bad.len(),
                frequencies.len(),
                e.re,
                e.im
            ),
            format!(
                "materials[{}].dispersion ({}) has Re eps_r(f) <= 0 at {hz:.6e} Hz, where the \
                 AMS SPD proxy is not positive definite",
                m.physical_group,
                model.name(),
            ),
        ));
    }
    None
}

/// The wave vectors of a `bloch` path label (`G`/`Γ`, `X`, `Y`, `Z`, `M`,
/// `R`) on an orthogonal lattice.
fn bloch_label_k(label: &str, [a, b, c]: [f64; 3]) -> Option<[f64; 3]> {
    use std::f64::consts::PI;
    Some(match label {
        "G" | "Γ" | "Gamma" => [0.0; 3],
        "X" => [PI / a, 0.0, 0.0],
        "Y" => [0.0, PI / b, 0.0],
        "Z" => [0.0, 0.0, PI / c],
        "M" => [PI / a, PI / b, 0.0],
        "R" => [PI / a, PI / b, PI / c],
        _ => return None,
    })
}

/// `(transverse, normal)` components of a diagonal tensor `d` on a port
/// whose normal is global axis `normal_axis` (`(d[0], d[0])` for an
/// isotropic fill, `normal_axis = None`).
fn transverse_and_normal<T: Copy>(d: [T; 3], normal_axis: Option<usize>) -> (T, T) {
    match normal_axis {
        Some(k) => (d[(k + 1) % 3], d[k]),
        None => (d[0], d[0]),
    }
}

/// The three edges of a triangle as lower-index-first keys.
fn tri_edge_keys(t: &[u32; 3]) -> [[u32; 2]; 3] {
    let key = |a: u32, b: u32| if a < b { [a, b] } else { [b, a] };
    [key(t[0], t[1]), key(t[0], t[2]), key(t[1], t[2])]
}

/// Convert one frequency value to both Hz and natural `k₀`.
pub fn to_frequency(value: f64, unit: FrequencyUnit, length_unit_m: f64) -> Frequency {
    // k₀ [rad / mesh unit] = 2π f / c · L_unit.
    let hz_to_k0 = 2.0 * std::f64::consts::PI * length_unit_m / C_M_PER_S;
    match unit {
        FrequencyUnit::Hz => Frequency {
            hz: value,
            k0: value * hz_to_k0,
        },
        FrequencyUnit::Ghz => Frequency {
            hz: value * 1e9,
            k0: value * 1e9 * hz_to_k0,
        },
        FrequencyUnit::K0 => Frequency {
            hz: value / hz_to_k0,
            k0: value,
        },
    }
}

/// Total area of `faces` and the extent of their vertices along `e_hat`
/// — the uniform-port geometry (`length` = extent, `width` =
/// area / length), identical to the bundled spiral fixture's derivation.
fn port_area_and_extent(tagged: &TaggedTetMesh, faces: &[[u32; 3]], e_hat: [f64; 3]) -> (f64, f64) {
    let nodes = &tagged.mesh.nodes;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut area = 0.0_f64;
    for tri in faces {
        let v: [[f64; 3]; 3] = std::array::from_fn(|k| nodes[tri[k] as usize]);
        for p in &v {
            let along = p[0] * e_hat[0] + p[1] * e_hat[1] + p[2] * e_hat[2];
            lo = lo.min(along);
            hi = hi.max(along);
        }
        let e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
        let e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
    }
    (area, hi - lo)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// `t` with its node ids sorted ascending.
fn sorted3(t: &[u32; 3]) -> [u32; 3] {
    let mut f = *t;
    f.sort_unstable();
    f
}

/// Every face of `tets`, as sorted node triples.
fn sorted_tet_faces(tets: &[[u32; 4]]) -> std::collections::HashSet<[u32; 3]> {
    let mut faces = std::collections::HashSet::with_capacity(3 * tets.len());
    for &[a, b, c, d] in tets {
        for f in [[b, c, d], [a, c, d], [a, b, d], [a, b, c]] {
            faces.insert(sorted3(&f));
        }
    }
    faces
}

mod capacitance;
mod conduction;
mod eqs;
mod ports;
mod resolve;
mod sensitivity;
mod thermal;
mod validate;

use capacitance::*;
use conduction::*;
use eqs::*;
use ports::*;
use resolve::*;
use sensitivity::*;
#[allow(unused_imports)] // external paths kept valid (issue #1398)
pub use sensitivity::{is_n_port_sensitivity, parameter_label, shape_groups, shape_name};
use thermal::*;
pub use validate::validate_element_order;
use validate::*;
#[cfg(test)]
mod tests;
