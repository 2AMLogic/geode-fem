//! Moved out of `problem/mod.rs` (issue #1621): pure move, no logic change.

use super::*;

/// Validate a spec roughness block (issue #758).
pub(super) fn validate_roughness(group: &str, r: &RoughnessSpec) -> Result<(), CliError> {
    let check = |name: &str, v: f64, allow_zero: bool| {
        let ok = v.is_finite() && (v > 0.0 || (allow_zero && v == 0.0));
        if ok {
            Ok(())
        } else {
            Err(invalid(format!(
                "leontovich[{group}].roughness.{name} must be finite and {} (got {v})",
                if allow_zero { ">= 0" } else { "> 0" }
            )))
        }
    };
    match *r {
        RoughnessSpec::Hammerstad { rms_m } => check("rms_m", rms_m, true),
        RoughnessSpec::Huray {
            ball_radius_m,
            n_balls,
            tile_area_m2,
        } => {
            check("ball_radius_m", ball_radius_m, false)?;
            check("n_balls", n_balls, true)?;
            check("tile_area_m2", tile_area_m2, false)
        }
    }
}

/// Validate the `adaptive_mesh` section (issue #1267, Epic #835 Phase 6).
/// Scalar and structural checks only; nothing here reads the mesh.
pub(super) fn validate_adaptive_mesh(
    spec: &ProblemSpec,
    analysis: Analysis,
) -> Result<(), CliError> {
    use crate::spec::AdaptiveGoal;
    let Some(a) = &spec.adaptive_mesh else {
        return Ok(());
    };
    if !matches!(analysis, Analysis::Driven | Analysis::Eigen) {
        return Err(invalid(format!(
            "`adaptive_mesh` is not supported for a `{}` spec: adaptive meshing is available \
             for `driven` and `eigen` specs only (the capacitance, inductance and extract \
             analyses need H¹ / scalar estimators, a follow-on of Epic #835)",
            analysis.name()
        )));
    }
    if !(a.target_error.is_finite() && a.target_error >= 0.0) {
        return Err(invalid(format!(
            "adaptive_mesh.target_error must be finite and >= 0 (got {})",
            a.target_error
        )));
    }
    if a.max_iterations == 0 {
        return Err(invalid(
            "adaptive_mesh.max_iterations must be >= 1 (level 0 is the initial mesh)",
        ));
    }
    if a.max_dofs == 0 {
        return Err(invalid("adaptive_mesh.max_dofs must be >= 1"));
    }
    if !(a.marking_fraction.is_finite() && a.marking_fraction > 0.0 && a.marking_fraction <= 1.0) {
        return Err(invalid(format!(
            "adaptive_mesh.marking_fraction (Dörfler θ) must be in (0, 1] (got {})",
            a.marking_fraction
        )));
    }
    match (&a.goal, analysis) {
        (AdaptiveGoal::SParam([i, j]), Analysis::Driven) => {
            let n = spec.ports.len();
            if *i >= n || *j >= n {
                return Err(invalid(format!(
                    "adaptive_mesh.goal `s_param` [{i}, {j}]: the indices are zero-based \
                     positions in `ports`, each below the number of lumped ports ({n})"
                )));
            }
        }
        (AdaptiveGoal::SParam(_), _) => {
            return Err(invalid(format!(
                "adaptive_mesh.goal `s_param` applies to `driven` specs only (it is the \
                 S-parameter response of a lumped-port excitation); this is a `{}` spec",
                analysis.name()
            )));
        }
        (AdaptiveGoal::Z0(port), Analysis::Driven) => {
            if !spec.wave_ports.iter().any(|w| &w.physical_group == port) {
                let known: Vec<String> = spec
                    .wave_ports
                    .iter()
                    .map(|w| format!("`{}`", w.physical_group))
                    .collect();
                return Err(invalid(format!(
                    "adaptive_mesh.goal `z0` names `{port}`, which is not a `wave_ports` entry \
                     (by `physical_group`): the line impedance is that of a hybrid wave port's \
                     channel{}",
                    if known.is_empty() {
                        " and this spec has no wave ports".to_string()
                    } else {
                        format!("; the wave ports are {}", known.join(", "))
                    }
                )));
            }
        }
        (AdaptiveGoal::Z0(_), _) => {
            return Err(invalid(format!(
                "adaptive_mesh.goal `z0` applies to `driven` specs only (it is the line \
                 impedance of a hybrid wave port's channel); this is a `{}` spec",
                analysis.name()
            )));
        }
        (AdaptiveGoal::Eigenfrequency, Analysis::Driven) => {
            return Err(invalid(
                "adaptive_mesh.goal \"eigenfrequency\" applies to `eigen` specs; a `driven` \
                 spec uses \"energy\"",
            ));
        }
        _ => {}
    }
    if a.adapt_frequencies.is_some() && analysis != Analysis::Driven {
        return Err(invalid(
            "adaptive_mesh.adapt_frequencies applies to `driven` specs only (an `eigen` spec \
             adapts to its modes)",
        ));
    }
    if a.port_grading_depth != 0 && analysis != Analysis::Driven {
        return Err(invalid(
            "adaptive_mesh.port_grading_depth applies to `driven` specs only (it grades the \
             tets marked behind a hybrid wave port's face, and only a `driven` spec marks \
             them)",
        ));
    }
    if let Some(f) = &a.adapt_frequencies {
        f.expand().map_err(invalid)?;
    }
    // The S goal's DWR estimate is for one adaptation frequency: the
    // `adapt_frequencies` point, else every point of `frequencies` (an
    // invalid list is reported by the driven validation below).
    if matches!(a.goal, AdaptiveGoal::SParam(_)) {
        let points = a
            .adapt_frequencies
            .as_ref()
            .or(spec.frequencies.as_ref())
            .and_then(|f| f.expand().ok())
            .map(|f| f.len());
        if points.is_some_and(|n| n != 1) {
            return Err(invalid(
                "adaptive_mesh.goal `s_param` adapts at exactly one frequency (its \
                 goal-oriented estimate is for a single adaptation frequency): select one \
                 point in adaptive_mesh.adapt_frequencies",
            ));
        }
    }
    if !spec.absorbing_regions.is_empty() {
        return Err(adaptive_unsupported("`absorbing_regions` (UPML)"));
    }
    if spec.sensitivity.is_some() {
        return Err(adaptive_unsupported("a `sensitivity` section"));
    }
    // The periodic pairing is matched at load time on one snapped mesh;
    // refinement would not preserve it.
    if !spec.boundary_conditions.periodic.is_empty() {
        return Err(adaptive_unsupported("`boundary_conditions.periodic`"));
    }
    if spec.sweep.as_ref().is_some_and(|s| s.adaptive.is_some()) {
        return Err(adaptive_unsupported("`sweep.adaptive` together with it"));
    }
    if spec
        .materials
        .iter()
        .any(|m| m.dispersion.is_some() || m.eps_r_diag.is_some() || m.mu_r_diag.is_some())
    {
        return Err(adaptive_unsupported("dispersive or anisotropic materials"));
    }
    if analysis == Analysis::Eigen {
        if spec.materials.iter().any(|m| m.eps_r[1] != 0.0) {
            return Err(adaptive_unsupported(
                "a lossy `eigen` problem (complex `eps_r`)",
            ));
        }
        if !spec.boundary_conditions.leontovich.is_empty()
            || !spec.boundary_conditions.silver_muller.is_empty()
        {
            return Err(adaptive_unsupported("impedance walls in an `eigen` spec"));
        }
    }
    Ok(())
}

/// `adaptive_mesh` does not support `what` yet: the message of every
/// feature the loop cannot model. The `wave_ports` case needs the routed
/// ports (hybrid or geometric) and is raised by
/// [`validate_hybrid_routes`] once the mesh is read.
fn adaptive_unsupported(what: &str) -> CliError {
    invalid(format!(
        "`adaptive_mesh` does not support {what} yet: the adaptive loop models PEC, natural, \
         impedance-wall, lumped-port and hybrid-port boundaries and constant isotropic \
         materials"
    ))
}

/// Reject every `element_order = 2` combination the CLI cannot honour, with
/// a message naming the feature and the unblocking issue / phase. Order 2
/// is never silently solved at order 1 (the #804 rule). Runs before the mesh
/// is read; a no-op at order 1. What depends on the mesh is rejected once it
/// is read: a lossy hybrid port face ([`validate_hybrid_routes`]).
pub fn validate_element_order(spec: &ProblemSpec) -> Result<(), CliError> {
    if spec.element_order != crate::spec::ElementOrderSpec::P2 {
        return Ok(());
    }
    let analysis = spec.analysis();
    if let P2Support::Unsupported(why) = p2_support(analysis) {
        return Err(invalid(format!(
            "element_order = 2 is not supported: {why}"
        )));
    }
    let no = |feature: &str, why: &str| {
        Err(invalid(format!(
            "element_order = 2 is not supported with {feature}: {why}; use element_order = 1"
        )))
    };
    if spec.sensitivity.is_some() {
        return no("`sensitivity`", "p=2 sensitivities need Epic #836 Phase 4");
    }
    if spec.adaptive_mesh.is_some() {
        return no(
            "`adaptive_mesh`",
            "the adaptive loop's estimator and bisection run at order 1 (Epic #835 x #836)",
        );
    }
    if !spec.absorbing_regions.is_empty() {
        return no(
            "`absorbing_regions` (UPML)",
            "the order-2 UPML pencil is not wired to the CLI (Epic #836 Phase 5 follow-up)",
        );
    }
    if !matches!(spec.solver, SolverSpec::Direct {}) {
        return no(
            "`solver.mode = \"iterative\"`",
            "matrix-free / AMS / Jacobi iteration has no order-2 path (principle 5 of Epic #836)",
        );
    }
    if spec.materials.iter().any(|m| m.dispersion.is_some()) {
        return no(
            "`materials[].dispersion`",
            "per-frequency order-2 assembly is not wired to the CLI",
        );
    }
    if analysis == Analysis::Driven && spec.sweep.as_ref().is_some_and(|s| s.adaptive.is_some()) {
        return no(
            "`sweep.adaptive`",
            "the order-2 reduced-order sweep is not wired to the CLI",
        );
    }
    Ok(())
}

/// What a `driven` or `extract` spec needs beyond the common checks: at
/// least one port, a `frequencies` section, and — for `extract`, whose
/// L / R / Q come from the lumped-port impedance Z_kk — no wave ports.
pub(super) fn validate_driven(spec: &ProblemSpec, analysis: Analysis) -> Result<(), CliError> {
    let kind = analysis.name();
    if analysis == Analysis::Extract && !spec.wave_ports.is_empty() {
        return Err(invalid(
            "an extract spec cannot have `wave_ports`: L / R / Q and L0 come from the \
             lumped-port impedance Z_kk, which a wave port does not define (a mixed \
             lumped + wave-port network has no Z-matrix either; mixed specs are \
             `driven`-only) — use lumped `ports` only",
        ));
    }
    if spec.ports.is_empty() && spec.wave_ports.is_empty() && spec.floquet_ports.is_empty() {
        return Err(invalid(if analysis == Analysis::Driven {
            format!("at least one lumped port (or wave port) is required for a `{kind}` spec")
        } else {
            format!("at least one lumped port is required for a `{kind}` spec")
        }));
    }
    if spec.frequencies.is_none() {
        return Err(invalid(format!(
            "a `{kind}` spec needs a `frequencies` section"
        )));
    }
    Ok(())
}

/// Scalar checks on `materials[]`, before the mesh is read: finite
/// `eps_r` under the exp(+jwt) sign convention, the per-analysis
/// `conductivity_s_m` / `mu_r` support rules, and the diagonal-tensor
/// and dispersion sub-specs.
pub(super) fn validate_materials(spec: &ProblemSpec, analysis: Analysis) -> Result<(), CliError> {
    for m in &spec.materials {
        let [re, im] = m.eps_r;
        if !(re.is_finite() && im.is_finite()) {
            return Err(invalid(format!(
                "materials[{}].eps_r must be finite",
                m.physical_group
            )));
        }
        if im > 0.0 {
            return Err(invalid(format!(
                "materials[{}].eps_r has Im > 0 (gain); lossy media need Im(eps_r) <= 0 \
                 under the exp(+jwt) convention",
                m.physical_group
            )));
        }
        validate_diagonal_material(m, analysis)?;
        if let Some(sigma) = m.conductivity_s_m {
            if !(sigma.is_finite() && sigma >= 0.0) {
                return Err(invalid(format!(
                    "materials[{}].conductivity_s_m must be finite and >= 0 (got {sigma})",
                    m.physical_group
                )));
            }
            if sigma != 0.0
                && !matches!(
                    analysis,
                    Analysis::Driven | Analysis::Extract | Analysis::Conduction | Analysis::Eqs
                )
            {
                return Err(invalid(format!(
                    "materials[{}].conductivity_s_m is only supported by `geode driven` and \
                     `geode extract` in schema v1; the {} solver has no conduction term and \
                     would silently ignore it",
                    m.physical_group,
                    analysis.name()
                )));
            }
        }
        if let Some(d) = &m.dispersion {
            validate_dispersion(&m.physical_group, m.eps_r, d, spec, analysis)?;
        }
        if !(m.mu_r.is_finite() && m.mu_r > 0.0) {
            return Err(invalid(format!(
                "materials[{}].mu_r must be finite and > 0 (got {})",
                m.physical_group, m.mu_r
            )));
        }
        if m.mu_r != 1.0 && analysis != Analysis::Inductance {
            return Err(invalid(format!(
                "materials[{}].mu_r = {} is only supported by `geode inductance` in schema v1; \
                 the {} solver has no permeability term and would silently ignore it",
                m.physical_group,
                m.mu_r,
                analysis.name()
            )));
        }
    }
    Ok(())
}

/// Scalar checks on the Leontovich walls: a finite positive surface
/// conductivity and, where given, a well-formed roughness model.
pub(super) fn validate_leontovich(spec: &ProblemSpec) -> Result<(), CliError> {
    for l in &spec.boundary_conditions.leontovich {
        if !(l.conductivity_s_m.is_finite() && l.conductivity_s_m > 0.0) {
            return Err(invalid(format!(
                "leontovich[{}].conductivity_s_m must be finite and > 0",
                l.physical_group
            )));
        }
        if let Some(r) = &l.roughness {
            validate_roughness(&l.physical_group, r)?;
        }
    }
    Ok(())
}

/// Scalar checks on `ports[]` (lumped): a finite positive reference
/// resistance, a non-zero `e_hat` and `v_inc`, and finite positive
/// `width` / `length` overrides where they are given.
pub(super) fn validate_lumped_ports(spec: &ProblemSpec) -> Result<(), CliError> {
    for p in &spec.ports {
        let name = &p.physical_group;
        if !(p.resistance_ohm.is_finite() && p.resistance_ohm > 0.0) {
            return Err(invalid(format!(
                "ports[{name}].resistance_ohm must be finite and > 0"
            )));
        }
        let n2: f64 = p.e_hat.iter().map(|x| x * x).sum();
        if !(n2.is_finite() && n2 > 0.0) {
            return Err(invalid(format!(
                "ports[{name}].e_hat must be a finite non-zero vector"
            )));
        }
        if p.v_inc == [0.0, 0.0] || !p.v_inc.iter().all(|x| x.is_finite()) {
            return Err(invalid(format!(
                "ports[{name}].v_inc must be finite and non-zero"
            )));
        }
        for (field, v) in [("width", p.width), ("length", p.length)] {
            if let Some(v) = v
                && !(v.is_finite() && v > 0.0)
            {
                return Err(invalid(format!(
                    "ports[{name}].{field} must be finite and > 0"
                )));
            }
        }
    }
    Ok(())
}

/// The `adaptive_mesh` rules that need the routed wave ports (Epic #835
/// Phase 5, issue #1898): every wave port takes the hybrid route (a
/// geometric port has no port-accuracy estimate to mark from), a hybrid
/// port's conductors are carved out of the mesh (the loop classifies
/// boundary faces only), and a `z0` goal names a hybrid port with a line
/// impedance. Runs once every port is routed, so after the mesh is read.
fn validate_adaptive_hybrid_ports(
    a: &crate::spec::AdaptiveMeshSpec,
    wave_ports: &[WavePortDef],
) -> Result<(), CliError> {
    if let Some(g) = wave_ports.iter().find(|w| w.hybrid.is_none()) {
        return Err(adaptive_unsupported(&format!(
            "`wave_ports` on the geometric route (`{}` is a homogeneously filled face without \
             interior conductors, whose TE modes have no port-accuracy estimate to mark from; \
             an inhomogeneous face or one with a floating conductor takes the hybrid route)",
            g.surface.name
        )));
    }
    if let Some(w) = wave_ports
        .iter()
        .find(|w| w.hybrid.as_ref().is_some_and(|h| h.sheet_conductor))
    {
        return Err(invalid(format!(
            "`adaptive_mesh` does not support hybrid wave port `{}` yet: a conductor of its \
             face is a zero-thickness PEC sheet (an interior face), which the adaptive loop \
             neither eliminates in its level solves nor sees when it rebuilds the port on each \
             level — carve the conductor out of the mesh with a finite thickness, as a `geode \
             mesh` layout produces it",
            w.surface.name
        )));
    }
    if let crate::spec::AdaptiveGoal::Z0(port) = &a.goal
        && let Some(h) = wave_ports
            .iter()
            .filter(|w| w.surface.name == *port)
            .find_map(|w| w.hybrid.as_ref())
        && h.impedance_definition.is_none()
    {
        return Err(invalid(format!(
            "adaptive_mesh.goal `z0` names wave port `{port}`, a hybrid port on a face without \
             a floating conductor: a line impedance is defined by a conductor's current and \
             voltage, and this face has no conductor — use \"energy\"",
        )));
    }
    Ok(())
}

/// Cross-port rules of the hybrid route (issue #807), checked once every
/// wave port is routed: the spec features a hybrid port does not compose
/// with yet are `invalid_spec`, and the hybrid-only spec fields are
/// rejected on geometric ports.
pub(super) fn validate_hybrid_routes(
    spec: &ProblemSpec,
    wave_ports: &[WavePortDef],
    m: &PortMaterials<'_>,
) -> Result<(), CliError> {
    for (w, ws) in wave_ports.iter().zip(&spec.wave_ports) {
        if w.hybrid.is_none() {
            // Equal fills from distinct groups share a geometric port at the design
            // point. Varying just one permittivity would reroute it to a hybrid port.
            if !m.dispersion.is_empty()
                && w.fill.groups.len() > 1
                && let Some(sens) = &spec.sensitivity
                && let Some(group) = sens
                    .parameters
                    .iter()
                    .filter(|p| p.kind.is_material() && p.kind != SensitivityParameterKind::Sigma)
                    .filter_map(|p| p.physical_group.as_ref())
                    .find(|g| w.fill.groups.contains(g))
            {
                return Err(invalid(format!(
                    "`sensitivity` on `{group}` changes only part of geometric port `{}`'s fill. \
                     Its face would become inhomogeneous and require a hybrid port. Use one \
                     material group across the port face or vary a group away from it",
                    w.surface.name
                )));
            }
            let field = if ws.impedance_definition.is_some() {
                Some("impedance_definition")
            } else if ws.hybrid.is_some() {
                Some("hybrid")
            } else {
                None
            };
            if let Some(field) = field {
                return Err(invalid(format!(
                    "wave_ports[{}].{field} applies to hybrid ports only, and `{}` is a geometric \
                     port (a homogeneously filled face without interior conductors: TE modes, \
                     whose Touchstone Z_c is the TE wave impedance) — drop {field}",
                    w.surface.name, w.surface.name
                )));
            }
        }
    }
    // Order 2 (issue #2007): the library's p=2 spec sweep refuses a hybrid
    // face that reads a complex ε — lossy, dispersive or on a conducting
    // tet (`DrivenError::UnsupportedAtOrder`, issue #1905). Rejected here,
    // once the routes are known, so `check` and `driven` agree and no 3-D
    // assembly runs first.
    if spec.element_order == crate::spec::ElementOrderSpec::P2 {
        let complex = |h: &HybridPortDef| {
            h.lossy
                || h.face
                    .tet_of_tri
                    .iter()
                    .flatten()
                    .any(|&t| m.sigma_tet.get(t).is_some_and(|&s| s != 0.0))
        };
        if let Some(w) = wave_ports
            .iter()
            .find(|w| w.hybrid.as_ref().is_some_and(complex))
        {
            return Err(invalid(format!(
                "element_order = 2 is not supported with the hybrid wave port `{}`: its face is \
                 on a lossy, dispersive or conducting fill (Im ε_r ≠ 0 or σ > 0 on a face tet), \
                 and the complex-symmetric order-2 port pencil of such a face is not wired to \
                 the CLI (issue #1905); use element_order = 1, or a lossless non-conducting \
                 fill at the port face",
                w.surface.name
            )));
        }
    }
    if let Some(a) = &spec.adaptive_mesh {
        validate_adaptive_hybrid_ports(a, wave_ports)?;
    }
    let Some(h) = wave_ports.iter().find(|w| w.hybrid.is_some()) else {
        return Ok(());
    };
    let name = &h.surface.name;
    let why = "re-solves its modes per frequency and tracks them across one sweep";
    if spec.sweep.as_ref().is_some_and(|s| s.adaptive.is_some()) {
        return Err(invalid(format!(
            "sweep.adaptive does not support hybrid wave ports (`{name}`): a hybrid port's \
             modal flux and β depend non-affinely on ω, so the reduced-order model cannot \
             project its port operator once (issue #774) — remove `sweep.adaptive` to run the \
             dense sweep"
        )));
    }
    if !spec.absorbing_regions.is_empty() {
        return Err(invalid(format!(
            "`absorbing_regions` are not supported with hybrid wave ports yet (`{name}`): the \
             hybrid port {why}, while a UPML stretch makes the volume operator \
             frequency-dependent tensors, which the hybrid sweep does not take — terminate the \
             open boundary with Silver-Müller walls instead"
        )));
    }
    let anisotropic = !m.eps_diag.is_empty() || !m.mu_diag.is_empty();
    if !m.dispersion.is_empty() {
        if spec.sensitivity.is_some() {
            return Err(invalid(format!(
                "`sensitivity` with `materials[].dispersion` does not support hybrid wave port `{name}`: \
                 its frequency-dependent face modes are not differentiated. Use geometric wave ports or lumped ports"
            )));
        }
        if anisotropic {
            return Err(invalid(format!(
                "a dispersive spec with hybrid wave ports (`{name}`) needs isotropic materials: \
                 the dispersive hybrid sweep re-assembles a scalar ε(ω) per frequency, and this \
                 spec has eps_r_diag / mu_r_diag"
            )));
        }
        if let Some(g) = wave_ports.iter().find(|w| {
            w.hybrid.is_none()
                && m.dispersion
                    .iter()
                    .any(|d| d.tag == m.tagged.tet_physical_tags[w.fill.tet])
        }) {
            return Err(invalid(format!(
                "geometric wave port `{}` is filled with a dispersive material in a sweep that \
                 also has hybrid wave ports (`{name}`): the dispersive hybrid sweep keeps \
                 geometric ports at a fixed fill medium, which would be silently stale — use a \
                 non-dispersive fill at that port, or run it without the hybrid ports",
                g.surface.name
            )));
        }
    }
    if anisotropic
        && let Some(l) = wave_ports
            .iter()
            .find(|w| w.hybrid.as_ref().is_some_and(|h| h.lossy))
    {
        return Err(invalid(format!(
            "lossy hybrid wave port `{}` needs isotropic volume materials: the lossy port face \
             is checked against the volume's scalar ε, and this spec has eps_r_diag / mu_r_diag",
            l.surface.name
        )));
    }
    Ok(())
}

/// The rim rule of a hybrid wave port (issue #807): every rim edge of the
/// port face — the outer shield and the inner rim of a carved-out conductor
/// — must lie on a `pec` or `leontovich` wall, since the port modes are
/// solved with a PEC rim (as for geometric ports, #808).
pub(super) fn check_hybrid_port_rim(
    w: &WavePortDef,
    conductor_edges: &std::collections::HashSet<[u32; 2]>,
) -> Result<(), CliError> {
    let proj = &w.projection;
    let n_rim = proj.interior_edge_mask.iter().filter(|&&i| !i).count();
    let open: Vec<[u32; 2]> = proj
        .global_edges
        .iter()
        .zip(&proj.interior_edge_mask)
        .filter(|&(e, &interior)| !interior && !conductor_edges.contains(e))
        .map(|(e, _)| *e)
        .collect();
    if let Some(e) = open.first() {
        return Err(invalid(format!(
            "hybrid wave port `{}`: {} of its {n_rim} rim edges are on no `pec` or `leontovich` \
             wall (first edge between nodes {} and {}). Hybrid port modes are solved with a PEC \
             rim (the outer shield and any carved-out conductor), so on any other rim they \
             belong to the wrong cross-section and the S-parameters would be silently wrong — \
             put the whole port rim on a pec or leontovich wall",
            w.surface.name,
            open.len(),
            e[0],
            e[1]
        )));
    }
    Ok(())
}

/// `materials[].eps_r_diag` / `mu_r_diag` rules (scalar, before the mesh
/// is read; issue #760): finite components, passive `ε` (`Im ≤ 0`),
/// positive `μ`, not combined with the scalar field they replace (or, for
/// `ε`, with a — scalar — `dispersion` model), and only for analyses with
/// that constitutive term. Per-analysis value rules (`Re ε > 0` for
/// eigen, real `ε` for capacitance) live with the analysis validators;
/// `sensitivity` takes `eps_r_diag` on a driven spec only and rejects
/// `mu_r_diag` ([`validate_sensitivity`], issue #1259).
pub(super) fn validate_diagonal_material(
    m: &crate::spec::MaterialSpec,
    analysis: Analysis,
) -> Result<(), CliError> {
    let g = &m.physical_group;
    const AXES: [&str; 3] = ["xx", "yy", "zz"];
    if let Some(d) = &m.eps_r_diag {
        for (axis, [re, im]) in AXES.into_iter().zip(d.components()) {
            if !(re.is_finite() && im.is_finite()) {
                return Err(invalid(format!(
                    "materials[{g}].eps_r_diag.{axis} must be finite"
                )));
            }
            if im > 0.0 {
                return Err(invalid(format!(
                    "materials[{g}].eps_r_diag.{axis} has Im > 0 (gain); lossy media need \
                     Im(eps_r) <= 0 under the exp(+jwt) convention"
                )));
            }
        }
        if m.eps_r != [1.0, 0.0] {
            return Err(invalid(format!(
                "materials[{g}] has both `eps_r` and `eps_r_diag`: the diagonal tensor defines \
                 the permittivity — drop `eps_r` (three equal `eps_r_diag` components are the \
                 isotropic case)"
            )));
        }
        if m.dispersion.is_some() {
            return Err(invalid(format!(
                "materials[{g}] has both `eps_r_diag` and `dispersion`: dispersion models are \
                 isotropic in schema v1 (anisotropic dispersion is not supported) — use one or \
                 the other; a spec may still mix dispersive and anisotropic materials on \
                 different regions"
            )));
        }
        if analysis == Analysis::Inductance {
            return Err(invalid(format!(
                "materials[{g}].eps_r_diag has no effect on a magnetostatic solve; an \
                 inductance spec takes only `mu_r` / `mu_r_diag`"
            )));
        }
    }
    if let Some(d) = &m.mu_r_diag {
        for (axis, v) in AXES.into_iter().zip(d.components()) {
            if !(v.is_finite() && v > 0.0) {
                return Err(invalid(format!(
                    "materials[{g}].mu_r_diag.{axis} must be finite and > 0 (got {v})"
                )));
            }
        }
        if m.mu_r != 1.0 {
            return Err(invalid(format!(
                "materials[{g}] has both `mu_r` and `mu_r_diag`: the diagonal tensor defines \
                 the permeability — drop `mu_r`"
            )));
        }
        if analysis == Analysis::Capacitance {
            return Err(invalid(format!(
                "materials[{g}].mu_r_diag has no effect on an electrostatic solve (no \
                 permeability term); drop it from the capacitance spec"
            )));
        }
    }
    Ok(())
}

/// `materials[].dispersion` rules (scalar, before the mesh is read; issue
/// #757): the model's own inputs and fit, no explicit `eps_r` alongside
/// it, and only the analyses that evaluate `ε_r(f)` per frequency — the
/// dense `driven` / `extract` sweep. Everything else would silently use
/// a frequency-independent permittivity, so it is rejected.
pub(super) fn validate_dispersion(
    group: &str,
    eps_r: [f64; 2],
    d: &crate::spec::DispersionSpec,
    spec: &ProblemSpec,
    analysis: Analysis,
) -> Result<(), CliError> {
    let at = format!("materials[{group}].dispersion");
    if eps_r != [1.0, 0.0] {
        return Err(invalid(format!(
            "materials[{group}] has both `eps_r` and `dispersion`: the dispersion model \
             defines the permittivity at every frequency — drop `eps_r` (a \
             `djordjevic_sarkar` model takes the reference value as `dispersion.eps_r` / \
             `tan_delta` at `f_ref_hz`)"
        )));
    }
    DispersionModel::from_spec(d).map_err(|e| invalid(format!("{at}: {e}")))?;
    let why = match analysis {
        Analysis::Driven | Analysis::Extract => None,
        Analysis::Eigen => Some(
            "an eigen solve has no given frequency: a frequency-dependent ε makes \
             K x = k0² M(k0) x a nonlinear eigenvalue problem, not the linear pencil the \
             shift-invert Lanczos solves (use a constant `eps_r` evaluated near the expected \
             resonance)",
        ),
        Analysis::Capacitance => Some(
            "the electrostatic solve is static, and the DC limit of a dispersion model is a \
             modelling choice not made in schema v1 (give the static `eps_r` explicitly)",
        ),
        Analysis::Inductance => {
            Some("the magnetostatic solve has no permittivity term and would silently ignore it")
        }
        Analysis::Conduction => {
            Some("the DC conduction solve has no permittivity term and would silently ignore it")
        }
        Analysis::Thermal | Analysis::SelfHeating => {
            Some("the heat solve has no permittivity term and would silently ignore it")
        }
        Analysis::Eqs => Some(
            "the EQS solve takes a constant real `eps_r` (a dispersive eps would need a \
             frequency-domain model not defined for the transient)",
        ),
    };
    if let Some(why) = why {
        return Err(invalid(format!(
            "{at} is not supported by `geode {}`: {why}",
            analysis.name()
        )));
    }
    if spec.sweep.as_ref().is_some_and(|s| s.adaptive.is_some()) {
        return Err(invalid(format!(
            "{at} does not support `sweep.adaptive`: dispersive materials make M \
             frequency-dependent, and the reduced-order model projects a fixed M; remove \
             `sweep.adaptive` to run the dense sweep"
        )));
    }
    Ok(())
}

/// The AMS material guard (issues #761, #760; scalar, before the mesh is
/// read — the solved frequencies are known up front). The AMS V-cycle is
/// built on the real SPD proxy `Re K(ν) + ω² Re M(ε)`
/// (`geode_core::driven::solve_ams`), which is SPD only while `Re ε > 0`
/// and `ν > 0` in every tet and on every axis: a region with `Re ε_r ≤
/// 0` — a constant `eps_r`, any `eps_r_diag` component, or a dispersive
/// `ε_r(f)` at a solved frequency (a Drude model below its zero crossing)
/// — makes the proxy indefinite (or singular), and the preconditioned
/// COCG has no convergence basis. Such a spec is `invalid_spec` with
/// `solver.preconditioner = "ams"`. (A non-positive `mu_r` / `mu_r_diag`
/// component is rejected for every solver by the scalar material rules,
/// so `ν > 0` holds here.)
///
/// `jacobi` / `ilu0` need no guard: they precondition `A(ω)` itself, and
/// `Re ε_r < 0` turns the diagonal mass term `−ω² Re ε M_ii` positive,
/// moving `diag A` *away* from zero (no new breakdown); the direct LU of
/// the complex-symmetric `A(ω)` is indifferent to the sign.
///
/// With the default `solver.preconditioner = "auto"` (issue #930) the same
/// rule is not an error: it returns `Ok(Some(reason))` and the solve falls
/// back to `jacobi` with a warning ([`resolve_auto_preconditioner`]).
pub(super) fn validate_ams_materials(
    spec: &ProblemSpec,
    frequencies: &[Frequency],
) -> Result<Option<String>, CliError> {
    let explicit = match spec.solver {
        SolverSpec::Iterative {
            preconditioner: crate::spec::PreconditionerSpec::Ams,
            ..
        } => true,
        SolverSpec::Iterative {
            preconditioner: crate::spec::PreconditionerSpec::Auto,
            ..
        } => false,
        _ => return Ok(None),
    };
    match ams_material_conflict(spec, frequencies) {
        Some((error, _)) if explicit => Err(invalid(error)),
        Some((_, reason)) => Ok(Some(reason)),
        None => Ok(None),
    }
}

/// Scalar rules of a Floquet-port driven spec (Epic #837 Phase 4b): the
/// pieces core's [`geode_core::driven::floquet::FloquetCell`] does not
/// model are rejected rather than silently ignored.
pub(super) fn validate_floquet(spec: &ProblemSpec, analysis: Analysis) -> Result<(), CliError> {
    if spec.floquet_ports.is_empty() {
        if spec.incidence.is_some() || spec.scan.is_some() || spec.fixed_k_t.is_some() {
            return Err(invalid(
                "`incidence` / `scan` / `fixed_k_t` need `floquet_ports` (the two open faces of the unit cell)",
            ));
        }
        return Ok(());
    }
    if analysis != Analysis::Driven {
        return Err(invalid(format!(
            "`floquet_ports` apply to `driven` specs only (this is a `{}` spec)",
            analysis.name()
        )));
    }
    if spec.floquet_ports.len() != 2 {
        return Err(invalid(format!(
            "`floquet_ports` needs exactly two open faces (got {})",
            spec.floquet_ports.len()
        )));
    }
    if !spec.ports.is_empty() || !spec.wave_ports.is_empty() {
        return Err(invalid(
            "`floquet_ports` cannot be combined with lumped `ports` or `wave_ports`",
        ));
    }
    if spec.boundary_conditions.periodic.len() != 2 {
        return Err(invalid(
            "`floquet_ports` needs exactly two `boundary_conditions.periodic` pairs (the two \
             lattice vectors)",
        ));
    }
    let unsupported = |what: &str| {
        Err(invalid(format!(
            "`floquet_ports` do not support {what} (only PEC, real `eps_r`, optional \
             `conductivity_s_m` and the periodic lattice)"
        )))
    };
    if !spec.absorbing_regions.is_empty() {
        return unsupported("`absorbing_regions`");
    }
    if !spec.boundary_conditions.leontovich.is_empty() {
        return unsupported("Leontovich walls");
    }
    if !spec.boundary_conditions.silver_muller.is_empty() {
        return unsupported("Silver-Müller walls");
    }
    if spec.sensitivity.is_some() {
        return unsupported("a `sensitivity` section");
    }
    if spec.adaptive_mesh.is_some() {
        return unsupported("`adaptive_mesh`");
    }
    if spec.optimize.is_some() {
        return unsupported("an `optimize` section");
    }
    if spec.element_order == crate::spec::ElementOrderSpec::P2 {
        return unsupported("`element_order` other than 1");
    }
    for m in &spec.materials {
        if m.dispersion.is_some()
            || m.eps_r_diag.is_some()
            || m.mu_r_diag.is_some()
            || m.mu_r != 1.0
        {
            return Err(invalid(format!(
                "materials[{}]: `floquet_ports` need a plain `eps_r` (no dispersion, no \
                 anisotropic `eps_r_diag` / `mu_r_diag`, `mu_r = 1`)",
                m.physical_group
            )));
        }
    }
    for (i, f) in spec.floquet_ports.iter().enumerate() {
        if let Some(name) = &f.medium {
            let Some(m) = spec.materials.iter().find(|m| &m.physical_group == name) else {
                return Err(invalid(format!(
                    "floquet_ports[{i}].medium `{name}` is not a `materials` entry"
                )));
            };
            if m.conductivity_s_m.unwrap_or(0.0) != 0.0 {
                return Err(invalid(format!(
                    "floquet_ports[{i}].medium `{name}` must have zero `conductivity_s_m` \
                     (a Floquet port requires a lossless exterior)"
                )));
            }
            if !(m.eps_r[0].is_finite() && m.eps_r[0] > 0.0 && m.eps_r[1] == 0.0) {
                return Err(invalid(format!(
                    "floquet_ports[{i}].medium `{name}` must have a real positive `eps_r` (a \
                     lossless isotropic port medium)"
                )));
            }
        }
    }
    let n_drive = usize::from(spec.incidence.is_some())
        + usize::from(spec.scan.is_some())
        + usize::from(spec.fixed_k_t.is_some());
    if n_drive > 1 {
        return Err(invalid(
            "`incidence`, `scan` and `fixed_k_t` are mutually exclusive: give one",
        ));
    }
    let (angles_ok, what) = match (&spec.incidence, &spec.scan) {
        (Some(_), Some(_)) => unreachable!("n_drive <= 1"),
        (None, None) if spec.fixed_k_t.is_none() => {
            return Err(invalid(
                "`floquet_ports` need an `incidence`, a `scan` or a `fixed_k_t` (the plane-wave \
                 drive)",
            ));
        }
        (None, None) => (
            spec.fixed_k_t
                .as_ref()
                .is_some_and(|f| f.k_t.iter().all(|x| x.is_finite())),
            "fixed_k_t.k_t must be three finite components",
        ),
        (Some(i), None) => (
            i.theta_deg.is_finite() && (0.0..90.0).contains(&i.theta_deg) && i.phi_deg.is_finite(),
            "incidence.theta_deg must be in [0, 90) and phi_deg finite",
        ),
        (None, Some(sc)) => (
            sc.theta_deg.count >= 1
                && sc.theta_deg.start.is_finite()
                && sc.theta_deg.stop.is_finite()
                && (0.0..90.0).contains(&sc.theta_deg.start)
                && (0.0..90.0).contains(&sc.theta_deg.stop)
                && !sc.phi_deg.is_empty()
                && sc.phi_deg.iter().all(|x| x.is_finite()),
            "scan.theta_deg needs count >= 1 with start / stop in [0, 90), and phi_deg a \
             non-empty list of finite angles",
        ),
    };
    if !angles_ok {
        return Err(invalid(what));
    }
    Ok(())
}

/// Rules of the periodic boundary conditions and `eigen.bloch`
/// (Epic #837 Phase 4a); returns the resolved Bloch target. Everything
/// that needs the mesh (pair coverage, translation consistency) is the
/// matcher's, in [`build_periodic`].
pub(super) fn validate_periodic(
    spec: &ProblemSpec,
    analysis: Analysis,
) -> Result<Option<BlochTarget>, CliError> {
    let periodic = &spec.boundary_conditions.periodic;
    let bloch = spec.eigen.as_ref().and_then(|e| e.bloch.as_ref());
    for (i, p) in periodic.iter().enumerate() {
        if p.master == p.slave {
            return Err(invalid(format!(
                "boundary_conditions.periodic[{i}]: master and slave are both `{}`; a periodic \
                 pair joins two different surfaces",
                p.master
            )));
        }
        if let Some(d) = p.translation
            && !(d.iter().all(|x| x.is_finite()) && d.iter().any(|x| *x != 0.0))
        {
            return Err(invalid(format!(
                "boundary_conditions.periodic[{i}].translation must be finite and non-zero"
            )));
        }
    }
    if bloch.is_none() {
        if periodic.is_empty() || (analysis == Analysis::Driven && !spec.floquet_ports.is_empty()) {
            // A Floquet-port spec is checked by `validate_floquet`.
            return Ok(None);
        }
        return Err(invalid(if analysis == Analysis::Eigen {
            "`boundary_conditions.periodic` needs `eigen.bloch` (a wave vector or k-path): a \
             periodic eigen spec is a unit-cell band solve"
        } else {
            "`boundary_conditions.periodic` is supported by `eigen.bloch` specs only (periodic \
             driven specs need `floquet_ports` and an `incidence` / `scan`)"
        }));
    }
    let bloch = bloch.expect("checked above");
    if periodic.is_empty() {
        return Err(invalid(
            "`eigen.bloch` needs at least one `boundary_conditions.periodic` pair: a Bloch phase \
             is meaningless without a lattice vector",
        ));
    }
    if !spec.absorbing_regions.is_empty() {
        return Err(invalid(
            "`absorbing_regions` (UPML) cannot be combined with periodic boundaries: the stretch \
             is not periodic along the periodic axis, and the Bloch pencil is lossless",
        ));
    }
    if spec.sensitivity.is_some() {
        return Err(invalid("`sensitivity` is not supported with `eigen.bloch`"));
    }
    for m in &spec.materials {
        if m.eps_r[1] != 0.0
            || m.dispersion.is_some()
            || m.eps_r_diag
                .as_ref()
                .is_some_and(|d| d.components().iter().any(|c| c[1] != 0.0))
        {
            return Err(invalid(format!(
                "materials[{}]: `eigen.bloch` solves the lossless Bloch pencil; use a real \
                 `eps_r` (no loss, no dispersion)",
                m.physical_group
            )));
        }
    }
    match bloch {
        BlochSpec::Point(BlochPointSpec { k }) => {
            if !k.iter().all(|x| x.is_finite()) {
                return Err(invalid("eigen.bloch.k must be finite"));
            }
            Ok(Some(BlochTarget::Point(*k)))
        }
        BlochSpec::Path(BlochPathSpec {
            path,
            lattice,
            points_per_segment,
        }) => {
            let period = |name: &str, v: f64| -> Result<f64, CliError> {
                if v.is_finite() && v > 0.0 {
                    Ok(v)
                } else {
                    Err(invalid(format!(
                        "eigen.bloch.lattice.{name} must be finite and > 0 (got {v})"
                    )))
                }
            };
            let a = period("a", lattice.a)?;
            let b = period("b", lattice.b.unwrap_or(a))?;
            let c = period("c", lattice.c.unwrap_or(a))?;
            if path.len() < 2 {
                return Err(invalid("eigen.bloch.path needs at least two vertices"));
            }
            if *points_per_segment == 0 {
                return Err(invalid("eigen.bloch.points_per_segment must be ≥ 1"));
            }
            let mut vertices = Vec::with_capacity(path.len());
            for label in path {
                let k = bloch_label_k(label, [a, b, c]).ok_or_else(|| {
                    invalid(format!(
                        "eigen.bloch.path: unknown vertex label `{label}` (use G, X, Y, Z, M or R)"
                    ))
                })?;
                vertices.push((label.clone(), k));
            }
            if let Some(w) = vertices.windows(2).find(|w| w[0].1 == w[1].1) {
                return Err(invalid(format!(
                    "eigen.bloch.path: the segment {} → {} has zero length",
                    w[0].0, w[1].0
                )));
            }
            Ok(Some(BlochTarget::Path {
                vertices,
                points_per_segment: *points_per_segment,
            }))
        }
    }
}

/// Eigen-spec rules (scalar, before the mesh is read). The eigen pencil
/// must be **linear** in `λ = k₀²`: real or complex (passive) `ε_r` and
/// box-UPML `absorbing_regions` (stretch frozen at the shift frequency)
/// are allowed (issue #706); anything that makes the operator depend on
/// the unknown frequency, or that drives the system, is rejected rather
/// than silently ignored.
pub(super) fn validate_eigen(spec: &ProblemSpec) -> Result<(), CliError> {
    let e = spec
        .eigen
        .as_ref()
        .expect("eigen spec has an eigen section");
    if e.n_modes == 0 {
        return Err(invalid("eigen.n_modes must be ≥ 1"));
    }
    if !(e.shift.is_finite() && e.shift > 0.0) {
        return Err(invalid(format!(
            "eigen.shift must be finite and > 0 (got {}); a zero shift makes K − σM \
             singular on the curl-curl gradient nullspace",
            e.shift
        )));
    }
    if e.max_iters == 0 {
        return Err(invalid("eigen.max_iters must be ≥ 1"));
    }
    if !(e.tol.is_finite() && e.tol > 0.0) {
        return Err(invalid(format!(
            "eigen.tol must be finite and > 0 (got {})",
            e.tol
        )));
    }
    if !(e.residual_tol.is_finite() && e.residual_tol > 0.0) {
        return Err(invalid(format!(
            "eigen.residual_tol must be finite and > 0 (got {})",
            e.residual_tol
        )));
    }
    if !spec.ports.is_empty() {
        return Err(invalid(
            "an eigen spec cannot have `ports`: lumped ports are driven resistive terminations, \
             and the eigen solve computes source-free resonances",
        ));
    }
    if spec.frequencies.is_some() {
        return Err(invalid(
            "an eigen spec cannot have `frequencies`; the eigen target is `eigen.shift`",
        ));
    }
    if !spec.boundary_conditions.leontovich.is_empty() {
        return Err(invalid(
            "an eigen spec cannot have Leontovich walls: the surface impedance \
             Z_s ∝ sqrt(j·omega·mu0 / sigma) depends on the frequency, which in an eigen solve \
             is the unknown — the operator becomes a nonlinear eigenvalue problem A(k0)x = 0, \
             not the linear pencil K x = k0² M x the shift-invert Lanczos solves (model the loss \
             with a lossy `materials` region inside PEC walls, or use `geode driven` at known \
             frequencies)",
        ));
    }
    if !spec.boundary_conditions.silver_muller.is_empty() {
        return Err(invalid(
            "an eigen spec cannot have Silver-Müller walls: the absorbing-boundary term \
             j·k0·∫(n×E)·(n×v) is linear in k0, not in k0², so the operator becomes a quadratic \
             (nonlinear) eigenvalue problem rather than the linear pencil K x = k0² M x the \
             shift-invert Lanczos solves — use `absorbing_regions` (box UPML, evaluated at the \
             shift frequency) for an open-cavity eigen solve",
        ));
    }
    if !spec.wave_ports.is_empty() {
        return Err(invalid(
            "an eigen spec cannot have `wave_ports`: a wave port is a driven, frequency-dependent \
             modal boundary (its admittance depends on the unknown eigenfrequency) — use \
             `absorbing_regions` for an open-cavity eigen solve",
        ));
    }
    if let SolverSpec::Iterative { .. } = spec.solver {
        return Err(invalid(
            "an eigen spec supports only `solver.mode = \"direct\"` (the shift-invert \
             Lanczos factors K − σM once with sparse LU)",
        ));
    }
    // Im(eps_r) < 0 (passive loss) is allowed; Im > 0 (gain) was rejected
    // for every analysis above.
    if let Some(m) = spec.materials.iter().find(|m| m.eps_r[0] <= 0.0) {
        return Err(invalid(format!(
            "materials[{}].eps_r must have Re > 0 for the eigen solve",
            m.physical_group
        )));
    }
    if let Some(m) = spec.materials.iter().find(|m| {
        m.eps_r_diag
            .is_some_and(|d| d.components().iter().any(|c| c[0] <= 0.0))
    }) {
        return Err(invalid(format!(
            "materials[{}].eps_r_diag must have Re > 0 on every axis for the eigen solve",
            m.physical_group
        )));
    }
    Ok(())
}

/// `sweep`-section rules (scalar, before the mesh is read; issue #708).
/// The adaptive (PROM) sweep projects a frequency-independent operator
/// and samples it with direct-LU snapshot solves, so it needs the direct
/// solver and no per-frequency re-assembly (UPML). Lumped, wave and mixed
/// port sets are all supported (wave ports: issue #774).
pub(super) fn validate_sweep(spec: &ProblemSpec, analysis: Analysis) -> Result<(), CliError> {
    let Some(sweep) = &spec.sweep else {
        return Ok(());
    };
    if !matches!(analysis, Analysis::Driven | Analysis::Extract) {
        return Err(invalid(format!(
            "`sweep` applies to driven / extract specs only (this is a `{}` spec)",
            analysis.name()
        )));
    }
    let Some(a) = &sweep.adaptive else {
        return Ok(());
    };
    if !(a.tolerance.is_finite() && a.tolerance > 0.0 && a.tolerance < 1.0) {
        return Err(invalid(format!(
            "sweep.adaptive.tolerance must be in (0, 1) (got {})",
            a.tolerance
        )));
    }
    if a.max_snapshots == 0 {
        return Err(invalid("sweep.adaptive.max_snapshots must be ≥ 1"));
    }
    let remedy = "remove `sweep.adaptive` to run the dense sweep";
    if !spec.absorbing_regions.is_empty() {
        return Err(invalid(format!(
            "sweep.adaptive does not support `absorbing_regions`: the matched UPML stretch is \
             frequency-dependent, so the operator is re-assembled per frequency and cannot be \
             projected once (use Silver-Müller walls for an adaptive open-boundary sweep); \
             {remedy}"
        )));
    }
    if !matches!(spec.solver, SolverSpec::Direct {}) {
        return Err(invalid(format!(
            "sweep.adaptive needs `solver.mode = \"direct\"`: its snapshot solves are sparse-LU \
             factorizations; {remedy}"
        )));
    }
    Ok(())
}

/// The **floating-PEC** rule for `solver.preconditioner = "ams"` (issue
/// #744). Each connected component of the `boundary_conditions.pec`
/// triangles (connected through triangle edges,
/// [`triangle_node_components`]) beyond one reference component adds a
/// near-kernel mode of the driven curl-curl — the gradient of that
/// conductor's own potential — that the AMS gradient space (built on the
/// free nodes only) cannot represent, and AMS COCG then stalls or drifts
/// (measured: a 228k-edge `geode mesh` spiral with floating PEC-shell
/// conductors stalls at 0.49 after 5000 iterations). The reference is the
/// component touching the mesh's bounding box at the most nodes (the outer
/// wall), else the largest; every other component is *floating* and the
/// spec is rejected up front, naming those components' PEC groups, rather
/// than failing after the iteration budget.
pub(super) fn check_ams_floating_pec(nodes: &[[f64; 3]], pec: &[Surface]) -> Result<(), CliError> {
    let lists: Vec<&[[u32; 3]]> = pec.iter().map(|s| s.triangles.as_slice()).collect();
    let comps = triangle_node_components(nodes.len(), &lists);
    if comps.count < 2 {
        return Ok(());
    }
    // Bounding box (tolerance relative to its diagonal).
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in nodes {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let diag = (0..3).map(|d| (hi[d] - lo[d]).powi(2)).sum::<f64>().sqrt();
    let tol = 1e-9 * diag.max(f64::MIN_POSITIVE);
    let on_box =
        |p: &[f64; 3]| (0..3).any(|d| (p[d] - lo[d]).abs() <= tol || (hi[d] - p[d]).abs() <= tol);
    let mut size = vec![0usize; comps.count];
    let mut box_nodes = vec![0usize; comps.count];
    for (n, label) in comps.label.iter().enumerate() {
        if let Some(k) = *label {
            size[k as usize] += 1;
            if on_box(&nodes[n]) {
                box_nodes[k as usize] += 1;
            }
        }
    }
    let reference = (0..comps.count)
        .max_by_key(|&k| (box_nodes[k], size[k]))
        .expect("at least two components");
    let floating: Vec<String> = (0..comps.count)
        .filter(|&k| k != reference)
        .map(|k| {
            let names: Vec<String> = pec
                .iter()
                .filter(|s| {
                    s.triangles
                        .iter()
                        .flatten()
                        .any(|&n| comps.label[n as usize] == Some(k as u32))
                })
                .map(|s| format!("`{}`", s.name))
                .collect();
            names.join(" + ")
        })
        .collect();
    let groups_of_ref: Vec<String> = pec
        .iter()
        .filter(|s| {
            s.triangles
                .iter()
                .flatten()
                .any(|&n| comps.label[n as usize] == Some(reference as u32))
        })
        .map(|s| format!("`{}`", s.name))
        .collect();
    Err(invalid(format!(
        "solver.preconditioner = \"ams\" does not converge with floating PEC conductors: the \
         `boundary_conditions.pec` surfaces form {} disconnected components, and {} {} not \
         connected to the outer PEC ({}). Each floating conductor adds a near-kernel mode the \
         AMS gradient space cannot represent, so COCG stalls or drifts (issue #744). Model those \
         conductors as `boundary_conditions.leontovich` surfaces, or use `solver.mode = \
         \"direct\"`",
        comps.count,
        floating.join("; "),
        if floating.len() == 1 { "is" } else { "are" },
        groups_of_ref.join(" + "),
    )))
}

/// The **same-PEC-component** rule for current paths (PR #718).
///
/// The grounded node set of the magnetostatic solve is the node set of the
/// `boundary_conditions.pec` triangles plus every path's source/sink
/// contact triangles (exactly the triangles whose edges
/// [`Problem::pec_mask`] constrains), connected through those triangle
/// edges ([`triangle_node_components`]). Each connected component is a
/// kernel direction of the constrained curl-curl, so each must receive zero
/// net current *per path*; for an open path that means its source and sink
/// must touch the same component. Touching *some* PEC node (checked above)
/// is necessary but not sufficient: two disconnected PEC islands (e.g.
/// coax end caps without the shield joining them) would otherwise produce a
/// meaningless, non-SPD `L` with no solver error.
pub(super) fn check_path_components(
    paths: &[CurrentPath],
    n_nodes: usize,
    pec: &[Surface],
) -> Result<(), CliError> {
    let mut lists: Vec<&[[u32; 3]]> = pec.iter().map(|s| s.triangles.as_slice()).collect();
    for path in paths {
        lists.push(&path.source.triangles);
        lists.push(&path.sink.triangles);
    }
    let comps = triangle_node_components(n_nodes, &lists);
    // PEC groups touching a component, for the message.
    let groups_of = |k: u32| -> String {
        let names: Vec<String> = pec
            .iter()
            .filter(|s| {
                s.triangles
                    .iter()
                    .flatten()
                    .any(|&n| comps.label[n as usize] == Some(k))
            })
            .map(|s| format!("`{}`", s.name))
            .collect();
        if names.is_empty() {
            "no PEC group".to_string()
        } else {
            names.join(", ")
        }
    };
    for path in paths {
        let src = comps.touched(&path.source_nodes);
        let sink = comps.touched(&path.sink_nodes);
        // Terminal faces are themselves contacts, so each is one connected
        // component on its own; a face spanning two would already join them.
        if src != sink {
            let desc = |cs: &[u32]| -> String {
                cs.iter()
                    .map(|&k| format!("component {k} ({})", groups_of(k)))
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            return Err(invalid(format!(
                "inductance path `{}`: source `{}` and sink `{}` touch different connected \
                  components of the PEC wall (source: {}; sink: {}; {} component(s) in total) — \
                  the current must return through ONE connected PEC conductor, otherwise the \
                  magnetostatic problem is inconsistent and L is meaningless; add the PEC \
                  surface that connects them (e.g. the outer shield / return wall) to \
                  `boundary_conditions.pec`",
                path.name,
                path.source.name,
                path.sink.name,
                desc(&src),
                desc(&sink),
                comps.count
            )));
        }
    }
    Ok(())
}

/// Reject a Silver-Müller wall that shares an edge with a wave-port rim
/// (issue #776).
///
/// A wave port's modes are solved with a PEC rim (`project_port_face`
/// eliminates the rim edges). Next to a Leontovich wall (`|Z_s| ≪ η₀`)
/// that is a valid first-order model, but a Silver-Müller wall
/// (`Z_s = η₀`) is an open aperture, not a perturbed conductor, so the
/// PEC-rim mode no longer describes the field there. The rim of a port is
/// its edges that bound exactly one port triangle; only rim edges left
/// unconstrained by PEC (`pec_mask == true`) can couple to the wall.
pub(super) fn check_silver_muller_port_rims(
    wave_ports: &[WavePortDef],
    silver_muller: &[Surface],
    edges: &[[u32; 2]],
    pec_mask: &[bool],
) -> Result<(), CliError> {
    use std::collections::{HashMap, HashSet};
    if wave_ports.is_empty() || silver_muller.is_empty() {
        return Ok(());
    }
    let key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let tri_edges = |t: &[u32; 3]| [key(t[0], t[1]), key(t[0], t[2]), key(t[1], t[2])].into_iter();
    let pec_edges: HashSet<(u32, u32)> = edges
        .iter()
        .zip(pec_mask)
        .filter(|&(_, &free)| !free)
        .map(|(e, _)| key(e[0], e[1]))
        .collect();
    let sm_edges: Vec<HashSet<(u32, u32)>> = silver_muller
        .iter()
        .map(|s| s.triangles.iter().flat_map(tri_edges).collect())
        .collect();
    for w in wave_ports {
        let mut count: HashMap<(u32, u32), usize> = HashMap::new();
        for e in w.surface.triangles.iter().flat_map(tri_edges) {
            *count.entry(e).or_default() += 1;
        }
        let rim: Vec<(u32, u32)> = count
            .into_iter()
            .filter(|&(e, n)| n == 1 && !pec_edges.contains(&e))
            .map(|(e, _)| e)
            .collect();
        for (sm, set) in silver_muller.iter().zip(&sm_edges) {
            let n = rim.iter().filter(|e| set.contains(e)).count();
            if n > 0 {
                return Err(invalid(format!(
                    "Silver-Müller wall `{}` shares {n} edge(s) with the rim of wave port `{}`: \
                     wave-port modes are solved with a PEC rim, which is a valid first-order \
                     model next to a Leontovich (good-conductor) wall but not next to an \
                     absorbing wall — keep Silver-Müller walls off the port rim (e.g. feed the \
                     port through a PEC or Leontovich guide section)",
                    sm.name, w.surface.name
                )));
            }
        }
    }
    Ok(())
}

/// Scalar rules for `absorbing_regions` and `wave_ports` (before the mesh
/// is read). The eigen-spec rejections live in [`validate_eigen`].
pub(super) fn validate_open_boundaries(spec: &ProblemSpec) -> Result<(), CliError> {
    let mut seen = std::collections::HashSet::new();
    for u in &spec.absorbing_regions {
        let name = &u.physical_group;
        if !seen.insert(name.as_str()) {
            return Err(invalid(format!(
                "absorbing region `{name}` is listed more than once"
            )));
        }
        for (field, v) in [("thickness", u.thickness), ("sigma_0", u.sigma_0)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(invalid(format!(
                    "absorbing_regions[{name}].{field} must be finite and > 0 (got {v})"
                )));
            }
        }
    }
    if spec.wave_ports.is_empty() {
        return Ok(());
    }
    for w in &spec.wave_ports {
        let name = &w.physical_group;
        if w.n_modes == 0 {
            return Err(invalid(format!("wave_ports[{name}].n_modes must be ≥ 1")));
        }
        if let Some(a) = &w.a_inc {
            if a.len() != w.n_modes {
                return Err(invalid(format!(
                    "wave_ports[{name}].a_inc has {} entries but n_modes = {} (one incident \
                     amplitude per mode)",
                    a.len(),
                    w.n_modes
                )));
            }
            if a.iter()
                .any(|z| *z == [0.0, 0.0] || !z.iter().all(|x| x.is_finite()))
            {
                return Err(invalid(format!(
                    "wave_ports[{name}].a_inc entries must be finite and non-zero (every mode \
                     is an S-parameter excitation)"
                )));
            }
        }
        if let Some(r) = w.reference_ohm
            && !(r.is_finite() && r > 0.0)
        {
            return Err(invalid(format!(
                "wave_ports[{name}].reference_ohm must be finite and > 0 (got {r})"
            )));
        }
        if let Some(t) = w.hybrid.and_then(|h| h.accuracy_threshold)
            && !(t.is_finite() && t > 0.0)
        {
            return Err(invalid(format!(
                "wave_ports[{name}].hybrid.accuracy_threshold must be finite and > 0 (got {t})"
            )));
        }
        if let Some(t) = w.hybrid.and_then(|h| h.impedance_accuracy_threshold)
            && !(t.is_finite() && t > 0.0)
        {
            return Err(invalid(format!(
                "wave_ports[{name}].hybrid.impedance_accuracy_threshold must be finite and > 0 \
                 (got {t})"
            )));
        }
    }
    Ok(())
}

/// Each dimension-2 physical group may carry at most one role; ports,
/// wave ports and impedance walls may not be listed twice (a duplicate
/// would double-count its surface term).
pub(super) fn validate_surface_roles(spec: &ProblemSpec) -> Result<(), CliError> {
    let bcs = &spec.boundary_conditions;
    let mut roles: BTreeMap<&str, &'static str> = BTreeMap::new();
    let (terminals, ground): (Vec<&str>, Vec<&str>) = match &spec.capacitance {
        Some(c) => (
            c.terminals.iter().map(String::as_str).collect(),
            c.ground.iter().map(String::as_str).collect(),
        ),
        None => (Vec::new(), Vec::new()),
    };
    let (sources, sinks): (Vec<&str>, Vec<&str>) = match &spec.inductance {
        Some(ind) => (
            ind.paths.iter().map(|p| p.source.as_str()).collect(),
            ind.paths.iter().map(|p| p.sink.as_str()).collect(),
        ),
        None => (Vec::new(), Vec::new()),
    };
    let conduction_terminals: Vec<&str> = match &spec.conduction {
        Some(c) => c.terminals.iter().map(String::as_str).collect(),
        None => Vec::new(),
    };
    let eqs_terminals: Vec<&str> = match &spec.eqs {
        Some(e) => e.terminals.iter().map(|t| t.name.as_str()).collect(),
        None => Vec::new(),
    };
    let eqs_floating: Vec<&str> = match &spec.eqs {
        Some(e) => e.floating.iter().map(String::as_str).collect(),
        None => Vec::new(),
    };
    let eqs_samples: Vec<&str> = match &spec.eqs {
        Some(e) => e
            .transient
            .iter()
            .filter_map(|t| t.pulse_train.as_ref())
            .flat_map(|p| &p.samples)
            .map(String::as_str)
            .collect(),
        None => Vec::new(),
    };
    let lists: [(&'static str, Vec<&str>); 15] = [
        (
            "port",
            spec.ports
                .iter()
                .map(|p| p.physical_group.as_str())
                .collect(),
        ),
        (
            "Floquet port",
            spec.floquet_ports
                .iter()
                .map(|f| f.physical_group.as_str())
                .collect(),
        ),
        (
            "wave port",
            spec.wave_ports
                .iter()
                .map(|w| w.physical_group.as_str())
                .collect(),
        ),
        ("PEC surface", bcs.pec.iter().map(String::as_str).collect()),
        (
            "Leontovich wall",
            bcs.leontovich
                .iter()
                .map(|l| l.physical_group.as_str())
                .collect(),
        ),
        (
            "Silver-Müller wall",
            bcs.silver_muller.iter().map(String::as_str).collect(),
        ),
        (
            "periodic face",
            bcs.periodic
                .iter()
                .flat_map(|p| [p.master.as_str(), p.slave.as_str()])
                .collect(),
        ),
        ("capacitance terminal", terminals),
        ("capacitance ground surface", ground),
        ("inductance source terminal", sources),
        ("inductance sink terminal", sinks),
        ("conduction terminal", conduction_terminals),
        ("eqs terminal", eqs_terminals),
        ("eqs floating conductor", eqs_floating),
        ("eqs sample group", eqs_samples),
    ];
    for (role, names) in &lists {
        for &name in names {
            match roles.insert(name, role) {
                None => {}
                // Repeating a PEC name is harmless (same mask).
                Some(prev) if prev == *role && *role == "PEC surface" => {}
                Some(prev) if prev == *role => {
                    return Err(invalid(if *role == "port" {
                        format!(
                            "physical group `{name}` is listed as more than one port — each \
                             port must name a distinct surface"
                        )
                    } else {
                        format!("physical group `{name}` is listed as more than one {role}")
                    }));
                }
                Some(prev) => {
                    let terminal = prev.starts_with("inductance") || role.starts_with("inductance");
                    let why = match (prev == "PEC surface" || *role == "PEC surface", terminal) {
                        (true, true) => {
                            " — inductance terminals are PEC contacts automatically, do not also \
                             list them under `boundary_conditions.pec`"
                        }
                        (true, false) => " — its edges would be eliminated",
                        _ => "",
                    };
                    let a = |r: &str| {
                        if r.starts_with(['a', 'e', 'i', 'o', 'u']) {
                            "an"
                        } else {
                            "a"
                        }
                    };
                    let (a_prev, a_role) = (a(prev), a(role));
                    return Err(invalid(format!(
                        "physical group `{name}` is both {a_prev} {prev} and {a_role} {role}{why}; a surface \
                         carries at most one of port / wave port / PEC / Leontovich / \
                         Silver-Müller / periodic face / capacitance terminal / capacitance ground / \
                         inductance source / inductance sink"
                    )));
                }
            }
        }
    }
    Ok(())
}
