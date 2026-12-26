//! Moved out of `problem/mod.rs` (issue #1621): pure move, no logic change.

use super::*;

/// One spec's named physical groups looked up against one mesh's
/// `(dim, tag) → name` table, with every miss collected for one error. The
/// tetrahedral and the meridian loader share it (issue #2013): the lookup is
/// the same on both meshes, and only the dimension of a material region and
/// of a boundary differs — `3` and `2` on a tet mesh, `2` and `1` on a
/// meridian triangle mesh.
pub(super) struct GroupLookup<'a> {
    groups: &'a BTreeMap<(i32, i32), String>,
    material_dim: i32,
    boundary_dim: i32,
    /// Every miss so far, in traversal order.
    missing: Vec<String>,
}

/// The scalar columns of a spec: its material regions and the electrodes
/// and samples of its `capacitance`, `conduction` and `eqs` sections, each
/// in spec order. Both geometries resolve exactly these (issue #2013); the
/// full-wave, shape-parameter and thermal columns are 3-D only.
pub(super) struct ScalarGroupTags<T> {
    pub(super) material: Vec<T>,
    pub(super) capacitance_terminal: Vec<T>,
    pub(super) capacitance_ground: Vec<T>,
    pub(super) conduction_terminal: Vec<T>,
    pub(super) eqs_terminal: Vec<T>,
    pub(super) eqs_floating: Vec<T>,
    pub(super) eqs_sample: Vec<T>,
}

/// The scalar columns of an axisymmetric spec, resolved against its meridian
/// triangle mesh (dim 2 = material regions, dim 1 = boundary curves) and
/// collected into one error like [`resolve_group_tags`]. Every other section
/// is rejected before the mesh is read.
pub(super) fn resolve_axisymmetric_group_tags(
    spec: &ProblemSpec,
    tagged_tri: &TaggedTriMesh,
) -> Result<ScalarGroupTags<i32>, CliError> {
    let mut lookup = GroupLookup::new(&tagged_tri.physical_groups, 2, 1);
    let tags = lookup.resolve_scalar(spec);
    lookup.finish()?;
    Ok(tags.resolved())
}

impl<'a> GroupLookup<'a> {
    /// A lookup over `groups`, with material regions in `material_dim` and
    /// boundaries in `boundary_dim`.
    fn new(groups: &'a BTreeMap<(i32, i32), String>, material_dim: i32, boundary_dim: i32) -> Self {
        Self {
            groups,
            material_dim,
            boundary_dim,
            missing: Vec::new(),
        }
    }

    /// Numeric tag of the physical group named `name` in dimension `dim`;
    /// `None` when the mesh defines no such group — the lookup behind
    /// `TaggedTetMesh::physical_group_tag` and `TaggedTriMesh::physical_group_tag`.
    fn tag(&self, dim: i32, name: &str) -> Option<i32> {
        self.groups
            .iter()
            .find(|((d, _), n)| *d == dim && n.as_str() == name)
            .map(|((_, tag), _)| *tag)
    }

    /// [`Self::tag`], collecting a miss for [`Self::finish`].
    fn resolve(&mut self, dim: i32, name: &str, role: &str) -> Option<i32> {
        let tag = self.tag(dim, name);
        if tag.is_none() {
            self.missing.push(format!("`{name}` (dim {dim}, {role})"));
        }
        tag
    }

    /// [`Self::resolve`] over a column of names, in order.
    fn column<I>(&mut self, dim: i32, names: I, role: &str) -> Vec<Option<i32>>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        names
            .into_iter()
            .map(|name| self.resolve(dim, name.as_ref(), role))
            .collect()
    }

    /// Collect a miss unless `name` is a boundary or a material group (a
    /// shape parameter's, issue #883): it is reported against both.
    fn boundary_or_material(&mut self, name: &str, role: &str) {
        if self.tag(self.boundary_dim, name).is_none()
            && self.tag(self.material_dim, name).is_none()
        {
            self.missing.push(format!(
                "`{name}` (dim {} or {}, {role})",
                self.boundary_dim, self.material_dim
            ));
        }
    }

    /// The scalar columns of `spec`, each resolved against this mesh's
    /// dimensions.
    fn resolve_scalar(&mut self, spec: &ProblemSpec) -> ScalarGroupTags<Option<i32>> {
        let (material_dim, boundary_dim) = (self.material_dim, self.boundary_dim);
        let material = self.column(
            material_dim,
            spec.materials.iter().map(|m| &m.physical_group),
            "material",
        );
        let (capacitance_terminal, capacitance_ground) = match &spec.capacitance {
            Some(c) => (
                self.column(boundary_dim, &c.terminals, "capacitance terminal"),
                self.column(boundary_dim, &c.ground, "capacitance ground"),
            ),
            None => (Vec::new(), Vec::new()),
        };
        let conduction_terminal = match &spec.conduction {
            Some(c) => self.column(boundary_dim, &c.terminals, "conduction terminal"),
            None => Vec::new(),
        };
        let (eqs_terminal, eqs_floating, eqs_sample) = match &spec.eqs {
            Some(e) => (
                self.column(
                    boundary_dim,
                    e.terminals.iter().map(|t| &t.name),
                    "eqs terminal",
                ),
                self.column(boundary_dim, &e.floating, "eqs floating conductor"),
                self.column(
                    boundary_dim,
                    e.transient
                        .iter()
                        .filter_map(|t| t.pulse_train.as_ref())
                        .flat_map(|p| &p.samples),
                    "eqs sample",
                ),
            ),
            None => (Vec::new(), Vec::new(), Vec::new()),
        };
        ScalarGroupTags {
            material,
            capacitance_terminal,
            capacitance_ground,
            conduction_terminal,
            eqs_terminal,
            eqs_floating,
            eqs_sample,
        }
    }

    /// `Ok` once every name resolved, otherwise the one error listing every
    /// miss and the groups the mesh defines.
    fn finish(self) -> Result<(), CliError> {
        if self.missing.is_empty() {
            return Ok(());
        }
        let available = self
            .groups
            .iter()
            .map(|((dim, _), name)| format!("`{name}` (dim {dim})"))
            .collect();
        Err(CliError::UnresolvedGroups {
            missing: self.missing,
            available,
        })
    }
}

/// Drop the `Option` from a fully-resolved column. Sound only once
/// [`GroupLookup::finish`] returned `Ok`: every miss was collected there.
fn resolved(tags: Vec<Option<i32>>) -> Vec<i32> {
    tags.into_iter()
        .map(|t| t.expect("every unresolved group was collected into `missing`"))
        .collect()
}

/// [`resolved`] for a column whose rows are fixed-size groups of tags
/// (a periodic master/slave pair, an inductance conductor/source/sink).
fn resolved_n<const N: usize>(tags: Vec<[Option<i32>; N]>) -> Vec<[i32; N]> {
    tags.into_iter()
        .map(|row| row.map(|t| t.expect("every unresolved group was collected into `missing`")))
        .collect()
}

impl ScalarGroupTags<Option<i32>> {
    /// The columns with the `Option` dropped: [`resolved`] over each, sound
    /// only once [`GroupLookup::finish`] returned `Ok`.
    fn resolved(self) -> ScalarGroupTags<i32> {
        ScalarGroupTags {
            material: resolved(self.material),
            capacitance_terminal: resolved(self.capacitance_terminal),
            capacitance_ground: resolved(self.capacitance_ground),
            conduction_terminal: resolved(self.conduction_terminal),
            eqs_terminal: resolved(self.eqs_terminal),
            eqs_floating: resolved(self.eqs_floating),
            eqs_sample: resolved(self.eqs_sample),
        }
    }
}

/// Resolve every named group against the mesh, collecting *all*
/// the failures before returning: a spec with several bad names reports
/// them in one [`CliError::UnresolvedGroups`], not one per run.
pub(super) fn resolve_group_tags(
    spec: &ProblemSpec,
    tagged: &TaggedTetMesh,
) -> Result<GroupTags, CliError> {
    let mut lookup = GroupLookup::new(&tagged.mesh.physical_groups, 3, 2);
    let scalar = lookup.resolve_scalar(spec);
    let pec_tags = lookup.column(2, &spec.boundary_conditions.pec, "pec");
    let leon_tags = lookup.column(
        2,
        spec.boundary_conditions
            .leontovich
            .iter()
            .map(|l| &l.physical_group),
        "leontovich",
    );
    let port_tags = lookup.column(2, spec.ports.iter().map(|p| &p.physical_group), "port");
    let sm_tags = lookup.column(2, &spec.boundary_conditions.silver_muller, "silver_muller");
    let periodic_tags: Vec<[Option<i32>; 2]> = spec
        .boundary_conditions
        .periodic
        .iter()
        .map(|p| {
            [
                lookup.resolve(2, &p.master, "periodic master"),
                lookup.resolve(2, &p.slave, "periodic slave"),
            ]
        })
        .collect();
    let upml_tags = lookup.column(
        3,
        spec.absorbing_regions.iter().map(|u| &u.physical_group),
        "absorbing_region",
    );
    let floquet_tags = lookup.column(
        2,
        spec.floquet_ports.iter().map(|f| &f.physical_group),
        "floquet_port",
    );
    let wave_tags = lookup.column(
        2,
        spec.wave_ports.iter().map(|w| &w.physical_group),
        "wave_port",
    );
    let heat_region_names: Vec<&str> = match (&spec.thermal, &spec.self_heating) {
        (Some(t), _) => t
            .regions
            .iter()
            .map(|r| r.physical_group.as_str())
            .collect(),
        (_, Some(h)) => h
            .regions
            .iter()
            .map(|r| r.physical_group.as_str())
            .collect(),
        _ => Vec::new(),
    };
    let heat_fixed_names: Vec<&str> = match (&spec.thermal, &spec.self_heating) {
        (Some(t), _) => t
            .fixed_temperatures
            .iter()
            .map(|f| f.surface.as_str())
            .collect(),
        (_, Some(h)) => h
            .fixed_temperatures
            .iter()
            .map(|f| f.surface.as_str())
            .collect(),
        _ => Vec::new(),
    };
    let stress = spec
        .thermal
        .as_ref()
        .and_then(|t| t.stress.as_ref())
        .or_else(|| spec.self_heating.as_ref().and_then(|h| h.stress.as_ref()));
    let stress_names: Vec<_> = stress
        .into_iter()
        .flat_map(|s| s.constraints.iter().map(|c| c.surface.as_str()))
        .collect();
    let stress_tags = lookup.column(2, &stress_names, "stress displacement surface");
    let heat_region_tags = lookup.column(3, &heat_region_names, "heat region");
    let heat_fixed_tags = lookup.column(2, &heat_fixed_names, "fixed-temperature surface");
    let heat_terminal_tags = match &spec.self_heating {
        Some(h) => lookup.column(
            2,
            h.terminals.iter().map(|t| &t.surface),
            "self-heating terminal",
        ),
        None => Vec::new(),
    };
    let path_tags: Vec<[Option<i32>; 3]> = match &spec.inductance {
        Some(ind) => ind
            .paths
            .iter()
            .map(|p| {
                [
                    lookup.resolve(3, &p.conductor, "inductance conductor"),
                    lookup.resolve(2, &p.source, "inductance source"),
                    lookup.resolve(2, &p.sink, "inductance sink"),
                ]
            })
            .collect(),
        None => Vec::new(),
    };
    let sensitivity_tags: Vec<Option<i32>> = spec
        .sensitivity
        .iter()
        .flat_map(|sens| &sens.parameters)
        .map(|prm| match (prm.kind.is_material(), &prm.physical_group) {
            (true, Some(g)) => lookup.resolve(3, g, "sensitivity parameter"),
            _ => None,
        })
        .collect();
    // Shape parameters (issue #883) bind 2-D or 3-D groups by name.
    for prm in spec
        .sensitivity
        .iter()
        .flat_map(|sens| &sens.parameters)
        .filter(|p| p.kind.is_shape())
    {
        for (g, role) in shape_groups(prm)
            .iter()
            .map(|g| (g, "sensitivity shape group"))
            .chain(
                prm.pinned
                    .iter()
                    .flatten()
                    .map(|g| (g, "sensitivity pinned group")),
            )
        {
            lookup.boundary_or_material(g, role);
        }
    }
    lookup.finish()?;

    Ok(GroupTags {
        scalar: scalar.resolved(),
        pec: resolved(pec_tags),
        leontovich: resolved(leon_tags),
        port: resolved(port_tags),
        silver_muller: resolved(sm_tags),
        wave: resolved(wave_tags),
        periodic: resolved_n(periodic_tags),
        upml: resolved(upml_tags),
        floquet: resolved(floquet_tags),
        heat_region: resolved(heat_region_tags),
        heat_fixed: resolved(heat_fixed_tags),
        stress_surfaces: resolved(stress_tags),
        heat_terminal: resolved(heat_terminal_tags),
        inductance_path: resolved_n(path_tags),
        sensitivity: sensitivity_tags,
    })
}

/// Build the material tables from the spec's `materials[]` and their
/// resolved tags: the scalar and diagonal-tensor permittivity and
/// permeability per tag, the dispersive regions evaluated at their
/// reference frequency, and the per-tet vectors derived from them.
///
/// Any region the spec does not name is vacuum.
pub(super) fn resolve_materials(
    spec: &ProblemSpec,
    material_tags: &[i32],
    tagged: &TaggedTetMesh,
    frequencies: &[Frequency],
    lu: f64,
) -> Result<MaterialTables, CliError> {
    let mut eps_by_tag: BTreeMap<i32, c64> = BTreeMap::new();
    let mut mu_by_tag: BTreeMap<i32, f64> = BTreeMap::new();
    let mut eps_diag_by_tag: BTreeMap<i32, [c64; 3]> = BTreeMap::new();
    let mut mu_diag_by_tag: BTreeMap<i32, [f64; 3]> = BTreeMap::new();
    let mut sigma_by_tag: BTreeMap<i32, f64> = BTreeMap::new();
    let mut dispersion: Vec<DispersiveRegion> = Vec::new();
    for (m, tag) in spec.materials.iter().zip(material_tags) {
        let tag = *tag;
        if let Some(s) = m.conductivity_s_m.filter(|&s| s > 0.0) {
            sigma_by_tag.insert(tag, s);
        }
        if let Some(d) = &m.eps_r_diag {
            eps_diag_by_tag.insert(tag, d.components().map(|[re, im]| c64::new(re, im)));
        }
        if let Some(d) = &m.mu_r_diag {
            mu_diag_by_tag.insert(tag, d.components());
        }
        let eps = match &m.dispersion {
            None if m.eps_r_diag.is_some() => {
                let d = eps_diag_by_tag[&tag];
                (d[0] + d[1] + d[2]) / 3.0
            }
            None => c64::new(m.eps_r[0], m.eps_r[1]),
            Some(d) => {
                let model = DispersionModel::from_spec(d).expect("validated above");
                // The DS fit point, else (Debye / Drude) the first solved
                // frequency — a dispersive spec is a driven / extract one,
                // which always has frequencies (validated above).
                let f_ref = d.f_ref_hz().unwrap_or_else(|| {
                    frequencies
                        .first()
                        .expect("a dispersive spec has frequencies")
                        .hz
                });
                let eps = model.eps(f_ref);
                dispersion.push(DispersiveRegion {
                    name: m.physical_group.clone(),
                    tag,
                    model,
                    spec: d.clone(),
                });
                eps
            }
        };
        if eps_by_tag.insert(tag, eps).is_some() {
            return Err(invalid(format!(
                "material for `{}` listed more than once",
                m.physical_group
            )));
        }
        mu_by_tag.insert(
            tag,
            m.mu_r_diag.map_or(m.mu_r, |d| (d.xx + d.yy + d.zz) / 3.0),
        );
    }
    let vacuum = c64::new(1.0, 0.0);
    let eps: Vec<c64> = tagged
        .tet_physical_tags
        .iter()
        .map(|t| eps_by_tag.get(t).copied().unwrap_or(vacuum))
        .collect();
    let mu_r = build_mu_r(&tagged.tet_physical_tags, &mu_by_tag);
    // Natural-unit σ per tet (σ_SI·η₀·L_unit, like the Leontovich walls);
    // empty when no region conducts, so σ-free specs are untouched.
    let sigma_tet: Vec<f64> = if sigma_by_tag.is_empty() {
        Vec::new()
    } else {
        tagged
            .tet_physical_tags
            .iter()
            .map(|t| sigma_by_tag.get(t).map_or(0.0, |s| s * ETA_0_OHM * lu))
            .collect()
    };
    // Per-tet diagonal tensors, empty when no material is anisotropic.
    fn per_tet<T: Copy>(tags: &[i32], by_tag: &BTreeMap<i32, T>) -> Vec<Option<T>> {
        if by_tag.is_empty() {
            return Vec::new();
        }
        tags.iter().map(|t| by_tag.get(t).copied()).collect()
    }
    let eps_diag = per_tet(&tagged.tet_physical_tags, &eps_diag_by_tag);
    let mu_diag = per_tet(&tagged.tet_physical_tags, &mu_diag_by_tag);
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &t in &tagged.tet_physical_tags {
        *counts.entry(t).or_default() += 1;
    }
    let regions: Vec<Region> = counts
        .into_iter()
        .map(|(tag, n_tets)| {
            let name = tagged
                .mesh
                .physical_groups
                .get(&(3, tag))
                .cloned()
                .unwrap_or_else(|| "<untagged>".to_string());
            let (eps_r, source) = match eps_by_tag.get(&tag) {
                Some(&e) if dispersion.iter().any(|d| d.tag == tag) => {
                    (e, MaterialSource::Dispersion)
                }
                Some(&e) => (e, MaterialSource::Spec),
                None => (vacuum, MaterialSource::DefaultVacuum),
            };
            Region {
                name,
                tag,
                n_tets,
                n_triangles: None,
                eps_r,
                mu_r: mu_by_tag.get(&tag).copied().unwrap_or(1.0),
                source,
                eps_r_diag: eps_diag_by_tag.get(&tag).copied(),
                mu_r_diag: mu_diag_by_tag.get(&tag).copied(),
                sigma_s_m: sigma_by_tag.get(&tag).copied().unwrap_or(0.0),
            }
        })
        .collect();

    Ok(MaterialTables {
        eps,
        mu_r,
        sigma_tet,
        eps_diag,
        mu_diag,
        dispersion,
        regions,
        sigma_by_tag,
    })
}

/// The scalar sections of a spec, each bound to one mesh's elements. A
/// spec describes one analysis, so at most one of them is `Some`.
pub(super) struct ScalarTargets {
    pub(super) capacitance: Option<CapacitanceTarget>,
    pub(super) conduction: Option<ConductionTarget>,
    pub(super) eqs: Option<EqsTarget>,
}

/// Per-element SI conductivity (S/m) from the element's physical tag: the
/// listed value, `0` for an unlisted (insulating) region.
fn sigma_si_per_tag(element_tags: &[i32], sigma_by_tag: &BTreeMap<i32, f64>) -> Vec<f64> {
    element_tags
        .iter()
        .map(|t| sigma_by_tag.get(t).copied().unwrap_or(0.0))
        .collect()
}

/// Bind the scalar sections of `spec` once their groups resolved
/// ([`resolve_group_tags`] on a tet mesh, [`resolve_axisymmetric_group_tags`]
/// on a meridian mesh): the one target-construction stage of both loaders
/// (issue #2020). `element_tags`, `eps` and `sigma_by_tag` are that mesh's
/// per-element physical tags, relative permittivity and SI conductivity per
/// tag; `surface` is the geometry's own boundary lookup. Each per-element
/// array is built for the section that reads it, so a spec without that
/// section allocates nothing here.
pub(super) fn resolve_scalar_targets(
    spec: &ProblemSpec,
    tags: &ScalarGroupTags<i32>,
    element_tags: &[i32],
    eps: &[c64],
    sigma_by_tag: &BTreeMap<i32, f64>,
    surface: &dyn Fn(&str, i32, &str) -> Result<Surface, CliError>,
) -> Result<ScalarTargets, CliError> {
    let capacitance = match &spec.capacitance {
        Some(c) => Some(resolve_capacitance(
            c,
            &tags.capacitance_terminal,
            &tags.capacitance_ground,
            surface,
        )?),
        None => None,
    };
    let conduction = match &spec.conduction {
        Some(c) => Some(resolve_conduction(
            c,
            &tags.conduction_terminal,
            sigma_si_per_tag(element_tags, sigma_by_tag),
            surface,
        )?),
        None => None,
    };
    let eqs = match &spec.eqs {
        Some(e) => {
            let eps_f_m: Vec<f64> = eps
                .iter()
                .map(|x| x.re * geode_core::assembly::electrostatic::EPS_0)
                .collect();
            let sigma = sigma_si_per_tag(element_tags, sigma_by_tag);
            let regions: Vec<EqsRegionTarget> = spec
                .materials
                .iter()
                .zip(&tags.material)
                .map(|(m, &tag)| EqsRegionTarget {
                    name: m.physical_group.clone(),
                    tets: element_tags
                        .iter()
                        .enumerate()
                        .filter_map(|(i, t)| (*t == tag).then_some(i))
                        .collect(),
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
                surface,
            )?)
        }
        None => None,
    };
    Ok(ScalarTargets {
        capacitance,
        conduction,
        eqs,
    })
}

pub(super) fn build_pec_mask(
    spec: &ProblemSpec,
    tagged: &TaggedTetMesh,
    pec: &[Surface],
    inductance: Option<&InductanceTarget>,
) -> Result<PecMask, CliError> {
    let edges = tagged.mesh.edges();
    let mut pec_lists: Vec<&[[u32; 3]]> = pec.iter().map(|s| s.triangles.as_slice()).collect();
    // Current-path terminals are PEC contacts (the current enters / leaves
    // through the return conductor there).
    if let Some(ind) = inductance {
        for path in &ind.paths {
            pec_lists.push(&path.source.triangles);
            pec_lists.push(&path.sink.triangles);
        }
    }
    let pec_mask = pec_interior_mask_from_triangles(&edges, &pec_lists);
    // Order 2 (issue #1265): the kept-DOF mask over the p=2 space (face-exact
    // PEC), replacing the edge mask so `n_interior` and the solve see p=2.
    let element_order = match spec.element_order {
        crate::spec::ElementOrderSpec::P1 => ElementOrder::P1,
        crate::spec::ElementOrderSpec::P2 => ElementOrder::P2,
    };
    let pec_mask_p1 = pec_mask.clone();
    let (hcurl_space, pec_mask) = match element_order {
        ElementOrder::P1 => (None, pec_mask),
        ElementOrder::P2 => {
            let space = HcurlSpace::build(&tagged.mesh, ElementOrder::P2);
            let mask = space
                .pec_interior_mask(&tagged.mesh, &pec_lists)
                .map_err(|e| invalid(format!("order-2 PEC mask: {e}")))?;
            (Some(space), mask)
        }
    };

    Ok(PecMask {
        edges,
        pec_mask,
        pec_mask_p1,
        element_order,
        hcurl_space,
    })
}

/// Resolve an `extract` section (scalar, before the mesh is read): the
/// solved list becomes the ascending union of `frequencies` and the
/// anchor ladder with duplicates collapsed, and the anchors become
/// indices into it.
pub(super) fn resolve_extract(
    x: &crate::spec::ExtractSpec,
    frequencies: Vec<Frequency>,
    lu: f64,
) -> Result<(ExtractTarget, Vec<Frequency>), CliError> {
    let (anchor_list, source) = match &x.anchor_frequencies {
        Some(a) => {
            let raw = a
                .expand()
                .map_err(|e| invalid(format!("extract.anchor_frequencies: {e}")))?;
            (
                raw.iter().map(|&f| to_frequency(f, a.unit, lu)).collect(),
                AnchorSource::AnchorFrequencies,
            )
        }
        None => (frequencies.clone(), AnchorSource::Frequencies),
    };

    let mut solved = frequencies;
    if source == AnchorSource::AnchorFrequencies {
        solved.extend(anchor_list.iter().copied());
    }
    solved.sort_by(|a, b| a.hz.total_cmp(&b.hz));
    solved.dedup_by(|b, a| same_frequency(a.hz, b.hz));

    let mut anchors: Vec<usize> = anchor_list
        .iter()
        .map(|f| {
            solved
                .iter()
                .position(|s| same_frequency(s.hz, f.hz))
                .expect("every anchor is in the solved union")
        })
        .collect();
    anchors.sort_unstable();
    anchors.dedup();
    if anchors.len() < 2 {
        return Err(invalid(format!(
            "`geode extract` needs at least 2 distinct L0 anchor frequencies in `{}` \
             (the f->0 extrapolation L(f) = L0 - a*f^2 has two unknowns); got {}",
            source.name(),
            anchors.len()
        )));
    }
    if let Some(tol) = x.l0_rel_tol {
        if !(tol.is_finite() && tol > 0.0) {
            return Err(invalid(format!(
                "extract.l0_rel_tol must be finite and > 0 (got {tol})"
            )));
        }
        if anchors.len() < 3 {
            return Err(invalid(format!(
                "extract.l0_rel_tol needs at least 3 distinct anchor frequencies in `{}` \
                 (the consistency estimate re-extrapolates from the 2nd and 3rd lowest)",
                source.name()
            )));
        }
    }
    Ok((
        ExtractTarget {
            anchors,
            source,
            l0_rel_tol: x.l0_rel_tol,
        },
        solved,
    ))
}

/// Resolve the default `solver.preconditioner = "auto"` (issue #930) to
/// `ams` wherever AMS is supported and to `jacobi` otherwise, returning
/// the resolved solver and, on a fallback, the warning text (why, and the
/// preconditioner used). Any other solver is returned unchanged, with no
/// warning: an explicit `jacobi` stays `jacobi`.
///
/// The fallbacks are the three cases where the CLI already knows AMS does
/// not work, in this order: a material with `Re ε_r ≤ 0`
/// (`material_conflict`, from [`validate_ams_materials`]); matched-UPML
/// `absorbing_regions` (`has_upml`; on the radiating UPML patch AMS
/// stalls far above where Jacobi gets, issue #744 — neither converges it
/// at the default budget, and `direct` is the robust choice); and floating PEC conductors
/// (`floating_pec`, [`check_ams_floating_pec`]). An explicit `"ams"` is an
/// `invalid_spec` error in the first and third cases and is run as asked
/// in the second. The CLI's driven solve is p=1 and assembled, so the
/// library's order / matrix-free fallbacks do not arise here.
pub(super) fn resolve_auto_preconditioner(
    solver: SolverSpec,
    material_conflict: Option<String>,
    has_upml: bool,
    floating_pec: impl FnOnce() -> bool,
) -> (SolverSpec, Option<String>) {
    use crate::spec::PreconditionerSpec;
    let SolverSpec::Iterative {
        tol,
        max_iters,
        preconditioner: PreconditionerSpec::Auto,
    } = solver
    else {
        return (solver, None);
    };
    let reason = material_conflict
        .or_else(|| {
            has_upml.then(|| {
                "the AMS preconditioner stalls far above Jacobi with matched-UPML \
                 `absorbing_regions` (issue #744); Jacobi may not converge there either, \
                 and `solver.mode = \"direct\"` is the robust choice"
                    .to_string()
            })
        })
        .or_else(|| {
            floating_pec().then(|| {
                "the `boundary_conditions.pec` surfaces include floating conductors not \
                 connected to the outer PEC, which the AMS preconditioner does not converge \
                 with (issue #744)"
                    .to_string()
            })
        });
    let preconditioner = if reason.is_some() {
        PreconditionerSpec::Jacobi
    } else {
        PreconditionerSpec::Ams
    };
    let warning = reason.map(|why| {
        format!(
            "solver.preconditioner `auto` (the default) fell back to `jacobi`: {why}; set \
             `solver.preconditioner` explicitly to silence this warning"
        )
    });
    (
        SolverSpec::Iterative {
            tol,
            max_iters,
            preconditioner,
        },
        warning,
    )
}

/// Match the spec's periodic pairs on `tagged` (snapping near-matching
/// slave nodes in place) and keep the map.
pub(super) fn build_periodic(
    specs: &[crate::spec::PeriodicSpec],
    tags: &[[i32; 2]],
    tagged: &mut TaggedTetMesh,
) -> Result<PeriodicSetup, CliError> {
    let mut setups = Vec::with_capacity(specs.len());
    let mut pairs = Vec::with_capacity(specs.len());
    for (spec, &[mt, st]) in specs.iter().zip(tags) {
        let face = |name: &str, tag: i32| -> Result<Surface, CliError> {
            let triangles = tagged.triangles_with_tag(tag);
            if triangles.is_empty() {
                return Err(invalid(format!(
                    "periodic surface `{name}` has no tagged triangles in the mesh"
                )));
            }
            Ok(Surface {
                name: name.to_string(),
                tag,
                triangles,
                lines: Vec::new(),
            })
        };
        let master = face(&spec.master, mt)?;
        let slave = face(&spec.slave, st)?;
        pairs.push(PeriodicPair {
            master: master.triangles.clone(),
            slave: slave.triangles.clone(),
            transform: spec.translation.map(PeriodicTransform::Translation),
        });
        setups.push(PeriodicPairSetup { master, slave });
    }
    let map = PeriodicMap::build(&mut tagged.mesh, &pairs, &PeriodicMatchOptions::default())
        .map_err(|e| invalid(format!("boundary_conditions.periodic: {e}")))?;
    Ok(PeriodicSetup { pairs: setups, map })
}

/// Resolve the Floquet ports and the incidence angle list.
pub(super) fn resolve_floquet(
    spec: &ProblemSpec,
    tags: &[i32],
    surface: &dyn Fn(&str, i32, &str) -> Result<Surface, CliError>,
) -> Result<Option<FloquetSetup>, CliError> {
    use geode_core::driven::floquet::FloquetPolarization::{Te, Tm};
    if spec.floquet_ports.is_empty() {
        return Ok(None);
    }
    let mut defs = Vec::with_capacity(2);
    for (f, &t) in spec.floquet_ports.iter().zip(tags) {
        let surf = surface(&f.physical_group, t, "floquet_port")?;
        let eps_r = match &f.medium {
            Some(n) => {
                spec.materials
                    .iter()
                    .find(|m| &m.physical_group == n)
                    .expect("checked by validate_floquet")
                    .eps_r[0]
            }
            None => 1.0,
        };
        defs.push(FloquetPortDef {
            surface: surf,
            eps_r,
            n_evanescent: f.n_evanescent,
        });
    }
    let [a, b]: [FloquetPortDef; 2] = defs.try_into().expect("two ports checked");
    let (angles, pol, is_scan) = match (&spec.incidence, &spec.scan) {
        (Some(i), _) => (vec![[i.theta_deg, i.phi_deg]], i.polarization, false),
        (None, None) => {
            let f = spec.fixed_k_t.as_ref().expect("validate_floquet");
            (Vec::new(), f.polarization, false)
        }
        (_, Some(sc)) => {
            let r = &sc.theta_deg;
            let thetas: Vec<f64> = (0..r.count)
                .map(|k| {
                    if r.count == 1 {
                        r.start
                    } else {
                        r.start + (r.stop - r.start) * k as f64 / (r.count - 1) as f64
                    }
                })
                .collect();
            let angles = thetas
                .iter()
                .flat_map(|&t| sc.phi_deg.iter().map(move |&ph| [t, ph]))
                .collect();
            (angles, sc.polarization, true)
        }
    };
    let pols = match pol {
        crate::spec::IncidencePolarization::Te => vec![Te],
        crate::spec::IncidencePolarization::Tm => vec![Tm],
        crate::spec::IncidencePolarization::Both => vec![Te, Tm],
    };
    Ok(Some(FloquetSetup {
        ports: [a, b],
        angles,
        pols,
        is_scan,
        fixed_k_t: spec.fixed_k_t.as_ref().map(|f| f.k_t),
    }))
}

/// Resolve `absorbing_regions`: per region the inner wall (mesh node
/// bounding box shrunk by `thickness`), and the per-tet region index.
#[allow(clippy::type_complexity)]
pub(super) fn resolve_upml(
    spec: &ProblemSpec,
    tags: &[i32],
    tagged: &TaggedTetMesh,
) -> Result<(Vec<UpmlRegion>, Vec<Option<usize>>), CliError> {
    if spec.absorbing_regions.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for q in &tagged.mesh.nodes {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let region_of_tag: BTreeMap<i32, usize> =
        tags.iter().enumerate().map(|(i, &t)| (t, i)).collect();
    let upml_of_tet: Vec<Option<usize>> = tagged
        .tet_physical_tags
        .iter()
        .map(|t| region_of_tag.get(t).copied())
        .collect();
    let centroids = tet_centroids(&tagged.mesh);
    let mut regions = Vec::with_capacity(spec.absorbing_regions.len());
    for (i, u) in spec.absorbing_regions.iter().enumerate() {
        let name = &u.physical_group;
        let air_lo: [f64; 3] = std::array::from_fn(|k| lo[k] + u.thickness);
        let air_hi: [f64; 3] = std::array::from_fn(|k| hi[k] - u.thickness);
        if (0..3).any(|k| air_lo[k] >= air_hi[k]) {
            return Err(invalid(format!(
                "absorbing region `{name}`: thickness {} leaves no interior — the mesh extent \
                 is [{:.6e}, {:.6e}] x [{:.6e}, {:.6e}] x [{:.6e}, {:.6e}] and the shell is cut \
                 from every face of that box",
                u.thickness, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]
            )));
        }
        let (mut n_tets, mut n_tets_stretched) = (0, 0);
        for (c, r) in centroids.iter().zip(&upml_of_tet) {
            if *r == Some(i) {
                n_tets += 1;
                if (0..3).any(|k| c[k] < air_lo[k] || c[k] > air_hi[k]) {
                    n_tets_stretched += 1;
                }
            }
        }
        if n_tets_stretched == 0 {
            return Err(invalid(format!(
                "absorbing region `{name}` has no tet beyond its inner wall (mesh bounding box \
                 shrunk by thickness = {}): the UPML would be a no-op — the region must be the \
                 outer shell of an axis-aligned box mesh, and `thickness` its depth",
                u.thickness
            )));
        }
        regions.push(UpmlRegion {
            name: name.clone(),
            tag: tags[i],
            n_tets,
            n_tets_stretched,
            thickness: u.thickness,
            sigma_0: u.sigma_0,
            air_lo,
            air_hi,
        });
    }
    Ok((regions, upml_of_tet))
}
