//! XML layer-stackup reader for the public gds2palace stackup format
//! (issue #1288, Phase 1b of #1251).
//!
//! Reads the element and attribute *names* of the public gds2palace /
//! openEMS XML stackup format into the dielectric slabs and conductor
//! layers [`super::layout`] uses. The names and their meanings are the
//! ones of the format's public reference, `doc/XML_stackup_format/
//! XML_stackup_format.md` in the gds2palace repository (document version
//! 2026-12-05, describing `schemaVersion` "3.2"), re-read on 2026-12-06.
//! No gds2palace code or stackup file is copied, linked or vendored
//! (GPL-3.0); every fixture in this crate is self-authored.
//!
//! ```xml
//! <Stackup schemaVersion="2.0">
//!   <Materials>
//!     <Material Name="Si"   Type="Semiconductor" Permittivity="11.9" Conductivity="2"/>
//!     <Material Name="SiO2" Type="Dielectric" Permittivity="4.1"/>
//!     <Material Name="Al"   Type="Conductor" Conductivity="3.7e7"/>
//!   </Materials>
//!   <ELayers LengthUnit="um">
//!     <Dielectrics>                              <!-- file order: top to bottom -->
//!       <Dielectric Name="air"   Material="AIR" Thickness="200"/>
//!       <Dielectric Name="oxide" Material="SiO2" Zmin="0" Zmax="10"/>
//!     </Dielectrics>
//!     <Layers>
//!       <Layer Name="m1"  Type="conductor" Material="Al" Zmin="1" Zmax="1.4" Layer="8"/>
//!       <Layer Name="gnd" Type="sheet"     Material="PEC" Zmin="0" Zmax="0" Layer="250"/>
//!     </Layers>
//!   </ELayers>
//! </Stackup>
//! ```
//!
//! What is read:
//! - `<Material>`: `Type` is `Conductor` (`Conductivity`, which must be
//!   `> 0`), `Dielectric` or `Semiconductor` (`Permittivity`, default
//!   `1`; `DielectricLossTangent`, default `0`; a `Semiconductor` also
//!   carries `Conductivity`, default `0`). An undeclared `Material="AIR"`
//!   is the format's built-in vacuum.
//! - `<Dielectric>` (file order is top to bottom): absolute `Zmin` /
//!   `Zmax`, or `Thickness` alone, which stacks upward from `z = 0` at
//!   the bottom of the last such entry (absolute entries are skipped).
//! - `<Substrate Offset>`: shifts every `<Layer>` in z.
//! - `<Layer>`: `Type` `conductor` / `via` (a volume) or `sheet`
//!   (`Zmax == Zmin`), with a `Conductor` material or the reserved
//!   `PEC` (an ideal conductor, `sigma_s_m: None`). `Layer` / `Datatype`
//!   (its GDS number) are not needed: the layout matches conductors by
//!   name.
//!
//! Refused with a named error rather than misread: `<Variables>` /
//! `<DerivedLayers>` / `<Tables>`, `Reference`-relative positioning,
//! `Resistor` materials (`Rs`), drawn `Type="dielectric"` layers (a GDS
//! extent, which a full-domain slab cannot carry) and a `LengthUnit`
//! other than microns. Values are microns unless `<Stackup Unit="…">`
//! says otherwise (metres per z unit; a geode extension, the public
//! format has no such attribute).
//!
//! Layers are returned sorted by `z_bottom`, whatever the file order.

use std::collections::HashMap;

/// Metres per z unit when nothing else is stated: the public format's
/// values are in the model's unit, normally the GDS unit, microns.
pub const DEFAULT_UNIT_M: f64 = 1e-6;

/// The reserved `<Layer Material="PEC">`: an ideal conductor with no
/// `<Material>` entry.
pub const PEC_MATERIAL: &str = "PEC";

/// The material the public format defines by default when the file does
/// not: vacuum.
pub const DEFAULT_AIR_MATERIAL: &str = "AIR";

const AIR: Material = Material::Dielectric {
    eps_r: 1.0,
    loss_tangent: 0.0,
    sigma_s_m: None,
};

/// A dielectric slab.
#[derive(Debug, Clone, PartialEq)]
pub struct StackupDielectric {
    /// Layer name.
    pub name: String,
    /// Bottom of the slab, in stackup units.
    pub z_bottom: f64,
    /// Thickness (`> 0`).
    pub thickness: f64,
    /// Complex relative permittivity `[re, im]`, `im ≤ 0`
    /// (`εr · (1 − j · tan δ)`).
    pub eps_r: [f64; 2],
    /// Volumetric conductivity in S/m: a `Semiconductor` with
    /// `Conductivity > 0`; `None` for an insulator.
    pub sigma_s_m: Option<f64>,
}

/// A conductor layer.
#[derive(Debug, Clone, PartialEq)]
pub struct StackupConductor {
    /// Layer name.
    pub name: String,
    /// Bottom of the layer, in stackup units.
    pub z_bottom: f64,
    /// Thickness (`≥ 0`; `0` = a sheet).
    pub thickness: f64,
    /// Conductivity in S/m; `None` = perfect conductor.
    pub sigma_s_m: Option<f64>,
}

/// A parsed stackup.
#[derive(Debug, Clone, PartialEq)]
pub struct Stackup {
    /// Metres per z unit.
    pub unit_m: f64,
    /// Dielectric layers, ascending `z_bottom`.
    pub dielectrics: Vec<StackupDielectric>,
    /// Conductor layers, ascending `z_bottom`.
    pub conductors: Vec<StackupConductor>,
}

/// Why a stackup failed to parse. One variant per failure class.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum StackupError {
    /// The text is not well-formed (unterminated tag / comment, bad
    /// attribute syntax, mismatched or missing `<Stackup>` root, a
    /// required section absent).
    #[error("malformed stackup XML: {0}")]
    MalformedXml(String),
    /// A required attribute is absent.
    #[error("<{element}> is missing required attribute `{attribute}`")]
    MissingAttribute {
        /// Element name.
        element: String,
        /// Attribute name.
        attribute: &'static str,
    },
    /// A numeric attribute does not parse as a finite number.
    #[error("<{element}> attribute `{attribute}` is not a finite number: {value:?}")]
    InvalidNumber {
        /// Element name.
        element: String,
        /// Attribute name.
        attribute: &'static str,
        /// The offending text.
        value: String,
    },
    /// A numeric attribute is finite but outside its allowed range.
    #[error("<{element}> attribute `{attribute}` = {value} is out of range: {rule}")]
    OutOfRange {
        /// Element name.
        element: String,
        /// Attribute name.
        attribute: &'static str,
        /// The offending value.
        value: f64,
        /// The rule it breaks.
        rule: &'static str,
    },
    /// A layer's thickness (`Zmax - Zmin`) is not allowed: `≤ 0` for a
    /// dielectric, `< 0` for a conductor.
    #[error("layer {layer:?} has invalid thickness {thickness} (Zmax - Zmin)")]
    NonPositiveThickness {
        /// Layer name.
        layer: String,
        /// `Zmax - Zmin`.
        thickness: f64,
    },
    /// A layer names a material that is not in `<Materials>`.
    #[error("layer {layer:?} references unknown material {material:?}")]
    UnknownMaterial {
        /// Layer name.
        layer: String,
        /// Material name.
        material: String,
    },
    /// A material `Type` is not one of the public format's four.
    #[error("material {material:?} has unknown Type {kind:?}")]
    UnknownMaterialType {
        /// Material name.
        material: String,
        /// The offending `Type`.
        kind: String,
    },
    /// A `<Layer>` `Type` is not one of the public format's four.
    #[error("layer {layer:?} has unknown Type {kind:?}")]
    UnknownLayerType {
        /// Layer name.
        layer: String,
        /// The offending `Type`.
        kind: String,
    },
    /// A layer's material is not of a kind that layer can use.
    #[error("<{element}> {name:?} uses material {material:?}, expected {expected}")]
    MaterialMismatch {
        /// Element name.
        element: String,
        /// Layer name.
        name: String,
        /// The material it references.
        material: String,
        /// What that layer needs instead.
        expected: &'static str,
    },
    /// A `Type="sheet"` layer whose `Zmax` differs from its `Zmin`.
    #[error("sheet layer {layer:?} has Zmax - Zmin = {thickness} (a sheet has Zmax = Zmin)")]
    SheetHasThickness {
        /// Layer name.
        layer: String,
        /// `Zmax - Zmin`.
        thickness: f64,
    },
    /// A construct of the public format this reader does not map.
    #[error("<{element}>: {feature} is not read by this importer")]
    Unsupported {
        /// Element name.
        element: String,
        /// The construct, with its value.
        feature: String,
    },
}

#[derive(Debug)]
struct Tag {
    name: String,
    attrs: HashMap<String, String>,
    /// `</name>` rather than an opening / self-closing tag.
    closing: bool,
    /// `<name … />`.
    self_closing: bool,
}

fn malformed<T>(msg: impl Into<String>) -> Result<T, StackupError> {
    Err(StackupError::MalformedXml(msg.into()))
}

/// Tokenise into tags, skipping the XML declaration, comments and text.
fn scan(xml: &str) -> Result<Vec<Tag>, StackupError> {
    let mut tags = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find('<') {
        rest = &rest[i..];
        if let Some(after) = rest.strip_prefix("<!--") {
            let Some(end) = after.find("-->") else {
                return malformed("unterminated comment");
            };
            rest = &after[end + 3..];
            continue;
        }
        if let Some(after) = rest.strip_prefix("<?") {
            let Some(end) = after.find("?>") else {
                return malformed("unterminated processing instruction");
            };
            rest = &after[end + 2..];
            continue;
        }
        let Some(end) = rest.find('>') else {
            return malformed("unterminated tag");
        };
        let mut body = &rest[1..end];
        rest = &rest[end + 1..];
        let closing = body.starts_with('/');
        if closing {
            body = &body[1..];
        }
        let self_closing = body.ends_with('/');
        body = body.strip_suffix('/').unwrap_or(body);
        tags.push(parse_tag(body.trim(), closing, self_closing)?);
    }
    Ok(tags)
}

fn parse_tag(body: &str, closing: bool, self_closing: bool) -> Result<Tag, StackupError> {
    let name_end = body.find(|c: char| c.is_whitespace()).unwrap_or(body.len());
    let name = &body[..name_end];
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return malformed(format!("bad element name {name:?}"));
    }
    let mut attrs = HashMap::new();
    let mut s = body[name_end..].trim_start();
    while !s.is_empty() {
        let Some(eq) = s.find('=') else {
            return malformed(format!("attribute without `=` in <{name}>"));
        };
        let key = s[..eq].trim();
        let after = s[eq + 1..].trim_start();
        let Some(quote) = after.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            return malformed(format!("unquoted value for `{key}` in <{name}>"));
        };
        let Some(close) = after[1..].find(quote) else {
            return malformed(format!("unterminated value for `{key}` in <{name}>"));
        };
        if key.is_empty()
            || attrs
                .insert(key.to_owned(), after[1..1 + close].to_owned())
                .is_some()
        {
            return malformed(format!("empty or duplicate attribute {key:?} in <{name}>"));
        }
        s = after[close + 2..].trim_start();
    }
    Ok(Tag {
        name: name.to_owned(),
        attrs,
        closing,
        self_closing,
    })
}

fn required<'a>(tag: &'a Tag, attribute: &'static str) -> Result<&'a str, StackupError> {
    tag.attrs
        .get(attribute)
        .map(String::as_str)
        .ok_or_else(|| StackupError::MissingAttribute {
            element: tag.name.clone(),
            attribute,
        })
}

fn number(tag: &Tag, attribute: &'static str, value: &str) -> Result<f64, StackupError> {
    value
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| StackupError::InvalidNumber {
            element: tag.name.clone(),
            attribute,
            value: value.to_owned(),
        })
}

fn required_number(tag: &Tag, attribute: &'static str) -> Result<f64, StackupError> {
    number(tag, attribute, required(tag, attribute)?)
}

/// An optional numeric attribute with the public format's default.
fn number_or(tag: &Tag, attribute: &'static str, default: f64) -> Result<f64, StackupError> {
    match tag.attrs.get(attribute) {
        Some(v) => number(tag, attribute, v),
        None => Ok(default),
    }
}

/// `value` when it is `> min` (`inclusive` off) or `≥ min` (on).
fn in_range(
    tag: &Tag,
    attribute: &'static str,
    value: f64,
    min: f64,
    inclusive: bool,
    rule: &'static str,
) -> Result<f64, StackupError> {
    let ok = if inclusive { value >= min } else { value > min };
    if ok {
        Ok(value)
    } else {
        Err(StackupError::OutOfRange {
            element: tag.name.clone(),
            attribute,
            value,
            rule,
        })
    }
}

/// One `<Material>`, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Material {
    /// `Dielectric` or `Semiconductor`: εr, loss tangent and, for a
    /// semiconductor that states one, its conductivity.
    Dielectric {
        eps_r: f64,
        loss_tangent: f64,
        sigma_s_m: Option<f64>,
    },
    /// `Conductor`: σ.
    Conductor(f64),
}

impl Material {
    /// `<Material>` element `tag`.
    fn parse(tag: &Tag) -> Result<(String, Self), StackupError> {
        let name = required(tag, "Name")?.to_owned();
        let kind = required(tag, "Type")?;
        let m = if kind.eq_ignore_ascii_case("Dielectric")
            || kind.eq_ignore_ascii_case("Semiconductor")
        {
            let eps_r = in_range(
                tag,
                "Permittivity",
                number_or(tag, "Permittivity", 1.0)?,
                0.0,
                false,
                "Permittivity must be > 0",
            )?;
            let loss_tangent = in_range(
                tag,
                "DielectricLossTangent",
                number_or(tag, "DielectricLossTangent", 0.0)?,
                0.0,
                true,
                "DielectricLossTangent must be >= 0",
            )?;
            // `Conductivity` is a Semiconductor's; a Dielectric's has no
            // conduction model here and is not read.
            let sigma_s_m = if kind.eq_ignore_ascii_case("Semiconductor") {
                let sigma = in_range(
                    tag,
                    "Conductivity",
                    number_or(tag, "Conductivity", 0.0)?,
                    0.0,
                    true,
                    "Conductivity must be >= 0",
                )?;
                (sigma > 0.0).then_some(sigma)
            } else {
                None
            };
            Material::Dielectric {
                eps_r,
                loss_tangent,
                sigma_s_m,
            }
        } else if kind.eq_ignore_ascii_case("Conductor") {
            // The public format's default is 0, which cannot carry a
            // current: an ideal conductor is the reserved `PEC` instead.
            let sigma = in_range(
                tag,
                "Conductivity",
                number_or(tag, "Conductivity", 0.0)?,
                0.0,
                false,
                "a Conductor needs Conductivity > 0 (use the reserved Material=\"PEC\" for an \
                 ideal conductor)",
            )?;
            Material::Conductor(sigma)
        } else if kind.eq_ignore_ascii_case("Resistor") {
            return Err(StackupError::Unsupported {
                element: tag.name.clone(),
                feature: format!("Resistor materials (Rs), {name:?}"),
            });
        } else {
            return Err(StackupError::UnknownMaterialType {
                material: name,
                kind: kind.to_owned(),
            });
        };
        Ok((name, m))
    }

    /// `eps_r · (1 − j · tan δ)` in the layout's `[re, im]` form.
    fn complex_eps_r(eps_r: f64, loss_tangent: f64) -> [f64; 2] {
        [eps_r, -eps_r * loss_tangent]
    }
}

/// The material a `Material="…"` reference names: a declared one, or
/// the built-in vacuum for an undeclared `AIR`.
fn lookup(materials: &HashMap<String, Material>, material: &str) -> Option<Material> {
    materials
        .get(material)
        .copied()
        .or_else(|| (material == DEFAULT_AIR_MATERIAL).then_some(AIR))
}

/// The non-closing `<name>` tags, in file order.
fn opening<'a>(tags: &'a [Tag], name: &'a str) -> impl Iterator<Item = &'a Tag> + 'a {
    tags.iter().filter(move |t| !t.closing && t.name == name)
}

/// `LengthUnit` values that are microns.
fn is_micron(unit: &str) -> bool {
    const MICRONS: [&str; 5] = ["um", "µm", "μm", "micron", "microns"];
    let unit = unit.trim();
    MICRONS.iter().any(|m| unit.eq_ignore_ascii_case(m))
}

/// Parse a stackup XML document.
pub fn parse(xml: &str) -> Result<Stackup, StackupError> {
    let tags = scan(xml)?;
    // Well-formedness: balanced nesting, `Stackup` root.
    let mut stack: Vec<&str> = Vec::new();
    for t in &tags {
        if t.closing {
            if stack.pop() != Some(t.name.as_str()) {
                return malformed(format!("unexpected closing </{}>", t.name));
            }
        } else if !t.self_closing {
            stack.push(&t.name);
        }
    }
    if !stack.is_empty() {
        return malformed(format!("unclosed <{}>", stack[stack.len() - 1]));
    }
    let root = tags.iter().find(|t| !t.closing);
    let Some(root) = root.filter(|t| t.name == "Stackup") else {
        return malformed("root element must be <Stackup>");
    };
    let elayers = opening(&tags, "ELayers")
        .next()
        .ok_or_else(|| StackupError::MalformedXml("missing <ELayers>".into()))?;

    // Constructs of the public format that have no mapping here.
    for t in tags.iter().filter(|t| !t.closing) {
        let feature = match t.name.as_str() {
            "Variables" => Some("Variables and `=` expressions".to_owned()),
            "DerivedLayers" => Some("DerivedLayers (boolean layer operations)".to_owned()),
            "Tables" => Some("Tables".to_owned()),
            _ => None,
        };
        if let Some(feature) = feature {
            return Err(StackupError::Unsupported {
                element: t.name.clone(),
                feature,
            });
        }
        if let Some(reference) = t.attrs.get("Reference") {
            return Err(StackupError::Unsupported {
                element: t.name.clone(),
                feature: format!("Reference-relative positioning (Reference={reference:?})"),
            });
        }
    }

    // Values are in the model's unit, normally the GDS unit (microns).
    let unit_m = match root.attrs.get("Unit") {
        Some(v) => in_range(
            root,
            "Unit",
            number(root, "Unit", v)?,
            0.0,
            false,
            "Unit must be > 0",
        )?,
        None => match elayers.attrs.get("LengthUnit") {
            Some(unit) if !is_micron(unit) => {
                return Err(StackupError::Unsupported {
                    element: elayers.name.clone(),
                    feature: format!(
                        "LengthUnit={unit:?} (values are read as microns, the GDS unit)"
                    ),
                });
            }
            _ => DEFAULT_UNIT_M,
        },
    };

    let mut materials: HashMap<String, Material> = HashMap::new();
    for t in opening(&tags, "Material") {
        let (name, m) = Material::parse(t)?;
        materials.insert(name, m);
    }

    // Dielectrics. Absolute ones state `Zmin` / `Zmax`; the rest stack
    // by `Thickness`, the bottom of the last-listed one at `z = 0`.
    let mut dielectrics = Vec::new();
    let list: Vec<&Tag> = opening(&tags, "Dielectric").collect();
    let mut cursor = 0.0;
    for t in list.iter().rev() {
        let name = required(t, "Name")?.to_owned();
        // A bounded dielectric covers a finite GDS footprint; this reader
        // builds every dielectric as a full-domain slab, which would put
        // the material outside the footprint too.
        for attr in ["Boundary", "BoundaryDatatype"] {
            if let Some(v) = t.attrs.get(attr) {
                return Err(StackupError::Unsupported {
                    element: t.name.clone(),
                    feature: format!(
                        "bounded dielectric ({attr}={v:?}; dielectrics are full-domain slabs)"
                    ),
                });
            }
        }
        let material = required(t, "Material")?;
        let Some(m) = lookup(&materials, material) else {
            return Err(StackupError::UnknownMaterial {
                layer: name,
                material: material.to_owned(),
            });
        };
        let Material::Dielectric {
            eps_r,
            loss_tangent,
            sigma_s_m,
        } = m
        else {
            return Err(StackupError::MaterialMismatch {
                element: t.name.clone(),
                name,
                material: material.to_owned(),
                expected: "a Dielectric or Semiconductor material",
            });
        };
        let (z0, z1) = match (t.attrs.contains_key("Zmin"), t.attrs.contains_key("Zmax")) {
            (true, true) => (required_number(t, "Zmin")?, required_number(t, "Zmax")?),
            (false, false) => {
                let thickness = required_number(t, "Thickness")?;
                (cursor, cursor + thickness)
            }
            (has_zmin, _) => {
                return Err(StackupError::MissingAttribute {
                    element: t.name.clone(),
                    attribute: if has_zmin { "Zmax" } else { "Zmin" },
                });
            }
        };
        if !t.attrs.contains_key("Zmin") {
            cursor = z1;
        }
        let thickness = z1 - z0;
        if thickness <= 0.0 {
            return Err(StackupError::NonPositiveThickness {
                layer: name,
                thickness,
            });
        }
        dielectrics.push(StackupDielectric {
            name,
            z_bottom: z0,
            thickness,
            eps_r: Material::complex_eps_r(eps_r, loss_tangent),
            sigma_s_m,
        });
    }

    // `<Substrate Offset>`: at most one, and it shifts every layer.
    let substrates: Vec<&Tag> = opening(&tags, "Substrate").collect();
    if substrates.len() > 1 {
        return malformed("more than one <Substrate>");
    }
    let offset = match substrates.first() {
        Some(t) => required_number(t, "Offset")?,
        None => 0.0,
    };

    let mut conductors = Vec::new();
    for t in opening(&tags, "Layer") {
        let name = required(t, "Name")?.to_owned();
        let kind = required(t, "Type")?;
        let material = required(t, "Material")?;
        let z0 = required_number(t, "Zmin")? + offset;
        let z1 = required_number(t, "Zmax")? + offset;
        let thickness = z1 - z0;
        // `Some(σ)` for a conductor with that conductivity, `Some(None)`
        // for an ideal one, `None` for a layer that is not a conductor.
        let conductor: Option<Option<f64>> =
            if kind.eq_ignore_ascii_case("conductor") || kind.eq_ignore_ascii_case("via") {
                if thickness < 0.0 {
                    return Err(StackupError::NonPositiveThickness {
                        layer: name,
                        thickness,
                    });
                }
                Some(if material == PEC_MATERIAL {
                    None
                } else {
                    match lookup(&materials, material) {
                        Some(Material::Conductor(sigma)) => Some(sigma),
                        Some(_) => {
                            return Err(StackupError::MaterialMismatch {
                                element: t.name.clone(),
                                name,
                                material: material.to_owned(),
                                expected: "a Conductor material or the reserved Material=\"PEC\"",
                            });
                        }
                        None => {
                            return Err(StackupError::UnknownMaterial {
                                layer: name,
                                material: material.to_owned(),
                            });
                        }
                    }
                })
            } else if kind.eq_ignore_ascii_case("sheet") {
                if thickness != 0.0 {
                    return Err(StackupError::SheetHasThickness {
                        layer: name,
                        thickness,
                    });
                }
                if material != PEC_MATERIAL {
                    return Err(StackupError::MaterialMismatch {
                        element: t.name.clone(),
                        name,
                        material: material.to_owned(),
                        expected: "the reserved Material=\"PEC\" (sheet resistors are not read)",
                    });
                }
                Some(None)
            } else if kind.eq_ignore_ascii_case("dielectric") {
                // A drawn dielectric brick has a GDS-defined lateral extent,
                // which a slab spanning the whole domain cannot carry.
                return Err(StackupError::Unsupported {
                    element: t.name.clone(),
                    feature: format!("Type=\"dielectric\" (a drawn layer, {name:?})"),
                });
            } else {
                return Err(StackupError::UnknownLayerType {
                    layer: name,
                    kind: kind.to_owned(),
                });
            };
        if let Some(sigma_s_m) = conductor {
            conductors.push(StackupConductor {
                name,
                z_bottom: z0,
                thickness,
                sigma_s_m,
            });
        }
    }
    dielectrics.sort_by(|a, b| a.z_bottom.total_cmp(&b.z_bottom));
    conductors.sort_by(|a, b| a.z_bottom.total_cmp(&b.z_bottom));
    Ok(Stackup {
        unit_m,
        dielectrics,
        conductors,
    })
}

impl Stackup {
    /// Fill the gaps of a layout document (as a JSON value, before it is
    /// deserialised into [`super::layout::Layout`]) from this stackup.
    ///
    /// Only what the layout omits is filled; anything the layout states
    /// wins:
    /// - `dielectrics` absent or empty → every stackup dielectric, with
    ///   `eps_r = [εr, −εr · tan δ]` and `conductivity_s_m` where the
    ///   material is a semiconductor with a conductivity;
    /// - each `conductors[]` entry whose `name` matches a stackup conductor
    ///   gets that layer's `z_bottom`, `thickness` and (when the stackup
    ///   gives one) `conductivity_s_m`, each only if absent.
    ///
    /// Stackup z values are converted from `unit_m` to the layout's
    /// `length_unit_m`. Entries that match nothing are left untouched, so
    /// the layout's own validation still reports what is missing. A
    /// document without a numeric `length_unit_m` is left unchanged.
    pub fn fill_layout(&self, layout: &mut serde_json::Value) {
        use serde_json::{Value, json};
        let Some(root) = layout.as_object_mut() else {
            return;
        };
        let Some(length_unit_m) = root.get("length_unit_m").and_then(Value::as_f64) else {
            return;
        };
        let scale = self.unit_m / length_unit_m;
        let no_dielectrics = match root.get("dielectrics") {
            None => true,
            Some(v) => v.as_array().is_some_and(Vec::is_empty),
        };
        if no_dielectrics {
            let slabs: Vec<Value> = self
                .dielectrics
                .iter()
                .map(|d| {
                    let mut slab = json!({
                        "name": d.name,
                        "z_bottom": d.z_bottom * scale,
                        "thickness": d.thickness * scale,
                        "eps_r": d.eps_r,
                    });
                    if let Some(sigma) = d.sigma_s_m {
                        slab["conductivity_s_m"] = json!(sigma);
                    }
                    slab
                })
                .collect();
            root.insert("dielectrics".into(), Value::Array(slabs));
        }
        let Some(Value::Array(conductors)) = root.get_mut("conductors") else {
            return;
        };
        for c in conductors.iter_mut().filter_map(Value::as_object_mut) {
            let Some(name) = c.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(s) = self.conductors.iter().find(|s| s.name == name) else {
                continue;
            };
            c.entry("z_bottom")
                .or_insert_with(|| json!(s.z_bottom * scale));
            c.entry("thickness")
                .or_insert_with(|| json!(s.thickness * scale));
            if let Some(sigma) = s.sigma_s_m {
                c.entry("conductivity_s_m").or_insert_with(|| json!(sigma));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../tests/fixtures/stackup_example.xml");

    /// A document in the public format around `materials` and `body`.
    fn doc(materials: &str, body: &str) -> String {
        format!(
            "<Stackup schemaVersion=\"2.0\">{materials}\
             <ELayers LengthUnit=\"um\">{body}</ELayers></Stackup>"
        )
    }

    /// `<Materials>` with a dielectric and a conductor, plus `extra`.
    fn materials(extra: &str) -> String {
        format!(
            "<Materials>\
             <Material Name=\"ox\" Type=\"Dielectric\" Permittivity=\"4\"/>\
             <Material Name=\"cu\" Type=\"Conductor\" Conductivity=\"1e7\"/>{extra}\
             </Materials>"
        )
    }

    /// A document whose `<Layers>` is `layers` and nothing else.
    fn with_layers(layers: &str) -> String {
        doc(&materials(""), &format!("<Layers>{layers}</Layers>"))
    }

    #[test]
    fn parses_the_self_authored_fixture() {
        let s = parse(EXAMPLE).unwrap();
        assert_eq!(s.unit_m, 1e-6);
        // `Thickness`-stacked slabs stack upward from z = 0 in reverse
        // file order; the absolute one sits where it says.
        let d: Vec<_> = s.dielectrics.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(d, ["substrate", "oxide", "passivation", "air"]);
        assert_eq!(
            s.dielectrics[0],
            StackupDielectric {
                name: "substrate".into(),
                z_bottom: 0.0,
                thickness: 20.0,
                eps_r: [11.9, 0.0],
                // Semiconductor with a Conductivity.
                sigma_s_m: Some(2.0)
            }
        );
        assert_eq!(s.dielectrics[1].z_bottom, 20.0);
        assert_eq!(s.dielectrics[1].thickness, 8.0);
        // Loss tangent: eps_r = [er, -er * tan(d)].
        assert!((s.dielectrics[1].eps_r[1] + 0.041).abs() < 1e-15);
        assert_eq!(s.dielectrics[1].sigma_s_m, None);
        assert_eq!(
            (s.dielectrics[2].z_bottom, s.dielectrics[2].thickness),
            (28.0, 2.0)
        );
        assert_eq!(s.dielectrics[2].eps_r, [6.6, 0.0]);
        // Undeclared AIR is the built-in vacuum.
        assert_eq!(
            (s.dielectrics[3].z_bottom, s.dielectrics[3].thickness),
            (30.0, 10.0)
        );
        assert_eq!(s.dielectrics[3].eps_r, [1.0, 0.0]);
        // Layers are sorted by z, and `<Substrate Offset="1"/>` shifted each.
        let c: Vec<_> = s.conductors.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(c, ["m1", "via_sheet", "top_pec"]);
        assert_eq!(s.conductors[0].z_bottom, 2.0);
        assert_eq!(s.conductors[0].thickness, 1.0);
        assert_eq!(s.conductors[0].sigma_s_m, Some(5.8e7));
        // Zero-thickness via entry is accepted.
        assert_eq!(s.conductors[1].z_bottom, 3.0);
        assert_eq!(s.conductors[1].thickness, 0.0);
        // Reserved Material="PEC", with no <Material> entry: ideal.
        assert_eq!(s.conductors[2].z_bottom, 6.0);
        assert_eq!(s.conductors[2].sigma_s_m, None);
    }

    #[test]
    fn unit_attribute_is_honoured() {
        let body = "<Dielectrics/><Layers/>";
        let x = format!("<Stackup Unit=\"1e-3\">{body}<ELayers/></Stackup>");
        assert_eq!(parse(&x).unwrap().unit_m, 1e-3);
        // The public format has no `Unit`; its `LengthUnit` is informational.
        for unit in ["um", "µm", " Microns "] {
            let x = format!("<Stackup><ELayers LengthUnit=\"{unit}\">{body}</ELayers></Stackup>");
            assert_eq!(parse(&x).unwrap().unit_m, 1e-6, "{unit}");
        }
        let x = format!("<Stackup><ELayers>{body}</ELayers></Stackup>");
        assert_eq!(parse(&x).unwrap().unit_m, 1e-6);
        // A stated `Unit` wins over a `LengthUnit` that is not read.
        let x =
            format!("<Stackup Unit=\"1e-3\"><ELayers LengthUnit=\"mm\">{body}</ELayers></Stackup>");
        assert_eq!(parse(&x).unwrap().unit_m, 1e-3);
    }

    #[test]
    fn malformed_xml_variants() {
        for bad in [
            "<Stackup><Materials>",
            "<Stackup",
            "<!-- never closed <Stackup/>",
            "<Stackup></Materials>",
            "<Other/>",
            "",
            r#"<Stackup Unit=1e-6></Stackup>"#,
            // The public format's required container.
            "<Stackup><Materials/></Stackup>",
            "<Stackup><ELayers/><Substrate Offset=\"1\"/><Substrate Offset=\"2\"/><ELayers/></Stackup>",
        ] {
            assert!(
                matches!(parse(bad), Err(StackupError::MalformedXml(_))),
                "{bad:?} -> {:?}",
                parse(bad)
            );
        }
    }

    #[test]
    fn missing_attribute() {
        let cases = [
            (
                with_layers(r#"<Layer Name="a" Material="cu" Zmin="0" Zmax="1"/>"#),
                "Layer",
                "Type",
            ),
            (
                with_layers(r#"<Layer Name="a" Type="conductor" Material="cu" Zmin="0"/>"#),
                "Layer",
                "Zmax",
            ),
            (
                with_layers(
                    r#"<Substrate/><Layer Name="a" Type="sheet" Material="PEC" Zmin="0" Zmax="0"/>"#,
                ),
                "Substrate",
                "Offset",
            ),
            // Neither absolute nor `Thickness`-stacked.
            (
                with_layers(r#"<Dielectric Name="d" Material="ox"/>"#),
                "Dielectric",
                "Thickness",
            ),
            (
                with_layers(r#"<Dielectric Name="d" Material="ox" Zmin="0"/>"#),
                "Dielectric",
                "Zmax",
            ),
            (
                with_layers(r#"<Dielectric Name="d" Material="ox" Zmax="2"/>"#),
                "Dielectric",
                "Zmin",
            ),
            (
                doc("<Materials><Material Name=\"m\"/></Materials>", "<Layers/>"),
                "Material",
                "Type",
            ),
        ];
        for (xml, element, attribute) in cases {
            assert_eq!(
                parse(&xml).unwrap_err(),
                StackupError::MissingAttribute {
                    element: element.into(),
                    attribute
                },
                "{xml}"
            );
        }
    }

    #[test]
    fn non_numeric_value() {
        let e = parse(&with_layers(
            r#"<Layer Name="a" Type="conductor" Material="cu" Zmin="abc" Zmax="1"/>"#,
        ))
        .unwrap_err();
        assert!(matches!(
            e,
            StackupError::InvalidNumber {
                attribute: "Zmin",
                ..
            }
        ));
        for (xml, attribute) in [
            (
                with_layers(
                    r#"<Layer Name="a" Type="conductor" Material="cu" Zmin="0" Zmax="NaN"/>"#,
                ),
                "Zmax",
            ),
            (
                with_layers(r#"<Dielectric Name="d" Material="ox" Thickness="thick"/>"#),
                "Thickness",
            ),
            (
                with_layers(
                    r#"<Substrate Offset="up"/><Layer Name="a" Type="sheet" Material="PEC" Zmin="0" Zmax="0"/>"#,
                ),
                "Offset",
            ),
            (
                doc(
                    "<Materials><Material Name=\"m\" Type=\"Dielectric\" Permittivity=\"high\"/></Materials>",
                    "<Layers/>",
                ),
                "Permittivity",
            ),
        ] {
            assert!(
                matches!(
                    parse(&xml),
                    Err(StackupError::InvalidNumber {
                        attribute: a,
                        ..
                    }) if a == attribute
                ),
                "{xml}"
            );
        }
    }

    #[test]
    fn non_positive_thickness() {
        for (xml, layer) in [
            (
                with_layers(r#"<Dielectric Name="d" Material="ox" Zmin="1" Zmax="1"/>"#),
                "d",
            ),
            (
                with_layers(r#"<Dielectric Name="d" Material="ox" Zmin="2" Zmax="1"/>"#),
                "d",
            ),
            (
                with_layers(r#"<Dielectric Name="d" Material="ox" Thickness="-2"/>"#),
                "d",
            ),
            (
                with_layers(
                    r#"<Layer Name="a" Type="conductor" Material="cu" Zmin="2" Zmax="1"/>"#,
                ),
                "a",
            ),
            (
                with_layers(r#"<Layer Name="a" Type="via" Material="PEC" Zmin="2" Zmax="1"/>"#),
                "a",
            ),
        ] {
            assert!(
                matches!(
                    parse(&xml),
                    Err(StackupError::NonPositiveThickness { layer: l, .. }) if l == layer
                ),
                "{xml}"
            );
        }
        // Zero-thickness conductor / via entries are fine.
        for kind in ["conductor", "via"] {
            let x = with_layers(&format!(
                r#"<Layer Name="a" Type="{kind}" Material="cu" Zmin="1" Zmax="1"/>"#
            ));
            assert_eq!(parse(&x).unwrap().conductors[0].thickness, 0.0);
        }
    }

    #[test]
    fn unknown_material_and_type() {
        let e = parse(&with_layers(
            r#"<Layer Name="a" Type="conductor" Material="zz" Zmin="0" Zmax="1"/>"#,
        ))
        .unwrap_err();
        assert_eq!(
            e,
            StackupError::UnknownMaterial {
                layer: "a".into(),
                material: "zz".into()
            }
        );
        assert!(matches!(
            parse(&with_layers(
                r#"<Dielectric Name="d" Material="zz" Thickness="1"/>"#
            )),
            Err(StackupError::UnknownMaterial { .. })
        ));
        let x = doc(
            "<Materials><Material Name=\"m\" Type=\"Magnet\"/></Materials>",
            "<Layers/>",
        );
        assert_eq!(
            parse(&x).unwrap_err(),
            StackupError::UnknownMaterialType {
                material: "m".into(),
                kind: "Magnet".into()
            }
        );
        assert_eq!(
            parse(&with_layers(
                r#"<Layer Name="a" Type="metal" Material="cu" Zmin="0" Zmax="1"/>"#
            ))
            .unwrap_err(),
            StackupError::UnknownLayerType {
                layer: "a".into(),
                kind: "metal".into()
            }
        );
        // `Type` values are matched without regard to case.
        assert!(
            parse(&with_layers(
                r#"<Layer Name="a" Type="CONDUCTOR" Material="cu" Zmin="0" Zmax="1"/>"#
            ))
            .is_ok()
        );
    }

    #[test]
    fn out_of_range_values() {
        let m = |attrs: &str| {
            doc(
                &format!("<Materials><Material Name=\"m\" {attrs}/></Materials>"),
                "<Layers/>",
            )
        };
        for (attrs, attribute) in [
            ("Type=\"Dielectric\" Permittivity=\"0\"", "Permittivity"),
            (
                "Type=\"Semiconductor\" Permittivity=\"-1\" Conductivity=\"1\"",
                "Permittivity",
            ),
            (
                "Type=\"Dielectric\" DielectricLossTangent=\"-0.1\"",
                "DielectricLossTangent",
            ),
            ("Type=\"Semiconductor\" Conductivity=\"-2\"", "Conductivity"),
            (
                // The public format's default Conductivity is 0.
                "Type=\"Conductor\"",
                "Conductivity",
            ),
            ("Type=\"Conductor\" Conductivity=\"-1\"", "Conductivity"),
        ] {
            assert!(
                matches!(
                    parse(&m(attrs)),
                    Err(StackupError::OutOfRange {
                        attribute: a,
                        ..
                    }) if a == attribute
                ),
                "{attrs}"
            );
        }
        assert!(matches!(
            parse("<Stackup Unit=\"0\"><ELayers/></Stackup>"),
            Err(StackupError::OutOfRange {
                attribute: "Unit",
                ..
            })
        ));
        // A Semiconductor without a Conductivity is an ordinary insulator.
        let s = parse(&m("Type=\"Semiconductor\" Permittivity=\"11.9\"")).unwrap();
        assert!(s.dielectrics.is_empty());
        let x = doc(
            "<Materials><Material Name=\"s\" Type=\"Semiconductor\" Permittivity=\"11.9\"/></Materials>",
            "<Dielectrics><Dielectric Name=\"sub\" Material=\"s\" Thickness=\"1\"/></Dielectrics>",
        );
        assert_eq!(parse(&x).unwrap().dielectrics[0].sigma_s_m, None);
    }

    #[test]
    fn material_mismatch() {
        let cases = [
            (
                with_layers(
                    r#"<Layer Name="a" Type="conductor" Material="ox" Zmin="0" Zmax="1"/>"#,
                ),
                "Layer",
                "a",
                "ox",
                "a Conductor material or the reserved Material=\"PEC\"",
            ),
            // A substrate material on a drawn layer is not a metal either.
            (
                doc(
                    "<Materials><Material Name=\"s\" Type=\"Semiconductor\" Conductivity=\"2\"/></Materials>",
                    "<Layers><Layer Name=\"a\" Type=\"via\" Material=\"s\" Zmin=\"0\" Zmax=\"1\"/></Layers>",
                ),
                "Layer",
                "a",
                "s",
                "a Conductor material or the reserved Material=\"PEC\"",
            ),
            (
                with_layers(r#"<Layer Name="a" Type="sheet" Material="cu" Zmin="1" Zmax="1"/>"#),
                "Layer",
                "a",
                "cu",
                "the reserved Material=\"PEC\" (sheet resistors are not read)",
            ),
            (
                with_layers(r#"<Dielectric Name="d" Material="cu" Thickness="1"/>"#),
                "Dielectric",
                "d",
                "cu",
                "a Dielectric or Semiconductor material",
            ),
        ];
        for (xml, element, name, material, expected) in cases {
            assert_eq!(
                parse(&xml).unwrap_err(),
                StackupError::MaterialMismatch {
                    element: element.into(),
                    name: name.into(),
                    material: material.into(),
                    expected
                },
                "{xml}"
            );
        }
    }

    #[test]
    fn sheet_with_thickness_is_refused() {
        assert_eq!(
            parse(&with_layers(
                r#"<Layer Name="g" Type="sheet" Material="PEC" Zmin="1" Zmax="1.5"/>"#
            ))
            .unwrap_err(),
            StackupError::SheetHasThickness {
                layer: "g".into(),
                thickness: 0.5
            }
        );
    }

    #[test]
    fn unsupported_features() {
        let body = "<Dielectrics/><Layers/>";
        for (xml, element, needle) in [
            // Elements of the public format with no mapping.
            (
                doc(
                    &materials(""),
                    &format!("<Variables><Variable Name=\"t\" Value=\"1\"/></Variables>{body}"),
                ),
                "Variables",
                "Variables",
            ),
            (
                doc(&materials(""), &format!("{body}<DerivedLayers/>")),
                "DerivedLayers",
                "DerivedLayers",
            ),
            (
                doc(&materials(""), &format!("{body}<Tables/>")),
                "Tables",
                "Tables",
            ),
            (
                doc(
                    &materials(""),
                    "<Dielectrics><Dielectric Name=\"d\" Material=\"ox\" Reference=\"e\"/></Dielectrics><Layers/>",
                ),
                "Dielectric",
                "Reference-relative",
            ),
            (
                with_layers(
                    r#"<Layer Name="a" Type="conductor" Material="cu" Zmin="0" Zmax="1" Reference="d"/>"#,
                ),
                "Layer",
                "Reference-relative",
            ),
            (
                doc(
                    "<Materials><Material Name=\"r\" Type=\"Resistor\" Rs=\"7\"/></Materials>",
                    "<Layers/>",
                ),
                "Material",
                "Resistor",
            ),
            (
                doc(
                    &materials(""),
                    "<Dielectrics><Dielectric Name=\"d\" Material=\"ox\" Thickness=\"1\" Boundary=\"8\"/></Dielectrics><Layers/>",
                ),
                "Dielectric",
                "bounded dielectric",
            ),
            (
                doc(
                    &materials(""),
                    "<Dielectrics><Dielectric Name=\"d\" Material=\"ox\" Thickness=\"1\" Boundary=\"8\" BoundaryDatatype=\"0\"/></Dielectrics><Layers/>",
                ),
                "Dielectric",
                "bounded dielectric",
            ),
            (
                with_layers(
                    r#"<Layer Name="a" Type="dielectric" Material="ox" Zmin="0" Zmax="1"/>"#,
                ),
                "Layer",
                "Type=\"dielectric\"",
            ),
            (
                format!("<Stackup><ELayers LengthUnit=\"mm\">{body}</ELayers></Stackup>"),
                "ELayers",
                "LengthUnit",
            ),
        ] {
            match parse(&xml) {
                Err(StackupError::Unsupported {
                    element: e,
                    feature,
                }) => {
                    assert_eq!(e, element, "{xml}");
                    assert!(feature.contains(needle), "{xml}: {feature}");
                }
                other => panic!("{xml}: {other:?}"),
            }
        }
    }

    #[test]
    fn a_declared_air_overrides_the_built_in_and_pec_stays_reserved() {
        // `PEC` bypasses `<Materials>` entirely, even when declared.
        let x = doc(
            "<Materials>\
             <Material Name=\"PEC\" Type=\"Conductor\" Conductivity=\"1e7\"/>\
             <Material Name=\"AIR\" Type=\"Dielectric\" Permittivity=\"2.2\"/>\
             </Materials>",
            "<Dielectrics><Dielectric Name=\"d\" Material=\"AIR\" Thickness=\"1\"/></Dielectrics>\
             <Layers><Layer Name=\"a\" Type=\"sheet\" Material=\"PEC\" Zmin=\"0\" Zmax=\"0\"/></Layers>",
        );
        let s = parse(&x).unwrap();
        assert_eq!(s.dielectrics[0].eps_r, [2.2, 0.0]);
        assert_eq!(s.conductors[0].sigma_s_m, None);
    }

    #[test]
    fn parses_the_self_authored_sg13g2_stackup() {
        let st = parse(include_str!(
            "../../tests/fixtures/sg13g2_becol.stackup.xml"
        ))
        .unwrap();
        // Legacy convention: dielectrics stack up from the wafer back side.
        let d: Vec<(f64, f64, Option<f64>)> = st
            .dielectrics
            .iter()
            .map(|d| (d.z_bottom, d.thickness, d.sigma_s_m))
            .collect();
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        for ((z0, t, sigma), (ez0, et, esigma)) in d.iter().zip([
            (0.0, 180.0, Some(2.0)),
            (180.0, 3.75, Some(5.0)),
            (183.75, 15.73, None),
            (199.48, 0.4, None),
            (199.88, 100.0, None),
        ]) {
            assert!(
                close(*z0, ez0) && close(*t, et) && sigma == &esigma,
                "{d:?}"
            );
        }
        assert_eq!(st.dielectrics[0].eps_r, [11.9, 0.0]);
        assert_eq!(st.dielectrics[2].eps_r, [4.1, 0.0]);
        // Thirteen BEOL layers, every one the reserved PEC, each lifted by
        // `<Substrate Offset="183.75"/>` off the cross-section's own z.
        assert_eq!(st.conductors.len(), 13);
        assert!(st.conductors.iter().all(|c| c.sigma_s_m.is_none()));
        for (name, z0, z1) in [
            ("Metal1", 1.04, 1.46),
            ("Via1", 1.46, 2.0),
            ("TopVia1", 5.58, 6.43),
            ("TopMetal1", 6.43, 8.43),
            ("TopVia2", 8.43, 11.23),
            ("TopMetal2", 11.23, 14.23),
        ] {
            let c = st.conductors.iter().find(|c| c.name == name).unwrap();
            assert!(
                close(c.z_bottom, 183.75 + z0) && close(c.z_bottom + c.thickness, 183.75 + z1),
                "{name}: {} + {}",
                c.z_bottom,
                c.thickness
            );
        }
        // Neighbours meet exactly: sorted by z, each layer's top is the
        // next one's bottom, from the substrate surface to TopMetal2.
        for pair in st.conductors.windows(2) {
            assert!(
                close(pair[0].z_bottom + pair[0].thickness, pair[1].z_bottom),
                "{} -> {}",
                pair[0].name,
                pair[1].name
            );
        }
        let top = st.dielectrics[4].z_bottom + st.dielectrics[4].thickness;
        assert!(
            close(st.conductors[0].z_bottom, 183.75 + 1.04)
                && close(
                    st.conductors[12].z_bottom + st.conductors[12].thickness,
                    183.75 + 14.23
                )
        );
        assert!(top > 183.75 + 14.23, "conductors must lie inside the stack");
    }

    /// The committed IHP layer map names stackup conductors, and the
    /// layers it nets together are the ones that touch (metal, its vias,
    /// the metal below) while the ground frame stays its own group.
    #[test]
    fn sg13g2_layer_map_names_stackup_layers() {
        let st = parse(include_str!(
            "../../tests/fixtures/sg13g2_becol.stackup.xml"
        ))
        .unwrap();
        let map: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../scripts/ihp-inductor/inductor_500pH.layermap"
        ))
        .unwrap();
        let layers = map["layers"].as_array().unwrap();
        assert_eq!(layers.len(), 4);
        for entry in layers {
            let name = entry["name"].as_str().unwrap();
            assert!(
                st.conductors.iter().any(|c| c.name == name),
                "{name} is not a stackup conductor"
            );
            // The map leaves z and thickness to `geode mesh --stackup`.
            assert!(entry.get("z_bottom").is_none(), "{name}");
            assert_eq!(entry["layer"], gds_layer_number(name));
            match entry["net"].as_str() {
                Some("ind") => assert_ne!(name, "Metal1", "the ground frame is not on the net"),
                None => assert_eq!(name, "Metal1"),
                other => panic!("{name}: net {other:?}"),
            }
        }
        assert_eq!(map["template"]["ground"], serde_json::json!(["Metal1"]));
    }

    fn gds_layer_number(name: &str) -> u32 {
        match name {
            "Metal1" => 8,
            "TopMetal1" => 126,
            "TopVia2" => 133,
            "TopMetal2" => 134,
            _ => unreachable!("{name}"),
        }
    }

    fn layout_value(with_dielectrics: bool) -> serde_json::Value {
        let mut v = serde_json::json!({
            "schema_version": 1,
            "length_unit_m": 1e-6,
            "margin": 5.0,
            "conductors": [
                {"name": "m1", "polygons": [{"outer": [[0,0],[10,0],[10,10],[0,10]]}]},
                {"name": "via_sheet", "thickness": 0.0, "z_bottom": 3.5,
                 "polygons": [{"outer": [[0,0],[10,0],[10,10],[0,10]]}]}
            ],
            "mesh": {"size_max": 5.0, "size_conductor": 1.0}
        });
        if with_dielectrics {
            v["dielectrics"] = serde_json::json!([]);
        }
        v
    }

    #[test]
    fn fill_layout_matches_hand_written_dielectrics_and_conductors() {
        use crate::mesh_cmd::layout::Layout;
        let st = parse(EXAMPLE).unwrap();
        // Absent and empty `dielectrics` both get filled.
        for with in [false, true] {
            let mut v = layout_value(with);
            st.fill_layout(&mut v);
            let l: Layout = serde_json::from_value(v).unwrap();
            let names: Vec<_> = l.dielectrics.iter().map(|d| d.name.as_str()).collect();
            assert_eq!(names, ["substrate", "oxide", "passivation", "air"]);
            assert_eq!(l.dielectrics[1].z_bottom, 20.0);
            assert_eq!(l.dielectrics[1].thickness, 8.0);
            assert!((l.dielectrics[1].eps_r[1] + 0.041).abs() < 1e-15);
            // The semiconductor substrate keeps its conductivity.
            assert_eq!(l.dielectrics[0].conductivity_s_m, Some(2.0));
            assert_eq!(l.dielectrics[1].conductivity_s_m, None);
            // m1 omitted everything -> from the stackup.
            assert_eq!(l.conductors[0].z_bottom, 2.0);
            assert_eq!(l.conductors[0].conductivity_s_m, Some(5.8e7));
            assert_eq!(l.conductors[0].thickness, 1.0);
            // via_sheet stated z_bottom / thickness -> the layout wins;
            // sigma was omitted -> from the stackup.
            assert_eq!(l.conductors[1].z_bottom, 3.5);
            assert_eq!(l.conductors[1].thickness, 0.0);
            assert_eq!(l.conductors[1].conductivity_s_m, Some(5.8e7));
        }
    }

    #[test]
    fn fill_layout_converts_units_and_keeps_stated_dielectrics() {
        let st = parse(EXAMPLE).unwrap();
        let mut v = layout_value(false);
        v["length_unit_m"] = serde_json::json!(1e-3); // mm: 1 µm = 1e-3
        st.fill_layout(&mut v);
        let z = v["conductors"][0]["z_bottom"].as_f64().unwrap();
        assert!((z - 2e-3).abs() < 1e-15, "{z}");

        let mut own = layout_value(false);
        own["dielectrics"] =
            serde_json::json!([{"name": "mine", "z_bottom": 0.0, "thickness": 1.0}]);
        st.fill_layout(&mut own);
        assert_eq!(own["dielectrics"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn read_layout_with_stackup_reads_files_and_names_stackup_errors() {
        let dir = tempfile::tempdir().unwrap();
        let mut v = layout_value(false);
        v["conductors"][1]["name"] = serde_json::json!("m1");
        v["conductors"].as_array_mut().unwrap().truncate(1);
        let lp = dir.path().join("l.json");
        std::fs::write(&lp, v.to_string()).unwrap();
        let xp = dir.path().join("s.xml");
        std::fs::write(&xp, EXAMPLE).unwrap();
        let (l, _) = crate::mesh_cmd::read_layout(&lp, Some(&xp)).unwrap();
        assert_eq!(l.dielectrics.len(), 4);
        // Without the stackup the same layout is rejected.
        assert!(crate::mesh_cmd::read_layout(&lp, None).is_err());
        // A bad stackup surfaces its own error naming the XML file.
        std::fs::write(&xp, "<Stackup").unwrap();
        let e = crate::mesh_cmd::read_layout(&lp, Some(&xp)).unwrap_err();
        assert!(e.to_string().contains("s.xml"), "{e}");
    }
}
