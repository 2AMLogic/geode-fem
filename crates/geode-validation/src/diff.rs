//! Structured comparison + diff artifact writer.
//!
//! Per #88's friction-mining loop, the comparison harness MUST report
//! per-field failures rather than a single boolean, and MUST be able to
//! emit a machine-readable artifact when comparison fails. That diff
//! artifact is the "product" of a failing run — it's what gets attached
//! to the spec-anchoring conversation when two backends disagree.

use std::collections::BTreeMap;
use std::path::Path;

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::fixture::{Fixture, FixtureError};

/// Top-level comparison report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonReport {
    /// Stable id of the fixture being compared against.
    pub fixture_id: String,
    /// Aggregated pass/fail. `true` iff every declared output field
    /// matched within tolerance.
    pub passed: bool,
    /// Per-field detail. Always populated for every output field
    /// declared in the fixture, in deterministic (sorted) order.
    pub fields: Vec<FieldDiff>,
    /// Schema version of this report (independent of fixture schema).
    pub report_schema_version: String,
}

impl ComparisonReport {
    /// Write this report to disk as JSON. Always pretty-printed —
    /// these are friction artifacts intended for human review.
    pub fn write_diff_artifact(&self, path: &Path) -> Result<(), std::io::Error> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self).expect("ComparisonReport serializes");
        std::fs::write(path, json)
    }

    /// Convenience: number of failing fields.
    pub fn n_failures(&self) -> usize {
        self.fields.iter().filter(|f| !f.passed).count()
    }
}

/// Per-field diff.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldDiff {
    /// Field name as declared in the fixture.
    pub field: String,
    /// `true` iff every element matched within `tolerance_abs`.
    pub passed: bool,
    /// Why the field failed (or `Ok` if it passed).
    pub status: FieldStatus,
    /// Tolerance the field was checked against (from the fixture).
    pub tolerance_abs: f64,
    /// Golden shape, copied for self-contained artifacts.
    pub golden_shape: Vec<usize>,
    /// Actual length submitted (useful when shape mismatches).
    pub actual_len: usize,
    /// Max abs error across all matched indices. `None` if the field
    /// failed before per-element comparison (missing / shape mismatch).
    pub max_abs_error: Option<f64>,
    /// Linear (row-major) index of the worst-offending element,
    /// alongside its golden / actual values. `None` for missing /
    /// shape-mismatch failures.
    pub worst_offender: Option<WorstOffender>,
}

impl FieldDiff {
    /// `FieldDiff` for a field that failed before per-element comparison
    /// (missing / shape mismatch / non-finite / golden decode error), so
    /// neither `max_abs_error` nor a `worst_offender` exists.
    fn failure(
        name: &str,
        status: FieldStatus,
        tolerance_abs: f64,
        golden_shape: &[usize],
        actual_len: usize,
    ) -> Self {
        Self {
            field: name.to_string(),
            passed: false,
            status,
            tolerance_abs,
            golden_shape: golden_shape.to_vec(),
            actual_len,
            max_abs_error: None,
            worst_offender: None,
        }
    }
}

/// Discriminator on *why* a field failed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FieldStatus {
    /// Field passed — every element within `tolerance_abs`.
    Ok,
    /// Field declared in fixture but not provided by the caller.
    MissingFromActual,
    /// Actual array length doesn't match the golden's
    /// product-of-shape.
    ShapeMismatch { expected: usize, actual: usize },
    /// At least one element exceeded `tolerance_abs`.
    ToleranceExceeded { n_violations: usize },
    /// A non-finite value (NaN / Inf) appeared in the actual data.
    NonFiniteInActual { first_index: usize },
}

/// Worst-offending element record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorstOffender {
    /// Row-major linear index into the flattened field.
    pub index: usize,
    /// Golden value at that index.
    pub golden: f64,
    /// Actual value at that index.
    pub actual: f64,
    /// `|actual - golden|`.
    pub abs_error: f64,
}

/// Scalar type handled by one of the two [`compare_typed`] comparison
/// paths: `f64` for the real-valued path and [`Complex64`] for the
/// complex-valued one. Each hook is a type-specific operation that
/// otherwise forced [`compare`] and [`compare_complex`] to be two copies
/// of the same per-field loop.
trait ComparableScalar: Copy {
    /// `Fixture` golden accessor this scalar loads through (named in
    /// decode-error diagnostics).
    const LOADER_NAME: &'static str;

    /// Whether an output field declared with `dtype` belongs to this
    /// scalar's path.
    fn matches_dtype(dtype: &str) -> bool;

    /// Load the golden payload for output field `name` as
    /// `(data, numel, tolerance_abs)`, where `numel` is the element count
    /// implied by the field's full declared shape.
    fn load_golden(fixture: &Fixture, name: &str) -> Result<(Vec<Self>, usize, f64), FixtureError>;

    /// Whether this value is finite in every component.
    fn is_finite(self) -> bool;

    /// Magnitude of the residual `self - golden`: `|Δ|`.
    fn abs_diff(self, golden: Self) -> f64;

    /// Real-valued projection of this element for [`WorstOffender`]:
    /// identity for reals, modulus for complex.
    fn report_scalar(self) -> f64;
}

impl ComparableScalar for f64 {
    const LOADER_NAME: &'static str = "output_f64";

    fn matches_dtype(dtype: &str) -> bool {
        dtype != "c128"
    }

    fn load_golden(fixture: &Fixture, name: &str) -> Result<(Vec<Self>, usize, f64), FixtureError> {
        let golden = fixture.output_f64(name)?;
        let numel = golden.numel();
        Ok((golden.data, numel, golden.tolerance_abs))
    }

    fn is_finite(self) -> bool {
        self.is_finite()
    }

    fn abs_diff(self, golden: Self) -> f64 {
        (self - golden).abs()
    }

    fn report_scalar(self) -> f64 {
        self
    }
}

impl ComparableScalar for Complex64 {
    const LOADER_NAME: &'static str = "output_c128";

    fn matches_dtype(dtype: &str) -> bool {
        dtype == "c128"
    }

    fn load_golden(fixture: &Fixture, name: &str) -> Result<(Vec<Self>, usize, f64), FixtureError> {
        let golden = fixture.output_c128(name)?;
        let numel = golden.numel();
        Ok((golden.data, numel, golden.tolerance_abs))
    }

    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    fn abs_diff(self, golden: Self) -> f64 {
        (self - golden).norm()
    }

    fn report_scalar(self) -> f64 {
        self.norm()
    }
}

/// Shared per-field comparison loop behind [`compare`] and
/// [`compare_complex`]; everything type-specific lives in
/// [`ComparableScalar`].
fn compare_typed<T: ComparableScalar>(
    fixture: &Fixture,
    actual: &BTreeMap<String, Vec<T>>,
) -> ComparisonReport {
    let mut fields = Vec::with_capacity(fixture.outputs.len());

    // Iterate in the fixture's BTreeMap order so reports are
    // deterministic regardless of caller insertion order.
    for (name, golden_field) in fixture.iter_outputs() {
        if !T::matches_dtype(&golden_field.dtype) {
            continue;
        }

        let (golden_data, expected_n, tolerance_abs) = match T::load_golden(fixture, name) {
            Ok(loaded) => loaded,
            Err(e) => {
                eprintln!("fixture {} error for {name}: {e}", T::LOADER_NAME);
                fields.push(FieldDiff::failure(
                    name,
                    FieldStatus::MissingFromActual,
                    golden_field.tolerance_abs,
                    &golden_field.shape,
                    0,
                ));
                continue;
            }
        };

        let Some(actual_data) = actual.get(name) else {
            fields.push(FieldDiff::failure(
                name,
                FieldStatus::MissingFromActual,
                tolerance_abs,
                &golden_field.shape,
                0,
            ));
            continue;
        };

        if actual_data.len() != expected_n {
            fields.push(FieldDiff::failure(
                name,
                FieldStatus::ShapeMismatch {
                    expected: expected_n,
                    actual: actual_data.len(),
                },
                tolerance_abs,
                &golden_field.shape,
                actual_data.len(),
            ));
            continue;
        }

        // Sanity-check for NaN/Inf in actual (golden is assumed clean —
        // it was generated by the curator of the fixture).
        if let Some((first_bad, _)) = actual_data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            fields.push(FieldDiff::failure(
                name,
                FieldStatus::NonFiniteInActual {
                    first_index: first_bad,
                },
                tolerance_abs,
                &golden_field.shape,
                actual_data.len(),
            ));
            continue;
        }

        let mut max_err = 0.0_f64;
        let mut max_idx = 0usize;
        let mut violations = 0usize;
        for (i, (g, a)) in golden_data.iter().zip(actual_data.iter()).enumerate() {
            let err = a.abs_diff(*g);
            if err > max_err {
                max_err = err;
                max_idx = i;
            }
            if err > tolerance_abs {
                violations += 1;
            }
        }

        // The `WorstOffender` shape is real-valued in report-schema v1;
        // complex elements are projected onto their modulus so callers
        // reading the JSON artifact see a consistent (golden, actual,
        // abs_error) triple even for complex fields. Full complex pairs
        // (re_g, im_g, re_a, im_a) are deferred to a future report schema
        // bump if a downstream tool asks for them.
        let worst = WorstOffender {
            index: max_idx,
            golden: golden_data[max_idx].report_scalar(),
            actual: actual_data[max_idx].report_scalar(),
            abs_error: max_err,
        };

        let status = if violations == 0 {
            FieldStatus::Ok
        } else {
            FieldStatus::ToleranceExceeded {
                n_violations: violations,
            }
        };
        fields.push(FieldDiff {
            field: name.to_string(),
            passed: violations == 0,
            status,
            tolerance_abs,
            golden_shape: golden_field.shape.clone(),
            actual_len: actual_data.len(),
            max_abs_error: Some(max_err),
            worst_offender: Some(worst),
        });
    }

    let passed = fields.iter().all(|f| f.passed);
    ComparisonReport {
        fixture_id: fixture.fixture_id.clone(),
        passed,
        fields,
        report_schema_version: "1".to_string(),
    }
}

/// Core comparison. Public via [`Fixture::compare_against`].
///
/// Skips `c128`-dtype fields — those go through [`compare_complex`].
/// This keeps fixtures that mix real and complex outputs (e.g. the
/// Phase H sphere PML fixture: real `sigma_0` + real `q_factor` +
/// complex `eigenvalues_lowest_complex`) viable without forcing
/// callers to demux at the call site.
pub(crate) fn compare(fixture: &Fixture, actual: &BTreeMap<String, Vec<f64>>) -> ComparisonReport {
    compare_typed::<f64>(fixture, actual)
}

/// Complex-valued counterpart of [`compare`]. Public via
/// [`Fixture::compare_complex_against`].
///
/// Per-field absolute tolerance is applied to the **complex modulus**
/// of the residual: a field passes iff
/// `max_i |actual[i] - golden[i]| ≤ tolerance_abs`.
///
/// Skips any output field whose declared dtype is not `c128` — those
/// belong to the real-valued [`compare`] path. The
/// [`WorstOffender::golden`] / `actual` fields project the worst
/// element onto its complex modulus (so the artifact stays a single
/// pair of `f64`s rather than mixing real and complex JSON shapes at
/// v1 of the report schema); the residual `abs_error` is `|Δ|` as
/// expected.
pub(crate) fn compare_complex(
    fixture: &Fixture,
    actual: &BTreeMap<String, Vec<Complex64>>,
) -> ComparisonReport {
    compare_typed::<Complex64>(fixture, actual)
}
