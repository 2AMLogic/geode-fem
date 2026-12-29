//! Quadratic (10-node) tetrahedral **geometry** for the `p=2` Nédélec
//! element (issue #2095, Epic #836 Phase 6).
//!
//! # Geometry map
//!
//! With barycentrics `λ_p`, corner vertices `v_p` and one mid-edge node
//! `m_e` per edge `e = (a, b)` of [`TET_LOCAL_EDGES`],
//!
//! ```text
//!   x(λ) = Σ_p λ_p (2λ_p − 1) v_p + Σ_e 4 λ_a λ_b m_e
//! ```
//!
//! Node arrays here are `[v0, v1, v2, v3, m01, m02, m03, m12, m13, m23]`
//! (the [`TET_LOCAL_EDGES`] order, **not** the gmsh file order; the reader
//! converts). With `m_e = (v_a + v_b)/2` the map is affine.
//!
//! # Basis transformation
//!
//! The affine element writes every basis function in the barycentrics and
//! their physical gradients. On the curved element the gradients become
//! point-dependent, `∇λ_p(x) = J(λ)⁻ᵀ ∇̂λ_p`, and nothing else changes:
//! this is exactly the covariant Piola map, and the curl identities of
//! [`tet_nedelec2_shapes`] hold pointwise because each `∇λ_p` is still a
//! gradient. The discrete gradient (the curl-curl null space) is therefore
//! the same topological operator as on a flat mesh.
//!
//! # Validity criterion
//!
//! `det J(λ)` is a cubic polynomial on the tet. An element is accepted only
//! if `det J > τ` **everywhere**, where `τ = 1e-12·h³` and `h` is the
//! longest corner-to-corner edge. This is certified with the Bernstein–Bézier
//! form of the cubic: if all 20 control values of a sub-tetrahedron exceed
//! `τ` the determinant does too (convex-hull property); a sub-tetrahedron
//! with a vertex value `≤ τ` proves the element invalid; otherwise it is
//! bisected and re-tested. An element the bisection cannot certify within
//! its budget is rejected. Inverted elements (negative `det J` in the given
//! vertex order), singular and folded ones are all refused. The test is per
//! element: it does not detect two distinct elements overlapping.
//!
//! # Quadrature
//!
//! On a curved element the integrands are rational, `det J` in the
//! denominator, so no rule is exact. The mass numerator
//! `N̂ᵀ adj(J) adj(J)ᵀ N̂` has degree 8 and the curl-curl numerator
//! `(J ĉ)·(J ĉ)` degree 4. [`TET10_QUAD_POINTS`]` = 6` points per axis of a
//! conical Gauss rule integrates polynomials of total degree ≤ 9 exactly, so
//! the only error is from the variation of `1/det J`. On an affine element
//! the result matches [`tet_nedelec2_local`] to round-off.
//!
//! [`tet_nedelec2_local`]: crate::elements::nedelec_p2::tet_nedelec2_local

use crate::elements::nedelec_p2::{TET_NEDELEC2_DOFS, tet_nedelec2_shapes};
use crate::mesh::TET_LOCAL_EDGES;
use crate::vec3::{cross3 as cross, dot3 as dot, sub3 as sub};

/// Gauss points per axis of the curved-element rule (216 points).
pub const TET10_QUAD_POINTS: usize = 6;

/// Relative `det J` floor of the validity criterion (see the module docs).
const DET_FLOOR_REL: f64 = 1e-12;
/// Bisection depth and sub-tetrahedron budget of the validity certificate.
const MAX_DEPTH: u32 = 40;
const MAX_SUBTETS: usize = 20_000;

/// `∂x/∂λ_p` at `lam`, treating the four barycentrics as independent, up to
/// a `p`-independent shift (only differences of these enter the Jacobian).
///
/// Coordinates are taken relative to corner 0, so that the Jacobian does not
/// lose precision (or vanish) on an element far from the origin.
fn d_lambda(nodes: &[[f64; 3]; 10], lam: &[f64; 4]) -> [[f64; 3]; 4] {
    let nodes: [[f64; 3]; 10] = std::array::from_fn(|i| sub(nodes[i], nodes[0]));
    let mut d: [[f64; 3]; 4] = std::array::from_fn(|p| nodes[p].map(|x| (4.0 * lam[p] - 1.0) * x));
    for (e, &(a, b)) in TET_LOCAL_EDGES.iter().enumerate() {
        for k in 0..3 {
            d[a][k] += 4.0 * lam[b] * nodes[4 + e][k];
            d[b][k] += 4.0 * lam[a] * nodes[4 + e][k];
        }
    }
    d
}

/// Jacobian columns `∂x/∂ξ_i` at `lam`, `ξ = (λ1, λ2, λ3)`.
fn columns(nodes: &[[f64; 3]; 10], lam: &[f64; 4]) -> [[f64; 3]; 3] {
    let d = d_lambda(nodes, lam);
    std::array::from_fn(|i| sub(d[i + 1], d[0]))
}

/// Physical barycentric gradients `∇λ_p` and `det J` at `lam`. `det J / 6`
/// is the local signed volume density (the affine volume when straight).
pub fn tet10_barycentric_gradients(nodes: &[[f64; 3]; 10], lam: &[f64; 4]) -> ([[f64; 3]; 4], f64) {
    let [e1, e2, e3] = columns(nodes, lam);
    let g1 = cross(e2, e3);
    let g2 = cross(e3, e1);
    let g3 = cross(e1, e2);
    let det = dot(e1, g1);
    let gl1 = g1.map(|x| x / det);
    let gl2 = g2.map(|x| x / det);
    let gl3 = g3.map(|x| x / det);
    let gl0 = std::array::from_fn(|k| -(gl1[k] + gl2[k] + gl3[k]));
    ([gl0, gl1, gl2, gl3], det)
}

/// The physical point `x(λ)`.
pub fn tet10_point(nodes: &[[f64; 3]; 10], lam: &[f64; 4]) -> [f64; 3] {
    let mut x = [0.0; 3];
    for k in 0..3 {
        for p in 0..4 {
            x[k] += lam[p] * (2.0 * lam[p] - 1.0) * nodes[p][k];
        }
        for (e, &(a, b)) in TET_LOCAL_EDGES.iter().enumerate() {
            x[k] += 4.0 * lam[a] * lam[b] * nodes[4 + e][k];
        }
    }
    x
}

/// Certify `det J > τ` on the whole element (module docs). The error string
/// says which way the element failed.
pub fn check_tet10_validity(nodes: &[[f64; 3]; 10]) -> Result<(), String> {
    if nodes.iter().flatten().any(|x| !x.is_finite()) {
        return Err("non-finite node coordinate".into());
    }
    let h2 = TET_LOCAL_EDGES
        .iter()
        .map(|&(a, b)| {
            let d = sub(nodes[a], nodes[b]);
            dot(d, d)
        })
        .fold(0.0_f64, f64::max);
    let floor = DET_FLOOR_REL * h2 * h2.sqrt();

    // Jacobian columns at the four vertices: the columns are linear in λ, so
    // these define the polar (blossom) form of the cubic det J.
    let at_vertex: [[[f64; 3]; 3]; 4] = std::array::from_fn(|q| {
        let lam = std::array::from_fn(|p| if p == q { 1.0 } else { 0.0 });
        columns(nodes, &lam)
    });
    let column = |u: &[f64; 4], i: usize| -> [f64; 3] {
        std::array::from_fn(|k| (0..4).map(|q| u[q] * at_vertex[q][i][k]).sum())
    };
    let blossom = |pts: [&[f64; 4]; 3]| -> f64 {
        const PERMS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        PERMS
            .iter()
            .map(|s| {
                dot(
                    column(pts[s[0]], 0),
                    cross(column(pts[s[1]], 1), column(pts[s[2]], 2)),
                )
            })
            .sum::<f64>()
            / 6.0
    };

    let unit: [[f64; 4]; 4] =
        std::array::from_fn(|q| std::array::from_fn(|p| if p == q { 1.0 } else { 0.0 }));
    let mut stack = vec![(unit, 0u32)];
    let mut visited = 0usize;
    while let Some((u, depth)) = stack.pop() {
        visited += 1;
        for v in &u {
            let det = blossom([v, v, v]);
            if det <= floor || det.is_nan() {
                return Err(format!(
                    "inverted, singular or folded: det J = {det:.3e} at barycentrics {v:?} \
                     (required > {floor:.3e})"
                ));
            }
        }
        let positive =
            (0..4).all(|i| (i..4).all(|j| (j..4).all(|k| blossom([&u[i], &u[j], &u[k]]) > floor)));
        if positive {
            continue;
        }
        if depth >= MAX_DEPTH || visited + stack.len() >= MAX_SUBTETS {
            return Err(
                "det J comes too close to zero to certify the element as non-folded".into(),
            );
        }
        // Bisect the longest edge of the sub-tet (in barycentric space).
        let len =
            |&(a, b): &(usize, usize)| -> f64 { (0..4).map(|p| (u[a][p] - u[b][p]).powi(2)).sum() };
        let &(a, b) = TET_LOCAL_EDGES
            .iter()
            .max_by(|x, y| len(x).total_cmp(&len(y)))
            .expect("six edges");
        let mid: [f64; 4] = std::array::from_fn(|p| 0.5 * (u[a][p] + u[b][p]));
        for end in [a, b] {
            let mut child = u;
            child[end] = mid;
            stack.push((child, depth + 1));
        }
    }
    Ok(())
}

/// Nodes and weights of the `n`-point Gauss–Legendre rule on `[0, 1]`
/// (weights sum to 1), by Newton iteration on the Legendre polynomial.
fn gauss_unit(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let k = k as f64;
                    (p0, p1) = (p1, ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k);
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let step = p1 / dp;
                x -= step;
                if step.abs() < 1e-16 {
                    break;
                }
            }
            (0.5 * (x + 1.0), 1.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

/// Conical-product (Duffy) Gauss rule with `n` points per axis, as
/// `(barycentrics, weight fraction)` pairs with fractions summing to 1 (the
/// convention of [`crate::elements::nedelec_p2::tet_quad_deg4`]). Exact for
/// total degree `≤ 2n − 3`.
///
/// # Panics
///
/// Panics if `n < 2`.
pub fn tet_quad_conical(n: usize) -> Vec<([f64; 4], f64)> {
    assert!(n >= 2, "conical rule needs at least 2 points per axis");
    let g = gauss_unit(n);
    let mut out = Vec::with_capacity(n * n * n);
    for &(u, wu) in &g {
        for &(v, wv) in &g {
            for &(w, ww) in &g {
                let a = u;
                let b = v * (1.0 - u);
                let c = w * (1.0 - u) * (1.0 - v);
                let jac = (1.0 - u) * (1.0 - u) * (1.0 - v);
                out.push(([1.0 - a - b - c, a, b, c], 6.0 * jac * wu * wv * ww));
            }
        }
    }
    out
}

/// Local `20×20` curl-curl `K` and mass `M` of a quadratic tet integrated
/// with `rule`, in the DOF layout of
/// [`crate::elements::nedelec_p2::tet_nedelec2_local`].
///
/// `det J` enters as `|det J|`, so a vertex-reordered (orientation-reversed)
/// copy of a valid element is fine; validity itself is checked on the mesh
/// by [`check_tet10_validity`]. As for the affine element, the caller
/// realises global orientation by passing vertex-sorted nodes.
#[allow(clippy::type_complexity)]
pub fn tet10_nedelec2_local(
    nodes: &[[f64; 3]; 10],
    rule: &[([f64; 4], f64)],
) -> (
    [[f64; TET_NEDELEC2_DOFS]; TET_NEDELEC2_DOFS],
    [[f64; TET_NEDELEC2_DOFS]; TET_NEDELEC2_DOFS],
) {
    let mut k = [[0.0_f64; TET_NEDELEC2_DOFS]; TET_NEDELEC2_DOFS];
    let mut m = [[0.0_f64; TET_NEDELEC2_DOFS]; TET_NEDELEC2_DOFS];
    for (lam, frac) in rule {
        let (grad, det) = tet10_barycentric_gradients(nodes, lam);
        let w = det.abs() / 6.0 * frac;
        let (n, c) = tet_nedelec2_shapes(lam, &grad);
        for i in 0..TET_NEDELEC2_DOFS {
            for j in 0..TET_NEDELEC2_DOFS {
                m[i][j] += w * dot(n[i], n[j]);
                k[i][j] += w * dot(c[i], c[j]);
            }
        }
    }
    (k, m)
}
