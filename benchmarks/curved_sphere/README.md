# PEC sphere cavity: flat vs quadratic (Tet10) geometry, p=2 (issue #2095)

```sh
cargo test -p geode-core --release --test curved_tet10 sphere -- --nocapture
```

The test (`crates/geode-core/tests/curved_tet10.rs`) builds the meshes, solves
and gates the slopes; no mesher is needed.

- **Problem:** homogeneous, lossless unit ball (`R = 1`, `ε_r = μ_r = 1`), PEC wall.
- **Analytic reference:** lowest positive eigenvalue `λ = k²` is TM₁,
  `(x j₁(x))' = 0`, `k = 2.743707269992`, `λ = 7.5279295834` (threefold degenerate).
- **Meshes:** 20 icosahedron cones, each split into `n³` tets, mapped radially;
  `h = R/n`. Flat and curved share the corner mesh. Curved projects the boundary
  mid-edge nodes onto the sphere; interior edges stay straight.
- **Solver:** shift-invert Lanczos, `σ = 0.8 λ`, `tol = 1e-12`,
  `residual_tol = 1e-8`, three modes; the lowest is reported. Curved elements use
  the 6-point-per-axis conical Gauss rule.

Measured 2026-12-29 (release build, LTO off, CPU):

| h      | tets | kept DOFs | flat λ       | flat rel. error | curved λ     | curved rel. error |
|--------|------|-----------|--------------|-----------------|--------------|-------------------|
| 0.5000 |  160 |       828 | 8.2823525305 | 1.002e-1        | 7.5503851082 | 2.983e-3          |
| 0.3333 |  540 |      2992 | 7.8490614375 | 4.266e-2        | 7.5324249949 | 5.972e-4          |
| 0.2500 | 1280 |      7336 | 7.7060356773 | 2.366e-2        | 7.5293545753 | 1.893e-4          |
| 0.1667 | 4320 |     25604 | 7.6062481304 | 1.040e-2        | 7.5282095264 | 3.719e-5          |

Relative residuals of the reported pairs were at most `3.0e-13`.

Least-squares slope of log(error) against log(h) over all four levels:
**flat 2.061** (target 1.5–2.5), **curved 3.991** (target 3.5–4.5).

This measures one smooth, homogeneous problem. It says nothing about curved
material interfaces, ports, losses or open boundaries.
