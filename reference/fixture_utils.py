"""Shared helpers for the reference pipelines.

Imported as ``reference.fixture_utils`` (``reference/`` is a PEP 420
namespace package; each script puts the repo root on ``sys.path`` first) by
the ``gen_*`` fixture generators under ``reference/{numpy,jax,tf_java}``, the
NumPy reference eigensolvers, and
``reference/driver/eigensolve_from_sidecar.py``.

Also holds the five canonical tetrahedra shared by the P1 and Nédélec
per-case local-matrix fixture generators
(``reference/numpy/gen_{p1,nedelec}_local_per_case.py``), so the two
fixture sets stay on identical geometry by construction.
"""

from __future__ import annotations

import inspect
import math
import subprocess
from pathlib import Path

import numpy as np


def git_commit(repo_root: Path) -> str:
    """Return the current git HEAD short SHA of ``repo_root``, or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def interleave_c128(z: np.ndarray) -> list[float]:
    """Real-imag interleaved (row-major flattened) encoding per
    ``reference/SCHEMA.md`` "Complex encoding (c128)"."""
    z = np.ascontiguousarray(z, dtype=np.complex128).reshape(-1)
    return z.view(np.float64).tolist()


def ref_tet():
    """Canonical reference tet — the affine map identity."""
    return np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def regular_tet():
    """Regular tetrahedron, unit edge length, centered at origin."""
    raw = np.array(
        [
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ],
        dtype=np.float64,
    )
    raw /= 2.0 * math.sqrt(2.0)
    return raw


def anisotropic_tet():
    """Reference tet stretched anisotropically (1, 0.5, 0.25)."""
    base = ref_tet()
    scale = np.array([1.0, 0.5, 0.25], dtype=np.float64)
    return base * scale


def sliver_tet():
    """Near-degenerate sliver tet — v3 barely lifted out of the xy plane."""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.3, 0.3, 1.0e-6],
        ],
        dtype=np.float64,
    )


def inverted_tet():
    """Reference tet with vertices 2 and 3 swapped — negative signed volume."""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )


def _deterministic_arpack_kwargs(n, solver, complex_pencil=False):
    """Deterministic ARPACK kwargs (issue #191).

    Fixed-seed normalized start vector ``v0`` so near-degenerate
    clusters converge reproducibly run-to-run; on scipy >= 1.17 also a
    fixed-seed ``rng``, because the rewritten ARPACK wrapper draws its
    internal *restart* vectors from OS entropy even when ``v0`` is
    pinned (older Fortran-ARPACK scipy is deterministic given ``v0``).
    """
    rng = np.random.default_rng(0)
    if complex_pencil:
        v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    else:
        v0 = rng.standard_normal(n)
    v0 = v0 / np.linalg.norm(v0)
    kwargs = {"v0": v0}
    if "rng" in inspect.signature(solver).parameters:
        kwargs["rng"] = np.random.default_rng(0)
    return kwargs
