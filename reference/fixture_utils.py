"""Shared helpers for the reference pipelines.

Imported as ``reference.fixture_utils`` (``reference/`` is a PEP 420
namespace package; each script puts the repo root on ``sys.path`` first) by
the ``gen_*`` fixture generators under ``reference/{numpy,jax,tf_java}``, the
NumPy reference eigensolvers, and
``reference/driver/eigensolve_from_sidecar.py``.
"""

from __future__ import annotations

import inspect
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
