#!/usr/bin/env python3
"""Regenerate every table of the IHP inductor benchmark from `results/`.

    compare.py            # print the tables; write results/{table.csv,tables.md}
    compare.py --check    # fail, writing nothing, if either file is stale

One extraction for both solvers: each solver's 2x2 S-matrix (50 ohm) gives
Z = 50 (I + S)(I - S)^-1, then the differential impedance between the two
ports, Zd = Z11 - Z12 - Z21 + Z22 (center tap floating, reference plane at
the port faces, no de-embedding), L = Im Zd / (2 pi f), Q = Im Zd / Re Zd.
Standard library only.
"""
import cmath
import contextlib
import csv
import io
import json
import math
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
Z_REF = 50.0
GATE_F_GHZ = 40.0
L_LIMIT, Q_LIMIT = 0.02, 0.05
RESIDUAL_LIMIT = 1e-6
LEVELS = ("L0", "L1", "L2", "L3")


def differential(s):
    """(L [nH], Q) as functions of f from a 2x2 S-matrix {(i, j): complex}."""
    a, b, c, d = 1 - s[0, 0], -s[0, 1], -s[1, 0], 1 - s[1, 1]
    det = a * d - b * c
    inv = {(0, 0): d / det, (0, 1): -b / det, (1, 0): -c / det, (1, 1): a / det}
    z = {
        (i, j): Z_REF * sum(((i == k) + s[i, k]) * inv[k, j] for k in range(2))
        for i in range(2)
        for j in range(2)
    }
    return z[0, 0] - z[0, 1] - z[1, 0] + z[1, 1]


def palace(level, order):
    """{f_GHz: Zd} from port-S.csv; None when absent. Unconverged -> raise."""
    d = RESULTS / level / f"palace_p{order}"
    if not (d / "port-S.csv").is_file():
        return None
    rows = list(csv.reader((d / "port-S.csv").open()))
    head = [h.strip() for h in rows[0]]
    log = (d / "palace.log").read_text()
    n = len(rows) - 1
    # Only the driven solve (GMRES) gates. Palace's post-solve error estimator
    # (PCG, unused here) is cut short by model.py and may report otherwise.
    if "GMRES solver did NOT converge" in log or log.count("GMRES solver converged") < 2 * n or "exit=0 " not in log:
        raise SystemExit(f"{d}: unconverged or failed Palace run")
    out = {}
    for row in rows[1:]:
        v = dict(zip(head, (float(x) for x in row)))
        s = {
            (i, j): 10 ** (v[f"|S[{i + 1}][{j + 1}]| (dB)"] / 20)
            * cmath.exp(1j * math.radians(v[f"arg(S[{i + 1}][{j + 1}]) (deg.)"]))
            for i in range(2)
            for j in range(2)
        }
        out[v["f (GHz)"]] = differential(s)
    return out


def geode(level, order):
    """{f_GHz: Zd} from the per-frequency reports; None when there are none."""
    out = {}
    for path in sorted((RESULTS / level / f"geode_p{order}").glob("*.json")):
        report = json.loads(path.read_text())
        if report.get("status") != "ok":
            raise SystemExit(f"{path}: status {report.get('status')!r}")
        for r in report["results"]:
            if not r["residual_rel"] <= RESIDUAL_LIMIT:
                raise SystemExit(f"{path}: residual {r['residual_rel']}")
            s = {(i, j): complex(*r["s"][i][j]) for i in range(2) for j in range(2)}
            out[round(r["frequency_hz"] / 1e9, 6)] = differential(s)
    return out or None


def lq(f_ghz, zd):
    return zd.imag / (2 * math.pi * f_ghz * 1e9) * 1e9, zd.imag / zd.real


def rel(a, ref):
    if not (math.isfinite(a) and math.isfinite(ref)) or ref == 0:
        return math.nan
    return abs(a - ref) / abs(ref)


def srf(data):
    f = sorted(data)
    for lo, hi in zip(f, f[1:]):
        if data[lo].imag > 0 >= data[hi].imag:
            frac = data[lo].imag / (data[lo].imag - data[hi].imag)
            return f"{lo + frac * (hi - lo):.1f} GHz (between {lo:g} and {hi:g})"
    return f"no crossing resolved up to {f[-1]:g} GHz"


def gate(g, p):
    """Worst (dL, f), (dQ, f) through 40 GHz, and the verdict."""
    grid = sorted(f for f in set(g or {}) | set(p or {}) if f <= GATE_F_GHZ)
    full = sorted(json.loads((RESULTS / "L1" / "geode_p1.json").read_text())["frequencies"]["values"])
    missing = [f for f in full if f <= GATE_F_GHZ and (f not in (g or {}) or f not in (p or {}))]
    dl, dq = [], []
    for f in grid:
        if g and p and f in g and f in p:
            (lg, qg), (lp, qp) = lq(f, g[f]), lq(f, p[f])
            dl.append((rel(lg, lp), f))
            dq.append((rel(qg, qp), f))
    if not dl or any(math.isnan(v) for v, _ in dl + dq):
        return None, None, "not evaluated (no usable common point, or a non-finite value)"
    wl, wq = max(dl), max(dq)
    if missing:  # report what was measured, but never a verdict
        n = sum(f <= GATE_F_GHZ for f in full)
        return wl, wq, f"not evaluated ({len(dl)} of {n} points through 40 GHz)"
    verdict = ("L pass" if wl[0] <= L_LIMIT else "L MISS") + ", " + ("Q pass" if wq[0] <= Q_LIMIT else "Q MISS")
    return wl, wq, verdict


def main():
    """Write results/table.csv and results/tables.md; with --check, fail instead."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        table_csv = report()
    for name, new in (("table.csv", table_csv), ("tables.md", text.getvalue())):
        path = RESULTS / name
        if "--check" in sys.argv:
            if not path.is_file() or path.read_text() != new:
                raise SystemExit(f"results/{name} is stale: rerun compare.py")
        else:
            path.write_text(new)
    print(text.getvalue(), end="")


def report():
    """Print the markdown tables; return the CSV text."""
    runs = {}
    for level in LEVELS:
        for order in (1, 2):
            for solver, fn in (("geode", geode), ("palace", palace)):
                data = fn(level, order)
                if data:
                    runs[solver, level, order] = data

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["solver", "level", "order", "f_ghz", "L_nH", "Q", "re_zd_ohm", "im_zd_ohm"])
    for (solver, level, order), data in runs.items():
        for f in sorted(data):
            L, q = lq(f, data[f])
            w.writerow([solver, level, order, f"{f:g}", f"{L:.6f}", f"{q:.4f}",
                        f"{data[f].real:.6f}", f"{data[f].imag:.6f}"])
    print("### GEODE vs Palace, same mesh and order, f <= 40 GHz\n")
    print("| Mesh | Order | Worst dL | at GHz | Worst dQ | at GHz | Verdict |\n|---|---|---|---|---|---|---|")
    for level in LEVELS:
        for order in (1, 2):
            g, p = runs.get(("geode", level, order)), runs.get(("palace", level, order))
            if not (g or p):
                continue
            wl, wq, verdict = gate(g, p)
            cell = lambda x: (f"{x[0]:.2e}", f"{x[1]:g}") if x else ("-", "-")
            print(f"| {level} | {order} | {cell(wl)[0]} | {cell(wl)[1]} | {cell(wq)[0]} | {cell(wq)[1]} | {verdict} |")

    print("\n### Finest run of each solver (different orders: not the gate)\n")
    g, p = runs.get(("geode", "L2", 1)), runs.get(("palace", "L2", 2))
    if g and p:
        print("| f [GHz] | GEODE L2 p1 L / Q | Palace L2 p2 L / Q | dL | dQ |\n|---|---|---|---|---|")
        for f in sorted(set(g) & set(p)):
            (lg, qg), (lp, qp) = lq(f, g[f]), lq(f, p[f])
            print(f"| {f:g} | {lg:.4f} / {qg:.2f} | {lp:.4f} / {qp:.2f} "
                  f"| {100 * rel(lg, lp):.2f}% | {100 * rel(qg, qp):.2f}% |")

    print("\n### L [nH] and Q at selected frequencies\n")
    picks = [1, 10, 20, 40, 60]
    print("| Solver | Mesh | p | " + " | ".join(f"L @{f}" for f in picks) + " | " + " | ".join(f"Q @{f}" for f in picks) + " | SRF |")
    print("|---" * (4 + 2 * len(picks)) + "|")
    for (solver, level, order), data in runs.items():
        ls = [f"{lq(f, data[f])[0]:.4f}" if f in data else "-" for f in picks]
        qs = [f"{lq(f, data[f])[1]:.2f}" if f in data else "-" for f in picks]
        print(f"| {solver} | {level} | {order} | " + " | ".join(ls + qs) + f" | {srf(data)} |")

    print("\n### Changes between Palace runs, worst over the common f <= 40 GHz\n")
    print("| From | To | dL | at GHz | dQ | at GHz | Points |\n|---|---|---|---|---|---|---|")
    changes(runs, "palace")
    print("\n### Changes between GEODE runs, worst over the common f <= 40 GHz\n")
    print("| From | To | dL | at GHz | dQ | at GHz | Points |\n|---|---|---|---|---|---|---|")
    changes(runs, "geode")

    print("\n### Full grid\n")
    cols = list(runs)
    print("| f [GHz] | " + " | ".join(f"{s} {l} p{o} L / Q" for s, l, o in cols) + " |")
    print("|---" * (1 + len(cols)) + "|")
    for f in sorted(set().union(*runs.values())):
        cells = ["{:.4f} / {:.2f}".format(*lq(f, runs[c][f])) if f in runs[c] else "-" for c in cols]
        print(f"| {f:g} | " + " | ".join(cells) + " |")
    return buf.getvalue()


def changes(runs, solver):
    pairs = [(("L0", 1), ("L1", 1)), (("L0", 1), ("L0", 2)), (("L0", 2), ("L1", 2)), (("L1", 1), ("L2", 1)), (("L2", 1), ("L3", 1)), (("L1", 2), ("L2", 2)),
             (("L2", 2), ("L3", 2)), (("L1", 1), ("L1", 2)), (("L2", 1), ("L2", 2)), (("L3", 1), ("L3", 2))]
    for a, b in pairs:
        x, y = runs.get((solver, *a)), runs.get((solver, *b))
        if not (x and y):
            continue
        common = [f for f in sorted(set(x) & set(y)) if f <= GATE_F_GHZ]
        if not common:
            continue
        dl = max((rel(lq(f, x[f])[0], lq(f, y[f])[0]), f) for f in common)
        dq = max((rel(lq(f, x[f])[1], lq(f, y[f])[1]), f) for f in common)
        print(f"| {a[0]} p{a[1]} | {b[0]} p{b[1]} | {100 * dl[0]:.2f}% | {dl[1]:g} | {100 * dq[0]:.2f}% | {dq[1]:g} | {len(common)} |")


if __name__ == "__main__":
    main()
