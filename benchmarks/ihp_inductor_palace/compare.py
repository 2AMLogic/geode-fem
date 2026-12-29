#!/usr/bin/env python3
"""Regenerate every table of the IHP inductor benchmark from `results/`.

    compare.py            # print the tables; write results/{table.csv,tables.md}
    compare.py --check    # fail, writing nothing, if either file is stale

One extraction for both solvers: each solver's 2x2 S-matrix (50 ohm) gives
Z = 50 (I + S)(I - S)^-1, then the differential impedance between the two
ports, Zd = Z11 - Z12 - Z21 + Z22 (center tap floating, reference plane at
the port faces, no de-embedding), L = Im Zd / (2 pi f), Q = Im Zd / Re Zd.
Standard library only.

A failed, unconverged or undefined sample is kept as NaN, listed under
"Unavailable samples", and leaves the verdict it touches unevaluated.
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
UNDEFINED = complex(math.nan, math.nan)


def differential(s):
    """Zd from a 2x2 S-matrix {(i, j): complex}; UNDEFINED if I - S is singular."""
    a, b, c, d = 1 - s[0, 0], -s[0, 1], -s[1, 0], 1 - s[1, 1]
    det = a * d - b * c
    if det == 0 or not cmath.isfinite(det):
        return UNDEFINED
    inv = {(0, 0): d / det, (0, 1): -b / det, (1, 0): -c / det, (1, 1): a / det}
    z = {
        (i, j): Z_REF * sum(((i == k) + s[i, k]) * inv[k, j] for k in range(2))
        for i in range(2)
        for j in range(2)
    }
    return z[0, 0] - z[0, 1] - z[1, 0] + z[1, 1]


def palace(level, order):
    """({f_GHz: Zd}, {f_GHz: why unavailable}); both empty when never run."""
    d = RESULTS / level / f"palace_p{order}"
    if not (d / "palace.log").is_file():
        return {}, {}
    log = (d / "palace.log").read_text()
    rows = []
    if (d / "port-S.csv").is_file():
        rows = list(csv.reader((d / "port-S.csv").read_text().splitlines()))
    n = max(len(rows) - 1, 0)
    config = d / "config.json"
    if not config.is_file():  # no archived copy: the level's full-grid input
        config = RESULTS / level / f"palace_p{order}.json"
    samples = json.loads(config.read_text())["Solver"]["Driven"]["Samples"]
    requested = [float(f) for sample in samples for f in sample["Freq"]]
    # Only the driven solve (GMRES) gates. Palace's post-solve error estimator
    # (PCG, unused here) is cut short by model.py and may report otherwise.
    if "exit=0 " not in log:
        why = "Palace run failed or did not finish"
    elif "GMRES solver did NOT converge" in log or log.count("GMRES solver converged") < 2 * n:
        why = "unconverged Palace run"
    else:
        why = None
    if why:
        return {f: UNDEFINED for f in requested}, {f: why for f in requested}
    out, bad = {}, {}
    head = [h.strip() for h in rows[0]] if rows else []
    for row in rows[1:]:
        v = dict(zip(head, (float(x) for x in row)))
        s = {
            (i, j): 10 ** (v[f"|S[{i + 1}][{j + 1}]| (dB)"] / 20)
            * cmath.exp(1j * math.radians(v[f"arg(S[{i + 1}][{j + 1}]) (deg.)"]))
            for i in range(2)
            for j in range(2)
        }
        out[v["f (GHz)"]] = differential(s)
    for f in requested:
        if f not in out:
            out[f], bad[f] = UNDEFINED, "no row in port-S.csv"
    return out, bad


def geode(level, order):
    """As palace(), from the per-frequency reports."""
    out, bad = {}, {}
    for path in sorted((RESULTS / level / f"geode_p{order}").glob("*.json")):
        report = json.loads(path.read_text())
        if report.get("status") != "ok":
            f = round(report["frequency_hz"] / 1e9, 6)
            bad[f] = f"{path.name}: status {report.get('status')!r}, exit {report.get('exit')}"
            continue
        for r in report["results"]:
            f = round(r["frequency_hz"] / 1e9, 6)
            residual = r["residual_rel"]
            if residual is None or not residual <= RESIDUAL_LIMIT:
                bad[f] = f"{path.name}: residual {residual}"
                continue
            s = {(i, j): complex(*r["s"][i][j]) for i in range(2) for j in range(2)}
            out[f] = differential(s)
    # A failed attempt wins over another report at the same frequency.
    out.update({f: UNDEFINED for f in bad})
    return out, bad


def lq(f_ghz, zd):
    """(L [nH], Q); NaN for whichever quantity is undefined."""
    if not cmath.isfinite(zd):
        return math.nan, math.nan
    q = zd.imag / zd.real if zd.real else math.nan
    return zd.imag / (2 * math.pi * f_ghz * 1e9) * 1e9, q


def rel(a, ref):
    if not (math.isfinite(a) and math.isfinite(ref)) or ref == 0:
        return math.nan
    return abs(a - ref) / abs(ref)


def srf(data):
    f = sorted(x for x in data if cmath.isfinite(data[x]))
    if not f:
        return "no usable sample"
    for lo, hi in zip(f, f[1:]):
        if data[lo].imag > 0 >= data[hi].imag:
            frac = data[lo].imag / (data[lo].imag - data[hi].imag)
            return f"{lo + frac * (hi - lo):.1f} GHz (between {lo:g} and {hi:g})"
    return f"no crossing resolved up to {f[-1]:g} GHz"


def gate(g, p):
    """Worst (dL, f), (dQ, f) through 40 GHz, and the verdict."""
    g, p = g or {}, p or {}
    full = sorted(json.loads((RESULTS / "L1" / "geode_p1.json").read_text())["frequencies"]["values"])
    full = [f for f in full if f <= GATE_F_GHZ]
    missing = [f for f in full if f not in g or f not in p]
    common = sorted(f for f in set(g) & set(p) if f <= GATE_F_GHZ)
    worst, verdicts = [], []
    for k, (name, limit) in enumerate((("L", L_LIMIT), ("Q", Q_LIMIT))):
        diffs = [(rel(lq(f, g[f])[k], lq(f, p[f])[k]), f) for f in common]
        finite = [d for d in diffs if math.isfinite(d[0])]
        undefined = [f for v, f in diffs if not math.isfinite(v)]
        worst.append(max(finite) if finite else None)  # what was measured
        if undefined:
            verdicts.append(f"{name} not evaluated (undefined at {', '.join(f'{f:g}' for f in undefined)} GHz)")
        elif not finite:
            verdicts.append(f"{name} not evaluated (no common point)")
        elif missing:
            verdicts.append(f"{name} not evaluated ({len(finite)} of {len(full)} points through 40 GHz)")
        else:
            verdicts.append(f"{name} {'pass' if worst[k][0] <= limit else 'MISS'}")
    return worst[0], worst[1], ", ".join(verdicts)


def tapeout_gate(runs):
    """The tapeout decision needs GEODE at the discretisation Palace was refined to."""
    order, level = max(((o, l) for s, l, o in runs if s == "palace"), default=(None, None))
    if order is None:
        return "not evaluated (no Palace run)"
    g = runs.get(("geode", level, order))
    if not g:
        return f"not evaluated (no GEODE result at {level} p={order}, Palace's finest run)"
    return f"at {level} p={order}: {gate(g, runs['palace', level, order])[2]}"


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
    runs, unavailable = {}, []
    for level in LEVELS:
        for order in (1, 2):
            for solver, fn in (("geode", geode), ("palace", palace)):
                data, bad = fn(level, order)
                unavailable += [(solver, level, order, f, why) for f, why in sorted(bad.items())]
                for f in sorted(data):
                    if f not in bad and any(math.isnan(x) for x in lq(f, data[f])):
                        unavailable.append((solver, level, order, f, "undefined L or Q (singular I - S or zero Re Zd)"))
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
    print(f"### Phase 2 tapeout gate: {tapeout_gate(runs)}\n")
    print("The same-order verdicts below compare the two solvers on one discretisation. "
          "They do not show that L or Q is converged.\n")
    if unavailable:
        print("### Unavailable samples\n")
        print("| Solver | Mesh | p | f [GHz] | Reason |\n|---|---|---|---|---|")
        for solver, level, order, f, why in unavailable:
            print(f"| {solver} | {level} | {order} | {f:g} | {why} |")
        print()
    print("### GEODE vs Palace, same mesh and order, f <= 40 GHz\n")
    print("| Mesh | Order | Worst dL | at GHz | Worst dQ | at GHz | Same-order verdict |\n|---|---|---|---|---|---|---|")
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
        cells = []
        for k in range(2):
            diffs = [(rel(lq(f, x[f])[k], lq(f, y[f])[k]), f) for f in common]
            finite = [d for d in diffs if math.isfinite(d[0])]
            cells += [f"{100 * max(finite)[0]:.2f}%", f"{max(finite)[1]:g}"] if finite else ["-", "-"]
        points = sum(all(map(math.isfinite, lq(f, x[f]) + lq(f, y[f]))) for f in common)
        print(f"| {a[0]} p{a[1]} | {b[0]} p{b[1]} | " + " | ".join(cells) + f" | {points} |")


if __name__ == "__main__":
    main()
