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
"Unavailable samples", and leaves the verdict it touches unevaluated. So is a
sample whose recorded mesh or order is not that of its directory, and a
frequency with more than one attempt.
"""
import cmath
import contextlib
import csv
import fcntl
import io
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python3 -I`
import bench  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
Z_REF = 50.0
GATE_F_GHZ = 40.0
LIMITS = (("L", 0.02), ("Q", 0.05))
REFINEMENT_MINIMUM_GHZ = (1, 10, 20, 40)
RESIDUAL_LIMIT = 1e-6
LEVELS = tuple(bench.LEVELS)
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


def gmres_outcomes(log):
    """Collect driven solve outcomes by frequency and source port, excluding PCG."""
    outcomes = {}
    excitation = frequency = None
    for line in log.splitlines():
        sweep = re.match(r"Sweeping excitation index (\d+)", line)
        step = re.match(r"It \d+/\d+: ω/2π = (\S+) GHz", line)
        if sweep:
            excitation = int(sweep[1])
            frequency = None
        elif step:
            frequency = float(step[1])
        elif line.startswith("GMRES solver ") and frequency is not None:
            outcomes[frequency, excitation] = line.startswith("GMRES solver converged")
    return outcomes


def full_grid():
    """The declared frequency grid [GHz]."""
    return json.loads((RESULTS / "L1" / "geode_p1.json").read_text())["frequencies"]["values"]


def mesh_info(level):
    return json.loads((RESULTS / level / "mesh_info.json").read_text())


def palace_mismatch(level, order, log):
    """Why the log does not show a solve of this level and order, or None.

    The log records the tet count and the order. It records the mesh hash only
    for runs made since run.py began writing it; that is checked when present.
    """
    info = mesh_info(level)
    tets = re.findall(r"^ elements +\d+ +\d+ +\d+ +(\d+) *$", log, re.M)
    if {int(n) for n in tets} != {info["n_tets"]}:
        return f"log does not show the {level} mesh ({info['n_tets']} tets)"
    if set(re.findall(r"ND \(p = (\d+)\):", log)) != {str(order)}:
        return f"log does not show an order-{order} solve"
    if set(re.findall(r"^mesh_sha256=(\S+)", log, re.M)) - {info["mesh_sha256"]["mesh22.msh"]}:
        return f"mesh hash in the log is not {level}'s"
    return None


def s_from_row(head, row):
    """The S-matrix of one port-S.csv row; raises if incomplete or non-finite."""
    if len(row) != len(head):
        raise ValueError("wrong number of fields")
    v = dict(zip(head, (float(x) for x in row)))
    if not all(map(math.isfinite, v.values())):
        raise ValueError("non-finite field")
    return {
        (i, j): 10 ** (v[f"|S[{i + 1}][{j + 1}]| (dB)"] / 20)
        * cmath.exp(1j * math.radians(v[f"arg(S[{i + 1}][{j + 1}]) (deg.)"]))
        for i in range(2)
        for j in range(2)
    }


def palace(level, order):
    """({f_GHz: Zd}, {f_GHz: why unavailable}); both empty when never run."""
    d = RESULTS / level / f"palace_p{order}"
    if not d.is_dir():
        return {}, {}
    # The log, CSV and config must come from one attempt: a retry cannot
    # publish while they are being read.
    with bench.publication_lock(d, fcntl.LOCK_SH):
        # A config or port output without its log is still an attempt.
        outputs = ("palace.log", "config.json", "port-S.csv", "port-V.csv", "port-I.csv")
        if not any((d / name).is_file() for name in outputs):
            return {}, {}
        log = (d / "palace.log").read_text() if (d / "palace.log").is_file() else None
        rows = []
        if (d / "port-S.csv").is_file():
            rows = list(csv.reader((d / "port-S.csv").read_text().splitlines()))
        config = d / "config.json"
        if not config.is_file():  # no archived copy: the level's full-grid input
            config = RESULTS / level / f"palace_p{order}.json"
        config_text = config.read_text() if config.is_file() else None
    if config_text is None:  # nothing records the request: assume the full grid
        requested = [float(f) for f in full_grid()]
    else:
        samples = json.loads(config_text)["Solver"]["Driven"]["Samples"]
        requested = [float(f) for sample in samples for f in sample["Freq"]]
    if log is None:
        why = "Palace run has outputs but no palace.log"
    elif "exit=0 " not in log:
        why = "Palace run failed or did not finish"
    else:
        why = palace_mismatch(level, order, log)
    if why:
        return {f: UNDEFINED for f in requested}, {f: why for f in requested}
    outcomes = gmres_outcomes(log)
    out, bad = {}, {}
    head = [h.strip() for h in rows[0]] if rows else []
    for row in rows[1:]:
        try:
            f = float(row[head.index("f (GHz)")])
        except (ValueError, IndexError):
            continue  # no frequency to file it under; reported as "no row"
        if f in out:
            out[f], bad[f] = UNDEFINED, "more than one row in port-S.csv"
            continue
        try:
            out[f] = differential(s_from_row(head, row))
        except (ValueError, KeyError, ArithmeticError):
            out[f], bad[f] = UNDEFINED, "incomplete or invalid row in port-S.csv"
    for f in sorted(set(requested) | out.keys()):
        for port in (1, 2):
            converged = outcomes.get((f, port))
            if not converged:
                reason = "missing GMRES outcome" if converged is None else "GMRES did not converge"
                out[f], bad[f] = UNDEFINED, f"{reason} for excitation {port}"
                break
        if f not in out:
            out[f], bad[f] = UNDEFINED, "no row in port-S.csv"
    return out, bad


def geode_samples(path, level, order):
    """[(f_GHz, Zd, why unavailable or None)] from one report."""
    report = json.loads(path.read_text())
    if report.get("status") != "ok":
        f = round(report["frequency_hz"] / 1e9, 6)
        return [(f, UNDEFINED, f"{path.name}: status {report.get('status')!r}, exit {report.get('exit')}")]
    info, mesh = mesh_info(level), report.get("mesh", {})
    mismatch = None
    if mesh.get("sha256") != info["mesh_sha256"]["mesh.msh"]:
        mismatch = f"mesh hash is not {level}'s"
    elif mesh.get("element_order") != order:
        mismatch = f"element order {mesh.get('element_order')}, expected {order}"
    samples = []
    for r in report["results"]:
        f = round(r["frequency_hz"] / 1e9, 6)
        residual = r["residual_rel"]
        coefficients = {(i, j): r["s"][i][j] for i in range(2) for j in range(2)}
        why = mismatch
        if why is None and (residual is None or not residual <= RESIDUAL_LIMIT):
            why = f"residual {residual}"
        if why is None and any(x is None or not math.isfinite(x) for pair in coefficients.values() for x in pair):
            why = "non-finite S coefficient"
        if why:
            samples.append((f, UNDEFINED, f"{path.name}: {why}"))
        else:
            samples.append((f, differential({k: complex(*v) for k, v in coefficients.items()}), None))
    return samples


def geode(level, order):
    """As palace(), from the per-frequency reports."""
    out, bad, sources = {}, {}, {}
    for path in sorted((RESULTS / level / f"geode_p{order}").glob("*.json")):
        try:
            samples = geode_samples(path, level, order)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            named = re.search(r"f(\d+(?:\.\d+)?)\.json$", path.name)
            if not named:
                raise SystemExit(f"{path}: unreadable report with no frequency in its name")
            samples = [(float(named[1]), UNDEFINED, f"{path.name}: unreadable report")]
        for f, zd, why in samples:
            sources.setdefault(f, []).append(path.name)
            out[f] = zd
            if why:
                bad[f] = why
    # Nothing says which of two attempts is current, so neither is used.
    for f, names in sources.items():
        if len(names) > 1:
            out[f], bad[f] = UNDEFINED, f"conflicting attempts: {', '.join(names)}"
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


def discrepancies(candidate, reference):
    """{f_GHz: (relative L difference, relative Q difference)} through the gate."""
    common = sorted(f for f in candidate.keys() & reference.keys() if f <= GATE_F_GHZ)
    return {f: tuple(rel(a, b) for a, b in zip(lq(f, candidate[f]), lq(f, reference[f]))) for f in common}


def gate(g, p):
    """Worst (dL, f), (dQ, f), verdict, and all measured misses through the gate."""
    g, p = g or {}, p or {}
    full = [f for f in sorted(full_grid()) if f <= GATE_F_GHZ]
    diffs = discrepancies(g, p)
    missing = [f for f in full if f not in diffs]
    worst, verdicts, misses = [], [], []
    for k, (name, limit) in enumerate(LIMITS):
        finite = [(pair[k], f) for f, pair in diffs.items() if math.isfinite(pair[k])]
        undefined = [f for f, pair in diffs.items() if not math.isfinite(pair[k])]
        worst.append(max(finite) if finite else None)  # what was measured
        misses.extend((name, f, value, limit) for value, f in finite if value > limit)
        incomplete = []
        if undefined:
            incomplete.append(f"undefined at {', '.join(f'{f:g}' for f in undefined)} GHz")
        if not diffs:
            incomplete.append("no common point")
        elif missing:
            incomplete.append(f"{len(full) - len(missing)} of {len(full)} grid points through 40 GHz")
            incomplete.append(f"missing at {', '.join(f'{f:g}' for f in missing)} GHz")
        if incomplete:
            verdicts.append(f"{name} not evaluated ({', '.join(incomplete)})")
        else:
            verdicts.append(f"{name} {'pass' if worst[k][0] <= limit else 'MISS'}")
    return worst[0], worst[1], ", ".join(verdicts), misses


def refinement_blocker(runs, previous, level, order):
    """Why Palace's refinement from `previous` to `level` does not support a decision, or None."""
    coarse = runs.get(("palace", previous, order), {})
    fine = runs.get(("palace", level, order), {})
    refinement = discrepancies(coarse, fine)
    missing = [f for f in REFINEMENT_MINIMUM_GHZ if f not in refinement]
    if missing:
        return (f"incomplete Palace refinement from {previous} to {level} p={order} "
                f"at {', '.join(f'{f:g}' for f in missing)} GHz")
    undefined = [f for f, pair in refinement.items() if not all(map(math.isfinite, pair))]
    if undefined:
        return (f"undefined Palace refinement from {previous} to {level} p={order} "
                f"at {', '.join(f'{f:g}' for f in undefined)} GHz")
    for k, (name, limit) in enumerate(LIMITS):
        change, f = max((pair[k], f) for f, pair in refinement.items())
        if change > limit:
            return (f"Palace {name} moves {100 * change:.2f}% from {previous} to {level} p={order} "
                    f"at {f:g} GHz, over the {100 * limit:g}% limit")
    return None


def tapeout_gate(runs):
    """The tapeout decision needs GEODE at the discretisation Palace was refined to."""
    # L1 to L2 at p=2 is the declared minimum: a partial archive must never
    # promote a coarser run to the reference. Any finer p=2 run by either solver,
    # successful or not, must hold up as well before a pass is issued.
    order = 2
    ranked = list(bench.LEVELS)
    finer = [m for m in ranked[ranked.index("L2") + 1:]
             if runs.get(("geode", m, order)) or runs.get(("palace", m, order))]
    previous = "L1"
    for level in ["L2", *finer]:
        why = refinement_blocker(runs, previous, level, order)
        if why:
            return f"not evaluated ({why})"
        g = runs.get(("geode", level, order))
        if not g:
            return f"not evaluated (no GEODE result at {level} p={order}, Palace's finest run)"
        verdict = gate(g, runs["palace", level, order])[2]
        if verdict != "L pass, Q pass":
            break
        previous = level
    return f"at {level} p={order}: {verdict}"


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
    misses = []
    for level in LEVELS:
        for order in (1, 2):
            g, p = runs.get(("geode", level, order)), runs.get(("palace", level, order))
            if not (g or p):
                continue
            wl, wq, verdict, measured = gate(g, p)
            misses.extend((level, order, *miss) for miss in measured)
            cell = lambda x: (f"{x[0]:.2e}", f"{x[1]:g}") if x else ("-", "-")
            print(f"| {level} | {order} | {cell(wl)[0]} | {cell(wl)[1]} | {cell(wq)[0]} | {cell(wq)[1]} | {verdict} |")
    if misses:
        print("\n### Measured same-order threshold misses through 40 GHz\n")
        print("| Mesh | Order | Quantity | f [GHz] | Relative difference | Limit |\n|---|---|---|---|---|---|")
        for level, order, name, f, value, limit in misses:
            print(f"| {level} | {order} | {name} | {f:g} | {100 * value:.6g}% | {100 * limit:g}% |")

    finest_table(runs)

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


def finest_usable(runs, solver):
    """{f_GHz: (level, order)}: the finest run of `solver` with a defined sample at f."""
    keys = sorted((k for k in runs if k[0] == solver), key=lambda k: (LEVELS.index(k[1]), k[2]))
    return {f: (level, order) for _, level, order in keys
            for f, zd in runs[solver, level, order].items() if cmath.isfinite(zd)}


def finest_table(runs):
    """Compare the finest usable sample of each solver, frequency by frequency.

    A failed or partial finer run must not hide what coarser runs measured. It
    stays listed under "Unavailable samples" and in the tapeout decision.
    """
    g, p = finest_usable(runs, "geode"), finest_usable(runs, "palace")
    # Rows: the refinement frequencies, plus whatever the finest two runs share.
    finest = [max(x.values(), key=lambda k: (LEVELS.index(k[0]), k[1]), default=None) for x in (g, p)]
    shared = {f for f in g.keys() & p.keys() if [g[f], p[f]] == finest}
    rows = sorted((shared | set(REFINEMENT_MINIMUM_GHZ)) & g.keys() & p.keys())
    note = "different orders: not the gate" if any(g[f][1] != p[f][1] for f in rows) else "not the gate"
    print(f"\n### Finest usable sample of each solver ({note})\n")
    print("| f [GHz] | GEODE run | GEODE L / Q | Palace run | Palace L / Q | dL | dQ |\n|---|---|---|---|---|---|---|")
    for f in rows:
        (gl, go), (pl, po) = g[f], p[f]
        (lg, qg), (lp, qp) = lq(f, runs["geode", gl, go][f]), lq(f, runs["palace", pl, po][f])
        print(f"| {f:g} | {gl} p{go} | {lg:.4f} / {qg:.2f} | {pl} p{po} | {lp:.4f} / {qp:.2f} "
              f"| {100 * rel(lg, lp):.2f}% | {100 * rel(qg, qp):.2f}% |")


def changes(runs, solver):
    ranked = list(bench.LEVELS)
    pairs = [(("L0", 1), ("L1", 1)), (("L0", 1), ("L0", 2)), (("L0", 2), ("L1", 2))]
    pairs += [((a, o), (b, o)) for o in (1, 2) for a, b in zip(ranked[1:], ranked[2:])]
    pairs += [((level, 1), (level, 2)) for level in ranked[1:]]
    for a, b in pairs:
        x, y = runs.get((solver, *a)), runs.get((solver, *b))
        if not (x and y):
            continue
        diffs = discrepancies(x, y)
        if not diffs:
            continue
        cells = []
        for k in range(2):
            worst = max(((pair[k], f) for f, pair in diffs.items() if math.isfinite(pair[k])), default=None)
            cells += [f"{100 * worst[0]:.2f}%", f"{worst[1]:g}"] if worst else ["-", "-"]
        points = sum(all(map(math.isfinite, pair)) for pair in diffs.values())
        print(f"| {a[0]} p{a[1]} | {b[0]} p{b[1]} | " + " | ".join(cells) + f" | {points} |")


if __name__ == "__main__":
    main()
