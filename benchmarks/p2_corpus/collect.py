#!/usr/bin/env python3
"""Turn a `run.py` work directory into results.json and the README table.

Usage: python3 -I collect.py WORK/out results.json [NOT_COMPLETED.json ...]

Each extra argument is the `meta.json` of an earlier failed attempt, kept in
results.json so that the lower caps tried are on record. The markdown tables
go to stdout.
"""

import json
import sys
from pathlib import Path


def load(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def status(meta, report):
    if meta["rc"] == 0 and report and report["status"] == "ok":
        return "pass"
    if report and report.get("error", {}).get("code") == "invalid_spec":
        return "rejected"
    # A kill by the memory cap or the time limit leaves no report.
    return "not completed" if report is None else "fail"


def rel_pct(a, b):
    return 100 * abs(b - a) / abs(a)


def compare(one, two):
    """What changed between two passing reports, as (text, numbers)."""
    if one.get("modes"):
        pairs = list(zip(one["modes"], two["modes"], strict=True))
        n = {
            "max_df_pct": max(
                rel_pct(a["frequency_hz"], b["frequency_hz"]) for a, b in pairs
            )
        }
        text = (
            f"f, {len(pairs)} modes: mode 0 "
            f"{pairs[0][0]['frequency_hz'] / 1e9:.4f} → "
            f"{pairs[0][1]['frequency_hz'] / 1e9:.4f} GHz; "
            f"max \\|Δf\\| {n['max_df_pct']:.2f} %"
        )
        if pairs[0][0]["q"] is not None:
            n["max_dq_pct"] = max(rel_pct(a["q"], b["q"]) for a, b in pairs)
            text += f"; max \\|ΔQ\\| {n['max_dq_pct']:.1g} %"
        return text, n
    rows = list(zip(one["results"], two["results"], strict=True))
    n = {
        "max_ds": max(
            abs(complex(*a) - complex(*b))
            for x, y in rows
            for ra, rb in zip(x["s"], y["s"])
            for a, b in zip(ra, rb)
        )
    }
    text = f"S, {len(rows)} freq.: max \\|ΔS\\| {n['max_ds']:.3g}"
    ports = [(a, b) for x, y in rows for a, b in zip(x["ports"], y["ports"])]
    if ports:
        n["max_dl_pct"] = max(rel_pct(a["l_h"], b["l_h"]) for a, b in ports)
        text += (
            f"; L at {rows[0][0]['frequency_hz'] / 1e9:g} GHz "
            f"{ports[0][0]['l_h'] * 1e9:.3f} → "
            f"{ports[0][1]['l_h'] * 1e9:.3f} nH (max {n['max_dl_pct']:.1f} %)"
        )
        # Q of a lossless (all-PEC) port is noise on R ≈ 0.
        if all(a["q"] < 1e3 for a, _ in ports):
            n["max_dq_pct"] = max(rel_pct(a["q"], b["q"]) for a, b in ports)
            text += f"; Q max {n['max_dq_pct']:.1f} %"
    eps = [
        (a["eps_eff"], b["eps_eff"])
        for x, y in rows
        for a, b in zip(x.get("wave_channels") or [], y.get("wave_channels") or [])
    ]
    if eps:
        n["max_deps_eff_pct"] = max(rel_pct(a, b) for a, b in eps)
        text += f"; ε_eff max {n['max_deps_eff_pct']:.2f} %"
    return text, n


def entry(directory):
    meta, report = load(directory / "meta.json"), load(directory / "report.json")
    check = load(directory / "check.json")
    out = {
        k: meta[k]
        for k in ("rc", "wall_s", "mem_cap_gib", "load_start", "host", "threads")
    }
    out["status"] = status(meta, report)
    out["peak_gb"] = round(meta["rss_kib"] * 1024 / 1e9, 3) if meta["rss_kib"] else None
    if report and report.get("geode_version"):
        out["binary"] = f"{report['geode_version']} ({report['git_sha']})"
    if out["status"] == "rejected":
        out["message"] = report["error"]["message"]
    r = (check or {}).get("resources")
    if r:
        out["predicted_peak_gb"] = round(r["peak_memory_gb"], 3)
        out["predicted_wall_s"] = round(r["wall_time_s"], 1)
        oc = r.get("order_comparison")
        if oc:
            out["n_interior_dofs"] = oc["n_interior_p2"]
            out["fits_direct_lu"] = oc["fits_direct_lu"]
    return out, meta, report


def num(x):
    if x is None:
        return "—"
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def main():
    root, dest, *earlier = map(Path, sys.argv[1:])
    examples = {}
    for directory in sorted(root.iterdir()):
        out, meta, report = entry(directory)
        e = examples.setdefault(meta["spec"], {"reports": {}})
        e[f"p{meta['order']}"] = out
        e["reports"][meta["order"]] = report
    for e in examples.values():
        reports = e.pop("reports")
        if e["p1"]["status"] == e["p2"]["status"] == "pass":
            e["change_text"], e["change"] = compare(reports[1], reports[2])
    data = {"examples": examples, "earlier_attempts": [load(p) for p in earlier]}
    dest.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")

    reasons = []
    print(
        "| Example | p=1 | p=2 | Result, p=1 → p=2 | time s, p1 / p2 "
        "| peak GB, p1 / p2 |\n|---|---|---|---|---|---|"
    )
    for name, e in examples.items():
        a, b = e["p1"], e["p2"]
        second = b["status"]
        if second == "rejected":
            reason = b["message"].removeprefix("invalid problem spec: ")
            if reason not in reasons:
                reasons.append(reason)
            second = f"rejected (R{reasons.index(reason) + 1})"
        done = b["status"] == "pass"
        print(
            f"| `{name}` | {a['status']} | {second} "
            f"| {e.get('change_text', '—')} "
            f"| {num(a['wall_s'])} / {num(b['wall_s']) if done else '—'} "
            f"| {num(a['peak_gb'])} / {num(b['peak_gb']) if done else '—'} |"
        )
    print()
    for i, reason in enumerate(reasons, 1):
        print(f"- **R{i}**: {reason}")
    print(
        "\n| Example (p=2) | interior DOF | `fits_direct_lu` "
        "| peak GB, predicted / measured | ratio "
        "| wall s, predicted / measured | ratio |\n|---|---|---|---|---|---|---|"
    )
    for name, e in examples.items():
        b = e["p2"]
        if b["status"] == "rejected":
            continue
        done = b["status"] == "pass"
        gb = num(b["peak_gb"]) if done else "not completed"
        wall = num(b["wall_s"]) if done else "not completed"
        print(
            f"| `{name}` | {b['n_interior_dofs']} "
            f"| {str(b['fits_direct_lu']).lower()} "
            f"| {num(b['predicted_peak_gb'])} / {gb} "
            f"| {num(b['predicted_peak_gb'] / b['peak_gb']) + '×' if done else '—'} "
            f"| {num(b['predicted_wall_s'])} / {wall} "
            f"| {num(b['predicted_wall_s'] / b['wall_s']) + '×' if done else '—'} |"
        )


if __name__ == "__main__":
    main()
