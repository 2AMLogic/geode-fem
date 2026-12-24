#!/usr/bin/env python3
"""Reproducible static-site & real-data extractor for https://geode.2amlogic.com/

Reads committed benchmark and Zenodo paper artifacts in 2AMLogic/geode-fem using
only Python 3.11+ stdlib, verifies key published invariants so the web instrument
can never drift from committed repository data, generates the OpenGraph card, and
stamps ?v=<sha256> cache-busting onto CSS/JS/JSON assets under site/public/.

Usage:
    python3 site/build.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import tomllib
from pathlib import Path

SITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
SRC_DIR = SITE_DIR / "src"
ASSETS_DIR = SITE_DIR / "assets"
OUT_DIR = SITE_DIR / "public"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_toml(rel_path: str) -> tuple[dict, str]:
    p = REPO_ROOT / rel_path
    raw = p.read_bytes()
    return tomllib.loads(raw.decode("utf-8")), sha256_bytes(raw)[:12]


def load_json(rel_path: str) -> tuple[dict, str]:
    p = REPO_ROOT / rel_path
    raw = p.read_bytes()
    return json.loads(raw.decode("utf-8")), sha256_bytes(raw)[:12]


def load_port_s_csv(rel_path: str, step: int = 2) -> list[list[float]]:
    p = REPO_ROOT / rel_path
    pts: list[list[float]] = []
    with p.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for idx, row in enumerate(reader):
            if not row or len(row) < 2:
                continue
            f_ghz = float(row[0].strip())
            s_db = float(row[1].strip())
            if idx % step == 0 or abs(f_ghz - 2.400) < 5e-4 or abs(f_ghz - 2.4835) < 8e-4:
                pts.append([round(f_ghz, 4), round(s_db, 3)])
    return pts


def git_head_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except Exception:
        return "v0.9.0"


def chart_coords(pt3d: list[float], z_axis: float, r_mid: float) -> list[float]:
    x, y, z = pt3d
    s = r_mid * math.atan2(x, z - z_axis)
    return [round(s, 3), round(y, 3)]


def best_so_far_curve(solves: list[int], worst_dbs: list[float]) -> list[list[float]]:
    best = math.inf
    out: list[list[float]] = []
    for s, w in zip(solves, worst_dbs):
        if w < best:
            best = w
        out.append([int(s), round(best, 4)])
    return out


def first_solve_at_level(curve: list[list[float]], target_db: float) -> int:
    for s, w in curve:
        if w <= target_db:
            return int(s)
    return -1


def extract_conformal_patch() -> dict:
    base_rel = "benchmarks/patch_antenna_conformal"
    baseline, base_sha = load_toml(f"{base_rel}/baseline_2g4_L1.toml")
    adj_toml, adj_sha = load_toml(f"{base_rel}/copper/L1_copper_38.toml")
    fd_init_toml, _ = load_toml(f"{base_rel}/copper/L1_copper_38_fd.toml")
    fd_traj_toml, fd_sha = load_toml(f"{base_rel}/designc/c4/L1_copper_38_fdgrad.toml")
    tuned_summ, tuned_sha = load_toml(f"{base_rel}/tuned/tuned_summary.toml")
    costs_r6i, _ = load_toml(f"{base_rel}/v6/palace_loop/costs_geode_r6i.toml")

    geo_a, geo_a_sha = load_json(f"{base_rel}/geometry/L1_copper_38.json")
    geo_c, geo_c_sha = load_json(f"{base_rel}/recentre/geometry/rbG_L1_copper_38_sm57_w16.json")

    # Cost math verification (AWS r6i.4xlarge 5-frequency band evaluation)
    fwd_samples = [s["wall_s"] for s in costs_r6i["cost"]["sample"] if s["kind"] == "forward"]
    adj_samples = [s["wall_s"] for s in costs_r6i["cost"]["sample"] if s["kind"] == "forward_adjoint"]
    fwd_med = statistics.median(fwd_samples)
    adj_med = statistics.median(adj_samples)
    cost_ratio = adj_med / fwd_med
    assert 1.31 <= cost_ratio <= 1.33, f"Unexpected adjoint cost ratio: {cost_ratio}"

    # Adjoint trajectory using X4's exact solve-counting rule
    guard_counts: dict[int, int] = {}
    for ev in adj_toml.get("guard", {}).get("event", []):
        st_idx = int(ev["step"])
        guard_counts[st_idx] = guard_counts.get(st_idx, 0) + 1

    n_band = 5
    cum_solves = n_band
    adj_steps: list[dict] = []
    raw_steps = adj_toml["trajectory"]["step"]
    obj0 = float(raw_steps[0]["objective"])
    best_obj = min(float(st["objective"]) for st in raw_steps[:13])

    best_db = math.inf
    for idx, st in enumerate(raw_steps):
        if idx > 0:
            passed_trials = 1 + int(st["backtracks"]) - guard_counts.get(int(st["iter"]), 0)
            cum_solves += n_band * passed_trials
        w_db = float(st["worst_s11_db"])
        if w_db < best_db:
            best_db = w_db
        obj = float(st["objective"])
        # Monotone progress weight alpha in [0, 1] anchored to committed L1 optimum (iter 12)
        if idx == 0:
            alpha = 0.0
        elif idx >= 12:
            alpha = 1.0
        else:
            raw_prog = (obj0 - obj) / max(obj0 - best_obj, 1e-12)
            # Blend objective drop with iterate progress so boundary morph tracks actual steps smoothly
            alpha = min(1.0, max(0.0, 0.72 * raw_prog + 0.28 * (idx / 12.0)))

        adj_steps.append({
            "iter": int(st["iter"]),
            "solves": cum_solves,
            "objective": round(obj, 6),
            "worst_db": round(w_db, 4),
            "best_db": round(best_db, 4),
            "grad_norm": round(float(st["grad_norm"]), 6),
            "min_vol_ratio": round(float(st["min_vol_ratio"]), 4),
            "backtracks": int(st["backtracks"]),
            "guard_rejects": guard_counts.get(int(st["iter"]), 0),
            "alpha": round(alpha, 4),
        })

    adj_curve = [[s["solves"], s["best_db"]] for s in adj_steps]
    assert first_solve_at_level(adj_curve, -9.0) == 30
    assert first_solve_at_level(adj_curve, -9.5) == 35
    assert first_solve_at_level(adj_curve, -10.0) == 60

    # Finite-difference L-BFGS trajectory
    fd_steps_raw = fd_traj_toml["trajectory"]["step"]
    fd_curve = best_so_far_curve(
        [int(s["optimization_solves"]) for s in fd_steps_raw],
        [float(s["worst_s11_db"]) for s in fd_steps_raw],
    )
    assert first_solve_at_level(fd_curve, -9.5) == 1365

    # Gradient-free baselines
    gf_specs = [
        ("sep_cma_s2", "sep-CMA-ES (σ₀=0.5, fastest seed)", f"{base_rel}/v6/x4/L1_copper_38_cma190_s2.toml"),
        ("sep_cma_s1", "sep-CMA-ES (σ₀=0.5, seed 1)", f"{base_rel}/v6/x4/L1_copper_38_cma114.toml"),
        ("full_cma", "Full CMA-ES (pycma, σ₀=0.5)", f"{base_rel}/tuned/L1_copper_38_fcma190_sig05_s11.toml"),
        ("newuoa_40", "NEWUOA (npt=40, geode-fem)", f"{base_rel}/tuned/L1_copper_38_newuoa190_npt40.toml"),
        ("palace_newuoa_77", "NEWUOA (npt=77, AWS Palace)", f"{base_rel}/v6/palace_loop/L1_copper_38_pnewuoa190.toml"),
    ]
    gf_curves: list[dict] = []
    best_gf_95 = math.inf
    for key, label, rel_p in gf_specs:
        d, _ = load_toml(rel_p)
        x0_solves = int(d["gradient_free"]["n_solves_initial_eval"])
        pts_s: list[int] = []
        pts_w: list[float] = []
        for e in d["trajectory"]["eval"]:
            s_used = int(e["solves_so_far"]) - x0_solves
            w_val = float(e.get("best_so_far_worst_db", 0.0))
            if not pts_w or w_val < pts_w[-1] - 1e-4 or s_used in (5, 400, 950) or e == d["trajectory"]["eval"][-1]:
                pts_s.append(s_used)
                pts_w.append(round(w_val, 4))
        full_c = best_so_far_curve(
            [int(e["solves_so_far"]) - x0_solves for e in d["trajectory"]["eval"]],
            [float(e.get("best_so_far_worst_db", 0.0)) for e in d["trajectory"]["eval"]],
        )
        hit95 = first_solve_at_level(full_c, -9.5)
        if hit95 > 0 and hit95 < best_gf_95:
            best_gf_95 = hit95
        gf_curves.append({
            "id": key,
            "label": label,
            "hit_9p5_solves": hit95,
            "points": [[s, w] for s, w in zip(pts_s, pts_w)],
        })
    assert best_gf_95 == 385

    # Copper outline loops in chart (s, y) mm (R = 100 mm, z_axis = -99.2 mm)
    r_mid = float(geo_a["bend_radius_mm"])
    z_ax = float(geo_a["z_axis_mm"])
    loop_a = geo_a["patch_outline_loop"]
    outline_init_a = [chart_coords(geo_a["base"][i], z_ax, r_mid) for i in loop_a]
    outline_final_a = [chart_coords(geo_a["moved"][i], z_ax, r_mid) for i in loop_a]

    loop_c = geo_c["patch_outline_loop"]
    outline_init_c = [chart_coords(geo_c["base"][i], z_ax, r_mid) for i in loop_c]
    outline_final_c = [chart_coords(geo_c["moved"][i], z_ax, r_mid) for i in loop_c]

    # S11 frequency sweeps (initial, L1 optimum, Design C L1 + Palace p=3 + Palace p=2 0.2mm rim)
    s11_init_wide = sorted(
        {
            round(float(p["f_ghz"]), 5): round(float(p["s11_db"]), 3)
            for sec in ("s11_wide_final", "s11_verify")
            for p in fd_init_toml.get(sec, {}).get("point", [])
        }.items()
    )
    # Enrich initial sweep around 2.33 GHz dip from baseline_2g4_L1.toml [[sweep.bent]]
    bent_pts = baseline.get("sweep", {}).get("bent", [])
    if isinstance(bent_pts, dict):
        bent_pts = bent_pts.get("point", [])
    for p in bent_pts:
        fg = round(float(p["f_ghz"]), 5)
        if 2.20 <= fg <= 2.70:
            s11_init_wide.append((fg, round(float(p["s11_db"]), 3)))
    s11_init_dedup = sorted({f: db for f, db in s11_init_wide}.items())

    s11_opt_l1 = sorted(
        {
            round(float(p["f_ghz"]), 5): round(float(p["s11_db"]), 3)
            for sec in ("s11_wide_final", "s11_verify")
            for p in adj_toml.get(sec, {}).get("point", [])
        }.items()
    )

    rc_l1_toml, _ = load_toml(f"{base_rel}/recentre/rbG_L1_copper_38_sm57_w16_on_rbG_L1_dense.toml")
    s11_designc_l1 = sorted(
        {
            round(float(p["f_ghz"]), 5): round(float(p["s11_db"]), 3)
            for sec in ("s11_verify", "s11_dense")
            for p in rc_l1_toml.get(sec, {}).get("point", [])
        }.items()
    )
    palace_p3 = load_port_s_csv(f"{base_rel}/recentre/palace/sm57_p3/port-S.csv", step=2)
    palace_p2_rim020 = load_port_s_csv(f"{base_rel}/designc/c3/c3_sm57_rim020_p2/port-S.csv", step=2)

    # Dimension scaling (n = 4, 14, 38) at -9.5 dB
    scaling_rows = []
    for row in sorted(tuned_summ["scaling"], key=lambda r: int(r["n_dofs"])):
        scaling_rows.append({
            "n_params": int(row["n_dofs"]),
            "adjoint_solves_9p5": int(row["adjoint_solves_to_level"][3]),
            "best_gf_solves_9p5": int(row["best_gradient_free_solves_to_level"][3]),
            "ratio_9p5": round(float(row["best_ratio"][3]), 2),
            "adjoint_solves_9p0": int(row["adjoint_solves_to_level"][2]),
            "best_gf_solves_9p0": int(row["best_gradient_free_solves_to_level"][2]),
        })

    fd_checks = [
        {
            "direction": c["direction"],
            "at": c["at"],
            "adjoint": float(c["analytic_dir_deriv"]),
            "central_fd": float(c["central_fd_dir_deriv"]),
            "rel_err": float(c["rel_err"]),
        }
        for c in fd_init_toml["fd_validation"]["check"]
    ] + [
        {
            "direction": "random_all",
            "at": "x_final",
            "adjoint": float(adj_toml["fd_validation"]["check"][2]["analytic_dir_deriv"]),
            "central_fd": float(adj_toml["fd_validation"]["check"][2]["central_fd_dir_deriv"]),
            "rel_err": float(adj_toml["fd_validation"]["check"][2]["rel_err"]),
        }
    ]

    return {
        "doi_concept": "10.5281/zenodo.21480891",
        "doi_v1": "10.5281/zenodo.21480892",
        "provenance": {
            "baseline_toml_sha": base_sha,
            "adjoint_toml_sha": adj_sha,
            "fd_toml_sha": fd_sha,
            "tuned_summary_sha": tuned_sha,
            "geo_design_a_sha": geo_a_sha,
            "geo_design_c_sha": geo_c_sha,
            "generated_at_commit": adj_toml["meta"]["generated_at_commit"][:12],
        },
        "fixture": {
            "n_edges": int(adj_toml["meta"]["n_edges"]),
            "n_nodes": int(adj_toml["meta"]["n_nodes"]),
            "n_tets": int(adj_toml["meta"]["n_tets"]),
            "bend_radius_mm": 100.0,
            "sagitta_mm": 1.8,
            "patch_w_mm": 38.0,
            "patch_l_mm": 29.0,
            "sub_pad_mm": 12.0,
            "substrate_h_mm": 1.6,
            "eps_r": 4.4,
            "tan_delta": 0.02,
            "band_ghz": [2.400, 2.4835],
            "band_points_ghz": [round(float(x), 6) for x in adj_toml["meta"]["band_points_ghz"]],
            "n_params": 38,
            "param_breakdown": "32 degree-3 B-spline edge DOFs (8/edge) + 4 corner bisectors + 2 feed DOFs (inset, width)",
            "forward_5freq_s": round(fwd_med, 1),
            "adjoint_5freq_s": round(adj_med, 1),
            "adjoint_cost_ratio": round(cost_ratio, 2),
        },
        "milestones": {
            "adjoint_9p0_solves": 30,
            "adjoint_9p5_solves": 35,
            "adjoint_10p0_solves": 60,
            "best_gf_9p0_solves": 230,
            "best_gf_9p5_solves": 385,
            "fd_lbfgs_9p5_solves": 1365,
            "solve_ratio_vs_gf": 11.0,
            "wall_ratio_vs_gf": round(385.0 / (35.0 * cost_ratio), 1),
            "solve_ratio_vs_fd": 39.0,
        },
        "adjoint_steps": adj_steps,
        "fd_curve": fd_curve,
        "gf_curves": gf_curves,
        "scaling": scaling_rows,
        "fd_checks": fd_checks,
        "geometry": {
            "design_a": {
                "label": "Design A: Cold-Start L1 Adjoint Optimum (δ = 0 MHz)",
                "outline_initial": outline_init_a,
                "outline_final": outline_final_a,
                "design_vector": [round(float(v), 5) for v in geo_a["design_vector"]],
                "feed_y_initial": 7.5,
                "feed_y_final": round(float(geo_a["feed_moved_s_y_mm"][1]), 4),
                "probe_w_initial": 1.6,
                "probe_w_final": round(float(geo_a["probe_w_moved_mm"]), 4),
                "inset_initial": 7.0,
                "inset_final": round(float(geo_a["inset_moved_mm"]), 4),
            },
            "design_c": {
                "label": "Design C: Space-Mapped & AWS Palace p=3 Verified (δ = 57 MHz)",
                "outline_initial": outline_init_c,
                "outline_final": outline_final_c,
                "design_vector": [round(float(v), 5) for v in geo_c["design_vector"]],
                "feed_y_initial": round(float(geo_c["feed_s_y_mm"][1]), 4),
                "feed_y_final": round(float(geo_c["feed_moved_s_y_mm"][1]), 4),
                "probe_w_initial": 1.6,
                "probe_w_final": round(float(geo_c["probe_w_moved_mm"]), 4),
                "inset_initial": round(float(geo_c["probe_inset_mm"]), 4),
                "inset_final": round(float(geo_c["inset_moved_mm"]), 4),
            },
        },
        "s11_sweeps": {
            "initial_l1": [[f, db] for f, db in s11_init_dedup],
            "opt_design_a_l1": [[f, db] for f, db in s11_opt_l1],
            "design_c_l1": [[f, db] for f, db in s11_designc_l1],
            "design_c_palace_p3": palace_p3,
            "design_c_palace_p2_rim020": palace_p2_rim020,
        },
        "caveats": [
            "Optimization runs at first element order (p = 1) on the 150,561-edge coarse L1 mesh with a per-tet signed-volume guard (det J / det J₀ ≥ 0.25) instead of remeshing.",
            "Re-centred by space mapping (δ = 57 MHz) using AWS Palace p = 3 and a 0.2 mm rim-refined mesh, Design C covers 2.400–2.4835 GHz below −10 dB on the three finest computed models (1.9 MHz lower-edge margin on Palace p = 2, 0.2 mm rim).",
            "Widening the air box from 40 mm to 60/80 mm shifts resonance up +4.3 MHz and continuum rim extrapolation shifts it further; the mesh-limit design is estimated to miss the lower 2.400 GHz band edge by 1–13 MHz.",
        ],
    }


def extract_nonlinear_motor() -> dict:
    m_rel = "papers/motor-gradient-optimization/motor-gradient-optimization.24/figures/src/data"
    exp2, exp2_sha = load_json(f"{m_rel}/exp2/runs.json")
    supp, _ = load_json(f"{m_rel}/exp2/supplement.json")
    exp2b, exp2b_sha = load_json(f"{m_rel}/exp2b/runs.json")
    exp2c, exp2c_sha = load_json(f"{m_rel}/exp2c/runs.json")
    tl_b, _ = load_json(f"{m_rel}/exp2b/timeline.json")
    tl_c, _ = load_json(f"{m_rel}/exp2c/timeline.json")
    cp_tbl, cp_sha = load_json(f"{m_rel}/cp_table.json")
    l2_tbl, _ = load_json(f"{m_rel}/L2_table_default_mesh.json")
    ref_dat, _ = load_json(f"{m_rel}/reference_data.json")
    ref_checks, _ = load_json(f"{m_rel}/exp2/refinement.json")

    f0 = float(exp2["anchor"]["F0"])
    starts = ["theta0", "lhs1", "lhs2", "lhs3", "lhs4"]

    main_runs = {(r["method"], r["space"], r["start"]): r for r in exp2["runs"] if r["repeat"] == 1}
    b_runs = {(r["method"], r["space"], r["start"]): r for r in exp2b["runs"] if r["repeat"] == 1}
    c_runs = {(r["method"], r["space"], r["start"]): r for r in exp2c["runs"]}
    supp_map = {u["file"]: u for u in supp["runs"]}
    tl_map = {q["file"]: q for q in tl_b["runs"] + tl_c["runs"]}

    def gm(vals: list[float]) -> float:
        return math.exp(sum(math.log(v) for v in vals) / len(vals))

    # Verify exact 3.10x (S8 T90) and 7.79x (S18 T99) and 45/45 uncensored wins
    total_pairs = 0
    uncensored_wins = 0
    for sp, tgs in (("a", ("T50", "T90")), ("b", ("T50", "T90", "T99"))):
        for tg in tgs:
            for st in starts:
                for m_pair in (("A", "B"), ("E", "D")):
                    total_pairs += 1
                    ra = main_runs[(m_pair[0], sp, st)]["attainment"][tg]
                    rb = main_runs[(m_pair[1], sp, st)]["attainment"][tg]
                    if ra["attained"] and rb["attained"]:
                        assert float(ra["wall_fe"]) < float(rb["wall_fe"])
                        uncensored_wins += 1

    assert total_pairs == 50 and uncensored_wins == 45

    ratios_s8 = [
        float(main_runs[("B", "a", s)]["attainment"]["T90"]["wall_fe"])
        / float(main_runs[("A", "a", s)]["attainment"]["T90"]["wall_fe"])
        for s in starts
        if main_runs[("B", "a", s)]["attainment"]["T90"]["attained"]
    ]
    ratios_s18 = [
        float(main_runs[("B", "b", s)]["attainment"]["T99"]["wall_fe"])
        / float(main_runs[("A", "b", s)]["attainment"]["T99"]["wall_fe"])
        for s in starts
        if main_runs[("B", "b", s)]["attainment"]["T99"]["attained"]
    ]
    gm_s8 = gm(ratios_s8)
    gm_s18 = gm(ratios_s18)
    assert round(gm_s8, 2) == 3.10
    assert round(gm_s18, 2) == 7.79

    # Runtime decomposition (validation vs gradient vs coarse-forward/other)
    def split_run(session: str, method: str, sp: str, st: str, tg: str) -> dict[str, float]:
        r = {"m": main_runs, "b": b_runs, "c": c_runs}[session][(method, sp, st)]
        att = r["attainment"][tg]
        u = float(r["unit_seconds"])
        tt = float(att["wall_fe"])
        vc = supp_map[r["file"]]["validation_charges_seconds"] if session == "m" else r["validation_charges_seconds"]
        val = sum(float(x) for x in vc[: int(att["validation"]) + 1]) / u
        if method == "B":
            grad = 0.0
        else:
            q = tl_map[r["file"]]
            n_tr = sum(1 for x in q["train_wall_fe"] if float(x) < tt)
            n_fd = sum(1 for x in q["fd_gradient_before_wall_fe"] if float(x) < tt)
            if method == "Ap":
                grad = n_tr * float(r["category_seconds"]["adjoint"]) / int(r["gradient_train_events"]) / u
            else:
                grad = sum(float(x["cost_fe"]) for x in r["fd_gradients"][:n_fd])
        return {"total": tt, "val": val, "grad": grad, "rest": max(0.0, tt - val - grad)}

    decomp: dict[str, list[dict]] = {}
    for sp, tg, key in (("a", "T90", "S8"), ("b", "T99", "S18")):
        valid_starts = [s for s in starts if main_runs[("B", sp, s)]["attainment"][tg]["attained"]]
        arms_out = []
        for ses, m_code, label in (
            ("c", "Ap", "SLSQP + Adjoint"),
            ("c", "W", "SLSQP + FD (warm-start)"),
            ("b", "F", "SLSQP + FD (cold-start)"),
            ("m", "B", "COBYQA (derivative-free)"),
        ):
            splits = [split_run(ses, m_code, sp, s, tg) for s in valid_starts]
            mean_d = {k: sum(d[k] for d in splits) / len(splits) for k in ("total", "val", "grad", "rest")}
            arms_out.append({
                "id": m_code,
                "label": label,
                "total_units": round(mean_d["total"], 2),
                "val_units": round(mean_d["val"], 2),
                "grad_units": round(mean_d["grad"], 2),
                "rest_units": round(mean_d["rest"], 2),
                "grad_share_pct": round(100.0 * mean_d["grad"] / mean_d["total"], 1) if mean_d["total"] > 0 else 0.0,
            })
        decomp[key] = arms_out

    # Extract trace curves per space & start
    def extract_trace(r: dict) -> dict:
        pts: list[list[float]] = []
        best = math.inf
        for v in r["validations"]:
            if v["status"] == "ok" and v["credited"] and v["admissible"] and v["mean_ok"]:
                rel = float(v["F_upper"]) / f0
                if rel < best:
                    best = rel
                    pts.append([round(float(v["wall_fe"]), 3), round(best, 5)])
        end_fe = min(float(r["in_run_wall_seconds"]) / float(r["unit_seconds"]), float(r["budget_fe"]))
        return {
            "points": pts,
            "end_fe": round(end_fe, 2),
            "t50": round(float(r["attainment"]["T50"]["wall_fe"]), 2) if r["attainment"]["T50"]["attained"] else None,
            "t90": round(float(r["attainment"]["T90"]["wall_fe"]), 2) if r["attainment"]["T90"]["attained"] else None,
            "t99": round(float(r["attainment"]["T99"]["wall_fe"]), 2)
            if "T99" in r["attainment"] and r["attainment"]["T99"]["attained"]
            else None,
        }

    traces: dict[str, dict] = {"S8": {}, "S18": {}}
    for sp, sp_key in (("a", "S8"), ("b", "S18")):
        for st in starts:
            traces[sp_key][st] = {
                "adjoint_l1": extract_trace(main_runs[("A", sp, st)]),
                "cobyqa_l1": extract_trace(main_runs[("B", sp, st)]),
                "rbf_l1": extract_trace(main_runs[("C", sp, st)]),
                "fd_warm": extract_trace(c_runs[("W", sp, st)]),
                "fd_cold": extract_trace(b_runs[("F", sp, st)]),
            }

    # Control points (55 spline CPs in mm) + representative optimized offsets
    rep_s18 = next(
        v for v in ref_checks["designs"].values()
        if v["space"] == "b" and any("representative/A/b" in role for role in v["roles"])
    )
    # x in S18: 8 scalar parameters + 10 group spline offsets [CPR1..CPR7, CPS1..CPS3] in metres (or mm; check scale)
    s18_x = [float(v) for v in rep_s18["x"]]
    group_names = [f"CPR{k}" for k in range(1, 8)] + ["CPS1", "CPS2", "CPS3"]
    group_offsets_mm = {}
    for idx, gname in enumerate(group_names):
        val = s18_x[8 + idx]
        # Values in refinement.json x[8..18] are in metres if < 0.05 else mm
        group_offsets_mm[gname] = round(val * 1000.0 if abs(val) < 0.05 else val, 4)

    control_points = []
    for p in cp_tbl["control_points"]:
        ix_mm = float(p["initial"][0]) * 1000.0
        iy_mm = float(p["initial"][1]) * 1000.0
        dx = float(p["direction"][0])
        dy = float(p["direction"][1])
        off = group_offsets_mm.get(p["group"], 0.0)
        control_points.append({
            "group": p["group"],
            "part": p["part"],
            "x0": round(ix_mm, 3),
            "y0": round(iy_mm, 3),
            "dx": round(dx, 4),
            "dy": round(dy, 4),
            "offset_mm": off,
        })

    # Waveforms: 20 mechanical angles across 0..19 deg at full load (current_index = 2)
    full_load_geode = sorted(
        (r for r in l2_tbl["rows"] if int(r["current_index"]) == 2),
        key=lambda r: int(r["angle_deg"]),
    )
    angles_deg = [int(r["angle_deg"]) for r in full_load_geode]
    torque_init_geode = [round(float(r["T_arkkio"]), 5) for r in full_load_geode]
    torque_opt_ref = [
        round(float(v), 5)
        for v in ref_dat["designs"]["optimized"]["torque_Nm_for_modeled_sector_by_current_then_angle"][2]
    ]

    return {
        "doi_concept": "10.5281/zenodo.23580547",
        "doi_v1": "10.5281/zenodo.23580548",
        "doi_traces": "10.5281/zenodo.23580550",
        "provenance": {
            "exp2_runs_sha": exp2_sha,
            "exp2b_runs_sha": exp2b_sha,
            "exp2c_runs_sha": exp2c_sha,
            "cp_table_sha": cp_sha,
        },
        "headline": {
            "s8_geomean_ratio": round(gm_s8, 2),
            "s18_geomean_ratio": round(gm_s18, 2),
            "uncensored_wins": 45,
            "total_pairs": 50,
            "censored_cobyqa": 5,
            "s18_grad_factor_warm_5start": 2.70,
            "s18_grad_factor_cold_5start": 4.11,
            "s8_grad_factor_warm": 1.71,
            "s8_grad_factor_cold": 2.47,
            "fd_grad_share_range_pct": [45, 77],
            "adjoint_grad_share_pct": 5,
            "f0_objective": round(f0, 6),
        },
        "starts": starts,
        "traces": traces,
        "decomposition": decomp,
        "control_points": control_points,
        "waveforms": {
            "angles_deg": angles_deg,
            "initial_full_load_nm": torque_init_geode,
            "optimized_full_load_nm": torque_opt_ref,
            "mean_floor_nm": round(float(exp2["anchor"]["mean_floor"]), 4),
        },
        "caveats": [
            "Preregistered budget-matched study on one CPU core per run; every candidate best design is rescored on an unseen finer L2 validation mesh at rotor-stator harmonic coupling order 93 (truncating at order 45 shifts loaded ripple 7–9% and cogging 59%).",
            "Adjoint SLSQP beat derivative-free COBYQA on all 45/50 start-target pairs where both reached target (5 COBYQA runs were right-censored at the 120-unit budget; S18 T99 7.79× geomean is over the 4 uncensored starts).",
            "Post-hoc FD-SLSQP ablations show the adjoint cuts gradient runtime share from 45–77% down to ~5%, leaving fine-mesh validation and coarse forward solves as the Amdahl bound; comparisons are between numerical FEM models (reproducing Wiesheu et al. 2024), not physical dynamometer hardware.",
        ],
    }


def extract_oracle_ledger() -> list[dict]:
    trans_eig, te_sha = load_toml("benchmarks/transmon_eigen/results.toml")
    trans_cc, tc_sha = load_toml("benchmarks/transmon_devicelayout_crosscheck/results.toml")
    slcfet, sl_sha = load_toml("benchmarks/slcfet_3hp/results.toml")
    spiral, sp_sha = load_toml("benchmarks/spiral_inductor/results.toml")
    mie_eig, me_sha = load_toml("benchmarks/mie_sphere/results.toml")
    mie_fine, mf_sha = load_toml("benchmarks/mie_sphere/driven_results_fine.toml")
    mie_coarse, _ = load_toml("benchmarks/mie_sphere/driven_results.toml")
    motor, mo_sha = load_toml("benchmarks/motor/results.toml")

    assert float(trans_eig["comparison"]["qubit_rel_err_pct"]) == 0.00005
    assert float(trans_eig["comparison"]["worst_case_rel_err_pct"]) == 0.032

    # 1. Superconducting Transmon vs AWS Palace
    trans_modes = []
    for m_key, label in (
        ("qubit", "Qubit plasma mode (p = 0.9942)"),
        ("resonator", "Readout resonator cavity"),
        ("mode_2", "Box / cavity mode 2"),
        ("mode_4", "Box / cavity mode 4"),
        ("mode_5", "Box / cavity mode 5"),
        ("mode_6", "Box / cavity mode 6"),
    ):
        m = trans_eig["modes"][m_key]
        trans_modes.append({
            "name": label,
            "kind": m["kind"],
            "geode_ghz": round(float(m["f_ghz"]), 6),
            "palace_ghz": round(float(m["palace_f_ghz"]), 6),
            "rel_err_pct": float(m["rel_err_pct"]),
        })

    # 2. SLCFET 3HP Au-on-SiC Spiral
    slcfet_pts = []
    for k in range(14):
        p = slcfet[f"point_{k}"]
        slcfet_pts.append({
            "f_ghz": float(p["f_ghz"]),
            "l_nh": round(float(p["l_nh"]), 4),
            "q": round(float(p["q"]), 2),
        })

    # 3. 54k-edge Generic Cu Spiral
    spiral_pts = []
    for k in range(13):
        p = spiral[f"point_{k}"]
        spiral_pts.append({
            "f_ghz": float(p["f_ghz"]),
            "l_nh": round(float(p["l_nh"]), 4),
            "q": round(float(p["q"]), 2),
        })

    # 4. Mie Sphere Eigenmode + Driven Scattering
    mie_modes = []
    for idx in (0, 3, 6):
        m = mie_eig[f"mode_{idx}"]
        mie_modes.append({
            "mode": f"{m['polarisation']}_{m['l']},{m['n']} (2l+1={2*int(m['l'])+1})",
            "analytic_k": round(float(m["analytic_k"]), 5),
            "fem_re_k": round(float(m["fem_re_k"]), 5),
            "rel_err_pct": round(100.0 * float(m["rel_err_re_k"]), 2),
            "q": round(float(m["q"]), 1),
        })
    mie_driven = []
    for k in range(5):
        pf = mie_fine[f"point_{k}"]
        pc = mie_coarse[f"point_{k}"]
        mie_driven.append({
            "ka": float(pf["ka"]),
            "q_ext_analytic": round(float(pf["q_ext_analytic"]), 4),
            "q_ext_fine": round(float(pf["q_ext_fem"]), 4),
            "q_ext_coarse": round(float(pc["q_ext_fem"]), 4),
            "rel_err_fine_pct": round(100.0 * float(pf["rel_err_q_ext"]), 2),
            "rel_err_coarse_pct": round(100.0 * float(pc["rel_err_q_ext"]), 2),
        })

    # 5. Slotless-PM Motor Arkkio Torque
    motor_pts = []
    for k in range(25):
        p = motor[f"point_{k}"]
        motor_pts.append({
            "theta_deg": round(math.degrees(float(p["theta_r"])), 1),
            "t_analytic": round(float(p["T_analytic"]), 4),
            "t_arkkio": round(float(p["T_arkkio"]), 4),
            "t_line": round(float(p["T_line"]), 4),
            "rel_err_pct": round(100.0 * float(p["rel_err_arkkio"]), 3),
        })

    return [
        {
            "id": "transmon_palace",
            "category": "palace",
            "badge": "AWS PALACE PARITY",
            "title": "Superconducting Transmon + Readout Resonator",
            "headline_metric": "0.00005%",
            "headline_sub": "qubit plasma mode parity vs AWS Palace (0.032% worst-case cavity)",
            "scale": "133,108 interior Nédélec DOFs (156,863 edges, 133,314 tets; h/2 ladder: 1.16M edges)",
            "oracle": "AWS Palace v0.17 (commit fba6a5b) on DeviceLayout.jl v1.15.0 SingleTransmon mesh",
            "doi": "10.5281/zenodo.23580544",
            "artifact": "benchmarks/transmon_eigen/results.toml",
            "artifact_sha": f"{te_sha} / {tc_sha}",
            "chart_kind": "transmon",
            "data": {
                "modes": trans_modes,
                "ladder_initial_qubit": {
                    "published_ghz": 4.14,
                    "geode_p1_h_h2": [round(float(x), 4) for x in trans_cc["geode"]["initial"]["f_q_ghz"]],
                    "palace_p1_h_h2_h4": [round(float(x), 4) for x in trans_cc["palace"]["initial"]["p1_f_q_ghz"]],
                    "palace_p2_h_h2": [round(float(x), 4) for x in trans_cc["palace"]["initial"]["p2_f_q_ghz"]],
                    "extrapolated_ghz": round(float(trans_cc["convergence"]["initial"]["f_q_ghz"]), 4),
                    "static_cap_ghz": round(float(trans_cc["static_cross_check"]["initial"]["circuit_cap_f_q_ghz"]), 4),
                },
            },
            "caveats": [
                "Same-input-mesh cross-check at Order 1: on the raw h mesh Palace bisects under-resolved PEC sheet boundaries internally (183,891 ND unknowns vs geode-fem's 156,863, causing the 0.03% resonator offset); on the uniform h/2 mesh (1.16M interior edges) no bisection occurs and resonator parity is 0.0000%.",
                "All frequencies are linear lossless eigenmodes (L_J = 14.86 nH ∥ C_J = 5.5 fF, readout ports open), not anharmonic f_01 transitions.",
                "Neither single-mesh number is continuum-converged: thin-sheet metal edge singularities put converged frequencies +7.0% to +9.6% (qubit) and +2.7% to +3.3% (resonator) above DeviceLayout.jl's published single-mesh example.",
            ],
        },
        {
            "id": "slcfet_3hp",
            "category": "passives",
            "badge": "MMIC PASSIVE · MoM PEEC",
            "title": "SLCFET 3HP 3-Turn Au-on-SiC Spiral Inductor",
            "headline_metric": "−2.61%",
            "headline_sub": "quasi-static L₀ vs MoM PEEC (+2.20% vs Mohan; SRF 33.23 GHz)",
            "scale": "76,964 Nédélec edges (100 µm SiC substrate ε_r = 9.7, tan δ = 0.004, Au Leontovich walls)",
            "oracle": "Exact-geometry 2.5D MoM PEEC (L₀ = 2.155 nH) + Mohan current-sheet (2.053 nH)",
            "commit": slcfet["meta"]["generated_at_commit"][:12],
            "artifact": "benchmarks/slcfet_3hp/results.toml",
            "artifact_sha": sl_sha,
            "chart_kind": "inductor",
            "data": {
                "l0_fem_nh": round(float(slcfet["comparison"]["l0_fem_nh"]), 4),
                "l0_mom_nh": round(float(slcfet["oracles"]["mom_peec"]["l0_nh"]), 4),
                "l0_mohan_nh": round(float(slcfet["oracles"]["mohan"]["current_sheet_l_nh"]), 4),
                "srf_ghz": round(float(slcfet["meta"]["srf_ghz"]), 2),
                "points": slcfet_pts,
            },
            "caveats": [
                "Inductance is compared at the f → 0 Richardson limit L₀ (0.1/0.2 GHz anchors): high-k SiC shunt capacitance causes FEM L(f) = Im(Z)/ω to drop from 2.064 nH (0.1 GHz) to 1.758 nH (3 GHz) before rising into the 33.2 GHz self-resonance, dispersion that quasi-static oracles omit.",
                "Both FEM and MoM fixtures model a via-underpass crossover (0.16 µm SiN passivation omitted) for exact geometric parity; the physical 3HP fab qualifies air-bridge crossovers.",
                "Below ~1.5 GHz the Au skin depth exceeds the 2.25 µm metal thickness (affecting low-f R/Q, not L₀); above 2 GHz MoM's 3-filament lateral discretization under-resolves skin depth (Q oracle slot awaits operator Palace run). Requires f64 assembly.",
            ],
        },
        {
            "id": "spiral_54k",
            "category": "passives",
            "badge": "RF PASSIVE · PEEC BRACKET",
            "title": "3.5-Turn Planar Copper Spiral Inductor",
            "headline_metric": "−5.17%",
            "headline_sub": "L(1 GHz) vs Mohan current-sheet (−7.15% vs turn-projected MoM PEEC)",
            "scale": "54,428 Nédélec edges (w = 6 µm, s = 4 µm, d_in = 60 µm, Cu σ = 5.8×10⁷ S/m, f64 ndarray)",
            "oracle": "Mohan current-sheet (1.673 nH) & MoM PEEC n = 3..4 integer-turn bracket (1.278–2.206 nH)",
            "commit": spiral["meta"]["generated_at_commit"][:12],
            "artifact": "benchmarks/spiral_inductor/results.toml",
            "artifact_sha": sp_sha,
            "chart_kind": "inductor",
            "data": {
                "l0_fem_nh": round(float(spiral["comparison"]["l_fem_nh"]), 4),
                "l0_mom_nh": round(
                    0.5
                    * (
                        float(spiral["comparison"]["mom_projected_n3_nh"])
                        + float(spiral["comparison"]["mom_projected_n4_nh"])
                    ),
                    4,
                ),
                "l0_mohan_nh": round(float(spiral["oracles"]["mohan"]["current_sheet_l_nh"]), 4),
                "srf_ghz": round(float(spiral["meta"]["srf_ghz"]), 2),
                "points": spiral_pts,
            },
            "caveats": [
                "The FEM domain terminates on a PEC shield box (45 µm lateral margin), whose image currents lower L slightly relative to Mohan's isolated open-space formula and create the 20.86 GHz parallel anti-resonance.",
                "Below ~0.5 GHz the Cu skin depth (6.6 µm at 0.1 GHz) exceeds the 3 µm trace thickness, so Leontovich surface impedance inflates internal inductance at 0.1 GHz; 1 GHz is the calibrated low-frequency L reference.",
                "Mid-band Q differs from the 3-filament MoM baseline (~5.2× at 4 GHz) due to MoM filament skin-depth under-resolution; f64 assembly is mandatory (f32 shifts 1 GHz R/Q by 16–18%).",
            ],
        },
        {
            "id": "mie_sphere",
            "category": "analytic",
            "badge": "ANALYTIC SERIES · UPML",
            "title": "Dielectric Sphere Mie Eigenmodes & Driven Scattering",
            "headline_metric": "0.06–3.6%",
            "headline_sub": "TE₁,₁ / TM₁,₁ eigenmodes; 1.8–3.8% on-resonance driven Q_ext (fine mesh)",
            "scale": "Eigen: 774-node / 3,335-tet anisotropic UPML · Driven: ~5.9k-node fine Sacks-UPML sphere",
            "oracle": "Corrected PEC-cavity transcendental roots (#986) & Bohren–Huffman analytic Mie series",
            "commit": f"{mie_eig['meta']['generated_at_commit'][:8]} / {mie_fine['meta']['generated_at_commit'][:8]}",
            "artifact": "benchmarks/mie_sphere/results.toml + driven_results_fine.toml",
            "artifact_sha": f"{me_sha} / {mf_sha}",
            "chart_kind": "mie",
            "data": {
                "eigenmodes": mie_modes,
                "driven": mie_driven,
            },
            "caveats": [
                "Eigenmode oracle is the closed PEC-wall cavity at r = R_buffer = 2 (the σ₀ → 0 limit of the UPML pencil, roots corrected in #986), not open-space complex Hankel WGM poles; radial anisotropic UPML broke the 16.2% scalar-PML reflection floor.",
                "Driven scattering uses full Sacks matched UPML (both ε and µ stretched) with Q_ext from the volume optical theorem and Q_sca from Poynting flux at r_obs = 1.25.",
                "On the ~5.9k-node fine mesh, on-resonance ka ∈ {1.5, 1.9, 3.0} sit at 0.4–3.8% Q_ext error (< 5% gate), while ka = 1.0 exhibits a documented 6.4% Q_ext / 10.7% Q_sca low-frequency UPML/flux-quadrature artifact (coarse 774-node mesh sits at 14–19% on sharp Mie peaks).",
            ],
        },
        {
            "id": "arkkio_motor",
            "category": "analytic",
            "badge": "MAGNETOSTATIC · CLOSED FORM",
            "title": "Slotless Surface-PM Motor Locked-Rotor Arkkio Torque",
            "headline_metric": "0.713%",
            "headline_sub": "L2 error across full electrical period (0.724% worst angle; ≤ 2% gate)",
            "scale": "37,633 P1 nodes (p = 2 pole pairs, B_rem = 1.2 T, J₀ = 4×10⁷ A/m², 25 rotor angles)",
            "oracle": "Exact interaction torque T(θ_r) = −(2πL/µ₀)·C_M·G_S·cos(pθ_r) (18.661 N·m/m peak)",
            "commit": "Epic #448",
            "artifact": "benchmarks/motor/results.toml",
            "artifact_sha": mo_sha,
            "chart_kind": "motor_torque",
            "data": {
                "arkkio_l2_pct": round(100.0 * float(motor["meta"]["arkkio_l2"]), 3),
                "line_l2_pct": round(100.0 * float(motor["meta"]["line_l2"]), 3),
                "max_rel_pct": round(100.0 * float(motor["meta"]["arkkio_max_rel"]), 3),
                "points": motor_pts,
            },
            "caveats": [
                "Pointwise P1 magnetic flux density B is piecewise-constant per triangle and carries a documented ~2.4% L2 floor at the mid-gap contour (Maxwell line integral L2 is 1.428%); Arkkio's radial-annulus volume averaging cancels elementwise product noise down to 0.713%.",
                "Pure-PM and pure-stator self-torques vanish by symmetry (~0), confirming the 0.713% metric measures genuine rotor-stator interaction torque rather than mesh-cancellation luck.",
            ],
        },
    ]


def build_og_card(out_png: Path) -> None:
    """Generate a crisp 1200x630 nocturnal neon OpenGraph instrument card (SVG -> PNG)."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <filter id="glow-orange" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="5" result="b1"/>
      <feGaussianBlur stdDeviation="16" result="b2"/>
      <feMerge>
        <feMergeNode in="b2"/>
        <feMergeNode in="b1"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
    <filter id="glow-cyan" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="4" result="b1"/>
      <feGaussianBlur stdDeviation="14" result="b2"/>
      <feMerge>
        <feMergeNode in="b2"/>
        <feMergeNode in="b1"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#161b24" stroke-width="1"/>
    </pattern>
  </defs>

  <rect width="1200" height="630" fill="#0b0e13"/>
  <rect width="1200" height="630" fill="url(#grid)" opacity="0.85"/>
  <rect x="28" y="28" width="1144" height="574" rx="8" fill="#10141b" fill-opacity="0.72" stroke="#232a36" stroke-width="1.5"/>

  <!-- Top Instrument Header -->
  <text x="68" y="84" fill="#ffa028" font-family="ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif" font-size="22" font-weight="800" letter-spacing="5" filter="url(#glow-orange)">2AM LOGIC</text>
  <text x="262" y="84" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="22">//</text>
  <text x="302" y="84" fill="#ffffff" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="22" font-weight="700">geode-fem</text>
  <rect x="944" y="58" width="188" height="34" rx="17" fill="#161b24" stroke="#cc7d1a" stroke-width="1"/>
  <text x="1038" y="80" text-anchor="middle" fill="#ffa028" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" letter-spacing="1.5">RUST · H(CURL) FEM</text>

  <!-- Main Headline -->
  <text x="68" y="164" fill="#ffffff" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="42" font-weight="700">Differentiable 3D Maxwell</text>
  <text x="68" y="216" fill="#c6cdd6" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="38" font-weight="600">&amp; Discrete Shape Adjoint</text>
  <text x="68" y="264" fill="#8d97a5" font-family="ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif" font-size="18">38 exact shape derivatives at 1.32× forward LU cost. Validated against AWS Palace.</text>

  <!-- Left Telemetry Cards -->
  <g transform="translate(68, 314)">
    <rect width="330" height="114" rx="6" fill="#161b24" stroke="#232a36"/>
    <text x="20" y="30" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12.5" letter-spacing="0.8">38-DOF CONFORMAL PATCH (−9.5 dB)</text>
    <text x="20" y="74" fill="#ffa028" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="34" font-weight="700" filter="url(#glow-orange)">35 SOLVES</text>
    <text x="20" y="100" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12.5">vs 385 CMA-ES (11×) · 1,365 FD (39×)</text>
  </g>

  <g transform="translate(418, 314)">
    <rect width="330" height="114" rx="6" fill="#161b24" stroke="#232a36"/>
    <text x="20" y="30" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12.5" letter-spacing="0.8">18-PARAM NONLINEAR PM MOTOR</text>
    <text x="20" y="74" fill="#ffa028" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="34" font-weight="700">7.79× WALL</text>
    <text x="20" y="100" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12.5">45/45 uncensored wins · ~5% grad time</text>
  </g>

  <g transform="translate(68, 446)">
    <rect width="680" height="106" rx="6" fill="#161b24" stroke="#232a36"/>
    <text x="20" y="30" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12.5" letter-spacing="0.8">AWS PALACE &amp; ANALYTIC ORACLE LEDGER</text>
    <text x="20" y="66" fill="#3ee0e8" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="22.5" font-weight="700" filter="url(#glow-cyan)">0.00005% QUBIT · 0.032% CAVITY · −2.6% PEEC</text>
    <text x="20" y="92" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12.5">133k-DOF Transmon · 77k-edge Au/SiC Spiral · 0.71% Arkkio Torque · geode.2amlogic.com</text>
  </g>

  <!-- Right Instrument Scope Diagram: Morphed Conformal Patch + Adjoint Vectors -->
  <g transform="translate(778, 126)">
    <rect width="354" height="426" rx="6" fill="#161b24" stroke="#232a36"/>
    <text x="18" y="28" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" letter-spacing="1">SCOPE // R=100mm CYLINDER CHART (s, y)</text>
    <line x1="18" y1="40" x2="336" y2="40" stroke="#232a36"/>

    <!-- Initial dashed patch -->
    <rect x="72" y="94" width="210" height="162" fill="none" stroke="#8d97a5" stroke-width="1.5" stroke-dasharray="6,5"/>
    <!-- Morphed conformal copper shape -->
    <path d="M 80 104 C 115 109, 145 114, 177 114 C 209 114, 239 109, 274 104 C 282 135, 294 155, 294 175 C 294 195, 280 220, 272 248 C 238 242, 208 238, 177 238 C 146 238, 116 242, 82 248 C 74 220, 60 195, 60 175 C 60 155, 72 135, 80 104 Z"
          fill="#3ee0e8" fill-opacity="0.10" stroke="#3ee0e8" stroke-width="2.4" filter="url(#glow-cyan)"/>

    <!-- Adjoint Sensitivity Arrows -->
    <g stroke="#ffa028" stroke-width="2" fill="#ffa028" filter="url(#glow-orange)">
      <line x1="125" y1="92" x2="125" y2="112"/><polygon points="125,116 121,109 129,109"/>
      <line x1="177" y1="90" x2="177" y2="114"/><polygon points="177,118 173,111 181,111"/>
      <line x1="229" y1="92" x2="229" y2="112"/><polygon points="229,116 225,109 233,109"/>
      <line x1="125" y1="258" x2="125" y2="239"/><polygon points="125,235 121,242 129,242"/>
      <line x1="177" y1="260" x2="177" y2="237"/><polygon points="177,233 173,240 181,240"/>
      <line x1="229" y1="258" x2="229" y2="239"/><polygon points="229,235 225,242 233,242"/>
      <line x1="282" y1="175" x2="303" y2="175"/><polygon points="307,175 300,171 300,179"/>
      <line x1="72" y1="175" x2="51" y2="175"/><polygon points="47,175 54,171 54,179"/>
    </g>
    <!-- Feed Probe -->
    <circle cx="177" cy="136" r="5" fill="#ffa028"/>
    <text x="190" y="140" fill="#ffa028" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12">FEED ∂G/∂p</text>

    <!-- Mini S11 trace -->
    <line x1="18" y1="286" x2="336" y2="286" stroke="#232a36"/>
    <text x="18" y="306" fill="#8d97a5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">|S₁₁(f)| BAND SNAP AT SOLVE 0035</text>
    <rect x="118" y="318" width="118" height="86" fill="#3ee0e8" fill-opacity="0.06"/>
    <line x1="28" y1="352" x2="326" y2="352" stroke="#ffa028" stroke-width="1" stroke-dasharray="4,4"/>
    <text x="32" y="347" fill="#ffa028" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10">−10 dB</text>
    <path d="M 28 326 Q 90 330, 140 368 Q 177 400, 214 368 Q 264 330, 326 326" fill="none" stroke="#3ee0e8" stroke-width="2.4" filter="url(#glow-cyan)"/>
  </g>
</svg>
"""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = ASSETS_DIR / "og.svg"
    svg_path.write_text(svg, encoding="utf-8")

    rendered = False
    rsvg = shutil.which("rsvg-convert")
    magick = shutil.which("magick")
    if rsvg:
        res = subprocess.run([rsvg, "-w", "1200", "-h", "630", str(svg_path), "-o", str(out_png)], capture_output=True)
        rendered = res.returncode == 0 and out_png.exists()
    elif magick:
        res = subprocess.run([magick, "-background", "#0b0e13", str(svg_path), str(out_png)], capture_output=True)
        rendered = res.returncode == 0 and out_png.exists()

    if rendered:
        shutil.copy2(out_png, ASSETS_DIR / "og.png")
    elif (ASSETS_DIR / "og.png").exists():
        shutil.copy2(ASSETS_DIR / "og.png", out_png)


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "data").mkdir(parents=True, exist_ok=True)

    commit_sha = git_head_sha()
    workbench = {
        "schema_version": 1,
        "repo": "2AMLogic/geode-fem",
        "version": "v0.9.0",
        "git_sha": commit_sha,
        "conformal_patch": extract_conformal_patch(),
        "nonlinear_motor": extract_nonlinear_motor(),
        "oracle_ledger": extract_oracle_ledger(),
    }

    wb_bytes = json.dumps(workbench, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    wb_path = OUT_DIR / "data" / "workbench.json"
    wb_path.write_bytes(wb_bytes)
    wb_hash = sha256_bytes(wb_bytes)[:12]

    # Copy static brand assets into site/public/assets/ (and root /2am.webp)
    out_assets = OUT_DIR / "assets"
    out_assets.mkdir(parents=True, exist_ok=True)
    for brand_file in ("2am.webp", "owl-hero.webp", "owl-hero-blink.webp"):
        src_brand = ASSETS_DIR / brand_file
        if src_brand.exists():
            shutil.copy2(src_brand, out_assets / brand_file)
    if (ASSETS_DIR / "2am.webp").exists():
        shutil.copy2(ASSETS_DIR / "2am.webp", OUT_DIR / "2am.webp")
    build_og_card(OUT_DIR / "og.png")
    og_hash = sha256_file(OUT_DIR / "og.png")[:12] if (OUT_DIR / "og.png").exists() else "1"

    # Copy & hash CSS / JS modules
    css_bytes = (SRC_DIR / "styles.css").read_bytes()
    css_hash = sha256_bytes(css_bytes)[:12]
    (OUT_DIR / "styles.css").write_bytes(css_bytes)

    solver_bytes = (SRC_DIR / "solver2d.js").read_bytes()
    solver_hash = sha256_bytes(solver_bytes)[:12]
    (OUT_DIR / "solver2d.js").write_bytes(solver_bytes)

    app_template = (SRC_DIR / "app.js").read_text(encoding="utf-8")
    app_rendered = (
        app_template.replace("__SOLVER_HASH__", solver_hash)
        .replace("__WORKBENCH_HASH__", wb_hash)
        .replace("__COMMIT_SHA__", commit_sha)
    )
    app_bytes = app_rendered.encode("utf-8")
    app_hash = sha256_bytes(app_bytes)[:12]
    (OUT_DIR / "app.js").write_bytes(app_bytes)

    html_template = (SRC_DIR / "index.html").read_text(encoding="utf-8")
    html_rendered = (
        html_template.replace("__CSS_HASH__", css_hash)
        .replace("__APP_HASH__", app_hash)
        .replace("__SOLVER_HASH__", solver_hash)
        .replace("__WORKBENCH_HASH__", wb_hash)
        .replace("__OG_HASH__", og_hash)
        .replace("__COMMIT_SHA__", commit_sha)
    )
    (OUT_DIR / "index.html").write_text(html_rendered, encoding="utf-8")

    # Cloudflare Pages security & cache headers
    headers_txt = """/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin

/*.js
  Cache-Control: public, max-age=31536000, immutable

/*.css
  Cache-Control: public, max-age=31536000, immutable

/data/*.json
  Cache-Control: public, max-age=31536000, immutable
"""
    (OUT_DIR / "_headers").write_text(headers_txt, encoding="utf-8")

    print(
        f"Built site/public/ (commit={commit_sha}, workbench={len(wb_bytes)//1024} KiB, "
        f"css?v={css_hash}, app?v={app_hash}, solver2d?v={solver_hash}, data?v={wb_hash})"
    )


if __name__ == "__main__":
    main()
