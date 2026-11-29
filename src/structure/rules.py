"""The structure study's decision rules (pure functions, accuracies as fractions, thresholds in points).

Tolerance per task (as in the main study): best = the topology with the highest mean test accuracy over
the seeds (the first in LABELS order on ties; labels that share a run share its accuracies); tolerance =
max(sample SD (ddof=1) of the best topology's accuracies, tolerance_min_points). "X within tolerance of Y"
means mean(X) >= mean(Y) - tolerance (one-sided: X is not worse than Y by more than the tolerance).
P1-P4 as locked (src.structure.locking.predictions_text). A gain "no more than d points above" is
mean(X) - mean(none) <= d (plus 1e-9 against float rounding).
"""
from __future__ import annotations

import math

import numpy as np

from .config import LABELS

PTS = 100.0
EPS = 1e-9


def accuracies(cells: list, rows: list) -> dict:
    """{task: {label: {seed: test accuracy}}} for the runs present."""
    by_run = {(r["task"], int(r["seed"]), r["key"]): r for r in rows}
    out = {}
    for c in cells:
        for lb, key in c["labels"].items():
            r = by_run.get((c["task"], int(c["seed"]), key))
            if r is not None:
                out.setdefault(c["task"], {}).setdefault(lb, {})[int(c["seed"])] = float(r["test_acc"])
    return out


def missing_runs(cells: list, rows: list) -> list:
    have = {(r["task"], int(r["seed"]), r["key"]) for r in rows}
    return [(c["task"], c["seed"], r["key"]) for c in cells for r in c["runs"] if (c["task"], c["seed"], r["key"]) not in have]


def _sd(v) -> float:
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def task_stats(acc: dict, min_points: float) -> dict:
    """acc = {label: {seed: acc}} of one task."""
    labels = [lb for lb in LABELS if lb in acc]
    means = {lb: float(np.mean(list(acc[lb].values()))) for lb in labels}
    sds = {lb: _sd(list(acc[lb].values())) for lb in labels}
    best = max(labels, key=lambda lb: means[lb])                     # first maximum in LABELS order
    sd = sds[best]
    tol = max(0.0 if math.isnan(sd) else sd, float(min_points) / PTS)
    return {"means": means, "sds": sds, "best": best, "best_mean": means[best], "best_sd": sd, "tolerance": tol}


def within(stats: dict, x: str, y: str) -> bool:
    return stats["means"][x] >= stats["means"][y] - stats["tolerance"] - EPS


def gain_points(stats: dict, x: str, base: str = "none") -> float:
    return (stats["means"][x] - stats["means"][base]) * PTS


def all_stats(acc: dict, min_points: float) -> dict:
    return {t: task_stats(a, min_points) for t, a in acc.items()}


def check_p1(stats: dict, a: dict) -> dict:
    d = float(a["p1_max_gain_points"])
    rows, ok = [], True
    for t in a["p1_tasks"]:
        s = stats[t]
        r = {"task": t, "best": s["best"], "tolerance_points": s["tolerance"] * PTS,
             "oracle_within_best": within(s, "oracle", s["best"]),
             "mismatched_gain_points": gain_points(s, "mismatched")}
        r["mismatched_ok"] = r["mismatched_gain_points"] <= d + EPS
        if t in a["p1_chain_tasks"]:
            r["chain_gain_points"] = gain_points(s, "chain_same_count")
            r["chain_ok"] = r["chain_gain_points"] <= d + EPS
        r["passed"] = r["oracle_within_best"] and r["mismatched_ok"] and r.get("chain_ok", True)
        ok = ok and r["passed"]
        rows.append(r)
    return {"passed": ok, "rows": rows}


def check_p2(stats: dict, a: dict) -> dict:
    rows = [{"task": t, "oracle_minus_ring_points": gain_points(s, "oracle", "ring"),
             "oracle_minus_complete_points": gain_points(s, "oracle", "complete"),
             "holds": s["means"]["oracle"] > s["means"]["ring"] and s["means"]["oracle"] > s["means"]["complete"]}
            for t, s in stats.items()]
    count = sum(r["holds"] for r in rows)
    return {"passed": count >= int(a["p2_min_tasks"]), "count": count, "of": len(rows), "rows": rows}


def check_p3(exact_flags: list, a: dict) -> dict:
    rate = sum(exact_flags) / len(exact_flags) if exact_flags else float("nan")
    return {"passed": bool(exact_flags) and rate >= float(a["p3_min_exact_rate"]) - EPS, "exact": sum(exact_flags),
            "of": len(exact_flags), "rate": rate}


def check_p4(stats: dict, a: dict) -> dict:
    rows = []
    for t, s in stats.items():
        rows.append({"task": t, "detected_minus_oracle_points": gain_points(s, "detected", "oracle"),
                     "tolerance_points": s["tolerance"] * PTS, "within": within(s, "detected", "oracle"),
                     "above": s["means"]["detected"] > s["means"]["mismatched"] and s["means"]["detected"] > s["means"]["none"]})
    n_within, n_above = sum(r["within"] for r in rows), sum(r["above"] for r in rows)
    k = int(a["p4_min_tasks"])
    return {"passed": n_within >= k and n_above >= k, "within": n_within, "above": n_above, "of": len(rows), "rows": rows}


def paired_differences(acc: dict, x: str, y: str) -> tuple:
    """Mean and SD of acc[x][seed] - acc[y][seed] over the seeds both have (accuracy points)."""
    seeds = sorted(set(acc.get(x, {})) & set(acc.get(y, {})))
    d = [(acc[x][s] - acc[y][s]) * PTS for s in seeds]
    return (float(np.mean(d)) if d else float("nan")), _sd(d), len(d)


def spearman(xs, ys) -> float:
    from scipy.stats import spearmanr
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return float("nan")
    return float(spearmanr(xs, ys).correlation)
