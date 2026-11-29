"""approx-table: how well native models of limited interaction order approximate arbitrary boundaries.

Two families of random boundaries on x in [0, pi]^n (config `approx`), each boundary from its own
random stream (approx.seed, family, index):
  sparse  s(x) = sum_{k=1..units} v_k tanh(sum_{i in S_k} w_ki (x_i - pi/2) + b_k), |S_k| uniform in
          features_per_unit (1-3), S_k a random subset;
  dense   the same with every unit on all n features (a one-hidden-layer tanh network, 16 units).
  w ~ N(0, weight_sd^2), b ~ N(0, bias_sd^2), v ~ N(0, output_sd^2).
Labels y = 1[s > median of s on approx.median_sample points]. Independent training, validation and
test draws (n_train, n_val, n_test). Models: native logistic models of order 1, <= 2, <= 3 (L2, C chosen
on the validation split) and HistGradientBoosting on the raw features (src.structure.detector.order_profile).
Output: results/<stage>/approx.jsonl (one line per boundary, resumable), tables/approx_table.csv and
approx_table.md (mean ± SD per family, then every boundary).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..common import (append_jsonl, canonical_hash, deadline_from_hours, execute, markdown_table, read_jsonl, rel,
                      stage_dir, write_csv)
from .detector import order_profile

FAMILY_CODE = {"sparse": 1, "dense": 2}
PTS = 100.0


def approx_hash(cfg: dict) -> str:
    return canonical_hash({"approx": cfg["approx"], "native": cfg["native"], "n_qubits": cfg["n_qubits"]})


def draw_boundary(acfg: dict, family: str, index: int, n: int) -> dict:
    f = acfg["families"][family]
    rng = np.random.default_rng([int(acfg["seed"]), FAMILY_CODE[family], int(index), 0])
    lo, hi = (int(v) for v in f["features_per_unit"])
    units = []
    for _ in range(int(f["units"])):
        m = int(rng.integers(lo, hi + 1))
        feats = sorted(int(i) for i in rng.choice(n, m, replace=False))
        units.append({"features": feats, "w": rng.normal(0.0, float(f["weight_sd"]), m).tolist(),
                      "b": float(rng.normal(0.0, float(f["bias_sd"]))), "v": float(rng.normal(0.0, float(f["output_sd"])))})
    return {"family": family, "index": int(index), "units": units}


def boundary_score(params: dict, x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=float) - math.pi / 2.0
    s = np.zeros(len(z))
    for u in params["units"]:
        s += u["v"] * np.tanh(z[:, u["features"]] @ np.asarray(u["w"]) + u["b"])
    return s


def boundary_data(acfg: dict, params: dict, n: int) -> tuple:
    base = [int(acfg["seed"]), FAMILY_CODE[params["family"]], int(params["index"])]
    xr = np.random.default_rng(base + [1]).uniform(0.0, math.pi, (int(acfg["median_sample"]), n))
    median = float(np.median(boundary_score(params, xr)))
    splits = {}
    for split, size, code in (("train", acfg["n_train"], 2), ("val", acfg["n_val"], 3), ("test", acfg["n_test"], 4)):
        x = np.random.default_rng(base + [code]).uniform(0.0, math.pi, (int(size), n))
        splits[split] = (x, (boundary_score(params, x) > median).astype(np.int64))
    return splits, median


def _approx_job(payload: tuple) -> dict:
    cfg, family, index, h = payload
    t0 = time.perf_counter()
    n = int(cfg["n_qubits"])
    params = draw_boundary(cfg["approx"], family, index, n)
    splits, median = boundary_data(cfg["approx"], params, n)
    models = order_profile(splits, cfg["approx"], cfg["native"])
    return {"family": family, "index": int(index), "approx_hash": h, "params": params, "median": median,
            "positive_fraction": {s: float(y.mean()) for s, (_, y) in splits.items()}, "models": models,
            "job_s": time.perf_counter() - t0}


MODEL_COLS = ("order_le_1", "order_le_2", "order_le_3", "hgb")
MODEL_NAMES = {"order_le_1": "additive (order 1)", "order_le_2": "order <= 2", "order_le_3": "order <= 3",
               "hgb": "HistGradientBoosting"}


def approx_rows(cfg: dict) -> list:
    h = approx_hash(cfg)
    return sorted((r for r in read_jsonl(stage_dir(cfg) / "approx.jsonl") if r["approx_hash"] == h),
                  key=lambda r: (r["family"], r["index"]))


def approx_summary(rows: list) -> list:
    """[(family, n, {model: (mean, sd)})] of test accuracies."""
    out = []
    for fam in FAMILY_CODE:
        rs = [r for r in rows if r["family"] == fam]
        if not rs:
            continue
        stats = {}
        for m in MODEL_COLS:
            v = np.array([r["models"][m]["test_acc"] for r in rs if m in r["models"]])
            stats[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"))
        out.append((fam, len(rs), stats))
    return out


def run_approx_table(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    if "approx" not in cfg:
        raise SystemExit(f"{cfg['_config_path']} has no approx section (use configs/structure_pilot.yaml)")
    from ..vqc import _init_worker
    a = cfg["approx"]
    h = approx_hash(cfg)
    path = stage_dir(cfg) / "approx.jsonl"
    have = {(r["family"], r["index"]) for r in read_jsonl(path) if r["approx_hash"] == h}
    jobs = [(cfg, fam, i, h) for fam in a["families"] for i in range(int(a["families"][fam]["n_boundaries"]))
            if (fam, i) not in have]
    print(f"approx-table: {len(jobs)} boundaries to fit ({workers} worker(s)); {len(have)} already done", flush=True)

    def on_result(row):
        append_jsonl(path, row)
        m = row["models"]
        print(f"  {row['family']:6s} {row['index']:2d}  " + "  ".join(f"{k} {m[k]['test_acc']:.3f}" for k in MODEL_COLS)
              + f"  ({row['job_s']:.0f} s)", flush=True)

    started = execute(_approx_job, jobs, workers, on_result, deadline_from_hours(stop_after_hours), _init_worker) if jobs else 0
    write_approx_table(cfg)
    return len(jobs) - started


def _p(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * PTS:.1f}"


def _units_text(units: list, n: int) -> str:
    """Feature sets of a boundary's tanh units; units that all use every feature are summarized."""
    feats = [list(u["features"]) for u in units]
    if all(sorted(f) == list(range(n)) for f in feats):
        return f"{len(feats)} units, each on all {n} features"
    return " ".join("{" + ",".join(map(str, f)) + "}" for f in feats)


def write_approx_table(cfg: dict) -> None:
    rows = approx_rows(cfg)
    if not rows:
        return
    d = stage_dir(cfg)
    a = cfg["approx"]
    summary = approx_summary(rows)
    s_head = ["family", "boundaries"] + [MODEL_NAMES[m] + " (%)" for m in MODEL_COLS]
    s_rows = [[fam, k] + [f"{_p(stats[m][0])} ± {_p(stats[m][1])}" for m in MODEL_COLS] for fam, k, stats in summary]
    b_head = ["family", "index", "units (features)", "test positive %"] + [MODEL_NAMES[m] + " (%)" for m in MODEL_COLS] + \
             [f"C {m}" for m in MODEL_COLS[:3]]
    b_rows = [[r["family"], r["index"], _units_text(r["params"]["units"], int(cfg["n_qubits"])),
               _p(r["positive_fraction"]["test"])] + [_p(r["models"][m]["test_acc"]) for m in MODEL_COLS] +
              [f"{r['models'][m]['C']:g}" for m in MODEL_COLS[:3]] for r in rows]
    write_csv(d / "tables" / "approx_table.csv", b_head, b_rows)
    lines = ["# Approximation of arbitrary boundaries by native models of limited interaction order", "",
             f"Test accuracy (%) on {a['n_test']} test points; {a['n_train']} training points, an independent "
             f"validation draw of {a['n_val']} points for C (logistic models) and the HistGradientBoosting grid. "
             "Native columns: cos x_i and sin x_i - 2/pi and their products (order <= k: all products over <= k "
             "features). Labels: score > median. Boundary families: see `src/structure/approx.py`; settings in "
             "`approx`.", "",
             markdown_table(s_head, s_rows), "", "## Every boundary", "", markdown_table(b_head, b_rows), ""]
    (d / "approx_table.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"approx-table -> {rel(d / 'approx_table.md')}, {rel(d / 'tables' / 'approx_table.csv')}", flush=True)
