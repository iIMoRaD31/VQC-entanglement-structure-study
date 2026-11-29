"""Classical baselines: logistic regression, RBF-SVM and an additive spline model.

Every model is fitted on the training split, its hyperparameters are chosen on the validation split
(ties go to the earlier grid entry: smaller C, then smaller gamma), and test accuracy is reported.
  LR        StandardScaler -> LogisticRegression(C)
  RBF-SVM   StandardScaler -> SVC(rbf, C, gamma)
  additive  SplineTransformer(degree, n_knots) per feature -> LogisticRegression(C)
svm_lr_gap = SVM - LR and interaction_gap = SVM - additive (test accuracy).
Additive ceiling per task: the additive model fitted on one large draw and scored on a second
independent draw of the same size, best over the C grid.

The full validation-accuracy grids (LR per C, SVM per C x gamma, additive per C) of every (task, seed)
go to classical_grid.jsonl and tables/classical_grid_val.csv. A chosen value at a grid edge is
"tie-driven" if the inward neighbour (the next value of that hyperparameter, the others fixed) is
within classical.edge_tie_points validation points of it, otherwise a "true edge"
(tables/classical_grid_edges.csv). None of this touches any VQC result.

SVM time limit (classical.svm_fit_timeout_s, main configs only): every SVM grid point is fitted in its
own process; a fit over the limit is terminated, excluded from the selection and recorded
(svm.timed_out in classical.jsonl, timed_out in classical_grid.jsonl). The selection among the finished
points keeps the same tie-break. Without the setting (pilot configs) the fits run in-process as before.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC

from .common import append_jsonl, deadline_from_hours, execute, read_jsonl, stage_dir, write_csv
from .data import ceiling_draw, ensure_reference, make_design, make_split

MODELS = ("lr", "svm", "additive")
PTS = 100.0


def _lr(cfg, C):
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(C=C, max_iter=int(cfg["classical"]["lr_max_iter"])))])


def _svm(cfg, C, gamma):
    c = cfg["classical"]
    return Pipeline([("scale", StandardScaler()),
                     ("svm", SVC(C=C, gamma=gamma, kernel="rbf", cache_size=float(c["svm_cache_mb"]),
                                 max_iter=int(c["svm_max_iter"])))])


def _additive(cfg, C):
    c = cfg["classical"]
    return Pipeline([("spline", SplineTransformer(degree=int(c["spline_degree"]), n_knots=int(c["spline_knots"]))),
                     ("lr", LogisticRegression(C=C, max_iter=int(c["lr_max_iter"])))])


def grids(cfg: dict) -> dict:
    c = cfg["classical"]
    lr_C = [float(v) for v in c["lr_C"]]
    svm = [{"C": float(C), "gamma": float(g)} for C in sorted(c["svm_C"]) for g in sorted(c["svm_gamma"])]
    return {"lr": [{"C": C} for C in sorted(lr_C)], "svm": svm, "additive": [{"C": C} for C in sorted(lr_C)]}


def select(make, grid: list, splits: dict) -> dict:
    """Fit every grid point on train, keep the best validation accuracy (first one on ties).

    Also returns the validation accuracy of every grid point ("grid_val")."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    best, n_warn, scores = None, 0, []
    for params in grid:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = make(**params).fit(Xtr, ytr)
        n_warn += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        val = float(model.score(Xva, yva))
        scores.append({**params, "val_acc": val})
        if best is None or val > best["val_acc"]:
            best = {"params": params, "val_acc": val, "model": model}
    m = best.pop("model")
    best["train_acc"] = float(m.score(Xtr, ytr))
    best["test_acc"] = float(m.score(Xte, yte))
    best["convergence_warnings"] = n_warn
    best["grid_val"] = scores
    return best


def select_from_results(grid: list, results: dict) -> dict:
    """Selection over finished fits: results[i] = the fit result of grid[i] ({"status": "ok", val_acc,
    train_acc, test_acc, convergence_warnings} or {"status": "timed out"}). Timed-out points are excluded;
    ties keep the earlier grid entry (smaller C, then smaller gamma), as in select()."""
    best, scores, timed_out, n_warn = None, [], [], 0
    for i, params in enumerate(grid):
        r = results[i]
        if r["status"] == "timed out":
            timed_out.append(dict(params))
            continue
        if r["status"] != "ok":
            raise RuntimeError(f"fit {params} failed: {r.get('error')}")
        n_warn += int(r.get("convergence_warnings", 0))
        scores.append({**params, "val_acc": float(r["val_acc"])})
        if best is None or r["val_acc"] > best["val_acc"]:
            best = {"params": dict(params), "val_acc": float(r["val_acc"]), "train_acc": float(r["train_acc"]),
                    "test_acc": float(r["test_acc"])}
    if best is None:
        raise RuntimeError(f"every one of the {len(grid)} fits timed out")
    best["convergence_warnings"] = n_warn
    best["grid_val"] = scores
    best["timed_out"] = timed_out
    return best


def select_svm_timed(cfg: dict, grid: list, splits: dict, workers: int) -> dict:
    """SVM selection with a per-fit time limit: every grid point in its own process (at most `workers`)."""
    from .gridcheck import _fit_child, run_with_time_limits      # lazy: gridcheck imports this module
    timeout = float(cfg["classical"]["svm_fit_timeout_s"])
    results = {}
    items = [(i, ("svm", params, splits, cfg["classical"])) for i, params in enumerate(grid)]
    run_with_time_limits(_fit_child, items, workers, lambda k, r: results.__setitem__(k, r), lambda k: timeout)
    return select_from_results(grid, results)


def edge_flags(params: dict, grid: list) -> dict:
    """For each hyperparameter, whether the chosen value is the smallest or largest in the grid."""
    out = {}
    for key, value in params.items():
        values = sorted({g[key] for g in grid})
        out[key] = "low" if value == values[0] else ("high" if value == values[-1] else "")
    return out


def classify_edges(scores: list, selected: dict, tie_points: float) -> list:
    """Edge classification of one model's selection.

    scores: [{param: value, ..., "val_acc": a}] for every grid point; selected: the chosen params.
    For every hyperparameter whose chosen value is the smallest or largest of its grid, compare with the
    inward neighbour (next value inwards, the other hyperparameters fixed): "tie-driven" if the neighbour's
    validation accuracy is within tie_points accuracy points of the chosen one, else "true edge"."""
    keys = list(selected)
    val_at = {tuple(float(sc[k]) for k in keys): float(sc["val_acc"]) for sc in scores}
    chosen = tuple(float(selected[k]) for k in keys)
    v_sel = val_at[chosen]
    out = []
    for i, key in enumerate(keys):
        values = sorted({float(sc[key]) for sc in scores})
        if len(values) < 2:
            continue
        v = float(selected[key])
        if v == values[0]:
            side, inward = "low", values[1]
        elif v == values[-1]:
            side, inward = "high", values[-2]
        else:
            continue
        v_in = val_at.get(tuple(inward if j == i else chosen[j] for j in range(len(keys))))
        if v_in is None:     # the inward neighbour timed out: no comparison possible
            out.append({"param": key, "side": side, "selected_value": v, "inward_value": inward,
                        "val_acc_selected": v_sel, "val_acc_inward": "", "diff_points": "",
                        "classification": "edge (inward neighbour timed out)"})
            continue
        diff = (v_sel - v_in) * PTS
        out.append({"param": key, "side": side, "selected_value": v, "inward_value": inward,
                    "val_acc_selected": v_sel, "val_acc_inward": v_in, "diff_points": diff,
                    "classification": "tie-driven" if diff <= float(tie_points) + 1e-9 else "true edge"})
    return out


def grid_tables(cfg: dict, grid_rows: list) -> tuple:
    """(grid header, grid rows, edge header, edge rows) for classical_grid_val.csv / classical_grid_edges.csv."""
    tie = float(cfg["classical"]["edge_tie_points"])
    g_head = ["task", "seed", "n_train", "model", "C", "gamma", "val_acc", "selected"]
    e_head = ["task", "seed", "model", "param", "side", "selected_value", "inward_value", "val_acc_selected",
              "val_acc_inward", "diff_points", "classification"]
    g_rows, e_rows = [], []
    for r in sorted(grid_rows, key=lambda r: (r["task"], r["seed"])):
        for m in MODELS:
            sel = r["selected"][m]
            for sc in r["grid_val"][m]:
                is_sel = all(float(sc[k]) == float(v) for k, v in sel.items())
                g_rows.append([r["task"], r["seed"], r["n_train"], m, sc["C"], sc.get("gamma", ""), sc["val_acc"], int(is_sel)])
            for e in classify_edges(r["grid_val"][m], sel, tie):
                e_rows.append([r["task"], r["seed"], m, e["param"], e["side"], e["selected_value"], e["inward_value"],
                               e["val_acc_selected"], e["val_acc_inward"],
                               round(e["diff_points"], 6) if e["diff_points"] != "" else "", e["classification"]])
    return g_head, g_rows, e_head, e_rows


def write_grid_tables(cfg: dict) -> None:
    """Writes tables/classical_grid_val.csv and tables/classical_grid_edges.csv and prints the true edges."""
    d = stage_dir(cfg)
    rows = read_jsonl(d / "classical_grid.jsonl")
    if not rows:
        return
    g_head, g_rows, e_head, e_rows = grid_tables(cfg, rows)
    write_csv(d / "tables" / "classical_grid_val.csv", g_head, g_rows)
    write_csv(d / "tables" / "classical_grid_edges.csv", e_head, e_rows)
    true = [e for e in e_rows if e[-1] == "true edge"]
    tie = sum(1 for e in e_rows if e[-1] == "tie-driven")
    print(f"grid tables: {len(g_rows)} grid points, {len(e_rows)} edge selections ({tie} tie-driven, {len(true)} true "
          f"edges, {len(e_rows) - tie - len(true)} next to a timed-out fit) -> tables/classical_grid_val.csv, "
          f"tables/classical_grid_edges.csv", flush=True)
    for e in true:
        print(f"  true edge: {e[0]:10s} seed {e[1]:4d} {e[2]:8s} {e[3]} {e[4]} ({e[5]}; inward {e[6]} is "
              f"{e[9]:.2f} validation points lower)", flush=True)
    for r in rows:
        if r.get("timed_out"):
            fits = ", ".join(f"C={q['C']:g} gamma={q['gamma']:g}" for q in r["timed_out"])
            print(f"  timed-out SVM fits: {r['task']:10s} seed {r['seed']:4d}: {len(r['timed_out'])} ({fits})", flush=True)


def classical_job(payload: tuple) -> dict:
    """payload = (cfg, ref, task, seed, n_train, models[, svm_workers]); svm_workers is used only with a
    time limit (classical.svm_fit_timeout_s): the SVM grid is then fitted in that many parallel processes."""
    cfg, ref, task, seed, n_train, models = payload[:6]
    svm_workers = payload[6] if len(payload) > 6 else 1
    timed = cfg["classical"].get("svm_fit_timeout_s") is not None
    design = make_design(cfg)
    t0 = time.perf_counter()
    splits = make_split(cfg, design, ref, task, seed, n_train=n_train)
    g = grids(cfg)
    makers = {"lr": lambda C: _lr(cfg, C), "svm": lambda C, gamma: _svm(cfg, C, gamma),
              "additive": lambda C: _additive(cfg, C)}
    row = {"task": task, "seed": int(seed), "n_train": int(len(splits["train"][1])), "grid_val": {}}
    for name in models:
        if name == "svm" and timed:
            res = select_svm_timed(cfg, g[name], splits, svm_workers)
        else:
            res = select(makers[name], g[name], splits)
        row["grid_val"][name] = res.pop("grid_val")
        row[name] = {**res, "edge": edge_flags(res["params"], g[name])}
    if {"lr", "svm", "additive"} <= set(models):
        row["svm_lr_gap"] = row["svm"]["test_acc"] - row["lr"]["test_acc"]
        row["interaction_gap"] = row["svm"]["test_acc"] - row["additive"]["test_acc"]
    row["seconds"] = time.perf_counter() - t0
    return row


def ceiling_job(payload: tuple) -> dict:
    cfg, ref, task = payload
    design = make_design(cfg)
    t0 = time.perf_counter()
    Xa, ya = ceiling_draw(cfg, design, ref, task, 0)
    Xb, yb = ceiling_draw(cfg, design, ref, task, 1)
    per_C = {}
    for params in grids(cfg)["additive"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = _additive(cfg, params["C"]).fit(Xa, ya)
        per_C[str(params["C"])] = float(model.score(Xb, yb))
    best_C = max(per_C, key=lambda k: (per_C[k], -float(k)))
    return {"task": task, "ceiling_acc": per_C[best_C], "best_C": float(best_C), "per_C": per_C,
            "size": int(cfg["classical"]["ceiling_size"]), "seconds": time.perf_counter() - t0}


def _init_worker():
    try:
        from threadpoolctl import threadpool_limits
        global _LIMITS
        _LIMITS = threadpool_limits(1)
    except ImportError:
        pass


def _run_pool(fn, payloads: list, workers: int, on_result, deadline=None) -> int:
    return execute(fn, payloads, workers, on_result, deadline, _init_worker) if payloads else 0


def run_classical(cfg: dict, workers: int = 1, tasks=None, seeds=None, stop_after_hours: float | None = None) -> None:
    """Baselines per (task, seed), additive ceilings per task and (if enabled) the SVM learning curve.

    Resumable: results/<stage>/classical.jsonl, classical_grid.jsonl, ceiling.jsonl and
    learning_curve.jsonl hold one line per finished job; finished jobs are skipped on a rerun. A
    (task, seed) present in classical.jsonl but not in classical_grid.jsonl (results made before the
    grids were stored) is recomputed for its grid only: its classical.jsonl line is kept unchanged, and
    the grid line records whether the recomputed selection and test accuracies match the stored ones.
    """
    design = make_design(cfg)
    ref = ensure_reference(cfg, design)
    d = stage_dir(cfg)
    tasks = list(tasks or cfg["data"]["tasks"])
    seeds = [int(s) for s in (seeds or cfg["seeds"])]
    unknown = [t for t in tasks if t not in cfg["data"]["tasks"]]
    if unknown:
        raise ValueError(f"tasks not in the config: {unknown}")

    base_path, grid_path = d / "classical.jsonl", d / "classical_grid.jsonl"
    ceil_path, lc_path = d / "ceiling.jsonl", d / "learning_curve.jsonl"
    stored = {(r["task"], r["seed"]): r for r in read_jsonl(base_path)}
    done_grid = {(r["task"], r["seed"]) for r in read_jsonl(grid_path)}
    timed = cfg["classical"].get("svm_fit_timeout_s") is not None
    jobs = [(cfg, ref, t, s, None, MODELS, workers) for t in tasks for s in seeds
            if (t, s) not in stored or (t, s) not in done_grid]
    n_grid_only = sum(1 for j in jobs if (j[2], j[3]) in stored)
    done_c = {r["task"] for r in read_jsonl(ceil_path)}
    cjobs = [(cfg, ref, t) for t in tasks if t not in done_c]
    lc = cfg["classical"]["learning_curve"]
    ljobs = []
    if lc.get("enabled"):
        done_l = {(r["task"], r["seed"], r["n_train"]) for r in read_jsonl(lc_path)}
        ljobs = [(cfg, ref, t, int(s), int(n), ("svm",)) for t in lc["tasks"] for s in lc["seeds"] for n in lc["n_train"]
                 if (t, int(s), int(n)) not in done_l]
    print(f"classical: {len(jobs)} baseline jobs ({n_grid_only} of them only to store the validation grids of "
          f"existing results), {len(cjobs)} ceiling jobs, {len(ljobs)} learning-curve jobs to run ({workers} worker(s))",
          flush=True)

    def on_base(row):
        key = (row["task"], row["seed"])
        grid = row.pop("grid_val")
        match = None
        if key in stored:
            old = stored[key]
            match = all(old[m]["params"] == row[m]["params"] and abs(old[m]["test_acc"] - row[m]["test_acc"]) < 1e-12
                        for m in MODELS)
            if not match:
                print(f"  WARNING {row['task']} seed {row['seed']}: the recomputed selection differs from classical.jsonl "
                      f"(stored line kept; grid line marked matches_stored = false)", flush=True)
        else:
            append_jsonl(base_path, row)
        if key not in done_grid:
            append_jsonl(grid_path, {"task": row["task"], "seed": row["seed"], "n_train": row["n_train"],
                                     "grid_val": grid, "selected": {m: row[m]["params"] for m in MODELS},
                                     "timed_out": row["svm"].get("timed_out", []), "matches_stored": match})
        print(f"  {row['task']:10s} seed {row['seed']:4d}  LR {row['lr']['test_acc']:.4f}  SVM {row['svm']['test_acc']:.4f}"
              f"  additive {row['additive']['test_acc']:.4f}  ({row['seconds']:.0f} s"
              + (f"; {len(row['svm']['timed_out'])} SVM fit(s) timed out" if row["svm"].get("timed_out") else "") + ")"
              + ("" if match is None else f"  [grid only; matches stored: {match}]"), flush=True)

    def on_ceil(row):
        append_jsonl(ceil_path, row)
        print(f"  ceiling {row['task']:10s} {row['ceiling_acc']:.4f} (C = {row['best_C']}, {row['seconds']:.0f} s)", flush=True)

    def on_lc(row):
        row.pop("grid_val", None)
        append_jsonl(lc_path, row)
        print(f"  learning curve {row['task']:8s} seed {row['seed']} n_train {row['n_train']:6d}"
              f"  SVM {row['svm']['test_acc']:.4f}  ({row['seconds']:.0f} s)", flush=True)

    deadline = deadline_from_hours(stop_after_hours)
    # With an SVM time limit the baseline jobs run one at a time in this process and each job fits its
    # SVM grid in `workers` parallel processes (no process pool inside a process pool).
    started = (_run_pool(classical_job, jobs, 1 if timed else workers, on_base, deadline)
               + _run_pool(ceiling_job, cjobs, workers, on_ceil, deadline)
               + _run_pool(classical_job, ljobs, workers, on_lc, deadline))
    write_grid_tables(cfg)
    left = len(jobs) + len(cjobs) + len(ljobs) - started
    if left:
        print(f"classical: stopped at the {stop_after_hours} h limit with {left} job(s) left; rerun the same command "
              f"to continue (finished jobs are skipped)", flush=True)
    else:
        print("classical: done", flush=True)
