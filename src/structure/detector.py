"""The classical structure detector, the interaction-order profile, and the detector-check command.

Detector (training split and labels only; config `detector`, `native`):
  start from the additive model (the 2n native columns) fitted by L2 logistic regression (C = detector.C);
  candidates = every pair and triple (detector.max_order) not contained in an already accepted candidate;
  at each step every open candidate's columns are added to the current model and the 5-fold
  cross-validated log-loss is computed on fixed folds (StratifiedKFold, shuffled, detector.fold_seed;
  the same folds for every candidate, so improvements are paired per fold). The candidate with the
  largest mean improvement (the first one in candidate order on ties: pairs, then triples, each in
  lexicographic order) is accepted only if its mean improvement exceeds
  max(detector.min_improvement, detector.se_multiplier x its standard error over the folds); the search
  stops at the first rejection or after detector.max_steps steps. Detected groups = connected components
  (size > 1) of the accepted candidates. Never retuned with any VQC result.
Profile (per task and seed): test accuracy of native logistic models of order 1, <= 2 and <= 3 (C chosen
on the validation split, first maximum in ascending C) and of HistGradientBoosting on the raw features
(learning rate x max_leaf_nodes chosen on the validation split, first maximum in grid order).

detector-check (classical only) runs both on the 12 structure tasks with the seeds of every config in
detector_check.structure_configs and on the main study's tasks (read only from its configs and stored
references) with detector_check.main_study_seeds. One JSON line per (family, task, seed) in the shared
store (config detector_store), resumable; rows are keyed by the hashes of the data, the detector and the
profile settings, so the pilot runner and the lock use only rows made with their own settings.
"""
from __future__ import annotations

import itertools
import math
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..common import (append_jsonl, canonical_hash, deadline_from_hours, execute, markdown_table, read_jsonl, rel,
                      stage_dir, study_path, write_csv)
from ..data import make_split
from .config import CLI, check_shared, load_structure_config
from .native import additive_block, group_block, n_columns, native_parts, order_matrix
from .spec import (main_study_context, main_study_data_hash, main_study_truth, structure_context, structure_split,
                   task_data_hash, true_pairs)
from .topology import components

PTS = 100.0


def detector_hash(cfg: dict) -> str:
    return canonical_hash({"detector": cfg["detector"], "native": cfg["native"], "n_qubits": cfg["n_qubits"]})


def profile_hash(cfg: dict) -> str:
    return canonical_hash({"profile": cfg["profile"], "native": cfg["native"], "n_qubits": cfg["n_qubits"]})


def make_lr(C: float, solver: str, max_iter: int, standardize: bool):
    lr = LogisticRegression(C=float(C), solver=solver, max_iter=int(max_iter))
    return Pipeline([("scale", StandardScaler()), ("lr", lr)]) if standardize else lr


def _fit(make, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        m = make().fit(X, y)
    return m, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def fold_losses(X: np.ndarray, y: np.ndarray, folds: list, make) -> tuple:
    out, n_warn = [], 0
    for tr, va in folds:
        m, w = _fit(make, X[tr], y[tr])
        n_warn += w
        out.append(log_loss(y[va], m.predict_proba(X[va])[:, 1], labels=[0, 1]))
    return np.asarray(out), n_warn


def candidates(n: int, max_order: int) -> list:
    return [tuple(c) for k in range(2, int(max_order) + 1) for c in itertools.combinations(range(n), k)]


def detected_groups(accepted: list, n: int) -> list:
    edges = [(c[k], c[k + 1]) for c in accepted for k in range(len(c) - 1)]   # a path spans each candidate
    return [g for g in components(edges, n) if len(g) > 1]


def pair_scores(detected: list, truth: list) -> tuple:
    """(precision, recall) of the pairs within detected groups against the pairs within true groups;
    None where the denominator is empty."""
    d, t = true_pairs(detected), true_pairs(truth)
    precision = len(d & t) / len(d) if d else None
    recall = len(d & t) / len(t) if t else None
    return precision, recall


def detect(X: np.ndarray, y: np.ndarray, dcfg: dict, ncfg: dict) -> dict:
    t0 = time.perf_counter()
    X, y = np.asarray(X, dtype=float), np.asarray(y).astype(int)
    assert X.ndim == 2 and len(X) == len(y) and set(np.unique(y)) <= {0, 1}
    n = X.shape[1]
    C_, S_ = native_parts(X)
    base = additive_block(C_, S_)
    folds = list(StratifiedKFold(int(dcfg["folds"]), shuffle=True, random_state=int(dcfg["fold_seed"])).split(X, y))

    def make():
        return make_lr(dcfg["C"], dcfg["solver"], dcfg["lr_max_iter"], bool(ncfg["standardize"]))

    cands = candidates(n, int(dcfg["max_order"]))
    blocks = {c: group_block(C_, S_, c) for c in cands}
    current, accepted, steps = [base], [], []
    loss, n_warn = fold_losses(base, y, folds, make)
    initial = float(loss.mean())
    k = int(dcfg["folds"])
    for step in range(1, int(dcfg["max_steps"]) + 1):
        open_ = [c for c in cands if not any(set(c) <= set(a) for a in accepted)]
        if not open_:
            steps.append({"step": step, "stopped": "no candidates left"})
            break
        Xc = np.hstack(current)
        evals = []
        for c in open_:
            new, w = fold_losses(np.hstack([Xc, blocks[c]]), y, folds, make)
            n_warn += w
            imp = loss - new
            evals.append((float(imp.mean()), float(imp.std(ddof=1) / math.sqrt(k)), c, new, imp))
        mean, se, c, new, imp = max(evals, key=lambda e: e[0])          # first maximum in candidate order
        threshold = max(float(dcfg["min_improvement"]), float(dcfg["se_multiplier"]) * se)
        ok = mean > threshold
        ranked = sorted(evals, key=lambda e: -e[0])
        steps.append({"step": step, "candidate": list(c), "mean_improvement": mean, "se": se, "threshold": threshold,
                      "accepted": bool(ok), "per_fold_improvement": imp.tolist(), "n_open": len(open_),
                      "runners_up": [{"candidate": list(e[2]), "mean_improvement": e[0], "se": e[1]} for e in ranked[1:4]]})
        if not ok:
            break
        accepted.append(c)
        current.append(blocks[c])
        loss = new
    groups = detected_groups(accepted, n)
    return {"accepted": [{"candidate": list(s["candidate"]), "mean_improvement": s["mean_improvement"], "se": s["se"]}
                         for s in steps if s.get("accepted")],
            "steps": steps, "detected_groups": groups, "initial_cv_logloss": initial,
            "final_cv_logloss": float(loss.mean()), "convergence_warnings": n_warn,
            "detector_seconds": time.perf_counter() - t0}


def order_profile(splits: dict, pcfg: dict, ncfg: dict) -> dict:
    """Validation-selected native logistic models of order <= k (k in pcfg.orders) and HistGradientBoosting."""
    t0 = time.perf_counter()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    out = {}
    for order in [int(v) for v in pcfg["orders"]]:
        M = {s: order_matrix(X, order) for s, X in (("train", Xtr), ("val", Xva), ("test", Xte))}
        assert M["train"].shape[1] == n_columns(Xtr.shape[1], order)
        best, grid, n_warn = None, [], 0
        for C in sorted(float(v) for v in pcfg["C"]):
            m, w = _fit(lambda C=C: make_lr(C, pcfg["solver"], pcfg["lr_max_iter"], bool(ncfg["standardize"])),
                        M["train"], ytr)
            n_warn += w
            v = float(m.score(M["val"], yva))
            grid.append({"C": C, "val_acc": v})
            if best is None or v > best[0]:
                best = (v, C, m)
        v, C, m = best
        out[f"order_le_{order}"] = {"C": C, "val_acc": v, "test_acc": float(m.score(M["test"], yte)),
                                    "train_acc": float(m.score(M["train"], ytr)), "n_columns": int(M["train"].shape[1]),
                                    "grid_val": grid, "convergence_warnings": n_warn}
    h = pcfg["hgb"]
    best, grid = None, []
    for lr_ in [float(v) for v in h["learning_rate"]]:
        for leaves in [int(v) for v in h["max_leaf_nodes"]]:
            m = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=int(h["max_iter"]),
                                               early_stopping=False, random_state=int(h["random_state"])).fit(Xtr, ytr)
            v = float(m.score(Xva, yva))
            grid.append({"learning_rate": lr_, "max_leaf_nodes": leaves, "val_acc": v})
            if best is None or v > best[0]:
                best = (v, {"learning_rate": lr_, "max_leaf_nodes": leaves}, m)
    v, params, m = best
    out["hgb"] = {"params": params, "val_acc": v, "test_acc": float(m.score(Xte, yte)),
                  "train_acc": float(m.score(Xtr, ytr)), "grid_val": grid}
    out["seconds"] = time.perf_counter() - t0
    return out


# ----------------------------------------------------------------------------- detector-check

def _check_job(payload: tuple) -> dict:
    family, cfg, data_cfg, ref, spec_or_task, seed, truth, hashes = payload
    t0 = time.perf_counter()
    if family == "structure":
        task = spec_or_task["name"]
        splits = structure_split(data_cfg, spec_or_task, ref, seed)
    else:
        from ..data import make_design
        task = spec_or_task
        splits = make_split(data_cfg, make_design(data_cfg), ref, task, seed)
    X, y = splits["train"]
    det = detect(X, y, cfg["detector"], cfg["native"])
    exact = {tuple(g) for g in det["detected_groups"]} == {tuple(g) for g in truth}
    precision, recall = pair_scores(det["detected_groups"], truth)
    prof = order_profile(splits, cfg["profile"], cfg["native"])
    return {"family": family, "task": task, "seed": int(seed), "n_train": int(len(y)), **hashes, "true_groups": truth,
            **det, "exact": bool(exact), "pair_precision": precision, "pair_recall": recall, "profile": prof,
            "job_s": time.perf_counter() - t0}


def store_path(cfg: dict):
    p = study_path(cfg["detector_store"])
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def row_key(row: dict) -> tuple:
    return (row["family"], row["task"], int(row["seed"]), row["data_hash"], row["detector_hash"], row["profile_hash"])


def detection_lookup(cfg: dict, specs: dict, tasks: list, seeds: list) -> dict:
    """{(task, seed): row} of structure tasks from the store, made with this config's data, detector and
    profile settings. Raises with the missing pairs (run detector-check first)."""
    rows = {row_key(r): r for r in read_jsonl(store_path(cfg))}
    out, missing = {}, []
    dh, ph = detector_hash(cfg), profile_hash(cfg)
    for seed in seeds:
        for task in tasks:
            key = ("structure", task, int(seed), task_data_hash(cfg, specs[task]), dh, ph)
            if key in rows:
                out[(task, int(seed))] = rows[key]
            else:
                missing.append((task, int(seed)))
    if missing:
        raise RuntimeError(f"{len(missing)} detection(s) missing in {cfg['detector_store']} for {cfg['_config_path']}, "
                           f"e.g. {missing[:4]}: run  {CLI} detector-check --config configs/structure_pilot.yaml  first "
                           "(its detector_check.structure_configs must list this config)")
    return out


def check_jobs(cfg: dict) -> tuple:
    """(payloads, expected keys) of detector-check."""
    dc = cfg["detector_check"]
    dh, ph = detector_hash(cfg), profile_hash(cfg)
    payloads, notes = [], []
    seeds = []
    for path in dc["structure_configs"]:
        other = cfg if path == cfg["_config_path"] else load_structure_config(path)
        check_shared(cfg, other)
        seeds += [int(s) for s in other["seeds"] if int(s) not in seeds]
    specs, _, ref = structure_context(cfg)
    for seed in seeds:
        for task, spec in specs.items():
            hashes = {"data_hash": task_data_hash(cfg, spec), "detector_hash": dh, "profile_hash": ph,
                      "source": cfg["_config_path"]}
            payloads.append(("structure", cfg, cfg, ref, spec, seed, spec["groups"], hashes))
    for path in dc["main_study_configs"]:
        b, design, bref, how = main_study_context(path)
        notes.append(f"{path}: reference {how}")
        for task in [t for t in dc["main_study_tasks"] if t in b["data"]["tasks"]]:
            for seed in [int(s) for s in dc["main_study_seeds"]]:
                hashes = {"data_hash": main_study_data_hash(b, task), "detector_hash": dh, "profile_hash": ph,
                          "source": path}
                payloads.append(("main_study", cfg, b, bref, task, seed, main_study_truth(design, task), hashes))
    return payloads, notes


def run_detector_check(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    if "detector_check" not in cfg:
        raise SystemExit(f"{cfg['_config_path']} has no detector_check section (use configs/structure_pilot.yaml)")
    from ..vqc import _init_worker
    path = store_path(cfg)
    payloads, notes = check_jobs(cfg)
    for line in notes:
        print(f"  {line}", flush=True)
    have = {row_key(r) for r in read_jsonl(path)}

    def key_of(p):
        task = p[4]["name"] if p[0] == "structure" else p[4]
        return (p[0], task, int(p[5]), p[7]["data_hash"], p[7]["detector_hash"], p[7]["profile_hash"])

    todo = [p for p in payloads if key_of(p) not in have]
    print(f"detector-check: {len(payloads)} (family, task, seed) jobs, {len(payloads) - len(todo)} already in "
          f"{rel(path)}, {len(todo)} to run ({workers} worker(s))", flush=True)
    done = [0]

    def on_result(row):
        append_jsonl(path, row)
        done[0] += 1
        groups = ", ".join("{" + ",".join(map(str, g)) + "}" for g in row["detected_groups"]) or "none"
        p = row["profile"]
        print(f"  [{done[0]}/{len(todo)}] {row['family']:10s} {row['task']:10s} seed {row['seed']:4d}  detected {groups:22s}"
              f" exact {str(row['exact']):5s}  order<=1/2/3 {p['order_le_1']['test_acc']:.3f}/{p['order_le_2']['test_acc']:.3f}/"
              f"{p['order_le_3']['test_acc']:.3f}  HGB {p['hgb']['test_acc']:.3f}  ({row['job_s']:.0f} s)", flush=True)

    deadline = deadline_from_hours(stop_after_hours)
    started = execute(_check_job, todo, workers, on_result, deadline, _init_worker) if todo else 0
    left = len(todo) - started
    write_detector_report(cfg)
    if left:
        print(f"detector-check: stopped at the time limit with {left} job(s) left; rerun the same command", flush=True)
    return left


def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, g)) + "}" for g in groups) or "none"


def _pct(v) -> str:
    return "n/a" if v is None else f"{v * PTS:.1f}"


def summarize_rows(rows: list) -> dict:
    """Exact-match rates and expectation checks used by the detector-check report and the pilot report."""
    st = [r for r in rows if r["family"] == "structure"]
    ms = [r for r in rows if r["family"] == "main_study"]
    by_task = {}
    for r in ms:
        by_task.setdefault(r["task"], []).append(r)
    expect = []
    for t in ("int_2", "int_3"):
        rs = by_task.get(t, [])
        expect.append((f"{t}: exact structure", sum(r["exact"] for r in rs), len(rs)))
    for t in ("int_1", "add_curved"):
        rs = by_task.get(t, [])
        expect.append((f"{t}: no interaction found", sum(not r["detected_groups"] for r in rs), len(rs)))
    for r_ in range(4, 9):
        rs = by_task.get(f"int_{r_}", [])
        expect.append((f"int_{r_}: blind (true group not recovered)", sum(not r["exact"] for r in rs), len(rs)))
    expect.append(("the 12 structure tasks: exact structure", sum(r["exact"] for r in st), len(st)))
    return {"structure": st, "main_study": ms, "expectations": expect}


def write_detector_report(cfg: dict) -> None:
    rows = read_jsonl(store_path(cfg))
    dh, ph = detector_hash(cfg), profile_hash(cfg)
    rows = sorted((r for r in rows if r["detector_hash"] == dh and r["profile_hash"] == ph),
                  key=lambda r: (r["family"] != "structure", r["task"], r["seed"]))
    if not rows:
        return
    d = stage_dir(cfg)
    head = ["family", "task", "seed", "true groups", "detected groups", "exact", "pair precision", "pair recall",
            "accepted (mean improvement ± SE)", "order 1", "order <= 2", "order <= 3", "HGB", "seconds"]
    table = []
    for r in rows:
        acc = "; ".join(f"{{{','.join(map(str, a['candidate']))}}} {a['mean_improvement']:.4f} ± {a['se']:.4f}"
                        for a in r["accepted"]) or "none"
        p = r["profile"]
        table.append([r["family"], r["task"], r["seed"], _g(r["true_groups"]), _g(r["detected_groups"]),
                      "yes" if r["exact"] else "no", _pct(r["pair_precision"]), _pct(r["pair_recall"]), acc,
                      _pct(p["order_le_1"]["test_acc"]), _pct(p["order_le_2"]["test_acc"]),
                      _pct(p["order_le_3"]["test_acc"]), _pct(p["hgb"]["test_acc"]), f"{r['job_s']:.0f}"])
    write_csv(d / "tables" / "detector_check.csv", head, table)
    s = summarize_rows(rows)
    lines = ["# Detector check (classical only)", "",
             f"Store: `{cfg['detector_store']}` ({len(rows)} rows with the current detector and profile settings). "
             "Detector and profile: `src/structure/detector.py` (rule in the module doc; settings in the config "
             "sections `detector`, `native`, `profile`). Accuracies in %; precision and recall over the pairs inside "
             "the detected and the true groups (n/a: empty).", "",
             "## Expectations (reported, not enforced)", "",
             markdown_table(["expectation", "met in", "of"], [[e, k, n] for e, k, n in s["expectations"]]), "",
             "The order <= 3 detector cannot see int_4..int_8: their interaction sits in a product of >= 4 cosines, "
             "which has no component on any pair or triple column.", ""]
    st = s["structure"]
    if st:
        by_seed = {}
        for r in st:
            by_seed.setdefault(r["seed"], []).append(r["exact"])
        lines += ["## Exact recovery on the 12 structure tasks, per seed", "",
                  markdown_table(["seed", "exact", "of"], [[k, sum(v), len(v)] for k, v in sorted(by_seed.items())]), ""]
    lines += ["## Every row", "", markdown_table(head, table), ""]
    (d / "detector_check.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"detector-check report -> {rel(d / 'detector_check.md')}, {rel(d / 'tables' / 'detector_check.csv')}", flush=True)
