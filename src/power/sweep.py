"""sweep: the detector power sweep (Part A1), classical only.

Plan: every interaction task x share w x flip probability p x seed x n_train, and every null task x p x
seed x n_train (no w). One unit of work = one detection: the frozen structure detector
(src.structure.detector.detect, settings `detector` and `native`, never retuned) on the first n of the
(task, seed, w, p) training draw, plus the test accuracy (1000 points, same label noise; also against the
clean labels) of three native logistic models with the detector's own model settings (`models`, the
detector's C, no validation split): (a) additive only, (b) additive + the detected groups' blocks,
(c) additive + the true groups' blocks.

Each finished unit is appended at once to results/power/sweep.jsonl (one JSON line); a rerun skips the
units already there; lines made with another config hash stop the run. --stop-after-hours: no new unit
starts after the limit. Requires the power lock (lock/power_lock.json) and a passing power selfcheck.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ..classical import _init_worker
from ..common import append_jsonl, config_hash, deadline_from_hours, execute, read_jsonl, rel, stage_dir
from ..structure.detector import detect, pair_scores
from ..structure.native import additive_block, group_block, native_parts
from .freq import detection_summary
from .tasks import array_hash, ensure_reference, power_context, sweep_data, true_groups

SWEEP_FILE = "sweep.jsonl"


def w_key(w):
    return None if w is None else round(float(w), 6)


def unit_key(task: str, w, p: float, seed: int, n: int) -> tuple:
    return (task, w_key(w), round(float(p), 6), int(seed), int(n))


def row_key(r: dict) -> tuple:
    return unit_key(r["task"], r["w"], r["p"], r["seed"], r["n_train"])


def plan(cfg: dict, ctx: dict) -> list:
    """[(task, w, p, seed, n)], largest n first (so the long units start early), D1's cells first among them."""
    sw = cfg["sweep"]
    units = []
    for n in [int(v) for v in sw["n_train"]]:
        for p in [float(v) for v in sw["flip_p"]]:
            for task in cfg["tasks"]["interaction"]:
                for w in [float(v) for v in sw["shares"]]:
                    units += [(task, w, p, int(s), n) for s in sw["seeds"]]
            for task in cfg["tasks"]["null_tasks"]:
                units += [(task, None, p, int(s), n) for s in sw["seeds"]]
    units.sort(key=lambda u: (-u[4], u[2], -(u[1] if u[1] is not None else -1.0)))
    return units


def native_accuracy(data: dict, groups, mcfg: dict) -> dict:
    """Native logistic model (additive block + the groups' blocks) fitted on the training prefix."""
    Xtr, ytr = data["train"]["X"], data["train"]["y"]
    Xte = data["test"]["X"]

    def matrix(X):
        C_, S_ = native_parts(X)
        return np.hstack([additive_block(C_, S_)] + [group_block(C_, S_, g) for g in groups])

    Mtr, Mte = matrix(Xtr), matrix(Xte)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LogisticRegression(C=float(mcfg["C"]), solver=mcfg["solver"], max_iter=int(mcfg["max_iter"])).fit(Mtr, ytr)
    return {"test_acc": float(m.score(Mte, data["test"]["y"])), "test_acc_clean": float(m.score(Mte, data["test"]["y_clean"])),
            "train_acc": float(m.score(Mtr, ytr)), "n_columns": int(Mtr.shape[1]),
            "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}


def sweep_job(payload: tuple) -> dict:
    cfg, ctx, ref, task, w, p, seed, n, chash = payload
    t0 = time.perf_counter()
    data = sweep_data(cfg, ctx, ref, task, w, p, seed, n)
    tr, te = data["train"], data["test"]
    truth = true_groups(ctx, task)
    det = detect(tr["X"], tr["y"], cfg["detector"], cfg["native"])
    summ = detection_summary(det, int(cfg["detector"]["max_steps"]))
    exact = {tuple(g) for g in det["detected_groups"]} == {tuple(g) for g in truth}
    precision, recall = pair_scores(det["detected_groups"], truth)
    models = {"additive": native_accuracy(data, [], cfg["models"]),
              "detected": native_accuracy(data, det["detected_groups"], cfg["models"]),
              "true": native_accuracy(data, truth, cfg["models"])}
    return {"task": task, "family": ctx["family"][task], "w": w_key(w), "p": float(p), "seed": int(seed), "n_train": int(n),
            "config_hash": chash, "true_groups": truth, **summ, "exact": bool(exact), "any_term": bool(det["accepted"]),
            "pair_precision": precision, "pair_recall": recall, "models": models,
            "flip_rate_train": float(tr["flipped"].mean()), "flip_rate_test": float(te["flipped"].mean()),
            "positive_fraction_train": float(tr["y"].mean()),
            "data_hash": array_hash(tr["X"], tr["y"], te["X"], te["y"]), "job_s": time.perf_counter() - t0}


def _weight(n: int) -> float:
    """Relative cost of a unit (the detector's cost grows about linearly with n_train)."""
    return float(n) + 100.0


def run_sweep(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    from .locking import require_power_lock, require_power_selfcheck
    require_power_selfcheck(cfg)
    require_power_lock(cfg)
    ctx = power_context(cfg)
    ref = ensure_reference(cfg, ctx)
    path = stage_dir(cfg) / SWEEP_FILE
    chash = config_hash(cfg)
    existing = read_jsonl(path)
    other = [r for r in existing if r.get("config_hash") != chash]
    if other:
        raise RuntimeError(f"{rel(path)} holds {len(other)} row(s) made with another config; move the file aside first")
    done = {row_key(r) for r in existing}
    units = plan(cfg, ctx)
    todo = [u for u in units if unit_key(*u) not in done]
    print(f"sweep: {len(units)} detections in the plan, {len(units) - len(todo)} done, {len(todo)} to run "
          f"({workers} worker(s), one thread each) -> {rel(path)}", flush=True)
    if not todo:
        return 0
    total_w = sum(_weight(u[4]) for u in todo)
    state = {"done": 0, "w": 0.0, "t0": time.perf_counter()}

    def on_result(row):
        append_jsonl(path, row)
        state["done"] += 1
        state["w"] += _weight(row["n_train"])
        elapsed = time.perf_counter() - state["t0"]
        eta = elapsed / state["w"] * (total_w - state["w"]) if state["w"] else float("nan")
        groups = " ".join("{" + ",".join(map(str, g)) + "}" for g in row["detected_groups"]) or "none"
        w = "  -  " if row["w"] is None else f"{row['w']:.2f}"
        print(f"  [{state['done']}/{len(todo)}] {row['task']:11s} w {w} p {row['p']:.2f} seed {row['seed']} "
              f"n {row['n_train']:4d}  detected {groups:18s} exact {str(row['exact']):5s} ({row['job_s']:.0f} s; "
              f"about {eta / 60:.0f} min left)", flush=True)

    payloads = [(cfg, ctx, ref, t, w, p, s, n, chash) for t, w, p, s, n in todo]
    started = execute(sweep_job, payloads, workers, on_result, deadline_from_hours(stop_after_hours), _init_worker)
    left = len(todo) - state["done"]
    if left:
        print(f"sweep: stopped at the time limit; {state['done']} finished in this session, {left} left. Rerun the same "
              "command to continue (finished detections are skipped).", flush=True)
    else:
        print(f"sweep: done ({started} detections this session)", flush=True)
    return left
