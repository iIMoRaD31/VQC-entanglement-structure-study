"""Classical side of the out-of-class study, per (task, seed), on the same split the circuits see.

Lock phase (lock_classical.jsonl, resumable, one process per (task, seed)):
  - the frozen k = 1 detector (src.structure.detector.detect, settings detector / native) on the training split;
  - the native logistic models at k = 1 of the power study's frequency check (src.power.freq.native_models,
    C chosen on the validation split): (a) additive only, (b) + detected groups, (c) + true groups. (b) is the
    classical ceiling for the circuit (O2);
  - HistGradientBoosting (src.power.freq.hgb_select, config hgb);
  - the hash of the three splits (frozen in the lock; every later job checks it).
Main phase (svm.jsonl, resumable, one (task, seed) at a time, its grid in `workers` processes): the RBF-SVM with
the main study's final grid and the 120 s limit per fit (src.classical.select_svm_timed).
"""
from __future__ import annotations

import time

from ..classical import grids, select_svm_timed
from ..common import append_jsonl, config_hash, read_jsonl, rel, stage_dir
from ..power.freq import PTS, detection_summary, hgb_select, native_models
from ..structure.detector import detect, pair_scores
from ..structure.spec import canon_groups
from .tasks import splits_hash, task_splits, true_groups

LOCK_CLASSICAL_FILE, SVM_FILE = "lock_classical.jsonl", "svm.jsonl"
NATIVE_SETTINGS = ("additive", "detected", "true")
NATIVE_NAMES = {"additive": "(a) additive", "detected": "(b) + detected groups", "true": "(c) + true groups"}


def cells(cfg: dict) -> list:
    return [(t, int(s)) for s in cfg["seeds"] for t in cfg["vqc"]["tasks"]]


def lock_job(payload: tuple) -> dict:
    cfg, specs, ref, task, seed, chash = payload
    t0 = time.perf_counter()
    splits = task_splits(cfg, specs, ref, task, seed)
    Xtr, ytr = splits["train"]
    det = detect(Xtr, ytr, cfg["detector"], cfg["native"])
    summ = detection_summary(det, int(cfg["detector"]["max_steps"]))
    truth = true_groups(specs, task)
    precision, recall = pair_scores(det["detected_groups"], truth)
    nr = cfg["references"]["native"]
    native = native_models(splits, {"additive": [], "detected": det["detected_groups"], "true": truth}, [int(nr["k"])],
                           nr["C"], nr["solver"], nr["max_iter"])
    return {"task": task, "seed": int(seed), "config_hash": chash, "data_hash": splits_hash(splits),
            "n": {s: int(len(splits[s][1])) for s in splits}, "true_groups": truth, **summ, "steps": det["steps"],
            "exact": canon_groups(det["detected_groups"]) == canon_groups(truth), "pair_precision": precision,
            "pair_recall": recall, "native": native[f"k{int(nr['k'])}"], "native_seconds": native["seconds"],
            "hgb": hgb_select(splits, cfg["hgb"]), "job_s": time.perf_counter() - t0}


def lock_rows(cfg: dict) -> dict:
    h = config_hash(cfg)
    return {(r["task"], int(r["seed"])): r for r in read_jsonl(stage_dir(cfg) / LOCK_CLASSICAL_FILE)
            if r.get("config_hash") == h}


def check_foreign_rows(cfg: dict, name: str) -> None:
    path = stage_dir(cfg) / name
    h = config_hash(cfg)
    other = [r for r in read_jsonl(path) if r.get("config_hash") != h]
    if other:
        raise RuntimeError(f"{rel(path)} holds {len(other)} row(s) made with another config; move it aside first")


def describe(row: dict) -> str:
    groups = " ".join("{" + ",".join(map(str, g)) + "}" for g in row["detected_groups"]) or "none"
    nat = row["native"]
    return (f"{row['task']:12s} seed {row['seed']}  detected {groups:16s} ({'exact' if row['exact'] else 'NOT exact'})  "
            f"(a) {nat['additive']['test_acc'] * PTS:.1f}  (b) {nat['detected']['test_acc'] * PTS:.1f}  "
            f"(c) {nat['true']['test_acc'] * PTS:.1f}  HGB {row['hgb']['test_acc'] * PTS:.1f}")


def svm_rows(cfg: dict, lock: dict) -> dict:
    h = config_hash(cfg)
    return {(r["task"], int(r["seed"])): r for r in read_jsonl(stage_dir(cfg) / SVM_FILE)
            if r.get("config_hash") == h
            and r.get("data_hash") == lock["splits"].get(f"{r['task']}|{r['seed']}", {}).get("data_hash")}


def run_svm(cfg: dict, lock: dict, specs: dict, ref: dict, workers: int, deadline=None) -> int:
    """The RBF-SVM reference for every locked (task, seed) not stored yet; returns how many are left."""
    check_foreign_rows(cfg, SVM_FILE)
    path = stage_dir(cfg) / SVM_FILE
    have = svm_rows(cfg, lock)
    todo = [(t, s) for t, s in cells(cfg) if (t, s) not in have]
    grid = grids(cfg)["svm"]
    print(f"classical SVM reference ({len(grid)} grid points, {cfg['classical']['svm_fit_timeout_s']} s limit per fit, "
          f"{workers} parallel fits): {len(todo)} (task, seed) to fit, {len(have)} stored", flush=True)
    t0 = time.perf_counter()
    for i, (task, seed) in enumerate(todo):
        if deadline is not None and time.monotonic() >= deadline:
            return len(todo) - i
        t1 = time.perf_counter()
        splits = task_splits(cfg, specs, ref, task, seed)
        dh = splits_hash(splits)
        if dh != lock["splits"][f"{task}|{seed}"]["data_hash"]:
            raise RuntimeError(f"{task} seed {seed}: the data differ from the locked data (hash)")
        res = select_svm_timed(cfg, grid, splits, workers)
        append_jsonl(path, {"task": task, "seed": int(seed), "config_hash": config_hash(cfg), "data_hash": dh, "svm": res,
                            "seconds": time.perf_counter() - t1})
        eta = (time.perf_counter() - t0) / (i + 1) * (len(todo) - i - 1)
        print(f"  [{i + 1}/{len(todo)}] {task:12s} seed {seed}  SVM test {res['test_acc'] * PTS:.1f}  (C {res['params']['C']:g}, "
              f"gamma {res['params']['gamma']:g}; {len(res['timed_out'])} fit(s) timed out; {time.perf_counter() - t1:.0f} s; "
              f"about {eta / 60:.0f} min left)", flush=True)
    return 0
