"""The power study's lock: lock/power_lock.json, written once before any sweep or freq-check run.

It holds the config path and hash, the code hash, every task spec (the structure study's specs read from
its config, the null and frequency-check specs), the reference (tau, margin) of every (task, w), the sweep
grid and seeds, the frequency-check settings, the frozen detector settings, the locked predictions D1, D2,
F1 and F2 (wording verbatim from the config's lock_text, plus how the code evaluates them), the
definitions used by the descriptive tables, and the list of exploratory outputs. The sweep and freq-check
runners refuse to start unless the lock exists and matches the config.
"""
from __future__ import annotations

import datetime as dt

from ..common import config_hash, read_json, read_jsonl, rel, stage_dir, study_path, write_json
from ..structure.detector import detector_hash
from .config import CLI, SELFCHECK_FILE, power_code_hash, require_selfcheck
from .freqcheck import NATIVE_FILE, SVM_FILE, freq_cells
from .sweep import SWEEP_FILE, plan
from .tasks import ensure_reference, power_context, ref_key

PREDICTIONS = ("D1", "D2", "F1", "F2")


def lock_file(cfg: dict):
    return study_path(cfg["lock_path"])


def require_power_selfcheck(cfg: dict) -> dict:
    return require_selfcheck(cfg, stage_dir(cfg) / SELFCHECK_FILE, power_code_hash(), CLI)


def operationalization(cfg: dict) -> dict:
    a, sw, fc = cfg["analysis"], cfg["sweep"], cfg["freq_check"]
    n_int = len(cfg["tasks"]["interaction"]) * len(sw["seeds"])
    n_null = len(cfg["tasks"]["null_tasks"]) * len(sw["seeds"]) * len(sw["flip_p"]) * len(sw["n_train"])
    d1, d2, f1, f2 = a["d1"], a["d2"], a["f1"], a["f2"]
    return {
        "D1": (f"count the (task, seed) cells of {', '.join(cfg['tasks']['interaction'])} x seeds {sw['seeds']} "
               f"({n_int} cells) at n_train = {d1['n_train']}, p = {d1['p']}, w = {d1['w']} whose detected groups equal "
               f"the true groups exactly; D1 holds if the count is >= {d1['min_exact']}."),
        "D2": (f"count the null-task cells ({', '.join(cfg['tasks']['null_tasks'])} x seeds x every p x every n_train, "
               f"{n_null} cells) in which the detector accepted at least one candidate; D2 holds if the count is "
               f"<= {d2['max_cells']}."),
        "F1": (f"headroom of a (task, seed) = max(test accuracy at k = 2, k = 3) - test accuracy at k = 1, in points, "
               f"of the native logistic model with the groups detected by the k = 1 detector on that seed (additive "
               f"only if none was detected); a task's headroom is its mean over seeds {fc['seeds']}. F1 holds if "
               f"{f1['task']}'s headroom is >= {f1['min_points']} points."),
        "F2": (f"the same headroom; F2 holds if each of {', '.join(f2['tasks'])} has headroom <= {f2['max_points']} points."),
    }


def definitions(cfg: dict) -> dict:
    a = cfg["analysis"]
    n_cells = len(cfg["tasks"]["interaction"]) * len(cfg["sweep"]["seeds"])
    return {
        "reliably_detected": (f"a share w is reliably detected at (n_train, p) if the detected groups equal the true "
                              f"groups in at least {a['reliable_min_exact']} of the {n_cells} (task, seed) cells"),
        "weakest_reliable_w": ("the smallest grid share w such that w and every larger grid share are reliably "
                               "detected at that (n_train, p); none if the largest share is not reliably detected"),
        "false_positive_rate": "null tasks: the share of (task, seed) cells at that (n_train, p) with any accepted term",
        "headroom": operationalization(cfg)["F1"].split("; F1 holds")[0],
        "descriptive": "everything except D1, D2, F1 and F2 is descriptive",
    }


def write_power_lock(cfg: dict) -> None:
    path = lock_file(cfg)
    if path.exists():
        raise RuntimeError(f"{rel(path)} already exists; it is never overwritten")
    require_power_selfcheck(cfg)
    d = stage_dir(cfg)
    for name in (SWEEP_FILE, NATIVE_FILE, SVM_FILE):
        if read_jsonl(d / name):
            raise RuntimeError(f"{rel(d / name)} already has rows; the lock must come before any sweep or freq-check run")
    text = cfg["lock_text"]
    missing = [k for k in PREDICTIONS if not str(text.get(k) or "").strip()]
    if missing:
        raise RuntimeError(f"lock_text lacks {missing}")
    ctx = power_context(cfg)
    ref = ensure_reference(cfg, ctx)
    tasks = {}
    for t, spec in ctx["specs"].items():
        fam = ctx["family"][t]
        ws = [float(w) for w in cfg["sweep"]["shares"]] if fam == "interaction" else [None]
        tasks[t] = {"family": fam, "spec": spec,
                    "references": {ref_key(ctx, t, w): {k: ref[ref_key(ctx, t, w)][k]
                                                        for k in ("tau", "margin", "kept_fraction", "positive_fraction_after_margin")}
                                   for w in ws}}
    units = plan(cfg, ctx)
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "study": "power",
        "config_path": cfg["_config_path"], "config_hash": config_hash(cfg), "code_hash": power_code_hash(),
        "structure_config": cfg["structure_config"], "tasks": tasks,
        "score": ("interaction tasks: s = sqrt(1 - w) A + sqrt(w) I (the structure study's A and I; w = 0.5 is the "
                  "structure study); null tasks: s = A; frequency-check tasks: s = sqrt(1 - share) A + sqrt(share) I, "
                  "share = freq_check.share"),
        "label_noise": ("after the margin, every train and test label flipped independently with probability p "
                        "(u_i < p, the same u_i for every p)"),
        "sweep": cfg["sweep"], "data": cfg["data"], "flip_seed_base": cfg["flip_seed_base"],
        "freq_check": cfg["freq_check"], "models": cfg["models"],
        "detector": {"settings": cfg["detector"], "native": cfg["native"], "detector_hash": detector_hash(cfg)},
        "classical": cfg["classical"], "hgb": cfg["hgb"],
        "predictions": {"text": {k: " ".join(str(text[k]).split()) for k in PREDICTIONS},
                        "operationalization": operationalization(cfg), "thresholds": cfg["analysis"]},
        "definitions": definitions(cfg),
        "exploratory_not_locked": ["exact-recovery rate, pair recall and precision by (n_train, p, w)",
                                   "false-positive rate of the null tasks by (n_train, p)",
                                   "the weakest reliably detected w for each (n_train, p)",
                                   "the test accuracies of the native models (a), (b), (c)",
                                   "the detector's output on the frequency-check tasks",
                                   "headroom without groups and with the true groups; SVM and HGB references"],
        "plan": {"detections": len(units), "freq_check_cells": len(freq_cells(cfg))},
    }
    write_json(path, payload)
    print(f"wrote {rel(path)}: {len(units)} detections and {len(freq_cells(cfg))} frequency-check cells planned")
    for k in PREDICTIONS:
        print(f"  {k}: {payload['predictions']['text'][k]}")
    print("\nCommit the lock before the sweep (from the repository root):")
    print("  git add synthetic_study/src/power synthetic_study/src/real synthetic_study/configs/power_sweep.yaml "
          "synthetic_study/configs/real_main.yaml synthetic_study/tests/test_power_real.py "
          "synthetic_study/docs/power_and_real.md synthetic_study/data_real/README.md synthetic_study/results/power "
          "synthetic_study/lock/power_lock.json")
    print('  git commit -m "Power study: lock predictions D1, D2, F1, F2 before the sweep"')
    print("  git tag power-lock-v1")


def require_power_lock(cfg: dict) -> dict:
    path = lock_file(cfg)
    if not path.exists():
        raise RuntimeError(f"no power lock at {rel(path)}: run  {CLI} lock  first")
    lock = read_json(path)
    if lock.get("study") != "power":
        raise RuntimeError(f"{rel(path)} is not a power-study lock")
    if lock["config_path"] != cfg["_config_path"]:
        raise RuntimeError(f"the power lock belongs to {lock['config_path']}, not {cfg['_config_path']}")
    if lock["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']} changed after the power lock was written (hash mismatch); it is frozen")
    return lock
