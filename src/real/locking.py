"""The real-task lock: lock/real_lock.json, written once after the classical step and before any circuit run.

It freezes: the config path and hash, the code hash, the task list (all 9) and the tasks chosen for the
circuit runs with the selection rule and its projection, the seeds, the split sizes and feature-file hashes
of every (task, seed), the explained variance of the 8 components, the provenance of the stored embeddings
(file SHA-256), every detection, every topology list with the runs that labels share, the Meyer-Wallach
capability of every distinct list, the recipe, the tolerance rule, the locked predictions R1 and R2 (wording
verbatim from lock_text) with the task each one covers, the classical gaps, and the list of exploratory
outputs. The main runner refuses to start unless the lock matches its config and the feature files.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from ..common import config_hash, read_json, read_jsonl, rel, study_path, write_json
from ..structure.references import ensure_capabilities
from .classical import cells as classical_cells, merged
from .config import CLI, main_dir, real_code_hash, require_real_selfcheck
from .features import feature_path, load_features
from .plan import detection_majority, mean_job_seconds, plan_cells, select_tasks
from .runner import RUNS_FILE, recipe, recipe_hash
from .sources import file_sha256, load_source

PREDICTIONS = ("R1", "R2")


def lock_file(cfg: dict):
    return study_path(cfg["lock_path"])


def capability_cfg(cfg: dict) -> dict:
    """The config view src.structure.references.ensure_capabilities expects (results under main_dir)."""
    return {**cfg, "results_dir": cfg["main_dir"]}


def write_real_lock(cfg: dict) -> None:
    path = lock_file(cfg)
    if path.exists():
        raise RuntimeError(f"{rel(path)} already exists; it is never overwritten")
    require_real_selfcheck(cfg)
    if read_jsonl(main_dir(cfg) / RUNS_FILE):
        raise RuntimeError("circuit runs already exist; the lock must come before any main run")
    text = cfg["lock_text"]
    missing = [k for k in PREDICTIONS + ("tolerance",) if not str(text.get(k) or "").strip()]
    if missing:
        raise RuntimeError(f"lock_text lacks {missing}")
    rows = merged(cfg)
    need = classical_cells(cfg)
    absent = [c for c in need if c not in rows]
    if absent:
        raise RuntimeError(f"{len(absent)} (task, seed) lack classical results (incl. the SVM), e.g. {absent[:4]}: run  "
                           f"{CLI} classical  until it says done")
    feats = {}
    for (t, s) in need:
        arrays, meta = load_features(cfg, t, s, rows[(t, s)]["feature_hash"])
        feats[(t, s)] = {"file": rel(feature_path(cfg, t, s)), "feature_hash": meta["feature_hash"],
                         "sizes_per_class": meta["sizes_per_class"], "size_rule": meta["size_rule"], "n": meta["n"],
                         "usable_pool_per_class": meta["usable_pool_per_class"], "clipped_values": meta["clipped_values"],
                         "explained_variance_ratio": arrays["explained_variance_ratio"].tolist(),
                         "explained_variance_total": meta["explained_variance_total"]}
    provenance = {}
    for t in cfg["tasks"]:
        src = load_source(cfg, t)
        provenance[t] = {k: {"path": str(cfg["tasks"][t][k]), "sha256": file_sha256(p)} for k, p in src["files"].items()}
        provenance[t]["shape"] = [src["n_rows"], src["dim"]]
    detections = {k: rows[k]["detection"]["detected_groups"] for k in need}
    tasks_all = list(cfg["vqc"]["tasks"])
    cells_all = plan_cells(cfg, tasks_all, detections)
    gaps = {t: float(np.mean([rows[(t, int(s))]["interaction_gap"] for s in cfg["seeds"]])) for t in tasks_all}
    ref = mean_job_seconds(cfg)
    selection = select_tasks(cfg, cells_all, gaps, ref)
    chosen = selection["chosen"]
    cells = [c for c in cells_all if c["task"] in chosen]
    caps = ensure_capabilities(capability_cfg(cfg), {r["key"]: r["edges"] for c in cells for r in c["runs"]})
    classes = detection_majority(cfg, cells, chosen)
    a = cfg["analysis"]
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "study": "real",
        "config_path": cfg["_config_path"], "config_hash": config_hash(cfg), "code_hash": real_code_hash(),
        "n_qubits": int(cfg["n_qubits"]), "n_features": int(cfg["n_features"]),
        "tasks_all": list(cfg["tasks"]), "tasks_chosen": chosen, "seeds": [int(s) for s in cfg["seeds"]],
        "selection": selection, "display_names": {t: cfg["tasks"][t]["display_name"] for t in cfg["tasks"]},
        "features": {f"{t}|{s}": v for (t, s), v in feats.items()}, "provenance": provenance,
        "pipeline": cfg["pipeline"], "split": cfg["split"],
        "detector": {"settings": cfg["detector"], "native": cfg["native"]},
        "detections": {f"{t}|{s}": {"detected_groups": rows[(t, s)]["detection"]["detected_groups"],
                                    "accepted": rows[(t, s)]["detection"]["accepted"],
                                    "best_rejected": rows[(t, s)]["detection"]["best_rejected"]} for (t, s) in need},
        "cells": {f"{c['task']}|{c['seed']}": c for c in cells},
        "capability": {k: {"edges": v["edges"], "n_pairs": v["n_pairs"], "mean": v["mean"], "sd": v["sd"]}
                       for k, v in caps.items()},
        "recipe": recipe(cfg), "recipe_hash": recipe_hash(cfg),
        "classical": {f"{t}|{s}": {m: rows[(t, s)][m]["test_acc"] for m in ("lr", "svm", "additive", "hgb")}
                      | {"svm_lr_gap": rows[(t, s)]["svm_lr_gap"], "interaction_gap": rows[(t, s)]["interaction_gap"],
                         "ceiling": rows[(t, s)]["ceiling"], "p_eq": rows[(t, s)]["p_eq"],
                         "headroom_points": rows[(t, s)]["headroom_points"]} for (t, s) in need},
        "tolerance_rule": " ".join(str(text["tolerance"]).split()),
        "predictions": {"text": {k: " ".join(str(text[k]).split()) for k in PREDICTIONS},
                        "tasks": {"R1": [t for t in chosen if classes[t]["class"] == "R1"],
                                  "R2": [t for t in chosen if classes[t]["class"] == "R2"]},
                        "detection_majority": classes, "tolerance_min_points": float(a["tolerance_min_points"]),
                        "operationalization": (
                            "per task: means over the seeds; labels sharing a run share its accuracies; best = the "
                            "highest mean among the labels present on every seed (first in the order none, detected, "
                            "mismatched, ring, complete on ties); tolerance = max(sample SD (ddof=1) of the best "
                            f"label's test accuracies, {a['tolerance_min_points']} points); X is within tolerance of the "
                            "best if mean(X) >= mean(best) - tolerance. R1 covers the chosen tasks with a detected group "
                            "on at most half of the seeds and checks none; R2 the others and checks detected. Each holds "
                            "if its condition holds on every task it covers (vacuous if it covers none).")},
        "exploratory_not_locked": ["detected - none, ring - none, complete - none (paired over seeds)",
                                   "the required topology (lowest capability within tolerance of the best)",
                                   "the Meyer-Wallach capability of each list", "the classical tables and the frequency headroom",
                                   "the detection-power line per task (from results/power)"],
        "plan": {"cells": len(cells), "runs": sum(len(c["runs"]) for c in cells)},
    }
    write_json(path, payload)
    print(f"wrote {rel(path)}: {len(chosen)} of {len(tasks_all)} tasks chosen ({', '.join(chosen)}), {payload['plan']['cells']} "
          f"(task, seed) cells, {payload['plan']['runs']} distinct runs; projected {selection['projection_chosen_hours']:.1f} h "
          f"at {selection['workers']} workers (worst case at {cfg['train']['max_epochs']} epochs: "
          f"{selection['worst_case_hours_chosen']:.1f} h)")
    if selection["dropped_in_order"]:
        print(f"  dropped by the selection rule: {', '.join(selection['dropped_in_order'])}")
    print(f"  R1 tasks: {payload['predictions']['tasks']['R1'] or 'none'}; R2 tasks: {payload['predictions']['tasks']['R2'] or 'none'}")
    print("\nCommit the lock before any real-task circuit run (from the repository root):")
    print("  git add synthetic_study/src/real synthetic_study/configs/real_main.yaml synthetic_study/data_real "
          "synthetic_study/results/real_classical synthetic_study/results/real_main synthetic_study/lock/real_lock.json")
    print('  git commit -m "Real tasks: lock predictions R1, R2 before the circuit runs"')
    print("  git tag real-lock-v1")


def require_real_lock(cfg: dict) -> dict:
    path = lock_file(cfg)
    if not path.exists():
        raise RuntimeError(f"no real-task lock at {rel(path)}: run  {CLI} lock  first")
    lock = read_json(path)
    if lock.get("study") != "real":
        raise RuntimeError(f"{rel(path)} is not a real-task lock")
    if lock["config_path"] != cfg["_config_path"]:
        raise RuntimeError(f"the real-task lock belongs to {lock['config_path']}, not {cfg['_config_path']}")
    if lock["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']} changed after the real-task lock was written (hash mismatch); it is frozen")
    return lock


def locked_cells(lock: dict) -> list:
    """The locked cells, seeds as the outer loop, then the chosen tasks in order."""
    return [lock["cells"][f"{t}|{s}"] for s in lock["seeds"] for t in lock["tasks_chosen"]]
