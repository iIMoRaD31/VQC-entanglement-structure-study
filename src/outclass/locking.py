"""The out-of-class lock: lock/outclass_lock.json, written once after the selfcheck and before any circuit run.

`lock` first runs, per (task, seed) and resumably (results/outclass_main/lock_classical.jsonl), the frozen k = 1
detector on the training split, the k = 1 native references (a), (b), (c) and HGB; then measures the
Meyer-Wallach capability of every distinct list (capability.jsonl) and checks torch against Qiskit on every
distinct list; then writes the lock. It freezes: config path and hash, code hash, every task spec and its
reference (tau, margin), the seeds and split sizes, the hash of every (task, seed)'s data, every detection (groups,
accepted candidates, best rejected, exact or not), every topology list with the runs that labels share and the
mismatched status, the capability of every list, the recipe, the classical ceiling (b) and the other k = 1 / HGB
references, the locked predictions O1-O4 (wording verbatim from lock_text) and how the code evaluates them, the
three outcome paragraphs, the list of descriptive outputs and the projected run time.
It prints the frozen detections and the git commands (it runs no git command itself).
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np

from ..classical import _init_worker
from ..common import append_jsonl, canonical_hash, config_hash, deadline_from_hours, execute, read_json, read_jsonl, rel, \
    stage_dir, study_path, write_json
from ..power.freq import PTS
from ..structure.detector import detector_hash
from ..structure.references import ensure_capabilities
from .classical import LOCK_CLASSICAL_FILE, cells as classical_cells, check_foreign_rows, describe, lock_job, lock_rows
from .config import CLI, PREDICTIONS, lock_file, outclass_code_hash, require_outclass_selfcheck
from .plan import distinct_lists, plan_cells
from .runner import RUNS_FILE, recipe, recipe_hash
from .tasks import build_specs, ensure_reference, split_sizes, task_splits

DESCRIPTIVE = ["freq_none: the frozen detections and whether detected shares the none run",
               "freq3_pair (expected limit): every number, labelled 'expected limit'",
               "oracle versus detected on every task", "every per-seed number",
               "the best topology per task and its tolerance", "the SVM and HGB references",
               "the paired differences detected - none, detected - mismatched, detected - ring"]


def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, x)) + "}" for x in groups) or "none"


def operationalization(cfg: dict) -> dict:
    a, t = cfg["analysis"], cfg["tasks"]["interaction"]
    seeds = [int(s) for s in cfg["seeds"]]
    base = (f"Per task, the mean over the seeds {seeds} of each label's test accuracy (labels sharing a run share its "
            "accuracies; a label missing on a seed is averaged over the seeds where it exists). Interaction tasks: "
            f"{', '.join(t)}. A 1e-9 allowance absorbs float rounding at the thresholds.")
    return {
        "common": base,
        "O1": (f"a task meets O1 if mismatched exists on at least one seed and mean(detected) - mean(none) >= "
               f"{a['o1']['min_gain_points']} points and mean(detected) - mean(mismatched) >= {a['o1']['min_gain_points']} "
               f"points; O1 holds if at least {a['o1']['min_tasks']} of the {len(t)} interaction tasks meet it."),
        "O2": ("ceiling (b) of a task = the mean over the seeds of the test accuracy of the k = 1 native logistic model "
               "with the detected groups (C chosen on the validation split), frozen in this lock; a task meets O2 if "
               f"mean(detected) >= mean(b) - {a['o2']['max_gap_points']} points; O2 holds if at least "
               f"{a['o2']['min_tasks']} of the {len(t)} interaction tasks meet it."),
        "O3": (f"a task meets O3 if mean(detected) > mean(ring); O3 holds if at least {a['o3']['min_tasks']} of the "
               f"{len(t)} interaction tasks meet it."),
        "O4": (f"a task meets O4 if mismatched exists on at least one seed and mean(mismatched) - mean(none) <= "
               f"{a['o4']['max_gain_points']} points; O4 holds if every one of the {len(t)} interaction tasks meets it."),
        "outcome": "(i) if O1 and O2 hold; (ii) if O1 holds and O2 fails; (iii) if O1 fails.",
    }


def projection(cfg: dict, cells: list, workers: int) -> dict:
    """Projected hours of the circuit runs from the structure study's main runs (mean seconds per run by label)."""
    path = study_path(cfg["report"]["projection_runs"])
    rows = read_jsonl(path)
    if not rows:
        return {"source": cfg["report"]["projection_runs"], "typical_hours": float("nan"), "worst_case_hours": float("nan"),
                "workers": workers, "note": "no reference runs"}
    by = {}
    for r in rows:
        by.setdefault(r["labels"][0], []).append(float(r["job_s"]))
    mean = {k: float(np.mean(v)) for k, v in by.items()}
    allm = float(np.mean([float(r["job_s"]) for r in rows]))
    spe = float(np.mean([r["wall_s"] / r["epochs_run"] for r in rows]))
    total = 0.0
    n_runs = 0
    for c in cells:
        for r in c["runs"]:
            first = r["labels"][0]
            cls = "oracle" if first in ("oracle", "detected") else first
            total += mean.get(cls, allm)
            n_runs += 1
    worst = n_runs * int(cfg["train"]["max_epochs"]) * spe * int(cfg["train"].get("n_inits", 1))
    return {"source": cfg["report"]["projection_runs"], "reference_runs": len(rows), "mean_s_by_label": mean,
            "mean_s_per_epoch": spe, "reference_workers": sorted({int(r.get("workers", 0)) for r in rows}),
            "runs": n_runs, "workers": int(workers), "typical_hours": total / workers / 3600.0,
            "worst_case_hours": worst / workers / 3600.0}


def run_lock_classical(cfg: dict, specs: dict, ref: dict, workers: int, deadline=None) -> int:
    check_foreign_rows(cfg, LOCK_CLASSICAL_FILE)
    path = stage_dir(cfg) / LOCK_CLASSICAL_FILE
    have = lock_rows(cfg)
    todo = [c for c in classical_cells(cfg) if c not in have]
    print(f"lock step 1 (frozen detector, k = 1 native (a) (b) (c), HGB): {len(classical_cells(cfg))} (task, seed), "
          f"{len(have)} done, {len(todo)} to run ({workers} worker(s))", flush=True)
    if not todo:
        return 0
    state = {"done": 0, "t0": time.perf_counter()}
    chash = config_hash(cfg)

    def on_row(row):
        append_jsonl(path, row)
        state["done"] += 1
        el = time.perf_counter() - state["t0"]
        eta = el / state["done"] * (len(todo) - state["done"])
        print(f"  [{state['done']}/{len(todo)}] {describe(row)}  ({row['job_s']:.0f} s; about {eta / 60:.0f} min left)",
              flush=True)

    execute(lock_job, [(cfg, specs, ref, t, s, chash) for t, s in todo], workers, on_row, deadline, _init_worker)
    return len(todo) - state["done"]


def write_outclass_lock(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    if cfg["stage"] != "main":
        raise SystemExit("the lock is written from the main config")
    path = lock_file(cfg)
    if path.exists():
        raise RuntimeError(f"{rel(path)} already exists; it is never overwritten or regenerated")
    require_outclass_selfcheck(cfg)
    if read_jsonl(stage_dir(cfg) / RUNS_FILE):
        raise RuntimeError("circuit runs already exist; the lock must come before any circuit run")
    specs = build_specs(cfg)
    ref = ensure_reference(cfg, specs)
    left = run_lock_classical(cfg, specs, ref, workers, deadline_from_hours(stop_after_hours))
    if left:
        print(f"lock: stopped at the time limit in step 1 ({left} left); rerun the same command", flush=True)
        return left
    rows = lock_rows(cfg)
    need = classical_cells(cfg)
    tasks, seeds = list(cfg["vqc"]["tasks"]), [int(s) for s in cfg["seeds"]]
    truths = {t: [list(g) for g in specs[t]["groups"]] for t in tasks}
    detections = {k: rows[k]["detected_groups"] for k in need}
    cells = plan_cells(cfg, tasks, seeds, detections, truths)
    lists = distinct_lists(cells)
    print(f"lock step 2: capability of {len(lists)} distinct list(s) and torch vs Qiskit on each", flush=True)
    caps = ensure_capabilities(cfg, lists)
    from .selfcheck import equivalence
    some = task_splits(cfg, specs, ref, tasks[0], seeds[0])["val"][0]
    eq = equivalence(cfg, lists, some, int(cfg["selfcheck"]["seed"]) + 7)
    if not eq["passed"]:
        raise RuntimeError(f"torch vs Qiskit failed on a planned list: max |diff| {eq['max_abs_diff']:.2e}")
    proj = projection(cfg, cells, workers)
    text = cfg["lock_text"]
    nominal = len(tasks) * len(seeds) * len(cfg["vqc"]["topologies"])
    n_runs = sum(len(c["runs"]) for c in cells)
    n_labels = sum(len(c["labels"]) for c in cells)
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "study": "outclass",
        "config_path": cfg["_config_path"], "config_hash": config_hash(cfg), "code_hash": outclass_code_hash(),
        "power_config": cfg["power_config"], "structure_config": cfg["structure_config"],
        "n_qubits": int(cfg["n_qubits"]), "vqc_tasks": tasks, "seeds": seeds, "sizes": split_sizes(cfg),
        "roles": {k: list(cfg["tasks"][k]) for k in ("interaction", "no_interaction", "expected_limit")},
        "specs_hash": canonical_hash(specs),
        "tasks": {t: {"spec": specs[t], "reference": {k: ref[t][k] for k in ("tau", "margin", "kept_fraction",
                                                                              "positive_fraction_after_margin")}}
                  for t in tasks},
        "score": "s = sqrt(1 - share) A + sqrt(share) I, share = tasks.share; labels s > tau after the margin; no label noise",
        "splits": {f"{t}|{s}": {"data_hash": rows[(t, s)]["data_hash"], "n": rows[(t, s)]["n"]} for t, s in need},
        "detector": {"settings": cfg["detector"], "native": cfg["native"], "detector_hash": detector_hash(cfg)},
        "detections": {f"{t}|{s}": {k: rows[(t, s)][k] for k in ("true_groups", "detected_groups", "accepted",
                                                                  "best_rejected", "stopped", "exact", "pair_precision",
                                                                  "pair_recall", "initial_cv_logloss", "final_cv_logloss")}
                       for t, s in need},
        "cells": {f"{c['task']}|{c['seed']}": c for c in cells},
        "capability": {k: {"edges": v["edges"], "n_pairs": v["n_pairs"], "mean": v["mean"], "sd": v["sd"]}
                       for k, v in caps.items()},
        "equivalence": {"max_abs_diff": eq["max_abs_diff"], "tol": eq["tol"], "n_lists": eq["n_lists"]},
        "recipe": recipe(cfg), "recipe_hash": recipe_hash(cfg),
        "classical": {f"{t}|{s}": {"native": {st: {k: rows[(t, s)]["native"][st][k] for k in ("C", "val_acc", "test_acc",
                                                                                                "train_acc", "n_columns",
                                                                                                "groups")}
                                              for st in ("additive", "detected", "true")},
                                   "hgb": {k: rows[(t, s)]["hgb"][k] for k in ("params", "val_acc", "test_acc", "train_acc")}}
                      for t, s in need},
        "ceiling_b": {t: float(np.mean([rows[(t, s)]["native"]["detected"]["test_acc"] for s in seeds])) for t in tasks},
        "predictions": {"text": {k: " ".join(str(text[k]).split()) for k in PREDICTIONS},
                        "operationalization": operationalization(cfg), "thresholds": cfg["analysis"],
                        "tasks": list(cfg["tasks"]["interaction"])},
        "outcome_text": {k: " ".join(str(v).split()) for k, v in cfg["outcome_text"].items()},
        "descriptive_not_locked": DESCRIPTIVE,
        "plan": {"cells": len(cells), "runs": n_runs, "nominal_runs": nominal, "labels_present": n_labels,
                 "shared_or_absent": nominal - n_runs},
        "projection": proj,
    }
    write_json(path, payload)

    print(f"\nwrote {rel(path)}: {len(cells)} (task, seed) cells, {n_runs} distinct runs (nominal {nominal}; "
          f"{nominal - n_runs} shared or absent); projected about {proj['typical_hours']:.1f} h at {workers} workers "
          f"(worst case, every run to {cfg['train']['max_epochs']} epochs: {proj['worst_case_hours']:.1f} h)")
    print("\nFrozen detections (k = 1 detector, training split):")
    print(f"  {'task':12s} {'seed':>4s}  {'true':16s} {'detected':16s} exact  {'mismatched':17s}  runs (labels sharing a run)")
    for c in cells:
        runs = "; ".join("+".join(r["labels"]) for r in c["runs"])
        print(f"  {c['task']:12s} {c['seed']:4d}  {_g(c['true_groups']):16s} {_g(c['detected_groups']):16s} "
              f"{'yes' if c['exact'] else 'NO ':5s}  {c['mismatched_status'][:17]:17s}  {runs}")
    bad = [c for c in cells if c["mismatched_status"] not in ("ok", "no detected group")]
    for c in bad:
        print(f"  note: {c['task']} seed {c['seed']}: mismatched {c['mismatched_status']}")
    print("\nClassical ceiling (b) per task (mean over seeds, %): " +
          ", ".join(f"{t} {payload['ceiling_b'][t] * PTS:.1f}" for t in tasks))
    print("\nLocked predictions:")
    for k in PREDICTIONS:
        print(f"  {k}: {payload['predictions']['text'][k]}")
    print("\nCommit the lock and tag it before any circuit run (from the repository root):")
    print("  git add synthetic_study/lock/outclass_lock.json synthetic_study/results/outclass_main")
    print('  git commit -m "Out-of-class study: lock predictions O1-O4 and the frozen detections"')
    print("  git tag outclass-lock-v1")
    return 0


def require_outclass_lock(cfg: dict) -> dict:
    from .config import main_config_of
    main = main_config_of(cfg)
    path = lock_file(cfg)
    if not path.exists():
        raise RuntimeError(f"no out-of-class lock at {rel(path)}: run  {CLI} lock  first")
    lock = read_json(path)
    if lock.get("study") != "outclass":
        raise RuntimeError(f"{rel(path)} is not an out-of-class lock")
    if lock["config_path"] != main["_config_path"]:
        raise RuntimeError(f"the lock belongs to {lock['config_path']}, not {main['_config_path']}")
    if lock["config_hash"] != config_hash(main):
        raise RuntimeError(f"{main['_config_path']} changed after the lock was written (hash mismatch); it is frozen")
    return lock


def locked_cells(lock: dict) -> list:
    """The locked cells, seeds as the outer loop, then the tasks in order."""
    return [lock["cells"][f"{t}|{s}"] for s in lock["seeds"] for t in lock["vqc_tasks"]]
