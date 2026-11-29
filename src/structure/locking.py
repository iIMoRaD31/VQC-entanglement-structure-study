"""The structure study's prediction lock: lock/structure_lock.json, written once before any main VQC run.

It holds: the config path and hash, the shared-section hash, the task specs (groups, additive features,
weights, tau = median threshold, margin), the topology lists (oracle, mismatched, chain_same_count,
ring, complete per task; detected per (task, seed), frozen from the detector store) with which labels
share a run, the capability of every distinct list, the recipe, the detector settings and every
detection used, the tolerance rule, the locked predictions P1-P4 with their thresholds, and the list
of exploratory analyses. Separate from the main study's lock (lock/predictions_locked.json), which is
never read or touched here. The main runner refuses to start unless the lock matches its config; the
repair runner refuses unless its shared sections match the locked ones.
"""
from __future__ import annotations

import datetime as dt

from ..circuits import build_ladder
from ..common import canonical_hash, config_hash, read_json, read_jsonl, rel, stage_dir, study_path, write_json
from .config import LABELS, check_seeds_disjoint, require_structure_selfcheck, shared_hash, structure_code_hash, vqc_tasks
from .detector import detection_lookup, detector_hash, profile_hash
from .references import ensure_capabilities
from .rules import check_p3
from .runner import distinct_lists, plan_cells, recipe, recipe_hash
from .spec import structure_context
from .topology import task_lists


def lock_file(cfg: dict):
    return study_path(cfg["lock_path"])


def predictions_text(a: dict) -> dict:
    tol = f"tolerance = max(sample SD (ddof=1) of the best topology's test accuracies, {a['tolerance_min_points']} points)"
    return {
        "P1": (f"placement: on each of {', '.join(a['p1_tasks'])}, oracle's mean test accuracy is within tolerance of "
               f"the best topology's ({tol}); mismatched's mean is no more than {a['p1_max_gain_points']} points above "
               f"none's; for {', '.join(a['p1_chain_tasks'])}, chain_same_count's mean is no more than "
               f"{a['p1_max_gain_points']} points above none's. P1 holds if every one of these holds."),
        "P2": (f"excess: oracle's mean test accuracy exceeds both ring's and complete's on at least {a['p2_min_tasks']} "
               "of the 12 tasks."),
        "P3": (f"detection: the detector recovers the exact structure (detected groups = true groups) in at least "
               f"{a['p3_min_exact_rate'] * 100:.0f}% of the main (task, seed) cases. Note: P3 depends on classical "
               "detections only, which are frozen in this lock, so its outcome is fixed when the lock is written."),
        "P4": (f"solution: detected's mean test accuracy is within tolerance of oracle's (detected >= oracle - "
               f"tolerance) on at least {a['p4_min_tasks']} of 12 tasks, and above both mismatched's and none's "
               f"means on at least {a['p4_min_tasks']} of 12 tasks."),
    }


LOCK_NOTES = ("decided_before_training", "p1_limits")


def _note(cfg: dict, name: str) -> str:
    text = " ".join(str((cfg.get("lock_notes") or {}).get(name) or "").split())
    if not text:
        raise RuntimeError(f"{cfg['_config_path']}: lock_notes.{name} is missing")
    return text


def decided_before_training(cfg: dict, cell_out: dict) -> dict:
    """What the frozen classical detections already decide: P3's outcome, and the cells where detected
    uses the oracle's list (the two labels share one run, so detected = oracle there by construction).
    The note (lock_notes.decided_before_training) says detected shares the oracle's run in every cell;
    it is filled with the cell count and refused if that is not true of the locked detections."""
    a = cfg["analysis"]
    p3 = check_p3([c["detection"]["exact"] for c in cell_out.values()], a)
    shared = {k: c["labels"].get("detected") is not None and c["labels"].get("detected") == c["labels"].get("oracle")
              for k, c in cell_out.items()}
    n_shared = sum(shared.values())
    if n_shared != len(shared):
        not_shared = sorted(k for k, v in shared.items() if not v)
        raise RuntimeError(f"lock_notes.decided_before_training says detected shares the oracle's run in every cell, but it "
                           f"does in {n_shared} of {len(shared)} (not in {not_shared}); revise the note before locking")
    by_task = {}
    for k, c in cell_out.items():
        by_task.setdefault(c["task"], []).append(shared[k])
    every_seed = [t for t in cfg["vqc"]["tasks"] if by_task.get(t) and all(by_task[t])]
    return {
        "note": _note(cfg, "decided_before_training").format(n_cells=len(shared)),
        "P3": {"exact": p3["exact"], "of": p3["of"], "rate": p3["rate"], "min_rate": float(a["p3_min_exact_rate"]),
               "met": p3["passed"]},
        "detected_equals_oracle": {"cells": sum(shared.values()), "of": len(shared),
                                   "tasks_on_every_seed": every_seed, "n_tasks_on_every_seed": len(every_seed),
                                   "n_tasks": len(cfg["vqc"]["tasks"])},
    }


def write_structure_lock(cfg: dict) -> None:
    if cfg["stage"] != "main":
        raise RuntimeError(f"the structure lock is written from the main config, not {cfg['_config_path']}")
    for name in LOCK_NOTES:
        _note(cfg, name)
    path = lock_file(cfg)
    if path.exists():
        raise RuntimeError(f"{rel(path)} already exists; it is never overwritten")
    require_structure_selfcheck(cfg)
    check_seeds_disjoint(cfg)
    runs = read_jsonl(stage_dir(cfg) / "runs.jsonl")
    if runs:
        raise RuntimeError(f"{len(runs)} main VQC run(s) already exist; the lock must come before any main run")
    if cfg["train"].get("n_inits") is None:
        raise RuntimeError("train.n_inits must be set before the lock")
    specs, _, ref = structure_context(cfg)
    ladder = build_ladder(cfg)
    det = detection_lookup(cfg, specs, cfg["vqc"]["tasks"], cfg["seeds"])
    cells = plan_cells(cfg, specs, ladder, det)
    caps = ensure_capabilities(cfg, distinct_lists(cells))
    a = cfg["analysis"]
    tasks = {}
    for t in cfg["vqc"]["tasks"]:
        tl = task_lists(cfg, specs[t], ladder)
        tasks[t] = {"spec": specs[t], "tau": ref[t]["tau"], "margin": ref[t]["margin"],
                    "kept_fraction": ref[t]["kept_fraction"], "chain_rung": tl["_chain_rung"],
                    "lists": {lb: [list(e) for e in tl[lb]] for lb in LABELS if lb != "detected"}}
    cell_out = {}
    for c in cells:
        d = det[(c["task"], c["seed"])]
        cell_out[f"{c['task']}|{c['seed']}"] = {
            "task": c["task"], "seed": c["seed"], "labels": c["labels"], "n_pairs": c["n_pairs"], "runs": c["runs"],
            "detected_groups": c["detected_groups"],
            "detection": {"accepted": d["accepted"], "exact": d["exact"], "pair_precision": d["pair_precision"],
                          "pair_recall": d["pair_recall"], "detector_seconds": d["detector_seconds"],
                          "data_hash": d["data_hash"]}}
    exact = [cell_out[k]["detection"]["exact"] for k in cell_out]
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "study": "structure",
        "config_path": cfg["_config_path"], "config_hash": config_hash(cfg), "shared_hash": shared_hash(cfg),
        "code_hash": structure_code_hash(), "seeds": [int(s) for s in cfg["seeds"]], "tasks_order": list(cfg["vqc"]["tasks"]),
        "topologies": list(cfg["vqc"]["topologies"]),
        "recipe": recipe(cfg), "recipe_hash": recipe_hash(cfg),
        "tasks": tasks, "cells": cell_out,
        "capability": {k: {"edges": v["edges"], "n_pairs": v["n_pairs"], "mean": v["mean"], "sd": v["sd"]} for k, v in caps.items()},
        "detector": {"settings": cfg["detector"], "native": cfg["native"], "detector_hash": detector_hash(cfg),
                     "profile_hash": profile_hash(cfg), "store": cfg["detector_store"],
                     "rows_hash": canonical_hash([det[k] for k in sorted(det)])},
        "topology_rules": {
            "none": "empty", "oracle": "per true group (sorted members), the path f1-f2, f2-f3, ...; groups by smallest member",
            "detected": "the oracle construction on the detector's groups for that (task, seed); empty if none",
            "mismatched": ("as many CNOTs as the oracle on pairs (i < j) never inside one true group, drawn without "
                           "repetition from the structure seed, draw order kept"
                           + ("; no connected component holds two members of one group"
                              if cfg["topologies"]["mismatched_forbid_indirect"] else "")),
            "chain_same_count": "the ladder rung with the oracle's CNOT count",
            "ring": f"ladder rung {cfg['topologies']['ring_rung']}", "complete": f"ladder rung {cfg['topologies']['complete_rung']}",
            "dedupe": "identical lists within a (task, seed) are one run (order and orientation matter)"},
        "tolerance_rule": {
            "best": "the topology with the highest mean test accuracy over the main seeds (labels sharing a run share its accuracies)",
            "tolerance": f"max(sample SD (ddof=1) of the best topology's test accuracies, {a['tolerance_min_points']} accuracy points)",
            "within": "a topology is within tolerance of X if its mean >= X's mean - tolerance"},
        "predictions": {"text": predictions_text(a),
                        "thresholds": {k: a[k] for k in ("tolerance_min_points", "p1_tasks", "p1_max_gain_points",
                                                         "p1_chain_tasks", "p2_min_tasks", "p3_min_exact_rate", "p4_min_tasks")},
                        "changed_before_lock": {"P1": _note(cfg, "p1_limits")}},
        "decided_before_training": decided_before_training(cfg, cell_out),
        "exploratory_not_locked": ["capability against accuracy (one point per topology)", "Spearman(capability, accuracy) per task",
                                   "the repair block (configs/structure_repair.yaml)", "the detector and the order profile on the main study's tasks",
                                   "the order profile and the approximation table"],
        "plan": {"runs": sum(len(c["runs"]) for c in cells), "cells": len(cells),
                 "detections_exact": f"{sum(exact)} of {len(exact)}"},
    }
    write_json(path, payload)
    pre = payload["decided_before_training"]
    print(f"wrote {rel(path)}: {len(cells)} (task, seed) cells, {payload['plan']['runs']} distinct runs; "
          f"exact detections {payload['plan']['detections_exact']}")
    print(f"decided before training: P3 {'met' if pre['P3']['met'] else 'not met'} ({pre['P3']['exact']} of "
          f"{pre['P3']['of']} exact, need {pre['P3']['min_rate'] * 100:.0f}%); detected uses the oracle's list in "
          f"{pre['detected_equals_oracle']['cells']} of {pre['detected_equals_oracle']['of']} cells, on every seed for "
          f"{pre['detected_equals_oracle']['n_tasks_on_every_seed']} of {pre['detected_equals_oracle']['n_tasks']} tasks")
    print(f"P1 limits: mismatched and chain_same_count at most {a['p1_max_gain_points']} points above none "
          "(reason in predictions.changed_before_lock)")
    print("\nCommit the lock before any structure main run (from the repository root):")
    print("  git add synthetic_study/src/structure synthetic_study/configs/structure_pilot.yaml "
          "synthetic_study/configs/structure_main.yaml synthetic_study/configs/structure_repair.yaml "
          "synthetic_study/tests/test_structure.py synthetic_study/docs/structure_study.md "
          "synthetic_study/results/structure_pilot synthetic_study/results/structure_main synthetic_study/lock/structure_lock.json")
    print('  git commit -m "Structure study: lock predictions before the main run"')
    print("  git tag structure-lock-v1")


def require_structure_lock(cfg: dict) -> dict:
    path = lock_file(cfg)
    if not path.exists():
        raise RuntimeError(f"no structure lock at {rel(path)}: run the structure-lock subcommand first")
    lock = read_json(path)
    if lock.get("study") != "structure":
        raise RuntimeError(f"{rel(path)} is not a structure-study lock")
    if lock["config_path"] != cfg["_config_path"]:
        raise RuntimeError(f"the structure lock belongs to {lock['config_path']}, not {cfg['_config_path']}")
    if lock["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']} changed after the structure lock was written (hash mismatch); "
                           "it is frozen once the lock exists")
    return lock


def locked_detections(lock: dict) -> dict:
    return {(c["task"], int(c["seed"])): {"detected_groups": c["detected_groups"]} for c in lock["cells"].values()}


def compare_plan(lock: dict, specs: dict, cells: list, ref: dict) -> None:
    for t, entry in lock["tasks"].items():
        if specs.get(t) != entry["spec"]:
            raise RuntimeError(f"{t}: the task spec differs from the locked one")
        if ref[t]["tau"] != entry["tau"] or ref[t]["margin"] != entry["margin"]:
            raise RuntimeError(f"{t}: tau or margin differs from the locked value")
    if len(cells) != len(lock["cells"]):
        raise RuntimeError(f"the plan has {len(cells)} cells, the lock {len(lock['cells'])}")
    for c in cells:
        locked = lock["cells"].get(f"{c['task']}|{c['seed']}")
        if locked is None or locked["labels"] != c["labels"] or locked["runs"] != c["runs"]:
            raise RuntimeError(f"{c['task']} seed {c['seed']}: the topology lists differ from the locked ones")


def require_repair_lock(cfg: dict) -> dict:
    path = lock_file(cfg)
    if not path.exists():
        raise RuntimeError(f"no structure lock at {rel(path)}: the repair block runs after the lock")
    lock = read_json(path)
    if lock.get("study") != "structure":
        raise RuntimeError(f"{rel(path)} is not a structure-study lock")
    if lock["shared_hash"] != shared_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']}: shared sections differ from the locked main config's")
    if lock["config_path"] != cfg.get("main_config"):
        raise RuntimeError(f"{cfg['_config_path']}: main_config must be {lock['config_path']}")
    bad = ([t for t in vqc_tasks(cfg) if t not in lock["tasks"]],
           [int(s) for s in cfg["seeds"] if int(s) not in lock["seeds"]])
    if any(bad):
        raise RuntimeError(f"{cfg['_config_path']}: tasks {bad[0]} or seeds {bad[1]} are not in the lock")
    return lock


def compare_repair_plan(lock: dict, cells: list) -> None:
    for c in cells:
        locked = lock["cells"][f"{c['task']}|{c['seed']}"]
        for lb, key in c["labels"].items():
            if locked["labels"].get(lb) != key:
                raise RuntimeError(f"{c['task']} seed {c['seed']} {lb}: list {key} differs from the locked "
                                   f"{locked['labels'].get(lb)}")
