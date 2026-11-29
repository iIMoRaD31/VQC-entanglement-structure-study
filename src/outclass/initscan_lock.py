"""initscan-lock: lock/outclass_initscan_lock.json, written once after initscan-selfcheck and before any training.

It freezes: the config path and hash, the code hash; the out-of-class lock it reads (path, SHA-256, creation time,
config hash); every (task, seed, topology) cell with its list, run key and data hash, copied from the out-of-class
lock; the classical ceilings (b); the arms, n_inits and the init-seed rule; the recipe and its hash per arm; the
locked reading rules W1-W5 (wording verbatim from rule_text) and how the code evaluates them; the reading
paragraphs; the list of descriptive outputs; the training count and the projected run time.
It prints the git commands (it runs no git command itself).
"""
from __future__ import annotations

import datetime as dt
import hashlib

from ..common import canonical_hash, config_hash, read_json, rel, stage_dir, study_path, write_json
from .config import outclass_code_hash
from .initscan import (CLI, RULES, TRAININGS_FILE, arm_names, arm_text, lock_file, outclass_cfg, plan_cells, plan_jobs,
                       projection, recipe, recipe_hash, require_initscan_selfcheck)

DESCRIPTIVE = ["per (task, topology, arm): selected accuracy per seed, mean ± SD, best-of-3 versus mean-of-3",
               "the share of the initialisations within share_within_points of the ceiling (b)",
               "the epoch-1 gradient norm of the quantum parameters per initialisation",
               "the paired differences wide - small, medium - small and detected - mismatched per arm",
               "whether the small arm's initialisation 0 reproduces outclass_main's run (test accuracy, validation "
               "loss, epochs)", "mismatched under every arm", "every per-initialisation number"]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    h.update(study_path(path).read_bytes())
    return h.hexdigest()


def operationalization(icfg: dict) -> dict:
    r, a = icfg["rules"], icfg["arms"]
    ref = icfg["reference_arm"]
    others = [x for x in arm_names(icfg) if x != ref]
    seeds = [int(s) for s in icfg["seeds"]]
    return {
        "selection": (f"per (task, seed, topology, arm) the {icfg['n_inits']} initialisations (init seed j = seed + j x "
                      "init_seed_stride, the same in every arm); the selected one has the lowest validation loss (the "
                      "earliest on ties); its test accuracy is the cell's result. A cell counts only with all "
                      f"{icfg['n_inits']} initialisations present."),
        "means": f"means over the seeds {seeds} of the selected test accuracy; a rule whose inputs miss a seed is reported as "
                 "not evaluable, with the reason.",
        "best": (f"{ref} = {arm_text(a[ref])}; best = max over {', '.join(f'{x} = {arm_text(a[x])}' for x in others)} of "
                 "detected's mean (the earlier arm in this order on ties); ceiling = ceiling (b) of the out-of-class lock."),
        "W1": f"best >= {ref} + {r['gain_points']} points and best >= ceiling - {r['ceiling_gap_points']} points.",
        "W2": f"best >= {ref} + {r['gain_points']} points and best < ceiling - {r['ceiling_gap_points']} points.",
        "W3": f"best < {ref} + {r['gain_points']} points (exactly one of W1, W2, W3 holds per task).",
        "W4": (f"in the arm that gave best: mean(detected) - mean(mismatched) >= {r['placement_points']} points. If W4 fails "
               "and W1 or W2 holds, the text says that this start helps any CNOT placement and not specifically the "
               "detected one; if W4 fails and W3 holds, it says that the start did not help detected either."),
        "W5": (f"on {r['control_task']}, |mean(detected, arm) - mean(detected, {ref})| <= {r['control_points']} points for "
               f"every arm in {others}."),
        "tolerance": "a 1e-9 allowance absorbs float rounding at the thresholds.",
    }


def write_initscan_lock(icfg: dict, workers: int) -> None:
    from .locking import require_outclass_lock
    path = lock_file(icfg)
    if path.exists():
        raise RuntimeError(f"{rel(path)} already exists; it is never overwritten or regenerated")
    require_initscan_selfcheck(icfg)
    if (stage_dir(icfg) / TRAININGS_FILE).exists() and (stage_dir(icfg) / TRAININGS_FILE).read_text().strip():
        raise RuntimeError("trainings already exist; the lock must come before any training")
    mcfg = outclass_cfg(icfg)
    olock = require_outclass_lock(mcfg)
    cells = plan_cells(icfg, olock)
    bad = [c for c in cells if c["status"] != "ok"]
    if bad:
        raise RuntimeError(f"lists missing in the out-of-class lock: {bad}")
    jobs = plan_jobs(icfg, mcfg, cells)
    proj = projection(icfg, jobs, workers)
    tasks = [c["task"] for c in icfg["cells"]]
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "study": "outclass_initscan",
        "config_path": icfg["_config_path"], "config_hash": config_hash(icfg), "code_hash": outclass_code_hash(),
        "outclass_lock": {"path": mcfg["lock_path"], "sha256": file_sha256(mcfg["lock_path"]),
                          "created_utc": olock["created_utc"], "config_hash": olock["config_hash"],
                          "config_path": olock["config_path"]},
        "seeds": [int(s) for s in icfg["seeds"]], "cells": cells, "cells_hash": canonical_hash(cells),
        "ceiling_b": {t: olock["ceiling_b"][t] for t in tasks},
        "arms": icfg["arms"], "arm_text": {k: arm_text(v) for k, v in icfg["arms"].items()},
        "reference_arm": icfg["reference_arm"], "n_inits": int(icfg["n_inits"]),
        "init_seed_rule": (f"init seed of initialisation j = init_seed_base ({mcfg['train']['init_seed_base']}) + seed + j x "
                           f"init_seed_stride ({mcfg['train']['init_seed_stride']}), the same in every arm"),
        "recipe": {a: recipe(mcfg, icfg, a) for a in arm_names(icfg)},
        "recipe_hash": {a: recipe_hash(mcfg, icfg, a) for a in arm_names(icfg)},
        "rules": {"text": {k: " ".join(str(v).split()) for k, v in icfg["rule_text"].items()},
                  "operationalization": operationalization(icfg), "thresholds": icfg["rules"]},
        "reading_text": {k: " ".join(str(v).split()) for k, v in icfg["reading_text"].items()},
        "descriptive_not_locked": DESCRIPTIVE,
        "plan": {"cells": len(cells), "runs": len(cells) * len(icfg["arms"]), "trainings": len(jobs)},
        "projection": proj,
    }
    write_json(path, payload)
    print(f"wrote {rel(path)}: {len(cells)} (task, seed, topology) cells x {len(icfg['arms'])} arms x {icfg['n_inits']} "
          f"initialisations = {len(jobs)} trainings; projected about {proj['typical_hours']:.1f} h at {workers} workers "
          f"(worst case {proj['worst_case_hours']:.1f} h)")
    print("\nCells (lists from the out-of-class lock):")
    for c in cells:
        print(f"  {c['task']:12s} seed {c['seed']}  {c['topology']:10s} CNOTs {c['key']}")
    print("\nCeilings (b): " + ", ".join(f"{t} {v * 100:.1f}%" for t, v in payload["ceiling_b"].items()))
    print("\nLocked reading rules:")
    print(f"  {payload['rules']['text']['common']}")
    for k in RULES:
        print(f"  {k}: {payload['rules']['text'][k]}")
    print("\nCommit the lock and tag it before any training (from the repository root):")
    print("  git add synthetic_study/lock/outclass_initscan_lock.json synthetic_study/results/outclass_initscan")
    print('  git commit -m "Out-of-class initialisation scan: lock reading rules W1-W5"')
    print("  git tag outclass-initscan-v1")
    print(f"\nThen:  {CLI} initscan --workers {workers}")


def require_initscan_lock(icfg: dict) -> dict:
    path = lock_file(icfg)
    if not path.exists():
        raise RuntimeError(f"no initscan lock at {rel(path)}: run  {CLI} initscan-lock  first")
    lock = read_json(path)
    if lock.get("study") != "outclass_initscan":
        raise RuntimeError(f"{rel(path)} is not an initscan lock")
    if lock["config_path"] != icfg["_config_path"] or lock["config_hash"] != config_hash(icfg):
        raise RuntimeError(f"{icfg['_config_path']} changed after the initscan lock was written (hash mismatch); it is frozen")
    mcfg = outclass_cfg(icfg)
    if file_sha256(mcfg["lock_path"]) != lock["outclass_lock"]["sha256"]:
        raise RuntimeError(f"{mcfg['lock_path']} changed after the initscan lock was written")
    return lock
