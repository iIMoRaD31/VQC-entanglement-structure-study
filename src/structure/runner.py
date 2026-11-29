"""The structure study's VQC runs: plan, resumable parallel runner, status.

Plan of a config: seeds (outer loop) x vqc.tasks x the distinct lists among vqc.topologies (identical
lists within a (task, seed) are one run; the run records every label it stands for). The repair block
may instead list named vqc.parts, each its own tasks x topologies; structure-repair --part NAME runs one
part. Training: the main
study's recipe and loop (src.vqc.train_selected: n_inits initializations, the lowest validation loss
kept) on the main study's circuit and simulator, with an explicit CNOT list in both layers.

Before any run (structure-pilot, structure-main, structure-repair):
  - the structure selfcheck of this config passed for the current code and config;
  - pilot: the detector's groups of every (task, seed) are in the detector store (detector-check);
  - main: lock/structure_lock.json exists, holds this config's path and hash, and the recomputed plan
    (task specs, every label's list per (task, seed)) equals the locked one;
  - repair: the lock exists, the shared sections of this config hash to the locked value, and its tasks
    and seeds are locked tasks and seeds.
Then the capability of every distinct list, the classical references (classical.reference_models), and
the VQC runs. One JSON line per finished run (results/<stage>/runs.jsonl); a rerun skips finished runs;
lines made with another recipe stop the run. --stop-after-hours: no new run starts after the limit.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..circuits import build_ladder
from ..common import append_jsonl, canonical_hash, deadline_from_hours, execute, read_jsonl, stage_dir
from ..vqc import _init_worker, n_inits, train_selected
from .config import LABELS, require_structure_selfcheck, vqc_labels, vqc_parts, vqc_tasks
from .references import ensure_capabilities, run_references
from .spec import structure_context, structure_split
from .topology import cell_lists, dedupe


def recipe(cfg: dict) -> dict:
    return {"train": cfg["train"], "layers": cfg["circuit"]["layers"], "n_qubits": cfg["n_qubits"], "data": cfg["data"],
            "structure": cfg["structure"]}


def recipe_hash(cfg: dict) -> str:
    return canonical_hash(recipe(cfg))


def select_parts(cfg: dict, part: str | None) -> list:
    """The config's vqc parts, or only the named one (repair: structure-repair --part NAME)."""
    parts = vqc_parts(cfg)
    if part is None:
        return parts
    chosen = [p for p in parts if p[0] == part]
    if not chosen:
        raise SystemExit(f"{cfg['_config_path']}: no vqc part {part!r}; parts: {[p[0] for p in parts]}")
    return chosen


def plan_cells(cfg: dict, specs: dict, ladder: list, detections: dict | None, part: str | None = None) -> list:
    """[{task, seed, part, labels: {label: key}, n_pairs: {label: count}, runs: [{key, edges, labels}], detected_groups}]
    Seeds are the outer loop; within a seed, the parts (one part 'all' unless vqc.parts) and their tasks in order."""
    cells = []
    for seed in [int(s) for s in cfg["seeds"]]:
        for name, tasks, labels in select_parts(cfg, part):
            for task in tasks:
                groups = None
                if "detected" in labels:
                    groups = detections[(task, seed)]["detected_groups"]
                lists = cell_lists(cfg, specs[task], ladder, labels, groups)
                runs = dedupe(lists)
                cells.append({"task": task, "seed": seed, "part": name,
                              "labels": {lb: r["key"] for r in runs for lb in r["labels"]},
                              "n_pairs": {lb: len(lists[lb]) for lb in labels}, "runs": runs, "detected_groups": groups})
    return cells


def plan_jobs(cells: list) -> list:
    return [(c["task"], c["seed"], r["key"], r["edges"], r["labels"]) for c in cells for r in c["runs"]]


def distinct_lists(cells: list) -> dict:
    return {r["key"]: r["edges"] for c in cells for r in c["runs"]}


def _vqc_job(payload: tuple) -> dict:
    cfg, ref, spec, task, seed, key, edges, labels, workers = payload
    t0 = time.perf_counter()
    splits = structure_split(cfg, spec, ref, seed)
    out = train_selected(splits, [tuple(e) for e in edges], cfg, seed)
    return {"task": task, "seed": int(seed), "key": key, "edges": edges, "labels": labels, "n_pairs": len(edges),
            "recipe_hash": recipe_hash(cfg), "torch": torch.__version__, "workers": int(workers), **out,
            "job_s": time.perf_counter() - t0}


def run_vqc(cfg: dict, specs: dict, ref: dict, jobs: list, workers: int, deadline=None) -> int:
    path = stage_dir(cfg) / "runs.jsonl"
    rh = recipe_hash(cfg)
    existing = read_jsonl(path)
    other = [r for r in existing if r.get("recipe_hash") != rh]
    if other:
        raise RuntimeError(f"{path.name} in {cfg['results_dir']} holds {len(other)} run(s) made with another recipe; "
                           "move the file aside first")
    done = {(r["task"], r["seed"], r["key"]) for r in existing}
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    hw = cfg["hardware"]
    if workers > int(hw["logical_cpus"]):
        print(f"warning: {workers} workers on {hw['logical_cpus']} logical CPUs", flush=True)
    print(f"VQC: {len(jobs)} runs in the plan, {len(jobs) - len(todo)} done, {len(todo)} to run ({workers} worker(s), "
          f"{n_inits(cfg)} initialization(s) per run)", flush=True)
    if not todo:
        return 0
    payloads = [(cfg, ref, specs[t], t, s, k, e, lb, workers) for t, s, k, e, lb in todo]
    finished, t0 = [0], time.perf_counter()

    def on_result(row):
        append_jsonl(path, row)
        finished[0] += 1
        eta = (time.perf_counter() - t0) / finished[0] * (len(todo) - finished[0])
        print(f"  [{finished[0]}/{len(todo)}] {row['task']:9s} seed {row['seed']:4d} {'+'.join(row['labels']):28s} "
              f"pairs {row['n_pairs']:2d}  test {row['test_acc']:.4f}  val {row['val_acc']:.4f}  epochs "
              f"{row['epochs_run']:3d}  {row['job_s']:.0f} s  (rough time left {eta / 60:.0f} min)", flush=True)

    execute(_vqc_job, payloads, workers, on_result, deadline, _init_worker)
    left = len(todo) - finished[0]
    print(f"VQC: {finished[0]} run(s) finished this session, {left} left" +
          ("; rerun the same command to continue" if left else ""), flush=True)
    return left


def prepare(cfg: dict, part: str | None = None) -> dict:
    """Every check before a run; returns {specs, ref, ladder, cells, jobs}. part: repair only (one vqc part)."""
    if part is not None and cfg["stage"] != "repair":
        raise SystemExit("--part applies to the repair block only")
    require_structure_selfcheck(cfg)
    specs, _, ref = structure_context(cfg)
    ladder = build_ladder(cfg)
    stage = cfg["stage"]
    if stage == "pilot":
        detections = None
        if "detected" in vqc_labels(cfg):
            from .detector import detection_lookup
            detections = detection_lookup(cfg, specs, vqc_tasks(cfg), cfg["seeds"])
        cells = plan_cells(cfg, specs, ladder, detections)
    elif stage == "main":
        from .locking import locked_detections, require_structure_lock
        lock = require_structure_lock(cfg)
        cells = plan_cells(cfg, specs, ladder, locked_detections(lock))
        from .locking import compare_plan
        compare_plan(lock, specs, cells, ref)
    else:
        from .locking import require_repair_lock
        lock = require_repair_lock(cfg)
        if "detected" in vqc_labels(cfg):
            raise ValueError("the repair block takes fixed topologies only (no detected)")
        cells = plan_cells(cfg, specs, ladder, None, part)
        from .locking import compare_repair_plan
        compare_repair_plan(lock, cells)
    return {"specs": specs, "ref": ref, "ladder": ladder, "cells": cells, "jobs": plan_jobs(cells)}


def run_stage(cfg: dict, workers: int, stop_after_hours: float | None = None, part: str | None = None) -> int:
    ctx = prepare(cfg, part)
    if part is not None:
        print(f"{cfg['_config_path']}: part {part} only ({len(ctx['jobs'])} runs)", flush=True)
    deadline = deadline_from_hours(stop_after_hours)
    ensure_capabilities(cfg, distinct_lists(ctx["cells"]))
    pairs = sorted({(c["task"], c["seed"]) for c in ctx["cells"]}, key=lambda p: (p[1], p[0]))
    left = run_references(cfg, ctx["specs"], ctx["ref"], pairs, workers, deadline)
    if left:
        print(f"stopped at the time limit during the classical references ({left} left); rerun the same command", flush=True)
        return left
    return run_vqc(cfg, ctx["specs"], ctx["ref"], ctx["jobs"], workers, deadline)


def status(cfg: dict, workers: int, part: str | None = None) -> None:
    ctx = prepare(cfg, part)
    plan = {(t, s, k) for t, s, k, _, _ in ctx["jobs"]}
    runs = [r for r in read_jsonl(stage_dir(cfg) / "runs.jsonl") if (r["task"], r["seed"], r["key"]) in plan]
    secs = [float(r["job_s"]) for r in runs]
    measured = sorted({int(r["workers"]) for r in runs})
    left = len(plan) - len(runs)
    mean = float(np.mean(secs)) if secs else None
    print(f"{cfg['_config_path']} ({cfg['stage']}{', part ' + part if part else ''}): done {len(runs)} / {len(plan)} runs")
    if len({c["part"] for c in ctx["cells"]}) > 1:
        done_keys = {(r["task"], r["seed"], r["key"]) for r in runs}
        per = {}
        for c in ctx["cells"]:
            for r in c["runs"]:
                d = per.setdefault(c["part"], [0, 0])
                d[0] += 1
                d[1] += (c["task"], c["seed"], r["key"]) in done_keys
        print("  per part: " + ", ".join(f"{name} {d}/{t}" for name, (t, d) in per.items()))
    if mean is None:
        print("  no runs yet: no estimate")
    else:
        print(f"  mean {mean:.0f} s per run (measured with {measured} worker(s)); remaining about "
              f"{left * mean / workers / 3600:.1f} h at {workers} worker(s), assuming perfect scaling")
    by = {}
    for c in ctx["cells"]:
        for r in c["runs"]:
            lab = r["labels"][0]
            by.setdefault(lab, [0, 0])[0] += 1
    for r in runs:
        lab = r["labels"][0]
        if lab in by:
            by[lab][1] += 1
    print("  per first label: " + ", ".join(f"{lb} {d}/{t}" for lb, (t, d) in sorted(by.items(), key=lambda kv: LABELS.index(kv[0]))))
