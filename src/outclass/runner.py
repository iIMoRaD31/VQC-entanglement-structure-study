"""main, status and repair: the circuit runs of the locked plan, resumable and parallel.

Circuit and recipe: the structure study's (src.circuits, src.simulator, src.vqc.train_selected): 8 qubits,
qubit i carries feature i, RY(x_i) once, L = 2 layers of RY, RZ on every qubit closed by the cell's CNOT list
(the same list in both layers), <Z_i> on every qubit, a linear head, BCE; recipe A (config train).
One run = one distinct list of a (task, seed); it records every label it stands for. Seeds are the outer loop.
Each finished run is appended at once to results/<stage>/runs.jsonl; a rerun skips finished runs; lines made
with another recipe stop the run. --stop-after-hours: no new run starts after the limit.

main: first the RBF-SVM reference of every (task, seed) (svm.jsonl), then the circuits.
repair (configs/outclass_repair.yaml): every run of the tasks whose O1 or O2 condition fails in the complete
main run (or the tasks given with --tasks), with train.n_inits = 3; results/outclass_repair/.

Before any run: a passing selfcheck for the current code and the main config; the lock (main config path and
hash, task specs, references, recipe); the recomputed plan equals the locked one; every job checks that its data
hash to the locked value.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..common import append_jsonl, canonical_hash, deadline_from_hours, execute, read_jsonl, stage_dir
from ..vqc import _init_worker, n_inits, train_selected
from .classical import cells as classical_cells, run_svm, svm_rows
from .config import main_config_of, require_outclass_selfcheck
from .plan import plan_cells
from .tasks import build_specs, ensure_reference, splits_hash, task_splits

RUNS_FILE = "runs.jsonl"


def recipe(cfg: dict) -> dict:
    return {"train": cfg["train"], "layers": cfg["circuit"]["layers"], "n_qubits": cfg["n_qubits"], "data": cfg["data"],
            "share": cfg["tasks"]["share"]}


def recipe_hash(cfg: dict) -> str:
    return canonical_hash(recipe(cfg))


def _job(payload: tuple) -> dict:
    cfg, specs, ref, task, seed, key, edges, labels, dhash, workers, extra = payload
    t0 = time.perf_counter()
    splits = task_splits(cfg, specs, ref, task, seed)
    got = splits_hash(splits)
    if got != dhash:
        raise RuntimeError(f"{task} seed {seed}: the data differ from the locked data (hash {got[:12]} != {dhash[:12]})")
    out = train_selected(splits, [tuple(e) for e in edges], cfg, seed)
    return {"task": task, "seed": int(seed), "key": key, "edges": edges, "labels": labels, "n_pairs": len(edges),
            "data_hash": dhash, "recipe_hash": recipe_hash(cfg), "torch": torch.__version__, "workers": int(workers),
            **extra, **out, "job_s": time.perf_counter() - t0}


def compare_plan(lock: dict, cells: list) -> None:
    for c in cells:
        locked = lock["cells"][f"{c['task']}|{c['seed']}"]
        if locked["labels"] != c["labels"] or [r["edges"] for r in locked["runs"]] != [r["edges"] for r in c["runs"]]:
            raise RuntimeError(f"{c['task']} seed {c['seed']}: the recomputed lists differ from the locked ones")


def prepare(cfg: dict) -> dict:
    from .locking import locked_cells, require_outclass_lock
    require_outclass_selfcheck(cfg)
    lock = require_outclass_lock(cfg)
    specs = build_specs(cfg)
    if canonical_hash(specs) != lock["specs_hash"]:
        raise RuntimeError("the task specs differ from the locked ones")
    ref = ensure_reference(cfg, specs)
    for t, v in lock["tasks"].items():
        if (ref[t]["tau"], ref[t]["margin"]) != (v["reference"]["tau"], v["reference"]["margin"]):
            raise RuntimeError(f"{t}: tau / margin differ from the locked ones")
    main = main_config_of(cfg)
    if cfg["stage"] == "main":
        if lock["recipe_hash"] != recipe_hash(cfg):
            raise RuntimeError("the recipe differs from the locked one")
    else:
        mine = recipe(cfg)
        base = dict(mine, train={k: v for k, v in mine["train"].items() if k not in cfg["train_override"]})
        locked = dict(lock["recipe"], train={k: v for k, v in lock["recipe"]["train"].items() if k not in cfg["train_override"]})
        if canonical_hash(base) != canonical_hash(locked):
            raise RuntimeError("the repair recipe differs from the locked one beyond train_override")
    cells = locked_cells(lock)
    det = {(c["task"], c["seed"]): c["detected_groups"] for c in cells}
    truth = {t: v["spec"]["groups"] for t, v in lock["tasks"].items()}
    compare_plan(lock, plan_cells(main, list(lock["vqc_tasks"]), lock["seeds"], det, truth))
    return {"lock": lock, "specs": specs, "ref": ref, "cells": cells}


def jobs_of(cells: list, lock: dict) -> list:
    return [(c["task"], c["seed"], r["key"], r["edges"], r["labels"], lock["splits"][f"{c['task']}|{c['seed']}"]["data_hash"])
            for c in cells for r in c["runs"]]


def run_jobs(cfg: dict, ctx: dict, jobs: list, workers: int, deadline=None, extra: dict | None = None) -> int:
    path = stage_dir(cfg) / RUNS_FILE
    rh = recipe_hash(cfg)
    existing = read_jsonl(path)
    other = [r for r in existing if r.get("recipe_hash") != rh]
    if other:
        raise RuntimeError(f"{path.name} in {cfg['results_dir']} holds {len(other)} run(s) made with another recipe; "
                           "move the file aside first")
    done = {(r["task"], r["seed"], r["key"]) for r in existing}
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    if workers > int(cfg["hardware"]["logical_cpus"]):
        print(f"warning: {workers} workers on {cfg['hardware']['logical_cpus']} logical CPUs", flush=True)
    print(f"{cfg['stage']}: {len(jobs)} runs in the plan, {len(jobs) - len(todo)} done, {len(todo)} to run ({workers} "
          f"worker(s), 1 torch thread each, {n_inits(cfg)} initialization(s) per run)", flush=True)
    if not todo:
        return 0
    payloads = [(cfg, ctx["specs"], ctx["ref"], t, s, k, e, lb, dh, workers, extra or {}) for t, s, k, e, lb, dh in todo]
    state = {"done": 0, "t0": time.perf_counter()}

    def on_result(row):
        append_jsonl(path, row)
        state["done"] += 1
        eta = (time.perf_counter() - state["t0"]) / state["done"] * (len(todo) - state["done"])
        print(f"  [{state['done']}/{len(todo)}] {row['task']:12s} seed {row['seed']} {'+'.join(row['labels']):26s} "
              f"pairs {row['n_pairs']:2d}  test {row['test_acc']:.4f}  val {row['val_acc']:.4f}  epochs "
              f"{row['epochs_run']:3d}  {row['job_s']:.0f} s  (about {eta / 3600:.1f} h left)", flush=True)

    execute(_job, payloads, workers, on_result, deadline, _init_worker)
    left = len(todo) - state["done"]
    print(f"{cfg['stage']}: {state['done']} run(s) finished this session, {left} left" +
          ("; rerun the same command to continue" if left else ""), flush=True)
    return left


def run_main(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    if cfg["stage"] != "main":
        raise SystemExit("main takes the main config; the repair block runs with  repair")
    ctx = prepare(cfg)
    deadline = deadline_from_hours(stop_after_hours)
    left = run_svm(cfg, ctx["lock"], ctx["specs"], ctx["ref"], workers, deadline)
    if left:
        print(f"stopped at the time limit during the SVM reference ({left} left); rerun the same command", flush=True)
        return left
    return run_jobs(cfg, ctx, jobs_of(ctx["cells"], ctx["lock"]), workers, deadline)


def repair_tasks(cfg: dict, override: list | None) -> tuple:
    """(tasks, how): the --tasks override, or the tasks whose O1 or O2 condition fails in the complete main run."""
    if override:
        bad = [t for t in override if t not in cfg["vqc"]["tasks"]]
        if bad:
            raise SystemExit(f"--tasks {bad} are not tasks of the study")
        return list(override), "--tasks " + ",".join(override)
    rule = cfg["repair"]["task_rule"]
    if rule != "o1_or_o2_fails":
        raise ValueError(f"unknown repair.task_rule {rule!r}")
    from .analysis import main_evaluation
    ev = main_evaluation(main_config_of(cfg))
    if ev["missing"]:
        raise SystemExit(f"the main run is incomplete ({len(ev['missing'])} runs missing); the repair rule needs all of them")
    from .rules import failing_tasks
    return failing_tasks(ev["result"], list(cfg["tasks"]["interaction"])), rule


def run_repair(cfg: dict, workers: int, stop_after_hours: float | None = None, override: list | None = None) -> int:
    if cfg["stage"] != "repair":
        raise SystemExit("repair takes the repair config (configs/outclass_repair.yaml)")
    ctx = prepare(cfg)
    tasks, how = repair_tasks(cfg, override)
    if not tasks:
        print("repair: no interaction task fails O1 or O2 in the main run; nothing to repair", flush=True)
        return 0
    cells = [c for c in ctx["cells"] if c["task"] in tasks]
    print(f"repair ({how}): tasks {', '.join(tasks)}; every topology, {n_inits(cfg)} initializations per run", flush=True)
    left = run_jobs(cfg, ctx, jobs_of(cells, ctx["lock"]), workers, deadline_from_hours(stop_after_hours),
                    {"repair_tasks": tasks, "repair_rule": how})
    if not left:
        from .analysis import analyze_repair
        analyze_repair(cfg)
    return left


def status(cfg: dict, workers: int, override: list | None = None) -> None:
    ctx = prepare(cfg)
    cells = ctx["cells"]
    if cfg["stage"] == "repair":
        try:
            tasks, how = repair_tasks(cfg, override)
        except SystemExit as exc:
            print(f"{cfg['_config_path']}: {exc}")
            return
        cells = [c for c in cells if c["task"] in tasks]
        print(f"{cfg['_config_path']} (repair, {how}): tasks {', '.join(tasks) or 'none'}")
    else:
        have = svm_rows(cfg, ctx["lock"])
        print(f"{cfg['_config_path']}: SVM reference {len(have)} / {len(classical_cells(cfg))} (task, seed)")
    plan = {(c["task"], c["seed"], r["key"]) for c in cells for r in c["runs"]}
    runs = [r for r in read_jsonl(stage_dir(cfg) / RUNS_FILE) if (r["task"], r["seed"], r["key"]) in plan]
    left = len(plan) - len(runs)
    print(f"  circuit runs: done {len(runs)} / {len(plan)}")
    if runs:
        mean = float(np.mean([r["job_s"] for r in runs]))
        print(f"  mean {mean:.0f} s per run (measured with {sorted({int(r['workers']) for r in runs})} worker(s)); about "
              f"{left * mean / workers / 3600:.1f} h left at {workers} worker(s)")
    elif cfg["stage"] == "main":
        p = ctx["lock"]["projection"]
        print(f"  no runs yet; the lock projected {p['typical_hours']:.1f} h at {p['workers']} workers (worst case "
              f"{p['worst_case_hours']:.1f} h)")
    by = {}
    for c in cells:
        for r in c["runs"]:
            by.setdefault(c["task"], [0, 0])[0] += 1
    for r in runs:
        by[r["task"]][1] += 1
    print("  per task: " + ", ".join(f"{t} {d}/{n}" for t, (n, d) in by.items()))
