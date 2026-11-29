"""main and status (Part B4): the circuit runs of the locked plan, resumable and parallel.

Circuit and recipe: the synthetic study's (src.circuits, src.simulator, src.vqc.train_selected): 8 qubits,
qubit i carries feature i, RY(x_i) once, L = 2 layers of RY, RZ on every qubit closed by the cell's CNOT
list (the same list in both layers), <Z_i> on every qubit, a linear head, BCE; recipe A (config train).
One run = one distinct list of a (task, seed); it records every label it stands for. Seeds are the outer
loop. Each finished run is appended at once to results/real_main/runs.jsonl; a rerun skips finished runs;
lines made with another recipe stop the run. --stop-after-hours: no new run starts after the limit.

Before any run: a passing real selfcheck for the current code and config, the lock (config hash), and
every feature file of the plan hashing to its locked value.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..common import append_jsonl, canonical_hash, deadline_from_hours, execute, read_jsonl
from ..vqc import _init_worker, n_inits, train_selected
from .config import assert_eight, main_dir, require_real_selfcheck
from .features import load_features, splits_of

RUNS_FILE = "runs.jsonl"


def recipe(cfg: dict) -> dict:
    return {"train": cfg["train"], "layers": cfg["circuit"]["layers"], "n_qubits": cfg["n_qubits"],
            "n_features": cfg["n_features"], "pipeline": cfg["pipeline"]}


def recipe_hash(cfg: dict) -> str:
    return canonical_hash(recipe(cfg))


def _job(payload: tuple) -> dict:
    cfg, task, seed, key, edges, labels, fhash, workers = payload
    t0 = time.perf_counter()
    arrays, _ = load_features(cfg, task, seed, fhash)
    splits = splits_of(arrays)
    for s, (X, _) in splits.items():
        assert_eight(X.shape[1], cfg["n_qubits"], f"{task} seed {seed} {s}")
    out = train_selected(splits, [tuple(e) for e in edges], cfg, seed)
    return {"task": task, "seed": int(seed), "key": key, "edges": edges, "labels": labels, "n_pairs": len(edges),
            "feature_hash": fhash, "recipe_hash": recipe_hash(cfg), "torch": torch.__version__, "workers": int(workers),
            **out, "job_s": time.perf_counter() - t0}


def prepare(cfg: dict) -> dict:
    from .locking import locked_cells, require_real_lock
    require_real_selfcheck(cfg)
    lock = require_real_lock(cfg)
    if lock["recipe_hash"] != recipe_hash(cfg):
        raise RuntimeError("the recipe differs from the locked one")
    cells = locked_cells(lock)
    for c in cells:
        fh = lock["features"][f"{c['task']}|{c['seed']}"]["feature_hash"]
        load_features(cfg, c["task"], c["seed"], fh)            # raises if a feature file changed
    jobs = [(c["task"], c["seed"], r["key"], r["edges"], r["labels"],
             lock["features"][f"{c['task']}|{c['seed']}"]["feature_hash"]) for c in cells for r in c["runs"]]
    return {"lock": lock, "cells": cells, "jobs": jobs}


def run_main(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    ctx = prepare(cfg)
    path = main_dir(cfg) / RUNS_FILE
    rh = recipe_hash(cfg)
    existing = read_jsonl(path)
    other = [r for r in existing if r.get("recipe_hash") != rh]
    if other:
        raise RuntimeError(f"{path.name} holds {len(other)} run(s) made with another recipe; move the file aside first")
    done = {(r["task"], r["seed"], r["key"]) for r in existing}
    todo = [j for j in ctx["jobs"] if (j[0], j[1], j[2]) not in done]
    if workers > int(cfg["hardware"]["logical_cpus"]):
        print(f"warning: {workers} workers on {cfg['hardware']['logical_cpus']} logical CPUs", flush=True)
    print(f"main: {len(ctx['jobs'])} runs in the locked plan, {len(ctx['jobs']) - len(todo)} done, {len(todo)} to run "
          f"({workers} worker(s), 1 torch thread each, {n_inits(cfg)} initialization(s) per run)", flush=True)
    if not todo:
        return 0
    payloads = [(cfg, t, s, k, e, lb, fh, workers) for t, s, k, e, lb, fh in todo]
    state = {"done": 0, "t0": time.perf_counter()}

    def on_result(row):
        append_jsonl(path, row)
        state["done"] += 1
        eta = (time.perf_counter() - state["t0"]) / state["done"] * (len(todo) - state["done"])
        print(f"  [{state['done']}/{len(todo)}] {row['task']:20s} seed {row['seed']} {'+'.join(row['labels']):22s} "
              f"pairs {row['n_pairs']:2d}  test {row['test_acc']:.4f}  val {row['val_acc']:.4f}  epochs "
              f"{row['epochs_run']:3d}  {row['job_s']:.0f} s  (about {eta / 3600:.1f} h left)", flush=True)

    execute(_job, payloads, workers, on_result, deadline_from_hours(stop_after_hours), _init_worker)
    left = len(todo) - state["done"]
    print(f"main: {state['done']} run(s) finished this session, {left} left" +
          ("; rerun the same command to continue" if left else ""), flush=True)
    return left


def status(cfg: dict, workers: int) -> None:
    ctx = prepare(cfg)
    plan = {(t, s, k) for t, s, k, _, _, _ in ctx["jobs"]}
    runs = [r for r in read_jsonl(main_dir(cfg) / RUNS_FILE) if (r["task"], r["seed"], r["key"]) in plan]
    left = len(plan) - len(runs)
    print(f"{cfg['_config_path']}: done {len(runs)} / {len(plan)} runs (tasks {', '.join(ctx['lock']['tasks_chosen'])})")
    if runs:
        mean = float(np.mean([r["job_s"] for r in runs]))
        print(f"  mean {mean:.0f} s per run (measured with {sorted({int(r['workers']) for r in runs})} worker(s)); about "
              f"{left * mean / workers / 3600:.1f} h left at {workers} worker(s)")
    else:
        sel = ctx["lock"]["selection"]
        print(f"  no runs yet; the lock projected {sel['projection_chosen_hours']:.1f} h at {sel['workers']} workers")
    by = {}
    for c in ctx["cells"]:
        for r in c["runs"]:
            by.setdefault(c["task"], [0, 0])[0] += 1
    for r in runs:
        by[r["task"]][1] += 1
    print("  per task: " + ", ".join(f"{t} {d}/{n}" for t, (n, d) in by.items()))
