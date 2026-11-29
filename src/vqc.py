"""VQC training (one recipe for every task and rung) and the resumable, parallel job runner.

Recipe (config `train`): Adam, constant learning rate, batch size, at most max_epochs epochs, early
stopping on the validation BCE with `patience` (the best weights are restored), quantum parameters
~ N(0, init_std^2), head with PyTorch's default init. The seed sets the data draw (data.py) and the
initialization and batch order.

n_inits (K, default 1 when the key is absent): K independent initializations per (task, rung, seed),
each trained to completion with the same recipe on the same data. The one with the lowest
validation loss (at its restored best epoch) is kept, the earliest on ties, and its test accuracy is
the run's result; every initialization's validation loss, validation accuracy and per-epoch validation
accuracy history are recorded (`inits`). Selection uses validation data only.
Init seed of initialization j: init_seed_base + seed + j * init_seed_stride (j = 0 gives the seed of
a single-initialization run; init_seed_stride is required when K > 1 and must exceed every seed).

One job = (task, rung, seed). Each finished job is appended at once as one JSON line; a rerun skips
the jobs already present. Lines made with another recipe stop the run. With a time limit
(--stop-after-hours) no new job starts after the limit; running jobs finish and are saved.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .circuits import build_ladder
from .common import (append_jsonl, canonical_hash, deadline_from_hours, execute, read_jsonl, require_final_recipe,
                     stage_dir)
from .data import ensure_reference, make_design, make_split
from .simulator import RDTYPE, VQC


def recipe(cfg: dict) -> dict:
    """Everything a VQC result depends on apart from (task, rung, seed)."""
    return {"train": cfg["train"], "layers": cfg["circuit"]["layers"], "n_qubits": cfg["n_qubits"],
            "rung_new_pairs": cfg["circuit"]["rung_new_pairs"], "data": cfg["data"]}


def recipe_hash(cfg: dict) -> str:
    return canonical_hash(recipe(cfg))


def n_inits(cfg: dict) -> int:
    k = int(cfg["train"].get("n_inits", 1))
    if k < 1:
        raise ValueError(f"train.n_inits must be >= 1, got {k}")
    return k


def init_seed(cfg: dict, seed: int, j: int) -> int:
    """Seed of initialization j for a run with data seed `seed` (distinct for every (seed, j))."""
    tr = cfg["train"]
    base = int(tr["init_seed_base"]) + int(seed)
    if j == 0:
        return base
    if "init_seed_stride" not in tr:
        raise KeyError("train.init_seed_stride is required when train.n_inits > 1")
    stride = int(tr["init_seed_stride"])
    if not 0 <= int(seed) < stride:
        raise ValueError(f"seed {seed} must be in [0, init_seed_stride = {stride}) so init seeds never collide")
    return base + j * stride


# ----------------------------------------------------------------------------- training

@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, chunk: int) -> tuple:
    model.eval()
    logits = torch.cat([model(X[i:i + chunk]) for i in range(0, len(X), chunk)])
    loss = float(nn.functional.binary_cross_entropy_with_logits(logits, y).item())
    acc = float(((logits > 0).to(y.dtype) == y).double().mean().item())
    return loss, acc


def train_one(splits: dict, edges: list, cfg: dict, seed_init: int) -> dict:
    """One initialization (seed_init sets the initial parameters and the batch order), trained to completion."""
    tr = cfg["train"]
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    chunk = int(tr["eval_chunk"])
    t = {s: (torch.as_tensor(X, dtype=RDTYPE), torch.as_tensor(y, dtype=RDTYPE)) for s, (X, y) in splits.items()}
    for s, (X, y) in t.items():
        assert X.dim() == 2 and X.shape[1] == n and len(X) == len(y), f"{s}: X {tuple(X.shape)}, y {tuple(y.shape)}"
        assert set(torch.unique(y).tolist()) <= {0.0, 1.0}, f"{s}: labels must be 0/1"
    X_tr, y_tr = t["train"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed_init))
        model = VQC(n, layers, edges, float(tr["init_std"]))
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 2 * n * layers + n + 1, n_params
    gen = torch.Generator().manual_seed(int(seed_init))      # batch order
    opt = torch.optim.Adam(model.parameters(), lr=float(tr["lr"]))
    loss_fn = nn.BCEWithLogitsLoss()
    batch, max_epochs, patience = int(tr["batch_size"]), int(tr["max_epochs"]), int(tr["patience"])

    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "grad_norm": []}
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(X_tr), generator=gen)
        total, norms = 0.0, []
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            norms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.quantum_parameters()))))
            opt.step()
            total += float(loss.item()) * len(idx)
        val_loss, val_acc = evaluate(model, *t["val"], chunk)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
        hist["train_loss"].append(round(total / len(X_tr), 6))
        hist["val_loss"].append(round(val_loss, 6))
        hist["val_acc"].append(round(val_acc, 6))
        hist["grad_norm"].append(round(float(np.mean(norms)), 6))
        if val_loss < best_loss:
            best_loss, best_state, best_epoch, wait = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    wall = time.perf_counter() - start
    model.load_state_dict(best_state)
    res = {s: evaluate(model, *t[s], chunk) for s in ("train", "val", "test")}
    assert abs(res["val"][0] - best_loss) < 1e-9, f"restoring the best weights failed: {res['val'][0]} != {best_loss}"
    epochs_run = len(hist["val_loss"])
    return {"train_acc": res["train"][1], "val_acc": res["val"][1], "test_acc": res["test"][1],
            "train_loss": res["train"][0], "val_loss": res["val"][0], "test_loss": res["test"][0],
            "best_epoch": best_epoch, "epochs_run": epochs_run, "hit_max_epochs": epochs_run >= max_epochs,
            "wall_s": wall, "n_params": n_params, "init_seed": int(seed_init),
            "mean_grad_norm": float(np.mean(hist["grad_norm"])), "history": hist}


def choose_init(results: list) -> int:
    """Index of the initialization with the lowest validation loss (the earliest one on ties)."""
    if not results:
        raise ValueError("no initializations to choose from")
    return min(range(len(results)), key=lambda i: (results[i]["val_loss"], i))


def train_selected(splits: dict, edges: list, cfg: dict, seed: int) -> dict:
    """K = n_inits initializations; keep the lowest validation loss; record every one's validation result.

    Only the kept initialization's test accuracy is computed into the result; the others are summarized
    by validation numbers only, so nothing about them on the test split is ever looked at."""
    k = n_inits(cfg)
    results = [train_one(splits, edges, cfg, init_seed(cfg, seed, j)) for j in range(k)]
    j = choose_init(results)
    out = dict(results[j])
    out["n_inits"] = k
    out["chosen_init"] = j
    out["inits"] = [{"init_index": i, "init_seed": r["init_seed"], "val_loss": r["val_loss"], "val_acc": r["val_acc"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "hit_max_epochs": r["hit_max_epochs"], "wall_s": r["wall_s"],
                     "val_acc_history": r["history"]["val_acc"]} for i, r in enumerate(results)]
    out["epochs_all_inits"] = int(sum(r["epochs_run"] for r in results))
    out["wall_s_all_inits"] = float(sum(r["wall_s"] for r in results))
    return out


# ----------------------------------------------------------------------------- job plans

def pilot_jobs(cfg: dict, ladder: list) -> list:
    """Pilot plan.

    mode "cells": exactly the (task, rungs) listed in vqc_plan.cells, every pilot seed.
    otherwise (the first pilot): per int_r task rungs fixed_rungs + {r + offset}, clipped and
    de-duplicated; vqc_plan.overrides gives the rungs of tasks without an interaction order."""
    design = make_design(cfg)
    plan = cfg["vqc_plan"]
    seeds = [int(s) for s in cfg["seeds"]]
    if plan.get("mode") == "cells":
        jobs = []
        for task, rungs in plan["cells"].items():
            if task not in cfg["data"]["tasks"]:
                raise ValueError(f"vqc_plan.cells: {task} is not in data.tasks")
            bad = [k for k in rungs if not 0 <= int(k) < len(ladder)]
            if bad:
                raise ValueError(f"vqc_plan.cells: {task} rungs {bad} are not on the ladder 0..{len(ladder) - 1}")
            jobs += [(task, int(k), s) for k in sorted({int(v) for v in rungs}) for s in seeds]
        return jobs
    jobs = []
    for task in plan["tasks"]:
        if task in plan.get("overrides", {}):
            rungs = {int(v) for v in plan["overrides"][task]}
        else:
            r = design.order(task)
            if r is None:
                raise ValueError(f"{task} has no interaction order; give its rungs in vqc_plan.overrides")
            rungs = {int(v) for v in plan["fixed_rungs"]} | {r + int(o) for o in plan["offsets_from_r"]}
        rungs = sorted(k for k in rungs if 0 <= k < len(ladder))
        jobs += [(task, k, s) for k in rungs for s in seeds]
    return jobs


def main_jobs(cfg: dict, ladder: list, tasks=None, rungs=None, seeds=None) -> list:
    """Every task x every approved ladder rung x every seed; seeds are the outer loop."""
    approved = [int(k) for k in cfg["ladder"]]
    tasks = list(tasks or cfg["data"]["tasks"])
    rungs = [int(k) for k in (rungs if rungs is not None else approved)]
    seeds = [int(s) for s in (seeds if seeds is not None else cfg["seeds"])]
    bad = ([t for t in tasks if t not in cfg["data"]["tasks"]], [k for k in rungs if k not in approved],
           [s for s in seeds if s not in [int(v) for v in cfg["seeds"]]])
    if any(bad):
        raise ValueError(f"filters outside the config: tasks {bad[0]}, rungs {bad[1]} (ladder {approved}), seeds {bad[2]}")
    assert all(0 <= k < len(ladder) for k in rungs)
    return [(t, k, s) for s in seeds for t in tasks for k in rungs]


# ----------------------------------------------------------------------------- runner

def _vqc_worker(payload: tuple) -> dict:
    cfg, ref, task, rung, seed, edges, workers = payload
    t0 = time.perf_counter()
    design = make_design(cfg)
    splits = make_split(cfg, design, ref, task, seed)
    out = train_selected(splits, edges, cfg, seed)
    return {"task": task, "rung": int(rung), "seed": int(seed), "n_pairs": len(edges),
            "recipe_hash": recipe_hash(cfg), "torch": torch.__version__, "workers": int(workers), **out,
            "job_s": time.perf_counter() - t0}


def _init_worker():
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
        global _LIMITS
        _LIMITS = threadpool_limits(1)
    except ImportError:
        pass


def run_jobs(cfg: dict, jobs: list, workers: int, out_name: str = "runs.jsonl",
             stop_after_hours: float | None = None, deadline: float | None = None) -> int:
    """Runs the jobs not yet in out_name; returns how many of them are still left (0 = all done).

    deadline (time.monotonic() value) overrides stop_after_hours, so several blocks can share one limit."""
    require_final_recipe(cfg)
    ladder = build_ladder(cfg)
    design = make_design(cfg)
    ref = ensure_reference(cfg, design)
    path = stage_dir(cfg) / out_name
    rh = recipe_hash(cfg)
    existing = read_jsonl(path)
    other = [r for r in existing if r.get("recipe_hash") != rh]
    if other:
        raise RuntimeError(f"{path.name} holds {len(other)} run(s) made with another recipe; move the file aside first")
    done = {(r["task"], r["rung"], r["seed"]) for r in existing}
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    hw = cfg.get("hardware", {})
    if hw and workers > int(hw["logical_cpus"]):
        print(f"warning: {workers} workers on {hw['logical_cpus']} logical CPUs; runs will compete for CPU time", flush=True)
    if deadline is None:
        deadline = deadline_from_hours(stop_after_hours)
    limit = (f", no new run after {max(0.0, (deadline - time.monotonic()) / 3600):.2f} h from now"
             if deadline is not None else "")
    print(f"VQC: {len(jobs)} jobs in the plan, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"({workers} worker(s), 1 torch thread each, {n_inits(cfg)} initialization(s) per run{limit})", flush=True)
    payloads = [(cfg, ref, t, k, s, ladder[k], workers) for t, k, s in todo]

    finished = [0]
    t0 = time.perf_counter()

    def on_result(row):
        append_jsonl(path, row)
        finished[0] += 1
        elapsed = time.perf_counter() - t0
        eta = elapsed / finished[0] * (len(todo) - finished[0])
        print(f"  [{finished[0]}/{len(todo)}] {row['task']:10s} rung {row['rung']:2d} seed {row['seed']:4d}  "
              f"test {row['test_acc']:.4f}  val {row['val_acc']:.4f}  epochs {row['epochs_run']:3d}  "
              f"{row['job_s']:.0f} s  (rough time left {eta / 60:.0f} min)", flush=True)

    if not payloads:
        return 0
    execute(_vqc_worker, payloads, workers, on_result, deadline, _init_worker)
    left = len(todo) - finished[0]
    if left:
        print(f"stopped: the time limit was reached; {finished[0]} run(s) finished in this session, {left} left. "
              f"Rerun the same command to continue (finished runs are skipped).", flush=True)
    else:
        print(f"VQC: all {len(todo)} run(s) of this session finished -> {path.name}", flush=True)
    return left
