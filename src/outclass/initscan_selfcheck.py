"""initscan-selfcheck: seven checks, all of which must pass before initscan-lock (and before every training).

1. Config: the out-of-class lock exists and matches configs/outclass_main.yaml; the seeds are the locked seeds; the
   arms are small = N(0, 0.1^2) (= recipe A's init_std), medium = N(0, 1.0^2), wide = U[-pi, pi]; n_inits 3; every
   (task, topology) of the cells has a list in the lock on every seed; the rule tasks and the control task are cells.
2. Default start bit-identical to the existing code: for several seeds, init_model with the small arm gives the
   parameters src.vqc.train_one builds (theta, phi, head weight and bias); every arm shares the head init for one
   seed; and fit_model (the loop the uniform arm uses) on that model reproduces src.vqc.train_one bitwise on a small
   problem (every returned number and the whole history).
3. Initialisation 0 of the small arm is outclass_main's run: on selfcheck.check_task / check_seed / check_topology the
   stored run (results/outclass_main/runs.jsonl, read only) has init seed = the rule's j = 0 seed and the plan's
   list, and the model train_one built for it equals init_model(small, j = 0) bitwise; every planned cell has a
   stored run with that init seed, that list and that data hash.
4. Distributions of the starts: over selfcheck.dist_models parameter sets per arm, the normal arms have mean ~0 and
   SD ~ the stated SD, the uniform arm stays in [low, high), reaches both ends within range_tol, with mean ~ the
   midpoint and SD ~ (high - low) / sqrt(12).
5. Data: every (task, seed) of the plan draws data hashing to the out-of-class lock's value.
6. Plan: the cell and training counts and the projected run time (printed).
7. Torch simulator vs Qiskit Statevector on every planned list (detected and mismatched), on task angles.
The result goes to results/outclass_initscan/initscan_selfcheck.json with the code and config hashes.
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np
import torch

from ..common import config_hash, read_jsonl, rel, stage_dir, study_path, write_json
from ..simulator import VQC
from ..vqc import init_seed, train_one
from .config import outclass_code_hash
from .initscan import (SELFCHECK_FILE, arm_names, fit_model, init_model, outclass_cfg, plan_cells, plan_jobs, projection)

PARAMS = ("theta", "phi", "head.weight", "head.bias")


def _params(model) -> dict:
    sd = model.state_dict()
    return {k: sd[k].detach().clone() for k in PARAMS}


def _same(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in PARAMS)


def _train_one_model(mcfg: dict, edges: list, seed_init: int):
    """The model src.vqc.train_one builds for this init seed (its own construction, repeated here)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed_init))
        return VQC(int(mcfg["n_qubits"]), int(mcfg["circuit"]["layers"]), [tuple(e) for e in edges],
                   float(mcfg["train"]["init_std"]))


# ----------------------------------------------------------------------------- 1

def check_config(icfg: dict, mcfg: dict, olock: dict) -> dict:
    f = []
    if [int(s) for s in icfg["seeds"]] != [int(s) for s in olock["seeds"]]:
        f.append(f"seeds {icfg['seeds']} != the out-of-class seeds {olock['seeds']}")
    a = icfg["arms"]
    want = {"small": {"dist": "normal", "sd": float(mcfg["train"]["init_std"])}, "medium": {"dist": "normal", "sd": 1.0},
            "wide": {"dist": "uniform", "low": -math.pi, "high": math.pi}}
    for name, spec in want.items():
        got = a.get(name)
        if got is None or got["dist"] != spec["dist"] or any(abs(float(got[k]) - v) > 1e-15 for k, v in spec.items() if k != "dist"):
            f.append(f"arm {name} is {got}, expected {spec}")
    if float(mcfg["train"]["init_std"]) != 0.1:
        f.append(f"recipe A's init_std is {mcfg['train']['init_std']}, expected 0.1")
    if icfg["reference_arm"] != "small" or int(icfg["n_inits"]) != 3:
        f.append("reference_arm must be small and n_inits 3")
    cells = plan_cells(icfg, olock)
    bad = [f"{c['task']}|{c['seed']}|{c['topology']}: {c['status']}" for c in cells if c["status"] != "ok"]
    if bad:
        f.append(f"lists missing in the out-of-class lock: {bad}")
    names = [c["task"] for c in icfg["cells"]]
    r = icfg["rules"]
    if any(t not in names for t in r["tasks"] + [r["control_task"]]):
        f.append("the rule tasks and the control task must be cells")
    for t in r["tasks"]:
        if [c for c in icfg["cells"] if c["task"] == t][0]["topologies"] != ["detected", "mismatched"]:
            f.append(f"{t} needs detected and mismatched")
        if t not in olock["ceiling_b"]:
            f.append(f"{t} has no ceiling (b) in the out-of-class lock")
    return {"passed": not f, "failures": f}


# ----------------------------------------------------------------------------- 2

def check_default_start(icfg: dict, mcfg: dict, olock: dict, specs: dict, ref: dict) -> dict:
    from .tasks import task_splits
    f = []
    sc = icfg["selfcheck"]
    n, layers = int(mcfg["n_qubits"]), int(mcfg["circuit"]["layers"])
    edges = [(2, 5)]
    small = icfg["arms"]["small"]
    for s in [0, 1, 40, 1040, 2040, 12345]:
        base = _params(_train_one_model(mcfg, edges, s))
        mine = _params(init_model(n, layers, edges, small, s))
        if not _same(base, mine):
            f.append(f"seed {s}: init_model(small) differs from train_one's start")
        for name in arm_names(icfg):
            other = _params(init_model(n, layers, edges, icfg["arms"][name], s))
            if not (torch.equal(other["head.weight"], base["head.weight"]) and torch.equal(other["head.bias"], base["head.bias"])):
                f.append(f"seed {s}: arm {name} does not share the head init")
    lc = sc["loop_check"]
    full = task_splits(mcfg, specs, ref, sc["check_task"], int(sc["check_seed"]))
    tiny = {"train": tuple(a[: int(lc["n_train"])] for a in full["train"]), "val": tuple(a[: int(lc["n_val"])] for a in full["val"]),
            "test": tuple(a[: int(lc["n_test"])] for a in full["test"])}
    c = {**mcfg, "train": dict(mcfg["train"], max_epochs=int(lc["max_epochs"]), patience=int(lc["patience"]))}
    seed = init_seed(mcfg, int(sc["check_seed"]), 1)
    a = train_one(tiny, edges, c, seed)
    b = fit_model(tiny, init_model(n, layers, edges, small, seed), c, seed)
    diff = [k for k in a if k != "wall_s" and a[k] != b[k]]
    if diff:
        f.append(f"fit_model differs from src.vqc.train_one in {diff}")
    return {"passed": not f, "failures": f, "loop_check_epochs": a["epochs_run"], "loop_check_test_acc": a["test_acc"]}


# ----------------------------------------------------------------------------- 3

def check_main_reproduction(icfg: dict, mcfg: dict, olock: dict) -> dict:
    f = []
    sc = icfg["selfcheck"]
    n, layers = int(mcfg["n_qubits"]), int(mcfg["circuit"]["layers"])
    runs = {(r["task"], int(r["seed"]), r["key"]): r for r in read_jsonl(study_path(mcfg["results_dir"]) / "runs.jsonl")}
    cells = plan_cells(icfg, olock)
    rows = []
    for c in cells:
        r = runs.get((c["task"], c["seed"], c["key"]))
        j0 = init_seed(mcfg, c["seed"], 0)
        if r is None:
            f.append(f"{c['task']} seed {c['seed']} {c['topology']}: no outclass_main run")
            continue
        ok = (int(r["init_seed"]) == j0 and [list(e) for e in r["edges"]] == c["edges"] and r["data_hash"] == c["data_hash"]
              and int(r["n_inits"]) == 1)
        rows.append({"task": c["task"], "seed": c["seed"], "topology": c["topology"], "stored_init_seed": r["init_seed"],
                     "rule_j0": j0, "ok": ok})
        if not ok:
            f.append(f"{c['task']} seed {c['seed']} {c['topology']}: the stored run has init seed {r['init_seed']} (rule {j0}), "
                     f"list {r['edges']} (plan {c['edges']}) or another data hash")
    t, s, topo = sc["check_task"], int(sc["check_seed"]), sc["check_topology"]
    cell = [c for c in cells if (c["task"], c["seed"], c["topology"]) == (t, s, topo)]
    detail = {}
    if not cell or (t, s, cell[0]["key"]) not in runs:
        f.append(f"the check cell {t} seed {s} {topo} is not in the plan or has no stored run")
    else:
        r = runs[(t, s, cell[0]["key"])]
        stored_start = _params(_train_one_model(mcfg, r["edges"], int(r["init_seed"])))
        mine = _params(init_model(n, layers, [tuple(e) for e in cell[0]["edges"]], icfg["arms"]["small"],
                                  init_seed(mcfg, s, 0)))
        if not _same(stored_start, mine):
            f.append(f"{t} seed {s} {topo}: the small arm's initialisation 0 does not reproduce the stored run's start")
        detail = {"task": t, "seed": s, "topology": topo, "init_seed": int(r["init_seed"]), "edges": r["edges"],
                  "stored_test_acc": r["test_acc"], "stored_epochs": r["epochs_run"],
                  "theta_layer0": mine["theta"][0].tolist()}
    return {"passed": not f, "failures": f, "cells": rows, "check_cell": detail}


# ----------------------------------------------------------------------------- 4

def check_distributions(icfg: dict, mcfg: dict) -> dict:
    f, stats = [], {}
    sc = icfg["selfcheck"]
    n, layers = int(mcfg["n_qubits"]), int(mcfg["circuit"]["layers"])
    seeds = range(int(sc["dist_seed_base"]), int(sc["dist_seed_base"]) + int(sc["dist_models"]))
    for name, arm in icfg["arms"].items():
        vals = []
        for s in seeds:
            m = init_model(n, layers, [], arm, s)
            vals.append(torch.cat([m.theta.detach().flatten(), m.phi.detach().flatten()]).numpy())
        v = np.concatenate(vals)
        st = {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}
        stats[name] = st
        if arm["dist"] == "normal":
            sd0 = float(arm["sd"])
            if abs(st["mean"]) > float(sc["mean_tol"]) * max(sd0, 1.0) or abs(st["sd"] / sd0 - 1) > float(sc["sd_rel_tol"]):
                f.append(f"{name}: mean {st['mean']:.4f}, SD {st['sd']:.4f} (stated SD {sd0:g})")
        else:
            lo, hi = float(arm["low"]), float(arm["high"])
            sd0, mid = (hi - lo) / math.sqrt(12), (hi + lo) / 2
            if st["min"] < lo or st["max"] >= hi:
                f.append(f"{name}: values outside [{lo:g}, {hi:g})")
            if st["min"] - lo > float(sc["range_tol"]) or hi - st["max"] > float(sc["range_tol"]):
                f.append(f"{name}: range [{st['min']:.4f}, {st['max']:.4f}] does not reach the bounds")
            if abs(st["mean"] - mid) > float(sc["mean_tol"]) or abs(st["sd"] / sd0 - 1) > float(sc["sd_rel_tol"]):
                f.append(f"{name}: mean {st['mean']:.4f}, SD {st['sd']:.4f} (expected {mid:g}, {sd0:.4f})")
    return {"passed": not f, "failures": f, "stats": stats}


# ----------------------------------------------------------------------------- 5-7

def check_data(icfg: dict, mcfg: dict, olock: dict, specs: dict, ref: dict) -> dict:
    from .tasks import splits_hash, task_splits
    f, done = [], {}
    for c in plan_cells(icfg, olock):
        k = (c["task"], c["seed"])
        if k not in done:
            done[k] = splits_hash(task_splits(mcfg, specs, ref, c["task"], c["seed"]))
        if done[k] != c["data_hash"]:
            f.append(f"{c['task']} seed {c['seed']}: data hash differs from the out-of-class lock")
    return {"passed": not f, "failures": f, "checked": len(done)}


def check_plan(icfg: dict, mcfg: dict, olock: dict, workers: int) -> dict:
    cells = plan_cells(icfg, olock)
    jobs = plan_jobs(icfg, mcfg, cells)
    p = projection(icfg, jobs, workers)
    expected = sum(len(c["topologies"]) for c in icfg["cells"]) * len(icfg["seeds"]) * len(icfg["arms"]) * int(icfg["n_inits"])
    f = [] if len(jobs) == expected else [f"{len(jobs)} trainings planned, {expected} expected"]
    return {"passed": not f, "failures": f, "cells": len([c for c in cells if c["status"] == "ok"]),
            "cells_x_arms": len([c for c in cells if c["status"] == "ok"]) * len(icfg["arms"]), "trainings": len(jobs),
            "projection": p}


def check_simulator(icfg: dict, mcfg: dict, olock: dict, specs: dict, ref: dict) -> dict:
    from .selfcheck import equivalence
    from .tasks import draw_split
    cells = plan_cells(icfg, olock)
    lists = {f"{c['task']} seed {c['seed']} {c['topology']}": c["edges"] for c in cells if c["status"] == "ok"}
    X = draw_split(mcfg, specs, ref, cells[0]["task"], cells[0]["seed"], "val")[0]
    return equivalence(mcfg, lists, X, int(icfg["selfcheck"]["seed"]))


def run_initscan_selfcheck(icfg: dict, workers: int) -> bool:
    from .locking import require_outclass_lock
    from .tasks import build_specs, ensure_reference
    ctx = {}

    def load():
        ctx["mcfg"] = outclass_cfg(icfg)
        ctx["olock"] = require_outclass_lock(ctx["mcfg"])
        ctx["specs"] = build_specs(ctx["mcfg"])
        ctx["ref"] = ensure_reference(ctx["mcfg"], ctx["specs"])
        return {"passed": True, "outclass_lock_created": ctx["olock"]["created_utc"]}

    checks = [("0_outclass_lock", load),
              ("1_config", lambda: check_config(icfg, ctx["mcfg"], ctx["olock"])),
              ("2_default_start_bit_identical", lambda: check_default_start(icfg, ctx["mcfg"], ctx["olock"], ctx["specs"], ctx["ref"])),
              ("3_small_init0_is_outclass_main", lambda: check_main_reproduction(icfg, ctx["mcfg"], ctx["olock"])),
              ("4_start_distributions", lambda: check_distributions(icfg, ctx["mcfg"])),
              ("5_data_hashes", lambda: check_data(icfg, ctx["mcfg"], ctx["olock"], ctx["specs"], ctx["ref"])),
              ("6_plan_and_eta", lambda: check_plan(icfg, ctx["mcfg"], ctx["olock"], workers)),
              ("7_torch_vs_qiskit", lambda: check_simulator(icfg, ctx["mcfg"], ctx["olock"], ctx["specs"], ctx["ref"]))]
    results = {}
    for name, fn in checks:
        print(f"  running {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        results[name]["seconds"] = time.perf_counter() - t0
        if name.startswith("0_") and not results[name]["passed"]:
            print("  the out-of-class lock could not be read: the remaining checks are skipped", flush=True)
            break
    ok = len(results) == len(checks) and all(r["passed"] for r in results.values())
    out = {"all_passed": ok, "code_hash": outclass_code_hash(), "config_hash": config_hash(icfg), "config": icfg["_config_path"],
           "results": results}
    path = stage_dir(icfg) / SELFCHECK_FILE
    write_json(path, out)
    for name, r in results.items():
        extra = r.get("error") or "; ".join(r.get("failures", [])[:4])
        if not extra and "max_abs_diff" in r:
            extra = f"max |diff| {r['max_abs_diff']:.2e} over {r['n_lists']} lists"
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {name}  {extra}  ({r['seconds']:.0f} s)")
    d = results.get("4_start_distributions", {}).get("stats", {})
    for name, st in d.items():
        print(f"    start {name:6s}: {st['n']} values, mean {st['mean']:+.4f}, SD {st['sd']:.4f}, range [{st['min']:.4f}, {st['max']:.4f}]")
    p = results.get("6_plan_and_eta", {})
    if "projection" in p:
        pr = p["projection"]
        print(f"    plan: {p['cells']} (task, seed, topology) cells x {len(icfg['arms'])} arms = {p['cells_x_arms']} runs of "
              f"{icfg['n_inits']} initialisations = {p['trainings']} trainings; projected about {pr['typical_hours']:.1f} h at "
              f"{pr['workers']} workers (worst case, every training to max_epochs: {pr['worst_case_hours']:.1f} h)")
    print(f"initscan selfcheck: {'ALL PASSED' if ok else 'FAILED'} -> {rel(path)}")
    return ok
