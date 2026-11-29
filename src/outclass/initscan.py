"""Initialisation scan of the out-of-class study (configs/outclass_initscan.yaml): config, arms, model
initialisation, training, plan, resumable runner and status.

Question: is the shortfall of the detected circuit on freq2_pair and nonmono_pair an initialisation (optimisation)
effect or a representability limit? Everything except the start of the quantum rotation parameters is reused
from the locked out-of-class study: the tasks, seeds 40-42, the data (checked against the data hashes in
lock/outclass_lock.json), the frozen detections, the topology lists (detected, mismatched) and the classical
ceilings (b), and recipe A (Adam lr 0.05, batch 32, at most 200 epochs, patience 30 on the validation BCE, the
head with PyTorch's default init).

Arms (config arms): small = N(0, 0.1^2) (recipe A's own start), medium = N(0, 1.0^2), wide = U[-pi, pi]. Every arm
runs n_inits = 3 initialisations per (task, seed, topology). Init seed of initialisation j:
init_seed_base + seed + j * init_seed_stride (src.vqc.init_seed, the rule of the earlier multi-initialisation runs),
the same in every arm, so for one (seed, j) every arm has the same head init and batch order and only the quantum
rotation start differs. Initialisation 0 of the small arm is therefore outclass_main's single run.

Model start (init_model), inside a forked torch RNG seeded with the init seed:
  normal(sd)          src.simulator.VQC(n, layers, edges, sd), exactly as src.vqc.train_one builds it;
  uniform(low, high)  the same VQC(..., 1.0) (so the head init consumes the same draws), then theta and phi
                      overwritten with low + (high - low) * torch.rand(...) from the same RNG.
Training: normal arms call src.vqc.train_one itself (cfg train.init_std = sd). The uniform arm uses fit_model, a
copy of train_one's loop that takes a ready model; the selfcheck shows that fit_model on a normal(0.1) model gives
bitwise train_one's result.

One job = one training (one initialisation); each is appended at once to results/outclass_initscan/trainings.jsonl
(every initialisation recorded: validation loss, test accuracy, epochs, epoch-1 and mean gradient norm of the
quantum parameters, the initial quantum parameters). The best of 3 (lowest validation loss, earliest on ties,
src.vqc.choose_init) is chosen in the analysis.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn

from ..common import append_jsonl, canonical_hash, config_hash, deadline_from_hours, execute, read_json, read_jsonl, rel, \
    stage_dir, study_path
from ..power.config import check_hardware, read_yaml
from ..simulator import RDTYPE, VQC
from ..vqc import _init_worker, evaluate, init_seed, train_one
from .config import load_outclass_config, outclass_code_hash

STAGE = "initscan"
REQUIRED = ("study", "stage", "outclass_config", "results_dir", "lock_path", "cells", "seeds", "n_inits", "arms",
            "reference_arm", "rules", "rule_text", "reading_text", "selfcheck", "report", "hardware")
TRAININGS_FILE = "trainings.jsonl"
SELFCHECK_FILE = "initscan_selfcheck.json"
CLI = "python -m src.outclass.cli"
DEFAULT_INITSCAN_CONFIG = "configs/outclass_initscan.yaml"
RULES = ("W1", "W2", "W3", "W4", "W5")


# ----------------------------------------------------------------------------- config

def load_initscan_config(path: str = DEFAULT_INITSCAN_CONFIG) -> dict:
    cfg = read_yaml(path)
    if cfg.get("study") != "outclass" or cfg.get("stage") != STAGE:
        raise ValueError(f"{path} is not an initialisation-scan config (study: outclass, stage: {STAGE})")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path}: missing config keys {missing}")
    for name, arm in cfg["arms"].items():
        if arm.get("dist") not in ("normal", "uniform"):
            raise ValueError(f"{path}: arm {name}: dist must be normal or uniform")
        if arm["dist"] == "normal" and not float(arm["sd"]) > 0:
            raise ValueError(f"{path}: arm {name}: sd must be > 0")
        if arm["dist"] == "uniform" and not float(arm["low"]) < float(arm["high"]):
            raise ValueError(f"{path}: arm {name}: low must be < high")
    if cfg["reference_arm"] not in cfg["arms"]:
        raise ValueError(f"{path}: reference_arm {cfg['reference_arm']} is not an arm")
    if int(cfg["n_inits"]) < 1:
        raise ValueError(f"{path}: n_inits must be >= 1")
    missing = [k for k in RULES if not str(cfg["rule_text"].get(k) or "").strip()]
    if missing:
        raise ValueError(f"{path}: rule_text lacks {missing}")
    check_hardware(cfg)
    return cfg


def outclass_cfg(icfg: dict) -> dict:
    """The locked out-of-class main config (read only)."""
    m = load_outclass_config(icfg["outclass_config"])
    if m["stage"] != "main":
        raise ValueError(f"{icfg['outclass_config']} must be the out-of-class main config")
    return m


def arm_names(icfg: dict) -> list:
    return list(icfg["arms"])


def arm_text(arm: dict) -> str:
    if arm["dist"] == "normal":
        sd = float(arm["sd"])
        return f"N(0, {sd:.1f}^2)" if round(sd, 1) == sd else f"N(0, {sd:g}^2)"
    lo, hi = float(arm["low"]), float(arm["high"])
    pi = lambda v: "pi" if abs(v - math.pi) < 1e-12 else ("-pi" if abs(v + math.pi) < 1e-12 else f"{v:g}")
    return f"U[{pi(lo)}, {pi(hi)}]"


def require_initscan_selfcheck(icfg: dict) -> dict:
    """Refuse unless initscan-selfcheck passed for the current code and this config."""
    path = stage_dir(icfg) / SELFCHECK_FILE
    if not path.exists():
        raise RuntimeError(f"no initscan selfcheck at {rel(path)}: run  {CLI} initscan-selfcheck  first")
    sc = read_json(path)
    if not sc.get("all_passed"):
        raise RuntimeError(f"the initscan selfcheck failed ({rel(path)}); fix it first")
    if sc.get("code_hash") != outclass_code_hash():
        raise RuntimeError(f"the code changed since the initscan selfcheck ran: run  {CLI} initscan-selfcheck  again")
    if sc.get("config_hash") != config_hash(icfg):
        raise RuntimeError(f"{icfg['_config_path']} changed since the initscan selfcheck ran: run it again")
    return sc


def lock_file(icfg: dict):
    return study_path(icfg["lock_path"])


# ----------------------------------------------------------------------------- model start and training

def init_model(n: int, layers: int, edges: list, arm: dict, seed_init: int) -> VQC:
    """The model at its start, for one arm and init seed (see the module doc)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed_init))
        if arm["dist"] == "normal":
            model = VQC(n, layers, edges, float(arm["sd"]))
        else:
            model = VQC(n, layers, edges, 1.0)
            lo, hi = float(arm["low"]), float(arm["high"])
            with torch.no_grad():
                model.theta.copy_(lo + (hi - lo) * torch.rand(layers, n, dtype=RDTYPE))
                model.phi.copy_(lo + (hi - lo) * torch.rand(layers, n, dtype=RDTYPE))
    return model


def fit_model(splits: dict, model: nn.Module, cfg: dict, seed_init: int) -> dict:
    """src.vqc.train_one's loop on a model that is already initialised (a copy; the selfcheck checks it bitwise)."""
    tr = cfg["train"]
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    chunk = int(tr["eval_chunk"])
    t = {s: (torch.as_tensor(X, dtype=RDTYPE), torch.as_tensor(y, dtype=RDTYPE)) for s, (X, y) in splits.items()}
    for s, (X, y) in t.items():
        assert X.dim() == 2 and X.shape[1] == n and len(X) == len(y), f"{s}: X {tuple(X.shape)}, y {tuple(y.shape)}"
        assert set(torch.unique(y).tolist()) <= {0.0, 1.0}, f"{s}: labels must be 0/1"
    X_tr, y_tr = t["train"]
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


def arm_cfg(mcfg: dict, arm: dict) -> dict:
    """Recipe A of the out-of-class config with this arm's start (normal arms: train.init_std = sd)."""
    c = copy.deepcopy(mcfg)
    if arm["dist"] == "normal":
        c["train"]["init_std"] = float(arm["sd"])
    return c


def train_arm(splits: dict, edges: list, mcfg: dict, arm: dict, seed_init: int) -> dict:
    """One training of one arm: src.vqc.train_one for normal arms, fit_model for the uniform arm."""
    edges = [tuple(int(v) for v in e) for e in edges]
    c = arm_cfg(mcfg, arm)
    if arm["dist"] == "normal":
        return train_one(splits, edges, c, int(seed_init))
    model = init_model(int(c["n_qubits"]), int(c["circuit"]["layers"]), edges, arm, int(seed_init))
    return fit_model(splits, model, c, int(seed_init))


def recipe(mcfg: dict, icfg: dict, arm_name: str) -> dict:
    tr = {k: v for k, v in mcfg["train"].items() if k not in ("init_std", "n_inits")}
    return {"train": tr, "arm": {arm_name: icfg["arms"][arm_name]}, "n_inits": int(icfg["n_inits"]),
            "layers": mcfg["circuit"]["layers"], "n_qubits": mcfg["n_qubits"], "data": mcfg["data"],
            "share": mcfg["tasks"]["share"]}


def recipe_hash(mcfg: dict, icfg: dict, arm_name: str) -> str:
    return canonical_hash(recipe(mcfg, icfg, arm_name))


# ----------------------------------------------------------------------------- plan

def plan_cells(icfg: dict, olock: dict) -> list:
    """[{task, seed, topology, key, edges, data_hash, status}] from the out-of-class lock; seeds outer, then cells order."""
    out = []
    for seed in [int(s) for s in icfg["seeds"]]:
        for c in icfg["cells"]:
            cell = olock["cells"].get(f"{c['task']}|{seed}")
            if cell is None:
                raise RuntimeError(f"{c['task']} seed {seed} is not a cell of the out-of-class lock")
            for topo in c["topologies"]:
                key = cell["labels"].get(topo)
                entry = {"task": c["task"], "seed": seed, "topology": topo,
                         "data_hash": olock["splits"][f"{c['task']}|{seed}"]["data_hash"]}
                if key is None:
                    entry.update({"key": None, "edges": None, "status": f"{topo} not in the lock ({cell['mismatched_status']})"})
                else:
                    edges = next(r["edges"] for r in cell["runs"] if r["key"] == key)
                    entry.update({"key": key, "edges": [list(e) for e in edges], "status": "ok"})
                out.append(entry)
    return out


def plan_jobs(icfg: dict, mcfg: dict, cells: list) -> list:
    """One job per training; initialisation index outer (every cell gets its initialisation 0 first)."""
    jobs = []
    for j in range(int(icfg["n_inits"])):
        for c in cells:
            if c["status"] != "ok":
                continue
            for arm in arm_names(icfg):
                jobs.append({**c, "arm": arm, "init_index": j, "init_seed": init_seed(mcfg, c["seed"], j)})
    return jobs


def job_key(j: dict) -> tuple:
    return (j["task"], int(j["seed"]), j["topology"], j["arm"], int(j["init_index"]))


def projection(icfg: dict, jobs: list, workers: int) -> dict:
    """Hours from outclass_main's runs of the same (task, label): one training ~ one single-initialisation run."""
    rows = read_jsonl(study_path(icfg["report"]["projection_runs"]))
    by = {}
    for r in rows:
        for lb in r["labels"]:
            by.setdefault((r["task"], lb), []).append(float(r["job_s"]))
    allm = float(np.mean([float(r["job_s"]) for r in rows])) if rows else float("nan")
    spe = float(np.mean([r["wall_s"] / r["epochs_run"] for r in rows])) if rows else float("nan")
    total = sum(float(np.mean(by.get((j["task"], j["topology"]), [allm]))) for j in jobs)
    max_epochs = int(outclass_cfg(icfg)["train"]["max_epochs"])
    return {"source": icfg["report"]["projection_runs"], "trainings": len(jobs), "workers": int(workers),
            "typical_hours": total / workers / 3600.0, "worst_case_hours": len(jobs) * max_epochs * spe / workers / 3600.0,
            "mean_s_per_epoch": spe,
            "note": "typical: each training takes as long as outclass_main's single run of the same task and topology "
                    "(small starts); medium and wide starts can run longer, up to the worst case (every training to "
                    f"{max_epochs} epochs)"}


# ----------------------------------------------------------------------------- runner

def _job(payload: tuple) -> dict:
    icfg, mcfg, specs, ref, job, chash, workers = payload
    from .tasks import splits_hash, task_splits
    t0 = time.perf_counter()
    splits = task_splits(mcfg, specs, ref, job["task"], job["seed"])
    got = splits_hash(splits)
    if got != job["data_hash"]:
        raise RuntimeError(f"{job['task']} seed {job['seed']}: the data differ from the out-of-class lock (hash)")
    arm = icfg["arms"][job["arm"]]
    n, layers = int(mcfg["n_qubits"]), int(mcfg["circuit"]["layers"])
    start = init_model(n, layers, [tuple(e) for e in job["edges"]], arm, job["init_seed"])
    out = train_arm(splits, job["edges"], mcfg, arm, job["init_seed"])
    hist = out.pop("history")
    return {"task": job["task"], "seed": int(job["seed"]), "topology": job["topology"], "key": job["key"],
            "edges": job["edges"], "arm": job["arm"], "arm_spec": arm, "init_index": int(job["init_index"]),
            "data_hash": got, "config_hash": chash, "recipe_hash": recipe_hash(mcfg, icfg, job["arm"]),
            "torch": torch.__version__, "workers": int(workers), **out,
            "grad_norm_epoch1": float(hist["grad_norm"][0]), "history": hist,
            "init_quantum": {"theta": start.theta.detach().tolist(), "phi": start.phi.detach().tolist()},
            "job_s": time.perf_counter() - t0}


def prepare(icfg: dict) -> dict:
    from .initscan_lock import require_initscan_lock
    from .locking import require_outclass_lock
    from .tasks import build_specs, ensure_reference
    require_initscan_selfcheck(icfg)
    lock = require_initscan_lock(icfg)
    mcfg = outclass_cfg(icfg)
    olock = require_outclass_lock(mcfg)
    cells = plan_cells(icfg, olock)
    if canonical_hash(cells) != lock["cells_hash"]:
        raise RuntimeError("the cells recomputed from the out-of-class lock differ from the locked ones")
    specs = build_specs(mcfg)
    ref = ensure_reference(mcfg, specs)
    return {"lock": lock, "mcfg": mcfg, "olock": olock, "cells": cells, "jobs": plan_jobs(icfg, mcfg, cells),
            "specs": specs, "ref": ref}


def stored(icfg: dict) -> list:
    return read_jsonl(stage_dir(icfg) / TRAININGS_FILE)


def run_initscan(icfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    ctx = prepare(icfg)
    path = stage_dir(icfg) / TRAININGS_FILE
    chash = config_hash(icfg)
    rows = stored(icfg)
    other = [r for r in rows if r.get("config_hash") != chash]
    if other:
        raise RuntimeError(f"{path.name} holds {len(other)} training(s) made with another config; move it aside first")
    done = {job_key(r) for r in rows}
    todo = [j for j in ctx["jobs"] if job_key(j) not in done]
    if workers > int(icfg["hardware"]["logical_cpus"]):
        print(f"warning: {workers} workers on {icfg['hardware']['logical_cpus']} logical CPUs", flush=True)
    p = ctx["lock"]["projection"]
    print(f"initscan: {len(ctx['jobs'])} trainings in the plan, {len(ctx['jobs']) - len(todo)} done, {len(todo)} to run "
          f"({workers} worker(s), 1 torch thread each); the lock projected about {p['typical_hours']:.1f} h at "
          f"{p['workers']} workers (worst case {p['worst_case_hours']:.1f} h)", flush=True)
    if not todo:
        return 0
    payloads = [(icfg, ctx["mcfg"], ctx["specs"], ctx["ref"], j, chash, workers) for j in todo]
    state = {"done": 0, "t0": time.perf_counter()}

    def on_result(row):
        append_jsonl(path, row)
        state["done"] += 1
        eta = (time.perf_counter() - state["t0"]) / state["done"] * (len(todo) - state["done"])
        print(f"  [{state['done']}/{len(todo)}] {row['task']:12s} seed {row['seed']} {row['topology']:10s} "
              f"{row['arm']:6s} init {row['init_index']}  test {row['test_acc']:.4f}  val loss {row['val_loss']:.4f}  "
              f"epochs {row['epochs_run']:3d}  grad1 {row['grad_norm_epoch1']:.4f}  {row['job_s']:.0f} s  "
              f"(about {eta / 3600:.1f} h left)", flush=True)

    execute(_job, payloads, workers, on_result, deadline_from_hours(stop_after_hours), _init_worker)
    left = len(todo) - state["done"]
    print(f"initscan: {state['done']} training(s) finished this session, {left} left" +
          ("; rerun the same command to continue" if left else "; next:  python -m src.outclass.cli initscan-analyze"),
          flush=True)
    return left


def status(icfg: dict, workers: int) -> None:
    ctx = prepare(icfg)
    plan = {job_key(j) for j in ctx["jobs"]}
    rows = [r for r in stored(icfg) if job_key(r) in plan]
    left = len(plan) - len(rows)
    print(f"{icfg['_config_path']}: done {len(rows)} / {len(plan)} trainings")
    if rows:
        mean = float(np.mean([r["job_s"] for r in rows]))
        print(f"  mean {mean:.0f} s per training (measured with {sorted({int(r['workers']) for r in rows})} worker(s)); "
              f"about {left * mean / workers / 3600:.1f} h left at {workers} worker(s)")
    else:
        p = ctx["lock"]["projection"]
        print(f"  no trainings yet; the lock projected {p['typical_hours']:.1f} h at {p['workers']} workers (worst case "
              f"{p['worst_case_hours']:.1f} h)")
    by = {}
    for j in ctx["jobs"]:
        by.setdefault((j["task"], j["topology"], j["arm"]), [0, 0])[0] += 1
    for r in rows:
        by[(r["task"], r["topology"], r["arm"])][1] += 1
    print("  per (task, topology, arm): " + ", ".join(f"{t}/{tp}/{a} {d}/{n}" for (t, tp, a), (n, d) in by.items()))
