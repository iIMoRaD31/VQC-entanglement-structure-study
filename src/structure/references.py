"""Classical reference accuracies (the main study's classical code) and the capability of every list.

References: for every (task, seed) of a VQC plan, the models in classical.reference_models (LR, RBF-SVM,
additive spline) with src.classical's model definitions, grids and selection rule (fit on train, choose
on validation, smaller C then smaller gamma on ties, report test). With classical.svm_fit_timeout_s every
SVM grid point is fitted in its own process and a fit over the limit is excluded and recorded (as in the
main run). Jobs run one at a time; the SVM grid of a job uses `workers` processes.
Capability: Meyer-Wallach Q of the ansatz alone (no encoding, |0...0>, the list in both layers), mean
and SD over capability.n_samples random parameter sets (angles U[0, 2pi)), the same draws for every
list (with the main study's seed and sample count, a ladder rung gets the main study's value).
"""
from __future__ import annotations

import math
import time

import numpy as np
from qiskit.quantum_info import Statevector

from ..capability import meyer_wallach
from ..circuits import build_circuit, n_quantum_params
from ..classical import _additive, _lr, _svm, grids, select, select_svm_timed
from ..common import append_jsonl, canonical_hash, read_jsonl, stage_dir
from .spec import structure_split, task_data_hash


def reference_hash(cfg: dict, spec: dict) -> str:
    c = cfg["classical"]
    return canonical_hash({"classical": {k: v for k, v in c.items() if k != "reference_models"},
                           "data": task_data_hash(cfg, spec)})


def reference_job(cfg: dict, spec: dict, ref: dict, seed: int, workers: int) -> dict:
    t0 = time.perf_counter()
    splits = structure_split(cfg, spec, ref, seed)
    g = grids(cfg)
    makers = {"lr": lambda C: _lr(cfg, C), "svm": lambda C, gamma: _svm(cfg, C, gamma),
              "additive": lambda C: _additive(cfg, C)}
    timed = cfg["classical"].get("svm_fit_timeout_s") is not None
    row = {"task": spec["name"], "seed": int(seed), "reference_hash": reference_hash(cfg, spec)}
    for m in cfg["classical"]["reference_models"]:
        res = select_svm_timed(cfg, g[m], splits, workers) if (m == "svm" and timed) else select(makers[m], g[m], splits)
        res.pop("grid_val", None)
        row[m] = res
    row["seconds"] = time.perf_counter() - t0
    return row


def reference_rows(cfg: dict, specs: dict) -> dict:
    """{(task, seed): row} of results/<stage>/classical.jsonl made with the current settings."""
    out = {}
    for r in read_jsonl(stage_dir(cfg) / "classical.jsonl"):
        spec = specs.get(r["task"])
        if spec is not None and r["reference_hash"] == reference_hash(cfg, spec):
            out[(r["task"], int(r["seed"]))] = r
    return out


def run_references(cfg: dict, specs: dict, ref: dict, pairs: list, workers: int, deadline=None) -> int:
    """Reference models for every (task, seed) in pairs that is not stored yet; returns how many are left."""
    models = list(cfg["classical"]["reference_models"])
    if not models:
        return 0
    path = stage_dir(cfg) / "classical.jsonl"
    have = reference_rows(cfg, specs)
    todo = [(t, s) for t, s in pairs if (t, int(s)) not in have]
    print(f"classical references ({', '.join(models)}): {len(todo)} (task, seed) to fit, {len(pairs) - len(todo)} stored",
          flush=True)
    for i, (task, seed) in enumerate(todo):
        if deadline is not None and time.monotonic() >= deadline:
            return len(todo) - i
        row = reference_job(cfg, specs[task], ref, seed, workers)
        append_jsonl(path, row)
        to = len(row.get("svm", {}).get("timed_out", []))
        print(f"  {task:10s} seed {seed:4d}  " + "  ".join(f"{m} {row[m]['test_acc']:.4f}" for m in models)
              + f"  ({row['seconds']:.0f} s" + (f"; {to} SVM fit(s) timed out" if to else "") + ")", flush=True)
    return 0


# ----------------------------------------------------------------------------- capability

def capability_hash(cfg: dict) -> str:
    return canonical_hash({"capability": cfg["capability"], "layers": cfg["circuit"]["layers"], "n_qubits": cfg["n_qubits"]})


def list_capability(n: int, layers: int, edges: list, draws: np.ndarray) -> dict:
    qc, _, w = build_circuit(n, layers, [tuple(e) for e in edges], encode=False)
    values = np.array([meyer_wallach(Statevector(qc.assign_parameters(dict(zip(w, map(float, d))))).data) for d in draws])
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "sem": float(values.std(ddof=1) / math.sqrt(len(values))), "min": float(values.min()), "max": float(values.max())}


def ensure_capabilities(cfg: dict, lists: dict) -> dict:
    """{key: row} for every list in lists ({key: edges}); missing ones are computed and appended to
    results/<stage>/capability.jsonl."""
    path = stage_dir(cfg) / "capability.jsonl"
    h = capability_hash(cfg)
    have = {r["key"]: r for r in read_jsonl(path) if r["capability_hash"] == h}
    todo = [k for k in lists if k not in have]
    if todo:
        n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
        c = cfg["capability"]
        draws = np.random.default_rng(int(c["seed"])).uniform(0.0, 2.0 * math.pi,
                                                              (int(c["n_samples"]), n_quantum_params(n, layers)))
        print(f"capability: {len(todo)} list(s) to measure ({c['n_samples']} parameter sets each)", flush=True)
        for k in todo:
            row = {"key": k, "edges": [list(e) for e in lists[k]], "n_pairs": len(lists[k]), "capability_hash": h,
                   **list_capability(n, layers, lists[k], draws)}
            append_jsonl(path, row)
            have[k] = row
            print(f"  {k:40s} pairs {row['n_pairs']:2d}  Q mean {row['mean']:.4f}  SD {row['sd']:.4f}", flush=True)
    return {k: have[k] for k in lists}
