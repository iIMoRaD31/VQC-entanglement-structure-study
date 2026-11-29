"""Topology lists of the real tasks, the dedupe, the run-time projection and the task selection (Part B3, B4).

Per (task, seed), every list in both layers (src.circuits.build_circuit takes any list):
  none        []
  detected    the oracle construction on the frozen detection of that seed: for every detected group with
              sorted members f1 < ... < fm the path (f1,f2), (f2,f3), ...; [] when nothing was detected (it
              then shares the run of none)
  mismatched  only if detected is non-empty: as many CNOTs as detected, on pairs (i < j) never inside one
              detected group and with no connected component holding two members of one group
              (src.structure.topology.mismatched_list with topologies.mismatched_forbid_indirect), drawn from
              topologies.mismatched_seed with the stream named "{task}|seed{seed}"; if no such list exists the
              label is left out of that cell and the reason is recorded
  ring        ladder rung topologies.ring_rung (8);  complete: ladder rung topologies.complete_rung (11)
Identical lists within a (task, seed) are trained once (src.structure.topology.dedupe).

Selection (config selection): the projected main-run time = distinct runs x the mean seconds per run of the
structure study's main runs (selection.projection_runs; 8 qubits, 3000 training points, the same recipe, 4
concurrent workers) / selection.workers. If it exceeds selection.max_hours, tasks are dropped in increasing
order of their mean interaction gap (SVM - additive, test, over the seeds; ties: the later task in config
order goes first) until it fits.
"""
from __future__ import annotations

import numpy as np

from ..circuits import build_ladder
from ..common import read_jsonl, study_path
from ..structure.topology import dedupe, mismatched_list, path_list

LABEL_ORDER = ("none", "detected", "mismatched", "ring", "complete")


def fixed_lists(cfg: dict) -> dict:
    ladder = build_ladder(cfg)
    t = cfg["topologies"]
    return {"ring": [tuple(e) for e in ladder[int(t["ring_rung"])]],
            "complete": [tuple(e) for e in ladder[int(t["complete_rung"])]]}


def mismatched_for(cfg: dict, task: str, seed: int, groups) -> tuple:
    """(edges or None, status)."""
    if not groups:
        return None, "no detected group"
    mini = {"n_qubits": int(cfg["n_qubits"]), "topologies": cfg["topologies"],
            "structure": {"seed": int(cfg["topologies"]["mismatched_seed"])}}
    try:
        return mismatched_list(mini, {"name": f"{task}|seed{int(seed)}", "groups": groups}), "ok"
    except RuntimeError as exc:
        return None, f"not constructible: {exc}"


def cell_plan(cfg: dict, fixed: dict, task: str, seed: int, groups) -> dict:
    groups = [sorted(int(i) for i in g) for g in groups]
    lists = {"none": [], "detected": path_list(groups)}
    mis, status = mismatched_for(cfg, task, seed, groups)
    if mis is not None:
        lists["mismatched"] = mis
    lists.update(fixed)
    wanted = [lb for lb in LABEL_ORDER if lb in cfg["vqc"]["topologies"] and lb in lists]
    lists = {lb: [tuple(int(v) for v in e) for e in lists[lb]] for lb in wanted}
    runs = dedupe(lists)
    return {"task": task, "seed": int(seed), "detected_groups": groups, "mismatched_status": status,
            "labels": {lb: r["key"] for r in runs for lb in r["labels"]}, "n_pairs": {lb: len(lists[lb]) for lb in wanted},
            "runs": runs}


def plan_cells(cfg: dict, tasks: list, detections: dict) -> list:
    """Seeds are the outer loop, then tasks in the given order."""
    fixed = fixed_lists(cfg)
    return [cell_plan(cfg, fixed, t, int(s), detections[(t, int(s))]) for s in cfg["seeds"] for t in tasks]


def plan_jobs(cells: list) -> list:
    return [(c["task"], c["seed"], r["key"], r["edges"], r["labels"]) for c in cells for r in c["runs"]]


def mean_job_seconds(cfg: dict) -> dict:
    """Mean seconds per run (and per epoch) of the reference runs named in selection.projection_runs."""
    path = study_path(cfg["selection"]["projection_runs"])
    rows = read_jsonl(path)
    if not rows:
        raise RuntimeError(f"{cfg['selection']['projection_runs']} holds no runs to project from")
    return {"source": cfg["selection"]["projection_runs"], "runs": len(rows),
            "mean_job_s": float(np.mean([r["job_s"] for r in rows])),
            "mean_s_per_epoch": float(np.mean([r["wall_s"] / r["epochs_run"] for r in rows])),
            "workers": sorted({int(r.get("workers", 0)) for r in rows})}


def projection_hours(n_runs: int, ref: dict, workers: int) -> float:
    return n_runs * ref["mean_job_s"] / int(workers) / 3600.0


def select_tasks(cfg: dict, cells: list, gaps: dict, ref: dict) -> dict:
    """The selection rule of the module doc. gaps: {task: mean interaction gap (fraction)}."""
    sel = cfg["selection"]
    workers, limit = int(sel["workers"]), float(sel["max_hours"])
    order = list(cfg["vqc"]["tasks"])
    runs_of = {t: sum(len(c["runs"]) for c in cells if c["task"] == t) for t in order}
    kept = list(order)
    dropped = []

    def hours(ts):
        return projection_hours(sum(runs_of[t] for t in ts), ref, workers)

    while kept and hours(kept) > limit + 1e-12:
        worst = min(kept, key=lambda t: (gaps[t], -order.index(t)))   # smallest gap; ties: the later task
        kept.remove(worst)
        dropped.append(worst)
    worst_case = sum(runs_of[t] for t in kept) * int(cfg["train"]["max_epochs"]) * ref["mean_s_per_epoch"] / workers / 3600
    return {"rule": (f"projected hours = distinct runs x {ref['mean_job_s']:.0f} s (mean seconds per run of "
                     f"{ref['source']}, {ref['runs']} runs) / {workers} workers; if above {limit} h, drop tasks in "
                     "increasing order of mean interaction gap (SVM - additive) until it fits"),
            "runs_per_task": runs_of, "interaction_gap_mean": gaps, "projection_all_hours": hours(order),
            "chosen": kept, "dropped_in_order": dropped, "projection_chosen_hours": hours(kept),
            "worst_case_hours_chosen": worst_case, "max_hours": limit, "workers": workers, "reference": ref}


def detection_majority(cfg: dict, cells: list, tasks: list) -> dict:
    """{task: {"with_group": k, "of": m, "class": "R1" | "R2"}}: R2 if a group is detected on a majority of seeds."""
    out = {}
    for t in tasks:
        cs = [c for c in cells if c["task"] == t]
        k = sum(bool(c["detected_groups"]) for c in cs)
        out[t] = {"with_group": k, "of": len(cs), "class": "R2" if 2 * k > len(cs) else "R1"}
    return out
