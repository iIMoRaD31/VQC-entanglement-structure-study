"""Topology lists of the out-of-class study and the dedupe.

Per (task, seed), every list applied in both layers (src.circuits.build_circuit takes any list):
  none        []
  oracle      the path through each TRUE group's sorted members (src.structure.topology.path_list)
  detected    the same construction on the groups the frozen k = 1 detector found on that seed's training split
              ([] if none: it then shares the run of none)
  mismatched  only if detected is non-empty: as many CNOTs as detected, on pairs (i < j) that never join two
              members of one group, directly or through a chain (no connected component of the list holds two
              members of one group). "A group" is any detected group and any true group (decision recorded in
              docs/outclass.md; with an exact detection the two coincide and the list equals
              src.structure.topology.mismatched_list). Drawn from topologies.mismatched_seed with the stream
              "{task}|seed{seed}", the algorithm of mismatched_list. If no such list exists in
              topologies.mismatched_max_draws draws, the label is left out of that cell and the lock says so.
  ring        ladder rung topologies.ring_rung (8)
Identical lists within a (task, seed) are trained once (src.structure.topology.dedupe); the run records every
label it stands for, in the structure study's label order (none, oracle, detected, mismatched, ..., ring).
"""
from __future__ import annotations

from ..circuits import build_ladder
from ..structure.spec import canon_groups, task_rng
from ..structure.topology import dedupe, joins_group_members, path_list
from .config import LABEL_ORDER


def ring_list(cfg: dict) -> list:
    return [tuple(e) for e in build_ladder(cfg)[int(cfg["topologies"]["ring_rung"])]]


def mismatched_for(cfg: dict, task: str, seed: int, detected, truth) -> tuple:
    """(edges or None, status). Same draw algorithm as src.structure.topology.mismatched_list."""
    detected = canon_groups(detected) if detected else []
    if not detected:
        return None, "no detected group"
    truth = canon_groups(truth) if truth else []
    n, t = int(cfg["n_qubits"]), cfg["topologies"]
    count = len(path_list(detected))
    indirect = bool(t["mismatched_forbid_indirect"])
    families = [g for g in (detected, truth) if g]

    def inside(i, j):
        return any(any(i in g and j in g for g in gs) for gs in families)

    def joins(edges):
        return any(joins_group_members(edges, gs, n, indirect) for gs in families)

    allowed = [(i, j) for i in range(n) for j in range(i + 1, n) if not inside(i, j)]
    rng = task_rng(int(t["mismatched_seed"]), f"{task}|seed{int(seed)}", "mismatched")
    for _ in range(int(t["mismatched_max_draws"])):
        chosen = []
        for idx in rng.permutation(len(allowed)):
            pair = allowed[int(idx)]
            if indirect and joins(chosen + [pair]):
                continue
            chosen.append(pair)
            if len(chosen) == count:
                return chosen, "ok"
    return None, (f"not constructible: no list of {count} CNOTs avoiding the detected and true groups in "
                  f"{t['mismatched_max_draws']} draws")


def cell_plan(cfg: dict, task: str, seed: int, detected, truth) -> dict:
    detected = [sorted(int(i) for i in g) for g in (detected or [])]
    truth = [sorted(int(i) for i in g) for g in (truth or [])]
    lists = {"none": [], "oracle": path_list(truth), "detected": path_list(detected)}
    mis, status = mismatched_for(cfg, task, seed, detected, truth)
    if mis is not None:
        lists["mismatched"] = mis
    lists["ring"] = ring_list(cfg)
    wanted = [lb for lb in LABEL_ORDER if lb in cfg["vqc"]["topologies"] and lb in lists]
    lists = {lb: [tuple(int(v) for v in e) for e in lists[lb]] for lb in wanted}
    runs = dedupe(lists)
    return {"task": task, "seed": int(seed), "true_groups": truth, "detected_groups": detected,
            "exact": canon_groups(detected) == canon_groups(truth), "mismatched_status": status,
            "labels": {lb: r["key"] for r in runs for lb in r["labels"]}, "n_pairs": {lb: len(lists[lb]) for lb in wanted},
            "runs": runs}


def plan_cells(cfg: dict, tasks: list, seeds: list, detections: dict, truths: dict) -> list:
    """Seeds are the outer loop, then tasks in the given order."""
    return [cell_plan(cfg, t, int(s), detections[(t, int(s))], truths[t]) for s in seeds for t in tasks]


def plan_jobs(cells: list) -> list:
    return [(c["task"], c["seed"], r["key"], r["edges"], r["labels"]) for c in cells for r in c["runs"]]


def distinct_lists(cells: list) -> dict:
    return {r["key"]: r["edges"] for c in cells for r in c["runs"]}
