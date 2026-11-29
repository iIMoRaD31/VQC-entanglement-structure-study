"""Topologies of the structure study: explicit ordered CNOT lists per task (and seed), and the dedupe.

Every list is applied in both layers, as in the main study (src.circuits.build_circuit takes any list).
  none              []
  oracle            for every true group with sorted members f1 < ... < fm the path (f1,f2), (f2,f3), ...;
                    groups ordered by their smallest member
  detected          the same construction on the groups the detector found on that seed's training split
                    ([] if none); frozen in the lock before any main VQC run
  mismatched        as many CNOTs as the oracle, on pairs (i, j), i < j, never two members of one true
                    group, drawn without repetition from the structure seed (the task's own stream), in
                    draw order. With topologies.mismatched_forbid_indirect (interpretation of "never joins
                    two members of one group") no connected component of the list holds two members of one
                    group either, so no chain of CNOTs links them
  chain_same_count  the ladder rung (src.circuits.build_ladder) with the oracle's CNOT count
  ring              ladder rung topologies.ring_rung (8);  complete: rung topologies.complete_rung (11)
Identical lists within a (task, seed) are trained once; the run records every label it stands for.
"""
from __future__ import annotations

from .config import LABELS
from .spec import canon_groups, task_rng


def path_list(groups) -> list:
    return [(g[k], g[k + 1]) for g in canon_groups(groups) for k in range(len(g) - 1)]


def list_key(edges) -> str:
    return "none" if not edges else ",".join(f"{int(c)}-{int(t)}" for c, t in edges)


def components(edges, n: int) -> list:
    """Connected components (as sorted member lists) of the undirected graph of `edges` on n nodes."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for c, t in edges:
        parent[find(int(c))] = find(int(t))
    comp = {}
    for i in range(n):
        comp.setdefault(find(i), []).append(i)
    return sorted(sorted(v) for v in comp.values())


def joins_group_members(edges, groups, n: int, indirect: bool) -> bool:
    """True if a CNOT links two members of one group (directly, or through a chain when `indirect`)."""
    of = {i: gi for gi, g in enumerate(groups) for i in g}
    if any(int(c) in of and int(t) in of and of[int(c)] == of[int(t)] for c, t in edges):
        return True
    if indirect:
        for comp in components(edges, n):
            seen = [of[i] for i in comp if i in of]
            if len(seen) != len(set(seen)):
                return True
    return False


def mismatched_list(cfg: dict, spec: dict) -> list:
    n, t = int(cfg["n_qubits"]), cfg["topologies"]
    groups = canon_groups(spec["groups"])
    count = len(path_list(groups))
    indirect = bool(t["mismatched_forbid_indirect"])
    of = {i: gi for gi, g in enumerate(groups) for i in g}
    allowed = [(i, j) for i in range(n) for j in range(i + 1, n) if not (i in of and j in of and of[i] == of[j])]
    rng = task_rng(cfg["structure"]["seed"], spec["name"], "mismatched")
    if count == 0:
        return []
    for _ in range(int(t["mismatched_max_draws"])):
        chosen = []
        for idx in rng.permutation(len(allowed)):
            pair = allowed[int(idx)]
            if indirect and joins_group_members(chosen + [pair], groups, n, True):
                continue
            chosen.append(pair)
            if len(chosen) == count:
                return chosen
    raise RuntimeError(f"{spec['name']}: no mismatched list of {count} CNOTs in {t['mismatched_max_draws']} draws")


def rung_with_count(ladder: list, count: int) -> int:
    hits = [k for k, e in enumerate(ladder) if len(e) == count]
    if len(hits) != 1:
        raise RuntimeError(f"the ladder has {len(hits)} rungs with {count} CNOTs (counts {[len(e) for e in ladder]})")
    return hits[0]


def task_lists(cfg: dict, spec: dict, ladder: list) -> dict:
    """The seed-independent lists of a task: {label: edges} for every label except detected, plus the
    chain rung index."""
    t = cfg["topologies"]
    oracle = path_list(spec["groups"])
    k = rung_with_count(ladder, len(oracle))
    return {"none": [], "oracle": oracle, "mismatched": mismatched_list(cfg, spec),
            "chain_same_count": [tuple(e) for e in ladder[k]], "ring": [tuple(e) for e in ladder[int(t["ring_rung"])]],
            "complete": [tuple(e) for e in ladder[int(t["complete_rung"])]], "_chain_rung": k}


def cell_lists(cfg: dict, spec: dict, ladder: list, labels, detected_groups=None) -> dict:
    """{label: edges} for the requested labels of one (task, seed)."""
    base = task_lists(cfg, spec, ladder)
    out = {}
    for label in labels:
        if label == "detected":
            if detected_groups is None:
                raise ValueError(f"{spec['name']}: the detected topology needs the detector's groups")
            out[label] = path_list(detected_groups)
        else:
            out[label] = base[label]
    return out


def dedupe(label_lists: dict) -> list:
    """[{key, edges, labels}] with one entry per distinct list (orientation and order matter), in LABELS
    order of the first label that uses it."""
    runs = {}
    for label in sorted(label_lists, key=lambda lb: LABELS.index(lb) if lb in LABELS else len(LABELS)):
        edges = [(int(c), int(t)) for c, t in label_lists[label]]
        key = list_key(edges)
        runs.setdefault(key, {"key": key, "edges": [list(e) for e in edges], "labels": []})["labels"].append(label)
    return list(runs.values())
