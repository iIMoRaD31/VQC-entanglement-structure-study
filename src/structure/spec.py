"""Task specifications of the structure study, the score design built from them, and the data.

A task is a set of disjoint groups of interacting features; every feature in no group is additive.
x_i ~ U[0, pi], i = 0..n-1, and
  s = sqrt(1 - w) * A + sqrt(w) * I                   (w = structure.interaction_share = 0.5)
  A = sum_{i additive} a_i cos(x_i) / sqrt(sum a_i^2 / 2)              mean 0, variance 1
  I = sum_g Z_g / sqrt(#groups),  Z_g = 2^(|g|/2) prod_{i in g} cos(x_i)  each Z_g: mean 0, variance 1,
                                                                        and no lower-order component
(E[cos x] = 0 and E[cos^2 x] = 1/2 under U[0, pi]; disjoint groups make the Z_g independent.)
Labels and margin: the main study's machinery (src.data): tau = median of s on a reference sample,
points with |s - tau| below the margin quantile are dropped, exactly balanced splits.

Positions and weights come from structure.seed, through one independent random stream per task name
and purpose (src.data.task_code), so a task's spec does not depend on the order of the task list.
|a_i| ~ U[lo, hi] with random signs, one weight per additive feature.
Random tasks: the features are shuffled with the task's stream and cut into groups of the signature's
sizes; a draw is rejected and redrawn from the same stream when
  - structure.non_prefix and the interacting features are exactly 0..m-1 (the main study's placement);
  - structure.all_distinct and its groups equal an earlier task's (placement tasks first, then the
    random tasks in config order);
  - the task is a key of structure.no_shared_group and shares a group with the task named there.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import canonical_hash, load_config, read_json, stage_dir, study_path, write_json
from ..data import compute_reference, make_design, make_split, reference_signature, task_code, weight_vector
from .config import with_data_tasks

PURPOSE = {"groups": 1, "weights": 2, "mismatched": 3}
REF_KEYS = ("reference_seed", "reference_size", "reference_chunk", "margin_quantile")


def task_rng(seed: int, name: str, purpose: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), task_code(name), PURPOSE[purpose]])


def canon_groups(groups) -> list:
    """Sorted members, groups ordered by their smallest member."""
    return sorted(sorted(int(i) for i in g) for g in groups)


def group_key(groups) -> tuple:
    return tuple(tuple(g) for g in canon_groups(groups))


def true_pairs(groups) -> set:
    return {(g[a], g[b]) for g in canon_groups(groups) for a in range(len(g)) for b in range(a + 1, len(g))}


def draw_random_groups(sizes: list, n: int, rng: np.random.Generator, non_prefix: bool, reject, max_draws: int) -> list:
    sizes = [int(k) for k in sizes]
    m = sum(sizes)
    if m > n or min(sizes) < 2:
        raise ValueError(f"signature {sizes} does not fit {n} features with groups of size >= 2")
    for _ in range(int(max_draws)):
        perm = rng.permutation(n)
        groups, start = [], 0
        for k in sizes:
            groups.append(perm[start:start + k])
            start += k
        groups = canon_groups(groups)
        if non_prefix and sorted(i for g in groups for i in g) == list(range(m)):
            continue
        if reject(groups):
            continue
        return groups
    raise RuntimeError(f"no valid placement for signature {sizes} in {max_draws} draws")


def make_spec(name: str, kind: str, groups, n: int, s_cfg: dict) -> dict:
    groups = canon_groups(groups)
    members = [i for g in groups for i in g]
    if len(set(members)) != len(members) or any(not 0 <= i < n for i in members) or any(len(g) < 2 for g in groups):
        raise ValueError(f"{name}: groups {groups} must be disjoint, of size >= 2, within 0..{n - 1}")
    additive = [i for i in range(n) if i not in set(members)]
    lo, hi = (float(v) for v in s_cfg["weight_abs_range"])
    rng = task_rng(s_cfg["seed"], name, "weights")
    mags = rng.uniform(lo, hi, len(additive))
    signs = rng.choice(np.array([-1.0, 1.0]), len(additive))
    return {"name": name, "kind": kind, "groups": groups, "additive": additive,
            "weights": [float(v) for v in mags * signs], "signature": sorted((len(g) for g in groups), reverse=True)}


def build_specs(cfg: dict) -> dict:
    """{task: spec} for every placement and random task, in that order (see the module doc)."""
    s, n = cfg["structure"], int(cfg["n_qubits"])
    specs = {}
    for name, groups in s["placement_tasks"].items():
        specs[name] = make_spec(name, "placement", groups, n, s)
    for name, sizes in s["random_tasks"].items():
        avoid = s.get("no_shared_group", {}).get(name)
        if avoid is not None and avoid not in specs:
            raise ValueError(f"structure.no_shared_group: {name} must come after {avoid} in random_tasks")

        def reject(groups, avoid=avoid):
            if s.get("all_distinct") and any(group_key(groups) == group_key(sp["groups"]) for sp in specs.values()):
                return True
            if avoid is not None and {tuple(g) for g in groups} & {tuple(g) for g in specs[avoid]["groups"]}:
                return True
            return False

        groups = draw_random_groups(sizes, n, task_rng(s["seed"], name, "groups"), bool(s["non_prefix"]), reject,
                                    int(s["max_draws"]))
        specs[name] = make_spec(name, "random", groups, n, s)
    return specs


def benchmark_specs(cfg: dict) -> dict:
    """The detector benchmark's random structures: every entry of structure.random_tasks (8 entries)
    x selfcheck.benchmark_draws draws, from selfcheck.benchmark_seed (non-prefix, nothing else rejected).
    Draws are numbered per signature, so an entry that repeats a signature (rand_8 repeats rand_5's
    (3,2)) gets new draws instead of the same names, which would give the same structures."""
    sc, s, n = cfg["selfcheck"], cfg["structure"], int(cfg["n_qubits"])
    bench_s = dict(s, seed=int(sc["benchmark_seed"]))
    specs, used = {}, {}
    for sizes in s["random_tasks"].values():
        sig = "-".join(str(k) for k in sizes)
        for _ in range(int(sc["benchmark_draws"])):
            d = used.get(sig, 0)
            used[sig] = d + 1
            name = f"bench_{sig}_{d}"
            groups = draw_random_groups(sizes, n, task_rng(bench_s["seed"], name, "groups"), bool(s["non_prefix"]),
                                        lambda g: False, int(s["max_draws"]))
            specs[name] = make_spec(name, "benchmark", groups, n, bench_s)
    return specs


class StructureDesign:
    """Score design over task specs; the interface src.data.draw_labeled / compute_reference use."""

    name = "structure"

    def __init__(self, specs: dict, n: int, share: float):
        if not 0.0 < float(share) < 1.0:
            raise ValueError(f"interaction_share must be in (0, 1), got {share}")
        self.specs, self.n, self.share = dict(specs), int(n), float(share)

    def task_names(self) -> list:
        return list(self.specs)

    def parts(self, task: str, x: np.ndarray) -> tuple:
        """(A, I, Z) with Z of shape [N, #groups]."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n:
            raise ValueError(f"x must have shape [N, {self.n}], got {x.shape}")
        spec = self.specs[task]
        c = np.cos(x)
        if spec["additive"]:
            a = np.asarray(spec["weights"], dtype=float)
            A = c[:, spec["additive"]] @ a / math.sqrt(float(np.sum(a ** 2)) / 2.0)
        else:
            A = np.zeros(len(x))
        G = len(spec["groups"])
        Z = (np.column_stack([2.0 ** (len(g) / 2.0) * np.prod(c[:, g], axis=1) for g in spec["groups"]])
             if G else np.zeros((len(x), 0)))
        I = Z.sum(axis=1) / math.sqrt(G) if G else np.zeros(len(x))
        return A, I, Z

    def score(self, task: str, x: np.ndarray) -> np.ndarray:
        A, I, _ = self.parts(task, x)
        return math.sqrt(1.0 - self.share) * A + math.sqrt(self.share) * I


def make_structure_design(cfg: dict, specs: dict) -> StructureDesign:
    return StructureDesign(specs, int(cfg["n_qubits"]), float(cfg["structure"]["interaction_share"]))


def reference_sig(cfg: dict, specs: dict) -> dict:
    return {"specs": specs, "interaction_share": float(cfg["structure"]["interaction_share"]),
            "n_qubits": int(cfg["n_qubits"]), "data": {k: cfg["data"][k] for k in REF_KEYS}}


def ensure_structure_reference(cfg: dict, specs: dict, design: StructureDesign) -> dict:
    """tau and margin per task (results/<stage>/reference.json; computed once, then read)."""
    path = stage_dir(cfg) / "reference.json"
    sig = reference_sig(cfg, specs)
    if path.exists():
        stored = read_json(path)
        if stored.get("signature") == sig:
            return stored["tasks"]
        raise RuntimeError(f"{path.name} in {cfg['results_dir']} was made with other task or data settings; move it aside")
    tasks = compute_reference(with_data_tasks(cfg, list(specs)), design)
    write_json(path, {"signature": sig, "tasks": tasks})
    return tasks


def structure_context(cfg: dict) -> tuple:
    """(specs, design, ref) of the 12 tasks."""
    specs = build_specs(cfg)
    design = make_structure_design(cfg, specs)
    return specs, design, ensure_structure_reference(cfg, specs, design)


def task_data_hash(cfg: dict, spec: dict) -> str:
    """Everything a structure task's data depend on (spec, mixing, sizes, margin, split streams)."""
    return canonical_hash({"spec": spec, "interaction_share": cfg["structure"]["interaction_share"],
                           "n_qubits": cfg["n_qubits"], "data": cfg["data"]})


def structure_split(cfg: dict, spec: dict, ref: dict, seed: int) -> dict:
    """{split: (X, y)} of one structure task and seed (src.data.make_split on the structure design)."""
    design = make_structure_design(cfg, {spec["name"]: spec})
    return make_split(cfg, design, ref, spec["name"], seed)


# ----------------------------------------------------------------------------- main-study tasks (read only)

def main_study_context(block_path: str) -> tuple:
    """(block cfg, design, ref, source) of a main-study block config, read only: the stored reference is
    used when its signature matches, otherwise it is recomputed in memory (nothing is written)."""
    b = load_config(block_path)
    design = make_design(b)
    path = study_path(b["results_dir"]) / "reference.json"
    if path.exists():
        stored = read_json(path)
        if stored.get("signature") == reference_signature(b):
            return b, design, stored["tasks"], f"read from {b['results_dir']}/reference.json"
    return b, design, compute_reference(b, design), "recomputed in memory (no stored reference matched)"


def main_study_truth(design, task: str) -> list:
    """True groups of a main-study task: int_r (r >= 2) interacts on features 0..r-1; int_1 and add_curved
    have no interaction."""
    r = design.order(task)
    return [list(range(r))] if r is not None and r >= 2 else []


def main_study_data_hash(b: dict, task: str) -> str:
    return canonical_hash({"block": b["block"], "data": {k: v for k, v in b["data"].items() if k != "tasks"},
                           "weights": weight_vector(b).tolist(), "n_qubits": b["n_qubits"], "task": task})
