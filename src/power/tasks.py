"""Tasks, score designs, references (tau, margin) and data of the power study.

Interaction tasks (config tasks.interaction): the structure study's tasks (groups, additive features and
weights from configs/structure_main.yaml, read only), with the score generalized to
    s = sqrt(1 - w) * A + sqrt(w) * I          (w = interaction share; the structure study has w = 0.5)
computed by src.structure.spec.StructureDesign itself (share = w), so w = 0.5 reproduces the structure
study's data bit for bit (the selfcheck compares hashes).
Null tasks (s = A, no interaction term):
    null_native  A = sum_i a_i cos x_i / sqrt(sum a_i^2 / 2) over all 8 features (the structure study's A)
    null_curved  A = sum_i a_i g_i(x_i) / sqrt(sum a_i^2), g_i = the standardized shape null_curved_shapes[i]
Frequency-check tasks (config freq_check.tasks): s = sqrt(1 - share) * A + sqrt(share) * I with
    share = freq_check.share (0.5); A as in null_curved over the features outside the groups (feature i
    keeps shape i); I = sum_g Z_g / sqrt(#groups), Z_g = the standardized product of the group's factor
    shapes (src.power.shapes); freq_none has no group, so I = 0.
Weights: |a_i| ~ U[lo, hi] with random signs from the structure seed, one stream per task name
(src.structure.spec.task_rng, purpose "weights"), as in the structure study.

Labels and margin: the main study's machinery (src.data): tau = median of s on the reference sample;
points with |s - tau| below the margin quantile are dropped; draws are exactly balanced. One reference per
(task, w), stored in results/power/reference.json. Data streams: src.data.split_rng with the structure
study's split_seed_base, keyed by the task name (not by w or p), so for one (task, seed) every w draws from
the same stream of candidate points.

Label noise: after the margin, each label of the train and test draws is flipped independently with
probability p: flip_i = (u_i < p), u_i ~ U[0, 1) from a stream keyed by (flip_seed_base, seed, task,
split). The same u_i serve every p, so the flips at a smaller p are a subset of those at a larger p.
Nested training sizes: the 3000 training points of a (task, seed, w, p) are drawn once; n_train = n uses
the first n of them. The 1000 test points do not depend on n.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from ..common import canonical_hash, read_json, rel, stage_dir, write_json
from ..data import SPLIT_CODE, compute_reference, draw_labeled, split_rng, task_code
from ..structure.config import load_structure_config
from ..structure.spec import StructureDesign, build_specs, make_spec, task_rng
from .shapes import check_shape, standardized, standardized_product

REF_KEYS = ("reference_seed", "reference_size", "reference_chunk", "margin_quantile")
# The power config's data section must equal the structure config's on these keys (selfcheck), so that
# w = 0.5, p = 0 draws the structure study's points.
DATA_KEYS = REF_KEYS + ("n_train", "n_val", "n_test", "exact_class_balance", "draw_chunk", "split_seed_base")
SPLITS3 = ("train", "val", "test")


# ----------------------------------------------------------------------------- specs

def curved_spec(name: str, kind: str, groups, n: int, s_cfg: dict, shapes: list) -> dict:
    """Spec of a curved task. groups: [[[feature, shape], ...], ...] (members sorted, groups by smallest member)."""
    for sh in shapes:
        check_shape(sh)
    gs = []
    for g in groups:
        members = sorted(((int(f), str(sh)) for f, sh in g), key=lambda m: m[0])
        for _, sh in members:
            check_shape(sh)
        gs.append(members)
    gs.sort(key=lambda g: g[0][0])
    feats = [f for g in gs for f, _ in g]
    if len(set(feats)) != len(feats) or any(not 0 <= f < n for f in feats) or any(len(g) < 2 for g in gs):
        raise ValueError(f"{name}: groups {groups} must be disjoint, of size >= 2, within 0..{n - 1}")
    additive = [i for i in range(n) if i not in set(feats)]
    lo, hi = (float(v) for v in s_cfg["weight_abs_range"])
    rng = task_rng(s_cfg["seed"], name, "weights")
    mags = rng.uniform(lo, hi, len(additive))
    signs = rng.choice(np.array([-1.0, 1.0]), len(additive))
    return {"name": name, "kind": kind, "groups": [[f for f, _ in g] for g in gs],
            "factors": [[sh for _, sh in g] for g in gs], "additive": additive,
            "additive_shapes": [str(shapes[i]) for i in additive], "weights": [float(v) for v in mags * signs],
            "signature": sorted((len(g) for g in gs), reverse=True)}


def power_context(cfg: dict) -> dict:
    """{n, specs, family, structure_config}: every task of the sweep and of the frequency check."""
    scfg = load_structure_config(cfg["structure_config"])
    n = int(cfg["n_qubits"])
    if int(scfg["n_qubits"]) != n:
        raise ValueError(f"{cfg['structure_config']} has n_qubits {scfg['n_qubits']}, the power config {n}")
    s_cfg = scfg["structure"]
    sspecs = build_specs(scfg)
    specs, family = {}, {}
    for t in cfg["tasks"]["interaction"]:
        if t not in sspecs:
            raise ValueError(f"tasks.interaction: {t} is not a task of {cfg['structure_config']}")
        specs[t], family[t] = sspecs[t], "interaction"
    specs["null_native"], family["null_native"] = make_spec("null_native", "null_native", [], n, s_cfg), "null"
    specs["null_curved"] = curved_spec("null_curved", "null_curved", [], n, s_cfg, cfg["null_curved_shapes"])
    family["null_curved"] = "null"
    for t, groups in cfg["freq_check"]["tasks"].items():
        if t in specs or t in sspecs:
            raise ValueError(f"freq_check.tasks: the name {t} is already used")
        specs[t], family[t] = curved_spec(t, "freq", groups, n, s_cfg, cfg["null_curved_shapes"]), "freq"
    return {"n": n, "specs": specs, "family": family, "structure_config": scfg["_config_path"]}


def true_groups(ctx: dict, task: str) -> list:
    return [list(g) for g in ctx["specs"][task]["groups"]]


# ----------------------------------------------------------------------------- scores

def curved_parts(spec: dict, x: np.ndarray) -> tuple:
    """(A, I, Z) of a curved spec; Z has shape [N, #groups]."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    if spec["additive"]:
        G = np.column_stack([standardized(sh, x[:, i]) for i, sh in zip(spec["additive"], spec["additive_shapes"])])
        a = np.asarray(spec["weights"], dtype=float)
        A = G @ a / math.sqrt(float(np.sum(a ** 2)))
    else:
        A = np.zeros(N)
    Z = (np.column_stack([standardized_product(f, x[:, g]) for g, f in zip(spec["groups"], spec["factors"])])
         if spec["groups"] else np.zeros((N, 0)))
    I = Z.sum(axis=1) / math.sqrt(Z.shape[1]) if Z.shape[1] else np.zeros(N)
    return A, I, Z


def score_fn(cfg: dict, ctx: dict, task: str, w=None):
    """The score function x -> s of one task (w: the interaction share of an interaction task)."""
    spec, fam, n = ctx["specs"][task], ctx["family"][task], ctx["n"]
    if fam == "interaction":
        if w is None:
            raise ValueError(f"{task}: an interaction task needs a share w")
        d = StructureDesign({task: spec}, n, float(w))          # the structure study's own class
        return lambda x: d.score(task, x)
    if spec["kind"] == "null_native":
        d = StructureDesign({task: spec}, n, 0.5)
        return lambda x: d.parts(task, x)[0]                   # s = A
    if spec["kind"] == "null_curved":
        return lambda x: curved_parts(spec, x)[0]              # s = A
    share = float(cfg["freq_check"]["share"])

    def freq_score(x):
        A, I, _ = curved_parts(spec, x)
        return math.sqrt(1.0 - share) * A + math.sqrt(share) * I

    return freq_score


class PowerDesign:
    """The score-design interface src.data.draw_labeled / compute_reference use: task name -> score."""

    name = "power"

    def __init__(self, n: int, fns: dict):
        self.n, self.fns = int(n), dict(fns)

    def task_names(self) -> list:
        return list(self.fns)

    def score(self, task: str, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n:
            raise ValueError(f"x must have shape [N, {self.n}], got {x.shape}")
        return self.fns[task](x)


# ----------------------------------------------------------------------------- references

def ref_key(ctx: dict, task: str, w=None) -> str:
    fam = ctx["family"][task]
    if fam == "interaction":
        return f"{task}|w={float(w):.2f}"
    return f"{task}|{fam}"


def reference_groups(cfg: dict, ctx: dict) -> list:
    """[(w or None, [tasks])]: one compute_reference pass per group (the same reference sample for all)."""
    fams = ctx["family"]
    out = [(float(w), [t for t in cfg["tasks"]["interaction"]]) for w in cfg["sweep"]["shares"]]
    out.append((None, [t for t in ctx["specs"] if fams[t] == "null"]))
    out.append((None, [t for t in ctx["specs"] if fams[t] == "freq"]))
    return out


def reference_signature(cfg: dict, ctx: dict) -> dict:
    return {"specs": ctx["specs"], "family": ctx["family"], "shares": [float(w) for w in cfg["sweep"]["shares"]],
            "freq_share": float(cfg["freq_check"]["share"]), "n": ctx["n"],
            "data": {k: cfg["data"][k] for k in REF_KEYS}}


def compute_power_reference(cfg: dict, ctx: dict) -> dict:
    entries = {}
    for w, tasks in reference_groups(cfg, ctx):
        design = PowerDesign(ctx["n"], {t: score_fn(cfg, ctx, t, w) for t in tasks})
        mini = {"n_qubits": ctx["n"], "data": dict({k: cfg["data"][k] for k in REF_KEYS}, tasks=list(tasks))}
        res = compute_reference(mini, design)
        for t in tasks:
            entries[ref_key(ctx, t, w)] = res[t]
        print(f"  reference: {', '.join(tasks)}" + (f" at w = {w:.2f}" if w is not None else ""), flush=True)
    return entries


def ensure_reference(cfg: dict, ctx: dict) -> dict:
    """{ref key: {tau, margin, ...}} from results/power/reference.json, computed and stored once."""
    path = stage_dir(cfg) / "reference.json"
    sig = reference_signature(cfg, ctx)
    if path.exists():
        stored = read_json(path)
        if stored.get("signature_hash") == canonical_hash(sig):
            return stored["entries"]
        raise RuntimeError(f"{rel(path)} was made with other task or data settings; move it aside to recompute")
    entries = compute_power_reference(cfg, ctx)
    write_json(path, {"signature": sig, "signature_hash": canonical_hash(sig), "entries": entries})
    return entries


# ----------------------------------------------------------------------------- data

def draw_clean(cfg: dict, ctx: dict, ref: dict, task: str, w, seed: int, split: str, n: int) -> tuple:
    """(X, y) of one split before label noise (src.data.draw_labeled on this task's score)."""
    design = PowerDesign(ctx["n"], {task: score_fn(cfg, ctx, task, w)})
    entry = ref[ref_key(ctx, task, w)]
    rng = split_rng(cfg, task, seed, split)
    d = cfg["data"]
    return draw_labeled(design, task, {task: entry}, int(n), rng, int(d["draw_chunk"]), bool(d["exact_class_balance"]))


def flip_uniforms(cfg: dict, task: str, seed: int, split: str, n: int) -> np.ndarray:
    rng = np.random.default_rng([int(cfg["flip_seed_base"]), int(seed), task_code(task), SPLIT_CODE[split]])
    return rng.uniform(0.0, 1.0, int(n))


def sweep_data(cfg: dict, ctx: dict, ref: dict, task: str, w, p: float, seed: int, n: int) -> dict:
    """{train, test: {X, y (noisy), y_clean, flipped}}; train holds the first n of the n_train points."""
    d = cfg["data"]
    n_full, n_test = int(d["n_train"]), int(d["n_test"])
    if not 0 < int(n) <= n_full:
        raise ValueError(f"n_train {n} must be in 1..{n_full}")
    out = {}
    for split, size in (("train", n_full), ("test", n_test)):
        X, y = draw_clean(cfg, ctx, ref, task, w, seed, split, size)
        flipped = flip_uniforms(cfg, task, seed, split, size) < float(p)
        noisy = np.where(flipped, 1 - y, y)
        keep = int(n) if split == "train" else size
        out[split] = {"X": X[:keep], "y": noisy[:keep], "y_clean": y[:keep], "flipped": flipped[:keep]}
    return out


def freq_data(cfg: dict, ctx: dict, ref: dict, task: str, seed: int) -> dict:
    """{split: (X, y)} of a frequency-check task, no label noise."""
    fc = cfg["freq_check"]
    sizes = {"train": fc["n_train"], "val": fc["n_val"], "test": fc["n_test"]}
    return {s: draw_clean(cfg, ctx, ref, task, None, seed, s, int(sizes[s])) for s in SPLITS3}


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
