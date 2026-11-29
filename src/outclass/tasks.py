"""Tasks, references (tau, margin) and data of the out-of-class study.

Score of every task: s = sqrt(1 - share) * A + sqrt(share) * I, share = tasks.share (0.5), as in the power study's
frequency check (src.power.tasks): A = sum_i a_i g_i(x_i) / sqrt(sum a_i^2) over the features outside the groups,
g_i the standardized shape null_curved_shapes[i]; I = sum_g Z_g / sqrt(#groups), Z_g the standardized product of
the group's factor shapes; freq_none has I = 0. Labels y = 1[s > tau], tau the median of s on the reference
sample; points with |s - tau| below the margin are dropped; exactly balanced splits of 3000 / 500 / 1000; no
label noise.

Reused tasks (tasks.reused): the power study's specs (src.power.tasks.curved_spec on the groups of
power_config freq_check.tasks) and score (src.power.tasks.curved_parts), so their data are the power study's
(the selfcheck compares hashes at seed 20).
New task freq3_pair: the factor shape cos3x = cos(3x) (mean 0, variance 1/2 under U[0, pi], so Z = 2 cos(3 x2)
cos(3 x5)); with weights_from: freq2_pair its A equals freq2_pair's (same additive features, shapes and weights).
cos 3x is orthogonal to cos x, sin x and the constant on [0, pi], so every k = 1 native product column of the pair
has zero correlation with I: the k = 1 detector and a frequency-1 circuit are expected to miss it.

Data streams: src.data.split_rng (split_seed_base, seed, task name, split), as in the structure and power studies.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from ..common import canonical_hash, read_json, rel, study_path, write_json
from ..data import compute_reference, draw_labeled, split_rng
from ..power.config import load_power_config
from ..power.shapes import SHAPES, moments, standardized, standardized_product
from ..power.tasks import array_hash, curved_parts as power_curved_parts, curved_spec
from ..structure.config import load_structure_config
from .config import main_results_dir

SPLITS3 = ("train", "val", "test")
REF_KEYS = ("reference_seed", "reference_size", "reference_chunk", "margin_quantile")
DATA_KEYS = REF_KEYS + ("n_train", "n_val", "n_test", "exact_class_balance", "draw_chunk", "split_seed_base")

EXTRA_SHAPES = {"cos3x": lambda x: np.cos(3.0 * x)}
EXTRA_TEXT = {"cos3x": "cos 3x"}


def known_shape(name: str) -> bool:
    return name in SHAPES or name in EXTRA_SHAPES


@functools.lru_cache(maxsize=None)
def extra_moments(name: str) -> tuple:
    """(E f, E f^2) under x ~ U[0, pi] of an extra shape (the integrals of src.power.shapes.moments)."""
    from scipy import integrate
    f = EXTRA_SHAPES[name]
    kw = {"epsabs": 1e-13, "epsrel": 1e-12, "limit": 200}
    m1 = integrate.quad(lambda t: float(f(t)), 0.0, math.pi, **kw)[0] / math.pi
    m2 = integrate.quad(lambda t: float(f(t)) ** 2, 0.0, math.pi, **kw)[0] / math.pi
    if not m2 - m1 ** 2 > 1e-12:
        raise ValueError(f"shape {name} has (numerically) zero variance on [0, pi]")
    return m1, m2


def any_moments(name: str) -> tuple:
    return moments(name) if name in SHAPES else extra_moments(name)


def any_fn(name: str):
    return SHAPES[name] if name in SHAPES else EXTRA_SHAPES[name]


def ext_standardized(name: str, x: np.ndarray) -> np.ndarray:
    if name in SHAPES:
        return standardized(name, x)
    m1, m2 = extra_moments(name)
    return (EXTRA_SHAPES[name](np.asarray(x, dtype=float)) - m1) / math.sqrt(m2 - m1 ** 2)


def ext_standardized_product(names, cols: np.ndarray) -> np.ndarray:
    if all(n in SHAPES for n in names):
        return standardized_product(names, cols)
    cols = np.asarray(cols, dtype=float)
    raw = np.ones(len(cols))
    mean, second = 1.0, 1.0
    for j, nm in enumerate(names):
        raw = raw * any_fn(nm)(cols[:, j])
        m1, m2 = any_moments(nm)
        mean, second = mean * m1, second * m2
    return (raw - mean) / math.sqrt(second - mean ** 2)


# ----------------------------------------------------------------------------- specs

def contexts(cfg: dict) -> tuple:
    """(power config, structure config) named by the config, read only."""
    pcfg = load_power_config(cfg["power_config"])
    scfg = load_structure_config(cfg["structure_config"])
    return pcfg, scfg


def new_spec(name: str, d: dict, n: int, s_cfg: dict, shapes: list, reused: dict) -> dict:
    """Spec of a new task: power's curved_spec layout; weights from the task's own name or from weights_from."""
    groups = [[(int(f), str(sh)) for f, sh in g] for g in d["groups"]]
    for g in groups:
        for _, sh in g:
            if not known_shape(sh):
                raise ValueError(f"{name}: unknown shape {sh!r}")
    placeholder = [[[f, "x"] for f, _ in g] for g in groups]          # valid power shapes; only the layout is used
    src = str(d.get("weights_from") or name)
    base = curved_spec(src, "freq", placeholder, n, s_cfg, shapes)
    if d.get("weights_from"):
        other = reused.get(src)
        if other is None:
            raise ValueError(f"{name}: weights_from {src} is not a reused task")
        if other["additive"] != base["additive"] or other["additive_shapes"] != base["additive_shapes"]:
            raise ValueError(f"{name}: weights_from {src} needs the same additive features")
        if other["weights"] != base["weights"]:
            raise AssertionError(f"{name}: the weights of {src} were not reproduced")
    gs = sorted((sorted(g, key=lambda m: m[0]) for g in groups), key=lambda g: g[0][0])
    spec = dict(base)
    spec.update({"name": name, "kind": "freq", "groups": [[f for f, _ in g] for g in gs],
                 "factors": [[sh for _, sh in g] for g in gs], "weights_from": d.get("weights_from")})
    return spec


def build_specs(cfg: dict) -> dict:
    """{task: spec} for tasks.reused (power's specs) and tasks.new, in config order."""
    main = cfg
    pcfg, scfg = contexts(cfg)
    n, s_cfg, shapes = int(main["n_qubits"]), scfg["structure"], pcfg["null_curved_shapes"]
    specs = {}
    for t in main["tasks"]["reused"]:
        if t not in pcfg["freq_check"]["tasks"]:
            raise ValueError(f"tasks.reused: {t} is not a task of {main['power_config']} freq_check.tasks")
        specs[t] = curved_spec(t, "freq", pcfg["freq_check"]["tasks"][t], n, s_cfg, shapes)
    for t, d in main["tasks"]["new"].items():
        specs[t] = new_spec(t, d, n, s_cfg, shapes, specs)
    return specs


def true_groups(specs: dict, task: str) -> list:
    return [list(g) for g in specs[task]["groups"]]


# ----------------------------------------------------------------------------- scores

def uses_power_shapes(spec: dict) -> bool:
    return all(sh in SHAPES for sh in spec["additive_shapes"]) and all(sh in SHAPES for f in spec["factors"] for sh in f)


def curved_parts(spec: dict, x: np.ndarray) -> tuple:
    """(A, I, Z): src.power.tasks.curved_parts itself when every shape is a power shape, else the same formula
    with the extra shapes."""
    if uses_power_shapes(spec):
        return power_curved_parts(spec, x)
    x = np.asarray(x, dtype=float)
    N = len(x)
    if spec["additive"]:
        G = np.column_stack([ext_standardized(sh, x[:, i]) for i, sh in zip(spec["additive"], spec["additive_shapes"])])
        a = np.asarray(spec["weights"], dtype=float)
        A = G @ a / math.sqrt(float(np.sum(a ** 2)))
    else:
        A = np.zeros(N)
    Z = (np.column_stack([ext_standardized_product(f, x[:, g]) for g, f in zip(spec["groups"], spec["factors"])])
         if spec["groups"] else np.zeros((N, 0)))
    I = Z.sum(axis=1) / math.sqrt(Z.shape[1]) if Z.shape[1] else np.zeros(N)
    return A, I, Z


def score_fn(cfg: dict, spec: dict):
    share = float(cfg["tasks"]["share"])

    def score(x):
        A, I, _ = curved_parts(spec, x)
        return math.sqrt(1.0 - share) * A + math.sqrt(share) * I     # the power study's freq_score, same operations

    return score


class OutclassDesign:
    """The score-design interface src.data.draw_labeled / compute_reference use: task name -> score."""

    name = "outclass"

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

def reference_signature(cfg: dict, specs: dict) -> dict:
    main = cfg
    return {"specs": specs, "share": float(main["tasks"]["share"]), "n": int(main["n_qubits"]),
            "data": {k: main["data"][k] for k in REF_KEYS}}


def compute_outclass_reference(cfg: dict, specs: dict) -> dict:
    main = cfg
    tasks = list(specs)
    design = OutclassDesign(int(main["n_qubits"]), {t: score_fn(cfg, specs[t]) for t in tasks})
    mini = {"n_qubits": int(main["n_qubits"]), "data": dict({k: main["data"][k] for k in REF_KEYS}, tasks=tasks)}
    return compute_reference(mini, design)


def ensure_reference(cfg: dict, specs: dict) -> dict:
    """{task: {tau, margin, ...}} from results/outclass_main/reference.json, computed and stored once."""
    d = study_path(main_results_dir(cfg))
    d.mkdir(parents=True, exist_ok=True)
    path = d / "reference.json"
    sig = reference_signature(cfg, specs)
    if path.exists():
        stored = read_json(path)
        if stored.get("signature_hash") == canonical_hash(sig):
            return stored["entries"]
        raise RuntimeError(f"{rel(path)} was made with other task or data settings; move it aside to recompute")
    print("  reference sample: tau and margin of every task (one pass)", flush=True)
    entries = compute_outclass_reference(cfg, specs)
    write_json(path, {"signature": sig, "signature_hash": canonical_hash(sig), "entries": entries})
    return entries


# ----------------------------------------------------------------------------- data

def split_sizes(cfg: dict) -> dict:
    d = cfg["data"]
    return {"train": int(d["n_train"]), "val": int(d["n_val"]), "test": int(d["n_test"])}


def draw_split(cfg: dict, specs: dict, ref: dict, task: str, seed: int, split: str, n: int | None = None) -> tuple:
    """(X, y) of one split: src.data.draw_labeled on the task's score, the stream src.data.split_rng."""
    main = cfg
    d = main["data"]
    design = OutclassDesign(int(main["n_qubits"]), {task: score_fn(cfg, specs[task])})
    size = split_sizes(cfg)[split] if n is None else int(n)
    return draw_labeled(design, task, {task: ref[task]}, size, split_rng(main, task, seed, split), int(d["draw_chunk"]),
                        bool(d["exact_class_balance"]))


def task_splits(cfg: dict, specs: dict, ref: dict, task: str, seed: int) -> dict:
    return {s: draw_split(cfg, specs, ref, task, seed, s) for s in SPLITS3}


def splits_hash(splits: dict) -> str:
    return array_hash(*[a for s in SPLITS3 for a in splits[s]])
