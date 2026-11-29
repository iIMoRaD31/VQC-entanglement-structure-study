"""Synthetic tasks: score designs, labels, margin and data splits.

A score design maps x in [0, pi]^n to a real score s. Labels are y = 1[s > tau], with tau the median
of s on a large reference sample; points with |s - tau| < m are dropped (m = a quantile of |s - tau|
on the same reference sample). The rest of the code only uses the design interface
(task_names, order, predicted_rung, components, score), so another design can be added to DESIGNS
without touching anything else.

Design "disjoint" (the only one in this study), with weights a (|a_i| ~ U[lo, hi], random signs):
  int_r, r = 1..n:  s = P_r + A_r
      P_r = 2^(r/2) * prod_{i<r} cos(x_i)                       (mean 0, variance 1)
      A_r = sum_{i>=r} a_i cos(x_i) / sqrt(sum_{i>=r} a_i^2 / 2)  (mean 0, variance 1; A_n = 0)
  add_curved: s = sum_i a_i (sin(x_i) - 2/pi) / sqrt((1/2 - 4/pi^2) * sum_i a_i^2)
Under x_i ~ U[0, pi]: E[cos x] = 0, E[cos^2 x] = 1/2, E[sin x] = 2/pi, Var[sin x] = 1/2 - 4/pi^2.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from .common import read_json, stage_dir, write_json

SPLITS = ("train", "val", "test")
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def weight_vector(cfg: dict) -> np.ndarray:
    """The fixed weight vector a, shared by every task and seed."""
    d, n = cfg["data"], int(cfg["n_qubits"])
    lo, hi = (float(v) for v in d["weight_abs_range"])
    rng = np.random.default_rng(int(d["weights_seed"]))
    magnitudes = rng.uniform(lo, hi, n)
    signs = rng.choice(np.array([-1.0, 1.0]), n)
    a = magnitudes * signs
    assert a.shape == (n,) and np.all(np.abs(a) >= lo) and np.all(np.abs(a) <= hi)
    return a


def task_code(task: str) -> int:
    """A stable integer per task name (seeds do not depend on the order of tasks in a config)."""
    return zlib.crc32(task.encode("utf-8"))


# ----------------------------------------------------------------------------- score designs

class DisjointDesign:
    """Interaction part on features 0..r-1, additive part on features r..n-1 (disjoint supports)."""

    name = "disjoint"

    def __init__(self, weights: np.ndarray, n: int):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (n,):
            raise ValueError(f"weights must have shape ({n},), got {weights.shape}")
        self.a, self.n = weights, n

    def task_names(self) -> list:
        return [f"int_{r}" for r in range(1, self.n + 1)] + ["add_curved"]

    def order(self, task: str):
        """Interaction order r of int_r; None for add_curved (additive, no interaction)."""
        if task.startswith("int_"):
            r = int(task.split("_")[1])
            if not 1 <= r <= self.n:
                raise ValueError(f"{task}: r must be in 1..{self.n}")
            return r
        if task == "add_curved":
            return None
        raise ValueError(f"unknown task {task!r} for design {self.name}")

    def predicted_rung(self, task: str) -> int:
        """Hypothesis: int_r needs rung r-1 (rung 0 for int_1); add_curved needs rung 0."""
        r = self.order(task)
        return 0 if r is None else r - 1

    def components(self, task: str, x: np.ndarray) -> tuple:
        """(P, A): the interaction part and the additive part, each of shape [N]."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n:
            raise ValueError(f"x must have shape [N, {self.n}], got {x.shape}")
        if task == "add_curved":
            a = self.a
            scale = math.sqrt((0.5 - 4.0 / math.pi ** 2) * float(np.sum(a ** 2)))
            return np.zeros(len(x)), (np.sin(x) - 2.0 / math.pi) @ a / scale
        r = self.order(task)
        c = np.cos(x)
        P = 2.0 ** (r / 2.0) * np.prod(c[:, :r], axis=1)
        if r < self.n:
            w = self.a[r:]
            A = c[:, r:] @ w / math.sqrt(float(np.sum(w ** 2)) / 2.0)
        else:
            A = np.zeros(len(x))
        return P, A

    def score(self, task: str, x: np.ndarray) -> np.ndarray:
        P, A = self.components(task, x)
        return P + A


DESIGNS = {"disjoint": DisjointDesign}


def make_design(cfg: dict):
    name = cfg["data"]["design"]
    if name not in DESIGNS:
        raise ValueError(f"unknown score design {name!r}; available: {sorted(DESIGNS)}")
    design = DESIGNS[name](weight_vector(cfg), int(cfg["n_qubits"]))
    unknown = [t for t in cfg["data"]["tasks"] if t not in design.task_names()]
    if unknown:
        raise ValueError(f"tasks {unknown} are not defined by design {name!r}")
    return design


# ----------------------------------------------------------------------------- reference: tau and margin

def reference_signature(cfg: dict) -> dict:
    d = cfg["data"]
    return {"design": d["design"], "weights": weight_vector(cfg).tolist(), "reference_seed": int(d["reference_seed"]),
            "reference_size": int(d["reference_size"]), "margin_quantile": float(d["margin_quantile"]),
            "tasks": list(d["tasks"]), "n_qubits": int(cfg["n_qubits"])}


def compute_reference(cfg: dict, design) -> dict:
    """tau (median of s) and margin m (quantile of |s - tau|) per task, from one fixed reference sample."""
    d, n = cfg["data"], int(cfg["n_qubits"])
    size, chunk, q = int(d["reference_size"]), int(d["reference_chunk"]), float(d["margin_quantile"])
    if not 0.0 <= q < 1.0:
        raise ValueError(f"margin_quantile must be in [0, 1), got {q}")
    rng = np.random.default_rng(int(d["reference_seed"]))
    scores = {t: np.empty(size) for t in d["tasks"]}
    for start in range(0, size, chunk):
        m = min(chunk, size - start)
        x = rng.uniform(0.0, math.pi, (m, n))
        for t in d["tasks"]:
            scores[t][start:start + m] = design.score(t, x)
    out = {}
    for t, s in scores.items():
        tau = float(np.median(s))
        dev = np.abs(s - tau)
        margin = float(np.quantile(dev, q)) if q > 0 else 0.0
        kept = dev >= margin
        out[t] = {"tau": tau, "margin": margin, "kept_fraction": float(kept.mean()),
                  "positive_fraction_after_margin": float((s[kept] > tau).mean()),
                  "score_mean": float(s.mean()), "score_sd": float(s.std())}
    return out


def ensure_reference(cfg: dict, design) -> dict:
    """Load results/<stage>/reference.json, or compute and store it (also stores the weight vector)."""
    path = stage_dir(cfg) / "reference.json"
    sig = reference_signature(cfg)
    if path.exists():
        stored = read_json(path)
        if stored.get("signature") == sig:
            return stored["tasks"]
        raise RuntimeError(f"{path.name} was made with other data settings; move it aside to recompute")
    tasks = compute_reference(cfg, design)
    write_json(path, {"signature": sig, "tasks": tasks})
    write_json(stage_dir(cfg) / "weights.json", {"weights": sig["weights"], "weights_seed": cfg["data"]["weights_seed"]})
    return tasks


# ----------------------------------------------------------------------------- sampling

def draw_labeled(design, task: str, ref: dict, n: int, rng: np.random.Generator, chunk: int,
                 exact_balance: bool, max_chunks: int = 100000) -> tuple:
    """n labeled points outside the margin. With exact_balance, exactly n/2 per class."""
    tau, margin = float(ref[task]["tau"]), float(ref[task]["margin"])
    if exact_balance and n % 2:
        raise ValueError(f"exact class balance needs an even count, got {n}")
    need = {0: n // 2, 1: n // 2} if exact_balance else None
    xs, ys, have = [], [], {0: 0, 1: 0}
    total = 0
    for _ in range(max_chunks):
        x = rng.uniform(0.0, math.pi, (chunk, design.n))
        s = design.score(task, x)
        keep = np.abs(s - tau) >= margin
        x, y = x[keep], (s[keep] > tau).astype(np.int64)
        if exact_balance:
            for c in (0, 1):
                take = x[y == c][: need[c] - have[c]]
                if len(take):
                    xs.append(take)
                    ys.append(np.full(len(take), c, dtype=np.int64))
                    have[c] += len(take)
            if have[0] == need[0] and have[1] == need[1]:
                break
        else:
            take = n - total
            xs.append(x[:take])
            ys.append(y[:take])
            total += len(x[:take])
            if total == n:
                break
    else:
        raise RuntimeError(f"{task}: could not draw {n} points in {max_chunks} chunks")
    X, Y = np.concatenate(xs), np.concatenate(ys)
    order = rng.permutation(len(X))   # interleave the classes deterministically
    X, Y = X[order], Y[order]
    assert X.shape == (n, design.n) and Y.shape == (n,)
    assert X.min() >= 0.0 and X.max() <= math.pi
    if exact_balance:
        assert int(Y.sum()) == n // 2
    return X, Y


def split_rng(cfg: dict, task: str, seed: int, split: str) -> np.random.Generator:
    """Independent stream per (seed, task, split): val/test do not change when n_train changes."""
    return np.random.default_rng([int(cfg["data"]["split_seed_base"]), int(seed), task_code(task), SPLIT_CODE[split]])


def make_split(cfg: dict, design, ref: dict, task: str, seed: int, n_train: int | None = None) -> dict:
    """{split: (X, y)} for one (task, seed); identical for the VQC and every classical model."""
    d = cfg["data"]
    sizes = {"train": int(n_train if n_train is not None else d["n_train"]), "val": int(d["n_val"]),
             "test": int(d["n_test"])}
    out = {}
    for split in SPLITS:
        out[split] = draw_labeled(design, task, ref, sizes[split], split_rng(cfg, task, seed, split),
                                  int(d["draw_chunk"]), bool(d["exact_class_balance"]))
    return out


def ceiling_draw(cfg: dict, design, ref: dict, task: str, part: int) -> tuple:
    """One of the two large draws used for the additive ceiling (part 0 = fit, part 1 = evaluate)."""
    c, d = cfg["classical"], cfg["data"]
    rng = np.random.default_rng([int(c["ceiling_seed"]), task_code(task), int(part)])
    return draw_labeled(design, task, ref, int(c["ceiling_size"]), rng, int(d["draw_chunk"]),
                        bool(d["exact_class_balance"]))
