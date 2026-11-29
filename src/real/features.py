"""Splits and the 8-feature angles of every (task, seed), stored once in data_real/features/.

Sizes per class (config split): per_class (1500 / 250 / 500, i.e. 3000 / 500 / 1000 in total, the synthetic
study's sizes) when the usable pool per class allows it; otherwise the earlier experiment's 6:1:2 rule on
the usable pool per class (unit = pool // 9; train 6 units, val 1, test 2). The usable pool per class is the
number of groups that contain that class (each split takes at most one row per (group, class)).

Split draw per (task, seed), exactly balanced and group-disjoint: the groups are shuffled with
default_rng([split.split_seed_base, seed, crc32(task)]); in that order each group goes whole to the first
split (train, then val, then test) that still needs every class the group holds; groups that fit nowhere
are unused. For tasks without groups every row is its own group, so this is a per-class random draw.

Pipeline (the earlier experiment's pca_angle variant, src/qnlp_c1/compress.py there, with k = 8), fitted on
the training rows of the (task, seed) only:
  StandardScaler -> PCA(8, svd_solver="full") -> MinMaxScaler(feature_range = [0, pi], clip = True)
so the training angles span exactly [0, pi] per component and validation / test angles outside the training
range are clipped. Inputs are cast to float64 first (the earlier experiment kept float32).

Feature file data_real/features/{task}__seed{seed}.npz: X_/y_/rows_ train, val, test (rows = indices into the
stored embedding matrix), the fitted parameters (scaler mean and scale, PCA mean, components, explained
variance ratios, angle min and max) and a JSON meta record. Its content hash (feature_hash: X, y and row
indices of every split) is recorded by the classical step and frozen by the lock; the detector, every
classical model and every circuit read these files, so they all see exactly the same angles.
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..data import task_code
from .config import assert_eight, features_dir

SPLITS = ("train", "val", "test")
HASHED = tuple(f"{k}_{s}" for s in SPLITS for k in ("X", "y", "rows"))
CLIP_EPS = 1e-9          # a value counts as clipped only if it lies beyond [0, pi] by more than this


def class_sizes(cfg: dict, src: dict) -> tuple:
    """(per-class sizes, usable pool per class, rule)."""
    labels, groups = src["labels"], src["groups"]
    usable = min(len(np.unique(groups[labels == c])) for c in (0, 1))
    full = {s: int(cfg["split"]["per_class"][s]) for s in SPLITS}
    if usable >= sum(full.values()):
        return full, int(usable), "full"
    ratio = [int(v) for v in cfg["split"]["fallback_ratio"]]
    unit = usable // sum(ratio)
    if unit < 1:
        raise ValueError(f"{src['task']}: usable pool {usable} per class is too small")
    return {s: unit * r for s, r in zip(SPLITS, ratio)}, int(usable), "6:1:2"


def draw_split(cfg: dict, task: str, labels: np.ndarray, groups: np.ndarray, seed: int, sizes: dict) -> dict:
    """{split: row indices}, exactly balanced, whole groups per split, at most one row per (group, class)."""
    rng = np.random.default_rng([int(cfg["split"]["split_seed_base"]), int(seed), task_code(task)])
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [[] for _ in range(len(uniq))]
    for i, g in enumerate(inv.tolist()):
        members[g].append(i)
    need = {s: {0: int(sizes[s]), 1: int(sizes[s])} for s in SPLITS}
    chosen = {s: [] for s in SPLITS}
    left = sum(v for s in SPLITS for v in need[s].values())
    for gi in rng.permutation(len(uniq)).tolist():
        take = {}
        for r in members[gi]:
            take.setdefault(int(labels[r]), r)          # at most one row per (group, class): the first one
        for s in SPLITS:
            if all(need[s][c] > 0 for c in take):
                for c, r in take.items():
                    chosen[s].append(r)
                    need[s][c] -= 1
                left -= len(take)
                break
        if left == 0:
            break
    if left:
        raise RuntimeError(f"{task} seed {seed}: could not fill the splits ({need})")
    return {s: np.asarray(chosen[s], dtype=np.int64) for s in SPLITS}


def make_pipeline(cfg: dict):
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    p = cfg["pipeline"]
    lo, hi = (float(v) for v in p["angle_range"])
    return Pipeline([("scale", StandardScaler()),
                     ("pca", PCA(n_components=int(p["n_components"]), svd_solver=p["svd_solver"])),
                     ("angle", MinMaxScaler(feature_range=(lo, hi), clip=bool(p["clip"])))])


def fit_transform(cfg: dict, X: dict) -> tuple:
    """(angles per split, fitted pipeline, clipped counts): the pipeline sees the training rows only."""
    pipe = make_pipeline(cfg).fit(X["train"])
    Z = {s: pipe.transform(X[s]) for s in SPLITS}
    lo, hi = (float(v) for v in cfg["pipeline"]["angle_range"])
    pre = {s: pipe[:-1].transform(X[s]) for s in SPLITS}
    mm = pipe.named_steps["angle"]
    clipped = {}
    for s in SPLITS:
        raw = pre[s] * mm.scale_ + mm.min_                  # MinMaxScaler.transform before clipping
        # values beyond the range by more than float rounding (training rows sit at 0 and pi up to ~1e-15)
        clipped[s] = int(np.sum((raw < lo - CLIP_EPS) | (raw > hi + CLIP_EPS)))
    for s in SPLITS:
        assert_eight(Z[s].shape[1], cfg["n_qubits"], f"features ({s})")
        if not (np.all(Z[s] >= lo) and np.all(Z[s] <= hi)):
            raise AssertionError(f"{s}: angles outside [{lo}, {hi}]")
    return Z, pipe, clipped


def build_features(cfg: dict, task: str, seed: int, src: dict) -> tuple:
    """(arrays, meta) of one (task, seed)."""
    import sklearn
    sizes, usable, rule = class_sizes(cfg, src)
    idx = draw_split(cfg, task, src["labels"], src["groups"], seed, sizes)
    X = {s: np.asarray(src["X"][idx[s]], dtype=np.float64) for s in SPLITS}
    Z, pipe, clipped = fit_transform(cfg, X)
    sc, pca, mm = pipe.named_steps["scale"], pipe.named_steps["pca"], pipe.named_steps["angle"]
    arrays = {}
    for s in SPLITS:
        arrays[f"X_{s}"] = Z[s]
        arrays[f"y_{s}"] = src["labels"][idx[s]].astype(np.int64)
        arrays[f"rows_{s}"] = idx[s]
    arrays.update({"scaler_mean": sc.mean_, "scaler_scale": sc.scale_, "pca_mean": pca.mean_,
                   "components": pca.components_, "explained_variance_ratio": pca.explained_variance_ratio_,
                   "angle_min": mm.data_min_, "angle_max": mm.data_max_})
    meta = {"task": task, "seed": int(seed), "sizes_per_class": sizes, "usable_pool_per_class": usable, "size_rule": rule,
            "n": {s: int(len(idx[s])) for s in SPLITS}, "clipped_values": clipped, "embedding_dim": int(src["dim"]),
            "n_components": int(pca.n_components_), "explained_variance_total": float(pca.explained_variance_ratio_.sum()),
            "sklearn": sklearn.__version__, "numpy": np.__version__, "pipeline": cfg["pipeline"],
            "source_files": {k: str(v.name) for k, v in src["files"].items()}}
    meta["feature_hash"] = feature_hash(arrays)
    return arrays, meta


def feature_hash(arrays: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for k in HASHED:
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def feature_path(cfg: dict, task: str, seed: int):
    return features_dir(cfg) / f"{task}__seed{int(seed)}.npz"


def save_features(path, arrays: dict, meta: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    os.replace(tmp, path)


def load_features(cfg: dict, task: str, seed: int, expect_hash: str | None = None) -> tuple:
    """(arrays, meta) from the stored file, checked (hash, 8 columns, angle range, task and seed)."""
    path = feature_path(cfg, task, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found: run  python -m src.real.cli classical  first")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    h = feature_hash(arrays)
    if h != meta.get("feature_hash"):
        raise RuntimeError(f"{path.name}: content hash differs from the one stored in the file (edited?)")
    if expect_hash is not None and h != expect_hash:
        raise RuntimeError(f"{path.name}: content hash {h[:12]} differs from the expected {expect_hash[:12]}")
    if meta["task"] != task or int(meta["seed"]) != int(seed):
        raise RuntimeError(f"{path.name} holds {meta['task']} seed {meta['seed']}")
    lo, hi = (float(v) for v in cfg["pipeline"]["angle_range"])
    for s in SPLITS:
        assert_eight(arrays[f"X_{s}"].shape[1], cfg["n_qubits"], f"{path.name} {s}")
        if arrays[f"X_{s}"].min() < lo or arrays[f"X_{s}"].max() > hi:
            raise RuntimeError(f"{path.name} {s}: angles outside [{lo}, {hi}]")
    return arrays, meta


def splits_of(arrays: dict) -> dict:
    return {s: (arrays[f"X_{s}"], arrays[f"y_{s}"]) for s in SPLITS}


def orthonormality_error(components: np.ndarray) -> float:
    C = np.asarray(components, dtype=float)
    return float(np.max(np.abs(C @ C.T - np.eye(len(C)))))
