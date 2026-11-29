"""Native logistic models with frequencies 1..k per feature (frequency headroom), and the HGB reference.

Columns of feature i at k: cos(j x_i) and sin(j x_i) for j = 1..k, each centred on its training mean
(2k columns per feature; val and test use the training means). Additive block: every feature's columns
(2k n columns). A group's block: every product of one column per member ((2k)^|g| columns), constant
excluded and no lower-order products, as src.structure.native.group_block does at k = 1. Logistic
regression (L2), C chosen on the validation split (the first maximum in ascending C), test accuracy
reported.

Frequency headroom of a group setting = max(acc(k = 2), acc(k = 3)) - acc(k = 1), in accuracy points,
test accuracies of the same group setting. Used by the frequency check (src.power.freqcheck) and by the
real tasks (src.real.classical).
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

PTS = 100.0


class FrequencyBasis:
    """Centred cos(j x), sin(j x) columns, j = 1..k, per feature; fitted (means) on the training rows only."""

    def __init__(self, k: int):
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = int(k)
        self.mean_ = None

    def raw(self, X: np.ndarray) -> np.ndarray:
        """[N, n, 2k]: for each feature cos(1x), sin(1x), cos(2x), sin(2x), ..."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be [N, n], got {X.shape}")
        cols = []
        for j in range(1, self.k + 1):
            cols += [np.cos(j * X), np.sin(j * X)]
        return np.stack(cols, axis=2)

    def fit(self, X: np.ndarray) -> "FrequencyBasis":
        self.mean_ = self.raw(X).mean(axis=0)
        return self

    def columns(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("fit the basis on the training rows first")
        R = self.raw(X)
        if R.shape[1:] != self.mean_.shape:
            raise ValueError(f"X has {R.shape[1]} features, the basis was fitted on {self.mean_.shape[0]}")
        return R - self.mean_

    def matrix(self, X: np.ndarray, groups) -> np.ndarray:
        F = self.columns(X)
        blocks = [F.reshape(len(F), -1)]
        blocks += [group_product(F, g) for g in groups]
        return np.hstack(blocks)


def group_product(F: np.ndarray, group) -> np.ndarray:
    """Every product of one column per member: [N, (2k)^|g|]."""
    group = [int(i) for i in group]
    cols = []
    for choice in itertools.product(range(F.shape[2]), repeat=len(group)):
        col = np.ones(len(F))
        for i, c in zip(group, choice):
            col = col * F[:, i, c]
        cols.append(col)
    return np.column_stack(cols)


def n_columns(n: int, k: int, groups) -> int:
    return 2 * int(k) * int(n) + sum((2 * int(k)) ** len(g) for g in groups)


def _fit_lr(M, y, C, solver, max_iter):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LogisticRegression(C=float(C), solver=solver, max_iter=int(max_iter)).fit(M, y)
    return m, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def native_models(splits: dict, settings: dict, ks, Cs, solver: str, max_iter: int) -> dict:
    """{f"k{k}": {setting: {C, val_acc, test_acc, train_acc, n_columns, grid_val, convergence_warnings}}}.

    splits: {split: (X, y)}; settings: {name: groups}."""
    t0 = time.perf_counter()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    n = Xtr.shape[1]
    out = {}
    for k in [int(v) for v in ks]:
        basis = FrequencyBasis(k).fit(Xtr)
        out[f"k{k}"] = {}
        for name, groups in settings.items():
            M = {s: basis.matrix(X, groups) for s, X in (("train", Xtr), ("val", Xva), ("test", Xte))}
            assert M["train"].shape[1] == n_columns(n, k, groups), (M["train"].shape, n, k, groups)
            best, grid, n_warn = None, [], 0
            for C in sorted(float(v) for v in Cs):
                m, w = _fit_lr(M["train"], ytr, C, solver, max_iter)
                n_warn += w
                v = float(m.score(M["val"], yva))
                grid.append({"C": C, "val_acc": v})
                if best is None or v > best[0]:
                    best = (v, C, m)
            v, C, m = best
            out[f"k{k}"][name] = {"C": C, "val_acc": v, "test_acc": float(m.score(M["test"], yte)),
                                  "train_acc": float(m.score(M["train"], ytr)), "n_columns": int(M["train"].shape[1]),
                                  "groups": [list(g) for g in groups], "grid_val": grid, "convergence_warnings": n_warn}
    out["seconds"] = time.perf_counter() - t0
    return out


def headroom_points(native: dict, setting: str, ks=(1, 2, 3)) -> float:
    """max(acc(k), k > 1) - acc(k = 1) for one group setting, accuracy points."""
    ks = sorted(int(k) for k in ks)
    base = native[f"k{ks[0]}"][setting]["test_acc"]
    return (max(native[f"k{k}"][setting]["test_acc"] for k in ks[1:]) - base) * PTS


def hgb_select(splits: dict, hcfg: dict) -> dict:
    """HistGradientBoosting on the raw features; learning rate x max_leaf_nodes chosen on the validation split
    (first maximum in grid order), as in src.structure.detector.order_profile."""
    t0 = time.perf_counter()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
    best, grid = None, []
    for lr_ in [float(v) for v in hcfg["learning_rate"]]:
        for leaves in [int(v) for v in hcfg["max_leaf_nodes"]]:
            m = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=int(hcfg["max_iter"]),
                                               early_stopping=False, random_state=int(hcfg["random_state"])).fit(Xtr, ytr)
            v = float(m.score(Xva, yva))
            grid.append({"learning_rate": lr_, "max_leaf_nodes": leaves, "val_acc": v})
            if best is None or v > best[0]:
                best = (v, {"learning_rate": lr_, "max_leaf_nodes": leaves}, m)
    v, params, m = best
    return {"params": params, "val_acc": v, "test_acc": float(m.score(Xte, yte)), "train_acc": float(m.score(Xtr, ytr)),
            "grid_val": grid, "seconds": time.perf_counter() - t0}


def detection_summary(det: dict, max_steps: int) -> dict:
    """The parts of a src.structure.detector.detect result that the tables use."""
    rejected = [s for s in det["steps"] if "candidate" in s and not s["accepted"]]
    best_rej = None
    if rejected:
        s = rejected[-1]
        best_rej = {"candidate": s["candidate"], "mean_improvement": s["mean_improvement"], "se": s["se"],
                    "threshold": s["threshold"]}
    if rejected:
        stopped = "rejection"
    elif len(det["accepted"]) >= int(max_steps):
        stopped = "max_steps"
    else:
        stopped = det["steps"][-1].get("stopped", "unknown") if det["steps"] else "unknown"
    return {"detected_groups": det["detected_groups"], "accepted": det["accepted"], "n_accepted": len(det["accepted"]),
            "best_rejected": best_rej, "stopped": stopped, "initial_cv_logloss": det["initial_cv_logloss"],
            "final_cv_logloss": det["final_cv_logloss"], "convergence_warnings": det["convergence_warnings"],
            "detector_seconds": det["detector_seconds"]}
