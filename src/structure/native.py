"""Native columns: the functions a single RY encoding can produce per feature, and their products.

c_i = cos(x_i), s_i = sin(x_i) - 2/pi (mean 0 under U[0, pi]). A group's block is every product of one
of {c, s} per member (2^|g| columns). Order 1 = the additive block [c_0..c_{n-1}, s_0..s_{n-1}] (2n
columns); order <= k adds the blocks of every subset of size 2..k (8 features: 16, 128 and 576 columns
for k = 1, 2, 3).
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def native_parts(x: np.ndarray) -> tuple:
    x = np.asarray(x, dtype=float)
    return np.cos(x), np.sin(x) - 2.0 / math.pi


def group_block(C: np.ndarray, S: np.ndarray, group) -> np.ndarray:
    cols = []
    for choice in itertools.product((0, 1), repeat=len(group)):
        col = np.ones(len(C))
        for i, ch in zip(group, choice):
            col = col * (C[:, i] if ch == 0 else S[:, i])
        cols.append(col)
    return np.column_stack(cols)


def additive_block(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.hstack([C, S])


def order_matrix(x: np.ndarray, max_order: int) -> np.ndarray:
    C, S = native_parts(x)
    n = C.shape[1]
    blocks = [additive_block(C, S)]
    for k in range(2, int(max_order) + 1):
        blocks += [group_block(C, S, g) for g in itertools.combinations(range(n), k)]
    return np.hstack(blocks)


def n_columns(n: int, max_order: int) -> int:
    return sum(math.comb(n, k) * 2 ** k for k in range(1, int(max_order) + 1))
