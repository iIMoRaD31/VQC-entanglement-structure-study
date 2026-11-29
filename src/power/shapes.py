"""One-dimensional shapes on [0, pi], their exact moments under x ~ U[0, pi], and standardized versions.

The moments are integrals over [0, pi] divided by pi (scipy.integrate.quad, tight tolerances), computed
once per shape. A standardized shape g = (f - m1) / sqrt(m2 - m1^2) has mean 0 and variance 1 under
U[0, pi]. A product of shapes of independent features has mean prod m1 and second moment prod m2, so
a group's product is standardized the same way.

Names (h = x - pi/2):
  x2 = x^2, cos2x = cos 2x, h2 = (x - pi/2)^2, exp_half = exp(x/2), x = x, cos3 = cos^3 x,
  abs_h = |x - pi/2|, x_plus_h2 = x + 0.25 (x - pi/2)^2, h = x - pi/2.
"""
from __future__ import annotations

import functools
import math

import numpy as np

HALF_PI = math.pi / 2.0

SHAPES = {
    "x2": lambda x: x ** 2,
    "cos2x": lambda x: np.cos(2.0 * x),
    "h2": lambda x: (x - HALF_PI) ** 2,
    "exp_half": lambda x: np.exp(x / 2.0),
    "x": lambda x: x * 1.0,
    "cos3": lambda x: np.cos(x) ** 3,
    "abs_h": lambda x: np.abs(x - HALF_PI),
    "x_plus_h2": lambda x: x + 0.25 * (x - HALF_PI) ** 2,
    "h": lambda x: x - HALF_PI,
}
TEXT = {"x2": "x^2", "cos2x": "cos 2x", "h2": "(x - pi/2)^2", "exp_half": "exp(x/2)", "x": "x", "cos3": "cos^3 x",
        "abs_h": "|x - pi/2|", "x_plus_h2": "x + 0.25 (x - pi/2)^2", "h": "x - pi/2"}
KINKS = {"abs_h": [HALF_PI]}


def check_shape(name: str) -> None:
    if name not in SHAPES:
        raise ValueError(f"unknown shape {name!r}; known: {sorted(SHAPES)}")


@functools.lru_cache(maxsize=None)
def moments(name: str) -> tuple:
    """(E f, E f^2) under x ~ U[0, pi]."""
    from scipy import integrate
    check_shape(name)
    f = SHAPES[name]
    kw = {"epsabs": 1e-13, "epsrel": 1e-12, "limit": 200}
    if name in KINKS:
        kw["points"] = KINKS[name]
    m1 = integrate.quad(lambda t: float(f(t)), 0.0, math.pi, **kw)[0] / math.pi
    m2 = integrate.quad(lambda t: float(f(t)) ** 2, 0.0, math.pi, **kw)[0] / math.pi
    if not m2 - m1 ** 2 > 1e-12:
        raise ValueError(f"shape {name} has (numerically) zero variance on [0, pi]")
    return m1, m2


def standardized(name: str, x: np.ndarray) -> np.ndarray:
    m1, m2 = moments(name)
    return (SHAPES[name](np.asarray(x, dtype=float)) - m1) / math.sqrt(m2 - m1 ** 2)


def product_moments(names) -> tuple:
    """(mean, variance) of prod_j f_j(x_j) for independent x_j ~ U[0, pi]."""
    mean, second = 1.0, 1.0
    for nm in names:
        m1, m2 = moments(nm)
        mean, second = mean * m1, second * m2
    return mean, second - mean ** 2


def standardized_product(names, cols: np.ndarray) -> np.ndarray:
    """cols: [N, len(names)], column j holds the feature that carries names[j]."""
    cols = np.asarray(cols, dtype=float)
    if cols.ndim != 2 or cols.shape[1] != len(names):
        raise ValueError(f"expected [N, {len(names)}] columns, got {cols.shape}")
    raw = np.ones(len(cols))
    for j, nm in enumerate(names):
        raw = raw * SHAPES[nm](cols[:, j])
    mean, var = product_moments(names)
    return (raw - mean) / math.sqrt(var)
