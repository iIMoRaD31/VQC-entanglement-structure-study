"""Entangling capability (Meyer-Wallach) of every rung, and the proposed ladder.

Q(psi) = 2 * (1 - (1/n) * sum_k Tr(rho_k^2)), rho_k the reduced state of qubit k. Q = 0 for a product
state and 1 for Bell/GHZ states. The capability of a rung is the mean of Q over random parameter sets
(every angle uniform in [0, 2pi)) of the ansatz alone: no encoding, start from |0...0>, L layers.
States come from Qiskit's Statevector. The same parameter draws are used for every rung.
"""
from __future__ import annotations

import math

import numpy as np
from qiskit.quantum_info import Statevector, partial_trace

from .circuits import build_circuit, n_quantum_params
from .common import stage_dir, write_csv, write_json


def qubit_purities(state: np.ndarray, n: int) -> np.ndarray:
    """Tr(rho_k^2) for every qubit k (little-endian: qubit k is bit k of the index)."""
    psi = np.asarray(state, dtype=complex).reshape([2] * n)     # axis a = bit n-1-a
    out = np.empty(n)
    for k in range(n):
        m = np.moveaxis(psi, n - 1 - k, 0).reshape(2, -1)
        rho = m @ m.conj().T
        out[k] = float(np.real(np.sum(np.abs(rho) ** 2)))
    return out


def meyer_wallach(state: np.ndarray) -> float:
    state = np.asarray(state, dtype=complex).ravel()
    n = int(round(math.log2(state.size)))
    if 2 ** n != state.size:
        raise ValueError(f"state length {state.size} is not a power of 2")
    if abs(np.vdot(state, state) - 1) > 1e-9:
        raise ValueError("state is not normalized")
    q = 2.0 * (1.0 - float(np.mean(qubit_purities(state, n))))
    return 0.0 if abs(q) < 1e-12 else min(max(q, 0.0), 1.0)


def meyer_wallach_qiskit(state: np.ndarray) -> float:
    """Independent implementation with Qiskit's partial trace (used by the selfcheck)."""
    sv = Statevector(np.asarray(state, dtype=complex))
    n = sv.num_qubits
    purities = [float(np.real(partial_trace(sv, [j for j in range(n) if j != k]).purity())) for k in range(n)]
    return 2.0 * (1.0 - float(np.mean(purities)))


def rung_capabilities(cfg: dict, ladder: list) -> list:
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    c = cfg["capability"]
    rng = np.random.default_rng(int(c["seed"]))
    draws = rng.uniform(0.0, 2.0 * math.pi, (int(c["n_samples"]), n_quantum_params(n, layers)))
    rows = []
    for k, edges in enumerate(ladder):
        qc, _, w = build_circuit(n, layers, edges, encode=False)
        values = np.array([meyer_wallach(Statevector(qc.assign_parameters(dict(zip(w, map(float, d))))).data)
                           for d in draws])
        rows.append({"rung": k, "n_pairs": len(edges), "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                     "sem": float(values.std(ddof=1) / math.sqrt(len(values))), "min": float(values.min()),
                     "max": float(values.max())})
        print(f"  rung {k:2d}  pairs {len(edges):2d}  Q mean {rows[-1]['mean']:.4f}  SD {rows[-1]['sd']:.4f}", flush=True)
    return rows


def propose_ladder(rows: list, min_step: float) -> tuple:
    """Keep rung 0 and every rung whose mean Q exceeds the last kept rung's by >= min_step.

    Returns (kept rung indices, non-monotone steps [(rung, mean, previous rung's mean)])."""
    kept = [rows[0]["rung"]]
    last = rows[0]["mean"]
    for r in rows[1:]:
        if r["mean"] - last >= min_step:
            kept.append(r["rung"])
            last = r["mean"]
    non_monotone = [(rows[i]["rung"], rows[i]["mean"], rows[i - 1]["mean"])
                    for i in range(1, len(rows)) if rows[i]["mean"] < rows[i - 1]["mean"]]
    return kept, non_monotone


def run_capability(cfg: dict, ladder: list) -> dict:
    print(f"Meyer-Wallach capability, {cfg['capability']['n_samples']} parameter sets per rung, "
          f"L = {cfg['circuit']['layers']}:", flush=True)
    rows = rung_capabilities(cfg, ladder)
    kept, non_mono = propose_ladder(rows, float(cfg["capability"]["min_step"]))
    out = {"rungs": rows, "proposed_ladder": kept, "non_monotone_steps": non_mono,
           "n_samples": int(cfg["capability"]["n_samples"]), "seed": int(cfg["capability"]["seed"]),
           "layers": int(cfg["circuit"]["layers"]), "min_step": float(cfg["capability"]["min_step"])}
    d = stage_dir(cfg)
    write_json(d / "capability.json", out)
    write_csv(d / "capability.csv", ["rung", "n_pairs", "mean", "sd", "sem", "min", "max"],
              [[r["rung"], r["n_pairs"], r["mean"], r["sd"], r["sem"], r["min"], r["max"]] for r in rows])
    print(f"proposed ladder (step >= {cfg['capability']['min_step']}): {kept}")
    print("non-monotone steps: " + (", ".join(f"rung {k} ({m:.4f} < {p:.4f})" for k, m, p in non_mono) or "none"))
    return out
