"""The entangler ladder and the Qiskit circuit (the source of truth for circuit structure).

Circuit on n qubits, qubit i carries feature i:
  encoding   RY(x_i) on every qubit, once (no re-uploading)
  L layers   RY(theta_{l,i}) then RZ(phi_{l,i}) on every qubit, then the rung's CNOT list in order
  readout    <Z_i> for every qubit (a classical linear head is applied outside the circuit)
Weight order (shared with simulator.py): w[l*2n + i] = theta_{l,i}, w[l*2n + n + i] = phi_{l,i}.
Qiskit is little-endian: qubit i is bit i of a basis index; Z observables are placed by qubit index.

The ladder is cumulative: rung k = rung k-1 + the new pairs of rung k, appended at the end. Both
layers use the same list. Gates are built one by one so the CNOT order is exactly the list.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector


def build_ladder(cfg: dict) -> list:
    """List of CNOT lists [(control, target), ...], one per rung, checked against the spec."""
    n = int(cfg["n_qubits"])
    ladder, current = [], []
    for pairs in cfg["circuit"]["rung_new_pairs"]:
        current = current + [(int(c), int(t)) for c, t in pairs]
        ladder.append(list(current))
    check_ladder(ladder, [int(v) for v in cfg["circuit"]["expected_pair_counts"]], n)
    return ladder


def check_ladder(ladder: list, expected_counts: list, n: int) -> None:
    """Nesting (each rung is the previous one plus pairs appended at the end), uniqueness, counts."""
    if len(ladder) != len(expected_counts):
        raise AssertionError(f"{len(ladder)} rungs defined, {len(expected_counts)} expected")
    for k, edges in enumerate(ladder):
        if len(edges) != expected_counts[k]:
            raise AssertionError(f"rung {k}: {len(edges)} pairs, expected {expected_counts[k]}")
        for c, t in edges:
            if not (0 <= c < n and 0 <= t < n) or c == t:
                raise AssertionError(f"rung {k}: invalid pair ({c}, {t})")
        unordered = {frozenset(e) for e in edges}
        if len(unordered) != len(edges):
            raise AssertionError(f"rung {k}: a qubit pair appears twice")
        if k > 0 and edges[: len(ladder[k - 1])] != ladder[k - 1]:
            raise AssertionError(f"rung {k} does not start with rung {k - 1} (nesting or order broken)")
    if len(ladder[-1]) == n * (n - 1) // 2 and len({frozenset(e) for e in ladder[-1]}) != n * (n - 1) // 2:
        raise AssertionError("the last rung does not cover every qubit pair")


def n_quantum_params(n: int, layers: int) -> int:
    return 2 * n * layers


def build_circuit(n: int, layers: int, edges: list, encode: bool = True) -> tuple:
    """(circuit, x parameters, w parameters). encode=False gives the ansatz alone (capability)."""
    x = ParameterVector("x", n)
    w = ParameterVector("w", n_quantum_params(n, layers))
    qc = QuantumCircuit(n)
    if encode:
        for i in range(n):
            qc.ry(x[i], i)
    for layer in range(layers):
        base = 2 * n * layer
        for i in range(n):
            qc.ry(w[base + i], i)
        for i in range(n):
            qc.rz(w[base + n + i], i)
        for control, target in edges:
            qc.cx(control, target)
    return qc, x, w


def bind(qc: QuantumCircuit, x_params, w_params, x, w) -> QuantumCircuit:
    x, w = np.asarray(x, dtype=float).ravel(), np.asarray(w, dtype=float).ravel()
    if len(x) != len(x_params) or len(w) != len(w_params):
        raise ValueError(f"expected {len(x_params)} features and {len(w_params)} weights, got {len(x)} and {len(w)}")
    present = set(qc.parameters)
    values = {p: float(v) for p, v in zip(x_params, x) if p in present}
    values.update({p: float(v) for p, v in zip(w_params, w) if p in present})
    return qc.assign_parameters(values)


def statevector(qc, x_params, w_params, x, w) -> np.ndarray:
    return np.asarray(Statevector(bind(qc, x_params, w_params, x, w)).data)


def z_observables(n: int) -> list:
    return [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=n) for i in range(n)]


def z_expectations(qc, x_params, w_params, x, w) -> np.ndarray:
    """<Z_i> for every qubit i, exactly, with Qiskit's Statevector."""
    state = Statevector(bind(qc, x_params, w_params, x, w))
    return np.array([float(np.real(state.expectation_value(op))) for op in z_observables(qc.num_qubits)])
