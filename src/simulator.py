"""Differentiable PyTorch statevector simulator that mirrors circuits.build_circuit exactly.

It is trusted only because the selfcheck compares it with Qiskit's Statevector (tolerance in config)
on random circuits for every rung.

State layout: [batch, 2**n], complex128, basis index in Qiskit's little-endian order (qubit q is
bit q of the index). Encoding: the product state of RY(x_i)|0> written out directly. Each rotation
layer is one 2**n x 2**n matrix, the Kronecker product kron(u_{n-1}, ..., u_0) of the per-qubit
unitaries u_q = RZ(phi_q) RY(theta_q) (qubit 0 is the least significant factor). Each entangler list
is one fixed permutation of the basis amplitudes, because CNOTs only permute basis states.
"""
from __future__ import annotations

import torch
from torch import nn

CDTYPE = torch.complex128
RDTYPE = torch.float64


def ry_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RY(a) = [[cos a/2, -sin a/2], [sin a/2, cos a/2]]; angle [...] -> [..., 2, 2]."""
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2).to(CDTYPE)


def rz_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RZ(a) = diag(e^{-ia/2}, e^{ia/2}), Qiskit's convention."""
    e = torch.exp(-0.5j * angle.to(CDTYPE))
    zero = torch.zeros_like(e)
    return torch.stack([torch.stack([e, zero], dim=-1), torch.stack([zero, torch.conj(e)], dim=-1)], dim=-2)


def layer_unitary(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """kron(u_{n-1}, ..., u_0) with u_q = RZ(phi_q) @ RY(theta_q) (RY applied first)."""
    gates = rz_matrix(phi) @ ry_matrix(theta)            # [n, 2, 2]
    n = gates.shape[0]
    u = gates[n - 1]
    for q in range(n - 2, -1, -1):
        u = torch.kron(u, gates[q])
    return u


def bit_matrix(n: int) -> torch.Tensor:
    """[2**n, n]: entry (b, q) = bit q of b."""
    idx = torch.arange(2 ** n).unsqueeze(1)
    return (idx >> torch.arange(n).unsqueeze(0)) & 1


def cnot_permutation(edges: list, n: int) -> torch.Tensor:
    """new_state = state[:, perm] applies the CNOTs in list order.

    A CNOT maps basis state b to b XOR (bit_c(b) << t). With gates g1..gm applied in order,
    new[b] = old[g1(g2(...gm(b)))], hence the reversed loop (each CNOT is its own inverse).
    """
    perm = torch.arange(2 ** n)
    for control, target in reversed(edges):
        perm = perm ^ (((perm >> control) & 1) << target)
    return perm


def encode(x: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Product state of RY(x_i)|0> = cos(x_i/2)|0> + sin(x_i/2)|1>, shape [B, 2**n]."""
    c, s = torch.cos(x / 2), torch.sin(x / 2)                     # [B, n]
    amps = torch.where(bits.bool().unsqueeze(0), s.unsqueeze(1), c.unsqueeze(1)).prod(dim=-1)
    return amps.to(CDTYPE)


class VQC(nn.Module):
    """Angle encoding -> L x (RY, RZ, entangler) -> <Z_i> for all i -> Linear(n, 1) logit."""

    def __init__(self, n: int, layers: int, edges: list, init_std: float):
        super().__init__()
        self.n, self.layers, self.edges = n, layers, list(edges)
        # Quantum parameters ~ N(0, init_std^2); the head uses PyTorch's default init.
        # Seed the global torch RNG before constructing (vqc.py does this in a forked RNG state).
        self.theta = nn.Parameter(torch.randn(layers, n, dtype=RDTYPE) * init_std)
        self.phi = nn.Parameter(torch.randn(layers, n, dtype=RDTYPE) * init_std)
        self.head = nn.Linear(n, 1, dtype=RDTYPE)
        bits = bit_matrix(n)
        self.register_buffer("bits", bits, persistent=False)
        self.register_buffer("z_signs", (1 - 2 * bits).to(RDTYPE), persistent=False)
        self.register_buffer("perm", cnot_permutation(self.edges, n), persistent=False)

    def quantum_parameters(self) -> list:
        return [self.theta, self.phi]

    def set_flat_weights(self, w) -> None:
        """Set theta/phi from the Qiskit weight order: per layer [theta (n), phi (n)]."""
        w = torch.as_tensor(w, dtype=RDTYPE).reshape(self.layers, 2, self.n)
        with torch.no_grad():
            self.theta.copy_(w[:, 0, :])
            self.phi.copy_(w[:, 1, :])

    def statevector(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[1] != self.n:
            raise ValueError(f"expected x of shape [batch, {self.n}], got {tuple(x.shape)}")
        state = encode(x.to(RDTYPE), self.bits)
        for layer in range(self.layers):
            u = layer_unitary(self.theta[layer], self.phi[layer])
            state = state @ u.transpose(0, 1)          # row vectors: new = U @ old
            if self.edges:
                state = state[:, self.perm]
        return state

    def expectations(self, x: torch.Tensor) -> torch.Tensor:
        """<Z_i> for every qubit, shape [B, n]."""
        state = self.statevector(x)
        probs = state.real ** 2 + state.imag ** 2   # not abs(): its gradient is undefined at 0
        return probs @ self.z_signs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits, shape [B] (for BCEWithLogitsLoss)."""
        return self.head(self.expectations(x)).squeeze(-1)
