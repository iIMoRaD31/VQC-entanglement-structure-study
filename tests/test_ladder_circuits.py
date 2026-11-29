import math

import numpy as np
import pytest
import torch

from src.circuits import build_circuit, build_ladder, check_ladder, z_expectations
from src.simulator import VQC


def test_ladder_counts_nesting_and_full_coverage(pilot_cfg):
    ladder = build_ladder(pilot_cfg)
    assert [len(e) for e in ladder] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 28]
    for k in range(1, len(ladder)):
        assert ladder[k][: len(ladder[k - 1])] == ladder[k - 1]
    assert len({frozenset(e) for e in ladder[-1]}) == 28
    assert ladder[8][-1] == (7, 0)
    assert ladder[9][8:] == [(i, (i + 2) % 8) for i in range(8)]
    assert ladder[11][24:] == [(i, i + 4) for i in range(4)]


def test_check_ladder_rejects_broken_specs():
    with pytest.raises(AssertionError):
        check_ladder([[], [(0, 1)], [(1, 2)]], [0, 1, 2], 8)          # not nested
    with pytest.raises(AssertionError):
        check_ladder([[], [(0, 1), (1, 0)]], [0, 2], 8)               # same pair twice
    with pytest.raises(AssertionError):
        check_ladder([[], [(0, 1)]], [0, 2], 8)                       # wrong count


@pytest.mark.parametrize("rung", [0, 3, 8, 11])
def test_torch_matches_qiskit(pilot_cfg, rung):
    ladder = build_ladder(pilot_cfg)
    n, layers = 8, 2
    rng = np.random.default_rng(rung)
    w = rng.uniform(-math.pi, math.pi, 2 * n * layers)
    x = rng.uniform(0, math.pi, n)
    qc, xp, wp = build_circuit(n, layers, ladder[rung])
    model = VQC(n, layers, ladder[rung], 0.1)
    model.set_flat_weights(w)
    with torch.no_grad():
        z_t = model.expectations(torch.tensor(x).unsqueeze(0)).numpy()[0]
    assert np.max(np.abs(z_t - z_expectations(qc, xp, wp, x, w))) < 1e-8


def test_zero_angle_readout_is_a_prefix_product(pilot_cfg):
    ladder = build_ladder(pilot_cfg)
    x = np.random.default_rng(0).uniform(0, math.pi, (20, 8))
    for k in range(8):
        model = VQC(8, 1, ladder[k], 0.1)
        model.set_flat_weights(np.zeros(16))
        with torch.no_grad():
            z = model.expectations(torch.tensor(x)).numpy()[:, k]
        assert np.allclose(z, np.prod(np.cos(x[:, : k + 1]), axis=1), atol=1e-10)


def test_parameter_count_is_the_same_on_every_rung(pilot_cfg):
    for edges in build_ladder(pilot_cfg):
        assert sum(p.numel() for p in VQC(8, 2, edges, 0.1).parameters()) == 32 + 9
