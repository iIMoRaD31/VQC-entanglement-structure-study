import copy
import math

import numpy as np
import pytest

from src.analysis import required_rung
from src.capability import meyer_wallach, meyer_wallach_qiskit, propose_ladder
from src.common import config_hash
from src.data import compute_reference, make_design, make_split, weight_vector
from src.lock import predicted_rungs, require_lock


def test_weights_are_fixed_and_in_range(pilot_cfg):
    a = weight_vector(pilot_cfg)
    assert np.array_equal(a, weight_vector(pilot_cfg))
    assert np.all(np.abs(a) >= 0.5) and np.all(np.abs(a) <= 1.5)


def test_interaction_and_additive_parts_have_zero_mean_unit_variance(pilot_cfg):
    design = make_design(pilot_cfg)
    x = np.random.default_rng(1).uniform(0, math.pi, (200000, 8))
    for r in range(1, 9):
        P, A = design.components(f"int_{r}", x)
        assert abs(P.mean()) < 0.03 and abs(P.var() - 1) < 0.1
        if r < 8:
            assert abs(A.mean()) < 0.03 and abs(A.var() - 1) < 0.03
            assert abs(np.corrcoef(P, A)[0, 1]) < 0.02
        else:
            assert np.all(A == 0)
    _, S = design.components("add_curved", x)
    assert abs(S.mean()) < 0.02 and abs(S.var() - 1) < 0.03


def test_splits_are_balanced_deterministic_and_outside_the_margin(pilot_cfg):
    cfg = copy.deepcopy(pilot_cfg)
    cfg["data"]["reference_size"], cfg["data"]["reference_chunk"] = 50000, 50000
    cfg["data"]["n_train"], cfg["data"]["n_val"], cfg["data"]["n_test"] = 200, 50, 100
    design = make_design(cfg)
    ref = compute_reference(cfg, design)
    a = make_split(cfg, design, ref, "int_4", 100)
    b = make_split(cfg, design, ref, "int_4", 100)
    for split in a:
        X, y = a[split]
        assert np.array_equal(X, b[split][0]) and int(y.sum()) * 2 == len(y)
        s = design.score("int_4", X)
        assert np.all(np.abs(s - ref["int_4"]["tau"]) >= ref["int_4"]["margin"])
        assert np.array_equal(y, (s > ref["int_4"]["tau"]).astype(int))
    bigger = make_split(cfg, design, ref, "int_4", 100, n_train=400)
    assert np.array_equal(bigger["test"][0], a["test"][0])     # val/test do not depend on n_train


def test_meyer_wallach_known_states_and_qiskit_agreement():
    product = np.zeros(256, complex); product[0] = 1
    ghz = np.zeros(256, complex); ghz[0] = ghz[-1] = 2 ** -0.5
    assert meyer_wallach(product) == 0.0
    assert abs(meyer_wallach(ghz) - 1) < 1e-12
    assert abs(meyer_wallach(np.array([1, 0, 0, 1], complex) / 2 ** 0.5) - 1) < 1e-12
    v = np.random.default_rng(0).normal(size=256) + 1j * np.random.default_rng(1).normal(size=256)
    v /= np.linalg.norm(v)
    assert abs(meyer_wallach(v) - meyer_wallach_qiskit(v)) < 1e-10


def test_proposed_ladder_rule_and_non_monotone_flag():
    rows = [{"rung": k, "mean": m} for k, m in enumerate([0.0, 0.30, 0.31, 0.40, 0.39, 0.45])]
    kept, nm = propose_ladder(rows, 0.02)
    assert kept == [0, 1, 3, 5]
    assert [k for k, _, _ in nm] == [4]


def test_required_rung_rule():
    cap = {0: 0.0, 1: 0.3, 2: 0.5, 3: 0.6}
    accs = {0: [0.70, 0.71], 1: [0.90, 0.905], 2: [0.93, 0.931], 3: [0.932, 0.934]}
    q = required_rung(accs, cap, 0.005, 0.55)
    assert q["best"] == 3 and q["required"] == 2 and q["learned"]
    assert required_rung({0: [0.5, 0.51], 1: [0.52, 0.53]}, cap, 0.005, 0.55)["required"] is None


def test_predictions_map_to_the_ladder(pilot_cfg):
    design = make_design(pilot_cfg)
    full = predicted_rungs(pilot_cfg, design, list(range(12)))
    assert full["int_1"]["predicted_rung"] == 0 and full["int_8"]["predicted_rung"] == 7
    assert full["add_curved"]["predicted_rung"] == 0
    thinned = predicted_rungs(pilot_cfg, design, [0, 1, 2, 4, 8, 9, 10, 11])
    assert thinned["int_4"]["predicted_rung"] == 4            # spec rung 3 is not on this ladder


def test_config_hash_tracks_content(main_cfg):
    changed = copy.deepcopy(main_cfg)
    changed["train"]["lr"] = 0.01
    assert config_hash(main_cfg) == config_hash(copy.deepcopy(main_cfg)) != config_hash(changed)


def test_main_refuses_without_a_lock(main_cfg):
    cfg = copy.deepcopy(main_cfg)
    cfg["lock_path"] = "lock/no_such_lock_for_tests.json"
    with pytest.raises(RuntimeError):
        require_lock(cfg)


def test_main_and_pilot_seeds_are_disjoint(pilot_cfg, main_cfg):
    assert not set(pilot_cfg["seeds"]) & set(main_cfg["seeds"])
