"""Fast unit tests of the structure study (no VQC training): configs, task specs, topologies, native
columns, the detector's pieces, the decision rules and one explicit-list simulator comparison."""
import math

import numpy as np
import pytest
import torch

from src.structure.config import LABELS, SHARED, load_structure_config, structure_code_hash
from src.structure.detector import candidates, detect, detected_groups, pair_scores
from src.structure.native import n_columns, order_matrix
from src.structure.rules import check_p1, check_p2, check_p3, check_p4, task_stats, within
from src.structure.spec import StructureDesign, benchmark_specs, build_specs, true_pairs
from src.structure.topology import components, dedupe, joins_group_members, mismatched_list, path_list, task_lists


@pytest.fixture(scope="module")
def cfgs():
    return {s: load_structure_config(f"configs/structure_{s}.yaml") for s in ("pilot", "main", "repair")}


@pytest.fixture(scope="module")
def specs(cfgs):
    return build_specs(cfgs["pilot"])


def test_configs_load_share_sections_and_keep_seeds_apart(cfgs):
    p, m, r = cfgs["pilot"], cfgs["main"], cfgs["repair"]
    assert [p["stage"], m["stage"], r["stage"]] == ["pilot", "main", "repair"]
    assert all(p[k] == m[k] == r[k] for k in SHARED)
    assert not set(p["seeds"]) & set(m["seeds"])
    assert m["vqc"]["topologies"] == list(LABELS) and len(m["vqc"]["tasks"]) == 12
    assert r["train"]["n_inits"] == 3 and r["seeds"] == m["seeds"]
    assert p["lock_path"] == "lock/structure_lock.json"
    assert isinstance(p["classical"]["svm_C"][-1], float)
    assert m["train"]["n_inits"] == 1
    assert p["analysis"]["p1_max_gain_points"] == m["analysis"]["p1_max_gain_points"] == r["analysis"]["p1_max_gain_points"] == 2.0
    assert set(m["lock_notes"]) == {"decided_before_training", "p1_limits"}


def test_repair_parts(cfgs):
    from src.structure.config import vqc_labels, vqc_parts, vqc_tasks
    r, m = cfgs["repair"], cfgs["main"]
    assert vqc_parts(r) == [("excess", ["pair_67", "rand_1", "rand_4", "rand_5"], ["ring", "complete"]),
                            ("oracle", ["rand_6", "rand_7"], ["oracle"])]
    assert vqc_tasks(r) == ["pair_67", "rand_1", "rand_4", "rand_5", "rand_6", "rand_7"]
    assert vqc_labels(r) == ["oracle", "ring", "complete"]
    assert vqc_parts(m) == [("all", list(m["vqc"]["tasks"]), list(m["vqc"]["topologies"]))]


def test_repair_plan_per_part(cfgs, specs):
    from src.circuits import build_ladder
    from src.structure.runner import plan_cells
    r = cfgs["repair"]
    ladder = build_ladder(r)
    cells = plan_cells(r, specs, ladder, None)
    assert len(cells) == 6 * len(r["seeds"])
    for c in cells:
        assert set(c["labels"]) == ({"oracle"} if c["task"] in ("rand_6", "rand_7") else {"ring", "complete"})
    only = plan_cells(r, specs, ladder, None, "oracle")
    assert {c["task"] for c in only} == {"rand_6", "rand_7"} and len(only) == 2 * len(r["seeds"])
    with pytest.raises(SystemExit):
        plan_cells(r, specs, ladder, None, "no_such_part")


def test_lock_records_what_the_detections_decide(cfgs):
    from src.structure.locking import decided_before_training
    a = {"oracle": "0-1", "detected": "0-1"}
    cells = {"pair_01|10": {"task": "pair_01", "labels": a, "detection": {"exact": True}},
             "pair_01|11": {"task": "pair_01", "labels": a, "detection": {"exact": False}},
             "rand_1|10": {"task": "rand_1", "labels": {"oracle": "2-5", "detected": "2-5"}, "detection": {"exact": True}}}
    out = decided_before_training(cfgs["main"], cells)
    assert out["P3"]["exact"] == 2 and out["P3"]["of"] == 3 and not out["P3"]["met"]   # 2 of 3 < 75%
    eq = out["detected_equals_oracle"]
    assert eq["cells"] == 3 and eq["of"] == 3 and eq["tasks_on_every_seed"] == ["pair_01", "rand_1"]
    assert "all 3 (task, seed) cells" in out["note"] and "\n" not in out["note"] and "{" not in out["note"]
    cells["rand_1|10"]["labels"] = {"oracle": "2-5", "detected": "none"}
    with pytest.raises(RuntimeError, match="does in 2 of 3"):
        decided_before_training(cfgs["main"], cells)


def test_structure_code_hash_covers_the_subpackage():
    from src.common import code_hash
    assert len(structure_code_hash()) == 64 and structure_code_hash() != code_hash()


def test_task_specs_match_the_specification(cfgs, specs):
    s = cfgs["pilot"]["structure"]
    assert list(specs) == list(s["placement_tasks"]) + list(s["random_tasks"])
    assert specs["pair_02"]["groups"] == [[0, 2]] and specs["pair_67"]["additive"] == [0, 1, 2, 3, 4, 5]
    for name, sizes in s["random_tasks"].items():
        g = specs[name]["groups"]
        assert sorted(len(v) for v in g) == sorted(sizes)
        assert sorted(i for v in g for i in v) != list(range(sum(sizes)))               # non-prefix
    assert not {tuple(v) for v in specs["rand_8"]["groups"]} & {tuple(v) for v in specs["rand_5"]["groups"]}
    keys = [tuple(tuple(v) for v in sp["groups"]) for sp in specs.values()]
    assert len(set(keys)) == len(keys)
    for sp in specs.values():
        assert len(sp["weights"]) == len(sp["additive"]) and all(0.5 <= abs(w) <= 1.5 for w in sp["weights"])
    assert build_specs(cfgs["pilot"]) == specs                                         # deterministic


def test_detector_benchmark_has_one_structure_per_entry_and_draw(cfgs):
    cfg = cfgs["pilot"]
    bench = benchmark_specs(cfg)
    expected = len(cfg["structure"]["random_tasks"]) * int(cfg["selfcheck"]["benchmark_draws"])
    assert len(bench) == expected
    # rand_5 and rand_8 share the signature (3,2): it gets its own draw numbers for both entries
    n32 = 2 * int(cfg["selfcheck"]["benchmark_draws"])
    assert {name for name in bench if name.startswith("bench_3-2_")} == {f"bench_3-2_{d}" for d in range(n32)}


def test_score_parts_have_unit_variance_and_no_correlation(cfgs, specs):
    d = StructureDesign(specs, 8, 0.5)
    x = np.random.default_rng(0).uniform(0, math.pi, (100000, 8))
    for task in ("pair_05", "rand_6", "rand_7"):
        A, I, Z = d.parts(task, x)
        assert np.all(np.abs(Z.mean(axis=0)) < 0.02) and np.all(np.abs(Z.var(axis=0) - 1) < 0.05)
        assert abs(A.var() - 1) < 0.05 and abs(I.var() - 1) < 0.05 and abs(np.corrcoef(A, I)[0, 1]) < 0.02
        assert abs(d.score(task, x).var() - 1) < 0.05


def test_topology_lists(cfgs, specs):
    from src.circuits import build_ladder
    cfg = cfgs["pilot"]
    ladder = build_ladder(cfg)
    assert path_list([[5, 2, 7], [0, 3]]) == [(0, 3), (2, 5), (5, 7)]
    for name, sp in specs.items():
        tl = task_lists(cfg, sp, ladder)
        assert len(tl["oracle"]) == sum(len(g) - 1 for g in sp["groups"])
        assert len(tl["mismatched"]) == len(tl["oracle"])
        assert not joins_group_members(tl["mismatched"], sp["groups"], 8, True)
        assert len(tl["chain_same_count"]) == len(tl["oracle"]) and tl["chain_same_count"] == ladder[len(tl["oracle"])]
        assert len(tl["ring"]) == 8 and len(tl["complete"]) == 28
        assert mismatched_list(cfg, sp) == tl["mismatched"]
    assert joins_group_members([(0, 4), (4, 1)], [[0, 1]], 8, True) and not joins_group_members([(0, 4), (4, 1)], [[0, 1]], 8, False)


def test_dedupe_shares_identical_lists_only():
    runs = dedupe({"ring": [(0, 1)], "oracle": [(0, 1)], "none": [], "detected": [], "mismatched": [(1, 0)]})
    assert [(r["key"], r["labels"]) for r in runs] == [("none", ["none", "detected"]), ("0-1", ["oracle", "ring"]),
                                                        ("1-0", ["mismatched"])]


def test_native_columns():
    assert [n_columns(8, k) for k in (1, 2, 3)] == [16, 128, 576]
    x = np.random.default_rng(1).uniform(0, math.pi, (5, 8))
    M = order_matrix(x, 3)
    assert M.shape == (5, 576)
    assert np.allclose(M[:, 0], np.cos(x[:, 0])) and np.allclose(M[:, 8], np.sin(x[:, 0]) - 2 / math.pi)
    assert np.allclose(M[:, 16], np.cos(x[:, 0]) * np.cos(x[:, 1]))


def test_detector_pieces():
    assert len(candidates(8, 3)) == 28 + 56
    assert detected_groups([(0, 1), (1, 2, 3), (5, 6)], 8) == [[0, 1, 2, 3], [5, 6]]
    assert components([(0, 1)], 3) == [[0, 1], [2]]
    assert pair_scores([[0, 1, 2]], [[0, 1]]) == (1 / 3, 1.0)
    assert pair_scores([], [[0, 1]]) == (None, 0.0) and pair_scores([], []) == (None, None)
    assert true_pairs([[2, 0]]) == {(0, 2)}


def test_detector_finds_a_planted_pair_on_four_features():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, math.pi, (1500, 4))
    y = (2 * np.cos(x[:, 0]) * np.cos(x[:, 1]) + 0.8 * np.cos(x[:, 2]) - 0.8 * np.cos(x[:, 3]) > 0).astype(int)
    dcfg = {"C": 1.0, "solver": "newton-cholesky", "lr_max_iter": 1000, "folds": 5, "fold_seed": 7,
            "min_improvement": 0.003, "se_multiplier": 2.0, "max_steps": 6, "max_order": 3}
    out = detect(x, y, dcfg, {"standardize": False})
    assert out["detected_groups"] == [[0, 1]]
    assert out["accepted"][0]["candidate"] == [0, 1] and not out["steps"][-1]["accepted"]


def _acc(means: dict, sd: float = 0.002, seeds=(10, 11, 12)) -> dict:
    offs = (-sd, 0.0, sd)
    return {lb: {s: m + o for s, o in zip(seeds, offs)} for lb, m in means.items()}


def test_rules_on_made_up_accuracies(cfgs):
    a = cfgs["main"]["analysis"]
    good = {"none": 0.80, "oracle": 0.99, "detected": 0.99, "mismatched": 0.805, "chain_same_count": 0.805,
            "ring": 0.95, "complete": 0.90}
    st = task_stats(_acc(good), a["tolerance_min_points"])
    assert st["best"] == "oracle" and abs(st["tolerance"] - 0.005) < 1e-12
    assert within(st, "detected", "oracle") and not within(st, "ring", "oracle")
    stats = {t: st for t in cfgs["main"]["vqc"]["tasks"]}
    assert check_p1(stats, a)["passed"] and check_p2(stats, a)["passed"] and check_p4(stats, a)["passed"]
    bad = dict(good, mismatched=0.83)                      # +3.0 points above none
    assert not check_p1({t: task_stats(_acc(bad), 0.5) for t in a["p1_tasks"]}, a)["passed"]
    near = dict(good, mismatched=0.815, chain_same_count=0.815)   # +1.5 points: within the 2.0 limit
    assert check_p1({t: task_stats(_acc(near), 0.5) for t in a["p1_tasks"]}, a)["passed"]
    assert check_p3([True] * 27 + [False] * 9, a)["passed"] and not check_p3([True] * 26 + [False] * 10, a)["passed"]


def test_simulator_matches_qiskit_on_a_non_adjacent_list():
    from src.circuits import build_circuit, z_expectations
    from src.simulator import RDTYPE, VQC
    edges = [(0, 5), (5, 2), (7, 3), (3, 6)]
    rng = np.random.default_rng(5)
    qc, xp, wp = build_circuit(8, 2, edges)
    model = VQC(8, 2, edges, 0.1)
    w, x = rng.uniform(-math.pi, math.pi, 32), rng.uniform(0, math.pi, 8)
    model.set_flat_weights(w)
    with torch.no_grad():
        z_t = model.expectations(torch.tensor(x, dtype=RDTYPE).unsqueeze(0)).numpy()[0]
    assert np.max(np.abs(z_t - z_expectations(qc, xp, wp, x, w))) < 1e-8
