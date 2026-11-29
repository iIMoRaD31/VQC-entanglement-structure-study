"""Fast unit tests of the out-of-class study (src/outclass) and of the power-analysis label fix (section 0,
2026-11-28). No reference sample, no training. The selfcheck (python -m src.outclass.cli selfcheck) covers the
checks that need the reference sample, the stored power results or Qiskit."""
import copy
import math

import numpy as np
import pytest

from src.common import config_hash
from src.outclass.config import LABEL_ORDER, load_outclass_config
from src.outclass.plan import cell_plan, mismatched_for, ring_list
from src.outclass.rules import evaluate, failing_tasks, outcome
from src.outclass.selfcheck import check_label_fix
from src.outclass.tasks import build_specs, curved_parts, extra_moments, score_fn
from src.power.analysis import HEADROOM_COLUMNS, headroom_task_table
from src.power.config import load_power_config
from src.power.tasks import curved_parts as power_curved_parts, power_context
from src.structure.spec import canon_groups
from src.structure.topology import joins_group_members, mismatched_list, path_list


@pytest.fixture(scope="module")
def cfg():
    return load_outclass_config()


@pytest.fixture(scope="module")
def specs(cfg):
    return build_specs(cfg)


# ----------------------------------------------------------------------------- section 0: the label fix

def test_power_headroom_table_puts_each_setting_under_its_label():
    assert check_label_fix()["passed"]
    fake = {"freq_check": {"tasks": {"a": [], "b": []}, "seeds": [7]}}
    nat = {("a", 7): {"headroom_points": {"detected": 0.25, "additive": 2.5, "true": 0.25}},
           ("b", 7): {"headroom_points": {"detected": 1.75, "additive": -0.5, "true": 1.5}}}
    head, rows = headroom_task_table(fake, nat)
    col = {label: head.index(label) for _, label in HEADROOM_COLUMNS}
    assert rows[0][col["with detected groups (locked)"]] == "0.25" and rows[0][col["additive only"]] == "2.50"
    assert rows[1][col["with detected groups (locked)"]] == "1.75" and rows[1][col["additive only"]] == "-0.50"
    assert rows[1][col["with true groups"]] == "1.50"


# ----------------------------------------------------------------------------- tasks

def test_reused_specs_and_scores_are_the_power_studys(cfg, specs):
    pctx = power_context(load_power_config(cfg["power_config"]))
    x = np.random.default_rng(3).uniform(0, math.pi, (3000, 8))
    for t in cfg["tasks"]["reused"]:
        assert specs[t] == pctx["specs"][t]
        a1, i1, _ = curved_parts(specs[t], x)
        a2, i2, _ = power_curved_parts(pctx["specs"][t], x)
        assert np.array_equal(a1, a2) and np.array_equal(i1, i2)


def test_freq3_pair_form(cfg, specs):
    s3, s2 = specs["freq3_pair"], specs["freq2_pair"]
    assert s3["groups"] == [[2, 5]] and s3["factors"] == [["cos3x", "cos3x"]]
    assert (s3["additive"], s3["additive_shapes"], s3["weights"]) == (s2["additive"], s2["additive_shapes"], s2["weights"])
    m1, m2 = extra_moments("cos3x")
    assert abs(m1) < 1e-12 and abs(m2 - 0.5) < 1e-12
    x = np.random.default_rng(4).uniform(0, math.pi, (200000, 8))
    A3, I3, _ = curved_parts(s3, x)
    A2, _, _ = curved_parts(s2, x)
    assert np.array_equal(A3, A2)
    assert np.max(np.abs(I3 - 2 * np.cos(3 * x[:, 2]) * np.cos(3 * x[:, 5]))) < 1e-9
    c2, c5 = np.cos(x[:, 2]), np.cos(x[:, 5])
    s2_, s5 = np.sin(x[:, 2]) - 2 / math.pi, np.sin(x[:, 5]) - 2 / math.pi
    for col in (c2 * c5, c2 * s5, s2_ * c5, s2_ * s5):
        assert abs(np.corrcoef(I3, col)[0, 1]) < 0.01          # no frequency-1 component
    s = score_fn(cfg, s3)(x)
    assert abs(s.var() - 1) < 0.02


# ----------------------------------------------------------------------------- topology lists

def test_cell_plan_with_exact_detection(cfg, specs):
    for t in cfg["vqc"]["tasks"]:
        truth = [list(g) for g in specs[t]["groups"]]
        c = cell_plan(cfg, t, 40, truth, truth)
        assert c["labels"]["oracle"] == c["labels"]["detected"]
        assert set(c["labels"]) == set(LABEL_ORDER) - ({"mismatched"} if not truth else set())
        if not truth:
            assert c["labels"]["none"] == c["labels"]["oracle"]
            continue
        mis = [tuple(e) for e in c["runs"][[r["labels"][0] for r in c["runs"]].index("mismatched")]["edges"]]
        assert len(mis) == len(path_list(truth)) and not joins_group_members(mis, canon_groups(truth), 8, True)
        mini = {"n_qubits": 8, "topologies": cfg["topologies"], "structure": {"seed": cfg["topologies"]["mismatched_seed"]}}
        assert [tuple(e) for e in mismatched_list(mini, {"name": f"{t}|seed40", "groups": truth})] == mis
    assert ring_list(cfg) == [(i, i + 1) for i in range(7)] + [(7, 0)]


def test_mismatched_avoids_true_groups_when_detection_is_partial(cfg):
    truth = [[0, 1], [4, 5, 6]]
    mis, status = mismatched_for(cfg, "x", 0, [[0, 1]], truth)
    assert status == "ok" and len(mis) == 1
    assert not joins_group_members(mis, canon_groups(truth), 8, True)
    assert mismatched_for(cfg, "x", 0, [], truth) == (None, "no detected group")
    c = cell_plan(cfg, "x", 0, [], [[2, 5]])
    assert c["labels"]["detected"] == c["labels"]["none"] != c["labels"]["oracle"] and "mismatched" not in c["labels"]


# ----------------------------------------------------------------------------- rules

def _acc(det, none, mis, ring):
    return {"detected": {1: det, 2: det}, "none": {1: none, 2: none}, "mismatched": {1: mis, 2: mis},
            "ring": {1: ring, 2: ring}}


def test_o_rules_on_toy_accuracies(cfg):
    a = cfg["analysis"]
    tasks = ["t1", "t2", "t3", "t4", "t5"]
    acc = {"t1": _acc(0.98, 0.80, 0.80, 0.90), "t2": _acc(0.97, 0.80, 0.81, 0.90), "t3": _acc(0.96, 0.85, 0.85, 0.97),
           "t4": _acc(0.95, 0.80, 0.80, 0.90), "t5": _acc(0.82, 0.80, 0.80, 0.85)}
    ceil = {"t1": 0.99, "t2": 0.98, "t3": 0.99, "t4": 0.99, "t5": 0.98}
    r = evaluate(acc, ceil, tasks, a)
    assert [r["rows"][t]["o1"] for t in tasks] == [True, True, True, True, False]
    assert r["predictions"]["O1"]["passed"] and r["predictions"]["O1"]["count"] == 4
    assert [r["rows"][t]["o2"] for t in tasks] == [True, True, True, True, False]      # t5: 82 < 98 - 5
    assert r["predictions"]["O3"]["count"] == 3 and not r["predictions"]["O3"]["passed"]  # t3, t5 below ring
    assert r["predictions"]["O4"]["passed"]
    assert r["outcome"] == "i" and failing_tasks(r, tasks) == ["t5"]
    # exact thresholds: a gain of exactly 3.0 points meets O1, a gap of exactly 5.0 meets O2
    acc2 = {"t": _acc(0.83, 0.80, 0.80, 0.80)}
    r2 = evaluate(acc2, {"t": 0.88}, ["t"], dict(a, o1=dict(a["o1"], min_tasks=1), o2=dict(a["o2"], min_tasks=1)))
    assert r2["rows"]["t"]["o1"] and r2["rows"]["t"]["o2"] and r2["rows"]["t"]["o3"]
    tie = evaluate({"t": _acc(0.90, 0.80, 0.80, 0.90)}, {"t": 0.9}, ["t"], a)
    assert not tie["rows"]["t"]["o3"]                                                  # O3 needs detected > ring
    # a task without mismatched meets neither O1 nor O4
    acc3 = {"t": {k: v for k, v in _acc(0.99, 0.80, 0.80, 0.80).items() if k != "mismatched"}}
    r3 = evaluate(acc3, {"t": 0.99}, ["t"], a)
    assert not r3["rows"]["t"]["o1"] and not r3["rows"]["t"]["o4"]
    assert (outcome(True, True), outcome(True, False), outcome(False, True), outcome(False, False)) == ("i", "ii", "iii", "iii")


# ----------------------------------------------------------------------------- configs

def test_repair_config_differs_only_in_n_inits(cfg):
    r = load_outclass_config("configs/outclass_repair.yaml")
    assert r["train"]["n_inits"] == 3 and cfg["train"]["n_inits"] == 1
    for k in cfg:
        if k in ("stage", "results_dir", "train", "hardware") or str(k).startswith("_"):
            continue
        assert r[k] == cfg[k], k
    assert {k: v for k, v in r["train"].items() if k != "n_inits"} == {k: v for k, v in cfg["train"].items() if k != "n_inits"}
    assert config_hash(r) != config_hash(cfg)


def test_lock_text_and_outcomes_present(cfg):
    for k in ("O1", "O2", "O3", "O4"):
        assert cfg["lock_text"][k].strip()
    for k in ("i", "ii", "iii"):
        assert "{tasks}" in cfg["outcome_text"][k]
    assert cfg["tasks"]["interaction"] == ["raw_pair", "freq2_pair", "raw_triple", "two_groups", "nonmono_pair"]
    assert [int(s) for s in cfg["seeds"]] == [40, 41, 42]
    bad = copy.deepcopy(cfg)
    bad["seeds"] = [20, 41, 42]
    from src.outclass.selfcheck import check_config
    assert not check_config(bad)["passed"]
