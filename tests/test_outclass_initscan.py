"""Fast unit tests of the out-of-class initialisation scan (src/outclass/initscan*.py): no full training. The
selfcheck (python -m src.outclass.cli initscan-selfcheck) covers the checks that need the task data, the stored
outclass_main runs or Qiskit."""
import json
import math

import numpy as np
import pytest
import torch

from src.common import study_path
from src.outclass.initscan import (fit_model, init_model, load_initscan_config, outclass_cfg, plan_cells, plan_jobs,
                                   train_arm)
from src.outclass.initscan_rules import evaluate, selections
from src.simulator import VQC
from src.vqc import init_seed, train_one

PARAMS = ("theta", "phi", "head.weight", "head.bias")


@pytest.fixture(scope="module")
def icfg():
    return load_initscan_config()


@pytest.fixture(scope="module")
def mcfg(icfg):
    return outclass_cfg(icfg)


def _train_one_start(mcfg, edges, seed):
    """The start src.vqc.train_one builds for this init seed (its own construction)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return VQC(8, int(mcfg["circuit"]["layers"]), edges, float(mcfg["train"]["init_std"]))


def _sd(m):
    s = m.state_dict()
    return {k: s[k] for k in PARAMS}


# ----------------------------------------------------------------------------- starts

def test_small_arm_init0_reproduces_outclass_main_start_on_one_cell(icfg, mcfg):
    """Initialisation 0 of the small arm = the start of outclass_main's single run of freq2_pair seed 40 detected."""
    seed, edges = 40, [(2, 5)]
    j0 = init_seed(mcfg, seed, 0)
    assert j0 == 40
    runs = study_path(mcfg["results_dir"]) / "runs.jsonl"
    if runs.exists():
        stored = [json.loads(l) for l in runs.read_text().splitlines() if l.strip()]
        row = [r for r in stored if r["task"] == "freq2_pair" and r["seed"] == seed and "detected" in r["labels"]]
        assert row and row[0]["init_seed"] == j0 and [tuple(e) for e in row[0]["edges"]] == edges
    a = _sd(_train_one_start(mcfg, edges, j0))
    b = _sd(init_model(8, 2, edges, icfg["arms"]["small"], j0))
    assert all(torch.equal(a[k], b[k]) for k in PARAMS)


def test_default_start_bit_identical_and_head_shared(icfg, mcfg):
    for s in (0, 7, 1041, 2042):
        base = _sd(_train_one_start(mcfg, [(1, 3)], s))
        assert all(torch.equal(base[k], _sd(init_model(8, 2, [(1, 3)], icfg["arms"]["small"], s))[k]) for k in PARAMS)
        med = _sd(init_model(8, 2, [(1, 3)], icfg["arms"]["medium"], s))
        assert torch.equal(med["theta"], base["theta"] * 10.0) or torch.allclose(med["theta"], base["theta"] * 10.0, atol=0)
        for arm in icfg["arms"].values():
            other = _sd(init_model(8, 2, [(1, 3)], arm, s))
            assert torch.equal(other["head.weight"], base["head.weight"]) and torch.equal(other["head.bias"], base["head.bias"])


def test_start_distributions(icfg):
    vals = {name: np.concatenate([torch.cat([m.theta.detach().flatten(), m.phi.detach().flatten()]).numpy()
                                  for m in (init_model(8, 2, [], arm, 900000 + s) for s in range(400))])
            for name, arm in icfg["arms"].items()}
    assert abs(vals["small"].std() / 0.1 - 1) < 0.05 and abs(vals["small"].mean()) < 0.01
    assert abs(vals["medium"].std() - 1) < 0.05 and abs(vals["medium"].mean()) < 0.05
    w = vals["wide"]
    assert w.min() >= -math.pi and w.max() < math.pi and w.min() < -math.pi + 0.05 and w.max() > math.pi - 0.05
    assert abs(w.std() - 2 * math.pi / math.sqrt(12)) < 0.05 and abs(w.mean()) < 0.05


def test_fit_model_is_train_ones_loop(icfg, mcfg):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, math.pi, (160, 8))
    y = (np.cos(X[:, 2]) * np.cos(X[:, 5]) > 0).astype(float)
    splits = {"train": (X[:100], y[:100]), "val": (X[100:130], y[100:130]), "test": (X[130:], y[130:])}
    c = {**mcfg, "train": dict(mcfg["train"], max_epochs=3, patience=2)}
    a = train_one(splits, [(2, 5)], c, 1040)
    b = fit_model(splits, init_model(8, 2, [(2, 5)], icfg["arms"]["small"], 1040), c, 1040)
    assert [k for k in a if k != "wall_s" and a[k] != b[k]] == []
    w = train_arm(splits, [(2, 5)], c, icfg["arms"]["wide"], 1040)        # the uniform arm runs end to end
    assert w["epochs_run"] >= 1 and 0.0 <= w["test_acc"] <= 1.0


# ----------------------------------------------------------------------------- plan

def test_plan_counts_and_seeds(icfg, mcfg):
    from src.outclass.locking import require_outclass_lock
    try:
        olock = require_outclass_lock(mcfg)
    except RuntimeError:
        pytest.skip("no out-of-class lock")
    cells = plan_cells(icfg, olock)
    jobs = plan_jobs(icfg, mcfg, cells)
    assert len(cells) == 15 and all(c["status"] == "ok" for c in cells)
    assert len(jobs) == 135
    assert {j["init_seed"] for j in jobs if j["init_index"] == 0} == {40, 41, 42}
    assert all(j["init_seed"] == j["seed"] + 1000 * j["init_index"] for j in jobs)
    assert [j["init_index"] for j in jobs] == sorted(j["init_index"] for j in jobs)      # initialisation 0 first
    for c in cells:
        cell = olock["cells"][f"{c['task']}|{c['seed']}"]
        assert c["key"] == cell["labels"][c["topology"]]


# ----------------------------------------------------------------------------- rules

def _rows(task, topo, arm, accs, seeds=(40, 41, 42)):
    """accs: per seed, three (val_loss, test_acc) pairs."""
    out = []
    for s in seeds:
        for j, (vl, ta) in enumerate(accs):
            out.append({"task": task, "seed": s, "topology": topo, "arm": arm, "init_index": j, "val_loss": vl,
                        "test_acc": ta, "grad_norm_epoch1": 0.1, "epochs_run": 50, "hit_max_epochs": False})
    return out


def test_reading_rules_on_toy_numbers(icfg):
    rules, arms = icfg["rules"], list(icfg["arms"])
    rows = []
    # t1: W1 (wide 0.96, small 0.80, ceiling 0.97); mismatched in the wide arm 0.95 -> W4 fails
    rows += _rows("t1", "detected", "small", [(0.5, 0.80), (0.6, 0.99), (0.7, 0.99)])
    rows += _rows("t1", "detected", "medium", [(0.5, 0.84), (0.5, 0.99), (0.6, 0.99)])
    rows += _rows("t1", "detected", "wide", [(0.4, 0.96), (0.5, 0.70), (0.6, 0.70)])
    rows += _rows("t1", "mismatched", "wide", [(0.4, 0.95), (0.5, 0.70), (0.6, 0.70)])
    # t2: W2 (medium 0.88 vs small 0.80, ceiling 0.97); W4 holds
    rows += _rows("t2", "detected", "small", [(0.5, 0.80)] * 3)
    rows += _rows("t2", "detected", "medium", [(0.5, 0.88)] * 3)
    rows += _rows("t2", "detected", "wide", [(0.5, 0.86)] * 3)
    rows += _rows("t2", "mismatched", "medium", [(0.5, 0.80)] * 3)
    # t3: W3; mismatched missing on one seed -> W4 not evaluable
    rows += _rows("t3", "detected", "small", [(0.5, 0.80)] * 3)
    rows += _rows("t3", "detected", "medium", [(0.5, 0.82)] * 3)
    rows += _rows("t3", "detected", "wide", [(0.5, 0.82)] * 3)
    rows += _rows("t3", "mismatched", "medium", [(0.5, 0.80)] * 3, seeds=(40, 41))
    # control: within 2 points
    rows += _rows("c", "detected", "small", [(0.5, 0.98)] * 3)
    rows += _rows("c", "detected", "medium", [(0.5, 0.97)] * 3)
    rows += _rows("c", "detected", "wide", [(0.5, 0.995)] * 3)
    sel = selections(rows, 3)
    assert sel[("t1", "detected", "small")][40]["selected"] == 0.80          # lowest validation loss, not best test
    r = dict(rules, tasks=["t1", "t2", "t3"], control_task="c")
    ev = evaluate(sel, {"t1": 0.97, "t2": 0.97, "t3": 0.97}, r, arms, "small", [40, 41, 42])
    t1, t2, t3 = ev["tasks"]["t1"], ev["tasks"]["t2"], ev["tasks"]["t3"]
    assert (t1["reading"], t1["best_arm"], t1["W4"]) == ("W1", "wide", False)
    assert (t2["reading"], t2["best_arm"], t2["W4"]) == ("W2", "medium", True)
    assert t3["reading"] == "W3" and t3["W4"] is None and "lacks seeds" in t3["W4_reason"]
    assert ev["control"]["W5"] is True
    # a missing initialisation makes the cell (and the rules on it) not evaluable
    part = [x for x in rows if not (x["task"] == "t2" and x["arm"] == "wide" and x["seed"] == 42 and x["init_index"] == 2)]
    ev2 = evaluate(selections(part, 3), {"t1": 0.97, "t2": 0.97, "t3": 0.97}, r, arms, "small", [40, 41, 42])
    assert ev2["tasks"]["t2"]["reading"] is None and "wide" in ev2["tasks"]["t2"]["reason"]
    # ties between medium and wide go to medium; exact thresholds count
    tie = _rows("t", "detected", "small", [(0.5, 0.80)] * 3) + _rows("t", "detected", "medium", [(0.5, 0.85)] * 3) \
        + _rows("t", "detected", "wide", [(0.5, 0.85)] * 3) + _rows("t", "mismatched", "medium", [(0.5, 0.82)] * 3) \
        + _rows("c", "detected", "small", [(0.5, 0.9)] * 3) + _rows("c", "detected", "medium", [(0.5, 0.92)] * 3) \
        + _rows("c", "detected", "wide", [(0.5, 0.921)] * 3)
    ev3 = evaluate(selections(tie, 3), {"t": 0.90}, dict(rules, tasks=["t"], control_task="c"), arms, "small", [40, 41, 42])
    t = ev3["tasks"]["t"]
    assert t["best_arm"] == "medium" and t["reading"] == "W1" and t["W4"] is True     # +5.0 and ceiling - 5.0 exactly
    assert ev3["control"]["W5"] is False                                               # wide is 2.1 points above


def test_reading_texts_format(icfg):
    kw = {"task": "t", "arm": "wide", "best": "90.0", "small": "80.0", "ceiling": "97.0", "gain": "10.0", "gap": "7.0"}
    for k in ("W1", "W2", "W3"):
        assert "{" not in icfg["reading_text"][k].format(**kw)
    for k in ("W4_pass", "W4_fail_helped", "W4_fail_not_helped"):
        assert "{" not in icfg["reading_text"][k].format(arm="wide", d="+1.0")
    for k in ("W5_pass", "W5_fail"):
        assert "{" not in icfg["reading_text"][k].format(diffs="medium +0.1 points")
