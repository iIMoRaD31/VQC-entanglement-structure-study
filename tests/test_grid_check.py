"""Tests for the read-only grid-check diagnostic: config values, edge classes, the original tie-break on
the extended grid, the verdict rule and the per-process time limit."""
import yaml

from src.common import ROOT
from src.gridcheck import (_probe, classify_axis, diagnose, extended_values, grid_points, new_points,
                           original_values, run_with_time_limits, select_first_max, verdict)


def test_extension_values_are_numbers_and_grids_grow_as_specified(pilot_cfg):
    raw = yaml.safe_load((ROOT / "configs/pilot.yaml").read_text())["grid_check"]["extend"]
    assert all(isinstance(v, float) for vs in raw.values() for v in vs)       # e.g. 1e4 written as 1.0e+4
    assert len(extended_values(pilot_cfg, "lr")["C"]) == 13 and len(new_points(pilot_cfg, "lr")) == 6
    assert len(new_points(pilot_cfg, "additive")) == 6
    ext = extended_values(pilot_cfg, "svm")
    assert (len(ext["C"]), len(ext["gamma"])) == (9, 11)
    assert len(new_points(pilot_cfg, "svm")) == 9 * 11 - len(grid_points(original_values(pilot_cfg, "svm"), "svm"))


def test_axis_classes_interior_tie_driven_and_true_edge():
    prof = [(0.001, 0.800), (0.01, 0.798), (0.1, 0.790)]
    assert classify_axis(prof, 0.01, 0.2)["class"] == "interior"
    assert classify_axis(prof, 0.001, 0.2)["class"] == "tie-driven edge"          # 1 sample apart
    prof[1] = (0.01, 0.796)
    e = classify_axis(prof, 0.001, 0.2)
    assert e["class"] == "true edge" and e["side"] == "low" and abs(e["diff_points"] - 0.4) < 1e-9


def test_diagnose_svm_axes_use_the_other_axis_at_its_selected_value():
    acc = {(10.0, 3.0): 0.900, (1.0, 3.0): 0.899, (10.0, 1.0): 0.85, (1.0, 1.0): 0.95}
    scores = [{"C": C, "gamma": g, "val_acc": a} for (C, g), a in acc.items()]
    dg = diagnose(scores, {"C": 10.0, "gamma": 3.0}, "svm", 0.2)
    assert dg["axes"]["C"]["profile"] == [(1.0, 0.899), (10.0, 0.900)]
    assert dg["axes"]["C"]["class"] == "tie-driven edge" and dg["axes"]["gamma"]["class"] == "true edge"
    assert dg["true_edge"] and dg["spread_points"] is None


def test_extended_selection_keeps_the_original_tie_break():
    pts = [{"C": 1e-3, "val_acc": 0.8}, {"C": 1e-2, "val_acc": 0.8}, {"C": 1e-4, "val_acc": 0.8}]
    assert select_first_max(pts, "lr")["C"] == 1e-4                    # equal accuracy: the smallest C
    pts.append({"C": 1e5, "val_acc": 0.81})
    assert select_first_max(pts, "lr")["C"] == 1e5
    svm = [{"C": 1.0, "gamma": 3.0, "val_acc": 0.9}, {"C": 1.0, "gamma": 1.0, "val_acc": 0.9}]
    assert select_first_max(svm, "svm")["gamma"] == 1.0


def test_verdict_rule():
    gc = {"val_gain_points": 0.4, "change_points": 0.5}
    assert verdict([0.0, 0.2, 0.2], [0.1, -0.3, 0.0], [0.2, 0.0], gc, False)[0] == "no action"
    assert verdict([0.0, 0.4, 0.2], [0.1, 0.0, 0.0], [0.0, 0.0], gc, False)[0] == "extend"     # 2 validation samples
    assert verdict([0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0], gc, False)[0] == "extend"
    assert verdict([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -0.6], gc, False)[0] == "extend"
    assert verdict([0.0], [0.0], [0.0], gc, True)[0] == "incomplete"


def test_time_limit_terminates_a_slow_fit_and_keeps_the_fast_one():
    got = {}
    started = run_with_time_limits(_probe, [("fast", (0.0, 1)), ("slow", (30.0, 2))], 2,
                                   lambda k, r: got.__setitem__(k, r), lambda k: 1.0 if k == "slow" else None)
    assert started == 2
    assert got["fast"] == {"status": "ok", "value": 1}
    assert got["slow"]["status"] == "timed out"
