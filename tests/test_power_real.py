"""Fast unit tests of the power study (src/power) and the real-task study (src/real): no sweep, no training, no
external data. The selfchecks (python -m src.power.cli selfcheck, python -m src.real.cli selfcheck) cover the
checks that need the reference samples or the stored embeddings."""
import math

import numpy as np
import pytest

from src.power.analysis import power_line, weakest_reliable
from src.power.config import load_power_config
from src.power.freq import FrequencyBasis, headroom_points, n_columns, native_models
from src.power.shapes import SHAPES, moments, product_moments, standardized
from src.power.sweep import plan
from src.power.tasks import curved_parts, flip_uniforms, power_context, score_fn
from src.real.config import assert_eight, load_real_config
from src.real.features import SPLITS, draw_split, feature_hash, fit_transform
from src.real.plan import cell_plan, detection_majority, fixed_lists, select_tasks
from src.structure.config import load_structure_config
from src.structure.rules import task_stats, within
from src.structure.spec import StructureDesign, build_specs
from src.structure.topology import joins_group_members, path_list


@pytest.fixture(scope="module")
def pcfg():
    return load_power_config()


@pytest.fixture(scope="module")
def ctx(pcfg):
    return power_context(pcfg)


@pytest.fixture(scope="module")
def rcfg():
    return load_real_config()


# ----------------------------------------------------------------------------- power study

def test_shape_moments_are_exact():
    m1, m2 = moments("x")
    assert abs(m1 - math.pi / 2) < 1e-12 and abs(m2 - math.pi ** 2 / 3) < 1e-12
    m1, m2 = moments("h")
    assert abs(m1) < 1e-12 and abs(m2 - math.pi ** 2 / 12) < 1e-12
    m1, m2 = moments("cos2x")
    assert abs(m1) < 1e-12 and abs(m2 - 0.5) < 1e-12
    x = (np.arange(400000) + 0.5) * math.pi / 400000          # midpoint rule on [0, pi]
    for name in SHAPES:
        g = standardized(name, x)
        assert abs(g.mean()) < 1e-6 and abs(g.var() - 1) < 1e-5, name
    mean, var = product_moments(["h", "h"])
    assert abs(mean) < 1e-12 and abs(var - (math.pi ** 2 / 12) ** 2) < 1e-10


def test_power_tasks_and_plan(pcfg, ctx):
    s = build_specs(load_structure_config(pcfg["structure_config"]))
    for t in pcfg["tasks"]["interaction"]:
        assert ctx["specs"][t] == s[t] and ctx["family"][t] == "interaction"
    assert ctx["specs"]["null_native"]["groups"] == [] and len(ctx["specs"]["null_native"]["additive"]) == 8
    assert ctx["specs"]["null_curved"]["additive_shapes"] == pcfg["null_curved_shapes"]
    assert ctx["specs"]["freq2_pair"]["groups"] == [[2, 5]] and ctx["specs"]["freq2_pair"]["factors"] == [["cos2x", "cos2x"]]
    assert ctx["specs"]["nonmono_pair"]["factors"] == [["h2", "h"]]
    assert ctx["specs"]["two_groups"]["groups"] == [[0, 1], [4, 5, 6]]
    assert ctx["specs"]["raw_pair"]["additive"] == [0, 2, 3, 5, 6, 7]
    units = plan(pcfg, ctx)
    assert len(units) == 672 and len(set(units)) == 672
    nulls = [u for u in units if u[1] is None]
    assert len(nulls) == 96
    assert units[:12] == [(t, 0.5, 0.0, s_, 3000) for t in pcfg["tasks"]["interaction"] for s_ in pcfg["sweep"]["seeds"]]


def test_interaction_score_generalizes_the_structure_score(pcfg, ctx):
    x = np.random.default_rng(0).uniform(0, math.pi, (2000, 8))
    for t in pcfg["tasks"]["interaction"]:
        d = StructureDesign({t: ctx["specs"][t]}, 8, 0.5)
        assert np.array_equal(score_fn(pcfg, ctx, t, 0.5)(x), d.score(t, x))
        A, I, _ = d.parts(t, x)
        assert np.allclose(score_fn(pcfg, ctx, t, 0.1)(x), math.sqrt(0.9) * A + math.sqrt(0.1) * I, atol=1e-12)
    d = StructureDesign({"null_native": ctx["specs"]["null_native"]}, 8, 0.5)
    assert np.array_equal(score_fn(pcfg, ctx, "null_native")(x), d.parts("null_native", x)[0])
    A, I, Z = curved_parts(ctx["specs"]["freq_none"], x)
    assert Z.shape == (2000, 0) and np.allclose(score_fn(pcfg, ctx, "freq_none")(x), math.sqrt(0.5) * A)
    A, I, Z = curved_parts(ctx["specs"]["two_groups"], x)
    assert Z.shape == (2000, 2) and np.allclose(I, Z.sum(axis=1) / math.sqrt(2))


def test_flips_are_nested_and_deterministic(pcfg):
    u = flip_uniforms(pcfg, "rand_2", 20, "train", 3000)
    assert np.array_equal(u, flip_uniforms(pcfg, "rand_2", 20, "train", 3000))
    assert not np.any((u < 0.1) & ~(u < 0.2)) and not np.any(u < 0.0)
    assert not np.array_equal(u, flip_uniforms(pcfg, "rand_2", 20, "test", 3000))


def test_frequency_basis_shapes_and_centring():
    rng = np.random.default_rng(1)
    Xtr, Xva = rng.uniform(0, math.pi, (300, 8)), rng.uniform(0, math.pi, (50, 8))
    for k in (1, 2, 3):
        b = FrequencyBasis(k).fit(Xtr)
        assert b.columns(Xtr).shape == (300, 8, 2 * k)
        assert np.max(np.abs(b.columns(Xtr).mean(axis=0))) < 1e-12
        assert np.allclose(b.columns(Xva), b.raw(Xva) - b.raw(Xtr).mean(axis=0))
        assert b.matrix(Xtr, [[0, 1], [2, 3, 4]]).shape == (300, n_columns(8, k, [[0, 1], [2, 3, 4]]))
    assert n_columns(8, 3, [[0, 1, 2]]) == 48 + 216
    y = (np.cos(2 * Xtr[:, 2]) * np.cos(2 * Xtr[:, 5]) > 0).astype(int)
    yv = (np.cos(2 * Xva[:, 2]) * np.cos(2 * Xva[:, 5]) > 0).astype(int)
    out = native_models({"train": (Xtr, y), "val": (Xva, yv), "test": (Xva, yv)}, {"pair": [[2, 5]]}, [1, 2], [10.0],
                        "newton-cholesky", 1000)
    assert out["k2"]["pair"]["test_acc"] >= out["k1"]["pair"]["test_acc"] - 0.1


def test_headroom_definition():
    nat = {"k1": {"g": {"test_acc": 0.90}}, "k2": {"g": {"test_acc": 0.93}}, "k3": {"g": {"test_acc": 0.92}}}
    assert abs(headroom_points(nat, "g") - 3.0) < 1e-9


def _summary(exact: dict, null_terms: int = 0):
    ns, ps, ws = [200, 3000], [0.0, 0.3], [0.5, 0.25, 0.1]
    cells = {(n, p, w): {"exact": exact.get((n, p, w), 12), "of": 12, "expected": 12} for n in ns for p in ps for w in ws}
    null = {(n, p): {"with_terms": null_terms, "of": 6, "expected": 6} for n in ns for p in ps}
    return {"n_train": ns, "flip_p": ps, "shares": ws, "cells": cells, "null": null, "complete": True, "min_exact": 9}


def test_weakest_reliable_w_is_monotone():
    s = _summary({(3000, 0.0, 0.25): 8, (3000, 0.0, 0.1): 12})
    assert weakest_reliable(s, 3000, 0.0)["w_star"] == 0.5          # 0.25 fails, so 0.1 does not count
    assert weakest_reliable(s, 200, 0.0)["w_star"] == 0.1
    s = _summary({(200, 0.3, 0.5): 3})
    assert weakest_reliable(s, 200, 0.3)["w_star"] is None


def test_power_line_picks_the_nearest_cell():
    s = _summary({})
    line = power_line(s, 2940, 0.12)
    assert line["cell"] == (200, 0.3) and "share >= 0.10" in line["text"]
    assert power_line(s, 3000, 0.0)["cell"] == (3000, 0.0)
    assert power_line(s, 3000, 0.45)["cell"] is None and "does not cover" in power_line(s, 3000, 0.45)["text"]
    assert power_line(s, 100, 0.0)["cell"] is None


# ----------------------------------------------------------------------------- real-task study

def test_real_config_enforces_eight(rcfg):
    assert rcfg["n_qubits"] == rcfg["n_features"] == rcfg["pipeline"]["n_components"] == 8
    assert len(rcfg["tasks"]) == 9 and rcfg["vqc"]["tasks"] == list(rcfg["tasks"])
    assert_eight(8, 8, "test")
    with pytest.raises(AssertionError):
        assert_eight(6, 8, "test")
    with pytest.raises(AssertionError):
        assert_eight(6, 6, "test")
    s = load_structure_config(rcfg["structure_config"])
    assert rcfg["detector"] == s["detector"] and rcfg["circuit"] == s["circuit"] and rcfg["capability"] == s["capability"]


def test_group_disjoint_balanced_split(rcfg):
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(600), 2)                    # pairs of rows share a group (one row per class) ...
    labels = np.tile([0, 1], 600)
    groups = np.concatenate([groups, np.arange(600, 900)])   # ... plus 300 single rows
    labels = np.concatenate([labels, rng.integers(0, 2, 300)])
    sizes = {"train": 120, "val": 20, "test": 40}
    a = draw_split(rcfg, "toy", labels, groups, 30, sizes)
    assert all(np.array_equal(a[s], draw_split(rcfg, "toy", labels, groups, 30, sizes)[s]) for s in SPLITS)
    assert not np.array_equal(a["train"], draw_split(rcfg, "toy", labels, groups, 31, sizes)["train"])
    rows = np.concatenate([a[s] for s in SPLITS])
    assert len(set(rows.tolist())) == len(rows)
    gs = [set(groups[a[s]].tolist()) for s in SPLITS]
    assert not (gs[0] & gs[1] or gs[0] & gs[2] or gs[1] & gs[2])
    for s in SPLITS:
        y = labels[a[s]]
        assert int((y == 0).sum()) == int((y == 1).sum()) == sizes[s]


def test_pipeline_eight_columns_range_and_no_leakage(rcfg):
    rng = np.random.default_rng(4)
    X = {"train": rng.normal(size=(300, 40)), "val": rng.normal(size=(60, 40)) * 3, "test": rng.normal(size=(60, 40))}
    Z, pipe, clipped = fit_transform(rcfg, X)
    assert all(Z[s].shape[1] == 8 for s in SPLITS)
    assert np.allclose(Z["train"].min(axis=0), 0.0, atol=1e-12) and np.allclose(Z["train"].max(axis=0), math.pi, atol=1e-12)
    assert Z["val"].min() >= 0.0 and Z["val"].max() <= math.pi and clipped["val"] > 0
    C = pipe.named_steps["pca"].components_
    assert C.shape == (8, 40) and np.allclose(C @ C.T, np.eye(8), atol=1e-10)
    X2 = dict(X, val=rng.normal(size=(60, 40)), test=rng.normal(size=(60, 40)))
    Z2, _, _ = fit_transform(rcfg, X2)
    assert np.array_equal(Z2["train"], Z["train"])
    arrays = {f"{k}_{s}": v for s in SPLITS for k, v in (("X", Z[s]), ("y", np.zeros(len(Z[s]), int)),
                                                         ("rows", np.arange(len(Z[s]))))}
    h = feature_hash(arrays)
    arrays["X_val"] = arrays["X_val"].copy()
    arrays["X_val"][0, 0] += 1e-9
    assert feature_hash(arrays) != h


def test_real_topology_lists(rcfg):
    fixed = fixed_lists(rcfg)
    assert fixed["ring"] == [(i, i + 1) for i in range(7)] + [(7, 0)] and len(fixed["complete"]) == 28
    c = cell_plan(rcfg, fixed, "toy", 30, [[0, 4], [1, 2, 6]])
    assert c["n_pairs"]["detected"] == c["n_pairs"]["mismatched"] == 3
    det = [r for r in c["runs"] if "detected" in r["labels"]][0]
    assert [tuple(e) for e in det["edges"]] == path_list([[0, 4], [1, 2, 6]])
    mis = [r for r in c["runs"] if "mismatched" in r["labels"]][0]
    assert not joins_group_members([tuple(e) for e in mis["edges"]], [[0, 4], [1, 2, 6]], 8, True)
    e = cell_plan(rcfg, fixed, "toy", 30, [])
    assert e["labels"]["detected"] == e["labels"]["none"] and "mismatched" not in e["labels"]
    assert cell_plan(rcfg, fixed, "toy", 30, [list(range(8))])["mismatched_status"].startswith("not constructible")


def test_selection_rule_drops_the_smallest_gaps(rcfg):
    tasks = rcfg["vqc"]["tasks"]
    cells = [{"task": t, "seed": s, "runs": [{}] * 5, "detected_groups": [[0, 1]]} for t in tasks for s in (30, 31, 32)]
    gaps = {t: i / 100 for i, t in enumerate(tasks)}
    ref = {"mean_job_s": 280.0, "mean_s_per_epoch": 3.0, "source": "x", "runs": 1}
    sel = select_tasks(rcfg, cells, gaps, ref)
    assert sel["projection_all_hours"] == pytest.approx(135 * 280 / 4 / 3600)
    assert sel["chosen"] == tasks and not sel["dropped_in_order"]
    slow = dict(ref, mean_job_s=600.0)
    sel = select_tasks(rcfg, cells, gaps, slow)
    assert sel["dropped_in_order"][0] == tasks[0] and sel["projection_chosen_hours"] <= 3.0
    assert sel["chosen"] == [t for t in tasks if t not in sel["dropped_in_order"]]
    maj = detection_majority(rcfg, [{"task": "a", "detected_groups": g} for g in ([], [[0, 1]], [])], ["a"])
    assert maj["a"]["class"] == "R1"


def test_r_rules_on_toy_accuracies():
    acc = {"none": {30: 0.80, 31: 0.81, 32: 0.79}, "detected": {30: 0.80, 31: 0.81, 32: 0.79},
           "ring": {30: 0.82, 31: 0.80, 32: 0.81}, "complete": {30: 0.70, 31: 0.71, 32: 0.72}}
    s = task_stats(acc, 0.5)
    assert s["best"] == "ring" and within(s, "none", s["best"]) and not within(s, "complete", s["best"])


def test_real_column_cap_skips_large_groups_only():
    from src.real.classical import capped_headroom, capped_native_models
    rng = np.random.default_rng(2)
    X = rng.uniform(0, math.pi, (200, 8))
    y = (np.cos(X[:, 0]) * np.cos(X[:, 1]) > 0).astype(int)
    splits = {"train": (X[:120], y[:120]), "val": (X[120:160], y[120:160]), "test": (X[160:], y[160:])}
    settings = {"additive": [], "detected": [[0, 1, 2]]}
    cap = n_columns(8, 2, [[0, 1, 2]])                       # k = 1, 2 fit; k = 3 is skipped for detected only
    fq = {"ks": [1, 2, 3], "C": [1.0], "solver": "newton-cholesky", "max_iter": 1000, "max_columns": cap}
    out = capped_native_models(splits, settings, fq)
    ref = native_models(splits, settings, [1, 2], [1.0], "newton-cholesky", 1000)
    for k in ("k1", "k2"):
        for s in settings:
            assert out[k][s]["test_acc"] == ref[k][s]["test_acc"] and out[k][s]["C"] == ref[k][s]["C"]
    assert out["k3"]["detected"]["test_acc"] is None and "skipped" in out["k3"]["detected"]
    assert out["k3"]["additive"]["test_acc"] is not None
    assert capped_headroom(out, "detected", fq["ks"]) is None
    assert capped_headroom(out, "additive", fq["ks"]) == headroom_points(out, "additive", fq["ks"])
