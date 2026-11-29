"""Tests for the post-pilot additions: confirmation plans and recipes, n_inits, the time limit,
classical grid storage and edge classification, best-of-seeds, report wording, the two main blocks
and the lock that covers both."""
import copy
import math
import time

import numpy as np
import pytest

from src.analysis import _trainability, best_of_seeds, count_cells_by_class, escape_epoch, init_summaries
from src.circuits import build_ladder
from src.classical import _lr, classify_edges, select
from src.common import ROOT, config_hash, execute, require_final_recipe, write_json
from src.data import make_design
from src.classical import select_from_results
from src.lock import block_configs, predicted_rungs, require_lock, write_lock
from src.vqc import choose_init, init_seed, main_jobs, n_inits, pilot_jobs, recipe_hash, train_selected


def _square(v):
    return v * v


def test_confirmation_plans(pilot_b_cfg, pilot_c_cfg):
    jobs = pilot_jobs(pilot_b_cfg, build_ladder(pilot_b_cfg))
    assert sorted({(t, k) for t, k, _ in jobs}) == [
        ("int_1", 0), ("int_3", 0), ("int_3", 2), ("int_4", 3), ("int_5", 0), ("int_5", 4), ("int_6", 0), ("int_6", 5),
        ("int_6", 9), ("int_7", 0), ("int_7", 6), ("int_8", 6), ("int_8", 7), ("int_8", 8)]
    assert len(jobs) == 42 and {s for _, _, s in jobs} == {100, 101, 102}       # 27 earlier + 15 new runs
    jobs = pilot_jobs(pilot_c_cfg, build_ladder(pilot_c_cfg))
    assert sorted({(t, k) for t, k, _ in jobs}) == [("int_8", 6), ("int_8", 7), ("int_8", 8)]
    assert len(jobs) == 9 and {s for _, _, s in jobs} == {100, 101, 102}


def test_confirmation_recipes_differ_only_where_approved(pilot_cfg, pilot_b_cfg, pilot_c_cfg):
    b, c = pilot_b_cfg["train"], pilot_c_cfg["train"]
    assert (b["patience"], b["max_epochs"], b["n_inits"]) == (30, 200, 1)
    assert (c["patience"], c["max_epochs"], c["n_inits"]) == (30, 400, 3)
    differ = ("n_inits", "max_epochs")
    assert {k: v for k, v in c.items() if k not in differ} == {k: v for k, v in b.items() if k not in differ}
    for k in ("lr", "batch_size", "init_std", "init_seed_base", "eval_chunk"):
        assert b[k] == pilot_cfg["train"][k]
    for cfg in (pilot_b_cfg, pilot_c_cfg):
        assert cfg["data"] == pilot_cfg["data"] and cfg["seeds"] == pilot_cfg["seeds"]
        assert cfg["circuit"] == pilot_cfg["circuit"]
    assert len({pilot_cfg["results_dir"], pilot_b_cfg["results_dir"], pilot_c_cfg["results_dir"]}) == 3
    assert len({recipe_hash(pilot_cfg), recipe_hash(pilot_b_cfg), recipe_hash(pilot_c_cfg)}) == 3


def test_init_seeds_are_distinct_and_match_single_init_runs(pilot_cfg, pilot_c_cfg):
    seeds = list(range(5)) + [100, 101, 102]
    every = [init_seed(pilot_c_cfg, s, j) for s in seeds for j in range(3)]
    assert len(set(every)) == len(every)
    assert all(init_seed(pilot_c_cfg, s, 0) == init_seed(pilot_cfg, s, 0) == s for s in seeds)
    assert n_inits(pilot_cfg) == 1          # the first pilot predates the setting: one initialization
    with pytest.raises(ValueError):
        init_seed(pilot_c_cfg, 1000, 1)     # a seed >= init_seed_stride could collide


def test_choose_init_takes_the_lowest_validation_loss_first_on_ties():
    assert choose_init([{"val_loss": 0.3}, {"val_loss": 0.1}, {"val_loss": 0.1}]) == 1
    assert choose_init([{"val_loss": 0.2}]) == 0


def test_train_selected_records_every_initialization(pilot_c_cfg):
    cfg = copy.deepcopy(pilot_c_cfg)
    cfg["train"].update({"max_epochs": 2, "patience": 1, "batch_size": 16, "n_inits": 2})
    rng = np.random.default_rng(0)
    splits = {s: (rng.uniform(0, math.pi, (n, 8)), np.tile([0, 1], n // 2))
              for s, n in (("train", 32), ("val", 16), ("test", 16))}
    out = train_selected(splits, build_ladder(cfg)[2], cfg, 100)
    losses = [i["val_loss"] for i in out["inits"]]
    assert out["n_inits"] == 2 and len(losses) == 2
    assert out["chosen_init"] == int(np.argmin(losses)) and out["val_loss"] == losses[out["chosen_init"]]
    assert [i["init_seed"] for i in out["inits"]] == [100, 1100]
    assert all("test_acc" not in i for i in out["inits"])     # unchosen inits are summarized on validation only
    assert all(len(i["val_acc_history"]) == i["epochs_run"] for i in out["inits"])
    assert [i["val_loss"] for i in init_summaries(out)] == losses


def test_execute_starts_nothing_after_the_deadline():
    seen = []
    assert execute(_square, [1, 2, 3], 1, seen.append, deadline=time.monotonic() - 1) == 0 and seen == []
    assert execute(_square, [1, 2, 3], 1, seen.append, deadline=None) == 3 and seen == [1, 4, 9]


def test_select_returns_the_full_validation_grid(pilot_cfg):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 8))
    y = (X[:, 0] > 0).astype(int)
    splits = {"train": (X[:60], y[:60]), "val": (X[60:90], y[60:90]), "test": (X[90:], y[90:])}
    res = select(lambda C: _lr(pilot_cfg, C), [{"C": C} for C in (0.01, 1.0, 100.0)], splits)
    assert [g["C"] for g in res["grid_val"]] == [0.01, 1.0, 100.0]
    assert res["val_acc"] == max(g["val_acc"] for g in res["grid_val"])


def test_classify_edges_tie_driven_and_true_edges():
    scores = [{"C": 0.001, "val_acc": 0.800}, {"C": 0.01, "val_acc": 0.798}, {"C": 0.1, "val_acc": 0.790}]
    e = classify_edges(scores, {"C": 0.001}, 0.2)
    assert len(e) == 1 and e[0]["side"] == "low" and e[0]["classification"] == "tie-driven"   # 1 sample apart
    scores[1]["val_acc"] = 0.796
    assert classify_edges(scores, {"C": 0.001}, 0.2)[0]["classification"] == "true edge"        # 2 samples apart
    assert classify_edges(scores, {"C": 0.01}, 0.2) == []                                        # not an edge
    acc = {(10.0, 3.0): 0.900, (1.0, 3.0): 0.899}
    svm = [{"C": C, "gamma": g, "val_acc": acc.get((C, g), 0.85)} for C in (1.0, 10.0) for g in (1.0, 3.0)]
    e = {x["param"]: x for x in classify_edges(svm, {"C": 10.0, "gamma": 3.0}, 0.2)}
    assert e["C"]["side"] == "high" and e["C"]["classification"] == "tie-driven"
    assert e["gamma"]["side"] == "high" and e["gamma"]["classification"] == "true edge"


def test_best_of_seeds_rule():
    cap = {0: 0.0, 1: 0.3, 2: 0.5}
    accs = {0: [0.80, 0.81, 0.79], 1: [0.88, 0.995, 0.87], 2: [1.0, 0.99, 0.97]}
    b = best_of_seeds(accs, cap, 0.005, 0.55)
    assert b["best"] == 2 and b["required"] == 1 and (b["seeds_within"], b["n_seeds"]) == (1, 3)


def test_trainability_label_does_not_claim_representability(pilot_cfg):
    rows = [{"test_acc": 0.80, "hit_max_epochs": False, "best_epoch": 10}]
    v = _trainability(pilot_cfg, "int_4", 9, rows, 0.96, 3)
    assert "representable" not in v and v.startswith("at or above predicted rung, not reached")
    v = _trainability(pilot_cfg, "int_4", 3, [{"test_acc": 1.0, "hit_max_epochs": False, "best_epoch": 80}], 0.96, 3)
    assert v.startswith("reached (at or above predicted rung")


def test_hardware_is_not_part_of_the_config_hash(main_cfg):
    changed = copy.deepcopy(main_cfg)
    changed["hardware"]["default_workers"] = 2
    assert config_hash(changed) == config_hash(main_cfg)


def test_main_blocks_hold_the_decided_values(main_cfg, main_int8_cfg, pilot_cfg, pilot_b_cfg, pilot_c_cfg):
    assert (main_cfg["block"], main_int8_cfg["block"]) == ("block1", "block2")
    assert main_cfg["lock_configs"] == main_int8_cfg["lock_configs"] == ["configs/main.yaml", "configs/main_int8.yaml"]
    assert main_cfg["data"]["tasks"] == [f"int_{r}" for r in range(1, 8)] + ["add_curved"]
    assert main_int8_cfg["data"]["tasks"] == ["int_8"]
    for c in (main_cfg, main_int8_cfg):
        assert c["ladder"] == list(range(10)) and c["seeds"] == [0, 1, 2, 3, 4]
        d = c["data"]
        assert (d["n_train"], d["n_val"], d["n_test"], d["margin_quantile"]) == (3000, 500, 1000, 0.10)
        assert {k: v for k, v in d.items() if k != "tasks"} == {k: v for k, v in pilot_cfg["data"].items() if k != "tasks"}
        assert sorted(c["pilot_configs"]) == sorted(p["_config_path"] for p in (pilot_cfg, pilot_b_cfg, pilot_c_cfg))
        for p in (pilot_cfg, pilot_b_cfg, pilot_c_cfg):
            assert not set(p["seeds"]) & set(c["seeds"])
        assert c["hardware"]["default_workers"] == 4
    t = main_cfg["train"]
    assert (t["lr"], t["batch_size"], t["max_epochs"], t["patience"], t["init_std"], t["n_inits"]) == (0.05, 32, 200, 30, 0.1, 1)
    assert main_cfg["recipe_pending"] is False
    t8 = main_int8_cfg["train"]
    assert (t8["patience"], t8["n_inits"], t8["max_epochs"]) == (30, 3, 400) and main_int8_cfg["recipe_pending"] is False
    for c in (main_cfg, main_int8_cfg):                                  # decided grids; pilot grids untouched
        assert c["classical"]["svm_C"] == pilot_cfg["classical"]["svm_C"] + [1.0e4, 1.0e5]
        for k in ("lr_C", "svm_gamma"):
            assert c["classical"][k] == pilot_cfg["classical"][k]
        assert c["classical"]["svm_fit_timeout_s"] == 120
        assert c["analysis"]["sensitivity_exclude_tasks"] == ["int_8"]
    for p in (pilot_cfg, pilot_b_cfg, pilot_c_cfg):
        assert p["classical"]["svm_C"] == [0.1, 1.0, 10.0, 100.0, 1000.0] and "svm_fit_timeout_s" not in p["classical"]
    assert set(main_cfg["lock_text"]) == {"design", "recipe_rule", "tuning_limitation", "initializations", "scope", "grids"}
    assert main_cfg["results_dir"] != main_int8_cfg["results_dir"]
    assert recipe_hash(main_cfg) != recipe_hash(main_int8_cfg)


def test_a_pending_recipe_cannot_be_locked_or_run(main_cfg, main_int8_cfg):
    require_final_recipe(main_cfg)
    require_final_recipe(main_int8_cfg)
    pending = copy.deepcopy(main_int8_cfg)
    pending["recipe_pending"] = True
    with pytest.raises(RuntimeError):
        require_final_recipe(pending)


def test_block_configs_and_predictions(main_cfg, main_int8_cfg):
    blocks = block_configs(main_cfg)
    assert [b["_config_path"] for b in blocks] == ["configs/main.yaml", "configs/main_int8.yaml"]
    assert [b["_config_path"] for b in block_configs(main_int8_cfg)] == ["configs/main.yaml", "configs/main_int8.yaml"]
    with pytest.raises(RuntimeError):
        write_lock(main_int8_cfg)                          # only the first config in lock_configs writes the lock
    assert len(main_jobs(main_cfg, build_ladder(main_cfg))) == 400
    assert len(main_jobs(main_int8_cfg, build_ladder(main_int8_cfg))) == 50
    p = predicted_rungs(main_cfg, make_design(main_cfg), main_cfg["ladder"])
    assert {t: v["predicted_rung"] for t, v in p.items()} == {**{f"int_{r}": r - 1 for r in range(1, 8)}, "add_curved": 0}
    assert predicted_rungs(main_int8_cfg, make_design(main_int8_cfg), main_int8_cfg["ladder"])["int_8"]["predicted_rung"] == 7


def test_require_lock_checks_the_config_of_its_own_block(main_cfg, main_int8_cfg):
    rel_path = "lock/_pytest_tmp_lock.json"
    cfgs = []
    for c in (main_cfg, main_int8_cfg):
        c = copy.deepcopy(c)
        c["lock_path"] = rel_path
        cfgs.append(c)
    try:
        write_json(ROOT / rel_path, {"weights": [], "blocks": {
            c["block"]: {"config_path": c["_config_path"], "config_hash": config_hash(c), "tasks": c["data"]["tasks"]}
            for c in cfgs}})
        assert require_lock(cfgs[0])["tasks"] == main_cfg["data"]["tasks"]
        assert require_lock(cfgs[1])["tasks"] == ["int_8"]
        changed = copy.deepcopy(cfgs[1])
        changed["train"]["patience"] = 31
        with pytest.raises(RuntimeError):
            require_lock(changed)                          # own block's hash no longer matches
        swapped = copy.deepcopy(cfgs[1])
        swapped["block"] = "block1"
        with pytest.raises(RuntimeError):
            require_lock(swapped)                          # block1's entry belongs to another config
    finally:
        (ROOT / rel_path).unlink(missing_ok=True)


def test_cell_classes_of_the_main_blocks(main_cfg, main_int8_cfg):
    for cfg, expected in ((main_cfg, {"below": 21, "at": 8, "above": 51}), (main_int8_cfg, {"below": 7, "at": 1, "above": 2})):
        pred = {t: v["predicted_rung"] for t, v in predicted_rungs(cfg, make_design(cfg), cfg["ladder"]).items()}
        assert count_cells_by_class(cfg["data"]["tasks"], cfg["ladder"], pred) == expected


def test_escape_epoch():
    assert escape_epoch([0.50, 0.55, 0.60, 0.90], 0.60) == 3
    assert escape_epoch([0.50, 0.59], 0.60) is None
    assert escape_epoch([], 0.60) is None


def test_timed_out_svm_fits_are_excluded_with_the_original_tie_break():
    grid = [{"C": C, "gamma": g} for C in (1.0, 10.0, 1e4) for g in (0.1, 1.0)]
    ok = lambda v: {"status": "ok", "val_acc": v, "train_acc": v, "test_acc": v, "convergence_warnings": 0}
    results = {0: ok(0.80), 1: ok(0.85), 2: ok(0.85), 3: ok(0.84), 4: {"status": "timed out"}, 5: ok(0.85)}
    best = select_from_results(grid, results)
    assert best["params"] == {"C": 1.0, "gamma": 1.0}          # first of the tied maxima in grid order
    assert best["timed_out"] == [{"C": 1e4, "gamma": 0.1}] and len(best["grid_val"]) == 5
    with pytest.raises(RuntimeError):
        select_from_results(grid[:1], {0: {"status": "timed out"}})


def test_classify_edges_handles_a_timed_out_inward_neighbour():
    from src.classical import classify_edges
    scores = [{"C": 1e5, "gamma": 0.1, "val_acc": 0.9}, {"C": 1e5, "gamma": 1.0, "val_acc": 0.8}]   # (1e4, 0.1) timed out
    grid_c = scores + [{"C": 1e4, "gamma": 1.0, "val_acc": 0.7}]
    e = {x["param"]: x for x in classify_edges(grid_c, {"C": 1e5, "gamma": 0.1}, 0.2)}
    assert e["C"]["classification"] == "edge (inward neighbour timed out)"
