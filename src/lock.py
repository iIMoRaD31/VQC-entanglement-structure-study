"""The prediction lock: one file for every block of the main run, written once before any main VQC run.

The blocks (listed in lock_configs of every main config; block1 = configs/main.yaml: int_1..int_7 and
add_curved; block2 = configs/main_int8.yaml: int_8) form ONE confirmatory set under H1-H3. The lock is
written from the first config in lock_configs. lock/predictions_locked.json holds:
  - the recorded design text (lock_text of the first config: recipe rule, tuning limitation,
    initializations, scope), the weight vector, the tolerance rule, the hypotheses with their scope, the
    exploratory (not locked) analyses;
  - per block: config path and hash, results folder, tasks, seeds, ladder with measured capability,
    recipe and recipe hash, classical grids and SVM time limit, predictions, the classical results of
    every main (task, seed) with their selections, the number (and parameters) of timed-out SVM fits per
    (task, seed), and the additive ceilings;
  - the SHA-256 of lock/classical_grid_val.csv and lock/classical_grid_edges.csv (the full validation
    grids of every main (task, seed) of every block).
It refuses while any block is marked recipe_pending, lacks a passing selfcheck for the current code and
config, lacks classical results, ceilings or grids, or already has main runs. Each main runner refuses to
start unless the lock exists and its own block's entry matches its own config's path and hash.
"""
from __future__ import annotations

import datetime as dt
import hashlib

import numpy as np

from .circuits import build_ladder
from .classical import grid_tables
from .common import (check_pilot_seeds_disjoint, config_hash, load_config, read_json, read_jsonl, rel,
                     require_final_recipe, stage_dir, study_path, write_csv, write_json)
from .data import make_design, weight_vector

SHARED = ("n_qubits", "circuit", "capability", "classical", "analysis", "seeds", "ladder", "lock_path", "lock_configs",
          "analysis_dir", "pilot_configs")


def lock_path(cfg: dict):
    return study_path(cfg["lock_path"])


def predicted_rungs(cfg: dict, design, ladder_rungs: list) -> dict:
    """Prediction per task: rung r-1 for int_r (rung 0 for int_1) and rung 0 for add_curved.

    If the predicted rung is not on the approved ladder, the prediction is the lowest ladder rung above
    it (the first ladder rung that contains its CNOT list, since rungs are nested)."""
    out = {}
    for task in cfg["data"]["tasks"]:
        raw = design.predicted_rung(task)
        mapped = min((k for k in ladder_rungs if k >= raw), default=None)
        if mapped is None:
            raise ValueError(f"{task}: predicted rung {raw} is above every ladder rung {ladder_rungs}")
        out[task] = {"predicted_rung_spec": raw, "predicted_rung": mapped, "interaction_order": design.order(task)}
    return out


def block_configs(cfg: dict) -> list:
    """Every block config of the main run, in lock_configs order, checked for consistency."""
    if cfg["stage"] != "main":
        raise RuntimeError(f"{cfg['_config_path']} is not a main config")
    blocks = [cfg if p == cfg["_config_path"] else load_config(p) for p in cfg["lock_configs"]]
    for b in blocks:
        if b["stage"] != "main":
            raise RuntimeError(f"{b['_config_path']} in lock_configs is not a main config")
        for key in SHARED:
            if b[key] != cfg[key]:
                raise RuntimeError(f"{b['_config_path']}: section {key!r} differs from {cfg['_config_path']}'s; "
                                   "every block of the one confirmatory set must share it")
        other = {k: v for k, v in b["data"].items() if k != "tasks"}
        if other != {k: v for k, v in cfg["data"].items() if k != "tasks"}:
            raise RuntimeError(f"{b['_config_path']}: data settings other than the task list differ from "
                               f"{cfg['_config_path']}'s")
    for key, what in (("block", "block name"), ("results_dir", "results folder")):
        vals = [b[key] for b in blocks]
        if len(set(vals)) != len(vals):
            raise RuntimeError(f"every block needs its own {what}, got {vals}")
    tasks = [t for b in blocks for t in b["data"]["tasks"]]
    if len(set(tasks)) != len(tasks):
        raise RuntimeError(f"a task appears in more than one block: {tasks}")
    return blocks


def _block_payload(b: dict, cap_by: dict) -> tuple:
    """(lock entry, classical grid lines) of one block; refuses on anything missing."""
    from .selfchecks import require_selfcheck
    from .vqc import recipe, recipe_hash

    name = b["_config_path"]
    require_final_recipe(b)
    check_pilot_seeds_disjoint(b)
    d = stage_dir(b)
    runs = read_jsonl(d / "runs.jsonl")
    if runs:
        raise RuntimeError(f"{name}: {len(runs)} main VQC run(s) already exist; the lock must come before any main run")
    require_selfcheck(b)
    ladder = build_ladder(b)
    rungs = [int(k) for k in b["ladder"]]
    if rungs != sorted(set(rungs)) or rungs[0] != 0 or rungs[-1] >= len(ladder):
        raise ValueError(f"{name}: ladder {rungs} must be sorted, unique, start at 0 and stay within 0..{len(ladder) - 1}")

    n_train = int(b["data"]["n_train"])
    need = {(t, int(s)) for t in b["data"]["tasks"] for s in b["seeds"]}
    have = {(r["task"], r["seed"]): r for r in read_jsonl(d / "classical.jsonl") if r["n_train"] == n_train}
    missing = sorted(need - set(have))
    if missing:
        raise RuntimeError(f"{name}: classical results missing for {len(missing)} (task, seed) pairs, e.g. {missing[:3]}; "
                           f"run the classical subcommand on this config first")
    ceilings = {r["task"]: r for r in read_jsonl(d / "ceiling.jsonl")}
    if set(b["data"]["tasks"]) - set(ceilings):
        raise RuntimeError(f"{name}: additive ceilings missing; run the classical subcommand on this config first")
    grid_rows = [r for r in read_jsonl(d / "classical_grid.jsonl") if (r["task"], int(r["seed"])) in need]
    missing = sorted(need - {(r["task"], int(r["seed"])) for r in grid_rows})
    if missing:
        raise RuntimeError(f"{name}: classical validation grids missing for {len(missing)} (task, seed) pairs, "
                           f"e.g. {missing[:3]}; run the classical subcommand on this config first")
    timeout = b["classical"].get("svm_fit_timeout_s")
    if timeout is not None:
        old = sorted(k for k in need if "timed_out" not in have[k]["svm"])
        if old:
            raise RuntimeError(f"{name}: classical results {old[:3]} were made without the SVM time limit; move "
                               f"classical.jsonl and classical_grid.jsonl aside and rerun the classical subcommand")

    c = b["classical"]
    entry = {
        "block": b["block"],
        "config_path": name,
        "config_hash": config_hash(b),
        "results_dir": b["results_dir"],
        "tasks": list(b["data"]["tasks"]),
        "seeds": [int(s) for s in b["seeds"]],
        "ladder": [{"rung": k, "pairs": [list(p) for p in ladder[k]], "n_pairs": len(ladder[k]),
                    "capability_mean": cap_by[k]["mean"], "capability_sd": cap_by[k]["sd"]} for k in rungs],
        "recipe": recipe(b),
        "recipe_hash": recipe_hash(b),
        "grids": {"lr_C": c["lr_C"], "additive_C": c["lr_C"], "svm_C": c["svm_C"], "svm_gamma": c["svm_gamma"],
                  "svm_fit_timeout_s": timeout},
        "predictions": predicted_rungs(b, make_design(b), rungs),
        "classical": {f"{t}|{s}": {"lr": have[(t, s)]["lr"]["test_acc"], "svm": have[(t, s)]["svm"]["test_acc"],
                                   "additive": have[(t, s)]["additive"]["test_acc"],
                                   "svm_lr_gap": have[(t, s)]["svm_lr_gap"],
                                   "interaction_gap": have[(t, s)]["interaction_gap"],
                                   "selected": {m: have[(t, s)][m]["params"] for m in ("lr", "svm", "additive")}}
                      for t, s in sorted(need)},
        "timed_out_svm_fits": {f"{t}|{s}": {"count": len(have[(t, s)]["svm"].get("timed_out", [])),
                                            "fits": have[(t, s)]["svm"].get("timed_out", [])} for t, s in sorted(need)},
        "classical_means": {t: {k: float(np.mean([have[(t, int(s))][k] for s in b["seeds"]]))
                                for k in ("svm_lr_gap", "interaction_gap")} for t in b["data"]["tasks"]},
        "additive_ceiling": {t: ceilings[t]["ceiling_acc"] for t in b["data"]["tasks"]},
    }
    return entry, grid_rows


def write_lock(cfg: dict) -> None:
    if cfg["_config_path"] != cfg["lock_configs"][0]:
        raise RuntimeError(f"the lock is written from {cfg['lock_configs'][0]} (the first entry of lock_configs)")
    path = lock_path(cfg)
    if path.exists():
        raise RuntimeError(f"{rel(path)} already exists; it is never overwritten (move it aside only if no main run exists)")
    blocks = block_configs(cfg)
    pending = [b["_config_path"] for b in blocks if b.get("recipe_pending")]
    if pending:
        raise RuntimeError(f"configs marked recipe_pending: {pending}; set their recipe first")
    weights = [weight_vector(b).tolist() for b in blocks]
    if any(w != weights[0] for w in weights):
        raise RuntimeError("the weight vector differs between blocks")

    cap_path = stage_dir(cfg) / "capability.json"
    if not cap_path.exists():
        raise RuntimeError(f"run the capability subcommand on {cfg['_config_path']} first")
    cap = read_json(cap_path)
    if cap["n_samples"] != int(cfg["capability"]["n_samples"]) or cap["seed"] != int(cfg["capability"]["seed"]):
        raise RuntimeError("capability.json was made with other capability settings; rerun the capability subcommand")
    cap_by = {r["rung"]: r for r in cap["rungs"]}

    entries, grid_rows = {}, []
    for b in blocks:
        entries[b["block"]], rows = _block_payload(b, cap_by)
        grid_rows += rows
    g_head, g_rows, e_head, e_rows = grid_tables(cfg, grid_rows)
    grid_csv, edge_csv = path.parent / "classical_grid_val.csv", path.parent / "classical_grid_edges.csv"
    write_csv(grid_csv, g_head, g_rows)
    write_csv(edge_csv, e_head, e_rows)

    a = cfg["analysis"]
    tasks = [t for e in entries.values() for t in e["tasks"]]
    preds = {t: p for e in entries.values() for t, p in e["predictions"].items()}
    int_tasks = [t for t in tasks if preds[t]["interaction_order"] is not None]
    excl = list(a.get("sensitivity_exclude_tasks", []))
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "text": cfg["lock_text"],
        "weights": weights[0],
        "weights_seed": cfg["data"]["weights_seed"],
        "config_hashes": {e["config_path"]: e["config_hash"] for e in entries.values()},
        "blocks": entries,
        "tolerance_rule": {
            "ordering": "rungs ordered by measured capability (mean Meyer-Wallach Q), ties by rung index",
            "best": "rung with the highest mean test accuracy over the main seeds",
            "tolerance": f"max(sample SD (ddof=1) of the best rung's test accuracies, {a['tolerance_min_points']} accuracy points)",
            "required": "the lowest-capability rung whose mean test accuracy >= best mean - tolerance",
            "learnability_floor": a["learnability_floor"],
            "sensitivity_min_points": a["sensitivity_points"],
            "applies_to": "every task of every block",
            "not_learned": (f"a task whose best rung's mean test accuracy is below {a['learnability_floor']} is flagged "
                            "'not learned': it is excluded from H2's Spearman and listed separately next to the H1 table "
                            "(it counts neither as a match nor as a miss). Every other task enters H1; every other int_r "
                            "task enters H2 (add_curved has no interaction order r, so it enters H1 and H3 only)."),
        },
        "hypotheses": {
            "scope": f"one confirmatory set: every task of every block ({', '.join(tasks)})",
            "H1": ("required rung = predicted rung for each learned task ("
                   + ", ".join(f"{t}: rung {preds[t]['predicted_rung']}" for t in tasks) + "); not-learned tasks listed separately"),
            "H2": (f"Spearman(required rung, r) >= {a['h2_min_spearman']} over the learned int_r tasks "
                   f"({', '.join(int_tasks)}); not-learned tasks excluded"),
            "H3": (f"add_curved: mean svm_lr_gap > that of int_2, |mean interaction_gap| <= "
                   f"{a['h3_max_abs_interaction_gap_points']} points, required rung = 0"),
        },
        "exploratory_not_locked": [
            (f"the H1 count and H2 recomputed without {', '.join(excl)}" if excl else "none excluded"),
            "the required rung with a minimum tolerance of " + ", ".join(map(str, a["sensitivity_points"])) + " points",
            f"best-of-seeds required rung: per rung the maximum test accuracy over seeds, tolerance "
            f"{a['best_of_seeds_tolerance_points']} points, with the number of seeds at the required rung within it",
            "correlations of the required rung with svm_lr_gap and interaction_gap",
            f"per cell of multi-initialization blocks: initializations that escaped the plateau (validation accuracy "
            f">= {a['escape_val_acc']}) and epochs run",
        ],
        "classical_grids": {
            "edge_tie_points": cfg["classical"]["edge_tie_points"],
            "files": {rel(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in (grid_csv, edge_csv)},
            "true_edges": sum(1 for e in e_rows if e[-1] == "true edge"),
            "tie_driven_edges": sum(1 for e in e_rows if e[-1] == "tie-driven"),
            "timed_out_svm_fits_total": sum(v["count"] for e in entries.values() for v in e["timed_out_svm_fits"].values()),
        },
    }
    write_json(path, payload)
    write_json(path.parent / "weights.json", {"weights": payload["weights"], "weights_seed": payload["weights_seed"]})
    print(f"wrote {rel(path)}, {rel(grid_csv)}, {rel(edge_csv)}")
    for name, e in entries.items():
        n_to = sum(v["count"] for v in e["timed_out_svm_fits"].values())
        print(f"  {name} ({e['config_path']}, {len(e['tasks'])} tasks x {len(e['ladder'])} rungs x {len(e['seeds'])} seeds; "
              f"{n_to} timed-out SVM fit(s)):")
        for t, p in e["predictions"].items():
            print(f"    {t:10s} predicted rung {p['predicted_rung']}"
                  + (f" (spec rung {p['predicted_rung_spec']} is not on the ladder)" if p["predicted_rung"] != p["predicted_rung_spec"] else ""))
    print("\nNow commit the lock before any main run (run these yourself, from the repository root):")
    print("  git add synthetic_study")
    print('  git commit -m "Synthetic study: lock predictions before the main run"')
    print("  git tag synthetic-lock-v1")


def require_lock(cfg: dict) -> dict:
    """The lock entry of this config's block, merged with the shared lock fields; refuses on any mismatch."""
    path = lock_path(cfg)
    if not path.exists():
        raise RuntimeError(f"no lock at {rel(path)}: run the lock subcommand first")
    lock = read_json(path)
    block = lock.get("blocks", {}).get(cfg.get("block"))
    if block is None:
        raise RuntimeError(f"the lock has no {cfg.get('block')!r} block")
    if block["config_path"] != cfg["_config_path"]:
        raise RuntimeError(f"the lock's {cfg['block']} block belongs to {block['config_path']}, not {cfg['_config_path']}")
    if block["config_hash"] != config_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']} changed after the lock was written (config hash mismatch); "
                           "the config is frozen once the lock exists")
    return {**{k: v for k, v in lock.items() if k != "blocks"}, **block}
