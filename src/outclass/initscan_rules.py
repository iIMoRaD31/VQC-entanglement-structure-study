"""Locked reading rules W1-W5 of the initialisation scan (pure functions; accuracies as fractions, thresholds in
points). They decide the wording of the conclusion; they are not predictions of an outcome.

Selection: per (task, seed, topology, arm) the n_inits trainings; the selected one has the lowest validation loss
(the earliest initialisation on ties, src.vqc.choose_init); its test accuracy is the cell's result. A cell counts
only when every initialisation is present.
Means: over the seeds of the selected test accuracy; a rule whose inputs miss a seed cannot be evaluated (the
reason is reported).
For each task of rules.tasks, with small = the reference arm and best = max over the other arms of detected (the
earlier arm in config order on ties) and ceiling = the out-of-class lock's ceiling (b):
  W1  best >= small + gain and best >= ceiling - ceiling_gap
  W2  best >= small + gain and best <  ceiling - ceiling_gap
  W3  best <  small + gain                                   (exactly one of W1, W2, W3 holds)
  W4  in the arm that gave best: detected - mismatched >= placement
For rules.control_task: W5  |arm - small| <= control for every other arm, detected only.
A 1e-9 allowance absorbs float rounding at the thresholds.
"""
from __future__ import annotations

import numpy as np

from ..vqc import choose_init

PTS = 100.0
EPS = 1e-9


def selections(rows: list, n_inits: int) -> dict:
    """{(task, topology, arm): {seed: {...}}} for every complete (task, seed, topology, arm)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], int(r["seed"]), r["topology"], r["arm"]), {})[int(r["init_index"])] = r
    out = {}
    for (t, s, topo, arm), by in groups.items():
        if sorted(by) != list(range(int(n_inits))):
            continue
        inits = [by[j] for j in range(int(n_inits))]
        j = choose_init(inits)
        out.setdefault((t, topo, arm), {})[s] = {
            "selected": float(inits[j]["test_acc"]), "selected_init": j, "selected_val_loss": float(inits[j]["val_loss"]),
            "inits": [float(r["test_acc"]) for r in inits], "val_loss": [float(r["val_loss"]) for r in inits],
            "grad1": [float(r["grad_norm_epoch1"]) for r in inits], "epochs": [int(r["epochs_run"]) for r in inits],
            "hit_max": [bool(r["hit_max_epochs"]) for r in inits]}
    return out


def seed_mean(sel: dict, task: str, topo: str, arm: str, seeds: list) -> tuple:
    """(mean of the selected test accuracy over the seeds, missing seeds)."""
    cell = sel.get((task, topo, arm), {})
    missing = [s for s in seeds if s not in cell]
    if missing:
        return None, missing
    return float(np.mean([cell[s]["selected"] for s in seeds])), []


def evaluate(sel: dict, ceilings: dict, rules: dict, arms: list, reference: str, seeds: list) -> dict:
    gain, gap = float(rules["gain_points"]) / PTS, float(rules["ceiling_gap_points"]) / PTS
    place, control = float(rules["placement_points"]) / PTS, float(rules["control_points"]) / PTS
    others = [a for a in arms if a != reference]
    out = {"tasks": {}, "control": None}
    for t in rules["tasks"]:
        r = {"task": t, "ceiling": ceilings.get(t)}
        vals, why = {}, []
        for a in arms:
            vals[a], miss = seed_mean(sel, t, "detected", a, seeds)
            if miss:
                why.append(f"detected / {a} lacks seeds {miss}")
        r["detected"] = vals
        if why or r["ceiling"] is None:
            r.update({"reading": None, "W4": None,
                      "reason": "; ".join(why) or "no ceiling (b) in the out-of-class lock"})
            out["tasks"][t] = r
            continue
        best_arm = max(others, key=lambda a: (vals[a], -others.index(a)))
        best, small = vals[best_arm], vals[reference]
        r.update({"best_arm": best_arm, "best": best, "small": small, "best_minus_small": best - small,
                  "best_minus_ceiling": best - r["ceiling"]})
        if best >= small + gain - EPS:
            r["reading"] = "W1" if best >= r["ceiling"] - gap - EPS else "W2"
        else:
            r["reading"] = "W3"
        mis, miss = seed_mean(sel, t, "mismatched", best_arm, seeds)
        r["mismatched_best_arm"] = mis
        if miss:
            r["W4"], r["W4_reason"] = None, f"mismatched / {best_arm} lacks seeds {miss}"
        else:
            r["det_minus_mis"] = best - mis
            r["W4"] = best - mis >= place - EPS
        out["tasks"][t] = r
    ct = rules["control_task"]
    c = {"task": ct}
    vals, why = {}, []
    for a in arms:
        vals[a], miss = seed_mean(sel, ct, "detected", a, seeds)
        if miss:
            why.append(f"detected / {a} lacks seeds {miss}")
    c["detected"] = vals
    if why:
        c.update({"W5": None, "reason": "; ".join(why)})
    else:
        c["diff"] = {a: vals[a] - vals[reference] for a in others}
        c["W5"] = all(abs(d) <= control + EPS for d in c["diff"].values())
    out["control"] = c
    return out
