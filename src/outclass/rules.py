"""Decision rules of the out-of-class study (pure functions; accuracies as fractions, thresholds in points).

Label mean of a task = the mean over the seeds where the label exists of its test accuracy (labels sharing a run
share its accuracies; mismatched exists only on seeds with a non-empty detection and a constructible list).
  O1  a task meets it if mismatched exists and mean(detected) - mean(none) >= o1.min_gain_points and
      mean(detected) - mean(mismatched) >= o1.min_gain_points; O1 holds if >= o1.min_tasks tasks meet it.
  O2  ceiling (b) = mean over seeds of the k = 1 native model with the detected groups (frozen in the lock); a task
      meets it if mean(detected) >= mean(b) - o2.max_gap_points; O2 holds if >= o2.min_tasks tasks meet it.
  O3  a task meets it if mean(detected) > mean(ring); O3 holds if >= o3.min_tasks tasks meet it.
  O4  a task meets it if mismatched exists and mean(mismatched) - mean(none) <= o4.max_gain_points; O4 holds if
      every interaction task meets it.
A 1e-9 allowance (in fractions) absorbs float rounding at the thresholds.
Outcome: (i) O1 and O2 hold; (ii) O1 holds and O2 fails; (iii) O1 fails.
"""
from __future__ import annotations

import numpy as np

PTS = 100.0
EPS = 1e-9


def label_means(acc_task: dict) -> dict:
    """{label: mean} over the seeds present; acc_task = {label: {seed: acc}}."""
    return {lb: float(np.mean(list(v.values()))) for lb, v in acc_task.items() if v}


def evaluate(acc: dict, ceiling_b: dict, tasks: list, a: dict) -> dict:
    """acc = {task: {label: {seed: acc}}}; ceiling_b = {task: mean (b)}; a = the config's analysis section."""
    g1, n1 = float(a["o1"]["min_gain_points"]) / PTS, int(a["o1"]["min_tasks"])
    g2, n2 = float(a["o2"]["max_gap_points"]) / PTS, int(a["o2"]["min_tasks"])
    n3 = int(a["o3"]["min_tasks"])
    g4 = float(a["o4"]["max_gain_points"]) / PTS
    rows = {}
    for t in tasks:
        m = label_means(acc.get(t, {}))
        det, none, mis, ring = m.get("detected"), m.get("none"), m.get("mismatched"), m.get("ring")
        b = ceiling_b.get(t)
        r = {"task": t, "detected": det, "none": none, "mismatched": mis, "ring": ring, "ceiling_b": b,
             "mismatched_seeds": len(acc.get(t, {}).get("mismatched", {}))}
        r["det_minus_none"] = None if det is None or none is None else det - none
        r["det_minus_mis"] = None if det is None or mis is None else det - mis
        r["det_minus_ring"] = None if det is None or ring is None else det - ring
        r["mis_minus_none"] = None if mis is None or none is None else mis - none
        r["det_minus_b"] = None if det is None or b is None else det - b
        r["o1"] = (r["det_minus_none"] is not None and r["det_minus_mis"] is not None
                   and r["det_minus_none"] >= g1 - EPS and r["det_minus_mis"] >= g1 - EPS)
        r["o2"] = r["det_minus_b"] is not None and r["det_minus_b"] >= -g2 - EPS
        r["o3"] = r["det_minus_ring"] is not None and r["det_minus_ring"] > 0.0
        r["o4"] = r["mis_minus_none"] is not None and r["mis_minus_none"] <= g4 + EPS
        rows[t] = r
    k = {o: sum(rows[t][o] for t in tasks) for o in ("o1", "o2", "o3", "o4")}
    preds = {"O1": {"passed": k["o1"] >= n1, "count": k["o1"], "need": n1},
             "O2": {"passed": k["o2"] >= n2, "count": k["o2"], "need": n2},
             "O3": {"passed": k["o3"] >= n3, "count": k["o3"], "need": n3},
             "O4": {"passed": k["o4"] == len(tasks), "count": k["o4"], "need": len(tasks)}}
    return {"rows": rows, "predictions": preds, "outcome": outcome(preds["O1"]["passed"], preds["O2"]["passed"])}


def outcome(o1: bool, o2: bool) -> str:
    if o1 and o2:
        return "i"
    if o1:
        return "ii"
    return "iii"


def failing_tasks(result: dict, tasks: list) -> list:
    """The repair rule: the tasks whose O1 or O2 condition fails, in config order."""
    return [t for t in tasks if not (result["rows"][t]["o1"] and result["rows"][t]["o2"])]
