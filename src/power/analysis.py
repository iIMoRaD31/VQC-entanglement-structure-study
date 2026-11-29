"""power analyze: results/power/analysis.md (+ analysis.json, tables/, figures/).

Locked predictions first (D1, D2, F1, F2, wording from the lock), each evaluated only when every one of
its cells is present (otherwise "withheld"); then the descriptive tables, labelled as such: exact recovery,
pair recall and precision by (n_train, p, w); the null tasks' false-positive rate by (n_train, p); the
weakest reliably detected w for each (n_train, p); the native models' test accuracies; the frequency
check (headroom per task, accuracies by k and group setting, SVM and HGB references, the detector's
output at k = 1). One figure: exact-recovery rate against n_train, one line per p, one panel per w.

power_summary / power_line are also used by the real-task analysis (src.real.analysis) for its
"detection power" line per task.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import config_hash, markdown_table, read_jsonl, rel, stage_dir, write_csv, write_json
from .freqcheck import NATIVE_FILE, SVM_FILE, SETTINGS, freq_cells
from .sweep import SWEEP_FILE, w_key

PTS = 100.0
P_COLORS = ["#86b6ef", "#5598e7", "#256abf", "#104281"]      # one hue, light -> dark with p (validated ordinal ramp)
P_MARKERS = ["o", "s", "^", "D"]


def _fmt_w(w) -> str:
    return "-" if w is None else f"{float(w):.2f}"


def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, g)) + "}" for g in groups) or "none"


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _pm(v, digits=1) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    m = float(np.mean(v))
    return f"{m:.{digits}f}" + (f" ± {float(np.std(v, ddof=1)):.{digits}f}" if len(v) > 1 else "")


# ----------------------------------------------------------------------------- sweep summaries

def sweep_rows(cfg: dict) -> list:
    h = config_hash(cfg)
    return [r for r in read_jsonl(stage_dir(cfg) / SWEEP_FILE) if r.get("config_hash") == h]


def power_summary(cfg: dict, rows: list | None = None) -> dict:
    """Cell statistics of the sweep: cells[(n, p, w)] for the interaction tasks, null[(n, p)] for the null tasks."""
    rows = sweep_rows(cfg) if rows is None else rows
    sw, a = cfg["sweep"], cfg["analysis"]
    ns = [int(v) for v in sw["n_train"]]
    ps = [round(float(v), 6) for v in sw["flip_p"]]
    ws = [w_key(v) for v in sw["shares"]]
    n_int = len(cfg["tasks"]["interaction"]) * len(sw["seeds"])
    n_null = len(cfg["tasks"]["null_tasks"]) * len(sw["seeds"])
    cells, null = {}, {}
    for n in ns:
        for p in ps:
            for w in ws:
                rs = [r for r in rows if r["family"] == "interaction" and r["n_train"] == n and round(r["p"], 6) == p
                      and r["w"] == w]
                cells[(n, p, w)] = {"exact": sum(r["exact"] for r in rs), "of": len(rs), "expected": n_int,
                                    "recall": _mean([r["pair_recall"] for r in rs]),
                                    "precision": _mean([r["pair_precision"] for r in rs]),
                                    "n_accepted": _mean([r["n_accepted"] for r in rs]),
                                    "acc": {m: _mean([r["models"][m]["test_acc"] for r in rs]) for m in ("additive", "detected", "true")},
                                    "acc_clean": {m: _mean([r["models"][m]["test_acc_clean"] for r in rs])
                                                  for m in ("additive", "detected", "true")}}
            rs = [r for r in rows if r["family"] == "null" and r["n_train"] == n and round(r["p"], 6) == p]
            null[(n, p)] = {"with_terms": sum(r["any_term"] for r in rs), "of": len(rs), "expected": n_null}
    complete = all(c["of"] == c["expected"] for c in cells.values()) and all(c["of"] == c["expected"] for c in null.values())
    return {"n_train": ns, "flip_p": ps, "shares": ws, "cells": cells, "null": null, "complete": complete,
            "min_exact": int(a["reliable_min_exact"]), "n_rows": len(rows)}


def weakest_reliable(summary: dict, n: int, p: float) -> dict:
    """{w_star, per_w, complete}: the smallest grid share w such that w and every larger share are reliably
    detected at (n, p) (None if the largest share is not)."""
    per_w, w_star, still = {}, None, True
    complete = True
    for w in sorted(summary["shares"], reverse=True):
        c = summary["cells"][(n, round(float(p), 6), w)]
        ok = c["of"] == c["expected"] and c["exact"] >= summary["min_exact"]
        complete = complete and c["of"] == c["expected"]
        per_w[w] = {"exact": c["exact"], "of": c["of"], "reliable": ok}
        if still and ok:
            w_star = w
        else:
            still = False
    return {"w_star": w_star, "per_w": per_w, "complete": complete}


def power_line(summary: dict, n_train: int, p_eq: float) -> dict:
    """The sweep cell nearest a real task: the largest grid n <= n_train and the smallest grid p >= p_eq."""
    ns = [n for n in summary["n_train"] if n <= int(n_train)]
    ps = [p for p in summary["flip_p"] if p >= float(p_eq) - 1e-12]
    if not ns or not ps:
        why = (f"n_train {n_train} is below the smallest grid n_train {min(summary['n_train'])}" if not ns else
               f"p_eq {p_eq:.3f} is above the largest grid p {max(summary['flip_p'])}")
        return {"cell": None, "text": f"the sweep does not cover this task ({why})"}
    n, p = max(ns), min(ps)
    wr = weakest_reliable(summary, n, p)
    nl = summary["null"][(n, p)]
    fp = nl["with_terms"] / nl["of"] if nl["of"] else float("nan")
    if not wr["complete"] or nl["of"] != nl["expected"]:
        return {"cell": (n, p), "text": f"sweep cell (n_train {n}, p {p:.2f}) is incomplete; no statement yet"}
    if wr["w_star"] is None:
        text = (f"at the nearest sweep cell (n_train {n}, p {p:.2f}) no grid share was reliably detected "
                f"(w = {max(summary['shares']):.2f}: {wr['per_w'][max(summary['shares'])]['exact']} of "
                f"{wr['per_w'][max(summary['shares'])]['of']} exact); false-positive rate on null tasks "
                f"{nl['with_terms']} of {nl['of']}; a null detection excludes no grid share")
    else:
        text = (f"at the nearest sweep cell (n_train {n}, p {p:.2f}) the weakest reliably detected share is "
                f"w* = {wr['w_star']:.2f}; false-positive rate on null tasks {nl['with_terms']} of {nl['of']} "
                f"({fp * PTS:.0f}%); a null detection excludes interactions with share >= {wr['w_star']:.2f}")
    return {"cell": (n, p), "w_star": wr["w_star"], "fp": fp, "text": text}


# ----------------------------------------------------------------------------- frequency-check summaries

def freq_rows(cfg: dict) -> tuple:
    h, d = config_hash(cfg), stage_dir(cfg)
    nat = {(r["task"], r["seed"]): r for r in read_jsonl(d / NATIVE_FILE) if r.get("config_hash") == h}
    svm = {(r["task"], r["seed"]): r for r in read_jsonl(d / SVM_FILE) if r.get("config_hash") == h}
    return nat, svm


def task_headroom(cfg: dict, nat: dict, task: str, setting: str = "detected") -> dict:
    seeds = [int(s) for s in cfg["freq_check"]["seeds"]]
    vals = {s: nat[(task, s)]["headroom_points"][setting] for s in seeds if (task, s) in nat}
    return {"per_seed": vals, "mean": _mean(list(vals.values())), "complete": len(vals) == len(seeds)}


# Column order of the per-task headroom table: (group setting, column label). The label and the values of each
# column come from the same entry, so they cannot be swapped. Fix of 2026-11-28: the table used to take its
# values in SETTINGS order (additive, detected, true) under labels in another order (detected, additive, true),
# so the first two columns showed each other's numbers; the locked F1 / F2 evaluation was not affected.
HEADROOM_COLUMNS = (("detected", "with detected groups (locked)"), ("additive", "additive only"),
                    ("true", "with true groups"))


def headroom_task_table(cfg: dict, nat: dict) -> tuple:
    """(header, rows) of the per-task headroom table: mean ± SD over the seeds of each group setting."""
    head = ["task"] + [label for _, label in HEADROOM_COLUMNS]
    rows = []
    for t in cfg["freq_check"]["tasks"]:
        rows.append([t] + [_pm(list(task_headroom(cfg, nat, t, st)["per_seed"].values()), 2) for st, _ in HEADROOM_COLUMNS])
    return head, rows


# ----------------------------------------------------------------------------- the command

def evaluate_predictions(cfg: dict, summary: dict, nat: dict) -> dict:
    a = cfg["analysis"]
    out = {}
    d1 = a["d1"]
    c = summary["cells"][(int(d1["n_train"]), round(float(d1["p"]), 6), w_key(d1["w"]))]
    out["D1"] = ({"status": "PASS" if c["exact"] >= int(d1["min_exact"]) else "FAIL",
                  "detail": f"exact in {c['exact']} of {c['of']} cells (need >= {d1['min_exact']})"}
                 if c["of"] == c["expected"] else {"status": "withheld", "detail": f"{c['of']} of {c['expected']} cells done"})
    nulls = list(summary["null"].values())
    done, expected = sum(v["of"] for v in nulls), sum(v["expected"] for v in nulls)
    k = sum(v["with_terms"] for v in nulls)
    out["D2"] = ({"status": "PASS" if k <= int(a["d2"]["max_cells"]) else "FAIL",
                  "detail": f"{k} of {done} null-task cells accepted a term (allowed <= {a['d2']['max_cells']})"}
                 if done == expected else {"status": "withheld", "detail": f"{done} of {expected} null cells done"})
    f1 = task_headroom(cfg, nat, a["f1"]["task"])
    out["F1"] = ({"status": "PASS" if f1["mean"] >= float(a["f1"]["min_points"]) - 1e-9 else "FAIL",
                  "detail": f"{a['f1']['task']}: headroom {f1['mean']:+.2f} points (need >= {a['f1']['min_points']})"}
                 if f1["complete"] else {"status": "withheld", "detail": f"{len(f1['per_seed'])} seeds done"})
    hs = {t: task_headroom(cfg, nat, t) for t in a["f2"]["tasks"]}
    if all(h["complete"] for h in hs.values()):
        bad = [t for t, h in hs.items() if h["mean"] > float(a["f2"]["max_points"]) + 1e-9]
        out["F2"] = {"status": "FAIL" if bad else "PASS",
                     "detail": "; ".join(f"{t} {h['mean']:+.2f}" for t, h in hs.items()) + f" points (allowed <= "
                               f"{a['f2']['max_points']})" + (f"; above: {', '.join(bad)}" if bad else "")}
    else:
        out["F2"] = {"status": "withheld", "detail": "frequency check incomplete"}
    return out


def _figure(cfg: dict, summary: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ws = sorted(summary["shares"], reverse=True)
    fig, axes = plt.subplots(1, len(ws), figsize=(3.6 * len(ws), 3.3), sharey=True, squeeze=False)
    ns = summary["n_train"]
    for ax, w in zip(axes[0], ws):
        for i, p in enumerate(summary["flip_p"]):
            ys = []
            for n in ns:
                c = summary["cells"][(n, p, w)]
                ys.append(c["exact"] / c["of"] if c["of"] else np.nan)
            ax.plot(ns, ys, color=P_COLORS[i % len(P_COLORS)], marker=P_MARKERS[i % len(P_MARKERS)], markersize=5,
                    linewidth=2, label=f"p = {p:.2f}")
        ax.axhline(summary["min_exact"] / (len(cfg["tasks"]["interaction"]) * len(cfg["sweep"]["seeds"])),
                   color="#8a8986", linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"interaction share w = {w:.2f}", fontsize=9, color="#3d3d3a")
        ax.set_xlabel("training points", fontsize=8, color="#3d3d3a")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#3d3d3a", labelsize=8)
        ax.grid(True, color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("exact-recovery rate (of 12 cells)", fontsize=8, color="#3d3d3a")
    axes[0][-1].legend(fontsize=7, frameon=False, loc="lower right", title="label-flip probability", title_fontsize=7)
    fig.text(0.01, 0.01, "Dashed line: the 'reliably detected' threshold (9 of 12).", fontsize=7, color="#6b6a66")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyze_power(cfg: dict) -> None:
    from .locking import require_power_lock
    lock = require_power_lock(cfg)
    d = stage_dir(cfg)
    tdir, fdir = d / "tables", d / "figures"
    rows = sweep_rows(cfg)
    summary = power_summary(cfg, rows)
    nat, svm = freq_rows(cfg)
    preds = evaluate_predictions(cfg, summary, nat)
    sw = cfg["sweep"]
    ws = sorted(summary["shares"], reverse=True)
    partial = not summary["complete"] or len(nat) < len(freq_cells(cfg)) or len(svm) < len(freq_cells(cfg))
    lines = [f"# Power study analysis ({cfg['_config_path']})" + (": PARTIAL" if partial else ""), "",
             f"Lock: `{cfg['lock_path']}` (created {lock['created_utc']}). Sweep rows: {summary['n_rows']} of "
             f"{lock['plan']['detections']}; frequency check: {len(nat)} of {len(freq_cells(cfg))} (task, seed) cells "
             f"(native models), {len(svm)} (SVM). Accuracies in %.", "",
             "## Locked predictions", "",
             markdown_table(["prediction", "result", "detail"], [[k, v["status"], v["detail"]] for k, v in preds.items()]), "",
             "Locked wording: " + " ".join(f"**{k}** {lock['predictions']['text'][k]}" for k in preds), "",
             "How the code evaluates them: " + " ".join(f"**{k}** {lock['predictions']['operationalization'][k]}"
                                                        for k in preds), ""]

    # descriptive: sweep
    lines += ["## Descriptive (not locked): detector power", "",
              f"Interaction tasks {', '.join(cfg['tasks']['interaction'])}, seeds {sw['seeds']}: 12 (task, seed) cells per "
              "(n_train, p, w). Entries: exact recoveries of 12.", ""]
    head = ["n_train", "p"] + [f"w = {w:.2f}" for w in ws]
    rows_t, csv_rows = [], []
    for n in summary["n_train"]:
        for p in summary["flip_p"]:
            r = [n, f"{p:.2f}"]
            for w in ws:
                c = summary["cells"][(n, p, w)]
                r.append(f"{c['exact']}/{c['of']}" + ("" if c["of"] == c["expected"] else f" (of {c['expected']})"))
                csv_rows.append([n, p, w, c["exact"], c["of"], c["recall"], c["precision"], c["n_accepted"],
                                 c["acc"]["additive"], c["acc"]["detected"], c["acc"]["true"], c["acc_clean"]["additive"],
                                 c["acc_clean"]["detected"], c["acc_clean"]["true"]])
            rows_t.append(r)
    lines += [markdown_table(head, rows_t), ""]
    write_csv(tdir / "power_cells.csv", ["n_train", "p", "w", "exact", "of", "pair_recall_mean", "pair_precision_mean",
                                         "accepted_mean", "acc_additive", "acc_detected", "acc_true", "acc_clean_additive",
                                         "acc_clean_detected", "acc_clean_true"], csv_rows)
    lines += ["Pair recall / pair precision (means over cells; precision over cells with a detection):", ""]
    rows_t = []
    for n in summary["n_train"]:
        for p in summary["flip_p"]:
            rows_t.append([n, f"{p:.2f}"] + [
                ("n/a" if summary["cells"][(n, p, w)]["recall"] is None else f"{summary['cells'][(n, p, w)]['recall'] * PTS:.0f}")
                + " / " +
                ("n/a" if summary["cells"][(n, p, w)]["precision"] is None else f"{summary['cells'][(n, p, w)]['precision'] * PTS:.0f}")
                for w in ws])
    lines += [markdown_table(head, rows_t), ""]
    lines += ["### Weakest reliably detected w and false positives", "",
              f"Reliably detected: exact in at least {summary['min_exact']} of 12 cells. w* = the smallest grid share such "
              "that it and every larger share are reliably detected. False positives: null-task cells (null_native, "
              "null_curved x 3 seeds = 6 per (n_train, p)) with any accepted term.", ""]
    rows_t, csv_rows = [], []
    for n in summary["n_train"]:
        for p in summary["flip_p"]:
            wr = weakest_reliable(summary, n, p)
            nl = summary["null"][(n, p)]
            rows_t.append([n, f"{p:.2f}", "none" if wr["w_star"] is None else f"{wr['w_star']:.2f}",
                           f"{nl['with_terms']}/{nl['of']}" + ("" if nl["of"] == nl["expected"] else f" (of {nl['expected']})")])
            csv_rows.append([n, p, wr["w_star"], nl["with_terms"], nl["of"]])
    lines += [markdown_table(["n_train", "p", "weakest reliable w", "null cells with a term"], rows_t), ""]
    write_csv(tdir / "weakest_reliable_w.csv", ["n_train", "p", "w_star", "null_with_terms", "null_of"], csv_rows)
    lines += ["### Native model test accuracy (labels with the same noise; means over cells)", "",
              "(a) additive only, (b) additive + detected groups, (c) additive + true groups; the detector's model "
              "settings, fitted on the training prefix. Clean-label accuracies are in `tables/power_cells.csv`.", ""]
    rows_t = []
    for n in summary["n_train"]:
        for p in summary["flip_p"]:
            for w in ws:
                c = summary["cells"][(n, p, w)]
                rows_t.append([n, f"{p:.2f}", f"{w:.2f}"] + ["n/a" if c["acc"][m] is None else f"{c['acc'][m] * PTS:.1f}"
                                                            for m in ("additive", "detected", "true")])
    lines += [markdown_table(["n_train", "p", "w", "(a) additive", "(b) detected", "(c) true"], rows_t), ""]
    if rows:
        _figure(cfg, summary, fdir / "exact_recovery.png")
        lines += ["Figure: `figures/exact_recovery.png` (exact-recovery rate against n_train; one line per p, one panel "
                  "per w).", ""]

    # descriptive: frequency check
    fc = cfg["freq_check"]
    ks = [int(k) for k in fc["ks"]]
    lines += ["## Frequency check", "",
              f"Tasks {', '.join(fc['tasks'])}; seeds {fc['seeds']}; train / validation / test "
              f"{fc['n_train']} / {fc['n_val']} / {fc['n_test']}; no label noise. Headroom = max(acc k = 2, k = 3) - acc "
              "k = 1 (points), with the same groups; the locked version uses the groups the k = 1 detector found.", ""]
    head = ["task", "seed", "detected (k = 1)", "exact"] + [f"k = {k} {s}" for s in SETTINGS for k in ks] + \
           ["headroom detected", "headroom additive", "headroom true", "SVM", "HGB"]
    rows_t, csv_rows = [], []
    for t in fc["tasks"]:
        for s in [int(v) for v in fc["seeds"]]:
            r = nat.get((t, s))
            sv = svm.get((t, s))
            if r is None:
                rows_t.append([t, s, "missing"] + [""] * (len(head) - 3))
                continue
            accs = [f"{r['native'][f'k{k}'][st]['test_acc'] * PTS:.1f}" for st in SETTINGS for k in ks]
            hr = r["headroom_points"]
            row = [t, s, _g(r["detected_groups"]), "yes" if r["exact"] else "no"] + accs + \
                  [f"{hr['detected']:+.2f}", f"{hr['additive']:+.2f}", f"{hr['true']:+.2f}",
                   "n/a" if sv is None else f"{sv['svm']['test_acc'] * PTS:.1f}", f"{r['hgb']['test_acc'] * PTS:.1f}"]
            rows_t.append(row)
            csv_rows.append(row)
    lines += [markdown_table(head, rows_t), ""]
    write_csv(tdir / "frequency_check.csv", head, csv_rows)
    head_t, rows_t = headroom_task_table(cfg, nat)
    lines += ["Headroom per task, mean ± SD over seeds (points):", "", markdown_table(head_t, rows_t), ""]
    lines += ["### Detector output at k = 1 on the frequency-check tasks (descriptive)", ""]
    rows_t = []
    for t in fc["tasks"]:
        for s in [int(v) for v in fc["seeds"]]:
            r = nat.get((t, s))
            if r is None:
                continue
            acc = "; ".join(f"{{{','.join(map(str, a_['candidate']))}}} {a_['mean_improvement']:.4f} ± {a_['se']:.4f}"
                            for a_ in r["accepted"]) or "none"
            br = r["best_rejected"]
            rej = "-" if br is None else (f"{{{','.join(map(str, br['candidate']))}}} {br['mean_improvement']:.4f} "
                                          f"(threshold {br['threshold']:.4f})")
            rows_t.append([t, s, _g(r["true_groups"]), _g(r["detected_groups"]), acc, rej])
    lines += [markdown_table(["task", "seed", "true groups", "detected", "accepted (mean improvement ± SE)",
                              "best rejected"], rows_t), ""]
    lines += ["## Notes", "",
              "- The power figures describe synthetic tasks with uniform inputs and native (cos x) interactions; they "
              "transfer to other data only approximately.",
              "- Everything except D1, D2, F1 and F2 is descriptive.", ""]
    name = "analysis_PARTIAL.md" if partial else "analysis.md"
    (d / name).write_text("\n".join(lines), encoding="utf-8")
    write_json(d / "analysis.json", {"predictions": preds, "partial": partial,
                                      "weakest_reliable_w": {f"{n}|{p}": weakest_reliable(summary, n, p)["w_star"]
                                                             for n in summary["n_train"] for p in summary["flip_p"]}})
    print(f"wrote {rel(d / name)}" + (" (PARTIAL: some cells are missing)" if partial else ""))
    for k, v in preds.items():
        print(f"  {k}: {v['status']}  {v['detail']}")
