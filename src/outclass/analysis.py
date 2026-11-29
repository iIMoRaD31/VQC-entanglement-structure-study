"""analyze: results/outclass_main/analysis.md (+ analysis.json, tables/, figures/); repair report.

Order: the locked predictions O1-O4 with the locked wording and how the code evaluates them, evaluated only when
every locked run is present (otherwise only a table labelled PARTIAL is written); the per-task conditions; the
outcome paragraph chosen by rule from O1 and O2 (its text frozen in the lock). Then, descriptive: accuracy per
task and topology (seed columns, mean ± SD, CNOT count, capability, which labels share a run) with the classical
references, the classical reference table, the detector table (true versus detected groups, accepted
improvements, best rejected), the paired differences detected - none, detected - mismatched, detected - ring and
oracle - detected, the freq_none and freq3_pair (expected limit) notes, and the best topology per task. One figure:
accuracy per topology for each task with the classical ceiling (b) marked.
The repair report (results/outclass_repair/analysis.md) is a robustness block, not a locked prediction.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import markdown_table, read_jsonl, rel, stage_dir, write_csv, write_json
from ..structure.config import LABELS
from ..structure.report import COLORS, MARKERS, label_info
from ..structure.rules import accuracies, missing_runs, paired_differences, task_stats
from .classical import svm_rows
from .config import main_config_of
from .locking import locked_cells, require_outclass_lock
from .rules import PTS, evaluate, failing_tasks, label_means
from .runner import RUNS_FILE, recipe_hash

OC_LABELS = ("none", "oracle", "detected", "mismatched", "ring")
NATIVE_ROWS = (("additive", "(a) native k=1 additive"), ("detected", "(b) native k=1 + detected = ceiling"),
               ("true", "(c) native k=1 + true groups"))


def _p(v, d=1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * PTS:.{d}f}"


def _pm(v) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v) * PTS:.1f}" + (f" ± {np.std(v, ddof=1) * PTS:.1f}" if len(v) > 1 else "")


def _d(v) -> str:
    return "n/a" if v is None else f"{v * PTS:+.1f}"


def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, g)) + "}" for g in groups) or "none"


def _yn(b) -> str:
    return "yes" if b else "no"


def role(lock: dict, task: str) -> str:
    r = lock["roles"]
    if task in r["no_interaction"]:
        return " (no interaction)"
    if task in r["expected_limit"]:
        return " (expected limit)"
    return ""


def main_evaluation(cfg: dict) -> dict:
    """{lock, cells, runs, acc, missing, result}: result (O1-O4) only when every locked run is present."""
    main = main_config_of(cfg)
    lock = require_outclass_lock(main)
    cells = locked_cells(lock)
    rh = recipe_hash(main)
    plan = {(c["task"], c["seed"], r["key"]) for c in cells for r in c["runs"]}
    runs = [r for r in read_jsonl(stage_dir(main) / RUNS_FILE) if (r["task"], r["seed"], r["key"]) in plan
            and r.get("recipe_hash") == rh]
    acc = accuracies(cells, runs)
    miss = missing_runs(cells, runs)
    result = None if miss else evaluate(acc, lock["ceiling_b"], lock["predictions"]["tasks"], lock["predictions"]["thresholds"])
    return {"lock": lock, "cells": cells, "runs": runs, "acc": acc, "missing": miss, "result": result, "plan": plan}


def accuracy_rows(lock: dict, cells: list, acc: dict, svm: dict, tasks: list, seeds: list) -> tuple:
    head = ["task", "topology", "CNOTs", "capability Q", "shares the run with"] + [f"seed {s}" for s in seeds] + ["mean ± SD (%)"]
    rows = []
    caps = lock["capability"]
    for t in tasks:
        info = label_info(cells, t, caps)
        for lb in [x for x in LABELS if x in info]:
            a = acc.get(t, {}).get(lb, {})
            rows.append([t + role(lock, t), lb, info[lb]["pairs_text"], f"{info[lb]['cap']:.3f}", info[lb]["shared_text"]]
                        + [_p(a.get(s)) for s in seeds] + [_pm(list(a.values()))])
        for st, name in NATIVE_ROWS:
            v = {s: lock["classical"][f"{t}|{s}"]["native"][st]["test_acc"] for s in seeds}
            rows.append([t + role(lock, t), name, "", "", ""] + [_p(v[s]) for s in seeds] + [_pm(list(v.values()))])
        v = {s: svm[(t, s)]["svm"]["test_acc"] for s in seeds if (t, s) in svm}
        rows.append([t + role(lock, t), "(RBF-SVM)", "", "", ""] + [_p(v.get(s)) for s in seeds] + [_pm(list(v.values()))])
        v = {s: lock["classical"][f"{t}|{s}"]["hgb"]["test_acc"] for s in seeds}
        rows.append([t + role(lock, t), "(HGB)", "", "", ""] + [_p(v[s]) for s in seeds] + [_pm(list(v.values()))])
    return head, rows


def _figure(tasks: list, lock: dict, acc: dict, seeds: list, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 4
    rows = math.ceil(len(tasks) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13.0, 3.2 * rows), squeeze=False)
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    for ax, t in zip(axes.flat, tasks):
        labels = [lb for lb in OC_LABELS if lb in acc.get(t, {})]
        for i, lb in enumerate(labels):
            v = np.array(list(acc[t][lb].values())) * PTS
            ax.scatter(np.full(len(v), i), v, s=16, color=COLORS[lb], alpha=0.45, linewidths=0)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt=MARKERS[lb], color=COLORS[lb],
                        markersize=7, capsize=3, linewidth=1.5, markeredgecolor="white", markeredgewidth=1)
        b = lock["ceiling_b"][t] * PTS
        a = float(np.mean([lock["classical"][f"{t}|{s}"]["native"]["additive"]["test_acc"] for s in seeds])) * PTS
        ax.axhline(b, color="#3d3d3a", linewidth=1.2, linestyle="--")
        ax.axhline(a, color="#8a8986", linewidth=1, linestyle=":")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=20)
        ax.set_title(t + role(lock, t), fontsize=8, color="#3d3d3a")
        ax.set_ylabel("test accuracy (%)", fontsize=7, color="#3d3d3a")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#3d3d3a", labelsize=7)
        ax.grid(True, axis="y", color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.005, "Large marker: mean ± SD over seeds; small dots: seeds. Dashed line: classical ceiling (b) "
             "(k = 1 native model with the detected groups); dotted line: (a) additive only.", fontsize=7, color="#6b6a66")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyze_outclass(cfg: dict) -> None:
    if cfg["stage"] != "main":
        raise SystemExit("analyze takes the main config; the repair report is written by  repair")
    ev = main_evaluation(cfg)
    lock, cells, acc = ev["lock"], ev["cells"], ev["acc"]
    d = stage_dir(cfg)
    tdir, fdir = d / "tables", d / "figures"
    tasks, seeds = list(lock["vqc_tasks"]), [int(s) for s in lock["seeds"]]
    svm = svm_rows(cfg, lock)
    head, rows = accuracy_rows(lock, cells, acc, svm, tasks, seeds)
    if ev["missing"]:
        write_csv(tdir / "PARTIAL_accuracy.csv", head, rows)
        text = ["# Out-of-class study: PARTIAL", "", f"{len(ev['missing'])} of {len(ev['plan'])} locked runs are missing, "
                "so O1-O4 are withheld. Means below cover the seeds done so far.", "", markdown_table(head, rows), ""]
        (d / "analysis_PARTIAL.md").write_text("\n".join(text), encoding="utf-8")
        print(f"PARTIAL: {len(ev['missing'])} run(s) missing; wrote {rel(d / 'analysis_PARTIAL.md')} only")
        return
    write_csv(tdir / "accuracy.csv", head, rows)
    res = ev["result"]
    pr, op = lock["predictions"], lock["predictions"]["operationalization"]
    itasks = pr["tasks"]
    lines = [f"# Out-of-class study ({cfg['_config_path']})", "",
             f"Lock: `{cfg['lock_path']}` (created {lock['created_utc']}). Tasks {', '.join(tasks)}; seeds {seeds}; "
             f"train / validation / test {lock['sizes']['train']} / {lock['sizes']['val']} / {lock['sizes']['test']}; no "
             f"label noise. {len(cells)} (task, seed) cells, {len(ev['plan'])} distinct runs (nominal "
             f"{lock['plan']['nominal_runs']}), all present. Accuracies in % (mean ± SD over seeds).", "",
             "## Locked predictions", ""]
    detail = {
        "O1": lambda r: f"{r['task']} det-none {_d(r['det_minus_none'])}, det-mis {_d(r['det_minus_mis'])}",
        "O2": lambda r: f"{r['task']} det-(b) {_d(r['det_minus_b'])}",
        "O3": lambda r: f"{r['task']} det-ring {_d(r['det_minus_ring'])}",
        "O4": lambda r: f"{r['task']} mis-none {_d(r['mis_minus_none'])}",
    }
    trows = []
    for k in ("O1", "O2", "O3", "O4"):
        p = res["predictions"][k]
        met = [t for t in itasks if res["rows"][t][k.lower()]]
        trows.append([k, "PASS" if p["passed"] else "FAIL", f"{p['count']} of {len(itasks)} tasks meet it (need {p['need']}): "
                      + "; ".join(detail[k](res["rows"][t]) + (" ✓" if t in met else " ✗") for t in itasks)])
    lines += [markdown_table(["prediction", "result", "detail (points)"], trows), "",
              "Locked wording: " + " ".join(f"**{k}** {pr['text'][k]}" for k in ("O1", "O2", "O3", "O4")), "",
              f"How the code evaluates them: {op['common']} " + " ".join(f"**{k}** {op[k]}" for k in ("O1", "O2", "O3", "O4"))
              + f" **Outcome** {op['outcome']}", ""]
    crows = []
    for t in itasks:
        r = res["rows"][t]
        crows.append([t, _p(r["detected"]), _p(r["none"]), _p(r["mismatched"]) + ("" if r["mismatched_seeds"] == len(seeds)
                                                                                  else f" ({r['mismatched_seeds']} seeds)"),
                      _p(r["ring"]), _p(r["ceiling_b"]), _d(r["det_minus_none"]), _d(r["det_minus_mis"]),
                      _d(r["det_minus_ring"]), _d(r["mis_minus_none"]), _d(r["det_minus_b"]),
                      _yn(r["o1"]), _yn(r["o2"]), _yn(r["o3"]), _yn(r["o4"])])
    lines += ["Per-task conditions (means over seeds, %; differences in points):", "",
              markdown_table(["task", "detected", "none", "mismatched", "ring", "ceiling (b)", "det - none", "det - mis",
                              "det - ring", "mis - none", "det - (b)", "O1", "O2", "O3", "O4"], crows), ""]
    oc = res["outcome"]
    lines += ["## Outcome (rule fixed in the lock)", "",
              f"Rule: {op['outcome']} Here O1 {'holds' if res['predictions']['O1']['passed'] else 'fails'} and O2 "
              f"{'holds' if res['predictions']['O2']['passed'] else 'fails'}: outcome ({oc}).", "",
              lock["outcome_text"][oc].replace("{tasks}", ", ".join(itasks)), ""]

    lines += ["## Descriptive (not locked)", "", "### Accuracy per task and topology", "", markdown_table(head, rows), "",
              "Figure: `figures/accuracy_per_topology.png`.", ""]
    _figure(tasks, lock, acc, seeds, fdir / "accuracy_per_topology.png")

    rrows = []
    for t in tasks:
        nat = {st: [lock["classical"][f"{t}|{s}"]["native"][st]["test_acc"] for s in seeds] for st, _ in NATIVE_ROWS}
        sv = [svm[(t, s)]["svm"]["test_acc"] for s in seeds if (t, s) in svm]
        hg = [lock["classical"][f"{t}|{s}"]["hgb"]["test_acc"] for s in seeds]
        gap = [b - a for a, b in zip(nat["additive"], nat["detected"])]
        rrows.append([t + role(lock, t), _pm(nat["additive"]), _pm(nat["detected"]), _pm(nat["true"]), _pm(sv), _pm(hg),
                      f"{np.mean(gap) * PTS:+.1f}"])
    lines += ["### Classical references (same splits)", "",
              "Native logistic models on the k = 1 columns (cos x_i, sin x_i and the products within each group), C chosen "
              "on the validation split, as in the power study's frequency check; (b) is the classical ceiling for the "
              "circuit (frozen in the lock).", "",
              markdown_table(["task", "(a) additive", "(b) + detected (ceiling)", "(c) + true groups", "RBF-SVM", "HGB",
                              "(b) - (a) (pts)"], rrows), ""]

    drows = []
    for c in cells:
        det = lock["detections"][f"{c['task']}|{c['seed']}"]
        acc_txt = "; ".join(f"{{{','.join(map(str, a['candidate']))}}} {a['mean_improvement']:.4f} ± {a['se']:.4f}"
                            for a in det["accepted"]) or "none"
        br = det["best_rejected"]
        rej = "-" if br is None else f"{{{','.join(map(str, br['candidate']))}}} {br['mean_improvement']:.4f} (threshold {br['threshold']:.4f})"
        drows.append([c["task"] + role(lock, c["task"]), c["seed"], _g(det["true_groups"]), _g(det["detected_groups"]),
                      _yn(det["exact"]), acc_txt, rej, c["mismatched_status"]])
    lines += ["### Detector (frozen k = 1 detections, training split)", "",
              markdown_table(["task", "seed", "true groups", "detected groups", "exact", "accepted (mean improvement ± SE)",
                              "best rejected", "mismatched"], drows), ""]

    prow = []
    for t in tasks:
        r = [t + role(lock, t)]
        for x, y in (("detected", "none"), ("detected", "mismatched"), ("detected", "ring"), ("oracle", "detected")):
            m, sd, k = paired_differences(acc.get(t, {}), x, y)
            r.append("n/a" if not k else f"{m:+.1f}" + ("" if math.isnan(sd) else f" ± {sd:.1f}") + ("" if k == len(seeds) else f" ({k} seeds)"))
        prow.append(r)
    lines += ["### Paired differences (over seeds, points)", "",
              markdown_table(["task", "detected - none", "detected - mismatched", "detected - ring", "oracle - detected"], prow), ""]

    for t in lock["roles"]["no_interaction"]:
        cs = [c for c in cells if c["task"] == t]
        k = sum(c["labels"].get("detected") == c["labels"].get("none") for c in cs)
        groups = "; ".join(f"seed {c['seed']}: {_g(c['detected_groups'])}" for c in cs)
        lines += [f"**{t} (no interaction).** Frozen detections: {groups}. detected shares the none run on {k} of {len(cs)} "
                  f"seeds.", ""]
    for t in lock["roles"]["expected_limit"]:
        cs = [c for c in cells if c["task"] == t]
        m = label_means(acc.get(t, {}))
        groups = "; ".join(f"seed {c['seed']}: {_g(c['detected_groups'])}" for c in cs)
        lines += [f"**{t} (expected limit, descriptive).** I = cos(3 x2) cos(3 x5) has no k = 1 component, so the k = 1 "
                  f"detector and a frequency-1 circuit are expected to miss it. Frozen detections: {groups}. Means: "
                  + ", ".join(f"{lb} {_p(m.get(lb))}" for lb in OC_LABELS if lb in m)
                  + f"; ceiling (b) {_p(lock['ceiling_b'][t])}; (c) with the true group "
                  f"{_pm([lock['classical'][f'{t}|{s}']['native']['true']['test_acc'] for s in seeds])}.", ""]

    min_pts = float(lock["predictions"]["thresholds"]["tolerance_min_points"])
    srows = []
    stats = {}
    for t in tasks:
        full = {lb: v for lb, v in acc[t].items() if len(v) == len(seeds)}
        s = task_stats(full, min_pts)
        stats[t] = s
        srows.append([t + role(lock, t), s["best"], _p(s["best_mean"]), f"{s['tolerance'] * PTS:.1f}"])
    lines += ["### Best topology per task (labels present on every seed; exploratory)", "",
              markdown_table(["task", "best", "best mean", "tolerance (pts)"], srows), "",
              "## Notes", "",
              "- O1-O4 are the only locked statements; everything after the outcome paragraph is descriptive.",
              "- The tasks have uniform inputs, strong low-order interactions and noise-free labels at n = 3000; the "
              "results say nothing about weak interactions or label noise.",
              "- freq3_pair is an expected limit of the k = 1 detector and of a frequency-1 circuit; it is not part of "
              "O1-O4.", ""]
    (d / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(d / "analysis.json", {"result": res, "stats": stats, "repair_tasks_by_rule": failing_tasks(res, itasks)})
    print(f"wrote {rel(d / 'analysis.md')}")
    for k, p in res["predictions"].items():
        print(f"  {k}: {'PASS' if p['passed'] else 'FAIL'} ({p['count']} of {len(itasks)}, need {p['need']})")
    print(f"  outcome ({oc})")


def analyze_repair(cfg: dict) -> None:
    """results/outclass_repair/analysis.md: main (n_inits 1) next to repair (n_inits 3); robustness, not locked."""
    ev = main_evaluation(cfg)
    lock, cells = ev["lock"], ev["cells"]
    d = stage_dir(cfg)
    rh = recipe_hash(cfg)
    rows_r = [r for r in read_jsonl(d / RUNS_FILE) if r.get("recipe_hash") == rh]
    tasks = sorted({r["task"] for r in rows_r}, key=lambda t: lock["vqc_tasks"].index(t))
    rcells = [c for c in cells if c["task"] in tasks]
    miss = missing_runs(rcells, rows_r)
    acc_r = accuracies(rcells, rows_r)
    seeds = [int(s) for s in lock["seeds"]]
    how = sorted({r.get("repair_rule", "") for r in rows_r})
    lines = ["# Out-of-class study: repair block (robustness, not a locked prediction)" + (": PARTIAL" if miss else ""), "",
             f"Config `{cfg['_config_path']}`: every topology of {', '.join(tasks) or 'no task'} ({'; '.join(how)}), "
             f"n_inits {cfg['train']['n_inits']} (the lowest validation loss kept; initialization 0 equals the main run). "
             f"{len(rows_r)} runs stored, {len(miss)} missing.", ""]
    head = ["task", "topology"] + [f"main seed {s}" for s in seeds] + ["main mean"] + [f"repair seed {s}" for s in seeds] + \
           ["repair mean", "chosen inits"]
    trows = []
    by_run = {(r["task"], int(r["seed"]), r["key"]): r for r in rows_r}
    for t in tasks:
        for lb in [x for x in OC_LABELS if x in acc_r.get(t, {}) or x in ev["acc"].get(t, {})]:
            m, r_ = ev["acc"].get(t, {}).get(lb, {}), acc_r.get(t, {}).get(lb, {})
            chosen = []
            for c in rcells:
                if c["task"] == t and lb in c["labels"]:
                    run = by_run.get((t, c["seed"], c["labels"][lb]))
                    chosen.append(str(run["chosen_init"]) if run else "-")
            trows.append([t, lb] + [_p(m.get(s)) for s in seeds] + [_pm(list(m.values()))] + [_p(r_.get(s)) for s in seeds]
                         + [_pm(list(r_.values())), "/".join(chosen)])
    lines += [markdown_table(head, trows), ""]
    if not miss and tasks:
        res = evaluate(acc_r, lock["ceiling_b"], [t for t in tasks if t in lock["predictions"]["tasks"]],
                       lock["predictions"]["thresholds"])
        crow = [[t, _d(r["det_minus_none"]), _d(r["det_minus_mis"]), _d(r["det_minus_b"]), _yn(r["o1"]), _yn(r["o2"])]
                for t, r in res["rows"].items()]
        lines += ["Per-task O1 / O2 conditions recomputed on the repair runs (descriptive; the locked verdicts are the "
                  "main run's):", "", markdown_table(["task", "det - none", "det - mis", "det - (b)", "O1 condition",
                                                      "O2 condition"], crow), ""]
    name = "analysis_PARTIAL.md" if miss else "analysis.md"
    (d / name).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {rel(d / name)}")
