"""analyze (Part B6): results/real_main/analysis.md (+ analysis.json, tables/, figures/).

Locked predictions first (R1, R2; wording from the lock), evaluated only when every locked run is present;
otherwise only a table labelled PARTIAL is written. Then, labelled exploratory: accuracy per task and
topology (mean ± SD, which labels share a run, CNOT count and capability), detected - none, ring - none and
complete - none (paired over seeds), the required topology (the lowest-capability label within tolerance of
the best), the detector table, the frequency-headroom table, and one "detection power" line per task from
the power sweep (src.power.analysis.power_line: the nearest sweep cell with n <= n_train and p >= p_eq).
One figure: test accuracy per topology per task.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import markdown_table, read_jsonl, rel, write_csv, write_json
from ..power.analysis import power_line, power_summary
from ..power.config import load_power_config
from ..structure.config import LABELS
from ..structure.report import COLORS, MARKERS
from ..structure.rules import PTS, accuracies, missing_runs, paired_differences, task_stats, within
from .classical import merged
from .config import main_dir
from .locking import locked_cells, require_real_lock
from .runner import RUNS_FILE, recipe_hash

REAL_LABELS = ("none", "detected", "mismatched", "ring", "complete")


def _p(v, d=1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * PTS:.{d}f}"


def _pm(v) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v) * PTS:.1f}" + (f" ± {np.std(v, ddof=1) * PTS:.1f}" if len(v) > 1 else "")


def _mh(v) -> str:
    """Mean headroom (points) over the seeds where it exists; the number of seeds is shown when some are missing."""
    have = [x for x in v if x is not None]
    if not have:
        return "n/a"
    return f"{np.mean(have):+.2f}" + ("" if len(have) == len(v) else f" ({len(have)} of {len(v)} seeds)")


def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, g)) + "}" for g in groups) or "none"


def label_info(cells: list, task: str, caps: dict) -> dict:
    out = {}
    tc = [c for c in cells if c["task"] == task]
    for c in tc:
        for r in c["runs"]:
            for lb in r["labels"]:
                e = out.setdefault(lb, {"n_pairs": [], "caps": [], "shared": {}, "seeds": 0})
                e["seeds"] += 1
                e["n_pairs"].append(len(r["edges"]))
                e["caps"].append(caps[r["key"]]["mean"])
                for o in r["labels"]:
                    if o != lb:
                        e["shared"][o] = e["shared"].get(o, 0) + 1
    for lb, e in out.items():
        e["cap"] = float(np.mean(e["caps"]))
        e["pairs_text"] = "/".join(str(v) for v in sorted(set(e["n_pairs"])))
        e["shared_text"] = ", ".join(f"{o} ({k}/{len(tc)})" for o, k in sorted(e["shared"].items(),
                                                                                key=lambda kv: LABELS.index(kv[0]))) or "-"
    return out


def complete_labels(acc_task: dict, n_seeds: int) -> dict:
    """The labels present on every seed (mismatched can be missing on seeds without a detection)."""
    return {lb: v for lb, v in acc_task.items() if len(v) == n_seeds}


def required_topology(stats: dict, info: dict) -> str:
    """The lowest-capability label within tolerance of the best (exploratory)."""
    ok = [lb for lb in stats["means"] if within(stats, lb, stats["best"])]
    return min(ok, key=lambda lb: (info[lb]["cap"], LABELS.index(lb)))


def _figure(tasks: list, names: dict, acc: dict, refs: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 3
    rows = math.ceil(len(tasks) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 3.0 * rows), squeeze=False)
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    for ax, t in zip(axes.flat, tasks):
        labels = [lb for lb in REAL_LABELS if lb in acc.get(t, {})]
        for i, lb in enumerate(labels):
            v = np.array(list(acc[t][lb].values())) * PTS
            ax.scatter(np.full(len(v), i), v, s=16, color=COLORS[lb], alpha=0.45, linewidths=0)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt=MARKERS[lb], color=COLORS[lb],
                        markersize=7, capsize=3, linewidth=1.5, markeredgecolor="white", markeredgewidth=1)
        for m, style in (("lr", ":"), ("svm", "--")):
            if refs.get(t, {}).get(m) is not None:
                ax.axhline(refs[t][m] * PTS, color="#8a8986", linewidth=1, linestyle=style)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=20)
        ax.set_title(names[t], fontsize=8, color="#3d3d3a")
        ax.set_ylabel("test accuracy (%)", fontsize=7, color="#3d3d3a")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#3d3d3a", labelsize=7)
        ax.grid(True, axis="y", color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.005, "Large marker: mean ± SD over seeds; small dots: seeds. Dotted line: LR; dashed line: RBF-SVM "
             "(classical references on the same angles).", fontsize=7, color="#6b6a66")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyze_real(cfg: dict) -> None:
    lock = require_real_lock(cfg)
    cells = locked_cells(lock)
    d = main_dir(cfg)
    tdir, fdir = d / "tables", d / "figures"
    plan = {(c["task"], c["seed"], r["key"]) for c in cells for r in c["runs"]}
    rh = recipe_hash(cfg)
    runs = [r for r in read_jsonl(d / RUNS_FILE) if (r["task"], r["seed"], r["key"]) in plan and r.get("recipe_hash") == rh]
    acc = accuracies(cells, runs)
    miss = missing_runs(cells, runs)
    caps = lock["capability"]
    tasks = list(lock["tasks_chosen"])
    names = lock["display_names"]
    seeds = [int(s) for s in lock["seeds"]]
    info = {t: label_info(cells, t, caps) for t in tasks}
    classical = merged(cfg)
    refs = {t: {m: float(np.mean([classical[(t, s)][m]["test_acc"] for s in seeds])) for m in ("lr", "svm", "additive", "hgb")}
            for t in tasks if all((t, s) in classical for s in seeds)}

    head = ["task", "topology", "CNOTs", "capability Q", "shares the run with"] + [f"seed {s}" for s in seeds] + ["mean ± SD (%)"]
    rows = []
    for t in tasks:
        for lb in [x for x in REAL_LABELS if x in info[t]]:
            a = acc.get(t, {}).get(lb, {})
            rows.append([t, lb, info[t][lb]["pairs_text"], f"{info[t][lb]['cap']:.3f}", info[t][lb]["shared_text"]]
                        + [_p(a.get(s)) for s in seeds] + [_pm(list(a.values()))])
        for m in ("lr", "svm", "additive", "hgb"):
            if t in refs:
                rows.append([t, f"(classical {m})", "", "", ""] + [_p(classical[(t, s)][m]["test_acc"]) for s in seeds]
                            + [_pm([classical[(t, s)][m]["test_acc"] for s in seeds])])
    if miss:
        write_csv(tdir / "PARTIAL_accuracy.csv", head, rows)
        text = ["# Real tasks, 8 qubits: PARTIAL", "", f"{len(miss)} of {len(plan)} locked runs are missing, so R1 and R2 are "
                "withheld. Means below cover the seeds done so far.", "", markdown_table(head, rows), ""]
        (d / "analysis_PARTIAL.md").write_text("\n".join(text), encoding="utf-8")
        print(f"PARTIAL: {len(miss)} run(s) missing; wrote {rel(d / 'analysis_PARTIAL.md')} only")
        return
    write_csv(tdir / "accuracy.csv", head, rows)
    min_pts = float(lock["predictions"]["tolerance_min_points"])
    stats = {t: task_stats(complete_labels(acc[t], len(seeds)), min_pts) for t in tasks}
    pred = {}
    for name, label in (("R1", "none"), ("R2", "detected")):
        rws = []
        for t in lock["predictions"]["tasks"][name]:
            s = stats[t]
            rws.append({"task": t, "best": s["best"], "best_mean": s["best_mean"], "tolerance_points": s["tolerance"] * PTS,
                        "label_mean": s["means"][label], "within": within(s, label, s["best"])})
        pred[name] = {"label": label, "rows": rws, "passed": all(r["within"] for r in rws), "vacuous": not rws}

    maj = lock["predictions"]["detection_majority"]
    lines = [f"# Real tasks on 8 qubits ({cfg['_config_path']})", "",
             f"Lock: `{cfg['lock_path']}` (created {lock['created_utc']}). Tasks {', '.join(tasks)}; seeds {seeds}; "
             f"{len(cells)} (task, seed) cells, {len(plan)} distinct runs, all present. Accuracies in % (mean ± SD over "
             "seeds).", "", "## Locked predictions", ""]
    trows = []
    for name, p in pred.items():
        res = "PASS (vacuous: no task)" if p["vacuous"] else ("PASS" if p["passed"] else "FAIL")
        detail = "; ".join(f"{r['task']}: {p['label']} {_p(r['label_mean'])} vs best {r['best']} {_p(r['best_mean'])} "
                           f"(tolerance {r['tolerance_points']:.1f}) -> {'within' if r['within'] else 'not within'}"
                           for r in p["rows"]) or "no task in this class"
        trows.append([name, res, detail])
    lines += [markdown_table(["prediction", "result", "detail"], trows), "",
              "Locked wording: " + " ".join(f"**{k}** {lock['predictions']['text'][k]}" for k in ("R1", "R2"))
              + f" Tolerance: {lock['tolerance_rule']}", "",
              "Task classes (frozen detections): " + "; ".join(f"{t} {maj[t]['class']} (a group on {maj[t]['with_group']} of "
                                                               f"{maj[t]['of']} seeds)" for t in tasks) + ".", "",
              f"How the code evaluates them: {lock['predictions']['operationalization']}", ""]

    lines += ["## Exploratory (not locked)", "", "### Accuracy per task and topology", "", markdown_table(head, rows), "",
              "Figure: `figures/accuracy_per_topology.png`.", ""]
    _figure(tasks, names, acc, refs, fdir / "accuracy_per_topology.png")
    erows = []
    for t in tasks:
        s = stats[t]
        r = [t, s["best"], f"{s['tolerance'] * PTS:.1f}"]
        for lb in ("detected", "ring", "complete"):
            m, sd, k = paired_differences(acc[t], lb, "none")
            r.append("n/a" if not k else f"{m:+.1f}" + ("" if math.isnan(sd) else f" ± {sd:.1f}"))
        r.append(required_topology(s, info[t]))
        r.append("not learned (best < 55%)" if s["best_mean"] < float(cfg["analysis"]["learnability_floor"]) else "")
        erows.append(r)
    lines += ["### Differences against none and the required topology", "",
              "Paired over seeds, accuracy points. Required topology: the lowest-capability label within tolerance of the "
              "best (labels present on every seed).", "",
              markdown_table(["task", "best", "tolerance (pts)", "detected - none", "ring - none", "complete - none",
                              "required topology", "flag"], erows), ""]

    drows = []
    for c in cells:
        det = lock["detections"][f"{c['task']}|{c['seed']}"]
        acc_txt = "; ".join(f"{{{','.join(map(str, a['candidate']))}}} {a['mean_improvement']:.4f} ± {a['se']:.4f}"
                            for a in det["accepted"]) or "none"
        br = det["best_rejected"]
        rej = "-" if br is None else f"{{{','.join(map(str, br['candidate']))}}} {br['mean_improvement']:.4f} (threshold {br['threshold']:.4f})"
        drows.append([c["task"], c["seed"], _g(det["detected_groups"]), acc_txt, rej, c["mismatched_status"]])
    lines += ["### Detector (frozen detections, training split)", "",
              markdown_table(["task", "seed", "detected groups", "accepted (mean improvement ± SE)", "best rejected",
                              "mismatched"], drows), ""]

    hrows = []
    ks = [int(k) for k in cfg["freq"]["ks"]]
    for t in tasks:
        cs = [classical[(t, s)] for s in seeds if (t, s) in classical]
        hrows.append([t] + [_pm([r["native"][f"k{k}"][st]["test_acc"] for r in cs]) for st in ("additive", "detected") for k in ks]
                     + [_mh([r['headroom_points']['detected'] for r in cs]),
                        _mh([r['headroom_points']['additive'] for r in cs])])
    lines += ["### Frequency headroom (native models with frequencies 1..k)", "",
              markdown_table(["task"] + [f"k={k} {st}" for st in ("additive", "detected") for k in ks]
                             + ["headroom, detected groups (pts)", "headroom, additive (pts)"], hrows), ""]

    lines += ["### Detection power at each task's size and noise level", "",
              "From the power sweep (`results/power/`): the nearest sweep cell with n_train <= the task's training size and "
              "p >= p_eq = 1 - the best classical test accuracy (the ceiling proxy, mean over seeds).", ""]
    try:
        pcfg = load_power_config(cfg["power_config"])
        summ = power_summary(pcfg)
        prow = []
        for t in tasks:
            n_tr = int(lock["features"][f"{t}|{seeds[0]}"]["n"]["train"])
            p_eq = float(np.mean([classical[(t, s)]["p_eq"] for s in seeds]))
            line = power_line(summ, n_tr, p_eq)
            prow.append([t, n_tr, f"{p_eq:.3f}", line["text"]])
        lines += [markdown_table(["task", "n_train", "p_eq", "detection power"], prow), ""]
        if not summ["complete"]:
            lines += ["(The power sweep is incomplete; lines for incomplete cells say so.)", ""]
    except Exception as exc:   # the power study is optional for this analysis; say why the line is missing
        lines += [f"Not available: {type(exc).__name__}: {exc}", ""]
    lines += ["## Notes", "",
              "- R1 and R2 are the only locked statements; everything after them is exploratory.",
              "- Detection power comes from synthetic tasks with uniform inputs and native interactions; on real PCA "
              "angles it is an approximate guide only.", ""]
    (d / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(d / "analysis.json", {"predictions": pred, "stats": stats})
    print(f"wrote {rel(d / 'analysis.md')}")
    for name, p in pred.items():
        print(f"  {name}: {'PASS (vacuous)' if p['vacuous'] else ('PASS' if p['passed'] else 'FAIL')}")
