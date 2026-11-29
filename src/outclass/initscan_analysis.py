"""initscan-analyze: results/outclass_initscan/analysis.md (+ analysis.json, tables/, figures/).

Order: the locked reading rules W1-W5 with their wording and how the code evaluates them (withheld while a training
is missing: then only a table labelled PARTIAL is written); one paragraph per task from the rules only (texts frozen
in the lock). Then, descriptive: whether the small arm's initialisation 0 reproduces outclass_main's run; per task,
topology and arm the selected accuracy per seed, mean ± SD, best-of-3 versus mean-of-3, the share of the
initialisations within rules.share_within_points of the ceiling (b), the epoch-1 gradient norm and the epochs; the
paired differences medium - small, wide - small and detected - mismatched per arm; the classical references. One
figure: selected accuracy per arm for each task, detected and mismatched, the ceiling line and every initialisation
as a dot.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import config_hash, markdown_table, read_jsonl, rel, stage_dir, study_path, write_csv, write_json
from .initscan import RULES, TRAININGS_FILE, arm_names, job_key, outclass_cfg, plan_jobs
from .initscan_lock import require_initscan_lock
from .locking import require_outclass_lock
from .initscan_rules import PTS, evaluate, selections

COLORS = {"detected": "#1baf7a", "mismatched": "#e34948"}
MARKERS = {"detected": "D", "mismatched": "X"}


def _p(v, d=1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * PTS:.{d}f}"


def _pm(v, scale=PTS, d=1) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v) * scale:.{d}f}" + (f" ± {np.std(v, ddof=1) * scale:.{d}f}" if len(v) > 1 else "")


def _dpm(v) -> str:
    if not v:
        return "n/a"
    return f"{np.mean(v) * PTS:+.1f}" + (f" ± {np.std(v, ddof=1) * PTS:.1f}" if len(v) > 1 else "")


def _fmt(text: str, **kw) -> str:
    return text.format(**kw)


def reproduction_rows(lock: dict, rows: list, mcfg: dict) -> list:
    """Small arm, initialisation 0 against outclass_main's stored run of the same cell."""
    main = {(r["task"], int(r["seed"]), r["key"]): r for r in read_jsonl(study_path(mcfg["results_dir"]) / "runs.jsonl")}
    out = []
    for r in rows:
        if r["arm"] != lock["reference_arm"] or int(r["init_index"]) != 0:
            continue
        m = main.get((r["task"], int(r["seed"]), r["key"]))
        if m is None:
            out.append([r["task"], r["seed"], r["topology"], "no stored run", "", "", "", "no"])
            continue
        same = (r["test_acc"] == m["test_acc"] and r["val_loss"] == m["val_loss"] and r["epochs_run"] == m["epochs_run"]
                and r["best_epoch"] == m["best_epoch"] and r["history"] == m["history"])
        out.append([r["task"], r["seed"], r["topology"], f"{_p(r['test_acc'])} / {_p(m['test_acc'])}",
                    f"{r['val_loss']:.6f} / {m['val_loss']:.6f}", f"{r['epochs_run']} / {m['epochs_run']}",
                    f"{r['grad_norm_epoch1']:.4f} / {m['history']['grad_norm'][0]:.4f}", "yes" if same else "NO"])
    return sorted(out, key=lambda x: (x[0], x[1], x[2]))


def cell_table(lock: dict, sel: dict, icfg: dict) -> tuple:
    seeds = [int(s) for s in lock["seeds"]]
    within = float(icfg["rules"]["share_within_points"]) / PTS
    head = ["task", "topology", "arm (start)"] + [f"seed {s} (init)" for s in seeds] + \
           ["mean ± SD (selected)", f"mean of the {lock['n_inits']} inits", f"selected - mean of {lock['n_inits']} (pts)",
            f"inits within {icfg['rules']['share_within_points']:g} pts of (b)", "epoch-1 grad norm (mean ± SD)",
            "epochs (mean)", "inits at max epochs"]
    rows = []
    for c in icfg["cells"]:
        t = c["task"]
        ceil = lock["ceiling_b"][t]
        for topo in c["topologies"]:
            for a in arm_names(icfg):
                cell = sel.get((t, topo, a), {})
                per = [f"{_p(cell[s]['selected'])} ({cell[s]['selected_init']})" if s in cell else "missing" for s in seeds]
                selv = [cell[s]["selected"] for s in seeds if s in cell]
                means3 = [float(np.mean(cell[s]["inits"])) for s in seeds if s in cell]
                allinit = [v for s in seeds if s in cell for v in cell[s]["inits"]]
                g1 = [v for s in seeds if s in cell for v in cell[s]["grad1"]]
                ep = [v for s in seeds if s in cell for v in cell[s]["epochs"]]
                hm = sum(v for s in seeds if s in cell for v in cell[s]["hit_max"])
                k = sum(v >= ceil - within - 1e-9 for v in allinit)
                rows.append([t, topo, f"{a} ({lock['arm_text'][a]})"] + per +
                            [_pm(selv), _pm(means3),
                             f"{(np.mean(selv) - np.mean(means3)) * PTS:+.1f}" if selv else "n/a",
                             f"{k} of {len(allinit)}" if allinit else "n/a", _pm(g1, 1.0, 4),
                             f"{np.mean(ep):.0f}" if ep else "n/a", f"{hm} of {len(allinit)}" if allinit else "n/a"])
    return head, rows


def paired(sel: dict, a: tuple, b: tuple, seeds: list) -> list:
    ca, cb = sel.get(a, {}), sel.get(b, {})
    return [ca[s]["selected"] - cb[s]["selected"] for s in seeds if s in ca and s in cb]


def _figure(icfg: dict, lock: dict, sel: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = [int(s) for s in lock["seeds"]]
    arms = arm_names(icfg)
    cells = icfg["cells"]
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 3.6), squeeze=False)
    for ax, c in zip(axes.flat, cells):
        t = c["task"]
        for k, topo in enumerate(c["topologies"]):
            off = (k - (len(c["topologies"]) - 1) / 2) * 0.22
            for i, a in enumerate(arms):
                cell = sel.get((t, topo, a), {})
                inits = [v * PTS for s in seeds if s in cell for v in cell[s]["inits"]]
                chosen = [cell[s]["selected"] * PTS for s in seeds if s in cell]
                if inits:
                    jit = np.linspace(-0.05, 0.05, len(inits))
                    ax.scatter(np.full(len(inits), i + off) + jit, inits, s=10, color=COLORS[topo], alpha=0.35, linewidths=0)
                if chosen:
                    ax.errorbar(i + off, np.mean(chosen), yerr=np.std(chosen, ddof=1) if len(chosen) > 1 else 0,
                                fmt=MARKERS[topo], color=COLORS[topo], markersize=7, capsize=3, linewidth=1.5,
                                markeredgecolor="white", markeredgewidth=1, label=topo if i == 0 else None)
        ax.axhline(lock["ceiling_b"][t] * PTS, color="#3d3d3a", linewidth=1.2, linestyle="--")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([f"{a}\n{lock['arm_text'][a]}" for a in arms], fontsize=7)
        ax.set_title(t + (" (control)" if t == icfg["rules"]["control_task"] else ""), fontsize=8, color="#3d3d3a")
        ax.set_ylabel("test accuracy (%)", fontsize=7, color="#3d3d3a")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#3d3d3a", labelsize=7)
        ax.grid(True, axis="y", color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.text(0.01, 0.005, f"Large marker: mean ± SD over seeds of the selected (best-of-{lock['n_inits']} by validation loss) "
             "run; small dots: every initialisation. Dashed line: classical ceiling (b).", fontsize=7, color="#6b6a66")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rule_rows(ev: dict, lock: dict) -> list:
    out = []
    for t, r in ev["tasks"].items():
        if r["reading"] is None:
            out.append(["W1 / W2 / W3", t, "not evaluable", r["reason"]])
            out.append(["W4", t, "not evaluable", r["reason"]])
            continue
        out.append(["W1 / W2 / W3", t, f"{r['reading']} holds",
                    f"best = {r['best_arm']} {_p(r['best'])} vs small {_p(r['small'])} ({r['best_minus_small'] * PTS:+.1f} pts); "
                    f"ceiling (b) {_p(r['ceiling'])} (best - ceiling {r['best_minus_ceiling'] * PTS:+.1f} pts)"])
        if r["W4"] is None:
            out.append(["W4", t, "not evaluable", r["W4_reason"]])
        else:
            out.append(["W4", t, "holds" if r["W4"] else "does not hold",
                        f"{r['best_arm']} arm: detected {_p(r['best'])} - mismatched {_p(r['mismatched_best_arm'])} = "
                        f"{r['det_minus_mis'] * PTS:+.1f} pts (need {float(lock['rules']['thresholds']['placement_points']):.1f})"])
    c = ev["control"]
    if c["W5"] is None:
        out.append(["W5", c["task"], "not evaluable", c["reason"]])
    else:
        out.append(["W5", c["task"], "holds" if c["W5"] else "does not hold",
                    "; ".join(f"{a} - small {d * PTS:+.1f} pts" for a, d in c["diff"].items())
                    + f" (allowed ± {float(lock['rules']['thresholds']['control_points']):.1f})"])
    return out


def reading(ev: dict, lock: dict) -> list:
    rt = lock["reading_text"]
    lines = []
    c = ev["control"]
    if c["W5"] is None:
        w5 = f"W5 cannot be evaluated: {c['reason']}."
    else:
        diffs = ", ".join(f"{a} {d * PTS:+.1f} points" for a, d in c["diff"].items())
        w5 = _fmt(rt["W5_pass" if c["W5"] else "W5_fail"], diffs=diffs)
    for t, r in ev["tasks"].items():
        if r["reading"] is None:
            lines += [f"**{t}.** W1-W4 cannot be evaluated: {r['reason']}.", ""]
            continue
        kw = {"task": t, "arm": r["best_arm"], "best": _p(r["best"]), "small": _p(r["small"]), "ceiling": _p(r["ceiling"]),
              "gain": f"{r['best_minus_small'] * PTS:.1f}", "gap": f"{-r['best_minus_ceiling'] * PTS:.1f}"}
        text = _fmt(rt[r["reading"]], **kw)
        if r["W4"] is None:
            w4 = f"W4 cannot be evaluated: {r['W4_reason']}."
        else:
            key = "W4_pass" if r["W4"] else ("W4_fail_not_helped" if r["reading"] == "W3" else "W4_fail_helped")
            w4 = _fmt(rt[key], arm=r["best_arm"], d=f"{r['det_minus_mis'] * PTS:+.1f}")
        lines += [f"**{t}.** {text} {w4}", ""]
    lines += [f"**Control (raw_pair).** {w5}", "", rt["limits"], ""]
    return lines


def analyze_initscan(icfg: dict) -> None:
    lock = require_initscan_lock(icfg)
    mcfg = outclass_cfg(icfg)
    d = stage_dir(icfg)
    tdir, fdir = d / "tables", d / "figures"
    seeds = [int(s) for s in lock["seeds"]]
    chash = config_hash(icfg)
    jobs = plan_jobs(icfg, mcfg, lock["cells"])
    plan = {job_key(j) for j in jobs}
    rows = [r for r in read_jsonl(d / TRAININGS_FILE) if r.get("config_hash") == chash and job_key(r) in plan]
    missing = len(plan) - len({job_key(r) for r in rows})
    sel = selections(rows, int(lock["n_inits"]))
    head, crow = cell_table(lock, sel, icfg)
    if missing:
        write_csv(tdir / "PARTIAL_cells.csv", head, crow)
        text = ["# Out-of-class initialisation scan: PARTIAL", "",
                f"{missing} of {len(plan)} locked trainings are missing, so W1-W5 are withheld. Cells with all "
                f"{lock['n_inits']} initialisations are shown; the others say missing.", "", markdown_table(head, crow), ""]
        (d / "analysis_PARTIAL.md").write_text("\n".join(text), encoding="utf-8")
        print(f"PARTIAL: {missing} training(s) missing; wrote {rel(d / 'analysis_PARTIAL.md')} only")
        return
    write_csv(tdir / "cells.csv", head, crow)
    ev = evaluate(sel, lock["ceiling_b"], lock["rules"]["thresholds"], arm_names(icfg), lock["reference_arm"], seeds)
    rt, op = lock["rules"]["text"], lock["rules"]["operationalization"]
    lines = [f"# Out-of-class initialisation scan ({icfg['_config_path']})", "",
             f"Lock: `{icfg['lock_path']}` (created {lock['created_utc']}), reading `{lock['outclass_lock']['path']}` "
             f"(created {lock['outclass_lock']['created_utc']}). {len(lock['cells'])} (task, seed, topology) cells x "
             f"{len(lock['arms'])} arms x {lock['n_inits']} initialisations = {len(plan)} trainings, all present. Seeds "
             f"{seeds}. Starts: " + ", ".join(f"{a} = {lock['arm_text'][a]}" for a in arm_names(icfg)) +
             f". Accuracies in % (selected = best of {lock['n_inits']} by validation loss).", "",
             "## Locked reading rules", "",
             "These rules decide the wording of the conclusion; they are not predictions of an outcome.", "",
             markdown_table(["rule", "task", "result", "detail"], rule_rows(ev, lock)), "",
             f"Locked wording: {rt['common']} " + " ".join(f"**{k}** {rt[k]}" for k in RULES), "",
             "How the code evaluates them: " + " ".join(f"**{k}** {op[k]}" for k in ("selection", "means", "best") + RULES
                                                       + ("tolerance",)), "",
             "## Reading (from the locked rules only)", ""] + reading(ev, lock)

    lines += ["## Descriptive (not locked)", "",
              "### Reproduction: the small arm's initialisation 0 against outclass_main", "",
              "Same cell, same init seed and recipe; equal means bitwise equal test accuracy, validation loss, epochs, best "
              "epoch and per-epoch history.", ""]
    rep = reproduction_rows(lock, rows, mcfg)
    lines += [markdown_table(["task", "seed", "topology", "test acc (scan / main)", "val loss (scan / main)",
                              "epochs (scan / main)", "epoch-1 grad norm (scan / main)", "equal"], rep), ""]
    n_bad = sum(r[-1] != "yes" for r in rep)
    if n_bad:
        lines += [f"**{n_bad} of {len(rep)} cells do not reproduce outclass_main bitwise.** The small arm is then not "
                  "exactly the main study's recipe on this machine; read the small-arm numbers with that in mind.", ""]
    lines += ["### Accuracy per task, topology and arm", "",
              "Seed columns: the selected run's test accuracy and (in brackets) which initialisation was selected.", "",
              markdown_table(head, crow), "", "Figure: `figures/accuracy_per_arm.png`.", ""]
    _figure(icfg, lock, sel, fdir / "accuracy_per_arm.png")
    prow = []
    for c in icfg["cells"]:
        for topo in c["topologies"]:
            r = [c["task"], topo]
            for a in [x for x in arm_names(icfg) if x != lock["reference_arm"]]:
                r.append(_dpm(paired(sel, (c["task"], topo, a), (c["task"], topo, lock["reference_arm"]), seeds)))
            prow.append(r)
    others = [x for x in arm_names(icfg) if x != lock["reference_arm"]]
    lines += ["### Paired differences over seeds (selected runs, points)", "",
              markdown_table(["task", "topology"] + [f"{a} - {lock['reference_arm']}" for a in others], prow), ""]
    drow = []
    for c in icfg["cells"]:
        if "mismatched" not in c["topologies"]:
            continue
        drow.append([c["task"]] + [_dpm(paired(sel, (c["task"], "detected", a), (c["task"], "mismatched", a), seeds))
                                   for a in arm_names(icfg)])
    lines += [markdown_table(["task"] + [f"detected - mismatched ({a})" for a in arm_names(icfg)], drow), ""]
    olock = require_outclass_lock(mcfg)
    rrow = []
    for c in icfg["cells"]:
        t = c["task"]
        nat = {st: [olock["classical"][f"{t}|{s}"]["native"][st]["test_acc"] for s in seeds] for st in ("additive", "detected", "true")}
        rrow.append([t, _pm(nat["additive"]), _pm(nat["detected"]), _pm(nat["true"])])
    lines += ["### Classical references (out-of-class lock, same splits; means over the seeds)", "",
              markdown_table(["task", "(a) additive", "(b) + detected = ceiling", "(c) + true groups"], rrow), "",
              "## Notes", "",
              "- W1-W5 are the only locked statements; everything under Descriptive is descriptive.",
              f"- {len(seeds)} seeds and {lock['n_inits']} initialisations per arm; the selected run has the lowest "
              "validation loss, never the best test accuracy.", ""]
    (d / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(d / "analysis.json", {"rules": ev, "reproduction_equal": [r[-1] == "yes" for r in rep],
                                      "selections": {f"{t}|{tp}|{a}": v for (t, tp, a), v in sel.items()}})
    print(f"wrote {rel(d / 'analysis.md')}")
    for t, r in ev["tasks"].items():
        print(f"  {t}: {r['reading'] or 'not evaluable'}; W4 {r.get('W4')}")
    print(f"  W5 {ev['control']['W5']}; reproduction of outclass_main: {len(rep) - n_bad} of {len(rep)} cells equal")
