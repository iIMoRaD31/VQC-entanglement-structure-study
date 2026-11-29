"""structure-pilot-report and analyze-structure.

Pilot report (results/structure_pilot/pilot_report.md): self-checks with the detector benchmark, the
detector check, the approximation table, pilot accuracy per task and topology next to the classical
references, oracle-versus-others verdicts, trainability, seconds per epoch and the projected main run by
topology class at 1, 2 and 4 workers, and a list of everything that went wrong.
Main analysis (results/structure_main/analysis.md, analysis.json, tables/, figures/): accuracy per task
and topology with capability and CNOT count; accuracy against capability; placement, excess, detector
and solution sections; the locked predictions P1-P4 with pass/fail; exploratory Spearman per task; the
repair block if present. While a main run is missing only a table labelled PARTIAL is written.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..circuits import build_ladder
from ..common import config_hash, markdown_table, read_json, read_jsonl, rel, stage_dir, study_path, write_csv, write_json
from .approx import MODEL_COLS, MODEL_NAMES, approx_rows, approx_summary
from .config import LABELS, SELFCHECK_FILE, load_structure_config, structure_code_hash, vqc_parts
from .detector import detector_hash, profile_hash, store_path, summarize_rows
from .references import capability_hash, reference_rows
from .rules import (PTS, accuracies, all_stats, check_p1, check_p2, check_p3, check_p4, missing_runs, paired_differences,
                    spearman, task_stats, within)
from .runner import plan_cells
from .spec import structure_context

COLORS = {"none": "#7a7974", "oracle": "#2a78d6", "detected": "#1baf7a", "mismatched": "#e34948",
          "chain_same_count": "#eb6834", "ring": "#6250d6", "complete": "#e87ba4"}
MARKERS = {"none": "o", "oracle": "s", "detected": "D", "mismatched": "X", "chain_same_count": "^", "ring": "v",
           "complete": "P"}
CLASS_OF = {"none": "none", "oracle": "matched", "detected": "matched", "mismatched": "unmatched",
            "chain_same_count": "unmatched", "ring": "ring", "complete": "complete"}
CLASSES = ("none", "matched", "unmatched", "ring", "complete")
PROXY = {"complete": "ring"}            # a class without pilot runs is projected with this class's numbers


def _p(v, digits=1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * PTS:.{digits}f}"


def _pm(mean, sd) -> str:
    return _p(mean) + ("" if sd is None or (isinstance(sd, float) and math.isnan(sd)) else f" ± {sd * PTS:.1f}")


def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, g)) + "}" for g in groups) or "none"


def _yn(b) -> str:
    return "yes" if b else "no"


def capability_rows(cfg: dict) -> dict:
    h = capability_hash(cfg)
    return {r["key"]: r for r in read_jsonl(stage_dir(cfg) / "capability.jsonl") if r["capability_hash"] == h}


def label_info(cells: list, task: str, caps: dict) -> dict:
    """Per label of one task: the lists used over the seeds, CNOT counts, mean capability, shared labels."""
    out = {}
    tc = [c for c in cells if c["task"] == task]
    for c in tc:
        for r in c["runs"]:
            for lb in r["labels"]:
                e = out.setdefault(lb, {"keys": [], "n_pairs": set(), "caps": [], "shared": Counter()})
                e["keys"].append(r["key"])
                e["n_pairs"].add(len(r["edges"]))
                if r["key"] in caps:
                    e["caps"].append(caps[r["key"]]["mean"])
                for other in r["labels"]:
                    if other != lb:
                        e["shared"][other] += 1
    for lb, e in out.items():
        e["cap"] = float(np.mean(e["caps"])) if e["caps"] else float("nan")
        e["n_seeds"] = len(tc)
        e["pairs_text"] = "/".join(str(v) for v in sorted(e["n_pairs"]))
        e["shared_text"] = ", ".join(f"{o} ({k}/{len(tc)})" for o, k in sorted(e["shared"].items(), key=lambda kv: LABELS.index(kv[0]))) or "-"
    return out


def accuracy_table(cfg: dict, cells: list, acc: dict, caps: dict, refs: dict | None) -> tuple:
    seeds = [int(s) for s in cfg["seeds"]]
    head = ["task", "topology", "CNOTs", "capability Q", "shares the run with"] + [f"seed {s}" for s in seeds] + ["mean ± SD (%)"]
    rows = []
    for task in cfg["vqc"]["tasks"]:
        info = label_info(cells, task, caps)
        for lb in [x for x in LABELS if x in info]:
            a = acc.get(task, {}).get(lb, {})
            v = list(a.values())
            rows.append([task, lb, info[lb]["pairs_text"], f"{info[lb]['cap']:.3f}", info[lb]["shared_text"]]
                        + [_p(a.get(s)) for s in seeds]
                        + [_pm(float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else None)])
        if refs:
            for m in cfg["classical"]["reference_models"]:
                vals = {s: refs[(task, s)][m]["test_acc"] for s in seeds if (task, s) in refs}
                v = list(vals.values())
                rows.append([task, f"(classical {m})", "", "", ""] + [_p(vals.get(s)) for s in seeds]
                            + [_pm(float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else None)])
    return head, rows


def _detections_or_none(cfg: dict, specs: dict, tasks: list, seeds: list):
    from .detector import detection_lookup
    try:
        return detection_lookup(cfg, specs, tasks, seeds), None
    except RuntimeError as exc:
        return None, str(exc)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8a8986")
    ax.tick_params(colors="#3d3d3a", labelsize=8)
    ax.grid(True, color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)


# ============================================================================= pilot report

def pilot_report(cfg: dict) -> None:
    d = stage_dir(cfg)
    issues = []
    seeds = [int(s) for s in cfg["seeds"]]
    lines = [f"# Structure pilot report ({cfg['_config_path']})", "",
             f"Seeds {seeds}; tasks {', '.join(cfg['vqc']['tasks'])}; topologies {', '.join(cfg['vqc']['topologies'])}. "
             f"Recipe: Adam lr {cfg['train']['lr']}, batch {cfg['train']['batch_size']}, at most {cfg['train']['max_epochs']} "
             f"epochs, patience {cfg['train']['patience']} on validation BCE with best-weight restore, quantum parameters "
             f"~ N(0, {cfg['train']['init_std']}^2), {cfg['train']['n_inits']} initialization(s). Accuracies in %.", ""]

    # 1. self-checks
    lines += ["## 1. Self-checks", ""]
    sp = d / SELFCHECK_FILE
    if not sp.exists():
        issues.append("no structure selfcheck result: run structure-selfcheck first")
        lines += ["No result yet.", ""]
    else:
        sc = read_json(sp)
        stale = []
        if sc.get("code_hash") != structure_code_hash():
            stale.append("the code changed since it ran")
        if sc.get("config_hash") != config_hash(cfg):
            stale.append("the config changed since it ran")
        if stale:
            issues.append("selfcheck result is stale: " + "; ".join(stale))
        rows = []
        for name, r in sc["results"].items():
            note = r.get("error") or "; ".join(r.get("failures", [])[:3])
            if not note and "max_abs_diff" in r:
                note = f"max |diff| {r['max_abs_diff']:.2e} over {r['n_lists']} lists (tolerance {r['tol']:g})"
            if not note and "exact" in r:
                note = f"{r['exact']} of {r['of']} exact (need {r['min_exact']})"
            rows.append([name, "PASS" if r["passed"] else "FAIL", note, f"{r.get('seconds', 0):.0f}"])
            if not r["passed"]:
                issues.append(f"selfcheck {name} failed: {note}")
        lines += [markdown_table(["check", "result", "detail", "seconds"], rows), ""]
        bench = sc["results"].get("4_detector_benchmark", {})
        if bench.get("rows"):
            lines += ["Detector benchmark (one random structure per row, training split only):", "",
                      markdown_table(["structure", "true groups", "detected groups", "exact", "accepted (mean improvement)", "seconds"],
                                     [[r["task"], _g(r["true_groups"]), _g(r["detected_groups"]), _yn(r["exact"]),
                                       "; ".join(f"{{{','.join(map(str, a['candidate']))}}} {a['mean_improvement']:.4f}"
                                                 for a in r["accepted"]) or "none", f"{r['seconds']:.0f}"]
                                      for r in bench["rows"]]), ""]

    # 2. detector check
    lines += ["## 2. Detector check (classical only)", ""]
    dh, ph = detector_hash(cfg), profile_hash(cfg)
    drows = [r for r in read_jsonl(store_path(cfg)) if r["detector_hash"] == dh and r["profile_hash"] == ph]
    if not drows:
        issues.append("no detector-check rows with the current settings: run detector-check")
        lines += ["No rows yet.", ""]
    else:
        s = summarize_rows(drows)
        lines += [markdown_table(["expectation (reported, not enforced)", "met in", "of"],
                                 [[e, k, n] for e, k, n in s["expectations"]]), ""]
        for e, k, n in s["expectations"]:
            if n and k < n:
                issues.append(f"detector check: '{e}' met in {k} of {n} only")
        by_seed = {}
        for r in s["structure"]:
            by_seed.setdefault(r["seed"], []).append(r)
        lines += ["Structure tasks per seed (exact recoveries; the main seeds' detections become the locked 'detected' lists):", "",
                  markdown_table(["seed", "exact", "of", "not exact"],
                                 [[k, sum(r["exact"] for r in v), len(v),
                                   ", ".join(f"{r['task']} (detected {_g(r['detected_groups'])})" for r in v if not r["exact"]) or "-"]
                                  for k, v in sorted(by_seed.items())]), ""]
        prof = {}
        for r in drows:
            prof.setdefault((r["family"], r["task"]), []).append(r["profile"])
        lines += ["Interaction-order profile, mean test accuracy over the checked seeds (%):", "",
                  markdown_table(["family", "task", "seeds", "order 1", "order <= 2", "order <= 3", "HGB"],
                                 [[f, t, len(v)] + [_p(float(np.mean([p[m]["test_acc"] for p in v]))) for m in MODEL_COLS]
                                  for (f, t), v in sorted(prof.items())]), "",
                  f"Every row: `{rel(d / 'detector_check.md')}`.", ""]

    # 3. approximation table
    lines += ["## 3. Approximation of arbitrary boundaries", ""]
    ar = approx_rows(cfg) if "approx" in cfg else []
    if not ar:
        issues.append("no approximation-table rows: run approx-table")
        lines += ["No rows yet.", ""]
    else:
        expected = sum(int(f["n_boundaries"]) for f in cfg["approx"]["families"].values())
        if len(ar) < expected:
            issues.append(f"approximation table incomplete: {len(ar)} of {expected} boundaries")
        lines += [markdown_table(["family", "boundaries"] + [MODEL_NAMES[m] + " (%)" for m in MODEL_COLS],
                                 [[f, k] + [_pm(*st[m]) for m in MODEL_COLS] for f, k, st in approx_summary(ar)]), "",
                  f"Every boundary: `{rel(d / 'approx_table.md')}`.", ""]

    # 4-7. pilot VQC
    specs, _, ref = structure_context(cfg)
    ladder = build_ladder(cfg)
    det, err = (None, None)
    if "detected" in cfg["vqc"]["topologies"]:
        det, err = _detections_or_none(cfg, specs, cfg["vqc"]["tasks"], seeds)
    if err:
        issues.append(err)
        lines += ["## 4. Pilot accuracy", "", "The plan needs the detections of the pilot seeds (run detector-check).", ""]
        cells, runs = [], []
    else:
        cells = plan_cells(cfg, specs, ladder, det)
        runs = read_jsonl(d / "runs.jsonl")
    if cells:
        caps = capability_rows(cfg)
        refs = reference_rows(cfg, specs)
        acc = accuracies(cells, runs)
        miss = missing_runs(cells, runs)
        if miss:
            issues.append(f"{len(miss)} of {sum(len(c['runs']) for c in cells)} pilot runs missing, e.g. {miss[:3]}")
        lines += ["## 4. Pilot accuracy per task and topology", "",
                  "Labels that use the same list on a seed are one run (listed under 'shares the run with', with the number "
                  "of seeds). Capability: mean Meyer-Wallach Q of the list (ansatz only), averaged over the seeds' lists.", ""]
        head, rows = accuracy_table(cfg, cells, acc, caps, refs)
        lines += [markdown_table(head, rows), ""]
        write_csv(d / "tables" / "pilot_accuracy.csv", head, rows)
        for (t, s), r in refs.items():
            if r.get("svm", {}).get("timed_out"):
                issues.append(f"classical reference {t} seed {s}: {len(r['svm']['timed_out'])} SVM fit(s) timed out")
        lines += _verdicts(cfg, acc, cells, issues)
        lines += _trainability(cfg, cells, runs, issues)
        lines += _projection(cfg, specs, ladder, cells, runs, issues)
    lines += ["## 8. Anything that went wrong", ""]
    lines += [f"- {x}" for x in issues] if issues else ["Nothing was flagged."]
    lines.append("")
    path = d / "pilot_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {rel(path)} ({len(issues)} item(s) under 'anything that went wrong')")


def _verdicts(cfg: dict, acc: dict, cells: list, issues: list) -> list:
    a = cfg["analysis"]
    out = ["## 5. Oracle versus the other topologies", "",
           f"Tolerance = max(SD of the best topology over the {len(cfg['seeds'])} pilot seeds, {a['tolerance_min_points']} "
           "points). With 2 seeds the SD is a weak estimate. Differences are paired by seed (oracle minus the other, points).", ""]
    rows = []
    for task in cfg["vqc"]["tasks"]:
        ta = acc.get(task, {})
        if "oracle" not in ta or len(ta) < 2:
            continue
        st = task_stats(ta, a["tolerance_min_points"])
        ok = within(st, "oracle", st["best"])
        if not ok:
            issues.append(f"{task}: oracle is not within tolerance of the best topology ({st['best']})")
        parts = []
        for lb in [x for x in LABELS if x in ta and x != "oracle"]:
            m, sd, k = paired_differences(ta, "oracle", lb)
            cls = ("oracle higher" if m > st["tolerance"] * PTS else "oracle lower" if m < -st["tolerance"] * PTS
                   else "within tolerance")
            parts.append(f"{lb}: {m:+.1f} ({cls})")
        same = sum(1 for c in cells if c["task"] == task and c["labels"].get("detected") == c["labels"].get("oracle"))
        if "detected" in ta and same < len([c for c in cells if c["task"] == task]):
            issues.append(f"{task}: the detected list differs from the oracle on "
                          f"{len([c for c in cells if c['task'] == task]) - same} seed(s)")
        rows.append([task, st["best"], f"{st['tolerance'] * PTS:.2f}", _yn(ok), "; ".join(parts),
                     f"{same}/{len([c for c in cells if c['task'] == task])}" if "detected" in ta else "-"])
    out += [markdown_table(["task", "best", "tolerance (pts)", "oracle within tolerance of best", "oracle minus ...",
                            "detected = oracle (seeds)"], rows), ""]
    return out


def _trainability(cfg: dict, cells: list, runs: list, issues: list) -> list:
    plan = {(c["task"], c["seed"], r["key"]): r["labels"] for c in cells for r in c["runs"]}
    by = {}
    for r in runs:
        lb = plan.get((r["task"], r["seed"], r["key"]))
        if lb:
            by.setdefault(lb[0], []).append(r)
    rows = []
    for lb in [x for x in LABELS if x in by]:
        rs = by[lb]
        hit = sum(r["hit_max_epochs"] for r in rs)
        early = sum(r["best_epoch"] <= 2 for r in rs)
        if hit:
            issues.append(f"{lb}: {hit} of {len(rs)} run(s) hit max_epochs ({cfg['train']['max_epochs']})")
        rows.append([lb, len(rs), f"{np.mean([r['epochs_run'] for r in rs]):.0f}", f"{min(r['epochs_run'] for r in rs)}-"
                     f"{max(r['epochs_run'] for r in rs)}", f"{np.mean([r['best_epoch'] for r in rs]):.0f}", hit, early,
                     f"{np.mean([r['mean_grad_norm'] for r in rs]):.4f}"])
    return ["## 6. Trainability", "", "Runs grouped by the first label they stand for.", "",
            markdown_table(["topology", "runs", "mean epochs", "epochs range", "mean best epoch", "hit max_epochs",
                            "best epoch <= 2", "mean gradient norm (quantum)"], rows), ""]


def _projection(cfg: dict, specs: dict, ladder: list, cells: list, runs: list, issues: list) -> list:
    out = ["## 7. Seconds per epoch and the projected main run", ""]
    plan = {(c["task"], c["seed"], r["key"]): r["labels"] for c in cells for r in c["runs"]}
    meas = {}
    for r in runs:
        lb = plan.get((r["task"], r["seed"], r["key"]))
        if lb:
            meas.setdefault(CLASS_OF[lb[0]], []).append(r)
    if not meas:
        return out + ["No pilot runs yet.", ""]
    main_cfg = load_structure_config(cfg["report"]["main_config"])
    det, err = _detections_or_none(main_cfg, specs, main_cfg["vqc"]["tasks"], main_cfg["seeds"])
    note = ""
    if det is None:
        det = {(t, int(s)): {"detected_groups": specs[t]["groups"]} for t in main_cfg["vqc"]["tasks"] for s in main_cfg["seeds"]}
        note = " The main seeds' detections are not in the store yet, so detected = oracle is assumed for the count."
        issues.append("projection: main-seed detections missing; detected = oracle assumed")
    mcells = plan_cells(main_cfg, specs, ladder, det)
    counts = Counter(CLASS_OF[r["labels"][0]] for c in mcells for r in c["runs"])
    ratio = int(main_cfg["train"]["n_inits"]) / int(cfg["train"]["n_inits"])
    ws = [int(w) for w in cfg["report"]["projection_workers"]]
    measured_workers = sorted({int(r["workers"]) for r in runs})
    rows, tot = [], {w: [0.0, 0.0, 0.0] for w in ws}
    for cl in CLASSES:
        src = cl if cl in meas else PROXY.get(cl)
        if counts.get(cl, 0) == 0:
            continue
        if src not in meas:
            issues.append(f"projection: no pilot runs for class {cl} and no proxy")
            continue
        rs = meas[src]
        job = [float(r["job_s"]) for r in rs]
        spe = [float(r["wall_s_all_inits"]) / max(1, int(r["epochs_all_inits"])) for r in rs]
        ep = [int(r["epochs_all_inits"]) for r in rs]
        per = [float(np.mean(job)) * ratio, min(job) * ratio, max(job) * ratio]
        for w in ws:
            for i in range(3):
                tot[w][i] += counts[cl] * per[i] / w / 3600
        rows.append([cl + ("" if src == cl else f" (proxy: {src})"), counts[cl], len(rs), f"{np.mean(spe):.2f}",
                     f"{np.mean(ep):.0f}", f"{per[0]:.0f}"] + [f"{counts[cl] * per[0] / w / 3600:.1f}" for w in ws])
        if src != cl:
            issues.append(f"projection: class {cl} has no pilot runs; projected with {src}'s numbers")
    rows.append(["total (mean)", sum(counts.values()), "", "", "", ""] + [f"{tot[w][0]:.1f}" for w in ws])
    rows.append(["total (every run at its class's fastest / slowest pilot run)", "", "", "", "", ""]
                + [f"{tot[w][1]:.1f} - {tot[w][2]:.1f}" for w in ws])
    hw = cfg["hardware"]
    out += [f"Main plan ({main_cfg['_config_path']}): {len(mcells)} (task, seed) cells, {sum(counts.values())} distinct runs, "
            f"{main_cfg['train']['n_inits']} initialization(s) per run (pilot: {cfg['train']['n_inits']}; per-run times scaled "
            f"by {ratio:g}).{note} Classes: none; matched (oracle, detected); unmatched (mismatched, chain_same_count); "
            "ring; complete. A shared run counts once, under its first label.", "",
            markdown_table(["class", "main runs", "pilot runs", "s per epoch", "mean epochs", "s per run"]
                           + [f"{w} worker{'s' if w > 1 else ''} (h)" for w in ws], rows), "",
            f"Hours = runs x seconds per run / workers (perfect scaling). Per-run times were measured with "
            f"{measured_workers} concurrent worker(s). This machine has {hw['physical_cores']} physical cores and "
            f"{hw['logical_cpus']} logical CPUs: columns above {hw['physical_cores']} workers use hyperthreads and are "
            "optimistic; columns with fewer workers than were measured are pessimistic. The simulator applies a CNOT list as "
            "one permutation, so seconds per epoch barely depend on the list; the classes differ mainly in epochs.", ""]
    return out


# ============================================================================= main analysis

def _repair_section(cfg: dict, specs: dict, ladder: list, main_acc: dict, stats: dict) -> tuple:
    path = study_path(cfg["report"]["repair_config"])
    if not path.exists():
        return [], {}
    rcfg = load_structure_config(cfg["report"]["repair_config"])
    rows_r = read_jsonl(study_path(rcfg["results_dir"]) / "runs.jsonl")
    if not rows_r:
        return [], {}
    rcells = plan_cells(rcfg, specs, ladder, None)
    racc = accuracies(rcells, rows_r)
    done_text = []
    for part, _, _ in vqc_parts(rcfg):
        pc = [c for c in rcells if c["part"] == part]
        total, m = sum(len(c["runs"]) for c in pc), len(missing_runs(pc, rows_r))
        done_text.append(f"part {part}: {total - m} of {total} runs" + (" (not run)" if m == total else " (PARTIAL)" if m else ""))
    by_run = {(r["task"], r["seed"], r["key"]): r for r in rows_r}
    rows, out = [], {}
    k = int(rcfg["train"]["n_inits"])
    for part, tasks, labels in vqc_parts(rcfg):
        for task in tasks:
            for lb in labels:
                seeds = sorted(set(main_acc.get(task, {}).get(lb, {})) & set(racc.get(task, {}).get(lb, {})))
                if not seeds:
                    continue
                before = [main_acc[task][lb][s] for s in seeds]
                after = [racc[task][lb][s] for s in seeds]
                oracle = stats[task]["means"]["oracle"]
                changed = sum(1 for c in rcells if c["task"] == task and c["seed"] in seeds and
                              by_run[(task, c["seed"], c["labels"][lb])].get("chosen_init", 0) != 0)
                gap = ("-" if lb == "oracle" else
                       f"{(oracle - np.mean(before)) * PTS:+.1f} -> {(oracle - np.mean(after)) * PTS:+.1f}")
                per_seed = "; ".join(f"{s}: {_p(b)} -> {_p(x)}" for s, b, x in zip(seeds, before, after))
                rows.append([part, task, lb, len(seeds), _p(float(np.mean(before))), _p(float(np.mean(after))),
                             f"{(np.mean(after) - np.mean(before)) * PTS:+.1f}", per_seed, _p(oracle), gap, changed])
                out[f"{task}|{lb}"] = {"part": part, "seeds": seeds, "main": before, "repair": after}
    lines = ["## Repair block (exploratory)", "",
             f"{rcfg['_config_path']}: best of {k} initializations by validation loss (initialization 0 "
             f"is the main run's). {'; '.join(done_text)}. Accuracies in %; only (task, topology) pairs with repair runs "
             "are listed.", "",
             markdown_table(["part", "task", "topology", "seeds", "main (1 init)", f"repair (best of {k})", "change (pts)",
                             "per seed, main -> repair", "oracle (main)", "oracle minus topology (pts), before -> after",
                             "seeds where another init was kept"], rows), ""]
    return lines, out


def _decided_text(lock: dict) -> str:
    """The lock's note on what the frozen detections decided before any VQC run."""
    pre = lock.get("decided_before_training")
    if not pre:
        return "Decided before training: not recorded in this lock."
    p3, eq = pre["P3"], pre["detected_equals_oracle"]
    text = (f"**Decided before training (recorded in the lock).** {pre['note']} At lock time: P3 "
            f"{'met' if p3['met'] else 'not met'} ({p3['exact']} of {p3['of']} exact); detected used the oracle's list in "
            f"{eq['cells']} of {eq['of']} cells, on every seed for {eq['n_tasks_on_every_seed']} of {eq['n_tasks']} tasks.")
    changed = lock["predictions"].get("changed_before_lock") or {}
    for k, v in changed.items():
        text += f"\n\n**Changed before the lock ({k}).** {v}"
    return text


def analyze_structure(cfg: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .locking import locked_detections, require_structure_lock
    lock = require_structure_lock(cfg)
    specs, _, ref = structure_context(cfg)
    ladder = build_ladder(cfg)
    cells = plan_cells(cfg, specs, ladder, locked_detections(lock))
    runs = read_jsonl(stage_dir(cfg) / "runs.jsonl")
    out_dir = stage_dir(cfg) / "analysis"
    tdir, fdir = out_dir / "tables", out_dir / "figures"
    caps = {k: {"mean": v["mean"], "sd": v["sd"]} for k, v in lock["capability"].items()}
    acc = accuracies(cells, runs)
    miss = missing_runs(cells, runs)
    head, rows = accuracy_table(cfg, cells, acc, caps, None)
    if miss:
        write_csv(tdir / "PARTIAL_accuracy.csv", head, rows)
        text = ["# Structure main analysis: PARTIAL", "",
                f"{len(miss)} of {sum(len(c['runs']) for c in cells)} main runs are missing, so P1-P4 are withheld. "
                "Means below cover the seeds done so far.", "", markdown_table(head, rows), ""]
        (out_dir / "analysis_PARTIAL.md").write_text("\n".join(text), encoding="utf-8")
        print(f"PARTIAL: {len(miss)} run(s) missing; wrote {rel(out_dir / 'analysis_PARTIAL.md')} only")
        return
    a = cfg["analysis"]
    refs = reference_rows(cfg, specs)
    head, rows = accuracy_table(cfg, cells, acc, caps, refs)
    write_csv(tdir / "accuracy.csv", head, rows)
    stats = all_stats(acc, a["tolerance_min_points"])
    tasks = list(cfg["vqc"]["tasks"])
    info = {t: label_info(cells, t, caps) for t in tasks}

    p1, p2, p4 = check_p1(stats, a), check_p2(stats, a), check_p4(stats, a)
    p3 = check_p3([c["detection"]["exact"] for c in lock["cells"].values()], a)

    # figures
    n_t = len(tasks)
    cols = 4
    fig, axes = plt.subplots(math.ceil(n_t / cols), cols, figsize=(13, 3.2 * math.ceil(n_t / cols)), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        for lb in [x for x in LABELS if x in acc[task]]:
            v = list(acc[task][lb].values())
            ax.errorbar(info[task][lb]["cap"], np.mean(v) * PTS, yerr=(np.std(v, ddof=1) * PTS if len(v) > 1 else 0),
                        fmt=MARKERS[lb], color=COLORS[lb], ms=7, mec="white", mew=1.0, elinewidth=1.2, capsize=0, label=lb)
        ax.set_title(task, fontsize=9, color="#3d3d3a")
        _style(ax)
    for ax in axes.flat[n_t:]:
        ax.set_visible(False)
    handles, labels_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=len(labels_), frameon=False, fontsize=8)
    fig.supxlabel("entangling capability (mean Meyer-Wallach Q)", fontsize=9)
    fig.supylabel("test accuracy (%), mean ± SD over seeds", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fdir / "accuracy_vs_capability.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    xs = np.arange(n_t)
    for off, lb in ((-0.12, "ring"), (0.12, "complete")):
        m = [paired_differences(acc[t], "oracle", lb) for t in tasks]
        ax.errorbar(xs + off, [v[0] for v in m], yerr=[0 if math.isnan(v[1]) else v[1] for v in m], fmt=MARKERS[lb],
                    color=COLORS[lb], ms=7, mec="white", mew=1.0, elinewidth=1.2, label=f"oracle minus {lb}")
    ax.axhline(0, color="#8a8986", linewidth=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(tasks, rotation=30, fontsize=8)
    ax.set_ylabel("accuracy points (paired by seed)", fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fdir / "excess_oracle_minus_ring_complete.png", dpi=160)
    plt.close(fig)

    pt = [t for t in a["p1_tasks"] if t in acc]
    fig, axes = plt.subplots(1, len(pt), figsize=(3.3 * len(pt), 3.4), squeeze=False)
    for ax, task in zip(axes.flat, pt):
        labs = [x for x in LABELS if x in acc[task]]
        for i, lb in enumerate(labs):
            v = list(acc[task][lb].values())
            ax.errorbar(i, np.mean(v) * PTS, yerr=(np.std(v, ddof=1) * PTS if len(v) > 1 else 0), fmt=MARKERS[lb],
                        color=COLORS[lb], ms=7, mec="white", mew=1.0, elinewidth=1.2)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=7)
        ax.set_title(task, fontsize=9, color="#3d3d3a")
        _style(ax)
    axes.flat[0].set_ylabel("test accuracy (%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fdir / "placement.png", dpi=160)
    plt.close(fig)

    # text
    L = [f"# Structure main analysis ({cfg['_config_path']})", "",
         f"Lock: `{cfg['lock_path']}` (created {lock['created_utc']}). Seeds {lock['seeds']}; {len(cells)} (task, seed) cells, "
         f"{lock['plan']['runs']} distinct runs, all present. Accuracies in % (mean ± SD over seeds).", "",
         "## Locked predictions", "",
         markdown_table(["prediction", "result", "detail"], [
             ["P1 placement", "PASS" if p1["passed"] else "FAIL",
              f"{sum(r['passed'] for r in p1['rows'])} of {len(p1['rows'])} placement tasks meet every condition"],
             ["P2 excess", "PASS" if p2["passed"] else "FAIL", f"oracle > ring and > complete on {p2['count']} of {p2['of']} (need {a['p2_min_tasks']})"],
             ["P3 detection", "PASS" if p3["passed"] else "FAIL", f"exact in {p3['exact']} of {p3['of']} ({_p(p3['rate'])}%; need {a['p3_min_exact_rate'] * 100:.0f}%)"],
             ["P4 solution", "PASS" if p4["passed"] else "FAIL",
              f"detected within tolerance of oracle on {p4['within']} of {p4['of']}; above mismatched and none on {p4['above']} "
              f"of {p4['of']} (need {a['p4_min_tasks']} each)"]]), "",
         "Locked wording: " + " ".join(f"**{k}** {v}" for k, v in lock["predictions"]["text"].items()), "",
         _decided_text(lock), "",
         "## Accuracy per task and topology", "", markdown_table(head, rows), "",
         "Figure: `figures/accuracy_vs_capability.png` (one point per topology, mean ± SD).", "",
         "## Placement", "",
         markdown_table(["task", "best", "tolerance (pts)", "oracle within tolerance of best", "mismatched minus none (pts)",
                         "chain_same_count minus none (pts)", "all conditions"],
                        [[r["task"], r["best"], f"{r['tolerance_points']:.2f}", _yn(r["oracle_within_best"]),
                          f"{r['mismatched_gain_points']:+.2f}",
                          f"{r['chain_gain_points']:+.2f}" if "chain_gain_points" in r else "(same list as oracle)", _yn(r["passed"])]
                         for r in p1["rows"]]), "", "Figure: `figures/placement.png`.", "",
         "## Excess entanglement", "",
         markdown_table(["task", "oracle minus ring (pts, paired)", "oracle minus complete (pts, paired)", "oracle above both means"],
                        [[t] + [("{:+.2f} ± {:.2f}".format(*paired_differences(acc[t], "oracle", lb)[:2])) for lb in ("ring", "complete")]
                         + [_yn(next(r["holds"] for r in p2["rows"] if r["task"] == t))] for t in tasks]), "",
         "Figure: `figures/excess_oracle_minus_ring_complete.png`.", "",
         "## Detector", ""]
    drows = []
    for c in lock["cells"].values():
        dd = c["detection"]
        drows.append([c["task"], c["seed"], _g(lock["tasks"][c["task"]]["spec"]["groups"]), _g(c["detected_groups"]), _yn(dd["exact"]),
                      _p(dd["pair_precision"]), _p(dd["pair_recall"]),
                      "; ".join(f"{{{','.join(map(str, x['candidate']))}}} {x['mean_improvement']:.4f} ± {x['se']:.4f}"
                                for x in dd["accepted"]) or "none"])
    L += [f"Exact recovery in {p3['exact']} of {p3['of']} (task, seed) cases (frozen in the lock).", "",
          markdown_table(["task", "seed", "true groups", "detected groups", "exact", "pair precision", "pair recall",
                          "accepted (mean improvement ± SE)"], drows), ""]
    store = [r for r in read_jsonl(store_path(cfg)) if r["family"] == "structure" and r["detector_hash"] == detector_hash(cfg)
             and r["profile_hash"] == profile_hash(cfg) and int(r["seed"]) in lock["seeds"]]
    if store:
        prof = {}
        for r in store:
            prof.setdefault(r["task"], []).append(r["profile"])
        L += ["Interaction-order profile on the main seeds (mean test accuracy, %):", "",
              markdown_table(["task", "order 1", "order <= 2", "order <= 3", "HGB"],
                             [[t] + [_p(float(np.mean([p[m]["test_acc"] for p in prof[t]]))) for m in MODEL_COLS]
                              for t in tasks if t in prof]), ""]
    L += ["## Solution: detected versus oracle, mismatched and none", "",
          markdown_table(["task", "detected", "oracle", "mismatched", "none", "detected minus oracle (pts)", "tolerance (pts)",
                          "within tolerance of oracle", "above mismatched and none"],
                         [[r["task"]] + [_p(stats[r["task"]]["means"][lb]) for lb in ("detected", "oracle", "mismatched", "none")]
                          + [f"{r['detected_minus_oracle_points']:+.2f}", f"{r['tolerance_points']:.2f}", _yn(r["within"]), _yn(r["above"])]
                          for r in p4["rows"]]), ""]
    sp_rows, sp_out = [], {}
    for t in tasks:
        keys = {}
        for c in cells:
            if c["task"] != t:
                continue
            for r in c["runs"]:
                keys.setdefault(r["key"], []).append(acc[t][r["labels"][0]][c["seed"]])
        xs = [caps[k]["mean"] for k in keys]
        ys = [float(np.mean(v)) for v in keys.values()]
        rho = spearman(xs, ys)
        sp_out[t] = rho
        sp_rows.append([t, len(keys), "n/a" if math.isnan(rho) else f"{rho:+.2f}"])
    L += ["## Exploratory: Spearman(capability, accuracy) per task", "",
          "Over the distinct lists of the task (each list's mean accuracy over the seeds that used it).", "",
          markdown_table(["task", "distinct lists", "Spearman"], sp_rows), ""]
    rep_lines, rep = _repair_section(cfg, specs, ladder, acc, stats)
    L += rep_lines
    (out_dir / "analysis.md").write_text("\n".join(L), encoding="utf-8")
    write_json(out_dir / "analysis.json", {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "stats": stats, "spearman": sp_out,
                                           "repair": rep, "accuracies": {t: {lb: {str(s): v for s, v in d_.items()}
                                                                              for lb, d_ in a_.items()} for t, a_ in acc.items()}})
    print(f"wrote {rel(out_dir / 'analysis.md')}: P1 {'PASS' if p1['passed'] else 'FAIL'}, P2 {'PASS' if p2['passed'] else 'FAIL'}, "
          f"P3 {'PASS' if p3['passed'] else 'FAIL'}, P4 {'PASS' if p4['passed'] else 'FAIL'}")
