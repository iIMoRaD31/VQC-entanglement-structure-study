"""Pilot report, confirmation report and the joint main analysis (every block of the main run is one
confirmatory set; analyze_all). The main analysis withholds confirmatory results while a block is
incomplete and then writes only a table labelled PARTIAL.

Required rung of a task (locked rule): rungs ordered by measured capability (ties by rung index);
best = highest mean test accuracy over the seeds; tolerance = max(sample SD (ddof=1) of the best
rung's accuracies, min points); required = the lowest-capability rung whose mean >= best - tolerance.
A task whose best mean is below the learnability floor is "not learned" and leaves the statistics.
Sensitivity: the same rule with the minimum tolerance raised to each value in sensitivity_points.
Best-of-seeds (exploratory, not locked): per rung the maximum test accuracy over seeds; best = the
highest maximum; required = the lowest-capability rung whose maximum >= best - best_of_seeds_tolerance
(plus 1e-9 against float rounding); reported with the number of seeds at that rung within the
tolerance of the best. H1-H3 use the locked rule only.
Not-learned tasks are excluded from H2's Spearman and listed separately next to the H1 table.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from pathlib import Path

from .common import load_config, markdown_table, read_json, read_jsonl, rel, stage_dir, study_path, write_csv, write_json
from .data import make_design

PTS = 100.0   # accuracy points per unit accuracy


def _ms(values) -> tuple:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def _fmt(mean, sd=None, scale=PTS, digits=1) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "n/a"
    s = f"{mean * scale:.{digits}f}"
    if sd is not None and not (isinstance(sd, float) and math.isnan(sd)):
        s += f" ± {sd * scale:.{digits}f}"
    return s


def classical_summary(rows: list) -> dict:
    """Per task: mean/SD of the three test accuracies and the two gaps, plus grid-edge counts."""
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    out = {}
    for task, rs in by.items():
        out[task] = {k: _ms([r[k]["test_acc"] for r in rs]) for k in ("lr", "svm", "additive")}
        out[task].update({k: _ms([r[k] for r in rs]) for k in ("svm_lr_gap", "interaction_gap")})
        out[task]["edges"] = {m: sorted({f"{p}:{e}" for r in rs for p, e in r[m]["edge"].items() if e})
                              for m in ("lr", "svm", "additive")}
        out[task]["n_seeds"] = len(rs)
    return out


def required_rung(accs: dict, capability: dict, min_tol: float, floor: float) -> dict:
    """accs = {rung: [test accuracies]}, capability = {rung: mean Q}. Accuracies in [0, 1]."""
    rungs = sorted(accs, key=lambda k: (capability[k], k))
    means = {k: float(np.mean(accs[k])) for k in rungs}
    best = max(rungs, key=lambda k: (means[k], -capability[k], -k))
    sd = float(np.std(accs[best], ddof=1)) if len(accs[best]) > 1 else float("nan")
    tol = max(sd if not math.isnan(sd) else 0.0, min_tol)
    learned = means[best] >= floor
    required = next(k for k in rungs if means[k] >= means[best] - tol)
    return {"required": required if learned else None, "best": best, "best_mean": means[best], "best_sd": sd,
            "tolerance": tol, "learned": learned, "order": rungs, "means": means}


def best_of_seeds(accs: dict, capability: dict, tol: float, floor: float) -> dict:
    """Exploratory sensitivity: the required-rung rule on the per-rung maximum over seeds (see module doc)."""
    rungs = sorted(accs, key=lambda k: (capability[k], k))
    mx = {k: float(np.max(accs[k])) for k in rungs}
    best = max(rungs, key=lambda k: (mx[k], -capability[k], -k))
    threshold = mx[best] - tol - 1e-9
    required = next(k for k in rungs if mx[k] >= threshold)
    return {"required": required, "best": best, "best_max": mx[best], "tolerance": tol,
            "seeds_within": int(sum(v >= threshold for v in accs[required])), "n_seeds": len(accs[required]),
            "best_max_below_floor": mx[best] < floor, "max": mx}


def escape_epoch(val_acc_history, threshold: float):
    """First epoch (1-based) whose validation accuracy is >= threshold, or None ("never")."""
    for epoch, v in enumerate(val_acc_history or [], 1):
        if v >= threshold - 1e-12:
            return epoch
    return None


def init_summaries(run: dict) -> list:
    """Per initialization of a run: init_index, val_loss, val_acc, best_epoch, epochs_run, hit_max_epochs and
    val_acc_history. Runs from before the `inits` field count as one initialization with the run's own
    history; an initialization without a stored history gets the run's history if it is the kept one, else None."""
    if not run.get("inits"):
        return [{"init_index": 0, "init_seed": run.get("init_seed"), "val_loss": run["val_loss"], "val_acc": run["val_acc"],
                 "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"], "hit_max_epochs": run["hit_max_epochs"],
                 "val_acc_history": run["history"]["val_acc"]}]
    chosen = int(run.get("chosen_init", 0))
    out = []
    for i in run["inits"]:
        h = i.get("val_acc_history")
        if h is None and int(i["init_index"]) == chosen:
            h = run["history"]["val_acc"]
        out.append({**i, "val_acc_history": h})
    return out


CLASSES = ("below", "at", "above")


def cell_class(rung: int, predicted: int) -> str:
    """Position of a rung relative to the task's predicted rung."""
    return "below" if rung < predicted else ("at" if rung == predicted else "above")


def count_cells_by_class(tasks: list, ladder: list, predicted: dict) -> dict:
    counts = {c: 0 for c in CLASSES}
    for t in tasks:
        for k in ladder:
            counts[cell_class(int(k), int(predicted[t]))] += 1
    return counts


def recipe_text(cfg: dict) -> str:
    tr = cfg["train"]
    k = int(tr.get("n_inits", 1))
    return (f"Adam, lr {tr['lr']}, batch {tr['batch_size']}, at most {tr['max_epochs']} epochs, early stopping on the "
            f"validation BCE with patience {tr['patience']} and best-weight restore, quantum parameters ~ "
            f"N(0, {tr['init_std']}^2), PyTorch default head init, {k} initialization{'s' if k > 1 else ''} per run"
            + (" (the lowest validation loss is kept)" if k > 1 else ""))


def _projection(cfg: dict, n_runs: int, bases: list, measured_workers: set) -> list:
    """Markdown lines: hours for n_runs runs at each worker count, per basis (label, seconds per run)."""
    hw = cfg["hardware"]
    pc, lc = int(hw["physical_cores"]), int(hw["logical_cpus"])
    ws = [int(w) for w in cfg["report"]["projection_workers"]]
    header = ["basis"] + [f"{w} worker{'s' if w > 1 else ''} (h)" for w in ws]
    rows = [[label] + [f"{n_runs * sec / w / 3600:.1f}" for w in ws] for label, sec in bases]
    above = [w for w in ws if w > pc]
    notes = [f"Hours = runs x seconds per run / workers (perfect scaling assumed). This machine has {pc} physical "
             f"cores and {lc} logical CPUs."]
    if above:
        notes.append(f"Worker counts above {pc} ({', '.join(map(str, above))}) use hyperthreads: the step from {pc} "
                     f"to {max(above)} workers is expected to give little, so read those columns as optimistic.")
    if measured_workers:
        mw = ", ".join(str(w) for w in sorted(measured_workers))
        notes.append(f"Per-run times were measured with {mw} concurrent worker(s); runs that share cores are slower "
                     f"than runs alone, so the columns with fewer workers than that are pessimistic.")
    else:
        notes.append("The number of concurrent workers was not recorded for these runs (they predate that field).")
    return [markdown_table(header, rows), "", " ".join(notes), ""]

# ============================================================================= pilot report

def recipe_note(cfg: dict) -> str:
    return (f"Recipe used here: {recipe_text(cfg)}. Reference point: the earlier project's training loop (Adam, "
            "lr 0.05, batch 32, at most 100 epochs, early stopping on validation BCE with patience 10 and best-weight "
            "restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init); any difference from it is a change "
            "approved after the first pilot (PILOT_REVIEW.md). Implementation differences, not recipe differences: "
            "rotation layers are applied as one Kronecker-product matrix instead of qubit by qubit; the initialization "
            "is seeded in a forked torch RNG state (init seed = init_seed_base + seed [+ j x init_seed_stride for "
            "initialization j], identical for every task and rung) instead of a global seed; data are drawn from one "
            "stream per (seed, task, split).")


def _trainability(cfg, task, rung, rows, ref_acc, predicted) -> str:
    gap = float(cfg["trainability"]["gap_points"]) / PTS
    mean = float(np.mean([r["test_acc"] for r in rows]))
    hit = sum(r["hit_max_epochs"] for r in rows)
    early = sum(r["best_epoch"] <= int(cfg["trainability"]["early_best_epoch"]) for r in rows)
    notes = []
    if hit:
        notes.append(f"{hit}/{len(rows)} hit the epoch limit")
    if early:
        notes.append(f"{early}/{len(rows)} best epoch <= {cfg['trainability']['early_best_epoch']}")
    if rung >= predicted:
        # Representability is verified by hand for rung r-1 only; rungs above it are not assumed to
        # contain the solution (a CNOT cannot be switched off), so this label states the position only.
        label = "reached (at or above predicted rung" if mean >= ref_acc - gap else "at or above predicted rung, not reached ("
        verdict = f"{label}{'; ' if label.endswith('rung') else ''}best classical {ref_acc * PTS:.1f})"
    else:
        verdict = "below predicted rung (lower accuracy expected)"
    return verdict + ("; " + "; ".join(notes) if notes else "")


def pilot_report(cfg: dict, main_cfg_path: str) -> None:
    d = stage_dir(cfg)
    design = make_design(cfg)
    lines = ["# Pilot report", "", f"Config: `{cfg['_config_path']}`. Seeds: {cfg['seeds']}.", ""]
    problems = []

    # 1. self-checks
    lines += ["## 1. Self-checks", ""]
    sc_path = d / "selfcheck.json"
    if sc_path.exists():
        sc = read_json(sc_path)
        rows = []
        for name in sorted(sc["results"]):
            r = sc["results"][name]
            detail = r.get("error") or "; ".join(r.get("failures", [])) or (
                f"max abs diff {r['max_abs_diff']:.2e} (tol {r['tol']:.0e})" if "max_abs_diff" in r else "")
            rows.append([name, "PASS" if r["passed"] else "FAIL", detail])
            if not r["passed"]:
                problems.append(f"self-check {name} failed: {detail}")
        lines += [markdown_table(["check", "status", "detail"], rows), ""]
        data_info = sc["results"].get("4_data", {}).get("tasks", {})
        if data_info:
            rows = []
            for t, info in data_info.items():
                rows.append([t, f"{info.get('P_mean', float('nan')):.4f}", f"{info.get('P_var', float('nan')):.4f}",
                             f"{info.get('corr_P_A', float('nan')):.4f}", f"{info.get('additive_R2_on_P', float('nan')):.4f}",
                             f"{info['raw_positive_fraction']:.4f}", f"{min(info['flip_fraction_per_feature']):.4f}"])
            lines += ["Data self-check details:", "",
                      markdown_table(["task", "P mean", "P var", "corr(P, A)", "additive R² on P", "raw positive fraction",
                                      "min flip fraction"], rows), ""]
    else:
        lines += ["Not run yet.", ""]
        problems.append("selfcheck not run")

    # 2. data check: classical baselines, ceilings, learning curve
    lines += ["## 2. Data check: classical baselines (test accuracy, %, mean ± SD over seeds)", ""]
    cls = classical_summary(read_jsonl(d / "classical.jsonl"))
    ceil = {r["task"]: r for r in read_jsonl(d / "ceiling.jsonl")}
    ref = read_json(d / "reference.json")["tasks"] if (d / "reference.json").exists() else {}
    rows = []
    for t in cfg["data"]["tasks"]:
        c = cls.get(t)
        if not c:
            rows.append([t, design.order(t) or "-"] + ["missing"] * 8)
            problems.append(f"classical results missing for {t}")
            continue
        edges = "; ".join(f"{m}: {', '.join(v)}" for m, v in c["edges"].items() if v) or "none"
        rows.append([t, design.order(t) or "-", _fmt(*c["lr"]), _fmt(*c["svm"]), _fmt(*c["additive"]),
                     _fmt(*c["svm_lr_gap"], digits=2), _fmt(*c["interaction_gap"], digits=2),
                     _fmt(ceil[t]["ceiling_acc"]) if t in ceil else "missing",
                     f"{ref[t]['tau']:.4f} / {ref[t]['margin']:.4f}" if t in ref else "n/a", edges])
        if c["svm"][0] < float(cfg["analysis"]["learnability_floor"]):
            problems.append(f"{t}: SVM accuracy {c['svm'][0] * PTS:.1f}% is below the learnability floor")
        if any(c["edges"].values()):
            problems.append(f"{t}: a chosen hyperparameter sits at a grid edge ({edges})")
    lines += [markdown_table(["task", "r", "LR", "RBF-SVM", "additive", "svm_lr_gap (pts)", "interaction_gap (pts)",
                              "additive ceiling", "tau / margin", "grid edges"], rows), ""]
    lc = read_jsonl(d / "learning_curve.jsonl")
    if lc:
        by = defaultdict(list)
        for r in lc:
            by[(r["task"], r["n_train"])].append(r["svm"]["test_acc"])
        ns = sorted({n for _, n in by})
        tasks = [t for t in cfg["classical"]["learning_curve"]["tasks"]]
        lines += ["RBF-SVM learning curve (test accuracy, %):", "",
                  markdown_table(["task"] + [f"n_train {n}" for n in ns],
                                 [[t] + [_fmt(*_ms(by[(t, n)])) if (t, n) in by else "missing" for n in ns] for t in tasks]), ""]

    # 3. capability
    lines += ["## 3. Entangling capability (Meyer-Wallach, ansatz only)", ""]
    cap_path = d / "capability.json"
    cap = read_json(cap_path) if cap_path.exists() else None
    if cap:
        lines += [markdown_table(["rung", "CNOT pairs", "mean Q", "SD", "step from previous rung"],
                                 [[r["rung"], r["n_pairs"], f"{r['mean']:.4f}", f"{r['sd']:.4f}",
                                   f"{r['mean'] - cap['rungs'][i - 1]['mean']:+.4f}" if i else "-"]
                                  for i, r in enumerate(cap["rungs"])]), "",
                  f"Proposed ladder (keep rung 0 and every rung whose mean Q exceeds the last kept rung's by at least "
                  f"{cap['min_step']}): **{cap['proposed_ladder']}**", ""]
        if cap["non_monotone_steps"]:
            nm = ", ".join(f"rung {k} ({m:.4f} < {p:.4f})" for k, m, p in cap["non_monotone_steps"])
            lines += [f"Non-monotone steps: {nm}", ""]
            problems.append(f"capability is not monotone in rung index: {nm}")
    else:
        lines += ["Not run yet.", ""]
        problems.append("capability not run")

    # 4. VQC pilot
    lines += ["## 4. VQC pilot (test accuracy, %, mean ± SD over seeds)", ""]
    runs = read_jsonl(d / "runs.jsonl")
    by = defaultdict(list)
    for r in runs:
        by[(r["task"], r["rung"])].append(r)
    rows = []
    plan_tasks = list(cfg["vqc_plan"].get("tasks") or cfg["vqc_plan"].get("cells", {}))
    for (t, k) in sorted(by, key=lambda tk: (plan_tasks.index(tk[0]) if tk[0] in plan_tasks else 99, tk[1])):
        rs = by[(t, k)]
        c = cls.get(t, {})
        ref_acc = max(c.get("svm", (0,))[0], c.get("additive", (0,))[0]) if c else float("nan")
        verdict = _trainability(cfg, t, k, rs, ref_acc, design.predicted_rung(t)) if c else "no classical reference"
        if "not reached" in verdict:
            problems.append(f"{t} rung {k}: at or above predicted rung, not reached ({_fmt(*_ms([r['test_acc'] for r in rs]))})")
        rows.append([t, k, len(rs), _fmt(*_ms([r["test_acc"] for r in rs])), _fmt(*_ms([r["train_acc"] for r in rs])),
                     _fmt(*c["svm"]) if c else "n/a", _fmt(*c["additive"]) if c else "n/a", _fmt(*c["lr"]) if c else "n/a",
                     f"{np.mean([r['epochs_run'] for r in rs]):.0f}", f"{np.mean([r['best_epoch'] for r in rs]):.0f}",
                     f"{np.mean([r['mean_grad_norm'] for r in rs]):.2e}", verdict])
    if rows:
        lines += [markdown_table(["task", "rung", "seeds", "VQC test", "VQC train", "SVM", "additive", "LR", "epochs",
                                  "best epoch", "mean grad norm", "trainability verdict"], rows), ""]
    else:
        lines += ["No pilot runs yet.", ""]
        problems.append("no VQC pilot runs")

    # 5. timing and projection
    lines += ["## 5. Timing and projected main run", ""]
    if runs:
        secs = [r["job_s"] for r in runs]
        per_rung = defaultdict(list)
        for r in runs:
            per_rung[r["rung"]].append(r["job_s"])
        lines += [f"Seconds per run (data + training + evaluation): mean {np.mean(secs):.1f}, median "
                  f"{np.median(secs):.1f}, max {np.max(secs):.1f} over {len(secs)} runs (1 torch thread per run).", "",
                  markdown_table(["rung", "runs", "mean s"], [[k, len(v), f"{np.mean(v):.1f}"] for k, v in sorted(per_rung.items())]), ""]
        try:
            main_cfg = load_config(main_cfg_path)
            ladder = cap["proposed_ladder"] if cap else [int(k) for k in main_cfg["ladder"]]
            n_runs = len(main_cfg["data"]["tasks"]) * len(ladder) * len(main_cfg["seeds"])
            lines += [f"Main run with the proposed ladder: {len(main_cfg['data']['tasks'])} tasks x {len(ladder)} rungs x "
                      f"{len(main_cfg['seeds'])} seeds = {n_runs} runs, at this pilot's recipe and mean seconds per "
                      f"run (assumes the same per-run cost on every rung and task):", ""]
            lines += _projection(cfg, n_runs, [("pilot mean seconds per run", float(np.mean(secs)))],
                                 {int(r["workers"]) for r in runs if "workers" in r})
        except Exception as exc:   # the projection must not hide the rest of the report
            lines += [f"Projection unavailable: {exc}", ""]
    else:
        lines += ["No runs yet.", ""]

    # 6. discrepancies
    lines += ["## 6. Discrepancies and notes", "", recipe_note(cfg), ""]
    lines += [f"- {p}" for p in problems] if problems else ["- none detected"]
    path = d / "pilot_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {rel(path)}")


# ============================================================================= main analysis

def h_checks(req: dict, design, tasks: list, pred: dict, a: dict, position: dict, exclude=()) -> dict:
    """H1, H2 (and H3 inputs) over `tasks` minus `exclude`; not-learned and incomplete tasks are left out of
    H1 and H2 and listed separately."""
    from scipy.stats import spearmanr

    use = [t for t in tasks if t not in set(exclude)]
    complete = [t for t in use if req.get(t) and not req[t].get("incomplete")]
    learned = [t for t in complete if req[t]["learned"]]
    h1 = {t: req[t]["required"] == pred[t] for t in learned}
    within = {t: abs(position[req[t]["required"]] - position[pred[t]]) <= 1 for t in learned}
    ints = [t for t in learned if design.order(t) is not None]
    x, y = [design.order(t) for t in ints], [req[t]["required"] for t in ints]
    sp = float(spearmanr(x, y)[0]) if len(ints) >= 3 and len(set(x)) > 1 and len(set(y)) > 1 else None
    return {"tasks": use, "h1": h1, "within_one": within, "h1_all_match": bool(h1) and all(h1.values()),
            "h2_tasks": ints, "spearman": sp, "h2_supported": sp is not None and sp >= float(a["h2_min_spearman"]),
            "not_learned": [t for t in complete if not req[t]["learned"]],
            "incomplete": [t for t in use if t not in complete]}


def analyze_all(cfg: dict) -> None:
    """Joint analysis of every block (one confirmatory set) into analysis_dir.

    While any block is incomplete it writes only a table labelled PARTIAL (accuracy per task and rung
    so far) and no confirmatory result. When every block is complete: accuracy per task and rung, the
    locked required-rung rule with the 1.0 / 2.0-point sensitivities and best-of-seeds, H1 (not-learned
    tasks listed separately), H2 over the learned int_r tasks, H3, the exploratory H1 count and H2
    without analysis.sensitivity_exclude_tasks, correlations with the classical gaps, the classical
    table, rung 0 vs the additive model, per cell of multi-initialization runs the escaped
    initializations and epochs, and two figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import kendalltau, spearmanr

    from .circuits import build_ladder
    from .lock import block_configs, require_lock
    from .vqc import main_jobs

    blocks = block_configs(cfg)
    locks = [require_lock(b) for b in blocks]
    out = study_path(cfg["analysis_dir"])
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    design = make_design(cfg)
    a = cfg["analysis"]
    floor = float(a["learnability_floor"])
    min_tol = float(a["tolerance_min_points"]) / PTS
    bos_tol = float(a["best_of_seeds_tolerance_points"]) / PTS
    excl = list(a.get("sensitivity_exclude_tasks", []))
    ladder = [r["rung"] for r in locks[0]["ladder"]]
    capability = {r["rung"]: r["capability_mean"] for r in locks[0]["ladder"]}
    cap_order = sorted(ladder, key=lambda k: (capability[k], k))
    position = {k: i for i, k in enumerate(cap_order)}
    seeds = [int(s) for s in locks[0]["seeds"]]
    tasks = [t for L in locks for t in L["tasks"]]
    block_of = {t: L["block"] for L in locks for t in L["tasks"]}
    pred = {t: L["predictions"][t]["predicted_rung"] for L in locks for t in L["tasks"]}
    ceil = {t: v for L in locks for t, v in L["additive_ceiling"].items()}

    acc, by_cell, missing, n_plan = defaultdict(dict), defaultdict(dict), {}, 0
    for b in blocks:
        plan = {(t, k, s) for t, k, s in main_jobs(b, build_ladder(b))}
        n_plan += len(plan)
        runs = [r for r in read_jsonl(stage_dir(b) / "runs.jsonl") if (r["task"], r["rung"], r["seed"]) in plan]
        for r in runs:
            acc[r["task"]].setdefault(r["rung"], {})[r["seed"]] = r["test_acc"]
            by_cell[(r["task"], r["rung"])][r["seed"]] = r
        missing[b["block"]] = len(plan) - len(runs)
    n_runs = n_plan - sum(missing.values())

    # ---- accuracy per task and rung (written in both modes)
    rows = []
    for t in tasks:
        for k in cap_order:
            vals = list(acc[t].get(k, {}).values())
            m, s = _ms(vals)
            rows.append([t, block_of[t], k, f"{capability[k]:.4f}", len(vals), m, s])
    acc_header = ["task", "block", "rung", "capability", "n_seeds", "test_acc_mean", "test_acc_sd"]
    acc_md = markdown_table(["task", "block", "rung", "Q", "seeds", "test acc (%)"],
                            [[r[0], r[1], r[2], r[3], r[4], _fmt(r[5], r[6])] for r in rows])

    if any(missing.values()):
        label = (f"PARTIAL: {n_runs} of {n_plan} runs done ("
                 + ", ".join(f"{k}: {v} missing" for k, v in missing.items())
                 + "). Confirmatory results (required rungs, H1-H3) are withheld until every block is complete.")
        write_csv(tdir / "PARTIAL_accuracy_by_rung.csv", ["status"] + acc_header, [["PARTIAL"] + r for r in rows])
        (tdir / "PARTIAL_accuracy_by_rung.md").write_text(f"**{label}**\n\n{acc_md}\n")
        (out / "analysis_PARTIAL.md").write_text(f"# Main analysis: PARTIAL\n\n**{label}**\n\n"
                                                 "Accuracy so far: `tables/PARTIAL_accuracy_by_rung.md`.\n")
        print(f"analyze: {label}\nwrote {rel(out / 'analysis_PARTIAL.md')} and tables/PARTIAL_accuracy_by_rung.md")
        return
    for stale in (tdir / "PARTIAL_accuracy_by_rung.csv", tdir / "PARTIAL_accuracy_by_rung.md", out / "analysis_PARTIAL.md"):
        if stale.exists():
            stale.unlink()
    write_csv(tdir / "accuracy_by_rung.csv", acc_header, rows)
    (tdir / "accuracy_by_rung.md").write_text(acc_md + "\n")

    # ---- required rung (locked rule), sensitivities, best-of-seeds
    req = {}
    for t in tasks:
        accs = {k: list(acc[t][k].values()) for k in ladder}
        q = required_rung(accs, capability, min_tol, floor)
        q["sensitivity"] = {str(p): required_rung(accs, capability, float(p) / PTS, floor)["required"]
                            for p in a["sensitivity_points"]}
        q["best_of_seeds"] = best_of_seeds(accs, capability, bos_tol, floor)
        q["incomplete"] = False
        req[t] = q
    rows = []
    for t in tasks:
        q, b = req[t], req[t]["best_of_seeds"]
        obs = q["required"]
        rows.append([t, design.order(t) or "-", pred[t], obs if q["learned"] else "not learned",
                     f"{capability[obs]:.4f}" if obs is not None else "", q["best"], _fmt(q["best_mean"], q["best_sd"]),
                     f"{q['tolerance'] * PTS:.2f}", ", ".join(f"{p} pts: {v}" for p, v in q["sensitivity"].items()),
                     f"rung {b['required']}; {b['seeds_within']}/{b['n_seeds']} seeds within {b['tolerance'] * PTS:.1f} pts "
                     f"of the best maximum {b['best_max'] * PTS:.1f}" + (" (below the floor)" if b["best_max_below_floor"] else "")])
    header = ["task", "r", "predicted rung", "required rung", "required Q", "best rung", "best acc (%)", "tolerance (pts)",
              "sensitivity (min tolerance)", "best-of-seeds (exploratory)"]
    write_csv(tdir / "required_rung.csv", header, rows)
    (tdir / "required_rung.md").write_text(markdown_table(header, rows) + "\n")

    # ---- locked checks and the exploratory version without the excluded tasks
    main_chk = h_checks(req, design, tasks, pred, a, position)
    sens_chk = h_checks(req, design, tasks, pred, a, position, exclude=excl) if excl else None
    rows = [[t, pred[t], req[t]["required"], "yes" if main_chk["h1"][t] else "no",
             "yes" if main_chk["within_one"][t] else "no"] for t in main_chk["h1"]]
    header = ["task", "predicted rung", "required rung", "exact match", "within one rung"]
    write_csv(tdir / "predictions_vs_observed.csv", header, rows)
    (tdir / "predictions_vs_observed.md").write_text(markdown_table(header, rows) + "\n")
    nl_rows = [[t, design.order(t) or "-", pred[t], req[t]["best"], _fmt(req[t]["best_mean"], req[t]["best_sd"])]
               for t in main_chk["not_learned"]]
    nl_header = ["task", "r", "predicted rung", "best rung", "best acc (%)"]
    write_csv(tdir / "not_learned.csv", nl_header, nl_rows)
    (tdir / "not_learned.md").write_text(markdown_table(nl_header, nl_rows) + "\n")

    rows_c = []
    for b in blocks:
        rows_c += read_jsonl(stage_dir(b) / "classical.jsonl")
    cls = classical_summary([r for r in rows_c if r["task"] in tasks and int(r["seed"]) in seeds])
    h3 = {}
    if "add_curved" in cls and "int_2" in cls:
        h3["svm_lr_gap_add_curved"] = cls["add_curved"]["svm_lr_gap"][0]
        h3["svm_lr_gap_int_2"] = cls["int_2"]["svm_lr_gap"][0]
        h3["interaction_gap_add_curved"] = cls["add_curved"]["interaction_gap"][0]
        h3["required_rung_add_curved"] = req.get("add_curved", {}).get("required")
        h3["supported"] = (h3["svm_lr_gap_add_curved"] > h3["svm_lr_gap_int_2"]
                           and abs(h3["interaction_gap_add_curved"]) * PTS <= float(a["h3_max_abs_interaction_gap_points"])
                           and h3["required_rung_add_curved"] == 0)

    corr = {}
    learned = [t for t in tasks if req[t]["learned"]]
    for g in ("svm_lr_gap", "interaction_gap"):
        ts = [t for t in learned if t in cls]
        x, y = [cls[t][g][0] for t in ts], [req[t]["required"] for t in ts]
        corr[f"required_rung_vs_{g}"] = ({"n": len(ts), "spearman": float(spearmanr(x, y)[0]), "kendall": float(kendalltau(x, y)[0])}
                                         if len(ts) >= 3 and len(set(x)) > 1 and len(set(y)) > 1 else
                                         {"n": len(ts), "spearman": None, "kendall": None})

    # ---- classical table and rung 0 vs the additive model
    rows = []
    for t in tasks:
        c = cls.get(t)
        if c:
            rows.append([t, design.order(t) or "-", _fmt(*c["lr"]), _fmt(*c["svm"]), _fmt(*c["additive"]),
                         _fmt(*c["svm_lr_gap"], digits=2), _fmt(*c["interaction_gap"], digits=2), _fmt(ceil[t]),
                         "; ".join(f"{m}: {', '.join(v)}" for m, v in c["edges"].items() if v) or "none"])
    header = ["task", "r", "LR", "RBF-SVM", "additive", "svm_lr_gap (pts)", "interaction_gap (pts)", "additive ceiling",
              "grid edges"]
    write_csv(tdir / "classical.csv", header, rows)
    (tdir / "classical.md").write_text(markdown_table(header, rows) + "\n")
    rows = []
    for t in tasks:
        v0, c = list(acc[t].get(0, {}).values()), cls.get(t)
        if v0 and c:
            rows.append([t, _fmt(*_ms(v0)), _fmt(*c["additive"]), f"{(np.mean(v0) - c['additive'][0]) * PTS:+.2f}"])
    header = ["task", "VQC rung 0", "additive model", "difference (pts)"]
    write_csv(tdir / "rung0_vs_additive.csv", header, rows)
    (tdir / "rung0_vs_additive.md").write_text(markdown_table(header, rows) + "\n")

    # ---- per cell of multi-initialization runs: escaped initializations and epochs
    thr = float(a["escape_val_acc"])
    rows = []
    for t in tasks:
        if not any(int(r.get("n_inits", 1)) > 1 for k in ladder for r in by_cell[(t, k)].values()):
            continue
        for k in cap_order:
            rs = by_cell[(t, k)]
            esc, ep_kept, ep_all = [], [], []
            for s in seeds:
                inits = init_summaries(rs[s])
                esc.append(f"{sum(escape_epoch(i['val_acc_history'], thr) is not None for i in inits if i['val_acc_history'] is not None)}/{len(inits)}")
                ep_kept.append(str(rs[s]["epochs_run"]))
                ep_all.append(str(sum(i["epochs_run"] for i in inits)))
            rows.append([t, k, _per_seed(rs, seeds, "test_acc", lambda v: f"{v * PTS:.1f}"),
                         _fmt(*_ms([rs[s]["test_acc"] for s in seeds])), " / ".join(esc), " / ".join(ep_kept),
                         " / ".join(ep_all)])
    header = ["task", "rung", "test acc per seed (%)", "mean ± SD", f"inits escaped (val acc >= {thr}) per seed",
              "epochs run per seed (kept init)", "epochs per seed (all inits)"]
    write_csv(tdir / "multi_init_cells.csv", header, rows)
    (tdir / "multi_init_cells.md").write_text(markdown_table(header, rows) + "\n")

    # ---- figures
    n_t = len(tasks)
    cols = 3
    fig, axes = plt.subplots(math.ceil(n_t / cols), cols, figsize=(12, 3.4 * math.ceil(n_t / cols)), squeeze=False)
    for ax, t in zip(axes.ravel(), tasks):
        xs = list(range(len(cap_order)))
        ms = [_ms(list(acc[t].get(k, {}).values())) for k in cap_order]
        ax.errorbar(xs, [m * PTS for m, _ in ms], yerr=[(s if not math.isnan(s) else 0) * PTS for _, s in ms],
                    fmt="o-", ms=4, capsize=3, color="#2a78d6")
        c = cls.get(t)
        if c:
            for key, ls in (("svm", ":"), ("additive", "--"), ("lr", "-.")):
                ax.axhline(c[key][0] * PTS, ls=ls, color="#5f5e5a", lw=0.9, label=key.upper() if key != "additive" else "additive")
        ax.axvline(position[pred[t]], color="#eb6834", lw=1, alpha=0.7)
        ax.set_xticks(xs, [str(k) for k in cap_order], fontsize=8)
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_xlabel("rung (ordered by capability)", fontsize=8)
        ax.set_ylabel("test accuracy (%)", fontsize=8)
    for ax in axes.ravel()[n_t:]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fdir / "accuracy_vs_rung.png", dpi=160)
    plt.close(fig)

    ints = main_chk["h2_tasks"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([design.order(t) for t in ints], [req[t]["required"] for t in ints], "o", color="#2a78d6", label="observed")
    int_all = sorted((design.order(t), t) for t in tasks if design.order(t) is not None)
    axes[0].plot([r for r, _ in int_all], [pred[t] for _, t in int_all], "-", color="#eb6834",
                 label="prediction (rung = r - 1, mapped to the ladder)")
    axes[0].set_xlabel("interaction order r")
    axes[0].set_ylabel("required rung")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].plot([design.order(t) for t in ints], [capability[req[t]["required"]] for t in ints], "o", color="#2a78d6")
    axes[1].set_xlabel("interaction order r")
    axes[1].set_ylabel("required capability Q")
    fig.tight_layout()
    fig.savefig(fdir / "required_rung_vs_r.png", dpi=160)
    plt.close(fig)

    # ---- summary
    def h_text(ch: dict) -> list:
        return [f"- H1 (required rung = predicted rung, every learned task): "
                f"{'supported' if ch['h1_all_match'] else 'not supported'} ({sum(ch['h1'].values())}/{len(ch['h1'])} tasks match)",
                f"  - listed separately, not counted in H1 or H2: not learned {ch['not_learned'] or 'none'}",
                f"- H2 (Spearman(required rung, r) >= {a['h2_min_spearman']} over {ch['h2_tasks']}): "
                f"{'supported' if ch['h2_supported'] else 'not supported'} (Spearman = {ch['spearman']}, n = {len(ch['h2_tasks'])})"]

    summary = {"blocks": {L["block"]: L["config_path"] for L in locks}, "n_runs": n_runs,
               "locked": {"H1": {"per_task": main_chk["h1"], "all_match": main_chk["h1_all_match"]},
                          "H2": {"spearman": main_chk["spearman"], "tasks": main_chk["h2_tasks"],
                                 "supported": main_chk["h2_supported"]},
                          "H3": h3, "not_learned": main_chk["not_learned"]},
               "exploratory": {"without": excl, "checks_without": sens_chk, "correlations": corr,
                               "best_of_seeds": {t: q["best_of_seeds"] for t, q in req.items()},
                               "sensitivity": {t: q["sensitivity"] for t, q in req.items()}},
               "required": {t: {k: v for k, v in q.items() if k != "order"} for t, q in req.items()}}
    write_json(out / "analysis.json", summary)
    md = ["# Main analysis: one confirmatory set", "",
          f"Blocks: " + ", ".join(f"{L['block']} (`{L['config_path']}`: {', '.join(L['tasks'])})" for L in locks)
          + f". Runs: {n_runs} of {n_plan}.", "", "## Locked checks", "", *h_text(main_chk),
          f"- H3 (add_curved): {'supported' if h3.get('supported') else 'not supported'} ({h3})", "",
          "Tables: `tables/predictions_vs_observed.md` (H1), `tables/not_learned.md`, `tables/required_rung.md`.", "",
          "## Exploratory (not locked)", ""]
    if sens_chk:
        md += [f"Without {excl}:", "", *h_text(sens_chk), ""]
    md += [f"Best-of-seeds required rung (maximum over seeds, tolerance {bos_tol * PTS:.1f} pts) and the "
           f"{', '.join(map(str, a['sensitivity_points']))}-point tolerances: `tables/required_rung.md`, next to the locked rule.", "",
           markdown_table(["pair", "n", "Spearman", "Kendall"], [[k, v["n"], v["spearman"], v["kendall"]] for k, v in corr.items()]),
           "", f"Multi-initialization cells (escaped initializations, epochs): `tables/multi_init_cells.md`.", "",
           "Tables are in `tables/`, figures in `figures/`."]
    (out / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {rel(out / 'analysis.md')}, {rel(out / 'analysis.json')}, tables/ and figures/")


# ============================================================================= confirmation report

def _per_seed(rs: dict, seeds: list, key: str, fmt) -> str:
    return " / ".join(fmt(rs[s][key]) if s in rs else "-" for s in seeds)


def _epochs_per_run(run: dict, cap: int | None = None) -> int:
    """Epochs over all initializations of a run; with cap, each initialization's epochs are capped at cap."""
    return int(sum(min(i["epochs_run"], cap) if cap else i["epochs_run"] for i in init_summaries(run)))


def _block_projection(cfg: dict, title: str, block_cfg: dict, source_label: str, source_runs: list,
                      measured_workers: int, cap: int | None = None) -> list:
    """Projected hours of one main block from pilot runs, by cell class (see confirm_report)."""
    from .lock import predicted_rungs

    design = make_design(block_cfg)
    ladder = [int(k) for k in block_cfg["ladder"]]
    tasks = list(block_cfg["data"]["tasks"])
    pred_main = {t: p["predicted_rung"] for t, p in predicted_rungs(block_cfg, design, ladder).items()}
    counts = count_cells_by_class(tasks, ladder, pred_main)
    n_seeds = len(block_cfg["seeds"])
    lines = [f"### {title}", ""]
    src = [r for r in source_runs if r["task"] in tasks]
    if not src:
        return lines + [f"No {source_label} runs of these tasks yet.", ""]
    timed = [r for r in src if int(r.get("workers", -1)) == measured_workers]
    timing = f"seconds per epoch from the {len(timed)} {source_label} runs made with {measured_workers} concurrent workers"
    if not timed:
        timed = src
        timing = f"no {source_label} run was made with {measured_workers} workers, so seconds per epoch come from all {len(src)} runs"
    spe = float(np.mean([r.get("wall_s_all_inits", r["wall_s"]) / r.get("epochs_all_inits", r["epochs_run"]) for r in timed]))
    overhead = float(np.mean([r["job_s"] - r.get("wall_s_all_inits", r["wall_s"]) for r in timed]))
    ep = {c: [] for c in CLASSES}
    used = {c: set() for c in CLASSES}
    for r in src:
        c = cell_class(int(r["rung"]), design.predicted_rung(r["task"]))
        ep[c].append(_epochs_per_run(r, cap))
        used[c].add(f"{r['task']} rung {r['rung']}")
    rows = [[c, counts[c], counts[c] * n_seeds, ", ".join(sorted(used[c])) or "none", len(ep[c]),
             f"{np.mean(ep[c]):.0f} ({min(ep[c])}-{max(ep[c])})" if ep[c] else "n/a"] for c in CLASSES]
    lines += [markdown_table(["cell class", "cells in block", "runs", f"{source_label} cells used", f"{source_label} runs",
                              "epochs per run: mean (min-max)"], rows), ""]
    missing = [c for c in CLASSES if counts[c] and not ep[c]]
    if missing:
        return lines + [f"No {source_label} data for class(es) {missing}: no projection.", ""]
    n_runs = sum(counts[c] for c in CLASSES) * n_seeds

    def per_run(stat) -> float:
        return sum(counts[c] * n_seeds * (float(stat(ep[c])) * spe + overhead) for c in CLASSES if counts[c]) / n_runs

    lines += [f"{n_runs} runs; {timing}: {spe:.2f} s per epoch, {overhead:.1f} s overhead per run.", ""]
    lines += _projection(cfg, n_runs, [("class means", per_run(np.mean)), ("every run at its class minimum", per_run(min)),
                                       ("every run at its class maximum", per_run(max))], {measured_workers})
    return lines


def confirm_report(cfg: dict) -> None:
    """results/<folder>/confirm_report.md for a confirmation pilot (vqc_plan.mode = cells).

    Per cell and seed: test accuracy, best epoch, epochs run, whether max_epochs was hit, mean ± SD, for
    this recipe and, on the same cells, for every config in confirm.compare_configs. The locked
    required-rung rule applied to the available cells of confirm.rule_tasks (illustration only). When
    n_inits > 1, per run and initialization: validation loss and accuracy, the kept one, the escape epoch
    (first epoch with validation accuracy >= analysis.escape_val_acc, or "never"), best epoch, epochs run
    and whether max_epochs was hit. Timing of these runs. The projected main run by cell class for both
    blocks (confirm.projection), at 1, 2 and 4 workers."""
    from .vqc import n_inits, recipe_hash

    if cfg["vqc_plan"].get("mode") != "cells" or "confirm" not in cfg:
        raise SystemExit("confirm-report needs a confirmation config (vqc_plan.mode: cells and a confirm section)")
    d = stage_dir(cfg)
    conf, a = cfg["confirm"], cfg["analysis"]
    floor, min_tol = float(a["learnability_floor"]), float(a["tolerance_min_points"]) / PTS
    design = make_design(cfg)
    seeds = [int(s) for s in cfg["seeds"]]
    cells = [(t, k) for t, ks in cfg["vqc_plan"]["cells"].items() for k in sorted({int(v) for v in ks})]

    recipes = [(Path(cfg["_config_path"]).stem, cfg, read_jsonl(d / "runs.jsonl"))]
    for path in conf["compare_configs"]:
        c = load_config(path)
        recipes.append((Path(path).stem, c, read_jsonl(study_path(c["results_dir"]) / "runs.jsonl")))
    idx = {}
    for label, _, runs in recipes:
        by = defaultdict(dict)
        for r in runs:
            if int(r["seed"]) in seeds:
                by[(r["task"], int(r["rung"]))][int(r["seed"])] = r
        idx[label] = by
    own = recipes[0][0]
    runs = recipes[0][2]
    planned = len(cells) * len(seeds)
    present = sum(len(idx[own].get(c, {})) for c in cells)
    missing = [f"{t} rung {k} seed {s}" for t, k in cells for s in seeds if s not in idx[own].get((t, k), {})]

    lines = ["# Confirmation report", "",
             f"Config `{cfg['_config_path']}`, results `{cfg['results_dir']}`, recipe hash `{recipe_hash(cfg)[:12]}`. "
             f"Runs present: {present} of {planned} planned" + (f"; missing: {', '.join(missing)}" if missing else "") + ".", "",
             "Recipes compared:", ""]
    lines += [f"- **{label}** (`{c['_config_path']}`): {recipe_text(c)}" for label, c, _ in recipes]
    lines += ["", f"Seeds in every column: {seeds} (in this order).", ""]

    # 1. per cell
    lines += ["## 1. Per cell (test accuracy in %, per seed, then mean ± SD)", ""]
    rows = []
    for t, k in cells:
        for label, _, _ in recipes:
            rs = idx[label].get((t, k), {})
            if not rs:
                rows.append([t, k, label, "not run", "", "", "", ""])
                continue
            rows.append([t, k, label, _per_seed(rs, seeds, "test_acc", lambda v: f"{v * PTS:.1f}"),
                         _fmt(*_ms([rs[s]["test_acc"] for s in seeds if s in rs])),
                         _per_seed(rs, seeds, "best_epoch", str), _per_seed(rs, seeds, "epochs_run", str),
                         _per_seed(rs, seeds, "hit_max_epochs", lambda v: "yes" if v else "no")])
    lines += [markdown_table(["task", "rung", "recipe", "test acc per seed", "mean ± SD", "best epoch per seed",
                              "epochs run per seed", "hit max_epochs per seed"], rows), ""]

    # 2. locked rule on the available cells (illustration)
    cap, cap_src = None, None
    for label, c, _ in recipes:
        cp = study_path(c["results_dir"]) / "capability.json"
        if cp.exists():
            cap, cap_src = {int(r["rung"]): float(r["mean"]) for r in read_json(cp)["rungs"]}, rel(cp)
            break
    lines += ["## 2. Locked required-rung rule on the available cells (illustration only)", "",
              f"Illustration only: {len(seeds)} pilot seeds and only the rungs run here; the locked rule in the main run "
              f"uses the main seeds and every ladder rung. Rule: best = highest mean; tolerance = max(SD of the best "
              f"rung, {a['tolerance_min_points']} pts); required = lowest-capability rung with mean >= best - tolerance; "
              f"best mean < {floor * PTS:.0f}% = not learned. A rung enters only if all {len(seeds)} seeds are present. "
              + (f"Capability order from `{cap_src}`." if cap else "No capability.json found: rungs ordered by index."), ""]
    if cap is None:
        cap = {k: float(k) for _, k in cells}
    rows = []
    for t in conf["rule_tasks"]:
        task_rungs = [k for tt, k in cells if tt == t]
        for label, _, _ in recipes:
            avail = [k for k in task_rungs if len(idx[label].get((t, k), {})) == len(seeds)]
            if not avail:
                rows.append([t, label, "none complete", design.predicted_rung(t), "", "", "", ""])
                continue
            accs = {k: [idx[label][(t, k)][s]["test_acc"] for s in seeds] for k in avail}
            q = required_rung(accs, cap, min_tol, floor)
            rows.append([t, label, ", ".join(map(str, avail)), design.predicted_rung(t), q["best"],
                         _fmt(q["best_mean"], q["best_sd"]), f"{q['tolerance'] * PTS:.2f}",
                         q["required"] if q["learned"] else "not learned"])
    lines += [markdown_table(["task", "recipe", "rungs used", "predicted rung", "best rung", "best mean ± SD",
                              "tolerance (pts)", "required rung"], rows), ""]

    # 3. initializations
    multi = [r for r in runs if int(r.get("n_inits", 1)) > 1]
    sec = 3
    if multi:
        thr = float(a["escape_val_acc"])
        lines += [f"## {sec}. Initializations per run (validation only; * = kept)", "",
                  f"Escape epoch = first epoch with validation accuracy >= {thr} (\"never\" if none).", ""]
        rows = []
        for r in sorted(multi, key=lambda r: (cells.index((r["task"], r["rung"])) if (r["task"], r["rung"]) in cells else 99, r["seed"])):
            ch = int(r["chosen_init"])
            inits = init_summaries(r)
            esc = [escape_epoch(i["val_acc_history"], thr) if i["val_acc_history"] is not None else "n/a" for i in inits]
            rows.append([r["task"], r["rung"], r["seed"], ch,
                         " / ".join(f"{i['val_loss']:.4f}" + ("*" if int(i["init_index"]) == ch else "") for i in inits),
                         " / ".join(f"{i['val_acc'] * PTS:.1f}" for i in inits),
                         " / ".join("never" if e is None else str(e) for e in esc),
                         " / ".join(str(i["best_epoch"]) for i in inits),
                         " / ".join(str(i["epochs_run"]) for i in inits),
                         " / ".join("yes" if i["hit_max_epochs"] else "no" for i in inits)])
        lines += [markdown_table(["task", "rung", "seed", "kept init", "val loss per init", "val acc per init (%)",
                                  "escape epoch per init", "best epoch per init", "epochs per init",
                                  "hit max_epochs per init"], rows), ""]
        sec += 1

    # timing of this folder
    lines += [f"## {sec}. Timing of these runs", ""]
    if runs:
        spe = [r.get("wall_s_all_inits", r["wall_s"]) / r.get("epochs_all_inits", r["epochs_run"]) for r in runs]
        epochs = [r.get("epochs_all_inits", r["epochs_run"]) for r in runs]
        overhead = float(np.mean([r["job_s"] - r.get("wall_s_all_inits", r["wall_s"]) for r in runs]))
        workers = sorted({int(r["workers"]) for r in runs if "workers" in r})
        lines += [f"Seconds per epoch: mean {np.mean(spe):.2f} (min {min(spe):.2f}, max {max(spe):.2f}); epochs per run "
                  f"(all {n_inits(cfg)} initialization(s)): mean {np.mean(epochs):.1f}, max {max(epochs)}; data and "
                  f"evaluation overhead per run {overhead:.1f} s; {len(runs)} runs, made with {workers or 'unrecorded'} "
                  f"concurrent worker(s).", ""]
    else:
        lines += ["No runs yet.", ""]
    sec += 1

    # projected main run by cell class (both blocks)
    pj = conf["projection"]
    measured = int(cfg["hardware"]["default_workers"])
    lines += [f"## {sec}. Projected main run by cell class", "",
              "Each cell (task, rung) of a main block is classed by its rung relative to the task's predicted rung: "
              "below (rungs < r-1), at (rung r-1), above (rungs > r-1); the predicted rung is 0 for int_1 and "
              "add_curved, so they have no 'below' cells. Each class's mean epochs per run in the pilot (pilot runs of "
              f"the block's own tasks only) is applied to that class's cells; seconds per epoch are measured on pilot "
              f"runs made with {measured} concurrent workers.", ""]
    try:
        bc, src = load_config(pj["confirmatory_config"]), load_config(pj["confirmatory_runs"])
        lines += _block_projection(cfg, f"Confirmatory block (`{bc['_config_path']}`, {n_inits(bc)} initialization per run), "
                                        f"from `{src['results_dir']}`", bc, Path(src["_config_path"]).stem,
                                   read_jsonl(study_path(src["results_dir"]) / "runs.jsonl"), measured)
    except Exception as exc:   # the projection must not hide the rest of the report
        lines += [f"Confirmatory projection unavailable: {exc}", ""]
    try:
        ec, src = load_config(pj["exploratory_config"]), load_config(pj["exploratory_runs"])
        src_runs = read_jsonl(study_path(src["results_dir"]) / "runs.jsonl")
        src_max = int(src["train"]["max_epochs"])
        for m in pj["exploratory_max_epochs_options"]:
            m = int(m)
            title = (f"Exploratory block (`{ec['_config_path']}`) at n_inits {n_inits(src)} and max_epochs {m}, from "
                     f"`{src['results_dir']}`" + (f" (each initialization's epochs capped at {m}: with the same seeds, "
                                                  f"the first {m} epochs are identical)" if m < src_max else ""))
            if m > src_max:
                lines += [f"### {title}", "", f"Not projected: the pilot ran at most {src_max} epochs.", ""]
                continue
            lines += _block_projection(cfg, title, ec, Path(src["_config_path"]).stem, src_runs, measured, cap=m)
    except Exception as exc:
        lines += [f"Exploratory projection unavailable: {exc}", ""]
    lines += ["Uncertainty: each class mean rests on 3 pilot seeds of the few cells listed, the main blocks' tasks and "
              "seeds differ from them, and perfect scaling is assumed, so these hours are a rough guide; the minimum "
              "and maximum rows show the spread seen in the pilot, not bounds on the main run.", ""]

    path = d / "confirm_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {rel(path)}")
