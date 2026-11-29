"""Read-only diagnostic: are the classical baselines' hyperparameter grids too narrow? (grid-check)

Inputs (read only): results/<pilot>/classical_grid.jsonl (the validation grid of every model, task
and seed; the same numbers as tables/classical_grid_val.csv) and classical.jsonl (the selections and
their test accuracies). Writes only results/<pilot>/grid_check_fits.jsonl (one line per extra fit, so
the command is resumable), results/<pilot>/tables/grid_check.csv and results/<pilot>/grid_check.md.
It changes no grid, config, lock, classical result, runs.jsonl or VQC result.

1. Per (task, seed, model): the selected hyperparameters, the validation accuracy along each grid axis
   (the other axes held at the selected value), and per axis "interior", "tie-driven edge" (on a grid
   boundary, the inward neighbour within tie_points validation points of the selected value) or "true
   edge" (the inward neighbour more than tie_points worse). For LR and the additive model also the
   spread (max - min) of validation accuracy over the whole C grid.
2. Every (task, model) with a true edge on any seed is refitted, on every seed, on the extended grid
   (original values plus grid_check.extend), on the same train / val / test data. Only the new grid
   points are fitted; the original points' validation accuracies are read from classical_grid.jsonl.
   Same tie-break as the original selection: highest validation accuracy, then the smallest C, then
   the smallest gamma. Every fit runs in its own process; an SVM fit over grid_check.svm_fit_timeout_s
   (wall clock from process start) is terminated, marked "timed out" and excluded, and counted in the
   report.
3. Per (task, model, seed): best validation accuracy on the original vs the extended grid, the
   extended choice, and test accuracy of the original vs the extended choice (reported only; never used
   for selection). Per task: svm_lr_gap and interaction_gap under the extended grids next to the
   original ones.
4. Verdict per (task, model): "no action" if the validation gain is below val_gain_points on every
   seed, the test-accuracy change is below change_points on every seed, and the change this model
   alone makes to each task-mean gap is below change_points; otherwise "extend" ("incomplete" while
   fits are missing). Then a proposed grid per model (original values plus the extension values of a
   model with any "extend" verdict), its extra fits per task and seed, and whether H3's classical
   inputs (svm_lr_gap ordering add_curved vs int_2, |interaction_gap| of add_curved) would change.
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from .classical import _additive, _lr, _svm
from .common import (append_jsonl, canonical_hash, deadline_from_hours, markdown_table, read_jsonl, rel, stage_dir,
                     write_csv)
from .data import ensure_reference, make_design, make_split

PTS = 100.0
EPS = 1e-9
MODELS = ("lr", "svm", "additive")
MODEL_NAMES = {"lr": "LR", "svm": "RBF-SVM", "additive": "additive"}
AXES = {"lr": ("C",), "svm": ("C", "gamma"), "additive": ("C",)}


# ----------------------------------------------------------------------------- pure helpers

def _g(v) -> str:
    return f"{float(v):g}"


def _key(point: dict, model: str) -> tuple:
    return tuple(float(point[a]) for a in AXES[model])


def original_values(cfg: dict, model: str) -> dict:
    c = cfg["classical"]
    if model == "svm":
        return {"C": sorted(float(v) for v in c["svm_C"]), "gamma": sorted(float(v) for v in c["svm_gamma"])}
    return {"C": sorted(float(v) for v in c["lr_C"])}


def extended_values(cfg: dict, model: str) -> dict:
    """Original grid values plus grid_check.extend, per axis, sorted."""
    e = cfg["grid_check"]["extend"]
    add = {"lr": {"C": e["lr_C"]}, "additive": {"C": e["additive_C"]},
           "svm": {"C": e["svm_C"], "gamma": e["svm_gamma"]}}[model]
    orig = original_values(cfg, model)
    return {a: sorted(set(orig[a]) | {float(v) for v in add[a]}) for a in AXES[model]}


def grid_points(values: dict, model: str) -> list:
    axes = AXES[model]
    return [dict(zip(axes, combo)) for combo in itertools.product(*(values[a] for a in axes))]


def new_points(cfg: dict, model: str) -> list:
    """Extended-grid points that are not on the original grid."""
    orig = {_key(p, model) for p in grid_points(original_values(cfg, model), model)}
    return [p for p in grid_points(extended_values(cfg, model), model) if _key(p, model) not in orig]


def axis_profile(scores: list, selected: dict, axis: str, model: str) -> list:
    """[(value, val_acc)] along one axis, the other axes held at the selected values."""
    others = {a: float(selected[a]) for a in AXES[model] if a != axis}
    return sorted((float(s[axis]), float(s["val_acc"])) for s in scores
                  if all(float(s[a]) == v for a, v in others.items()))


def classify_axis(profile: list, chosen: float, tie_points: float) -> dict:
    values = [v for v, _ in profile]
    i = values.index(float(chosen))
    if len(values) < 2 or 0 < i < len(values) - 1:
        return {"class": "interior", "side": "", "inward_value": None, "diff_points": None}
    side = "low" if i == 0 else "high"
    inward = profile[1] if i == 0 else profile[-2]
    diff = (profile[i][1] - inward[1]) * PTS
    return {"class": "tie-driven edge" if diff <= tie_points + EPS else "true edge", "side": side,
            "inward_value": inward[0], "diff_points": diff}


def diagnose(scores: list, selected: dict, model: str, tie_points: float) -> dict:
    """Section 1 for one (task, seed, model)."""
    axes = {}
    for a in AXES[model]:
        prof = axis_profile(scores, selected, a, model)
        axes[a] = {"profile": prof, **classify_axis(prof, selected[a], tie_points)}
    vals = [float(s["val_acc"]) for s in scores]
    return {"selected": {a: float(selected[a]) for a in AXES[model]}, "axes": axes,
            "best_val": max(vals), "spread_points": (max(vals) - min(vals)) * PTS if model != "svm" else None,
            "true_edge": any(v["class"] == "true edge" for v in axes.values())}


def select_first_max(points: list, model: str):
    """The original tie-break: highest val_acc; on ties the smallest C, then the smallest gamma."""
    best = None
    for p in sorted((p for p in points if p.get("val_acc") is not None), key=lambda p: _key(p, model)):
        if best is None or p["val_acc"] > best["val_acc"]:
            best = p
    return best


def verdict(val_gains: list, test_changes: list, gap_changes: list, gc: dict, incomplete: bool) -> tuple:
    """(verdict, reason) for one (task, model); all inputs in accuracy points."""
    if incomplete:
        return "incomplete", "extra fits missing (rerun grid-check)"
    vg, ch = float(gc["val_gain_points"]), float(gc["change_points"])
    tc = [abs(t) for t in test_changes if t is not None]
    reasons = []
    if any(g >= vg - EPS for g in val_gains):
        reasons.append(f"validation gain >= {vg} pts on some seed (max {max(val_gains):.2f})")
    if any(t >= ch - EPS for t in tc):
        reasons.append(f"test change >= {ch} pts on some seed (max |change| {max(tc):.2f})")
    if len(tc) < len(test_changes):
        reasons.append("the extended choice has no test accuracy on some seed (see the refit table)")
    if any(abs(g) >= ch - EPS for g in gap_changes):
        reasons.append(f"a task-mean gap changes by >= {ch} pts (max |change| {max(abs(g) for g in gap_changes):.2f})")
    return ("extend", "; ".join(reasons)) if reasons else ("no action", "all changes below the thresholds")


# ----------------------------------------------------------------------------- fits in separate processes

def _limit_threads():
    try:
        from threadpoolctl import threadpool_limits
        global _LIMITS
        _LIMITS = threadpool_limits(1)
    except ImportError:
        pass


def _fit_child(conn, model: str, params: dict, splits: dict, classical_cfg: dict) -> None:
    """Child process: fit one grid point on train, score train / val / test, send the result."""
    try:
        _limit_threads()
        mini = {"classical": classical_cfg}
        (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["val"], splits["test"]
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            if model == "svm":
                m = _svm(mini, params["C"], params["gamma"]).fit(Xtr, ytr)
            elif model == "lr":
                m = _lr(mini, params["C"]).fit(Xtr, ytr)
            else:
                m = _additive(mini, params["C"]).fit(Xtr, ytr)
        out = {"status": "ok", "val_acc": float(m.score(Xva, yva)), "test_acc": float(m.score(Xte, yte)),
               "train_acc": float(m.score(Xtr, ytr)), "fit_seconds": time.perf_counter() - t0,
               "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}
    except Exception as exc:   # reported, never hidden
        out = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    conn.send(out)
    conn.close()


def _probe(conn, seconds: float, value) -> None:
    """Used by the tests to check the time limit: sleep, then send a result."""
    time.sleep(seconds)
    conn.send({"status": "ok", "value": value})
    conn.close()


def run_with_time_limits(target, items: list, workers: int, on_result, timeout_of, deadline=None,
                         poll_s: float = 0.2) -> int:
    """Run target(conn, *args) for each (key, args) in items, each in its own process, at most `workers`
    at a time. A process running longer than timeout_of(key) seconds (None = no limit) is terminated and
    reported as {"status": "timed out"}. No process starts once time.monotonic() >= deadline. Returns the
    number of processes started; on_result(key, result) is called for each one."""
    import multiprocessing as mp
    import os
    from multiprocessing.connection import wait

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per fit process
        os.environ.setdefault(var, "1")
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(method)
    if method == "forkserver":
        ctx.set_forkserver_preload([__name__])
    queue, running, started = list(items), {}, 0
    try:
        while queue or running:
            while queue and len(running) < max(1, workers) and (deadline is None or time.monotonic() < deadline):
                key, args = queue.pop(0)
                recv, send = ctx.Pipe(duplex=False)
                p = ctx.Process(target=target, args=(send, *args), daemon=True)
                p.start()
                send.close()
                running[key] = (p, recv, time.monotonic())
                started += 1
            if not running:
                break
            wait([r for _, r, _ in running.values()], timeout=poll_s)
            now = time.monotonic()
            for key, (p, recv, t0) in list(running.items()):
                result = None
                if recv.poll():
                    try:
                        result = recv.recv()
                    except EOFError:
                        result = {"status": "error", "error": f"the fit process exited without a result (code {p.exitcode})"}
                elif not p.is_alive():
                    result = {"status": "error", "error": f"the fit process exited without a result (code {p.exitcode})"}
                else:
                    limit = timeout_of(key)
                    if limit is not None and now - t0 > float(limit):
                        p.terminate()
                        result = {"status": "timed out", "seconds": now - t0}
                if result is not None:
                    p.join()
                    recv.close()
                    del running[key]
                    on_result(key, result)
    finally:
        for p, recv, _ in running.values():
            p.terminate()
            p.join()
    return started


# ----------------------------------------------------------------------------- the command

def settings_hash(cfg: dict) -> str:
    """Everything an extra fit depends on apart from (task, seed, model, C, gamma)."""
    c = cfg["classical"]
    return canonical_hash({"data": cfg["data"], "n_qubits": cfg["n_qubits"],
                           "models": {k: c[k] for k in ("svm_cache_mb", "svm_max_iter", "spline_degree",
                                                        "spline_knots", "lr_max_iter")},
                           "svm_fit_timeout_s": cfg["grid_check"]["svm_fit_timeout_s"]})


def _fit_key(task, seed, model, point) -> tuple:
    return (task, int(seed), model, float(point["C"]), float(point["gamma"]) if "gamma" in point and point["gamma"] is not None else None)


def run_grid_check(cfg: dict, workers: int, stop_after_hours: float | None = None) -> None:
    gc = cfg["grid_check"]
    d = stage_dir(cfg)
    grid_path, base_path = d / "classical_grid.jsonl", d / "classical.jsonl"
    command = f"python -m src.cli classical --config {cfg['_config_path']} --workers 4"
    if not grid_path.exists() or not base_path.exists():
        raise SystemExit(f"no validation grids in {rel(d)}; produce them first with:\n  {command}")
    grids = {(r["task"], int(r["seed"])): r for r in read_jsonl(grid_path)}
    base = {(r["task"], int(r["seed"])): r for r in read_jsonl(base_path)}
    tasks, seeds = list(cfg["data"]["tasks"]), [int(s) for s in cfg["seeds"]]
    missing = [(t, s) for t in tasks for s in seeds if (t, s) not in grids or (t, s) not in base]
    if missing:
        raise SystemExit(f"validation grids or classical results missing for {missing[:4]}...; produce them with:\n  {command}")
    tie = float(gc["tie_points"])

    diag = {(t, s, m): diagnose(grids[(t, s)]["grid_val"][m], grids[(t, s)]["selected"][m], m, tie)
            for t in tasks for s in seeds for m in MODELS}
    to_extend = [(t, m) for t in tasks for m in MODELS if any(diag[(t, s, m)]["true_edge"] for s in seeds)]

    fits_path = d / "grid_check_fits.jsonl"
    sh = settings_hash(cfg)
    existing = read_jsonl(fits_path)
    other = [r for r in existing if r.get("settings_hash") != sh]
    if other:
        raise RuntimeError(f"{fits_path.name} holds {len(other)} fit(s) made with other settings; move it aside first")
    done = {_fit_key(r["task"], r["seed"], r["model"], r) for r in existing}
    design = make_design(cfg)
    ref = ensure_reference(cfg, design)
    items, split_cache = [], {}
    for t, m in to_extend:
        for s in seeds:
            for p in new_points(cfg, m):
                key = _fit_key(t, s, m, p)
                if key in done:
                    continue
                if (t, s) not in split_cache:
                    split_cache[(t, s)] = make_split(cfg, design, ref, t, s)
                items.append((key, (m, p, split_cache[(t, s)], cfg["classical"])))
    n_total = sum(len(new_points(cfg, m)) for _, m in to_extend) * len(seeds)
    print(f"grid-check: {len(to_extend)} (task, model) pair(s) with a true edge: "
          f"{', '.join(f'{t}/{MODEL_NAMES[m]}' for t, m in to_extend) or 'none'}; {n_total} extra fits, "
          f"{n_total - len(items)} already done, {len(items)} to run ({workers} worker(s); SVM time limit "
          f"{gc['svm_fit_timeout_s']} s per fit)", flush=True)

    count = [0]

    def on_result(key, res):
        t, s, m, C, gamma = key
        append_jsonl(fits_path, {"task": t, "seed": s, "model": m, "C": C, "gamma": gamma, **res, "settings_hash": sh})
        count[0] += 1
        extra = f"val {res['val_acc']:.4f}" if res["status"] == "ok" else res.get("error", "")
        print(f"  [{count[0]}/{len(items)}] {t:10s} seed {s:4d} {MODEL_NAMES[m]:8s} C {_g(C)}"
              + (f" gamma {_g(gamma)}" if gamma is not None else "") + f"  {res['status']}  {extra}", flush=True)

    timeout = float(gc["svm_fit_timeout_s"])
    started = run_with_time_limits(_fit_child, items, workers, on_result,
                                   lambda key: timeout if key[2] == "svm" else None, deadline_from_hours(stop_after_hours))
    if started < len(items):
        print(f"grid-check: stopped at the {stop_after_hours} h limit with {len(items) - started} fit(s) not started; "
              f"the report marks them incomplete; rerun the same command to continue", flush=True)
    write_report(cfg, diag, to_extend, grids, base, read_jsonl(fits_path), seeds, tasks)


# ----------------------------------------------------------------------------- report

def _axis_text(profile: list, chosen: float) -> str:
    return ", ".join(f"{'[' if v == chosen else ''}{_g(v)}: {a * PTS:.1f}{']' if v == chosen else ''}" for v, a in profile)


def _class_text(ax: dict) -> str:
    if ax["class"] == "interior":
        return "interior"
    return f"{ax['class']} ({ax['side']}; inward {_g(ax['inward_value'])} is {ax['diff_points']:.1f} pts lower)"


def write_report(cfg: dict, diag: dict, to_extend: list, grids: dict, base: dict, fits: list, seeds: list,
                 tasks: list) -> None:
    gc = cfg["grid_check"]
    d = stage_dir(cfg)
    by_fit = {}
    for r in fits:
        by_fit[_fit_key(r["task"], r["seed"], r["model"], r)] = r

    # ---- section 2: extended selections
    ext = {}   # (t, s, m) -> dict
    for t, m in to_extend:
        npts = new_points(cfg, m)
        for s in seeds:
            sel = grids[(t, s)]["selected"][m]
            orig_points = [{**{a: float(p[a]) for a in AXES[m]}, "val_acc": float(p["val_acc"]), "original": True}
                           for p in grids[(t, s)]["grid_val"][m]]
            status = {"ok": 0, "timed out": 0, "error": 0, "missing": 0}
            new = []
            for p in npts:
                r = by_fit.get(_fit_key(t, s, m, p))
                if r is None:
                    status["missing"] += 1
                    continue
                status[r["status"] if r["status"] in status else "error"] += 1
                if r["status"] == "ok":
                    new.append({**{a: float(p[a]) for a in AXES[m]}, "val_acc": float(r["val_acc"]),
                                "test_acc": float(r["test_acc"]), "original": False})
            chosen = select_first_max(orig_points + new, m)
            orig_test = float(base[(t, s)][m]["test_acc"])
            same = _key(chosen, m) == _key(sel, m)
            ext_test = orig_test if same else chosen.get("test_acc")    # a changed choice is always a new point
            best_orig = max(p["val_acc"] for p in orig_points)
            ext[(t, s, m)] = {"chosen": {a: chosen[a] for a in AXES[m]}, "changed": not same,
                              "best_val_orig": best_orig, "best_val_ext": chosen["val_acc"],
                              "val_gain_points": (chosen["val_acc"] - best_orig) * PTS,
                              "test_orig": orig_test, "test_ext": ext_test,
                              "test_change_points": None if ext_test is None else (ext_test - orig_test) * PTS,
                              "fits": status, "incomplete": status["missing"] > 0}

    # ---- per-task gaps: original, all refitted models extended, and each model alone
    def tests(t, s, use: set) -> dict:
        out = {}
        for m in MODELS:
            e = ext.get((t, s, m))
            out[m] = e["test_ext"] if (m in use and e is not None and e["test_ext"] is not None) else float(base[(t, s)][m]["test_acc"])
        return out

    def gaps(t, use: set) -> dict:
        per = [tests(t, s, use) for s in seeds]
        return {"svm_lr_gap": float(np.mean([p["svm"] - p["lr"] for p in per])),
                "interaction_gap": float(np.mean([p["svm"] - p["additive"] for p in per]))}

    refit = {t: {m for tt, m in to_extend if tt == t} for t in tasks}
    gap_orig = {t: gaps(t, set()) for t in tasks}
    gap_ext = {t: gaps(t, refit[t]) for t in tasks}

    # ---- verdicts
    verdicts = {}
    for t, m in to_extend:
        alone = gaps(t, {m})
        es = [ext[(t, s, m)] for s in seeds]
        verdicts[(t, m)] = verdict([e["val_gain_points"] for e in es], [e["test_change_points"] for e in es],
                                   [(alone[g] - gap_orig[t][g]) * PTS for g in ("svm_lr_gap", "interaction_gap")],
                                   gc, any(e["incomplete"] for e in es))
    extend_models = sorted({m for (t, m), (v, _) in verdicts.items() if v == "extend"}, key=MODELS.index)
    proposed_use = {t: {m for (tt, m), (v, _) in verdicts.items() if tt == t and v == "extend"} for t in tasks}
    gap_prop = {t: gaps(t, proposed_use[t]) for t in tasks}

    # ---- CSV: one row per (task, seed, model)
    header = ["task", "seed", "model", "selected", "C_axis_val_acc", "C_class", "gamma_axis_val_acc", "gamma_class",
              "spread_points", "refitted", "new_fits_ok", "new_fits_timed_out", "new_fits_error", "new_fits_missing",
              "best_val_orig", "best_val_ext", "val_gain_points", "chosen_ext", "test_orig", "test_ext",
              "test_change_points", "verdict"]
    rows = []
    for t in tasks:
        for s in seeds:
            for m in MODELS:
                dg, e = diag[(t, s, m)], ext.get((t, s, m))
                sel = dg["selected"]
                rows.append([t, s, MODEL_NAMES[m], " ".join(f"{a}={_g(v)}" for a, v in sel.items()),
                             _axis_text(dg["axes"]["C"]["profile"], sel["C"]), _class_text(dg["axes"]["C"]),
                             _axis_text(dg["axes"]["gamma"]["profile"], sel["gamma"]) if m == "svm" else "",
                             _class_text(dg["axes"]["gamma"]) if m == "svm" else "",
                             "" if dg["spread_points"] is None else round(dg["spread_points"], 4),
                             "yes" if e else "no",
                             *([e["fits"]["ok"], e["fits"]["timed out"], e["fits"]["error"], e["fits"]["missing"],
                                e["best_val_orig"], e["best_val_ext"], round(e["val_gain_points"], 4),
                                " ".join(f"{a}={_g(v)}" for a, v in e["chosen"].items()), e["test_orig"],
                                e["test_ext"] if e["test_ext"] is not None else "",
                                "" if e["test_change_points"] is None else round(e["test_change_points"], 4)]
                               if e else [""] * 11),
                             verdicts.get((t, m), ("no action (no true edge)",))[0]])
    write_csv(d / "tables" / "grid_check.csv", header, rows)

    # ---- markdown
    n_timed = sum(e["fits"]["timed out"] for e in ext.values())
    n_err = sum(e["fits"]["error"] for e in ext.values())
    n_miss = sum(e["fits"]["missing"] for e in ext.values())
    mism = [k for k, r in grids.items() if r.get("matches_stored") is False]
    lines = ["# Grid check (read-only diagnostic)", "",
             f"Config `{cfg['_config_path']}`; tasks {tasks}; seeds {seeds}. Inputs: `{rel(d / 'classical_grid.jsonl')}` "
             f"(= `tables/classical_grid_val.csv`) and `{rel(d / 'classical.jsonl')}`. Nothing else was changed.",
             f"Thresholds: tie-driven edge if the inward neighbour is within {gc['tie_points']} validation points; "
             f"'no action' needs a validation gain < {gc['val_gain_points']} pts on every seed, a test change < "
             f"{gc['change_points']} pts on every seed and a change < {gc['change_points']} pts in each task-mean gap "
             f"from this model alone. SVM time limit {gc['svm_fit_timeout_s']} s per fit (wall clock from process start).",
             "Extension values: " + "; ".join(f"{MODEL_NAMES[m]} " + ", ".join(
                 f"{a} +{{{', '.join(_g(v) for v in sorted(set(extended_values(cfg, m)[a]) - set(original_values(cfg, m)[a])))}}}"
                 for a in AXES[m]) for m in MODELS) + ".",
             f"Extra fits: {len(fits)} recorded; timed out {n_timed}, errors {n_err}, still missing {n_miss}."
             + (" **Incomplete: rerun grid-check.**" if n_miss else ""),
             (f"Determinism note: {len(mism)} (task, seed) grid(s) were recomputed with a selection that differs from "
              f"classical.jsonl: {mism}." if mism else
              "The stored grids reproduced the stored selections when they were recomputed (matches_stored)."), ""]

    lines += ["## 1. Selected hyperparameters and edge classes", "",
              "Validation accuracy (%) along each axis, the other axis at its selected value; [ ] = selected.", ""]
    counts = {m: {"interior": 0, "tie-driven edge": 0, "true edge": 0} for m in MODELS}
    tab = []
    for t in tasks:
        for s in seeds:
            for m in MODELS:
                dg = diag[(t, s, m)]
                for a in AXES[m]:
                    counts[m][dg["axes"][a]["class"]] += 1
                tab.append([t, s, MODEL_NAMES[m], " ".join(f"{a}={_g(v)}" for a, v in dg["selected"].items()),
                            "<br>".join(f"{a}: {_axis_text(dg['axes'][a]['profile'], dg['selected'][a])}" for a in AXES[m]),
                            "<br>".join(f"{a}: {_class_text(dg['axes'][a])}" for a in AXES[m]),
                            "" if dg["spread_points"] is None else f"{dg['spread_points']:.1f}"])
    lines += [markdown_table(["task", "seed", "model", "selected", "validation accuracy along each axis", "class",
                              "C-grid spread (pts)"], tab), "",
              "Counts per (task, seed, axis): " + "; ".join(
                  f"{MODEL_NAMES[m]}: " + ", ".join(f"{k} {v}" for k, v in counts[m].items()) for m in MODELS), ""]

    lines += ["## 2. Refits on the extended grid", ""]
    if not to_extend:
        lines += ["No (task, model) has a true edge on any seed: nothing was refitted.", ""]
    else:
        tab = []
        for t, m in to_extend:
            for s in seeds:
                e = ext[(t, s, m)]
                tab.append([t, MODEL_NAMES[m], s, f"{e['best_val_orig'] * PTS:.1f} -> {e['best_val_ext'] * PTS:.1f}",
                            f"{e['val_gain_points']:+.1f}", " ".join(f"{a}={_g(v)}" for a, v in e["chosen"].items())
                            + ("" if e["changed"] else " (unchanged)"),
                            f"{e['test_orig'] * PTS:.1f} -> " + ("n/a" if e["test_ext"] is None else f"{e['test_ext'] * PTS:.1f}"),
                            "" if e["test_change_points"] is None else f"{e['test_change_points']:+.1f}",
                            f"{e['fits']['ok']} ok, {e['fits']['timed out']} timed out, {e['fits']['error']} errors, "
                            f"{e['fits']['missing']} missing"])
        lines += [markdown_table(["task", "model", "seed", "best val % (orig -> ext)", "val gain (pts)", "extended choice",
                                  "test % (orig -> ext; reported only)", "test change (pts)", "new fits"], tab), ""]

    lines += ["## 3. Gaps per task (mean over seeds, points)", "",
              "Extended = every refitted model at its extended choice; other models unchanged.", ""]
    tab = []
    for t in tasks:
        go, ge = gap_orig[t], gap_ext[t]
        tab.append([t, f"{go['svm_lr_gap'] * PTS:.2f}", f"{ge['svm_lr_gap'] * PTS:.2f}",
                    f"{(ge['svm_lr_gap'] - go['svm_lr_gap']) * PTS:+.2f}", f"{go['interaction_gap'] * PTS:.2f}",
                    f"{ge['interaction_gap'] * PTS:.2f}", f"{(ge['interaction_gap'] - go['interaction_gap']) * PTS:+.2f}",
                    ", ".join(MODEL_NAMES[m] for m in MODELS if m in refit[t]) or "none"])
    lines += [markdown_table(["task", "svm_lr_gap orig", "extended", "change", "interaction_gap orig", "extended", "change",
                              "models refitted"], tab), ""]

    lines += ["## 4. Verdicts", ""]
    if verdicts:
        lines += [markdown_table(["task", "model", "verdict", "reason"],
                                 [[t, MODEL_NAMES[m], v, why] for (t, m), (v, why) in verdicts.items()]), ""]
    lines += ["Every other (task, model): no action (no true edge on any seed).", ""]

    lines += ["## 5. Proposed grids", ""]
    tab = []
    for m in MODELS:
        orig, extv = original_values(cfg, m), extended_values(cfg, m)
        n_orig = len(grid_points(orig, m))
        if m in extend_models:
            n_new = len(grid_points(extv, m))
            tab.append([MODEL_NAMES[m], "; ".join(f"{a}: {', '.join(_g(v) for v in orig[a])}" for a in AXES[m]),
                        "; ".join(f"{a}: {', '.join(_g(v) for v in extv[a])}" for a in AXES[m]), n_new - n_orig])
        else:
            tab.append([MODEL_NAMES[m], "; ".join(f"{a}: {', '.join(_g(v) for v in orig[a])}" for a in AXES[m]),
                        "unchanged", 0])
    lines += [markdown_table(["model", "current grid", "proposed grid", "extra fits per task and seed"], tab), "",
              "A model's proposed grid adds all of its extension values if any task has an 'extend' verdict for it. "
              "Tasks without a true edge were not refitted; their selections are assumed unchanged.", ""]

    lines += ["## 6. Locked checks", ""]
    thr = float(cfg["analysis"]["h3_max_abs_interaction_gap_points"])
    if "add_curved" in tasks and "int_2" in tasks:
        def h3(gp):
            return (gp["add_curved"]["svm_lr_gap"] > gp["int_2"]["svm_lr_gap"],
                    abs(gp["add_curved"]["interaction_gap"]) * PTS <= thr)
        o, p = h3(gap_orig), h3(gap_prop)
        lines += [f"- H3 classical inputs on these pilot seeds, current grids: svm_lr_gap add_curved "
                  f"{gap_orig['add_curved']['svm_lr_gap'] * PTS:.2f} vs int_2 {gap_orig['int_2']['svm_lr_gap'] * PTS:.2f} "
                  f"(add_curved larger: {o[0]}); |interaction_gap| add_curved "
                  f"{abs(gap_orig['add_curved']['interaction_gap']) * PTS:.2f} <= {thr}: {o[1]}.",
                  f"- With the proposed grids: svm_lr_gap add_curved {gap_prop['add_curved']['svm_lr_gap'] * PTS:.2f} vs "
                  f"int_2 {gap_prop['int_2']['svm_lr_gap'] * PTS:.2f} (add_curved larger: {p[0]}); |interaction_gap| "
                  f"add_curved {abs(gap_prop['add_curved']['interaction_gap']) * PTS:.2f} <= {thr}: {p[1]}.",
                  "- **" + ("No locked check would change" if o == p else "A locked check WOULD change")
                  + "**: " + ("both H3 classical conditions have the same outcome under the current and the proposed grids."
                              if o == p else "an H3 classical condition flips between the current and the proposed grids.")
                  + (" (Incomplete fits: this statement may change after the remaining fits.)" if n_miss else ""),
                  "- H1 and H2 use only VQC results; the classical grids do not enter them. The exploratory correlations "
                  "of the required rung with the gaps would use the changed gaps."]
    else:
        lines += ["- add_curved and int_2 are not both in this config: H3 inputs not evaluated."]
    lines += ["", "These are pilot seeds (100-102); the main run's classical results come from the main seeds."]
    path = d / "grid_check.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {rel(path)} and {rel(d / 'tables' / 'grid_check.csv')}")
