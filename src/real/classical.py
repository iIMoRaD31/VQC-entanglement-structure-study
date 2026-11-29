"""classical (Part B2): features, classical models and the frozen detector on every (task, seed), resumable.

Order of work:
  0. features (main process, one (task, seed) at a time): data_real/features/{task}__seed{seed}.npz is
     built once (src.real.features) and reused afterwards; its explained-variance ratios are printed;
  1. process pool, one job per (task, seed), each on the stored angles only (native models above
     freq.max_columns columns are not fitted, see capped_native_models):
     LR and the additive spline model exactly as the synthetic study (src.classical: StandardScaler -> LR;
     SplineTransformer(3, 8 knots) -> LR; C grid classical.lr_C; fit on train, choose on validation, report
     test); the frozen structure detector on the training split (src.structure.detector.detect, settings
     detector / native); the native models at k = 1, 2, 3 with and without the detected groups
     (src.power.freq, freq.C chosen on validation); HistGradientBoosting (hgb) -> classical.jsonl;
  2. one (task, seed) at a time, its grid in `workers` processes: the RBF-SVM with the main study's extended
     grid and 120 s limit per fit (src.classical.select_svm_timed) -> svm.jsonl.
Gaps as in the synthetic study: svm_lr_gap = SVM - LR, interaction_gap = SVM - additive (test accuracy).
Ceiling proxy = the best test accuracy of every classical model above; p_eq = 1 - ceiling.
Tables: results/real_classical/tables/{task}.md (+ .csv), summary.md, explained_variance.csv.
Requires a passing real selfcheck for the current code and config.
"""
from __future__ import annotations

import time

import numpy as np

from ..classical import _additive, _init_worker, _lr, grids, select, select_svm_timed
from ..common import (append_jsonl, config_hash, deadline_from_hours, execute, markdown_table, read_jsonl, rel,
                      write_csv)
from ..power.freq import PTS, detection_summary, hgb_select, n_columns, native_models
from ..structure.detector import detect
from .config import classical_dir, require_real_selfcheck
from .features import build_features, feature_path, load_features, save_features, splits_of
from .sources import load_source

CLASSICAL_FILE, SVM_FILE = "classical.jsonl", "svm.jsonl"
FREQ_SETTINGS = ("additive", "detected")


def cells(cfg: dict, tasks=None) -> list:
    tasks = list(tasks or cfg["tasks"])
    return [(t, int(s)) for s in cfg["seeds"] for t in tasks]


def ensure_features(cfg: dict, tasks=None, verbose: bool = True) -> dict:
    """{(task, seed): {"hash", "meta"}}: builds every missing feature file (one task's embeddings in memory at a time)."""
    out = {}
    tasks = list(tasks or cfg["tasks"])
    for task in tasks:
        src = None
        for seed in [int(s) for s in cfg["seeds"]]:
            path = feature_path(cfg, task, seed)
            if path.exists():
                _, meta = load_features(cfg, task, seed)
                how = "stored"
            else:
                src = src or load_source(cfg, task)
                arrays, meta = build_features(cfg, task, seed, src)
                save_features(path, arrays, meta)
                how = "built"
            out[(task, seed)] = {"hash": meta["feature_hash"], "meta": meta}
            if verbose:
                ev = meta["explained_variance_total"]
                print(f"  features {task:20s} seed {seed}: {how}; train / val / test {meta['n']['train']} / "
                      f"{meta['n']['val']} / {meta['n']['test']} ({meta['size_rule']}); 8 components explain "
                      f"{ev * PTS:.1f}% of the standardized variance; clipped values val {meta['clipped_values']['val']}, "
                      f"test {meta['clipped_values']['test']}", flush=True)
        del src
    return out


def classical_job(payload: tuple) -> dict:
    cfg, task, seed, fhash, chash = payload
    t0 = time.perf_counter()
    arrays, meta = load_features(cfg, task, seed, fhash)
    splits = splits_of(arrays)
    g = grids(cfg)
    row = {"task": task, "seed": int(seed), "feature_hash": fhash, "config_hash": chash,
           "n": meta["n"], "explained_variance_ratio": arrays["explained_variance_ratio"].tolist()}
    for name, make in (("lr", lambda C: _lr(cfg, C)), ("additive", lambda C: _additive(cfg, C))):
        res = select(make, g[name], splits)
        res.pop("grid_val", None)
        row[name] = res
    Xtr, ytr = splits["train"]
    det = detect(Xtr, ytr, cfg["detector"], cfg["native"])
    row["detection"] = detection_summary(det, int(cfg["detector"]["max_steps"]))
    row["detection"]["steps"] = det["steps"]
    native = capped_native_models(splits, {"additive": [], "detected": det["detected_groups"]}, cfg["freq"])
    row["native"] = native
    row["headroom_points"] = {s: capped_headroom(native, s, cfg["freq"]["ks"]) for s in FREQ_SETTINGS}
    row["hgb"] = hgb_select(splits, cfg["hgb"])
    row["job_s"] = time.perf_counter() - t0
    return row


def capped_native_models(splits: dict, settings: dict, fq: dict) -> dict:
    """src.power.freq.native_models one k at a time, leaving out every (k, setting) whose design matrix would have
    more than fq["max_columns"] columns (a large detected group: (2k)^|g| columns). Fitted entries are identical
    to a single native_models call (each k is fitted independently); a left-out entry has "skipped" (the reason)
    and None accuracies."""
    n, cap = splits["train"][0].shape[1], int(fq["max_columns"])
    out, seconds = {}, 0.0
    for k in [int(v) for v in fq["ks"]]:
        fit = {s: g for s, g in settings.items() if n_columns(n, k, g) <= cap}
        res = native_models(splits, fit, [k], fq["C"], fq["solver"], fq["max_iter"]) if fit else {f"k{k}": {}, "seconds": 0.0}
        seconds += res["seconds"]
        out[f"k{k}"] = {}
        for s, g in settings.items():
            p = n_columns(n, k, g)
            out[f"k{k}"][s] = res[f"k{k}"][s] if s in fit else {
                "skipped": f"{p} columns > freq.max_columns = {cap}", "n_columns": p, "groups": [list(x) for x in g],
                "C": None, "val_acc": None, "test_acc": None, "train_acc": None}
    out["seconds"] = seconds
    return out


def capped_headroom(native: dict, setting: str, ks) -> float | None:
    """max(acc(k), k > 1) - acc(k = 1) in points, as src.power.freq.headroom_points; None when any k was skipped
    (the definition is not changed to fewer k)."""
    ks = sorted(int(k) for k in ks)
    acc = [native[f"k{k}"][setting]["test_acc"] for k in ks]
    if any(a is None for a in acc):
        return None
    return (max(acc[1:]) - acc[0]) * PTS


def skipped_models(row: dict) -> list:
    return [f"{k} {s}" for k, v in row["native"].items() if k != "seconds" for s, r in v.items() if r.get("skipped")]


def stored_rows(cfg: dict) -> tuple:
    h, d = config_hash(cfg), classical_dir(cfg)
    base = {(r["task"], r["seed"]): r for r in read_jsonl(d / CLASSICAL_FILE) if r.get("config_hash") == h}
    svm = {(r["task"], r["seed"]): r for r in read_jsonl(d / SVM_FILE) if r.get("config_hash") == h}
    return base, svm


def merged(cfg: dict) -> dict:
    """{(task, seed): row with svm, gaps, ceiling and p_eq} for the cells with both parts present."""
    base, svm = stored_rows(cfg)
    out = {}
    for key, r in base.items():
        if key not in svm or svm[key]["feature_hash"] != r["feature_hash"]:
            continue
        m = dict(r)
        m["svm"] = svm[key]["svm"]
        m["svm_lr_gap"] = m["svm"]["test_acc"] - m["lr"]["test_acc"]
        m["interaction_gap"] = m["svm"]["test_acc"] - m["additive"]["test_acc"]
        cands = {"lr": m["lr"]["test_acc"], "svm": m["svm"]["test_acc"], "additive": m["additive"]["test_acc"],
                 "hgb": m["hgb"]["test_acc"]}
        for k in cfg["freq"]["ks"]:
            for s in FREQ_SETTINGS:
                if m["native"][f"k{k}"][s]["test_acc"] is not None:
                    cands[f"native_k{k}_{s}"] = m["native"][f"k{k}"][s]["test_acc"]
        best = max(cands, key=lambda c: cands[c])
        m["ceiling"], m["ceiling_model"], m["p_eq"] = cands[best], best, 1.0 - cands[best]
        out[key] = m
    return out


def run_classical(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    require_real_selfcheck(cfg)
    d = classical_dir(cfg)
    chash = config_hash(cfg)
    deadline = deadline_from_hours(stop_after_hours)
    for name in (CLASSICAL_FILE, SVM_FILE):
        other = [r for r in read_jsonl(d / name) if r.get("config_hash") != chash]
        if other:
            raise RuntimeError(f"{rel(d / name)} holds {len(other)} row(s) made with another config; move it aside first")
    print("classical step 0: features (8 principal components of the stored 768-d embeddings, fitted on train)", flush=True)
    feats = ensure_features(cfg)
    all_cells = cells(cfg)

    base, _ = stored_rows(cfg)
    stale = [k for k, r in base.items() if r["feature_hash"] != feats[k]["hash"]]
    if stale:
        raise RuntimeError(f"classical rows of {stale} were made from other feature files; move {CLASSICAL_FILE} aside")
    todo = [c for c in all_cells if c not in base]
    print(f"classical step 1 (LR, additive, detector, native k = 1..3, HGB): {len(all_cells)} (task, seed), "
          f"{len(all_cells) - len(todo)} done, {len(todo)} to run ({workers} worker(s))", flush=True)
    state = {"done": 0, "t0": time.perf_counter()}

    def on_row(row):
        append_jsonl(d / CLASSICAL_FILE, row)
        state["done"] += 1
        eta = (time.perf_counter() - state["t0"]) / state["done"] * (len(todo) - state["done"])
        det = row["detection"]
        groups = " ".join("{" + ",".join(map(str, g)) + "}" for g in det["detected_groups"]) or "none"
        skip = skipped_models(row)
        groups += f" (too many columns, not fitted: {', '.join(skip)})" if skip else ""
        print(f"  [{state['done']}/{len(todo)}] {row['task']:20s} seed {row['seed']}  LR {row['lr']['test_acc'] * PTS:.1f}  "
              f"additive {row['additive']['test_acc'] * PTS:.1f}  HGB {row['hgb']['test_acc'] * PTS:.1f}  detected {groups}  "
              f"({row['job_s']:.0f} s; about {eta / 60:.0f} min left)", flush=True)

    execute(classical_job, [(cfg, t, s, feats[(t, s)]["hash"], chash) for t, s in todo], workers, on_row, deadline,
            _init_worker)
    if len(todo) - state["done"]:
        print(f"classical: stopped at the time limit in step 1 ({len(todo) - state['done']} left); rerun the same command",
              flush=True)
        return len(todo) - state["done"]

    _, svm = stored_rows(cfg)
    todo = [c for c in all_cells if c not in svm]
    grid = grids(cfg)["svm"]
    print(f"classical step 2 (RBF-SVM, {len(grid)} grid points, {cfg['classical']['svm_fit_timeout_s']} s limit per fit, "
          f"{workers} parallel fits): {len(todo)} (task, seed) to run", flush=True)
    t0 = time.perf_counter()
    for i, (task, seed) in enumerate(todo):
        if deadline is not None and time.monotonic() >= deadline:
            print(f"classical: stopped at the time limit in step 2 ({len(todo) - i} left); rerun the same command", flush=True)
            return len(todo) - i
        t1 = time.perf_counter()
        arrays, _ = load_features(cfg, task, seed, feats[(task, seed)]["hash"])
        res = select_svm_timed(cfg, grid, splits_of(arrays), workers)
        append_jsonl(d / SVM_FILE, {"task": task, "seed": seed, "feature_hash": feats[(task, seed)]["hash"],
                                    "config_hash": chash, "svm": res, "seconds": time.perf_counter() - t1})
        eta = (time.perf_counter() - t0) / (i + 1) * (len(todo) - i - 1)
        print(f"  [{i + 1}/{len(todo)}] {task:20s} seed {seed}  SVM test {res['test_acc'] * PTS:.1f}  (C {res['params']['C']:g}, "
              f"gamma {res['params']['gamma']:g}; {len(res['timed_out'])} fit(s) timed out; {time.perf_counter() - t1:.0f} s; "
              f"about {eta / 60:.0f} min left)", flush=True)
    write_tables(cfg)
    print("classical: done", flush=True)
    return 0


# ----------------------------------------------------------------------------- tables

def _g(groups) -> str:
    return " ".join("{" + ",".join(map(str, g)) + "}" for g in groups) or "none"


def _p(v) -> str:
    return "n/a" if v is None else f"{v * PTS:.1f}"


def _h(v) -> str:
    return "n/a (a k was not fitted: too many columns)" if v is None else f"{v:+.2f}"


def _pm(v, digits=1) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v):.{digits}f}" + (f" ± {np.std(v, ddof=1):.{digits}f}" if len(v) > 1 else "")


def write_tables(cfg: dict) -> None:
    d = classical_dir(cfg)
    tdir = d / "tables"
    rows = merged(cfg)
    base, _ = stored_rows(cfg)
    ks = [int(k) for k in cfg["freq"]["ks"]]
    seeds = [int(s) for s in cfg["seeds"]]
    ev_rows, summary = [], []
    for task, tc in cfg["tasks"].items():
        lines = [f"# {tc['display_name']} ({task})", "",
                 "Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted "
                 "on the training split, min-max scaled to [0, pi]). Test accuracy in %.", ""]
        head = ["seed", "train / val / test", "EV of 8 PCs (%)", "LR", "SVM", "additive", "HGB"] + \
               [f"native k={k} {s}" for s in FREQ_SETTINGS for k in ks] + \
               ["svm_lr_gap", "interaction_gap", "ceiling (model)", "p_eq"]
        trows, drows, hrows = [], [], []
        for s in seeds:
            r, b = rows.get((task, s)), base.get((task, s))
            if b is None:
                trows.append([s, "missing"] + [""] * (len(head) - 2))
                continue
            ev = sum(b["explained_variance_ratio"])
            ev_rows += [[task, s, j + 1, v] for j, v in enumerate(b["explained_variance_ratio"])]
            nat = [_p(b["native"][f"k{k}"][st]["test_acc"]) for st in FREQ_SETTINGS for k in ks]
            trows.append([s, f"{b['n']['train']} / {b['n']['val']} / {b['n']['test']}", f"{ev * PTS:.1f}",
                          _p(b["lr"]["test_acc"]), _p(r["svm"]["test_acc"]) if r else "pending", _p(b["additive"]["test_acc"]),
                          _p(b["hgb"]["test_acc"])] + nat +
                         ([f"{r['svm_lr_gap'] * PTS:+.2f}", f"{r['interaction_gap'] * PTS:+.2f}",
                           f"{r['ceiling'] * PTS:.1f} ({r['ceiling_model']})", f"{r['p_eq']:.3f}"] if r else ["pending"] * 4))
            det = b["detection"]
            acc = "; ".join(f"{{{','.join(map(str, a['candidate']))}}} {a['mean_improvement']:.4f} ± {a['se']:.4f}"
                            for a in det["accepted"]) or "none"
            br = det["best_rejected"]
            rej = "-" if br is None else (f"{{{','.join(map(str, br['candidate']))}}} {br['mean_improvement']:.4f} "
                                          f"(threshold {br['threshold']:.4f})")
            drows.append([s, _g(det["detected_groups"]), acc, rej, det["stopped"]])
            hrows.append([s, _h(b["headroom_points"]["detected"]), _h(b["headroom_points"]["additive"])])
        lines += [markdown_table(head, trows), "", "## Detector (frozen, k = 1 native columns, training split)", "",
                  markdown_table(["seed", "detected groups", "accepted (mean CV log-loss improvement ± SE)",
                                  "best rejected", "stopped"], drows), "",
                  "## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)", "",
                  markdown_table(["seed", "with detected groups", "additive only"], hrows), ""]
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"{task}.md").write_text("\n".join(lines), encoding="utf-8")
        write_csv(tdir / f"{task}.csv", head, trows)
        have = [rows[(task, s)] for s in seeds if (task, s) in rows]
        bs = [base[(task, s)] for s in seeds if (task, s) in base]
        summary.append([task, len(bs), _pm([sum(b["explained_variance_ratio"]) * PTS for b in bs]),
                        _pm([b["lr"]["test_acc"] * PTS for b in bs]), _pm([r["svm"]["test_acc"] * PTS for r in have]),
                        _pm([b["additive"]["test_acc"] * PTS for b in bs]), _pm([r["interaction_gap"] * PTS for r in have], 2),
                        _pm([r["ceiling"] * PTS for r in have]), _pm([r["p_eq"] for r in have], 3),
                        f"{sum(bool(b['detection']['detected_groups']) for b in bs)} of {len(bs)}",
                        _pm([b["headroom_points"]["detected"] for b in bs], 2)])
    head = ["task", "seeds done", "EV of 8 PCs (%)", "LR", "SVM", "additive", "interaction_gap (pts)", "ceiling",
            "p_eq", "seeds with a detected group", "frequency headroom (pts)"]
    (d / "summary.md").write_text("\n".join(["# Real tasks: classical summary (mean ± SD over seeds)", "",
                                             markdown_table(head, summary), ""]), encoding="utf-8")
    write_csv(tdir / "explained_variance.csv", ["task", "seed", "component", "explained_variance_ratio"], ev_rows)
    print(f"tables -> {rel(tdir)}/<task>.md, {rel(d / 'summary.md')}", flush=True)
