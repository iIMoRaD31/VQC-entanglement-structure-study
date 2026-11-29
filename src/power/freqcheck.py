"""freq-check: the frequency headroom check (Part A2), classical only.

Per (task, seed) of freq_check (train / validation / test = 3000 / 500 / 1000, margin as configured, no
label noise):
  phase 1 (process pool, one job per (task, seed)): the frozen detector on the training split (k = 1
    native columns, src.structure.detector.detect); native logistic models (src.power.freq) at k = 1, 2, 3
    for the group settings additive (no group), detected (the k = 1 detector's groups) and true (the task's
    groups; reported as descriptive), C chosen on the validation split from freq_check.C;
    HistGradientBoosting (`hgb`) -> results/power/freq_native.jsonl;
  phase 2 (one (task, seed) at a time; its grid in `workers` processes): the RBF-SVM with the main study's
    extended grid and per-fit time limit (src.classical.select_svm_timed; timed-out fits are excluded and
    recorded) -> results/power/freq_svm.jsonl.
Both files hold one JSON line per finished (task, seed); a rerun skips what is there. Requires the power
lock and a passing power selfcheck.
"""
from __future__ import annotations

import time

from ..classical import _init_worker, grids, select_svm_timed
from ..common import append_jsonl, config_hash, deadline_from_hours, execute, read_jsonl, rel, stage_dir
from ..structure.detector import detect, pair_scores
from .freq import PTS, detection_summary, headroom_points, hgb_select, native_models
from .tasks import ensure_reference, freq_data, power_context, true_groups

NATIVE_FILE, SVM_FILE = "freq_native.jsonl", "freq_svm.jsonl"
SETTINGS = ("additive", "detected", "true")


def freq_cells(cfg: dict) -> list:
    return [(t, int(s)) for s in cfg["freq_check"]["seeds"] for t in cfg["freq_check"]["tasks"]]


def freq_native_job(payload: tuple) -> dict:
    cfg, ctx, ref, task, seed, chash = payload
    t0 = time.perf_counter()
    fc = cfg["freq_check"]
    splits = freq_data(cfg, ctx, ref, task, seed)
    Xtr, ytr = splits["train"]
    truth = true_groups(ctx, task)
    det = detect(Xtr, ytr, cfg["detector"], cfg["native"])
    summ = detection_summary(det, int(cfg["detector"]["max_steps"]))
    precision, recall = pair_scores(det["detected_groups"], truth)
    settings = {"additive": [], "detected": det["detected_groups"], "true": truth}
    native = native_models(splits, settings, fc["ks"], fc["C"], fc["solver"], fc["max_iter"])
    head = {s: headroom_points(native, s, fc["ks"]) for s in SETTINGS}
    return {"task": task, "seed": int(seed), "config_hash": chash, "true_groups": truth, **summ,
            "exact": {tuple(g) for g in det["detected_groups"]} == {tuple(g) for g in truth},
            "pair_precision": precision, "pair_recall": recall, "native": native, "headroom_points": head,
            "hgb": hgb_select(splits, cfg["hgb"]), "n": {s: int(len(splits[s][1])) for s in splits},
            "job_s": time.perf_counter() - t0}


def run_freq_check(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    from .locking import require_power_lock, require_power_selfcheck
    require_power_selfcheck(cfg)
    require_power_lock(cfg)
    ctx = power_context(cfg)
    ref = ensure_reference(cfg, ctx)
    d = stage_dir(cfg)
    chash = config_hash(cfg)
    deadline = deadline_from_hours(stop_after_hours)
    cells = freq_cells(cfg)
    for name in (NATIVE_FILE, SVM_FILE):
        other = [r for r in read_jsonl(d / name) if r.get("config_hash") != chash]
        if other:
            raise RuntimeError(f"{rel(d / name)} holds {len(other)} row(s) made with another config; move it aside first")

    # phase 1
    have = {(r["task"], r["seed"]) for r in read_jsonl(d / NATIVE_FILE)}
    todo = [c for c in cells if c not in have]
    print(f"freq-check phase 1 (detector, native k = 1..3, HGB): {len(cells)} (task, seed), {len(cells) - len(todo)} done, "
          f"{len(todo)} to run ({workers} worker(s))", flush=True)
    state = {"done": 0, "t0": time.perf_counter()}

    def on_native(row):
        append_jsonl(d / NATIVE_FILE, row)
        state["done"] += 1
        eta = (time.perf_counter() - state["t0"]) / state["done"] * (len(todo) - state["done"])
        groups = " ".join("{" + ",".join(map(str, g)) + "}" for g in row["detected_groups"]) or "none"
        h = row["headroom_points"]
        print(f"  [{state['done']}/{len(todo)}] {row['task']:12s} seed {row['seed']}  detected {groups:16s} headroom "
              f"(detected groups) {h['detected']:+.2f} pts, additive {h['additive']:+.2f}  ({row['job_s']:.0f} s; about "
              f"{eta / 60:.0f} min left)", flush=True)

    execute(freq_native_job, [(cfg, ctx, ref, t, s, chash) for t, s in todo], workers, on_native, deadline, _init_worker)
    left1 = len(todo) - state["done"]
    if left1:
        print(f"freq-check: stopped at the time limit in phase 1 ({left1} left); rerun the same command", flush=True)
        return left1

    # phase 2
    have = {(r["task"], r["seed"]) for r in read_jsonl(d / SVM_FILE)}
    todo = [c for c in cells if c not in have]
    grid = grids(cfg)["svm"]
    print(f"freq-check phase 2 (RBF-SVM, {len(grid)} grid points, {cfg['classical']['svm_fit_timeout_s']} s limit per fit, "
          f"{workers} parallel fits): {len(todo)} (task, seed) to run", flush=True)
    t0 = time.perf_counter()
    for i, (task, seed) in enumerate(todo):
        if deadline is not None and time.monotonic() >= deadline:
            print(f"freq-check: stopped at the time limit in phase 2 ({len(todo) - i} left); rerun the same command", flush=True)
            return len(todo) - i
        t1 = time.perf_counter()
        splits = freq_data(cfg, ctx, ref, task, seed)
        res = select_svm_timed(cfg, grid, splits, workers)
        row = {"task": task, "seed": int(seed), "config_hash": chash, "svm": res, "seconds": time.perf_counter() - t1}
        append_jsonl(d / SVM_FILE, row)
        eta = (time.perf_counter() - t0) / (i + 1) * (len(todo) - i - 1)
        print(f"  [{i + 1}/{len(todo)}] {task:12s} seed {seed}  SVM test {res['test_acc'] * PTS:.1f}%  "
              f"(C {res['params']['C']:g}, gamma {res['params']['gamma']:g}; {len(res['timed_out'])} fit(s) timed out; "
              f"{row['seconds']:.0f} s; about {eta / 60:.0f} min left)", flush=True)
    print("freq-check: done", flush=True)
    return 0
