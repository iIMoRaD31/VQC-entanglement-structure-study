"""power selfcheck: seven checks, all of which must pass before the power lock.

1. Config: detector and native settings equal the structure config's (the frozen detector); the data
   section equals the structure config's on the data keys; hgb equals the structure profile's; the
   classical SVM grid and time limit equal the main study's final ones (configs/main.yaml, read only);
   the native models (a)-(c) use the detector's C and solver.
2. Data reproduce the structure study: with w = 0.5 and p = 0, the train and test draws of every
   interaction task on selfcheck.data_seeds hash equal to the structure study's own path
   (src.structure.spec.structure_split with the locked tau and margin from lock/structure_lock.json, read
   only), and the recomputed tau and margin at w = 0.5 equal the locked values exactly.
3. Label flips: at p = 0 nothing flips; at every p > 0 the flip rate over every interaction task and seed
   (train and test) is within selfcheck.flip_sd binomial SDs of p; the flips at a smaller p are a subset of
   those at a larger p.
4. Nested prefixes: the training data at every n_train equal the first n rows of the largest draw, and the
   test data do not depend on n_train (one interaction and one null task).
5. Detector: on rand_5 seed 10 (w = 0.5, p = 0, n = 3000, drawn by this study's path) the detector gives
   the stored structure-study result (results/structure_pilot/detector_check.jsonl, read only): the same
   groups and accepted candidates, improvements within selfcheck.detector_tol.
6. Extended-frequency columns: shapes (2k per feature; (2k)^|g| per group), centring on the training means
   only, and a small native_models run with the expected column counts.
7. Task shapes: every standardized shape has mean ~0 and variance ~1; A, I and each Z_g have mean ~0 and
   variance ~1 and corr(A, I) ~0; every score has variance ~1; the reference keeps about 1 - margin quantile
   of the points with balanced classes; weights lie in range; the specs are deterministic and the groups
   are as configured.
The result goes to results/power/power_selfcheck.json with the code and config hashes.
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np

from ..common import config_hash, load_config, read_json, read_jsonl, rel, stage_dir, study_path, write_json
from ..data import compute_reference
from ..structure.config import load_structure_config
from ..structure.detector import detect, detector_hash
from ..structure.spec import build_specs, structure_split, task_data_hash
from .config import SELFCHECK_FILE, power_code_hash
from .freq import FrequencyBasis, n_columns, native_models
from .shapes import SHAPES, standardized
from .tasks import (DATA_KEYS, REF_KEYS, PowerDesign, array_hash, curved_parts, ensure_reference, power_context,
                    score_fn, sweep_data)

CLASSICAL_KEYS = ("lr_C", "svm_C", "svm_gamma", "svm_cache_mb", "svm_max_iter", "spline_degree", "spline_knots",
                  "lr_max_iter", "svm_fit_timeout_s")


def check_config(cfg: dict) -> dict:
    f = []
    s = load_structure_config(cfg["structure_config"])
    m = load_config(cfg["main_config"])
    if cfg["detector"] != s["detector"]:
        f.append(f"detector differs from {cfg['structure_config']}'s")
    if cfg["native"] != s["native"]:
        f.append(f"native differs from {cfg['structure_config']}'s")
    bad = [k for k in DATA_KEYS if cfg["data"].get(k) != s["data"].get(k)]
    if bad:
        f.append(f"data keys {bad} differ from {cfg['structure_config']}'s")
    if cfg["hgb"] != s["profile"]["hgb"]:
        f.append("hgb differs from the structure profile's hgb")
    bad = [k for k in CLASSICAL_KEYS if cfg["classical"].get(k) != m["classical"].get(k)]
    if bad:
        f.append(f"classical keys {bad} differ from {cfg['main_config']}'s")
    mo, de = cfg["models"], cfg["detector"]
    if float(mo["C"]) != float(de["C"]) or mo["solver"] != de["solver"] or int(mo["max_iter"]) != int(de["lr_max_iter"]):
        f.append("models must use the detector's C, solver and lr_max_iter")
    if detector_hash(cfg) != detector_hash(s):
        f.append("detector hash differs from the structure study's")
    fc = cfg["freq_check"]
    if [int(k) for k in fc["ks"]] != [1, 2, 3]:
        f.append(f"freq_check.ks must be [1, 2, 3], got {fc['ks']}")
    return {"passed": not f, "failures": f}


def _structure_reference(scfg: dict) -> tuple:
    """{task: {tau, margin}} of the structure study, read only (its lock; else its stored main reference)."""
    lp = study_path(scfg["lock_path"])
    if lp.exists():
        lock = read_json(lp)
        return {t: {"tau": v["tau"], "margin": v["margin"]} for t, v in lock["tasks"].items()}, rel(lp)
    rp = study_path(scfg["results_dir"]) / "reference.json"
    return read_json(rp)["tasks"], rel(rp)


def check_reproduces_structure(cfg: dict, ctx: dict, ref: dict) -> dict:
    f, rows = [], []
    scfg = load_structure_config(cfg["structure_config"])
    sref, source = _structure_reference(scfg)
    n_full, n_test = int(cfg["data"]["n_train"]), int(cfg["data"]["n_test"])
    for t in cfg["tasks"]["interaction"]:
        mine = ref[f"{t}|w=0.50"]
        if mine["tau"] != sref[t]["tau"] or mine["margin"] != sref[t]["margin"]:
            f.append(f"{t}: tau/margin at w = 0.5 ({mine['tau']}, {mine['margin']}) != {source} ({sref[t]['tau']}, {sref[t]['margin']})")
    for seed in [int(v) for v in cfg["selfcheck"]["data_seeds"]]:
        for t in cfg["tasks"]["interaction"]:
            old = structure_split(scfg, ctx["specs"][t], sref, seed)
            new = sweep_data(cfg, ctx, ref, t, 0.5, 0.0, seed, n_full)
            same = {}
            for split in ("train", "test"):
                Xo, yo = old[split]
                same[split] = (array_hash(Xo, yo) == array_hash(new[split]["X"], new[split]["y"])
                               == array_hash(new[split]["X"], new[split]["y_clean"]))
                if len(yo) != (n_full if split == "train" else n_test):
                    f.append(f"{t} seed {seed} {split}: {len(yo)} rows")
            rows.append({"task": t, "seed": seed, **same})
            if not all(same.values()):
                f.append(f"{t} seed {seed}: w = 0.5, p = 0 does not reproduce the structure study's data ({same})")
    return {"passed": not f, "failures": f, "structure_reference": source, "rows": rows}


def check_flips(cfg: dict, ctx: dict, ref: dict) -> dict:
    f, rates = [], {}
    sw = cfg["sweep"]
    n_full = int(cfg["data"]["n_train"])
    flips = {}
    for p in sorted(float(v) for v in sw["flip_p"]):
        k = N = 0
        for t in cfg["tasks"]["interaction"]:
            for seed in sw["seeds"]:
                dd = sweep_data(cfg, ctx, ref, t, 0.5, p, int(seed), n_full)
                for split in ("train", "test"):
                    fl = dd[split]["flipped"]
                    k, N = k + int(fl.sum()), N + len(fl)
                    flips.setdefault((t, int(seed), split), {})[p] = fl
                    if not np.array_equal(dd[split]["y"] != dd[split]["y_clean"], fl):
                        f.append(f"{t} seed {seed} {split} p {p}: labels and flip flags disagree")
        rate = k / N
        rates[str(p)] = {"flipped": k, "of": N, "rate": rate}
        if p == 0.0:
            if k:
                f.append(f"p = 0 flipped {k} labels")
        else:
            tol = float(cfg["selfcheck"]["flip_sd"]) * math.sqrt(p * (1 - p) / N)
            if abs(rate - p) > tol:
                f.append(f"p = {p}: flip rate {rate:.4f} outside {p} +- {tol:.4f}")
    ps = sorted(float(v) for v in sw["flip_p"])
    for key, by_p in flips.items():
        for a, b in zip(ps, ps[1:]):
            if np.any(by_p[a] & ~by_p[b]):
                f.append(f"{key}: the flips at p = {a} are not a subset of those at p = {b}")
    return {"passed": not f, "failures": f, "rates": rates}


def check_prefixes(cfg: dict, ctx: dict, ref: dict) -> dict:
    f = []
    sw = cfg["sweep"]
    n_full = int(cfg["data"]["n_train"])
    seed, p = int(sw["seeds"][0]), float(max(sw["flip_p"]))
    for t, w in ((cfg["tasks"]["interaction"][0], float(sw["shares"][-1])), (cfg["tasks"]["null_tasks"][-1], None)):
        full = sweep_data(cfg, ctx, ref, t, w, p, seed, n_full)
        for n in [int(v) for v in sw["n_train"]]:
            part = sweep_data(cfg, ctx, ref, t, w, p, seed, n)
            for key in ("X", "y", "y_clean", "flipped"):
                if not np.array_equal(part["train"][key], full["train"][key][:n]):
                    f.append(f"{t}: n_train {n} {key} is not the prefix of the n = {n_full} draw")
                if not np.array_equal(part["test"][key], full["test"][key]):
                    f.append(f"{t}: the test {key} changes with n_train ({n})")
            if len(part["train"]["y"]) != n:
                f.append(f"{t}: n_train {n} gives {len(part['train']['y'])} rows")
    return {"passed": not f, "failures": f}


def check_detector(cfg: dict, ctx: dict) -> dict:
    """Same detector output as the structure study on selfcheck.detector_task / detector_seed."""
    sc = cfg["selfcheck"]
    task, seed, tol = sc["detector_task"], int(sc["detector_seed"]), float(sc["detector_tol"])
    scfg = load_structure_config(cfg["structure_config"])
    spec = build_specs(scfg)[task]
    store = study_path(sc["detector_store"])
    want = [r for r in read_jsonl(store) if r["family"] == "structure" and r["task"] == task and int(r["seed"]) == seed
            and r["detector_hash"] == detector_hash(scfg) and r["data_hash"] == task_data_hash(scfg, spec)]
    if not want:
        return {"passed": False, "failures": [f"no stored detection of {task} seed {seed} in {rel(store)}"]}
    want = want[0]
    c2 = {"n": ctx["n"], "specs": {task: spec}, "family": {task: "interaction"}}
    design = PowerDesign(ctx["n"], {task: score_fn(cfg, c2, task, 0.5)})
    mini = {"n_qubits": ctx["n"], "data": dict({k: cfg["data"][k] for k in REF_KEYS}, tasks=[task])}
    c2_ref = {f"{task}|w=0.50": compute_reference(mini, design)[task]}
    d = sweep_data(cfg, c2, c2_ref, task, 0.5, 0.0, seed, int(cfg["data"]["n_train"]))
    got = detect(d["train"]["X"], d["train"]["y"], cfg["detector"], cfg["native"])
    f = []
    sref, source = _structure_reference(scfg)
    e = c2_ref[f"{task}|w=0.50"]
    if task in sref and (e["tau"] != sref[task]["tau"] or e["margin"] != sref[task]["margin"]):
        f.append(f"{task}: tau/margin at w = 0.5 differ from {source}")
    if got["detected_groups"] != want["detected_groups"]:
        f.append(f"groups {got['detected_groups']} != stored {want['detected_groups']}")
    ga, wa = got["accepted"], want["accepted"]
    if [a["candidate"] for a in ga] != [a["candidate"] for a in wa]:
        f.append(f"accepted {[a['candidate'] for a in ga]} != stored {[a['candidate'] for a in wa]}")
    else:
        diffs = [abs(a["mean_improvement"] - b["mean_improvement"]) for a, b in zip(ga, wa)]
        diffs += [abs(a["se"] - b["se"]) for a, b in zip(ga, wa)]
        diffs.append(abs(got["initial_cv_logloss"] - want["initial_cv_logloss"]))
        if max(diffs) > tol:
            f.append(f"improvements differ from the stored ones by up to {max(diffs):.2e} (tolerance {tol:g})")
    return {"passed": not f, "failures": f, "task": task, "seed": seed, "detected": got["detected_groups"],
            "stored": want["detected_groups"], "accepted": ga, "stored_accepted": wa, "store": rel(store),
            "detector_seconds": got["detector_seconds"]}


def check_frequency_columns(cfg: dict) -> dict:
    f = []
    rng = np.random.default_rng(int(cfg["selfcheck"]["seed"]))
    n = int(cfg["n_qubits"])
    Xtr, Xva = rng.uniform(0, math.pi, (400, n)), rng.uniform(0, math.pi, (150, n))
    groups = [[0, 1], [2, 3, 4]]
    for k in [int(v) for v in cfg["freq_check"]["ks"]]:
        b = FrequencyBasis(k).fit(Xtr)
        F = b.columns(Xtr)
        if F.shape != (400, n, 2 * k):
            f.append(f"k = {k}: columns {F.shape}")
        if np.max(np.abs(F.mean(axis=0))) > 1e-12:
            f.append(f"k = {k}: training columns not centred")
        if not np.allclose(b.columns(Xva), b.raw(Xva) - b.raw(Xtr).mean(axis=0), atol=1e-14, rtol=0):
            f.append(f"k = {k}: validation columns are not centred on the training means")
        for j in range(1, k + 1):
            if not np.allclose(F[:, 2, 2 * (j - 1)], np.cos(j * Xtr[:, 2]) - np.cos(j * Xtr[:, 2]).mean(), atol=1e-14):
                f.append(f"k = {k}: column cos({j}x) wrong")
        M = b.matrix(Xtr, groups)
        if M.shape != (400, n_columns(n, k, groups)) or M.shape[1] != 2 * k * n + (2 * k) ** 2 + (2 * k) ** 3:
            f.append(f"k = {k}: matrix {M.shape}, expected {n_columns(n, k, groups)} columns")
    y = (np.cos(Xtr[:, 0]) * np.cos(Xtr[:, 1]) > 0).astype(int)
    yv = (np.cos(Xva[:, 0]) * np.cos(Xva[:, 1]) > 0).astype(int)
    splits = {"train": (Xtr, y), "val": (Xva, yv), "test": (Xva, yv)}
    out = native_models(splits, {"additive": [], "pair": [[0, 1]]}, cfg["freq_check"]["ks"], [1.0], "newton-cholesky", 1000)
    for k in cfg["freq_check"]["ks"]:
        if out[f"k{k}"]["pair"]["n_columns"] != n_columns(n, int(k), [[0, 1]]):
            f.append(f"native_models k = {k}: wrong column count")
    if out["k1"]["pair"]["test_acc"] < 0.9:
        f.append(f"native_models: the k = 1 pair model scores {out['k1']['pair']['test_acc']:.3f} on cos x0 cos x1 > 0")
    return {"passed": not f, "failures": f}


def check_tasks(cfg: dict, ctx: dict, ref: dict) -> dict:
    f, info = [], {}
    sc = cfg["selfcheck"]
    mt, vt = float(sc["mean_tol"]), float(sc["var_tol"])
    rng = np.random.default_rng(int(sc["seed"]) + 1)
    x = rng.uniform(0.0, math.pi, (int(sc["shape_sample"]), ctx["n"]))
    for nm in SHAPES:
        g = standardized(nm, x[:, 0])
        if abs(g.mean()) > mt or abs(g.var() - 1) > vt:
            f.append(f"shape {nm}: mean {g.mean():.4f}, variance {g.var():.4f}")
    if power_context(cfg) != ctx:
        f.append("the task specs are not deterministic")
    lo, hi = (float(v) for v in load_structure_config(cfg["structure_config"])["structure"]["weight_abs_range"])
    for t, spec in ctx["specs"].items():
        if any(not lo <= abs(w) <= hi for w in spec["weights"]) or len(spec["weights"]) != len(spec["additive"]):
            f.append(f"{t}: weights out of range or not one per additive feature")
        if spec.get("kind") in ("null_curved", "freq"):
            A, I, Z = curved_parts(spec, x)
            row = {"A_mean": float(A.mean()), "A_var": float(A.var()),
                   "Z_mean": [float(v) for v in Z.mean(axis=0)], "Z_var": [float(v) for v in Z.var(axis=0)]}
            if spec["additive"] and (abs(A.mean()) > mt or abs(A.var() - 1) > vt):
                f.append(f"{t}: A mean {A.mean():.4f}, variance {A.var():.4f}")
            for j in range(Z.shape[1]):
                if abs(Z[:, j].mean()) > mt or abs(Z[:, j].var() - 1) > vt:
                    f.append(f"{t}: Z_{j} mean {Z[:, j].mean():.4f}, variance {Z[:, j].var():.4f}")
            if Z.shape[1]:
                row["I_var"], row["corr_A_I"] = float(I.var()), float(np.corrcoef(A, I)[0, 1])
                if abs(I.var() - 1) > vt or abs(row["corr_A_I"]) > float(sc["corr_tol"]):
                    f.append(f"{t}: I variance {I.var():.4f}, corr(A, I) {row['corr_A_I']:.4f}")
            info[t] = row
    for t, groups in cfg["freq_check"]["tasks"].items():
        want = sorted(sorted(int(m[0]) for m in g) for g in groups)
        if ctx["specs"][t]["groups"] != want:
            f.append(f"{t}: groups {ctx['specs'][t]['groups']} != configured {want}")
    for t, fam in ctx["family"].items():
        ws = [float(w) for w in cfg["sweep"]["shares"]] if fam == "interaction" else [None]
        for w in ws:
            s = score_fn(cfg, ctx, t, w)(x)
            key = f"{t}|w={w:.2f}" if w is not None else f"{t}|{fam}"
            e = ref[key]
            info.setdefault(t, {})[f"score_var|{key}"] = float(s.var())
            expect_var = 0.5 if (fam == "freq" and not ctx["specs"][t]["groups"]) else 1.0
            if abs(s.var() - expect_var) > vt:
                f.append(f"{key}: score variance {s.var():.4f}, expected {expect_var}")
            if abs(e["kept_fraction"] - (1 - float(cfg["data"]["margin_quantile"]))) > 1e-3:
                f.append(f"{key}: kept fraction {e['kept_fraction']:.4f}")
            if abs(e["positive_fraction_after_margin"] - 0.5) > float(sc["balance_tol"]):
                f.append(f"{key}: positive fraction after the margin {e['positive_fraction_after_margin']:.4f}")
    return {"passed": not f, "failures": f, "tasks": info}


def run_power_selfcheck(cfg: dict) -> bool:
    ctx = power_context(cfg)
    print("  reference (tau and margin per task and w; computed once) ...", flush=True)
    ref = ensure_reference(cfg, ctx)
    checks = [("1_config", lambda: check_config(cfg)),
              ("2_data_reproduce_structure_study", lambda: check_reproduces_structure(cfg, ctx, ref)),
              ("3_label_flips", lambda: check_flips(cfg, ctx, ref)),
              ("4_nested_prefixes", lambda: check_prefixes(cfg, ctx, ref)),
              ("5_detector_matches_structure_study", lambda: check_detector(cfg, ctx)),
              ("6_frequency_columns", lambda: check_frequency_columns(cfg)),
              ("7_task_shapes", lambda: check_tasks(cfg, ctx, ref))]
    results = {}
    for name, fn in checks:
        print(f"  running {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        results[name]["seconds"] = time.perf_counter() - t0
    ok = all(r["passed"] for r in results.values())
    out = {"all_passed": ok, "code_hash": power_code_hash(), "config_hash": config_hash(cfg), "config": cfg["_config_path"],
           "results": results}
    path = stage_dir(cfg) / SELFCHECK_FILE
    write_json(path, out)
    for name, r in results.items():
        extra = r.get("error") or "; ".join(r.get("failures", [])[:4])
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {name}  {extra}  ({r['seconds']:.0f} s)")
    print(f"power selfcheck: {'ALL PASSED' if ok else 'FAILED'} -> {rel(path)}")
    return ok
