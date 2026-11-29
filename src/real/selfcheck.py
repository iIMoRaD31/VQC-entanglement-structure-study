"""real selfcheck: eight checks, all of which must pass before the classical step and the lock.

1. Config: n_features == n_qubits == pipeline.n_components == 8; detector, native, hgb, circuit, topologies,
   capability and train equal the structure config's (train: the main recipe A); classical equals the main
   study's final grids; freq equals the power study's frequency settings; the seeds are not seeds of the
   structure or power studies.
2. Sources (read only): every task's stored matrix is the full 768-d embedding (never reduced features),
   binary labels, rows consistent with the summary, and the provenance checks of src.real.sources.
3. Splits, every (task, seed): the configured sizes (or the 6:1:2 rule), exactly balanced, disjoint, whole
   groups per split, at most one row per (group, class), deterministic, and different between seeds.
4. Features, every (task, seed): exactly 8 columns from 8 distinct principal components of the full
   embedding (8 explained-variance ratios in descending order, components of shape [8, 768] and
   orthonormal), training angles spanning exactly [0, pi] per column, validation and test inside [0, pi]
   (clipped values counted), recomputing gives the same features (determinism).
5. No leakage: the fitted scaler mean equals the training rows' mean, the angle min / max equal the training
   PCA outputs' min / max, and replacing every validation and test embedding by noise changes neither the
   fitted parameters nor the training angles.
6. Circuit: 8 qubits and 8 feature parameters (Qiskit and torch), 2nL + n + 1 parameters.
7. Topology lists: detected = the path over each detected group's sorted members; mismatched has the same
   count and never joins two members of a group (nor through a chain); ring and complete equal the main
   ladder's rungs 8 and 11; an empty detection shares the run of none; the dedupe shares identical lists
   only; mismatched is deterministic.
8. Torch simulator vs Qiskit Statevector on one ring circuit (<Z_i> and the logit), on real angles.
The result goes to results/real_main/real_selfcheck.json with the code and config hashes.
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np
import torch

from ..circuits import build_circuit, build_ladder, n_quantum_params, z_expectations
from ..common import config_hash, load_config, rel, write_json
from ..power.config import load_power_config
from ..simulator import RDTYPE, VQC
from ..structure.config import load_structure_config
from ..structure.topology import components, joins_group_members, path_list
from .config import N_QUBITS, SELFCHECK_FILE, assert_eight, main_dir, real_code_hash
from .features import SPLITS, build_features, class_sizes, draw_split, feature_hash, fit_transform, orthonormality_error
from .plan import cell_plan, fixed_lists, mismatched_for
from .sources import RealDataError, load_source, provenance

TRAIN_KEYS = ("lr", "batch_size", "max_epochs", "patience", "init_std", "init_seed_base", "init_seed_stride", "n_inits",
              "eval_chunk")


def check_config(cfg: dict) -> dict:
    f = []
    try:
        assert_eight(cfg["n_features"], cfg["n_qubits"], "config")
        assert_eight(cfg["pipeline"]["n_components"], cfg["n_qubits"], "pipeline")
    except AssertionError as exc:
        f.append(str(exc))
    s = load_structure_config(cfg["structure_config"])
    m = load_config(cfg["main_config"])
    pw = load_power_config(cfg["power_config"])
    for k in ("detector", "native", "circuit", "capability"):
        if cfg[k] != s[k]:
            f.append(f"{k} differs from {cfg['structure_config']}'s")
    if cfg["hgb"] != s["profile"]["hgb"]:
        f.append("hgb differs from the structure profile's hgb")
    for k in ("ring_rung", "complete_rung", "mismatched_forbid_indirect", "mismatched_max_draws"):
        if cfg["topologies"].get(k) != s["topologies"].get(k):
            f.append(f"topologies.{k} differs from the structure config's")
    bad = [k for k in TRAIN_KEYS if cfg["train"].get(k) != s["train"].get(k)]
    if bad:
        f.append(f"train keys {bad} differ from the structure main recipe")
    if cfg["train"].get("n_inits") != 1:
        f.append("train.n_inits must be 1")
    if cfg["classical"] != pw["classical"]:
        f.append(f"classical differs from {cfg['power_config']}'s (= the main study's final grids)")
    for k in ("ks", "C", "solver", "max_iter"):
        if cfg["freq"][k] != pw["freq_check"][k]:
            f.append(f"freq.{k} differs from the power study's freq_check")
    used = set(int(v) for v in s["seeds"]) | set(int(v) for v in pw["sweep"]["seeds"]) | set(int(v) for v in pw["freq_check"]["seeds"])
    for path in s.get("pilot_configs", []):
        used |= set(int(v) for v in load_structure_config(path)["seeds"])
    clash = sorted(set(int(v) for v in cfg["seeds"]) & used)
    if clash:
        f.append(f"seeds {clash} are used by the structure or power study")
    if len(cfg["tasks"]) != 9:
        f.append(f"{len(cfg['tasks'])} tasks configured, 9 expected")
    return {"passed": not f, "failures": f}


def check_sources(cfg: dict, sources: dict) -> dict:
    f, info = [], {}
    for t in cfg["tasks"]:
        try:
            src = sources[t] = load_source(cfg, t)
        except RealDataError as exc:
            f.append(str(exc))
            continue
        pv = provenance(cfg, t, src)
        f += [f"{t}: {x}" for x in pv["failures"]]
        sizes, usable, rule = class_sizes(cfg, src)
        info[t] = {"shape": [src["n_rows"], src["dim"]], "per_class": {c: int((src["labels"] == c).sum()) for c in (0, 1)},
                   "usable_pool_per_class": usable, "sizes_per_class": sizes, "size_rule": rule,
                   "n_groups": int(len(np.unique(src["groups"]))), "provenance": pv["passed"]}
    return {"passed": not f, "failures": f, "tasks": info}


def check_splits(cfg: dict, sources: dict) -> dict:
    f = []
    seeds = [int(s) for s in cfg["seeds"]]
    for t, src in sources.items():
        sizes, _, _ = class_sizes(cfg, src)
        draws = {}
        for seed in seeds:
            idx = draw_split(cfg, t, src["labels"], src["groups"], seed, sizes)
            again = draw_split(cfg, t, src["labels"], src["groups"], seed, sizes)
            if any(not np.array_equal(idx[s], again[s]) for s in SPLITS):
                f.append(f"{t} seed {seed}: the split draw is not deterministic")
            allrows = np.concatenate([idx[s] for s in SPLITS])
            if len(np.unique(allrows)) != len(allrows):
                f.append(f"{t} seed {seed}: splits overlap")
            gs = {s: set(src["groups"][idx[s]].tolist()) for s in SPLITS}
            if gs["train"] & gs["val"] or gs["train"] & gs["test"] or gs["val"] & gs["test"]:
                f.append(f"{t} seed {seed}: a group appears in two splits")
            for s in SPLITS:
                y = src["labels"][idx[s]]
                if int((y == 0).sum()) != sizes[s] or int((y == 1).sum()) != sizes[s]:
                    f.append(f"{t} seed {seed} {s}: class counts {int((y == 0).sum())} / {int((y == 1).sum())}, expected {sizes[s]}")
                pairs = list(zip(src["groups"][idx[s]].tolist(), y.tolist()))
                if len(set(pairs)) != len(pairs):
                    f.append(f"{t} seed {seed} {s}: more than one row per (group, class)")
            draws[seed] = idx
        if len(seeds) > 1 and all(np.array_equal(draws[seeds[0]]["train"], draws[s]["train"]) for s in seeds[1:]):
            f.append(f"{t}: every seed draws the same training split")
    return {"passed": not f, "failures": f}


def check_features(cfg: dict, sources: dict) -> dict:
    f, info = [], {}
    lo, hi = (float(v) for v in cfg["pipeline"]["angle_range"])
    tol = float(cfg["selfcheck"]["orthonormal_tol"])
    dim = int(cfg["external"]["embedding_dim"])
    for t, src in sources.items():
        for seed in [int(s) for s in cfg["seeds"]]:
            arrays, meta = build_features(cfg, t, seed, src)
            key = f"{t}|{seed}"
            evr, comp = arrays["explained_variance_ratio"], arrays["components"]
            row = {"explained_variance_ratio": evr.tolist(), "total": float(evr.sum()), "clipped": meta["clipped_values"],
                   "orthonormality_error": orthonormality_error(comp)}
            for s in SPLITS:
                X = arrays[f"X_{s}"]
                if X.ndim != 2 or X.shape[1] != N_QUBITS:
                    f.append(f"{key} {s}: features {X.shape}, 8 columns required")
                if X.min() < lo or X.max() > hi:
                    f.append(f"{key} {s}: angles outside [{lo}, {hi}]")
            if len(evr) != N_QUBITS or comp.shape != (N_QUBITS, dim) or meta["n_components"] != N_QUBITS:
                f.append(f"{key}: {len(evr)} explained-variance ratios, components {comp.shape}; expected 8 and (8, {dim})")
            if np.any(np.diff(evr) > 1e-15):
                f.append(f"{key}: explained-variance ratios not in descending order")
            if row["orthonormality_error"] > tol:
                f.append(f"{key}: components not orthonormal (max |C C^T - I| = {row['orthonormality_error']:.2e})")
            Xtr = arrays["X_train"]
            if np.max(np.abs(Xtr.min(axis=0) - lo)) > 1e-12 or np.max(np.abs(Xtr.max(axis=0) - hi)) > 1e-12:
                f.append(f"{key}: training angles do not span [{lo}, {hi}] per column")
            if seed == int(cfg["seeds"][0]):
                again, _ = build_features(cfg, t, seed, src)
                diff = max(float(np.max(np.abs(again[f"X_{s}"] - arrays[f"X_{s}"]))) for s in SPLITS)
                row["recompute_max_abs_diff"] = diff
                row["recompute_bitwise_equal"] = feature_hash(again) == feature_hash(arrays)
                if diff > float(cfg["selfcheck"]["determinism_tol"]):
                    f.append(f"{key}: recomputing the features differs by {diff:.2e}")
            info[key] = row
    return {"passed": not f, "failures": f, "features": info}


def check_leakage(cfg: dict, sources: dict) -> dict:
    f = []
    rng = np.random.default_rng(int(cfg["selfcheck"]["seed"]))
    for t in list(sources)[: int(cfg["selfcheck"]["leakage_tasks"])]:
        src = sources[t]
        seed = int(cfg["seeds"][0])
        sizes, _, _ = class_sizes(cfg, src)
        idx = draw_split(cfg, t, src["labels"], src["groups"], seed, sizes)
        X = {s: np.asarray(src["X"][idx[s]], dtype=np.float64) for s in SPLITS}
        Z, pipe, _ = fit_transform(cfg, X)
        sc, mm = pipe.named_steps["scale"], pipe.named_steps["angle"]
        if np.max(np.abs(sc.mean_ - X["train"].mean(axis=0))) > 1e-12:
            f.append(f"{t}: the scaler mean is not the training rows' mean")
        P = pipe[:-1].transform(X["train"])
        if np.max(np.abs(mm.data_min_ - P.min(axis=0))) > 1e-12 or np.max(np.abs(mm.data_max_ - P.max(axis=0))) > 1e-12:
            f.append(f"{t}: the angle min / max are not the training outputs' min / max")
        noisy = dict(X)
        for s in ("val", "test"):
            noisy[s] = rng.normal(size=X[s].shape)
        Z2, pipe2, _ = fit_transform(cfg, noisy)
        if not np.array_equal(Z2["train"], Z["train"]):
            f.append(f"{t}: the training angles change when validation and test rows change (leakage)")
        for name in ("scale", "pca", "angle"):
            a, b = pipe.named_steps[name], pipe2.named_steps[name]
            for attr in ("mean_", "scale_", "components_", "data_min_", "data_max_"):
                if hasattr(a, attr) and not np.array_equal(getattr(a, attr), getattr(b, attr)):
                    f.append(f"{t}: {name}.{attr} depends on validation or test rows (leakage)")
    return {"passed": not f, "failures": f}


def check_circuit(cfg: dict) -> dict:
    f = []
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    ring = fixed_lists(cfg)["ring"]
    qc, xp, wp = build_circuit(n, layers, ring)
    if qc.num_qubits != N_QUBITS or len(xp) != N_QUBITS or len(wp) != n_quantum_params(n, layers):
        f.append(f"Qiskit circuit: {qc.num_qubits} qubits, {len(xp)} feature parameters, {len(wp)} weights")
    model = VQC(n, layers, ring, 0.1)
    if model.n != N_QUBITS or sum(p.numel() for p in model.parameters()) != 2 * n * layers + n + 1:
        f.append("torch model: wrong size")
    try:
        assert_eight(cfg["n_features"], qc.num_qubits, "circuit")
    except AssertionError as exc:
        f.append(str(exc))
    return {"passed": not f, "failures": f}


def check_topologies(cfg: dict) -> dict:
    f = []
    n = int(cfg["n_qubits"])
    ladder = build_ladder(cfg)
    main_ladder = build_ladder(load_config(cfg["main_config"]))
    if ladder[: len(main_ladder)] != main_ladder:
        f.append("the ladder differs from the main study's")
    full = build_ladder(load_structure_config(cfg["structure_config"]))
    fixed = fixed_lists(cfg)
    if fixed["ring"] != [tuple(e) for e in full[8]] or fixed["ring"] != [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]:
        f.append(f"ring is not the chain plus ({n - 1}, 0)")
    if fixed["complete"] != [tuple(e) for e in full[11]] or len({frozenset(e) for e in fixed["complete"]}) != n * (n - 1) // 2:
        f.append("complete is not the ladder's rung 11 over all pairs")
    examples = [[], [[0, 3]], [[1, 2, 6]], [[0, 5], [2, 3, 7]], [[0, 1, 2, 3]], [[0, 1, 2], [3, 4, 5], [6, 7]]]
    for groups in examples:
        c = cell_plan(cfg, fixed, "check", 0, groups)
        if [tuple(e) for e in path_list(groups)] != [tuple(e) for r in c["runs"] if "detected" in r["labels"] for e in r["edges"]]:
            f.append(f"{groups}: detected is not the path list")
        if not groups:
            if c["labels"].get("detected") != c["labels"].get("none") or "mismatched" in c["labels"]:
                f.append("an empty detection must share the run of none and have no mismatched list")
            continue
        mis, status = mismatched_for(cfg, "check", 0, groups)
        if mis is None:
            f.append(f"{groups}: mismatched not constructible ({status})")
            continue
        if len(mis) != len(path_list(groups)):
            f.append(f"{groups}: mismatched has {len(mis)} CNOTs, detected {len(path_list(groups))}")
        if joins_group_members(mis, groups, n, True) or any(c_ >= t_ for c_, t_ in mis) or len({frozenset(e) for e in mis}) != len(mis):
            f.append(f"{groups}: mismatched {mis} joins group members, repeats a pair or is not oriented i < j")
        if mismatched_for(cfg, "check", 0, groups)[0] != mis:
            f.append(f"{groups}: mismatched is not deterministic")
        keys = [r["key"] for r in c["runs"]]
        if len(keys) != len(set(keys)):
            f.append(f"{groups}: the dedupe kept two runs with one list")
    big = [list(range(n))]
    if mismatched_for(cfg, "check", 0, big)[0] is not None:
        f.append("a group of all features cannot have a mismatched list")
    return {"passed": not f, "failures": f}


def check_simulator(cfg: dict, sources: dict) -> dict:
    sc = cfg["selfcheck"]
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    ring = fixed_lists(cfg)["ring"]
    rng = np.random.default_rng(int(sc["seed"]) + 1)
    t = list(sources)[0]
    arrays, _ = build_features(cfg, t, int(cfg["seeds"][0]), sources[t])
    qc, xp, wp = build_circuit(n, layers, ring)
    model = VQC(n, layers, ring, 0.1)
    worst = 0.0
    for i in range(int(sc["sim_circuits"])):
        w = rng.uniform(-math.pi, math.pi, n_quantum_params(n, layers))
        x = arrays["X_val"][i]
        hw, hb = rng.normal(size=n), rng.normal()
        model.set_flat_weights(w)
        with torch.no_grad():
            model.head.weight.copy_(torch.tensor(hw, dtype=RDTYPE).unsqueeze(0))
            model.head.bias.fill_(float(hb))
            z_t = model.expectations(torch.tensor(x).unsqueeze(0)).numpy()[0]
            logit = float(model(torch.tensor(x).unsqueeze(0))[0])
        z_q = z_expectations(qc, xp, wp, x, w)
        worst = max(worst, float(np.max(np.abs(z_t - z_q))), abs(logit - float(z_q @ hw + hb)))
    tol = float(sc["sim_tol"])
    return {"passed": worst <= tol, "failures": [] if worst <= tol else [f"max |torch - Qiskit| = {worst:.2e} > {tol:g}"],
            "max_abs_diff": worst, "task": t, "list": [list(e) for e in ring]}


def run_real_selfcheck(cfg: dict) -> bool:
    sources = {}
    checks = [("1_config", lambda: check_config(cfg)),
              ("2_sources_full_dimensional", lambda: check_sources(cfg, sources)),
              ("3_splits", lambda: check_splits(cfg, sources)),
              ("4_features_eight_components", lambda: check_features(cfg, sources)),
              ("5_no_leakage", lambda: check_leakage(cfg, sources)),
              ("6_circuit_eight_qubits", lambda: check_circuit(cfg)),
              ("7_topology_lists", lambda: check_topologies(cfg)),
              ("8_torch_vs_qiskit_ring", lambda: check_simulator(cfg, sources))]
    results = {}
    for name, fn in checks:
        print(f"  running {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        results[name]["seconds"] = time.perf_counter() - t0
        if name.startswith("2_") and not results[name]["passed"]:
            print("  the sources failed: the remaining checks are skipped", flush=True)
            break
    ok = len(results) == len(checks) and all(r["passed"] for r in results.values())
    out = {"all_passed": ok, "code_hash": real_code_hash(), "config_hash": config_hash(cfg), "config": cfg["_config_path"],
           "results": results}
    path = main_dir(cfg) / SELFCHECK_FILE
    write_json(path, out)
    for name, r in results.items():
        extra = r.get("error") or "; ".join(r.get("failures", [])[:4])
        if not extra and "max_abs_diff" in r:
            extra = f"max |diff| {r['max_abs_diff']:.2e}"
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {name}  {extra}  ({r['seconds']:.0f} s)")
    src = results.get("2_sources_full_dimensional", {}).get("tasks", {})
    for t, v in src.items():
        print(f"    {t:20s} stored {v['shape'][0]} x {v['shape'][1]}; per class {v['per_class'][0]} / {v['per_class'][1]}; "
              f"usable {v['usable_pool_per_class']} per class -> {v['sizes_per_class']} per class ({v['size_rule']})")
    feats = results.get("4_features_eight_components", {}).get("features", {})
    for key, v in feats.items():
        print(f"    {key:24s} EV of 8 PCs {v['total'] * 100:5.1f}%  ("
              + ", ".join(f"{e * 100:.1f}" for e in v["explained_variance_ratio"]) + ")")
    print(f"real selfcheck: {'ALL PASSED' if ok else 'FAILED'} -> {rel(path)}")
    return ok
