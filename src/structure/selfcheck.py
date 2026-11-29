"""structure-selfcheck: four checks, all of which must pass before any structure VQC run.

1. Torch simulator vs Qiskit Statevector (<Z_i> and the head's logit) on explicit CNOT lists: every
   ladder rung (including the ring, rung 8, and complete, rung 11), every task's oracle and mismatched
   list (pair_02 and pair_05 are non-adjacent), oracle-style paths over random groups, and random lists
   (any pairs, any orientation, repeats allowed); tolerance selfcheck.sim_tol.
2. Task generator: per task every Z_g has mean ~0 and variance ~1, A and I have mean ~0 and variance ~1,
   corr(A, I) ~0, an additive spline model fitted on I alone has R^2 ~0 (no lower-order component),
   classes are balanced (after the margin, before balancing; and in a generated split), every feature
   is relevant (shuffling it flips >= min_flip_fraction of the labels), and the group positions match the
   spec (placement groups as configured; random signatures, non-prefix, no shared group, all distinct;
   one weight in range per additive feature; the generator is deterministic).
3. Topology builder: oracle = paths over sorted members, sum(|g| - 1) CNOTs, groups by smallest member;
   mismatched has the oracle's count, no repeated pair, never two members of one group (nor, with
   mismatched_forbid_indirect, a chain joining them); chain_same_count, ring and complete equal the lists
   of the main study's ladder (selfcheck.reference_ladder_config, read only) and complete covers all
   pairs; the dedupe shares identical lists only.
4. Detector benchmark: every entry of structure.random_tasks (8) x benchmark_draws random structures
   (a repeated signature gets new draws), n_train training points each (exactly balanced, margin as
   configured); exactly that many structures and at least benchmark_min_exact exact recoveries.
The result goes to results/<stage>/structure_selfcheck.json with the code and config hashes.
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np
import torch

from ..circuits import build_circuit, build_ladder, n_quantum_params, z_expectations
from ..common import config_hash, execute, load_config, rel, stage_dir, write_json
from ..data import draw_labeled, task_code
from ..simulator import RDTYPE, VQC
from .config import SELFCHECK_FILE, structure_code_hash, with_data_tasks
from .detector import detect
from .spec import benchmark_specs, build_specs, canon_groups, make_structure_design, structure_context, structure_split
from .topology import components, dedupe, joins_group_members, mismatched_list, path_list, task_lists


def _random_groups(rng, n: int) -> list:
    sizes = [int(k) for k in rng.choice([2, 3], size=int(rng.integers(1, 3)))]
    perm = rng.permutation(n)
    out, start = [], 0
    for k in sizes:
        out.append(perm[start:start + k])
        start += k
    return canon_groups(out)


def explicit_lists(cfg: dict, specs: dict, ladder: list, rng) -> dict:
    sc, n = cfg["selfcheck"], int(cfg["n_qubits"])
    lists = {f"rung_{k}": [tuple(e) for e in edges] for k, edges in enumerate(ladder)}
    for t, spec in specs.items():
        lists[f"{t}:oracle"] = path_list(spec["groups"])
        lists[f"{t}:mismatched"] = mismatched_list(cfg, spec)
    for i in range(int(sc["random_paths"])):
        lists[f"random_path_{i}"] = path_list(_random_groups(rng, n))
    for i in range(int(sc["random_lists"])):
        m = int(rng.integers(1, int(sc["random_list_max_len"]) + 1))
        pairs = []
        for _ in range(m):
            c, t = (int(v) for v in rng.choice(n, 2, replace=False))
            pairs.append((c, t))
        lists[f"random_list_{i}"] = pairs
    return lists


def check_simulator(cfg: dict, specs: dict, ladder: list) -> dict:
    sc = cfg["selfcheck"]
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    rng = np.random.default_rng(int(sc["seed"]))
    worst, per_list = 0.0, {}
    for name, edges in explicit_lists(cfg, specs, ladder, rng).items():
        qc, xp, wp = build_circuit(n, layers, edges)
        model = VQC(n, layers, edges, 0.1)
        diffs = []
        for _ in range(int(sc["circuits_per_list"])):
            w = rng.uniform(-math.pi, math.pi, n_quantum_params(n, layers))
            x = rng.uniform(0.0, math.pi, n)
            hw, hb = rng.normal(size=n), rng.normal()
            model.set_flat_weights(w)
            with torch.no_grad():
                model.head.weight.copy_(torch.tensor(hw, dtype=RDTYPE).unsqueeze(0))
                model.head.bias.fill_(float(hb))
                z_t = model.expectations(torch.tensor(x).unsqueeze(0)).numpy()[0]
                logit_t = float(model(torch.tensor(x).unsqueeze(0))[0])
            z_q = z_expectations(qc, xp, wp, x, w)
            diffs += [float(np.max(np.abs(z_t - z_q))), abs(logit_t - float(z_q @ hw + hb))]
        per_list[name] = {"n_pairs": len(edges), "max_abs_diff": max(diffs)}
        worst = max(worst, max(diffs))
    tol = float(sc["sim_tol"])
    return {"passed": worst <= tol, "max_abs_diff": worst, "tol": tol, "n_lists": len(per_list), "per_list": per_list}


def check_tasks(cfg: dict) -> dict:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import SplineTransformer

    sc, s, n = cfg["selfcheck"], cfg["structure"], int(cfg["n_qubits"])
    specs, design, ref = structure_context(cfg)
    failures, tasks = [], {}
    # positions match the spec
    if build_specs(cfg) != specs:
        failures.append("the task generator is not deterministic")
    for name, groups in s["placement_tasks"].items():
        if specs[name]["groups"] != canon_groups(groups):
            failures.append(f"{name}: groups {specs[name]['groups']} != configured {groups}")
    for name, sizes in s["random_tasks"].items():
        g = specs[name]["groups"]
        if sorted((len(v) for v in g), reverse=True) != sorted((int(k) for k in sizes), reverse=True):
            failures.append(f"{name}: group sizes {[len(v) for v in g]} != signature {sizes}")
        m = sum(len(v) for v in g)
        if s["non_prefix"] and sorted(i for v in g for i in v) == list(range(m)):
            failures.append(f"{name}: interacting features are the prefix 0..{m - 1}")
        avoid = s.get("no_shared_group", {}).get(name)
        if avoid and {tuple(v) for v in g} & {tuple(v) for v in specs[avoid]["groups"]}:
            failures.append(f"{name}: shares a group with {avoid}")
    if s.get("all_distinct"):
        keys = [tuple(tuple(v) for v in sp["groups"]) for sp in specs.values()]
        if len(set(keys)) != len(keys):
            failures.append("two tasks have identical groups")
    lo, hi = (float(v) for v in s["weight_abs_range"])
    rng = np.random.default_rng(int(sc["seed"]) + 3)
    N = int(sc["data_sample"])
    x = rng.uniform(0.0, math.pi, (N, n))
    half = N // 2
    for task, spec in specs.items():
        info = {"groups": spec["groups"]}
        if len(spec["weights"]) != len(spec["additive"]) or any(not lo <= abs(w) <= hi for w in spec["weights"]):
            failures.append(f"{task}: weights {spec['weights']} do not match the additive features or the range")
        A, I, Z = design.parts(task, x)
        info["Z_mean"] = [float(v) for v in Z.mean(axis=0)]
        info["Z_var"] = [float(v) for v in Z.var(axis=0)]
        for j, g in enumerate(spec["groups"]):
            if abs(info["Z_mean"][j]) > float(sc["mean_tol"]) or abs(info["Z_var"][j] - 1) > float(sc["var_tol"]):
                failures.append(f"{task}: Z{g} mean {info['Z_mean'][j]:.4f}, variance {info['Z_var'][j]:.4f}")
        for nm, v in (("A", A), ("I", I)):
            info[f"{nm}_mean"], info[f"{nm}_var"] = float(v.mean()), float(v.var())
            if abs(v.mean()) > float(sc["mean_tol"]) or abs(v.var() - 1) > float(sc["var_tol"]):
                failures.append(f"{task}: {nm} mean {v.mean():.4f}, variance {v.var():.4f}")
        info["corr_A_I"] = float(np.corrcoef(A, I)[0, 1])
        if abs(info["corr_A_I"]) > float(sc["corr_tol"]):
            failures.append(f"{task}: corr(A, I) = {info['corr_A_I']:.4f}")
        model = Pipeline([("spline", SplineTransformer(degree=int(cfg["classical"]["spline_degree"]),
                                                       n_knots=int(cfg["classical"]["spline_knots"]))),
                          ("ridge", Ridge(alpha=float(sc["additive_ridge_alpha"])))]).fit(x[:half], I[:half])
        info["additive_R2_on_I"] = float(r2_score(I[half:], model.predict(x[half:])))
        if info["additive_R2_on_I"] > float(sc["additive_r2_max"]):
            failures.append(f"{task}: additive R^2 on I = {info['additive_R2_on_I']:.4f}")
        sco = design.score(task, x)
        tau, margin = ref[task]["tau"], ref[task]["margin"]
        kept = np.abs(sco - tau) >= margin
        info["raw_positive_fraction"] = float((sco[kept] > tau).mean())
        if abs(info["raw_positive_fraction"] - 0.5) > float(sc["raw_balance_tol"]):
            failures.append(f"{task}: raw positive fraction {info['raw_positive_fraction']:.4f}")
        split = structure_split(cfg, spec, ref, int(cfg["seeds"][0]))
        info["split_positive_fraction"] = {k: float(v[1].mean()) for k, v in split.items()}
        if any(abs(v - 0.5) > float(sc["balance_tol"]) for v in info["split_positive_fraction"].values()):
            failures.append(f"{task}: split class balance {info['split_positive_fraction']}")
        y = sco > tau
        flips = []
        for j in range(n):
            xs = x.copy()
            xs[:, j] = rng.permutation(xs[:, j])
            flips.append(float(np.mean((design.score(task, xs) > tau) != y)))
        info["flip_fraction_per_feature"] = flips
        if min(flips) < float(sc["min_flip_fraction"]):
            failures.append(f"{task}: feature {int(np.argmin(flips))} flips only {min(flips):.4f} of the labels")
        tasks[task] = info
    return {"passed": not failures, "failures": failures, "tasks": tasks}


def check_topologies(cfg: dict) -> dict:
    n = int(cfg["n_qubits"])
    t = cfg["topologies"]
    failures = []
    ladder = build_ladder(cfg)
    main_ladder = build_ladder(load_config(cfg["selfcheck"]["reference_ladder_config"]))
    if ladder != main_ladder:
        failures.append(f"the ladder differs from {cfg['selfcheck']['reference_ladder_config']}'s")
    ring, complete = ladder[int(t["ring_rung"])], ladder[int(t["complete_rung"])]
    if [tuple(e) for e in ring] != [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]:
        failures.append(f"ring (rung {t['ring_rung']}) is not the chain plus ({n - 1}, 0): {ring}")
    if len({frozenset(e) for e in complete}) != n * (n - 1) // 2:
        failures.append(f"complete (rung {t['complete_rung']}) does not cover all {n * (n - 1) // 2} pairs")
    specs = build_specs(cfg)
    rows = {}
    for name, spec in specs.items():
        g = spec["groups"]
        tl = task_lists(cfg, spec, ladder)
        oracle, mis = tl["oracle"], tl["mismatched"]
        expected = [(v[k], v[k + 1]) for v in sorted(g, key=min) for k in range(len(v) - 1)]
        if oracle != expected or len(oracle) != sum(len(v) - 1 for v in g):
            failures.append(f"{name}: oracle {oracle} != path list {expected}")
        if len(mis) != len(oracle):
            failures.append(f"{name}: mismatched has {len(mis)} CNOTs, oracle {len(oracle)}")
        if len({frozenset(e) for e in mis}) != len(mis) or any(c >= tt for c, tt in mis):
            failures.append(f"{name}: mismatched repeats a pair or is not oriented i < j: {mis}")
        if joins_group_members(mis, g, n, bool(t["mismatched_forbid_indirect"])):
            failures.append(f"{name}: mismatched {mis} joins two members of one group")
        if mismatched_list(cfg, spec) != mis:
            failures.append(f"{name}: the mismatched draw is not deterministic")
        k = tl["_chain_rung"]
        if tl["chain_same_count"] != [tuple(e) for e in main_ladder[k]] or len(main_ladder[k]) != len(oracle):
            failures.append(f"{name}: chain_same_count is not the main ladder's rung with {len(oracle)} CNOTs")
        if tl["ring"] != [tuple(e) for e in main_ladder[int(t["ring_rung"])]] or \
                tl["complete"] != [tuple(e) for e in main_ladder[int(t["complete_rung"])]]:
            failures.append(f"{name}: ring or complete differs from the main ladder")
        rows[name] = {"groups": g, "oracle": oracle, "mismatched": mis, "chain_rung": k,
                      "mismatched_components": [c for c in components(mis, n) if len(c) > 1]}
    # dedupe: identical lists share one run; order and orientation keep lists apart
    runs = dedupe({"none": [], "oracle": [(0, 1)], "detected": [(0, 1)], "mismatched": [(1, 0)],
                   "chain_same_count": [(0, 1)], "ring": [(0, 1), (1, 2)], "complete": [(1, 2), (0, 1)]})
    got = {r["key"]: r["labels"] for r in runs}
    want = {"none": ["none"], "0-1": ["oracle", "detected", "chain_same_count"], "1-0": ["mismatched"],
            "0-1,1-2": ["ring"], "1-2,0-1": ["complete"]}
    if got != want:
        failures.append(f"dedupe: {got} != {want}")
    if "pair_01" in specs:
        tl = task_lists(cfg, specs["pair_01"], ladder)
        shared = [r["labels"] for r in dedupe({"oracle": tl["oracle"], "chain_same_count": tl["chain_same_count"]})]
        if shared != [["oracle", "chain_same_count"]]:
            failures.append(f"pair_01: oracle and chain_same_count should share one run, got {shared}")
    return {"passed": not failures, "failures": failures, "tasks": rows}


def _bench_job(payload: tuple) -> dict:
    cfg, spec, ref, seed = payload
    t0 = time.perf_counter()
    design = make_structure_design(cfg, {spec["name"]: spec})
    d = cfg["data"]
    rng = np.random.default_rng([int(seed), task_code(spec["name"])])
    X, y = draw_labeled(design, spec["name"], ref, int(d["n_train"]), rng, int(d["draw_chunk"]), bool(d["exact_class_balance"]))
    det = detect(X, y, cfg["detector"], cfg["native"])
    exact = {tuple(g) for g in det["detected_groups"]} == {tuple(g) for g in spec["groups"]}
    return {"task": spec["name"], "true_groups": spec["groups"], "detected_groups": det["detected_groups"],
            "accepted": det["accepted"], "exact": bool(exact), "seconds": time.perf_counter() - t0}


def check_detector_benchmark(cfg: dict, workers: int) -> dict:
    from ..data import compute_reference
    from ..vqc import _init_worker
    sc = cfg["selfcheck"]
    specs = benchmark_specs(cfg)
    design = make_structure_design(cfg, specs)
    rcfg = with_data_tasks(cfg, list(specs))
    rcfg["data"]["reference_size"] = int(sc["benchmark_reference_size"])
    ref = compute_reference(rcfg, design)
    rows = []

    def on_result(r):
        rows.append(r)
        print(f"    benchmark {r['task']:14s} true {r['true_groups']}  detected {r['detected_groups']}  "
              f"exact {r['exact']}  ({r['seconds']:.0f} s)", flush=True)

    execute(_bench_job, [(cfg, sp, ref, int(sc["benchmark_data_seed"])) for sp in specs.values()], workers, on_result,
            None, _init_worker)
    rows.sort(key=lambda r: r["task"])
    exact = sum(r["exact"] for r in rows)
    expected = len(cfg["structure"]["random_tasks"]) * int(sc["benchmark_draws"])
    if len(specs) != expected:
        print(f"    benchmark: {len(specs)} structures, expected {expected} "
              f"(random_tasks x benchmark_draws)", flush=True)
    return {"passed": exact >= int(sc["benchmark_min_exact"]) and len(rows) == len(specs) == expected,
            "exact": exact, "of": len(specs), "expected": expected, "min_exact": int(sc["benchmark_min_exact"]),
            "rows": rows}


def run_structure_selfcheck(cfg: dict, workers: int) -> bool:
    specs = build_specs(cfg)
    ladder = build_ladder(cfg)
    checks = [("1_simulator_vs_qiskit_explicit_lists", lambda: check_simulator(cfg, specs, ladder)),
              ("2_task_generator", lambda: check_tasks(cfg)),
              ("3_topology_builder", lambda: check_topologies(cfg)),
              ("4_detector_benchmark", lambda: check_detector_benchmark(cfg, workers))]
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
    out = {"all_passed": ok, "code_hash": structure_code_hash(), "config_hash": config_hash(cfg),
           "config": cfg["_config_path"], "results": results}
    path = stage_dir(cfg) / SELFCHECK_FILE
    write_json(path, out)
    for name, r in results.items():
        extra = r.get("error") or "; ".join(r.get("failures", [])[:5])
        if not extra and "max_abs_diff" in r:
            extra = f"max |diff| {r['max_abs_diff']:.2e} over {r['n_lists']} lists"
        if not extra and "exact" in r:
            extra = f"{r['exact']} of {r['of']} exact (need {r['min_exact']})"
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {name}  {extra}  ({r['seconds']:.0f} s)")
    print(f"structure-selfcheck: {'ALL PASSED' if ok else 'FAILED'} -> {rel(path)}")
    return ok
