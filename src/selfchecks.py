"""Self-checks. The VQC runners refuse to start unless the stored result says all passed for the
current code and config.

1. Torch simulator vs Qiskit Statevector (encoding + ansatz + readout) on random circuits, all rungs.
2. Meyer-Wallach code vs an implementation with Qiskit's partial trace, on random states (+ product,
   Bell, GHZ).
3. theta = phi = 0, L = 1: <Z_k> on rung k equals prod_{i<=k} cos(x_i).
4. Data: P_r mean ~0 and variance ~1; corr(P_r, A_r) ~ 0; an additive model fitted on P_r alone has
   R^2 ~ 0 for r >= 2; classes balanced; every feature relevant (shuffling one feature flips at least
   min_flip_fraction of the labels), per task.
5. Ladder assertions (nesting, uniqueness, pair counts).
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np
import torch

from .capability import meyer_wallach, meyer_wallach_qiskit
from .circuits import build_circuit, build_ladder, check_ladder, n_quantum_params, z_expectations
from .common import code_hash, config_hash, read_json, rel, stage_dir, write_json
from .data import ensure_reference, make_design, make_split
from .simulator import RDTYPE, VQC


def check_simulator(cfg: dict, ladder: list) -> dict:
    sc = cfg["selfcheck"]
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    rng = np.random.default_rng(int(sc["seed"]))
    worst, per_rung = 0.0, {}
    for k, edges in enumerate(ladder):
        qc, xp, wp = build_circuit(n, layers, edges)
        model = VQC(n, layers, edges, 0.1)
        diffs = []
        for _ in range(int(sc["sim_circuits_per_rung"])):
            w = rng.uniform(-math.pi, math.pi, n_quantum_params(n, layers))
            x = rng.uniform(0.0, math.pi, n)
            head_w, head_b = rng.normal(size=n), rng.normal()
            model.set_flat_weights(w)
            with torch.no_grad():
                model.head.weight.copy_(torch.tensor(head_w, dtype=RDTYPE).unsqueeze(0))
                model.head.bias.fill_(float(head_b))
                z_t = model.expectations(torch.tensor(x).unsqueeze(0)).numpy()[0]
                logit_t = float(model(torch.tensor(x).unsqueeze(0))[0])
            z_q = z_expectations(qc, xp, wp, x, w)
            diffs += [float(np.max(np.abs(z_t - z_q))), abs(logit_t - float(z_q @ head_w + head_b))]
        per_rung[k] = max(diffs)
        worst = max(worst, per_rung[k])
    tol = float(sc["sim_tol"])
    return {"passed": worst <= tol, "max_abs_diff": worst, "tol": tol, "per_rung": per_rung}


def check_meyer_wallach(cfg: dict) -> dict:
    sc = cfg["selfcheck"]
    n = int(cfg["n_qubits"])
    rng = np.random.default_rng(int(sc["seed"]) + 1)
    diffs = []
    for _ in range(int(sc["mw_random_states"])):
        v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        v /= np.linalg.norm(v)
        diffs.append(abs(meyer_wallach(v) - meyer_wallach_qiskit(v)))
    product = np.zeros(2 ** n, dtype=complex)
    product[0] = 1.0
    ghz = np.zeros(2 ** n, dtype=complex)
    ghz[0] = ghz[-1] = 1 / math.sqrt(2)
    bell = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
    special = {"product": meyer_wallach(product), "ghz": meyer_wallach(ghz), "bell": meyer_wallach(bell)}
    tol = float(sc["mw_tol"])
    ok = max(diffs) <= tol and special["product"] == 0.0 and abs(special["ghz"] - 1) <= tol and abs(special["bell"] - 1) <= tol
    return {"passed": bool(ok), "max_abs_diff": max(diffs), "tol": tol, "special_states": special}


def check_readout_product(cfg: dict, ladder: list) -> dict:
    sc = cfg["selfcheck"]
    n = int(cfg["n_qubits"])
    rng = np.random.default_rng(int(sc["seed"]) + 2)
    x = rng.uniform(0.0, math.pi, (int(sc["product_check_points"]), n))
    worst, per_rung = 0.0, {}
    for k in range(n):                          # rung k = chain[:k]; rung 0 reads cos(x_0)
        model = VQC(n, 1, ladder[k], 0.1)
        model.set_flat_weights(np.zeros(2 * n))
        with torch.no_grad():
            z = model.expectations(torch.tensor(x)).numpy()[:, k]
        expected = np.prod(np.cos(x[:, : k + 1]), axis=1)
        per_rung[k] = float(np.max(np.abs(z - expected)))
        worst = max(worst, per_rung[k])
    tol = float(sc["sim_tol"])
    return {"passed": worst <= tol, "max_abs_diff": worst, "tol": tol, "per_rung": per_rung}


def check_data(cfg: dict) -> dict:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import SplineTransformer

    sc, c = cfg["selfcheck"], cfg["classical"]
    design = make_design(cfg)
    ref = ensure_reference(cfg, design)
    n = int(cfg["n_qubits"])
    rng = np.random.default_rng(int(sc["seed"]) + 3)
    N = int(sc["data_sample"])
    x = rng.uniform(0.0, math.pi, (N, n))
    half = N // 2
    tasks, failures = {}, []
    for task in cfg["data"]["tasks"]:
        P, A = design.components(task, x)
        s = P + A
        info = {}
        r = design.order(task)
        if r is not None:
            info["P_mean"], info["P_var"] = float(P.mean()), float(P.var())
            if abs(info["P_mean"]) > float(sc["mean_tol"]) or abs(info["P_var"] - 1) > float(sc["var_tol"]):
                failures.append(f"{task}: P_r mean {info['P_mean']:.4f}, variance {info['P_var']:.4f}")
            if r < n:
                info["A_mean"], info["A_var"] = float(A.mean()), float(A.var())
                info["corr_P_A"] = float(np.corrcoef(P, A)[0, 1])
                if abs(info["corr_P_A"]) > float(sc["corr_tol"]):
                    failures.append(f"{task}: corr(P, A) = {info['corr_P_A']:.4f}")
                if abs(info["A_mean"]) > float(sc["mean_tol"]) or abs(info["A_var"] - 1) > float(sc["var_tol"]):
                    failures.append(f"{task}: A_r mean {info['A_mean']:.4f}, variance {info['A_var']:.4f}")
            model = Pipeline([("spline", SplineTransformer(degree=int(c["spline_degree"]), n_knots=int(c["spline_knots"]))),
                              ("ridge", Ridge(alpha=float(sc["additive_ridge_alpha"])))]).fit(x[:half], P[:half])
            info["additive_R2_on_P"] = float(r2_score(P[half:], model.predict(x[half:])))
            if r >= 2 and info["additive_R2_on_P"] > float(sc["additive_r2_max"]):
                failures.append(f"{task}: additive R^2 on P_r = {info['additive_R2_on_P']:.4f}")
        else:
            info["score_mean"], info["score_var"] = float(s.mean()), float(s.var())
            if abs(info["score_mean"]) > float(sc["mean_tol"]) or abs(info["score_var"] - 1) > float(sc["var_tol"]):
                failures.append(f"{task}: score mean {info['score_mean']:.4f}, variance {info['score_var']:.4f}")
        # class balance: raw (after the margin, no balancing) and in a generated training split
        tau, margin = ref[task]["tau"], ref[task]["margin"]
        kept = np.abs(s - tau) >= margin
        info["raw_positive_fraction"] = float((s[kept] > tau).mean())
        if abs(info["raw_positive_fraction"] - 0.5) > float(sc["raw_balance_tol"]):
            failures.append(f"{task}: raw positive fraction {info['raw_positive_fraction']:.4f}")
        split = make_split(cfg, design, ref, task, int(cfg["seeds"][0]))
        info["split_positive_fraction"] = {k: float(v[1].mean()) for k, v in split.items()}
        if any(abs(v - 0.5) > float(sc["balance_tol"]) for v in info["split_positive_fraction"].values()):
            failures.append(f"{task}: split class balance {info['split_positive_fraction']}")
        # every feature relevant: shuffling one feature flips at least min_flip_fraction of the labels
        y = s > tau
        flips = []
        for j in range(n):
            xs = x.copy()
            xs[:, j] = rng.permutation(xs[:, j])
            flips.append(float(np.mean((design.score(task, xs) > tau) != y)))
        info["flip_fraction_per_feature"] = flips
        if min(flips) < float(sc["min_flip_fraction"]):
            failures.append(f"{task}: feature {int(np.argmin(flips))} flips only {min(flips):.4f} of labels")
        tasks[task] = info
    return {"passed": not failures, "failures": failures, "tasks": tasks}


def check_ladder_spec(cfg: dict) -> dict:
    try:
        ladder = build_ladder(cfg)
        check_ladder(ladder, [int(v) for v in cfg["circuit"]["expected_pair_counts"]], int(cfg["n_qubits"]))
        return {"passed": True, "pair_counts": [len(e) for e in ladder]}
    except AssertionError as exc:
        return {"passed": False, "error": str(exc)}


def run_selfchecks(cfg: dict) -> bool:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    results = {}
    ladder_res = check_ladder_spec(cfg)
    results["5_ladder"] = ladder_res
    checks = [("1_simulator_vs_qiskit", lambda: check_simulator(cfg, build_ladder(cfg))),
              ("2_meyer_wallach_vs_qiskit", lambda: check_meyer_wallach(cfg)),
              ("3_zero_angle_readout_product", lambda: check_readout_product(cfg, build_ladder(cfg))),
              ("4_data", lambda: check_data(cfg))]
    for name, fn in checks:
        if not ladder_res["passed"] and name != "2_meyer_wallach_vs_qiskit" and name != "4_data":
            results[name] = {"passed": False, "error": "ladder check failed"}
            continue
        t0 = time.perf_counter()
        try:
            results[name] = fn()
        except Exception as exc:   # a crash is a failed check, with the traceback kept
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        results[name]["seconds"] = time.perf_counter() - t0
    all_ok = all(r["passed"] for r in results.values())
    out = {"all_passed": all_ok, "code_hash": code_hash(), "config_hash": config_hash(cfg),
           "config": cfg["_config_path"], "results": results}
    path = stage_dir(cfg) / "selfcheck.json"
    write_json(path, out)
    for name in sorted(results):
        r = results[name]
        extra = r.get("error") or "; ".join(r.get("failures", [])) or (f"max |diff| {r['max_abs_diff']:.2e}" if "max_abs_diff" in r else "")
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {name}  {extra}")
    print(f"selfcheck: {'ALL PASSED' if all_ok else 'FAILED'} -> {rel(path)}")
    return all_ok


def require_selfcheck(cfg: dict) -> None:
    """Refuse to start unless the stored selfcheck passed for this exact code and config."""
    path = stage_dir(cfg) / "selfcheck.json"
    if not path.exists():
        raise RuntimeError(f"no selfcheck result at {rel(path)}: run the selfcheck subcommand first")
    sc = read_json(path)
    if not sc.get("all_passed"):
        raise RuntimeError(f"the selfcheck failed ({rel(path)}); fix it before training")
    if sc.get("code_hash") != code_hash():
        raise RuntimeError("the code changed since the selfcheck ran: run the selfcheck subcommand again")
    if sc.get("config_hash") != config_hash(cfg):
        raise RuntimeError("the config changed since the selfcheck ran: run the selfcheck subcommand again")
