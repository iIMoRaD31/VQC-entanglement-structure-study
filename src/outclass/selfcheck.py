"""outclass selfcheck: eight checks, all of which must pass before the lock (and before every run).

1. Config: detector, native, circuit, capability, train (recipe A, n_inits 1) and the structure topology settings
   equal the structure config's; data (on the data keys), classical, hgb, share and the k = 1 native settings
   equal the power config's; the reused tasks are power frequency-check tasks; the seeds are not seeds of the
   structure, power or real studies.
2. Reproduction: the six reused tasks have the power study's specs, scores (bitwise on a sample) and tau / margin
   (results/power/reference.json, read only), and at selfcheck.reproduce_seed (20) their train / validation / test
   draws hash equal to the power study's own path (src.power.tasks.freq_data); the k = 1 native model with the
   true groups refitted on those draws gives the stored test accuracy, validation accuracy and C of
   results/power/freq_native.jsonl.
3. freq3_pair: groups {2, 5} with factor cos 3x; I = 2 cos(3 x2) cos(3 x5) on a sample; A equal to freq2_pair's
   bitwise; A, I mean ~0, variance ~1, corr(A, I) ~0, score variance ~1; |corr(I, c)| below
   selfcheck.projection_tol for every k = 1 native column c of the pair (cos x, sin x - 2/pi and their products);
   the reference keeps about 90% with balanced classes.
4. Seeds: no data row of seeds 40-42 equals a row of seeds 20-22 (or of another seed in 40-42), on every task and
   split.
5. Topology lists: ring = ladder rung 8 = chain + (7, 0) (and equal to the structure ladder's); with exact
   detections, oracle = detected = the path list and they share one run; mismatched is constructible on every
   interaction task (and freq3_pair) on seeds 40-42, has the detected count, never joins two members of a group
   (nor through a chain), is oriented i < j without repeats, is deterministic and equals
   src.structure.topology.mismatched_list; freq_none has one shared none / oracle / detected run and no
   mismatched; a detection that misses a true group gives a mismatched list avoiding the true groups too; an
   empty detection shares the run of none.
6. Detector: on the structure study's rand_5 seed 10 the frozen detector gives the stored result
   (src.power.selfcheck.check_detector, results/structure_pilot/detector_check.jsonl, read only).
7. Torch simulator vs Qiskit Statevector (<Z_i> and the logit) on the detected-style lists of the interaction
   tasks, the ring and random lists, on task angles.
8. Label fix of the power analysis (section 0, 2026-11-28): src.power.analysis.headroom_task_table puts every
   setting's values under its own label (fabricated rows), and on the stored power rows its "with detected groups"
   column equals the values the locked F1 / F2 evaluation uses.
The result goes to results/outclass_main/outclass_selfcheck.json with the code and config hashes.
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np
import torch

from ..circuits import build_circuit, build_ladder, n_quantum_params, z_expectations
from ..common import config_hash, read_jsonl, rel, stage_dir, write_json
from ..power.config import read_yaml
from ..power.freq import native_models
from ..power.tasks import array_hash, curved_parts as power_curved_parts, ensure_reference as power_ensure_reference, \
    freq_data, power_context
from ..simulator import RDTYPE, VQC
from ..structure.config import load_structure_config
from ..structure.detector import detector_hash
from ..structure.spec import canon_groups
from ..structure.topology import joins_group_members, mismatched_list, path_list
from .config import SELFCHECK_FILE, outclass_code_hash
from .plan import cell_plan, mismatched_for, ring_list
from .tasks import DATA_KEYS, SPLITS3, build_specs, contexts, curved_parts, draw_split, ensure_reference, score_fn

STRUCTURE_TOPO_KEYS = ("ring_rung", "mismatched_forbid_indirect", "mismatched_max_draws")


# ----------------------------------------------------------------------------- 1

def check_config(cfg: dict) -> dict:
    f = []
    pcfg, scfg = contexts(cfg)
    for k in ("detector", "native", "circuit", "capability", "train"):
        if cfg[k] != scfg[k]:
            f.append(f"{k} differs from {cfg['structure_config']}'s")
    if detector_hash(cfg) != detector_hash(scfg):
        f.append("the detector hash differs from the structure study's")
    if int(cfg["train"].get("n_inits", 1)) != 1:
        f.append("train.n_inits must be 1 (recipe A)")
    bad = [k for k in STRUCTURE_TOPO_KEYS if cfg["topologies"][k] != scfg["topologies"][k]]
    if bad:
        f.append(f"topologies {bad} differ from the structure config's")
    bad = [k for k in DATA_KEYS if cfg["data"].get(k) != pcfg["data"].get(k)]
    if bad:
        f.append(f"data keys {bad} differ from {cfg['power_config']}'s")
    for k in ("classical", "hgb"):
        if cfg[k] != pcfg[k]:
            f.append(f"{k} differs from {cfg['power_config']}'s")
    fc, nr = pcfg["freq_check"], cfg["references"]["native"]
    if int(nr["k"]) != 1:
        f.append("references.native.k must be 1")
    for k in ("C", "solver", "max_iter"):
        if nr[k] != fc[k]:
            f.append(f"references.native.{k} differs from the power frequency check's")
    if float(cfg["tasks"]["share"]) != float(fc["share"]):
        f.append("tasks.share differs from the power frequency check's share")
    missing = [t for t in cfg["tasks"]["reused"] if t not in fc["tasks"]]
    if missing:
        f.append(f"tasks.reused {missing} are not power frequency-check tasks")
    if [int(v) for v in fc["ks"]][0] != 1:
        f.append("the power frequency check must start at k = 1")
    if float(cfg["selfcheck"]["sim_tol"]) != float(scfg["selfcheck"]["sim_tol"]):
        f.append("selfcheck.sim_tol differs from the structure study's")
    used = set()
    for path in [cfg["structure_config"]] + list(scfg.get("pilot_configs", [])):
        used |= {int(s) for s in load_structure_config(path)["seeds"]}
    used |= {int(s) for s in pcfg["sweep"]["seeds"]} | {int(s) for s in fc["seeds"]}
    try:
        used |= {int(s) for s in read_yaml("configs/real_main.yaml")["seeds"]}
    except FileNotFoundError:
        pass
    overlap = sorted(used & {int(s) for s in cfg["seeds"]})
    if overlap:
        f.append(f"seeds {overlap} are used by the structure, power or real study")
    if int(cfg["selfcheck"]["reproduce_seed"]) not in [int(s) for s in fc["seeds"]]:
        f.append("selfcheck.reproduce_seed must be a power frequency-check seed")
    want = ["none", "oracle", "detected", "mismatched", "ring"]
    if list(cfg["vqc"]["topologies"]) != want:
        f.append(f"vqc.topologies must be {want}")
    return {"passed": not f, "failures": f, "excluded_seeds": sorted(used)}


# ----------------------------------------------------------------------------- 2

def check_reproduction(cfg: dict, specs: dict, ref: dict) -> dict:
    f, rows = [], []
    pcfg, _ = contexts(cfg)
    pctx = power_context(pcfg)
    pref = power_ensure_reference(pcfg, pctx)          # reads results/power/reference.json (signature-checked)
    seed = int(cfg["selfcheck"]["reproduce_seed"])
    stored = {(r["task"], int(r["seed"])): r for r in read_jsonl(stage_dir(pcfg) / "freq_native.jsonl")}
    x = np.random.default_rng(int(cfg["selfcheck"]["seed"])).uniform(0.0, math.pi, (20000, int(cfg["n_qubits"])))
    fc = pcfg["freq_check"]
    for t in cfg["tasks"]["reused"]:
        row = {"task": t}
        if specs[t] != pctx["specs"][t]:
            f.append(f"{t}: spec differs from the power study's")
        mine, theirs = ref[t], pref[f"{t}|freq"]
        if (mine["tau"], mine["margin"]) != (theirs["tau"], theirs["margin"]):
            f.append(f"{t}: tau / margin ({mine['tau']}, {mine['margin']}) != power ({theirs['tau']}, {theirs['margin']})")
        a1, i1, _ = curved_parts(specs[t], x)
        a2, i2, _ = power_curved_parts(pctx["specs"][t], x)
        s_mine = score_fn(cfg, specs[t])(x)
        s_power = math.sqrt(1.0 - float(fc["share"])) * a2 + math.sqrt(float(fc["share"])) * i2
        if not (np.array_equal(a1, a2) and np.array_equal(i1, i2) and np.array_equal(s_mine, s_power)):
            f.append(f"{t}: the score is not bitwise the power study's")
        old = freq_data(pcfg, pctx, pref, t, seed)
        new = {s: draw_split(cfg, specs, ref, t, seed, s) for s in SPLITS3}
        for s in SPLITS3:
            same = array_hash(*old[s]) == array_hash(*new[s])
            row[s] = same
            if not same:
                f.append(f"{t} seed {seed} {s}: the draw differs from the power study's")
        st = stored.get((t, seed))
        if st is None:
            f.append(f"{t} seed {seed}: no stored row in results/power/freq_native.jsonl")
        else:
            nat = native_models(new, {"true": [list(g) for g in specs[t]["groups"]]}, [1], fc["C"], fc["solver"], fc["max_iter"])
            got, want = nat["k1"]["true"], st["native"]["k1"]["true"]
            row["stored_k1_true_test_acc"] = want["test_acc"]
            if (got["test_acc"], got["val_acc"], got["C"]) != (want["test_acc"], want["val_acc"], want["C"]):
                f.append(f"{t} seed {seed}: refitted k = 1 native (true groups) {got['test_acc']}, {got['val_acc']}, C {got['C']} "
                         f"!= stored {want['test_acc']}, {want['val_acc']}, C {want['C']}")
        rows.append(row)
    return {"passed": not f, "failures": f, "seed": seed, "rows": rows}


# ----------------------------------------------------------------------------- 3

def _corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def check_freq3(cfg: dict, specs: dict, ref: dict) -> dict:
    f = []
    sc = cfg["selfcheck"]
    new = cfg["tasks"]["new"]
    if "freq3_pair" not in specs or "freq3_pair" not in new:
        return {"passed": False, "failures": ["freq3_pair is not configured"]}
    s3, s2 = specs["freq3_pair"], specs[new["freq3_pair"]["weights_from"]]
    if s3["groups"] != [[2, 5]] or s3["factors"] != [["cos3x", "cos3x"]]:
        f.append(f"freq3_pair groups / factors {s3['groups']} / {s3['factors']}")
    for k in ("additive", "additive_shapes", "weights"):
        if s3[k] != s2[k]:
            f.append(f"freq3_pair {k} differs from {s2['name']}'s")
    x = np.random.default_rng(int(sc["seed"]) + 3).uniform(0.0, math.pi, (int(sc["shape_sample"]), int(cfg["n_qubits"])))
    A3, I3, _ = curved_parts(s3, x)
    A2, _, _ = curved_parts(s2, x)
    if not np.array_equal(A3, A2):
        f.append("freq3_pair's A is not bitwise freq2_pair's")
    direct = 2.0 * np.cos(3.0 * x[:, 2]) * np.cos(3.0 * x[:, 5])
    if float(np.max(np.abs(I3 - direct))) > 1e-9:
        f.append(f"I != 2 cos(3 x2) cos(3 x5) (max diff {float(np.max(np.abs(I3 - direct))):.2e})")
    s = score_fn(cfg, s3)(x)
    stats = {"A_mean": float(A3.mean()), "A_var": float(A3.var()), "I_mean": float(I3.mean()), "I_var": float(I3.var()),
             "corr_A_I": _corr(A3, I3), "score_var": float(s.var())}
    mt, vt, ct = float(sc["mean_tol"]), float(sc["var_tol"]), float(sc["corr_tol"])
    if abs(stats["A_mean"]) > mt or abs(stats["I_mean"]) > mt:
        f.append(f"A / I means {stats['A_mean']:.4f} / {stats['I_mean']:.4f}")
    if abs(stats["A_var"] - 1) > vt or abs(stats["I_var"] - 1) > vt or abs(stats["score_var"] - 1) > vt:
        f.append(f"variances A {stats['A_var']:.4f}, I {stats['I_var']:.4f}, score {stats['score_var']:.4f}")
    if abs(stats["corr_A_I"]) > ct:
        f.append(f"corr(A, I) = {stats['corr_A_I']:.4f}")
    c = {i: np.cos(x[:, i]) for i in (2, 5)}
    sn = {i: np.sin(x[:, i]) - 2.0 / math.pi for i in (2, 5)}
    cols = {"c2": c[2], "s2": sn[2], "c5": c[5], "s5": sn[5], "c2c5": c[2] * c[5], "c2s5": c[2] * sn[5],
            "s2c5": sn[2] * c[5], "s2s5": sn[2] * sn[5]}
    proj = {k: _corr(I3, v) for k, v in cols.items()}
    worst = max(abs(v) for v in proj.values())
    if worst > float(sc["projection_tol"]):
        f.append(f"I correlates with a k = 1 native column: max |corr| {worst:.4f}")
    r = ref["freq3_pair"]
    q = float(cfg["data"]["margin_quantile"])
    if abs(r["kept_fraction"] - (1 - q)) > 0.01 or abs(r["positive_fraction_after_margin"] - 0.5) > 0.02:
        f.append(f"reference keeps {r['kept_fraction']:.3f}, positive fraction {r['positive_fraction_after_margin']:.3f}")
    return {"passed": not f, "failures": f, "stats": stats, "k1_projection": proj, "max_abs_k1_corr": worst}


# ----------------------------------------------------------------------------- 4

def _row_set(X: np.ndarray) -> set:
    return {X[i].tobytes() for i in range(len(X))}


def check_seeds(cfg: dict, specs: dict, ref: dict) -> dict:
    f, shared = [], {}
    mine = [int(s) for s in cfg["seeds"]]
    theirs = [int(s) for s in cfg["selfcheck"]["power_seeds"]]
    for t in cfg["vqc"]["tasks"]:
        for split in SPLITS3:
            sets = {s: _row_set(draw_split(cfg, specs, ref, t, s, split)[0]) for s in mine + theirs}
            for i, a in enumerate(mine):
                for b in mine[i + 1:] + theirs:
                    k = len(sets[a] & sets[b])
                    if k:
                        shared[f"{t}|{split}|{a}-{b}"] = k
    if shared:
        f.append(f"shared rows: {dict(list(shared.items())[:6])}")
    return {"passed": not f, "failures": f, "pairs_checked": len(cfg["vqc"]["tasks"]) * len(SPLITS3) * len(mine)}


# ----------------------------------------------------------------------------- 5

def check_topologies(cfg: dict, specs: dict) -> dict:
    f = []
    n = int(cfg["n_qubits"])
    ring = ring_list(cfg)
    full = build_ladder(load_structure_config(cfg["structure_config"]))
    if ring != [tuple(e) for e in full[8]] or ring != [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]:
        f.append("ring is not the structure ladder's rung 8 (chain + (7, 0))")
    status = {}
    for seed in [int(s) for s in cfg["seeds"]]:
        for t in cfg["vqc"]["tasks"]:
            truth = [list(g) for g in specs[t]["groups"]]
            c = cell_plan(cfg, t, seed, truth, truth)
            status[f"{t}|{seed}"] = c["mismatched_status"]
            if c["labels"]["oracle"] != c["labels"]["detected"] or c["n_pairs"]["oracle"] != len(path_list(truth)):
                f.append(f"{t} seed {seed}: oracle and detected must share the path list")
            if not truth:
                if not (c["labels"]["none"] == c["labels"]["oracle"] == c["labels"]["detected"]) or "mismatched" in c["labels"]:
                    f.append(f"{t} seed {seed}: no groups -> one none / oracle / detected run, no mismatched")
                continue
            mis, st = mismatched_for(cfg, t, seed, truth, truth)
            if mis is None:
                f.append(f"{t} seed {seed}: mismatched not constructible ({st})")
                continue
            if len(mis) != len(path_list(truth)):
                f.append(f"{t} seed {seed}: mismatched has {len(mis)} CNOTs, detected {len(path_list(truth))}")
            if joins_group_members(mis, canon_groups(truth), n, True) or any(a >= b for a, b in mis) \
                    or len({frozenset(e) for e in mis}) != len(mis):
                f.append(f"{t} seed {seed}: mismatched {mis} joins group members, repeats a pair or is not i < j")
            if mismatched_for(cfg, t, seed, truth, truth)[0] != mis:
                f.append(f"{t} seed {seed}: mismatched is not deterministic")
            mini = {"n_qubits": n, "topologies": cfg["topologies"], "structure": {"seed": int(cfg["topologies"]["mismatched_seed"])}}
            if [tuple(e) for e in mismatched_list(mini, {"name": f"{t}|seed{seed}", "groups": truth})] != [tuple(e) for e in mis]:
                f.append(f"{t} seed {seed}: mismatched differs from src.structure.topology.mismatched_list")
            if "mismatched" not in c["labels"] or c["labels"]["mismatched"] in (c["labels"]["none"], c["labels"]["oracle"]):
                f.append(f"{t} seed {seed}: mismatched must be its own run")
            keys = [r["key"] for r in c["runs"]]
            if len(keys) != len(set(keys)):
                f.append(f"{t} seed {seed}: the dedupe kept two runs with one list")
    # a detection that misses a true group, and an empty detection
    tg = [list(g) for g in specs["two_groups"]["groups"]] if "two_groups" in specs else [[0, 1], [4, 5, 6]]
    part = [tg[0]]
    mis, st = mismatched_for(cfg, "check", 0, part, tg)
    if mis is None or joins_group_members(mis, canon_groups(tg), n, True) or joins_group_members(mis, canon_groups(part), n, True):
        f.append(f"partial detection {part}: mismatched {mis} ({st}) must avoid the detected and the true groups")
    c = cell_plan(cfg, "check", 0, [], [[2, 5]])
    if c["labels"]["detected"] != c["labels"]["none"] or c["labels"]["oracle"] == c["labels"]["none"] or "mismatched" in c["labels"]:
        f.append("an empty detection must share the none run, keep its own oracle run and have no mismatched")
    return {"passed": not f, "failures": f, "mismatched_status": status}


# ----------------------------------------------------------------------------- 6

def check_detector(cfg: dict) -> dict:
    from ..power.selfcheck import check_detector as power_check_detector
    pcfg, _ = contexts(cfg)
    return power_check_detector(pcfg, power_context(pcfg))


# ----------------------------------------------------------------------------- 7

def equivalence(cfg: dict, lists: dict, X: np.ndarray, seed: int) -> dict:
    """Torch simulator vs Qiskit Statevector: <Z_i> and the logit, for every list, on rows of X."""
    n, layers = int(cfg["n_qubits"]), int(cfg["circuit"]["layers"])
    rng = np.random.default_rng(int(seed))
    worst, per = 0.0, {}
    for name, edges in lists.items():
        edges = [tuple(int(v) for v in e) for e in edges]
        qc, xp, wp = build_circuit(n, layers, edges)
        model = VQC(n, layers, edges, 0.1)
        diffs = []
        for i in range(int(cfg["selfcheck"]["circuits_per_list"])):
            w = rng.uniform(-math.pi, math.pi, n_quantum_params(n, layers))
            x = np.asarray(X[(i * 7 + len(edges)) % len(X)], dtype=float)
            hw, hb = rng.normal(size=n), rng.normal()
            model.set_flat_weights(w)
            with torch.no_grad():
                model.head.weight.copy_(torch.tensor(hw, dtype=RDTYPE).unsqueeze(0))
                model.head.bias.fill_(float(hb))
                z_t = model.expectations(torch.tensor(x).unsqueeze(0)).numpy()[0]
                logit = float(model(torch.tensor(x).unsqueeze(0))[0])
            z_q = z_expectations(qc, xp, wp, x, w)
            diffs += [float(np.max(np.abs(z_t - z_q))), abs(logit - float(z_q @ hw + hb))]
        per[name] = {"n_pairs": len(edges), "max_abs_diff": max(diffs)}
        worst = max(worst, max(diffs))
    tol = float(cfg["selfcheck"]["sim_tol"])
    return {"passed": worst <= tol, "failures": [] if worst <= tol else [f"max |torch - Qiskit| = {worst:.2e} > {tol:g}"],
            "max_abs_diff": worst, "tol": tol, "n_lists": len(per), "per_list": per}


def check_simulator(cfg: dict, specs: dict, ref: dict) -> dict:
    sc = cfg["selfcheck"]
    n = int(cfg["n_qubits"])
    rng = np.random.default_rng(int(sc["seed"]) + 5)
    lists = {f"{t} detected (exact)": path_list(specs[t]["groups"]) for t in cfg["tasks"]["interaction"]}
    lists["ring"] = ring_list(cfg)
    for i in range(int(sc["random_lists"])):
        m = int(rng.integers(1, int(sc["random_list_max_len"]) + 1))
        lists[f"random_{i}"] = [tuple(int(v) for v in rng.choice(n, 2, replace=False)) for _ in range(m)]
    t = cfg["tasks"]["interaction"][0]
    X = draw_split(cfg, specs, ref, t, int(cfg["seeds"][0]), "val")[0]
    return equivalence(cfg, lists, X, int(sc["seed"]) + 6)


# ----------------------------------------------------------------------------- 8

def check_label_fix(cfg: dict | None = None) -> dict:
    """The per-task headroom table of src.power.analysis puts every setting's values under its own label."""
    from ..power.analysis import HEADROOM_COLUMNS, headroom_task_table, task_headroom
    f = []
    fake = {"freq_check": {"tasks": {"t": []}, "seeds": [1, 3]}}
    nat = {("t", s): {"headroom_points": {"detected": 1.0 + s / 100, "additive": 2.0 + s / 100, "true": 3.0 + s / 100}}
           for s in (1, 3)}
    head, rows = headroom_task_table(fake, nat)
    if head != ["task", "with detected groups (locked)", "additive only", "with true groups"]:
        f.append(f"header {head}")
    if rows != [["t", "1.02 ± 0.01", "2.02 ± 0.01", "3.02 ± 0.01"]]:
        f.append(f"fabricated rows {rows} (expected detected 1.02, additive 2.02, true 3.02)")
    if [s for s, _ in HEADROOM_COLUMNS] != ["detected", "additive", "true"]:
        f.append(f"HEADROOM_COLUMNS {HEADROOM_COLUMNS}")
    stored = {}
    if cfg is not None:
        from ..power.analysis import freq_rows
        pcfg, _ = contexts(cfg)
        nat, _ = freq_rows(pcfg)
        if nat:
            head, rows = headroom_task_table(pcfg, nat)
            col = head.index("with detected groups (locked)")
            for r in rows:
                th = task_headroom(pcfg, nat, r[0], "detected")
                want = f"{th['mean']:.2f}"
                stored[r[0]] = {"table": r[col], "locked_value": th["mean"]}
                if not str(r[col]).startswith(want):
                    f.append(f"{r[0]}: the detected column shows {r[col]}, the locked evaluation uses {th['mean']:.4f}")
    return {"passed": not f, "failures": f, "stored_power_rows": stored}


# ----------------------------------------------------------------------------- run

def run_outclass_selfcheck(cfg: dict) -> bool:
    if cfg["stage"] != "main":
        raise SystemExit("the selfcheck runs on the main config (the repair block uses its result)")
    ctx = {}

    def load():
        ctx["specs"] = build_specs(cfg)
        ctx["ref"] = ensure_reference(cfg, ctx["specs"])
        return {"passed": True, "tasks": list(ctx["specs"]),
                "references": {t: {k: v[k] for k in ("tau", "margin", "kept_fraction")} for t, v in ctx["ref"].items()}}

    checks = [("0_specs_and_reference", load),
              ("1_config", lambda: check_config(cfg)),
              ("2_reproduces_power_data_seed20", lambda: check_reproduction(cfg, ctx["specs"], ctx["ref"])),
              ("3_freq3_pair_form", lambda: check_freq3(cfg, ctx["specs"], ctx["ref"])),
              ("4_seeds_share_no_data", lambda: check_seeds(cfg, ctx["specs"], ctx["ref"])),
              ("5_topology_lists", lambda: check_topologies(cfg, ctx["specs"])),
              ("6_detector_structure_cell", lambda: check_detector(cfg)),
              ("7_torch_vs_qiskit", lambda: check_simulator(cfg, ctx["specs"], ctx["ref"])),
              ("8_power_label_fix", lambda: check_label_fix(cfg))]
    results = {}
    for name, fn in checks:
        print(f"  running {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        results[name]["seconds"] = time.perf_counter() - t0
        if name.startswith("0_") and not results[name]["passed"]:
            print("  the specs or the reference failed: the remaining checks are skipped", flush=True)
            break
    ok = len(results) == len(checks) and all(r["passed"] for r in results.values())
    out = {"all_passed": ok, "code_hash": outclass_code_hash(), "config_hash": config_hash(cfg), "config": cfg["_config_path"],
           "results": results}
    path = stage_dir(cfg) / SELFCHECK_FILE
    write_json(path, out)
    for name, r in results.items():
        extra = r.get("error") or "; ".join(r.get("failures", [])[:4])
        if not extra and "max_abs_diff" in r:
            extra = f"max |diff| {r['max_abs_diff']:.2e} over {r['n_lists']} lists"
        if not extra and "max_abs_k1_corr" in r:
            extra = f"max |corr(I, k = 1 column)| {r['max_abs_k1_corr']:.4f}"
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {name}  {extra}  ({r['seconds']:.0f} s)")
    print(f"outclass selfcheck: {'ALL PASSED' if ok else 'FAILED'} -> {rel(path)}")
    return ok
