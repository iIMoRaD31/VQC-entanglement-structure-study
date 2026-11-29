"""Configuration, hashes and guards of the structure study (configs/structure_*.yaml).

The structure configs are not main-study configs (src.common.load_config expects the main study's
sections), so they have their own loader. Every path goes through src.common.study_path, so nothing
leaves the study folder.
"""
from __future__ import annotations

import copy
import hashlib

import yaml

from ..common import ROOT, SRC, canonical_hash, config_hash, read_json, rel, stage_dir, study_path

STUDY = "structure"
STAGES = ("pilot", "main", "repair")
REQUIRED = ("study", "stage", "results_dir", "lock_path", "detector_store", "n_qubits", "structure", "data", "seeds",
            "circuit", "topologies", "detector", "native", "profile", "capability", "train", "vqc", "classical",
            "selfcheck", "analysis", "report", "hardware")
# Sections every structure config must share (the data, the tasks, the lists and the detections depend on them).
SHARED = ("n_qubits", "structure", "data", "circuit", "topologies", "detector", "native", "profile", "capability",
          "lock_path", "detector_store")
# Topology labels in their fixed order (the order also decides which label names a shared run first).
LABELS = ("none", "oracle", "detected", "mismatched", "chain_same_count", "ring", "complete")
SELFCHECK_FILE = "structure_selfcheck.json"
CLI = "python -m src.structure.cli"


def load_structure_config(path) -> dict:
    p = study_path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {path}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("study") != STUDY:
        raise ValueError(f"{path} is not a structure-study config (it needs 'study: {STUDY}')")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path}: missing config keys {missing}")
    if cfg["stage"] not in STAGES:
        raise ValueError(f"{path}: stage must be one of {STAGES}, got {cfg['stage']!r}")
    _check_vqc_section(cfg, path)
    stride = int(cfg["train"]["init_seed_stride"])
    if any(not 0 <= int(s) < stride for s in cfg["seeds"]):
        raise ValueError(f"{path}: every seed must be in [0, init_seed_stride = {stride})")
    for k in ("physical_cores", "logical_cpus", "default_workers"):
        if not isinstance(cfg["hardware"].get(k), int) or cfg["hardware"][k] < 1:
            raise ValueError(f"{path}: hardware.{k} must be a positive integer")
    cfg["_config_path"] = str(p.relative_to(ROOT))
    return cfg


def _check_vqc_section(cfg: dict, path) -> None:
    """vqc is either tasks x topologies (pilot, main, repair) or, for the repair block only, named parts,
    each its own tasks x topologies, with no task in two parts (so each (task, seed) is one cell)."""
    v = cfg["vqc"]
    if "parts" in v:
        if cfg["stage"] != "repair":
            raise ValueError(f"{path}: vqc.parts is for the repair block only")
        if "tasks" in v or "topologies" in v:
            raise ValueError(f"{path}: give either vqc.parts or vqc.tasks + vqc.topologies, not both")
        if not isinstance(v["parts"], dict) or not v["parts"]:
            raise ValueError(f"{path}: vqc.parts must be a non-empty mapping name -> {{tasks, topologies}}")
        for name, p in v["parts"].items():
            if not isinstance(p, dict) or set(p) != {"tasks", "topologies"} or not p["tasks"] or not p["topologies"]:
                raise ValueError(f"{path}: vqc.parts.{name} needs exactly 'tasks' and 'topologies', both non-empty")
    parts = vqc_parts(cfg)
    known = list(cfg["structure"]["placement_tasks"]) + list(cfg["structure"]["random_tasks"])
    seen = {}
    for name, tasks, labels in parts:
        bad = [t for t in labels if t not in LABELS]
        if bad:
            raise ValueError(f"{path}: unknown topologies {bad} in {name}; known: {list(LABELS)}")
        bad = [t for t in tasks if t not in known]
        if bad:
            raise ValueError(f"{path}: tasks {bad} in {name} are not defined in structure")
        for t in tasks:
            if t in seen:
                raise ValueError(f"{path}: task {t} is in two vqc parts ({seen[t]}, {name})")
            seen[t] = name


def vqc_parts(cfg: dict) -> list:
    """[(name, tasks, topologies)]: the repair block's vqc.parts, or one part 'all' = vqc.tasks x vqc.topologies."""
    v = cfg["vqc"]
    if "parts" in v:
        return [(str(name), list(p["tasks"]), list(p["topologies"])) for name, p in v["parts"].items()]
    return [("all", list(v["tasks"]), list(v["topologies"]))]


def vqc_tasks(cfg: dict) -> list:
    """Every task of the config's VQC plan, in config order."""
    return [t for _, tasks, _ in vqc_parts(cfg) for t in tasks]


def vqc_labels(cfg: dict) -> list:
    """Every topology label of the config's VQC plan, in LABELS order."""
    used = {lb for _, _, labels in vqc_parts(cfg) for lb in labels}
    return [lb for lb in LABELS if lb in used]


def shared_part(cfg: dict) -> dict:
    return {k: cfg[k] for k in SHARED}


def shared_hash(cfg: dict) -> str:
    return canonical_hash(shared_part(cfg))


def check_shared(a: dict, b: dict) -> None:
    differ = [k for k in SHARED if a[k] != b[k]]
    if differ:
        raise RuntimeError(f"{a['_config_path']} and {b['_config_path']} differ in the shared sections {differ}; "
                           "every structure config must share them")


def structure_code_hash() -> str:
    """Hash of src/*.py and src/structure/*.py (the structure selfcheck is tied to both)."""
    h = hashlib.sha256()
    for f in sorted(SRC.glob("*.py")) + sorted((SRC / "structure").glob("*.py")):
        h.update(str(f.relative_to(SRC)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def with_data_tasks(cfg: dict, tasks: list) -> dict:
    """A copy of cfg whose data section lists `tasks` (src.data.compute_reference reads data.tasks)."""
    c = copy.deepcopy(cfg)
    c["data"] = dict(c["data"], tasks=list(tasks))
    return c


def require_structure_selfcheck(cfg: dict) -> None:
    path = stage_dir(cfg) / SELFCHECK_FILE
    if not path.exists():
        raise RuntimeError(f"no structure selfcheck at {rel(path)}: run  {CLI} structure-selfcheck --config "
                           f"{cfg['_config_path']}")
    sc = read_json(path)
    if not sc.get("all_passed"):
        raise RuntimeError(f"the structure selfcheck failed ({rel(path)}); fix it before any VQC run")
    if sc.get("code_hash") != structure_code_hash():
        raise RuntimeError(f"the code changed since the structure selfcheck ran: run  {CLI} structure-selfcheck "
                           f"--config {cfg['_config_path']}  again")
    if sc.get("config_hash") != config_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']} changed since the structure selfcheck ran: run the selfcheck again")


def check_seeds_disjoint(cfg: dict) -> None:
    """Main seeds never reuse a seed of a config listed in pilot_configs."""
    for path in cfg.get("pilot_configs", []):
        other = load_structure_config(path)
        overlap = sorted({int(s) for s in cfg["seeds"]} & {int(s) for s in other["seeds"]})
        if overlap:
            raise RuntimeError(f"seeds {overlap} of {cfg['_config_path']} are seeds of {path}")
