"""Configuration, hashes and guards of the out-of-class study (configs/outclass_main.yaml, configs/outclass_repair.yaml).

The repair config holds only what differs from its main config (stage, results_dir, train_override, repair,
hardware); load_outclass_config builds the effective config from the main one, so the data, detector, lists and
the rest of the recipe are the main study's by construction. The worker processes therefore never need to read
the main config again: every section they use is in the effective config.
"""
from __future__ import annotations

import copy

from ..common import config_hash, stage_dir, study_path
from ..power.config import check_hardware, package_code_hash, read_yaml, require_selfcheck

STUDY = "outclass"
REQUIRED = ("study", "stage", "results_dir", "lock_path", "power_config", "structure_config", "n_qubits", "tasks", "data",
            "seeds", "detector", "native", "references", "classical", "hgb", "circuit", "topologies", "capability", "train",
            "vqc", "analysis", "lock_text", "outcome_text", "selfcheck", "report", "hardware")
REPAIR_KEYS = ("study", "stage", "main_config", "results_dir", "train_override", "repair", "hardware")
LABEL_ORDER = ("none", "oracle", "detected", "mismatched", "ring")
PREDICTIONS = ("O1", "O2", "O3", "O4")
SELFCHECK_FILE = "outclass_selfcheck.json"
CLI = "python -m src.outclass.cli"
DEFAULT_CONFIG = "configs/outclass_main.yaml"
DEFAULT_REPAIR_CONFIG = "configs/outclass_repair.yaml"


def _check_main(cfg: dict, path: str) -> None:
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path}: missing config keys {missing}")
    if int(cfg["n_qubits"]) != 8:
        raise ValueError(f"{path}: the study is defined on 8 features (n_qubits: 8)")
    t = cfg["tasks"]
    every = list(t["reused"]) + list(t["new"])
    if len(set(every)) != len(every):
        raise ValueError(f"{path}: a task name is listed twice in tasks.reused / tasks.new")
    for key in ("interaction", "no_interaction", "expected_limit"):
        bad = [x for x in t[key] if x not in every]
        if bad:
            raise ValueError(f"{path}: tasks.{key} {bad} are not tasks")
    bad = [x for x in cfg["vqc"]["tasks"] if x not in every]
    if bad:
        raise ValueError(f"{path}: vqc.tasks {bad} are not tasks")
    bad = [lb for lb in cfg["vqc"]["topologies"] if lb not in LABEL_ORDER]
    if bad:
        raise ValueError(f"{path}: unknown topologies {bad}; known {list(LABEL_ORDER)}")
    missing = [k for k in PREDICTIONS if not str(cfg["lock_text"].get(k) or "").strip()]
    if missing or any(not str(cfg["outcome_text"].get(k) or "").strip() for k in ("i", "ii", "iii")):
        raise ValueError(f"{path}: lock_text needs O1-O4 and outcome_text needs i, ii, iii")
    stride = int(cfg["train"]["init_seed_stride"])
    if any(not 0 <= int(s) < stride for s in cfg["seeds"]):
        raise ValueError(f"{path}: every seed must be in [0, init_seed_stride = {stride})")
    check_hardware(cfg)


def load_outclass_config(path: str = DEFAULT_CONFIG) -> dict:
    raw = read_yaml(path)
    if raw.get("study") != STUDY:
        raise ValueError(f"{path} is not an out-of-class config (it needs 'study: {STUDY}')")
    if raw.get("stage") == "main":
        _check_main(raw, path)
        return raw
    if raw.get("stage") != "repair":
        raise ValueError(f"{path}: stage must be main or repair")
    missing = [k for k in REPAIR_KEYS if k not in raw]
    extra = [k for k in raw if k not in REPAIR_KEYS and not str(k).startswith("_")]
    if missing or extra:
        raise KeyError(f"{path}: a repair config holds exactly {list(REPAIR_KEYS)} (missing {missing}, extra {extra})")
    main = load_outclass_config(raw["main_config"])
    if main["stage"] != "main":
        raise ValueError(f"{path}: main_config must be a main config")
    cfg = copy.deepcopy(main)
    bad = [k for k in raw["train_override"] if k not in cfg["train"]]
    if bad:
        raise KeyError(f"{path}: train_override keys {bad} are not train keys")
    cfg["train"].update(raw["train_override"])
    cfg.update({"stage": "repair", "results_dir": raw["results_dir"], "repair": raw["repair"], "hardware": raw["hardware"],
                "train_override": raw["train_override"], "_config_path": raw["_config_path"],
                "_main_config_path": main["_config_path"], "_main_results_dir": main["results_dir"]})
    check_hardware(cfg)
    return cfg


def main_config_of(cfg: dict) -> dict:
    """The main config (itself for a main config; its main_config for the repair block)."""
    return cfg if cfg["stage"] == "main" else load_outclass_config(cfg["_main_config_path"])


def main_results_dir(cfg: dict) -> str:
    """The main config's results folder (reference.json, the selfcheck): the repair config carries it."""
    return cfg.get("_main_results_dir", cfg["results_dir"])


def outclass_code_hash() -> str:
    return package_code_hash(("structure", "power", "outclass"))


def results_dir(cfg: dict):
    return stage_dir(cfg)


def selfcheck_path(cfg: dict):
    return stage_dir(main_config_of(cfg)) / SELFCHECK_FILE


def require_outclass_selfcheck(cfg: dict) -> dict:
    """The main config's selfcheck must have passed for the current code and the main config."""
    main = main_config_of(cfg)
    return require_selfcheck(main, selfcheck_path(main), outclass_code_hash(), CLI)


def lock_file(cfg: dict):
    return study_path(main_config_of(cfg)["lock_path"])


def main_config_hash(cfg: dict) -> str:
    return config_hash(main_config_of(cfg))
