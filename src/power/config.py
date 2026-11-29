"""Configuration, hashes and guards of the power study (configs/power_sweep.yaml), plus helpers the real-task
study (src/real) reuses: a code hash over chosen subpackages and the selfcheck guard.

Every path goes through src.common.study_path, so nothing leaves the study folder.
"""
from __future__ import annotations

import hashlib

import yaml

from ..common import ROOT, SRC, config_hash, read_json, rel, study_path

STUDY = "power"
REQUIRED = ("study", "stage", "results_dir", "lock_path", "structure_config", "main_config", "n_qubits", "tasks",
            "null_curved_shapes", "data", "flip_seed_base", "sweep", "detector", "native", "models", "freq_check",
            "classical", "hgb", "analysis", "lock_text", "selfcheck", "report", "hardware")
SELFCHECK_FILE = "power_selfcheck.json"
CLI = "python -m src.power.cli"
DEFAULT_CONFIG = "configs/power_sweep.yaml"


def read_yaml(path) -> dict:
    p = study_path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {path}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} is not a mapping")
    cfg["_config_path"] = str(p.relative_to(ROOT))
    return cfg


def check_hardware(cfg: dict) -> None:
    for k in ("physical_cores", "logical_cpus", "default_workers"):
        if not isinstance(cfg["hardware"].get(k), int) or cfg["hardware"][k] < 1:
            raise ValueError(f"{cfg['_config_path']}: hardware.{k} must be a positive integer")


def load_power_config(path: str = DEFAULT_CONFIG) -> dict:
    cfg = read_yaml(path)
    if cfg.get("study") != STUDY:
        raise ValueError(f"{path} is not a power-study config (it needs 'study: {STUDY}')")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path}: missing config keys {missing}")
    if int(cfg["n_qubits"]) != 8:
        raise ValueError(f"{path}: the power study is defined on 8 features (n_qubits: 8)")
    sw = cfg["sweep"]
    if max(int(v) for v in sw["n_train"]) != int(cfg["data"]["n_train"]):
        raise ValueError(f"{path}: data.n_train must equal the largest sweep.n_train (prefixes of one draw)")
    if any(not 0.0 <= float(p) < 0.5 for p in sw["flip_p"]) or 0.0 not in [float(p) for p in sw["flip_p"]]:
        raise ValueError(f"{path}: sweep.flip_p must lie in [0, 0.5) and contain 0")
    if any(not 0.0 < float(w) < 1.0 for w in sw["shares"]):
        raise ValueError(f"{path}: sweep.shares must lie in (0, 1)")
    if set(cfg["tasks"]["null_tasks"]) != {"null_native", "null_curved"}:
        raise ValueError(f"{path}: tasks.null_tasks must be [null_native, null_curved]")
    if len(cfg["null_curved_shapes"]) != int(cfg["n_qubits"]):
        raise ValueError(f"{path}: null_curved_shapes needs one shape per feature")
    check_hardware(cfg)
    return cfg


def package_code_hash(packages) -> str:
    """Hash of src/*.py and src/<package>/*.py for every named package (a selfcheck is tied to the code)."""
    h = hashlib.sha256()
    files = sorted(SRC.glob("*.py"))
    for pkg in packages:
        files += sorted((SRC / pkg).glob("*.py"))
    for f in files:
        h.update(str(f.relative_to(SRC)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def power_code_hash() -> str:
    return package_code_hash(("structure", "power"))


def require_selfcheck(cfg: dict, path, code_hash: str, cli: str) -> dict:
    """Refuse unless the selfcheck stored at `path` passed for the current code and config."""
    if not path.exists():
        raise RuntimeError(f"no selfcheck at {rel(path)}: run  {cli} selfcheck --config {cfg['_config_path']}  first")
    sc = read_json(path)
    if not sc.get("all_passed"):
        raise RuntimeError(f"the selfcheck failed ({rel(path)}); fix it first")
    if sc.get("code_hash") != code_hash:
        raise RuntimeError(f"the code changed since the selfcheck ran: run  {cli} selfcheck --config {cfg['_config_path']}  again")
    if sc.get("config_hash") != config_hash(cfg):
        raise RuntimeError(f"{cfg['_config_path']} changed since the selfcheck ran: run the selfcheck again")
    return sc


def workers_arg(value, cfg: dict) -> int:
    w = int(value) if value is not None else int(cfg["hardware"]["default_workers"])
    if w < 1:
        raise SystemExit("--workers must be at least 1")
    return w
