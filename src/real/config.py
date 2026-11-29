"""Configuration, hashes and guards of the real-task study (configs/real_main.yaml).

Hard rule (user, 2026-11-27): n_features == n_qubits == N_QUBITS (8). load_real_config asserts it, and
every feature matrix and circuit is checked against it again where it is built or used.
"""
from __future__ import annotations

from ..common import stage_dir, study_path
from ..power.config import check_hardware, package_code_hash, read_yaml, require_selfcheck

STUDY = "real"
N_QUBITS = 8
REQUIRED = ("study", "stage", "classical_dir", "main_dir", "features_dir", "lock_path", "structure_config", "main_config",
            "power_config", "n_qubits", "n_features", "external", "tasks", "split", "seeds", "pipeline", "detector",
            "native", "freq", "classical", "hgb", "circuit", "topologies", "capability", "train", "vqc", "selection",
            "analysis", "lock_text", "selfcheck", "report", "hardware")
SELFCHECK_FILE = "real_selfcheck.json"
CLI = "python -m src.real.cli"
DEFAULT_CONFIG = "configs/real_main.yaml"


def assert_eight(n_features, n_qubits, where: str) -> None:
    """The hard assertion n_features == n_qubits == 8."""
    if not (int(n_features) == int(n_qubits) == N_QUBITS):
        raise AssertionError(f"{where}: n_features ({n_features}) == n_qubits ({n_qubits}) == {N_QUBITS} is required")


def load_real_config(path: str = DEFAULT_CONFIG) -> dict:
    cfg = read_yaml(path)
    if cfg.get("study") != STUDY:
        raise ValueError(f"{path} is not a real-task config (it needs 'study: {STUDY}')")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path}: missing config keys {missing}")
    assert_eight(cfg["n_features"], cfg["n_qubits"], path)
    assert_eight(cfg["pipeline"]["n_components"], cfg["n_qubits"], f"{path} pipeline.n_components")
    unknown = [t for t in cfg["vqc"]["tasks"] if t not in cfg["tasks"]]
    if unknown:
        raise ValueError(f"{path}: vqc.tasks {unknown} are not in tasks")
    bad = [t for t in cfg["vqc"]["topologies"] if t not in ("none", "detected", "mismatched", "ring", "complete")]
    if bad:
        raise ValueError(f"{path}: unknown topologies {bad}")
    stride = int(cfg["train"]["init_seed_stride"])
    if any(not 0 <= int(s) < stride for s in cfg["seeds"]):
        raise ValueError(f"{path}: every seed must be in [0, init_seed_stride = {stride})")
    check_hardware(cfg)
    return cfg


def real_code_hash() -> str:
    return package_code_hash(("structure", "power", "real"))


def classical_dir(cfg: dict):
    return stage_dir({"results_dir": cfg["classical_dir"]})


def main_dir(cfg: dict):
    return stage_dir({"results_dir": cfg["main_dir"]})


def features_dir(cfg: dict):
    d = study_path(cfg["features_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def require_real_selfcheck(cfg: dict) -> dict:
    return require_selfcheck(cfg, main_dir(cfg) / SELFCHECK_FILE, real_code_hash(), CLI)
