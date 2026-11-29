"""Paths, configuration, hashing and JSON helpers.

Every path is resolved from this folder's root (the parent of src/), so the folder works wherever
it is checked out and never reads or writes outside itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

REQUIRED_KEYS = ["stage", "results_dir", "n_qubits", "data", "seeds", "classical", "circuit", "capability",
                 "train", "vqc_plan", "selfcheck", "analysis", "trainability", "report", "hardware"]

# Sections that change no result (machine description, default worker count). They are left out of the
# config hash, so moving to another machine does not invalidate a selfcheck or the lock.
HASH_EXCLUDED = ("hardware",)

# A main config is one block of the main run (block1: int_1..int_7 and add_curved; block2: int_8). The
# blocks form one confirmatory set under one lock; lock_configs lists every block's config (the first one
# writes the lock) and analysis_dir is where the joint analysis goes.
MAIN_KEYS = ["block", "recipe_pending", "lock_path", "lock_configs", "analysis_dir", "pilot_configs", "ladder"]


def study_path(rel: str | Path) -> Path:
    """A path inside the study folder, given relative to its root. Refuses anything that leaves it."""
    p = Path(rel)
    if p.is_absolute():
        raise ValueError(f"paths must be relative to the study folder, got {rel}")
    full = (ROOT / p).resolve()
    if full != ROOT and ROOT not in full.parents:
        raise ValueError(f"path {rel} leaves the study folder")
    return full


def load_config(rel: str | Path) -> dict:
    path = study_path(rel)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path.relative_to(ROOT)}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"{rel}: missing config keys {missing}")
    if cfg["stage"] not in ("pilot", "main"):
        raise ValueError(f"{rel}: stage must be 'pilot' or 'main', got {cfg['stage']!r}")
    if cfg["stage"] == "main":
        missing = [k for k in MAIN_KEYS if k not in cfg]
        if missing:
            raise KeyError(f"{rel}: a main config needs the keys {missing}")
        if not isinstance(cfg["block"], str) or not cfg["block"]:
            raise ValueError(f"{rel}: block must be a non-empty name")
        if str(path.relative_to(ROOT)) not in cfg["lock_configs"]:
            raise ValueError(f"{rel}: lock_configs must list this config itself")
        if not isinstance(cfg["recipe_pending"], bool):
            raise ValueError(f"{rel}: recipe_pending must be true or false")
    hw = cfg["hardware"]
    for k in ("physical_cores", "logical_cpus", "default_workers"):
        if not isinstance(hw.get(k), int) or hw[k] < 1:
            raise ValueError(f"{rel}: hardware.{k} must be a positive integer")
    cfg["_config_path"] = str(path.relative_to(ROOT))
    return cfg


def public(cfg: dict) -> dict:
    """The config without bookkeeping keys (those starting with '_')."""
    return {k: v for k, v in cfg.items() if not str(k).startswith("_")}


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def config_hash(cfg: dict) -> str:
    """Hash of the config's content (comments and key order do not matter; HASH_EXCLUDED sections are left out)."""
    return canonical_hash({k: v for k, v in public(cfg).items() if k not in HASH_EXCLUDED})


def code_hash() -> str:
    """Hash of every source file in src/, so a self-check result is tied to the code that produced it."""
    h = hashlib.sha256()
    for f in sorted(SRC.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def check_pilot_seeds_disjoint(cfg: dict) -> None:
    """Seeds of every pilot config listed in pilot_configs are never reused by this (main) config."""
    for path in cfg.get("pilot_configs", []):
        pilot = load_config(path)
        if pilot["stage"] != "pilot":
            raise RuntimeError(f"{path} in pilot_configs is not a pilot config")
        overlap = sorted(set(int(s) for s in cfg["seeds"]) & set(int(s) for s in pilot["seeds"]))
        if overlap:
            raise RuntimeError(f"seeds {overlap} of {cfg['_config_path']} are seeds of {path}; main runs must use other seeds")


def require_final_recipe(cfg: dict) -> None:
    """A main config marked recipe_pending cannot be locked or run."""
    if cfg.get("recipe_pending"):
        raise RuntimeError(f"{cfg['_config_path']} is marked recipe_pending: true; its recipe must be set first")


def execute(fn, payloads: list, workers: int, on_result, deadline: float | None = None, initializer=None) -> int:
    """Run fn over payloads with at most `workers` processes; returns how many jobs were started.

    No job starts once time.monotonic() >= deadline (if given); jobs already running finish and their
    results are passed to on_result. Jobs are handed out one at a time, so the limit is respected."""
    def may_start() -> bool:
        return deadline is None or time.monotonic() < deadline

    started = 0
    if workers <= 1:
        if initializer:
            initializer()
        for p in payloads:
            if not may_start():
                break
            started += 1
            on_result(fn(p))
        return started
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    ctx = multiprocessing.get_context("spawn")
    queue = list(payloads)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=initializer) as pool:
        pending = set()
        while True:
            while queue and len(pending) < workers and may_start():
                pending.add(pool.submit(fn, queue.pop(0)))
                started += 1
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                on_result(f.result())
    return started


def deadline_from_hours(hours: float | None):
    return None if hours is None else time.monotonic() + float(hours) * 3600


def stage_dir(cfg: dict) -> Path:
    d = study_path(cfg["results_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, obj) -> None:
    """Atomic write (a crash never leaves a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jsonable) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, obj) -> None:
    """One line per finished job, flushed to disk at once (the runners resume from these files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, default=_jsonable) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.relative_to(ROOT)} line {i} is not valid JSON (interrupted write?): {exc}")
    return rows


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def rel(path: Path) -> str:
    """A path for printing, relative to the study root."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def markdown_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_csv(path: Path, header: list, rows: list) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
