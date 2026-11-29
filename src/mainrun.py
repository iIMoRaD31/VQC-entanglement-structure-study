"""The main run over every block: main-all (block 1, then block 2, ...) and status.

main-all checks every block before the first run starts (final recipe, pilot seeds disjoint, a passing
selfcheck for the current code and config, a lock entry matching the block's config, the locked
ladder), so a night is never lost on a block that would refuse later. Blocks then run in lock_configs
order, resumable, sharing one --stop-after-hours limit: no run starts after the limit, running runs
finish and are saved, and the command exits normally. The same command is relaunched until every
block is done (finished runs are skipped).

status prints, per block, runs done / total, the mean seconds per run so far and the estimated hours
left at the given number of workers, and whether the lock matches every config.
"""
from __future__ import annotations

import numpy as np

from .circuits import build_ladder
from .common import (check_pilot_seeds_disjoint, config_hash, deadline_from_hours, read_json, read_jsonl,
                     require_final_recipe, stage_dir, study_path)
from .lock import block_configs, require_lock
from .vqc import main_jobs, run_jobs


def prepare_block(b: dict) -> list:
    """Every check the main runner makes for one block; returns its job plan."""
    from .selfchecks import require_selfcheck
    require_final_recipe(b)
    check_pilot_seeds_disjoint(b)
    require_selfcheck(b)
    lock = require_lock(b)
    locked = [r["rung"] for r in lock["ladder"]]
    if locked != [int(k) for k in b["ladder"]]:
        raise RuntimeError(f"{b['_config_path']}: ladder {b['ladder']} differs from the locked ladder {locked}")
    return main_jobs(b, build_ladder(b))


def main_all(cfg: dict, workers: int, stop_after_hours: float | None = None) -> int:
    blocks = block_configs(cfg)
    plans = [(b, prepare_block(b)) for b in blocks]          # every block checked before any run starts
    deadline = deadline_from_hours(stop_after_hours)
    for b, jobs in plans:
        print(f"=== {b['block']} ({b['_config_path']}): {len(jobs)} runs in the plan ===", flush=True)
        left = run_jobs(b, jobs, workers, deadline=deadline)
        if left:
            print(f"main-all: stopped in {b['block']} with {left} run(s) left there; relaunch the same command to "
                  f"continue", flush=True)
            return 0
    print("main-all: every block is complete. Next: python -m src.cli status, then python -m src.cli analyze", flush=True)
    return 0


def block_status(b: dict) -> dict:
    jobs = main_jobs(b, build_ladder(b))
    plan = {(t, k, s) for t, k, s in jobs}
    runs = [r for r in read_jsonl(stage_dir(b) / "runs.jsonl") if (r["task"], r["rung"], r["seed"]) in plan]
    secs = [float(r["job_s"]) for r in runs]
    measured = sorted({int(r["workers"]) for r in runs if "workers" in r})
    return {"block": b["block"], "config": b["_config_path"], "total": len(plan), "done": len(runs),
            "mean_s": float(np.mean(secs)) if secs else None, "measured_workers": measured}


def lock_note(blocks: list) -> str:
    path = study_path(blocks[0]["lock_path"])
    if not path.exists():
        return "lock: not written yet"
    lock = read_json(path)
    bad = [b["_config_path"] for b in blocks
           if lock.get("blocks", {}).get(b["block"], {}).get("config_hash") != config_hash(b)]
    return "lock: present; " + ("every config matches its locked hash" if not bad else f"HASH MISMATCH for {bad}")


def status(cfg: dict, workers: int) -> None:
    blocks = block_configs(cfg)
    total_h = 0.0
    unknown = False
    print(f"Main run status (estimates at {workers} worker(s); seconds per run are wall-clock per run as measured "
          f"with the workers shown):")
    for b in blocks:
        st = block_status(b)
        left = st["total"] - st["done"]
        if st["mean_s"] is None:
            est = "unknown (no runs yet)"
            unknown = unknown or left > 0
        else:
            h = left * st["mean_s"] / workers / 3600
            total_h += h
            est = f"{h:.1f} h"
        mean = "n/a" if st["mean_s"] is None else f"{st['mean_s']:.0f} s"
        print(f"  {st['block']:8s} {st['config']:24s} done {st['done']:4d} / {st['total']:4d}   mean per run {mean:>7s}"
              f" (measured with {st['measured_workers'] or 'n/a'} worker(s))   remaining {est}")
    print(f"  total remaining: {total_h:.1f} h" + (" plus the blocks without runs yet" if unknown else ""))
    print("  The mean covers the runs done so far; seeds are the outer loop, so it is representative once a "
          "whole seed is done. Perfect scaling over workers is assumed.")
    print("  " + lock_note(blocks))
