"""Entry point of the power study. Run from the study folder:  python -m src.power.cli <subcommand>

  selfcheck   [--config C]                                     the seven checks (required before the lock)
  lock        [--config C]                                     lock/power_lock.json (once, before any run)
  sweep       [--config C] [--workers N --stop-after-hours H]  detector power sweep (Part A1), resumable
  freq-check  [--config C] [--workers N --stop-after-hours H]  frequency headroom check (Part A2), resumable
  analyze     [--config C]                                     results/power/analysis.md (PARTIAL while cells are missing)

--config defaults to configs/power_sweep.yaml; --workers to hardware.default_workers (4). --stop-after-hours H:
no new unit starts after H hours; running units finish and are saved; rerun the same command to continue.
"""
from __future__ import annotations

import argparse
import sys

from .config import DEFAULT_CONFIG


def _hours(value: str) -> float:
    h = float(value)
    if not h > 0:
        raise argparse.ArgumentTypeError("--stop-after-hours must be a positive number of hours")
    return h


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.power.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("selfcheck", "lock", "sweep", "freq-check", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--config", default=DEFAULT_CONFIG)
        if name in ("sweep", "freq-check"):
            s.add_argument("--workers", type=int, help="parallel worker processes (default: hardware.default_workers)")
            s.add_argument("--stop-after-hours", type=_hours, help="start no new unit after this many hours")
    args = p.parse_args(argv)

    from .config import load_power_config, workers_arg
    cfg = load_power_config(args.config)
    if args.cmd == "selfcheck":
        from .selfcheck import run_power_selfcheck
        return 0 if run_power_selfcheck(cfg) else 1
    if args.cmd == "lock":
        from .locking import write_power_lock
        write_power_lock(cfg)
        return 0
    if args.cmd == "sweep":
        from .sweep import run_sweep
        run_sweep(cfg, workers_arg(args.workers, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "freq-check":
        from .freqcheck import run_freq_check
        run_freq_check(cfg, workers_arg(args.workers, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "analyze":
        from .analysis import analyze_power
        analyze_power(cfg)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
