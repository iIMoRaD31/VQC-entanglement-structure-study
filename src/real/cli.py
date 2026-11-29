"""Entry point of the real-task study. Run from the study folder:  python -m src.real.cli <subcommand>

  selfcheck  [--config C]                                     the eight checks (required before classical and lock)
  classical  [--config C] [--workers N --stop-after-hours H]  features, classical models, detector (Part B2), resumable
  lock       [--config C]                                     lock/real_lock.json (once, after classical, before main)
  main       [--config C] [--workers N --stop-after-hours H]  the circuit runs of the locked plan, resumable
  status     [--config C] [--workers N]                       runs done / total and the time left
  analyze    [--config C]                                     results/real_main/analysis.md (PARTIAL while runs are missing)

--config defaults to configs/real_main.yaml; --workers to hardware.default_workers (4). --stop-after-hours H: no
new job starts after H hours; running jobs finish and are saved; rerun the same command to continue.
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
    p = argparse.ArgumentParser(prog="python -m src.real.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("selfcheck", "classical", "lock", "main", "status", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--config", default=DEFAULT_CONFIG)
        if name in ("classical", "main", "status"):
            s.add_argument("--workers", type=int, help="parallel worker processes (default: hardware.default_workers)")
        if name in ("classical", "main"):
            s.add_argument("--stop-after-hours", type=_hours, help="start no new job after this many hours")
    args = p.parse_args(argv)

    from ..power.config import workers_arg
    from .config import load_real_config
    cfg = load_real_config(args.config)
    if args.cmd == "selfcheck":
        from .selfcheck import run_real_selfcheck
        return 0 if run_real_selfcheck(cfg) else 1
    if args.cmd == "classical":
        from .classical import run_classical
        run_classical(cfg, workers_arg(args.workers, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "lock":
        from .locking import write_real_lock
        write_real_lock(cfg)
        return 0
    if args.cmd == "main":
        from .runner import run_main
        run_main(cfg, workers_arg(args.workers, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "status":
        from .runner import status
        status(cfg, workers_arg(args.workers, cfg))
        return 0
    if args.cmd == "analyze":
        from .analysis import analyze_real
        analyze_real(cfg)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
