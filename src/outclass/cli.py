"""Entry point of the out-of-class study. Run from the study folder:  python -m src.outclass.cli <subcommand>

  selfcheck  [--config C]                                     the eight checks (required before lock, main and repair)
  lock       [--config C] [--workers N --stop-after-hours H]  frozen detections, k = 1 references, HGB, capability;
                                                              then lock/outclass_lock.json (once; resumable until written)
  main       [--config C] [--workers N --stop-after-hours H]  SVM reference, then the circuit runs of the locked plan
  status     [--config C] [--workers N] [--tasks a,b]         runs done / total and the time left (main or repair config)
  analyze    [--config C]                                     results/outclass_main/analysis.md (PARTIAL while runs are missing)
  repair     [--config R] [--workers N --stop-after-hours H] [--tasks a,b]
                                                              robustness block (n_inits 3) on the tasks where O1 or O2
                                                              fails; prepared, run only when asked

Initialisation scan (configs/outclass_initscan.yaml; docs/outclass.md, "Initialisation scan"):
  initscan-selfcheck [--config S] [--workers N]                  the seven checks (required before the lock and the runs)
  initscan-lock      [--config S] [--workers N]                  lock/outclass_initscan_lock.json (once, before any training)
  initscan           [--config S] [--workers N --stop-after-hours H]  the 135 trainings, resumable
  initscan-status    [--config S] [--workers N]                  trainings done / total and the time left
  initscan-analyze   [--config S]                                results/outclass_initscan/analysis.md (PARTIAL while missing)

--config defaults to configs/outclass_main.yaml (repair: configs/outclass_repair.yaml); --workers to
hardware.default_workers (4). --stop-after-hours H: no new job starts after H hours; running jobs finish and are
saved; rerun the same command to continue. Every long command is resumable (Ctrl+C, then the same command).
"""
from __future__ import annotations

import argparse
import sys

from .config import DEFAULT_CONFIG, DEFAULT_REPAIR_CONFIG

INITSCAN = ("initscan-selfcheck", "initscan-lock", "initscan", "initscan-status", "initscan-analyze")
DEFAULT_INITSCAN_CONFIG = "configs/outclass_initscan.yaml"


def _hours(value: str) -> float:
    h = float(value)
    if not h > 0:
        raise argparse.ArgumentTypeError("--stop-after-hours must be a positive number of hours")
    return h


def _tasks(value: str) -> list:
    out = [t.strip() for t in value.split(",") if t.strip()]
    if not out:
        raise argparse.ArgumentTypeError("--tasks needs at least one task name")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.outclass.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("selfcheck", "lock", "main", "status", "analyze", "repair"):
        s = sub.add_parser(name)
        s.add_argument("--config", default=DEFAULT_REPAIR_CONFIG if name == "repair" else DEFAULT_CONFIG)
        if name in ("lock", "main", "status", "repair"):
            s.add_argument("--workers", type=int, help="parallel worker processes (default: hardware.default_workers)")
        if name in ("lock", "main", "repair"):
            s.add_argument("--stop-after-hours", type=_hours, help="start no new job after this many hours")
        if name in ("status", "repair"):
            s.add_argument("--tasks", type=_tasks, help="repair only: these tasks instead of the O1 / O2 rule")
    for name in INITSCAN:
        s = sub.add_parser(name)
        s.add_argument("--config", default=DEFAULT_INITSCAN_CONFIG)
        if name != "initscan-analyze":
            s.add_argument("--workers", type=int, help="parallel worker processes (default: hardware.default_workers)")
        if name == "initscan":
            s.add_argument("--stop-after-hours", type=_hours, help="start no new training after this many hours")
    args = p.parse_args(argv)
    if args.cmd in INITSCAN:
        return _initscan(args)

    from ..power.config import workers_arg
    from .config import load_outclass_config
    cfg = load_outclass_config(args.config)
    if args.cmd == "selfcheck":
        from .selfcheck import run_outclass_selfcheck
        return 0 if run_outclass_selfcheck(cfg) else 1
    if args.cmd == "lock":
        from .locking import write_outclass_lock
        write_outclass_lock(cfg, workers_arg(args.workers, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "main":
        from .runner import run_main
        run_main(cfg, workers_arg(args.workers, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "status":
        from .runner import status
        status(cfg, workers_arg(args.workers, cfg), args.tasks)
        return 0
    if args.cmd == "analyze":
        from .analysis import analyze_outclass
        analyze_outclass(cfg)
        return 0
    if args.cmd == "repair":
        from .runner import run_repair
        run_repair(cfg, workers_arg(args.workers, cfg), args.stop_after_hours, args.tasks)
        return 0
    return 2


def _initscan(args) -> int:
    from ..power.config import workers_arg
    from .initscan import load_initscan_config
    icfg = load_initscan_config(args.config)
    workers = workers_arg(getattr(args, "workers", None), icfg)
    if args.cmd == "initscan-selfcheck":
        from .initscan_selfcheck import run_initscan_selfcheck
        return 0 if run_initscan_selfcheck(icfg, workers) else 1
    if args.cmd == "initscan-lock":
        from .initscan_lock import write_initscan_lock
        write_initscan_lock(icfg, workers)
        return 0
    if args.cmd == "initscan":
        from .initscan import run_initscan
        run_initscan(icfg, workers, args.stop_after_hours)
        return 0
    if args.cmd == "initscan-status":
        from .initscan import status
        status(icfg, workers)
        return 0
    from .initscan_analysis import analyze_initscan
    analyze_initscan(icfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
