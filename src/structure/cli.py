"""Entry point of the structure study. Run from the study folder:  python -m src.structure.cli <subcommand>

  structure-selfcheck    --config C [--workers N]     the four checks (required before any VQC run)
  detector-check         [--config pilot] [--workers N --stop-after-hours H]
                                                      detector + order profile on the 12 tasks (pilot and main
                                                      seeds) and on the main study's tasks (read only)
  approx-table           [--config pilot] [--workers N --stop-after-hours H]
                                                      approximation of arbitrary boundaries by native models
  structure-pilot        [--config pilot] [--workers N --stop-after-hours H]
                                                      capability, classical references, pilot VQC runs
  structure-pilot-report [--config pilot]             results/structure_pilot/pilot_report.md
  structure-lock         [--config main]              lock/structure_lock.json (once, before any main run)
  structure-main         [--config main] [--workers N --stop-after-hours H]
  structure-repair       [--config repair] [--part NAME] [--workers N --stop-after-hours H]
                                                      (optional, exploratory; --part runs one vqc part)
  structure-status       [--config main] [--part NAME] [--workers N]
  analyze-structure      [--config main]              results/structure_main/analysis.md (PARTIAL while runs are missing)

--workers defaults to hardware.default_workers (4). --stop-after-hours H: no new job starts after H hours;
running jobs finish and are saved; rerun the same command to continue (finished jobs are skipped).
"""
from __future__ import annotations

import argparse
import sys

PILOT, MAIN, REPAIR = "configs/structure_pilot.yaml", "configs/structure_main.yaml", "configs/structure_repair.yaml"


def _cfg(path: str, stage: str | None = None) -> dict:
    from .config import load_structure_config
    cfg = load_structure_config(path)
    if stage and cfg["stage"] != stage:
        raise SystemExit(f"{path} is a {cfg['stage']} config; this subcommand needs a {stage} config")
    return cfg


def _hours(value: str) -> float:
    h = float(value)
    if not h > 0:
        raise argparse.ArgumentTypeError("--stop-after-hours must be a positive number of hours")
    return h


def _workers(args, cfg: dict) -> int:
    w = args.workers if args.workers is not None else int(cfg["hardware"]["default_workers"])
    if w < 1:
        raise SystemExit("--workers must be at least 1")
    return w


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.structure.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    defaults = {"structure-selfcheck": None, "detector-check": PILOT, "approx-table": PILOT, "structure-pilot": PILOT,
                "structure-pilot-report": PILOT, "structure-lock": MAIN, "structure-main": MAIN, "structure-repair": REPAIR,
                "structure-status": MAIN, "analyze-structure": MAIN}
    for name, default in defaults.items():
        s = sub.add_parser(name)
        if default is None:
            s.add_argument("--config", required=True)
        else:
            s.add_argument("--config", default=default)
        if name not in ("structure-pilot-report", "structure-lock", "analyze-structure"):
            s.add_argument("--workers", type=int, help="parallel worker processes (default: hardware.default_workers)")
        if name in ("detector-check", "approx-table", "structure-pilot", "structure-main", "structure-repair"):
            s.add_argument("--stop-after-hours", type=_hours, help="start no new job after this many hours")
        if name in ("structure-repair", "structure-status"):
            s.add_argument("--part", help="repair block only: run or report one vqc part (default: every part)")
    args = p.parse_args(argv)

    if args.cmd == "structure-selfcheck":
        from .selfcheck import run_structure_selfcheck
        cfg = _cfg(args.config)
        return 0 if run_structure_selfcheck(cfg, _workers(args, cfg)) else 1
    if args.cmd == "detector-check":
        from .detector import run_detector_check
        cfg = _cfg(args.config)
        run_detector_check(cfg, _workers(args, cfg), args.stop_after_hours)
        return 0
    if args.cmd == "approx-table":
        from .approx import run_approx_table
        cfg = _cfg(args.config)
        run_approx_table(cfg, _workers(args, cfg), args.stop_after_hours)
        return 0
    if args.cmd in ("structure-pilot", "structure-main", "structure-repair"):
        from .runner import run_stage
        cfg = _cfg(args.config, args.cmd.split("-")[1])
        run_stage(cfg, _workers(args, cfg), args.stop_after_hours, getattr(args, "part", None))
        return 0
    if args.cmd == "structure-pilot-report":
        from .report import pilot_report
        pilot_report(_cfg(args.config, "pilot"))
        return 0
    if args.cmd == "structure-lock":
        from .locking import write_structure_lock
        write_structure_lock(_cfg(args.config, "main"))
        return 0
    if args.cmd == "structure-status":
        from .runner import status
        cfg = _cfg(args.config)
        status(cfg, _workers(args, cfg), args.part)
        return 0
    if args.cmd == "analyze-structure":
        from .report import analyze_structure
        analyze_structure(_cfg(args.config, "main"))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
