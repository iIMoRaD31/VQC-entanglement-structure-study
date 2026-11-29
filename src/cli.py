"""Command-line entry point. Run from the study folder:  python -m src.cli <subcommand> [options]

  selfcheck       --config C          run the five self-checks (the VQC runners require them to pass)
  capability      --config C          Meyer-Wallach capability of all rungs + proposed ladder
  classical       --config C [--workers N --stop-after-hours H --tasks .. --seeds ..]
                                      LR / RBF-SVM / additive baselines with their full validation grids,
                                      additive ceilings, learning curve
  vqc-pilot       --config C [--workers N --stop-after-hours H]
                                      a VQC pilot (configs/pilot.yaml, or a confirmation config such as
                                      configs/pilot_b.yaml; its vqc_plan says which cells run)
  pilot-report    [--config pilot] [--main-config main]
                                      writes results/pilot/pilot_report.md
  confirm-report  --config C          writes results/<folder>/confirm_report.md for a confirmation pilot
                                      (its confirm section names the configs to compare with)
  lock            [--config main]     writes lock/predictions_locked.json for every block of the main run
                                      (from configs/main.yaml; once, before any main run)
  main-all        [--config main] [--workers N --stop-after-hours H]
                                      the whole main run: block 1 then block 2 (lock_configs order),
                                      resumable; relaunch the same command until every block is done
  main            --config C [--workers N --stop-after-hours H --tasks .. --rungs .. --seeds ..]
                                      one block only (configs/main.yaml or configs/main_int8.yaml)
  status          [--config main] [--workers N]
                                      per block: runs done / total, mean seconds per run, hours left
  analyze         [--config main]     the joint analysis of every block (one confirmatory set) into
                                      results/analysis/; while a block is incomplete only a PARTIAL table
  grid-check      [--config pilot] [--workers N --stop-after-hours H]
                                      read-only diagnostic of the classical grids (edge classes, refits on
                                      extended grids, verdicts); writes grid_check.md / tables/grid_check.csv

--workers defaults to hardware.default_workers in the config (4 on this laptop) for classical,
vqc-pilot, main and grid-check. --stop-after-hours H: no new job starts after H hours; running jobs finish and
are saved, then the command exits normally. Rerun the same command to continue (finished jobs are
skipped).
"""
from __future__ import annotations

import argparse
import sys

PILOT, MAIN = "configs/pilot.yaml", "configs/main.yaml"


def _cfg(path: str, stage: str | None = None) -> dict:
    from .common import load_config
    cfg = load_config(path)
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


def _runner_options(s) -> None:
    s.add_argument("--workers", type=int, help="parallel worker processes (default: hardware.default_workers)")
    s.add_argument("--stop-after-hours", type=_hours, help="start no new job after this many hours")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck"); s.add_argument("--config", required=True)
    s = sub.add_parser("capability"); s.add_argument("--config", required=True)
    s = sub.add_parser("classical"); s.add_argument("--config", required=True); _runner_options(s)
    s.add_argument("--tasks", nargs="+"); s.add_argument("--seeds", nargs="+", type=int)
    s = sub.add_parser("vqc-pilot"); s.add_argument("--config", default=PILOT); _runner_options(s)
    s = sub.add_parser("pilot-report"); s.add_argument("--config", default=PILOT); s.add_argument("--main-config", default=MAIN)
    s = sub.add_parser("confirm-report"); s.add_argument("--config", required=True)
    s = sub.add_parser("lock"); s.add_argument("--config", default=MAIN)
    s = sub.add_parser("main-all"); s.add_argument("--config", default=MAIN); _runner_options(s)
    s = sub.add_parser("status"); s.add_argument("--config", default=MAIN)
    s.add_argument("--workers", type=int, help="workers assumed for the estimate (default: hardware.default_workers)")
    s = sub.add_parser("main"); s.add_argument("--config", default=MAIN); _runner_options(s)
    s.add_argument("--tasks", nargs="+"); s.add_argument("--rungs", nargs="+", type=int); s.add_argument("--seeds", nargs="+", type=int)
    s = sub.add_parser("analyze"); s.add_argument("--config", default=MAIN)
    s = sub.add_parser("grid-check"); s.add_argument("--config", default=PILOT); _runner_options(s)
    args = p.parse_args(argv)

    if args.cmd == "selfcheck":
        from .selfchecks import run_selfchecks
        return 0 if run_selfchecks(_cfg(args.config)) else 1

    if args.cmd == "capability":
        from .capability import run_capability
        from .circuits import build_ladder
        cfg = _cfg(args.config)
        run_capability(cfg, build_ladder(cfg))
        return 0

    if args.cmd == "classical":
        from .classical import run_classical
        from .common import check_pilot_seeds_disjoint
        cfg = _cfg(args.config)
        if cfg["stage"] == "main":
            check_pilot_seeds_disjoint(cfg)
        run_classical(cfg, workers=_workers(args, cfg), tasks=args.tasks, seeds=args.seeds,
                      stop_after_hours=args.stop_after_hours)
        return 0

    if args.cmd == "vqc-pilot":
        from .circuits import build_ladder
        from .selfchecks import require_selfcheck
        from .vqc import pilot_jobs, run_jobs
        cfg = _cfg(args.config, "pilot")
        require_selfcheck(cfg)
        run_jobs(cfg, pilot_jobs(cfg, build_ladder(cfg)), _workers(args, cfg), stop_after_hours=args.stop_after_hours)
        return 0

    if args.cmd == "pilot-report":
        from .analysis import pilot_report
        pilot_report(_cfg(args.config, "pilot"), args.main_config)
        return 0

    if args.cmd == "confirm-report":
        from .analysis import confirm_report
        confirm_report(_cfg(args.config, "pilot"))
        return 0

    if args.cmd == "lock":
        from .lock import write_lock
        write_lock(_cfg(args.config, "main"))
        return 0

    if args.cmd == "main-all":
        from .mainrun import main_all
        cfg = _cfg(args.config, "main")
        return main_all(cfg, _workers(args, cfg), stop_after_hours=args.stop_after_hours)

    if args.cmd == "status":
        from .mainrun import status
        cfg = _cfg(args.config, "main")
        status(cfg, _workers(args, cfg))
        return 0

    if args.cmd == "main":
        from .circuits import build_ladder
        from .mainrun import prepare_block
        from .vqc import main_jobs, run_jobs
        cfg = _cfg(args.config, "main")
        prepare_block(cfg)
        run_jobs(cfg, main_jobs(cfg, build_ladder(cfg), args.tasks, args.rungs, args.seeds), _workers(args, cfg),
                 stop_after_hours=args.stop_after_hours)
        return 0

    if args.cmd == "analyze":
        from .analysis import analyze_all
        analyze_all(_cfg(args.config, "main"))
        return 0

    if args.cmd == "grid-check":
        from .gridcheck import run_grid_check
        cfg = _cfg(args.config)
        if "grid_check" not in cfg:
            raise SystemExit(f"{args.config} has no grid_check section")
        run_grid_check(cfg, _workers(args, cfg), stop_after_hours=args.stop_after_hours)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
