# Synthetic interaction-order study

Does the entangling capability a variational quantum classifier needs track a task's interaction
order? Design, rules, hypotheses and the decisions of each checkpoint: `CLAUDE.md`. The first
pilot's review: `PILOT_REVIEW.md`. This folder is self-contained.

The main run is **one confirmatory set in two blocks**, under one prediction lock. H1-H3 cover both
blocks.

| block | config | tasks | recipe | runs |
|---|---|---|---|---|
| block1 | `configs/main.yaml` | int_1..int_7, add_curved | patience 30, at most 200 epochs, 1 initialization | 400 |
| block2 | `configs/main_int8.yaml` | int_8 | patience 30, at most 400 epochs, 3 initializations | 50 |

Both blocks share ladder [0..9], seeds 0-4, sizes 3000 / 500 / 1000 and margin quantile 0.10.

- **H1:** the required rung equals r-1 for int_1..int_8 (int_1: rung 0; int_8: rung 7), and rung 0
  for add_curved.
- **H2:** Spearman(required rung, r) >= 0.9 over int_1..int_8.
- **H3:** unchanged, on add_curved.
- **Not-learned tasks:** handled as before.

## How the recipe was chosen

**The rule.** The recipe is chosen per task and fixed before the lock: it must be strong enough that
the predicted rung reaches the representable optimum on the pilot seeds.

**The evidence.**
- **Recipe A** reached 99.9-100% at the predicted rung in 18 of 18 pilot_b runs. These covered int_1
  at rung 0 and int_3..int_7 at rung r-1.
- **int_2** was not rerun with recipe A. At rung 1 it reached 100% in all 3 runs of the first pilot,
  which used the weaker first recipe.
- **int_8** needed 3 initializations. With them (pilot_c), every seed reached 94.4-95.7% at rung 7 and
  92.1-96.2% at rung 8.

**Limitation, stated plainly.** The recipe was tuned on the pilot seeds until the predicted rung
succeeded. The same recipe applies to every rung of a task, and no rung below the predicted one can
exceed the additive ceiling (up to sampling noise), so the tuning cannot favour the prediction. The
rungs above the prediction were not tuned for. A recipe that suited them better could lift them
above the predicted rung only where the predicted rung is below 100% (int_8), and that would move
the required rung up, not down.

**Initializations.** A seed fixes the data draw. The 3 starting parameter sets are derived
deterministically from the seed (seed + j x 1000), so initialization 0 equals the
single-initialization run. The kept initialization is chosen by validation loss only.

## Scope and limits

- **A positive control, not a general test.** The tasks are circuit-matched: a product of r cosines
  is what a CNOT chain over r qubits computes from RY-encoded features. The study checks whether the
  required rung reads off a known interaction order. It is not a test on arbitrary decision
  boundaries.
- **One encoding frequency.** With a single RY encoding, each feature enters only at frequency <= 1
  (through cos x_i and sin x_i). Functions such as x^2 are outside the model class for every
  topology.
- **Simulation only.** The results describe ideal, noiseless circuits: one template (L = 2, the same
  CNOT list in both layers) and one ladder.
- **Recipe tuning.** The recipe was tuned on pilot seeds (see above).
- **Classical grids.** The RBF-SVM C grid was extended to 1e5 after the grid check. Each SVM fit has a
  120 s limit, and timed-out fits are excluded from the selection and listed in the lock. In the grid
  check, every timeout was an int_8 fit at C = 1e4 or 1e5.
- **Future work** is in `docs/future_work.md`: random multilinear tasks, non-native tasks, and a
  classical estimator of interaction order.

## Files

| Path | Content |
|---|---|
| `configs/pilot.yaml` | first pilot (seeds 100-102, short VQC plan, learning curve); finished |
| `configs/pilot_b.yaml` | confirmation pilot B: recipe A (patience 30, max 200 epochs), 1 initialization, 14 cells x 3 seeds |
| `configs/pilot_c.yaml` | confirmation pilot C: int_8 rungs 6-8, patience 30, max 400 epochs, 3 initializations per run |
| `configs/main.yaml` | block1 (recipe A, final); holds `lock_text`, writes the lock; frozen once the lock exists |
| `configs/main_int8.yaml` | block2: int_8 (3 initializations, at most 400 epochs, final); frozen once the lock exists |
| `src/common.py` | paths (all relative to this folder), config loading, hashes, JSON helpers |
| `src/data.py` | weight vector, score designs (`DESIGNS`), tau and margin, data splits |
| `src/circuits.py` | the ladder and its assertions, the Qiskit circuit, exact `<Z_i>` |
| `src/simulator.py` | differentiable torch statevector simulator (complex128) |
| `src/capability.py` | Meyer-Wallach capability per rung, proposed ladder |
| `src/classical.py` | LR, RBF-SVM, additive spline model, validation grids and edge classification, additive ceiling, learning curve |
| `src/vqc.py` | training recipe (with `n_inits`), pilot / confirmation / main job plans, resumable parallel runner with a time limit |
| `src/selfchecks.py` | the five self-checks (required by the VQC runners) |
| `src/gridcheck.py` | read-only grid-check diagnostic: edge classes, refits on extended grids with a per-fit time limit, verdicts |
| `src/lock.py` | writes and checks `lock/predictions_locked.json` for every block (+ the classical grid tables) |
| `src/mainrun.py` | `main-all` (every block in turn, one time limit) and `status` |
| `src/analysis.py` | pilot report, confirmation report, the joint main analysis (H1-H3 over both blocks) |
| `src/cli.py` | the single entry point (`python -m src.cli <subcommand>`) |
| `tests/` | fast unit tests (`python -m pytest -q tests`) |
| `results/pilot/`, `results/pilot_b/`, `results/pilot_c/`, `results/main/`, `results/main_int8/` | outputs (committed): JSON lines per finished job, tables, reports |
| `results/analysis/` | the joint analysis of both blocks (`analysis.md`, `tables/`, `figures/`) |
| `docs/future_work.md` | planned follow-ups (not part of this study) |
| `configs/power_sweep.yaml`, `src/power/` | power study: detector power sweep and frequency headroom check (`python -m src.power.cli`; `docs/power_and_real.md`) |
| `configs/real_main.yaml`, `src/real/`, `data_real/` | the earlier real tasks on 8 qubits (`python -m src.real.cli`; `docs/power_and_real.md`) |
| `configs/outclass_main.yaml`, `configs/outclass_repair.yaml`, `src/outclass/` | out-of-class study: the frozen design on tasks whose interactions are not frequency-1 products (`python -m src.outclass.cli`; `docs/outclass.md`) |
| `configs/outclass_initscan.yaml`, `src/outclass/initscan*.py` | out-of-class initialisation scan: small, medium and wide starts of the rotation parameters on freq2_pair, nonmono_pair and raw_pair (`python -m src.outclass.cli initscan-*`; `docs/outclass.md`) |
| `lock/` | the prediction lock (both blocks), the weight vector and the classical grid tables of every main seed |

## Setup

From this folder, with a Python 3 environment that has `requirements.txt` installed activated first
(a bare system `python` may be Python 2 or lack these packages):

```bash
python -m pip install -r requirements.txt   # only if the environment lacks these packages
python -m pytest -q tests
```

## First pilot (finished)

```bash
python -m src.cli selfcheck    --config configs/pilot.yaml
python -m src.cli classical    --config configs/pilot.yaml --workers 4
python -m src.cli capability   --config configs/pilot.yaml
python -m src.cli vqc-pilot    --config configs/pilot.yaml --workers 4
python -m src.cli pilot-report --config configs/pilot.yaml
```

Output: `results/pilot/` (`selfcheck.json`, `reference.json`, `weights.json`, `classical.jsonl`,
`classical_grid.jsonl`, `ceiling.jsonl`, `learning_curve.jsonl`, `capability.json/.csv`,
`runs.jsonl`, `pilot_report.md`, `tables/classical_grid_val.csv`, `tables/classical_grid_edges.csv`).
Rerunning `classical` on the pilot config only adds the validation grids (existing lines are kept).

## Confirmation runs (finished)

```bash
python -m src.cli selfcheck      --config configs/pilot_b.yaml
python -m src.cli selfcheck      --config configs/pilot_c.yaml
python -m src.cli vqc-pilot      --config configs/pilot_b.yaml --workers 4   # the 15 new runs; the 27 earlier ones are skipped
python -m src.cli confirm-report --config configs/pilot_b.yaml
python -m src.cli vqc-pilot      --config configs/pilot_c.yaml --workers 4   # int_8 rungs 6-8, 9 runs x 3 initializations
python -m src.cli confirm-report --config configs/pilot_c.yaml
```

Output goes to `results/pilot_b/` and `results/pilot_c/`. Each folder holds `selfcheck.json`,
`reference.json`, `runs.jsonl` and `confirm_report.md`. Each report contains:

- per cell, both recipes side by side;
- the locked rule on the available cells (an illustration only);
- for pilot C, every initialization: validation loss and accuracy, escape epoch, best epoch, epochs
  run, and whether it hit max_epochs;
- the projected main run by cell class for both blocks.

The folders are separate, and `runs.jsonl` refuses runs made with another recipe.

## Grid check (read-only diagnostic of the classical grids)

```bash
python -m src.cli grid-check --config configs/pilot.yaml --workers 4   # add --stop-after-hours H if needed
```

The command reads the pilot seeds' validation grids (`results/pilot/classical_grid.jsonl`, the same
data as `tables/classical_grid_val.csv`) and the selections in `classical.jsonl`. If the grids are
missing, it prints the `classical` command that produces them.

1. **Edge classes.** For each task, seed and model, it marks the selected value on each axis as
   interior, a tie-driven edge or a true edge.
2. **Refits.** It refits every (task, model) that has a true edge on the extended grid
   (`grid_check.extend` in `configs/pilot.yaml`). Only the new points are fitted. Each SVM fit has a
   time limit (`grid_check.svm_fit_timeout_s`).
3. **Report.** It compares validation and test accuracy and both gaps, gives a verdict per
   (task, model) ("no action" or "extend"), proposes grids, and states whether H3's classical inputs
   would change. Every threshold is in `grid_check`.

It writes only `results/pilot/grid_check_fits.jsonl` (resumable, one line per extra fit),
`results/pilot/tables/grid_check.csv` and `results/pilot/grid_check.md`. It changes no grid, config,
lock, classical result, `runs.jsonl` or VQC result. A grid change, if any, goes into
`configs/main.yaml` before the lock.

## Main run

Run these in order, from this folder, with the environment active:

```bash
python -m src.cli selfcheck  --config configs/main.yaml
python -m src.cli selfcheck  --config configs/main_int8.yaml
python -m src.cli capability --config configs/main.yaml
python -m src.cli classical  --config configs/main.yaml      --workers 4
python -m src.cli classical  --config configs/main_int8.yaml --workers 4
python -m src.cli lock       --config configs/main.yaml
# then commit and tag (git add / commit / tag synthetic-lock-v1), before any main run
python -m src.cli main-all   --workers 4 --stop-after-hours 9          # relaunch every night until done
python -m src.cli status
python -m src.cli analyze
```

- **`lock`** refuses if:
  - any block is `recipe_pending`;
  - a block lacks a passing selfcheck for the current code and config;
  - classical results, ceilings or validation grids are missing;
  - main runs already exist.

  It writes `lock/predictions_locked.json`, which holds:
  - both config hashes;
  - the ladder with measured capability, and the weight vector;
  - the recipes and the grids of each block;
  - the tolerance rule and the predictions;
  - the classical gaps and selections of every main (task, seed);
  - the timed-out SVM fits per (task, seed);
  - the recorded text (`lock_text`);
  - the SHA-256 of `lock/classical_grid_val.csv` and `lock/classical_grid_edges.csv`.
- **`main-all`** runs block1, then block2. Before the first run it checks every block: final recipe,
  passing selfcheck, lock hash, ladder.
  - It is resumable: one JSON line per finished run in `results/<block>/runs.jsonl`; finished runs are skipped.
  - It runs in parallel: `--workers` defaults to 4, with one torch thread per worker. This laptop has 2
    physical cores, so 4 workers use hyperthreads.
  - `--stop-after-hours H` covers both blocks together: no new run starts after H hours, running runs
    finish and are saved, and the command exits normally. Relaunch the same command each night.
  - `main --config <block config>` runs one block only, with the same checks.
- **`status`** prints, per block, runs done / total, the mean seconds per run so far and the
  estimated hours left. It also says whether the lock matches every config.
- **`analyze`** writes the joint analysis to `results/analysis/`:
  - **Locked checks:** H1 over every learned task (not-learned tasks listed separately), H2 over the
    learned int_r tasks, and H3.
  - **Exploratory:** H1 and H2 without int_8, best-of-seeds, the 1.0 / 2.0-point tolerances,
    correlations with the gaps, and the escaped initializations per int_8 cell.
  - **While any block is incomplete** it refuses confirmatory results and writes only a table
    labelled PARTIAL.
