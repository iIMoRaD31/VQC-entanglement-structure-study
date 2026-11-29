# Entanglement and interaction structure in variational quantum classifiers

This project asks how much entanglement a variational quantum classifier needs, and whether the answer follows
from the interaction structure of the classification task. It starts from synthetic tasks on eight features whose
interaction order and placement are set by construction. On these tasks it measures which entangling layout a
small circuit needs and where its entangling gates should go. A classical detector reads the interaction structure
from the training data and places the gates. A separate study calibrates that detector: how often it recovers the
true structure, and how often it reports structure where there is none. The same design is then applied to nine
real text-classification tasks, whose sentence embeddings are reduced to eight features, one per qubit. An
extension tests the design on synthetic tasks whose interactions lie outside the circuit's native function class,
with a diagnostic of the starting values of the circuit's rotation parameters. Every experiment was pre-registered:
its predictions and reading rules were locked before any circuit was trained, so the analysis files report the
checks that failed next to the ones that passed.

Author: Morad Litime. Supervisor: Lamiae Bouanane, PhD.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Main study: data and tasks (`data.py`), circuits (Qiskit, `circuits.py`), the PyTorch statevector simulator (`simulator.py`), capability, classical baselines, training (`vqc.py`), lock, analysis, CLI (`cli.py`) |
| `src/structure/` | Structure study: interaction placement, the structure detector, topology lists, its CLI |
| `src/power/` | Detector calibration: the power sweep and the frequency headroom check |
| `src/real/` | Nine real text-classification tasks on 8 qubits |
| `src/outclass/` | Out-of-class study (interactions outside the circuit's function class) and its initialisation scan |
| `configs/` | One YAML file per experiment; every number the code uses lives here |
| `lock/` | Lock files written before each experiment's runs (predictions, reading rules, frozen inputs) |
| `results/pilot`, `pilot_b`, `pilot_c`, `main`, `main_int8`, `analysis` | Main study: pilots, confirmation runs, the two main blocks, the joint analysis |
| `results/structure_pilot`, `structure_main` | Structure study |
| `results/power` | Power sweep and frequency check |
| `results/real_classical`, `real_main` | Real tasks: classical step and circuit runs |
| `results/outclass_main`, `outclass_initscan` | Out-of-class study and initialisation scan |
| `data/real/` | Inputs of the real tasks: 768-d sentence embeddings, row and split files (see `data/real/README.md`) |
| `data_real/features/` | The derived 8-feature angles of every real (task, seed) (see `data_real/README.md`) |
| `docs/` | Design notes per study: `main_study.md`, `structure_study.md`, `power_and_real.md`, `outclass.md`, `future_work.md` |
| `tests/` | Unit tests (`python -m pytest -q`) |
| `poster/` | Poster sources and figures |
| `CLAUDE.md`, `PILOT_REVIEW.md` | Working notes and decision log; pilot review |
| Git tags | None of this folder's lock tags exist yet; see "Locking protocol" |

## Setup

Use Python 3.10 (the results were produced with 3.10.12). Everything runs on a CPU. Run every command from this
folder (the repository root).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

`requirements.txt` pins the versions that produced the results. Training uses a PyTorch statevector simulator
(`src/simulator.py`). The selfcheck of every study that trains circuits compares it with Qiskit's exact
`Statevector` on random circuits and parameters before any run is allowed. No network access is needed: the sentence embeddings are stored in `data/real/`.

## Commands by stage

Stages are listed in the order they were run. Long commands are resumable: press Ctrl+C, then run the same command
again. They take `--workers N` (default 4) and `--stop-after-hours H`.

### 1. Synthetic main study (`src.cli`)

```bash
# first pilot -> results/pilot/pilot_report.md
python -m src.cli selfcheck      --config configs/pilot.yaml
python -m src.cli classical      --config configs/pilot.yaml --workers 4
python -m src.cli capability     --config configs/pilot.yaml
python -m src.cli vqc-pilot      --config configs/pilot.yaml --workers 4
python -m src.cli pilot-report   --config configs/pilot.yaml
# confirmation runs -> results/pilot_b/confirm_report.md, results/pilot_c/confirm_report.md
python -m src.cli selfcheck      --config configs/pilot_b.yaml
python -m src.cli selfcheck      --config configs/pilot_c.yaml
python -m src.cli vqc-pilot      --config configs/pilot_b.yaml --workers 4
python -m src.cli confirm-report --config configs/pilot_b.yaml
python -m src.cli vqc-pilot      --config configs/pilot_c.yaml --workers 4
python -m src.cli confirm-report --config configs/pilot_c.yaml
# grid check of the classical grids -> results/pilot/grid_check.md
python -m src.cli grid-check     --config configs/pilot.yaml --workers 4
# main run, two blocks under one lock -> results/analysis/analysis.md
python -m src.cli selfcheck      --config configs/main.yaml
python -m src.cli selfcheck      --config configs/main_int8.yaml
python -m src.cli capability     --config configs/main.yaml
python -m src.cli classical      --config configs/main.yaml      --workers 4
python -m src.cli classical      --config configs/main_int8.yaml --workers 4
python -m src.cli lock           --config configs/main.yaml
python -m src.cli main-all       --workers 4
python -m src.cli status
python -m src.cli analyze
```

### 2. Structure study (`src.structure.cli`)

```bash
# pilot -> results/structure_pilot/pilot_report.md, detector_check.md, approx_table.md
python -m src.structure.cli structure-selfcheck --config configs/structure_pilot.yaml --workers 4
python -m src.structure.cli detector-check --workers 4
python -m src.structure.cli approx-table --workers 4
python -m src.structure.cli structure-pilot --workers 4
python -m src.structure.cli structure-pilot-report
# main -> results/structure_main/analysis/analysis.md
python -m src.structure.cli structure-selfcheck --config configs/structure_main.yaml --workers 4
python -m src.structure.cli structure-lock
python -m src.structure.cli structure-main --workers 4
python -m src.structure.cli structure-status
python -m src.structure.cli analyze-structure
```

`structure-repair` (`configs/structure_repair.yaml`) is an optional robustness block. It was not run.

### 3. Detector calibration: power sweep and frequency check (`src.power.cli`)

```bash
# -> results/power/analysis.md
python -m src.power.cli selfcheck
python -m src.power.cli lock
python -m src.power.cli sweep --workers 4
python -m src.power.cli freq-check --workers 4
python -m src.power.cli analyze
```

### 4. Real tasks (`src.real.cli`)

```bash
# -> results/real_classical/summary.md (classical step), results/real_main/analysis.md
python -m src.real.cli selfcheck
python -m src.real.cli classical --workers 4
python -m src.real.cli lock
python -m src.real.cli main --workers 4
python -m src.real.cli status
python -m src.real.cli analyze
```

### 5. Out-of-class study and initialisation scan (`src.outclass.cli`)

```bash
# out-of-class study -> results/outclass_main/analysis.md
python -m src.outclass.cli selfcheck
python -m src.outclass.cli lock --workers 4
python -m src.outclass.cli main --workers 4
python -m src.outclass.cli status
python -m src.outclass.cli analyze
# initialisation scan -> results/outclass_initscan/analysis.md
python -m src.outclass.cli initscan-selfcheck
python -m src.outclass.cli initscan-lock
python -m src.outclass.cli initscan --workers 4
python -m src.outclass.cli initscan-status
python -m src.outclass.cli initscan-analyze
```

`python -m src.outclass.cli repair` (`configs/outclass_repair.yaml`) is a prepared robustness block. It was not run:
the initialisation scan covers the tasks it would have selected.

## Locking protocol

1. **Selfcheck:** each experiment first runs its selfcheck, which is tied to the current code and config.
2. **Commit:** the code is committed.
3. **Lock:** the lock command writes the predictions or reading rules, the frozen inputs and the config hash to
   `lock/`. The intention was to commit each lock and mark it with a git tag.
4. **Run:** every runner refuses to start unless the lock exists and the config still hashes to the locked value.
   Runs are resumable.
5. **Analyze:** the analysis evaluates the locked statements first, word for word, then the descriptive results.

The code itself never reads git; the locks are enforced through config hashes. The tags printed by the lock
commands are `synthetic-lock-v1`, `structure-lock-v1`, `power-lock-v1`, `real-lock-v1`, `outclass-lock-v1` and
`outclass-initscan-v1`. None of them exists: this folder was not under version control when the locks were
written. The time each lock was written is recorded in its file (`created_utc`).

## Reproducing the analyses without re-running

These commands read only the lock files and the stored results. They retrain nothing, and they rewrite the
analysis files, tables and figures in place:

| Command | Writes |
|---|---|
| `python -m src.cli analyze` | `results/analysis/` |
| `python -m src.structure.cli analyze-structure` | `results/structure_main/analysis/` |
| `python -m src.power.cli analyze` | `results/power/` |
| `python -m src.real.cli analyze` | `results/real_main/` |
| `python -m src.outclass.cli analyze` | `results/outclass_main/` |
| `python -m src.outclass.cli initscan-analyze` | `results/outclass_initscan/` |
| `python -m src.cli pilot-report --config configs/pilot.yaml` | `results/pilot/pilot_report.md` |
| `python -m src.cli confirm-report --config configs/pilot_b.yaml` (and `pilot_c`) | `results/pilot_b/`, `results/pilot_c/` |
| `python -m src.structure.cli structure-pilot-report` | `results/structure_pilot/` |

The status and run commands also require a selfcheck that matches the current code. For the power sweep, the real
tasks and the out-of-class main block, the code changed after their runs, so run their `selfcheck` first:

- a fix of one report table in `src/power/analysis.py`;
- the data fallback in `src/real/sources.py`;
- the added initialisation-scan modules in `src/outclass/`.

## Analysis files

| File | What it covers |
|---|---|
| `results/pilot/pilot_report.md` | First pilot of the main study: selfchecks, classical baselines, capability ladder, pilot runs |
| `results/pilot/grid_check.md` | Diagnostic of the classical hyperparameter grids before the main lock |
| `results/pilot_b/confirm_report.md` | Confirmation run of the training recipe on the pilot seeds |
| `results/pilot_c/confirm_report.md` | Confirmation run of the 8-feature product task with three initialisations |
| `results/analysis/analysis.md` | Main study: the locked hypotheses on required entangling layout versus interaction order, both blocks |
| `results/structure_pilot/pilot_report.md` | Structure study pilot: placement tasks, topologies, trainability |
| `results/structure_pilot/detector_check.md` | Detector recovery on the structure tasks and the detector benchmark |
| `results/structure_pilot/approx_table.md` | How well native models approximate arbitrary decision boundaries |
| `results/structure_main/analysis/analysis.md` | Structure study: the locked predictions on placement, excess entanglement, detection and the detected layout |
| `results/power/analysis.md` | Detector power and false positives by sample size, label noise and interaction share; the frequency headroom check |
| `results/real_classical/summary.md` | Real tasks: classical models, detector output and explained variance per task |
| `results/real_main/analysis.md` | Real tasks: the locked predictions on the detected layout, accuracy per topology, detection power per task |
| `results/outclass_main/analysis.md` | Out-of-class tasks: the locked predictions on the detected layout against no entanglement, a mismatched layout and the classical ceiling |
| `results/outclass_initscan/analysis.md` | Initialisation scan: the locked reading rules on small, medium and wide starting values |

## Notes

- **Hardware:** a laptop with an Intel i7-6500U (2 cores, 4 threads), 4 worker processes.
- **Recorded run times:** every run line stores its own duration (`job_s`). Summed over runs, executed 4 at a time:

  | Experiment | Runs | Sum of recorded run times |
  |---|---|---|
  | main study, block 1 | 400 runs | 29.4 h |
  | main study, block 2 | 50 runs | 12.1 h |
  | structure study (main) | 213 runs | 16.6 h |
  | power sweep | 672 detections | 2.1 h |
  | real tasks (main) | 113 runs | 6.4 h |
  | out-of-class study (main) | 75 runs | 4.8 h |
  | initialisation scan | 135 trainings | 8.5 h |

  The per-job log of the real-task classical step is `results/real_classical/classical.log`.
- **Failed checks:** pre-registered checks that failed are reported in the analysis files with the same detail as
  those that passed.
