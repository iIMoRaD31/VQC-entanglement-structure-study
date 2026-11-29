# Structure study

Does the interaction **structure** of a task, meaning the order and placement of its interacting
features, decide which entangler topology a VQC needs? Can a classical analysis of the training data
design that topology?

This study is separate from the main study:

| What | Where |
|---|---|
| Configs | `configs/structure_pilot.yaml`, `configs/structure_main.yaml`, `configs/structure_repair.yaml` |
| Code | `src/structure/`; entry point `python -m src.structure.cli <subcommand>` |
| Tests | `tests/test_structure.py` |
| Results | `results/structure_pilot/`, `results/structure_main/`, `results/structure_repair/` |
| Lock and tag | `lock/structure_lock.json`, tag `structure-lock-v1` |

The study only reads main-study files: the main configs, their stored references, and the main
study's modules. It writes none of them. The main study's code hash covers `src/*.py` only, so this
subpackage does not invalidate the main run's selfcheck.

## Tasks

There are 12 tasks on 8 features, x_i ~ U[0, pi]. A task is a set of disjoint groups of interacting
features; every feature outside a group is additive.

    s = sqrt(0.5) A + sqrt(0.5) I
    A = sum_{i additive} a_i cos x_i / sqrt(sum a_i^2 / 2)
    I = sum_g Z_g / sqrt(#groups),   Z_g = 2^(|g|/2) prod_{i in g} cos x_i

- **Weights:** |a_i| ~ U[0.5, 1.5], with random signs.
- **Labels and margin:** the main study's machinery: the median threshold, a margin quantile of
  0.10, exactly balanced splits of 3000 / 500 / 1000.
- **Placement tasks:** pair_01, pair_67, pair_02, pair_05, each with one interacting pair.
- **Random tasks:** rand_1..rand_8, with signatures (2), (2,2), (2,2,2), (3), (3,2), (3,3),
  (3,2,2) and (3,2). The positions come from `structure.seed`.

## Topologies

Each topology is an explicit, ordered CNOT list, applied in both layers. Encoding, ansatz, readout,
head and recipe are the main study's.

| Label | CNOT list |
|---|---|
| none | empty |
| oracle | the path through each true group's sorted members |
| detected | the same construction on the detector's groups |
| mismatched | the oracle's CNOT count, on pairs never inside one true group |
| chain_same_count | the ladder rung with the oracle's count |
| ring | ladder rung 8 |
| complete | ladder rung 11 |

Identical lists within a (task, seed) are trained once, and the run records every label it stands
for.

## Detector

The full rule is in the docstring of `src/structure/detector.py`. In short, it is a forward search
over pairs and triples of native columns (cos x_i, sin x_i - 2/pi, and their products), scored by the
5-fold cross-validated log-loss of an L2 logistic regression (C = 1). A candidate is accepted when
its improvement exceeds max(0.003, 2 SE). The search stops at the first rejection or after 6 steps.
The detected groups are the connected components of the accepted candidates. The detector is never
retuned with any VQC result.

## Interpretations made in the code

Change these only with the user's approval.

- **Mismatched.** "Never joins two members of one group" is read strictly: no CNOT links two members
  of a group, and no chain of CNOTs does either (no connected component of the list holds two members
  of one group; `topologies.mismatched_forbid_indirect`). Pairs are oriented i < j, like the oracle's
  paths, and are kept in draw order.
- **Non-prefix.** A random task's interacting features are never exactly features 0..m-1, the main
  study's placement.
- **Different positions.** rand_8 shares no group with rand_5. In addition, no two tasks have
  identical groups (`structure.all_distinct`). That rule is my addition: without it, rand_1 could
  repeat a placement task.
- **Native columns are not standardized.** This applies to both the detector and the profile
  (`native.standardize: false`). The rule names raw native columns and centres sin x_i explicitly, so
  standardizing seemed not to be intended. With C = 1 and 2400 rows per fold, the penalty is small
  either way.
- **Solver.** Logistic fits use sklearn's `newton-cholesky` solver. It reaches the same convex
  optimum as `lbfgs` and is faster when there are many more rows than columns.
- **Order profile.** "Order 1" uses the 16 native columns. "Order <= k" adds every product over 2..k
  features. C is chosen on the validation split. HistGradientBoosting chooses its learning rate and
  max_leaf_nodes on the validation split.
- **Approximation table.**
  - C is chosen on an independent validation draw of 5000 points, so the 20,000 training points stay
    whole.
  - Labels are score > median, with no margin.
  - The boundary families' scales (`weight_sd`, `bias_sd`, `output_sd`) are my choices, made so that
    the tanh units work in their nonlinear range. They are in the config.
- **Tolerance and P4.**
  - "Within tolerance of Y" means mean(X) >= mean(Y) - tolerance (one-sided).
  - The tolerance is the task's: max(SD of the task's best topology, 0.5 points).
  - When labels tie for best, the first in label order wins. Labels that share a run tie by
    construction.
- **pair_01.** Its chain_same_count is the oracle list itself (rung 1 = (0,1)), so the two labels
  share one run. P1's chain condition therefore covers only pair_67, pair_02 and pair_05, as
  specified.
- **An empty detection.** Its detected list is empty, so it shares the `none` run.
- **P3 is fixed at lock time.** It depends only on the classical detections, which `detector-check`
  computes on the main seeds and the lock freezes. It is a pre-registered check of the detector, not a
  blind prediction.
- **Detector benchmark.** The benchmark has 16 structures, drawn from `selfcheck.benchmark_seed`
  with non-prefix positions. They use the tasks' label, margin and balance rules. For speed, tau and
  the margin are estimated on 500,000 reference points.
- **Detector store.** The store, `results/structure_pilot/detector_check.jsonl`, is shared. The pilot
  runner and the lock read the rows made with their own data, detector and profile hashes.
- **Repair initializations.** In the repair block, initialization 0 of every run equals the main run
  (init seed = seed + j x 1000).

## Decisions after the pilot (user, 2026-11-25)

- **One initialization per main run** (`train.n_inits: 1` in `configs/structure_main.yaml`). The
  repair block tests ring and complete with 3.
- **P3 and P4 are kept as specified, and the lock says what the detections already decide.** In the
  detector check the detection was exact in all 36 main cells (seeds 10-12), so detected shares
  oracle's run there.
  - The lock copies `lock_notes.decided_before_training` from the main config, with the cell count
    filled in.
  - It adds the counts it computes (`decided_before_training`): P3's outcome, and the cells and tasks
    where detected uses the oracle's list.
  - It refuses to lock if detected does not share the oracle's run in every cell, because the note
    says it does.
- **P1's limits raised from 1.0 to 2.0 points before the lock.** This covers both "mismatched" and
  "chain_same_count no more than X points above none" (`analysis.p1_max_gain_points`). The reason,
  from `lock_notes.p1_limits`, goes into the lock under `predictions.changed_before_lock`:
  - in the pilot, mismatched minus none on pair_67 reached +1.1 points on one seed from noise alone,
    while the oracle's gain over none was 18-23 points;
  - on the three chain tasks, chain_same_count (CNOT 0-1) never joins the interacting pair.

  `analyze-structure` prints both notes under the locked predictions.
- **Repair parts.** `configs/structure_repair.yaml` now has two parts:
  - `excess`: pair_67, rand_1, rand_4, rand_5 x ring and complete;
  - `oracle`: rand_6, rand_7 x oracle.

  Both use 3 initializations and seeds 10-12. `structure-repair --part oracle` reruns only the oracle
  cells, for use if the oracle looks bimodal in the main run.
- **Benchmark fix before the lock.** The detector benchmark first ran 14 structures, because rand_5 and
  rand_8 share the signature (3,2) and got the same names. Draws are now numbered per signature: 16
  structures, of which 16 were exact on the rerun.

## Commands (pilot stage)

```bash
python -m pytest -q tests/test_structure.py
python -m src.structure.cli structure-selfcheck --config configs/structure_pilot.yaml --workers 4
python -m src.structure.cli detector-check --workers 4
python -m src.structure.cli approx-table --workers 4
python -m src.structure.cli structure-pilot --workers 4
python -m src.structure.cli structure-pilot-report
```

## Commands (lock and main run)

```bash
python -m src.structure.cli structure-selfcheck --config configs/structure_main.yaml --workers 4
python -m src.structure.cli structure-lock          # then the git commands it prints
python -m src.structure.cli structure-main --workers 4 --stop-after-hours 9   # repeat until done
python -m src.structure.cli structure-status
python -m src.structure.cli analyze-structure
```

Every long command takes `--stop-after-hours H` and is resumable. The repair block runs only when
asked, after the main run:

```bash
python -m src.structure.cli structure-selfcheck --config configs/structure_repair.yaml --workers 4
python -m src.structure.cli structure-repair --part oracle --workers 4    # or --part excess; no --part: both
python -m src.structure.cli structure-status --config configs/structure_repair.yaml
```
