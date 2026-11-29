# CLAUDE.md: synthetic interaction-order study

Scope: this folder only. It is self-contained and committable on its own: nothing in it imports
from, reads from or points to files outside it. When this file and a chat message disagree, the
chat message wins; say so and update this file.

## Question and hypothesis

Does the entangling capability a variational quantum classifier (VQC) needs track the interaction
structure of the task? Synthetic 8-dimensional tasks (angles in [0, pi], as if after PCA) are
perfectly separable, use all 8 features, and have a known interaction order r. The same VQC is
trained on a ladder of nested entangler topologies; per task, the required rung is the
lowest-capability rung still within tolerance of the best. **Hypothesis: a task of interaction
order r needs rung r-1.**

## Working rules

1. **Never run experiments.** Claude writes code; the user runs it. Claude never runs training,
   simulation, data generation, the self-checks, the tests or any experiment. Only static checks
   (`python3 -m py_compile`; plain `python` on this machine is Python 2).
2. Never commit, tag or push. At the end of each stage, print the exact git commands for the user.
3. Circuits are defined in Qiskit, gate by gate. Training uses the torch statevector simulator in
   `src/simulator.py`, verified against Qiskit `Statevector` by the selfcheck. No PennyLane, no
   qiskit-machine-learning.
4. All paths are relative to the folder root, resolved from `__file__` (`src/common.py`). No
   absolute paths, no `..` that leaves the folder.
5. Every number lives in the configs (`configs/*.yaml`); nothing is hard-coded (mathematical
   constants of the task definitions excepted).
6. **`configs/main.yaml` and `configs/main_int8.yaml` are frozen once `lock/predictions_locked.json`
   exists.** Each main runner checks its own config's hash against the lock and refuses to start on a
   mismatch. The lock is never
   overwritten or regenerated after main runs exist. The `hardware` section is left out of the
   config hash (it describes the machine and changes no result).
7. Any change to the shared training recipe needs the user's approval and applies identically to
   all tasks and rungs.

## Checkpoints

- Stage 1 (code) -> the user ran the first pilot (`configs/pilot.yaml`, `results/pilot/`).
- Stage 2: `PILOT_REVIEW.md`. **Answered by the user on 2026-11-22** (decisions below).
- Confirmation run, round 1: `configs/pilot_b.yaml` (27 runs) -> `results/pilot_b/confirm_report.md`.
- **2026-11-23: two-block main design decided** (below). Now: confirmation round 2. The user runs the
  15 new pilot_b cells and pilot_c (int_8, 3 initializations, up to 400 epochs) and both confirm
  reports.
- Both confirm reports and the grid check are done (`results/pilot_b/`, `results/pilot_c/`,
  `results/pilot/grid_check.md`).
- **Final preparation of the main run, decided later on 2026-11-23** (next section). This
  supersedes the two-block exploratory design below.
- Now the user runs:
  1. selfcheck for both blocks;
  2. capability (`configs/main.yaml`);
  3. classical for both blocks;
  4. lock, then commits and tags `synthetic-lock-v1`;
  5. `main-all --workers 4 --stop-after-hours 9`, every night until done;
  6. `status`;
  7. `analyze`.

## Decisions of 2026-11-22 (answers to PILOT_REVIEW.md)

1. **Ladder approved: rungs [0..9]** (rungs 10 and 11 dropped by the min-step rule). Written into
   `configs/main.yaml` with the 9 tasks, seeds 0-4 and sizes 3000 / 500 / 1000. (Superseded on
   2026-11-23: int_8 moved to its own exploratory block, and the confirmatory recipe made final.)
2. **Trainability: option A** (patience 10 -> 30, max_epochs 100 -> 200, identical for every task
   and rung). **Option B is implemented but off**: `train.n_inits` (K, default 1). K independent
   initializations per (task, rung, seed), each trained to completion; the one with the lowest
   validation loss is kept (earliest on ties); its test accuracy is the result; all K validation
   losses are recorded (`inits` in each run line). Unchosen initializations are summarized on
   validation data only. Init seed of initialization j = init_seed_base + seed + j x
   init_seed_stride (stride 1000 > every seed). **Option C is not applied: the tolerance rule stays
   exactly as specified below.**
3. **Confirmation run.** `configs/pilot_b.yaml`: recipe A, n_inits 1, seeds 100-102,
   `results/pilot_b/`. `configs/pilot_c.yaml`: recipe A + B (n_inits 3), same cells and seeds,
   `results/pilot_c/`, run only if pilot B is still bimodal. Cells: int_4 rung 3 (control); int_6
   rungs 0, 5, 9; int_7 rungs 0, 6; int_8 rungs 6, 7, 8 (9 cells x 3 seeds = 27 runs). Result
   folders are never merged. Same data as the first pilot; with j = 0 the init seed equals the first
   pilot's, so pilot B starts every run from the same initialization and batch order as the first
   pilot, and pilot C's initialization 0 is pilot B's run. `confirm-report` writes
   `results/<folder>/confirm_report.md`.
4. **Report wording fixed.** Rungs at or above the predicted rung are labelled "at or above
   predicted rung" ("..., not reached" when they miss the best classical model by more than
   `trainability.gap_points`), never "representable".
5. **int_8 stays** (in the exploratory block since 2026-11-23). Stated in the lock: tasks flagged "not learned" (best mean < 0.55) are excluded
   from H2's Spearman and listed separately next to the H1 table (neither match nor miss); every
   other task enters H1, and every other int_r task enters H2. add_curved has no interaction order r,
   so it enters H1 and H3 only.
6. **Hardware:** 2 physical cores, 4 logical CPUs (laptop i7-6500U), in the `hardware` section of
   every config. Reports project 1, 2 and 4 workers and note that the step from 2 to 4 uses
   hyperthreads and is expected to give little. `main` defaults to `--workers 4`
   (`hardware.default_workers`). `--stop-after-hours H` (main and vqc-pilot): no new run starts
   after H hours; running runs finish and are saved; the command exits normally and stays resumable.

Additions of the same day:

- **a. Best-of-seeds sensitivity (exploratory, not locked).** Per task and rung the maximum test
  accuracy over seeds; best rung = highest maximum; tolerance 0.5 points
  (`analysis.best_of_seeds_tolerance_points`); required = lowest rung whose maximum >= best -
  tolerance (with 1e-9 against float rounding). Reported with the number of seeds at that rung
  within the tolerance of the best, in `tables/required_rung.md` next to the locked rule and the 1.0
  / 2.0-point sensitivities. H1-H3 use the locked rule only.
- **b. Classical validation grids.** The classical subcommand stores the full validation-accuracy
  grids (LR per C, SVM per C x gamma, additive per C) of every (task, seed) in
  `classical_grid.jsonl` and `tables/classical_grid_val.csv`. A chosen value at a grid edge is
  "tie-driven" if the inward neighbour (next value of that hyperparameter, the others fixed) is
  within 0.2 validation points (one validation sample; `classical.edge_tie_points`), otherwise a
  "true edge" (`tables/classical_grid_edges.csv`; true edges are printed). Grids are not changed
  yet; true edges go into the next review. Existing `classical.jsonl` lines are kept; a (task, seed)
  without a stored grid is recomputed for its grid only, and the grid line records whether the
  recomputed selection matches the stored one. Nothing here touches any VQC result. The lock
  requires the grids of every main (task, seed) and writes `lock/classical_grid_val.csv` and
  `lock/classical_grid_edges.csv` with their SHA-256 in the lock file.

## Final preparation of the main run (decided 2026-11-23, after both confirm reports and the grid check)

This section supersedes the "two blocks" section below wherever they differ.

1. **Grids.** The RBF-SVM C grid gains 1e4 and 1e5 in `configs/main.yaml` and
   `configs/main_int8.yaml`, and therefore in the classical step of the lock.
   - Every other grid is unchanged: LR C, additive C, SVM gamma, and the SVM C values below 0.1.
   - `configs/pilot*.yaml` are unchanged, so the pilot results stay reproducible.
   - Each SVM fit has a 120 s limit (`classical.svm_fit_timeout_s`; main configs only). A timed-out
     fit is excluded from the selection, keeping the same tie-break among the finished points, and the
     lock lists the timed-out fits per task and seed.
   - Pilot configs have no limit, so their fits run in-process as before.
   - Grid-check fact: every timeout was an int_8 fit at C = 1e4 or 1e5 (gamma 0.003-0.1), not at high
     gamma. The decided grid can therefore time out on int_8; the rule above handles that.
2. **One confirmatory set in two blocks.**
   - Block 1, `block1` (`configs/main.yaml`, `results/main/`): int_1..int_7 and add_curved; recipe A
     (patience 30, max_epochs 200, n_inits 1).
   - Block 2, `block2` (`configs/main_int8.yaml`, `results/main_int8/`): int_8; patience 30, n_inits 3,
     max_epochs 400; no longer pending.
   - Shared: ladder [0..9], seeds 0-4, sizes 3000 / 500 / 1000, margin quantile 0.10; also data,
     circuit, capability and analysis settings. `lock.block_configs` checks that they match.
   - Hypotheses:
     - H1: required rung = r-1 for int_1..int_8 (int_1: rung 0; int_8: rung 7) and rung 0 for
       add_curved.
     - H2: Spearman >= 0.9 over the learned int_1..int_8.
     - H3 unchanged. Not-learned handling unchanged.
   - Exploratory additions in `analyze`: H1 count and H2 without int_8
     (`analysis.sensitivity_exclude_tasks`), best-of-seeds, and the 1.0 / 2.0-point tolerances.
3. **Recorded text.** It is in `configs/main.yaml` `lock_text`, copied into the lock, and summarized
   in `README.md`:
   - the recipe rule ("strong enough that the predicted rung reaches the representable optimum on the
     pilot seeds") and its evidence;
   - the tuning limitation;
   - initializations: init 0 equals the single-initialization run; selection uses validation loss only;
   - scope: a circuit-matched positive control, with RY frequency <= 1;
   - the grid change.

   Two corrections made to the user's wording, from the result files:
   - The 18 of 18 recipe-A runs at the predicted rung cover int_1 and int_3..int_7. int_2 was not in
     pilot_b; its rung 1 reached 100% in 3 of 3 first-pilot runs with the weaker recipe.
   - pilot_c reached 94.4-95.7% at rung 7 and 92.1-96.2% at rung 8, not 94-96% everywhere.

   Also, "no rung below the predicted one can exceed the additive ceiling" is written "up to sampling
   noise": in the first pilot, int_2 rung 0 scored 78.8% against an additive ceiling of 77.2%.
   `README.md` has a "Scope and limits" section. `docs/future_work.md` lists random multilinear tasks
   (topology placement), non-native tasks (XOR, polynomial) and a classical estimator of interaction
   order, motivated by the pilot gaps falling as r grows.
4. **Runner.**
   - `main-all` (`src/mainrun.py`) checks every block, then runs block1 and block2 in `lock_configs`
     order. It is resumable and shares one `--stop-after-hours` limit; `--workers` defaults to 4.
   - `status` prints, per block, runs done / total, the mean seconds per run and the estimated hours
     left.
   - `analyze` writes the joint analysis to `results/analysis/`. While any block is incomplete it
     refuses confirmatory results and writes only `tables/PARTIAL_accuracy_by_rung.md` and
     `analysis_PARTIAL.md`.
5. **Lock.**
   - It is written from the first entry of `lock_configs` (`configs/main.yaml`) and refuses while any
     block is `recipe_pending`.
   - It holds both config hashes, the ladder with measured capability, the weight vector, each block's
     recipe and grids, the tolerance rule, the predictions (all tasks), the hypotheses with their
     scope, the classical gaps and selections, the timed-out SVM fit counts per (task, seed), the
     recorded text, and the SHA-256 of the per-C grid tables of every main seed.
   - Each runner refuses to start without the lock, or if the hash of its own block config differs.

## Decisions of 2026-11-23 (after results/pilot_b/confirm_report.md): two blocks (superseded in part)

**Reason (also in both main configs as `design_note` and in the lock file):** after the pilot, int_8 (a
pure product with no additive part, classical models near chance) showed bimodal training that the
shared recipe does not resolve (stuck runs stay at chance for at least 30 epochs; escaping runs are
still improving at 200 epochs), so int_8 was moved from the confirmatory set to an exploratory block
before the lock.

1. **Confirmatory block** (`configs/main.yaml`, `block: confirmatory`, `results/main/`): int_1..int_7
   and add_curved, ladder [0..9], seeds 0-4, sizes 3000 / 500 / 1000, margin quantile 0.10. **Recipe
   final (A):** Adam lr 0.05, batch 32, max_epochs 200, patience 30 on validation BCE with best-weight
   restore, quantum init N(0, 0.1^2), n_inits 1. 8 x 10 x 5 = 400 runs.
2. **Exploratory block** (`configs/main_int8.yaml`, `block: exploratory`, `results/main_int8/`, its own
   recipe hash): int_8 only, ladder [0..9], seeds 0-4; patience 30, n_inits 3 (best of 3 by validation
   loss; all three validation losses, accuracies and per-epoch validation accuracies recorded);
   **max_epochs PENDING (200 or 400, after pilot_c)**, so the file says `recipe_pending: true` and
   `max_epochs: null`; a pending block can be neither locked nor run. 50 cells x 3 initializations.
3. **Hypotheses unchanged, scoped:** H1 required rung = r-1 for int_1..int_7 (rung 0 for int_1) and
   rung 0 for add_curved; H2 Spearman(required rung, r) >= 0.9 over int_1..int_7; H3 as before on
   add_curved. Confirmatory tasks flagged "not learned" are excluded from H2 and listed separately next
   to the H1 table. **int_8 is outside H1-H3**: exploratory prediction required rung 7; the locked rule
   and best-of-seeds are computed for it, plus per cell the test accuracy per seed, how many of the 3
   initializations escaped the plateau (first epoch with validation accuracy >= 0.60,
   `analysis.escape_val_acc`) and epochs run (`tables/exploratory_cells.md`).
4. **One lock, one tag** (`synthetic-lock-v1`), written from `configs/main.yaml` (whose
   `exploratory_configs` lists `configs/main_int8.yaml`). It holds, per block: config path and hash,
   results folder, tasks, ladder with capability, seeds, recipe and recipe hash, predictions, classical
   gaps and selections of every main (task, seed) and the additive ceilings; shared: the design note,
   weight vector, tolerance rule, hypotheses with their scope, and the SHA-256 of the per-C grid tables
   of every main (task, seed) of both blocks (`lock/classical_grid_val.csv`,
   `lock/classical_grid_edges.csv`). The lock refuses unless both blocks have a final recipe, a passing
   selfcheck for the current code and config, classical results, ceilings and grids, and no main runs;
   both blocks must share data settings (except the task list), circuit and capability settings. Each
   main runner refuses to start unless the lock exists and its own block's entry matches its own
   config's path and hash.
5. **Confirmation round 2** (pilot seeds 100-102 only): `configs/pilot_b.yaml` keeps its recipe and
   folder and gains int_1 rung 0, int_3 rungs 0 and 2, int_5 rungs 0 and 4 (15 new runs; the 27
   earlier ones are skipped). `configs/pilot_c.yaml` is now int_8 rungs 6, 7, 8, patience 30,
   max_epochs 400, n_inits 3 (9 runs, 27 initializations). `confirm-report` adds, for multi-init runs,
   per initialization: validation loss and accuracy, the kept one, the escape epoch (or "never"), best
   epoch, epochs and whether max_epochs was hit; and, in both reports, the **projected main run by
   cell class**: cells below / at / above the predicted rung; the pilot_b means per class (runs of the
   confirmatory tasks only) applied to the confirmatory block's 21 / 8 / 51 cells, and the pilot_c means
   (n_inits 3) applied to the int_8 block's 7 / 1 / 2 cells at max_epochs 200 (each initialization's
   epochs capped at 200; exact for these seeds, since the first 200 epochs are identical) and 400;
   seconds per epoch from runs made with 4 concurrent workers; hours at 1, 2 and 4 workers, with
   min / max rows and a one-line uncertainty note.
6. Every runner (`classical`, `vqc-pilot`, `main`) takes `--workers` (default 4, `hardware.default_workers`)
   and `--stop-after-hours`.

## Grid check (added 2026-11-23, read-only)

`python -m src.cli grid-check --config configs/pilot.yaml` (`src/gridcheck.py`) checks whether the
classical grids are too narrow on the pilot seeds.

- It classifies each selected value as interior, a tie-driven edge or a true edge.
- It refits every (task, model) that has a true edge on the extended grid in `grid_check.extend`.
  Only the new points are fitted, with the original tie-break. Each fit runs in its own process, and
  SVM fits have a time limit; timed-out fits are excluded and counted.
- It gives a verdict per (task, model):
  - "no action" if the validation gain is below 0.4 points on every seed, the test change is below
    0.5 points on every seed, and the change this model alone makes to each task-mean gap is below
    0.5 points;
  - otherwise "extend".
- It proposes a grid per model and states whether H3's classical inputs would change.

Every threshold is in `configs/pilot.yaml` under `grid_check`. The command changes no grid, config,
lock, classical result, `runs.jsonl` or VQC result. Any grid change the user approves goes into
`configs/main.yaml` before the lock.

## Design (fixed)

- **Data:** x_i ~ iid U[0, pi], i = 0..7, no scaling for the VQC. Weight vector a: |a_i| ~ U[0.5, 1.5],
  random signs, fixed seed, shared by all seeds; saved to `results/<stage>/weights.json` and
  `lock/weights.json`.
- **Tasks** (design "disjoint", `src/data.py`): int_r, r = 1..8: s = P_r + A_r with
  P_r = 2^(r/2) prod_{i<r} cos(x_i) and A_r = sum_{i>=r} a_i cos(x_i) / sqrt(sum_{i>=r} a_i^2 / 2)
  (A_8 = 0); both parts have mean 0 and variance 1. add_curved:
  s = sum_i a_i (sin x_i - 2/pi) / sqrt((1/2 - 4/pi^2) sum_i a_i^2) (additive, non-monotone).
  Labels y = 1[s > tau], tau = median of s on a 2,000,000-point reference sample (fixed seed,
  stored). Points with |s - tau| < m are dropped, m = the `margin_quantile` quantile of |s - tau| on
  the reference sample. Per (task, seed): 3000 / 500 / 1000 points, identical for the VQC and every
  classical model. The seed sets the data draw and the VQC initialization.
  `src/data.py` keeps the score design behind a small interface (`DESIGNS`), so another design can
  be added later without touching the rest.
- **Classical baselines:** LR and RBF-SVM on standardized features, an additive model
  (SplineTransformer(3, 8 knots) + LR); fit on train, choose on val (ties: smaller C, then smaller
  gamma), report test; grid-edge flags and the tie-driven / true-edge classification (above). Main
  run: SVM C up to 1e5, with a 120 s limit per SVM fit.
  svm_lr_gap = SVM - LR; interaction_gap = SVM - additive. Additive ceiling per task from a
  200,000-point draw.
- **Circuit:** qubit i carries feature i; RY(x_i) once; L = 2 layers of RY(theta), RZ(phi) on every
  qubit then the rung's CNOT list (same list in both layers); readout <Z_i> on all qubits; linear
  head; sigmoid + BCE. 32 quantum + 9 classical parameters on every rung.
- **Ladder** (cumulative, order is part of the spec): rung 0 none; rungs 1..7 chain[:k] with
  chain = (0,1)..(6,7); rung 8 + (7,0); rung 9 + (i,(i+2)%8); rung 10 + (i,(i+3)%8); rung 11 +
  (i,i+4), i = 0..3. Pair counts 0..7, 8, 16, 24, 28. **Approved ladder for the main run: [0..9].**
- **Capability:** Meyer-Wallach Q of the ansatz alone (no encoding, |0...0>, L = 2), mean and SD over
  1000 random parameter sets (angles U[0, 2pi)), all 12 rungs, the same draws for every rung.
  Proposed ladder: keep rung 0 and every rung whose mean Q exceeds the last kept rung's by >= 0.02;
  non-monotone steps are flagged.
- **Training recipe** (identical for every task and rung of a block): Adam lr 0.05, batch 32, early
  stopping on val loss with best weights restored, quantum parameters ~ N(0, 0.1^2), PyTorch default
  head init. First pilot: at most 100 epochs, patience 10. Block 1 (int_1..int_7, add_curved) and
  pilot B: at most 200 epochs, patience 30, n_inits 1. Block 2 (int_8) and pilot C: at most 400
  epochs, patience 30, n_inits 3.
- **Required rung** (locked rule, both blocks): rungs ordered by measured capability; best = highest
  mean test accuracy over the 5 main seeds; tolerance = max(sample SD (ddof=1) of the best rung, 0.5
  points); required = lowest rung with mean >= best - tolerance. Best mean < 0.55: "not learned"
  (excluded from H2 and listed separately next to H1). Sensitivity at 1.0 and 2.0
  points. Best-of-seeds (exploratory) as above.
- **Locked checks (both blocks, one confirmatory set):** H1 required rung = r-1 per learned task
  (int_1..int_8; rung 0 for int_1, rung 7 for int_8) and rung 0 for add_curved; H2 Spearman(required
  rung, r) >= 0.9 over the learned tasks of int_1..int_8; H3 add_curved has a larger svm_lr_gap than
  int_2, |interaction_gap| <= 1 point and required rung 0. Everything else (H1 / H2 without int_8,
  sensitivities, best-of-seeds, correlations) is exploratory.

## Interpretations made in the code (change only with the user's approval)

- **Class balance:** "keep drawing until the required counts are reached" is implemented as exactly
  half of each split per class (`data.exact_class_balance: true`). The selfcheck also reports the
  positive fraction after the margin before balancing.
- **Sensitivity tolerances:** the 1.0 / 2.0-point variants replace the 0.5-point minimum, so the
  tolerance is max(SD, 1.0) and max(SD, 2.0).
- **Additive ceiling:** fitted on one 200,000-point draw and scored on a second independent
  200,000-point draw, best over the C grid.
- **Prediction off the ladder:** if rung r-1 is dropped from the approved ladder, the prediction is the
  lowest ladder rung above it (the first one containing its CNOT list). With the approved ladder
  [0..9] every prediction (rungs 0-7) is on the ladder.
- **Representability is verified by hand for rung r-1 only** (L = 2, the same list in both layers,
  Heisenberg picture): on rung r-1, read Z on qubit r-1; layer-2 rotations turning the Z string on
  qubits 0..r-2 into X give, after the layer-1 chain, Y Z ... Z Y on qubits 0..r-1, which layer-1
  rotations map to Z on all r qubits, so the readout is prod_{i<r} cos(x_i). Rungs below r-1 leave
  qubit r-1 unentangled, and the linear head is additive across qubits, so they cannot represent
  P_r. **Rungs above the prediction are not assumed to contain the solution:** a CNOT has no
  parameter and cannot be switched off, so the rungs do not nest as function classes. The first
  pilot's lower accuracy above the prediction (PILOT_REVIEW.md 2.2) may be a representability limit
  or an optimization problem; the study does not separate the two.

## Power study and real tasks (chat instructions of 2026-11-27)

Design, decisions and commands: `docs/power_and_real.md`. Where these instructions differ from the rules
above, the chat wins:

- **Running.** For this stage Claude may run the selfchecks, the unit tests and few-second smoke tests.
  It still never runs the power sweep, the frequency check, the real-task classical step or analysis,
  or any training.
- **Self-containment exception.** `src/real` reads the earlier real-task experiment's stored embeddings
  in place, read only, from the repository that holds this folder (`configs/real_main.yaml`,
  `external.repo_root: ..`). They total about 228 MB, above the 50 MB copy limit. Nothing outside this
  folder is written or imported. The derived 8-feature angles live in `data_real/features/`.
- **Frozen files.** `configs/power_sweep.yaml` and `configs/real_main.yaml` are frozen once their locks
  (`lock/power_lock.json`, `lock/real_lock.json`) exist.

## Out-of-class study (chat instructions of 2026-11-28)

Design, locked predictions O1-O4, decisions and commands: `docs/outclass.md`. Where these instructions differ
from the rules above, the chat wins:

- **Running.** Claude may run the selfchecks, the unit tests and few-second smoke tests. It never runs `lock`,
  `main`, `analyze`, `repair`, the sweep or any training.
- **One change to existing code is allowed:** the label fix of the power analysis's per-task headroom table
  (`src/power/analysis.py`, 2026-11-28). The power lock checks only the config hash, so the fix leaves it valid.
  Rerun `python -m src.power.cli analyze` to regenerate the report. The power and real selfcheck files now name
  an older code hash; their runs are finished and their analyze commands do not check it.
- **Frozen files.** `configs/outclass_main.yaml` is frozen once `lock/outclass_lock.json` exists, and the lock is
  never regenerated. The repair block (`configs/outclass_repair.yaml`) runs only when the user asks.
- **Initialisation scan (chat instructions of 2026-11-28, second message).** `configs/outclass_initscan.yaml`,
  `src/outclass/initscan*.py`, commands `initscan-*`; design, locked reading rules W1-W5 and decisions in
  `docs/outclass.md`. The config is frozen once `lock/outclass_initscan_lock.json` exists. Claude may run
  `initscan-selfcheck`, the unit tests and smoke tests redirected outside the folder; never `initscan-lock`,
  `initscan` or `initscan-analyze`.

## Files

See `README.md` for the file map and the exact commands.
