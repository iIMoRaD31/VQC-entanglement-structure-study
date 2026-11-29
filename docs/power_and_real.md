# Power study and real tasks on 8 qubits

This chapter has two parts. **Part A** measures the frozen structure detector's power and its
false-positive rate, and checks classically whether more than one frequency per feature would raise
accuracy. **Part B** repeats the earlier real-task experiment with 8 principal components on 8 qubits,
under exactly the synthetic study's circuit, recipe and classical references, with the detector.

| What | Part A (power) | Part B (real tasks) |
|---|---|---|
| Config | `configs/power_sweep.yaml` | `configs/real_main.yaml` |
| Code | `src/power/` | `src/real/` |
| Entry point | `python -m src.power.cli <cmd>` | `python -m src.real.cli <cmd>` |
| Commands | selfcheck, lock, sweep, freq-check, analyze | selfcheck, classical, lock, main, status, analyze |
| Results | `results/power/` | `results/real_classical/`, `results/real_main/` |
| Lock and tag | `lock/power_lock.json`, `power-lock-v1` | `lock/real_lock.json`, `real-lock-v1` |
| Tests | `tests/test_power_real.py` | the same file |

Both parts only import the existing modules. They never write a file of the main, structure or earlier
studies. The main study's code hash covers `src/*.py`, and the structure study's covers `src/*.py` and
`src/structure/*.py`, so the new subpackages leave both selfchecks valid.

**One exception to self-containment.** The earlier experiment's stored embeddings total about 228 MB,
above the 50 MB copy limit. They are therefore read in place from the repository that holds this folder
(`external.repo_root: ..`) and never copied or written. `data_real/README.md` lists their paths.

## Part A1: detector power sweep (classical only)

**Detector.** The structure study's detector, unchanged: `detector` and `native` equal
`configs/structure_main.yaml`, which the selfcheck checks.

**Tasks.**
- Interaction tasks: `pair_02`, `rand_2`, `rand_4` and `rand_7`, with the structure study's groups and
  weights.
- Null tasks: `null_native` and `null_curved`.

**Score.** `s = sqrt(1 - w) A + sqrt(w) I`, computed by the structure study's own `StructureDesign`
with share w. At w = 0.5, p = 0 the data equal the structure study's bit for bit. The selfcheck
compares hashes on seeds 10 and 20 and compares tau and the margin with `lock/structure_lock.json`. It
also reruns the detector on `rand_5` seed 10 and gets the stored result exactly.

**Null tasks** use `s = A`.
- `null_native`: the structure study's A, `sum a_i cos x_i / sqrt(sum a_i^2 / 2)` over all 8 features.
- `null_curved`: feature i gets shape i, in the order x^2, cos 2x, (x - pi/2)^2, exp(x/2), x, cos^3 x,
  |x - pi/2|, x + 0.25 (x - pi/2)^2. Each shape is standardized with its exact mean and variance under
  U[0, pi] (`src/power/shapes.py`), and `A = sum a_i g_i / sqrt(sum a_i^2)`. The weights come from each
  task's own stream of the structure seed.

**Noise and sizes.**
- The 10% margin is applied first.
- Every train and test label is then flipped with probability p: `flip_i = (u_i < p)`. The same u_i
  serve every p, so the flips are nested across p.
- The 3000 training points of a (task, seed, w, p) are drawn once; n_train = n uses the first n
  (nested). The 1000 test points carry the same noise.

**Grid.**
- n_train in {200, 500, 1000, 3000}, p in {0, 0.1, 0.2, 0.3}, w in {0.5, 0.25, 0.1}, seeds 20-22.
- That gives 576 interaction detections and 96 null detections, 672 in all.

**Recorded per detection:**
- the detected groups and whether they are exact;
- pair precision and recall;
- the accepted terms with their improvements;
- the best rejected candidate, and why the search stopped;
- the flip rates;
- the test accuracy (noisy and clean labels) of native logistic models with (a) additive only,
  (b) the detected groups, (c) the true groups.

  These models use the detector's own settings (C = 1, newton-cholesky). The sweep has no validation
  split.

**Locked:**
- **D1:** at n = 3000, p = 0, w = 0.5 the detector recovers the exact structure in at least 11 of 12
  (task, seed) cells.
- **D2:** across all 96 null-task cells at most 9 accept any term.

**Descriptive:**
- exact-recovery rate, pair recall and precision by (n, p, w);
- the null-task false-positive rate by (n, p);
- the weakest reliably detected w per (n, p);
- the figure `results/power/figures/exact_recovery.png`.

"Reliably detected" means exact in at least 9 of the 12 (task, seed) cells. The weakest reliable w is
the smallest grid share such that it and every larger share are reliably detected.

## Part A2: frequency headroom check (classical only)

**Tasks.** `s = sqrt(0.5) A + sqrt(0.5) I`, with h(x) = x - pi/2. A is null_curved's construction over
the features outside the groups (feature i keeps shape i). Each group's product is standardized with its
exact moments, and `I = sum_g Z_g / sqrt(#groups)`.

| Task | Interaction |
|---|---|
| `freq_none` | none (I = 0, so s = sqrt(0.5) A) |
| `raw_pair` | h(x1) h(x4) |
| `freq2_pair` | cos(2 x2) cos(2 x5) |
| `raw_triple` | h(x0) h(x3) h(x6) |
| `two_groups` | h(x0) h(x1) and h(x4) h(x5) h(x6) |
| `nonmono_pair` | h(x1)^2 h(x3) |

Note: `nonmono_pair` is implemented literally. Its product has an additive part in x3,
E[h(x1)^2] h(x3), which holds about 56% of its variance.

**Data.** Seeds 20-22; train / validation / test 3000 / 500 / 1000; margin 0.10; no label noise.

**Models.**
- Native logistic models at k = 1, 2, 3. Each feature gets cos(jx) and sin(jx) for j = 1..k, each
  centred on its training mean.
- Each model has the additive block, plus, optionally, every product of one column per member of each
  group (constant excluded, as in the structure study's group block).
- C is chosen on the validation split from {0.1, 1, 10, 100}.
- Group settings: additive, detected (the groups of the k = 1 detector) and true (descriptive).
- References: the RBF-SVM (the main study's extended grid with its 120 s limit per fit) and HGB.

**Headroom.** max(acc k = 2, acc k = 3) - acc k = 1, test accuracies in points, with the same groups.
**The locked version uses the groups the k = 1 detector found on that seed** (additive only if none
was found), and a task's headroom is its mean over the 3 seeds.

**Locked:**
- **F1:** on freq2_pair the headroom is at least 2.0 points.
- **F2:** on freq_none, raw_pair, raw_triple, two_groups and nonmono_pair the headroom is at most 3.0
  points.

The detector's output at k = 1 and the other group settings are descriptive.

## Part B: real tasks on 8 qubits

### The 9 tasks and the stored embeddings

All 9 are binary and all store the **full 768-d embeddings**. The selfcheck confirms the shape and
summary of every file, the text hash of every row against the pool or splits file, and the pool or
splits hash. Nothing is reduced or padded.

| Task | Stored rows (per class) | Split per class (train / val / test) |
|---|---|---|
| ag_business_scitech | 9288 (4644) | 1500 / 250 / 500 |
| sst2 | 9288 (4644) | 1500 / 250 / 500 |
| enron_spam | 9288 (4644) | 1500 / 250 / 500 |
| liar | 9288 (4644) | 1500 / 250 / 500 |
| cola | 5652 (2826) | 1500 / 250 / 500 |
| snli_ent_contra | 9000 (4500; groups = premises) | 1500 / 250 / 500 |
| sarcasm_headlines | 9000 (4500) | 1500 / 250 / 500 |
| qqp | 9000 (4500; groups = shared-question components) | 1500 / 250 / 500 |
| tweet_irony | 4410 (2205) | 1470 / 245 / 490 (6:1:2 rule) |

Explained variance of the 8 components (standardized variance; from the selfcheck on seeds 30-32):

| Task | Explained variance (%) |
|---|---|
| ag_business_scitech | 17.0-17.2 |
| sst2 | 21.5-21.6 |
| enron_spam | 24.8-25.4 |
| liar | 20.3-20.6 |
| cola | 18.0-18.1 |
| snli_ent_contra | 23.8-24.2 |
| sarcasm_headlines | 13.9-14.1 |
| qqp | 15.1-15.2 |
| tweet_irony | 18.9-19.2 |

### Pipeline

Each seed draws its own split from the stored rows.
- The split is stratified, exactly balanced and group-disjoint, with at most one row per (group, class).
- The groups are shuffled per (task, seed), and each group goes whole into the first split that still
  needs every class it holds.
- The per-class sizes are 1500 / 250 / 500 (3000 / 500 / 1000 in total). When the usable pool per class
  is below 2250, the earlier experiment's 6:1:2 rule applies instead; only TweetEval needs it.

The embeddings are then cast to float64 and passed through
StandardScaler -> PCA(8, svd_solver = full) -> MinMaxScaler([0, pi], clip = True).
- This is the earlier experiment's `pca_angle` rule from `src/qnlp_c1/compress.py`, with k = 8.
- It is fitted on the training rows of that (task, seed) only.
- Validation and test angles outside the training range are clipped, and the clipped values are counted.

The resulting angles are stored once in `data_real/features/{task}__seed{seed}.npz`, together with the
fitted parameters and a content hash. The detector, every classical model and every circuit read these
files, so they all see the same angles. The hard rule n_features == n_qubits == 8 is asserted when the
config loads, when the features are built, and before each run.

### Differences from the earlier experiment

| Aspect | Earlier experiment | Now |
|---|---|---|
| Components / qubits | 6 | 8 |
| Where PCA is fitted | the training split (also inside CV folds) | the training split of each (task, seed); so fitting on train is not a change |
| Splits | one fixed split per task: data_seed 0 class-rank slices, 3000 / 500 / 1000 per class; the second-round tasks' own fixed group-disjoint splits | a new stratified, group-disjoint draw per seed (30-32), 1500 / 250 / 500 per class, from all stored rows (the second-round tasks' three old splits pooled) |
| CoLA size per class | 1884 / 314 / 628 | 1500 / 250 / 500 |
| Precision through the pipeline | float32 | float64 |
| Classical references | nested 5x5 cross-validation on the training split; gap = SVM - LR | the synthetic study's protocol: fit on train, choose on validation, report test (details below) |
| Topologies | none / linear / circular / full | none / detected / mismatched / ring / complete |
| Recipe | at most 100 epochs, patience 10, seeds 0-4 | recipe A: at most 200 epochs, patience 30, seeds 30-32, one initialization |
| Simulator | its own torch simulator | `src/simulator.py`, checked against Qiskit by the selfcheck |
| Tasks with circuit runs | the 4 first-round tasks | all 9 (subject to the selection rule) |

The new classical references are LR, RBF-SVM (C up to 1e5, 120 s limit per fit), the additive spline
model, HGB and the native models. svm_lr_gap and interaction_gap are measured on test accuracy.

On topologies: ring equals the old circular. complete covers all 28 pairs in the ladder's order
(rung 11), not in lexicographic order.

Unchanged: the encoding (RY(x_i) once, angles in [0, pi]), the ansatz (L = 2, RY then RZ on every qubit,
then the CNOT list in each layer), the readout (<Z_i> on every qubit plus a linear head), the
initialization N(0, 0.1^2), and Adam with lr 0.05 and batch 32.

### Classical step, lock and runs

**Classical step (seeds 30-32).** Per (task, seed):
- LR, SVM, the additive spline model, HGB and the native models at k = 1, 2, 3, with and without the
  detected groups;
- the detector's output;
- the gaps svm_lr_gap and interaction_gap;
- the ceiling proxy: the best test accuracy over all these models (an optimistic proxy), with
  p_eq = 1 - ceiling;
- the explained variance of the 8 components.

Output: `results/real_classical/tables/{task}.md`, `summary.md` and `explained_variance.csv`.

**Topologies per (task, seed):**
- none;
- detected: the path over each detected group's sorted members; it shares none's run if nothing was
  detected;
- mismatched: only if detected is non-empty. It has the same count and never joins two members of a
  group, directly or through a chain. If no such list exists (for example, one group of all 8 features),
  it is left out and the reason is recorded;
- ring (rung 8) and complete (rung 11).

Identical lists within a (task, seed) are trained once.

**Selection.**
- The projected hours are: distinct runs x the mean seconds per run of `results/structure_main/runs.jsonl`
  (8 qubits, 3000 training points, recipe A, 4 workers; about 280 s per run) / 4.
- If that exceeds 3 h, tasks are dropped in increasing order of mean interaction gap until it fits.
- The lock also prints the worst case at 200 epochs.

**Locked:**
- **R1:** on every task where the detector finds no group in a majority of seeds, none's mean test
  accuracy is within tolerance of the best topology's mean.
- **R2:** on every task where it finds at least one group in a majority of seeds, detected's mean is
  within tolerance of the best topology's mean.
- Tolerance = max(sample SD (ddof=1) of the best topology's test accuracies, 0.5 points).

**Analysis.** The analysis reports, after the locked results:
- the exploratory differences detected - none, ring - none and complete - none;
- the required topology and the capabilities;
- the detector and frequency-headroom tables;
- the detection-power line per task: the nearest sweep cell with n <= n_train and p >= p_eq.

## Decisions made in the build (change only with the user's approval)

1. **The YAML key `null`** cannot be used, because YAML reads it as None. The null tasks are listed
   under `tasks.null_tasks`.
2. **Common random numbers.** The data stream of a (task, seed) does not depend on w or p, and the flip
   uniforms do not depend on p. Comparisons across w and p are therefore paired.
3. **The sweep's native models (a)-(c)** use the detector's C = 1 with no validation split, because the
   sweep has none. Test accuracy is reported against the noisy labels, and also against the clean ones.
4. **In the frequency check, A excludes the group features.** This follows the structure study's
   convention that every feature outside a group is additive.
5. **Centring of the frequency columns.** Both cos jx and sin jx are centred on the training mean. The
   group blocks hold the full products only, as at k = 1.
6. **The locked headroom** uses the detected groups. The additive-only and true-group headroom are
   descriptive.
7. **Real split sizes** are read as totals, 3000 / 500 / 1000, which are the synthetic study's sizes.
   The fallback is the earlier experiment's 6:1:2 rule.
8. **Column cap on the real tasks' frequency models (added 2026-11-27, after two crashed runs).** A detected
   group of |g| features gives (2k)^|g| columns, and the detector can merge accepted pairs and triples into
   one large group. A (k, setting) above `freq.max_columns` = 2000 columns is not fitted. It is reported as
   skipped (n/a) and left out of the ceiling, and the headroom of that setting is n/a for that seed. The cap
   keeps |g| <= 4 at k = 3 and |g| <= 5 at k = 2. It applies to `src.real` only. The power study's
   frequency check is unchanged.
8. **Best and tolerance for R1/R2** use the labels present on every seed. mismatched can be missing on
   seeds without a detection. Ties go to the first label in the order none, detected, mismatched, ring,
   complete. R1 or R2 passes vacuously if no chosen task falls in its class.
9. **The power line** uses the task's training size and p_eq from the seed-mean ceiling. It says "a null
   detection excludes interactions with share >= w*" only when that cell is complete and w* exists.
10. **The real selfcheck** is required before the classical step as well as before the lock.
11. **Seeds 30-32** are not used by any other study, and the selfcheck checks this.
12. **The locks** write their file and print the git add / commit / tag commands; they never run git
    (CLAUDE.md rule 2).
13. **Dependencies.** `src/real` needs pandas and pyarrow, which the repository's `.venv` has. They are
    not in `requirements.txt`, which is unchanged.
9. **Fix of the power analysis's per-task headroom table (2026-11-28).** The table took its values in the order
   additive, detected, true but labelled them detected, additive, true, so its first two columns showed each
   other's numbers. The per-seed table, the locked F1 / F2 evaluation and the stored rows were correct. The table
   now comes from one list of (setting, label) pairs (`src/power/analysis.py`, `HEADROOM_COLUMNS`); regenerate the
   report with `python -m src.power.cli analyze`. Details: `docs/outclass.md`.

## Commands (from this folder, with the repository's `.venv` active)

```bash
python -m pytest -q tests/test_power_real.py
python -m src.power.cli selfcheck
python -m src.real.cli selfcheck
# commit the code (git commands in the final message of the build)
python -m src.power.cli lock                      # then git add / commit / tag power-lock-v1 as printed
python -m src.power.cli sweep --workers 4         # resumable
python -m src.power.cli freq-check --workers 4    # resumable
python -m src.power.cli analyze
python -m src.real.cli classical --workers 4      # resumable
python -m src.real.cli lock                       # then git add / commit / tag real-lock-v1 as printed
python -m src.real.cli main --workers 4           # resumable; add --stop-after-hours H for a night limit
python -m src.real.cli status
python -m src.real.cli analyze
```
