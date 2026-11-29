# Out-of-class study

Does the frozen design still work when a task's interactions lie **outside** the circuit's own function class?
The design is: run the k = 1 detector, then put a CNOT path through each detected group.

| What | Where |
|---|---|
| Configs | `configs/outclass_main.yaml`; `configs/outclass_repair.yaml` (overrides only); `configs/outclass_initscan.yaml` (initialisation scan) |
| Code | `src/outclass/`; entry point `python -m src.outclass.cli <subcommand>` |
| Tests | `tests/test_outclass.py`, `tests/test_outclass_initscan.py` |
| Results | `results/outclass_main/`, `results/outclass_repair/`, `results/outclass_initscan/` |
| Lock and tag | `lock/outclass_lock.json`, tag `outclass-lock-v1`; `lock/outclass_initscan_lock.json`, tag `outclass-initscan-v1` |

The study reuses the power, structure and main-study modules by import and changes none of them. The one
exception is the label fix in `src/power/analysis.py` (see "Fix to the power analysis" below).

## Why

Every structure and positive-control task was built from the circuit's own function class: frequency-1 cos / sin
products. On the real tasks the results were weak:

- the detector found candidate groups on 7 of 9 tasks, but with log-loss improvements of 0.003–0.01 (against
  0.1–0.4 on the synthetic tasks);
- adding the detected groups to a classical model changed accuracy by less than 0.5 points;
- no topology beat no entanglement by more than 1.5 points.

Two explanations remain:

- **(A)** the interactions that exist are too weak to improve prediction;
- **(B)** the detection-and-placement method does not work outside the circuit's function class.

This study tests (B) directly. It uses synthetic tasks with known, strong interactions that are **not** cosine
products, with no label noise and n = 3000, the regime where the detector was exact. If the design works there, (B)
is ruled out on tasks of this kind, and the real-task null is explained by (A).

## Tasks

Every task has 8 features x_i ~ U[0, pi]. The score is

    s = sqrt(0.5) A + sqrt(0.5) I

where:

- A is the additive curved part: the power study's `null_curved` shapes over the features outside the groups, with
  the weights drawn from the structure seed.
- I is the standardized product of each group's factor shapes, divided by sqrt(#groups).

Labels are y = 1[s > median]. Points with |s - tau| below the 10% margin quantile are dropped. The splits are
exactly balanced, 3000 / 500 / 1000, with no label noise. Seeds 40, 41, 42 give fresh draws: the power study used
20–22, the structure study 10–12 and 900–901, and the real tasks 30–32.

| Task | Groups (factor shapes) | Role |
|---|---|---|
| freq_none | none | no interaction (descriptive) |
| raw_pair | {1,4}: (x1 - pi/2)(x4 - pi/2) | interaction (O1–O4) |
| freq2_pair | {2,5}: cos 2x2 cos 2x5 | interaction |
| raw_triple | {0,3,6}: h(x0) h(x3) h(x6), h = x - pi/2 | interaction |
| two_groups | {0,1} and {4,5,6}, factors h | interaction |
| nonmono_pair | {1,3}: (x1 - pi/2)^2 (x3 - pi/2) | interaction |
| freq3_pair | {2,5}: cos 3x2 cos 3x5 | expected limit (descriptive) |

The first six tasks are the power study's frequency-check tasks, read from `configs/power_sweep.yaml`. Their specs
and scores are the power code itself (`src.power.tasks.curved_spec`, `curved_parts`). freq3_pair is new.

## Topologies

Every list is applied in both layers, on the structure study's circuit and recipe A.

| Label | CNOT list |
|---|---|
| none | empty |
| oracle | the path through each true group's sorted members |
| detected | the same construction on the frozen k = 1 detection of that seed ([] if empty) |
| mismatched | only if detected is non-empty: as many CNOTs as detected, never joining two members of a group, directly or through a chain |
| ring | ladder rung 8 |

Identical lists within a (task, seed) are trained once, and the run records every label it stands for ("shares the
run with"). With exact detections, detected shares the oracle's run. On freq_none, none, oracle and detected share
one run.

## Classical references (same splits)

- **Native logistic regression on the k = 1 columns,** C chosen on validation, as in the power study's frequency
  check. These are computed at lock time and frozen:
  - (a) additive only;
  - (b) with the detected groups, the **classical ceiling for the circuit** (O2);
  - (c) with the true groups.
- **HGB:** computed at lock time.
- **RBF-SVM:** fitted by `main` before the circuits, with the main study's final grid and 120 s per fit.

## Locked predictions (verbatim)

- **O1 (design works out of class):** on at least 4 of the 5 interaction tasks (raw_pair, freq2_pair, raw_triple,
  two_groups, nonmono_pair), detected's mean test accuracy exceeds both none's and mismatched's mean by at least 3.0
  points.
- **O2 (circuit approaches the classical ceiling):** on at least 4 of the 5 interaction tasks, detected's mean test
  accuracy is within 5.0 points of the classical ceiling (b)'s mean.
- **O3 (generic topology):** on at least 4 of the 5 interaction tasks, detected's mean exceeds ring's mean.
- **O4 (placement):** on each of the 5 interaction tasks, mismatched's mean is at most 2.0 points above none's mean.

The pure functions in `src/outclass/rules.py` evaluate them, and the lock stores their wording.

**Not locked (descriptive):**

- freq_none: what the frozen detections say;
- freq3_pair: everything, labelled "expected limit";
- oracle versus detected;
- every per-seed number.

**Outcome paragraph.** `analyze` prints one of three paragraphs, chosen by rule:

- (i) O1 and O2 hold;
- (ii) O1 holds and O2 fails;
- (iii) O1 fails.

The three texts are pre-written in `outcome_text` and frozen in the lock.

**Check against the power study (before the lock).** On the power study's seeds 20–22 (`results/power/`), the
k = 1 native models score as follows on the five interaction tasks:

| | raw_pair | freq2_pair | raw_triple | two_groups | nonmono_pair |
|---|---|---|---|---|---|
| (a) additive | 78.4 | 76.3 | 82.5 | 78.1 | 88.8 |
| (b) with the detected groups | 98.2 | 97.5 | 98.8 | 98.7 | 97.9 |

- O1's 3-point gain is well inside the 9–21-point gap from (a) to (b). The none circuit is additive with frequency
  1 per qubit, like (a).
- O2 asks detected to reach about 92.5–93.8%.
- O4's 2-point limit is the structure study's P1 limit.

I found no threshold inconsistent with these numbers.

## Repair block (prepared, not run unless asked)

**Not needed for freq2_pair and nonmono_pair (2026-11-28).** These are the only tasks its rule selects (O1 or O2
fails on them in the main run). The initialisation scan's small arm reruns their detected and mismatched circuits
with 3 initialisations and the same selection rule, so it replaces the repair block for them. The block's none and
ring reruns are not needed for any reading.

```bash
python -m src.outclass.cli repair --workers 4
```

- **Tasks:** those where O1 or O2 fails in the complete main run, judged per task.
- **What runs:** all their topologies, with n_inits 3. The run with the lowest validation loss is kept, by the rule
  of the earlier multi-initialization runs, and initialization 0 equals the main run.
- **Output:** `results/outclass_repair/`, labelled a robustness block, not a locked prediction. When complete,
  `repair` writes `results/outclass_repair/analysis.md`.
- **Override:** `--tasks a,b` replaces the rule.

## Commands

```bash
python -m pytest -q
python -m src.outclass.cli selfcheck                # about 40 s; must pass before lock, main and repair
# commit the code (README.md "Git" or the final chat message)
python -m src.outclass.cli lock --workers 4         # resumable until the lock is written; prints the frozen detections
# commit the lock and tag outclass-lock-v1 (commands printed by lock)
python -m src.outclass.cli main --workers 4         # SVM reference, then the circuit runs; resumable
python -m src.outclass.cli status
python -m src.outclass.cli analyze
```

Every long command is resumable: Ctrl+C, then the same command. Each also takes `--stop-after-hours H`.

## Decisions made in the build

Change these only with the user's approval.

1. **The shape cos 3x lives in `src/outclass/tasks.py`** (`EXTRA_SHAPES`), so `src/power/shapes.py` is unchanged.
   Its exact moments are E = 0 and E f² = 1/2, so I = 2 cos 3x2 cos 3x5. On [0, pi], cos 3x is orthogonal to the
   constant, cos x and sin x, so I has no k = 1 component. The selfcheck measures |corr| < 0.01 with every k = 1
   column of the pair.
2. **freq3_pair uses freq2_pair's A** (`weights_from: freq2_pair`): the same additive features, shapes and weights,
   bitwise. The prompt's "same A" is read literally, so the two tasks differ only in the frequency of I. Its data
   stream is its own, keyed by its name.
3. **Reference.** tau and the margin come from one reference pass over the 7 tasks, stored in
   `results/outclass_main/reference.json`. For the six reused tasks they equal `results/power/reference.json`
   exactly (selfcheck).
4. **The oracle label is added** because the topology list asks for it. The structure study's label order decides
   which label names a shared run (oracle before detected).
5. **Mismatched avoids both the detected and the true groups.** The prompt says "never joining two members of a
   group" with the count taken from detected. If a detection were wrong, a list built only from the detected groups
   could join true group members and inflate O4. With exact detections the two coincide, and the list equals
   `src.structure.topology.mismatched_list` (selfcheck). The stream is `topologies.mismatched_seed` (20261128) with
   the name `{task}|seed{seed}`. If no list exists in 1000 draws, the label is left out of that cell and the lock
   says so.
6. **Operationalization of O1–O4:**
   - A label's mean is taken over the seeds where it exists.
   - A task without any mismatched run meets neither O1 nor O4. This is conservative, and not expected with exact
     detections.
   - O2 is one-sided: a circuit above (b) counts as within.
   - O3 is strict: detected > ring.
   - A 1e-9 allowance absorbs float rounding at the thresholds.
7. **(b) and HGB are computed and frozen at lock time,** with the detections. The SVM is fitted by `main` before any
   circuit, because it needs minutes per (task, seed). None of them depends on a circuit result.
8. **Lock-time torch vs Qiskit.** Besides the selfcheck's lists (the detected-style list of every interaction task,
   the ring and random lists), the lock checks every planned list on task angles and stores the largest difference.
9. **The lock prints the git commands and runs none of them,** as the other locks do. The tag then points at the
   commit that holds the lock file.
10. **Repair config.** The repair config holds only its overrides (stage, results_dir, `train_override: {n_inits:
    3}`, repair rule, hardware); the loader builds the rest from the main config. The repair rule is per task: a
    task is repaired if its own O1 or O2 condition fails.
11. **Projection.** The lock and the final chat message project the run time from the structure study's main runs
    (`results/structure_main/runs.jsonl`: 8 qubits, 3000 points, recipe A, 4 workers): mean seconds per run by
    label, with oracle and detected using the oracle mean. Worst case: every run at 200 epochs, at the measured
    seconds per epoch.

## Fix to the power analysis (section 0, 2026-11-28)

`results/power/analysis.md`, table "Headroom per task", showed the values of the "additive only" setting under
"with detected groups (locked)" and the reverse. Cause: the values were taken in `SETTINGS` order (additive,
detected, true) under labels in another order (detected, additive, true).

- **Not affected:** the per-seed table, the locked F1 and F2 evaluation, the stored rows, and every real-task file.
- **Fix:** `src/power/analysis.py` builds the table from one list of (setting, label) pairs
  (`HEADROOM_COLUMNS`, `headroom_task_table`). A unit test and selfcheck 8 cover it.
- **Regenerate:** `python -m src.power.cli analyze`. It rewrites `results/power/analysis.md`, `analysis.json`,
  `tables/` and `figures/` from the stored rows, and needs the power lock only.

## Initialisation scan (diagnostic, 2026-11-28)

**Why.** In the out-of-class study the detected circuit reached the classical ceiling on raw_pair, raw_triple and
two_groups, whose interactions are products of factors antisymmetric about pi/2. It stayed far below the ceiling on
two tasks, although the detection was exact and a classical model with the same groups reaches 97–98%:

| task | detected | ceiling (b) |
|---|---|---|
| freq2_pair | 79.8 | 97.3 |
| nonmono_pair | 90.1 | 98.3 |

**Hypothesis (untested).** Both of these interactions contain a factor symmetric about pi/2 (cos 2x, (x - pi/2)^2),
which needs rotation angles near pi/2. The circuit starts at N(0, 0.1^2), where such an interaction has almost no
gradient. The scan tests whether the shortfall is an initialisation (optimisation) effect or a representability
limit; it does not test the hypothesis itself.

| What | Where |
|---|---|
| Config | `configs/outclass_initscan.yaml` (frozen once its lock exists) |
| Code | `src/outclass/initscan.py` (arms, starts, training, plan, runner), `initscan_rules.py` (W1–W5), `initscan_lock.py`, `initscan_selfcheck.py`, `initscan_analysis.py`; commands in `src/outclass/cli.py` |
| Results | `results/outclass_initscan/` (`trainings.jsonl`, one line per training; `analysis.md`) |
| Lock and tag | `lock/outclass_initscan_lock.json`, tag `outclass-initscan-v1` |

### Design

- **Reused, read only, from the out-of-class lock:**
  - the tasks and seeds 40–42;
  - the data (every training checks its data hash against `lock/outclass_lock.json`);
  - the frozen detections (the detector is not rerun);
  - the detected and mismatched lists;
  - the ceilings (b);
  - recipe A unchanged: Adam lr 0.05, batch 32, at most 200 epochs, patience 30 on the validation BCE, the head
    with PyTorch's default init.
- **Arms (start of the 32 quantum rotation parameters):**
  - small = N(0, 0.1^2), recipe A's own start;
  - medium = N(0, 1.0^2);
  - wide = U[-pi, pi].
- **Initialisations.** Every arm runs 3 per (task, seed, topology). The selected one has the lowest validation loss,
  the earliest on ties (`src.vqc.choose_init`). Init seed j = seed + j × 1000 (`src.vqc.init_seed`), the rule of the
  earlier multi-initialization runs.
- **Cells:**
  - freq2_pair and nonmono_pair × seeds 40–42 × {detected, mismatched} × 3 arms;
  - control: raw_pair × seeds 40–42 × detected × 3 arms.

  That is 15 (task, seed, topology) cells × 3 arms × 3 initialisations = **135 trainings**.
- **Every initialisation is recorded,** one line per training: validation loss and accuracy, test accuracy, best
  epoch, epochs run, whether it hit the epoch limit, the epoch-1 and mean gradient norm of the quantum parameters,
  the per-epoch history and the initial quantum parameters.

### Locked reading rules (verbatim)

They decide the wording of the conclusion; they are not predictions of an outcome. They are written into the lock
before any training.

For each of freq2_pair and nonmono_pair, with means over the three seeds of the selected (best-of-3) test accuracy,
ceiling = classical ceiling (b) from the outclass lock, small/medium/wide = arm of detected:

- **W1 (initialisation-limited):** max(medium, wide) >= small + 5.0 points and max(medium, wide) >= ceiling - 5.0
  points.
- **W2 (partly initialisation-limited):** max(medium, wide) >= small + 5.0 points but max(medium, wide) < ceiling -
  5.0 points.
- **W3 (not initialisation-limited):** max(medium, wide) < small + 5.0 points.
- **W4 (placement still matters under wide initialisation):** per task, for the arm that gave max(medium, wide) of
  detected, detected exceeds mismatched in the same arm by at least 3.0 points; if not, say that wide
  initialisation helps any CNOT placement and not specifically the detected one.
- **W5 (control):** on raw_pair, detected in the medium and wide arms is within 2.0 points of detected in the small
  arm.

`src/outclass/initscan_rules.py` evaluates them. The paragraph per task comes from `reading_text`, which is frozen
in the lock.

### Commands

```bash
python -m pytest -q
python -m src.outclass.cli initscan-selfcheck       # about 35 s; prints the cell and training counts and the ETA
# commit the code
python -m src.outclass.cli initscan-lock            # seconds; then the git add / commit / tag commands it prints
python -m src.outclass.cli initscan --workers 4     # the 135 trainings; resumable (Ctrl+C, then the same command)
python -m src.outclass.cli initscan-status
python -m src.outclass.cli initscan-analyze
```

### Decisions made in the build

Change these only with the user's approval.

1. **The same init seeds in every arm.** For one (seed, j), every arm has the same head init and batch order, and
   only the rotation start differs (common random numbers, so arm differences are paired). The medium start is the
   small start's normal draws times 10.
2. **How the starts are built** (`init_model`):
   - Normal arms are `VQC(n, L, edges, sd)` after `torch.manual_seed(init seed)` in a forked RNG, exactly as
     `src.vqc.train_one` builds them.
   - The uniform arm builds the same `VQC(..., 1.0)`, so the head init consumes the same draws, then overwrites
     theta and phi with `low + (high - low) * torch.rand(...)` from the same RNG. Values lie in [-pi, pi).
3. **Training uses the existing code where it can.**
   - Normal arms call `src.vqc.train_one` itself, with `train.init_std` set to the arm's SD.
   - The uniform arm needs a different start, which `train_one` cannot take, so it uses `fit_model`, a copy of
     `train_one`'s loop that takes a ready model. `src/vqc.py` is unchanged.
   - The selfcheck and a unit test show that `fit_model` on the small start reproduces `train_one` bitwise:
     every returned number and the per-epoch history.
4. **One job = one training, written at once,** with the initialisation index as the outer loop, so every cell gets
   its initialisation 0 first.
5. **Reproduction of outclass_main.** Initialisation 0 of the small arm is outclass_main's single run: same init
   seed, list, data and recipe. The selfcheck shows the start is bitwise identical on freq2_pair seed 40 detected,
   and that all 15 planned cells have a stored run with that init seed, list and data hash. The analysis compares
   the trained result too (test accuracy, validation loss, epochs, best epoch, history) and says so if any cell
   differs.
6. **Rule details that the wording leaves open:**
   - Ties between medium and wide go to medium, the earlier arm in config order.
   - W5's "within 2.0 points" is two-sided: |arm - small| <= 2.0.
   - A rule whose inputs miss a seed or an initialisation is reported as not evaluable, with the reason.
   - A 1e-9 allowance absorbs float rounding.
7. **W4 wording when it fails.** If W1 or W2 holds, the text is the prompt's: the start "helps any CNOT placement
   and not specifically the detected one". If W3 holds, that sentence would claim a help that did not happen, so the
   text says instead that the start did not help detected either, and that W4 then says nothing about other
   placements.
8. **The lock prints the git commands and runs none of them.** The tag then lands on the commit that holds the lock
   file.
9. **ETA.** One training is assumed to take as long as outclass_main's single run of the same task and topology.
   Wider starts can run longer, up to the worst case of every training reaching 200 epochs.
10. **The out-of-class selfcheck record is older than the code.** The new modules change the out-of-class code hash,
    so `results/outclass_main/outclass_selfcheck.json` now names an older one. That record was not rerun, to leave
    the existing results untouched. The initialisation scan does not need it. `main`, `status` and `repair` of the
    out-of-class block would ask for `python -m src.outclass.cli selfcheck` again (about 40 s).

