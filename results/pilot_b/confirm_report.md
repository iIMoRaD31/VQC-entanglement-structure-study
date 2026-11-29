# Confirmation report

Config `configs/pilot_b.yaml`, results `results/pilot_b`, recipe hash `205b9b5efe91`. Runs present: 42 of 42 planned.

Recipes compared:

- **pilot_b** (`configs/pilot_b.yaml`): Adam, lr 0.05, batch 32, at most 200 epochs, early stopping on the validation BCE with patience 30 and best-weight restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init, 1 initialization per run
- **pilot** (`configs/pilot.yaml`): Adam, lr 0.05, batch 32, at most 100 epochs, early stopping on the validation BCE with patience 10 and best-weight restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init, 1 initialization per run

Seeds in every column: [100, 101, 102] (in this order).

## 1. Per cell (test accuracy in %, per seed, then mean ± SD)

| task | rung | recipe | test acc per seed | mean ± SD | best epoch per seed | epochs run per seed | hit max_epochs per seed |
|---|---|---|---|---|---|---|---|
| int_1 | 0 | pilot_b | 100.0 / 100.0 / 100.0 | 100.0 ± 0.0 | 149 / 196 / 115 | 179 / 200 / 145 | no / yes / no |
| int_1 | 0 | pilot | not run |  |  |  |  |
| int_3 | 0 | pilot_b | 78.9 / 82.2 / 80.9 | 80.7 ± 1.7 | 1 / 21 / 30 | 31 / 51 / 60 | no / no / no |
| int_3 | 0 | pilot | not run |  |  |  |  |
| int_3 | 2 | pilot_b | 100.0 / 100.0 / 100.0 | 100.0 ± 0.0 | 186 / 193 / 124 | 200 / 200 / 154 | yes / yes / no |
| int_3 | 2 | pilot | not run |  |  |  |  |
| int_4 | 3 | pilot_b | 100.0 / 100.0 / 100.0 | 100.0 ± 0.0 | 197 / 168 / 194 | 200 / 198 / 200 | yes / no / yes |
| int_4 | 3 | pilot | 100.0 / 100.0 / 100.0 | 100.0 ± 0.0 | 93 / 61 / 85 | 100 / 71 / 95 | yes / no / no |
| int_5 | 0 | pilot_b | 87.6 / 85.2 / 86.8 | 86.5 ± 1.2 | 16 / 18 / 18 | 46 / 48 / 48 | no / no / no |
| int_5 | 0 | pilot | not run |  |  |  |  |
| int_5 | 4 | pilot_b | 100.0 / 100.0 / 100.0 | 100.0 ± 0.0 | 125 / 183 / 186 | 155 / 200 / 200 | no / yes / yes |
| int_5 | 4 | pilot | not run |  |  |  |  |
| int_6 | 0 | pilot_b | 88.3 / 88.4 / 86.9 | 87.9 ± 0.8 | 25 / 21 / 16 | 55 / 51 / 46 | no / no / no |
| int_6 | 0 | pilot | 88.0 / 88.4 / 86.9 | 87.8 ± 0.8 | 6 / 21 / 16 | 16 / 31 / 26 | no / no / no |
| int_6 | 5 | pilot_b | 100.0 / 100.0 / 100.0 | 100.0 ± 0.0 | 188 / 189 / 199 | 200 / 200 / 200 | yes / yes / yes |
| int_6 | 5 | pilot | 87.2 / 88.3 / 99.8 | 91.8 ± 7.0 | 7 / 3 / 80 | 17 / 13 / 90 | no / no / no |
| int_6 | 9 | pilot_b | 90.9 / 92.9 / 93.3 | 92.4 ± 1.3 | 40 / 64 / 67 | 70 / 94 / 97 | no / no / no |
| int_6 | 9 | pilot | 90.9 / 92.8 / 83.4 | 89.0 ± 5.0 | 40 / 23 / 6 | 50 / 33 / 16 | no / no / no |
| int_7 | 0 | pilot_b | 91.3 / 91.4 / 91.4 | 91.4 ± 0.1 | 17 / 47 / 39 | 47 / 77 / 69 | no / no / no |
| int_7 | 0 | pilot | not run |  |  |  |  |
| int_7 | 6 | pilot_b | 99.9 / 99.9 / 100.0 | 99.9 ± 0.1 | 197 / 105 / 158 | 200 / 135 / 188 | yes / no / no |
| int_7 | 6 | pilot | not run |  |  |  |  |
| int_8 | 6 | pilot_b | 48.7 / 50.8 / 52.4 | 50.6 ± 1.9 | 12 / 2 / 9 | 42 / 32 / 39 | no / no / no |
| int_8 | 6 | pilot | 48.7 / 50.8 / 52.4 | 50.6 ± 1.9 | 12 / 2 / 9 | 22 / 12 / 19 | no / no / no |
| int_8 | 7 | pilot_b | 90.9 / 50.0 / 48.8 | 63.2 ± 24.0 | 192 / 2 / 9 | 200 / 32 / 39 | yes / no / no |
| int_8 | 7 | pilot | 91.3 / 50.0 / 48.8 | 63.4 ± 24.2 | 92 / 2 / 9 | 100 / 12 / 19 | yes / no / no |
| int_8 | 8 | pilot_b | 95.6 / 47.0 / 90.8 | 77.8 ± 26.8 | 152 / 30 / 100 | 182 / 60 / 130 | no / no / no |
| int_8 | 8 | pilot | 87.6 / 48.1 / 89.1 | 74.9 ± 23.3 | 53 / 14 / 86 | 63 / 24 / 96 | no / no / no |

## 2. Locked required-rung rule on the available cells (illustration only)

Illustration only: 3 pilot seeds and only the rungs run here; the locked rule in the main run uses the main seeds and every ladder rung. Rule: best = highest mean; tolerance = max(SD of the best rung, 0.5 pts); required = lowest-capability rung with mean >= best - tolerance; best mean < 55% = not learned. A rung enters only if all 3 seeds are present. Capability order from `results/pilot/capability.json`.

| task | recipe | rungs used | predicted rung | best rung | best mean ± SD | tolerance (pts) | required rung |
|---|---|---|---|---|---|---|---|
| int_3 | pilot_b | 0, 2 | 2 | 2 | 100.0 ± 0.0 | 0.50 | 2 |
| int_3 | pilot | none complete | 2 |  |  |  |  |
| int_5 | pilot_b | 0, 4 | 4 | 4 | 100.0 ± 0.0 | 0.50 | 4 |
| int_5 | pilot | none complete | 4 |  |  |  |  |
| int_6 | pilot_b | 0, 5, 9 | 5 | 5 | 100.0 ± 0.0 | 0.50 | 5 |
| int_6 | pilot | 0, 5, 9 | 5 | 5 | 91.8 ± 7.0 | 6.98 | 0 |
| int_7 | pilot_b | 0, 6 | 6 | 6 | 99.9 ± 0.1 | 0.50 | 6 |
| int_7 | pilot | none complete | 6 |  |  |  |  |

## 3. Timing of these runs

Seconds per epoch: mean 3.27 (min 2.45, max 4.84); epochs per run (all 1 initialization(s)): mean 119.0, max 200; data and evaluation overhead per run 1.4 s; 42 runs, made with [4] concurrent worker(s).

## 4. Projected main run by cell class

Each cell (task, rung) of a main block is classed by its rung relative to the task's predicted rung: below (rungs < r-1), at (rung r-1), above (rungs > r-1); the predicted rung is 0 for int_1 and add_curved, so they have no 'below' cells. Each class's mean epochs per run in the pilot (pilot runs of the block's own tasks only) is applied to that class's cells; seconds per epoch are measured on pilot runs made with 4 concurrent workers.

### Confirmatory block (`configs/main.yaml`, 1 initialization per run), from `results/pilot_b`

| cell class | cells in block | runs | pilot_b cells used | pilot_b runs | epochs per run: mean (min-max) |
|---|---|---|---|---|---|
| below | 21 | 105 | int_3 rung 0, int_5 rung 0, int_6 rung 0, int_7 rung 0 | 12 | 52 (31-77) |
| at | 8 | 40 | int_1 rung 0, int_3 rung 2, int_4 rung 3, int_5 rung 4, int_6 rung 5, int_7 rung 6 | 18 | 186 (135-200) |
| above | 51 | 255 | int_6 rung 9 | 3 | 87 (70-97) |

400 runs; seconds per epoch from the 33 pilot_b runs made with 4 concurrent workers: 3.41 s per epoch, 1.7 s overhead per run.

| basis | 1 worker (h) | 2 workers (h) | 4 workers (h) |
|---|---|---|---|
| class means | 33.5 | 16.8 | 8.4 |
| every run at its class minimum | 25.3 | 12.7 | 6.3 |
| every run at its class maximum | 38.9 | 19.5 | 9.7 |

Hours = runs x seconds per run / workers (perfect scaling assumed). This machine has 2 physical cores and 4 logical CPUs. Worker counts above 2 (4) use hyperthreads: the step from 2 to 4 workers is expected to give little, so read those columns as optimistic. Per-run times were measured with 4 concurrent worker(s); runs that share cores are slower than runs alone, so the columns with fewer workers than that are pessimistic.

### Exploratory block (`configs/main_int8.yaml`) at n_inits 3 and max_epochs 200, from `results/pilot_c` (each initialization's epochs capped at 200: with the same seeds, the first 200 epochs are identical)

No pilot_c runs of these tasks yet.

### Exploratory block (`configs/main_int8.yaml`) at n_inits 3 and max_epochs 400, from `results/pilot_c`

No pilot_c runs of these tasks yet.

Uncertainty: each class mean rests on 3 pilot seeds of the few cells listed, the main blocks' tasks and seeds differ from them, and perfect scaling is assumed, so these hours are a rough guide; the minimum and maximum rows show the spread seen in the pilot, not bounds on the main run.

