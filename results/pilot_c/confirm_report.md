# Confirmation report

Config `configs/pilot_c.yaml`, results `results/pilot_c`, recipe hash `03f291bad0be`. Runs present: 9 of 9 planned.

Recipes compared:

- **pilot_c** (`configs/pilot_c.yaml`): Adam, lr 0.05, batch 32, at most 400 epochs, early stopping on the validation BCE with patience 30 and best-weight restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init, 3 initializations per run (the lowest validation loss is kept)
- **pilot** (`configs/pilot.yaml`): Adam, lr 0.05, batch 32, at most 100 epochs, early stopping on the validation BCE with patience 10 and best-weight restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init, 1 initialization per run
- **pilot_b** (`configs/pilot_b.yaml`): Adam, lr 0.05, batch 32, at most 200 epochs, early stopping on the validation BCE with patience 30 and best-weight restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init, 1 initialization per run

Seeds in every column: [100, 101, 102] (in this order).

## 1. Per cell (test accuracy in %, per seed, then mean ± SD)

| task | rung | recipe | test acc per seed | mean ± SD | best epoch per seed | epochs run per seed | hit max_epochs per seed |
|---|---|---|---|---|---|---|---|
| int_8 | 6 | pilot_c | 48.7 / 49.2 / 52.4 | 50.1 ± 2.0 | 12 / 2 / 9 | 42 / 32 / 39 | no / no / no |
| int_8 | 6 | pilot | 48.7 / 50.8 / 52.4 | 50.6 ± 1.9 | 12 / 2 / 9 | 22 / 12 / 19 | no / no / no |
| int_8 | 6 | pilot_b | 48.7 / 50.8 / 52.4 | 50.6 ± 1.9 | 12 / 2 / 9 | 42 / 32 / 39 | no / no / no |
| int_8 | 7 | pilot_c | 94.4 / 95.7 / 94.6 | 94.9 ± 0.7 | 229 / 210 / 168 | 259 / 240 / 198 | no / no / no |
| int_8 | 7 | pilot | 91.3 / 50.0 / 48.8 | 63.4 ± 24.2 | 92 / 2 / 9 | 100 / 12 / 19 | yes / no / no |
| int_8 | 7 | pilot_b | 90.9 / 50.0 / 48.8 | 63.2 ± 24.0 | 192 / 2 / 9 | 200 / 32 / 39 | yes / no / no |
| int_8 | 8 | pilot_c | 95.6 / 92.1 / 96.2 | 94.6 ± 2.2 | 152 / 146 / 270 | 182 / 176 / 300 | no / no / no |
| int_8 | 8 | pilot | 87.6 / 48.1 / 89.1 | 74.9 ± 23.3 | 53 / 14 / 86 | 63 / 24 / 96 | no / no / no |
| int_8 | 8 | pilot_b | 95.6 / 47.0 / 90.8 | 77.8 ± 26.8 | 152 / 30 / 100 | 182 / 60 / 130 | no / no / no |

## 2. Locked required-rung rule on the available cells (illustration only)

Illustration only: 3 pilot seeds and only the rungs run here; the locked rule in the main run uses the main seeds and every ladder rung. Rule: best = highest mean; tolerance = max(SD of the best rung, 0.5 pts); required = lowest-capability rung with mean >= best - tolerance; best mean < 55% = not learned. A rung enters only if all 3 seeds are present. Capability order from `results/pilot/capability.json`.

| task | recipe | rungs used | predicted rung | best rung | best mean ± SD | tolerance (pts) | required rung |
|---|---|---|---|---|---|---|---|
| int_8 | pilot_c | 6, 7, 8 | 7 | 7 | 94.9 ± 0.7 | 0.70 | 7 |
| int_8 | pilot | 6, 7, 8 | 7 | 8 | 74.9 ± 23.3 | 23.25 | 7 |
| int_8 | pilot_b | 6, 7, 8 | 7 | 8 | 77.8 ± 26.8 | 26.78 | 7 |

## 3. Initializations per run (validation only; * = kept)

Escape epoch = first epoch with validation accuracy >= 0.6 ("never" if none).

| task | rung | seed | kept init | val loss per init | val acc per init (%) | escape epoch per init | best epoch per init | epochs per init | hit max_epochs per init |
|---|---|---|---|---|---|---|---|---|---|
| int_8 | 6 | 100 | 0 | 0.6925* / 0.6929 / 0.6927 | 51.8 / 48.0 / 52.2 | never / never / never | 12 / 9 / 10 | 42 / 39 / 40 | no / no / no |
| int_8 | 6 | 101 | 1 | 0.6914 / 0.6884* / 0.6894 | 51.4 / 54.4 / 52.6 | never / never / never | 2 / 2 / 10 | 32 / 32 / 40 | no / no / no |
| int_8 | 6 | 102 | 0 | 0.6882* / 0.6906 / 0.6889 | 54.0 / 52.2 / 53.2 | never / never / never | 9 / 64 / 62 | 39 / 94 / 92 | no / no / no |
| int_8 | 7 | 100 | 0 | 0.2048* / 0.6938 / 0.2407 | 94.0 / 51.4 / 93.4 | 23 / never / 11 | 229 / 6 / 106 | 259 / 36 / 136 | no / no / no |
| int_8 | 7 | 101 | 1 | 0.6922 / 0.2172* / 0.6901 | 50.8 / 96.6 / 53.2 | never / 27 / never | 2 / 210 / 35 | 32 / 240 / 65 | no / no / no |
| int_8 | 7 | 102 | 2 | 0.6895 / 0.6893 / 0.2137* | 56.2 / 53.4 / 96.4 | never / never / 38 | 9 / 22 / 168 | 39 / 52 / 198 | no / no / no |
| int_8 | 8 | 100 | 0 | 0.2344* / 0.2581 / 0.6931 | 95.4 / 92.8 / 51.0 | 5 / 2 / never | 152 / 89 / 20 | 182 / 119 / 50 | no / no / no |
| int_8 | 8 | 101 | 1 | 0.6872 / 0.2359* / 0.6884 | 50.4 / 93.8 / 53.8 | never / 7 / never | 30 / 146 / 25 | 60 / 176 / 55 | no / no / no |
| int_8 | 8 | 102 | 1 | 0.2569 / 0.1767* / 0.2095 | 93.2 / 97.0 / 95.4 | 3 / 9 / 5 | 100 / 270 / 197 | 130 / 300 / 227 | no / no / no |

## 4. Timing of these runs

Seconds per epoch: mean 4.76 (min 3.65, max 5.23); epochs per run (all 3 initialization(s)): mean 311.8, max 657; data and evaluation overhead per run 6.5 s; 9 runs, made with [4] concurrent worker(s).

## 5. Projected main run by cell class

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

| cell class | cells in block | runs | pilot_c cells used | pilot_c runs | epochs per run: mean (min-max) |
|---|---|---|---|---|---|
| below | 7 | 35 | int_8 rung 6 | 3 | 150 (104-225) |
| at | 1 | 5 | int_8 rung 7 | 3 | 319 (289-372) |
| above | 2 | 10 | int_8 rung 8 | 3 | 391 (291-530) |

50 runs; seconds per epoch from the 9 pilot_c runs made with 4 concurrent workers: 4.76 s per epoch, 6.5 s overhead per run.

| basis | 1 worker (h) | 2 workers (h) | 4 workers (h) |
|---|---|---|---|
| class means | 14.3 | 7.2 | 3.6 |
| every run at its class minimum | 10.7 | 5.3 | 2.7 |
| every run at its class maximum | 20.0 | 10.0 | 5.0 |

Hours = runs x seconds per run / workers (perfect scaling assumed). This machine has 2 physical cores and 4 logical CPUs. Worker counts above 2 (4) use hyperthreads: the step from 2 to 4 workers is expected to give little, so read those columns as optimistic. Per-run times were measured with 4 concurrent worker(s); runs that share cores are slower than runs alone, so the columns with fewer workers than that are pessimistic.

### Exploratory block (`configs/main_int8.yaml`) at n_inits 3 and max_epochs 400, from `results/pilot_c`

| cell class | cells in block | runs | pilot_c cells used | pilot_c runs | epochs per run: mean (min-max) |
|---|---|---|---|---|---|
| below | 7 | 35 | int_8 rung 6 | 3 | 150 (104-225) |
| at | 1 | 5 | int_8 rung 7 | 3 | 352 (289-431) |
| above | 2 | 10 | int_8 rung 8 | 3 | 433 (291-657) |

50 runs; seconds per epoch from the 9 pilot_c runs made with 4 concurrent workers: 4.76 s per epoch, 6.5 s overhead per run.

| basis | 1 worker (h) | 2 workers (h) | 4 workers (h) |
|---|---|---|---|
| class means | 15.1 | 7.5 | 3.8 |
| every run at its class minimum | 10.7 | 5.3 | 2.7 |
| every run at its class maximum | 22.0 | 11.0 | 5.5 |

Hours = runs x seconds per run / workers (perfect scaling assumed). This machine has 2 physical cores and 4 logical CPUs. Worker counts above 2 (4) use hyperthreads: the step from 2 to 4 workers is expected to give little, so read those columns as optimistic. Per-run times were measured with 4 concurrent worker(s); runs that share cores are slower than runs alone, so the columns with fewer workers than that are pessimistic.

Uncertainty: each class mean rests on 3 pilot seeds of the few cells listed, the main blocks' tasks and seeds differ from them, and perfect scaling is assumed, so these hours are a rough guide; the minimum and maximum rows show the spread seen in the pilot, not bounds on the main run.

