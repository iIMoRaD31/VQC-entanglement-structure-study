# Structure pilot report (configs/structure_pilot.yaml)

Seeds [900, 901]; tasks pair_67, rand_4, rand_5; topologies none, oracle, detected, mismatched, ring. Recipe: Adam lr 0.05, batch 32, at most 200 epochs, patience 30 on validation BCE with best-weight restore, quantum parameters ~ N(0, 0.1^2), 1 initialization(s). Accuracies in %.

## 1. Self-checks

| check | result | detail | seconds |
|---|---|---|---|
| 1_simulator_vs_qiskit_explicit_lists | PASS | max |diff| 3.55e-15 over 66 lists (tolerance 1e-08) | 2 |
| 2_task_generator | PASS |  | 17 |
| 3_topology_builder | PASS |  | 0 |
| 4_detector_benchmark | PASS | 16 of 16 exact (need 14) | 111 |

Detector benchmark (one random structure per row, training split only):

| structure | true groups | detected groups | exact | accepted (mean improvement) | seconds |
|---|---|---|---|---|---|
| bench_2-2-2_0 | {1,7} {2,3} {4,5} | {1,7} {2,3} {4,5} | yes | {2,3} 0.1026; {4,5} 0.1248; {1,7} 0.1808 | 35 |
| bench_2-2-2_1 | {0,3} {1,4} {2,7} | {0,3} {1,4} {2,7} | yes | {1,4} 0.1184; {2,7} 0.1172; {0,3} 0.1749 | 35 |
| bench_2-2_0 | {1,7} {5,6} | {1,7} {5,6} | yes | {5,6} 0.1810; {1,7} 0.2659 | 27 |
| bench_2-2_1 | {0,6} {1,3} | {0,6} {1,3} | yes | {1,3} 0.1689; {0,6} 0.2504 | 28 |
| bench_2_0 | {1,6} | {1,6} | yes | {1,6} 0.4186 | 18 |
| bench_2_1 | {4,6} | {4,6} | yes | {4,6} 0.4432 | 17 |
| bench_3-2-2_0 | {0,5} {1,4,6} {3,7} | {0,5} {1,4,6} {3,7} | yes | {3,7} 0.1027; {0,5} 0.1242; {1,4,6} 0.1629 | 33 |
| bench_3-2-2_1 | {0,4} {2,3,7} {5,6} | {0,4} {2,3,7} {5,6} | yes | {0,4} 0.0894; {5,6} 0.1103; {2,3,7} 0.1579 | 33 |
| bench_3-2_0 | {2,4,7} {5,6} | {2,4,7} {5,6} | yes | {5,6} 0.1667; {2,4,7} 0.2421 | 24 |
| bench_3-2_1 | {0,2} {4,6,7} | {0,2} {4,6,7} | yes | {0,2} 0.1785; {4,6,7} 0.2489 | 22 |
| bench_3-2_2 | {0,1,6} {4,7} | {0,1,6} {4,7} | yes | {4,7} 0.1635; {0,1,6} 0.2413 | 23 |
| bench_3-2_3 | {1,2,7} {3,6} | {1,2,7} {3,6} | yes | {1,2,7} 0.1752; {3,6} 0.2250 | 22 |
| bench_3-3_0 | {0,1,4} {3,5,6} | {0,1,4} {3,5,6} | yes | {0,1,4} 0.1831; {3,5,6} 0.2228 | 24 |
| bench_3-3_1 | {0,5,6} {2,4,7} | {0,5,6} {2,4,7} | yes | {0,5,6} 0.1559; {2,4,7} 0.2439 | 24 |
| bench_3_0 | {2,3,4} | {2,3,4} | yes | {2,3,4} 0.3945 | 15 |
| bench_3_1 | {3,4,7} | {3,4,7} | yes | {3,4,7} 0.3962 | 14 |

## 2. Detector check (classical only)

| expectation (reported, not enforced) | met in | of |
|---|---|---|
| int_2: exact structure | 5 | 5 |
| int_3: exact structure | 5 | 5 |
| int_1: no interaction found | 5 | 5 |
| add_curved: no interaction found | 5 | 5 |
| int_4: blind (true group not recovered) | 5 | 5 |
| int_5: blind (true group not recovered) | 5 | 5 |
| int_6: blind (true group not recovered) | 5 | 5 |
| int_7: blind (true group not recovered) | 5 | 5 |
| int_8: blind (true group not recovered) | 5 | 5 |
| the 12 structure tasks: exact structure | 60 | 60 |

Structure tasks per seed (exact recoveries; the main seeds' detections become the locked 'detected' lists):

| seed | exact | of | not exact |
|---|---|---|---|
| 10 | 12 | 12 | - |
| 11 | 12 | 12 | - |
| 12 | 12 | 12 | - |
| 900 | 12 | 12 | - |
| 901 | 12 | 12 | - |

Interaction-order profile, mean test accuracy over the checked seeds (%):

| family | task | seeds | order 1 | order <= 2 | order <= 3 | HGB |
|---|---|---|---|---|---|---|
| main_study | add_curved | 5 | 99.9 | 99.8 | 98.4 | 97.1 |
| main_study | int_1 | 5 | 99.9 | 99.9 | 99.9 | 98.6 |
| main_study | int_2 | 5 | 76.9 | 99.9 | 99.5 | 97.9 |
| main_study | int_3 | 5 | 80.2 | 80.5 | 99.0 | 92.7 |
| main_study | int_4 | 5 | 82.8 | 82.9 | 82.7 | 83.4 |
| main_study | int_5 | 5 | 86.0 | 85.9 | 85.8 | 85.5 |
| main_study | int_6 | 5 | 88.0 | 87.6 | 87.9 | 88.0 |
| main_study | int_7 | 5 | 91.0 | 90.7 | 90.6 | 90.7 |
| main_study | int_8 | 5 | 49.4 | 49.9 | 49.7 | 50.8 |
| structure | pair_01 | 5 | 77.2 | 99.8 | 99.6 | 98.0 |
| structure | pair_02 | 5 | 75.9 | 99.8 | 99.4 | 98.0 |
| structure | pair_05 | 5 | 76.8 | 99.5 | 99.7 | 98.0 |
| structure | pair_67 | 5 | 76.8 | 99.9 | 99.6 | 97.5 |
| structure | rand_1 | 5 | 76.9 | 99.8 | 99.5 | 97.6 |
| structure | rand_2 | 5 | 77.5 | 99.9 | 99.5 | 95.2 |
| structure | rand_3 | 5 | 78.5 | 100.0 | 99.5 | 95.3 |
| structure | rand_4 | 5 | 80.5 | 80.7 | 99.1 | 93.6 |
| structure | rand_5 | 5 | 78.1 | 87.0 | 99.4 | 91.5 |
| structure | rand_6 | 5 | 78.4 | 78.0 | 99.2 | 88.6 |
| structure | rand_7 | 5 | 81.8 | 91.0 | 99.5 | 93.8 |
| structure | rand_8 | 5 | 77.2 | 87.3 | 99.4 | 90.5 |

Every row: `results/structure_pilot/detector_check.md`.

## 3. Approximation of arbitrary boundaries

| family | boundaries | additive (order 1) (%) | order <= 2 (%) | order <= 3 (%) | HistGradientBoosting (%) |
|---|---|---|---|---|---|
| sparse | 10 | 92.4 ± 5.3 | 96.2 ± 2.8 | 97.8 ± 1.1 | 97.7 ± 0.8 |
| dense | 10 | 91.0 ± 2.3 | 94.2 ± 1.4 | 96.6 ± 0.8 | 95.8 ± 0.6 |

Every boundary: `results/structure_pilot/approx_table.md`.

## 4. Pilot accuracy per task and topology

Labels that use the same list on a seed are one run (listed under 'shares the run with', with the number of seeds). Capability: mean Meyer-Wallach Q of the list (ansatz only), averaged over the seeds' lists.

| task | topology | CNOTs | capability Q | shares the run with | seed 900 | seed 901 | mean ± SD (%) |
|---|---|---|---|---|---|---|---|
| pair_67 | none | 0 | 0.000 | - | 77.3 | 76.3 | 76.8 ± 0.7 |
| pair_67 | oracle | 1 | 0.095 | detected (2/2) | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_67 | detected | 1 | 0.095 | oracle (2/2) | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_67 | mismatched | 1 | 0.093 | - | 77.9 | 77.4 | 77.6 ± 0.4 |
| pair_67 | ring | 8 | 0.930 | - | 87.2 | 83.4 | 85.3 ± 2.7 |
| pair_67 | (classical lr) |  |  |  | 77.0 | 76.5 | 76.8 ± 0.4 |
| pair_67 | (classical svm) |  |  |  | 99.8 | 99.6 | 99.7 ± 0.1 |
| pair_67 | (classical additive) |  |  |  | 77.6 | 75.6 | 76.6 ± 1.4 |
| rand_4 | none | 0 | 0.000 | - | 81.9 | 82.5 | 82.2 ± 0.4 |
| rand_4 | oracle | 2 | 0.228 | detected (2/2) | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_4 | detected | 2 | 0.228 | oracle (2/2) | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_4 | mismatched | 2 | 0.228 | - | 82.5 | 82.7 | 82.6 ± 0.1 |
| rand_4 | ring | 8 | 0.930 | - | 83.7 | 89.0 | 86.3 ± 3.7 |
| rand_4 | (classical lr) |  |  |  | 81.9 | 82.4 | 82.1 ± 0.4 |
| rand_4 | (classical svm) |  |  |  | 99.5 | 99.7 | 99.6 ± 0.1 |
| rand_4 | (classical additive) |  |  |  | 81.5 | 82.0 | 81.7 ± 0.4 |
| rand_5 | none | 0 | 0.000 | - | 76.4 | 78.4 | 77.4 ± 1.4 |
| rand_5 | oracle | 3 | 0.316 | detected (2/2) | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_5 | detected | 3 | 0.316 | oracle (2/2) | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_5 | mismatched | 3 | 0.289 | - | 76.8 | 78.3 | 77.6 ± 1.1 |
| rand_5 | ring | 8 | 0.930 | - | 83.6 | 78.3 | 81.0 ± 3.7 |
| rand_5 | (classical lr) |  |  |  | 76.9 | 77.4 | 77.2 ± 0.4 |
| rand_5 | (classical svm) |  |  |  | 98.9 | 98.9 | 98.9 ± 0.0 |
| rand_5 | (classical additive) |  |  |  | 76.6 | 76.6 | 76.6 ± 0.0 |

## 5. Oracle versus the other topologies

Tolerance = max(SD of the best topology over the 2 pilot seeds, 0.5 points). With 2 seeds the SD is a weak estimate. Differences are paired by seed (oracle minus the other, points).

| task | best | tolerance (pts) | oracle within tolerance of best | oracle minus ... | detected = oracle (seeds) |
|---|---|---|---|---|---|
| pair_67 | oracle | 0.50 | yes | none: +23.2 (oracle higher); detected: +0.0 (within tolerance); mismatched: +22.3 (oracle higher); ring: +14.7 (oracle higher) | 2/2 |
| rand_4 | oracle | 0.50 | yes | none: +17.8 (oracle higher); detected: +0.0 (within tolerance); mismatched: +17.4 (oracle higher); ring: +13.7 (oracle higher) | 2/2 |
| rand_5 | oracle | 0.50 | yes | none: +22.6 (oracle higher); detected: +0.0 (within tolerance); mismatched: +22.4 (oracle higher); ring: +19.0 (oracle higher) | 2/2 |

## 6. Trainability

Runs grouped by the first label they stand for.

| topology | runs | mean epochs | epochs range | mean best epoch | hit max_epochs | best epoch <= 2 | mean gradient norm (quantum) |
|---|---|---|---|---|---|---|---|
| none | 6 | 53 | 33-93 | 23 | 0 | 0 | 0.1309 |
| oracle | 6 | 196 | 186-200 | 179 | 4 | 0 | 0.1753 |
| mismatched | 6 | 52 | 33-73 | 22 | 0 | 0 | 0.1354 |
| ring | 6 | 76 | 45-107 | 46 | 0 | 0 | 0.5635 |

## 7. Seconds per epoch and the projected main run

Main plan (configs/structure_main.yaml): 36 (task, seed) cells, 213 distinct runs, 1 initialization(s) per run (pilot: 1; per-run times scaled by 1). Classes: none; matched (oracle, detected); unmatched (mismatched, chain_same_count); ring; complete. A shared run counts once, under its first label.

| class | main runs | pilot runs | s per epoch | mean epochs | s per run | 1 worker (h) | 2 workers (h) | 4 workers (h) |
|---|---|---|---|---|---|---|---|---|
| none | 36 | 6 | 3.55 | 53 | 196 | 2.0 | 1.0 | 0.5 |
| matched | 36 | 6 | 3.08 | 196 | 606 | 6.1 | 3.0 | 1.5 |
| unmatched | 69 | 6 | 3.34 | 52 | 176 | 3.4 | 1.7 | 0.8 |
| ring | 36 | 6 | 3.34 | 76 | 260 | 2.6 | 1.3 | 0.7 |
| complete (proxy: ring) | 36 | 6 | 3.34 | 76 | 260 | 2.6 | 1.3 | 0.7 |
| total (mean) | 213 |  |  |  |  | 16.6 | 8.3 | 4.2 |
| total (every run at its class's fastest / slowest pilot run) |  |  |  |  |  | 10.1 - 25.2 | 5.1 - 12.6 | 2.5 - 6.3 |

Hours = runs x seconds per run / workers (perfect scaling). Per-run times were measured with [4] concurrent worker(s). This machine has 2 physical cores and 4 logical CPUs: columns above 2 workers use hyperthreads and are optimistic; columns with fewer workers than were measured are pessimistic. The simulator applies a CNOT list as one permutation, so seconds per epoch barely depend on the list; the classes differ mainly in epochs.

## 8. Anything that went wrong

- oracle: 4 of 6 run(s) hit max_epochs (200)
- projection: class complete has no pilot runs; projected with ring's numbers
