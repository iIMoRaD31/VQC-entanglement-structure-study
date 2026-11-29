# Power study analysis (configs/power_sweep.yaml)

Lock: `lock/power_lock.json` (created 2026-11-27T11:05:24.850997+00:00). Sweep rows: 672 of 672; frequency check: 18 of 18 (task, seed) cells (native models), 18 (SVM). Accuracies in %.

## Locked predictions

| prediction | result | detail |
|---|---|---|
| D1 | PASS | exact in 12 of 12 cells (need >= 11) |
| D2 | FAIL | 30 of 96 null-task cells accepted a term (allowed <= 9) |
| F1 | PASS | freq2_pair: headroom +2.47 points (need >= 2.0) |
| F2 | PASS | freq_none +2.40; raw_pair +1.53; raw_triple +1.10; two_groups +0.93; nonmono_pair +1.97 points (allowed <= 3.0) |

Locked wording: **D1** at n = 3000, p = 0, w = 0.5 the detector recovers the exact structure in at least 11 of 12 (task, seed) cells. **D2** across all 96 null-task cells at most 9 accept any term. **F1** on freq2_pair the headroom is at least 2.0 points. **F2** on freq_none, raw_pair, raw_triple, two_groups and nonmono_pair the headroom is at most 3.0 points.

How the code evaluates them: **D1** count the (task, seed) cells of pair_02, rand_2, rand_4, rand_7 x seeds [20, 21, 22] (12 cells) at n_train = 3000, p = 0.0, w = 0.5 whose detected groups equal the true groups exactly; D1 holds if the count is >= 11. **D2** count the null-task cells (null_native, null_curved x seeds x every p x every n_train, 96 cells) in which the detector accepted at least one candidate; D2 holds if the count is <= 9. **F1** headroom of a (task, seed) = max(test accuracy at k = 2, k = 3) - test accuracy at k = 1, in points, of the native logistic model with the groups detected by the k = 1 detector on that seed (additive only if none was detected); a task's headroom is its mean over seeds [20, 21, 22]. F1 holds if freq2_pair's headroom is >= 2.0 points. **F2** the same headroom; F2 holds if each of freq_none, raw_pair, raw_triple, two_groups, nonmono_pair has headroom <= 3.0 points.

## Descriptive (not locked): detector power

Interaction tasks pair_02, rand_2, rand_4, rand_7, seeds [20, 21, 22]: 12 (task, seed) cells per (n_train, p, w). Entries: exact recoveries of 12.

| n_train | p | w = 0.50 | w = 0.25 | w = 0.10 |
|---|---|---|---|---|
| 200 | 0.00 | 10/12 | 6/12 | 6/12 |
| 200 | 0.10 | 2/12 | 2/12 | 1/12 |
| 200 | 0.20 | 4/12 | 1/12 | 0/12 |
| 200 | 0.30 | 2/12 | 0/12 | 0/12 |
| 500 | 0.00 | 11/12 | 11/12 | 10/12 |
| 500 | 0.10 | 3/12 | 5/12 | 2/12 |
| 500 | 0.20 | 5/12 | 3/12 | 0/12 |
| 500 | 0.30 | 4/12 | 1/12 | 0/12 |
| 1000 | 0.00 | 12/12 | 12/12 | 12/12 |
| 1000 | 0.10 | 8/12 | 5/12 | 3/12 |
| 1000 | 0.20 | 7/12 | 4/12 | 2/12 |
| 1000 | 0.30 | 5/12 | 3/12 | 1/12 |
| 3000 | 0.00 | 12/12 | 12/12 | 12/12 |
| 3000 | 0.10 | 12/12 | 10/12 | 4/12 |
| 3000 | 0.20 | 12/12 | 7/12 | 5/12 |
| 3000 | 0.30 | 10/12 | 7/12 | 2/12 |

Pair recall / pair precision (means over cells; precision over cells with a detection):

| n_train | p | w = 0.50 | w = 0.25 | w = 0.10 |
|---|---|---|---|---|
| 200 | 0.00 | 100 / 89 | 98 / 76 | 76 / 87 |
| 200 | 0.10 | 82 / 59 | 69 / 56 | 29 / 31 |
| 200 | 0.20 | 52 / 54 | 41 / 29 | 29 / 16 |
| 200 | 0.30 | 32 / 31 | 20 / 10 | 11 / 22 |
| 500 | 0.00 | 100 / 98 | 100 / 98 | 92 / 95 |
| 500 | 0.10 | 100 / 49 | 81 / 70 | 34 / 61 |
| 500 | 0.20 | 78 / 84 | 46 / 55 | 10 / 5 |
| 500 | 0.30 | 37 / 67 | 16 / 56 | 2 / 3 |
| 1000 | 0.00 | 100 / 100 | 100 / 100 | 100 / 100 |
| 1000 | 0.10 | 100 / 79 | 83 / 75 | 58 / 81 |
| 1000 | 0.20 | 93 / 85 | 73 / 61 | 35 / 49 |
| 1000 | 0.30 | 63 / 80 | 50 / 63 | 10 / 100 |
| 3000 | 0.00 | 100 / 100 | 100 / 100 | 100 / 100 |
| 3000 | 0.10 | 100 / 100 | 100 / 90 | 87 / 62 |
| 3000 | 0.20 | 100 / 100 | 84 / 91 | 50 / 79 |
| 3000 | 0.30 | 97 / 100 | 71 / 100 | 25 / 75 |

### Weakest reliably detected w and false positives

Reliably detected: exact in at least 9 of 12 cells. w* = the smallest grid share such that it and every larger share are reliably detected. False positives: null-task cells (null_native, null_curved x 3 seeds = 6 per (n_train, p)) with any accepted term.

| n_train | p | weakest reliable w | null cells with a term |
|---|---|---|---|
| 200 | 0.00 | 0.50 | 2/6 |
| 200 | 0.10 | none | 3/6 |
| 200 | 0.20 | none | 4/6 |
| 200 | 0.30 | none | 6/6 |
| 500 | 0.00 | 0.10 | 0/6 |
| 500 | 0.10 | none | 2/6 |
| 500 | 0.20 | none | 3/6 |
| 500 | 0.30 | none | 3/6 |
| 1000 | 0.00 | 0.10 | 0/6 |
| 1000 | 0.10 | none | 2/6 |
| 1000 | 0.20 | none | 3/6 |
| 1000 | 0.30 | none | 2/6 |
| 3000 | 0.00 | 0.10 | 0/6 |
| 3000 | 0.10 | 0.25 | 0/6 |
| 3000 | 0.20 | 0.50 | 0/6 |
| 3000 | 0.30 | 0.50 | 0/6 |

### Native model test accuracy (labels with the same noise; means over cells)

(a) additive only, (b) additive + detected groups, (c) additive + true groups; the detector's model settings, fitted on the training prefix. Clean-label accuracies are in `tables/power_cells.csv`.

| n_train | p | w | (a) additive | (b) detected | (c) true |
|---|---|---|---|---|---|
| 200 | 0.00 | 0.50 | 78.2 | 94.1 | 97.5 |
| 200 | 0.00 | 0.25 | 86.7 | 95.6 | 97.8 |
| 200 | 0.00 | 0.10 | 93.5 | 97.5 | 98.6 |
| 200 | 0.10 | 0.50 | 71.8 | 77.3 | 84.9 |
| 200 | 0.10 | 0.25 | 78.3 | 81.0 | 84.7 |
| 200 | 0.10 | 0.10 | 83.0 | 83.4 | 85.8 |
| 200 | 0.20 | 0.50 | 64.4 | 67.2 | 72.0 |
| 200 | 0.20 | 0.25 | 69.1 | 69.5 | 72.5 |
| 200 | 0.20 | 0.10 | 72.0 | 71.6 | 73.4 |
| 200 | 0.30 | 0.50 | 58.4 | 58.1 | 61.6 |
| 200 | 0.30 | 0.25 | 60.1 | 60.5 | 62.1 |
| 200 | 0.30 | 0.10 | 62.5 | 62.0 | 62.7 |
| 500 | 0.00 | 0.50 | 79.0 | 99.3 | 99.4 |
| 500 | 0.00 | 0.25 | 87.7 | 99.4 | 99.4 |
| 500 | 0.00 | 0.10 | 94.3 | 99.3 | 99.8 |
| 500 | 0.10 | 0.50 | 72.7 | 79.3 | 87.0 |
| 500 | 0.10 | 0.25 | 79.2 | 83.6 | 86.9 |
| 500 | 0.10 | 0.10 | 84.5 | 85.5 | 88.0 |
| 500 | 0.20 | 0.50 | 65.5 | 71.5 | 75.0 |
| 500 | 0.20 | 0.25 | 71.1 | 72.5 | 74.9 |
| 500 | 0.20 | 0.10 | 74.7 | 74.7 | 76.5 |
| 500 | 0.30 | 0.50 | 59.4 | 60.8 | 64.2 |
| 500 | 0.30 | 0.25 | 62.5 | 62.8 | 64.1 |
| 500 | 0.30 | 0.10 | 64.9 | 64.6 | 65.7 |
| 1000 | 0.00 | 0.50 | 79.0 | 99.9 | 99.9 |
| 1000 | 0.00 | 0.25 | 88.0 | 99.8 | 99.8 |
| 1000 | 0.00 | 0.10 | 94.7 | 100.0 | 100.0 |
| 1000 | 0.10 | 0.50 | 73.1 | 85.5 | 88.4 |
| 1000 | 0.10 | 0.25 | 80.0 | 86.3 | 88.1 |
| 1000 | 0.10 | 0.10 | 84.7 | 87.1 | 88.4 |
| 1000 | 0.20 | 0.50 | 66.6 | 75.9 | 77.1 |
| 1000 | 0.20 | 0.25 | 71.9 | 74.5 | 76.8 |
| 1000 | 0.20 | 0.10 | 75.6 | 76.5 | 77.9 |
| 1000 | 0.30 | 0.50 | 60.4 | 63.0 | 65.9 |
| 1000 | 0.30 | 0.25 | 63.6 | 64.6 | 66.1 |
| 1000 | 0.30 | 0.10 | 65.9 | 66.0 | 66.7 |
| 3000 | 0.00 | 0.50 | 79.2 | 100.0 | 100.0 |
| 3000 | 0.00 | 0.25 | 88.4 | 100.0 | 100.0 |
| 3000 | 0.00 | 0.10 | 94.7 | 100.0 | 100.0 |
| 3000 | 0.10 | 0.50 | 73.3 | 89.4 | 89.4 |
| 3000 | 0.10 | 0.25 | 80.3 | 88.7 | 89.3 |
| 3000 | 0.10 | 0.10 | 85.4 | 89.2 | 89.5 |
| 3000 | 0.20 | 0.50 | 67.5 | 78.8 | 78.8 |
| 3000 | 0.20 | 0.25 | 72.9 | 77.8 | 78.6 |
| 3000 | 0.20 | 0.10 | 76.2 | 78.0 | 79.0 |
| 3000 | 0.30 | 0.50 | 61.3 | 67.8 | 68.2 |
| 3000 | 0.30 | 0.25 | 65.2 | 67.5 | 68.1 |
| 3000 | 0.30 | 0.10 | 67.0 | 67.5 | 68.2 |

Figure: `figures/exact_recovery.png` (exact-recovery rate against n_train; one line per p, one panel per w).

## Frequency check

Tasks freq_none, raw_pair, freq2_pair, raw_triple, two_groups, nonmono_pair; seeds [20, 21, 22]; train / validation / test 3000 / 500 / 1000; no label noise. Headroom = max(acc k = 2, k = 3) - acc k = 1 (points), with the same groups; the locked version uses the groups the k = 1 detector found.

| task | seed | detected (k = 1) | exact | k = 1 additive | k = 2 additive | k = 3 additive | k = 1 detected | k = 2 detected | k = 3 detected | k = 1 true | k = 2 true | k = 3 true | headroom detected | headroom additive | headroom true | SVM | HGB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| freq_none | 20 | none | yes | 97.8 | 100.0 | 99.8 | 97.8 | 100.0 | 99.8 | 97.8 | 100.0 | 99.8 | +2.20 | +2.20 | +2.20 | 98.1 | 97.4 |
| freq_none | 21 | none | yes | 98.1 | 99.7 | 99.4 | 98.1 | 99.7 | 99.4 | 98.1 | 99.7 | 99.4 | +1.60 | +1.60 | +1.60 | 97.3 | 98.2 |
| freq_none | 22 | none | yes | 96.5 | 99.9 | 99.9 | 96.5 | 99.9 | 99.9 | 96.5 | 99.9 | 99.9 | +3.40 | +3.40 | +3.40 | 98.0 | 98.4 |
| raw_pair | 20 | {1,4} | yes | 78.3 | 79.3 | 78.6 | 98.0 | 99.9 | 99.9 | 98.0 | 99.9 | 99.9 | +1.90 | +1.00 | +1.90 | 99.0 | 98.1 |
| raw_pair | 21 | {1,4} | yes | 79.0 | 79.2 | 79.1 | 98.5 | 99.4 | 98.6 | 98.5 | 99.4 | 98.6 | +0.90 | +0.20 | +0.90 | 99.4 | 97.7 |
| raw_pair | 22 | {1,4} | yes | 77.8 | 79.9 | 79.4 | 98.1 | 99.9 | 99.5 | 98.1 | 99.9 | 99.5 | +1.80 | +2.10 | +1.80 | 99.5 | 97.6 |
| freq2_pair | 20 | {2,5} | yes | 76.6 | 75.7 | 77.1 | 97.4 | 99.9 | 99.9 | 97.4 | 99.9 | 99.9 | +2.50 | +0.50 | +2.50 | 93.1 | 95.1 |
| freq2_pair | 21 | {2,5} | yes | 74.6 | 76.0 | 75.5 | 97.1 | 99.3 | 99.9 | 97.1 | 99.3 | 99.9 | +2.80 | +1.40 | +2.80 | 91.2 | 94.0 |
| freq2_pair | 22 | {2,5} | yes | 77.8 | 77.8 | 78.1 | 97.9 | 100.0 | 100.0 | 97.9 | 100.0 | 100.0 | +2.10 | +0.30 | +2.10 | 93.9 | 93.8 |
| raw_triple | 20 | {0,3,6} | yes | 82.2 | 83.7 | 83.4 | 99.3 | 99.6 | 99.6 | 99.3 | 99.6 | 99.6 | +0.30 | +1.50 | +0.30 | 98.5 | 91.7 |
| raw_triple | 21 | {0,3,6} | yes | 82.4 | 83.0 | 83.6 | 99.0 | 100.0 | 99.7 | 99.0 | 100.0 | 99.7 | +1.00 | +1.20 | +1.00 | 98.7 | 92.5 |
| raw_triple | 22 | {0,3,6} | yes | 82.9 | 83.8 | 83.4 | 98.0 | 100.0 | 99.8 | 98.0 | 100.0 | 99.8 | +2.00 | +0.90 | +2.00 | 98.4 | 90.5 |
| two_groups | 20 | {0,1} {4,5,6} | yes | 78.7 | 79.2 | 78.1 | 98.5 | 99.8 | 99.3 | 98.5 | 99.8 | 99.3 | +1.30 | +0.50 | +1.30 | 99.6 | 90.3 |
| two_groups | 21 | {0,1} {4,5,6} | yes | 78.6 | 79.1 | 79.3 | 98.7 | 99.5 | 98.8 | 98.7 | 99.5 | 98.8 | +0.80 | +0.70 | +0.80 | 99.5 | 89.6 |
| two_groups | 22 | {0,1} {4,5,6} | yes | 77.1 | 77.4 | 77.6 | 99.0 | 99.7 | 99.4 | 99.0 | 99.7 | 99.4 | +0.70 | +0.50 | +0.70 | 100.0 | 92.0 |
| nonmono_pair | 20 | {1,3} | yes | 87.5 | 88.8 | 89.5 | 98.4 | 99.7 | 99.8 | 98.4 | 99.7 | 99.8 | +1.40 | +2.00 | +1.40 | 98.1 | 97.4 |
| nonmono_pair | 21 | {1,3} | yes | 89.6 | 90.4 | 90.5 | 97.7 | 99.8 | 99.6 | 97.7 | 99.8 | 99.6 | +2.10 | +0.90 | +2.10 | 98.2 | 97.7 |
| nonmono_pair | 22 | {1,3} | yes | 89.2 | 90.0 | 90.2 | 97.6 | 99.8 | 100.0 | 97.6 | 99.8 | 100.0 | +2.40 | +1.00 | +2.40 | 98.5 | 97.6 |

Headroom per task, mean ± SD over seeds (points):

| task | with detected groups (locked) | additive only | with true groups |
|---|---|---|---|
| freq_none | 2.40 ± 0.92 | 2.40 ± 0.92 | 2.40 ± 0.92 |
| raw_pair | 1.53 ± 0.55 | 1.10 ± 0.95 | 1.53 ± 0.55 |
| freq2_pair | 2.47 ± 0.35 | 0.73 ± 0.59 | 2.47 ± 0.35 |
| raw_triple | 1.10 ± 0.85 | 1.20 ± 0.30 | 1.10 ± 0.85 |
| two_groups | 0.93 ± 0.32 | 0.57 ± 0.12 | 0.93 ± 0.32 |
| nonmono_pair | 1.97 ± 0.51 | 1.30 ± 0.61 | 1.97 ± 0.51 |

### Detector output at k = 1 on the frequency-check tasks (descriptive)

| task | seed | true groups | detected | accepted (mean improvement ± SE) | best rejected |
|---|---|---|---|---|---|
| freq_none | 20 | none | none | none | {5,7} 0.0026 (threshold 0.0030) |
| freq_none | 21 | none | none | none | {0,6} 0.0016 (threshold 0.0030) |
| freq_none | 22 | none | none | none | {3,7} 0.0014 (threshold 0.0030) |
| raw_pair | 20 | {1,4} | {1,4} | {1,4} 0.3928 ± 0.0126 | {3,7} 0.0015 (threshold 0.0030) |
| raw_pair | 21 | {1,4} | {1,4} | {1,4} 0.3734 ± 0.0086 | {1,7} 0.0013 (threshold 0.0030) |
| raw_pair | 22 | {1,4} | {1,4} | {1,4} 0.4051 ± 0.0044 | {3,7} 0.0010 (threshold 0.0030) |
| freq2_pair | 20 | {2,5} | {2,5} | {2,5} 0.2673 ± 0.0051 | {2,6} 0.0007 (threshold 0.0030) |
| freq2_pair | 21 | {2,5} | {2,5} | {2,5} 0.2934 ± 0.0086 | {0,3} 0.0007 (threshold 0.0030) |
| freq2_pair | 22 | {2,5} | {2,5} | {2,5} 0.2684 ± 0.0053 | {0,2,4} 0.0005 (threshold 0.0030) |
| raw_triple | 20 | {0,3,6} | {0,3,6} | {0,3,6} 0.3336 ± 0.0065 | {0,1,5} 0.0005 (threshold 0.0030) |
| raw_triple | 21 | {0,3,6} | {0,3,6} | {0,3,6} 0.3344 ± 0.0091 | {2,6} 0.0009 (threshold 0.0030) |
| raw_triple | 22 | {0,3,6} | {0,3,6} | {0,3,6} 0.3293 ± 0.0063 | {2,3} 0.0013 (threshold 0.0030) |
| two_groups | 20 | {0,1} {4,5,6} | {0,1} {4,5,6} | {0,1} 0.1622 ± 0.0085; {4,5,6} 0.2154 ± 0.0050 | {1,7} 0.0013 (threshold 0.0030) |
| two_groups | 21 | {0,1} {4,5,6} | {0,1} {4,5,6} | {0,1} 0.1642 ± 0.0051; {4,5,6} 0.2090 ± 0.0057 | {1,3,5} 0.0009 (threshold 0.0030) |
| two_groups | 22 | {0,1} {4,5,6} | {0,1} {4,5,6} | {0,1} 0.1490 ± 0.0099; {4,5,6} 0.2293 ± 0.0099 | {2,4,5} 0.0008 (threshold 0.0030) |
| nonmono_pair | 20 | {1,3} | {1,3} | {1,3} 0.1541 ± 0.0091 | {0,3} 0.0007 (threshold 0.0030) |
| nonmono_pair | 21 | {1,3} | {1,3} | {1,3} 0.1551 ± 0.0068 | {0,3} 0.0009 (threshold 0.0030) |
| nonmono_pair | 22 | {1,3} | {1,3} | {1,3} 0.1471 ± 0.0029 | {1,6} 0.0011 (threshold 0.0030) |

## Notes

- The power figures describe synthetic tasks with uniform inputs and native (cos x) interactions; they transfer to other data only approximately.
- Everything except D1, D2, F1 and F2 is descriptive.
