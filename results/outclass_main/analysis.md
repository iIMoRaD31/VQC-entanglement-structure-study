# Out-of-class study (configs/outclass_main.yaml)

Lock: `lock/outclass_lock.json` (created 2026-11-28T09:12:10.988895+00:00). Tasks freq_none, raw_pair, freq2_pair, raw_triple, two_groups, nonmono_pair, freq3_pair; seeds [40, 41, 42]; train / validation / test 3000 / 500 / 1000; no label noise. 21 (task, seed) cells, 75 distinct runs (nominal 105), all present. Accuracies in % (mean ± SD over seeds).

## Locked predictions

| prediction | result | detail (points) |
|---|---|---|
| O1 | PASS | 4 of 5 tasks meet it (need 4): raw_pair det-none +19.3, det-mis +19.6 ✓; freq2_pair det-none +4.4, det-mis +4.4 ✓; raw_triple det-none +15.6, det-mis +15.6 ✓; two_groups det-none +18.9, det-mis +19.3 ✓; nonmono_pair det-none +0.6, det-mis +0.0 ✗ |
| O2 | FAIL | 3 of 5 tasks meet it (need 4): raw_pair det-(b) -0.2 ✓; freq2_pair det-(b) -17.5 ✗; raw_triple det-(b) +0.2 ✓; two_groups det-(b) -0.2 ✓; nonmono_pair det-(b) -8.2 ✗ |
| O3 | PASS | 5 of 5 tasks meet it (need 4): raw_pair det-ring +9.2 ✓; freq2_pair det-ring +5.9 ✓; raw_triple det-ring +10.2 ✓; two_groups det-ring +13.2 ✓; nonmono_pair det-ring +3.1 ✓ |
| O4 | PASS | 5 of 5 tasks meet it (need 5): raw_pair mis-none -0.3 ✓; freq2_pair mis-none +0.0 ✓; raw_triple mis-none -0.1 ✓; two_groups mis-none -0.4 ✓; nonmono_pair mis-none +0.6 ✓ |

Locked wording: **O1** (design works out of class): on at least 4 of the 5 interaction tasks (raw_pair, freq2_pair, raw_triple, two_groups, nonmono_pair), detected's mean test accuracy exceeds both none's and mismatched's mean by at least 3.0 points. **O2** (circuit approaches the classical ceiling): on at least 4 of the 5 interaction tasks, detected's mean test accuracy is within 5.0 points of the classical ceiling (b)'s mean. **O3** (generic topology): on at least 4 of the 5 interaction tasks, detected's mean exceeds ring's mean. **O4** (placement): on each of the 5 interaction tasks, mismatched's mean is at most 2.0 points above none's mean.

How the code evaluates them: Per task, the mean over the seeds [40, 41, 42] of each label's test accuracy (labels sharing a run share its accuracies; a label missing on a seed is averaged over the seeds where it exists). Interaction tasks: raw_pair, freq2_pair, raw_triple, two_groups, nonmono_pair. A 1e-9 allowance absorbs float rounding at the thresholds. **O1** a task meets O1 if mismatched exists on at least one seed and mean(detected) - mean(none) >= 3.0 points and mean(detected) - mean(mismatched) >= 3.0 points; O1 holds if at least 4 of the 5 interaction tasks meet it. **O2** ceiling (b) of a task = the mean over the seeds of the test accuracy of the k = 1 native logistic model with the detected groups (C chosen on the validation split), frozen in this lock; a task meets O2 if mean(detected) >= mean(b) - 5.0 points; O2 holds if at least 4 of the 5 interaction tasks meet it. **O3** a task meets O3 if mean(detected) > mean(ring); O3 holds if at least 4 of the 5 interaction tasks meet it. **O4** a task meets O4 if mismatched exists on at least one seed and mean(mismatched) - mean(none) <= 2.0 points; O4 holds if every one of the 5 interaction tasks meets it. **Outcome** (i) if O1 and O2 hold; (ii) if O1 holds and O2 fails; (iii) if O1 fails.

Per-task conditions (means over seeds, %; differences in points):

| task | detected | none | mismatched | ring | ceiling (b) | det - none | det - mis | det - ring | mis - none | det - (b) | O1 | O2 | O3 | O4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_pair | 98.2 | 78.9 | 78.7 | 89.0 | 98.4 | +19.3 | +19.6 | +9.2 | -0.3 | -0.2 | yes | yes | yes | yes |
| freq2_pair | 79.8 | 75.4 | 75.4 | 73.9 | 97.3 | +4.4 | +4.4 | +5.9 | +0.0 | -17.5 | yes | no | yes | yes |
| raw_triple | 98.4 | 82.9 | 82.8 | 88.2 | 98.2 | +15.6 | +15.6 | +10.2 | -0.1 | +0.2 | yes | yes | yes | yes |
| two_groups | 98.5 | 79.6 | 79.2 | 85.2 | 98.6 | +18.9 | +19.3 | +13.2 | -0.4 | -0.2 | yes | yes | yes | yes |
| nonmono_pair | 90.1 | 89.5 | 90.1 | 87.0 | 98.3 | +0.6 | +0.0 | +3.1 | +0.6 | -8.2 | no | no | yes | yes |

## Outcome (rule fixed in the lock)

Rule: (i) if O1 and O2 hold; (ii) if O1 holds and O2 fails; (iii) if O1 fails. Here O1 holds and O2 fails: outcome (ii).

Outcome (ii): O1 holds and O2 fails. On these tasks (raw_pair, freq2_pair, raw_triple, two_groups, nonmono_pair) the detected placement improved on no entanglement and on a mismatched placement by at least 3 points on at least 4 of the 5 tasks, but the circuit stayed more than 5 points below the classical ceiling (b) on at least 2 of the 5 tasks. The design helps outside the circuit's function class, but part of the available gain is not reached. For the real-task null this means that explanation B is not supported as a failure of detection or placement, but a circuit limit (representability or optimisation) remains possible; the repair block (n_inits 3) is the prepared test of the optimisation part.

## Descriptive (not locked)

### Accuracy per task and topology

| task | topology | CNOTs | capability Q | shares the run with | seed 40 | seed 41 | seed 42 | mean ± SD (%) |
|---|---|---|---|---|---|---|---|---|
| freq_none (no interaction) | none | 0 | 0.000 | oracle (3/3), detected (3/3) | 97.9 | 96.1 | 97.4 | 97.1 ± 0.9 |
| freq_none (no interaction) | oracle | 0 | 0.000 | none (3/3), detected (3/3) | 97.9 | 96.1 | 97.4 | 97.1 ± 0.9 |
| freq_none (no interaction) | detected | 0 | 0.000 | none (3/3), oracle (3/3) | 97.9 | 96.1 | 97.4 | 97.1 ± 0.9 |
| freq_none (no interaction) | ring | 8 | 0.930 | - | 90.4 | 89.3 | 91.9 | 90.5 ± 1.3 |
| freq_none (no interaction) | (a) native k=1 additive |  |  |  | 97.4 | 96.2 | 97.3 | 97.0 ± 0.7 |
| freq_none (no interaction) | (b) native k=1 + detected = ceiling |  |  |  | 97.4 | 96.2 | 97.3 | 97.0 ± 0.7 |
| freq_none (no interaction) | (c) native k=1 + true groups |  |  |  | 97.4 | 96.2 | 97.3 | 97.0 ± 0.7 |
| freq_none (no interaction) | (RBF-SVM) |  |  |  | 98.2 | 98.0 | 98.0 | 98.1 ± 0.1 |
| freq_none (no interaction) | (HGB) |  |  |  | 98.2 | 97.0 | 96.5 | 97.2 ± 0.9 |
| raw_pair | none | 0 | 0.000 | - | 78.9 | 80.6 | 77.3 | 78.9 ± 1.7 |
| raw_pair | oracle | 1 | 0.094 | detected (3/3) | 98.3 | 98.1 | 98.3 | 98.2 ± 0.1 |
| raw_pair | detected | 1 | 0.094 | oracle (3/3) | 98.3 | 98.1 | 98.3 | 98.2 ± 0.1 |
| raw_pair | mismatched | 1 | 0.091 | - | 78.7 | 79.8 | 77.5 | 78.7 ± 1.2 |
| raw_pair | ring | 8 | 0.930 | - | 87.3 | 89.1 | 90.7 | 89.0 ± 1.7 |
| raw_pair | (a) native k=1 additive |  |  |  | 79.3 | 80.4 | 77.8 | 79.2 ± 1.3 |
| raw_pair | (b) native k=1 + detected = ceiling |  |  |  | 98.8 | 98.2 | 98.3 | 98.4 ± 0.3 |
| raw_pair | (c) native k=1 + true groups |  |  |  | 98.8 | 98.2 | 98.3 | 98.4 ± 0.3 |
| raw_pair | (RBF-SVM) |  |  |  | 99.7 | 99.3 | 99.4 | 99.5 ± 0.2 |
| raw_pair | (HGB) |  |  |  | 96.3 | 96.5 | 97.2 | 96.7 ± 0.5 |
| freq2_pair | none | 0 | 0.000 | - | 76.6 | 75.6 | 73.9 | 75.4 ± 1.4 |
| freq2_pair | oracle | 1 | 0.091 | detected (3/3) | 81.4 | 79.5 | 78.5 | 79.8 ± 1.5 |
| freq2_pair | detected | 1 | 0.091 | oracle (3/3) | 81.4 | 79.5 | 78.5 | 79.8 ± 1.5 |
| freq2_pair | mismatched | 1 | 0.091 | - | 75.9 | 76.7 | 73.6 | 75.4 ± 1.6 |
| freq2_pair | ring | 8 | 0.930 | - | 74.3 | 74.4 | 73.0 | 73.9 ± 0.8 |
| freq2_pair | (a) native k=1 additive |  |  |  | 77.5 | 76.5 | 74.0 | 76.0 ± 1.8 |
| freq2_pair | (b) native k=1 + detected = ceiling |  |  |  | 97.9 | 97.1 | 96.8 | 97.3 ± 0.6 |
| freq2_pair | (c) native k=1 + true groups |  |  |  | 97.9 | 97.1 | 96.8 | 97.3 ± 0.6 |
| freq2_pair | (RBF-SVM) |  |  |  | 91.9 | 92.8 | 92.8 | 92.5 ± 0.5 |
| freq2_pair | (HGB) |  |  |  | 94.7 | 94.6 | 95.0 | 94.8 ± 0.2 |
| raw_triple | none | 0 | 0.000 | - | 81.1 | 83.5 | 84.0 | 82.9 ± 1.6 |
| raw_triple | oracle | 2 | 0.227 | detected (3/3) | 98.4 | 98.6 | 98.3 | 98.4 ± 0.2 |
| raw_triple | detected | 2 | 0.227 | oracle (3/3) | 98.4 | 98.6 | 98.3 | 98.4 ± 0.2 |
| raw_triple | mismatched | 2 | 0.183 | - | 81.1 | 83.5 | 83.8 | 82.8 ± 1.5 |
| raw_triple | ring | 8 | 0.930 | - | 87.9 | 87.7 | 89.0 | 88.2 ± 0.7 |
| raw_triple | (a) native k=1 additive |  |  |  | 81.3 | 83.9 | 84.2 | 83.1 ± 1.6 |
| raw_triple | (b) native k=1 + detected = ceiling |  |  |  | 98.3 | 98.1 | 98.3 | 98.2 ± 0.1 |
| raw_triple | (c) native k=1 + true groups |  |  |  | 98.3 | 98.1 | 98.3 | 98.2 ± 0.1 |
| raw_triple | (RBF-SVM) |  |  |  | 98.3 | 99.1 | 98.6 | 98.7 ± 0.4 |
| raw_triple | (HGB) |  |  |  | 90.1 | 91.3 | 92.6 | 91.3 ± 1.3 |
| two_groups | none | 0 | 0.000 | - | 80.9 | 80.2 | 77.6 | 79.6 ± 1.7 |
| two_groups | oracle | 3 | 0.319 | detected (3/3) | 98.4 | 98.6 | 98.4 | 98.5 ± 0.1 |
| two_groups | detected | 3 | 0.319 | oracle (3/3) | 98.4 | 98.6 | 98.4 | 98.5 ± 0.1 |
| two_groups | mismatched | 3 | 0.308 | - | 80.0 | 79.4 | 78.2 | 79.2 ± 0.9 |
| two_groups | ring | 8 | 0.930 | - | 86.8 | 83.9 | 85.0 | 85.2 ± 1.5 |
| two_groups | (a) native k=1 additive |  |  |  | 80.0 | 79.4 | 77.2 | 78.9 ± 1.5 |
| two_groups | (b) native k=1 + detected = ceiling |  |  |  | 98.2 | 99.0 | 98.7 | 98.6 ± 0.4 |
| two_groups | (c) native k=1 + true groups |  |  |  | 98.2 | 99.0 | 98.7 | 98.6 ± 0.4 |
| two_groups | (RBF-SVM) |  |  |  | 99.6 | 99.9 | 99.3 | 99.6 ± 0.3 |
| two_groups | (HGB) |  |  |  | 91.7 | 92.7 | 88.5 | 91.0 ± 2.2 |
| nonmono_pair | none | 0 | 0.000 | - | 90.2 | 90.2 | 88.1 | 89.5 ± 1.2 |
| nonmono_pair | oracle | 1 | 0.092 | detected (3/3) | 91.0 | 90.2 | 89.0 | 90.1 ± 1.0 |
| nonmono_pair | detected | 1 | 0.092 | oracle (3/3) | 91.0 | 90.2 | 89.0 | 90.1 ± 1.0 |
| nonmono_pair | mismatched | 1 | 0.092 | - | 91.1 | 90.6 | 88.5 | 90.1 ± 1.4 |
| nonmono_pair | ring | 8 | 0.930 | - | 88.0 | 85.2 | 87.7 | 87.0 ± 1.5 |
| nonmono_pair | (a) native k=1 additive |  |  |  | 91.2 | 90.4 | 89.1 | 90.2 ± 1.1 |
| nonmono_pair | (b) native k=1 + detected = ceiling |  |  |  | 97.8 | 98.2 | 98.8 | 98.3 ± 0.5 |
| nonmono_pair | (c) native k=1 + true groups |  |  |  | 97.8 | 98.2 | 98.8 | 98.3 ± 0.5 |
| nonmono_pair | (RBF-SVM) |  |  |  | 97.4 | 98.3 | 98.6 | 98.1 ± 0.6 |
| nonmono_pair | (HGB) |  |  |  | 98.1 | 97.7 | 96.6 | 97.5 ± 0.8 |
| freq3_pair (expected limit) | none | 0 | 0.000 | detected (3/3) | 78.8 | 74.9 | 74.5 | 76.1 ± 2.4 |
| freq3_pair (expected limit) | oracle | 1 | 0.091 | - | 78.5 | 75.1 | 74.1 | 75.9 ± 2.3 |
| freq3_pair (expected limit) | detected | 0 | 0.000 | none (3/3) | 78.8 | 74.9 | 74.5 | 76.1 ± 2.4 |
| freq3_pair (expected limit) | ring | 8 | 0.930 | - | 75.8 | 72.7 | 71.4 | 73.3 ± 2.3 |
| freq3_pair (expected limit) | (a) native k=1 additive |  |  |  | 78.8 | 74.8 | 75.5 | 76.4 ± 2.1 |
| freq3_pair (expected limit) | (b) native k=1 + detected = ceiling |  |  |  | 78.8 | 74.8 | 75.5 | 76.4 ± 2.1 |
| freq3_pair (expected limit) | (c) native k=1 + true groups |  |  |  | 78.3 | 74.7 | 74.6 | 75.9 ± 2.1 |
| freq3_pair (expected limit) | (RBF-SVM) |  |  |  | 76.8 | 72.6 | 72.9 | 74.1 ± 2.3 |
| freq3_pair (expected limit) | (HGB) |  |  |  | 90.3 | 88.8 | 88.9 | 89.3 ± 0.8 |

Figure: `figures/accuracy_per_topology.png`.

### Classical references (same splits)

Native logistic models on the k = 1 columns (cos x_i, sin x_i and the products within each group), C chosen on the validation split, as in the power study's frequency check; (b) is the classical ceiling for the circuit (frozen in the lock).

| task | (a) additive | (b) + detected (ceiling) | (c) + true groups | RBF-SVM | HGB | (b) - (a) (pts) |
|---|---|---|---|---|---|---|
| freq_none (no interaction) | 97.0 ± 0.7 | 97.0 ± 0.7 | 97.0 ± 0.7 | 98.1 ± 0.1 | 97.2 ± 0.9 | +0.0 |
| raw_pair | 79.2 ± 1.3 | 98.4 ± 0.3 | 98.4 ± 0.3 | 99.5 ± 0.2 | 96.7 ± 0.5 | +19.3 |
| freq2_pair | 76.0 ± 1.8 | 97.3 ± 0.6 | 97.3 ± 0.6 | 92.5 ± 0.5 | 94.8 ± 0.2 | +21.3 |
| raw_triple | 83.1 ± 1.6 | 98.2 ± 0.1 | 98.2 ± 0.1 | 98.7 ± 0.4 | 91.3 ± 1.3 | +15.1 |
| two_groups | 78.9 ± 1.5 | 98.6 ± 0.4 | 98.6 ± 0.4 | 99.6 ± 0.3 | 91.0 ± 2.2 | +19.8 |
| nonmono_pair | 90.2 ± 1.1 | 98.3 ± 0.5 | 98.3 ± 0.5 | 98.1 ± 0.6 | 97.5 ± 0.8 | +8.0 |
| freq3_pair (expected limit) | 76.4 ± 2.1 | 76.4 ± 2.1 | 75.9 ± 2.1 | 74.1 ± 2.3 | 89.3 ± 0.8 | +0.0 |

### Detector (frozen k = 1 detections, training split)

| task | seed | true groups | detected groups | exact | accepted (mean improvement ± SE) | best rejected | mismatched |
|---|---|---|---|---|---|---|---|
| freq_none (no interaction) | 40 | none | none | yes | none | {0,2,4} 0.0006 (threshold 0.0030) | no detected group |
| raw_pair | 40 | {1,4} | {1,4} | yes | {1,4} 0.3947 ± 0.0099 | {3,4} 0.0014 (threshold 0.0030) | ok |
| freq2_pair | 40 | {2,5} | {2,5} | yes | {2,5} 0.2801 ± 0.0054 | {0,2,5} 0.0005 (threshold 0.0030) | ok |
| raw_triple | 40 | {0,3,6} | {0,3,6} | yes | {0,3,6} 0.3213 ± 0.0073 | {1,7} 0.0012 (threshold 0.0030) | ok |
| two_groups | 40 | {0,1} {4,5,6} | {0,1} {4,5,6} | yes | {0,1} 0.1673 ± 0.0113; {4,5,6} 0.2035 ± 0.0085 | {3,7} 0.0009 (threshold 0.0030) | ok |
| nonmono_pair | 40 | {1,3} | {1,3} | yes | {1,3} 0.1586 ± 0.0085 | {0,3} 0.0009 (threshold 0.0030) | ok |
| freq3_pair (expected limit) | 40 | {2,5} | none | no | none | {0,2,6} 0.0025 (threshold 0.0030) | no detected group |
| freq_none (no interaction) | 41 | none | none | yes | none | {5,7} 0.0016 (threshold 0.0030) | no detected group |
| raw_pair | 41 | {1,4} | {1,4} | yes | {1,4} 0.3931 ± 0.0119 | {3,7} 0.0010 (threshold 0.0030) | ok |
| freq2_pair | 41 | {2,5} | {2,5} | yes | {2,5} 0.2697 ± 0.0059 | {1,5,6} 0.0002 (threshold 0.0030) | ok |
| raw_triple | 41 | {0,3,6} | {0,3,6} | yes | {0,3,6} 0.3312 ± 0.0103 | {2,3,5} 0.0008 (threshold 0.0030) | ok |
| two_groups | 41 | {0,1} {4,5,6} | {0,1} {4,5,6} | yes | {0,1} 0.1604 ± 0.0085; {4,5,6} 0.2194 ± 0.0037 | {1,7} 0.0009 (threshold 0.0030) | ok |
| nonmono_pair | 41 | {1,3} | {1,3} | yes | {1,3} 0.1578 ± 0.0046 | {3,5} 0.0011 (threshold 0.0030) | ok |
| freq3_pair (expected limit) | 41 | {2,5} | none | no | none | {3,5,6} 0.0014 (threshold 0.0030) | no detected group |
| freq_none (no interaction) | 42 | none | none | yes | none | {1,2} 0.0006 (threshold 0.0030) | no detected group |
| raw_pair | 42 | {1,4} | {1,4} | yes | {1,4} 0.3872 ± 0.0127 | {3,4} 0.0017 (threshold 0.0030) | ok |
| freq2_pair | 42 | {2,5} | {2,5} | yes | {2,5} 0.2867 ± 0.0068 | {0,2} 0.0003 (threshold 0.0030) | ok |
| raw_triple | 42 | {0,3,6} | {0,3,6} | yes | {0,3,6} 0.3400 ± 0.0073 | {2,3,4} 0.0003 (threshold 0.0030) | ok |
| two_groups | 42 | {0,1} {4,5,6} | {0,1} {4,5,6} | yes | {0,1} 0.1560 ± 0.0077; {4,5,6} 0.2271 ± 0.0148 | {1,2} 0.0011 (threshold 0.0030) | ok |
| nonmono_pair | 42 | {1,3} | {1,3} | yes | {1,3} 0.1511 ± 0.0038 | {1,6} 0.0010 (threshold 0.0030) | ok |
| freq3_pair (expected limit) | 42 | {2,5} | none | no | none | {1,4,6} 0.0010 (threshold 0.0030) | no detected group |

### Paired differences (over seeds, points)

| task | detected - none | detected - mismatched | detected - ring | oracle - detected |
|---|---|---|---|---|
| freq_none (no interaction) | +0.0 ± 0.0 | n/a | +6.6 ± 1.0 | +0.0 ± 0.0 |
| raw_pair | +19.3 ± 1.8 | +19.6 ± 1.3 | +9.2 ± 1.7 | +0.0 ± 0.0 |
| freq2_pair | +4.4 ± 0.5 | +4.4 ± 1.4 | +5.9 ± 1.1 | +0.0 ± 0.0 |
| raw_triple | +15.6 ± 1.6 | +15.6 ± 1.5 | +10.2 ± 0.8 | +0.0 ± 0.0 |
| two_groups | +18.9 ± 1.7 | +19.3 ± 0.9 | +13.2 ± 1.6 | +0.0 ± 0.0 |
| nonmono_pair | +0.6 ± 0.5 | +0.0 ± 0.5 | +3.1 ± 1.9 | +0.0 ± 0.0 |
| freq3_pair (expected limit) | +0.0 ± 0.0 | n/a | +2.8 ± 0.5 | -0.2 ± 0.3 |

**freq_none (no interaction).** Frozen detections: seed 40: none; seed 41: none; seed 42: none. detected shares the none run on 3 of 3 seeds.

**freq3_pair (expected limit, descriptive).** I = cos(3 x2) cos(3 x5) has no k = 1 component, so the k = 1 detector and a frequency-1 circuit are expected to miss it. Frozen detections: seed 40: none; seed 41: none; seed 42: none. Means: none 76.1, oracle 75.9, detected 76.1, ring 73.3; ceiling (b) 76.4; (c) with the true group 75.9 ± 2.1.

### Best topology per task (labels present on every seed; exploratory)

| task | best | best mean | tolerance (pts) |
|---|---|---|---|
| freq_none (no interaction) | none | 97.1 | 0.9 |
| raw_pair | oracle | 98.2 | 0.5 |
| freq2_pair | oracle | 79.8 | 1.5 |
| raw_triple | oracle | 98.4 | 0.5 |
| two_groups | oracle | 98.5 | 0.5 |
| nonmono_pair | oracle | 90.1 | 1.0 |
| freq3_pair (expected limit) | none | 76.1 | 2.4 |

## Notes

- O1-O4 are the only locked statements; everything after the outcome paragraph is descriptive.
- The tasks have uniform inputs, strong low-order interactions and noise-free labels at n = 3000; the results say nothing about weak interactions or label noise.
- freq3_pair is an expected limit of the k = 1 detector and of a frequency-1 circuit; it is not part of O1-O4.
