# Pilot report

Config: `configs/pilot.yaml`. Seeds: [100, 101, 102].

## 1. Self-checks

| check | status | detail |
|---|---|---|
| 1_simulator_vs_qiskit | PASS | max abs diff 3.11e-15 (tol 1e-08) |
| 2_meyer_wallach_vs_qiskit | PASS | max abs diff 4.44e-16 (tol 1e-10) |
| 3_zero_angle_readout_product | PASS | max abs diff 9.99e-16 (tol 1e-08) |
| 4_data | PASS |  |
| 5_ladder | PASS |  |

Data self-check details:

| task | P mean | P var | corr(P, A) | additive R² on P | raw positive fraction | min flip fraction |
|---|---|---|---|---|---|---|
| add_curved | nan | nan | nan | nan | 0.5017 | 0.0842 |
| int_1 | -0.0032 | 1.0022 | 0.0007 | 1.0000 | 0.4979 | 0.0701 |
| int_2 | 0.0008 | 1.0018 | 0.0029 | -0.0008 | 0.5009 | 0.0758 |
| int_3 | -0.0013 | 1.0027 | -0.0014 | -0.0008 | 0.5001 | 0.0839 |
| int_4 | -0.0003 | 1.0024 | -0.0005 | -0.0007 | 0.5011 | 0.0975 |
| int_5 | 0.0018 | 0.9954 | -0.0004 | -0.0009 | 0.5008 | 0.1188 |
| int_6 | 0.0030 | 0.9946 | 0.0039 | -0.0012 | 0.5016 | 0.1637 |
| int_7 | 0.0022 | 0.9966 | -0.0038 | -0.0005 | 0.5002 | 0.1245 |
| int_8 | 0.0038 | 0.9989 | nan | -0.0006 | 0.4993 | 0.4991 |

## 2. Data check: classical baselines (test accuracy, %, mean ± SD over seeds)

| task | r | LR | RBF-SVM | additive | svm_lr_gap (pts) | interaction_gap (pts) | additive ceiling | tau / margin | grid edges |
|---|---|---|---|---|---|---|---|---|---|
| int_1 | 1 | 99.5 ± 0.3 | 99.7 ± 0.2 | 99.9 ± 0.1 | 0.20 ± 0.35 | -0.23 ± 0.21 | 100.0 | 0.0023 / 0.1937 | lr: C:low; svm: C:low |
| int_2 | 2 | 78.3 ± 2.3 | 99.1 ± 0.4 | 77.3 ± 3.2 | 20.83 ± 1.94 | 21.83 ± 2.95 | 77.2 | -0.0005 / 0.1845 | lr: C:low; additive: C:low |
| int_3 | 3 | 80.4 ± 1.5 | 98.5 ± 0.6 | 80.4 ± 2.6 | 18.13 ± 0.95 | 18.10 ± 2.02 | 80.6 | -0.0014 / 0.1758 | lr: C:low; svm: C:high; additive: C:low |
| int_4 | 4 | 84.9 ± 0.7 | 96.0 ± 0.3 | 84.5 ± 1.0 | 11.13 ± 0.75 | 11.53 ± 1.04 | 83.4 | -0.0008 / 0.1696 | lr: C:low |
| int_5 | 5 | 86.3 ± 0.5 | 92.9 ± 0.4 | 86.2 ± 0.8 | 6.63 ± 0.87 | 6.73 ± 1.11 | 86.1 | -0.0010 / 0.1659 | lr: C:low |
| int_6 | 6 | 87.8 ± 0.7 | 91.7 ± 1.0 | 87.3 ± 0.8 | 3.83 ± 0.81 | 4.33 ± 0.81 | 88.4 | 0.0003 / 0.1726 | lr: C:low |
| int_7 | 7 | 91.5 ± 0.3 | 92.4 ± 1.2 | 91.4 ± 0.3 | 0.97 ± 0.90 | 1.07 ± 0.91 | 91.7 | -0.0012 / 0.2217 | lr: C:low; additive: C:low |
| int_8 | 8 | 48.7 ± 1.2 | 58.6 ± 0.3 | 49.8 ± 1.3 | 9.93 ± 1.17 | 8.83 ± 1.07 | 49.9 | 0.0000 / 0.0020 | lr: C:low; svm: gamma:high |
| add_curved | - | 49.3 ± 0.2 | 99.7 ± 0.1 | 100.0 ± 0.0 | 50.40 ± 0.17 | -0.33 ± 0.06 | 100.0 | -0.0285 / 0.1290 | lr: C:low; svm: C:high, gamma:low |

RBF-SVM learning curve (test accuracy, %):

| task | n_train 1000 | n_train 3000 | n_train 10000 |
|---|---|---|---|
| int_2 | 98.6 | 98.8 | 100.0 |
| int_4 | 91.9 | 96.3 | 98.9 |
| int_6 | 87.2 | 90.9 | 95.9 |
| int_8 | 52.8 | 58.8 | 64.4 |

## 3. Entangling capability (Meyer-Wallach, ansatz only)

| rung | CNOT pairs | mean Q | SD | step from previous rung |
|---|---|---|---|---|
| 0 | 0 | 0.0000 | 0.0000 | - |
| 1 | 1 | 0.0924 | 0.0660 | +0.0924 |
| 2 | 2 | 0.2277 | 0.0781 | +0.1353 |
| 3 | 3 | 0.3525 | 0.0793 | +0.1248 |
| 4 | 4 | 0.4760 | 0.0794 | +0.1235 |
| 5 | 5 | 0.5959 | 0.0789 | +0.1199 |
| 6 | 6 | 0.7143 | 0.0802 | +0.1184 |
| 7 | 7 | 0.8354 | 0.0794 | +0.1211 |
| 8 | 8 | 0.9302 | 0.0461 | +0.0947 |
| 9 | 16 | 0.9761 | 0.0214 | +0.0460 |
| 10 | 24 | 0.9822 | 0.0165 | +0.0061 |
| 11 | 28 | 0.9827 | 0.0177 | +0.0005 |

Proposed ladder (keep rung 0 and every rung whose mean Q exceeds the last kept rung's by at least 0.02): **[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]**

## 4. VQC pilot (test accuracy, %, mean ± SD over seeds)

| task | rung | seeds | VQC test | VQC train | SVM | additive | LR | epochs | best epoch | mean grad norm | trainability verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| add_curved | 0 | 3 | 99.9 ± 0.2 | 100.0 ± 0.0 | 99.7 ± 0.1 | 100.0 ± 0.0 | 49.3 ± 0.2 | 62 | 52 | 4.97e-01 | reached (representable; best classical 100.0) |
| add_curved | 9 | 3 | 81.9 ± 6.4 | 82.7 ± 6.5 | 99.7 ± 0.1 | 100.0 ± 0.0 | 49.3 ± 0.2 | 22 | 12 | 4.50e-01 | NOT reached (representable; best classical 100.0) |
| int_2 | 0 | 3 | 78.8 ± 2.3 | 76.6 ± 0.3 | 99.1 ± 0.4 | 77.3 ± 3.2 | 78.3 ± 2.3 | 20 | 10 | 1.22e-01 | below predicted rung (lower accuracy expected) |
| int_2 | 1 | 3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.1 ± 0.4 | 77.3 ± 3.2 | 78.3 ± 2.3 | 92 | 88 | 1.53e-01 | reached (representable; best classical 99.1); 2/3 hit the epoch limit |
| int_2 | 2 | 3 | 97.5 ± 2.7 | 97.8 ± 2.9 | 99.1 ± 0.4 | 77.3 ± 3.2 | 78.3 ± 2.3 | 45 | 35 | 3.59e-01 | reached (representable; best classical 99.1) |
| int_2 | 9 | 3 | 89.9 ± 1.6 | 90.2 ± 0.5 | 99.1 ± 0.4 | 77.3 ± 3.2 | 78.3 ± 2.3 | 62 | 52 | 4.92e-01 | NOT reached (representable; best classical 99.1) |
| int_4 | 0 | 3 | 84.8 ± 1.0 | 83.6 ± 0.9 | 96.0 ± 0.3 | 84.5 ± 1.0 | 84.9 ± 0.7 | 14 | 4 | 1.37e-01 | below predicted rung (lower accuracy expected); 1/3 best epoch <= 2 |
| int_4 | 2 | 3 | 84.9 ± 1.2 | 83.5 ± 0.6 | 96.0 ± 0.3 | 84.5 ± 1.0 | 84.9 ± 0.7 | 14 | 4 | 1.43e-01 | below predicted rung (lower accuracy expected); 1/3 best epoch <= 2 |
| int_4 | 3 | 3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 96.0 ± 0.3 | 84.5 ± 1.0 | 84.9 ± 0.7 | 89 | 80 | 2.20e-01 | reached (representable; best classical 96.0); 1/3 hit the epoch limit |
| int_4 | 4 | 3 | 86.8 ± 5.9 | 86.6 ± 5.7 | 96.0 ± 0.3 | 84.5 ± 1.0 | 84.9 ± 0.7 | 30 | 20 | 3.39e-01 | NOT reached (representable; best classical 96.0) |
| int_4 | 9 | 3 | 78.7 ± 1.5 | 79.2 ± 0.3 | 96.0 ± 0.3 | 84.5 ± 1.0 | 84.9 ± 0.7 | 26 | 16 | 3.13e-01 | NOT reached (representable; best classical 96.0) |
| int_6 | 0 | 3 | 87.8 ± 0.8 | 88.3 ± 0.6 | 91.7 ± 1.0 | 87.3 ± 0.8 | 87.8 ± 0.7 | 24 | 14 | 1.40e-01 | below predicted rung (lower accuracy expected) |
| int_6 | 4 | 3 | 87.6 ± 0.4 | 88.2 ± 0.7 | 91.7 ± 1.0 | 87.3 ± 0.8 | 87.8 ± 0.7 | 16 | 6 | 1.40e-01 | below predicted rung (lower accuracy expected) |
| int_6 | 5 | 3 | 91.8 ± 7.0 | 92.1 ± 6.7 | 91.7 ± 1.0 | 87.3 ± 0.8 | 87.8 ± 0.7 | 40 | 30 | 2.10e-01 | reached (representable; best classical 91.7) |
| int_6 | 6 | 3 | 84.7 ± 1.3 | 85.9 ± 0.8 | 91.7 ± 1.0 | 87.3 ± 0.8 | 87.8 ± 0.7 | 17 | 7 | 2.48e-01 | NOT reached (representable; best classical 91.7) |
| int_6 | 9 | 3 | 89.0 ± 5.0 | 90.4 ± 3.9 | 91.7 ± 1.0 | 87.3 ± 0.8 | 87.8 ± 0.7 | 33 | 23 | 3.01e-01 | reached (representable; best classical 91.7) |
| int_8 | 0 | 3 | 49.5 ± 0.6 | 51.1 ± 0.9 | 58.6 ± 0.3 | 49.8 ± 1.3 | 48.7 ± 1.2 | 22 | 12 | 2.15e-02 | below predicted rung (lower accuracy expected) |
| int_8 | 6 | 3 | 50.6 ± 1.9 | 52.4 ± 0.8 | 58.6 ± 0.3 | 49.8 ± 1.3 | 48.7 ± 1.2 | 18 | 8 | 3.55e-02 | below predicted rung (lower accuracy expected); 1/3 best epoch <= 2 |
| int_8 | 7 | 3 | 63.4 ± 24.2 | 65.2 ± 22.7 | 58.6 ± 0.3 | 49.8 ± 1.3 | 48.7 ± 1.2 | 44 | 34 | 2.07e-01 | reached (representable; best classical 58.6); 1/3 hit the epoch limit; 1/3 best epoch <= 2 |
| int_8 | 8 | 3 | 74.9 ± 23.3 | 77.9 ± 22.1 | 58.6 ± 0.3 | 49.8 ± 1.3 | 48.7 ± 1.2 | 61 | 51 | 5.23e-01 | reached (representable; best classical 58.6) |
| int_8 | 9 | 3 | 49.0 ± 1.3 | 51.7 ± 0.8 | 58.6 ± 0.3 | 49.8 ± 1.3 | 48.7 ± 1.2 | 13 | 3 | 3.19e-02 | NOT reached (representable; best classical 58.6); 2/3 best epoch <= 2 |

## 5. Timing and projected main run

Seconds per run (data + training + evaluation): mean 104.8, median 61.1, max 294.7 over 63 runs (1 torch thread per run).

| rung | runs | mean s |
|---|---|---|
| 0 | 15 | 81.4 |
| 1 | 3 | 266.3 |
| 2 | 6 | 83.3 |
| 3 | 3 | 261.4 |
| 4 | 6 | 67.6 |
| 5 | 3 | 120.8 |
| 6 | 6 | 50.6 |
| 7 | 3 | 118.2 |
| 8 | 3 | 159.3 |
| 9 | 15 | 92.9 |

Main run with the proposed ladder: 9 tasks x 10 rungs x 5 seeds = 450 runs. Projection = runs x mean seconds per run / workers (assumes ideal scaling and the same per-run cost on every rung and task):

| workers | projected hours |
|---|---|
| 1 | 13.1 |
| 4 | 3.3 |
| 8 | 1.6 |

## 6. Discrepancies and notes

The recipe used here (Adam, lr 0.05, batch 32, at most 100 epochs, early stopping on validation BCE with patience 10 and best-weight restore, quantum parameters ~ N(0, 0.1^2), PyTorch default head init) matches the earlier project's training loop on every point of the specified list. Implementation differences, not recipe differences: rotation layers are applied as one Kronecker-product matrix instead of qubit by qubit; the initialization is seeded in a forked torch RNG state (init seed = init_seed_base + seed, identical for every task and rung) instead of a global seed; data are drawn from one stream per (seed, task, split).

- int_1: a chosen hyperparameter sits at a grid edge (lr: C:low; svm: C:low)
- int_2: a chosen hyperparameter sits at a grid edge (lr: C:low; additive: C:low)
- int_3: a chosen hyperparameter sits at a grid edge (lr: C:low; svm: C:high; additive: C:low)
- int_4: a chosen hyperparameter sits at a grid edge (lr: C:low)
- int_5: a chosen hyperparameter sits at a grid edge (lr: C:low)
- int_6: a chosen hyperparameter sits at a grid edge (lr: C:low)
- int_7: a chosen hyperparameter sits at a grid edge (lr: C:low; additive: C:low)
- int_8: a chosen hyperparameter sits at a grid edge (lr: C:low; svm: gamma:high)
- add_curved: a chosen hyperparameter sits at a grid edge (lr: C:low; svm: C:high, gamma:low)
- add_curved rung 9: representable but not reached (81.9 ± 6.4)
- int_2 rung 9: representable but not reached (89.9 ± 1.6)
- int_4 rung 4: representable but not reached (86.8 ± 5.9)
- int_4 rung 9: representable but not reached (78.7 ± 1.5)
- int_6 rung 6: representable but not reached (84.7 ± 1.3)
- int_8 rung 9: representable but not reached (49.0 ± 1.3)
