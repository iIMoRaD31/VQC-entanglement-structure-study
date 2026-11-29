# Grid check (read-only diagnostic)

Config `configs/pilot.yaml`; tasks ['int_1', 'int_2', 'int_3', 'int_4', 'int_5', 'int_6', 'int_7', 'int_8', 'add_curved']; seeds [100, 101, 102]. Inputs: `results/pilot/classical_grid.jsonl` (= `tables/classical_grid_val.csv`) and `results/pilot/classical.jsonl`. Nothing else was changed.
Thresholds: tie-driven edge if the inward neighbour is within 0.2 validation points; 'no action' needs a validation gain < 0.4 pts on every seed, a test change < 0.5 pts on every seed and a change < 0.5 pts in each task-mean gap from this model alone. SVM time limit 120 s per fit (wall clock from process start).
Extension values: LR C +{1e-06, 1e-05, 0.0001, 10000, 100000, 1e+06}; RBF-SVM C +{0.001, 0.01, 10000, 100000}, gamma +{0.0003, 0.001, 10, 30}; additive C +{1e-06, 1e-05, 0.0001, 10000, 100000, 1e+06}.
Extra fits: 666 recorded; timed out 18, errors 0, still missing 0.
The stored grids reproduced the stored selections when they were recomputed (matches_stored).

## 1. Selected hyperparameters and edge classes

Validation accuracy (%) along each axis, the other axis at its selected value; [ ] = selected.

| task | seed | model | selected | validation accuracy along each axis | class | C-grid spread (pts) |
|---|---|---|---|---|---|---|
| int_1 | 100 | LR | C=0.001 | C: [0.001: 99.6], 0.01: 99.4, 0.1: 99.6, 1: 99.6, 10: 99.6, 100: 99.6, 1000: 99.4 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.2 |
| int_1 | 100 | RBF-SVM | C=1 gamma=0.1 | C: 0.1: 99.8, [1: 100.0], 10: 100.0, 100: 100.0, 1000: 100.0<br>gamma: 0.003: 99.2, 0.01: 99.6, 0.03: 99.6, [0.1: 100.0], 0.3: 99.6, 1: 98.6, 3: 94.2 | C: interior<br>gamma: interior |  |
| int_1 | 100 | additive | C=1 | C: 0.001: 96.2, 0.01: 97.4, 0.1: 99.2, [1: 100.0], 10: 100.0, 100: 100.0, 1000: 100.0 | C: interior | 3.8 |
| int_1 | 101 | LR | C=0.001 | C: [0.001: 99.8], 0.01: 99.8, 0.1: 99.6, 1: 99.6, 10: 99.6, 100: 99.4, 1000: 99.4 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.4 |
| int_1 | 101 | RBF-SVM | C=0.1 gamma=0.1 | C: [0.1: 100.0], 1: 100.0, 10: 100.0, 100: 100.0, 1000: 100.0<br>gamma: 0.003: 99.2, 0.01: 99.6, 0.03: 99.8, [0.1: 100.0], 0.3: 100.0, 1: 98.4, 3: 84.2 | C: tie-driven edge (low; inward 1 is 0.0 pts lower)<br>gamma: interior |  |
| int_1 | 101 | additive | C=1 | C: 0.001: 98.2, 0.01: 98.4, 0.1: 99.6, [1: 100.0], 10: 100.0, 100: 100.0, 1000: 100.0 | C: interior | 1.8 |
| int_1 | 102 | LR | C=0.01 | C: 0.001: 99.8, [0.01: 100.0], 0.1: 99.8, 1: 99.6, 10: 99.6, 100: 99.6, 1000: 99.6 | C: interior | 0.4 |
| int_1 | 102 | RBF-SVM | C=0.1 gamma=0.03 | C: [0.1: 100.0], 1: 99.8, 10: 100.0, 100: 100.0, 1000: 100.0<br>gamma: 0.003: 99.2, 0.01: 99.6, [0.03: 100.0], 0.1: 100.0, 0.3: 100.0, 1: 95.0, 3: 87.0 | C: tie-driven edge (low; inward 1 is 0.2 pts lower)<br>gamma: interior |  |
| int_1 | 102 | additive | C=1 | C: 0.001: 98.0, 0.01: 98.6, 0.1: 99.8, [1: 100.0], 10: 100.0, 100: 100.0, 1000: 100.0 | C: interior | 2.0 |
| int_2 | 100 | LR | C=0.001 | C: [0.001: 79.2], 0.01: 78.8, 0.1: 78.8, 1: 78.8, 10: 78.8, 100: 78.8, 1000: 78.8 | C: true edge (low; inward 0.01 is 0.4 pts lower) | 0.4 |
| int_2 | 100 | RBF-SVM | C=10 gamma=0.03 | C: 0.1: 86.6, 1: 97.4, [10: 99.6], 100: 99.4, 1000: 99.2<br>gamma: 0.003: 87.4, 0.01: 97.6, [0.03: 99.6], 0.1: 99.4, 0.3: 99.0, 1: 97.2, 3: 91.0 | C: interior<br>gamma: interior |  |
| int_2 | 100 | additive | C=0.001 | C: [0.001: 79.0], 0.01: 78.8, 0.1: 78.8, 1: 77.8, 10: 77.4, 100: 78.0, 1000: 77.6 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 1.6 |
| int_2 | 101 | LR | C=0.001 | C: [0.001: 77.8], 0.01: 77.8, 0.1: 77.8, 1: 77.8, 10: 77.8, 100: 77.8, 1000: 77.8 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.0 |
| int_2 | 101 | RBF-SVM | C=10 gamma=0.03 | C: 0.1: 87.0, 1: 97.8, [10: 100.0], 100: 99.8, 1000: 99.8<br>gamma: 0.003: 87.8, 0.01: 98.6, [0.03: 100.0], 0.1: 99.6, 0.3: 98.6, 1: 96.8, 3: 93.8 | C: interior<br>gamma: interior |  |
| int_2 | 101 | additive | C=100 | C: 0.001: 78.2, 0.01: 78.4, 0.1: 79.4, 1: 79.2, 10: 79.4, [100: 80.4], 1000: 80.2 | C: interior | 2.2 |
| int_2 | 102 | LR | C=0.001 | C: [0.001: 75.8], 0.01: 75.6, 0.1: 75.8, 1: 75.8, 10: 75.8, 100: 75.8, 1000: 75.8 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.2 |
| int_2 | 102 | RBF-SVM | C=10 gamma=0.1 | C: 0.1: 95.4, 1: 98.8, [10: 99.6], 100: 99.6, 1000: 99.6<br>gamma: 0.003: 85.0, 0.01: 97.4, 0.03: 99.4, [0.1: 99.6], 0.3: 99.2, 1: 97.2, 3: 93.2 | C: interior<br>gamma: interior |  |
| int_2 | 102 | additive | C=0.01 | C: 0.001: 76.0, [0.01: 76.8], 0.1: 76.2, 1: 76.2, 10: 76.2, 100: 76.4, 1000: 76.6 | C: interior | 0.8 |
| int_3 | 100 | LR | C=0.1 | C: 0.001: 81.8, 0.01: 81.6, [0.1: 82.0], 1: 82.0, 10: 82.0, 100: 82.0, 1000: 82.0 | C: interior | 0.4 |
| int_3 | 100 | RBF-SVM | C=1000 gamma=0.1 | C: 0.1: 84.8, 1: 93.4, 10: 97.4, 100: 98.2, [1000: 98.6]<br>gamma: 0.003: 83.2, 0.01: 96.0, 0.03: 98.4, [0.1: 98.6], 0.3: 97.6, 1: 94.2, 3: 90.2 | C: true edge (high; inward 100 is 0.4 pts lower)<br>gamma: interior |  |
| int_3 | 100 | additive | C=0.001 | C: [0.001: 81.6], 0.01: 80.8, 0.1: 80.6, 1: 80.2, 10: 80.4, 100: 80.2, 1000: 80.2 | C: true edge (low; inward 0.01 is 0.8 pts lower) | 1.4 |
| int_3 | 101 | LR | C=0.001 | C: [0.001: 81.4], 0.01: 81.4, 0.1: 81.2, 1: 81.2, 10: 81.2, 100: 81.2, 1000: 81.2 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.2 |
| int_3 | 101 | RBF-SVM | C=1000 gamma=0.03 | C: 0.1: 80.6, 1: 83.4, 10: 91.8, 100: 98.4, [1000: 99.4]<br>gamma: 0.003: 84.0, 0.01: 97.4, [0.03: 99.4], 0.1: 98.4, 0.3: 98.0, 1: 96.4, 3: 93.0 | C: true edge (high; inward 100 is 1.0 pts lower)<br>gamma: interior |  |
| int_3 | 101 | additive | C=0.1 | C: 0.001: 82.8, 0.01: 83.0, [0.1: 83.4], 1: 81.6, 10: 81.8, 100: 82.0, 1000: 82.6 | C: interior | 1.8 |
| int_3 | 102 | LR | C=0.001 | C: [0.001: 82.2], 0.01: 82.0, 0.1: 82.2, 1: 82.2, 10: 82.2, 100: 82.2, 1000: 82.2 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.2 |
| int_3 | 102 | RBF-SVM | C=100 gamma=0.1 | C: 0.1: 87.0, 1: 96.4, 10: 97.4, [100: 98.2], 1000: 98.0<br>gamma: 0.003: 83.2, 0.01: 92.8, 0.03: 97.8, [0.1: 98.2], 0.3: 97.8, 1: 95.8, 3: 92.0 | C: interior<br>gamma: interior |  |
| int_3 | 102 | additive | C=100 | C: 0.001: 80.4, 0.01: 80.6, 0.1: 80.8, 1: 80.2, 10: 80.0, [100: 81.2], 1000: 81.0 | C: interior | 1.2 |
| int_4 | 100 | LR | C=0.001 | C: [0.001: 84.4], 0.01: 83.8, 0.1: 83.8, 1: 83.8, 10: 83.8, 100: 83.8, 1000: 83.8 | C: true edge (low; inward 0.01 is 0.6 pts lower) | 0.6 |
| int_4 | 100 | RBF-SVM | C=100 gamma=0.3 | C: 0.1: 88.4, 1: 94.8, 10: 96.4, [100: 96.6], 1000: 96.6<br>gamma: 0.003: 83.6, 0.01: 83.8, 0.03: 91.4, 0.1: 96.4, [0.3: 96.6], 1: 94.4, 3: 91.0 | C: interior<br>gamma: interior |  |
| int_4 | 100 | additive | C=1 | C: 0.001: 82.8, 0.01: 83.8, 0.1: 84.2, [1: 85.4], 10: 85.0, 100: 84.8, 1000: 84.6 | C: interior | 2.6 |
| int_4 | 101 | LR | C=0.001 | C: [0.001: 83.0], 0.01: 82.6, 0.1: 82.6, 1: 82.6, 10: 82.6, 100: 82.6, 1000: 82.6 | C: true edge (low; inward 0.01 is 0.4 pts lower) | 0.4 |
| int_4 | 101 | RBF-SVM | C=10 gamma=0.3 | C: 0.1: 86.8, 1: 94.2, [10: 95.8], 100: 95.4, 1000: 95.4<br>gamma: 0.003: 82.4, 0.01: 81.0, 0.03: 81.8, 0.1: 93.8, [0.3: 95.8], 1: 93.8, 3: 90.4 | C: interior<br>gamma: interior |  |
| int_4 | 101 | additive | C=1 | C: 0.001: 82.2, 0.01: 82.8, 0.1: 83.8, [1: 84.0], 10: 83.2, 100: 82.8, 1000: 82.8 | C: interior | 1.8 |
| int_4 | 102 | LR | C=0.001 | C: [0.001: 82.2], 0.01: 82.0, 0.1: 82.0, 1: 81.8, 10: 81.8, 100: 81.8, 1000: 81.8 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.4 |
| int_4 | 102 | RBF-SVM | C=100 gamma=0.3 | C: 0.1: 86.2, 1: 94.6, 10: 95.8, [100: 96.0], 1000: 96.0<br>gamma: 0.003: 81.0, 0.01: 81.2, 0.03: 89.8, 0.1: 95.4, [0.3: 96.0], 1: 94.6, 3: 91.6 | C: interior<br>gamma: interior |  |
| int_4 | 102 | additive | C=10 | C: 0.001: 80.6, 0.01: 80.8, 0.1: 81.2, 1: 81.4, [10: 82.0], 100: 81.8, 1000: 82.0 | C: interior | 1.4 |
| int_5 | 100 | LR | C=0.001 | C: [0.001: 82.2], 0.01: 81.8, 0.1: 82.0, 1: 81.8, 10: 81.8, 100: 81.8, 1000: 81.8 | C: true edge (low; inward 0.01 is 0.4 pts lower) | 0.4 |
| int_5 | 100 | RBF-SVM | C=10 gamma=0.3 | C: 0.1: 83.4, 1: 89.8, [10: 91.4], 100: 90.6, 1000: 90.6<br>gamma: 0.003: 81.6, 0.01: 81.0, 0.03: 81.6, 0.1: 87.2, [0.3: 91.4], 1: 90.8, 3: 86.2 | C: interior<br>gamma: interior |  |
| int_5 | 100 | additive | C=10 | C: 0.001: 81.2, 0.01: 81.6, 0.1: 81.0, 1: 81.8, [10: 82.2], 100: 82.2, 1000: 82.2 | C: interior | 1.2 |
| int_5 | 101 | LR | C=0.001 | C: [0.001: 83.8], 0.01: 83.8, 0.1: 83.6, 1: 83.8, 10: 83.8, 100: 83.8, 1000: 83.8 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.2 |
| int_5 | 101 | RBF-SVM | C=10 gamma=0.3 | C: 0.1: 85.2, 1: 89.6, [10: 91.2], 100: 91.0, 1000: 91.0<br>gamma: 0.003: 83.8, 0.01: 83.0, 0.03: 84.2, 0.1: 87.4, [0.3: 91.2], 1: 90.4, 3: 86.2 | C: interior<br>gamma: interior |  |
| int_5 | 101 | additive | C=1 | C: 0.001: 83.0, 0.01: 83.2, 0.1: 84.0, [1: 84.6], 10: 84.2, 100: 84.2, 1000: 84.0 | C: interior | 1.6 |
| int_5 | 102 | LR | C=0.01 | C: 0.001: 86.8, [0.01: 87.4], 0.1: 86.8, 1: 87.2, 10: 87.2, 100: 87.2, 1000: 87.2 | C: interior | 0.6 |
| int_5 | 102 | RBF-SVM | C=100 gamma=0.1 | C: 0.1: 87.2, 1: 87.2, 10: 89.8, [100: 92.4], 1000: 92.0<br>gamma: 0.003: 87.0, 0.01: 86.4, 0.03: 85.6, [0.1: 92.4], 0.3: 92.4, 1: 91.2, 3: 86.4 | C: interior<br>gamma: interior |  |
| int_5 | 102 | additive | C=10 | C: 0.001: 84.2, 0.01: 84.8, 0.1: 86.4, 1: 87.4, [10: 87.6], 100: 87.2, 1000: 87.4 | C: interior | 3.4 |
| int_6 | 100 | LR | C=0.1 | C: 0.001: 87.8, 0.01: 87.8, [0.1: 88.4], 1: 88.4, 10: 88.4, 100: 88.4, 1000: 88.4 | C: interior | 0.6 |
| int_6 | 100 | RBF-SVM | C=1 gamma=1 | C: 0.1: 87.8, [1: 90.4], 10: 90.2, 100: 90.2, 1000: 90.2<br>gamma: 0.003: 87.8, 0.01: 87.8, 0.03: 87.8, 0.1: 87.2, 0.3: 87.8, [1: 90.4], 3: 86.0 | C: interior<br>gamma: interior |  |
| int_6 | 100 | additive | C=1 | C: 0.001: 86.2, 0.01: 86.0, 0.1: 86.4, [1: 87.4], 10: 87.2, 100: 87.0, 1000: 87.0 | C: interior | 1.4 |
| int_6 | 101 | LR | C=0.001 | C: [0.001: 88.0], 0.01: 87.6, 0.1: 88.0, 1: 88.0, 10: 88.0, 100: 88.0, 1000: 88.0 | C: true edge (low; inward 0.01 is 0.4 pts lower) | 0.4 |
| int_6 | 101 | RBF-SVM | C=10 gamma=1 | C: 0.1: 90.8, 1: 91.8, [10: 92.0], 100: 92.0, 1000: 92.0<br>gamma: 0.003: 88.2, 0.01: 88.2, 0.03: 86.6, 0.1: 86.2, 0.3: 90.2, [1: 92.0], 3: 88.4 | C: interior<br>gamma: interior |  |
| int_6 | 101 | additive | C=1 | C: 0.001: 86.0, 0.01: 87.0, 0.1: 87.6, [1: 87.8], 10: 87.6, 100: 86.8, 1000: 86.6 | C: interior | 1.8 |
| int_6 | 102 | LR | C=1 | C: 0.001: 88.0, 0.01: 88.0, 0.1: 88.4, [1: 88.6], 10: 88.6, 100: 88.6, 1000: 88.6 | C: interior | 0.6 |
| int_6 | 102 | RBF-SVM | C=10 gamma=1 | C: 0.1: 91.2, 1: 92.8, [10: 93.0], 100: 93.0, 1000: 93.0<br>gamma: 0.003: 88.2, 0.01: 88.4, 0.03: 87.4, 0.1: 87.8, 0.3: 90.4, [1: 93.0], 3: 90.4 | C: interior<br>gamma: interior |  |
| int_6 | 102 | additive | C=1 | C: 0.001: 84.6, 0.01: 85.2, 0.1: 86.4, [1: 87.8], 10: 87.4, 100: 87.2, 1000: 87.2 | C: interior | 3.2 |
| int_7 | 100 | LR | C=10 | C: 0.001: 91.8, 0.01: 92.0, 0.1: 92.0, 1: 92.0, [10: 92.2], 100: 92.2, 1000: 92.2 | C: interior | 0.4 |
| int_7 | 100 | RBF-SVM | C=10 gamma=1 | C: 0.1: 91.8, 1: 92.6, [10: 93.0], 100: 93.0, 1000: 93.0<br>gamma: 0.003: 92.2, 0.01: 91.8, 0.03: 91.0, 0.1: 89.8, 0.3: 90.8, [1: 93.0], 3: 91.8 | C: interior<br>gamma: interior |  |
| int_7 | 100 | additive | C=0.01 | C: 0.001: 91.6, [0.01: 91.8], 0.1: 91.8, 1: 91.4, 10: 91.4, 100: 91.4, 1000: 91.4 | C: interior | 0.4 |
| int_7 | 101 | LR | C=0.001 | C: [0.001: 91.8], 0.01: 91.6, 0.1: 91.6, 1: 91.6, 10: 91.6, 100: 91.6, 1000: 91.6 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.2 |
| int_7 | 101 | RBF-SVM | C=1 gamma=0.03 | C: 0.1: 91.6, [1: 92.0], 10: 92.0, 100: 90.8, 1000: 88.4<br>gamma: 0.003: 91.8, 0.01: 91.6, [0.03: 92.0], 0.1: 91.2, 0.3: 91.4, 1: 91.0, 3: 89.0 | C: interior<br>gamma: interior |  |
| int_7 | 101 | additive | C=1 | C: 0.001: 91.4, 0.01: 91.4, 0.1: 91.8, [1: 92.0], 10: 92.0, 100: 92.0, 1000: 91.6 | C: interior | 0.6 |
| int_7 | 102 | LR | C=0.001 | C: [0.001: 93.2], 0.01: 93.2, 0.1: 93.0, 1: 93.0, 10: 93.0, 100: 93.0, 1000: 93.0 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.2 |
| int_7 | 102 | RBF-SVM | C=10 gamma=1 | C: 0.1: 92.4, 1: 94.6, [10: 95.0], 100: 95.0, 1000: 95.0<br>gamma: 0.003: 92.6, 0.01: 92.6, 0.03: 93.0, 0.1: 91.2, 0.3: 91.4, [1: 95.0], 3: 94.0 | C: interior<br>gamma: interior |  |
| int_7 | 102 | additive | C=0.001 | C: [0.001: 92.8], 0.01: 92.6, 0.1: 92.6, 1: 92.4, 10: 92.4, 100: 92.6, 1000: 92.2 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.6 |
| int_8 | 100 | LR | C=0.001 | C: [0.001: 52.0], 0.01: 51.8, 0.1: 51.8, 1: 52.0, 10: 52.0, 100: 52.0, 1000: 52.0 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.2 |
| int_8 | 100 | RBF-SVM | C=10 gamma=1 | C: 0.1: 52.2, 1: 56.0, [10: 56.8], 100: 56.8, 1000: 56.8<br>gamma: 0.003: 50.4, 0.01: 52.0, 0.03: 52.2, 0.1: 52.0, 0.3: 51.8, [1: 56.8], 3: 56.4 | C: interior<br>gamma: interior |  |
| int_8 | 100 | additive | C=100 | C: 0.001: 52.0, 0.01: 52.2, 0.1: 52.4, 1: 52.2, 10: 53.2, [100: 53.4], 1000: 53.0 | C: interior | 1.4 |
| int_8 | 101 | LR | C=1 | C: 0.001: 48.2, 0.01: 48.2, 0.1: 48.6, [1: 48.8], 10: 48.8, 100: 48.8, 1000: 48.8 | C: interior | 0.6 |
| int_8 | 101 | RBF-SVM | C=1 gamma=3 | C: 0.1: 54.2, [1: 63.4], 10: 63.2, 100: 63.2, 1000: 63.2<br>gamma: 0.003: 46.0, 0.01: 46.6, 0.03: 50.4, 0.1: 50.6, 0.3: 53.6, 1: 62.4, [3: 63.4] | C: interior<br>gamma: true edge (high; inward 1 is 1.0 pts lower) |  |
| int_8 | 101 | additive | C=100 | C: 0.001: 50.0, 0.01: 50.0, 0.1: 50.6, 1: 50.2, 10: 49.8, [100: 51.2], 1000: 50.8 | C: interior | 1.4 |
| int_8 | 102 | LR | C=0.001 | C: [0.001: 50.6], 0.01: 50.6, 0.1: 50.6, 1: 50.6, 10: 50.6, 100: 50.6, 1000: 50.6 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.0 |
| int_8 | 102 | RBF-SVM | C=10 gamma=3 | C: 0.1: 56.6, 1: 58.4, [10: 59.0], 100: 59.0, 1000: 59.0<br>gamma: 0.003: 52.0, 0.01: 50.8, 0.03: 50.2, 0.1: 51.6, 0.3: 52.4, 1: 56.6, [3: 59.0] | C: interior<br>gamma: true edge (high; inward 1 is 2.4 pts lower) |  |
| int_8 | 102 | additive | C=0.1 | C: 0.001: 54.0, 0.01: 52.4, [0.1: 55.2], 1: 50.4, 10: 50.6, 100: 49.2, 1000: 49.8 | C: interior | 6.0 |
| add_curved | 100 | LR | C=0.01 | C: 0.001: 48.0, [0.01: 48.4], 0.1: 48.4, 1: 48.4, 10: 48.4, 100: 48.4, 1000: 48.4 | C: interior | 0.4 |
| add_curved | 100 | RBF-SVM | C=1000 gamma=0.01 | C: 0.1: 58.6, 1: 84.8, 10: 97.6, 100: 99.8, [1000: 100.0]<br>gamma: 0.003: 99.8, [0.01: 100.0], 0.03: 99.8, 0.1: 99.2, 0.3: 97.0, 1: 89.8, 3: 79.8 | C: tie-driven edge (high; inward 100 is 0.2 pts lower)<br>gamma: interior |  |
| add_curved | 100 | additive | C=10 | C: 0.001: 95.0, 0.01: 96.4, 0.1: 99.4, 1: 99.8, [10: 100.0], 100: 100.0, 1000: 100.0 | C: interior | 5.0 |
| add_curved | 101 | LR | C=0.001 | C: [0.001: 52.0], 0.01: 51.8, 0.1: 51.8, 1: 52.0, 10: 52.0, 100: 52.0, 1000: 52.0 | C: tie-driven edge (low; inward 0.01 is 0.2 pts lower) | 0.2 |
| add_curved | 101 | RBF-SVM | C=1000 gamma=0.003 | C: 0.1: 56.4, 1: 58.6, 10: 84.4, 100: 97.6, [1000: 100.0]<br>gamma: [0.003: 100.0], 0.01: 99.8, 0.03: 99.4, 0.1: 99.4, 0.3: 96.6, 1: 90.6, 3: 80.0 | C: true edge (high; inward 100 is 2.4 pts lower)<br>gamma: tie-driven edge (low; inward 0.01 is 0.2 pts lower) |  |
| add_curved | 101 | additive | C=10 | C: 0.001: 93.6, 0.01: 95.2, 0.1: 98.2, 1: 99.6, [10: 99.8], 100: 99.8, 1000: 99.6 | C: interior | 6.2 |
| add_curved | 102 | LR | C=0.001 | C: [0.001: 47.4], 0.01: 47.4, 0.1: 47.2, 1: 47.2, 10: 47.2, 100: 47.2, 1000: 47.2 | C: tie-driven edge (low; inward 0.01 is 0.0 pts lower) | 0.2 |
| add_curved | 102 | RBF-SVM | C=1000 gamma=0.003 | C: 0.1: 52.4, 1: 54.6, 10: 86.8, 100: 98.8, [1000: 100.0]<br>gamma: [0.003: 100.0], 0.01: 99.8, 0.03: 99.4, 0.1: 99.0, 0.3: 97.4, 1: 89.4, 3: 78.6 | C: true edge (high; inward 100 is 1.2 pts lower)<br>gamma: tie-driven edge (low; inward 0.01 is 0.2 pts lower) |  |
| add_curved | 102 | additive | C=10 | C: 0.001: 94.6, 0.01: 95.0, 0.1: 98.4, 1: 99.8, [10: 100.0], 100: 99.8, 1000: 99.6 | C: interior | 5.4 |

Counts per (task, seed, axis): LR: interior 8, tie-driven edge 14, true edge 5; RBF-SVM: interior 43, tie-driven edge 5, true edge 6; additive: interior 24, tie-driven edge 2, true edge 1

## 2. Refits on the extended grid

| task | model | seed | best val % (orig -> ext) | val gain (pts) | extended choice | test % (orig -> ext; reported only) | test change (pts) | new fits |
|---|---|---|---|---|---|---|---|---|
| int_2 | LR | 100 | 79.2 -> 79.2 | +0.0 | C=1e-06 | 76.7 -> 76.3 | -0.4 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_2 | LR | 101 | 77.8 -> 78.0 | +0.2 | C=1e-06 | 77.3 -> 77.2 | -0.1 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_2 | LR | 102 | 75.8 -> 76.0 | +0.2 | C=1e-06 | 80.9 -> 81.1 | +0.2 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_3 | RBF-SVM | 100 | 98.6 -> 98.8 | +0.2 | C=100000 gamma=0.03 | 98.0 -> 98.6 | +0.6 | 64 ok, 0 timed out, 0 errors, 0 missing |
| int_3 | RBF-SVM | 101 | 99.4 -> 99.4 | +0.0 | C=1000 gamma=0.03 (unchanged) | 99.2 -> 99.2 | +0.0 | 64 ok, 0 timed out, 0 errors, 0 missing |
| int_3 | RBF-SVM | 102 | 98.2 -> 98.8 | +0.6 | C=100000 gamma=0.01 | 98.4 -> 99.2 | +0.8 | 64 ok, 0 timed out, 0 errors, 0 missing |
| int_3 | additive | 100 | 81.6 -> 81.6 | +0.0 | C=1e-06 | 77.6 -> 77.5 | -0.1 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_3 | additive | 101 | 83.4 -> 83.4 | +0.0 | C=0.1 (unchanged) | 82.6 -> 82.6 | +0.0 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_3 | additive | 102 | 81.2 -> 81.2 | +0.0 | C=100 (unchanged) | 81.1 -> 81.1 | +0.0 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_4 | LR | 100 | 84.4 -> 85.0 | +0.6 | C=1e-06 | 85.2 -> 84.9 | -0.3 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_4 | LR | 101 | 83.0 -> 83.0 | +0.0 | C=0.001 (unchanged) | 84.1 -> 84.1 | +0.0 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_4 | LR | 102 | 82.2 -> 82.2 | +0.0 | C=1e-06 | 85.3 -> 85.6 | +0.3 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_5 | LR | 100 | 82.2 -> 82.2 | +0.0 | C=1e-06 | 86.7 -> 86.8 | +0.1 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_5 | LR | 101 | 83.8 -> 83.8 | +0.0 | C=1e-06 | 85.7 -> 85.3 | -0.4 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_5 | LR | 102 | 87.4 -> 87.4 | +0.0 | C=0.01 (unchanged) | 86.5 -> 86.5 | +0.0 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_6 | LR | 100 | 88.4 -> 88.4 | +0.0 | C=0.1 (unchanged) | 88.0 -> 88.0 | +0.0 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_6 | LR | 101 | 88.0 -> 88.0 | +0.0 | C=1e-06 | 88.4 -> 88.6 | +0.2 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_6 | LR | 102 | 88.6 -> 88.6 | +0.0 | C=1 (unchanged) | 87.1 -> 87.1 | +0.0 | 6 ok, 0 timed out, 0 errors, 0 missing |
| int_8 | RBF-SVM | 100 | 56.8 -> 56.8 | +0.0 | C=10 gamma=1 (unchanged) | 58.8 -> 58.8 | +0.0 | 58 ok, 6 timed out, 0 errors, 0 missing |
| int_8 | RBF-SVM | 101 | 63.4 -> 63.4 | +0.0 | C=1 gamma=3 (unchanged) | 58.3 -> 58.3 | +0.0 | 58 ok, 6 timed out, 0 errors, 0 missing |
| int_8 | RBF-SVM | 102 | 59.0 -> 59.0 | +0.0 | C=10 gamma=3 (unchanged) | 58.8 -> 58.8 | +0.0 | 58 ok, 6 timed out, 0 errors, 0 missing |
| add_curved | RBF-SVM | 100 | 100.0 -> 100.0 | +0.0 | C=1000 gamma=0.01 (unchanged) | 99.6 -> 99.6 | +0.0 | 64 ok, 0 timed out, 0 errors, 0 missing |
| add_curved | RBF-SVM | 101 | 100.0 -> 100.0 | +0.0 | C=1000 gamma=0.003 (unchanged) | 99.7 -> 99.7 | +0.0 | 64 ok, 0 timed out, 0 errors, 0 missing |
| add_curved | RBF-SVM | 102 | 100.0 -> 100.0 | +0.0 | C=1000 gamma=0.003 (unchanged) | 99.7 -> 99.7 | +0.0 | 64 ok, 0 timed out, 0 errors, 0 missing |

## 3. Gaps per task (mean over seeds, points)

Extended = every refitted model at its extended choice; other models unchanged.

| task | svm_lr_gap orig | extended | change | interaction_gap orig | extended | change | models refitted |
|---|---|---|---|---|---|---|---|
| int_1 | 0.20 | 0.20 | +0.00 | -0.23 | -0.23 | +0.00 | none |
| int_2 | 20.83 | 20.93 | +0.10 | 21.83 | 21.83 | +0.00 | LR |
| int_3 | 18.13 | 18.60 | +0.47 | 18.10 | 18.60 | +0.50 | RBF-SVM, additive |
| int_4 | 11.13 | 11.13 | +0.00 | 11.53 | 11.53 | +0.00 | LR |
| int_5 | 6.63 | 6.73 | +0.10 | 6.73 | 6.73 | +0.00 | LR |
| int_6 | 3.83 | 3.77 | -0.07 | 4.33 | 4.33 | +0.00 | LR |
| int_7 | 0.97 | 0.97 | +0.00 | 1.07 | 1.07 | +0.00 | none |
| int_8 | 9.93 | 9.93 | +0.00 | 8.83 | 8.83 | +0.00 | RBF-SVM |
| add_curved | 50.40 | 50.40 | +0.00 | -0.33 | -0.33 | +0.00 | RBF-SVM |

## 4. Verdicts

| task | model | verdict | reason |
|---|---|---|---|
| int_2 | LR | no action | all changes below the thresholds |
| int_3 | RBF-SVM | extend | validation gain >= 0.4 pts on some seed (max 0.60); test change >= 0.5 pts on some seed (max |change| 0.80) |
| int_3 | additive | no action | all changes below the thresholds |
| int_4 | LR | extend | validation gain >= 0.4 pts on some seed (max 0.60) |
| int_5 | LR | no action | all changes below the thresholds |
| int_6 | LR | no action | all changes below the thresholds |
| int_8 | RBF-SVM | no action | all changes below the thresholds |
| add_curved | RBF-SVM | no action | all changes below the thresholds |

Every other (task, model): no action (no true edge on any seed).

## 5. Proposed grids

| model | current grid | proposed grid | extra fits per task and seed |
|---|---|---|---|
| LR | C: 0.001, 0.01, 0.1, 1, 10, 100, 1000 | C: 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000, 1e+06 | 6 |
| RBF-SVM | C: 0.1, 1, 10, 100, 1000; gamma: 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3 | C: 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000; gamma: 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30 | 64 |
| additive | C: 0.001, 0.01, 0.1, 1, 10, 100, 1000 | unchanged | 0 |

A model's proposed grid adds all of its extension values if any task has an 'extend' verdict for it. Tasks without a true edge were not refitted; their selections are assumed unchanged.

## 6. Locked checks

- H3 classical inputs on these pilot seeds, current grids: svm_lr_gap add_curved 50.40 vs int_2 20.83 (add_curved larger: True); |interaction_gap| add_curved 0.33 <= 1.0: True.
- With the proposed grids: svm_lr_gap add_curved 50.40 vs int_2 20.83 (add_curved larger: True); |interaction_gap| add_curved 0.33 <= 1.0: True.
- **No locked check would change**: both H3 classical conditions have the same outcome under the current and the proposed grids.
- H1 and H2 use only VQC results; the classical grids do not enter them. The exploratory correlations of the required rung with the gaps would use the changed gaps.

These are pilot seeds (100-102); the main run's classical results come from the main seeds.
