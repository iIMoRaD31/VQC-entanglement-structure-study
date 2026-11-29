# Approximation of arbitrary boundaries by native models of limited interaction order

Test accuracy (%) on 20000 test points; 20000 training points, an independent validation draw of 5000 points for C (logistic models) and the HistGradientBoosting grid. Native columns: cos x_i and sin x_i - 2/pi and their products (order <= k: all products over <= k features). Labels: score > median. Boundary families: see `src/structure/approx.py`; settings in `approx`.

| family | boundaries | additive (order 1) (%) | order <= 2 (%) | order <= 3 (%) | HistGradientBoosting (%) |
|---|---|---|---|---|---|
| sparse | 10 | 92.4 ± 5.3 | 96.2 ± 2.8 | 97.8 ± 1.1 | 97.7 ± 0.8 |
| dense | 10 | 91.0 ± 2.3 | 94.2 ± 1.4 | 96.6 ± 0.8 | 95.8 ± 0.6 |

## Every boundary

| family | index | units (features) | test positive % | additive (order 1) (%) | order <= 2 (%) | order <= 3 (%) | HistGradientBoosting (%) | C order_le_1 | C order_le_2 | C order_le_3 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 16 units, each on all 8 features | 49.9 | 91.4 | 94.2 | 96.7 | 96.0 | 1 | 1 | 1 |
| dense | 1 | 16 units, each on all 8 features | 50.8 | 92.2 | 94.9 | 97.5 | 96.2 | 0.001 | 100 | 1 |
| dense | 2 | 16 units, each on all 8 features | 50.8 | 85.7 | 91.7 | 95.7 | 94.7 | 0.1 | 0.1 | 1 |
| dense | 3 | 16 units, each on all 8 features | 49.9 | 92.2 | 95.1 | 96.8 | 95.9 | 0.1 | 1 | 1000 |
| dense | 4 | 16 units, each on all 8 features | 50.1 | 91.8 | 95.1 | 96.8 | 96.2 | 0.1 | 1 | 10 |
| dense | 5 | 16 units, each on all 8 features | 49.5 | 88.3 | 91.8 | 95.1 | 94.8 | 0.01 | 1 | 100 |
| dense | 6 | 16 units, each on all 8 features | 49.8 | 93.5 | 95.7 | 97.3 | 96.4 | 0.1 | 10 | 10 |
| dense | 7 | 16 units, each on all 8 features | 50.3 | 92.9 | 95.2 | 97.3 | 96.6 | 10 | 1 | 10 |
| dense | 8 | 16 units, each on all 8 features | 50.2 | 90.5 | 95.0 | 97.0 | 95.8 | 1 | 10 | 1 |
| dense | 9 | 16 units, each on all 8 features | 49.7 | 91.4 | 93.6 | 96.2 | 95.7 | 0.1 | 100 | 10 |
| sparse | 0 | {6} {5,7} {0} {2} {3,4} {0,4,5} | 49.2 | 96.7 | 98.6 | 98.5 | 98.4 | 10 | 100 | 100 |
| sparse | 1 | {0,4} {2,6,7} {2} {1,2} {1,6,7} {2,5,6} | 49.6 | 97.9 | 98.9 | 98.7 | 98.4 | 1 | 100 | 1 |
| sparse | 2 | {4,6} {3,4,7} {4,5,7} {6} {6} {1,2,4} | 49.8 | 81.9 | 92.4 | 96.6 | 97.7 | 0.01 | 100 | 10 |
| sparse | 3 | {0,3,4} {3} {6} {2,6} {0} {7} | 50.6 | 94.5 | 98.2 | 98.7 | 98.5 | 0.1 | 100 | 1 |
| sparse | 4 | {0,5} {2,4} {5,6,7} {1} {0,2,5} {1,3,7} | 50.3 | 95.5 | 97.8 | 98.2 | 97.7 | 0.1 | 1 | 10 |
| sparse | 5 | {1,5,6} {3,6} {2} {6} {4,5,6} {0,2} | 49.2 | 96.8 | 99.1 | 98.8 | 98.5 | 1 | 1000 | 10 |
| sparse | 6 | {0,3,7} {5} {4,5,7} {2,5} {1,3,6} {2,7} | 50.6 | 88.5 | 92.1 | 96.9 | 96.6 | 0.1 | 1 | 100 |
| sparse | 7 | {1} {4} {1,3,4} {5,6} {5} {2} | 49.8 | 95.0 | 96.7 | 98.3 | 98.0 | 1 | 1000 | 100 |
| sparse | 8 | {1,2} {1,5} {2,4} {1,2,6} {7} {0} | 50.1 | 87.4 | 93.7 | 95.7 | 96.5 | 0.1 | 100 | 10 |
| sparse | 9 | {0,5,6} {5,7} {1,2,3} {7} {0,2,3} {1,5} | 50.2 | 89.4 | 94.8 | 97.2 | 97.0 | 10 | 1000 | 10 |
