# QQP (duplicate question pairs) (qqp)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 15.2 | 61.8 | 65.0 | 59.9 | 62.3 | 62.4 | 62.3 | 61.3 | 61.5 | 61.2 | 60.6 | +3.20 | +5.10 | 65.0 (svm) | 0.350 |
| 31 | 3000 / 500 / 1000 | 15.1 | 59.8 | 62.3 | 61.6 | 62.9 | 61.8 | 60.8 | 61.1 | 61.2 | 62.0 | 61.4 | +2.50 | +0.70 | 62.9 (hgb) | 0.371 |
| 32 | 3000 / 500 / 1000 | 15.1 | 57.9 | 61.8 | 56.5 | 62.3 | 60.6 | 60.3 | 60.7 | 61.0 | 61.3 | n/a | +3.90 | +5.30 | 62.3 (hgb) | 0.377 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | {0,6,7} {1,2,3} | {1,2,3} 0.0050 ± 0.0014; {0,6,7} 0.0038 ± 0.0010 | {3,4,6} 0.0021 (threshold 0.0030) | rejection |
| 31 | {1,2,3} | {1,2,3} 0.0061 ± 0.0027 | {1,6,7} 0.0026 (threshold 0.0030) | rejection |
| 32 | {1,2,3,4,5} | {1,2,3} 0.0066 ± 0.0017; {4,5} 0.0041 ± 0.0012; {1,3,4} 0.0045 ± 0.0016 | {1,5,7} 0.0029 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | -0.30 | -0.10 |
| 31 | +0.80 | -0.70 |
| 32 | n/a (a k was not fitted: too many columns) | +0.10 |
