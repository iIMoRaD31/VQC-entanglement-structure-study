# LIAR (statement truthfulness) (liar)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 20.6 | 60.1 | 61.1 | 60.4 | 58.1 | 60.3 | 60.4 | 61.2 | 60.3 | 60.4 | 61.2 | +1.00 | +0.70 | 61.2 (native_k3_additive) | 0.388 |
| 31 | 3000 / 500 / 1000 | 20.5 | 61.3 | 60.6 | 59.3 | 57.9 | 59.9 | 59.2 | 58.7 | 60.1 | 59.1 | 57.9 | -0.70 | +1.30 | 61.3 (lr) | 0.387 |
| 32 | 3000 / 500 / 1000 | 20.3 | 59.0 | 57.4 | 58.1 | 56.2 | 59.8 | 59.2 | 59.1 | 59.2 | 59.5 | 58.6 | -1.60 | -0.70 | 59.8 (native_k1_additive) | 0.402 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | none | none | {0,1,4} 0.0027 (threshold 0.0030) | rejection |
| 31 | {0,1,7} | {0,1,7} 0.0034 ± 0.0007 | {0,3,4} 0.0012 (threshold 0.0030) | rejection |
| 32 | {0,1,5} | {0,1,5} 0.0033 ± 0.0009 | {2,3} 0.0023 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | +0.90 | +0.90 |
| 31 | -1.00 | -0.70 |
| 32 | +0.30 | -0.60 |
