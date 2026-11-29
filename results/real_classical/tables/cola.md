# CoLA (grammatical acceptability) (cola)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 18.1 | 51.3 | 51.6 | 51.0 | 50.6 | 52.0 | 50.0 | 50.8 | 52.0 | 50.0 | 50.8 | +0.30 | +0.60 | 52.0 (native_k1_additive) | 0.480 |
| 31 | 3000 / 500 / 1000 | 18.0 | 52.5 | 51.7 | 53.4 | 50.9 | 53.3 | 53.4 | 53.6 | 53.3 | 53.4 | 53.6 | -0.80 | -1.70 | 53.6 (native_k3_additive) | 0.464 |
| 32 | 3000 / 500 / 1000 | 18.1 | 55.2 | 51.6 | 54.5 | 50.6 | 55.0 | 55.2 | 55.0 | 55.0 | 55.2 | 55.0 | -3.60 | -2.90 | 55.2 (lr) | 0.448 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | none | none | {1,5,6} 0.0006 (threshold 0.0030) | rejection |
| 31 | none | none | {2,4,7} 0.0008 (threshold 0.0030) | rejection |
| 32 | none | none | {3,4,5} 0.0023 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | -1.20 | -1.20 |
| 31 | +0.30 | +0.30 |
| 32 | +0.20 | +0.20 |
