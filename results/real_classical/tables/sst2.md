# SST-2 (sentence sentiment) (sst2)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 21.6 | 89.5 | 89.7 | 89.2 | 87.8 | 89.5 | 89.5 | 89.5 | 89.4 | 89.3 | 89.2 | +0.20 | +0.50 | 89.7 (svm) | 0.103 |
| 31 | 3000 / 500 / 1000 | 21.5 | 88.3 | 88.2 | 88.6 | 86.0 | 88.4 | 89.6 | 89.1 | 89.1 | 88.9 | 88.6 | -0.10 | -0.40 | 89.6 (native_k2_additive) | 0.104 |
| 32 | 3000 / 500 / 1000 | 21.6 | 87.2 | 87.7 | 87.7 | 87.4 | 87.6 | 87.9 | 87.8 | 87.6 | 87.9 | 87.8 | +0.50 | +0.00 | 87.9 (native_k2_additive) | 0.121 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | {2,5} | {2,5} 0.0062 ± 0.0017 | {1,2} 0.0010 (threshold 0.0030) | rejection |
| 31 | {2,5} | {2,5} 0.0037 ± 0.0018 | {5,7} 0.0010 (threshold 0.0030) | rejection |
| 32 | none | none | {2,5} 0.0023 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | -0.10 | +0.00 |
| 31 | -0.20 | +1.20 |
| 32 | +0.30 | +0.30 |
