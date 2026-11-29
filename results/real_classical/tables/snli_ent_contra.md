# SNLI (entailment vs contradiction) (snli_ent_contra)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 24.2 | 55.2 | 59.3 | 55.0 | 59.8 | 58.9 | 57.6 | 56.4 | 58.9 | 57.6 | 56.4 | +4.10 | +4.30 | 59.8 (hgb) | 0.402 |
| 31 | 3000 / 500 / 1000 | 23.8 | 55.9 | 58.4 | 58.1 | 58.8 | 60.0 | 58.7 | 58.2 | 60.0 | 58.7 | 58.2 | +2.50 | +0.30 | 60.0 (native_k1_additive) | 0.400 |
| 32 | 3000 / 500 / 1000 | 23.9 | 57.9 | 61.2 | 58.0 | 58.2 | 59.4 | 60.9 | 60.0 | 59.4 | 60.9 | 60.0 | +3.30 | +3.20 | 61.2 (svm) | 0.388 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | none | none | {1,3} 0.0014 (threshold 0.0030) | rejection |
| 31 | none | none | {1,5} 0.0014 (threshold 0.0030) | rejection |
| 32 | none | none | {1,3,6} 0.0019 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | -1.30 | -1.30 |
| 31 | -1.30 | -1.30 |
| 32 | +1.50 | +1.50 |
