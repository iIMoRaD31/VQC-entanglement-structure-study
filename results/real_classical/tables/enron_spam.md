# Enron-Spam (Enron office email vs spam) (enron_spam)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 25.1 | 94.3 | 96.2 | 95.2 | 95.5 | 94.9 | 95.2 | 95.4 | 95.6 | 95.5 | 95.9 | +1.90 | +1.00 | 96.2 (svm) | 0.038 |
| 31 | 3000 / 500 / 1000 | 25.4 | 95.1 | 95.9 | 95.9 | 96.3 | 96.1 | 95.9 | 96.2 | 96.1 | 95.9 | 96.2 | +0.80 | +0.00 | 96.3 (hgb) | 0.037 |
| 32 | 3000 / 500 / 1000 | 24.8 | 95.5 | 96.9 | 95.9 | 95.6 | 96.3 | 96.1 | 96.5 | 96.5 | 96.2 | 95.3 | +1.40 | +1.00 | 96.9 (svm) | 0.031 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | {1,2,7} | {1,2,7} 0.0056 ± 0.0007 | {0,1,2} 0.0019 (threshold 0.0030) | rejection |
| 31 | none | none | {2,5} 0.0024 (threshold 0.0030) | rejection |
| 32 | {1,2,7} | {1,2,7} 0.0034 ± 0.0005 | {1,4,5} 0.0026 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | +0.30 | +0.50 |
| 31 | +0.10 | +0.10 |
| 32 | -0.30 | +0.20 |
