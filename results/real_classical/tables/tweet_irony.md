# TweetEval irony (tweet_irony)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 2940 / 490 / 980 | 19.2 | 63.2 | 63.1 | 62.8 | 61.5 | 64.2 | 63.5 | 63.5 | 63.7 | 63.7 | 62.9 | -0.10 | +0.31 | 64.2 (native_k1_additive) | 0.358 |
| 31 | 2940 / 490 / 980 | 18.9 | 66.6 | 67.0 | 64.0 | 63.5 | 65.7 | 65.8 | 66.6 | 65.8 | 65.8 | 64.0 | +0.41 | +3.06 | 67.0 (svm) | 0.330 |
| 32 | 2940 / 490 / 980 | 19.2 | 62.7 | 62.9 | 61.7 | 62.7 | 62.4 | 60.7 | 61.1 | 62.3 | 61.6 | 61.2 | +0.20 | +1.12 | 62.9 (svm) | 0.371 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | {1,2,7} | {1,2,7} 0.0034 ± 0.0014 | {2,5,6} 0.0028 (threshold 0.0030) | rejection |
| 31 | {0,2,3} | {0,2,3} 0.0038 ± 0.0012 | {2,3,6} 0.0019 (threshold 0.0030) | rejection |
| 32 | {2,4,6} | {2,4,6} 0.0035 ± 0.0015 | {1,2,7} 0.0020 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | +0.00 | -0.71 |
| 31 | +0.00 | +0.92 |
| 32 | -0.71 | -1.33 |
