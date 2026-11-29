# Sarcasm headlines (TheOnion vs HuffPost) (sarcasm_headlines)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 13.9 | 69.3 | 73.3 | 71.4 | 71.4 | 70.5 | 71.0 | 70.7 | 70.5 | n/a | n/a | +4.00 | +1.90 | 73.3 (svm) | 0.267 |
| 31 | 3000 / 500 / 1000 | 13.9 | 68.7 | 70.0 | 69.7 | 69.7 | 70.6 | 69.1 | 69.2 | 70.6 | n/a | n/a | +1.30 | +0.30 | 70.6 (native_k1_additive) | 0.294 |
| 32 | 3000 / 500 / 1000 | 14.1 | 70.2 | 72.3 | 70.8 | 70.9 | 71.3 | 71.2 | 70.5 | 70.5 | 70.2 | 69.1 | +2.10 | +1.50 | 72.3 (svm) | 0.277 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | {0,1,2,3,4,5,6} | {0,1,3} 0.0087 ± 0.0014; {2,3} 0.0075 ± 0.0027; {0,5,6} 0.0053 ± 0.0007; {0,3,4} 0.0047 ± 0.0011; {1,4} 0.0031 ± 0.0014 | {0,1,7} 0.0025 (threshold 0.0049) | rejection |
| 31 | {0,1,2,3,4,7} | {0,3} 0.0093 ± 0.0021; {2,3,4} 0.0064 ± 0.0015; {1,4} 0.0058 ± 0.0016; {3,4,7} 0.0031 ± 0.0009 | {0,6} 0.0029 (threshold 0.0030) | rejection |
| 32 | {0,2,3,4} | {2,3} 0.0104 ± 0.0008; {0,3,4} 0.0078 ± 0.0014 | {0,1,4} 0.0027 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | n/a (a k was not fitted: too many columns) | +0.50 |
| 31 | n/a (a k was not fitted: too many columns) | -1.40 |
| 32 | -0.30 | -0.10 |
