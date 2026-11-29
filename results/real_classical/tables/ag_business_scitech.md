# AG News (Business vs Sci/Tech) (ag_business_scitech)

Classical models on the 8 angle features (8 principal components of the stored 768-d embeddings, fitted on the training split, min-max scaled to [0, pi]). Test accuracy in %.

| seed | train / val / test | EV of 8 PCs (%) | LR | SVM | additive | HGB | native k=1 additive | native k=2 additive | native k=3 additive | native k=1 detected | native k=2 detected | native k=3 detected | svm_lr_gap | interaction_gap | ceiling (model) | p_eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3000 / 500 / 1000 | 17.0 | 86.8 | 88.7 | 86.3 | 86.8 | 86.7 | 85.5 | 86.4 | 86.7 | n/a | n/a | +1.90 | +2.40 | 88.7 (svm) | 0.113 |
| 31 | 3000 / 500 / 1000 | 17.0 | 87.2 | 88.0 | 86.6 | 88.2 | 87.4 | 87.2 | 86.5 | 87.5 | 87.5 | n/a | +0.80 | +1.40 | 88.2 (hgb) | 0.118 |
| 32 | 3000 / 500 / 1000 | 17.2 | 86.2 | 88.7 | 87.8 | 87.8 | 87.0 | 88.2 | 88.1 | 87.0 | n/a | n/a | +2.50 | +0.90 | 88.7 (svm) | 0.113 |

## Detector (frozen, k = 1 native columns, training split)

| seed | detected groups | accepted (mean CV log-loss improvement ± SE) | best rejected | stopped |
|---|---|---|---|---|
| 30 | {0,2,3,5,6,7} | {0,2,3} 0.0065 ± 0.0004; {5,6,7} 0.0055 ± 0.0014; {2,5,6} 0.0034 ± 0.0011 | {3,5,7} 0.0023 (threshold 0.0030) | rejection |
| 31 | {0,2,3,5,6} | {2,5,6} 0.0078 ± 0.0007; {0,2,3} 0.0038 ± 0.0009 | {3,6} 0.0024 (threshold 0.0030) | rejection |
| 32 | {0,2,3,4,5,6,7} | {3,5,7} 0.0067 ± 0.0008; {0,2,3} 0.0055 ± 0.0009; {0,2,6} 0.0045 ± 0.0006; {2,4,5} 0.0038 ± 0.0009 | {0,4,5} 0.0022 (threshold 0.0030) | rejection |

## Frequency headroom (points; max(acc k = 2, 3) - acc k = 1, same groups)

| seed | with detected groups | additive only |
|---|---|---|
| 30 | n/a (a k was not fitted: too many columns) | -0.30 |
| 31 | n/a (a k was not fitted: too many columns) | -0.20 |
| 32 | n/a (a k was not fitted: too many columns) | +1.20 |
