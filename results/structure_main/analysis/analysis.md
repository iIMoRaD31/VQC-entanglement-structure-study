# Structure main analysis (configs/structure_main.yaml)

Lock: `lock/structure_lock.json` (created 2026-11-25T15:42:41.139560+00:00). Seeds [10, 11, 12]; 36 (task, seed) cells, 213 distinct runs, all present. Accuracies in % (mean ± SD over seeds).

## Locked predictions

| prediction | result | detail |
|---|---|---|
| P1 placement | PASS | 4 of 4 placement tasks meet every condition |
| P2 excess | PASS | oracle > ring and > complete on 12 of 12 (need 10) |
| P3 detection | PASS | exact in 36 of 36 (100.0%; need 75%) |
| P4 solution | PASS | detected within tolerance of oracle on 12 of 12; above mismatched and none on 12 of 12 (need 10 each) |

Locked wording: **P1** placement: on each of pair_01, pair_67, pair_02, pair_05, oracle's mean test accuracy is within tolerance of the best topology's (tolerance = max(sample SD (ddof=1) of the best topology's test accuracies, 0.5 points)); mismatched's mean is no more than 2.0 points above none's; for pair_67, pair_02, pair_05, chain_same_count's mean is no more than 2.0 points above none's. P1 holds if every one of these holds. **P2** excess: oracle's mean test accuracy exceeds both ring's and complete's on at least 10 of the 12 tasks. **P3** detection: the detector recovers the exact structure (detected groups = true groups) in at least 75% of the main (task, seed) cases. Note: P3 depends on classical detections only, which are frozen in this lock, so its outcome is fixed when the lock is written. **P4** solution: detected's mean test accuracy is within tolerance of oracle's (detected >= oracle - tolerance) on at least 10 of 12 tasks, and above both mismatched's and none's means on at least 10 of 12 tasks.

**Decided before training (recorded in the lock).** P3 and P4 are kept as specified (user, 2026-11-25). As far as they test the detector, both are decided by the classical detections before any VQC run: this lock freezes the detections, and detected shares the oracle's run in all 36 (task, seed) cells. P3's outcome is therefore fixed when the lock is written, and P4's condition "detected within tolerance of oracle" holds by construction. P4's other condition, detected above mismatched and none, is the same comparison as oracle against mismatched and none; the VQC runs decide it. At lock time: P3 met (36 of 36 exact); detected used the oracle's list in 36 of 36 cells, on every seed for 12 of 12 tasks.

**Changed before the lock (P1).** P1's two limits, mismatched and chain_same_count no more than X points above none, were raised from X = 1.0 to X = 2.0 points after the pilot and before this lock (user, 2026-11-25). Reason: in the pilot (seeds 900 and 901), mismatched minus none on pair_67 reached +1.1 points on one seed from noise alone, while the oracle's gain over none was 18-23 points. The chain limit was raised for the same reason: on pair_67, pair_02 and pair_05, chain_same_count (CNOT 0-1) never joins the interacting pair.

## Accuracy per task and topology

| task | topology | CNOTs | capability Q | shares the run with | seed 10 | seed 11 | seed 12 | mean ± SD (%) |
|---|---|---|---|---|---|---|---|---|
| pair_01 | none | 0 | 0.000 | - | 77.8 | 79.4 | 74.9 | 77.4 ± 2.3 |
| pair_01 | oracle | 1 | 0.092 | detected (3/3), chain_same_count (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_01 | detected | 1 | 0.092 | oracle (3/3), chain_same_count (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_01 | mismatched | 1 | 0.092 | - | 78.3 | 78.8 | 74.7 | 77.3 ± 2.2 |
| pair_01 | chain_same_count | 1 | 0.092 | oracle (3/3), detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_01 | ring | 8 | 0.930 | - | 93.8 | 92.7 | 93.6 | 93.4 ± 0.6 |
| pair_01 | complete | 28 | 0.983 | - | 86.5 | 86.3 | 87.5 | 86.8 ± 0.6 |
| pair_01 | (classical lr) |  |  |  | 77.4 | 78.7 | 74.9 | 77.0 ± 1.9 |
| pair_01 | (classical svm) |  |  |  | 99.2 | 99.3 | 99.9 | 99.5 ± 0.4 |
| pair_01 | (classical additive) |  |  |  | 76.4 | 78.9 | 75.6 | 77.0 ± 1.7 |
| pair_67 | none | 0 | 0.000 | - | 77.7 | 78.1 | 76.3 | 77.4 ± 0.9 |
| pair_67 | oracle | 1 | 0.095 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_67 | detected | 1 | 0.095 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_67 | mismatched | 1 | 0.093 | - | 77.7 | 77.7 | 75.8 | 77.1 ± 1.1 |
| pair_67 | chain_same_count | 1 | 0.092 | - | 77.6 | 77.7 | 76.6 | 77.3 ± 0.6 |
| pair_67 | ring | 8 | 0.930 | - | 95.6 | 86.2 | 87.8 | 89.9 ± 5.0 |
| pair_67 | complete | 28 | 0.983 | - | 86.4 | 90.2 | 87.6 | 88.1 ± 1.9 |
| pair_67 | (classical lr) |  |  |  | 77.9 | 77.9 | 75.6 | 77.1 ± 1.3 |
| pair_67 | (classical svm) |  |  |  | 99.9 | 99.2 | 99.6 | 99.6 ± 0.4 |
| pair_67 | (classical additive) |  |  |  | 77.5 | 75.4 | 75.7 | 76.2 ± 1.1 |
| pair_02 | none | 0 | 0.000 | - | 77.5 | 75.5 | 76.0 | 76.3 ± 1.0 |
| pair_02 | oracle | 1 | 0.093 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_02 | detected | 1 | 0.093 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_02 | mismatched | 1 | 0.092 | - | 77.7 | 75.4 | 75.6 | 76.2 ± 1.3 |
| pair_02 | chain_same_count | 1 | 0.092 | - | 77.8 | 76.1 | 75.5 | 76.5 ± 1.2 |
| pair_02 | ring | 8 | 0.930 | - | 85.2 | 88.0 | 93.3 | 88.8 ± 4.1 |
| pair_02 | complete | 28 | 0.983 | - | 77.2 | 84.3 | 82.5 | 81.3 ± 3.7 |
| pair_02 | (classical lr) |  |  |  | 77.4 | 75.0 | 74.9 | 75.8 ± 1.4 |
| pair_02 | (classical svm) |  |  |  | 99.4 | 99.6 | 98.9 | 99.3 ± 0.4 |
| pair_02 | (classical additive) |  |  |  | 76.5 | 74.6 | 74.0 | 75.0 ± 1.3 |
| pair_05 | none | 0 | 0.000 | - | 78.0 | 75.6 | 78.0 | 77.2 ± 1.4 |
| pair_05 | oracle | 1 | 0.093 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_05 | detected | 1 | 0.093 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| pair_05 | mismatched | 1 | 0.092 | - | 76.8 | 75.3 | 77.9 | 76.7 ± 1.3 |
| pair_05 | chain_same_count | 1 | 0.092 | - | 77.7 | 75.0 | 76.9 | 76.5 ± 1.4 |
| pair_05 | ring | 8 | 0.930 | - | 86.1 | 85.6 | 88.8 | 86.8 ± 1.7 |
| pair_05 | complete | 28 | 0.983 | - | 91.5 | 88.9 | 89.9 | 90.1 ± 1.3 |
| pair_05 | (classical lr) |  |  |  | 78.2 | 75.7 | 77.5 | 77.1 ± 1.3 |
| pair_05 | (classical svm) |  |  |  | 99.7 | 99.6 | 99.1 | 99.5 ± 0.3 |
| pair_05 | (classical additive) |  |  |  | 77.1 | 75.7 | 78.3 | 77.0 ± 1.3 |
| rand_1 | none | 0 | 0.000 | - | 75.5 | 78.5 | 75.7 | 76.6 ± 1.7 |
| rand_1 | oracle | 1 | 0.093 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_1 | detected | 1 | 0.093 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_1 | mismatched | 1 | 0.091 | - | 75.7 | 78.3 | 75.5 | 76.5 ± 1.6 |
| rand_1 | chain_same_count | 1 | 0.092 | - | 75.9 | 78.5 | 76.0 | 76.8 ± 1.5 |
| rand_1 | ring | 8 | 0.930 | - | 88.1 | 90.2 | 87.9 | 88.7 ± 1.3 |
| rand_1 | complete | 28 | 0.983 | - | 84.6 | 85.1 | 81.8 | 83.8 ± 1.8 |
| rand_1 | (classical lr) |  |  |  | 75.7 | 78.5 | 75.8 | 76.7 ± 1.6 |
| rand_1 | (classical svm) |  |  |  | 99.3 | 99.2 | 99.3 | 99.3 ± 0.1 |
| rand_1 | (classical additive) |  |  |  | 74.7 | 78.8 | 75.5 | 76.3 ± 2.2 |
| rand_2 | none | 0 | 0.000 | - | 77.0 | 76.9 | 78.0 | 77.3 ± 0.6 |
| rand_2 | oracle | 2 | 0.185 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_2 | detected | 2 | 0.185 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_2 | mismatched | 2 | 0.212 | - | 75.3 | 76.9 | 78.7 | 77.0 ± 1.7 |
| rand_2 | chain_same_count | 2 | 0.228 | - | 76.7 | 77.4 | 78.1 | 77.4 ± 0.7 |
| rand_2 | ring | 8 | 0.930 | - | 78.8 | 75.6 | 86.6 | 80.3 ± 5.7 |
| rand_2 | complete | 28 | 0.983 | - | 78.1 | 89.5 | 87.6 | 85.1 ± 6.1 |
| rand_2 | (classical lr) |  |  |  | 76.4 | 77.1 | 77.9 | 77.1 ± 0.8 |
| rand_2 | (classical svm) |  |  |  | 98.9 | 99.1 | 99.2 | 99.1 ± 0.2 |
| rand_2 | (classical additive) |  |  |  | 76.7 | 77.1 | 77.6 | 77.1 ± 0.5 |
| rand_3 | none | 0 | 0.000 | - | 80.0 | 76.8 | 80.4 | 79.1 ± 2.0 |
| rand_3 | oracle | 3 | 0.274 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_3 | detected | 3 | 0.274 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_3 | mismatched | 3 | 0.292 | - | 79.8 | 77.3 | 80.0 | 79.0 ± 1.5 |
| rand_3 | chain_same_count | 3 | 0.353 | - | 83.6 | 82.0 | 83.4 | 83.0 ± 0.9 |
| rand_3 | ring | 8 | 0.930 | - | 84.5 | 82.7 | 85.3 | 84.2 ± 1.3 |
| rand_3 | complete | 28 | 0.983 | - | 85.9 | 83.7 | 88.9 | 86.2 ± 2.6 |
| rand_3 | (classical lr) |  |  |  | 79.3 | 76.6 | 79.9 | 78.6 ± 1.8 |
| rand_3 | (classical svm) |  |  |  | 99.4 | 98.3 | 98.8 | 98.8 ± 0.6 |
| rand_3 | (classical additive) |  |  |  | 78.8 | 75.9 | 79.0 | 77.9 ± 1.7 |
| rand_4 | none | 0 | 0.000 | - | 79.9 | 78.0 | 77.2 | 78.4 ± 1.4 |
| rand_4 | oracle | 2 | 0.228 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_4 | detected | 2 | 0.228 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_4 | mismatched | 2 | 0.228 | - | 79.9 | 77.9 | 78.2 | 78.7 ± 1.1 |
| rand_4 | chain_same_count | 2 | 0.228 | - | 79.8 | 77.9 | 77.4 | 78.4 ± 1.3 |
| rand_4 | ring | 8 | 0.930 | - | 84.8 | 92.5 | 73.8 | 83.7 ± 9.4 |
| rand_4 | complete | 28 | 0.983 | - | 81.7 | 80.2 | 85.6 | 82.5 ± 2.8 |
| rand_4 | (classical lr) |  |  |  | 80.5 | 78.9 | 78.8 | 79.4 ± 1.0 |
| rand_4 | (classical svm) |  |  |  | 98.6 | 99.4 | 99.0 | 99.0 ± 0.4 |
| rand_4 | (classical additive) |  |  |  | 80.8 | 76.8 | 78.9 | 78.8 ± 2.0 |
| rand_5 | none | 0 | 0.000 | - | 79.2 | 77.1 | 77.7 | 78.0 ± 1.1 |
| rand_5 | oracle | 3 | 0.316 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_5 | detected | 3 | 0.316 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_5 | mismatched | 3 | 0.289 | - | 79.9 | 77.5 | 78.0 | 78.5 ± 1.3 |
| rand_5 | chain_same_count | 3 | 0.353 | - | 77.9 | 75.5 | 77.1 | 76.8 ± 1.2 |
| rand_5 | ring | 8 | 0.930 | - | 79.9 | 76.5 | 83.2 | 79.9 ± 3.4 |
| rand_5 | complete | 28 | 0.983 | - | 86.4 | 79.0 | 80.9 | 82.1 ± 3.8 |
| rand_5 | (classical lr) |  |  |  | 80.0 | 77.6 | 78.1 | 78.6 ± 1.3 |
| rand_5 | (classical svm) |  |  |  | 98.7 | 97.6 | 98.9 | 98.4 ± 0.7 |
| rand_5 | (classical additive) |  |  |  | 79.5 | 76.5 | 77.2 | 77.7 ± 1.6 |
| rand_6 | none | 0 | 0.000 | - | 79.7 | 77.6 | 77.7 | 78.3 ± 1.2 |
| rand_6 | oracle | 4 | 0.457 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_6 | detected | 4 | 0.457 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_6 | mismatched | 4 | 0.405 | - | 79.4 | 77.9 | 77.4 | 78.2 ± 1.0 |
| rand_6 | chain_same_count | 4 | 0.476 | - | 87.0 | 85.8 | 85.0 | 85.9 ± 1.0 |
| rand_6 | ring | 8 | 0.930 | - | 87.7 | 87.7 | 88.0 | 87.8 ± 0.2 |
| rand_6 | complete | 28 | 0.983 | - | 83.6 | 79.6 | 75.4 | 79.5 ± 4.1 |
| rand_6 | (classical lr) |  |  |  | 79.6 | 77.8 | 77.7 | 78.4 ± 1.1 |
| rand_6 | (classical svm) |  |  |  | 98.7 | 97.3 | 98.3 | 98.1 ± 0.7 |
| rand_6 | (classical additive) |  |  |  | 79.0 | 76.5 | 77.7 | 77.7 ± 1.3 |
| rand_7 | none | 0 | 0.000 | - | 83.0 | 81.6 | 81.3 | 82.0 ± 0.9 |
| rand_7 | oracle | 4 | 0.411 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_7 | detected | 4 | 0.411 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_7 | mismatched | 4 | 0.388 | - | 82.1 | 80.9 | 79.0 | 80.7 ± 1.6 |
| rand_7 | chain_same_count | 4 | 0.476 | - | 87.8 | 87.3 | 87.1 | 87.4 ± 0.4 |
| rand_7 | ring | 8 | 0.930 | - | 84.4 | 83.4 | 84.0 | 83.9 ± 0.5 |
| rand_7 | complete | 28 | 0.983 | - | 84.9 | 83.0 | 84.0 | 84.0 ± 1.0 |
| rand_7 | (classical lr) |  |  |  | 83.8 | 81.5 | 80.7 | 82.0 ± 1.6 |
| rand_7 | (classical svm) |  |  |  | 99.1 | 98.4 | 98.5 | 98.7 ± 0.4 |
| rand_7 | (classical additive) |  |  |  | 82.6 | 81.9 | 80.9 | 81.8 ± 0.9 |
| rand_8 | none | 0 | 0.000 | - | 75.9 | 76.6 | 79.8 | 77.4 ± 2.1 |
| rand_8 | oracle | 3 | 0.321 | detected (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_8 | detected | 3 | 0.321 | oracle (3/3) | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| rand_8 | mismatched | 3 | 0.284 | - | 75.9 | 77.1 | 79.8 | 77.6 ± 2.0 |
| rand_8 | chain_same_count | 3 | 0.353 | - | 87.8 | 86.3 | 89.9 | 88.0 ± 1.8 |
| rand_8 | ring | 8 | 0.930 | - | 87.5 | 83.6 | 89.0 | 86.7 ± 2.8 |
| rand_8 | complete | 28 | 0.983 | - | 82.0 | 79.3 | 84.9 | 82.1 ± 2.8 |
| rand_8 | (classical lr) |  |  |  | 76.9 | 77.3 | 80.7 | 78.3 ± 2.1 |
| rand_8 | (classical svm) |  |  |  | 98.7 | 98.6 | 98.4 | 98.6 ± 0.2 |
| rand_8 | (classical additive) |  |  |  | 76.5 | 77.5 | 79.3 | 77.8 ± 1.4 |

Figure: `figures/accuracy_vs_capability.png` (one point per topology, mean ± SD).

## Placement

| task | best | tolerance (pts) | oracle within tolerance of best | mismatched minus none (pts) | chain_same_count minus none (pts) | all conditions |
|---|---|---|---|---|---|---|
| pair_01 | oracle | 0.50 | yes | -0.10 | (same list as oracle) | yes |
| pair_67 | oracle | 0.50 | yes | -0.30 | -0.07 | yes |
| pair_02 | oracle | 0.50 | yes | -0.10 | +0.13 | yes |
| pair_05 | oracle | 0.50 | yes | -0.53 | -0.67 | yes |

Figure: `figures/placement.png`.

## Excess entanglement

| task | oracle minus ring (pts, paired) | oracle minus complete (pts, paired) | oracle above both means |
|---|---|---|---|
| pair_01 | +6.63 ± 0.59 | +13.23 ± 0.64 | yes |
| pair_67 | +10.13 ± 5.03 | +11.93 ± 1.94 | yes |
| pair_02 | +11.17 ± 4.11 | +18.67 ± 3.69 | yes |
| pair_05 | +13.17 ± 1.72 | +9.90 ± 1.31 | yes |
| rand_1 | +11.27 ± 1.27 | +16.17 ± 1.78 | yes |
| rand_2 | +19.67 ± 5.66 | +14.93 ± 6.11 | yes |
| rand_3 | +15.83 ± 1.33 | +13.83 ± 2.61 | yes |
| rand_4 | +16.30 ± 9.40 | +17.50 ± 2.79 | yes |
| rand_5 | +20.13 ± 3.35 | +17.90 ± 3.84 | yes |
| rand_6 | +12.20 ± 0.17 | +20.47 ± 4.10 | yes |
| rand_7 | +16.07 ± 0.50 | +16.03 ± 0.95 | yes |
| rand_8 | +13.30 ± 2.79 | +17.93 ± 2.80 | yes |

Figure: `figures/excess_oracle_minus_ring_complete.png`.

## Detector

Exact recovery in 36 of 36 (task, seed) cases (frozen in the lock).

| task | seed | true groups | detected groups | exact | pair precision | pair recall | accepted (mean improvement ± SE) |
|---|---|---|---|---|---|---|---|
| pair_01 | 10 | {0,1} | {0,1} | yes | 100.0 | 100.0 | {0,1} 0.4499 ± 0.0135 |
| pair_01 | 11 | {0,1} | {0,1} | yes | 100.0 | 100.0 | {0,1} 0.4344 ± 0.0062 |
| pair_01 | 12 | {0,1} | {0,1} | yes | 100.0 | 100.0 | {0,1} 0.4268 ± 0.0035 |
| pair_02 | 10 | {0,2} | {0,2} | yes | 100.0 | 100.0 | {0,2} 0.4533 ± 0.0073 |
| pair_02 | 11 | {0,2} | {0,2} | yes | 100.0 | 100.0 | {0,2} 0.4282 ± 0.0063 |
| pair_02 | 12 | {0,2} | {0,2} | yes | 100.0 | 100.0 | {0,2} 0.4327 ± 0.0098 |
| pair_05 | 10 | {0,5} | {0,5} | yes | 100.0 | 100.0 | {0,5} 0.4465 ± 0.0038 |
| pair_05 | 11 | {0,5} | {0,5} | yes | 100.0 | 100.0 | {0,5} 0.4636 ± 0.0087 |
| pair_05 | 12 | {0,5} | {0,5} | yes | 100.0 | 100.0 | {0,5} 0.4330 ± 0.0096 |
| pair_67 | 10 | {6,7} | {6,7} | yes | 100.0 | 100.0 | {6,7} 0.4409 ± 0.0137 |
| pair_67 | 11 | {6,7} | {6,7} | yes | 100.0 | 100.0 | {6,7} 0.4354 ± 0.0088 |
| pair_67 | 12 | {6,7} | {6,7} | yes | 100.0 | 100.0 | {6,7} 0.4509 ± 0.0094 |
| rand_1 | 10 | {3,5} | {3,5} | yes | 100.0 | 100.0 | {3,5} 0.4231 ± 0.0031 |
| rand_1 | 11 | {3,5} | {3,5} | yes | 100.0 | 100.0 | {3,5} 0.4324 ± 0.0062 |
| rand_1 | 12 | {3,5} | {3,5} | yes | 100.0 | 100.0 | {3,5} 0.4338 ± 0.0097 |
| rand_2 | 10 | {1,3} {2,7} | {1,3} {2,7} | yes | 100.0 | 100.0 | {2,7} 0.1668 ± 0.0028; {1,3} 0.2584 ± 0.0056 |
| rand_2 | 11 | {1,3} {2,7} | {1,3} {2,7} | yes | 100.0 | 100.0 | {2,7} 0.1521 ± 0.0055; {1,3} 0.2545 ± 0.0128 |
| rand_2 | 12 | {1,3} {2,7} | {1,3} {2,7} | yes | 100.0 | 100.0 | {1,3} 0.1631 ± 0.0061; {2,7} 0.2463 ± 0.0064 |
| rand_3 | 10 | {0,5} {1,3} {4,6} | {0,5} {1,3} {4,6} | yes | 100.0 | 100.0 | {1,3} 0.1050 ± 0.0104; {4,6} 0.1327 ± 0.0094; {0,5} 0.1794 ± 0.0050 |
| rand_3 | 11 | {0,5} {1,3} {4,6} | {0,5} {1,3} {4,6} | yes | 100.0 | 100.0 | {4,6} 0.1202 ± 0.0084; {0,5} 0.1314 ± 0.0051; {1,3} 0.1695 ± 0.0072 |
| rand_3 | 12 | {0,5} {1,3} {4,6} | {0,5} {1,3} {4,6} | yes | 100.0 | 100.0 | {1,3} 0.1117 ± 0.0070; {4,6} 0.1330 ± 0.0101; {0,5} 0.1726 ± 0.0106 |
| rand_4 | 10 | {2,3,4} | {2,3,4} | yes | 100.0 | 100.0 | {2,3,4} 0.3880 ± 0.0074 |
| rand_4 | 11 | {2,3,4} | {2,3,4} | yes | 100.0 | 100.0 | {2,3,4} 0.4031 ± 0.0037 |
| rand_4 | 12 | {2,3,4} | {2,3,4} | yes | 100.0 | 100.0 | {2,3,4} 0.4053 ± 0.0061 |
| rand_5 | 10 | {0,4} {1,2,5} | {0,4} {1,2,5} | yes | 100.0 | 100.0 | {0,4} 0.1777 ± 0.0088; {1,2,5} 0.2453 ± 0.0106 |
| rand_5 | 11 | {0,4} {1,2,5} | {0,4} {1,2,5} | yes | 100.0 | 100.0 | {0,4} 0.1623 ± 0.0101; {1,2,5} 0.2434 ± 0.0087 |
| rand_5 | 12 | {0,4} {1,2,5} | {0,4} {1,2,5} | yes | 100.0 | 100.0 | {0,4} 0.1609 ± 0.0067; {1,2,5} 0.2547 ± 0.0065 |
| rand_6 | 10 | {1,2,4} {5,6,7} | {1,2,4} {5,6,7} | yes | 100.0 | 100.0 | {1,2,4} 0.1534 ± 0.0072; {5,6,7} 0.2464 ± 0.0085 |
| rand_6 | 11 | {1,2,4} {5,6,7} | {1,2,4} {5,6,7} | yes | 100.0 | 100.0 | {5,6,7} 0.1528 ± 0.0065; {1,2,4} 0.2347 ± 0.0044 |
| rand_6 | 12 | {1,2,4} {5,6,7} | {1,2,4} {5,6,7} | yes | 100.0 | 100.0 | {1,2,4} 0.1757 ± 0.0056; {5,6,7} 0.2241 ± 0.0076 |
| rand_7 | 10 | {0,1} {2,3,4} {5,7} | {0,1} {2,3,4} {5,7} | yes | 100.0 | 100.0 | {5,7} 0.1099 ± 0.0071; {0,1} 0.1150 ± 0.0009; {2,3,4} 0.1517 ± 0.0044 |
| rand_7 | 11 | {0,1} {2,3,4} {5,7} | {0,1} {2,3,4} {5,7} | yes | 100.0 | 100.0 | {5,7} 0.0945 ± 0.0062; {0,1} 0.1216 ± 0.0067; {2,3,4} 0.1576 ± 0.0097 |
| rand_7 | 12 | {0,1} {2,3,4} {5,7} | {0,1} {2,3,4} {5,7} | yes | 100.0 | 100.0 | {5,7} 0.1012 ± 0.0075; {2,3,4} 0.1260 ± 0.0112; {0,1} 0.1594 ± 0.0032 |
| rand_8 | 10 | {0,2} {1,3,5} | {0,2} {1,3,5} | yes | 100.0 | 100.0 | {1,3,5} 0.1742 ± 0.0110; {0,2} 0.2547 ± 0.0072 |
| rand_8 | 11 | {0,2} {1,3,5} | {0,2} {1,3,5} | yes | 100.0 | 100.0 | {0,2} 0.1737 ± 0.0077; {1,3,5} 0.2298 ± 0.0096 |
| rand_8 | 12 | {0,2} {1,3,5} | {0,2} {1,3,5} | yes | 100.0 | 100.0 | {0,2} 0.1627 ± 0.0102; {1,3,5} 0.2487 ± 0.0072 |

Interaction-order profile on the main seeds (mean test accuracy, %):

| task | order 1 | order <= 2 | order <= 3 | HGB |
|---|---|---|---|---|
| pair_01 | 77.6 | 99.7 | 99.6 | 98.0 |
| pair_67 | 76.5 | 99.9 | 99.5 | 97.5 |
| pair_02 | 76.4 | 99.8 | 99.5 | 98.3 |
| pair_05 | 77.6 | 99.9 | 99.8 | 97.9 |
| rand_1 | 76.8 | 99.8 | 99.4 | 97.8 |
| rand_2 | 77.6 | 99.9 | 99.4 | 94.8 |
| rand_3 | 78.8 | 100.0 | 99.6 | 95.3 |
| rand_4 | 79.5 | 79.6 | 99.0 | 93.9 |
| rand_5 | 78.6 | 87.7 | 99.3 | 92.4 |
| rand_6 | 78.7 | 78.3 | 99.3 | 88.2 |
| rand_7 | 82.1 | 91.0 | 99.4 | 94.1 |
| rand_8 | 78.0 | 87.4 | 99.4 | 90.6 |

## Solution: detected versus oracle, mismatched and none

| task | detected | oracle | mismatched | none | detected minus oracle (pts) | tolerance (pts) | within tolerance of oracle | above mismatched and none |
|---|---|---|---|---|---|---|---|---|
| pair_01 | 100.0 | 100.0 | 77.3 | 77.4 | +0.00 | 0.50 | yes | yes |
| pair_67 | 100.0 | 100.0 | 77.1 | 77.4 | +0.00 | 0.50 | yes | yes |
| pair_02 | 100.0 | 100.0 | 76.2 | 76.3 | +0.00 | 0.50 | yes | yes |
| pair_05 | 100.0 | 100.0 | 76.7 | 77.2 | +0.00 | 0.50 | yes | yes |
| rand_1 | 100.0 | 100.0 | 76.5 | 76.6 | +0.00 | 0.50 | yes | yes |
| rand_2 | 100.0 | 100.0 | 77.0 | 77.3 | +0.00 | 0.50 | yes | yes |
| rand_3 | 100.0 | 100.0 | 79.0 | 79.1 | +0.00 | 0.50 | yes | yes |
| rand_4 | 100.0 | 100.0 | 78.7 | 78.4 | +0.00 | 0.50 | yes | yes |
| rand_5 | 100.0 | 100.0 | 78.5 | 78.0 | +0.00 | 0.50 | yes | yes |
| rand_6 | 100.0 | 100.0 | 78.2 | 78.3 | +0.00 | 0.50 | yes | yes |
| rand_7 | 100.0 | 100.0 | 80.7 | 82.0 | +0.00 | 0.50 | yes | yes |
| rand_8 | 100.0 | 100.0 | 77.6 | 77.4 | +0.00 | 0.50 | yes | yes |

## Exploratory: Spearman(capability, accuracy) per task

Over the distinct lists of the task (each list's mean accuracy over the seeds that used it).

| task | distinct lists | Spearman |
|---|---|---|
| pair_01 | 5 | +0.50 |
| pair_67 | 6 | +0.54 |
| pair_02 | 6 | +0.71 |
| pair_05 | 6 | +0.60 |
| rand_1 | 6 | +0.71 |
| rand_2 | 6 | +0.31 |
| rand_3 | 6 | +0.31 |
| rand_4 | 6 | +0.32 |
| rand_5 | 6 | +0.37 |
| rand_6 | 6 | +0.43 |
| rand_7 | 6 | +0.43 |
| rand_8 | 6 | +0.43 |
