# Out-of-class initialisation scan (configs/outclass_initscan.yaml)

Lock: `lock/outclass_initscan_lock.json` (created 2026-11-28T13:37:58.903816+00:00), reading `lock/outclass_lock.json` (created 2026-11-28T09:12:10.988895+00:00). 15 (task, seed, topology) cells x 3 arms x 3 initialisations = 135 trainings, all present. Seeds [40, 41, 42]. Starts: small = N(0, 0.1^2), medium = N(0, 1.0^2), wide = U[-pi, pi]. Accuracies in % (selected = best of 3 by validation loss).

## Locked reading rules

These rules decide the wording of the conclusion; they are not predictions of an outcome.

| rule | task | result | detail |
|---|---|---|---|
| W1 / W2 / W3 | freq2_pair | W3 holds | best = medium 80.3 vs small 80.1 (+0.2 pts); ceiling (b) 97.3 (best - ceiling -17.0 pts) |
| W4 | freq2_pair | holds | medium arm: detected 80.3 - mismatched 75.3 = +5.0 pts (need 3.0) |
| W1 / W2 / W3 | nonmono_pair | W3 holds | best = wide 90.2 vs small 90.4 (-0.1 pts); ceiling (b) 98.3 (best - ceiling -8.0 pts) |
| W4 | nonmono_pair | does not hold | wide arm: detected 90.2 - mismatched 90.1 = +0.1 pts (need 3.0) |
| W5 | raw_pair | holds | medium - small -0.3 pts; wide - small -0.3 pts (allowed ± 2.0) |

Locked wording: For each of freq2_pair and nonmono_pair, with means over the three seeds of the selected (best-of-3) test accuracy, ceiling = classical ceiling (b) from the outclass lock, small/medium/wide = arm of detected: **W1** (initialisation-limited): max(medium, wide) >= small + 5.0 points and max(medium, wide) >= ceiling - 5.0 points. **W2** (partly initialisation-limited): max(medium, wide) >= small + 5.0 points but max(medium, wide) < ceiling - 5.0 points. **W3** (not initialisation-limited): max(medium, wide) < small + 5.0 points. **W4** (placement still matters under wide initialisation), per task, for the arm that gave max(medium, wide) of detected: detected exceeds mismatched in the same arm by at least 3.0 points; if not, say that wide initialisation helps any CNOT placement and not specifically the detected one. **W5** (control): on raw_pair, detected in the medium and wide arms is within 2.0 points of detected in the small arm.

How the code evaluates them: **selection** per (task, seed, topology, arm) the 3 initialisations (init seed j = seed + j x init_seed_stride, the same in every arm); the selected one has the lowest validation loss (the earliest on ties); its test accuracy is the cell's result. A cell counts only with all 3 initialisations present. **means** means over the seeds [40, 41, 42] of the selected test accuracy; a rule whose inputs miss a seed is reported as not evaluable, with the reason. **best** small = N(0, 0.1^2); best = max over medium = N(0, 1.0^2), wide = U[-pi, pi] of detected's mean (the earlier arm in this order on ties); ceiling = ceiling (b) of the out-of-class lock. **W1** best >= small + 5.0 points and best >= ceiling - 5.0 points. **W2** best >= small + 5.0 points and best < ceiling - 5.0 points. **W3** best < small + 5.0 points (exactly one of W1, W2, W3 holds per task). **W4** in the arm that gave best: mean(detected) - mean(mismatched) >= 3.0 points. If W4 fails and W1 or W2 holds, the text says that this start helps any CNOT placement and not specifically the detected one; if W4 fails and W3 holds, it says that the start did not help detected either. **W5** on raw_pair, |mean(detected, arm) - mean(detected, small)| <= 2.0 points for every arm in ['medium', 'wide']. **tolerance** a 1e-9 allowance absorbs float rounding at the thresholds.

## Reading (from the locked rules only)

**freq2_pair.** freq2_pair: W3 holds (not initialisation-limited). The best other start (medium) gives 80.3 % against 80.1 % with the small start (0.2 points, less than 5), with a classical ceiling (b) of 97.3 %. The shortfall of the out-of-class study does not look like an effect of the start on this task. For outcome (ii) this leaves a representability limit of the detected circuit, or an optimisation problem that these starts do not fix, as the open explanations. W4 holds: in the medium arm, detected exceeds mismatched by +5.0 points (need 3.0), so the detected placement still matters with this start.

**nonmono_pair.** nonmono_pair: W3 holds (not initialisation-limited). The best other start (wide) gives 90.2 % against 90.4 % with the small start (-0.1 points, less than 5), with a classical ceiling (b) of 98.3 %. The shortfall of the out-of-class study does not look like an effect of the start on this task. For outcome (ii) this leaves a representability limit of the detected circuit, or an optimisation problem that these starts do not fix, as the open explanations. W4 does not hold: in the wide arm, detected exceeds mismatched by +0.1 points (need 3.0); since W3 holds, the wide start did not help detected either, so this says nothing about other placements.

**Control (raw_pair).** W5 holds: on raw_pair, detected with the medium and wide starts is within 2.0 points of the small start (medium -0.3 points, wide -0.3 points), so the other starts do not by themselves harm a task the small start already solves.

What this does not show: the rules read three seeds and three initialisations per arm of one circuit (L = 2, recipe A) on synthetic tasks without label noise. They test whether other starts close the gap; they do not test the proposed reason (a factor symmetric about pi/2 that needs rotation angles near pi/2): no angles or gradients are analysed beyond the descriptive epoch-1 gradient norm. Other initialisation schemes, deeper circuits and the real tasks are not covered.

## Descriptive (not locked)

### Reproduction: the small arm's initialisation 0 against outclass_main

Same cell, same init seed and recipe; equal means bitwise equal test accuracy, validation loss, epochs, best epoch and per-epoch history.

| task | seed | topology | test acc (scan / main) | val loss (scan / main) | epochs (scan / main) | epoch-1 grad norm (scan / main) | equal |
|---|---|---|---|---|---|---|---|
| freq2_pair | 40 | detected | 81.4 / 81.4 | 0.458062 / 0.458062 | 44 / 44 | 0.1295 / 0.1295 | yes |
| freq2_pair | 40 | mismatched | 75.9 / 75.9 | 0.494257 / 0.494257 | 75 / 75 | 0.1289 / 0.1289 | yes |
| freq2_pair | 41 | detected | 79.5 / 79.5 | 0.474210 / 0.474210 | 53 / 53 | 0.1393 / 0.1393 | yes |
| freq2_pair | 41 | mismatched | 76.7 / 76.7 | 0.504812 / 0.504812 | 79 / 79 | 0.1381 / 0.1381 | yes |
| freq2_pair | 42 | detected | 78.5 / 78.5 | 0.403475 / 0.403475 | 59 / 59 | 0.1216 / 0.1216 | yes |
| freq2_pair | 42 | mismatched | 73.6 / 73.6 | 0.439861 / 0.439861 | 58 / 58 | 0.1232 / 0.1232 | yes |
| nonmono_pair | 40 | detected | 91.0 / 91.0 | 0.219699 / 0.219699 | 41 / 41 | 0.1435 / 0.1435 | yes |
| nonmono_pair | 40 | mismatched | 91.1 / 91.1 | 0.219764 / 0.219764 | 41 / 41 | 0.1401 / 0.1401 | yes |
| nonmono_pair | 41 | detected | 90.2 / 90.2 | 0.245143 / 0.245143 | 46 / 46 | 0.1523 / 0.1523 | yes |
| nonmono_pair | 41 | mismatched | 90.6 / 90.6 | 0.245597 / 0.245597 | 46 / 46 | 0.1497 / 0.1497 | yes |
| nonmono_pair | 42 | detected | 89.0 / 89.0 | 0.217354 / 0.217354 | 84 / 84 | 0.1557 / 0.1557 | yes |
| nonmono_pair | 42 | mismatched | 88.5 / 88.5 | 0.210315 / 0.210315 | 84 / 84 | 0.1517 / 0.1517 | yes |
| raw_pair | 40 | detected | 98.3 / 98.3 | 0.013831 / 0.013831 | 200 / 200 | 0.1357 / 0.1357 | yes |
| raw_pair | 41 | detected | 98.1 / 98.1 | 0.023537 / 0.023537 | 112 / 112 | 0.1287 / 0.1287 | yes |
| raw_pair | 42 | detected | 98.3 / 98.3 | 0.022130 / 0.022130 | 102 / 102 | 0.1553 / 0.1553 | yes |

### Accuracy per task, topology and arm

Seed columns: the selected run's test accuracy and (in brackets) which initialisation was selected.

| task | topology | arm (start) | seed 40 (init) | seed 41 (init) | seed 42 (init) | mean ± SD (selected) | mean of the 3 inits | selected - mean of 3 (pts) | inits within 5 pts of (b) | epoch-1 grad norm (mean ± SD) | epochs (mean) | inits at max epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| freq2_pair | detected | small (N(0, 0.1^2)) | 81.5 (1) | 79.9 (2) | 78.8 (1) | 80.1 ± 1.4 | 80.0 ± 1.4 | +0.1 | 0 of 9 | 0.1287 ± 0.0096 | 70 | 0 of 9 |
| freq2_pair | detected | medium (N(0, 1.0^2)) | 81.1 (1) | 80.8 (2) | 79.0 (1) | 80.3 ± 1.1 | 80.1 ± 1.3 | +0.2 | 0 of 9 | 0.1301 ± 0.0102 | 66 | 0 of 9 |
| freq2_pair | detected | wide (U[-pi, pi]) | 80.9 (0) | 79.0 (0) | 78.8 (1) | 79.6 ± 1.2 | 79.7 ± 1.2 | -0.1 | 0 of 9 | 0.1330 ± 0.0155 | 64 | 0 of 9 |
| freq2_pair | mismatched | small (N(0, 0.1^2)) | 77.1 (1) | 75.8 (1) | 74.3 (1) | 75.7 ± 1.4 | 75.7 ± 1.5 | +0.1 | 0 of 9 | 0.1267 ± 0.0103 | 64 | 0 of 9 |
| freq2_pair | mismatched | medium (N(0, 1.0^2)) | 75.9 (0) | 76.8 (0) | 73.3 (0) | 75.3 ± 1.8 | 75.3 ± 2.5 | +0.1 | 0 of 9 | 0.1272 ± 0.0147 | 67 | 0 of 9 |
| freq2_pair | mismatched | wide (U[-pi, pi]) | 76.6 (2) | 76.8 (1) | 75.1 (1) | 76.2 ± 0.9 | 75.5 ± 1.0 | +0.7 | 0 of 9 | 0.1334 ± 0.0159 | 73 | 0 of 9 |
| nonmono_pair | detected | small (N(0, 0.1^2)) | 91.9 (1) | 90.2 (1) | 89.0 (0) | 90.4 ± 1.5 | 90.1 ± 1.5 | +0.3 | 0 of 9 | 0.1455 ± 0.0107 | 57 | 0 of 9 |
| nonmono_pair | detected | medium (N(0, 1.0^2)) | 91.3 (1) | 90.6 (1) | 88.3 (1) | 90.1 ± 1.6 | 90.1 ± 1.3 | -0.0 | 0 of 9 | 0.1454 ± 0.0141 | 67 | 0 of 9 |
| nonmono_pair | detected | wide (U[-pi, pi]) | 91.5 (1) | 90.9 (1) | 88.3 (2) | 90.2 ± 1.7 | 90.1 ± 1.7 | +0.2 | 0 of 9 | 0.1533 ± 0.0137 | 65 | 0 of 9 |
| nonmono_pair | mismatched | small (N(0, 0.1^2)) | 91.2 (1) | 90.2 (1) | 88.5 (0) | 90.0 ± 1.4 | 90.1 ± 1.1 | -0.1 | 0 of 9 | 0.1443 ± 0.0110 | 61 | 0 of 9 |
| nonmono_pair | mismatched | medium (N(0, 1.0^2)) | 91.0 (0) | 89.9 (1) | 89.0 (0) | 90.0 ± 1.0 | 90.0 ± 0.9 | +0.0 | 0 of 9 | 0.1519 ± 0.0131 | 68 | 0 of 9 |
| nonmono_pair | mismatched | wide (U[-pi, pi]) | 91.0 (2) | 90.5 (1) | 88.8 (2) | 90.1 ± 1.2 | 90.0 ± 1.3 | +0.1 | 0 of 9 | 0.1611 ± 0.0162 | 66 | 0 of 9 |
| raw_pair | detected | small (N(0, 0.1^2)) | 98.3 (0) | 98.1 (0) | 98.3 (0) | 98.2 ± 0.1 | 98.0 ± 0.3 | +0.2 | 9 of 9 | 0.1313 ± 0.0140 | 115 | 1 of 9 |
| raw_pair | detected | medium (N(0, 1.0^2)) | 98.3 (2) | 97.6 (0) | 97.8 (0) | 97.9 ± 0.4 | 98.0 ± 0.5 | -0.1 | 9 of 9 | 0.1549 ± 0.0199 | 124 | 0 of 9 |
| raw_pair | detected | wide (U[-pi, pi]) | 98.5 (2) | 97.6 (1) | 97.6 (0) | 97.9 ± 0.5 | 98.0 ± 0.4 | -0.1 | 9 of 9 | 0.1690 ± 0.0281 | 108 | 0 of 9 |

Figure: `figures/accuracy_per_arm.png`.

### Paired differences over seeds (selected runs, points)

| task | topology | medium - small | wide - small |
|---|---|---|---|
| freq2_pair | detected | +0.2 ± 0.7 | -0.5 ± 0.5 |
| freq2_pair | mismatched | -0.4 ± 1.2 | +0.4 ± 0.8 |
| nonmono_pair | detected | -0.3 ± 0.6 | -0.1 ± 0.7 |
| nonmono_pair | mismatched | +0.0 ± 0.4 | +0.1 ± 0.3 |
| raw_pair | detected | -0.3 ± 0.3 | -0.3 ± 0.5 |

| task | detected - mismatched (small) | detected - mismatched (medium) | detected - mismatched (wide) |
|---|---|---|---|
| freq2_pair | +4.3 ± 0.2 | +5.0 ± 0.9 | +3.4 ± 1.1 |
| nonmono_pair | +0.4 ± 0.4 | +0.1 ± 0.7 | +0.1 ± 0.6 |

### Classical references (out-of-class lock, same splits; means over the seeds)

| task | (a) additive | (b) + detected = ceiling | (c) + true groups |
|---|---|---|---|
| freq2_pair | 76.0 ± 1.8 | 97.3 ± 0.6 | 97.3 ± 0.6 |
| nonmono_pair | 90.2 ± 1.1 | 98.3 ± 0.5 | 98.3 ± 0.5 |
| raw_pair | 79.2 ± 1.3 | 98.4 ± 0.3 | 98.4 ± 0.3 |

## Notes

- W1-W5 are the only locked statements; everything under Descriptive is descriptive.
- 3 seeds and 3 initialisations per arm; the selected run has the lowest validation loss, never the best test accuracy.
