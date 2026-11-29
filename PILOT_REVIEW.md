# Pilot review

Source: `results/pilot/` (config `configs/pilot.yaml`, seeds 100-102, 63 VQC runs, written
2026-11-20). Every number below is copied or computed from those files; nothing has been run since.
Accuracies are test accuracy in %, mean ± SD (ddof = 1) over the 3 pilot seeds unless stated.
Status: **answered by the user on 2026-11-22** (ladder [0..9] approved; option A plus a confirmation run; option B implemented but off; option C not applied). The decisions are recorded in `CLAUDE.md`.

## 1. What worked

- **Self-checks: all five pass.**
  - The torch simulator agrees with Qiskit `Statevector` to 3.1e-15 (tolerance 1e-8) on all 12 rungs.
  - Meyer-Wallach agrees with Qiskit to 4.4e-16; the product, Bell and GHZ states give 0, 1 and 1.
  - The zero-angle readout equals the prefix product of cosines to 1e-15.
  - The data and ladder checks pass.
- **Data.**
  - P_r and A_r have mean ≈ 0 and variance ≈ 1, and |corr(P, A)| ≤ 0.004.
  - An additive model explains none of P_r for r ≥ 2 (R² ≤ 0).
  - Before balancing, the positive fraction is 0.498-0.502; every split is exactly 0.5.
  - Shuffling any one feature flips at least 7% of labels, so every task uses all 8 features.
- **Classical baselines behave as designed.**
  - add_curved: LR 49.3, additive model 100.0, SVM 99.7. svm_lr_gap = 50.4, interaction_gap = -0.3 points.
  - For int_2 to int_7, LR and the additive model sit at the additive ceiling (77.2 → 91.7 as r grows), and the SVM is above it.
  - int_8 is a parity task (each feature flips ≈ 50% of labels). Classical models are near chance: SVM 58.6, and 64.4 at n_train = 10,000.
- **The predicted rung works when training succeeds.**
  - int_2 on rung 1: 100.0 ± 0.0, against 78.8 on rung 0.
  - int_4 on rung 3: 100.0 ± 0.0, against 84.8 / 84.9 on rungs 0 and 2.
  - add_curved on rung 0: 99.9 ± 0.2.
  - Rungs below the prediction stay at the additive level in every case, as expected.
- **The pilot already fits the locked H3 checks:**
  - add_curved's svm_lr_gap (50.4) is larger than int_2's (20.8);
  - |interaction_gap| = 0.3 ≤ 1 point;
  - rung 0 is add_curved's best rung.

## 2. What did not work

### 2.1 Bimodal training at the predicted rung for high r (main problem)

| task, rung | per seed (test %) | best epoch | epochs run |
|---|---|---|---|
| int_6, rung 5 | 87.2, 88.3, **99.8** | 7, 3, 80 | 17, 13, 90 |
| int_8, rung 7 | **91.3**, 50.0, 48.8 | 92, 2, 9 | 100, 12, 19 |
| int_8, rung 8 | **87.6**, 48.1, **89.1** | 53, 14, 86 | 63, 24, 96 |

What the per-epoch logs show (`runs.jsonl`, `history`):

- **Stuck runs.** These runs stay at the additive solution (int_6) or at chance (int_8) with a flat validation loss and a small gradient norm (0.13-0.15 for int_6, 0.04 for int_8). Early stopping ends them after 12-24 epochs.
- **Successful runs.** These runs sit on the same plateau first, then escape, and are still improving at or near epoch 100.
  - int_8 rung 7, seed 100, stays at chance (validation loss 0.69) until about epoch 24, then climbs to 91%.
  - int_6 rung 5, seed 102, leaves the additive level between epochs 6 and 12.
  - The same pattern shows on int_2 rung 1 and int_4 rung 3: they reach 100% but their best epochs are 61-100, and 3 of those 6 runs hit the 100-epoch limit.
- **Cause.** The plateau is escapable, and patience 10 is the constraint that ends it. With one initialization per seed, whether a run escapes is luck.

**Why this matters for the locked rule.** The required-rung tolerance is max(SD of the best rung,
0.5 points), so a bimodal best rung gives a very large tolerance. The pilot numbers show this (3 seeds, an illustration only, not a prediction):

- For int_6, the best rung is rung 5 at 91.8 ± 7.0, so the threshold is 91.8 - 7.0 = 84.8.
- Rung 0 (87.8) clears that threshold, so the rule would return **required rung 0** and H1 would fail for int_6.
- The failure would come from the training luck, not from the task.

int_5 and int_7 were not piloted, but they are likely to behave the same way. For int_8 the same arithmetic happens to give rung 7, but only because rung 6 stays at chance.

### 2.2 Rungs above the prediction lose accuracy

| task | predicted rung | at prediction | one rung up | rung 9 |
|---|---|---|---|---|
| int_2 | 1 | 100.0 ± 0.0 | 97.5 ± 2.7 (rung 2) | 89.9 ± 1.6 |
| int_4 | 3 | 100.0 ± 0.0 | 86.8 ± 5.9 (rung 4) | 78.7 ± 1.5 |
| int_6 | 5 | 91.8 ± 7.0 | 84.7 ± 1.3 (rung 6) | 89.0 ± 5.0 |
| add_curved | 0 | 99.9 ± 0.2 | - | 81.9 ± 6.4 |

On rung 9, gradient norms are large (0.3-0.6), so this is not a vanishing-gradient problem. The pilot cannot say which of two causes is behind it:

- **Not representable.** The rungs do not nest as function classes. A CNOT has no parameter and cannot be switched off. With L = 2, the same fixed CNOT list is applied twice, and single-qubit rotations may not undo it. For example, add_curved needs every readout to depend on one feature only.
- **Harder optimization** (local minima).

H1-H3 do not depend on this. The rule asks for the lowest rung within tolerance of the best, and rungs above the prediction only matter if they become the best. It does matter for interpreting "more entanglement is worse", which stays exploratory.

### 2.3 Error in my pilot report: the word "representable"

`src/analysis.py` (`_trainability`) labels every rung at or above the predicted rung "representable". That is an assumption, not a result: the hand check in `CLAUDE.md` covers rung r-1 only, and 2.2 shows the classes do not nest. The six "representable but not reached" lines in `pilot_report.md` §6 should read "at or above the predicted rung, not reached". The fix is a text change only; no number changes. I have not made it yet (see 5.4).

### 2.4 Minor points

- **LR picks C = 0.001 (grid edge) on every task.** The per-C validation scores are not stored, so I cannot confirm the cause. A tie is the likely one: ties go to the smallest C, and LR accuracy is flat in C on these data. The additive-ceiling fits show flat curves, for example int_4 at 83.19 / 83.40 / 83.39% for C = 0.001 / 0.1 / 1000. This does not affect any locked check.
- **Other grid edges:**
  - SVM gamma at its high edge on int_8. It does not matter, because int_8's classical numbers are only a reference.
  - SVM C / gamma at the edges on add_curved and int_3. These do not matter either, since the SVM is at 98.5-99.7 on those tasks.
- **The interaction carries fewer labels as r grows.** The additive ceiling is 77.2 / 80.6 / 83.4 / 86.1 / 88.4 / 91.7 for r = 2..7. The most rung r-1 can add over rung 0 therefore shrinks from about 23 to about 8 points. That is still far above the 0.5-point minimum tolerance, but it is a weaker training signal, which fits the plateaus in 2.1. This is part of the fixed design; I propose no change.
- **Pilot coverage.** int_1, int_3, int_5 and int_7 were not piloted on the VQC, by plan.

## 3. Trainability: candidate changes (options only, none applied)

Any change applies identically to every task and rung and needs your approval. The current recipe is
Adam lr 0.05, batch 32, ≤ 100 epochs, patience 10, init N(0, 0.1²).

| option | change | evidence for it | cost | risk |
|---|---|---|---|---|
| **A** | patience 10 → 30, max_epochs 100 → 200 | Stuck runs stopped at 12-24 epochs; the one logged escape left the plateau after about 24 epochs; successful runs are still improving at 100 | Each run gets 20 more epochs at least, and up to twice the epochs | Some runs may not escape even with 30 epochs of patience; this is untested |
| **B** | K = 3 initializations per (task, rung, seed); keep the one with the lowest validation loss; data unchanged | Directly targets the "escape is luck" problem; selection uses validation only, so there is no test leakage | About 3× the runtime | Changes what one seed means (best of 3); the SD across seeds shrinks for every rung alike |
| **A + B** | both | strongest | Up to about 6× the current worst case | Probably too slow (see 4) |
| **C** | Keep the recipe; change the tolerance rule before the lock, e.g. SD → SEM, or the median over seeds instead of the mean | Removes the effect of bimodality on the rule | None | Changes a locked rule. The test becomes "does rung r-1 usually win" instead of "reliably"; bimodality is then reported, not fixed |
| **D** | No change | - | None | Expected H1 failures on int_5 to int_7 caused by training luck (2.1) |

Not supported by the pilot data: changing lr or init_std (no sign of divergence or vanishing gradients at the predicted rung). I do not propose these.

**If you change the recipe, I suggest a short confirmation run before the lock:**

- A second pilot config (`configs/pilot_b.yaml`, results in `results/pilot_b/`, seeds 100-102) on the failing cells: int_6 rungs 0/5/9 and int_8 rungs 6/7/8, plus int_4 rung 3 as a control.
- It is 21 runs.
- `runs.jsonl` refuses runs with another recipe hash, so it needs its own results folder.
- Main seeds 0-4 stay unused.

**My suggestion (yours to decide):** A, then the confirmation run. If int_6 rung 5 and int_8 rung 7 still miss in some seeds, add B. If the confirmation run itself is too slow, choose C instead.

## 4. Proposed final settings for `configs/main.yaml`

- **Ladder: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]**, from the locked min-step rule (0.02).
  - Rung 10 adds +0.0061 and rung 11 adds +0.0005 in mean Q, so both drop. No step is non-monotone.
  - Capability: 0, 0.092, 0.228, 0.353, 0.476, 0.596, 0.714, 0.835, 0.930, 0.976.
  - Every predicted rung (0-7) is on this ladder, so no prediction is moved.
- **Tasks:** all 9 (int_1 … int_8, add_curved), unchanged. int_8 stays, so its "not learned" floor (0.55) can apply; see question 5.
- **Seeds:** 0-4. Sizes 3000 / 500 / 1000. Classical grids and analysis rules unchanged, unless you choose option C.
- **Recipe:** unchanged, unless you approve A or B.

Runtime of the main run is 9 tasks × 10 rungs × 5 seeds = 450 runs. The pilot's measured cost is 2.88 s per epoch per run (range 2.32-3.67, one torch thread) and a mean of 36.3 epochs per run. The projections assume perfect scaling, up to your number of physical cores:

| recipe | basis | 1 worker | 4 workers | 8 workers |
|---|---|---|---|---|
| current | pilot mean epochs (from the report) | 13.1 h | 3.3 h | 1.6 h |
| current | worst case, 100 epochs every run | 36.0 h | 9.0 h | 4.5 h |
| A | floor, at least 31 epochs every run | 11.2 h | 2.8 h | 1.4 h |
| A | worst case, 200 epochs every run | 72.0 h | 18.0 h | 9.0 h |
| B (K = 3) | 3 × the pilot-mean projection | 39.3 h | 9.8 h | 4.9 h |

Pilot runs are not a random sample of the main grid: they over-represent rungs 0 and 9. The "pilot mean" rows are rough.

## 5. Open questions

1. **Ladder:** approve [0..9] (rungs 10 and 11 dropped by the locked rule)?
2. **Trainability:** A, B, A + B, C or D (section 3)?
3. **Confirmation run:** if the recipe changes, should I add `configs/pilot_b.yaml` for the 21-run check before the lock?
4. **Report wording:** may I fix the "representable" label (2.3)? It is a text change in `src/analysis.py`. It changes the code hash, so the selfcheck must be rerun; no results change.
5. **int_8:** keep it in the main run? It is parity. Classical models are near chance, and the VQC learned it in 3 of 6 runs on rungs 7-8.
6. **Workers:** how many physical cores can the main run use? The projections above assume perfect scaling.
