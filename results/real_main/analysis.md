# Real tasks on 8 qubits (configs/real_main.yaml)

Lock: `lock/real_lock.json` (created 2026-11-27T14:27:23.760261+00:00). Tasks ag_business_scitech, sst2, enron_spam, liar, cola, snli_ent_contra, sarcasm_headlines, qqp, tweet_irony; seeds [30, 31, 32]; 27 (task, seed) cells, 113 distinct runs, all present. Accuracies in % (mean ± SD over seeds).

## Locked predictions

| prediction | result | detail |
|---|---|---|
| R1 | PASS | cola: none 51.6 vs best ring 52.3 (tolerance 3.2) -> within; snli_ent_contra: none 57.5 vs best ring 57.7 (tolerance 2.0) -> within |
| R2 | FAIL | ag_business_scitech: detected 87.7 vs best detected 87.7 (tolerance 0.6) -> within; sst2: detected 88.5 vs best ring 88.6 (tolerance 0.9) -> within; enron_spam: detected 95.7 vs best detected 95.7 (tolerance 0.5) -> within; liar: detected 59.5 vs best complete 60.0 (tolerance 0.6) -> within; sarcasm_headlines: detected 71.9 vs best detected 71.9 (tolerance 0.5) -> within; qqp: detected 60.4 vs best ring 61.9 (tolerance 1.4) -> not within; tweet_irony: detected 64.4 vs best mismatched 64.7 (tolerance 1.3) -> within |

Locked wording: **R1** on every task where the detector finds no group in a majority of seeds, none's mean test accuracy is within tolerance of the best topology's mean. **R2** on every task where it finds at least one group in a majority of seeds, detected's mean is within tolerance of the best topology's mean. Tolerance: Tolerance = max(sample SD (ddof=1) of the best topology's test accuracies, 0.5 points).

Task classes (frozen detections): ag_business_scitech R2 (a group on 3 of 3 seeds); sst2 R2 (a group on 2 of 3 seeds); enron_spam R2 (a group on 2 of 3 seeds); liar R2 (a group on 2 of 3 seeds); cola R1 (a group on 0 of 3 seeds); snli_ent_contra R1 (a group on 0 of 3 seeds); sarcasm_headlines R2 (a group on 3 of 3 seeds); qqp R2 (a group on 3 of 3 seeds); tweet_irony R2 (a group on 3 of 3 seeds).

How the code evaluates them: per task: means over the seeds; labels sharing a run share its accuracies; best = the highest mean among the labels present on every seed (first in the order none, detected, mismatched, ring, complete on ties); tolerance = max(sample SD (ddof=1) of the best label's test accuracies, 0.5 points); X is within tolerance of the best if mean(X) >= mean(best) - tolerance. R1 covers the chosen tasks with a detected group on at most half of the seeds and checks none; R2 the others and checks detected. Each holds if its condition holds on every task it covers (vacuous if it covers none).

## Exploratory (not locked)

### Accuracy per task and topology

| task | topology | CNOTs | capability Q | shares the run with | seed 30 | seed 31 | seed 32 | mean ± SD (%) |
|---|---|---|---|---|---|---|---|---|
| ag_business_scitech | none | 0 | 0.000 | - | 86.3 | 87.6 | 86.5 | 86.8 ± 0.7 |
| ag_business_scitech | detected | 4/5/6 | 0.600 | - | 87.1 | 88.2 | 87.9 | 87.7 ± 0.6 |
| ag_business_scitech | mismatched | 4 | 0.295 | - | n/a | 87.7 | n/a | 87.7 |
| ag_business_scitech | ring | 8 | 0.930 | - | 86.4 | 87.6 | 88.1 | 87.4 ± 0.9 |
| ag_business_scitech | complete | 28 | 0.983 | - | 87.1 | 86.5 | 86.3 | 86.6 ± 0.4 |
| ag_business_scitech | (classical lr) |  |  |  | 86.8 | 87.2 | 86.2 | 86.7 ± 0.5 |
| ag_business_scitech | (classical svm) |  |  |  | 88.7 | 88.0 | 88.7 | 88.5 ± 0.4 |
| ag_business_scitech | (classical additive) |  |  |  | 86.3 | 86.6 | 87.8 | 86.9 ± 0.8 |
| ag_business_scitech | (classical hgb) |  |  |  | 86.8 | 88.2 | 87.8 | 87.6 ± 0.7 |
| sst2 | none | 0 | 0.000 | detected (1/3) | 89.6 | 88.4 | 87.5 | 88.5 ± 1.1 |
| sst2 | detected | 0/1 | 0.061 | none (1/3) | 89.7 | 88.4 | 87.5 | 88.5 ± 1.1 |
| sst2 | mismatched | 1 | 0.091 | - | 89.9 | 88.6 | n/a | 89.2 ± 0.9 |
| sst2 | ring | 8 | 0.930 | - | 89.4 | 88.6 | 87.7 | 88.6 ± 0.9 |
| sst2 | complete | 28 | 0.983 | - | 88.1 | 88.5 | 86.6 | 87.7 ± 1.0 |
| sst2 | (classical lr) |  |  |  | 89.5 | 88.3 | 87.2 | 88.3 ± 1.2 |
| sst2 | (classical svm) |  |  |  | 89.7 | 88.2 | 87.7 | 88.5 ± 1.0 |
| sst2 | (classical additive) |  |  |  | 89.2 | 88.6 | 87.7 | 88.5 ± 0.8 |
| sst2 | (classical hgb) |  |  |  | 87.8 | 86.0 | 87.4 | 87.1 ± 0.9 |
| enron_spam | none | 0 | 0.000 | detected (1/3) | 94.8 | 95.3 | 96.0 | 95.4 ± 0.6 |
| enron_spam | detected | 0/2 | 0.150 | none (1/3) | 95.5 | 95.3 | 96.3 | 95.7 ± 0.5 |
| enron_spam | mismatched | 2 | 0.192 | - | 95.0 | n/a | 96.6 | 95.8 ± 1.1 |
| enron_spam | ring | 8 | 0.930 | - | 95.6 | 95.3 | 96.2 | 95.7 ± 0.5 |
| enron_spam | complete | 28 | 0.983 | - | 94.4 | 95.3 | 96.2 | 95.3 ± 0.9 |
| enron_spam | (classical lr) |  |  |  | 94.3 | 95.1 | 95.5 | 95.0 ± 0.6 |
| enron_spam | (classical svm) |  |  |  | 96.2 | 95.9 | 96.9 | 96.3 ± 0.5 |
| enron_spam | (classical additive) |  |  |  | 95.2 | 95.9 | 95.9 | 95.7 ± 0.4 |
| enron_spam | (classical hgb) |  |  |  | 95.5 | 96.3 | 95.6 | 95.8 ± 0.4 |
| liar | none | 0 | 0.000 | detected (1/3) | 59.9 | 59.4 | 58.4 | 59.2 ± 0.8 |
| liar | detected | 0/2 | 0.153 | none (1/3) | 59.9 | 59.8 | 58.9 | 59.5 ± 0.6 |
| liar | mismatched | 2 | 0.189 | - | n/a | 59.8 | 58.1 | 58.9 ± 1.2 |
| liar | ring | 8 | 0.930 | - | 58.3 | 60.5 | 59.0 | 59.3 ± 1.1 |
| liar | complete | 28 | 0.983 | - | 59.7 | 60.7 | 59.5 | 60.0 ± 0.6 |
| liar | (classical lr) |  |  |  | 60.1 | 61.3 | 59.0 | 60.1 ± 1.2 |
| liar | (classical svm) |  |  |  | 61.1 | 60.6 | 57.4 | 59.7 ± 2.0 |
| liar | (classical additive) |  |  |  | 60.4 | 59.3 | 58.1 | 59.3 ± 1.2 |
| liar | (classical hgb) |  |  |  | 58.1 | 57.9 | 56.2 | 57.4 ± 1.0 |
| cola | none | 0 | 0.000 | detected (3/3) | 51.8 | 52.8 | 50.3 | 51.6 ± 1.3 |
| cola | detected | 0 | 0.000 | none (3/3) | 51.8 | 52.8 | 50.3 | 51.6 ± 1.3 |
| cola | ring | 8 | 0.930 | - | 49.0 | 52.5 | 55.3 | 52.3 ± 3.2 |
| cola | complete | 28 | 0.983 | - | 50.7 | 53.4 | 51.7 | 51.9 ± 1.4 |
| cola | (classical lr) |  |  |  | 51.3 | 52.5 | 55.2 | 53.0 ± 2.0 |
| cola | (classical svm) |  |  |  | 51.6 | 51.7 | 51.6 | 51.6 ± 0.1 |
| cola | (classical additive) |  |  |  | 51.0 | 53.4 | 54.5 | 53.0 ± 1.8 |
| cola | (classical hgb) |  |  |  | 50.6 | 50.9 | 50.6 | 50.7 ± 0.2 |
| snli_ent_contra | none | 0 | 0.000 | detected (3/3) | 57.5 | 56.6 | 58.3 | 57.5 ± 0.9 |
| snli_ent_contra | detected | 0 | 0.000 | none (3/3) | 57.5 | 56.6 | 58.3 | 57.5 ± 0.9 |
| snli_ent_contra | ring | 8 | 0.930 | - | 55.9 | 57.5 | 59.8 | 57.7 ± 2.0 |
| snli_ent_contra | complete | 28 | 0.983 | - | 57.3 | 56.5 | 57.7 | 57.2 ± 0.6 |
| snli_ent_contra | (classical lr) |  |  |  | 55.2 | 55.9 | 57.9 | 56.3 ± 1.4 |
| snli_ent_contra | (classical svm) |  |  |  | 59.3 | 58.4 | 61.2 | 59.6 ± 1.4 |
| snli_ent_contra | (classical additive) |  |  |  | 55.0 | 58.1 | 58.0 | 57.0 ± 1.8 |
| snli_ent_contra | (classical hgb) |  |  |  | 59.8 | 58.8 | 58.2 | 58.9 ± 0.8 |
| sarcasm_headlines | none | 0 | 0.000 | - | 69.8 | 69.8 | 71.6 | 70.4 ± 1.0 |
| sarcasm_headlines | detected | 3/5/6 | 0.556 | - | 72.4 | 71.6 | 71.6 | 71.9 ± 0.5 |
| sarcasm_headlines | mismatched | 3 | 0.212 | - | n/a | n/a | 71.0 | 71.0 |
| sarcasm_headlines | ring | 8 | 0.930 | - | 69.3 | 71.6 | 71.5 | 70.8 ± 1.3 |
| sarcasm_headlines | complete | 28 | 0.983 | - | 71.7 | 71.0 | 71.7 | 71.5 ± 0.4 |
| sarcasm_headlines | (classical lr) |  |  |  | 69.3 | 68.7 | 70.2 | 69.4 ± 0.8 |
| sarcasm_headlines | (classical svm) |  |  |  | 73.3 | 70.0 | 72.3 | 71.9 ± 1.7 |
| sarcasm_headlines | (classical additive) |  |  |  | 71.4 | 69.7 | 70.8 | 70.6 ± 0.9 |
| sarcasm_headlines | (classical hgb) |  |  |  | 71.4 | 69.7 | 70.9 | 70.7 ± 0.9 |
| qqp | none | 0 | 0.000 | - | 61.6 | 60.3 | 60.5 | 60.8 ± 0.7 |
| qqp | detected | 2/4 | 0.388 | - | 61.1 | 61.4 | 58.7 | 60.4 ± 1.5 |
| qqp | mismatched | 2/4 | 0.310 | - | 62.2 | 60.9 | 62.0 | 61.7 ± 0.7 |
| qqp | ring | 8 | 0.930 | - | 63.5 | 61.6 | 60.7 | 61.9 ± 1.4 |
| qqp | complete | 28 | 0.983 | - | 61.7 | 63.6 | 58.7 | 61.3 ± 2.5 |
| qqp | (classical lr) |  |  |  | 61.8 | 59.8 | 57.9 | 59.8 ± 2.0 |
| qqp | (classical svm) |  |  |  | 65.0 | 62.3 | 61.8 | 63.0 ± 1.7 |
| qqp | (classical additive) |  |  |  | 59.9 | 61.6 | 56.5 | 59.3 ± 2.6 |
| qqp | (classical hgb) |  |  |  | 62.3 | 62.9 | 62.3 | 62.5 ± 0.3 |
| tweet_irony | none | 0 | 0.000 | - | 62.1 | 65.4 | 62.3 | 63.3 ± 1.8 |
| tweet_irony | detected | 2 | 0.227 | - | 64.9 | 65.5 | 62.9 | 64.4 ± 1.4 |
| tweet_irony | mismatched | 2 | 0.190 | - | 64.8 | 65.9 | 63.4 | 64.7 ± 1.3 |
| tweet_irony | ring | 8 | 0.930 | - | 63.8 | 66.0 | 63.1 | 64.3 ± 1.5 |
| tweet_irony | complete | 28 | 0.983 | - | 63.2 | 64.7 | 63.4 | 63.7 ± 0.8 |
| tweet_irony | (classical lr) |  |  |  | 63.2 | 66.6 | 62.7 | 64.1 ± 2.2 |
| tweet_irony | (classical svm) |  |  |  | 63.1 | 67.0 | 62.9 | 64.3 ± 2.4 |
| tweet_irony | (classical additive) |  |  |  | 62.8 | 64.0 | 61.7 | 62.8 ± 1.1 |
| tweet_irony | (classical hgb) |  |  |  | 61.5 | 63.5 | 62.7 | 62.6 ± 1.0 |

Figure: `figures/accuracy_per_topology.png`.

### Differences against none and the required topology

Paired over seeds, accuracy points. Required topology: the lowest-capability label within tolerance of the best (labels present on every seed).

| task | best | tolerance (pts) | detected - none | ring - none | complete - none | required topology | flag |
|---|---|---|---|---|---|---|---|
| ag_business_scitech | detected | 0.6 | +0.9 ± 0.4 | +0.6 ± 0.9 | -0.2 ± 1.0 | detected |  |
| sst2 | ring | 0.9 | +0.0 ± 0.1 | +0.1 ± 0.2 | -0.8 ± 0.8 | none |  |
| enron_spam | detected | 0.5 | +0.3 ± 0.4 | +0.3 ± 0.4 | -0.1 ± 0.3 | none |  |
| liar | complete | 0.6 | +0.3 ± 0.3 | +0.0 ± 1.4 | +0.7 ± 0.8 | detected |  |
| cola | ring | 3.2 | +0.0 ± 0.0 | +0.6 ± 4.0 | +0.3 ± 1.3 | none | not learned (best < 55%) |
| snli_ent_contra | ring | 2.0 | +0.0 ± 0.0 | +0.3 ± 1.6 | -0.3 ± 0.3 | none |  |
| sarcasm_headlines | detected | 0.5 | +1.5 ± 1.3 | +0.4 ± 1.2 | +1.1 ± 0.9 | detected |  |
| qqp | ring | 1.4 | -0.4 ± 1.5 | +1.1 ± 0.9 | +0.5 ± 2.6 | none |  |
| tweet_irony | mismatched | 1.3 | +1.1 ± 1.4 | +1.0 ± 0.6 | +0.4 ± 1.0 | mismatched |  |

### Detector (frozen detections, training split)

| task | seed | detected groups | accepted (mean improvement ± SE) | best rejected | mismatched |
|---|---|---|---|---|---|
| ag_business_scitech | 30 | {0,2,3,5,6,7} | {0,2,3} 0.0065 ± 0.0004; {5,6,7} 0.0055 ± 0.0014; {2,5,6} 0.0034 ± 0.0011 | {3,5,7} 0.0023 (threshold 0.0030) | not constructible: ag_business_scitech|seed30: no mismatched list of 5 CNOTs in 1000 draws |
| sst2 | 30 | {2,5} | {2,5} 0.0062 ± 0.0017 | {1,2} 0.0010 (threshold 0.0030) | ok |
| enron_spam | 30 | {1,2,7} | {1,2,7} 0.0056 ± 0.0007 | {0,1,2} 0.0019 (threshold 0.0030) | ok |
| liar | 30 | none | none | {0,1,4} 0.0027 (threshold 0.0030) | no detected group |
| cola | 30 | none | none | {1,5,6} 0.0006 (threshold 0.0030) | no detected group |
| snli_ent_contra | 30 | none | none | {1,3} 0.0014 (threshold 0.0030) | no detected group |
| sarcasm_headlines | 30 | {0,1,2,3,4,5,6} | {0,1,3} 0.0087 ± 0.0014; {2,3} 0.0075 ± 0.0027; {0,5,6} 0.0053 ± 0.0007; {0,3,4} 0.0047 ± 0.0011; {1,4} 0.0031 ± 0.0014 | {0,1,7} 0.0025 (threshold 0.0049) | not constructible: sarcasm_headlines|seed30: no mismatched list of 6 CNOTs in 1000 draws |
| qqp | 30 | {0,6,7} {1,2,3} | {1,2,3} 0.0050 ± 0.0014; {0,6,7} 0.0038 ± 0.0010 | {3,4,6} 0.0021 (threshold 0.0030) | ok |
| tweet_irony | 30 | {1,2,7} | {1,2,7} 0.0034 ± 0.0014 | {2,5,6} 0.0028 (threshold 0.0030) | ok |
| ag_business_scitech | 31 | {0,2,3,5,6} | {2,5,6} 0.0078 ± 0.0007; {0,2,3} 0.0038 ± 0.0009 | {3,6} 0.0024 (threshold 0.0030) | ok |
| sst2 | 31 | {2,5} | {2,5} 0.0037 ± 0.0018 | {5,7} 0.0010 (threshold 0.0030) | ok |
| enron_spam | 31 | none | none | {2,5} 0.0024 (threshold 0.0030) | no detected group |
| liar | 31 | {0,1,7} | {0,1,7} 0.0034 ± 0.0007 | {0,3,4} 0.0012 (threshold 0.0030) | ok |
| cola | 31 | none | none | {2,4,7} 0.0008 (threshold 0.0030) | no detected group |
| snli_ent_contra | 31 | none | none | {1,5} 0.0014 (threshold 0.0030) | no detected group |
| sarcasm_headlines | 31 | {0,1,2,3,4,7} | {0,3} 0.0093 ± 0.0021; {2,3,4} 0.0064 ± 0.0015; {1,4} 0.0058 ± 0.0016; {3,4,7} 0.0031 ± 0.0009 | {0,6} 0.0029 (threshold 0.0030) | not constructible: sarcasm_headlines|seed31: no mismatched list of 5 CNOTs in 1000 draws |
| qqp | 31 | {1,2,3} | {1,2,3} 0.0061 ± 0.0027 | {1,6,7} 0.0026 (threshold 0.0030) | ok |
| tweet_irony | 31 | {0,2,3} | {0,2,3} 0.0038 ± 0.0012 | {2,3,6} 0.0019 (threshold 0.0030) | ok |
| ag_business_scitech | 32 | {0,2,3,4,5,6,7} | {3,5,7} 0.0067 ± 0.0008; {0,2,3} 0.0055 ± 0.0009; {0,2,6} 0.0045 ± 0.0006; {2,4,5} 0.0038 ± 0.0009 | {0,4,5} 0.0022 (threshold 0.0030) | not constructible: ag_business_scitech|seed32: no mismatched list of 6 CNOTs in 1000 draws |
| sst2 | 32 | none | none | {2,5} 0.0023 (threshold 0.0030) | no detected group |
| enron_spam | 32 | {1,2,7} | {1,2,7} 0.0034 ± 0.0005 | {1,4,5} 0.0026 (threshold 0.0030) | ok |
| liar | 32 | {0,1,5} | {0,1,5} 0.0033 ± 0.0009 | {2,3} 0.0023 (threshold 0.0030) | ok |
| cola | 32 | none | none | {3,4,5} 0.0023 (threshold 0.0030) | no detected group |
| snli_ent_contra | 32 | none | none | {1,3,6} 0.0019 (threshold 0.0030) | no detected group |
| sarcasm_headlines | 32 | {0,2,3,4} | {2,3} 0.0104 ± 0.0008; {0,3,4} 0.0078 ± 0.0014 | {0,1,4} 0.0027 (threshold 0.0030) | ok |
| qqp | 32 | {1,2,3,4,5} | {1,2,3} 0.0066 ± 0.0017; {4,5} 0.0041 ± 0.0012; {1,3,4} 0.0045 ± 0.0016 | {1,5,7} 0.0029 (threshold 0.0030) | ok |
| tweet_irony | 32 | {2,4,6} | {2,4,6} 0.0035 ± 0.0015 | {1,2,7} 0.0020 (threshold 0.0030) | ok |

### Frequency headroom (native models with frequencies 1..k)

| task | k=1 additive | k=2 additive | k=3 additive | k=1 detected | k=2 detected | k=3 detected | headroom, detected groups (pts) | headroom, additive (pts) |
|---|---|---|---|---|---|---|---|---|
| ag_business_scitech | 87.0 ± 0.4 | 87.0 ± 1.4 | 87.0 ± 1.0 | 87.1 ± 0.4 | 87.5 | n/a | n/a | +0.23 |
| sst2 | 88.5 ± 1.0 | 89.0 ± 1.0 | 88.8 ± 0.9 | 88.7 ± 1.0 | 88.7 ± 0.7 | 88.5 ± 0.7 | +0.00 | +0.50 |
| enron_spam | 95.8 ± 0.8 | 95.7 ± 0.5 | 96.0 ± 0.6 | 96.1 ± 0.5 | 95.9 ± 0.4 | 95.8 ± 0.5 | +0.03 | +0.27 |
| liar | 60.0 ± 0.3 | 59.6 ± 0.7 | 59.7 ± 1.3 | 59.9 ± 0.6 | 59.7 ± 0.7 | 59.2 ± 1.7 | +0.07 | -0.13 |
| cola | 53.4 ± 1.5 | 52.9 ± 2.6 | 53.1 ± 2.1 | 53.4 ± 1.5 | 52.9 ± 2.6 | 53.1 ± 2.1 | -0.23 | -0.23 |
| snli_ent_contra | 59.4 ± 0.6 | 59.1 ± 1.7 | 58.2 ± 1.8 | 59.4 ± 0.6 | 59.1 ± 1.7 | 58.2 ± 1.8 | -0.37 | -0.37 |
| sarcasm_headlines | 70.8 ± 0.4 | 70.4 ± 1.2 | 70.1 ± 0.8 | 70.5 ± 0.1 | 70.2 | 69.1 | -0.30 (1 of 3 seeds) | -0.33 |
| qqp | 61.6 ± 0.9 | 61.1 ± 1.0 | 61.0 ± 0.3 | 61.2 ± 0.3 | 61.5 ± 0.4 | 61.0 ± 0.6 | +0.25 (2 of 3 seeds) | -0.23 |
| tweet_irony | 64.1 ± 1.6 | 63.3 ± 2.6 | 63.7 ± 2.8 | 63.9 ± 1.8 | 63.7 ± 2.1 | 62.7 ± 1.4 | -0.24 | -0.37 |

### Detection power at each task's size and noise level

From the power sweep (`results/power/`): the nearest sweep cell with n_train <= the task's training size and p >= p_eq = 1 - the best classical test accuracy (the ceiling proxy, mean over seeds).

| task | n_train | p_eq | detection power |
|---|---|---|---|
| ag_business_scitech | 3000 | 0.115 | at the nearest sweep cell (n_train 3000, p 0.20) the weakest reliably detected share is w* = 0.50; false-positive rate on null tasks 0 of 6 (0%); a null detection excludes interactions with share >= 0.50 |
| sst2 | 3000 | 0.109 | at the nearest sweep cell (n_train 3000, p 0.20) the weakest reliably detected share is w* = 0.50; false-positive rate on null tasks 0 of 6 (0%); a null detection excludes interactions with share >= 0.50 |
| enron_spam | 3000 | 0.035 | at the nearest sweep cell (n_train 3000, p 0.10) the weakest reliably detected share is w* = 0.25; false-positive rate on null tasks 0 of 6 (0%); a null detection excludes interactions with share >= 0.25 |
| liar | 3000 | 0.392 | the sweep does not cover this task (p_eq 0.392 is above the largest grid p 0.3) |
| cola | 3000 | 0.464 | the sweep does not cover this task (p_eq 0.464 is above the largest grid p 0.3) |
| snli_ent_contra | 3000 | 0.397 | the sweep does not cover this task (p_eq 0.397 is above the largest grid p 0.3) |
| sarcasm_headlines | 3000 | 0.279 | at the nearest sweep cell (n_train 3000, p 0.30) the weakest reliably detected share is w* = 0.50; false-positive rate on null tasks 0 of 6 (0%); a null detection excludes interactions with share >= 0.50 |
| qqp | 3000 | 0.366 | the sweep does not cover this task (p_eq 0.366 is above the largest grid p 0.3) |
| tweet_irony | 2940 | 0.353 | the sweep does not cover this task (p_eq 0.353 is above the largest grid p 0.3) |

## Notes

- R1 and R2 are the only locked statements; everything after them is exploratory.
- Detection power comes from synthetic tasks with uniform inputs and native interactions; on real PCA angles it is an approximate guide only.
