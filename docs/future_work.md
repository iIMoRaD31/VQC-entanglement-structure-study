# Future work (not part of this study)

This study is a positive control. Its tasks are circuit-matched: a product of r cosines is what a
CNOT chain over r qubits computes from RY-encoded features. It asks whether the required rung reads
off a known interaction order. The follow-ups below would test the instrument on tasks it was not
built for. None of them is implemented here, and nothing in the locked analysis depends on them.

## 1. Random multilinear tasks on random feature subsets (topology placement)

**The limitation.** In this study the interacting features are always qubits 0..r-1, which the chain
connects in order. So the required rung depends on the order r and on where those features sit
relative to the CNOT list.

**The follow-up.** Draw products of cosines (and sums of several products) on random subsets of the
8 features, with random orders, and test whether the required rung follows:

- the order alone; or
- the CNOT distance needed to connect the subset (the placement on the ladder).

This separates "how much entanglement" from "entanglement between which qubits".

## 2. A few non-native tasks

These tasks are not built from cosines.

- **XOR / parity of thresholded features**, for example sign(x_i - pi/2) products.
- **Polynomial tasks**, for example x_i^2 and x_i * x_j.

With a single RY encoding, each feature enters only at frequency <= 1 (through cos x_i and
sin x_i). Functions such as x^2 are therefore outside the model class for every topology. These
tasks would show how the required rung behaves when no rung can represent the boundary exactly, and
whether the measure still orders tasks sensibly.

## 3. A classical estimator of interaction order

**What the pilot shows.** On the first pilot's seeds (100-102, current grids), both classical gaps
fall as r grows, while the predicted (and, in the pilots, observed) required rung rises:

| r | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| svm_lr_gap (points) | 20.83 | 18.13 | 11.13 | 6.63 | 3.83 | 0.97 |
| interaction_gap (points) | 21.83 | 18.10 | 11.53 | 6.73 | 4.33 | 1.07 |

(Source: `results/pilot/pilot_report.md`, section 2.)

**Why the gaps fall.** As r grows, the product term decides the label for fewer points (the additive
ceiling rises from 77.2% to 91.7% for r = 2..7). Both gaps therefore measure how much nonlinearity
matters for accuracy, not its order.

**The follow-up.** Build a classical estimator of the order itself and compare it with the required
rung. Candidates:

- the drop in accuracy of models restricted to interactions of order <= k, as k grows;
- functional-ANOVA (Sobol) indices of a fitted model;
- the smallest k at which a k-th order interaction model reaches the SVM.
