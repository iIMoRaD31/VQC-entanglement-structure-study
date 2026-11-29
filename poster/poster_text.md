# Poster text, final (after the humanizer pass; inserted by build_poster.py)

Format read by build_poster.py: "## key" starts a section; "> text" is a paragraph; "- Label: text"
is a bullet whose label must equal the template's label; "| a | b | c |" is an objectives row.

## overview
> Entangling gates are the most costly and noise-sensitive resource of a variational quantum classifier, yet no principled rule states, before training, how many a classification task needs or between which qubits they belong. This study relates the requirement to the interaction structure of the task, on synthetic tasks whose structure is known by construction. Across nine controlled tasks, the required entangler topology matched the theoretical gate count (interaction order minus one) in 8 of 9 cases, with perfect rank agreement between requirement and interaction order. The result supports choosing the entangler topology from the structure of the task before any circuit is trained.
- Solution: A controlled study of one variational quantum classifier across a nested family of ten entangler topologies, on synthetic tasks of known interaction order.
- Target users / sector: Researchers who design parameterised quantum circuits for classification.
- Key achievement: The required entanglement equalled the predicted CNOT count in 8 of 9 tasks; rank correlation with interaction order of 1.0.

## problem
- Problem / research question: How does the interaction structure of a task determine the entangling resources a variational quantum classifier needs, and can it be predicted before training?
- Stakeholders: Researchers designing variational circuits, who at present choose entangler topologies by convention or by trial and error.
- Evidence & scope: Scalar descriptors such as entangling capability and expressibility relate to accuracy only coarsely [1, 2] and are properties of the circuit alone. Scope: binary classification, eight features, one angle encoding per feature, noiseless simulation.

## existing
- Alternatives: Hubregtsen et al. [1] related classification accuracy to expressibility and entangling capability on data of increasing difficulty; Sim et al. [2] defined these circuit descriptors; Schuld et al. [3] showed that the data encoding fixes the function class a circuit can express.
- Gap addressed: The descriptors characterise circuits, not tasks, so none of them states which entanglement a given task requires.
- Differentiation: The requirement is tied to the interaction structure of the task and tested on controlled data where the correct answer is known in advance; as in [1], synthetic data of increasing difficulty are used.

## objectives
| Objective 1: Establish how the entangling requirement scales with interaction order on controlled tasks | Exact match with the theoretical CNOT count (order minus one); rank agreement of at least 0.9 | Rank agreement 1.0: met. Exact match in 8 of 9 tasks: not met for the highest order |
| Objective 2: Determine the role of gate placement and of surplus entanglement at fixed interaction order | Matched placement reaches the accuracy ceiling; mismatched placement of equal gate count gives no benefit | In progress; results pending |
| Objective 3: Design an entangler topology from labelled data by classical analysis | Detected interaction groups equal the true groups; the designed topology matches the accuracy of the true one | In progress; results pending |

## design
- Software / engineering: Each feature x is encoded once by a rotation RY(x) on its own qubit, followed by two layers of trainable single-qubit rotations, each closed by the entangler topology; Pauli-Z is read out on every qubit and combined linearly. With one encoding per feature, each feature enters only through cos x and sin x [3], so a circuit without CNOT gates is additive across features; a path of m − 1 CNOT gates across a group yields the m-way product of cosines.
- Research: Hypothesis: the required entanglement is governed by the interaction structure of the task (its order and which features interact), not by a scalar capability value, and can be estimated classically before training. Independent variables: interaction order (1 to 8) and entangler topology; dependent variable: test accuracy. Data: eight features drawn uniformly between 0 and π; decision score = additive part + interaction groups of known order; noise-free, perfectly separable labels.

## solution
- Implemented capabilities: Test accuracy of every task on every topology of the nested family; the entangling capability of each topology (Meyer–Wallach measure [4]); the required topology of each task.
- Demonstration: For interaction orders up to seven, accuracy stays at the level of the best additive model below order − 1 CNOT gates and reaches 100% exactly at order − 1 (figure).
- Completion status: Positive control complete; the structure and design studies are in progress.

## implementation
- Methodology: Predictions were derived from theory and fixed before training. The ten topologies are nested CNOT sets ordered by their Meyer–Wallach entangling capability [4], averaged over random parameters. The required topology of a task is the lowest-capability topology whose mean test accuracy lies within tolerance (the larger of one standard deviation and 0.5 points) of the best. The classical analysis (in progress) selects feature groups by cross-validated forward selection in the circuit's own function basis (cos x, sin x and their products).
- Technologies: Parameterised quantum circuits with CNOT entanglers, simulated exactly as noiseless statevectors; logistic regression, RBF support-vector and additive spline models as classical references.
- Data / resources: Synthetic tasks: interaction orders 1 to 8 and one curved but additive control; 3000 training, 500 validation and 1000 test samples per task; five independent data draws.
- Reproducibility: Data are generated from fully specified functions; the analysis plan and the predictions were fixed before training.

## results
- Validation: Nine tasks × ten topologies × five independent data draws; test accuracy on 1000 held-out samples per draw.
- Results: The required topology equalled the theoretical CNOT count in 8 of 9 tasks (orders 1 to 7 and the additive control), and its rank agreement with interaction order was perfect (Spearman 1.0, n = 8 orders). The curved additive control needed no entanglement, although its classical nonlinear-versus-linear gap was 51.1 points; its interaction gap was −0.02 points. Across tasks, the classical gaps did not predict the requirement (Spearman −0.37 and +0.16, n = 9, not distinguishable from zero).
- Interpretation: The exception is the highest-order task, a product of all eight features with no additive part: it required one topology above the prediction (94.1 ± 0.9% test accuracy), because at the predicted topology training escaped chance level on only four of five draws (86.5 ± 20.6%). The classical gaps measure how much nonlinearity matters, not its order. The structure and design experiments are under way; their results will be added.

## value
- Value: Guidance for choosing an entangler topology before training, with only as many CNOT gates as the interaction structure requires; this reduces circuit size and training cost.
- Adoption: Researchers designing variational circuits; the analysis needs only labelled data and precedes circuit training.
- Viability: The classical analysis fits small logistic models on feature products and is cheap compared with circuit training.
- Stakeholder validation: Not yet obtained.

## deployment
- Readiness: Research stage; validated only in noiseless simulation of eight qubits.
- Remaining risks: The tasks lie within the circuit's own function class, so the study is a controlled positive control, not a test on arbitrary decision boundaries; one angle encoding limits each feature to frequency one; the classical detector considers groups of up to three features; hardware noise is not modelled.
- Next steps: Complete the placement and surplus-entanglement study and the classical design study; then test tasks outside the circuit's function class and the effect of hardware noise.

## ethics
- Privacy: No personal data are used; all data are synthetic, so consent and retention do not apply.
- Security / standards: Open-source scientific software under permissive licences; no sensitive data or systems are involved.
- Responsible AI: AI assistants (Claude, Anthropic) were used to explore the literature, draft analysis code and edit the poster text; the student reviewed and approved all content.
- AI risks / impact: Simulation results may not transfer to noisy hardware; no claim of quantum advantage is made; the computational cost is small.

## conclusion
- Contribution: In a controlled positive control, the entanglement a variational classifier needs followed the interaction order of the task (8 of 9 exact, perfect rank agreement), whereas classical nonlinearity gaps did not predict it. The requirement is set by the interaction structure of the task; a scalar capability value does not determine it.
- Impact: Projected (estimate): entangler topologies designed from a cheap classical analysis could use fewer CNOT gates and train faster than generic ring or complete topologies.
- Future direction: Placement and classical-design studies (in progress), tasks outside the circuit's function class, and hardware noise.

## references
- [1] T. Hubregtsen, J. Pichlmeier, P. Stecher, K. Bertels, "Evaluation of parameterized quantum circuits: on the relation between classification accuracy, expressibility, and entangling capability," Quantum Mach. Intell. 3, 9 (2021); arXiv:2003.09887.
- [2] S. Sim, P. D. Johnson, A. Aspuru-Guzik, "Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms," Adv. Quantum Technol. 2, 1900070 (2019).
- [3] M. Schuld, R. Sweke, J. J. Meyer, "Effect of data encoding on the expressive power of variational quantum-machine-learning models," Phys. Rev. A 103, 032430 (2021).
- [4] D. A. Meyer, N. R. Wallach, "Global entanglement in multiparticle systems," J. Math. Phys. 43, 4273–4278 (2002).
