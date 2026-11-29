# Main analysis: one confirmatory set

Blocks: block1 (`configs/main.yaml`: int_1, int_2, int_3, int_4, int_5, int_6, int_7, add_curved), block2 (`configs/main_int8.yaml`: int_8). Runs: 450 of 450.

## Locked checks

- H1 (required rung = predicted rung, every learned task): not supported (8/9 tasks match)
  - listed separately, not counted in H1 or H2: not learned none
- H2 (Spearman(required rung, r) >= 0.9 over ['int_1', 'int_2', 'int_3', 'int_4', 'int_5', 'int_6', 'int_7', 'int_8']): supported (Spearman = 1.0, n = 8)
- H3 (add_curved): supported ({'svm_lr_gap_add_curved': 0.5108, 'svm_lr_gap_int_2': 0.22359999999999997, 'interaction_gap_add_curved': -0.00020000000000000017, 'required_rung_add_curved': 0, 'supported': True})

Tables: `tables/predictions_vs_observed.md` (H1), `tables/not_learned.md`, `tables/required_rung.md`.

## Exploratory (not locked)

Without ['int_8']:

- H1 (required rung = predicted rung, every learned task): supported (8/8 tasks match)
  - listed separately, not counted in H1 or H2: not learned none
- H2 (Spearman(required rung, r) >= 0.9 over ['int_1', 'int_2', 'int_3', 'int_4', 'int_5', 'int_6', 'int_7']): supported (Spearman = 1.0, n = 7)

Best-of-seeds required rung (maximum over seeds, tolerance 0.5 pts) and the 1.0, 2.0-point tolerances: `tables/required_rung.md`, next to the locked rule.

| pair | n | Spearman | Kendall |
|---|---|---|---|
| required_rung_vs_svm_lr_gap | 9 | -0.36820405985251814 | -0.4225771273642583 |
| required_rung_vs_interaction_gap | 9 | 0.15899720766358738 | -0.02817180849095055 |

Multi-initialization cells (escaped initializations, epochs): `tables/multi_init_cells.md`.

Tables are in `tables/`, figures in `figures/`.
