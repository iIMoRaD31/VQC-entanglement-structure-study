# data_real: real-task inputs (provenance)

## What is here

`features/{task}__seed{seed}.npz` holds the 8-feature angles of each of the 9 real tasks for seeds
30-32. They are written by `python -m src.real.cli classical`. Each file contains:

- the train, validation and test angles, labels and row indices into the stored embedding matrix;
- the fitted parameters: scaler mean and scale, PCA mean, the 8 components, the explained-variance
  ratios, and the angle min and max;
- a JSON meta record with a content hash.

The hash is frozen in `lock/real_lock.json`. The detector, every classical model and every circuit read
these files.

The 27 files are expected to total about 10 MB (an estimate made before they were written), below 50 MB,
so the folder is committed and not listed in `.gitignore`. If the files come out above 50 MB, add
`data_real/features/` to `.gitignore`.

## Where the angles come from (read only, never copied)

The source is the earlier real-task experiment's stored sentence embeddings, in the repository that
holds this folder (config `external.repo_root: ..`).

- **Embedder:** `sentence-transformers/all-mpnet-base-v2`, frozen, 768-d. It is used exactly as it
  outputs, with its own mean pooling and L2 normalization.
- **Size:** about 228 MB in total, so the embeddings stay where they are.

**First-round tasks** (`ag_business_scitech`, `sst2`, `enron_spam`, `liar`):

- `data/embeddings/sentence-transformers__all-mpnet-base-v2/{task}_pool.npy`: float32 [9288, 768]. These
  are the first 4644 rows per class of the cleaned, deduplicated pool.
- `{task}_pool_rows.parquet`: label, class_rank and text hash of every row.
- `{task}_pool.embed.json`: the summary.
- `data/processed/{task}_pool.parquet`: the pool itself, used for the provenance check only.

**Second-round tasks** (`cola`, `snli_ent_contra`, `sarcasm_headlines`, `qqp`, `tweet_irony`):

- `data/round2/embeddings/sentence-transformers__all-mpnet-base-v2/{task}_X.npy`: float32 [rows, 768].
- `{task}_rows.parquet` and `{task}.embed.json`.
- `data/round2/processed/{task}_splits.parquet`: the group of every row. For SNLI the group is the
  premise; for QQP it is the shared-question component; for the other tasks each row is its own group.

The selfcheck (`python -m src.real.cli selfcheck`) checks the following:

- every matrix is full 768-d;
- the labels are binary;
- each row's text hash matches its text;
- the pool or splits hash equals the one stored with the embeddings.

Pipeline and split rules: `docs/power_and_real.md` and `src/real/features.py`.
