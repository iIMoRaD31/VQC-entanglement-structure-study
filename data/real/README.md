# data/real: inputs of the real-task study

This folder is a byte-identical copy (SHA-256 checked when copied, 2026-11-29) of the stored sentence embeddings
and row files of the earlier real-task experiment. They come from the repository that originally held this folder
(`../data/...`). Nothing here was recomputed or converted.

**How the code finds them.** `configs/real_main.yaml` still names the original location: `external.repo_root: ..`
plus a path per task. The config is frozen by `lock/real_lock.json`. `src/real/sources.py` (`ext`) reads the
original file when it exists. Otherwise it reads the copy here, under the same path without its leading `data/`.
For example, `data/round2/processed/qqp_splits.parquet` becomes `data/real/round2/processed/qqp_splits.parquet`.

**What reads them.**

- `python -m src.real.cli selfcheck`: everything here.
- `python -m src.real.cli lock`: the matrices, row files and summaries, for the file hashes.
- `classical`: only for a (task, seed) whose feature file is missing.

`classical` (when every feature file exists), `main`, `status` and `analyze` read only the derived 8-feature files in
`data_real/features/` (see `data_real/README.md`).

## The nine tasks and their sources

The sources are the Hugging Face datasets named in the earlier experiment's configs. All tasks are binary.

| Task (config name) | Display name | Source | Round |
|---|---|---|---|
| ag_business_scitech | AG News (Business vs Sci/Tech) | `fancyzhx/ag_news` (fallback id `ag_news`) | 1 |
| sst2 | SST-2 (sentence sentiment) | `SetFit/sst2` (sentence level) | 1 |
| enron_spam | Enron-Spam (Enron office email vs spam) | `SetFit/enron_spam` | 1 |
| liar | LIAR (statement truthfulness) | `ucsbnlp/liar` (statement text only; six labels binarized) | 1 |
| cola | CoLA (grammatical acceptability) | `nyu-mll/glue`, config `cola` | 2 |
| snli_ent_contra | SNLI (entailment vs contradiction) | `stanfordnlp/snli` | 2 |
| sarcasm_headlines | Sarcasm headlines (TheOnion vs HuffPost) | `raquiba/Sarcasm_News_Headline` (mirror of Misra's News Headlines Dataset) | 2 |
| qqp | QQP (duplicate question pairs) | `nyu-mll/glue`, config `qqp` | 2 |
| tweet_irony | TweetEval irony | `cardiffnlp/tweet_eval`, config `irony` | 2 |

**Licensing.** The sarcasm dataset has no stated license; the earlier experiment cites Misra & Arora (2023) and
Misra & Grover (2021) for it. The other datasets carry their own terms. The `processed/` and `round2/processed/`
files contain the cleaned texts.

## How the embeddings were made

- **Embedder:** `sentence-transformers/all-mpnet-base-v2` (an MPNet sentence-transformer, not BERT), frozen, used
  exactly as it outputs. It does mean pooling and L2 normalization itself, giving 768-d unit-norm vectors.
- **Maximum sequence length:** 128 tokens, and 256 for `enron_spam` (from each `*.embed.json`).
- **Round 1 (four tasks):**
  1. Every labelled split is pooled.
  2. Task-specific cleaning: AG News entity, tag and source-prefix rules; Enron-Spam header, encoding and
     masking rules.
  3. Whitespace is normalized, exact duplicates are dropped, and texts with conflicting labels are dropped.
  4. Each class is shuffled once (`class_rank`).
  5. The first 4644 rows per class are embedded: 9288 rows, ordered by (label, class_rank).
- **Round 2 (five tasks):**
  1. Mechanical cleaning and the approved content rules: CoLA judgment marks, sarcasm publication names, tweet
     label hashtags, URLs and @names, and HTML entities.
  2. Group-disjoint splits: the group is the premise for SNLI, the shared-question component for QQP, and the row
     itself for the other tasks. Pair tasks are embedded as `"{a} [SEP] {b}"`.
  3. Only the split rows are embedded, in the order of the splits file.
- **Hashes:** each summary (`*.embed.json`) records the shape, dtype, unit-norm check, embedder, maximum sequence
  length, and the hash of the pool or splits file the rows came from.

## Files (shape and dtype)

| File | Shape | Content |
|---|---|---|
| `embeddings/sentence-transformers__all-mpnet-base-v2/{task}_pool.npy` (ag_business_scitech, sst2, enron_spam, liar) | [9288, 768] float32 | embeddings, 4644 rows per class |
| `embeddings/.../{task}_pool_rows.parquet` | 9288 rows: label int64, class_rank int64, text_sha1 str | one row per embedding |
| `embeddings/.../{task}_pool.embed.json` | | summary |
| `processed/{task}_pool.parquet` | ag 62239, enron 29134, liar 12806, sst2 9602 rows: text str, label int64, class_rank int64 | the cleaned pool (provenance check only) |
| `round2/embeddings/.../{task}_X.npy` | cola [5652, 768], snli_ent_contra / sarcasm_headlines / qqp [9000, 768], tweet_irony [4410, 768]; float32 | embeddings |
| `round2/embeddings/.../{task}_rows.parquet` | row_id int64, label int64, split str, text_sha1 str | one row per embedding |
| `round2/embeddings/.../{task}.embed.json` | | summary (rows per split) |
| `round2/processed/{task}_splits.parquet` | row_id, label, group (int64), source_split, text, split (str); a, b for SNLI and QQP | rows, groups and texts |

## From the 768-d embeddings to the 8 features (src/real/features.py)

Per (task, seed), with seeds 30, 31 and 32:

1. **Split.** An exactly balanced, group-disjoint split of 1500 / 250 / 500 rows per class (3000 / 500 / 1000 in
   total). tweet_irony uses the earlier experiment's 6:1:2 rule on its usable pool instead (1470 / 245 / 490 per
   class). The draw uses `split.split_seed_base` 7307.
2. **Pipeline,** fitted on the training rows only: StandardScaler, then PCA(8, `svd_solver="full"`), then
   MinMaxScaler to [0, pi] with clipping. Inputs are cast to float64 first.
3. **Output.** The angles, labels, row indices and every fitted parameter (scaler mean and scale, PCA mean and
   components, explained-variance ratios, angle min and max) are stored in
   `data_real/features/{task}__seed{seed}.npz`. Their hashes are frozen in `lock/real_lock.json`.
