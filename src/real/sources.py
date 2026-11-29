"""The earlier real-task experiment's stored sentence embeddings, read in place and never written.

Where they are (config external.repo_root, the repository that holds this folder; paths in config tasks):
  first-round tasks (ag_business_scitech, sst2, enron_spam, liar):
    data/embeddings/<embedder>/{task}_pool.npy          float32 [9288, 768]: the first 4644 rows per class of the
                                                        cleaned, deduplicated pool, ordered by (label, class_rank)
    data/embeddings/<embedder>/{task}_pool_rows.parquet label, class_rank, text_sha1 of every row
    data/embeddings/<embedder>/{task}_pool.embed.json   shape, pool hash, embedder, max_seq_length
    data/processed/{task}_pool.parquet                  the pool (text, label, class_rank): provenance check only
  second-round tasks (cola, snli_ent_contra, sarcasm_headlines, qqp, tweet_irony):
    data/round2/embeddings/<embedder>/{task}_X.npy      float32 [rows, 768] in the order of the splits file
    data/round2/embeddings/<embedder>/{task}_rows.parquet  row_id, label, split, text_sha1
    data/round2/embeddings/<embedder>/{task}.embed.json shape, splits hash, embedder, max_seq_length
    data/round2/processed/{task}_splits.parquet         row_id, label, group, text, split: the group of every row
                                                        (SNLI: premise; QQP: shared-question component; else the row)
The embedder is sentence-transformers/all-mpnet-base-v2 (768-d, used as it outputs: mean pooling and L2
normalization inside the model). load_source refuses anything that is not the full 768-d embedding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..common import ROOT


class RealDataError(RuntimeError):
    """The stored data are not what this study needs (STOP and ask the user)."""


def repo_root(cfg: dict) -> Path:
    root = (ROOT / cfg["external"]["repo_root"]).resolve()
    if not root.is_dir():
        raise RealDataError(f"external.repo_root {cfg['external']['repo_root']!r} resolves to {root}, which is not a folder")
    return root


LOCAL_COPY = ROOT / "data" / "real"   # byte-identical copy of the inputs inside this folder (2026-11-29, data/real/README.md)


def ext(cfg: dict, relpath: str) -> Path:
    """A file of the earlier experiment, given relative to external.repo_root (read only). If it is not there (a
    fresh clone of this folder on its own), its copy in data/real/ is used: the same path without the leading "data/"."""
    root = repo_root(cfg)
    p = (root / relpath).resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"{relpath} leaves external.repo_root")
    if not p.exists():
        parts = Path(relpath).parts
        local = LOCAL_COPY.joinpath(*parts[1:]) if len(parts) > 1 and parts[0] == "data" else None
        if local is not None and local.exists():
            return local
        raise FileNotFoundError(f"{p} not found (task data of the earlier experiment), nor its copy {local}")
    return p


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_sha1(text) -> str:
    """The earlier experiment's row text hash (qnlp_c1.embed.text_sha1)."""
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def load_source(cfg: dict, task: str) -> dict:
    """{task, X (read-only memory map, float32 [rows, 768]), labels, groups, n_rows, dim, summary, files}."""
    import pandas as pd
    tc = cfg["tasks"][task]
    files = {k: ext(cfg, tc[k]) for k in ("matrix", "rows", "summary")}
    X = np.load(files["matrix"], mmap_mode="r")
    summary = json.loads(files["summary"].read_text(encoding="utf-8"))
    dim = int(cfg["external"]["embedding_dim"])
    if X.ndim != 2 or X.shape[1] != dim:
        raise RealDataError(f"STOP: {task}: the stored matrix {files['matrix'].name} has shape {X.shape}, not [rows, {dim}]; "
                            "only full-dimensional embeddings may be used (never pad reduced features). Ask the user.")
    if [int(v) for v in summary.get("shape", [])] != [int(X.shape[0]), dim]:
        raise RealDataError(f"{task}: {files['summary'].name} says shape {summary.get('shape')}, the matrix is {list(X.shape)}")
    if summary.get("embedder") != cfg["external"]["embedder"]:
        raise RealDataError(f"{task}: embedder {summary.get('embedder')!r}, expected {cfg['external']['embedder']!r}")
    rows = pd.read_parquet(files["rows"])
    if len(rows) != X.shape[0]:
        raise RealDataError(f"{task}: {len(rows)} rows in {files['rows'].name}, {X.shape[0]} in the matrix")
    labels = rows["label"].to_numpy().astype(np.int64)
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise RealDataError(f"{task} is not binary: labels {sorted(np.unique(labels).tolist())}. Ask the user.")
    if tc.get("groups"):
        files["groups"] = ext(cfg, tc["groups"])
        sp = pd.read_parquet(files["groups"], columns=["row_id", "group"])
        m = rows[["row_id"]].merge(sp, on="row_id", how="left", validate="one_to_one")
        if m["group"].isna().any():
            raise RealDataError(f"{task}: {int(m['group'].isna().sum())} embedded rows have no group in {files['groups'].name}")
        groups = pd.factorize(m["group"])[0].astype(np.int64)
    else:
        groups = np.arange(len(rows), dtype=np.int64)
    return {"task": task, "X": X, "labels": labels, "groups": groups, "n_rows": int(X.shape[0]), "dim": int(X.shape[1]),
            "summary": summary, "files": files, "source": tc["source"]}


def provenance(cfg: dict, task: str, src: dict | None = None) -> dict:
    """Read-only checks that the embedded rows are the earlier experiment's rows: every row's text hash matches
    its text in the pool (first round) or the splits file (second round), and the pool / splits hash equals
    the one stored with the embeddings."""
    import pandas as pd
    src = src or load_source(cfg, task)
    tc = cfg["tasks"][task]
    rows = pd.read_parquet(src["files"]["rows"])
    f = []
    if tc["source"] == "round1":
        pool = pd.read_parquet(ext(cfg, tc["pool"]))
        h = hashlib.sha256()
        for text, label, rank in zip(pool["text"], pool["label"], pool["class_rank"]):
            h.update(f"{int(label)}\t{int(rank)}\t{text}\n".encode("utf-8"))
        if h.hexdigest() != src["summary"].get("pool_sha256"):
            f.append("the pool hash differs from the one stored with the embeddings")
        m = rows.merge(pool, on=["label", "class_rank"], how="left", validate="one_to_one")
        if m["text"].isna().any() or (m["text"].map(text_sha1) != m["text_sha1"]).any():
            f.append("embedded rows do not match the pool texts")
    else:
        sp = pd.read_parquet(src["files"]["groups"])
        h = hashlib.sha256()
        for row in sp[["row_id", "label", "split", "text"]].itertuples(index=False):
            h.update(("\t".join(map(str, row)) + "\n").encode("utf-8"))
        if h.hexdigest() != src["summary"].get("splits_sha256"):
            f.append("the splits hash differs from the one stored with the embeddings")
        if len(sp) != len(rows) or (sp["row_id"].to_numpy() != rows["row_id"].to_numpy()).any() or \
                (sp["label"].to_numpy() != rows["label"].to_numpy()).any() or \
                (sp["text"].map(text_sha1).to_numpy() != rows["text_sha1"].to_numpy()).any():
            f.append("embedded rows do not match the splits file (row_id, label or text)")
    per_gc = {}
    for g, c in zip(src["groups"].tolist(), src["labels"].tolist()):
        per_gc[(g, c)] = per_gc.get((g, c), 0) + 1
    if max(per_gc.values()) > 1:
        f.append(f"{sum(v > 1 for v in per_gc.values())} (group, class) pairs hold more than one row")
    return {"passed": not f, "failures": f}
