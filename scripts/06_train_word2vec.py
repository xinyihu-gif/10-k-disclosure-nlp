"""
Train a skip-gram Word2Vec model on the large_lite training documents.

Consolidates three original training scripts that differed only in their
hyperparameters. Each preset passes exactly the arguments the original script
set explicitly; all other arguments keep gensim's defaults.

    base               vector_size=100, window=5,  min_count=5, epochs=5
    e10_neg10_lr2e3    vector_size=100, window=5,  min_count=5, epochs=10,
                       negative=10, alpha=min_alpha=0.002
    vs200_w10_e5_mc5   vector_size=200, window=10, min_count=5, epochs=5

Common settings: sg=1 (skip-gram), workers=4, seed=42. With several worker
threads gensim training is not bit-for-bit reproducible.

Inputs : data/processed/train_doc_5d_large_lite.parquet  (training split only)
Outputs: data/interim/word2vec_corpus_train_large_lite.txt   (~11 GB, built once)
         models/embeddings/word2vec_large_lite[_<preset>].model / .kv
         outputs/reports/word2vec_training_summary_large_lite[_<preset>].json

Run    : python scripts/06_train_word2vec.py --preset base
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from gensim.models import Word2Vec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR, EMBEDDINGS_DIR, REPORTS_DIR


TEXT_COL = "full_text"
MIN_TOKEN_LEN = 2
DATASET_TAG = "large_lite"
BATCH_SIZE = 256

COMMON_PARAMS = dict(sg=1, workers=4, seed=42)

PRESETS = {
    "base": dict(vector_size=100, window=5, min_count=5, epochs=5),
    "e10_neg10_lr2e3": dict(
        vector_size=100, window=5, min_count=5, epochs=10,
        negative=10, alpha=2e-3, min_alpha=2e-3,
    ),
    "vs200_w10_e5_mc5": dict(vector_size=200, window=10, min_count=5, epochs=5),
}


def simple_tokenize(text: str):
    text = str(text).lower()
    tokens = re.findall(r"[a-zA-Z0-9]+", text)
    return [tok for tok in tokens if len(tok) >= MIN_TOKEN_LEN]


def output_suffix(preset: str) -> str:
    """The base model keeps the original unsuffixed file names."""
    return "" if preset == "base" else f"_{preset}"


def build_corpus_file(parquet_path: Path, corpus_path: Path):
    """
    Read the parquet file in batches, tokenize each document, and write one
    tokenized document per line. All presets use the same tokenizer and input,
    so the corpus is built once and reused.
    """
    parquet_file = pq.ParquetFile(parquet_path)
    n_docs = 0
    total_tokens = 0
    tmp_path = corpus_path.with_suffix(".tmp")

    with tmp_path.open("w", encoding="utf-8") as f_out:
        for batch_idx, batch in enumerate(
            parquet_file.iter_batches(batch_size=BATCH_SIZE, columns=[TEXT_COL]),
            start=1,
        ):
            for text in batch.column(0).to_pylist():
                tokens = simple_tokenize(text)
                if not tokens:
                    continue
                f_out.write(" ".join(tokens) + "\n")
                n_docs += 1
                total_tokens += len(tokens)

            if batch_idx % 20 == 0:
                print(f"Processed batches: {batch_idx} | documents: {n_docs:,} | tokens: {total_tokens:,}")

    tmp_path.rename(corpus_path)
    return n_docs, total_tokens


def corpus_stats(corpus_path: Path):
    n_docs = 0
    total_tokens = 0
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            n_docs += 1
            total_tokens += len(line.split())
    return n_docs, total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="base")
    args = parser.parse_args()
    params = PRESETS[args.preset]

    parquet_path = PROCESSED_DATA_DIR / "train_doc_5d_large_lite.parquet"
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = INTERIM_DATA_DIR / "word2vec_corpus_train_large_lite.txt"

    if corpus_path.exists():
        print(f"Reusing existing corpus: {corpus_path.relative_to(PROJECT_ROOT)}")
        n_docs, total_tokens = corpus_stats(corpus_path)
    else:
        print("Building tokenized corpus from the training split...")
        n_docs, total_tokens = build_corpus_file(parquet_path, corpus_path)
    avg_doc_len = total_tokens / n_docs if n_docs else 0.0
    print(f"Documents: {n_docs:,} | tokens: {total_tokens:,} | avg length: {avg_doc_len:.1f}")

    print(f"\nTraining Word2Vec (preset = {args.preset}): {params}")
    model = Word2Vec(corpus_file=str(corpus_path), **params, **COMMON_PARAMS)
    print(f"Vocabulary size: {len(model.wv.key_to_index):,}")

    for word in ["business", "risk", "market", "company"]:
        if word in model.wv:
            print(f"{word}: {model.wv.most_similar(word, topn=5)}")

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = output_suffix(args.preset)
    model_path = EMBEDDINGS_DIR / f"word2vec_{DATASET_TAG}{suffix}.model"
    vectors_path = EMBEDDINGS_DIR / f"word2vec_{DATASET_TAG}{suffix}.kv"
    report_path = REPORTS_DIR / f"word2vec_training_summary_{DATASET_TAG}{suffix}.json"

    model.save(str(model_path))
    model.wv.save(str(vectors_path))

    summary = {
        "dataset_tag": DATASET_TAG,
        "preset": args.preset,
        "training_source": "train_doc_5d_large_lite.parquet",
        "n_documents": n_docs,
        "total_tokens": total_tokens,
        "avg_document_length_tokens": avg_doc_len,
        "vocab_size": len(model.wv.key_to_index),
        "vector_size": model.vector_size,
        "window": model.window,
        "min_count": model.min_count,
        "sg": model.sg,
        "epochs": model.epochs,
        "negative": model.negative,
        "alpha": model.alpha,
        "min_alpha": model.min_alpha,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved:")
    for p in (model_path, vectors_path, report_path):
        print(p.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
