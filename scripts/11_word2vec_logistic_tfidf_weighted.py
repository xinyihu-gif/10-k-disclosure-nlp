"""
TF-IDF-weighted mean of Word2Vec vectors + logistic regression.

Token vectors are weighted by gensim TF-IDF weights learned on the training
corpus (no_below=10, no_above=0.8, keep_n=50,000).

Inputs : data/interim/word2vec_corpus_train_large_lite.txt (from 06),
         models/embeddings/word2vec_large_lite.model
Outputs: outputs/reports/word2vec_logistic_large_lite_tfidf_weighted_mean_v1_results.json
Run    : python scripts/11_word2vec_logistic_tfidf_weighted.py
"""
import sys
from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from gensim.models import Word2Vec, TfidfModel
from gensim.corpora import Dictionary
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROCESSED_DATA_DIR,
    EMBEDDINGS_DIR,
    BASELINE_MODELS_DIR,
    REPORTS_DIR,
    TABLE_DIR,
    INTERIM_DATA_DIR,
)
from evaluation import classification_metrics, format_metrics


DATASET_TAG = "large_lite"
EXPERIMENT_TAG = "tfidf_weighted_mean_v1"
MODEL_TAG = "large_lite"

TEXT_COL = "full_text"
LABEL_COL = "label_5d"
MIN_TOKEN_LEN = 2
BATCH_SIZE = 128

# keep TF-IDF vocabulary manageable
DICT_NO_BELOW = 10
DICT_NO_ABOVE = 0.80
DICT_KEEP_N = 50000


def simple_tokenize(text: str):
    text = str(text).lower()
    tokens = re.findall(r"[a-zA-Z0-9]+", text)
    tokens = [tok for tok in tokens if len(tok) >= MIN_TOKEN_LEN]
    return tokens


def get_split_paths():
    return {
        "train": PROCESSED_DATA_DIR / "train_doc_5d_large_lite.parquet",
        "validation": PROCESSED_DATA_DIR / "validation_doc_5d_large_lite.parquet",
        "test": PROCESSED_DATA_DIR / "test_doc_5d_large_lite.parquet",
    }


def get_train_corpus_path():
    # Tokenized training corpus written by scripts/06_train_word2vec.py
    return INTERIM_DATA_DIR / "word2vec_corpus_train_large_lite.txt"


class LineTokenCorpus:
    """
    Stream tokenized documents from the corpus txt file, one line = one document.
    """

    def __init__(self, path: Path):
        self.path = path

    def __iter__(self):
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                tokens = line.strip().split()
                if tokens:
                    yield tokens


def load_word2vec():
    model_path = EMBEDDINGS_DIR / f"word2vec_{MODEL_TAG}.model"
    if not model_path.exists():
        raise FileNotFoundError(f"Word2Vec model not found: {model_path}")
    return Word2Vec.load(str(model_path))


def basic_data_check(split_name: str, parquet_path: Path):
    table = pq.read_table(parquet_path, columns=[TEXT_COL, LABEL_COL])
    df = table.to_pandas()

    print(f"\n--- {split_name.upper()} ---")
    print("Shape:", df.shape)
    print("Label distribution:")
    print(df[LABEL_COL].value_counts(dropna=False).sort_index())
    print(df[[TEXT_COL, LABEL_COL]].head(2))


def build_dictionary_and_tfidf(train_corpus_path: Path):
    print("\nBuilding gensim dictionary from training corpus...")
    corpus_iter_for_dict = LineTokenCorpus(train_corpus_path)
    dictionary = Dictionary(corpus_iter_for_dict)

    print(f"Raw dictionary size: {len(dictionary):,}")

    dictionary.filter_extremes(
        no_below=DICT_NO_BELOW,
        no_above=DICT_NO_ABOVE,
        keep_n=DICT_KEEP_N,
    )
    dictionary.compactify()

    print(f"Filtered dictionary size: {len(dictionary):,}")

    print("\nTraining TF-IDF model on training corpus...")
    corpus_iter_for_tfidf = (dictionary.doc2bow(tokens) for tokens in LineTokenCorpus(train_corpus_path))
    tfidf_model = TfidfModel(corpus_iter_for_tfidf, dictionary=dictionary)

    return dictionary, tfidf_model


def document_to_vector_tfidf_weighted(tokens, w2v_model, dictionary, tfidf_model):
    bow = dictionary.doc2bow(tokens)
    tfidf_pairs = tfidf_model[bow]

    if len(tfidf_pairs) == 0:
        return np.zeros(w2v_model.vector_size, dtype=np.float32)

    vectors = []
    weights = []

    for token_id, weight in tfidf_pairs:
        token = dictionary[token_id]
        if token in w2v_model.wv:
            vectors.append(w2v_model.wv[token])
            weights.append(weight)

    if len(vectors) == 0:
        return np.zeros(w2v_model.vector_size, dtype=np.float32)

    vectors = np.vstack(vectors).astype(np.float32)
    weights = np.array(weights, dtype=np.float32).reshape(-1, 1)

    weighted_avg = np.sum(vectors * weights, axis=0) / np.sum(weights)
    return weighted_avg.astype(np.float32)


def build_embedding_matrix_from_parquet(parquet_path: Path, w2v_model, dictionary, tfidf_model, split_name: str):
    parquet_file = pq.ParquetFile(parquet_path)

    X_parts = []
    y_parts = []
    coverage = []

    n_docs = 0

    print(f"\nBuilding TF-IDF weighted mean embeddings for {split_name} in batches...")

    for batch_idx, batch in enumerate(
        parquet_file.iter_batches(batch_size=BATCH_SIZE, columns=[TEXT_COL, LABEL_COL]),
        start=1,
    ):
        batch_df = batch.to_pandas()

        X_batch = []
        y_batch = []

        for _, row in batch_df.iterrows():
            tokens = simple_tokenize(row[TEXT_COL])

            vec = document_to_vector_tfidf_weighted(tokens, w2v_model, dictionary, tfidf_model)
            X_batch.append(vec)
            y_batch.append(int(row[LABEL_COL]))

            if len(tokens) == 0:
                coverage.append(0.0)
            else:
                in_vocab = sum(tok in w2v_model.wv for tok in tokens)
                coverage.append(in_vocab / len(tokens))

            n_docs += 1

        X_parts.append(np.vstack(X_batch).astype(np.float32))
        y_parts.append(np.array(y_batch, dtype=np.int32))

        if batch_idx % 20 == 0:
            print(
                f"[{split_name}] processed batches: {batch_idx} | "
                f"documents: {n_docs:,}"
            )

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts)

    print(f"{split_name} embedding shape: {X.shape}")
    return X, y, coverage


def train_classifier(X_train, y_train, X_val, y_val):
    candidates = [
        {"C": 0.003},
        {"C": 0.01},
        {"C": 0.03},
        {"C": 0.05},
        {"C": 0.1},
        {"C": 0.3},
        {"C": 1.0},
    ]

    best_model = None
    best_result = None
    all_results = []

    for i, cfg in enumerate(candidates, start=1):
        print(f"\nTraining candidate {i}: {cfg}")

        clf = LogisticRegression(
            C=cfg["C"],
            max_iter=2000,
            random_state=42,
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)

        acc = accuracy_score(y_val, val_pred)
        f1 = f1_score(y_val, val_pred)

        result = {
            "candidate_id": i,
            "C": cfg["C"],
            "val_accuracy": acc,
            "val_f1": f1,
        }
        all_results.append(result)

        print(f"Validation Accuracy: {acc:.4f}")
        print(f"Validation F1 (label 1): {f1:.4f}")

        if best_result is None or f1 > best_result["val_f1"]:
            best_result = result
            best_model = clf

    return best_model, best_result, pd.DataFrame(all_results)


def evaluate_on_test(model, X_test, y_test):
    test_pred = model.predict(X_test)

    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred)
    cm = confusion_matrix(y_test, test_pred)
    clf_report = classification_report(y_test, test_pred, output_dict=True)
    supplementary = classification_metrics(y_test, test_pred)
    print("\nSupplementary metrics (0 = positive return, 1 = zero or negative return):")
    print(format_metrics(supplementary))

    print("\n=== TEST PERFORMANCE ===")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1 (label 1): {test_f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return {
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": clf_report,
        "supplementary_metrics": supplementary,
    }


def save_outputs(
    clf,
    best_result,
    validation_results_df,
    test_results,
    X_train,
    X_val,
    X_test,
    train_coverage,
    val_coverage,
    test_coverage,
):
    BASELINE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)

    model_path = BASELINE_MODELS_DIR / f"word2vec_logistic_{DATASET_TAG}_{EXPERIMENT_TAG}.joblib"
    report_path = REPORTS_DIR / f"word2vec_logistic_{DATASET_TAG}_{EXPERIMENT_TAG}_results.json"
    val_table_path = TABLE_DIR / f"word2vec_logistic_{DATASET_TAG}_{EXPERIMENT_TAG}_validation_results.csv"

    train_embed_path = INTERIM_DATA_DIR / f"train_doc_embedding_word2vec_{DATASET_TAG}_{EXPERIMENT_TAG}.npy"
    val_embed_path = INTERIM_DATA_DIR / f"validation_doc_embedding_word2vec_{DATASET_TAG}_{EXPERIMENT_TAG}.npy"
    test_embed_path = INTERIM_DATA_DIR / f"test_doc_embedding_word2vec_{DATASET_TAG}_{EXPERIMENT_TAG}.npy"

    np.save(train_embed_path, X_train)
    np.save(val_embed_path, X_val)
    np.save(test_embed_path, X_test)

    joblib.dump(clf, model_path)
    validation_results_df.to_csv(val_table_path, index=False)

    payload = {
        "dataset_tag": DATASET_TAG,
        "experiment_tag": EXPERIMENT_TAG,
        "best_validation_result": best_result,
        "test_results": test_results,
        "avg_train_token_coverage": float(np.mean(train_coverage)),
        "avg_validation_token_coverage": float(np.mean(val_coverage)),
        "avg_test_token_coverage": float(np.mean(test_coverage)),
        "tfidf_dictionary_size": DICT_KEEP_N,
        "tfidf_no_below": DICT_NO_BELOW,
        "tfidf_no_above": DICT_NO_ABOVE,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved outputs:")
    print(model_path)
    print(report_path)
    print(val_table_path)
    print(train_embed_path)
    print(val_embed_path)
    print(test_embed_path)


def main():
    split_paths = get_split_paths()
    train_corpus_path = get_train_corpus_path()

    if not train_corpus_path.exists():
        raise FileNotFoundError(
            f"Training corpus file not found: {train_corpus_path}\n"
            "Please make sure 04_train_word2vec_large_lite.py has been run successfully."
        )

    basic_data_check("train", split_paths["train"])
    basic_data_check("validation", split_paths["validation"])
    basic_data_check("test", split_paths["test"])

    print("\nLoading Word2Vec model...")
    w2v_model = load_word2vec()
    print(f"Word2Vec vector size: {w2v_model.vector_size}")
    print(f"Word2Vec vocab size:  {len(w2v_model.wv.key_to_index):,}")

    dictionary, tfidf_model = build_dictionary_and_tfidf(train_corpus_path)

    X_train, y_train, train_coverage = build_embedding_matrix_from_parquet(
        split_paths["train"], w2v_model, dictionary, tfidf_model, "train"
    )
    X_val, y_val, val_coverage = build_embedding_matrix_from_parquet(
        split_paths["validation"], w2v_model, dictionary, tfidf_model, "validation"
    )
    X_test, y_test, test_coverage = build_embedding_matrix_from_parquet(
        split_paths["test"], w2v_model, dictionary, tfidf_model, "test"
    )

    print("\nAverage token coverage:")
    print(f"Train:      {np.mean(train_coverage):.4f}")
    print(f"Validation: {np.mean(val_coverage):.4f}")
    print(f"Test:       {np.mean(test_coverage):.4f}")

    print("\nTraining Logistic Regression on TF-IDF weighted mean document embeddings...")
    best_model, best_result, validation_results_df = train_classifier(
        X_train, y_train, X_val, y_val
    )

    print("\nBest validation configuration:")
    print(best_result)

    test_results = evaluate_on_test(best_model, X_test, y_test)

    save_outputs(
        best_model,
        best_result,
        validation_results_df,
        test_results,
        X_train,
        X_val,
        X_test,
        train_coverage,
        val_coverage,
        test_coverage,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()