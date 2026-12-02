"""
TF-IDF + logistic regression on the large_lite documents.

Three TF-IDF configurations (20k unigrams, 50k unigrams, 50k unigrams+bigrams
with min_df=10) are compared on the validation set by F1 for label = 1, with
C = 1.0 and no class weighting. The selected model is evaluated on the test set,
and its 50 largest positive and 50 largest negative coefficients are saved.
"Positive"/"negative" in the term-table file names refer to the coefficient
sign: a positive coefficient raises the predicted log-odds of label 1 (zero or
negative return); a negative coefficient favours label 0 (positive return).
Label meaning: 0 = positive return, 1 = zero or negative return.

Outputs: outputs/reports/tfidf_logistic_large_lite_results.json
         outputs/tables/tfidf_logistic_large_lite_{validation_results,top_positive_terms,top_negative_terms}.csv
         models/baselines/tfidf_logistic_large_lite.joblib
Run    : python scripts/04_tfidf_logistic.py
"""
import sys
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROCESSED_DATA_DIR,
    BASELINE_MODELS_DIR,
    REPORTS_DIR,
    TABLE_DIR,
)
from evaluation import classification_metrics, format_metrics


DATASET_TAG = "large_lite"
TEXT_COL = "full_text"
LABEL_COL = "label_5d"


def load_data():
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_doc_5d_large_lite.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "validation_doc_5d_large_lite.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test_doc_5d_large_lite.parquet")
    return train_df, val_df, test_df


def basic_data_check(df: pd.DataFrame, split_name: str):
    print(f"\n--- {split_name.upper()} ---")
    print("Shape:", df.shape)
    print("Label distribution:")
    print(df[LABEL_COL].value_counts(dropna=False).sort_index())
    print("\nText length (characters) summary:")
    print(df[TEXT_COL].astype(str).str.len().describe())
    print("\nSample text preview:")
    print(df[[TEXT_COL, LABEL_COL]].head(1))


def train_and_select_model(train_df, val_df):
    """
    Train a few practical TF-IDF + Logistic candidates for large_lite.
    We keep this moderate to reduce memory pressure.
    """
    candidates = [
        {
            "max_features": 20000,
            "ngram_range": (1, 1),
            "C": 1.0,
            "min_df": 5,
        },
        {
            "max_features": 50000,
            "ngram_range": (1, 1),
            "C": 1.0,
            "min_df": 5,
        },
        {
            "max_features": 50000,
            "ngram_range": (1, 2),
            "C": 1.0,
            "min_df": 10,
        },
    ]

    X_train = train_df[TEXT_COL].astype(str)
    y_train = train_df[LABEL_COL].astype(int)

    X_val = val_df[TEXT_COL].astype(str)
    y_val = val_df[LABEL_COL].astype(int)

    best_model = None
    best_result = None
    all_results = []

    for i, cfg in enumerate(candidates, start=1):
        print(f"\nTraining candidate {i}: {cfg}")

        pipe = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    max_features=cfg["max_features"],
                    ngram_range=cfg["ngram_range"],
                    min_df=cfg["min_df"],
                    dtype="float32",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=cfg["C"],
                    max_iter=2000,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ])

        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)

        acc = accuracy_score(y_val, val_pred)
        f1 = f1_score(y_val, val_pred)

        result = {
            "candidate_id": i,
            "max_features": cfg["max_features"],
            "ngram_range": str(cfg["ngram_range"]),
            "min_df": cfg["min_df"],
            "C": cfg["C"],
            "val_accuracy": acc,
            "val_f1": f1,
        }
        all_results.append(result)

        print(f"Validation Accuracy: {acc:.4f}")
        print(f"Validation F1 (label 1): {f1:.4f}")

        if best_result is None or f1 > best_result["val_f1"]:
            best_result = result
            best_model = pipe

    results_df = pd.DataFrame(all_results)
    return best_model, best_result, results_df


def evaluate_on_test(model, test_df):
    X_test = test_df[TEXT_COL].astype(str)
    y_test = test_df[LABEL_COL].astype(int)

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


def extract_top_keywords(model, top_n=50):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]

    feature_names = tfidf.get_feature_names_out()
    coefs = clf.coef_[0]

    coef_df = pd.DataFrame({
        "term": feature_names,
        "coef": coefs,
    }).sort_values("coef")

    top_negative = coef_df.head(top_n).copy()
    top_positive = coef_df.tail(top_n).copy().sort_values("coef", ascending=False)

    return top_positive, top_negative


def save_outputs(model, best_result, results_df, test_results, top_positive, top_negative):
    BASELINE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    model_path = BASELINE_MODELS_DIR / f"tfidf_logistic_{DATASET_TAG}.joblib"
    report_path = REPORTS_DIR / f"tfidf_logistic_{DATASET_TAG}_results.json"
    candidate_table_path = TABLE_DIR / f"tfidf_logistic_{DATASET_TAG}_validation_results.csv"
    top_pos_path = TABLE_DIR / f"tfidf_logistic_{DATASET_TAG}_top_positive_terms.csv"
    top_neg_path = TABLE_DIR / f"tfidf_logistic_{DATASET_TAG}_top_negative_terms.csv"

    joblib.dump(model, model_path)

    report_payload = {
        "best_validation_result": best_result,
        "test_results": test_results,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    results_df.to_csv(candidate_table_path, index=False)
    top_positive.to_csv(top_pos_path, index=False)
    top_negative.to_csv(top_neg_path, index=False)

    print("\nSaved outputs:")
    print(model_path)
    print(report_path)
    print(candidate_table_path)
    print(top_pos_path)
    print(top_neg_path)


def main():
    print("Loading large_lite document-level datasets...")
    train_df, val_df, test_df = load_data()

    basic_data_check(train_df, "train")
    basic_data_check(val_df, "validation")
    basic_data_check(test_df, "test")

    print("\nSelecting best TF-IDF + Logistic model on validation set...")
    best_model, best_result, results_df = train_and_select_model(train_df, val_df)

    print("\nBest validation configuration:")
    print(best_result)

    test_results = evaluate_on_test(best_model, test_df)

    print("\nExtracting top keywords...")
    top_positive, top_negative = extract_top_keywords(best_model, top_n=50)

    print("\nLargest positive coefficients (raise the predicted probability of label 1 = zero or negative return):")
    print(top_positive.head(15))

    print("\nLargest negative coefficients (raise the predicted probability of label 0 = positive return):")
    print(top_negative.head(15))

    save_outputs(
        best_model,
        best_result,
        results_df,
        test_results,
        top_positive,
        top_negative,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()