"""
Reference benchmarks on the large_lite test set.

Label meaning: 0 = positive return, 1 = zero or negative return.

1. Stratified random: draws label 1 with the training-set share of label 1
   (numpy seed 42), as in the original run.
2. Majority class: predicts the most frequent training label (label 1) for
   every test filing. No model is fitted; its metrics follow directly from the
   test label counts.

Outputs: outputs/reports/random_baseline_large_lite.json
         outputs/reports/majority_baseline_large_lite.json
The original run's output is kept unchanged in outputs/historical/reports/
(its key "p_positive" is the training-set share of label 1, i.e. of zero or
negative returns).
Run    : python scripts/03_random_baseline.py
"""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR, REPORTS_DIR, LABEL_COL
from evaluation import classification_metrics, format_metrics


DATASET_TAG = "large_lite"


def load_data():
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_doc_5d_large_lite.parquet", columns=[LABEL_COL])
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test_doc_5d_large_lite.parquet", columns=[LABEL_COL])
    return train_df, test_df


def main():
    train_df, test_df = load_data()

    y_train = train_df[LABEL_COL].values
    y_test = test_df[LABEL_COL].values

    # Share of label 1 (zero or negative return) in the training data
    share_label1 = np.mean(y_train)
    print(f"Training share of label 1 (zero or negative return): {share_label1:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Stratified random baseline (same draw as the original run)
    np.random.seed(42)
    y_pred = np.random.binomial(1, share_label1, size=len(y_test))
    random_result = {
        "share_label1_train": float(share_label1),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_label1": f1_score(y_test, y_pred),
        "supplementary_metrics": classification_metrics(y_test, y_pred),
    }
    print("\n=== STRATIFIED RANDOM BASELINE ===")
    print(format_metrics(random_result["supplementary_metrics"]))

    out_path = REPORTS_DIR / f"random_baseline_{DATASET_TAG}.json"
    with open(out_path, "w") as f:
        json.dump(random_result, f, indent=2)
    print("Saved to:", out_path.relative_to(PROJECT_ROOT))

    # 2. Majority-class baseline
    majority_label = int(share_label1 >= 0.5)
    y_major = np.full(len(y_test), majority_label)
    major = {
        "majority_label": majority_label,
        "test_accuracy": accuracy_score(y_test, y_major),
        "test_f1_label1": f1_score(y_test, y_major, zero_division=0),
        "supplementary_metrics": classification_metrics(y_test, y_major),
    }
    print("\n=== MAJORITY-CLASS BASELINE ===")
    print(format_metrics(major["supplementary_metrics"]))

    major_path = REPORTS_DIR / f"majority_baseline_{DATASET_TAG}.json"
    with open(major_path, "w") as f:
        json.dump(major, f, indent=2)
    print("Saved to:", major_path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
