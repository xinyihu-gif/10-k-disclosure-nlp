"""
Summary statistics of the document-level large_lite dataset.

Label meaning: 0 = positive return, 1 = zero or negative return.

Inputs : data/processed/*_doc_5d_large_lite.parquet
Outputs: outputs/tables/large_lite_dataset_statistics_labeled.csv
         columns: split, n_docs, n_label0_positive_return,
                  n_label1_nonpositive_return, share_label1_nonpositive_return,
                  avg_sentences, avg_sections
Historical summary statistics are stored in
outputs/historical/tables/large_lite_dataset_statistics.csv, using the same
explicit label definitions.
Run    : python scripts/02_dataset_statistics.py
"""
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR, TABLE_DIR, LABEL_COL, LABEL_POSITIVE_RETURN, LABEL_NONPOSITIVE_RETURN


SPLITS = ["train", "validation", "test"]


def compute_stats(df: pd.DataFrame, split_name: str):
    n_docs = len(df)

    label_counts = df[LABEL_COL].value_counts().to_dict()
    n_label1 = label_counts.get(LABEL_NONPOSITIVE_RETURN, 0)
    n_label0 = label_counts.get(LABEL_POSITIVE_RETURN, 0)

    return {
        "split": split_name,
        "n_docs": n_docs,
        "n_label0_positive_return": n_label0,
        "n_label1_nonpositive_return": n_label1,
        "share_label1_nonpositive_return": n_label1 / n_docs if n_docs > 0 else 0,
        "avg_sentences": df["n_sentences"].mean(),
        "avg_sections": df["n_sections"].mean(),
    }


def main():
    results = []

    for split in SPLITS:
        path = PROCESSED_DATA_DIR / f"{split}_doc_5d_large_lite.parquet"
        print(f"\nLoading {path.relative_to(PROJECT_ROOT)} ...")

        df = pd.read_parquet(path, columns=[LABEL_COL, "n_sentences", "n_sections"])

        stats = compute_stats(df, split)
        results.append(stats)

        print(f"\n--- {split.upper()} ---")
        print(f"Documents:                        {stats['n_docs']:,}")
        print(f"Label 0 (positive return):        {stats['n_label0_positive_return']:,}")
        print(f"Label 1 (zero or negative return): {stats['n_label1_nonpositive_return']:,}")
        print(f"Share of label 1:                 {stats['share_label1_nonpositive_return']:.3f}")
        print(f"Avg sentences: {stats['avg_sentences']:.2f}")
        print(f"Avg sections:  {stats['avg_sections']:.2f}")

    stats_df = pd.DataFrame(results)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TABLE_DIR / "large_lite_dataset_statistics_labeled.csv"
    stats_df.to_csv(out_path, index=False)

    print("\nSaved table to:", out_path.relative_to(PROJECT_ROOT))
    print(stats_df)


if __name__ == "__main__":
    main()
