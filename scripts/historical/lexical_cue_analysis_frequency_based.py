"""
HISTORICAL / NOT PART OF THE CURRENT PIPELINE.

Original frequency-based lexical cue analysis used in the course project. It is
kept only as a record of the original procedure. Its frequency statistics are
not corrected and are not reported as findings; the current lexical analysis
is scripts/05_tfidf_coefficient_analysis.py, which uses the model coefficients
only.

Takes the 100 largest positive and 100 largest negative coefficients of the
TF-IDF model saved by scripts/04_tfidf_logistic.py and counts each term in label 1
(zero or negative return) and label 0 (positive return) training documents,
with importance = |coef| * log(1 + total count).

Label meaning: 0 = positive return, 1 = zero or negative return. A positive
coefficient raises the predicted log-odds of label 1.

KNOWN LIMITATION: term counts use whitespace tokenisation (str.split), which
does not match the TF-IDF analyzer (punctuation stays attached and bigram
features are never counted), and counts are token totals rather than document
frequencies. These counts and importance scores have NOT been corrected or
validated; the procedure is kept as in the original analysis. See
outputs/tables/tfidf_large_lite_full_feature_coefficients.csv for the complete,
unfiltered coefficients.

Inputs : models/baselines/tfidf_logistic_large_lite.joblib
Outputs: outputs/tables/lexical_cues_{positive,negative}_coef_large_lite.csv
         (columns renamed relative to the original output; not included)
Run    : python scripts/historical/lexical_cue_analysis_frequency_based.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROCESSED_DATA_DIR,
    BASELINE_MODELS_DIR,
    TABLE_DIR,
    LABEL_POSITIVE_RETURN,
    LABEL_NONPOSITIVE_RETURN,
)


DATASET_TAG = "large_lite"
TEXT_COL = "full_text"
LABEL_COL = "label_5d"


def load_data_and_model():
    df = pd.read_parquet(PROCESSED_DATA_DIR / "train_doc_5d_large_lite.parquet")
    model = joblib.load(BASELINE_MODELS_DIR / "tfidf_logistic_large_lite.joblib")
    return df, model


# -------------------------
# Step 1: Extract TF-IDF top terms
# -------------------------
def get_top_terms(model, top_n=50):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]

    feature_names = tfidf.get_feature_names_out()
    coefs = clf.coef_[0]

    coef_df = pd.DataFrame({
        "term": feature_names,
        "coef": coefs,
    })

    top_positive = coef_df.sort_values("coef", ascending=False).head(top_n)
    top_negative = coef_df.sort_values("coef", ascending=True).head(top_n)

    return top_positive, top_negative


# -------------------------
# Step 2: Term frequency difference
# -------------------------
def compute_term_frequencies(df, terms):
    label1_texts = df[df[LABEL_COL] == LABEL_NONPOSITIVE_RETURN][TEXT_COL]  # zero or negative return
    label0_texts = df[df[LABEL_COL] == LABEL_POSITIVE_RETURN][TEXT_COL]     # positive return

    def count_terms(texts):
        counter = Counter()
        for text in texts:
            tokens = str(text).lower().split()
            counter.update(tokens)
        return counter

    label1_counter = count_terms(label1_texts)
    label0_counter = count_terms(label0_texts)

    results = []

    for term in terms:
        count_label1 = label1_counter[term]
        count_label0 = label0_counter[term]

        total = count_label1 + count_label0
        if total == 0:
            continue

        results.append({
            "term": term,
            "count_label1_nonpositive_return": count_label1,
            "count_label0_positive_return": count_label0,
            "share_of_count_in_label1": count_label1 / total,
        })

    return pd.DataFrame(results)


# -------------------------
# Step 3: Combine coef + frequency
# -------------------------
def combine_analysis(top_terms_df, freq_df):
    merged = top_terms_df.merge(freq_df, on="term", how="left")

    # importance score
    merged["importance"] = merged["coef"].abs() * np.log1p(
        merged["count_label1_nonpositive_return"] + merged["count_label0_positive_return"]
    )

    return merged.sort_values("importance", ascending=False)


def main():
    df, model = load_data_and_model()

    print("Extracting top TF-IDF terms...")
    top_pos, top_neg = get_top_terms(model, top_n=100)

    print("Computing frequency differences...")
    pos_freq = compute_term_frequencies(df, top_pos["term"])
    neg_freq = compute_term_frequencies(df, top_neg["term"])

    print("Combining analysis...")
    pos_final = combine_analysis(top_pos, pos_freq)
    neg_final = combine_analysis(top_neg, neg_freq)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    pos_path = TABLE_DIR / "lexical_cues_positive_coef_large_lite.csv"
    neg_path = TABLE_DIR / "lexical_cues_negative_coef_large_lite.csv"

    pos_final.to_csv(pos_path, index=False)
    neg_final.to_csv(neg_path, index=False)

    print("\nSaved:")
    print(pos_path)
    print(neg_path)

    print("\nLargest positive coefficients (toward label 1 = zero or negative return):")
    print(pos_final.head(10))

    print("\nLargest negative coefficients (toward label 0 = positive return):")
    print(neg_final.head(10))


if __name__ == "__main__":
    main()