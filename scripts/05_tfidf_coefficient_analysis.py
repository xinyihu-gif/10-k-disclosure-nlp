"""
Coefficient-based lexical analysis of the fitted TF-IDF + logistic regression model.

Uses only the fitted model's coefficients; no text is re-read and nothing is
refitted. Two steps:

1. Export: load the pipeline saved by 04_tfidf_logistic.py and write every
   feature with its coefficient (unfiltered; 50,000 features in the original
   run). Skipped when --coefficients points to an existing export.
2. Analysis, from the exported table:
   A. the 20 features with the largest absolute coefficients, in their original
      order (dates, company names, and counterintuitive terms included);
   B. a small set of financial and economic features chosen for illustration
      (SELECTED_FEATURES below) and a set of accounting and financial-reporting
      terms (ACCOUNTING_TERMS); these are not the top-ranked features;
   C. a descriptive diagnostic: share of features containing a digit among the
      top 100 and top 200 features by absolute coefficient.

Label meaning: 0 = positive return, 1 = zero or negative return.
  coefficient > 0  raises the predicted log-odds of label 1 (zero or negative
                   return), holding the other features fixed;
  coefficient < 0  favours label 0 (positive return);
  coefficient = 0  no directional contribution.
Coefficients describe associations in the fitted predictive model, not causal
effects of words on returns.

Ranks (ordinal, 1 = first, no shared ranks):
  signed_coefficient_rank   coefficient descending; ties by feature name
  absolute_coefficient_rank |coefficient| descending; ties by coefficient
                            descending, then feature name
  rank_within_direction     rank among features with the same sign
                            (1 = strongest in that direction)

Inputs : models/baselines/tfidf_logistic_large_lite.joblib (default), or
         --model PATH, or --model-zip ZIP (reads the model member in memory)
Outputs (default --output-dir = outputs/):
  tables/tfidf_large_lite_full_feature_coefficients.csv
  tables/lexical_top20_absolute_coefficients.csv
  tables/lexical_selected_financial_features.csv
  tables/lexical_accounting_reporting_terms.csv
  tables/lexical_digit_share_diagnostic.csv
  figures/lexical_top20_absolute_coefficients.png
  figures/lexical_selected_financial_features.png

Run    : python scripts/05_tfidf_coefficient_analysis.py
         python scripts/05_tfidf_coefficient_analysis.py \
             --coefficients outputs/tables/tfidf_large_lite_full_feature_coefficients.csv
"""
import argparse
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import BASELINE_MODELS_DIR, OUTPUTS_DIR

MODEL_FILE = "tfidf_logistic_large_lite.joblib"
MODEL_ZIP_MEMBER = "models/baselines/" + MODEL_FILE
FULL_TABLE = "tfidf_large_lite_full_feature_coefficients.csv"

# Chosen by the author to illustrate financial and economic vocabulary in the
# fitted model. Directions are read from the coefficient table, not assumed.
SELECTED_FEATURES = [
    "dividends", "earnings", "contracts", "credit facility", "repurchase", "revenue",
    "net loss", "decrease", "going concern", "loss", "risks", "operating expenses",
]
ACCOUNTING_TERMS = ["noncontrolling", "lease", "investment securities", "asc topic", "gaap"]

DIR_POS = "positive return"
DIR_NONPOS = "non-positive return"
COLORS = {DIR_POS: "#2b6cb0", DIR_NONPOS: "#c05621"}


# ---------------------------------------------------------------------------
# Step 1: export
# ---------------------------------------------------------------------------
def direction(c: float) -> str:
    if c > 0:
        return DIR_NONPOS
    if c < 0:
        return DIR_POS
    return "neutral"


def load_model(model_path, model_zip):
    import joblib
    if model_zip:
        with zipfile.ZipFile(model_zip) as zf:  # read-only, single member, in memory
            return joblib.load(io.BytesIO(zf.read(MODEL_ZIP_MEMBER)))
    return joblib.load(model_path)


def export_coefficients(model, out_path: Path):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    features = tfidf.get_feature_names_out()
    coefs = clf.coef_[0].astype(np.float64)

    assert list(clf.classes_) == [0, 1], clf.classes_
    assert clf.coef_.shape == (1, len(features))
    vocab = tfidf.vocabulary_
    assert all(vocab[f] == i for i, f in enumerate(features)), "feature order does not match vocabulary_"
    params = tfidf.get_params()
    print("Vectorizer:", {k: params[k] for k in ["ngram_range", "max_features", "min_df", "stop_words", "lowercase"]})
    print("Classifier: C =", clf.C, "| classes_ =", list(clf.classes_))

    n = len(features)
    names = np.array(features, dtype=object)
    signed_order = sorted(range(n), key=lambda i: (-coefs[i], names[i]))
    abs_order = sorted(range(n), key=lambda i: (-abs(coefs[i]), -coefs[i], names[i]))
    signed_rank = np.empty(n, dtype=np.int64); signed_rank[signed_order] = np.arange(1, n + 1)
    abs_rank = np.empty(n, dtype=np.int64); abs_rank[abs_order] = np.arange(1, n + 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature", "coefficient", "absolute_coefficient", "prediction_direction",
                    "signed_coefficient_rank", "absolute_coefficient_rank", "ngram_type"])
        for i in signed_order:
            c = float(coefs[i])
            w.writerow([names[i], repr(c), repr(abs(c)), direction(c), int(signed_rank[i]), int(abs_rank[i]),
                        "bigram" if " " in names[i] else "unigram"])

    back = read_table(out_path)
    assert len(back) == n and all(back[names[i]]["coefficient"] == coefs[i] for i in range(n)), "round-trip failed"
    print(f"Exported {n:,} features to {out_path} ({out_path.stat().st_size:,} bytes); round-trip exact")


# ---------------------------------------------------------------------------
# Step 2: analysis
# ---------------------------------------------------------------------------
def read_table(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = {}
        for r in csv.DictReader(f):
            r["coefficient"] = float(r["coefficient"])
            r["absolute_coefficient"] = float(r["absolute_coefficient"])
            r["signed_coefficient_rank"] = int(r["signed_coefficient_rank"])
            r["absolute_coefficient_rank"] = int(r["absolute_coefficient_rank"])
            rows[r["feature"]] = r
    return rows


def add_within_direction_rank(rows):
    n = len(rows)
    for r in rows.values():
        if r["coefficient"] > 0:
            r["rank_within_direction"] = r["signed_coefficient_rank"]
        elif r["coefficient"] < 0:
            r["rank_within_direction"] = n + 1 - r["signed_coefficient_rank"]
        else:
            r["rank_within_direction"] = ""


def write_csv(path: Path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in cols})
    print("Saved", path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def bar_chart(rows, title, subtitle, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = list(rows)[::-1]  # first row at the top
    labels = [r["feature"] for r in rows]
    values = [r["coefficient"] for r in rows]
    colors = [COLORS.get(r["prediction_direction"], "grey") for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(rows) + 1.6))
    ax.barh(range(len(rows)), values, color=colors)
    ax.set_yticks(range(len(rows)), labels)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Logistic regression coefficient (TF-IDF feature)")
    ax.set_title(title + ("\n" + subtitle if subtitle else ""), fontsize=11)
    ax.legend(handles=[Patch(color=COLORS[DIR_POS], label="favours positive return (label 0)"),
                       Patch(color=COLORS[DIR_NONPOS], label="favours zero or negative return (label 1)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.08 - 2.4 / (0.32 * len(rows) + 1.6) * 0.1),
              ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path.relative_to(PROJECT_ROOT) if out_path.is_relative_to(PROJECT_ROOT) else out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=BASELINE_MODELS_DIR / MODEL_FILE,
                        help="fitted pipeline saved by 04_tfidf_logistic.py")
    parser.add_argument("--model-zip", type=Path, default=None,
                        help=f"zip archive containing {MODEL_ZIP_MEMBER} (read in memory)")
    parser.add_argument("--coefficients", type=Path, default=None,
                        help="existing full coefficient table; if given, the model is not loaded")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR,
                        help="directory receiving tables/ and figures/ (default: outputs/)")
    args = parser.parse_args()

    tables = args.output_dir / "tables"
    figures = args.output_dir / "figures"

    if args.coefficients:
        full_path = args.coefficients
        print("Using existing coefficient table:", full_path)
    else:
        full_path = tables / FULL_TABLE
        export_coefficients(load_model(args.model, args.model_zip), full_path)

    rows = read_table(full_path)
    add_within_direction_rank(rows)
    by_abs = sorted(rows.values(), key=lambda r: r["absolute_coefficient_rank"])
    cols = ["feature", "ngram_type", "coefficient", "prediction_direction",
            "absolute_coefficient_rank", "rank_within_direction", "signed_coefficient_rank"]

    # A. objective ranking
    top20 = by_abs[:20]
    write_csv(tables / "lexical_top20_absolute_coefficients.csv", top20, cols)
    bar_chart(top20, "Top 20 TF-IDF Features by Absolute Coefficient",
              "all features in original order, including dates and company names",
              figures / "lexical_top20_absolute_coefficients.png")

    # B. selected illustrative features + accounting terms
    # A refitted model may not contain every listed feature; report and continue.
    missing = [f for f in SELECTED_FEATURES + ACCOUNTING_TERMS if f not in rows]
    if missing:
        print(f"WARNING: not in the fitted vocabulary, skipped: {', '.join(missing)}")
    selected = sorted((rows[f] for f in SELECTED_FEATURES if f in rows), key=lambda r: r["coefficient"])
    if selected:
        write_csv(tables / "lexical_selected_financial_features.csv", selected, cols)
        bar_chart(selected, "Selected Financial and Economic Textual Features",
                  "illustrative selection; not the model's top-ranked features",
                  figures / "lexical_selected_financial_features.png")
    else:
        print("WARNING: none of the selected features is available; table and figure not written")
    accounting = [rows[f] for f in ACCOUNTING_TERMS if f in rows]
    if accounting:
        write_csv(tables / "lexical_accounting_reporting_terms.csv", accounting, cols)

    # C. digit-share diagnostic
    diag = []
    for k in (20, 100, 200):
        top = by_abs[:k]
        n_digit = sum(bool(re.search(r"\d", r["feature"])) for r in top)
        diag.append({"top_k_by_absolute_coefficient": k, "n_features_with_digit": n_digit,
                     "share_features_with_digit": n_digit / k})
    write_csv(tables / "lexical_digit_share_diagnostic.csv", diag,
              ["top_k_by_absolute_coefficient", "n_features_with_digit", "share_features_with_digit"])

    n = len(rows)
    n_pos = sum(r["coefficient"] > 0 for r in rows.values())
    n_neg = sum(r["coefficient"] < 0 for r in rows.values())
    n_bi = sum(r["ngram_type"] == "bigram" for r in rows.values())
    print(f"\nFeatures: {n:,} | unigrams {n - n_bi:,} | bigrams {n_bi:,} | "
          f"coef > 0: {n_pos:,} | coef < 0: {n_neg:,} | coef = 0: {n - n_pos - n_neg:,}")
    for d in diag:
        print(f"Top {d['top_k_by_absolute_coefficient']}: {d['n_features_with_digit']} features contain a digit "
              f"({d['share_features_with_digit']:.0%})")


if __name__ == "__main__":
    main()
