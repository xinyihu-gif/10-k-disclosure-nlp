"""
Draw test-set confusion matrices with explicit class labels.

The numbers are read from the saved results of the original runs (no model is
run): the TF-IDF and Word2Vec mean-pooling result files and the executed FinBERT
fine-tuning notebook. The original Word2Vec and fine-tuning figures are kept
unchanged in outputs/historical/figures/.

Label meaning: 0 = positive return, 1 = zero or negative return.

Outputs: outputs/figures/confusion_matrix_tfidf.png
         outputs/figures/confusion_matrix_word2vec_mean.png
         outputs/figures/confusion_matrix_finbert_finetuned.png
Run    : python scripts/14_plot_confusion_matrices.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FIG_DIR, HISTORICAL_OUTPUTS_DIR, LABEL_NAMES

# reuse the notebook reader from 13_supplementary_metrics.py
_spec = importlib.util.spec_from_file_location("supp", Path(__file__).with_name("13_supplementary_metrics.py"))
_supp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_supp)


def plot(cm, title, out_path):
    cm = np.asarray(cm)
    labels = [f"{LABEL_NAMES[0]}\n(label 0)", f"{LABEL_NAMES[1]}\n(label 1)"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path.relative_to(PROJECT_ROOT))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORICAL_OUTPUTS_DIR / "reports" / "tfidf_logistic_large_lite_results.json", encoding="utf-8") as f:
        tfidf_cm = json.load(f)["test_results"]["confusion_matrix"]
    with open(HISTORICAL_OUTPUTS_DIR / "reports" / "word2vec_logistic_large_lite_mean_v1_results.json", encoding="utf-8") as f:
        w2v_cm = json.load(f)["test_results"]["confusion_matrix"]
    ft_cm = _supp.finetune_from_notebook()["test_doc_level"]["confusion_matrix"]

    plot(tfidf_cm, "TF-IDF + logistic regression\n(test set, n = 1,819)",
         FIG_DIR / "confusion_matrix_tfidf.png")
    plot(w2v_cm, "Word2Vec mean + logistic regression\n(test set, n = 1,819)",
         FIG_DIR / "confusion_matrix_word2vec_mean.png")
    plot(ft_cm, "FinBERT fine-tuned (exploratory)\n(test set, n = 1,819)",
         FIG_DIR / "confusion_matrix_finbert_finetuned.png")


if __name__ == "__main__":
    main()
