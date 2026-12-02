"""
Supplementary evaluation of the historical large_lite results (no model fitting).

Reads the result files of the original runs in outputs/historical/ and the
executed FinBERT fine-tuning notebook, and recomputes class-specific and
class-balanced metrics from the saved test confusion matrices. Nothing is
retrained and no hyperparameters are reselected: the original selection used
validation binary F1 for label 1, and the historical values are reported
unchanged next to the supplementary ones.

The stratified random baseline saved only accuracy and F1 for label 1. Its
confusion matrix is reconstructed mathematically from those full-precision
values and the known test class counts (the script checks that the integer
solution is unique); its supplementary metrics are marked accordingly.

Label meaning: 0 = positive return, 1 = zero or negative return.

Outputs: outputs/tables/model_comparison_large_lite.csv
         outputs/tables/large_lite_dataset_statistics_labeled.csv
           (the historical dataset statistics with explicit column names)
Run    : python scripts/13_supplementary_metrics.py
"""
import ast
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import HISTORICAL_OUTPUTS_DIR, TABLE_DIR
from evaluation import metrics_from_confusion

HIST_REPORTS = HISTORICAL_OUTPUTS_DIR / "reports"
HIST_TABLES = HISTORICAL_OUTPUTS_DIR / "tables"
FINETUNE_NOTEBOOK = PROJECT_ROOT / "notebooks" / "finbert_finetuning_exploratory.ipynb"

TOL = 1e-12


def load_json(name):
    with open(HIST_REPORTS / name, encoding="utf-8") as f:
        return json.load(f)


def check_against_report(model, m, report):
    """Verify recomputed precision/recall/F1 against the saved classification_report."""
    if not report:
        return "no classification_report saved"
    pairs = [
        ("0", "precision", m["precision_label0_positive_return"]),
        ("0", "recall", m["recall_label0_positive_return"]),
        ("0", "f1-score", m["f1_label0_positive_return"]),
        ("1", "precision", m["precision_label1_nonpositive_return"]),
        ("1", "recall", m["recall_label1_nonpositive_return"]),
        ("1", "f1-score", m["f1_label1_nonpositive_return"]),
        ("macro avg", "f1-score", m["macro_f1"]),
        ("macro avg", "recall", m["balanced_accuracy"]),
    ]
    for cls, key, value in pairs:
        saved = report[cls][key]
        ours = 0.0 if value is None else value  # sklearn stores undefined precision as 0.0
        if abs(saved - ours) > TOL:
            raise AssertionError(f"{model}: {cls}/{key} saved {saved} vs recomputed {ours}")
    if abs(report["accuracy"] - m["accuracy"]) > TOL:
        raise AssertionError(f"{model}: accuracy mismatch")
    return "matches saved classification_report"


def keep_saved(row, saved_accuracy, saved_f1):
    """Check recomputed accuracy/F1 against the saved values, then report the saved values exactly."""
    assert abs(row["accuracy"] - saved_accuracy) < TOL, row["model"]
    assert abs(row["f1_label1_historical"] - saved_f1) < TOL, row["model"]
    row["accuracy"] = saved_accuracy
    row["f1_label1_historical"] = saved_f1


def reconstruct_confusion(accuracy, f1_label1, n_label0, n_label1):
    """
    Find every integer confusion matrix [[TN, FP], [FN, TP]] with the given true
    class counts whose accuracy and binary F1 (label 1) equal the saved
    full-precision values exactly. Exactly one solution is required.
    """
    n = n_label0 + n_label1
    solutions = []
    for tn in range(n_label0 + 1):
        fp = n_label0 - tn
        for tp in range(n_label1 + 1):
            fn = n_label1 - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if (tn + tp) / n == accuracy and f1 == f1_label1:
                solutions.append([[tn, fp], [fn, tp]])
    if len(solutions) != 1:
        raise ValueError(f"Expected a unique confusion matrix, found {len(solutions)}: {solutions}")
    return solutions[0]


def finetune_from_notebook():
    """Read the payload printed by the executed fine-tuning notebook."""
    nb = json.loads(FINETUNE_NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            text = out.get("data", {}).get("text/plain")
            if text and "test_doc_level" in "".join(text):
                return ast.literal_eval("".join(text))
    raise RuntimeError("Fine-tuning payload not found in notebook outputs")


def main():
    rows = []

    # Dataset statistics (historical) with explicit names
    with open(HIST_TABLES / "large_lite_dataset_statistics.csv", encoding="utf-8") as f:
        stats = list(csv.DictReader(f))
    labeled = [{
        "split": r["split"],
        "n_docs": int(r["n_docs"]),
        "n_label0_positive_return": int(r["n_label0_positive_return"]),
        "n_label1_nonpositive_return": int(r["n_label1_nonpositive_return"]),
        "share_label1_nonpositive_return": float(r["share_label1_nonpositive_return"]),
        "avg_sentences": float(r["avg_sentences"]),
        "avg_sections": float(r["avg_sections"]),
    } for r in stats]
    for r in labeled:
        assert r["n_label0_positive_return"] + r["n_label1_nonpositive_return"] == r["n_docs"]
    by_split = {r["split"]: r for r in labeled}

    def add(model, script, source, setting, val_acc, val_f1, cm, report=None, status=None, note=""):
        row = {
            "model": model, "script": script, "historical_source": source, "selected_setting": setting,
            "selection_criterion": "validation F1 for label 1 (historical)",
            "val_accuracy_historical": val_acc, "val_f1_label1_historical": val_f1,
        }
        if cm is not None:
            m = metrics_from_confusion(cm)
            check = check_against_report(model, m, report)
            row.update({k: m[k] for k in [
                "accuracy", "f1_label1_historical", "f1_label0_positive_return", "f1_label1_nonpositive_return",
                "macro_f1", "balanced_accuracy",
                "precision_label0_positive_return", "recall_label0_positive_return",
                "precision_label1_nonpositive_return", "recall_label1_nonpositive_return",
                "n_pred_label0", "n_pred_label1", "share_pred_label0", "share_pred_label1"]})
            (tn, fp), (fn, tp) = m["confusion_matrix"]
            row.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
            row["metric_status"] = status or f"supplementary metrics from saved test confusion matrix; {check}"
        else:
            row["metric_status"] = status
        row["note"] = note
        rows.append(row)
        return row

    # Majority class: from historical test label counts
    t = by_split["test"]
    n1, n0 = t["n_label1_nonpositive_return"], t["n_label0_positive_return"]
    v = by_split["validation"]
    v_share = v["n_label1_nonpositive_return"] / v["n_docs"]
    add("majority_class", "03_random_baseline.py", "historical tables/large_lite_dataset_statistics.csv (label counts)",
        "predict label 1 for every filing", v_share, 2 * v_share / (1 + v_share), [[0, n0], [0, n1]],
        status="derived from historical label counts (no model)", note="benchmark computed during this correction")
    rows[-1]["selection_criterion"] = "none"

    # Stratified random: the original run saved only accuracy and F1 (label 1).
    # The confusion matrix is reconstructed mathematically from those
    # full-precision values and the known test class counts (no rerun).
    d = load_json("random_baseline_large_lite.json")
    cm_rand = reconstruct_confusion(d["test_accuracy"], d["test_f1"], n0, n1)
    add("random_stratified", "03_random_baseline.py", "random_baseline_large_lite.json",
        f"share of label 1 in train = {d['p_positive']:.4f}", None, None, cm_rand,
        status="confusion matrix reconstructed mathematically from saved historical accuracy, F1 (label 1) "
               "and test class counts (unique integer solution); not an originally saved confusion matrix",
        note="no rerun")
    rows[-1]["selection_criterion"] = "none"
    rows[-1]["val_accuracy_historical"] = ""
    rows[-1]["val_f1_label1_historical"] = ""
    keep_saved(rows[-1], d["test_accuracy"], d["test_f1"])

    def std(model, script, fname, setting_fn, note=""):
        d = load_json(fname)
        v = d["best_validation_result"]; t = d["test_results"]
        r = add(model, script, fname, setting_fn(d, v), v["val_accuracy"], v["val_f1"], t["confusion_matrix"],
                t.get("classification_report"), note=note)
        keep_saved(r, t["test_accuracy"], t["test_f1"])

    std("tfidf_logistic", "04_tfidf_logistic.py", "tfidf_logistic_large_lite_results.json",
        lambda d, v: f"max_features={v['max_features']}, ngram_range={v['ngram_range']}, min_df={v['min_df']}, C={v['C']}")
    std("w2v_mean", "07_word2vec_logistic_mean.py --preset mean_v1", "word2vec_logistic_large_lite_mean_v1_results.json",
        lambda d, v: f"C={v['C']}")
    std("w2v_mean_e10_neg10_lr2e3", "07_word2vec_logistic_mean.py --preset mean_e10_neg10_lr2e3",
        "word2vec_logistic_large_lite_mean_e10_neg10_lr2e3_results.json", lambda d, v: f"C={v['C']}")
    std("w2v_mean_vs200_w10_e5_mc5", "07_word2vec_logistic_mean.py --preset mean_vs200_w10_e5_mc5",
        "word2vec_logistic_large_lite_mean_vs200_w10_e5_mc5_results.json", lambda d, v: f"C={v['C']}")
    std("w2v_sif", "08_word2vec_logistic_sif.py", "word2vec_logistic_large_lite_results.json",
        lambda d, v: f"C={v['C']}, sif_a={d['sif_a']}")
    std("w2v_mean_scaled", "10_word2vec_logistic_mean_scaled.py", "word2vec_logistic_large_lite_mean_scaled_v1_results.json",
        lambda d, v: f"C={v['C']}")
    std("w2v_tfidf_weighted_mean", "11_word2vec_logistic_tfidf_weighted.py",
        "word2vec_logistic_large_lite_tfidf_weighted_mean_v1_results.json", lambda d, v: f"C={v['C']}")
    std("finbert_embedding", "12_finbert_embedding_logistic.py", "finbert_embedding_logistic_large_lite_finbert_v1_results.json",
        lambda d, v: f"first {d['max_chunks_per_doc']} chunks of 512 tokens, C={v['C']}")

    # Threshold search (no classification_report saved; metrics from confusion matrix)
    d = load_json("word2vec_logistic_large_lite_sif_threshold_only_v1_results.json")
    b = d["best_validation"]
    r = add("w2v_sif_threshold", "09_word2vec_sif_threshold.py", "word2vec_logistic_large_lite_sif_threshold_only_v1_results.json",
            f"C=0.1, threshold={b['threshold']}", b["val_accuracy"], b["val_f1"], d["test_results"]["confusion_matrix"])
    rows[-1]["selection_criterion"] = "threshold chosen by validation F1 for label 1 (historical)"
    keep_saved(r, d["test_results"]["accuracy"], d["test_results"]["f1"])

    d = load_json("word2vec_logistic_large_lite_sif_tuning_v1_results.json")
    v = d["best_validation_result"]; t = d["test_results"]
    r = add("w2v_sif_tuning", "script not preserved", "word2vec_logistic_large_lite_sif_tuning_v1_results.json",
            f"C={v['C']}, class_weight={v['class_weight']}, threshold={v['threshold']}", v["val_accuracy"], v["val_f1"],
            t["confusion_matrix"], t.get("classification_report"),
            note="generating script not preserved; result file only")
    rows[-1]["selection_criterion"] = "C, class weight and threshold chosen by validation F1 for label 1 (historical)"
    keep_saved(r, t["test_accuracy"], t["test_f1"])

    ft = finetune_from_notebook()
    vt, tt = ft["validation_doc_level"], ft["test_doc_level"]
    r = add("finbert_finetuned", "notebooks/finbert_finetuning_exploratory.ipynb", "notebook cell output (executed run)",
            f"first {ft['max_chunks_per_doc']} chunks, {ft['num_train_epochs']} epochs, lr={ft['learning_rate']}",
            vt["accuracy"], vt["f1"], tt["confusion_matrix"], tt.get("classification_report"),
            note="exploratory; no hyperparameter search")
    rows[-1]["selection_criterion"] = "best epoch by validation F1 for label 1 (historical, chunk level)"
    keep_saved(r, tt["accuracy"], tt["f1"])

    rows.append({"model": "han", "script": "notebooks/han_exploratory.ipynb", "historical_source": "none",
                 "selection_criterion": "", "metric_status": "results not preserved; unavailable",
                 "note": "exploratory implementation only"})

    cols = ["model", "script", "historical_source", "selected_setting", "selection_criterion",
            "val_accuracy_historical", "val_f1_label1_historical",
            "accuracy", "f1_label1_historical", "f1_label0_positive_return", "f1_label1_nonpositive_return",
            "macro_f1", "balanced_accuracy",
            "precision_label0_positive_return", "recall_label0_positive_return",
            "precision_label1_nonpositive_return", "recall_label1_nonpositive_return",
            "n_pred_label0", "n_pred_label1", "share_pred_label0", "share_pred_label1",
            "tn", "fp", "fn", "tp", "metric_status", "note"]

    def cell(row, k):
        if k not in row:
            return "unavailable" if k in cols[7:25] else ""
        x = row[k]
        if x is None:
            return "undefined (no predictions)"
        return repr(x) if isinstance(x, float) else x

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / "model_comparison_large_lite.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: cell(row, k) for k in cols})
    print("Saved", out.relative_to(PROJECT_ROOT))

    out2 = TABLE_DIR / "large_lite_dataset_statistics_labeled.csv"
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(labeled[0]))
        w.writeheader()
        w.writerows(labeled)
    print("Saved", out2.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
