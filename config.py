"""
Central path configuration.

All paths are resolved relative to the directory that contains this file, so
the repository can be cloned anywhere (laptop or cluster) without editing
paths. Default output paths are repository-relative; scripts with an explicit
output-directory option may write elsewhere.
"""
from pathlib import Path

# Repository root: the folder containing this file.
PROJECT_ROOT = Path(__file__).resolve().parent

# Data (not version-controlled; rebuilt by scripts/01_build_document_dataset.py)
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Outputs. outputs/historical/ holds the result files of the original runs and
# none of the scripts write to it. Scripts write small result files to
# outputs/reports, outputs/tables, and outputs/figures (or to --output-dir where
# a script offers it); data, embeddings, and fitted models go to data/ and
# models/, which are not version-controlled.
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
HISTORICAL_OUTPUTS_DIR = OUTPUTS_DIR / "historical"
LOG_DIR = OUTPUTS_DIR / "logs"
TABLE_DIR = OUTPUTS_DIR / "tables"
FIG_DIR = OUTPUTS_DIR / "figures"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Trained models and embeddings (not version-controlled)
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODELS_DIR = MODELS_DIR / "baselines"
EMBEDDINGS_DIR = MODELS_DIR / "embeddings"
FINAL_MODELS_DIR = MODELS_DIR / "final_models"

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Outcome label
# ---------------------------------------------------------------------------
# label_5d is the source dataset's ClassLabel index for the sign of the
# buy-and-hold return over the [t-1, t+5] window around the filing date t
# (calendar days, adjusted for weekends and market holidays), with
# ClassLabel(names=["positive", "negative"]). The numerical encoding is used
# unchanged in all experiments:
#   0 = positive return
#   1 = zero or negative return
# Binary metrics that use scikit-learn's default pos_label=1 (precision, recall,
# F1) therefore refer to the zero-or-negative-return class. "Positive" and
# "negative" logistic-regression coefficients refer to the sign of the
# coefficient: a positive coefficient raises the predicted log-odds of label 1.
LABEL_COL = "label_5d"
LABEL_POSITIVE_RETURN = 0
LABEL_NONPOSITIVE_RETURN = 1
LABEL_NAMES = {
    LABEL_POSITIVE_RETURN: "positive return",
    LABEL_NONPOSITIVE_RETURN: "zero or negative return",
}

# The predefined train / validation / test splits of the source dataset are
# used unchanged; no random re-splitting is performed.
