"""Every filesystem location the project uses, resolved from this file rather
than from the working directory."""

import os
from pathlib import Path

# QUICK=1: smoke-test mode. Scripts skip DistilBERT and shrink their samples,
# so the whole pipeline can be checked in minutes. Never use for results.
QUICK = os.environ.get("QUICK") == "1"

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
EXPLANATIONS_DIR = ROOT / "explanations"

# Datasets
RAID_URL = "https://dataset.raid-bench.xyz/train_none.csv"
RAID_RAW_CSV = DATA_DIR / "raw" / "raid_train_none.csv"   # gitignored, ~800 MB
DATASET_CSV = DATA_DIR / "dataset.csv"
TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"      # model selection is measured here
TEST_CSV = DATA_DIR / "test.csv"    # touched only for the final report

# Trained models
BASELINE_MODEL = MODELS_DIR / "classifier.joblib"
SVM_MODEL = MODELS_DIR / "svm.joblib"
XGBOOST_MODEL = MODELS_DIR / "xgboost.joblib"
CONTENT_MODEL = MODELS_DIR / "content.joblib"
DISTILBERT_DIR = MODELS_DIR / "distilbert"
SELECTED_JSON = MODELS_DIR / "selected.json"

# Measurements and analysis
DECISION_MATRIX = RESULTS_DIR / "decision_matrix.json"
LIME_VALIDATION = RESULTS_DIR / "lime_validation.json"
SIGNIFICANCE = RESULTS_DIR / "significance.json"
SURFACE_BASELINE = RESULTS_DIR / "surface_baseline.json"
LIME_GROUND_TRUTH = RESULTS_DIR / "lime_ground_truth.json"
LIME_TEST_EXPLANATIONS = RESULTS_DIR / "lime_test_explanations.json"  # reused by lime_ground_truth.py
REPEATED_SPLITS = RESULTS_DIR / "repeated_splits.json"
GENERALISATION = RESULTS_DIR / "generalisation.json"
SEED_SPREAD = RESULTS_DIR / "distilbert_seeds.json"

# Transient scratch space for the transformer trainer.
TRAINER_CACHE = ROOT / ".cache" / "trainer"


def ensure_dirs():
    """Create the output directories the scripts write into."""
    for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR,
                      EXPLANATIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
