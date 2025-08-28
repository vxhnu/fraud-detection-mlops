from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, RocCurveDisplay
)
from joblib import load
import matplotlib.pyplot as plt

from src.config import ARTIFACTS_DIR, MODEL_PATH, THRESHOLD_PATH, TARGET_MAX_FPR
from src.data.preprocess import load_raw, split_train_test, scale_features, load_threshold

def main():
    df = load_raw()
    train_df, test_df = split_train_test(df)
    pre = scale_features(train_df, test_df)

    pipe = load(MODEL_PATH)
    proba = pipe.predict_proba(pre.X_test)[:, 1]
    preds = (proba >= load_threshold()).astype(int)

    roc_auc = roc_auc_score(pre.y_test, proba)
    pr_auc = average_precision_score(pre.y_test, proba)

    precision, recall, thresh = precision_recall_curve(pre.y_test, proba)
    eval_report = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "n_test": int(len(pre.y_test))
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "eval.json", "w") as f:
        json.dump(eval_report, f, indent=2)
    print("[evaluate] ", eval_report)

    # Save PR curve
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "pr_curve.png", dpi=150)

if __name__ == "__main__":
    main()
