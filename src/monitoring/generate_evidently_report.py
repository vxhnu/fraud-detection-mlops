"""
Builds an Evidently report with dataset drift + classification performance.
Splits the Kaggle dataset by time into reference(earlier 60%) vs current(later 40%),
uses the trained model to compute predictions on current, and writes HTML report.
"""

from pathlib import Path

import pandas as pd
import numpy as np
from joblib import load

from evidently.report import Report
from evidently.metrics import DatasetDriftMetric, ColumnDriftMetric, ClassificationPerformanceMetrics
from evidently import ColumnMapping

from src.config import RAW_DIR, REPORTS_DIR, FEATURE_COLUMNS, TARGET_COLUMN, MODEL_PATH

def main():
    csv = RAW_DIR / "creditcard.csv"
    if not csv.exists():
        raise SystemExit("Missing data/raw/creditcard.csv. Run download_data.py first.")

    df = pd.read_csv(csv)
    df = df.sort_values("Time").reset_index(drop=True)
    cut = int(0.6 * len(df))
    ref = df.iloc[:cut].copy()
    cur = df.iloc[cut:].copy()

    # Load model and predict on current
    pipe = load(MODEL_PATH)
    cur_proba = pipe.predict_proba(cur[FEATURE_COLUMNS])[:, 1]
    cur_pred = (cur_proba >= 0.5).astype(int)  # report-level threshold (independent of app's operating point)
    cur = cur.copy()
    cur["prediction"] = cur_pred
    cur["prediction_proba"] = cur_proba

    mapping = ColumnMapping(
        target=TARGET_COLUMN,
        prediction="prediction",
        numerical_features=FEATURE_COLUMNS,
        categorical_features=[]
    )

    report = Report(metrics=[
        DatasetDriftMetric(),          # overall dataset drift across features
        ColumnDriftMetric(column_name="Amount"),
        ColumnDriftMetric(column_name="Time"),
        ClassificationPerformanceMetrics()
    ])
    report.run(reference_data=ref, current_data=cur, column_mapping=mapping)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "evidently_report.html"
    report.save_html(str(out))
    print(f"[monitoring] Saved Evidently report: {out}")

if __name__ == "__main__":
    main()
