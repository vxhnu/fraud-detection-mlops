"""
Computes a SHAP summary for the fitted pipeline's classifier (if supported).
Saves to artifacts/shap_summary.png
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import shap
from joblib import load

from src.config import ARTIFACTS_DIR, RAW_DIR, FEATURE_COLUMNS

warnings.filterwarnings("ignore")

def main():
    pipe = load(ARTIFACTS_DIR / "model.joblib")
    # Extract underlying estimator
    clf = pipe.named_steps["clf"]

    # Get some background data
    df = pd.read_csv(RAW_DIR / "creditcard.csv")
    X = pipe.named_steps["smote"].fit_resample(
        pipe[:-1].transform(df[FEATURE_COLUMNS]), df["Class"]
    )[0]  # transformed + resampled features (only X)
    background = shap.sample(X, 1000, random_state=42)

    explainer = shap.Explainer(clf, background)
    shap_values = explainer(background)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS_DIR / "shap_summary.png"
    shap.plots.beeswarm(shap_values, show=False, max_display=15)
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"[explain] Saved SHAP summary to {out}")

if __name__ == "__main__":
    main()
