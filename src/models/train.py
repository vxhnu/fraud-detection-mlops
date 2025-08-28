from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from joblib import dump

from src.config import (
    ARTIFACTS_DIR, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE,
    MLFLOW_TRACKING_URI, EXPERIMENT_NAME, MODEL_REGISTRY_NAME,
    MODEL_PATH, THRESHOLD_PATH, TARGET_MAX_FPR
)
from src.data.preprocess import load_raw, split_train_test, scale_features, build_training_pipeline, save_threshold

np.random.seed(RANDOM_STATE)
warnings.filterwarnings("ignore")

def recall_at_fpr(y_true, y_scores, target_fpr=0.01):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    # Eligible thresholds where fpr <= target
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        # default lowest threshold -> high FPR; return best recall overall as fallback
        best_idx = np.argmax(tpr)
        return tpr[best_idx], thresholds[best_idx]
    # among eligible, pick threshold with max recall (tpr)
    best = idx[np.argmax(tpr[idx])]
    return tpr[best], thresholds[best]

def train_and_log(model_name: str, estimator, X_train, y_train, X_val, y_val):
    with mlflow.start_run(run_name=model_name) as run:
        pipe = build_training_pipeline(estimator)
        pipe.fit(X_train, y_train)

        # Probabilities for positive class
        val_proba = pipe.predict_proba(X_val)[:, 1]
        roc_auc = roc_auc_score(y_val, val_proba)
        pr_auc = average_precision_score(y_val, val_proba)
        rec, th = recall_at_fpr(y_val, val_proba, TARGET_MAX_FPR)

        mlflow.log_params({
            "model_name": model_name,
            "target_max_fpr": TARGET_MAX_FPR
        })
        # Try to log estimator hyperparams
        if hasattr(estimator, "get_params"):
            mlflow.log_params({f"est__{k}": v for k, v in estimator.get_params().items()})

        mlflow.log_metrics({
            "val_roc_auc": roc_auc,
            "val_pr_auc": pr_auc,
            "val_recall_at_fpr": rec
        })

        # Log model
        mlflow.sklearn.log_model(pipe, artifact_path="model")

        run_id = run.info.run_id
        return {
            "run_id": run_id,
            "model_uri": f"runs:/{run_id}/model",
            "metrics": {"roc_auc": roc_auc, "pr_auc": pr_auc, "recall_at_fpr": rec},
            "threshold": float(th)
        }

def main():
    print(f"[train] Using MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Data
    df = load_raw()
    train_df, test_df = split_train_test(df)
    pre = scale_features(train_df, test_df)
    X_train, y_train = pre.X_train, pre.y_train
    X_test, y_test = pre.X_test, pre.y_test

    # Hold out a validation split from the train set for model selection
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # Use the first split as "val" for quickness
    tr_idx, val_idx = next(iter(skf.split(X_train, y_train)))
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    # Baseline: Logistic Regression with class_weight
    logreg = LogisticRegression(
        max_iter=200,
        class_weight="balanced",
        solver="liblinear",
        random_state=RANDOM_STATE,
    )

    # XGBoost (robust choice for tabular + imbalance)
    # scale_pos_weight roughly as (#neg/#pos)
    pos_rate = y_tr.mean()
    spw = (1 - pos_rate) / (pos_rate + 1e-9)
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=float(spw),
        tree_method="hist",
        n_jobs=4,
    )

    candidates = []
    for name, est in [("logreg", logreg), ("xgboost", xgb)]:
        print(f"[train] Training {name} ...")
        res = train_and_log(name, est, X_tr, y_tr, X_val, y_val)
        print(f"[train] {name} PR AUC={res['metrics']['pr_auc']:.4f}, "
              f"Recall@{TARGET_MAX_FPR*100:.0f}%FPR={res['metrics']['recall_at_fpr']:.4f}")
        candidates.append((name, res))

    # Pick best by PR AUC (suited for imbalanced detection tasks)
    best_name, best_res = sorted(candidates, key=lambda t: t[1]["metrics"]["pr_auc"], reverse=True)[0]
    print(f"[train] Best model: {best_name}")

    # Save chosen model artifact locally as well
    # (also helpful if model registry is unavailable)
    print("[train] Downloading best model artifact locally ...")
    local_model_dir = ARTIFACTS_DIR / "best_model_mlflow"
    local_model_dir.mkdir(parents=True, exist_ok=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=best_res["model_uri"],
        dst_path=str(local_model_dir)
    )
    # The sklearn pipeline is inside local_model_dir; but for serving we also export a single joblib
    from mlflow.sklearn import load_model
    pipe = load_model(best_res["model_uri"])
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    dump(pipe, MODEL_PATH)
    save_threshold(best_res["threshold"])
    print(f"[train] Saved pipeline: {MODEL_PATH}")
    print(f"[train] Saved threshold: {THRESHOLD_PATH}")

    # Try to use Model Registry if backend supports it (server with DB)
    try:
        client = MlflowClient()
        # Ensure registered model exists
        try:
            client.get_registered_model(MODEL_REGISTRY_NAME)
        except Exception:
            client.create_registered_model(MODEL_REGISTRY_NAME)

        mv = mlflow.register_model(best_res["model_uri"], MODEL_REGISTRY_NAME)
        print(f"[train] Registered as {MODEL_REGISTRY_NAME}, version {mv.version}")

        # Transition to Staging (manual promote to Production or let Prefect handle)
        client.transition_model_version_stage(
            name=MODEL_REGISTRY_NAME,
            version=mv.version,
            stage="Staging",
            archive_existing_versions=False
        )

        # Store threshold as a model version tag (so server-side clients can read it)
        client.set_model_version_tag(
            name=MODEL_REGISTRY_NAME,
            version=mv.version,
            key="operating_threshold",
            value=str(best_res["threshold"])
        )

    except Exception as e:
        print("[train] Model registry not available or failed. "
              "Model still exported locally to artifacts/.")
        print(f"[train] Registry error detail: {e}")

if __name__ == "__main__":
    main()
