"""
Prefect 2.x flow for scheduled retraining and automatic promotion if improved.

To run once locally:
  python src/pipelines/retrain_prefect.py

For scheduling, create a deployment (example):
  prefect deployment build src/pipelines/retrain_prefect.py:retrain_flow -n weekly-retrain
  prefect deployment apply retrain_flow-deployment.yaml
  prefect agent start

Env needed when using MLflow server + registry:
  MLFLOW_TRACKING_URI=http://localhost:5000
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, roc_auc_score

from prefect import flow, task, get_run_logger

from src.config import (
    RAW_DIR, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE,
    MODEL_REGISTRY_NAME, TARGET_MAX_FPR
)
from src.data.preprocess import split_train_test, scale_features
from src.models.train import recall_at_fpr

@dataclass
class TrainResult:
    model_uri: str
    pr_auc: float
    threshold: float
    run_id: str

@task
def load_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "creditcard.csv")
    return df

@task
def train_candidate(name: str, X, y) -> TrainResult:
    mlflow.set_experiment("fraud-detection-retrain")
    with mlflow.start_run(run_name=f"retrain-{name}") as run:
        if name == "logreg":
            est = LogisticRegression(max_iter=200, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)
        else:
            pos_rate = y.mean()
            spw = (1 - pos_rate) / (pos_rate + 1e-9)
            est = XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                random_state=RANDOM_STATE, objective="binary:logistic",
                eval_metric="aucpr", scale_pos_weight=float(spw), tree_method="hist", n_jobs=4
            )
        pipe = Pipeline([("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", est)])
        pipe.fit(X, y)
        proba = pipe.predict_proba(X)[:, 1]
        pr_auc = average_precision_score(y, proba)
        rec, th = recall_at_fpr(y, proba, TARGET_MAX_FPR)
        mlflow.log_metrics({"train_pr_auc": pr_auc, "train_recall_at_fpr": rec})
        mlflow.sklearn.log_model(pipe, artifact_path="model")
        return TrainResult(model_uri=f"runs:/{run.info.run_id}/model", pr_auc=pr_auc, threshold=float(th), run_id=run.info.run_id)

@task
def compare_and_promote(cand: TrainResult, registry_name: str) -> Dict:
    log = get_run_logger()
    client = MlflowClient()

    # Get current Production model PR AUC if tagged
    current_pr_auc = None
    try:
        mv = client.get_latest_versions(registry_name, stages=["Production"])
        if mv:
            current_pr_auc = float(mv[0].tags.get("val_pr_auc", "nan"))
    except Exception:
        pass

    improved = (current_pr_auc is None) or (cand.pr_auc > current_pr_auc)
    if improved:
        mv = mlflow.register_model(cand.model_uri, registry_name)
        client.transition_model_version_stage(registry_name, mv.version, stage="Production", archive_existing_versions=True)
        client.set_model_version_tag(registry_name, mv.version, "operating_threshold", str(cand.threshold))
        client.set_model_version_tag(registry_name, mv.version, "val_pr_auc", str(cand.pr_auc))
        log.info(f"Promoted version {mv.version} to Production with PR AUC {cand.pr_auc:.4f}")
        return {"promoted": True, "version": mv.version, "pr_auc": cand.pr_auc}
    else:
        log.info("Candidate not better than current Production; no promotion.")
        return {"promoted": False, "version": None, "pr_auc": cand.pr_auc}

@flow(name="fraud-retrain-flow")
def retrain_flow():
    df = load_data()
    train_df, test_df = split_train_test(df)
    pre = scale_features(train_df, test_df)
    X_train, y_train = pre.X_train, pre.y_train

    res1 = train_candidate.with_options(name="logreg")(name="logreg", X=X_train, y=y_train)
    res2 = train_candidate.with_options(name="xgboost")(name="xgboost", X=X_train, y=y_train)

    best = res1 if res1.pr_auc >= res2.pr_auc else res2
    compare_and_promote(best, MODEL_REGISTRY_NAME)

if __name__ == "__main__":
    retrain_flow()
