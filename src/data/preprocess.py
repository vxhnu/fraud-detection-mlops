from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from src.config import (
    RAW_DIR, PROCESSED_DIR, FEATURE_COLUMNS, TARGET_COLUMN,
    RANDOM_STATE, THRESHOLD_PATH
)

@dataclass
class PreprocessedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: RobustScaler

def load_raw() -> pd.DataFrame:
    csv_path = RAW_DIR / "creditcard.csv"
    df = pd.read_csv(csv_path)
    # Basic sanity
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    if not expected.issubset(set(df.columns)):
        missing = expected - set(df.columns)
        raise ValueError(f"Missing expected columns: {missing}")
    return df

def split_train_test(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Time-based approximate split (first 80% as train), but keep stratification
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    cutoff = int(0.8 * len(df_sorted))
    train_df, test_df = df_sorted.iloc[:cutoff], df_sorted.iloc[cutoff:]
    return train_df, test_df

def scale_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> PreprocessedData:
    scaler = RobustScaler()
    # Only scale numerical (all are numeric), but robust scaling helps Amount/Time
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS])
    X_test = scaler.transform(test_df[FEATURE_COLUMNS])

    y_train = train_df[TARGET_COLUMN].astype(int).values
    y_test = test_df[TARGET_COLUMN].astype(int).values
    return PreprocessedData(X_train, X_test, y_train, y_test, scaler)

def build_training_pipeline(estimator) -> Pipeline:
    # Oversample only in training folds; handled via imblearn.Pipeline
    return Pipeline(steps=[
        ("smote", SMOTE(random_state=RANDOM_STATE, sampling_strategy="auto")),
        ("clf", estimator)
    ])

def save_threshold(th: float):
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": th}, f)

def load_threshold(default: float = 0.5) -> float:
    try:
        with open(THRESHOLD_PATH, "r") as f:
            return float(json.load(f)["threshold"])
    except Exception:
        return default
