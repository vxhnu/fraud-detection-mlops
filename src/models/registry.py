"""
Helper utilities to read threshold from MLflow Model Registry if present.
"""

from typing import Optional
import mlflow
from mlflow.tracking import MlflowClient

def get_model_version_threshold(name: str, stage: str = "Production") -> Optional[float]:
    try:
        client = MlflowClient()
        mv = client.get_latest_versions(name, stages=[stage])
        if not mv:
            return None
        ver = mv[0]
        th = ver.tags.get("operating_threshold")
        return float(th) if th is not None else None
    except Exception:
        return None
