import json
from pathlib import Path
from typing import Tuple, Optional

import mlflow
from mlflow.tracking import MlflowClient
from joblib import load

from src.config import MODEL_PATH, THRESHOLD_PATH, MODEL_REGISTRY_NAME
from src.models.registry import get_model_version_threshold

def load_model_and_threshold(mlflow_uri: Optional[str] = None, prefer_registry: bool = True) -> Tuple[object, float, str]:
    """
    Try to load from MLflow Model Registry (Production). If not available, fallback to local artifacts/.
    Returns (pipeline, threshold, source)
    """
    # Fallback threshold
    local_threshold = 0.5
    try:
        if prefer_registry and mlflow_uri:
            mlflow.set_tracking_uri(mlflow_uri)
            # Try registry first
            model_uri = f"models:/{MODEL_REGISTRY_NAME}/Production"
            pipe = mlflow.sklearn.load_model(model_uri)
            th = get_model_version_threshold(MODEL_REGISTRY_NAME, stage="Production")
            if th is None:
                # Try local threshold file if exists
                if Path(THRESHOLD_PATH).exists():
                    th = float(json.loads(Path(THRESHOLD_PATH).read_text())["threshold"])
                else:
                    th = local_threshold
            return pipe, float(th), f"registry:{model_uri}"
    except Exception as e:
        # Registry unavailable; fall through to local
        pass

    # Local fallback
    pipe = load(MODEL_PATH)
    th = local_threshold
    if Path(THRESHOLD_PATH).exists():
        th = float(json.loads(Path(THRESHOLD_PATH).read_text())["threshold"])
    return pipe, float(th), f"local:{MODEL_PATH}"
