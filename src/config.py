from pathlib import Path
import os

# Directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, REPORTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", str(PROJECT_ROOT / "mlruns"))
MODEL_REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "FraudDetection")
EXPERIMENT_NAME = "fraud-detection"

# Reproducibility
RANDOM_STATE = 42

# Feature order: dataset columns minus target
FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)
TARGET_COLUMN = "Class"

# Operating point target
TARGET_MAX_FPR = 0.01  # 1%

# Saved artifacts
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.json"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"  # if needed externally
