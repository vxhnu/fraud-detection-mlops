import logging
from pathlib import Path
from src.config import LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOGS_DIR / "api_metrics.log"

logger = logging.getLogger("fraud_api")
logger.setLevel(logging.INFO)
fh = logging.FileHandler(LOG_PATH)
fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
fh.setFormatter(fmt)
logger.addHandler(fh)
