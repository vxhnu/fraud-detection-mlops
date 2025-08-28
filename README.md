# Fraud Detection System (End-to-End, Production-Style)

An end-to-end **credit card fraud detection** project using the public **Kaggle Credit Card Fraud** dataset.  
Covers ingestion, preprocessing, model training (LogReg + XGBoost), MLflow experiment tracking & (optional) Model Registry, serving via FastAPI, monitoring with Evidently & Prometheus metrics, CI with GitHub Actions, Docker containers, and scheduled retraining with Prefect.

> Python 3.10, tested on Windows (CMD/PowerShell) + VS Code and Linux.

---

## 0) Quickstart (one command each)

```bash
# 0.1) Create and activate venv
python -m venv .venv && .\.venv\Scripts\activate         # Windows
# source .venv/bin/activate                               # Linux/Mac

# 0.2) Install deps
pip install -r requirements.txt

# 0.3) Set Kaggle credentials (one-time)
# Put kaggle.json in %USERPROFILE%\.kaggle\kaggle.json (Windows)
# or ~/.kaggle/kaggle.json (Linux/Mac). See notes below.

# 0.4) Download data
python src/data/download_data.py

# 0.5) Train models + log to MLflow, export best model + threshold
python src/models/train.py

# 0.6) Evaluate on holdout test and save metrics/artifacts
python src/models/evaluate.py

# 0.7) Start MLflow UI (local store)
mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5001

# 0.8) Run API locally
uvicorn src.serve.app:app --reload --host 0.0.0.0 --port 8000

# 0.9) Generate Evidently report
python src/monitoring/generate_evidently_report.py

# 0.10) Prefect retraining (manual run)
python src/pipelines/retrain_prefect.py
