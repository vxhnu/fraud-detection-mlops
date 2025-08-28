FROM python:3.10-slim

WORKDIR /app

# System deps for xgboost, shap; add build tools minimally
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ wget && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY .env.example ./.env.example

# Default to production-like serve
EXPOSE 8000
CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
