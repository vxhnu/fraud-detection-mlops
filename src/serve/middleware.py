import time
from typing import Callable
from fastapi import Request, Response
from prometheus_client import Counter, Histogram

# Prometheus metrics
REQUEST_COUNT = Counter("fd_requests_total", "Total API requests", ["method", "endpoint", "http_status"])
REQUEST_LATENCY = Histogram("fd_request_latency_seconds", "Latency of API requests", ["endpoint"])

async def metrics_middleware(request: Request, call_next: Callable) -> Response:
    start = time.perf_counter()
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - start
        endpoint = request.url.path
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)
        REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, http_status=str(response.status_code)).inc()
