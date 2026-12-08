"""
scripts/benchmark_api.py
========================
Measures end-to-end p50 / p95 / p99 inference latency and throughput (RPS)
across the FastAPI prediction endpoints.

Usage:
    python scripts/benchmark_api.py --n 150
"""
from __future__ import annotations

import argparse
import time

from fastapi.testclient import TestClient
import numpy as np

from src.api import app


def benchmark_endpoint(client: TestClient, method: str, path: str, payload: dict | None, n: int) -> dict:
    # Warm-up (loads cached artifacts once)
    if method == "POST":
        r = client.post(path, json=payload)
    else:
        r = client.get(path)
    assert r.status_code == 200, f"Warmup failed on {path}: {r.text}"

    latencies_ms = []
    t_start = time.perf_counter()
    for _ in range(n):
        t0 = time.perf_counter()
        resp = client.post(path, json=payload) if method == "POST" else client.get(path)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert resp.status_code == 200
    total_s = time.perf_counter() - t_start

    arr = np.array(latencies_ms)
    return {
        "endpoint": path,
        "n": n,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "rps": float(n / total_s),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark IPL Analytics FastAPI latency.")
    parser.add_argument("--n", type=int, default=120, help="Number of requests per endpoint.")
    args = parser.parse_args()

    client = TestClient(app)
    suite = [
        (
            "POST",
            "/v1/predict/live",
            {
                "chasing_team": "Mumbai Indians",
                "bowling_team": "Chennai Super Kings",
                "venue": "Wankhede Stadium",
                "target": 185,
                "current_score": 132,
                "wickets_lost": 3,
                "legal_balls_done": 84,
                "include_drivers": False,
            },
            "Live Win-Prob (predict only)",
        ),
        (
            "POST",
            "/v1/predict/live",
            {
                "chasing_team": "Mumbai Indians",
                "bowling_team": "Chennai Super Kings",
                "venue": "Wankhede Stadium",
                "target": 185,
                "current_score": 132,
                "wickets_lost": 3,
                "legal_balls_done": 84,
                "include_drivers": True,
            },
            "Live Win-Prob + Exact Shapley Drivers",
        ),
        (
            "POST",
            "/v1/predict/first-innings",
            {
                "batting_team": "Royal Challengers Bengaluru",
                "bowling_team": "Kolkata Knight Riders",
                "venue": "M Chinnaswamy Stadium",
                "current_score": 112,
                "wickets_lost": 2,
                "legal_balls_done": 72,
            },
            "1st-Innings Live Projection",
        ),
        (
            "POST",
            "/v1/predict/prematch",
            {
                "batting_team": "Mumbai Indians",
                "bowling_team": "Chennai Super Kings",
                "venue": "Wankhede Stadium",
            },
            "Pre-Match Forecast",
        ),
    ]

    print(f"\nBenchmarking FastAPI endpoints (n={args.n} sequential requests each):\n")
    print(f"{'Workload':<40s} | {'p50 (ms)':>8s} | {'p95 (ms)':>8s} | {'p99 (ms)':>8s} | {'RPS':>7s}")
    print("-" * 82)
    for method, path, payload, label in suite:
        res = benchmark_endpoint(client, method, path, payload, args.n)
        print(
            f"{label:<40s} | {res['p50_ms']:>8.2f} | {res['p95_ms']:>8.2f} | "
            f"{res['p99_ms']:>8.2f} | {res['rps']:>7.1f}"
        )


if __name__ == "__main__":
    main()
