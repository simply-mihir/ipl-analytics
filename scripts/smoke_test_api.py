"""Smoke-test a deployed IPL API (default: the public Hugging Face Space).

Exits non-zero if the service is down or returns implausible output, so a scheduled
GitHub Action fails (and emails the owner) before a visitor finds a broken demo.
Free Spaces sleep when idle, so the first request retries while the container wakes up.

    python scripts/smoke_test_api.py
    python scripts/smoke_test_api.py --base-url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "https://simply-mihir-ipl-analytics-api.hf.space"

LIVE_PAYLOAD = {
    "chasing_team": "Mumbai Indians",
    "bowling_team": "Chennai Super Kings",
    "venue": "Wankhede Stadium",
    "target": 186,
    "current_score": 134,
    "wickets_lost": 3,
    "legal_balls_done": 84,
}


def call(base: str, path: str, payload: dict | None = None, timeout: int = 30) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + path, data=data, headers={"content-type": "application/json"} if data else {}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except Exception:
            return exc.code, {}


def wait_until_healthy(base: str, max_wait: int) -> dict:
    deadline = time.time() + max_wait
    last = "no response"
    while time.time() < deadline:
        try:
            status, body = call(base, "/health", timeout=20)
            if status == 200 and body.get("status") == "ok":
                return body
            last = f"HTTP {status}"
        except Exception as exc:  # sleeping Space, DNS, TLS, timeout ...
            last = repr(exc)
        time.sleep(10)
    raise SystemExit(f"FAIL: service not healthy after {max_wait}s ({last})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--max-wait", type=int, default=300, help="seconds to wait for a cold start")
    args = ap.parse_args()
    base, max_wait = args.base_url.rstrip("/"), args.max_wait

    health = wait_until_healthy(base, max_wait)
    print(f"ok  /health  v{health.get('version')}  live_model={health.get('live_model')}")
    if len(health.get("models_loaded", [])) < 4:
        raise SystemExit(f"FAIL: expected 4 models, got {health.get('models_loaded')}")

    status, body = call(base, "/v1/predict/live", LIVE_PAYLOAD)
    p = body.get("p_chasing_win")
    if status != 200 or p is None or not 0.5 < p < 1.0:
        raise SystemExit(f"FAIL: /v1/predict/live -> {status} {body}")
    print(f"ok  /v1/predict/live  p_chasing_win={p:.3f} (MI need 52 off 36, expect > 0.5)")

    status, _ = call(base, "/v1/predict/live", {**LIVE_PAYLOAD, "chasing_team": "Not A Team"})
    if status != 422:
        raise SystemExit(f"FAIL: unknown team should return 422, got {status}")
    print("ok  unknown team rejected with 422")

    nb = {"batting_team": "Mumbai Indians", "bowling_team": "Chennai Super Kings", "venue": "Wankhede Stadium",
          "innings": 2, "target": 186, "legal_balls_done": 84, "current_score": 134, "wickets_lost": 3}
    status, body = call(base, "/v1/predict/next-ball", nb)
    probs = body.get("probabilities", {})
    if status != 200 or abs(sum(probs.values()) - 1) > 1e-2:
        raise SystemExit(f"FAIL: /v1/predict/next-ball -> {status} {body}")
    print(f"ok  /v1/predict/next-ball  expected_runs={body['expected_runs']}")

    status, body = call(base, "/v1/players/impact?role=bat&limit=3")
    if status != 200 or len(body.get("players", [])) != 3:
        raise SystemExit(f"FAIL: /v1/players/impact -> {status}")
    print("ok  /v1/players/impact")

    status, body = call(base, "/v1/monitoring/drift")
    if status != 200 or not body.get("metrics"):
        raise SystemExit(f"FAIL: /v1/monitoring/drift -> {status}")
    print(f"ok  /v1/monitoring/drift  {len(body['metrics'])} metrics")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    sys.exit(main())
