"""Run a live headless Locust concurrent load & adversarial chaos benchmark against FastAPI.

Starts the real FastAPI Gateway (wired to live Neo4j/Redis/Postgres when
EVOGRAPH_USE_LIVE_STORES=true or seeded local mode), fires 20 concurrent Locust users for
15s across Q&A, Compare-vs-Vector, Graph Explorer, Adversarial Probes, & /metrics.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn

from evograph.api.main import create_app


def _wait_health(url: str, timeout_s: float = 20.0) -> dict[str, object]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"FastAPI did not become healthy at {url}")


def main() -> None:
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(proxy_var, None)
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"

    port = 18000
    host = "127.0.0.1"
    base_url = f"http://{host}:{port}"

    app = create_app()
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        health = _wait_health(f"{base_url}/health")
        print(f"FastAPI healthy: {health}")

        out_dir = Path("data/experiments/locust")
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_prefix = out_dir / "run"

        locust_exe = Path(sys.executable).parent / "locust.exe"
        cmd = [
            str(locust_exe) if locust_exe.exists() else "locust",
            "-f",
            "tests/chaos/locustfile.py",
            "--host",
            base_url,
            "--headless",
            "-u",
            "20",
            "-r",
            "5",
            "-t",
            "15s",
            "--csv",
            str(csv_prefix),
            "--only-summary",
        ]
        print(f"Launching Locust: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(proc.stdout)
        if proc.returncode != 0:
            print(proc.stderr)
            raise RuntimeError(f"Locust exited with code {proc.returncode}")

        # Scrape final Prometheus /metrics snapshot
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as resp:
            metrics_text = resp.read().decode("utf-8")

        stats_csv = Path(f"{csv_prefix}_stats.csv")
        rows: list[dict[str, str]] = []
        if stats_csv.exists():
            with stats_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        summary = {
            "health": health,
            "locust_stats": rows,
            "prometheus_metrics_sample": [
                line for line in metrics_text.splitlines() if line.startswith("evograph_")
            ],
        }
        summary_path = Path("data/experiments/locust_summary.json")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved Locust + Prometheus summary -> {summary_path}")
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
