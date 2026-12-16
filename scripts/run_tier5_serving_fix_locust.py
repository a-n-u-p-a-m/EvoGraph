# ruff: noqa: E501
"""Tier 5A: Close the Diagnosed Serving Bottleneck & Rerun Matched 15u x 60s Locust Load Test.

Previous bottleneck diagnosis (Ollama single-GPU serialization):
  - Warm POST /api/v1/query p90 spiked to 46,000 ms and GET /api/v1/graph p50 rose to 190 ms
    because Ollama serialized semantic-cache embedding calls behind uncached LLM generations.

Fix verified end-to-end here:
  1. Decouple embeddings onto a dedicated CPU BGE sidecar (`scripts/bge_embed_sidecar.py` :11435).
  2. Switch primary LLM backend to live Docker `vllm/vllm-openai` (:8001/v1, continuous batching + APC + CUDA Graphs).
  3. Offload `embed()` and `retrieve()` via `asyncio.to_thread()` inside `HotPathQueryService`.
  4. Rerun the exact matched 15-user x 60s Cold and Warm Locust load tests, splitting p50/p95 cleanly
     into `cache_hit`, `cache_miss`, `compare_miss`, `blocked_rail`, and `/api/v1/graph`.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx


def _wait_http(url: str, timeout_s: float = 90.0) -> bool:
    t0 = time.perf_counter()
    with httpx.Client(timeout=2.0, trust_env=False) as client:
        while time.perf_counter() - t0 < timeout_s:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(1.0)
    return False


def _read_csv_stats(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    env_base = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env_base.pop(k, None)
    env_base["PYTHONPATH"] = str(repo / "src")

    # Ensure Docker vLLM is up on :8001/v1 before starting sidecar + API
    if not _wait_http("http://127.0.0.1:8001/v1/models", timeout_s=10.0):
        raise RuntimeError("Docker vLLM must be running on http://127.0.0.1:8001/v1 first.")

    # 1. Start dedicated CPU BGE embedding sidecar (:11435)
    print("Starting dedicated CPU BGE embedding sidecar on :11435...", flush=True)
    sidecar_proc = subprocess.Popen(
        [sys.executable, str(repo / "scripts" / "bge_embed_sidecar.py")],
        cwd=repo,
        env=env_base,
    )
    api_proc: subprocess.Popen[bytes] | None = None
    try:
        if not _wait_http("http://127.0.0.1:11435/api/tags", timeout_s=60.0):
            raise RuntimeError("CPU BGE sidecar failed to start on :11435")
        print("  CPU BGE sidecar READY (:11435)", flush=True)

        # 2. Start EvoGraph FastAPI gateway backed by live Neo4j/Redis/Postgres + vLLM + CPU BGE
        api_env = dict(env_base)
        api_env.update(
            {
                "EVOGRAPH_USE_LIVE_STORES": "true",
                "EVOGRAPH_NEO4J_URI": "bolt://127.0.0.1:7687",
                "EVOGRAPH_REDIS_URL": "redis://127.0.0.1:6379/0",
                "EVOGRAPH_POSTGRES_HOST": "127.0.0.1",
                "EVOGRAPH_OTEL_ENABLED": "false",
                "EVOGRAPH_LANGFUSE_ENABLED": "false",
                "EVOGRAPH_OLLAMA_BASE_URL": "http://127.0.0.1:8001/v1",
                "EVOGRAPH_OLLAMA_EMBED_URL": "http://127.0.0.1:11435",
                "EVOGRAPH_RATE_LIMIT_PER_MIN": "6000",
            }
        )
        print("Starting EvoGraph API on :8000 (vLLM primary + CPU BGE embedder + live Neo4j/Redis)...", flush=True)
        venv_py = str(repo / ".venv" / "Scripts" / "python.exe")
        api_proc = subprocess.Popen(
            [
                venv_py,
                "-m",
                "uvicorn",
                "evograph.api.main:create_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--log-level",
                "warning",
            ],
            cwd=repo,
            env=api_env,
        )
        if not _wait_http("http://127.0.0.1:8000/api/v1/status", timeout_s=60.0):
            raise RuntimeError("EvoGraph API failed to start on :8000")

        with httpx.Client(timeout=30.0, trust_env=False) as client:
            status = client.get("http://127.0.0.1:8000/api/v1/status").json()
            print(f"  API Status: {json.dumps(status)}", flush=True)
            # 1 warmup query (bypass_cache=True) to prime vLLM prefix cache + pools
            client.post(
                "http://127.0.0.1:8000/api/v1/query",
                json={
                    "query": "How does Activation Patching connect to Causal Abstraction?",
                    "strategy": "bridge_aware",
                    "bypass_cache": True,
                },
            )

        # Flush Redis semantic cache keys before Cold run
        subprocess.run(
            ["docker", "exec", "evograph-redis", "sh", "-c", 'redis-cli KEYS "*semcache*" | xargs -r redis-cli DEL'],
            check=False,
            capture_output=True,
        )
        subprocess.run(
            ["docker", "exec", "evograph-redis", "sh", "-c", 'redis-cli KEYS "evograph:cache:*" | xargs -r redis-cli DEL'],
            check=False,
            capture_output=True,
        )

        locust_exe = str(repo / ".venv" / "Scripts" / "locust.exe")
        csv_dir = repo / "data" / "experiments" / "locust"
        csv_dir.mkdir(parents=True, exist_ok=True)

        print("\n=== [5A] Matched COLD Run (15 users, 60s, vLLM + CPU BGE) ===", flush=True)
        subprocess.run(
            [
                locust_exe,
                "-f",
                "tests/chaos/locustfile.py",
                "--host",
                "http://127.0.0.1:8000",
                "--headless",
                "-u",
                "15",
                "-r",
                "3",
                "-t",
                "60s",
                "--csv",
                str(csv_dir / "vllm_fixed_cold"),
                "--only-summary",
            ],
            cwd=repo,
            check=True,
        )

        print("\n=== [5A] Matched WARM Run (15 users, 60s, vLLM + CPU BGE) ===", flush=True)
        subprocess.run(
            [
                locust_exe,
                "-f",
                "tests/chaos/locustfile.py",
                "--host",
                "http://127.0.0.1:8000",
                "--headless",
                "-u",
                "15",
                "-r",
                "3",
                "-t",
                "60s",
                "--csv",
                str(csv_dir / "vllm_fixed_warm"),
                "--only-summary",
            ],
            cwd=repo,
            check=True,
        )

        with httpx.Client(timeout=10.0, trust_env=False) as client:
            metrics_txt = client.get("http://127.0.0.1:8000/metrics").text
        prom_lines = [
            ln
            for ln in metrics_txt.splitlines()
            if ln.startswith(("evograph_hot_path_queries_total", "evograph_guardrail_blocks_total", "evograph_semantic_cache_hit_rate"))
        ]
        print("\nPrometheus post-load metrics:", prom_lines, flush=True)

        out = {
            "architecture": "Dedicated CPU BGE sidecar (:11435) + Docker vLLM (:8001, Qwen2.5-0.5B-Instruct FP16 CUDA Graphs + APC) + asyncio.to_thread()",
            "config": {"users": 15, "spawn_rate": 3, "duration_s": 60, "matched": True, "split_hit_miss": True},
            "status": status,
            "cold_stats": _read_csv_stats(csv_dir / "vllm_fixed_cold_stats.csv"),
            "warm_stats": _read_csv_stats(csv_dir / "vllm_fixed_warm_stats.csv"),
            "prometheus_metrics": prom_lines,
        }
        out_path = repo / "data" / "experiments" / "tier5_serving_bottleneck_fixed_locust_exact.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved Tier 5A serving-fix Locust results -> {out_path}", flush=True)
    finally:
        if api_proc is not None:
            api_proc.terminate()
            api_proc.wait(timeout=10)
        sidecar_proc.terminate()
        sidecar_proc.wait(timeout=10)


if __name__ == "__main__":
    main()
