# ruff: noqa: E402, E501
"""Audit 4 Item 4: Config C (vLLM 3B-AWQ + CPU BGE) CPU-Core Pinning Diagnostic.

Tests whether pinning Docker vLLM (`--cpus=4`) and dedicating separate CPU threads/affinity
to the CPU BGE sidecar resolves Config C's 3,300 ms warm `[cache_hit]` latency (observed
when co-locating a 5 GB VRAM vLLM 3B container + FastAPI + Neo4j/Redis/Postgres on one laptop).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from scripts.run_audit3_serving_ablation_3b import _start_api, _stop_proc, _wait_http


def _read_csv_stats(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    env_base = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env_base.pop(k, None)
    env_base["PYTHONPATH"] = str(repo / "src")
    env_base["OMP_NUM_THREADS"] = "2"

    print("=== [Audit 4 / Item 4] Config C CPU-Core Pinning Check (vLLM --cpus=4 + pinned BGE sidecar) ===", flush=True)
    subprocess.run(["docker", "compose", "up", "-d", "neo4j", "redis", "postgres"], cwd=repo, check=True)
    time.sleep(8.0)

    sidecar_proc = subprocess.Popen([sys.executable, str(repo / "scripts" / "bge_embed_sidecar.py")], cwd=repo, env=env_base)
    # Pin sidecar to high CPU cores (mask 0xF0 = cores 4-7) via PowerShell if available
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {sidecar_proc.pid}).ProcessorAffinity = 0xF0"],
        check=False,
        capture_output=True,
    )
    api_proc: subprocess.Popen[bytes] | None = None
    cname = "evograph-vllm-3b-awq-pinned"
    try:
        if not _wait_http("http://127.0.0.1:11435/api/tags", timeout_s=60.0):
            raise RuntimeError("CPU BGE sidecar failed to start")

        subprocess.run(["docker", "rm", "-f", cname], check=False, capture_output=True)
        hf_cache = str(Path.home() / ".cache" / "huggingface")
        subprocess.run(
            [
                "docker", "run", "-d", "--name", cname,
                "--gpus", "all",
                "--cpus", "4",
                "-p", "8001:8000",
                "-v", f"{hf_cache}:/root/.cache/huggingface",
                "-e", "HF_HUB_OFFLINE=1",
                "vllm/vllm-openai:latest",
                "--model", "Qwen/Qwen2.5-3B-Instruct-AWQ",
                "--dtype", "half",
                "--enable-prefix-caching",
                "--gpu-memory-utilization", "0.82",
                "--max-model-len", "4096",
                "--max-num-seqs", "16",
            ],
            check=True,
            capture_output=True,
        )
        if not _wait_http("http://127.0.0.1:8001/v1/models", timeout_s=180.0):
            raise RuntimeError("Pinned vLLM 3B-AWQ failed to start")

        api_proc = _start_api(repo, env_base, llm_url="http://127.0.0.1:8001/v1")
        # Pin FastAPI uvicorn worker to cores 8-11 (mask 0xF00) if >= 12 logical cores exist
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {api_proc.pid}).ProcessorAffinity = 0xF00"],
            check=False,
            capture_output=True,
        )

        # Warm the cache with one pass of the 6 standard Locust hot queries
        with httpx.Client(timeout=60.0, trust_env=False) as client:
            for q in (
                "How does Activation Patching connect to Causal Abstraction?",
                "Why do Causal GNNs (CAL) refute GNNExplainer?",
                "How do Sparse Autoencoders resolve superposition in transformers?",
                "What connects Invariant Risk Minimization to DIR-GNN?",
            ):
                client.post("http://127.0.0.1:8000/api/v1/query", json={"query": q, "strategy": "bridge_aware"})

        locust_exe = str(repo / ".venv" / "Scripts" / "locust.exe")
        csv_dir = repo / "data" / "experiments" / "locust"
        csv_dir.mkdir(parents=True, exist_ok=True)
        print("  Running WARM 15u x 60s Locust (Config C CPU-pinned)...", flush=True)
        subprocess.run(
            [
                locust_exe, "-f", "tests/chaos/locustfile.py",
                "--host", "http://127.0.0.1:8000", "--headless",
                "-u", "15", "-r", "3", "-t", "60s",
                "--csv", str(csv_dir / "audit4_config_c_pinned_warm"),
                "--only-summary",
            ],
            cwd=repo,
            check=True,
        )
        warm_stats = _read_csv_stats(csv_dir / "audit4_config_c_pinned_warm_stats.csv")
        out = {
            "config": "Config C CPU-pinned: Docker vLLM 3B-AWQ (--cpus=4) + CPU BGE sidecar (affinity 0xF0) + FastAPI (affinity 0xF00)",
            "warm_stats": warm_stats,
        }
        out_path = repo / "data" / "experiments" / "audit4_config_c_pinned_exact.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        for row in warm_stats:
            if row["Name"] in ("/api/v1/query [cache_hit]", "/api/v1/query [compare_miss]", "/api/v1/graph", "Aggregated"):
                print(
                    f"  Pinned Config C | {row['Name']:28s} | RPS={float(row['Requests/s']):.2f} | "
                    f"p50={row['50%']}ms | p95={row['95%']}ms",
                    flush=True,
                )
        print(f"Saved -> {out_path}", flush=True)
    finally:
        _stop_proc(api_proc)
        _stop_proc(sidecar_proc)
        subprocess.run(["docker", "rm", "-f", cname], check=False, capture_output=True)
        subprocess.run(["docker", "compose", "down"], cwd=repo, check=False, capture_output=True)


if __name__ == "__main__":
    main()
