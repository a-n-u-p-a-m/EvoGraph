# ruff: noqa: E402, E501
"""Audit 3 Item 6: Controlled 3-Way Serving Ablation at Matched 3B Size + 0.5B vs 3B-AWQ Answer Quality.

Deconfounds the previous 41.8x serving speedup (which simultaneously changed model size 3B -> 0.5B,
backend Ollama -> vLLM, and embedding architecture) by running strictly matched 15u x 60s Cold & Warm
Locust benchmarks across a controlled 3-way ladder:
  - Config A (Baseline, from real_locust_load_test_exact.json):
      Ollama `evograph-qwen2.5:3b` (4-bit) + Ollama GPU-serialized embeddings
  - Config B (Isolate Embedding Decoupling Alone, matched 3B model):
      Ollama `evograph-qwen2.5:3b` (4-bit) + Dedicated CPU BGE Sidecar (:11435)
  - Config C (Isolate vLLM Continuous Batching at MATCHED 3B Model Size):
      Docker vLLM `Qwen/Qwen2.5-3B-Instruct-AWQ` (4-bit AWQ + APC) + Dedicated CPU BGE Sidecar (:11435)
  - Config D (Reference, from tier5_serving_bottleneck_fixed_locust_exact.json):
      Docker vLLM `Qwen/Qwen2.5-0.5B-Instruct` (FP16 + APC) + Dedicated CPU BGE Sidecar (:11435)

And evaluates end-to-end answer quality of `Qwen2.5-0.5B-Instruct` vs `Qwen2.5-3B-Instruct-AWQ`
through the LIVE EvoGraph API on all 40 non-circular text-derived questions using:
  - Independent `FacebookAI/roberta-large-mnli` entailment
  - Strict continuous 1-5 `qwen2.5:7b` LLM-as-a-Judge
  - Reference BGE cosine similarity + paired bootstrap (5,000 resamples).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import torch
from scripts.run_audit3_rlvr_independent_and_dpo import (
    _ollama_continuous_judge,
    _score_with_roberta_large_mnli,
    _unload_ollama,
)
from scripts.run_tier1_stats_and_abstention import paired_bootstrap_test
from scripts.run_tier2_ablations_and_text_eval import TEXT_DERIVED_40_QUESTIONS

from evograph.ingestion.embeddings import DenseTransformerEmbedder, cosine_similarity


def _wait_http(url: str, timeout_s: float = 180.0) -> bool:
    t0 = time.perf_counter()
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.perf_counter() - t0 < timeout_s:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(1.5)
    return False


def _read_csv_stats(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _flush_redis_cache() -> None:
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


def _start_api(repo: Path, env_base: dict[str, str], llm_url: str) -> subprocess.Popen[bytes]:
    api_env = dict(env_base)
    api_env.update(
        {
            "EVOGRAPH_USE_LIVE_STORES": "true",
            "EVOGRAPH_NEO4J_URI": "bolt://127.0.0.1:7687",
            "EVOGRAPH_REDIS_URL": "redis://127.0.0.1:6379/0",
            "EVOGRAPH_POSTGRES_HOST": "127.0.0.1",
            "EVOGRAPH_OTEL_ENABLED": "false",
            "EVOGRAPH_LANGFUSE_ENABLED": "false",
            "EVOGRAPH_OLLAMA_BASE_URL": llm_url,
            "EVOGRAPH_OLLAMA_EMBED_URL": "http://127.0.0.1:11435",
            "EVOGRAPH_RATE_LIMIT_PER_MIN": "6000",
        }
    )
    venv_py = str(repo / ".venv" / "Scripts" / "python.exe")
    proc = subprocess.Popen(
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
        proc.terminate()
        raise RuntimeError(f"EvoGraph API failed to start for llm_url={llm_url}")
    return proc


def _stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def _run_matched_locust(repo: Path, prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    locust_exe = str(repo / ".venv" / "Scripts" / "locust.exe")
    csv_dir = repo / "data" / "experiments" / "locust"
    csv_dir.mkdir(parents=True, exist_ok=True)

    # Warmup 1 query to prime model weights / prefix cache / pools
    with httpx.Client(timeout=60.0, trust_env=False) as client:
        client.post(
            "http://127.0.0.1:8000/api/v1/query",
            json={
                "query": "How does Activation Patching connect to Causal Abstraction?",
                "strategy": "bridge_aware",
                "bypass_cache": True,
            },
        )

    _flush_redis_cache()
    print(f"  Running COLD 15u x 60s Locust ({prefix})...", flush=True)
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
            str(csv_dir / f"{prefix}_cold"),
            "--only-summary",
        ],
        cwd=repo,
        check=True,
    )

    print(f"  Running WARM 15u x 60s Locust ({prefix})...", flush=True)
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
            str(csv_dir / f"{prefix}_warm"),
            "--only-summary",
        ],
        cwd=repo,
        check=True,
    )
    return _read_csv_stats(csv_dir / f"{prefix}_cold_stats.csv"), _read_csv_stats(csv_dir / f"{prefix}_warm_stats.csv")


def _run_40q_live_quality_generation(label: str) -> list[dict[str, Any]]:
    print(f"  Generating live answers on 40 text-derived questions ({label})...", flush=True)
    rows: list[dict[str, Any]] = []
    with httpx.Client(timeout=90.0, trust_env=False) as client:
        for q in TEXT_DERIVED_40_QUESTIONS:
            t0 = time.perf_counter()
            r = client.post(
                "http://127.0.0.1:8000/api/v1/query",
                json={"query": q["question"], "strategy": "bridge_aware", "bypass_cache": True},
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            r.raise_for_status()
            data = r.json()
            answer = str(data.get("answer", "")).strip()
            # Reconstruct retrieved context from returned nodes/chunks for NLI entailment
            ctx_parts = [f"{n.get('name', '')}: {n.get('description', '')}" for n in data.get("nodes", [])[:8]]
            ctx_parts.extend(str(c.get("text", ""))[:300] for c in data.get("chunks", [])[:4])
            rows.append(
                {
                    "qid": q["qid"],
                    "question": q["question"],
                    "reference": q["reference"],
                    "answer": answer,
                    "context": " ".join(ctx_parts)[:1100],
                    "latency_ms": round(dt_ms, 1),
                    "model_used": data.get("model_used", label),
                }
            )
    mean_ms = sum(r["latency_ms"] for r in rows) / max(len(rows), 1)
    n_fallback = sum(1 for r in rows if "fallback" in str(r["model_used"]).lower())
    print(
        f"    [{label}] 40 live answers generated (mean={mean_ms:.1f} ms/query, "
        f"live_llm={len(rows) - n_fallback}/{len(rows)}, fallback={n_fallback})",
        flush=True,
    )
    if n_fallback > 4:
        raise RuntimeError(f"Too many fallback responses ({n_fallback}/40) during {label} live quality run!")
    return rows


def _launch_docker_vllm(container_name: str, model_id: str, *, offline: bool = False, extra_args: list[str] | None = None) -> None:
    subprocess.run(["docker", "rm", "-f", container_name], check=False, capture_output=True)
    hf_cache = str(Path.home() / ".cache" / "huggingface")
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--gpus",
        "all",
        "-p",
        "8001:8000",
        "-v",
        f"{hf_cache}:/root/.cache/huggingface",
    ]
    if offline:
        cmd.extend(["-e", "HF_HUB_OFFLINE=1"])
    cmd.extend(
        [
            "vllm/vllm-openai:latest",
            "--model",
            model_id,
            "--dtype",
            "half",
            "--enable-prefix-caching",
            "--gpu-memory-utilization",
            "0.82",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "16",
        ]
    )
    if extra_args:
        cmd.extend(extra_args)
    print(f"  Launching Docker vLLM ({container_name}: {model_id})...", flush=True)
    subprocess.run(cmd, check=True, capture_output=True)
    if not _wait_http("http://127.0.0.1:8001/v1/models", timeout_s=360.0):
        logs = subprocess.run(["docker", "logs", "--tail", "40", container_name], capture_output=True, text=True).stdout
        subprocess.run(["docker", "rm", "-f", container_name], check=False, capture_output=True)
        raise RuntimeError(f"vLLM container {container_name} failed to start:\n{logs}")
    print(f"  Docker vLLM READY ({model_id} on :8001/v1)", flush=True)


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    env_base = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env_base.pop(k, None)
    env_base["PYTHONPATH"] = str(repo / "src")

    print("=== [Audit 3 / Item 6] Controlled 3-Way Serving Ablation (Matched 3B) + 0.5B vs 3B-AWQ Quality ===", flush=True)
    print("  Starting core infrastructure (neo4j, redis, postgres)...", flush=True)
    subprocess.run(["docker", "compose", "up", "-d", "neo4j", "redis", "postgres"], cwd=repo, check=True)
    time.sleep(8.0)

    # Start dedicated CPU BGE sidecar (:11435)
    print("  Starting dedicated CPU BGE sidecar on :11435...", flush=True)
    sidecar_proc = subprocess.Popen([sys.executable, str(repo / "scripts" / "bge_embed_sidecar.py")], cwd=repo, env=env_base)
    api_proc: subprocess.Popen[bytes] | None = None
    active_vllm: str | None = None

    try:
        if not _wait_http("http://127.0.0.1:11435/api/tags", timeout_s=60.0):
            raise RuntimeError("CPU BGE sidecar failed to start")

        # ── Config B: Ollama 3B + CPU BGE Sidecar Alone (Isolates Embedding Decoupling) ──
        csv_dir = repo / "data" / "experiments" / "locust"
        cold_b_csv = csv_dir / "audit3_ollama3b_cpubge_cold_stats.csv"
        warm_b_csv = csv_dir / "audit3_ollama3b_cpubge_warm_stats.csv"
        if cold_b_csv.exists() and warm_b_csv.exists():
            print("\n=== [Config B] Reusing just-captured Ollama 3B + CPU BGE Locust CSVs ===", flush=True)
            status_b = {"synthesizer_mode": "live-llm (evograph-qwen2.5:3b)", "embedder_mode": "OllamaEmbedder (bge-large-cpu:latest)"}
            cold_b, warm_b = _read_csv_stats(cold_b_csv), _read_csv_stats(warm_b_csv)
            _unload_ollama()
            time.sleep(2.0)
        else:
            print("\n=== [Config B] Ollama evograph-qwen2.5:3b + CPU BGE Sidecar Alone ===", flush=True)
            subprocess.run(["docker", "rm", "-f", "evograph-vllm-3b-awq", "evograph-vllm-05b"], check=False, capture_output=True)
            api_proc = _start_api(repo, env_base, llm_url="http://127.0.0.1:11434/v1")
            with httpx.Client(timeout=10.0, trust_env=False) as client:
                status_b = client.get("http://127.0.0.1:8000/api/v1/status").json()
            print(f"  Config B Status: {json.dumps(status_b)}", flush=True)
            cold_b, warm_b = _run_matched_locust(repo, "audit3_ollama3b_cpubge")
            _stop_proc(api_proc)
            api_proc = None
            _unload_ollama()
            time.sleep(3.0)

        # ── Config C: Docker vLLM Qwen2.5-3B-Instruct-AWQ (Matched 3B!) + CPU BGE Sidecar ──
        print("\n=== [Config C] Docker vLLM Qwen/Qwen2.5-3B-Instruct-AWQ (4-bit AWQ) + CPU BGE Sidecar ===", flush=True)
        active_vllm = "evograph-vllm-3b-awq"
        _launch_docker_vllm(active_vllm, "Qwen/Qwen2.5-3B-Instruct-AWQ", offline=True)
        api_proc = _start_api(repo, env_base, llm_url="http://127.0.0.1:8001/v1")
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            status_c = client.get("http://127.0.0.1:8000/api/v1/status").json()
        print(f"  Config C Status: {json.dumps(status_c)}", flush=True)
        cold_c, warm_c = _run_matched_locust(repo, "audit3_vllm3bawq_cpubge")
        # Generate live 40-question answers from 3B-AWQ while server is warm!
        gens_3b = _run_40q_live_quality_generation("vllm_qwen2.5_3b_awq")
        _stop_proc(api_proc)
        api_proc = None
        subprocess.run(["docker", "rm", "-f", active_vllm], check=False, capture_output=True)
        active_vllm = None
        time.sleep(3.0)

        # ── Quality Head-to-Head: Docker vLLM Qwen2.5-0.5B-Instruct FP16 on SAME 40 Questions ──
        print("\n=== [Quality Comparison] Docker vLLM Qwen/Qwen2.5-0.5B-Instruct (FP16) on Same 40 Questions ===", flush=True)
        active_vllm = "evograph-vllm-05b"
        _launch_docker_vllm(active_vllm, "Qwen/Qwen2.5-0.5B-Instruct", offline=True)
        api_proc = _start_api(repo, env_base, llm_url="http://127.0.0.1:8001/v1")
        gens_05b = _run_40q_live_quality_generation("vllm_qwen2.5_0.5b_fp16")
        _stop_proc(api_proc)
        api_proc = None
        subprocess.run(["docker", "rm", "-f", active_vllm], check=False, capture_output=True)
        active_vllm = None
    finally:
        _stop_proc(api_proc)
        _stop_proc(sidecar_proc)
        if active_vllm:
            subprocess.run(["docker", "rm", "-f", active_vllm], check=False, capture_output=True)
        subprocess.run(["docker", "compose", "down"], cwd=repo, check=False, capture_output=True)

    # ── Independent Quality Evaluation (RoBERTa-Large-MNLI + BGE Ref Cosine + Qwen2.5-7B 1-5 Judge) ──
    print("\n=== Scoring 0.5B FP16 vs 3B-AWQ Quality (RoBERTa-Large-MNLI + BGE Cosine + Qwen2.5-7B 1-5 Judge) ===", flush=True)
    torch.cuda.empty_cache()
    gc.collect()
    bge = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)

    quality_summary: dict[str, Any] = {}
    per_item_metrics: dict[str, dict[str, list[float]]] = {}
    for label, rows in (("vllm_qwen2.5_0.5b_fp16", gens_05b), ("vllm_qwen2.5_3b_awq", gens_3b)):
        nli_vals = _score_with_roberta_large_mnli([r["context"] for r in rows], [r["answer"] for r in rows])
        cos_vals = [
            round(cosine_similarity(bge.embed(r["answer"][:500] or "empty"), bge.embed(r["reference"][:500])), 4)
            for r in rows
        ]
        lat_vals = [r["latency_ms"] for r in rows]
        per_item_metrics[label] = {"roberta_large_nli": nli_vals, "ref_bge_cosine": cos_vals, "latency_ms": lat_vals}

    torch.cuda.empty_cache()
    gc.collect()
    with httpx.Client(trust_env=False) as http_client:
        for label, rows in (("vllm_qwen2.5_0.5b_fp16", gens_05b), ("vllm_qwen2.5_3b_awq", gens_3b)):
            j_vals = [_ollama_continuous_judge(http_client, r["question"], r["reference"], r["answer"]) for r in rows]
            j_clean = [v if v >= 0.0 else 2.5 for v in j_vals]
            strict_ge4 = [1.0 if v >= 4.0 else 0.0 for v in j_clean]
            per_item_metrics[label]["qwen7b_judge_1to5"] = j_clean
            per_item_metrics[label]["qwen7b_strict_pass_ge4"] = strict_ge4
            m = {
                "roberta_large_nli": round(sum(per_item_metrics[label]["roberta_large_nli"]) / len(rows), 4),
                "qwen7b_judge_1to5": round(sum(j_clean) / len(rows), 3),
                "qwen7b_strict_pass_ge4": round(sum(strict_ge4) / len(rows), 4),
                "ref_bge_cosine": round(sum(per_item_metrics[label]["ref_bge_cosine"]) / len(rows), 4),
                "mean_live_latency_ms": round(sum(per_item_metrics[label]["latency_ms"]) / len(rows), 1),
            }
            quality_summary[label] = m
            print(
                f"  [{label:24s}] RoBERTa-NLI={m['roberta_large_nli']:.4f} | Judge(1-5)={m['qwen7b_judge_1to5']:.3f} "
                f"(>=4: {m['qwen7b_strict_pass_ge4']*100:.1f}%) | RefCos={m['ref_bge_cosine']:.4f} "
                f"| MeanLatency={m['mean_live_latency_ms']:.1f}ms",
                flush=True,
            )

    paired_quality = {}
    for metric in ("roberta_large_nli", "qwen7b_judge_1to5", "ref_bge_cosine"):
        pb = paired_bootstrap_test(
            per_item_metrics["vllm_qwen2.5_3b_awq"][metric],
            per_item_metrics["vllm_qwen2.5_0.5b_fp16"][metric],
            n_boot=5000,
            seed=42,
        )
        pb["p_formatted"] = "< 0.01" if pb["p_raw"] < 0.01 else f"{pb['p_raw']:.3f}"
        paired_quality[metric] = pb

    out = {
        "config_b_ollama3b_plus_cpu_bge": {
            "description": "Ollama evograph-qwen2.5:3b (4-bit) + Dedicated CPU BGE Sidecar (:11435)",
            "status": status_b,
            "cold_stats": cold_b,
            "warm_stats": warm_b,
        },
        "config_c_vllm3b_awq_plus_cpu_bge": {
            "description": "Docker vLLM Qwen/Qwen2.5-3B-Instruct-AWQ (4-bit AWQ + APC) + Dedicated CPU BGE Sidecar (:11435)",
            "status": status_c,
            "cold_stats": cold_c,
            "warm_stats": warm_c,
        },
        "quality_40q_05b_vs_3b_awq": {
            "n_questions": len(TEXT_DERIVED_40_QUESTIONS),
            "means": quality_summary,
            "paired_bootstrap_3b_minus_05b": paired_quality,
        },
    }
    out_path = repo / "data" / "experiments" / "audit3_serving_ablation_3b_exact.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
