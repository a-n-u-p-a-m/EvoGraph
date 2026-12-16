# ruff: noqa: E501
"""Step 6: Real Apples-to-Apples Docker vLLM (`vllm/vllm-openai`) vs Ollama Benchmark on RTX 4050.

Compares vLLM (PagedAttention + Continuous Batching + Automatic Prefix Caching) in a live Linux GPU
Docker container (`--gpus all`) against Ollama (`llama.cpp`) serving the EXACT SAME model family
(`Qwen/Qwen2.5-0.5B-Instruct` vs `qwen2.5:0.5b`) on the same NVIDIA GeForce RTX 4050 Laptop GPU:
  1. Single-stream Cold Prefix vs Warm APC Prefix Cache TTFT (ms), TPOT (ms/tok), Decode tok/s
  2. Concurrent Batch Throughput (`C = 1, 4, 8` simultaneous async requests) measuring aggregate
     output tok/s, req/s, p50 and p95 latency.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from evograph.serving.schemas import build_prefix_cached_system_prompt

SHARED_SYS = build_prefix_cached_system_prompt(
    "You are EvoGraph, an interdisciplinary ML research assistant spanning Mechanistic "
    "Interpretability, GraphML, and Causal AI. Synthesize concise, grounded 3-sentence scholarly "
    "explanations citing retrieved graph concepts without raw ALL_CAPS enum tokens."
)

BENCH_PROMPTS = [
    "Explain how Activation Patching connects Mechanistic Interpretability to Pearl's Do-Calculus via Causal Abstraction.",
    "Explain why Causal Attention Learning (CAL) challenges GNNExplainer's mutual-information masks.",
    "Explain how Sparse Autoencoders mitigate polysemanticity caused by feature superposition.",
    "Explain how Automated Circuit Discovery (ACDC) scales Path Patching on the IOI task.",
    "Explain how Discovering Invariant Rationales (DIR-GNN) improves OOD generalization on Spurious-Motif.",
    "Explain how Distributed Alignment Search (DAS) builds upon Causal Abstraction with rotated subspaces.",
    "Explain how Graph Attention Networks (GAT) and Graph Isomorphism Networks (GIN) extend GCN.",
    "Explain how Temporal Graph Networks (TGN) and Temporal Motifs capture dynamic graph structure.",
]


async def _single_stream_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    sys_msg: str,
    user_msg: str,
    max_tokens: int = 96,
) -> dict[str, float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    async with client.stream("POST", f"{base_url}/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            ds = line[6:].strip()
            if ds == "[DONE]":
                break
            evt = json.loads(ds)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            delta = choices[0].get("delta", {}).get("content") if choices else None
            if delta:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                chunks += 1
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    comp_toks = max(int(usage.get("completion_tokens", chunks)), 1)
    prompt_toks = max(int(usage.get("prompt_tokens", 1)), 1)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    decode_ms = max(total_ms - ttft_ms, 1.0)
    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "tpot_ms": decode_ms / comp_toks,
        "comp_toks": float(comp_toks),
        "cached_ratio": cached_toks / prompt_toks,
    }


async def benchmark_engine(engine_name: str, base_url: str, model: str) -> dict[str, Any]:
    print(f"\n=== Benchmarking {engine_name} ({model} @ {base_url}) ===", flush=True)
    async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
        # Warmup model into GPU VRAM
        await _single_stream_request(client, base_url, model, "Warmup.", "Say ok.", max_tokens=8)

        # 1. Sequential Cold-Prefix vs Warm-APC-Prefix (4 requests each)
        cold_runs = [
            await _single_stream_request(
                client,
                base_url,
                model,
                f"[UniqueCold-{i}-{time.time_ns()}] {SHARED_SYS}",
                BENCH_PROMPTS[i],
            )
            for i in range(4)
        ]
        warm_runs = [
            await _single_stream_request(client, base_url, model, SHARED_SYS, BENCH_PROMPTS[i])
            for i in range(4)
        ]

        cold_ttft = statistics.mean(r["ttft_ms"] for r in cold_runs)
        warm_ttft = statistics.mean(r["ttft_ms"] for r in warm_runs[1:])
        warm_tpot = statistics.mean(r["tpot_ms"] for r in warm_runs[1:])
        warm_tok_s = 1000.0 / max(warm_tpot, 1e-6)
        warm_kv = statistics.mean(r["cached_ratio"] for r in warm_runs[1:])
        print(
            f"  Sequential | Cold TTFT={cold_ttft:6.1f}ms -> Warm APC TTFT={warm_ttft:6.1f}ms "
            f"| TPOT={warm_tpot:5.2f}ms ({warm_tok_s:5.1f} tok/s) | KV_cache={warm_kv:.2f}",
            flush=True,
        )

        # 2. Concurrent Load Sweep (C = 1, 4, 8 simultaneous requests)
        concurrency_rows: list[dict[str, Any]] = []
        for conc in (1, 4, 8):
            t0 = time.perf_counter()
            tasks = [
                _single_stream_request(
                    client, base_url, model, SHARED_SYS, BENCH_PROMPTS[i % len(BENCH_PROMPTS)]
                )
                for i in range(conc)
            ]
            res_list = await asyncio.gather(*tasks)
            wall_s = max(time.perf_counter() - t0, 1e-6)
            total_toks = sum(r["comp_toks"] for r in res_list)
            latencies = sorted(r["total_ms"] for r in res_list)
            p50 = latencies[len(latencies) // 2]
            p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            row = {
                "concurrency": conc,
                "wall_s": round(wall_s, 3),
                "throughput_req_s": round(conc / wall_s, 2),
                "aggregate_output_tok_s": round(total_toks / wall_s, 1),
                "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in res_list), 1),
                "p50_latency_ms": round(p50, 1),
                "p95_latency_ms": round(p95, 1),
            }
            concurrency_rows.append(row)
            print(
                f"  Concurrency C={conc} | agg={row['aggregate_output_tok_s']:6.1f} tok/s "
                f"| {row['throughput_req_s']:5.2f} req/s | TTFT={row['mean_ttft_ms']:6.1f}ms "
                f"| p50={row['p50_latency_ms']:6.1f}ms p95={row['p95_latency_ms']:6.1f}ms",
                flush=True,
            )

    return {
        "engine": engine_name,
        "model": model,
        "cold_prefix_ttft_ms": round(cold_ttft, 2),
        "warm_apc_ttft_ms": round(warm_ttft, 2),
        "apc_ttft_reduction_pct": round(100.0 * (cold_ttft - warm_ttft) / max(cold_ttft, 1e-6), 2),
        "warm_tpot_ms": round(warm_tpot, 2),
        "warm_decode_tok_s": round(warm_tok_s, 1),
        "warm_kv_cache_ratio": round(warm_kv, 3),
        "concurrency_sweep": concurrency_rows,
    }


def main() -> None:
    import sys

    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    mode = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    out = Path("data/experiments/vllm_vs_ollama_exact.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    if mode == "ollama":
        model = sys.argv[2] if len(sys.argv) > 2 else "qwen2.5:0.5b"
        data["ollama"] = asyncio.run(
            benchmark_engine("Ollama (llama.cpp GPU)", "http://127.0.0.1:11434/v1", model)
        )
    elif mode == "vllm":
        model = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-0.5B-Instruct"
        data["vllm"] = asyncio.run(
            benchmark_engine("vLLM (Docker GPU + APC + PagedAttention)", "http://127.0.0.1:8001/v1", model)
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved {mode} result -> {out}", flush=True)


if __name__ == "__main__":
    main()
