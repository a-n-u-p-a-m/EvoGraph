# ruff: noqa: E501
"""One-command pinned reproduction driver for all EvoGraph empirical experiments.

Usage:
    python scripts/reproduce_all.py --mode fast     # CPU/unit-level Tier 1 stats, Tarjan, ACL PPR
    python scripts/reproduce_all.py --mode full     # Full RTX 4050 GPU + Docker vLLM + OpenAlex suite
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

FAST_STEPS: list[tuple[str, list[str]]] = [
    ("Tier 1A: Realistic Tarjan & ACL Local PPR Scaling", [sys.executable, "scripts/run_tier1_tarjan_and_ppr_scale.py"]),
    ("Audit 3: ACL Local PPR vs. Vectorized scipy.sparse CSR Global PPR", [sys.executable, "scripts/run_audit3_ppr_vs_scipy.py"]),
    ("Tier 1A: Paired Bootstrap + Holm Stats & Calibrated AURC Abstention", [sys.executable, "scripts/run_tier1_stats_and_abstention.py"]),
]

FULL_EXTRA_STEPS: list[tuple[str, list[str]]] = [
    ("Tier 1B + 5B + Audit 3: GPU Kernel do_bench (SwiGLU + Two-Stage RMSNorm+Residual)", [sys.executable, "scripts/run_tier1_and_tier5_kernels.py"]),
    ("Tier 2B: Dev/Test Freeze, Component Ablations, Text-40, LLM Judge, 50-Failure Audit", [sys.executable, "scripts/run_tier2_ablations_and_text_eval.py"]),
    ("Tier 2A: Public Multi-Hop Benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue)", [sys.executable, "scripts/run_tier2_public_benchmarks.py"]),
    ("Audit 3: Non-Circular 300-Paper Ablations, Non-Pendant Bridge Test & Public 50-Failure Audit", [sys.executable, "scripts/run_audit3_noncircular_graph_and_pendant.py"]),
    ("Audit 4: Dev-Frozen Query-Type Regime Router & Public Entity Co-Mention Repair", [sys.executable, "scripts/run_audit4_router_and_entity_edges.py"]),
    ("Audit 3: Independent RoBERTa-Large-MNLI, Paper-Cluster Bootstrap & On-Policy Tuned DPO vs GRPO", [sys.executable, "scripts/run_audit3_rlvr_independent_and_dpo.py"]),
    ("Audit 4: RLVR Per-Paper Breakdown & 3B vs 0.5B Fisher Exact Test", [sys.executable, "scripts/run_audit4_rlvr_per_paper.py"]),
    ("Audit 3: Controlled 3-Way 3B Serving Ablation & 0.5B vs 3B-AWQ Live Quality", [sys.executable, "scripts/run_audit3_serving_ablation_3b.py"]),
    ("Audit 4: Config C CPU-Core Pinning Serving Diagnostic", [sys.executable, "scripts/run_audit4_config_c_pinned.py"]),
    ("MoLE 5-Seed Parameter-Matched Ablation (Negative Result)", [sys.executable, "scripts/run_mole_and_torch_compile_ablation.py"]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce EvoGraph benchmark artifacts.")
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'src'}{os.pathsep}{repo_root}"
    env["PYTHONHASHSEED"] = "42"

    steps = list(FAST_STEPS)
    if args.mode == "full":
        steps.extend(FULL_EXTRA_STEPS)

    print(f"=== EvoGraph Reproducibility Runner (mode={args.mode}, steps={len(steps)}) ===", flush=True)
    for idx, (label, cmd) in enumerate(steps, start=1):
        print(f"\n[{idx}/{len(steps)}] {label}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"FAILED ({proc.returncode}) after {dt:.1f}s: {label}", file=sys.stderr)
            sys.exit(proc.returncode)
        print(f"OK ({dt:.1f}s): {label}", flush=True)

    print("\nAll requested experiment artifacts regenerated cleanly under data/experiments/.", flush=True)


if __name__ == "__main__":
    main()
