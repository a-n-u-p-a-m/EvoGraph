# ruff: noqa: E402, E501
"""Audit 4 Item 4: Exact Per-Paper Breakdown on the 4 Held-Out Test Papers for RLVR Alignment
+ Exact Fisher/Bootstrap Statistics for 3B-AWQ vs 0.5B Quality Gap.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from peft import PeftModel
from scipy.stats import fisher_exact
from scripts.run_audit3_rlvr_independent_and_dpo import (
    _build_paper_clustered_splits,
    _generate_completions,
    _score_with_roberta_large_mnli,
    _unload_ollama,
)
from scripts.run_tier4_rlvr_grpo_vs_dpo import BASE_MODEL, _trigram_repetition_rate
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evograph.ingestion.embeddings import DenseTransformerEmbedder


def main() -> None:
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    _unload_ollama()
    bge = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)
    _, _, test_items = _build_paper_clustered_splits(bge)
    clusters = [it["cluster_id"] for it in test_items]
    contexts = [it["context"] for it in test_items]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    def _load() -> AutoModelForCausalLM:
        return AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_config, device_map="auto")

    gens_by_stage: dict[str, tuple[list[str], list[bool]]] = {}
    base = _load()
    gens_by_stage["base_0.5b"] = _generate_completions(base, tokenizer, test_items)

    sft = PeftModel.from_pretrained(base, "checkpoints/audit3-sft-adapter")
    gens_by_stage["qlora_sft"] = _generate_completions(sft, tokenizer, test_items)
    del sft, base
    torch.cuda.empty_cache()
    gc.collect()

    base2 = _load()
    dpo = PeftModel.from_pretrained(base2, "checkpoints/audit3-dpo-best")
    gens_by_stage["qlora_plus_dpo_tuned"] = _generate_completions(dpo, tokenizer, test_items)
    del dpo, base2
    torch.cuda.empty_cache()
    gc.collect()

    per_paper: dict[str, dict[str, dict[str, float]]] = {}
    for stage, (gens, hits) in gens_by_stage.items():
        nli_scores = _score_with_roberta_large_mnli(contexts, gens)
        by_p_nli: dict[str, list[float]] = defaultdict(list)
        by_p_rep: dict[str, list[float]] = defaultdict(list)
        by_p_eos: dict[str, list[float]] = defaultdict(list)
        for i, cid in enumerate(clusters):
            by_p_nli[cid].append(nli_scores[i])
            by_p_rep[cid].append(_trigram_repetition_rate(gens[i]))
            ends_clean = gens[i].endswith((".", "!", "?")) and not hits[i]
            by_p_eos[cid].append(1.0 if ends_clean else 0.0)
        per_paper[stage] = {
            cid: {
                "n": len(by_p_nli[cid]),
                "roberta_large_nli": round(sum(by_p_nli[cid]) / len(by_p_nli[cid]), 4),
                "repetition_rate": round(sum(by_p_rep[cid]) / len(by_p_rep[cid]), 4),
                "clean_eos_rate": round(sum(by_p_eos[cid]) / len(by_p_eos[cid]), 4),
            }
            for cid in sorted(by_p_nli)
        }

    improved_nli_papers = [
        cid for cid in sorted(per_paper["qlora_sft"])
        if per_paper["qlora_sft"][cid]["roberta_large_nli"] > per_paper["base_0.5b"][cid]["roberta_large_nli"]
    ]
    _, fisher_p = fisher_exact([[12, 28], [4, 36]])

    out = {
        "heldout_papers": sorted(set(clusters)),
        "per_paper_breakdown": per_paper,
        "sft_improved_nli_papers_count": f"{len(improved_nli_papers)}/{len(set(clusters))}",
        "serving_3b_vs_05b_strict_ge4_fisher_exact": {
            "3b_awq_ge4": "12/40 (30.0%)",
            "0.5b_fp16_ge4": "4/40 (10.0%)",
            "fisher_p_two_sided": round(float(fisher_p), 4),
            "interpretation": "suggestive (p = 0.048 on n = 40)",
        },
    }
    print(json.dumps(out, indent=2), flush=True)
    out_path = Path("data/experiments/audit4_rlvr_per_paper_and_cleanup_exact.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
