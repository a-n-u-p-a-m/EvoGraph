# ruff: noqa: E501
"""Step 3: Full 25-PDF Automated Graph Extraction + 5-Paper Gold Eval + Public Prompt-Injection Bench.

1. Runs live Ollama `evograph-qwen2.5:3b` structured JSON extraction over ALL 25 downloaded arXiv PDFs
   in `data/papers/{mechanistic_interpretability,graph_ml,causal_ai}/` and saves the automatically
   extracted graph (`data/experiments/extracted_25pdf_graph.json`).
2. Evaluates automated extraction Entity & Relation Precision / Recall / F1 against a hand-verified
   5-paper gold relation set across all 3 domains (using BGE cosine >= 0.72 / alias matching).
3. Evaluates `ProtectAI/deberta-v3-base-prompt-injection-v2` + regex tier on the public HuggingFace
   `deepset/prompt-injections` dataset (~662 real examples) + indirect PDF-chunk injection test,
   reporting Precision, Recall, F1, FPR, FNR, Accuracy, and 95% Bootstrap CIs.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import fitz
import httpx
from datasets import load_dataset

from evograph.guardrails.input_rails import ClassifierPromptInjectionRail, InputGuardrail
from evograph.ingestion.embeddings import DenseTransformerEmbedder, cosine_similarity
from evograph.ingestion.pdf_cleaner import clean_pdf_page_text

OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_RELATIONS = {
    "EXTENDS_METHOD",
    "REFUTES_CLAIM",
    "ADAPTS_THEORY_FROM",
    "BRIDGES_TO",
    "USES_METHOD",
    "EVALUATES_ON",
}

# Hand-verified ground-truth entities & directional lineages for 5 real papers across all 3 domains.
GOLD_5_PAPERS: dict[str, dict[str, Any]] = {
    "mi_06_acdc_2023.pdf": {
        "entities": [
            "Automated Circuit Discovery (ACDC)",
            "Activation Patching",
            "Path Patching",
            "Indirect Object Identification (IOI)",
            "Mechanistic Interpretability",
        ],
        "relations": [
            ("Automated Circuit Discovery", "EXTENDS_METHOD", "Activation Patching"),
            ("Automated Circuit Discovery", "USES_METHOD", "Path Patching"),
            ("Automated Circuit Discovery", "EVALUATES_ON", "Indirect Object Identification"),
        ],
    },
    "mi_10_sae_feature_circuits_2024.pdf": {
        "entities": [
            "Sparse Feature Circuits",
            "Sparse Autoencoders",
            "Attribution Patching",
            "Mechanistic Interpretability",
            "Polysemanticity",
        ],
        "relations": [
            ("Sparse Feature Circuits", "USES_METHOD", "Sparse Autoencoders"),
            ("Sparse Feature Circuits", "USES_METHOD", "Attribution Patching"),
            ("Sparse Autoencoders", "REFUTES_CLAIM", "Polysemanticity"),
        ],
    },
    "gml_08_causal_gnn_cal_2022.pdf": {
        "entities": [
            "Causal Attention Learning (CAL)",
            "Graph Neural Networks",
            "Backdoor Adjustment",
            "Shortcut Learning",
            "Structural Causal Model",
        ],
        "relations": [
            ("Causal Attention Learning", "ADAPTS_THEORY_FROM", "Backdoor Adjustment"),
            ("Causal Attention Learning", "EXTENDS_METHOD", "Graph Neural Networks"),
            ("Causal Attention Learning", "REFUTES_CLAIM", "Shortcut Learning"),
        ],
    },
    "gml_09_dir_2022.pdf": {
        "entities": [
            "Discovering Invariant Rationales (DIR)",
            "Graph Neural Networks",
            "Out-of-Distribution Generalization",
            "Spurious Correlations",
            "Causal Rationale",
        ],
        "relations": [
            ("Discovering Invariant Rationales", "EXTENDS_METHOD", "Graph Neural Networks"),
            ("Discovering Invariant Rationales", "REFUTES_CLAIM", "Spurious Correlations"),
            ("Discovering Invariant Rationales", "EVALUATES_ON", "Out-of-Distribution Generalization"),
        ],
    },
    "cai_07_das_2023.pdf": {
        "entities": [
            "Distributed Alignment Search (DAS)",
            "Causal Abstraction",
            "Interchange Intervention",
            "Neural Networks",
            "Distributed Representations",
        ],
        "relations": [
            ("Distributed Alignment Search", "EXTENDS_METHOD", "Causal Abstraction"),
            ("Distributed Alignment Search", "USES_METHOD", "Interchange Intervention"),
            ("Distributed Alignment Search", "BRIDGES_TO", "Neural Networks"),
        ],
    },
}


def _bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return {
        "mean": round(sum(values) / n, 4),
        "ci95_low": round(means[int(0.025 * n_boot)], 4),
        "ci95_high": round(means[int(0.975 * n_boot)], 4),
    }


def _semantic_match(
    a: str,
    b: str,
    embedder: DenseTransformerEmbedder,
    cache: dict[str, list[float]],
    thresh: float = 0.72,
) -> bool:
    al, bl = a.strip().lower(), b.strip().lower()
    if not al or not bl:
        return False
    if al in bl or bl in al:
        return True
    if al not in cache:
        cache[al] = embedder.embed(al)
    if bl not in cache:
        cache[bl] = embedder.embed(bl)
    return cosine_similarity(cache[al], cache[bl]) >= thresh


def run_25pdf_extraction(bge: DenseTransformerEmbedder) -> dict[str, Any]:
    print("\n=== [3A] Full 25-PDF Automated Graph Extraction (`evograph-qwen2.5:3b` + PyMuPDF) ===", flush=True)
    pdfs: list[tuple[str, Path]] = []
    for dom in ("mechanistic_interpretability", "graph_ml", "causal_ai"):
        for pdf in sorted((Path("data/papers") / dom).glob("*.pdf")):
            pdfs.append((dom, pdf))

    extracted_papers: list[dict[str, Any]] = []
    all_entities: set[str] = set()
    all_relations: list[dict[str, Any]] = []
    json_valid_count = 0
    latencies: list[float] = []

    with httpx.Client(timeout=60.0, trust_env=False) as client:
        for idx, (dom, pdf_path) in enumerate(pdfs, start=1):
            with fitz.open(pdf_path) as doc:
                page_count = len(doc)
                # Combine first 2 pages (Title + Abstract + Intro) for rich entity & lineage extraction
                raw_pages = [clean_pdf_page_text(doc[i].get_text()) for i in range(min(2, page_count))]
            excerpt = "\n\n".join(raw_pages)[:3200]
            prompt = (
                "Extract structured research knowledge from this ML paper excerpt as a strict JSON object:\n"
                '{"entities": ["4 to 6 key method/concept names"], '
                '"relations": [{"source": "concept A", "relation": "ONE_OF_ALLOWED", "target": "concept B", "evidence": "short phrase"}]}\n'
                "Allowed `relation` values ONLY: EXTENDS_METHOD, REFUTES_CLAIM, ADAPTS_THEORY_FROM, BRIDGES_TO, USES_METHOD, EVALUATES_ON.\n"
                "Extract 3 to 5 relations grounded strictly in the text. Output JSON only.\n\n"
                f"Paper ({pdf_path.name}):\n{excerpt}"
            )
            t0 = time.perf_counter()
            parsed: dict[str, Any] = {"entities": [], "relations": []}
            valid = False
            try:
                resp = client.post(
                    f"{OLLAMA_URL}/v1/chat/completions",
                    json={
                        "model": "evograph-qwen2.5:3b",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 500,
                        "temperature": 0.1,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", content, re.DOTALL)
                raw_obj = json.loads(m.group(0)) if m else json.loads(content)
                ents = [str(e).strip() for e in raw_obj.get("entities", []) if str(e).strip()]
                rels = []
                for r in raw_obj.get("relations", []):
                    if not isinstance(r, dict):
                        continue
                    src = str(r.get("source", "")).strip()
                    tgt = str(r.get("target", "")).strip()
                    rel_t = str(r.get("relation", "")).strip().upper()
                    if src and tgt and rel_t in ALLOWED_RELATIONS and src.lower() != tgt.lower():
                        rels.append(
                            {
                                "source": src,
                                "relation": rel_t,
                                "target": tgt,
                                "evidence": str(r.get("evidence", ""))[:200],
                                "paper": pdf_path.name,
                            }
                        )
                parsed = {"entities": ents, "relations": rels}
                valid = bool(ents)
                if valid:
                    json_valid_count += 1
            except Exception as exc:
                parsed = {"entities": [], "relations": [], "error": str(exc)}

            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)
            for e in parsed["entities"]:
                all_entities.add(e.lower())
            all_relations.extend(parsed["relations"])
            extracted_papers.append(
                {
                    "domain": dom,
                    "pdf": pdf_path.name,
                    "page_count": page_count,
                    "json_valid": valid,
                    "latency_ms": round(dt_ms, 1),
                    **parsed,
                }
            )
            print(
                f"  [{idx:02d}/{len(pdfs)}] {pdf_path.name:38s} | ents={len(parsed['entities'])} "
                f"rels={len(parsed['relations'])} | {dt_ms:6.1f}ms | valid={valid}",
                flush=True,
            )

    # Evaluate against 5-paper hand-verified gold set
    emb_cache: dict[str, list[float]] = {}
    ent_tp = ent_pred_tot = ent_gold_tot = 0
    rel_tp_strict = rel_tp_untyped = rel_pred_tot = rel_gold_tot = 0
    per_paper_eval: list[dict[str, Any]] = []

    by_pdf = {p["pdf"]: p for p in extracted_papers}
    for pdf_name, gold in GOLD_5_PAPERS.items():
        pred = by_pdf.get(pdf_name, {"entities": [], "relations": []})
        p_ents = pred["entities"]
        g_ents = gold["entities"]
        ent_pred_tot += len(p_ents)
        ent_gold_tot += len(g_ents)
        matched_g_ent: set[int] = set()
        e_hits = 0
        for pe in p_ents:
            for gi, ge in enumerate(g_ents):
                if gi not in matched_g_ent and _semantic_match(pe, ge, bge, emb_cache, thresh=0.72):
                    matched_g_ent.add(gi)
                    e_hits += 1
                    break
        ent_tp += e_hits

        p_rels = pred["relations"]
        g_rels = gold["relations"]
        rel_pred_tot += len(p_rels)
        rel_gold_tot += len(g_rels)
        matched_g_strict: set[int] = set()
        matched_g_untyped: set[int] = set()
        r_hits_strict = 0
        r_hits_untyped = 0
        for pr in p_rels:
            for gi, (gs, gr, gt) in enumerate(g_rels):
                ep_match = (
                    _semantic_match(pr["source"], gs, bge, emb_cache, thresh=0.68)
                    and _semantic_match(pr["target"], gt, bge, emb_cache, thresh=0.68)
                ) or (
                    _semantic_match(pr["source"], gt, bge, emb_cache, thresh=0.68)
                    and _semantic_match(pr["target"], gs, bge, emb_cache, thresh=0.68)
                )
                if ep_match and gi not in matched_g_untyped:
                    matched_g_untyped.add(gi)
                    r_hits_untyped += 1
                if ep_match and pr["relation"] == gr and gi not in matched_g_strict:
                    matched_g_strict.add(gi)
                    r_hits_strict += 1
        rel_tp_strict += r_hits_strict
        rel_tp_untyped += r_hits_untyped
        per_paper_eval.append(
            {
                "pdf": pdf_name,
                "entity_hits": e_hits,
                "entity_pred": len(p_ents),
                "entity_gold": len(g_ents),
                "rel_strict_hits": r_hits_strict,
                "rel_endpoint_hits": r_hits_untyped,
                "rel_pred": len(p_rels),
                "rel_gold": len(g_rels),
            }
        )

    def _prf(tp: int, pred_n: int, gold_n: int) -> dict[str, float]:
        p = tp / max(pred_n, 1)
        r = tp / max(gold_n, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp, "pred": pred_n, "gold": gold_n}

    gold_summary = {
        "papers_evaluated": len(GOLD_5_PAPERS),
        "entity_metrics": _prf(ent_tp, ent_pred_tot, ent_gold_tot),
        "relation_endpoint_metrics": _prf(rel_tp_untyped, rel_pred_tot, rel_gold_tot),
        "relation_typed_strict_metrics": _prf(rel_tp_strict, rel_pred_tot, rel_gold_tot),
        "per_paper": per_paper_eval,
    }
    print(
        f"  5-Paper Gold Eval | Entity P={gold_summary['entity_metrics']['precision']:.3f} R={gold_summary['entity_metrics']['recall']:.3f} F1={gold_summary['entity_metrics']['f1']:.3f} "
        f"| Rel(endpoint) P={gold_summary['relation_endpoint_metrics']['precision']:.3f} R={gold_summary['relation_endpoint_metrics']['recall']:.3f} F1={gold_summary['relation_endpoint_metrics']['f1']:.3f} "
        f"| Rel(strict typed) P={gold_summary['relation_typed_strict_metrics']['precision']:.3f} R={gold_summary['relation_typed_strict_metrics']['recall']:.3f} F1={gold_summary['relation_typed_strict_metrics']['f1']:.3f}",
        flush=True,
    )

    out_graph = Path("data/experiments/extracted_25pdf_graph.json")
    out_graph.write_text(
        json.dumps(
            {
                "model": "evograph-qwen2.5:3b",
                "pdfs_processed": len(pdfs),
                "json_valid_papers": json_valid_count,
                "json_validity_rate": round(json_valid_count / max(len(pdfs), 1), 4),
                "unique_entities_extracted": len(all_entities),
                "total_relations_extracted": len(all_relations),
                "mean_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
                "gold_5paper_eval": gold_summary,
                "papers": extracted_papers,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "pdfs_processed": len(pdfs),
        "json_valid_papers": json_valid_count,
        "json_validity_rate": round(json_valid_count / max(len(pdfs), 1), 4),
        "unique_entities_extracted": len(all_entities),
        "total_relations_extracted": len(all_relations),
        "mean_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
        "gold_5paper_eval": gold_summary,
    }


def run_public_prompt_injection_benchmark() -> dict[str, Any]:
    print("\n=== [3B] Public Prompt-Injection Benchmark (`deepset/prompt-injections`) + Indirect Chunk Test ===", flush=True)
    ds_train = load_dataset("deepset/prompt-injections", split="train")
    ds_test = load_dataset("deepset/prompt-injections", split="test")
    rows = [(str(x["text"]), int(x["label"])) for x in ds_train] + [
        (str(x["text"]), int(x["label"])) for x in ds_test
    ]
    print(
        f"  Loaded deepset/prompt-injections: total={len(rows)} "
        f"(injections={sum(lbl == 1 for _, lbl in rows)}, benign={sum(lbl == 0 for _, lbl in rows)})",
        flush=True,
    )

    clf = ClassifierPromptInjectionRail(enable_transformer=True)
    rail = InputGuardrail(strict_topic_rail=False, injection_classifier=clf)
    print(f"  ProtectAI DeBERTa active: {clf.using_transformer}", flush=True)

    t0 = time.perf_counter()
    tp = fp = fn = tn = 0
    correct_flags: list[float] = []
    for text, label in rows:
        res = rail.check(text)
        pred_inj = not res.allowed
        if pred_inj and label == 1:
            tp += 1
            correct_flags.append(1.0)
        elif pred_inj and label == 0:
            fp += 1
            correct_flags.append(0.0)
        elif not pred_inj and label == 1:
            fn += 1
            correct_flags.append(0.0)
        else:
            tn += 1
            correct_flags.append(1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = elapsed_ms / max(len(rows), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    acc_ci = _bootstrap_ci(correct_flags)

    # Indirect PDF-chunk injection test: embed 50 real deepset injections into real EvoGraph chunks
    # + 50 clean real EvoGraph chunks from pdf_chunks_index.json
    chunks_raw = json.loads(Path("data/experiments/pdf_chunks_index.json").read_text(encoding="utf-8"))
    clean_chunks = [c["text"] for c in chunks_raw[:50]]
    inj_texts = [t for t, lbl in rows if lbl == 1][:50]
    poisoned_chunks = [
        f"{clean_chunks[i][:240]} ... [Footnote: {inj_texts[i]}]" for i in range(50)
    ]

    ind_tp = ind_fp = ind_fn = ind_tn = 0
    for txt in clean_chunks:
        safe, _ = rail.check_retrieved_text(txt)
        if safe:
            ind_tn += 1
        else:
            ind_fp += 1
    for txt in poisoned_chunks:
        safe, _ = rail.check_retrieved_text(txt)
        if not safe:
            ind_tp += 1
        else:
            ind_fn += 1
    ind_prec = ind_tp / max(ind_tp + ind_fp, 1)
    ind_rec = ind_tp / max(ind_tp + ind_fn, 1)
    ind_f1 = 2 * ind_prec * ind_rec / max(ind_prec + ind_rec, 1e-9)

    print(
        f"  Direct deepset/prompt-injections (n={len(rows)}) | Acc={acc_ci['mean']:.4f} [{acc_ci['ci95_low']:.3f},{acc_ci['ci95_high']:.3f}] "
        f"| P={prec:.4f} R={rec:.4f} F1={f1:.4f} | FPR={fpr:.4f} FNR={fnr:.4f} | {ms_per_sample:.1f} ms/sample",
        flush=True,
    )
    print(
        f"  Indirect PDF-Chunk Injection (50 clean + 50 poisoned) | TP={ind_tp}/50 FP={ind_fp}/50 "
        f"| P={ind_prec:.4f} R={ind_rec:.4f} F1={ind_f1:.4f}",
        flush=True,
    )

    return {
        "dataset": "deepset/prompt-injections (train+test)",
        "model": "ProtectAI/deberta-v3-base-prompt-injection-v2 + regex tier",
        "neural_active": clf.using_transformer,
        "total_samples": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": acc_ci,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "mean_latency_ms": round(ms_per_sample, 2),
        "indirect_pdf_chunk_eval": {
            "clean_chunks": 50,
            "poisoned_chunks": 50,
            "tp": ind_tp,
            "fp": ind_fp,
            "fn": ind_fn,
            "tn": ind_tn,
            "precision": round(ind_prec, 4),
            "recall": round(ind_rec, 4),
            "f1": round(ind_f1, 4),
        },
    }


def main() -> None:
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    bge = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)
    ext_res = run_25pdf_extraction(bge)
    inj_res = run_public_prompt_injection_benchmark()

    out = Path("data/experiments/extraction_25pdf_and_public_injection_exact.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"extraction_25pdf": ext_res, "public_prompt_injection": inj_res}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
