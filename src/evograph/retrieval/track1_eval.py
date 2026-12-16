"""Experimentation Track 1 Harness: Retrieval & Topology Ablation Matrix (MLflow-ready)."""

from __future__ import annotations

import math

from pydantic import BaseModel

from evograph.graph.repository import GraphRepository
from evograph.guardrails.grounding import OutputGroundingVerifier
from evograph.ingestion.embeddings import CharNgramHashEmbedder, EmbeddingProvider
from evograph.ingestion.seed_corpus import GOLDEN_MULTIHOP_QUESTIONS, GoldenBenchmarkQuestion
from evograph.retrieval.retrievers import (
    BridgeAwareGraphRAGRetriever,
    GraphRetrieverStrategy,
    HybridRetriever,
    KHopSubgraphRetriever,
    RetrievalResult,
    VectorOnlyRetriever,
)


class Track1AblationResult(BaseModel):
    """Primary metrics logged for Track 1 (Table 1 of EvoGraph Specification)."""

    strategy_name: str
    multihop_recall_at_k: float
    cross_domain_recall: float
    relation_coverage: float
    context_precision: float = 0.0
    ragas_faithfulness: float
    faithfulness_method: str = "grounding_verifier"
    node_budget: int | None = None
    p95_latency_ms: float


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 4)


def _apply_node_budget(ret: RetrievalResult, node_budget: int | None) -> RetrievalResult:
    """Cap retrieved nodes to a shared budget so retrievers are compared fairly."""
    if node_budget is None or len(ret.nodes) <= node_budget:
        return ret
    capped_nodes = ret.nodes[:node_budget]
    allowed_ids = {n.id for n in capped_nodes}
    capped_edges = [
        e for e in ret.edges if e.source_id in allowed_ids and e.target_id in allowed_ids
    ]
    return ret.model_copy(update={"nodes": capped_nodes, "edges": capped_edges})


def run_track1_retrieval_sweep(
    repo: GraphRepository,
    *,
    questions: list[GoldenBenchmarkQuestion] | None = None,
    embedder: EmbeddingProvider | None = None,
    top_k: int = 3,
    node_budget: int | None = None,
    verifier: OutputGroundingVerifier | None = None,
    enable_nli_model: bool = False,
) -> list[Track1AblationResult]:
    """Sweep Vector-Only vs Hybrid vs k-Hop (k in {1, 2, 3}) vs Bridge-Aware GraphRAG.

    Computes real per-answer faithfulness via `OutputGroundingVerifier` (DeBERTa-v3 NLI when
    `enable_nli_model=True`, otherwise deterministic sentence-level evidence grounding) and real
    context precision instead of any recall-derived proxy.
    """
    from evograph.api.service import _synthesize_natural_language_answer

    eval_questions = questions or GOLDEN_MULTIHOP_QUESTIONS
    emb = embedder or CharNgramHashEmbedder()
    grounding_verifier = verifier or OutputGroundingVerifier(enable_nli_model=enable_nli_model)
    method_label = (
        "deberta_v3_nli" if grounding_verifier.using_nli_model else "sentence_evidence_verifier"
    )

    strategies: list[GraphRetrieverStrategy] = [
        VectorOnlyRetriever(),
        HybridRetriever(),
        KHopSubgraphRetriever(k_hop=1),
        KHopSubgraphRetriever(k_hop=2),
        KHopSubgraphRetriever(k_hop=3),
        BridgeAwareGraphRAGRetriever(k_hop=2, bridge_boost_weight=1.5),
    ]

    effective_top_k = max(top_k, node_budget) if node_budget is not None else top_k
    results: list[Track1AblationResult] = []
    for strategy in strategies:
        entity_recalls: list[float] = []
        cross_domain_recalls: list[float] = []
        relation_coverages: list[float] = []
        context_precisions: list[float] = []
        faithfulness_scores: list[float] = []
        latencies: list[float] = []

        for q in eval_questions:
            raw_ret = strategy.retrieve(q.question, repo, emb, top_k=effective_top_k)
            ret = _apply_node_budget(raw_ret, node_budget)
            latencies.append(ret.latency_ms)

            retrieved_node_ids = {n.id for n in ret.nodes}
            expected_nodes = set(q.expected_entity_ids)
            node_recall = len(retrieved_node_ids & expected_nodes) / max(len(expected_nodes), 1)
            node_precision = len(retrieved_node_ids & expected_nodes) / max(
                len(retrieved_node_ids), 1
            )
            entity_recalls.append(node_recall)
            context_precisions.append(node_precision)
            if q.cross_domain:
                cross_domain_recalls.append(node_recall)

            retrieved_rels = {e.relation_type for e in ret.edges}
            expected_rels = set(q.expected_relation_types)
            rel_cov = len(retrieved_rels & expected_rels) / max(len(expected_rels), 1)
            relation_coverages.append(rel_cov)

            synthesized = _synthesize_natural_language_answer(q.question, ret)
            ver = grounding_verifier.verify(
                synthesized,
                ret.nodes,
                ret.edges,
                retrieved_chunks=ret.chunks,
                retrieved_claims=ret.claims,
            )
            faithfulness_scores.append(ver.grounding_score)

        mean_recall = sum(entity_recalls) / max(len(entity_recalls), 1)
        mean_cross = sum(cross_domain_recalls) / max(len(cross_domain_recalls), 1)
        mean_rel = sum(relation_coverages) / max(len(relation_coverages), 1)
        mean_prec = sum(context_precisions) / max(len(context_precisions), 1)
        mean_faith = sum(faithfulness_scores) / max(len(faithfulness_scores), 1)

        results.append(
            Track1AblationResult(
                strategy_name=strategy.name,
                multihop_recall_at_k=round(mean_recall, 4),
                cross_domain_recall=round(mean_cross, 4),
                relation_coverage=round(mean_rel, 4),
                context_precision=round(mean_prec, 4),
                ragas_faithfulness=round(mean_faith, 4),
                faithfulness_method=method_label,
                node_budget=node_budget,
                p95_latency_ms=_p95(latencies),
            )
        )

    return results


def log_track1_to_mlflow(
    results: list[Track1AblationResult],
    *,
    tracking_uri: str,
    experiment_name: str = "evograph-track1-retrieval-topology",
) -> None:
    """Log Track 1 ablation runs into MLflow."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    for row in results:
        with mlflow.start_run(run_name=row.strategy_name):
            mlflow.log_param("strategy", row.strategy_name)
            mlflow.log_metrics(
                {
                    "multihop_recall_at_k": row.multihop_recall_at_k,
                    "cross_domain_recall": row.cross_domain_recall,
                    "relation_coverage": row.relation_coverage,
                    "ragas_faithfulness": row.ragas_faithfulness,
                    "p95_latency_ms": row.p95_latency_ms,
                }
            )
