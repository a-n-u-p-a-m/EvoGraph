"""Experimentation Track 5 Harness: Entity-Resolution Threshold & xgrammar vs Raw Sweeps."""

from __future__ import annotations

from pydantic import BaseModel

from evograph.ingestion.embeddings import (
    CharNgramHashEmbedder,
    EmbeddingProvider,
    cosine_similarity,
)


class EntityPairSample(BaseModel):
    """Labeled entity-resolution evaluation pair (should_merge = True for aliases/duplicates)."""

    mention_a: str
    mention_b: str
    should_merge: bool


class Track5SweepResult(BaseModel):
    """Logged metrics for a single Track 5 configuration (Experimentation Matrix Table 1)."""

    threshold_tau: float
    decoding_mode: str
    entity_precision: float
    entity_recall: float
    entity_f1: float
    duplicate_node_rate: float
    guardrail_fpr: float
    guardrail_fnr: float


DEFAULT_TRACK5_BENCHMARK: list[EntityPairSample] = [
    # True duplicates / surface variants across the 3 EvoGraph domains
    EntityPairSample(
        mention_a="Sparse Autoencoders", mention_b="Sparse Autoencoder", should_merge=True
    ),
    EntityPairSample(
        mention_a="Activation Patching", mention_b="Activation-Patching", should_merge=True
    ),
    EntityPairSample(
        mention_a="Causal Abstraction", mention_b="Causal Abstractions", should_merge=True
    ),
    EntityPairSample(
        mention_a="Graph Attention Networks", mention_b="Graph Attention Network", should_merge=True
    ),
    EntityPairSample(
        mention_a="Structural Causal Models", mention_b="Structural Causal Model", should_merge=True
    ),
    EntityPairSample(mention_a="GNN Explainer", mention_b="GNNExplainer", should_merge=True),
    EntityPairSample(
        mention_a="Do-Calculus Backdoor Adj", mention_b="Do-Calculus Backdoor", should_merge=True
    ),
    EntityPairSample(
        mention_a="Attribution Patching", mention_b="Attribution Patchings", should_merge=True
    ),
    # Distinct concepts that must NOT be falsely merged
    EntityPairSample(
        mention_a="Activation Patching", mention_b="Path Patching", should_merge=False
    ),
    EntityPairSample(
        mention_a="Sparse Autoencoders", mention_b="Sparse Feature Circuits", should_merge=False
    ),
    EntityPairSample(
        mention_a="Graph Convolutional Networks",
        mention_b="Graph Attention Networks",
        should_merge=False,
    ),
    EntityPairSample(
        mention_a="Causal Abstraction", mention_b="Causal Scrubbing", should_merge=False
    ),
    EntityPairSample(mention_a="GNN Explainer", mention_b="PGExplainer", should_merge=False),
    EntityPairSample(
        mention_a="Do-Calculus", mention_b="Invariant Risk Minimization", should_merge=False
    ),
    EntityPairSample(mention_a="Induction Heads", mention_b="IOI Circuit", should_merge=False),
    EntityPairSample(mention_a="Temporal Motifs", mention_b="Causal GNNs", should_merge=False),
]


def run_track5_entity_resolution_sweep(
    *,
    thresholds: tuple[float, ...] = (0.78, 0.85, 0.92),
    samples: list[EntityPairSample] | None = None,
    embedder: EmbeddingProvider | None = None,
    decoding_mode: str = "xgrammar",
    raw_prompt_schema_failure_rate: float = 0.0,
) -> list[Track5SweepResult]:
    """Evaluate Track 5 entity resolution across tau in {0.78, 0.85, 0.92}."""
    eval_samples = samples or DEFAULT_TRACK5_BENCHMARK
    emb = embedder or CharNgramHashEmbedder(dim=256)

    scored_pairs: list[tuple[float, bool]] = []
    for sample in eval_samples:
        sim = cosine_similarity(emb.embed(sample.mention_a), emb.embed(sample.mention_b))
        scored_pairs.append((sim, sample.should_merge))

    results: list[Track5SweepResult] = []
    for tau in thresholds:
        tp = fp = fn = tn = 0
        for sim, should_merge in scored_pairs:
            predicted_merge = sim >= tau
            if predicted_merge and should_merge:
                tp += 1
            elif predicted_merge and not should_merge:
                fp += 1
            elif not predicted_merge and should_merge:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        total_positives = tp + fn
        duplicate_node_rate = fn / total_positives if total_positives > 0 else 0.0
        guardrail_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        guardrail_fnr = min(
            1.0, (fn / total_positives if total_positives else 0.0) + raw_prompt_schema_failure_rate
        )

        results.append(
            Track5SweepResult(
                threshold_tau=tau,
                decoding_mode=decoding_mode,
                entity_precision=round(precision, 4),
                entity_recall=round(recall, 4),
                entity_f1=round(f1, 4),
                duplicate_node_rate=round(duplicate_node_rate, 4),
                guardrail_fpr=round(guardrail_fpr, 4),
                guardrail_fnr=round(guardrail_fnr, 4),
            )
        )

    return results


def log_track5_to_mlflow(
    results: list[Track5SweepResult],
    *,
    tracking_uri: str,
    experiment_name: str = "evograph-track5-extraction-rails",
) -> None:
    """Log Track 5 sweep results to MLflow when `mlflow` is installed."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    for row in results:
        run_name = f"tau_{row.threshold_tau:.2f}_{row.decoding_mode}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "threshold_tau": row.threshold_tau,
                    "decoding_mode": row.decoding_mode,
                }
            )
            mlflow.log_metrics(
                {
                    "entity_precision": row.entity_precision,
                    "entity_recall": row.entity_recall,
                    "entity_f1": row.entity_f1,
                    "duplicate_node_rate": row.duplicate_node_rate,
                    "guardrail_fpr": row.guardrail_fpr,
                    "guardrail_fnr": row.guardrail_fnr,
                }
            )
