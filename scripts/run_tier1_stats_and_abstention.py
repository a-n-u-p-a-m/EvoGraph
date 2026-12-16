# ruff: noqa: E501
"""Tier 1: Paired Bootstrap + Holm-Bonferroni Stats & Calibrated Abstention (Disjoint Split + AURC).

1. Runs per-question paired bootstrap (5,000 resamples) comparing `bridge_aware` against the
   strongest baseline at each equal node budget B in {4, 8, 12} across all 150 multi-hop questions,
   applying Holm-Bonferroni multiple-testing correction across all planned comparisons.
2. Runs abstention properly on a disjoint 50/50 split (50-Q calibration split -> freeze tau* ->
   evaluate on unseen 50-Q test split, stratified 25 answerable + 25 unanswerable incl. near-domain
   ML traps each) using the EXACT `compute_relevance_abstention_score()` helper used by `service.py`,
   reporting the full Risk-Coverage curve and Area Under Risk-Coverage Curve (AURC).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from scripts.run_rigorous_retrieval_eval import (
    build_150_question_benchmark,
    build_fresh_100_abstention_set,
)

from evograph.graph.commands import CommandManager
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import InMemoryUnitOfWork
from evograph.ingestion.embeddings import DenseTransformerEmbedder
from evograph.ingestion.seed_corpus import seed_golden_corpus
from evograph.retrieval.retrievers import (
    BridgeAwareGraphRAGRetriever,
    HybridRetriever,
    KHopSubgraphRetriever,
    VectorOnlyRetriever,
    compute_relevance_abstention_score,
)


def paired_bootstrap_test(
    a_scores: list[float],
    b_scores: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test on per-question differences d_i = a_i - b_i."""
    assert len(a_scores) == len(b_scores) and len(a_scores) > 0
    diffs = [a - b for a, b in zip(a_scores, b_scores, strict=True)]
    n = len(diffs)
    obs = sum(diffs) / n
    rng = random.Random(seed)

    boot_means: list[float] = []
    # Shift diffs to zero-mean for exact null p-value distribution
    centered = [d - obs for d in diffs]
    extreme_count = 0
    for _ in range(n_boot):
        s_diff = 0.0
        s_null = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            s_diff += diffs[idx]
            s_null += centered[idx]
        boot_means.append(s_diff / n)
        if abs(s_null / n) >= abs(obs) - 1e-12:
            extreme_count += 1

    boot_means.sort()
    p_two_sided = (extreme_count + 1) / (n_boot + 1)
    return {
        "mean_a": round(sum(a_scores) / n, 4),
        "mean_b": round(sum(b_scores) / n, 4),
        "delta": round(obs, 4),
        "delta_ci95_low": round(boot_means[int(0.025 * n_boot)], 4),
        "delta_ci95_high": round(boot_means[int(0.975 * n_boot)], 4),
        "p_raw": round(p_two_sided, 6),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def compute_risk_coverage_and_aurc(
    scores: list[tuple[float, bool]],
) -> dict[str, Any]:
    """Compute Risk-Coverage curve & AURC on (confidence_score, is_answerable) pairs.

    At coverage c (answering the top-k highest-scoring queries), selective risk is the
    fraction of answered queries that were actually unanswerable (false-answer rate),
    plus we report overall error rate (wrong answer + missed answerable) at each threshold.
    """
    ordered = sorted(scores, key=lambda x: x[0], reverse=True)
    n = len(ordered)
    curve: list[dict[str, float]] = []
    false_answers = 0
    aurc_sum = 0.0
    prev_cov = 0.0
    prev_risk = 0.0

    for k, (sc, is_ans) in enumerate(ordered, start=1):
        if not is_ans:
            false_answers += 1
        cov = k / n
        selective_risk = false_answers / k
        aurc_sum += 0.5 * (prev_risk + selective_risk) * (cov - prev_cov)
        prev_cov = cov
        prev_risk = selective_risk
        if k in {5, 10, 15, 20, 25, 30, 35, 40, 45, 50} or k == n:
            curve.append(
                {
                    "k_answered": k,
                    "threshold_at_k": round(sc, 4),
                    "coverage": round(cov, 4),
                    "selective_risk": round(selective_risk, 4),
                }
            )
    return {
        "aurc": round(aurc_sum, 4),
        "oracle_aurc": round(
            sum(
                0.5
                * (
                    (max(0, (k - 1) - sum(1 for _, a in ordered if a)) / max(k - 1, 1))
                    + (max(0, k - sum(1 for _, a in ordered if a)) / k)
                )
                * (1.0 / n)
                for k in range(1, n + 1)
            ),
            4,
        ),
        "curve": curve,
    }


def main() -> None:
    print("=== Tier 1: Paired Bootstrap + Holm Correction & Calibrated Abstention (AURC) ===", flush=True)
    embedder = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)
    store = InMemoryGraphStore()

    def uow_factory() -> InMemoryUnitOfWork:
        return InMemoryUnitOfWork(store)

    seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))
    with uow_factory() as uow:
        nodes = uow.repo.list_nodes()
        edges = uow.repo.list_edges()
        # Re-embed all nodes with BGE-small-en-v1.5 neural vectors
        for nd in nodes:
            nd.embedding = embedder.embed(f"{nd.name}. {nd.description}")
            uow.repo.upsert_node(nd)
        uow.commit()

    questions = build_150_question_benchmark(nodes, edges)
    print(f"Loaded {len(questions)} evaluation questions (3-5 hop cross-domain: {sum(1 for q in questions if q.category == '3to5hop_cross')})", flush=True)

    strategies = {
        "vector_only": VectorOnlyRetriever(),
        "hybrid": HybridRetriever(),
        "k_hop_2": KHopSubgraphRetriever(k_hop=2),
        "bridge_aware": BridgeAwareGraphRAGRetriever(k_hop=2, bridge_boost_weight=1.5),
    }

    # Collect per-question scores at B in {4, 8, 12}
    per_budget: dict[str, dict[str, dict[str, list[float]]]] = {}
    with uow_factory() as uow:
        for budget in (4, 8, 12):
            bkey = f"B={budget}"
            per_budget[bkey] = {}
            for sname, strat in strategies.items():
                rec_all: list[float] = []
                rec_hard: list[float] = []
                prec_all: list[float] = []
                rel_all: list[float] = []
                for q in questions:
                    raw = strat.retrieve(q.question, uow.repo, embedder, top_k=max(4, budget))
                    capped_nodes = raw.nodes[:budget]
                    allowed = {nd.id for nd in capped_nodes}
                    capped_edges = [
                        e for e in raw.edges if e.source_id in allowed and e.target_id in allowed
                    ]
                    exp_n = set(q.expected_entity_ids)
                    exp_r = set(q.expected_relation_types)
                    rec = len(allowed & exp_n) / max(len(exp_n), 1)
                    prec = len(allowed & exp_n) / max(len(allowed), 1)
                    rcov = len({e.relation_type for e in capped_edges} & exp_r) / max(len(exp_r), 1)
                    rec_all.append(rec)
                    prec_all.append(prec)
                    rel_all.append(rcov)
                    if q.category == "3to5hop_cross":
                        rec_hard.append(rec)
                per_budget[bkey][sname] = {
                    "recall": rec_all,
                    "hard_3to5hop_recall": rec_hard,
                    "precision": prec_all,
                    "relation_coverage": rel_all,
                }

    # Paired bootstrap against STRONGEST baseline at each budget & metric + Holm-Bonferroni
    comparisons: list[dict[str, Any]] = []
    for budget in (4, 8, 12):
        bkey = f"B={budget}"
        for metric in ("recall", "hard_3to5hop_recall", "precision", "relation_coverage"):
            baselines = ["vector_only", "hybrid", "k_hop_2"]
            best_bl = max(
                baselines,
                key=lambda s: sum(per_budget[bkey][s][metric]) / len(per_budget[bkey][s][metric]),
            )
            stats = paired_bootstrap_test(
                per_budget[bkey]["bridge_aware"][metric],
                per_budget[bkey][best_bl][metric],
                n_boot=5000,
                seed=42 + budget,
            )
            comparisons.append(
                {
                    "budget": bkey,
                    "metric": metric,
                    "bridge_aware_vs": best_bl,
                    **stats,
                }
            )

    p_holms = holm_bonferroni([c["p_raw"] for c in comparisons])
    for c, ph in zip(comparisons, p_holms, strict=True):
        c["p_holm"] = ph
        c["significant_0_05"] = ph < 0.05
        print(
            f"  {c['budget']:4s} | {c['metric']:20s} | BA={c['mean_a']:.4f} vs best({c['bridge_aware_vs']:11s})={c['mean_b']:.4f} "
            f"| delta={c['delta']:+.4f} [{c['delta_ci95_low']:+.4f},{c['delta_ci95_high']:+.4f}] "
            f"| p_holm={c['p_holm']:.5f} {'*' if c['significant_0_05'] else ''}",
            flush=True,
        )

    # Part 2: Disjoint 50-Q Calibration -> 50-Q Test Abstention using EXACT production scorer
    print("\n=== [1C] Disjoint Cal/Test Abstention (Exact `service.py` Scorer + AURC) ===", flush=True)
    fresh_100 = build_fresh_100_abstention_set()
    ans_qs = [(q, is_unans) for q, is_unans in fresh_100 if not is_unans]
    unans_qs = [(q, is_unans) for q, is_unans in fresh_100 if is_unans]
    rng = random.Random(2026)
    rng.shuffle(ans_qs)
    rng.shuffle(unans_qs)

    cal_set = ans_qs[:25] + unans_qs[:25]
    test_set = ans_qs[25:] + unans_qs[25:]

    import re

    tok_re = re.compile(r"[a-z0-9]{2,}")

    def _score_set(items: list[tuple[str, bool]]) -> list[tuple[float, bool]]:
        out_s: list[tuple[float, bool]] = []
        for q_text, is_unans in items:
            q_vec = embedder.embed(q_text)
            q_toks = set(tok_re.findall(q_text.lower()))
            s = compute_relevance_abstention_score(q_vec, q_toks, nodes, embedder)
            out_s.append((s, not is_unans))
        return out_s

    cal_scored = _score_set(cal_set)
    test_scored = _score_set(test_set)

    # Select optimal tau* strictly on calibration split maximizing balanced F1
    candidate_taus = [round(0.05 + 0.01 * i, 2) for i in range(45)]
    best_tau = 0.18
    best_cal_f1 = -1.0
    for tau in candidate_taus:
        cov = sum(1 for sc, is_a in cal_scored if is_a and sc >= tau) / 25.0
        abst = sum(1 for sc, is_a in cal_scored if (not is_a) and sc < tau) / 25.0
        f1 = (2 * cov * abst / (cov + abst)) if (cov + abst) > 0 else 0.0
        if f1 > best_cal_f1:
            best_cal_f1 = f1
            best_tau = tau

    # Evaluate frozen tau* on disjoint test split
    test_cov = sum(1 for sc, is_a in test_scored if is_a and sc >= best_tau) / 25.0
    test_abst = sum(1 for sc, is_a in test_scored if (not is_a) and sc < best_tau) / 25.0
    test_f1 = (2 * test_cov * test_abst / (test_cov + test_abst)) if (test_cov + test_abst) > 0 else 0.0
    test_rc = compute_risk_coverage_and_aurc(test_scored)
    cal_rc = compute_risk_coverage_and_aurc(cal_scored)

    print(
        f"  Calibration split (n=50): selected tau*={best_tau:.2f} (cal_F1={best_cal_f1:.4f}, cal_AURC={cal_rc['aurc']:.4f})",
        flush=True,
    )
    print(
        f"  Held-out Test split (n=50) at frozen tau*={best_tau:.2f}: "
        f"Coverage={test_cov*100:.1f}% | Abstention={test_abst*100:.1f}% | Balanced_F1={test_f1:.4f} "
        f"| Test AURC={test_rc['aurc']:.4f} (oracle={test_rc['oracle_aurc']:.4f})",
        flush=True,
    )

    out_path = Path("data/experiments/tier1_paired_stats_and_abstention_exact.json")
    out_path.write_text(
        json.dumps(
            {
                "embedder": "BAAI/bge-small-en-v1.5 (384d)",
                "paired_bootstrap_holm": comparisons,
                "abstention_calibrated": {
                    "scorer": "evograph.retrieval.retrievers.compute_relevance_abstention_score (exact service.py parity)",
                    "calibration_size": len(cal_set),
                    "test_size": len(test_set),
                    "selected_tau_on_cal": best_tau,
                    "calibration_balanced_f1": round(best_cal_f1, 4),
                    "calibration_aurc": cal_rc["aurc"],
                    "test_coverage_at_tau": round(test_cov, 4),
                    "test_abstention_at_tau": round(test_abst, 4),
                    "test_balanced_f1_at_tau": round(test_f1, 4),
                    "test_risk_coverage": test_rc,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
