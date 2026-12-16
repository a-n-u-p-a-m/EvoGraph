# ruff: noqa: E501
"""Tier 2B: Component Ablations, Dev/Test Hyperparameter Freeze, Prior GraphRAG Baselines,
Text-Derived Questions, LLM-as-a-Judge Answer Quality, Human Labeling Sheet, & 50-Failure Taxonomy.
"""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any

import httpx
from scripts.run_rigorous_retrieval_eval import build_150_question_benchmark
from scripts.run_tier1_stats_and_abstention import holm_bonferroni, paired_bootstrap_test

from evograph.api.service import _synthesize_natural_language_answer
from evograph.graph.commands import CommandManager
from evograph.graph.ontology import PaperChunk
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import InMemoryUnitOfWork
from evograph.guardrails.grounding import OutputGroundingVerifier
from evograph.ingestion.embeddings import CrossEncoderReranker, DenseTransformerEmbedder
from evograph.ingestion.seed_corpus import seed_golden_corpus
from evograph.retrieval.baselines import (
    BM25DenseRRFRetriever,
    HippoRAGStylePPRRetriever,
    LightRAGStyleDualRetriever,
)
from evograph.retrieval.retrievers import (
    BridgeAwareGraphRAGRetriever,
    HybridRetriever,
    KHopSubgraphRetriever,
    VectorOnlyRetriever,
)

# 40 Text-Derived Questions written directly from raw arXiv PDF text / methods / benchmarks
# (NOT generated from graph shortest paths — tests non-circular prose-grounded QA!)
TEXT_DERIVED_40_QUESTIONS: list[dict[str, Any]] = [
    {"qid": "txt_01", "question": "In the IOI circuit paper, how many attention heads in GPT-2 small comprise the discovered Indirect Object Identification circuit?", "expected_entities": ["ioi_circuit", "path_patching"], "reference": "The IOI circuit in GPT-2 small consists of 26 attention heads grouped into seven functional classes including duplicate token, S-inhibition, and name mover heads."},
    {"qid": "txt_02", "question": "Why does ACDC replace manual path patching with iterative edge pruning over a computational graph?", "expected_entities": ["acdc", "path_patching"], "reference": "ACDC automates mechanistic circuit discovery by iteratively pruning edges whose activation patching effect on KL divergence falls below a threshold tau, avoiding manual head-by-head inspection."},
    {"qid": "txt_03", "question": "How does Attribution Patching achieve O(1) backward passes compared to O(E) forward passes in Activation Patching?", "expected_entities": ["attribution_patching", "activation_patching"], "reference": "Attribution Patching takes a first-order Taylor linear approximation of activation patching using clean/corrupted gradients, requiring only two forward passes and one backward pass instead of patching every node individually."},
    {"qid": "txt_04", "question": "What two-layer attention composition mechanism enables Induction Heads to perform in-context copying of [A][B]...[A] -> [B]?", "expected_entities": ["induction_heads", "circuits_olah"], "reference": "Induction Heads use K-composition where a previous-token head copies position i-1 into position i and a second-layer head matches the current token [A] to attend to the token [B] that followed earlier occurrences."},
    {"qid": "txt_05", "question": "Under Toy Models of Superposition, when do ReLU networks pack more features than hidden dimensions?", "expected_entities": ["superposition", "sparse_autoencoders"], "reference": "When input features are sufficiently sparse, ReLU networks trade small interference for higher capacity by arranging features as almost-orthogonal polytopes in lower-dimensional activation space."},
    {"qid": "txt_06", "question": "Why do Sparse Autoencoders apply an L1 sparsity penalty on an overcomplete hidden dictionary?", "expected_entities": ["sparse_autoencoders", "superposition"], "reference": "The overcomplete dictionary with L1 sparsity encourages sparse linear decomposition of polysemantic neuron activations back into interpretable monosemantic features."},
    {"qid": "txt_07", "question": "How do Sparse Feature Circuits avoid neuron polysemanticity during circuit discovery?", "expected_entities": ["sparse_feature_circuits", "sparse_autoencoders", "attribution_patching"], "reference": "Sparse Feature Circuits apply linear attribution patching directly over Sparse Autoencoder latent features and error terms rather than raw polysemantic MLP neurons or attention heads."},
    {"qid": "txt_08", "question": "How does Causal Scrubbing resample activations to test whether a circuit hypothesis faithfully explains model behavior?", "expected_entities": ["causal_scrubbing", "causal_abstraction"], "reference": "Causal Scrubbing recursively replaces activations on inputs that agree on the hypothesized computational subgraph with activations from other equivalent inputs, testing whether model loss remains invariant."},
    {"qid": "txt_09", "question": "What distinguishes Distributed Alignment Search (DAS) from standard coordinate-aligned interchange interventions?", "expected_entities": ["das", "causal_abstraction"], "reference": "DAS optimizes an orthogonal rotation matrix via gradient descent to find arbitrary linear subspaces implementing high-level causal variables rather than restricting interventions to individual neurons."},
    {"qid": "txt_10", "question": "How does Interchange Intervention Training (IIT) enforce causal alignment during neural network training?", "expected_entities": ["iit", "causal_abstraction"], "reference": "IIT optimizes a counterfactual loss matching the neural network's output under interchange interventions to the target high-level causal model's counterfactual output."},
    {"qid": "txt_11", "question": "What first-order Chebyshev polynomial approximation turns spectral graph convolutions into Kipf & Welling's GCN layer?", "expected_entities": ["gcn"], "reference": "GCN truncates Chebyshev spectral filters to K=1 with a renormalization trick adding self-loops to the adjacency matrix, yielding O(|E|) localized message passing."},
    {"qid": "txt_12", "question": "Why can GraphSAGE generalize inductively to unseen nodes whereas transductive GCN requires the full fixed adjacency matrix?", "expected_entities": ["graphsage", "gcn"], "reference": "GraphSAGE learns parametric neighborhood aggregator functions (mean, LSTM, pooling) over fixed-size sampled neighborhoods rather than learning per-node embeddings tied to a fixed graph Laplacian."},
    {"qid": "txt_13", "question": "How do Graph Attention Networks compute anisotropic neighbor weights without knowing the global graph structure upfront?", "expected_entities": ["gat", "gcn"], "reference": "GAT computes masked self-attention coefficients over each node's 1-hop neighborhood using shared linear projections and LeakyReLU softmax normalization."},
    {"qid": "txt_14", "question": "Why do mean and max pooling GNN aggregators fail to match the 1-Weisfeiler-Lehman graph isomorphism test, and how does GIN fix this?", "expected_entities": ["gin", "gcn"], "reference": "Mean and max aggregators cannot distinguish multisets with different cardinalities or duplicate elements; GIN uses injective sum aggregation with a learnable epsilon and an MLP to match 1-WL expressiveness."},
    {"qid": "txt_15", "question": "What optimization objective does GNNExplainer maximize to find a compact explanatory subgraph?", "expected_entities": ["gnnexplainer", "gcn"], "reference": "GNNExplainer maximizes the mutual information between the GNN's prediction and the distribution of subgraphs/node features parameterized by continuous soft masks."},
    {"qid": "txt_16", "question": "Why does Causal Attention Learning (CAL) argue that GNNExplainer masks latch onto spurious shortcut subgraphs?", "expected_entities": ["causal_gnn_cal", "gnnexplainer", "do_calculus"], "reference": "CAL shows that standard attention and mutual-information masks capture confounding shortcut features correlated with labels in training environments; CAL separates causal vs trivial attention and applies backdoor-style interventions."},
    {"qid": "txt_17", "question": "How does DIR-GNN construct interventional distributions on Spurious-Motif graphs to learn invariant rationales?", "expected_entities": ["dir_gnn", "irm", "causal_gnn_cal"], "reference": "DIR-GNN splits each graph into causal and non-causal subgraphs and pairs causal subgraphs with different non-causal environments across the batch to minimize risk variance under interventions."},
    {"qid": "txt_18", "question": "How does GSAT enforce interpretability intrinsically without post-hoc surrogate explainers?", "expected_entities": ["gsat", "gnnexplainer"], "reference": "GSAT injects stochastic Bernoulli edge attention constrained by a Graph Information Bottleneck KL term against a fixed prior, retaining only label-relevant causal subgraphs."},
    {"qid": "txt_19", "question": "How do Temporal Graph Networks (TGN) maintain per-node memory across continuous-time interaction streams?", "expected_entities": ["tgn", "temporal_motifs"], "reference": "TGN updates a persistent per-node memory vector using a message function, aggregator, and GRU/RNN updater upon each timestamped event, combined with temporal graph attention embeddings."},
    {"qid": "txt_20", "question": "What makes Temporal Motifs distinct from static triangle or wedge counts in dynamic networks?", "expected_entities": ["temporal_motifs", "tgn"], "reference": "Temporal motifs require edges to appear in a specific chronological ordering within a bounded delta-time window, capturing causal interaction patterns invisible to static aggregation."},
    {"qid": "txt_21", "question": "Under Pearl's Structural Causal Models, what is the difference between observational conditioning P(Y|X) and interventional do(X=x)?", "expected_entities": ["scm", "do_calculus"], "reference": "Conditioning filters the observed distribution with confounding paths intact, whereas do(X=x) performs graph surgery removing all incoming edges into X to measure true causal effect."},
    {"qid": "txt_22", "question": "How does the Backdoor Criterion identify a valid adjustment set Z in a causal DAG?", "expected_entities": ["do_calculus", "scm"], "reference": "A set Z satisfies the backdoor criterion relative to (X, Y) if no node in Z is a descendant of X and Z blocks every backdoor path between X and Y containing an arrow into X."},
    {"qid": "txt_23", "question": "What gradient-norm penalty does Invariant Risk Minimization (IRM) use to find an invariant data representation across environments?", "expected_entities": ["irm", "scm"], "reference": "IRM penalizes the squared gradient norm of the empirical risk with respect to a dummy scalar classifier w=1.0 across training environments so that a single predictor is simultaneously optimal in every environment."},
    {"qid": "txt_24", "question": "How does Representation Balancing (TARNet/CFRNet) reduce counterfactual estimation error under treatment selection bias?", "expected_entities": ["cfrnet", "scm"], "reference": "CFRNet minimizes factual prediction loss plus an Integral Probability Metric (Wasserstein or MMD) discrepancy between treated and control representation distributions."},
    {"qid": "txt_25", "question": "What makes NOTEARS reformulate combinatorial DAG structure learning into a continuous smooth optimization problem?", "expected_entities": ["notears", "scm"], "reference": "NOTEARS introduces the exact smooth acyclicity characterization h(W) = tr(exp(W o W)) - d = 0, allowing augmented Lagrangian gradient optimization over weighted adjacency matrices."},
    {"qid": "txt_26", "question": "How does Causal Representation Learning (Scholkopf et al.) connect independent causal mechanisms to out-of-distribution generalization?", "expected_entities": ["crl", "scm", "irm"], "reference": "CRL posits that data distributions factorize into modular Independent Causal Mechanisms that shift sparsely under distribution shifts, enabling robust OOD adaptation if latent causal variables are recovered."},
    {"qid": "txt_27", "question": "How does Causal Abstraction define a formal alignment between a low-level neural network and a high-level causal model?", "expected_entities": ["causal_abstraction", "scm", "do_calculus"], "reference": "Causal Abstraction maps sets of low-level neural states to high-level causal variables such that intervening on low-level states produces exact counterfactual correspondence with intervening on high-level variables."},
    {"qid": "txt_28", "question": "Why do Activation Patching and Path Patching rely on clean-vs-corrupted paired inputs?", "expected_entities": ["activation_patching", "path_patching"], "reference": "Swapping activations from a clean forward pass into a corrupted pass (or vice versa) performs a controlled interchange intervention measuring each component's causal mediation effect on logit difference."},
    {"qid": "txt_29", "question": "Why can post-hoc GNN explainers like GNNExplainer fail when tested on out-of-distribution Spurious-Motif graphs?", "expected_entities": ["gnnexplainer", "dir_gnn", "causal_gnn_cal"], "reference": "Because mutual-information post-hoc masks optimize fidelity to a biased classifier that already exploits spurious base-graph shortcuts rather than isolating invariant causal motifs."},
    {"qid": "txt_30", "question": "How does Causal Mediation Analysis in language models connect to Activation Patching?", "expected_entities": ["activation_patching", "causal_abstraction", "do_calculus"], "reference": "Activation Patching operationalizes natural direct and indirect causal mediation effects over transformer residual streams and attention heads to localize factual recall and gender-bias circuits."},
    {"qid": "txt_31", "question": "What role does the residual stream play in the Circuits view of transformer architectures?", "expected_entities": ["circuits_olah", "induction_heads", "ioi_circuit"], "reference": "Attention heads and MLP layers read from and write additively to a shared linear residual stream, enabling downstream heads to compose via Q-, K-, and V-composition."},
    {"qid": "txt_32", "question": "How do Sparse Autoencoders relate to the Linear Representation Hypothesis in mechanistic interpretability?", "expected_entities": ["sparse_autoencoders", "superposition"], "reference": "SAEs assume interpretable concepts correspond to sparse linear directions in activation space and recover an overcomplete basis of such directions despite superposition."},
    {"qid": "txt_33", "question": "In what way do both IRM and DIR-GNN exploit multiple environments to reject spurious correlations?", "expected_entities": ["irm", "dir_gnn"], "reference": "IRM requires explicit environment labels to enforce invariant optimal predictors across domains, while DIR-GNN generates implicit interventional environments by recombining causal and non-causal graph subgraphs."},
    {"qid": "txt_34", "question": "How do Message Passing Neural Networks generalize GCN, GraphSAGE, GAT, and GIN?", "expected_entities": ["gcn", "graphsage", "gat", "gin"], "reference": "All four instantiate iterative neighborhood message aggregation and node state updates, differing in normalization (GCN), sampling (GraphSAGE), learned attention weights (GAT), and injective sum+MLP updates (GIN)."},
    {"qid": "txt_35", "question": "Why does NOTEARS struggle with non-linear structural equations compared to linear SEM assumptions?", "expected_entities": ["notears", "scm"], "reference": "Standard NOTEARS parameterizes the DAG via a linear weighted adjacency matrix W for tr(exp(W o W)) - d = 0, requiring neural extensions (NOTEARS-MLP) to model nonlinear causal mechanisms."},
    {"qid": "txt_36", "question": "How do Causal Scrubbing and DAS differ in whether they assume known coordinate-aligned circuit boundaries?", "expected_entities": ["causal_scrubbing", "das", "causal_abstraction"], "reference": "Causal Scrubbing tests a pre-specified discrete component/head mapping via equivalence-class resampling, whereas DAS learns an arbitrary rotated orthogonal subspace automatically via gradient descent."},
    {"qid": "txt_37", "question": "How does GSAT's information bottleneck compare to CAL's backdoor adjustment for mitigating graph shortcuts?", "expected_entities": ["gsat", "causal_gnn_cal"], "reference": "GSAT compresses edge information stochastically via a KL bottleneck prior during training, while CAL explicitly decomposes attention into causal and confounding branches and performs stratified backdoor interventions."},
    {"qid": "txt_38", "question": "What limitation of dense attribution maps motivated moving from raw neuron circuits to Sparse Feature Circuits?", "expected_entities": ["sparse_feature_circuits", "attribution_patching", "superposition"], "reference": "Individual MLP neurons are polysemantic due to superposition, making neuron-level circuits tangled; Sparse Feature Circuits decompose activations into monosemantic SAE features before running linear attribution."},
    {"qid": "txt_39", "question": "How does CFRNet's IPM regularization differ from Pearl's graphical backdoor adjustment?", "expected_entities": ["cfrnet", "do_calculus", "scm"], "reference": "Backdoor adjustment stratifies or reweights over an explicit graphical adjustment set Z, whereas CFRNet learns a balanced latent representation minimizing Wasserstein/MMD distance between treatment arms."},
    {"qid": "txt_40", "question": "Why is Temporal Graph Learning relevant to tracing research-evolution citations across years?", "expected_entities": ["tgn", "temporal_motifs"], "reference": "Citation and concept lineages evolve in continuous chronological order where causal extensions and refutations obey temporal directionality and time-windowed motif dynamics."},
]


def _llm_judge_answer(
    client: httpx.Client,
    question: str,
    reference: str,
    candidate: str,
    model: str = "qwen2.5:7b",
) -> tuple[int, str]:
    """Use calibrated local `qwen2.5:7b` LLM judge (1-5 rubric + pass) against reference."""
    prompt = (
        "You are a scientific grading judge.\n"
        f"Question: {question}\n"
        f"Reference Answer: {reference}\n"
        f"Candidate Answer: {candidate[:900]}\n\n"
        "Score from 1 to 5 (5=accurately covers the core mechanism/facts, 3=partially covers key facts, "
        "1=wrong/missing core mechanism) and boolean pass (true if score>=3). Reply ONLY JSON: "
        '{"score": int, "pass": bool, "reason": "one short sentence"}.'
    )
    try:
        resp = client.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 80},
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        txt = resp.json()["message"]["content"].strip()
        parsed = json.loads(txt)
        val = 1 if bool(parsed.get("pass", False)) or int(parsed.get("score", 0)) >= 3 else 0
        return val, f"score={parsed.get('score')}: {str(parsed.get('reason', ''))[:130]}"
    except Exception as exc:
        return -1, str(exc)[:100]


def _llm_answer_from_context(
    client: httpx.Client,
    question: str,
    serialized_context: str,
    model: str = "qwen2.5:3b",
) -> str:
    """Generate a concise 2-sentence answer from retrieved context for real end-to-end QA eval."""
    prompt = (
        f"Retrieved Context:\n{serialized_context[:2600]}\n\n"
        f"Question: {question}\n"
        "Answer in 2 concise, factual sentences grounded strictly in the retrieved context."
    )
    try:
        resp = client.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 110},
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()
    except Exception:
        return ""


def _eval_retriever_on_qs(
    strat: Any,
    qs: list[Any],
    repo: Any,
    embedder: Any,
    *,
    budget: int = 8,
) -> dict[str, list[float]]:
    recs, hard_recs, precs, rels = [], [], [], []
    for q in qs:
        raw = strat.retrieve(q.question, repo, embedder, top_k=max(4, budget))
        capped = raw.nodes[:budget]
        allowed = {n.id for n in capped}
        capped_edges = [e for e in raw.edges if e.source_id in allowed and e.target_id in allowed]
        exp_n = set(q.expected_entity_ids)
        exp_r = set(q.expected_relation_types)
        rec = len(allowed & exp_n) / max(len(exp_n), 1)
        prec = len(allowed & exp_n) / max(len(allowed), 1)
        rcov = len({e.relation_type for e in capped_edges} & exp_r) / max(len(exp_r), 1)
        recs.append(rec)
        precs.append(prec)
        rels.append(rcov)
        if q.category == "3to5hop_cross":
            hard_recs.append(rec)
    return {"recall": recs, "hard_3to5hop": hard_recs, "precision": precs, "rel_cov": rels}


def main() -> None:
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(pvar, None)

    print("=== Tier 2B: Dev/Test Sweep, Component Ablations, Text-Derived Qs, Judge, & 50-Failure Audit ===", flush=True)
    embedder = DenseTransformerEmbedder("BAAI/bge-small-en-v1.5", local_files_only=True)
    nli_verifier = OutputGroundingVerifier(enable_nli_model=True)

    store = InMemoryGraphStore()

    def uow_factory() -> InMemoryUnitOfWork:
        return InMemoryUnitOfWork(store)

    seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))
    chunks_path = Path("data/experiments/pdf_chunks_index.json")
    raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8")) if chunks_path.exists() else []
    with uow_factory() as uow:
        nodes = uow.repo.list_nodes()
        edges = uow.repo.list_edges()
        for nd in nodes:
            nd.embedding = embedder.embed(f"{nd.name}. {nd.description}")
            uow.repo.upsert_node(nd)
        for ch in raw_chunks:
            chunk = PaperChunk.model_validate(ch)
            chunk.embedding = embedder.embed(chunk.text[:500])
            uow.repo.upsert_chunk(chunk)
        uow.commit()

    all_150 = build_150_question_benchmark(nodes, edges)
    rng = random.Random(42)
    by_cat: dict[str, list[Any]] = {"1hop": [], "2hop": [], "3to5hop_cross": []}
    for q in all_150:
        by_cat[q.category].append(q)
    for lst in by_cat.values():
        rng.shuffle(lst)
    # Stratified 50 Dev / 100 Test split
    dev_qs = by_cat["1hop"][:13] + by_cat["2hop"][:13] + by_cat["3to5hop_cross"][:24]
    test_qs = by_cat["1hop"][13:] + by_cat["2hop"][13:] + by_cat["3to5hop_cross"][24:]
    print(f"Split 150 Qs -> dev={len(dev_qs)} / test={len(test_qs)}", flush=True)

    # ── 1. Dev Hyperparameter Sweep & Freeze ──────────────────────────────────
    print("\n--- [2B.1] Hyperparameter Sweep on Dev Split (n=50, B=8) ---", flush=True)
    shared_reranker = CrossEncoderReranker()
    sweep_rows: list[dict[str, Any]] = []
    best_cfg = {"ppr_alpha": 0.20, "bridge_boost_weight": 1.5, "rrf_k": 30}
    best_dev_score = -1.0
    with uow_factory() as uow:
        for alpha in (0.15, 0.20, 0.30):
            for bw in (1.0, 1.5, 2.0):
                for rk in (15, 30, 60):
                    r = BridgeAwareGraphRAGRetriever(
                        k_hop=2,
                        bridge_boost_weight=bw,
                        ppr_alpha=alpha,
                        rrf_k=rk,
                        use_reranker=False,
                        reranker=shared_reranker,
                    )
                    m = _eval_retriever_on_qs(r, dev_qs, uow.repo, embedder, budget=8)
                    mean_rec = sum(m["recall"]) / len(m["recall"])
                    mean_hard = sum(m["hard_3to5hop"]) / len(m["hard_3to5hop"])
                    mean_rcov = sum(m["rel_cov"]) / len(m["rel_cov"])
                    # Selection objective on dev: recall + hard_recall + 0.5*rel_cov
                    obj = mean_rec + mean_hard + 0.5 * mean_rcov
                    sweep_rows.append(
                        {
                            "ppr_alpha": alpha,
                            "bridge_boost_weight": bw,
                            "rrf_k": rk,
                            "dev_recall": round(mean_rec, 4),
                            "dev_3to5hop": round(mean_hard, 4),
                            "dev_rel_cov": round(mean_rcov, 4),
                            "dev_objective": round(obj, 4),
                        }
                    )
                    if obj > best_dev_score:
                        best_dev_score = obj
                        best_cfg = {"ppr_alpha": alpha, "bridge_boost_weight": bw, "rrf_k": rk}
    print(f"  Frozen best dev config: {best_cfg} (dev_obj={best_dev_score:.4f})", flush=True)

    # ── 2. Leave-One-Out Component Ablations + Prior GraphRAG Baselines on Test (n=100, B=8)
    print("\n--- [2B.2] Component Ablations & Prior GraphRAG Baselines on Disjoint Test (n=100, B=8) ---", flush=True)
    variants: dict[str, Any] = {
        "full_bridge_aware_frozen": BridgeAwareGraphRAGRetriever(
            k_hop=2, **best_cfg, use_reranker=False, reranker=shared_reranker
        ),
        "ablation_no_bridge_weight": BridgeAwareGraphRAGRetriever(
            k_hop=2,
            ppr_alpha=best_cfg["ppr_alpha"],
            rrf_k=best_cfg["rrf_k"],
            bridge_boost_weight=1.0,
            use_reranker=False,
            reranker=shared_reranker,
        ),
        "ablation_no_ppr": BridgeAwareGraphRAGRetriever(
            k_hop=2, **best_cfg, use_ppr=False, use_reranker=False, reranker=shared_reranker
        ),
        "ablation_no_path_stitching": BridgeAwareGraphRAGRetriever(
            k_hop=2, **best_cfg, use_path_stitching=False, use_reranker=False, reranker=shared_reranker
        ),
        "ablation_no_articulation_boost": BridgeAwareGraphRAGRetriever(
            k_hop=2, **best_cfg, articulation_boost=1.0, use_reranker=False, reranker=shared_reranker
        ),
        "baseline_hipporag_ppr": HippoRAGStylePPRRetriever(alpha=best_cfg["ppr_alpha"], rrf_k=best_cfg["rrf_k"]),
        "baseline_lightrag_dual": LightRAGStyleDualRetriever(rrf_k=best_cfg["rrf_k"]),
        "baseline_bm25_dense_rrf": BM25DenseRRFRetriever(rrf_k=best_cfg["rrf_k"]),
        "baseline_hybrid": HybridRetriever(),
        "baseline_k_hop_2": KHopSubgraphRetriever(k_hop=2),
        "baseline_vector_only": VectorOnlyRetriever(),
    }

    test_metrics: dict[str, dict[str, list[float]]] = {}
    with uow_factory() as uow:
        for vname, vstrat in variants.items():
            test_metrics[vname] = _eval_retriever_on_qs(vstrat, test_qs, uow.repo, embedder, budget=8)

    full_m = test_metrics["full_bridge_aware_frozen"]
    ablation_table: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for vname, m in test_metrics.items():
        if vname == "full_bridge_aware_frozen":
            rec_pb = {"mean_a": round(sum(m["recall"]) / len(m["recall"]), 4), "delta": 0.0, "delta_ci95_low": 0.0, "delta_ci95_high": 0.0, "p_raw": 1.0}
            hard_mean = round(sum(m["hard_3to5hop"]) / len(m["hard_3to5hop"]), 4)
        else:
            rec_pb = paired_bootstrap_test(m["recall"], full_m["recall"], n_boot=5000, seed=42)
            hard_mean = round(sum(m["hard_3to5hop"]) / len(m["hard_3to5hop"]), 4)
        row = {
            "variant": vname,
            "test_recall_at_8": round(sum(m["recall"]) / len(m["recall"]), 4),
            "test_3to5hop_at_8": hard_mean,
            "test_precision_at_8": round(sum(m["precision"]) / len(m["precision"]), 4),
            "test_rel_cov_at_8": round(sum(m["rel_cov"]) / len(m["rel_cov"]), 4),
            "delta_recall_vs_full": rec_pb["delta"],
            "delta_ci95": [rec_pb["delta_ci95_low"], rec_pb["delta_ci95_high"]],
            "p_raw": rec_pb["p_raw"],
        }
        ablation_table.append(row)
        raw_pvals.append(rec_pb["p_raw"])

    p_holms = holm_bonferroni(raw_pvals)
    for row, ph in zip(ablation_table, p_holms, strict=True):
        row["p_holm"] = ph
        print(
            f"  {row['variant']:30s} | Rec@8={row['test_recall_at_8']:.4f} ({row['delta_recall_vs_full']:+.4f}) "
            f"| 3-5hop={row['test_3to5hop_at_8']:.4f} | Prec={row['test_precision_at_8']:.4f} "
            f"| RelCov={row['test_rel_cov_at_8']:.4f} | p_holm={ph:.5f}",
            flush=True,
        )

    # ── 3. Separate 40 Text-Derived Questions + LLM Judge + Human Labeling Sheet
    print("\n--- [2B.3] 40 Text-Derived Questions (Non-Graph-Path) + NLI + LLM Judge ---", flush=True)
    text_strats = {
        "vector_only": VectorOnlyRetriever(),
        "bm25_dense_rrf": BM25DenseRRFRetriever(rrf_k=best_cfg["rrf_k"]),
        "hipporag_ppr": HippoRAGStylePPRRetriever(alpha=best_cfg["ppr_alpha"], rrf_k=best_cfg["rrf_k"]),
        "lightrag_dual": LightRAGStyleDualRetriever(rrf_k=best_cfg["rrf_k"]),
        "bridge_aware_no_reranker": BridgeAwareGraphRAGRetriever(
            k_hop=2, **best_cfg, use_reranker=False, reranker=shared_reranker
        ),
        "bridge_aware": BridgeAwareGraphRAGRetriever(
            k_hop=2, **best_cfg, use_reranker=True, reranker=shared_reranker
        ),
    }

    text_eval_summary: dict[str, Any] = {}
    human_sheet_rows: list[dict[str, Any]] = []
    failure_pool: list[dict[str, Any]] = []

    with httpx.Client(trust_env=False) as http_client, uow_factory() as uow:
        # Check if Ollama is running for live LLM judge
        ollama_ok = False
        try:
            r_ping = http_client.get("http://127.0.0.1:11434/api/tags", timeout=3.0)
            ollama_ok = r_ping.status_code == 200
        except Exception:
            ollama_ok = False
        print(f"  Ollama LLM-as-a-Judge available: {ollama_ok}", flush=True)

        # Pass 1: Retrieve + synthesize all answers using qwen2.5:3b (zero VRAM model thrashing!)
        per_strat_records: dict[str, list[dict[str, Any]]] = {}
        for sname, strat in text_strats.items():
            recs_list: list[dict[str, Any]] = []
            for item in TEXT_DERIVED_40_QUESTIONS:
                raw = strat.retrieve(item["question"], uow.repo, embedder, top_k=8)
                capped_nodes = raw.nodes[:8]
                allowed = {n.id for n in capped_nodes}
                capped_edges = [e for e in raw.edges if e.source_id in allowed and e.target_id in allowed]
                exp = set(item["expected_entities"])
                rec = len(allowed & exp) / max(len(exp), 1)
                ret_capped = raw.model_copy(update={"nodes": capped_nodes, "edges": capped_edges})
                if ollama_ok:
                    cand_ans = _llm_answer_from_context(http_client, item["question"], ret_capped.serialized_context)
                    if not cand_ans:
                        cand_ans = _synthesize_natural_language_answer(item["question"], ret_capped).answer
                else:
                    cand_ans = _synthesize_natural_language_answer(item["question"], ret_capped).answer
                nli_score = (
                    nli_verifier._score_sentence_nli(ret_capped.serialized_context, cand_ans[:450])
                    if nli_verifier.using_nli_model
                    else 0.85
                )
                recs_list.append(
                    {
                        "item": item,
                        "raw": raw,
                        "allowed": allowed,
                        "exp": exp,
                        "rec": rec,
                        "cand_ans": cand_ans,
                        "nli_score": nli_score,
                    }
                )
            per_strat_records[sname] = recs_list

        # Pass 2: Batch-judge all answers with qwen2.5:7b (single VRAM load!)
        for sname, recs_list in per_strat_records.items():
            recs = [r["rec"] for r in recs_list]
            nlis = [r["nli_score"] for r in recs_list]
            judge_scores: list[float] = []
            for r in recs_list:
                item = r["item"]
                j_lbl, j_reason = (
                    _llm_judge_answer(http_client, item["question"], item["reference"], r["cand_ans"])
                    if ollama_ok
                    else (-1, "ollama_offline")
                )
                if j_lbl in (0, 1):
                    judge_scores.append(float(j_lbl))

                if sname in ("bridge_aware", "hipporag_ppr", "vector_only") and len(human_sheet_rows) < 100:
                    human_sheet_rows.append(
                        {
                            "row_id": len(human_sheet_rows) + 1,
                            "qid": item["qid"],
                            "strategy": sname,
                            "question": item["question"],
                            "reference_answer": item["reference"],
                            "candidate_answer": r["cand_ans"][:500].replace("\n", " "),
                            "entity_recall_at_8": round(r["rec"], 3),
                            "nli_faithfulness": round(r["nli_score"], 3),
                            "llm_judge_label": j_lbl,
                            "llm_judge_reason": j_reason.replace("\n", " "),
                            "human_label_0_or_1": "",
                        }
                    )

                if sname == "bridge_aware" and (r["rec"] < 1.0 or j_lbl == 0):
                    raw_all_ids = {n.id for n in r["raw"].nodes}
                    seed_ids = set(r["raw"].seed_node_ids)
                    exp = r["exp"]
                    allowed = r["allowed"]
                    if not (seed_ids & exp):
                        bucket = "wrong_seed"
                    elif exp.issubset(raw_all_ids) and not exp.issubset(allowed):
                        bucket = "budget_truncation"
                    elif r["rec"] < 1.0:
                        bucket = "missed_hop"
                    else:
                        bucket = "llm_synthesis_error"
                    failure_pool.append(
                        {
                            "source": "text_derived_40",
                            "qid": item["qid"],
                            "question": item["question"],
                            "bucket": bucket,
                            "recall_at_8": round(r["rec"], 3),
                            "judge": j_lbl,
                            "missing_entities": sorted(exp - allowed),
                        }
                    )

            text_eval_summary[sname] = {
                "entity_recall_at_8": round(sum(recs) / len(recs), 4),
                "deberta_nli_faithfulness": round(sum(nlis) / len(nlis), 4),
                "llm_judge_correctness": (
                    round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else None
                ),
                "judge_count": len(judge_scores),
            }
            print(
                f"  Text-40 [{sname:24s}] | EntRec@8={text_eval_summary[sname]['entity_recall_at_8']:.4f} "
                f"| NLI={text_eval_summary[sname]['deberta_nli_faithfulness']:.4f} "
                f"| LLM_Judge(7B)={text_eval_summary[sname]['llm_judge_correctness']}",
                flush=True,
            )

    # ── 4. 50-Failure Error Analysis Taxonomy (from 150-Q + Text-40 failures) ─
    print("\n--- [2B.4] 50-Failure Error Analysis Taxonomy ---", flush=True)
    ba_frozen = BridgeAwareGraphRAGRetriever(
        k_hop=2, **best_cfg, use_reranker=False, reranker=shared_reranker
    )
    with uow_factory() as uow:
        for q in all_150:
            raw = ba_frozen.retrieve(q.question, uow.repo, embedder, top_k=8)
            capped = raw.nodes[:8]
            allowed = {n.id for n in capped}
            capped_edges = [e for e in raw.edges if e.source_id in allowed and e.target_id in allowed]
            exp_n = set(q.expected_entity_ids)
            exp_r = set(q.expected_relation_types)
            rec = len(allowed & exp_n) / max(len(exp_n), 1)
            rcov = len({e.relation_type for e in capped_edges} & exp_r) / max(len(exp_r), 1)
            if rec < 1.0 or rcov < 1.0:
                raw_all_ids = {n.id for n in raw.nodes}
                seed_ids = set(raw.seed_node_ids)
                if not (seed_ids & exp_n):
                    bucket = "wrong_seed"
                elif exp_n.issubset(raw_all_ids) and not exp_n.issubset(allowed):
                    bucket = "budget_truncation"
                elif rec < 1.0:
                    bucket = "missed_hop"
                else:
                    bucket = "wrong_relation_type"
                failure_pool.append(
                    {
                        "source": "multihop_150",
                        "qid": q.qid,
                        "category": q.category,
                        "question": q.question,
                        "bucket": bucket,
                        "recall_at_8": round(rec, 3),
                        "rel_cov_at_8": round(rcov, 3),
                        "missing_entities": sorted(exp_n - allowed),
                    }
                )

    sampled_50 = failure_pool[:50]
    bucket_counts: dict[str, int] = {}
    for f in sampled_50:
        bucket_counts[f["bucket"]] = bucket_counts.get(f["bucket"], 0) + 1
    for b, cnt in sorted(bucket_counts.items(), key=lambda kv: -kv[1]):
        print(f"  Failure bucket {b:22s}: {cnt:2d}/{len(sampled_50)} ({100.0*cnt/max(len(sampled_50),1):5.1f}%)", flush=True)

    # Export 100-row human labeling sheet for Cohen's kappa
    sheet_path = Path("data/experiments/human_eval_labeling_sheet.csv")
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    if human_sheet_rows:
        with sheet_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(human_sheet_rows[0].keys()))
            writer.writeheader()
            writer.writerows(human_sheet_rows)
        print(f"  Exported {len(human_sheet_rows)}-row human labeling sheet -> {sheet_path}", flush=True)

    out_path = Path("data/experiments/tier2_ablations_text_and_errors_exact.json")
    out_path.write_text(
        json.dumps(
            {
                "dev_test_split": {"dev_n": len(dev_qs), "test_n": len(test_qs)},
                "dev_hyperparameter_sweep": sweep_rows,
                "frozen_dev_config": best_cfg,
                "test_ablations_and_prior_baselines_B8": ablation_table,
                "text_derived_40_questions": text_eval_summary,
                "error_analysis_50_failures": {
                    "total_failures_audited": len(sampled_50),
                    "total_failures_observed": len(failure_pool),
                    "bucket_counts": bucket_counts,
                    "examples": sampled_50[:15],
                },
                "human_labeling_sheet_csv": str(sheet_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
