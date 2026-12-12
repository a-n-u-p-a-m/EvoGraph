"""Golden 30-paper multi-domain seed corpus and multi-hop benchmark for EvoGraph.

Covers 10 Mechanistic Interpretability, 10 GraphML, and 10 Causal AI landmark works
connected by typed evolutionary lineages and interdisciplinary bridge edges.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from evograph.graph.commands import (
    ApplyStructuralTagsCommand,
    CommandManager,
    GraphCommand,
    UpsertEdgeCommand,
    UpsertNodeCommand,
)
from evograph.graph.ontology import (
    Domain,
    EntityType,
    EvolutionaryEdge,
    GraphNode,
    QuantitativeClaim,
    RelationType,
    StructuralAnalysisResult,
)
from evograph.graph.tarjan import TarjanStructuralEngine
from evograph.graph.uow import AbstractUnitOfWork
from evograph.ingestion.embeddings import CharNgramHashEmbedder, EmbeddingProvider
from evograph.serving.schemas import ExtractedEntity, ExtractedTriplet


class SeedPaperSpec(BaseModel):
    paper_id: str
    title: str
    year: int
    domain: Domain
    abstract: str
    entities: list[ExtractedEntity] = Field(default_factory=list)
    triplets: list[ExtractedTriplet] = Field(default_factory=list)


class GoldenBenchmarkQuestion(BaseModel):
    """Multi-hop evaluation question grounded in the Golden 30-paper corpus (Phase 4 Ragas)."""

    question_id: str
    question: str
    hops: int = Field(..., ge=0, le=4)
    cross_domain: bool
    expected_entity_ids: list[str]
    expected_relation_types: list[RelationType]
    reference_answer: str
    unanswerable: bool = False
    category: str = "multihop"


def _e(
    cid: str,
    name: str,
    etype: EntityType,
    domain: Domain,
    desc: str,
    aliases: list[str] | None = None,
) -> ExtractedEntity:
    return ExtractedEntity(
        canonical_id=cid,
        name=name,
        entity_type=etype,
        domain=domain,
        description=desc,
        aliases=aliases or [],
    )


def _t(
    src: str,
    rel: RelationType,
    tgt: str,
    ev: str,
    conf: float = 0.92,
) -> ExtractedTriplet:
    return ExtractedTriplet(
        source_id=src,
        target_id=tgt,
        relation_type=rel,
        confidence=conf,
        evidence=ev,
    )


def build_golden_30_paper_corpus() -> list[SeedPaperSpec]:
    """Return the 30 curated papers across Mechanistic Interpretability, GraphML, and Causal AI."""
    mi = Domain.MECHANISTIC_INTERPRETABILITY
    gml = Domain.GRAPH_ML
    cai = Domain.CAUSAL_AI

    return [
        # ── 10 Mechanistic Interpretability Papers ────────────────────────────
        SeedPaperSpec(
            paper_id="mi_01_circuits_2020",
            title="Zoom In: An Introduction to Circuits",
            year=2020,
            domain=mi,
            abstract="Olah et al. introduce circuits as meaningful subgraphs of neural features.",
            entities=[
                _e(
                    "circuits_olah",
                    "Circuits (Olah et al.)",
                    EntityType.CONCEPT,
                    mi,
                    (
                        "Foundational framework viewing neural networks as composable feature "
                        "circuits."
                    ),
                    ["Neural Circuits"],
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_02_induction_heads_2022",
            title="In-context Learning and Induction Heads",
            year=2022,
            domain=mi,
            abstract="Olsson et al. link in-context learning phase changes to induction heads.",
            entities=[
                _e(
                    "induction_heads",
                    "Induction Heads",
                    EntityType.CIRCUIT,
                    mi,
                    "Two-layer attention head circuit implementing prefix-matching copy behavior.",
                ),
            ],
            triplets=[
                _t(
                    "induction_heads",
                    RelationType.EXTENDS_METHOD,
                    "circuits_olah",
                    "Applies circuit-level mechanistic analysis to transformer attention heads.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_03_superposition_2022",
            title="Toy Models of Superposition",
            year=2022,
            domain=mi,
            abstract="Elhage et al. show neural networks pack more features than dimensions.",
            entities=[
                _e(
                    "superposition",
                    "Superposition & Polysemanticity",
                    EntityType.CONCEPT,
                    mi,
                    "Overcomplete feature representation explaining polysemantic neurons.",
                ),
            ],
            triplets=[
                _t(
                    "superposition",
                    RelationType.REFUTES_CLAIM,
                    "circuits_olah",
                    "Challenges naive one-neuron-one-feature assumptions in early circuit views.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_04_activation_patching_2022",
            title="Locating and Editing Factual Associations in GPT (ROME)",
            year=2022,
            domain=mi,
            abstract="Meng et al. popularize causal tracing / activation patching in transformers.",
            entities=[
                _e(
                    "activation_patching",
                    "Activation Patching",
                    EntityType.METHOD,
                    mi,
                    "Causal intervention swapping clean activations into corrupted forward passes.",
                    ["Causal Tracing"],
                ),
            ],
            triplets=[
                _t(
                    "activation_patching",
                    RelationType.EXTENDS_METHOD,
                    "circuits_olah",
                    "Operationalizes circuit localization via targeted activation interventions.",
                ),
                _t(
                    "activation_patching",
                    RelationType.BRIDGES_TO,
                    "causal_abstraction",
                    "Directly implements interchange interventions from causal abstraction theory.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_05_ioi_circuit_2022",
            title="Interpretability in the Wild: a Circuit for Indirect Object Identification",
            year=2022,
            domain=mi,
            abstract="Wang et al. uncover a 26-head IOI circuit in GPT-2 using path patching.",
            entities=[
                _e(
                    "ioi_circuit",
                    "IOI Circuit",
                    EntityType.CIRCUIT,
                    mi,
                    "End-to-end circuit of name mover, S-inhibition, and backup heads in GPT-2.",
                ),
                _e(
                    "path_patching",
                    "Path Patching",
                    EntityType.METHOD,
                    mi,
                    (
                        "Targeted edge-level activation patching isolating specific "
                        "computational paths."
                    ),
                ),
            ],
            triplets=[
                _t(
                    "path_patching",
                    RelationType.EXTENDS_METHOD,
                    "activation_patching",
                    "Refines activation patching to isolate specific directed paths between heads.",
                ),
                _t(
                    "ioi_circuit",
                    RelationType.USES_METHOD,
                    "path_patching",
                    "Discovers and validates the IOI circuit via iterative path patching.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_06_acdc_2023",
            title="Towards Automated Circuit Discovery for Mechanistic Interpretability",
            year=2023,
            domain=mi,
            abstract="Conmy et al. automate circuit pruning over computational graphs via ACDC.",
            entities=[
                _e(
                    "acdc",
                    "ACDC",
                    EntityType.TOOL,
                    mi,
                    "Automated Circuit DisCovery pruning edges with negligible KL divergence.",
                ),
            ],
            triplets=[
                _t(
                    "acdc",
                    RelationType.EXTENDS_METHOD,
                    "path_patching",
                    "Automates manual edge-by-edge path patching into systematic subgraph search.",
                ),
                _t(
                    "acdc",
                    RelationType.EVALUATES_ON,
                    "ioi_circuit",
                    "Benchmarks automated circuit recovery on the IOI circuit.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_07_sae_monosemanticity_2023",
            title="Towards Monosemanticity: Decomposing Language Models With Dictionary Learning",
            year=2023,
            domain=mi,
            abstract="Bricken et al. train Sparse Autoencoders to disentangle superposed features.",
            entities=[
                _e(
                    "sparse_autoencoders",
                    "Sparse Autoencoders",
                    EntityType.METHOD,
                    mi,
                    "Overcomplete sparse dictionary learning decomposing polysemantic activations.",
                    ["SAE", "Dictionary Learning"],
                ),
            ],
            triplets=[
                _t(
                    "sparse_autoencoders",
                    RelationType.EXTENDS_METHOD,
                    "superposition",
                    "Directly resolves superposition by recovering sparse monosemantic features.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_08_attribution_patching_2023",
            title="Attribution Patching: Activation Patching At Industrial Scale",
            year=2023,
            domain=mi,
            abstract="Nanda introduces gradient-based linear approximation to activation patching.",
            entities=[
                _e(
                    "attribution_patching",
                    "Attribution Patching (EAP)",
                    EntityType.METHOD,
                    mi,
                    "First-order gradient approximation accelerating activation patching by 100x.",
                ),
            ],
            triplets=[
                _t(
                    "attribution_patching",
                    RelationType.EXTENDS_METHOD,
                    "activation_patching",
                    "Approximates exhaustive activation patching in two backward passes.",
                ),
                _t(
                    "attribution_patching",
                    RelationType.EXTENDS_METHOD,
                    "acdc",
                    "Replaces expensive per-edge forward passes inside ACDC circuit discovery.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_09_self_repair_2024",
            title="The Hydra Effect: Emergent Self-repair in Language Model Computations",
            year=2024,
            domain=mi,
            abstract="McGrath et al. reveal backup heads compensating for ablated circuit nodes.",
            entities=[
                _e(
                    "self_repair",
                    "Self-Repair & Hydra Effect",
                    EntityType.CONCEPT,
                    mi,
                    "Downstream components compensate when upstream circuit heads are ablated.",
                ),
            ],
            triplets=[
                _t(
                    "self_repair",
                    RelationType.REFUTES_CLAIM,
                    "ioi_circuit",
                    (
                        "Shows naive ablation overestimates necessity due to compensatory "
                        "backup heads."
                    ),
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="mi_10_sae_feature_circuits_2024",
            title="Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs",
            year=2024,
            domain=mi,
            abstract="Marks et al. build causal graphs directly over SAE features.",
            entities=[
                _e(
                    "sparse_feature_circuits",
                    "Sparse Feature Circuits",
                    EntityType.CIRCUIT,
                    mi,
                    "Causal subgraphs constructed directly over monosemantic SAE latent features.",
                ),
            ],
            triplets=[
                _t(
                    "sparse_feature_circuits",
                    RelationType.EXTENDS_METHOD,
                    "sparse_autoencoders",
                    "Composes SAE features into directed causal explanation graphs.",
                ),
                _t(
                    "sparse_feature_circuits",
                    RelationType.USES_METHOD,
                    "attribution_patching",
                    "Uses integrated gradient attribution patching to score feature edges.",
                ),
                _t(
                    "sparse_feature_circuits",
                    RelationType.BRIDGES_TO,
                    "gnn_explainer",
                    "Shares subgraph motif discovery objectives with GNN explanation methods.",
                ),
            ],
        ),
        # ── 10 Causal AI Papers ───────────────────────────────────────────────
        SeedPaperSpec(
            paper_id="cai_01_do_calculus_1995",
            title="Causal Diagrams for Empirical Research",
            year=1995,
            domain=cai,
            abstract="Pearl introduces do-calculus and backdoor adjustment over causal DAGs.",
            entities=[
                _e(
                    "do_calculus",
                    "Do-Calculus & Backdoor Adj.",
                    EntityType.THEORY,
                    cai,
                    "Formal algebraic rules identifying interventional distributions from DAGs.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_02_scm_2009",
            title="Causality: Models, Reasoning, and Inference",
            year=2009,
            domain=cai,
            abstract="Formalizes Structural Causal Models (SCMs) and counterfactual hierarchy.",
            entities=[
                _e(
                    "scm",
                    "Structural Causal Models",
                    EntityType.THEORY,
                    cai,
                    (
                        "Functional causal equations supporting interventional & "
                        "counterfactual queries."
                    ),
                    ["SCM"],
                ),
            ],
            triplets=[
                _t(
                    "scm",
                    RelationType.EXTENDS_METHOD,
                    "do_calculus",
                    "Unifies causal DAGs, do-calculus, and counterfactual structural equations.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_03_irm_2019",
            title="Invariant Risk Minimization",
            year=2019,
            domain=cai,
            abstract="Arjovsky et al. learn representations invariant across environments.",
            entities=[
                _e(
                    "irm",
                    "Invariant Risk Minimization",
                    EntityType.METHOD,
                    cai,
                    (
                        "Out-of-distribution generalization via environment-invariant causal "
                        "predictors."
                    ),
                ),
            ],
            triplets=[
                _t(
                    "irm",
                    RelationType.ADAPTS_THEORY_FROM,
                    "scm",
                    "Leverages invariance of causal mechanisms across interventional environments.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_04_causal_rep_2021",
            title="Toward Causal Representation Learning",
            year=2021,
            domain=cai,
            abstract="Scholkopf et al. bridge deep representation learning and causal variables.",
            entities=[
                _e(
                    "causal_rep_learning",
                    "Causal Representation Learning",
                    EntityType.CONCEPT,
                    cai,
                    "Learning high-level causal variables and mechanisms from raw observations.",
                ),
            ],
            triplets=[
                _t(
                    "causal_rep_learning",
                    RelationType.EXTENDS_METHOD,
                    "scm",
                    "Extends SCMs to latent variables inferred from high-dimensional inputs.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_05_causal_abstraction_2021",
            title="Causal Abstractions of Neural Networks",
            year=2021,
            domain=cai,
            abstract="Geiger et al. align high-level causal algorithms with neural activations.",
            entities=[
                _e(
                    "causal_abstraction",
                    "Causal Abstraction",
                    EntityType.THEORY,
                    cai,
                    (
                        "Formal alignment between high-level causal models and low-level "
                        "neural states."
                    ),
                ),
            ],
            triplets=[
                _t(
                    "causal_abstraction",
                    RelationType.ADAPTS_THEORY_FROM,
                    "do_calculus",
                    "Adapts interventional alignment from Pearl's do-calculus to neural networks.",
                ),
                _t(
                    "causal_abstraction",
                    RelationType.EXTENDS_METHOD,
                    "scm",
                    "Defines constructive abstraction mappings between low- and high-level SCMs.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_06_iit_2022",
            title="Inducing Causal Structure for Interpretable Neural Networks (IIT)",
            year=2022,
            domain=cai,
            abstract="Interchange Intervention Training trains networks to obey causal graphs.",
            entities=[
                _e(
                    "iit",
                    "Interchange Intervention Training",
                    EntityType.METHOD,
                    cai,
                    (
                        "Training objective aligning neural representations with target "
                        "causal variables."
                    ),
                ),
            ],
            triplets=[
                _t(
                    "iit",
                    RelationType.EXTENDS_METHOD,
                    "causal_abstraction",
                    "Turns passive causal abstraction testing into an active training objective.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_07_das_2023",
            title="Finding Alignments Between Interpretable Causal Variables and Distributed Nets",
            year=2023,
            domain=cai,
            abstract=(
                "Distributed Alignment Search finds rotated subspaces implementing causal vars."
            ),
            entities=[
                _e(
                    "das",
                    "Distributed Alignment Search (DAS)",
                    EntityType.METHOD,
                    cai,
                    "Gradient-based orthogonal rotation finding distributed causal subspaces.",
                ),
            ],
            triplets=[
                _t(
                    "das",
                    RelationType.EXTENDS_METHOD,
                    "causal_abstraction",
                    "Generalizes causal abstraction from axis-aligned neurons to linear subspaces.",
                ),
                _t(
                    "das",
                    RelationType.BRIDGES_TO,
                    "activation_patching",
                    "Provides rotated-subspace interchange interventions for MI circuit tests.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_08_causal_scrubbing_2022",
            title="Causal Scrubbing: A Method for Rigorously Testing Interpretability Hypotheses",
            year=2022,
            domain=cai,
            abstract="Chan et al. formalize behavior-preserving resampling tests for MI circuits.",
            entities=[
                _e(
                    "causal_scrubbing",
                    "Causal Scrubbing",
                    EntityType.METHOD,
                    cai,
                    "Equivalence-class resampling algorithm verifying circuit faithfulness.",
                ),
            ],
            triplets=[
                _t(
                    "causal_scrubbing",
                    RelationType.ADAPTS_THEORY_FROM,
                    "causal_abstraction",
                    "Specializes causal abstraction into automated resampling tests for MI.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_09_counterfactual_expl_2020",
            title="Causal Explanations and Counterfactual Recourse",
            year=2020,
            domain=cai,
            abstract="Karimi et al. distinguish interventional recourse from correlational flips.",
            entities=[
                _e(
                    "counterfactual_recourse",
                    "Counterfactual Recourse",
                    EntityType.METHOD,
                    cai,
                    "Minimal actionable interventions derived from structural causal models.",
                ),
            ],
            triplets=[
                _t(
                    "counterfactual_recourse",
                    RelationType.USES_METHOD,
                    "scm",
                    "Requires structural equations to propagate downstream variable effects.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="cai_10_causal_discovery_gnn_2020",
            title="DAG-GNN: DAG Structure Learning with Graph Neural Networks",
            year=2020,
            domain=cai,
            abstract="Yu et al. learn directed acyclic causal structures using variational GNNs.",
            entities=[
                _e(
                    "dag_gnn",
                    "DAG-GNN",
                    EntityType.ARCHITECTURE,
                    cai,
                    (
                        "Variational graph neural network learning continuous acyclicity- "
                        "constrained DAGs."
                    ),
                ),
            ],
            triplets=[
                _t(
                    "dag_gnn",
                    RelationType.ADAPTS_THEORY_FROM,
                    "scm",
                    "Encodes non-linear structural causal equations within a GNN autoencoder.",
                ),
                _t(
                    "dag_gnn",
                    RelationType.BRIDGES_TO,
                    "gcn",
                    "Adapts graph neural message passing for continuous causal DAG discovery.",
                ),
            ],
        ),
        # ── 10 GraphML Papers ─────────────────────────────────────────────────
        SeedPaperSpec(
            paper_id="gml_01_gcn_2017",
            title="Semi-Supervised Classification with Graph Convolutional Networks",
            year=2017,
            domain=gml,
            abstract="Kipf & Welling introduce first-order spectral Graph Convolutional Networks.",
            entities=[
                _e(
                    "gcn",
                    "Graph Convolutional Networks (GCN)",
                    EntityType.ARCHITECTURE,
                    gml,
                    "Foundational spectral-spatial message-passing neural architecture on graphs.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_02_graphsage_2017",
            title="Inductive Representation Learning on Large Graphs (GraphSAGE)",
            year=2017,
            domain=gml,
            abstract="Hamilton et al. enable inductive neighborhood sampling for large graphs.",
            entities=[
                _e(
                    "graphsage",
                    "GraphSAGE",
                    EntityType.ARCHITECTURE,
                    gml,
                    "Inductive graph learning via neighborhood sampling and aggregation.",
                ),
            ],
            triplets=[
                _t(
                    "graphsage",
                    RelationType.EXTENDS_METHOD,
                    "gcn",
                    "Generalizes transductive GCNs to inductive mini-batch neighborhood sampling.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_03_gat_2018",
            title="Graph Attention Networks (GAT)",
            year=2018,
            domain=gml,
            abstract="Velickovic et al. introduce masked self-attention over graph neighborhoods.",
            entities=[
                _e(
                    "gat",
                    "Graph Attention Networks (GAT)",
                    EntityType.ARCHITECTURE,
                    gml,
                    "Attention-weighted message passing assigning adaptive neighbor importance.",
                ),
            ],
            triplets=[
                _t(
                    "gat",
                    RelationType.EXTENDS_METHOD,
                    "gcn",
                    "Replaces fixed degree-normalized GCN weights with learned attention scores.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_04_gin_2019",
            title="How Powerful are Graph Neural Networks? (GIN)",
            year=2019,
            domain=gml,
            abstract="Xu et al. match 1-WL graph isomorphism expressiveness with sum aggregation.",
            entities=[
                _e(
                    "gin",
                    "Graph Isomorphism Network (GIN)",
                    EntityType.ARCHITECTURE,
                    gml,
                    "Injective multiset-sum GNN achieving maximal 1-WL expressive power.",
                ),
            ],
            triplets=[
                _t(
                    "gin",
                    RelationType.REFUTES_CLAIM,
                    "gcn",
                    "Proves mean/max aggregators in GCN/GraphSAGE cannot distinguish 1-WL graphs.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_05_gnn_explainer_2019",
            title="GNNExplainer: Generating Explanations for Graph Neural Networks",
            year=2019,
            domain=gml,
            abstract="Ying et al. identify compact subgraph masks maximizing mutual information.",
            entities=[
                _e(
                    "gnn_explainer",
                    "GNN Explainer",
                    EntityType.METHOD,
                    gml,
                    "Post-hoc mutual-information mask learning compact explanatory subgraphs.",
                ),
            ],
            triplets=[
                _t(
                    "gnn_explainer",
                    RelationType.USES_METHOD,
                    "gcn",
                    "Explains node and graph classification decisions of message-passing GNNs.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_06_pg_explainer_2020",
            title="Parameterized Explainer for Graph Neural Network (PGExplainer)",
            year=2020,
            domain=gml,
            abstract="Luo et al. amortize subgraph mask prediction across instances.",
            entities=[
                _e(
                    "pg_explainer",
                    "PGExplainer",
                    EntityType.METHOD,
                    gml,
                    "Inductive parameterized edge-mask generator for global GNN explanation.",
                ),
            ],
            triplets=[
                _t(
                    "pg_explainer",
                    RelationType.EXTENDS_METHOD,
                    "gnn_explainer",
                    (
                        "Amortizes per-instance GNNExplainer optimization into a shared "
                        "neural network."
                    ),
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_07_subgraphx_2021",
            title="On Explainability of Graph Neural Networks via Subgraph Explorations",
            year=2021,
            domain=gml,
            abstract="Yuan et al. score connected explanatory subgraphs with Monte Carlo Shapley.",
            entities=[
                _e(
                    "subgraphx",
                    "SubgraphX",
                    EntityType.METHOD,
                    gml,
                    "MCTS-driven Shapley value attribution over connected graph motifs.",
                ),
            ],
            triplets=[
                _t(
                    "subgraphx",
                    RelationType.EXTENDS_METHOD,
                    "gnn_explainer",
                    "Guarantees connected motif explanations instead of disconnected edge masks.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_08_causal_gnn_cal_2022",
            title="Causal Attention for Interpretable and Generalizable Graph Classification (CAL)",
            year=2022,
            domain=gml,
            abstract=(
                "Sui et al. apply backdoor adjustment to separate causal vs shortcut subgraphs."
            ),
            entities=[
                _e(
                    "causal_gnn_cal",
                    "Causal GNNs (CAL)",
                    EntityType.ARCHITECTURE,
                    gml,
                    "Causal attention GNN separating causal subgraphs from spurious confounders.",
                ),
            ],
            triplets=[
                _t(
                    "causal_gnn_cal",
                    RelationType.REFUTES_CLAIM,
                    "gnn_explainer",
                    "Demonstrates correlational GNN masks latch onto spurious shortcut subgraphs.",
                ),
                _t(
                    "causal_gnn_cal",
                    RelationType.ADAPTS_THEORY_FROM,
                    "do_calculus",
                    "Applies Pearl's backdoor adjustment directly inside GNN attention pooling.",
                ),
                _t(
                    "causal_gnn_cal",
                    RelationType.EXTENDS_METHOD,
                    "gat",
                    "Decomposes graph attention into causal vs trivial shortcut branches.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_09_dir_2022",
            title="Discovering Invariant Rationales for Graph Neural Networks (DIR)",
            year=2022,
            domain=gml,
            abstract="Wu et al. perform graph-level causal interventions for OOD invariance.",
            entities=[
                _e(
                    "dir_gnn",
                    "Invariant Graph Rationales (DIR)",
                    EntityType.METHOD,
                    gml,
                    (
                        "Interventional graph rationale discovery achieving distribution- "
                        "shift robustness."
                    ),
                ),
            ],
            triplets=[
                _t(
                    "dir_gnn",
                    RelationType.EXTENDS_METHOD,
                    "causal_gnn_cal",
                    "Adds explicit interventional environment mixing over causal rationales.",
                ),
                _t(
                    "dir_gnn",
                    RelationType.ADAPTS_THEORY_FROM,
                    "irm",
                    "Translates Invariant Risk Minimization into graph rationale interventions.",
                ),
            ],
        ),
        SeedPaperSpec(
            paper_id="gml_10_temporal_motifs_2023",
            title="Causal Temporal Motifs in Dynamic Interaction Graphs",
            year=2023,
            domain=gml,
            abstract="Models causal temporal motifs governing dynamic graph evolution.",
            entities=[
                _e(
                    "temporal_motifs",
                    "Temporal Motifs",
                    EntityType.CONCEPT,
                    gml,
                    "Time-ordered recurring subgraph patterns encoding causal graph dynamics.",
                ),
            ],
            triplets=[
                _t(
                    "temporal_motifs",
                    RelationType.EXTENDS_METHOD,
                    "causal_gnn_cal",
                    "Extends static causal subgraph discovery to time-evolving interaction graphs.",
                ),
                _t(
                    "temporal_motifs",
                    RelationType.BRIDGES_TO,
                    "do_calculus",
                    "Connects temporal motif intervention effects back to do-calculus.",
                ),
            ],
        ),
    ]


GOLDEN_MULTIHOP_QUESTIONS: list[GoldenBenchmarkQuestion] = [
    GoldenBenchmarkQuestion(
        question_id="q01_mi_1hop",
        question=(
            "Which method directly addresses superposition by recovering monosemantic features?"
        ),
        hops=1,
        cross_domain=False,
        expected_entity_ids=["sparse_autoencoders", "superposition"],
        expected_relation_types=[RelationType.EXTENDS_METHOD],
        reference_answer=(
            "Sparse Autoencoders extend Toy Models of Superposition by decomposing "
            "polysemantic activations into sparse monosemantic features."
        ),
    ),
    GoldenBenchmarkQuestion(
        question_id="q02_mi_2hop",
        question=(
            "Trace the methodological lineage from Olah's Circuits to Automated Circuit "
            "Discovery (ACDC) via activation and path patching."
        ),
        hops=3,
        cross_domain=False,
        expected_entity_ids=["circuits_olah", "activation_patching", "path_patching", "acdc"],
        expected_relation_types=[RelationType.EXTENDS_METHOD],
        reference_answer=(
            "Activation Patching extends Circuits, Path Patching refines Activation Patching "
            "to directed edges, and ACDC automates Path Patching for circuit discovery."
        ),
    ),
    GoldenBenchmarkQuestion(
        question_id="q03_bridge_mi_causal",
        question=(
            "How does Activation Patching in Mechanistic Interpretability connect to "
            "Pearl's Do-Calculus through Causal Abstraction?"
        ),
        hops=2,
        cross_domain=True,
        expected_entity_ids=["activation_patching", "causal_abstraction", "do_calculus"],
        expected_relation_types=[RelationType.BRIDGES_TO, RelationType.ADAPTS_THEORY_FROM],
        reference_answer=(
            "Activation Patching bridges to Causal Abstraction as an interchange intervention, "
            "and Causal Abstraction adapts interventional alignment from Pearl's Do-Calculus."
        ),
    ),
    GoldenBenchmarkQuestion(
        question_id="q04_bridge_gml_causal",
        question=(
            "Why do Causal GNNs (CAL) refute GNN Explainer, and which Causal AI theory "
            "do they adapt to remove shortcut subgraphs?"
        ),
        hops=2,
        cross_domain=True,
        expected_entity_ids=["causal_gnn_cal", "gnn_explainer", "do_calculus"],
        expected_relation_types=[RelationType.REFUTES_CLAIM, RelationType.ADAPTS_THEORY_FROM],
        reference_answer=(
            "Causal GNNs (CAL) refute GNN Explainer's correlational masks for relying on "
            "spurious shortcuts, adapting Pearl's Do-Calculus backdoor adjustment into attention."
        ),
    ),
    GoldenBenchmarkQuestion(
        question_id="q05_bridge_3domain",
        question=(
            "Explain how Sparse Feature Circuits bridge Mechanistic Interpretability to "
            "GraphML explanations and how Causal GNNs challenge those explanations using Causal AI."
        ),
        hops=3,
        cross_domain=True,
        expected_entity_ids=[
            "sparse_feature_circuits",
            "gnn_explainer",
            "causal_gnn_cal",
            "do_calculus",
        ],
        expected_relation_types=[
            RelationType.BRIDGES_TO,
            RelationType.REFUTES_CLAIM,
            RelationType.ADAPTS_THEORY_FROM,
        ],
        reference_answer=(
            "Sparse Feature Circuits bridge to GNN Explainer via shared motif discovery, "
            "while Causal GNNs (CAL) refute GNN Explainer's correlational assumptions by "
            "adapting Do-Calculus backdoor adjustment."
        ),
    ),
]


def _bq(
    qid: str,
    question: str,
    hops: int,
    cross_domain: bool,
    entities: list[str],
    rels: list[RelationType],
    ref: str,
    *,
    unanswerable: bool = False,
    category: str = "multihop",
) -> GoldenBenchmarkQuestion:
    return GoldenBenchmarkQuestion(
        question_id=qid,
        question=question,
        hops=hops,
        cross_domain=cross_domain,
        expected_entity_ids=entities,
        expected_relation_types=rels,
        reference_answer=ref,
        unanswerable=unanswerable,
        category=category,
    )


EXPANDED_BENCHMARK_QUESTIONS: list[GoldenBenchmarkQuestion] = [
    *GOLDEN_MULTIHOP_QUESTIONS,
    # ── Additional 1-Hop Factual & Methodological (9 more -> 10 total 1-hop) ──
    _bq(
        "q06_mi_1hop_induction",
        "How do Induction Heads build on Olah's Circuits framework?",
        1,
        False,
        ["induction_heads", "circuits_olah"],
        [RelationType.EXTENDS_METHOD],
        (
            "Induction Heads extend Circuits by identifying concrete two-head attention "
            "circuits driving in-context learning."
        ),
        category="1hop",
    ),
    _bq(
        "q07_mi_1hop_superposition",
        (
            "Why does Toy Models of Superposition challenge the one-neuron-one-feature "
            "assumption in Circuits?"
        ),
        1,
        False,
        ["superposition", "circuits_olah"],
        [RelationType.REFUTES_CLAIM],
        (
            "Superposition shows neural networks pack more features than dimensions, refuting "
            "strictly monosemantic single-neuron circuits."
        ),
        category="1hop",
    ),
    _bq(
        "q08_mi_1hop_self_repair",
        "How does Self-Repair challenge the conclusions of the IOI circuit analysis?",
        1,
        False,
        ["self_repair", "ioi_circuit"],
        [RelationType.REFUTES_CLAIM],
        (
            "Self-Repair demonstrates backup components compensate during ablation, refuting "
            "static completeness assumptions in IOI circuits."
        ),
        category="1hop",
    ),
    _bq(
        "q09_gml_1hop_graphsage",
        "How does GraphSAGE extend Graph Convolutional Networks for inductive learning?",
        1,
        False,
        ["graphsage", "gcn"],
        [RelationType.EXTENDS_METHOD],
        (
            "GraphSAGE extends GCN by sampling and aggregating local neighborhoods to "
            "generalize to unseen nodes."
        ),
        category="1hop",
    ),
    _bq(
        "q10_gml_1hop_gat",
        "What mechanism does Graph Attention Networks (GAT) add on top of GCN?",
        1,
        False,
        ["gat", "gcn"],
        [RelationType.EXTENDS_METHOD],
        "GAT extends GCN with learned anisotropic attention weights over graph neighbors.",
        category="1hop",
    ),
    _bq(
        "q11_gml_1hop_gin",
        "Why does Graph Isomorphism Network (GIN) refute the expressive sufficiency of GCN?",
        1,
        False,
        ["gin", "gcn"],
        [RelationType.REFUTES_CLAIM],
        (
            "GIN proves mean/max pooling in GCN fails to distinguish non-isomorphic "
            "multisets, proposing sum aggregation matching 1-WL."
        ),
        category="1hop",
    ),
    _bq(
        "q12_gml_1hop_pgexplainer",
        "How does PGExplainer improve upon GNN Explainer?",
        1,
        False,
        ["pg_explainer", "gnn_explainer"],
        [RelationType.EXTENDS_METHOD],
        (
            "PGExplainer extends GNN Explainer with a parameterized generative network "
            "producing inductive global explanations."
        ),
        category="1hop",
    ),
    _bq(
        "q13_cai_1hop_scm",
        "How do Structural Causal Models build upon Pearl's Do-Calculus?",
        1,
        False,
        ["scm", "do_calculus"],
        [RelationType.EXTENDS_METHOD],
        (
            "Structural Causal Models extend Do-Calculus into a unified functional framework "
            "for interventions and counterfactuals."
        ),
        category="1hop",
    ),
    _bq(
        "q14_cai_1hop_irm",
        "Which foundational causal framework does Invariant Risk Minimization adapt?",
        1,
        False,
        ["irm", "scm"],
        [RelationType.ADAPTS_THEORY_FROM],
        "IRM adapts invariance across interventional environments from Structural Causal Models.",
        category="1hop",
    ),
    # ── 2-Hop Evolutionary Lineages (10) ──────────────────────────────────────
    _bq(
        "q15_mi_2hop_sae_sfc",
        "Trace how Superposition led through Sparse Autoencoders to Sparse Feature Circuits.",
        2,
        False,
        ["superposition", "sparse_autoencoders", "sparse_feature_circuits"],
        [RelationType.EXTENDS_METHOD],
        (
            "Sparse Autoencoders resolve Superposition into monosemantic features, and Sparse "
            "Feature Circuits extend SAEs into causal feature graphs."
        ),
        category="2hop",
    ),
    _bq(
        "q16_mi_2hop_attr_patching",
        "How does Attribution Patching combine ideas from Activation Patching and ACDC?",
        2,
        False,
        ["attribution_patching", "activation_patching", "acdc"],
        [RelationType.EXTENDS_METHOD],
        (
            "Attribution Patching uses gradient approximations to scale both Activation "
            "Patching and ACDC circuit discovery."
        ),
        category="2hop",
    ),
    _bq(
        "q17_mi_2hop_ioi_path",
        "How did Activation Patching evolve through Path Patching to identify the IOI circuit?",
        2,
        False,
        ["activation_patching", "path_patching", "ioi_circuit"],
        [RelationType.EXTENDS_METHOD, RelationType.USES_METHOD],
        (
            "Path Patching extends Activation Patching to directed edges, which the IOI study "
            "uses to isolate indirect object identification heads."
        ),
        category="2hop",
    ),
    _bq(
        "q18_mi_2hop_acdc_ioi",
        (
            "Which circuit benchmark evaluates Automated Circuit Discovery (ACDC) and which "
            "method did ACDC automate?"
        ),
        2,
        False,
        ["acdc", "path_patching", "ioi_circuit"],
        [RelationType.EXTENDS_METHOD, RelationType.EVALUATES_ON],
        (
            "ACDC automates Path Patching and evaluates recovered subgraphs on the IOI "
            "circuit benchmark."
        ),
        category="2hop",
    ),
    _bq(
        "q19_gml_2hop_gcn_subgraphx",
        "Trace the explanation lineage from GCN through GNN Explainer to SubgraphX.",
        2,
        False,
        ["gcn", "gnn_explainer", "subgraphx"],
        [RelationType.USES_METHOD, RelationType.EXTENDS_METHOD],
        (
            "GNN Explainer explains GCN predictions with edge masks, and SubgraphX extends it "
            "using Monte Carlo tree search and Shapley values."
        ),
        category="2hop",
    ),
    _bq(
        "q20_gml_2hop_gcn_gat_cal",
        (
            "How does Causal Attention Learning (CAL) build on Graph Attention Networks "
            "derived from GCN?"
        ),
        2,
        False,
        ["gcn", "gat", "causal_gnn_cal"],
        [RelationType.EXTENDS_METHOD],
        (
            "GAT extends GCN with neighbor attention, and CAL extends GAT by separating "
            "causal and trivial attention pathways."
        ),
        category="2hop",
    ),
    _bq(
        "q21_gml_2hop_cal_dir",
        (
            "How does Discovering Invariant Rationales (DIR) build on CAL and Invariant Risk "
            "Minimization?"
        ),
        2,
        True,
        ["dir_gnn", "causal_gnn_cal", "irm"],
        [RelationType.EXTENDS_METHOD, RelationType.ADAPTS_THEORY_FROM],
        (
            "DIR extends CAL with explicit interventional environment mixing adapted from "
            "Invariant Risk Minimization."
        ),
        category="2hop",
    ),
    _bq(
        "q22_cai_2hop_do_scm_ca",
        "How does Causal Abstraction synthesize Do-Calculus and Structural Causal Models?",
        2,
        False,
        ["do_calculus", "scm", "causal_abstraction"],
        [RelationType.ADAPTS_THEORY_FROM, RelationType.EXTENDS_METHOD],
        (
            "Causal Abstraction adapts interventional alignment from Do-Calculus while "
            "extending Structural Causal Models to neural representations."
        ),
        category="2hop",
    ),
    _bq(
        "q23_cai_2hop_scm_ca_iit",
        (
            "Trace how Structural Causal Models evolved through Causal Abstraction into "
            "Interchange Intervention Training."
        ),
        2,
        False,
        ["scm", "causal_abstraction", "iit"],
        [RelationType.EXTENDS_METHOD],
        (
            "Causal Abstraction extends SCMs to neural alignments, and Interchange "
            "Intervention Training optimizes models directly for those alignments."
        ),
        category="2hop",
    ),
    _bq(
        "q24_cai_2hop_ca_scrubbing",
        "How does Causal Scrubbing adapt Causal Abstraction for mechanistic hypothesis testing?",
        2,
        False,
        ["causal_scrubbing", "causal_abstraction", "scm"],
        [RelationType.ADAPTS_THEORY_FROM, RelationType.EXTENDS_METHOD],
        (
            "Causal Scrubbing adapts Causal Abstraction's alignment framework (built on SCMs) "
            "to rigorously test circuit hypotheses via resampling."
        ),
        category="2hop",
    ),
    # ── 3-Hop & 4-Hop Deep Lineages (10) ──────────────────────────────────────
    _bq(
        "q25_mi_3hop_circuits_self_repair",
        (
            "Trace the full chain from Circuits through Activation Patching, Path Patching, "
            "IOI Circuit, to Self-Repair."
        ),
        4,
        False,
        ["circuits_olah", "activation_patching", "path_patching", "ioi_circuit", "self_repair"],
        [RelationType.EXTENDS_METHOD, RelationType.USES_METHOD, RelationType.REFUTES_CLAIM],
        (
            "Activation and Path Patching extend Circuits to discover the IOI Circuit, whose "
            "static ablation assumptions are then refuted by Self-Repair."
        ),
        category="3hop",
    ),
    _bq(
        "q26_mi_3hop_circuits_sae_sfc",
        (
            "How did Superposition's critique of Circuits lead through Sparse Autoencoders to "
            "Sparse Feature Circuits?"
        ),
        3,
        False,
        ["circuits_olah", "superposition", "sparse_autoencoders", "sparse_feature_circuits"],
        [RelationType.REFUTES_CLAIM, RelationType.EXTENDS_METHOD],
        (
            "Superposition refutes neuron-level Circuits, Sparse Autoencoders disentangle "
            "superposed features, and Sparse Feature Circuits build causal circuits over "
            "those features."
        ),
        category="3hop",
    ),
    _bq(
        "q27_mi_3hop_attr_sfc",
        "How do Activation Patching and Attribution Patching enable Sparse Feature Circuits?",
        3,
        False,
        ["activation_patching", "attribution_patching", "sparse_feature_circuits"],
        [RelationType.EXTENDS_METHOD, RelationType.USES_METHOD],
        (
            "Attribution Patching scales Activation Patching linearly via gradients, and "
            "Sparse Feature Circuits uses Attribution Patching to prune feature graphs."
        ),
        category="3hop",
    ),
    _bq(
        "q28_gml_3hop_gcn_cal_dir",
        "Trace the evolutionary path from GCN through GAT and Causal GNNs (CAL) to DIR-GNN.",
        3,
        False,
        ["gcn", "gat", "causal_gnn_cal", "dir_gnn"],
        [RelationType.EXTENDS_METHOD],
        (
            "GAT adds attention to GCN, CAL adds causal deconfounding to GAT, and DIR-GNN "
            "adds invariant rationale interventions to CAL."
        ),
        category="3hop",
    ),
    _bq(
        "q29_gml_3hop_gcn_cal_temporal",
        (
            "How does static graph learning evolve from GCN through GAT and CAL into Causal "
            "Temporal Motifs?"
        ),
        3,
        False,
        ["gcn", "gat", "causal_gnn_cal", "temporal_motifs"],
        [RelationType.EXTENDS_METHOD],
        (
            "GAT extends GCN, CAL separates causal subgraphs in GAT, and Temporal Motifs "
            "extend CAL to dynamic time-ordered interaction graphs."
        ),
        category="3hop",
    ),
    _bq(
        "q30_cai_3hop_do_scm_irm_dir",
        "Trace the theoretical thread from Pearl's Do-Calculus through SCM and IRM into DIR-GNN.",
        3,
        True,
        ["do_calculus", "scm", "irm", "dir_gnn"],
        [RelationType.EXTENDS_METHOD, RelationType.ADAPTS_THEORY_FROM],
        (
            "SCM formalizes Do-Calculus, IRM adapts SCM invariance across environments, and "
            "DIR-GNN translates IRM into causal graph rationales."
        ),
        category="3hop",
    ),
    _bq(
        "q31_cai_3hop_do_ca_das_ap",
        (
            "Trace how Pearl's Do-Calculus reaches Activation Patching via Causal Abstraction "
            "and Distributed Alignment Search."
        ),
        3,
        True,
        ["do_calculus", "causal_abstraction", "das", "activation_patching"],
        [RelationType.ADAPTS_THEORY_FROM, RelationType.EXTENDS_METHOD, RelationType.BRIDGES_TO],
        (
            "Causal Abstraction adapts Do-Calculus, DAS extends Causal Abstraction to rotated "
            "subspaces, and DAS bridges directly to Activation Patching."
        ),
        category="3hop",
    ),
    _bq(
        "q32_cai_3hop_do_scm_recourse",
        "How does Counterfactual Recourse trace back to Structural Causal Models and Do-Calculus?",
        2,
        False,
        ["do_calculus", "scm", "counterfactual_recourse"],
        [RelationType.EXTENDS_METHOD, RelationType.USES_METHOD],
        (
            "SCMs extend Do-Calculus to support counterfactual queries, which Counterfactual "
            "Recourse uses to compute minimal actionable interventions."
        ),
        category="3hop",
    ),
    _bq(
        "q33_cai_3hop_do_scm_crl",
        "How does Causal Representation Learning extend the Do-Calculus and SCM foundation?",
        2,
        False,
        ["do_calculus", "scm", "causal_rep_learning"],
        [RelationType.EXTENDS_METHOD],
        (
            "Causal Representation Learning extends SCMs (built on Do-Calculus) to discover "
            "latent causal variables from raw high-dimensional data."
        ),
        category="3hop",
    ),
    _bq(
        "q34_mi_3hop_circuits_ap_ca",
        (
            "Connect Olah's Circuits through Activation Patching to Causal Abstraction and "
            "Interchange Intervention Training."
        ),
        3,
        True,
        ["circuits_olah", "activation_patching", "causal_abstraction", "iit"],
        [RelationType.EXTENDS_METHOD, RelationType.BRIDGES_TO],
        (
            "Activation Patching extends Circuits and bridges to Causal Abstraction, which "
            "Interchange Intervention Training operationalizes during model training."
        ),
        category="3hop",
    ),
    # ── Cross-Domain Bridges (10 more -> 12+ cross-domain bridge questions) ───
    _bq(
        "q35_bridge_das_ap",
        (
            "How does Distributed Alignment Search (DAS) bridge Causal AI and Mechanistic "
            "Interpretability?"
        ),
        2,
        True,
        ["das", "causal_abstraction", "activation_patching"],
        [RelationType.EXTENDS_METHOD, RelationType.BRIDGES_TO],
        (
            "DAS extends Causal Abstraction to learned orthogonal subspaces and bridges "
            "directly to Activation Patching in mechanistic interpretability."
        ),
        category="cross_domain",
    ),
    _bq(
        "q36_bridge_dag_gnn",
        "How does DAG-GNN bridge Structural Causal Models with Graph Convolutional Networks?",
        2,
        True,
        ["dag_gnn", "scm", "gcn"],
        [RelationType.ADAPTS_THEORY_FROM, RelationType.BRIDGES_TO],
        (
            "DAG-GNN adapts Structural Causal Model DAG discovery and bridges it to Graph "
            "Convolutional Network architectures."
        ),
        category="cross_domain",
    ),
    _bq(
        "q37_bridge_temporal_do",
        "How do Temporal Motifs in dynamic graphs connect GraphML back to Pearl's Do-Calculus?",
        2,
        True,
        ["temporal_motifs", "causal_gnn_cal", "do_calculus"],
        [RelationType.EXTENDS_METHOD, RelationType.BRIDGES_TO],
        (
            "Temporal Motifs extend Causal GNNs to dynamic graphs and bridge time-ordered "
            "motif interventions to Pearl's Do-Calculus."
        ),
        category="cross_domain",
    ),
    _bq(
        "q38_bridge_sfc_gnn",
        (
            "What connects Sparse Feature Circuits in Mechanistic Interpretability to GNN "
            "Explainer in GraphML?"
        ),
        2,
        True,
        ["sparse_feature_circuits", "gnn_explainer", "sparse_autoencoders"],
        [RelationType.EXTENDS_METHOD, RelationType.BRIDGES_TO],
        (
            "Sparse Feature Circuits builds on Sparse Autoencoders and bridges to GNN Explainer "
            "through shared causal subgraph/motif discovery."
        ),
        category="cross_domain",
    ),
    _bq(
        "q39_bridge_dir_irm_cal",
        (
            "How does DIR-GNN bridge Invariant Risk Minimization from Causal AI into GraphML "
            "rationale discovery?"
        ),
        2,
        True,
        ["dir_gnn", "irm", "causal_gnn_cal"],
        [RelationType.ADAPTS_THEORY_FROM, RelationType.EXTENDS_METHOD],
        (
            "DIR-GNN translates Invariant Risk Minimization into interventional environment "
            "mixing on top of Causal GNNs (CAL)."
        ),
        category="cross_domain",
    ),
    _bq(
        "q40_bridge_3domain_ap_dag_gcn",
        (
            "How are Mechanistic Interpretability's Activation Patching and GraphML's GCN both "
            "linked to Causal AI's SCM?"
        ),
        3,
        True,
        ["activation_patching", "causal_abstraction", "scm", "dag_gnn", "gcn"],
        [RelationType.BRIDGES_TO, RelationType.EXTENDS_METHOD, RelationType.ADAPTS_THEORY_FROM],
        (
            "Activation Patching connects to SCM via Causal Abstraction, while GCN connects to "
            "SCM via DAG-GNN."
        ),
        category="cross_domain",
    ),
    _bq(
        "q41_bridge_scrubbing_ap",
        (
            "How do Causal Scrubbing and Activation Patching share a bridge through Causal "
            "Abstraction?"
        ),
        2,
        True,
        ["causal_scrubbing", "causal_abstraction", "activation_patching"],
        [RelationType.ADAPTS_THEORY_FROM, RelationType.BRIDGES_TO],
        (
            "Both Causal Scrubbing (adapting Causal Abstraction) and Activation Patching "
            "(bridging to Causal Abstraction) formalize circuit interventions via causal "
            "alignment."
        ),
        category="cross_domain",
    ),
    _bq(
        "q42_bridge_sfc_cal_do",
        (
            "Compare how Sparse Feature Circuits and Causal GNNs relate to GNN Explainer and "
            "Do-Calculus."
        ),
        3,
        True,
        ["sparse_feature_circuits", "gnn_explainer", "causal_gnn_cal", "do_calculus"],
        [RelationType.BRIDGES_TO, RelationType.REFUTES_CLAIM, RelationType.ADAPTS_THEORY_FROM],
        (
            "Sparse Feature Circuits bridges to GNN Explainer for circuit subgraph discovery, "
            "whereas CAL refutes GNN Explainer's spurious masks via Do-Calculus."
        ),
        category="cross_domain",
    ),
    _bq(
        "q43_bridge_dag_gnn_gin",
        "How does GCN serve as a hub connecting DAG-GNN in Causal AI and GIN in GraphML?",
        2,
        True,
        ["gcn", "dag_gnn", "gin"],
        [RelationType.BRIDGES_TO, RelationType.REFUTES_CLAIM],
        (
            "DAG-GNN bridges causal discovery to GCN, while GIN refutes GCN's neighborhood "
            "aggregation expressivity."
        ),
        category="cross_domain",
    ),
    _bq(
        "q44_bridge_cal_temporal_dir",
        (
            "How do DIR-GNN and Temporal Motifs both branch from Causal GNNs (CAL) into Causal "
            "AI principles?"
        ),
        3,
        True,
        ["causal_gnn_cal", "dir_gnn", "temporal_motifs", "irm", "do_calculus"],
        [RelationType.EXTENDS_METHOD, RelationType.ADAPTS_THEORY_FROM, RelationType.BRIDGES_TO],
        (
            "DIR-GNN extends CAL using IRM invariance while Temporal Motifs extend CAL to "
            "dynamic graphs bridging to Do-Calculus."
        ),
        category="cross_domain",
    ),
    # ── Temporal Evolution & Global Thematic Queries (6) ──────────────────────
    _bq(
        "q45_temporal_mi_2020_2024",
        (
            "How did Mechanistic Interpretability evolve from 2020 to 2024 from Circuits to "
            "Sparse Feature Circuits?"
        ),
        3,
        False,
        ["circuits_olah", "superposition", "sparse_autoencoders", "sparse_feature_circuits"],
        [RelationType.REFUTES_CLAIM, RelationType.EXTENDS_METHOD],
        (
            "From 2020 Circuits to 2022 Superposition, 2023 Sparse Autoencoders, and 2024 "
            "Sparse Feature Circuits, MI shifted from single neurons to sparse monosemantic "
            "feature circuits."
        ),
        category="temporal",
    ),
    _bq(
        "q46_temporal_gml_2017_2023",
        (
            "How did GraphML evolve between 2017 and 2023 from spectral GCNs to causal temporal "
            "motifs?"
        ),
        3,
        False,
        ["gcn", "gat", "causal_gnn_cal", "temporal_motifs"],
        [RelationType.EXTENDS_METHOD],
        (
            "GraphML progressed from 2017 GCN to 2018 GAT, 2022 Causal Attention Learning "
            "(CAL), and 2023 Causal Temporal Motifs."
        ),
        category="temporal",
    ),
    _bq(
        "q47_temporal_causal_1995_2023",
        (
            "Summarize the chronological evolution of Causal AI from 1995 Do-Calculus to 2023 "
            "Distributed Alignment Search."
        ),
        3,
        False,
        ["do_calculus", "scm", "causal_abstraction", "das"],
        [RelationType.EXTENDS_METHOD, RelationType.ADAPTS_THEORY_FROM],
        (
            "Causal AI progressed from 1995 Do-Calculus to 2009 SCMs, 2021 Causal Abstraction, "
            "and 2023 Distributed Alignment Search."
        ),
        category="temporal",
    ),
    _bq(
        "q48_thematic_refutations",
        (
            "What are the major scientific refutations across Mechanistic Interpretability and "
            "GraphML?"
        ),
        2,
        True,
        ["superposition", "self_repair", "gin", "causal_gnn_cal"],
        [RelationType.REFUTES_CLAIM],
        (
            "Key refutations include Superposition refuting single-neuron Circuits, Self-Repair "
            "challenging IOI completeness, GIN refuting GCN expressivity, and CAL refuting "
            "correlational GNN Explainer masks."
        ),
        category="global_thematic",
    ),
    _bq(
        "q49_thematic_explainability",
        (
            "Compare graph explainability methods including GNN Explainer, PGExplainer, "
            "SubgraphX, and CAL."
        ),
        2,
        False,
        ["gnn_explainer", "pg_explainer", "subgraphx", "causal_gnn_cal"],
        [RelationType.EXTENDS_METHOD, RelationType.REFUTES_CLAIM],
        (
            "PGExplainer and SubgraphX extend GNN Explainer for global and Shapley-based "
            "explanations, while CAL refutes GNN Explainer's reliance on spurious shortcut "
            "correlations."
        ),
        category="global_thematic",
    ),
    _bq(
        "q50_thematic_interventions",
        "Which methods operationalize interventional analysis across neural networks and graphs?",
        2,
        True,
        ["activation_patching", "causal_abstraction", "iit", "dir_gnn"],
        [RelationType.BRIDGES_TO, RelationType.EXTENDS_METHOD],
        (
            "Activation Patching, Causal Abstraction, Interchange Intervention Training, and "
            "DIR-GNN all operationalize interventions to isolate causal mechanisms."
        ),
        category="global_thematic",
    ),
    # ── Unanswerable / Negative Abstention Queries (10) ───────────────────────
    _bq(
        "q51_neg_quantum_gravity",
        "How does loop quantum gravity resolve Hawking radiation entropy in black hole firewalls?",
        0,
        False,
        [],
        [],
        (
            "Abstain: outside EvoGraph's indexed Mechanistic Interpretability, GraphML, and "
            "Causal AI literature."
        ),
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q52_neg_crispr",
        (
            "Which CRISPR-Cas13 prime editing enzymes minimize off-target RNA cleavage in "
            "zebrafish embryos?"
        ),
        0,
        False,
        [],
        [],
        "Abstain: CRISPR gene editing is not present in the indexed graph.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q53_neg_fusion_tokamak",
        "How does ITER superconducting magnet cooling mitigate plasma disruption instabilities?",
        0,
        False,
        [],
        [],
        "Abstain: nuclear fusion plasma physics is not supported by retrieved evidence.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q54_neg_medieval_history",
        (
            "What economic reforms did the Byzantine Empire introduce during the Macedonian "
            "Renaissance?"
        ),
        0,
        False,
        [],
        [],
        "Abstain: medieval Byzantine history is absent from EvoGraph's knowledge graph.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q55_neg_protein_folding",
        (
            "How does AlphaFold 3 diffusion head predict covalent ligand binding affinities in "
            "ribosomes?"
        ),
        0,
        False,
        [],
        [],
        "Abstain: AlphaFold 3 structural biology is not in the indexed 30-paper seed corpus.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q56_neg_blockchain_zk",
        "How do PLONK zero-knowledge rollups reduce Ethereum calldata gas fees?",
        0,
        False,
        [],
        [],
        "Abstain: blockchain cryptography is not indexed in EvoGraph.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q57_neg_exoplanets",
        "What atmospheric biosignatures did JWST detect on exoplanet K2-18b?",
        0,
        False,
        [],
        [],
        "Abstain: exoplanet spectroscopy is not represented in the knowledge graph.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q58_neg_autonomous_lidar",
        "How does solid-state FMCW LiDAR mitigate fog scattering in highway autonomous trucks?",
        0,
        False,
        [],
        [],
        "Abstain: LiDAR sensor optics are outside the indexed corpus.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q59_neg_microeconomics",
        "How do Vickrey-Clarke-Groves spectrum auctions prevent bidder collusion in 5G licensing?",
        0,
        False,
        [],
        [],
        "Abstain: auction theory is not covered by the retrieved corpus.",
        unanswerable=True,
        category="unanswerable",
    ),
    _bq(
        "q60_neg_battery_chemistry",
        "How do sulfide solid-state electrolytes suppress lithium dendrite formation in EV cells?",
        0,
        False,
        [],
        [],
        "Abstain: battery electrochemistry is not indexed in EvoGraph.",
        unanswerable=True,
        category="unanswerable",
    ),
]


GOLDEN_QUANTITATIVE_CLAIMS: list[QuantitativeClaim] = [
    QuantitativeClaim(
        claim_id="claim_sae_monosemantic_2023",
        entity_id="sparse_autoencoders",
        paper_id="mi_07_sparse_autoencoders_2023",
        statement=(
            "Dictionary learning recovers interpretable monosemantic features from "
            "polysemantic MLP activations with ~70% human interpretability score."
        ),
        dataset="One-Layer Transformer MLP",
        metric="Feature Interpretability",
        value="~70%",
    ),
    QuantitativeClaim(
        claim_id="claim_eap_speedup_2023",
        entity_id="attribution_patching",
        paper_id="mi_08_attribution_patching_2023",
        statement=(
            "Edge Attribution Patching matches or outperforms ACDC circuit recovery "
            "on IOI using only 2 forward + 1 backward pass (>100x speedup)."
        ),
        dataset="IOI (GPT-2 Small)",
        metric="Circuit Discovery Speedup",
        value=">100x",
    ),
    QuantitativeClaim(
        claim_id="claim_self_repair_2024",
        entity_id="self_repair",
        paper_id="mi_09_self_repair_2024",
        statement=(
            "Backup Name Mover Heads recover up to 35% of ablated logit difference "
            "during naive IOI head ablation, refuting static necessity assumptions."
        ),
        dataset="IOI (GPT-2 Small)",
        metric="Logit Recovery After Ablation",
        value="35%",
    ),
    QuantitativeClaim(
        claim_id="claim_gin_wl_2019",
        entity_id="gin",
        paper_id="gml_04_gin_2019",
        statement=(
            "Sum aggregation in GIN matches 1-WL isomorphism power, improving graph "
            "classification accuracy over GCN/GraphSAGE by up to 8.6% on social graphs."
        ),
        dataset="COLLAB / MUTAG / IMDB",
        metric="Graph Classification Gain vs GCN",
        value="+8.6%",
    ),
    QuantitativeClaim(
        claim_id="claim_cal_ood_2022",
        entity_id="causal_gnn_cal",
        paper_id="gml_08_causal_gnn_cal_2022",
        statement=(
            "Causal Attention Learning mitigates shortcut subgraphs via backdoor "
            "adjustment, improving OOD generalization over GNN Explainer/GAT by 12.4%."
        ),
        dataset="MNIST-75sp / Spurious-Motif",
        metric="OOD Accuracy Gain",
        value="+12.4%",
    ),
    QuantitativeClaim(
        claim_id="claim_dir_invariance_2022",
        entity_id="dir_gnn",
        paper_id="gml_09_dir_gnn_2022",
        statement=(
            "Interventional rationale mixing in DIR-GNN yields up to 18.2% higher OOD "
            "accuracy under severe spurious graph correlation shifts."
        ),
        dataset="Spurious-Motif (b=0.9)",
        metric="OOD Generalization Gain",
        value="+18.2%",
    ),
    QuantitativeClaim(
        claim_id="claim_das_alignment_2023",
        entity_id="das",
        paper_id="cai_07_das_2023",
        statement=(
            "Distributed Alignment Search achieves >94% interchange intervention "
            "accuracy on rotated neural subspaces where axis-aligned probes fail."
        ),
        dataset="Hierarchical Equality / Price Tagging",
        metric="Interchange Intervention Accuracy",
        value=">94%",
    ),
]


def seed_golden_corpus(
    *,
    uow_factory: Callable[[], AbstractUnitOfWork],
    command_manager: CommandManager,
    embedder: EmbeddingProvider | None = None,
    tarjan_engine: TarjanStructuralEngine | None = None,
) -> StructuralAnalysisResult:
    """Populate Neo4j or InMemory store with the Golden 30-paper graph and run Tarjan tagging."""
    emb = embedder or CharNgramHashEmbedder()
    tarjan = tarjan_engine or TarjanStructuralEngine()
    corpus = build_golden_30_paper_corpus()

    node_cmds: list[GraphCommand] = []
    edge_cmds: list[GraphCommand] = []

    for paper in corpus:
        for ent in paper.entities:
            node = GraphNode(
                id=ent.canonical_id,
                name=ent.name,
                entity_type=ent.entity_type,
                domain=ent.domain,
                description=ent.description,
                year=paper.year,
                source_papers=[paper.paper_id],
                aliases=ent.aliases,
                embedding=emb.embed(f"{ent.name} {ent.description}"),
            )
            node_cmds.append(UpsertNodeCommand(node))

    # Commit all nodes first so cross-paper edges satisfy endpoint referential integrity.
    command_manager.execute_batch(node_cmds)

    for paper in corpus:
        for trip in paper.triplets:
            edge = EvolutionaryEdge(
                source_id=trip.source_id,
                target_id=trip.target_id,
                relation_type=trip.relation_type,
                confidence=trip.confidence,
                evidence=trip.evidence,
                source_paper=paper.paper_id,
            )
            edge_cmds.append(UpsertEdgeCommand(edge))

    if edge_cmds:
        command_manager.execute_batch(edge_cmds)

    with uow_factory() as uow:
        for claim in GOLDEN_QUANTITATIVE_CLAIMS:
            uow.repo.upsert_claim(claim)
        uow.commit()
        all_nodes = uow.repo.list_nodes()
        all_edges = uow.repo.list_edges()

    analysis = tarjan.analyze(all_nodes, all_edges)
    command_manager.execute_batch([ApplyStructuralTagsCommand(analysis)])
    return analysis
