"""Output grounding guardrail: citation integrity + sentence-level NLI/evidence verification."""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from evograph.graph.ontology import EvolutionaryEdge, GraphNode, PaperChunk, QuantitativeClaim
from evograph.serving.schemas import GroundedAnswerOutput

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\*\(\[])")
_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+.*$")
_CITATION_MARKER_RE = re.compile(r"\[\d+\]")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "are",
        "was",
        "were",
        "into",
        "how",
        "does",
        "which",
        "their",
        "they",
        "have",
        "has",
        "using",
        "via",
        "over",
        "between",
        "across",
        "these",
        "those",
        "such",
        "also",
        "while",
        "where",
        "when",
        "about",
        "through",
        "direct",
        "synthesis",
        "evolutionary",
        "lineage",
        "interdisciplinary",
        "bridges",
        "supporting",
        "evidence",
        "indexed",
        "papers",
        "broader",
        "research",
        "landscape",
        "core",
        "relevant",
        "retrieved",
        "subgraph",
        "centers",
        "builds",
        "upon",
        "challenges",
        "refutes",
        "adapts",
        "theoretical",
        "foundations",
        "crosses",
        "domain",
        "evaluates",
        "reuses",
        "applies",
        "connects",
        "shows",
        "introduced",
        "methodological",
        "relationships",
        "specifically",
        "paper",
        "section",
        "page",
        "cluster",
        "spanning",
        "more",
        "than",
        "within",
        "under",
        "both",
        "each",
        "only",
        "been",
        "being",
        "can",
        "not",
        "but",
        "empirical",
        "quantitative",
        "comparison",
        "comparisons",
        "benchmark",
        "dataset",
        "metric",
        "finding",
        "method",
    }
)


class GroundingVerificationResult(BaseModel):
    is_grounded: bool
    grounding_score: float = Field(..., ge=0.0, le=1.0)
    citation_validity_ratio: float = Field(..., ge=0.0, le=1.0)
    lexical_support_ratio: float = Field(..., ge=0.0, le=1.0)
    sentence_grounding_scores: list[float] = Field(default_factory=list)
    unverified_sentences: list[str] = Field(default_factory=list)
    chunk_citations_verified: int = 0
    verification_method: str = "sentence_lexical_nli"
    ungrounded_entity_ids: list[str] = Field(default_factory=list)
    ungrounded_edge_ids: list[str] = Field(default_factory=list)
    abstain_recommended: bool = False


class OutputGroundingVerifier:
    """Verifies that generated answers cite only retrieved nodes/edges and stay faithful
    sentence-by-sentence against retrieved graph nodes, edges, and full-text PDF chunks.
    """

    def __init__(
        self,
        *,
        min_grounding_score: float = 0.80,
        min_sentence_support: float = 0.30,
        enable_nli_model: bool = True,
        nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
    ) -> None:
        self._min_grounding_score = min_grounding_score
        self._min_sentence_support = min_sentence_support
        self._nli_model_name = nli_model_name
        self._nli_tokenizer: Any = None
        self._nli_model: Any = None
        self._using_nli = False

        if enable_nli_model:
            self._try_load_cached_nli()

    @property
    def using_nli_model(self) -> bool:
        return self._using_nli

    def _try_load_cached_nli(self) -> None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._nli_tokenizer = AutoTokenizer.from_pretrained(
                self._nli_model_name, local_files_only=True
            )
            self._nli_model = AutoModelForSequenceClassification.from_pretrained(
                self._nli_model_name, local_files_only=True
            )
            self._nli_model.eval()
            self._using_nli = True
            logger.info("Loaded cached NLI grounding verifier: %s", self._nli_model_name)
        except Exception:
            self._using_nli = False

    def _extract_prose_sentences(self, answer: str) -> list[str]:
        """Strip Markdown headings/decorators and split into checkable declarative sentences."""
        clean_lines: list[str] = []
        for raw_line in answer.splitlines():
            line = raw_line.strip()
            if not line or _MARKDOWN_HEADING_RE.match(line):
                continue
            if (
                line.startswith("|")
                and set(line.replace("|", "").replace("-", "").strip()) == set()
            ):
                continue
            line = re.sub(r"^[-*•]\s+", "", line)
            line = line.replace("**", "").replace("`", "").replace("|", " ")
            clean_lines.append(line)

        sentences: list[str] = []
        for line in clean_lines:
            for part in _SENTENCE_SPLIT_RE.split(line):
                s = part.strip()
                if len(s) >= 20:
                    sentences.append(s)
        return sentences

    def _score_sentence_nli(self, premise: str, hypothesis: str) -> float:
        """Compute entailment probability P(entailment | premise, hypothesis) via DeBERTa NLI."""
        import torch

        encoded = self._nli_tokenizer(
            premise[:1800],
            hypothesis[:400],
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self._nli_model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[0]
            # cross-encoder/nli-deberta-v3-small label order: [contradiction, entailment, neutral]
            entail_prob = float(probs[1].item()) if probs.shape[0] >= 2 else float(probs[-1].item())
        return max(0.0, min(1.0, entail_prob))

    def verify(
        self,
        output: GroundedAnswerOutput,
        retrieved_nodes: list[GraphNode],
        retrieved_edges: list[EvolutionaryEdge],
        *,
        retrieved_chunks: list[PaperChunk] | None = None,
        retrieved_claims: list[QuantitativeClaim] | None = None,
    ) -> GroundingVerificationResult:
        if output.abstained:
            return GroundingVerificationResult(
                is_grounded=True,
                grounding_score=1.0,
                citation_validity_ratio=1.0,
                lexical_support_ratio=1.0,
                sentence_grounding_scores=[1.0],
                unverified_sentences=[],
                chunk_citations_verified=0,
                verification_method="abstention_pass",
                abstain_recommended=False,
            )

        chunks = retrieved_chunks or []
        claims = retrieved_claims or []
        valid_node_ids = {n.id for n in retrieved_nodes}
        valid_edge_ids = {e.id for e in retrieved_edges}

        ungrounded_entities: list[str] = []
        ungrounded_edges: list[str] = []
        total_refs = 0
        valid_refs = 0

        for ref in output.citations:
            total_refs += 1
            if ref.entity_id in valid_node_ids:
                valid_refs += 1
            else:
                ungrounded_entities.append(ref.entity_id)

            if ref.edge_id is not None:
                total_refs += 1
                if ref.edge_id in valid_edge_ids:
                    valid_refs += 1
                else:
                    ungrounded_edges.append(ref.edge_id)

        citation_validity = (valid_refs / total_refs) if total_refs > 0 else 0.0

        # Build retrieved evidence vocabulary from nodes + edges + full-text PDF chunks.
        evidence_segments: list[str] = (
            [
                (
                    f"{n.id} {n.name} {n.description} "
                    f"{' '.join(n.aliases)} {n.domain.value} {n.year or ''}"
                )
                for n in retrieved_nodes
            ]
            + [f"{e.relation_type.value} {e.evidence}" for e in retrieved_edges]
            + [f"{c.paper_id} {c.paper_title} {c.section_heading} {c.text}" for c in chunks]
            + [
                f"{cl.entity_id} {cl.dataset} {cl.metric} {cl.value} {cl.statement}"
                for cl in claims
            ]
        )
        evidence_corpus = " ".join(evidence_segments)
        evidence_tokens = set(_TOKEN_RE.findall(evidence_corpus.lower())) - _STOPWORDS

        # Compute clean prose lexical support (ignoring Markdown headings & numeric markers).
        prose_sentences = self._extract_prose_sentences(output.answer)
        clean_prose = " ".join(prose_sentences) if prose_sentences else output.answer
        clean_prose = _CITATION_MARKER_RE.sub("", clean_prose)
        answer_tokens = set(_TOKEN_RE.findall(clean_prose.lower())) - _STOPWORDS

        if not answer_tokens:
            lexical_support = 0.0
        else:
            supported = answer_tokens & evidence_tokens
            lexical_support = len(supported) / len(answer_tokens)

        # Verify PDF chunk citations if chunks were supplied.
        chunk_citations_verified = 0
        answer_lower = output.answer.lower()
        for ch in chunks:
            ch_tokens = set(_TOKEN_RE.findall(ch.text.lower())) - _STOPWORDS
            if (ch_tokens and len(ch_tokens & answer_tokens) >= 3) or (
                ch.paper_id.lower() in answer_lower
            ):
                chunk_citations_verified += 1

        # Sentence-level verification (cached DeBERTa NLI if available, else lexical support).
        sentence_scores: list[float] = []
        unverified_sentences: list[str] = []
        method = "deberta_nli" if self._using_nli else "sentence_lexical_nli"

        for sent in prose_sentences:
            sent_clean = _CITATION_MARKER_RE.sub("", sent)
            sent_tokens = set(_TOKEN_RE.findall(sent_clean.lower())) - _STOPWORDS
            if not sent_tokens:
                sentence_scores.append(1.0)
                continue
            lex_ratio = len(sent_tokens & evidence_tokens) / len(sent_tokens)
            if self._using_nli:
                try:
                    nli_score = self._score_sentence_nli(evidence_corpus, sent_clean)
                    sent_score = round(0.55 * nli_score + 0.45 * lex_ratio, 4)
                except Exception:
                    method = "sentence_lexical_nli"
                    sent_score = round(lex_ratio, 4)
            else:
                sent_score = round(lex_ratio, 4)

            sentence_scores.append(sent_score)
            if sent_score < self._min_sentence_support:
                unverified_sentences.append(sent[:160])

        mean_sentence_support = (
            sum(sentence_scores) / len(sentence_scores) if sentence_scores else lexical_support
        )
        effective_support = max(lexical_support, mean_sentence_support)

        # Penalize heavily if ANY cited node/edge was hallucinated.
        hallucination_penalty = 0.35 if (ungrounded_entities or ungrounded_edges) else 0.0
        composite = max(
            0.0,
            min(1.0, (0.65 * citation_validity + 0.35 * effective_support) - hallucination_penalty),
        )
        is_grounded = (
            composite >= self._min_grounding_score
            and not ungrounded_entities
            and not ungrounded_edges
        )
        return GroundingVerificationResult(
            is_grounded=is_grounded,
            grounding_score=round(composite, 4),
            citation_validity_ratio=round(citation_validity, 4),
            lexical_support_ratio=round(lexical_support, 4),
            sentence_grounding_scores=sentence_scores,
            unverified_sentences=unverified_sentences,
            chunk_citations_verified=chunk_citations_verified,
            verification_method=method,
            ungrounded_entity_ids=ungrounded_entities,
            ungrounded_edge_ids=ungrounded_edges,
            abstain_recommended=not is_grounded,
        )
