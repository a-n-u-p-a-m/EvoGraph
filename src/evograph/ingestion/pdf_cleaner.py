"""Layout-aware PDF text cleaner, section heading detector, and quantitative claim extractor.

Strips common arXiv PDF extraction noise (broken hyphenations, figure axis number dumps,
author email headers, arXiv margin watermarks) so indexed PaperChunks and citations read
like clean academic prose.
"""

from __future__ import annotations

import re
import uuid

from evograph.graph.ontology import QuantitativeClaim

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\s+([a-z]{2,})")
_EMAIL_RE = re.compile(r"\b[\w.\-+]+@[\w\-]+\.[\w.\-]+\b")
_ARXIV_WATERMARK_RE = re.compile(
    r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[a-zA-Z\-]+\.[a-zA-Z\-]+\]\s*\d{1,2}\s+[A-Za-z]+\s+\d{4}",
    re.IGNORECASE,
)
_AXIS_TICKS_RE = re.compile(r"(?:\b\d+\.\d{2}\b[\s,]+){4,}")
_MULTI_NUM_ROW_RE = re.compile(r"(?:\b\d{1,4}\b\s+){6,}")
_CONFERENCE_BANNER_RE = re.compile(
    r"Published as a conference paper at [A-Za-z0-9\s]{3,30}|"
    r"Preprint\.?\s*Under review\.?",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(Abstract|Introduction|Background|Related Work|Preliminaries|"
    r"Method(?:ology|s)?|Approach|Architecture|Theory|Theoretical Analysis|"
    r"Experiments?|Experimental Setup|Evaluation|Results?|Ablation(?:s| Study)?|"
    r"Discussion|Limitations?|Conclusion(?:s)?|Future Work)\b",
    re.IGNORECASE | re.MULTILINE,
)
_METRIC_SENTENCE_RE = re.compile(
    r"([^.?!]{25,220}?(?:\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|"
    r"\b(?:F1|AUC|accuracy|recall|precision|faithfulness|speedup|reduction|improvement)"
    r"\s*(?:of|by|to|=|:)?\s*\d+(?:\.\d+)?%?)[^.?!]{0,120}[.?!])",
    re.IGNORECASE,
)
_METRIC_NAME_RE = re.compile(
    r"\b(accuracy|F1|AUC|AUROC|recall|precision|faithfulness|"
    r"speedup|latency|VRAM|memory|perplexity|logit difference)\b",
    re.IGNORECASE,
)
_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*%|\s*(?:x|ms|GB|MB)\b)", re.IGNORECASE)
_DATASET_RE = re.compile(
    r"\b(IOI|GPT-2|Pythia|Cora|CiteSeer|PubMed|MUTAG|BA-2Motifs|MNIST-75sp|"
    r"OGBG-Molhiv|Colored MNIST|ImageNet|WikiText)\b",
    re.IGNORECASE,
)


def detect_section_heading(text: str, default: str = "Body") -> str:
    """Detect the dominant canonical paper section heading within a page or passage."""
    match = _SECTION_HEADING_RE.search(text[:600])
    if not match:
        return default
    heading = match.group(1).strip()
    return heading[0].upper() + heading[1:].lower() if heading.isupper() else heading.title()


def clean_pdf_page_text(raw_text: str) -> str:
    """Clean raw PyMuPDF text by fixing hyphenation and removing emails, watermarks, and ticks."""
    text = raw_text.replace("\u00ad", "").replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = _ARXIV_WATERMARK_RE.sub(" ", text)
    text = _CONFERENCE_BANNER_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _AXIS_TICKS_RE.sub(" ", text)
    text = _MULTI_NUM_ROW_RE.sub(" ", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = " ".join(line.split())
        if not stripped:
            continue
        # Drop lines that are almost entirely numbers/punctuation (figure plots / table borders)
        alpha_chars = sum(1 for ch in stripped if ch.isalpha())
        if len(stripped) >= 12 and (alpha_chars / len(stripped)) < 0.42:
            continue
        cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)


def extract_quantitative_claims_from_text(
    text: str,
    *,
    paper_id: str,
    entity_id: str,
    max_claims: int = 4,
) -> list[QuantitativeClaim]:
    """Extract structured empirical claims (metric, dataset, numeric value) from paper prose."""
    cleaned = " ".join(clean_pdf_page_text(text).split())
    claims: list[QuantitativeClaim] = []
    seen_statements: set[str] = set()

    for match in _METRIC_SENTENCE_RE.finditer(cleaned):
        stmt = match.group(1).strip()
        if len(stmt) < 30 or stmt.lower() in seen_statements:
            continue
        val_m = _VALUE_RE.search(stmt)
        if not val_m:
            continue
        metric_m = _METRIC_NAME_RE.search(stmt)
        ds_m = _DATASET_RE.search(stmt)
        seen_statements.add(stmt.lower())
        claims.append(
            QuantitativeClaim(
                claim_id=f"claim-{paper_id}-{uuid.uuid4().hex[:8]}",
                entity_id=entity_id,
                paper_id=paper_id,
                statement=stmt[:280],
                dataset=ds_m.group(1) if ds_m else "Benchmark",
                metric=metric_m.group(1).title() if metric_m else "Empirical Result",
                value=val_m.group(0).strip(),
            )
        )
        if len(claims) >= max_claims:
            break
    return claims
