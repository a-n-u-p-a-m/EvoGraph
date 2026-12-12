"""Download open-access research PDFs from arXiv for EvoGraph's three domains.

Saves PDFs into git-ignored `data/papers/<domain>/` folders with a `manifest.json` index.

Examples:
    # 1. Preview what will be downloaded (no network writes)
    python scripts/download_papers.py --golden --dry-run

    # 2. Download arXiv PDFs for the Golden 30-paper benchmark corpus
    python scripts/download_papers.py --golden

    # 3. Expand a specific domain with additional arXiv papers
    python scripts/download_papers.py --domain mechanistic_interpretability --limit 15
    python scripts/download_papers.py --domain graph_ml --limit 15
    python scripts/download_papers.py --domain causal_ai --limit 15
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from evograph.graph.ontology import Domain
from evograph.ingestion.seed_corpus import build_golden_30_paper_corpus

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "EvoGraph-Research-Downloader/0.1 (respectful-arxiv-client)"

# Known arXiv IDs for landmark papers in the Golden 30 corpus (skips exact title ambiguity).
# Papers published solely as web articles/books (e.g. Distill, Transformer Circuits blog,
# Pearl's Causality textbook) are marked None and logged clearly in manifest.json.
GOLDEN_ARXIV_IDS: dict[str, str | None] = {
    # Mechanistic Interpretability
    "mi_01_circuits_2020": None,  # Distill.pub web article (https://distill.pub/2020/circuits/zoom-in/)
    "mi_02_induction_heads_2022": "2209.11895",
    "mi_03_superposition_2022": "2209.10652",
    "mi_04_activation_patching_2022": "2202.05262",
    "mi_05_ioi_circuit_2022": "2211.00593",
    "mi_06_acdc_2023": "2304.14997",
    "mi_07_sae_monosemanticity_2023": None,  # Anthropic Transformer Circuits web article
    "mi_08_attribution_patching_2023": "2310.10348",
    "mi_09_self_repair_2024": "2307.15771",
    "mi_10_sae_feature_circuits_2024": "2403.19647",
    # Causal AI
    "cai_01_do_calculus_1995": None,  # Biometrika 1995 / UCLA TR
    "cai_02_scm_2009": None,  # Cambridge University Press textbook
    "cai_03_irm_2019": "1907.02893",
    "cai_04_causal_rep_2021": "2102.11107",
    "cai_05_causal_abstraction_2021": "2106.02997",
    "cai_06_iit_2022": "2112.00826",
    "cai_07_das_2023": "2303.02536",
    "cai_08_causal_scrubbing_2022": None,  # Redwood Research / Alignment Forum post
    "cai_09_counterfactual_expl_2020": "2002.06278",
    "cai_10_causal_discovery_gnn_2020": "1904.10098",
    # GraphML
    "gml_01_gcn_2017": "1609.02907",
    "gml_02_graphsage_2017": "1706.02216",
    "gml_03_gat_2018": "1710.10903",
    "gml_04_gin_2019": "1810.00826",
    "gml_05_gnn_explainer_2019": "1903.03894",
    "gml_06_pg_explainer_2020": "2011.04573",
    "gml_07_subgraphx_2021": "2102.05152",
    "gml_08_causal_gnn_cal_2022": "2201.07972",
    "gml_09_dir_2022": "2201.12872",
    "gml_10_temporal_motifs_2023": "2002.07962",
}

DOMAIN_SEARCH_QUERIES: dict[Domain, str] = {
    Domain.MECHANISTIC_INTERPRETABILITY: (
        'all:"mechanistic interpretability" OR all:"sparse autoencoder" '
        'OR all:"activation patching"'
    ),
    Domain.GRAPH_ML: (
        'all:"graph neural network" AND (all:"explainability" OR all:"causal" OR all:"motif")'
    ),
    Domain.CAUSAL_AI: (
        'all:"causal abstraction" OR all:"causal representation learning" OR all:"do-calculus"'
    ),
}


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")[:120]


def _download_pdf(arxiv_id: str, dest_path: Path, delay_seconds: float) -> bool:
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        print(f"  [skip] already exists: {dest_path.name}")
        return True

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    time.sleep(delay_seconds)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        if not content.startswith(b"%PDF"):
            print(f"  [warn] non-PDF response for {arxiv_id} ({url})")
            return False
        dest_path.write_bytes(content)
        print(f"  [ok]   saved {dest_path.name} ({len(content) // 1024} KB)")
        return True
    except Exception as exc:
        print(f"  [fail] {arxiv_id}: {exc}")
        return False


def _search_arxiv(query: str, max_results: int, delay_seconds: float) -> list[dict[str, str]]:
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    time.sleep(delay_seconds)
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    entries: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", "", ATOM_NS) or "").strip()
        arxiv_id = raw_id.rsplit("/", 1)[-1].split("v")[0]
        title = " ".join((entry.findtext("atom:title", "", ATOM_NS) or "").split())
        published = (entry.findtext("atom:published", "", ATOM_NS) or "")[:4]
        if arxiv_id and title:
            entries.append({"arxiv_id": arxiv_id, "title": title, "year": published})
    return entries


def download_golden_corpus(
    out_dir: Path, *, delay_seconds: float, dry_run: bool
) -> dict[str, object]:
    """Download arXiv PDFs for all open-access arXiv papers in the Golden 30 corpus."""
    corpus = build_golden_30_paper_corpus()
    manifest: list[dict[str, object]] = []

    print(f"Golden 30-paper corpus -> {out_dir}")
    for paper in corpus:
        arxiv_id = GOLDEN_ARXIV_IDS.get(paper.paper_id)
        domain_dir = out_dir / paper.domain.value
        pdf_path = domain_dir / f"{paper.paper_id}.pdf"

        if arxiv_id is None:
            print(f"  [web]  {paper.paper_id}: web/book source (no arXiv PDF) — {paper.title}")
            manifest.append(
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "domain": paper.domain.value,
                    "arxiv_id": None,
                    "status": "web_or_book_only",
                    "local_path": None,
                }
            )
            continue

        if dry_run:
            print(f"  [plan] {paper.paper_id} (arXiv:{arxiv_id}) -> {pdf_path}")
            status = "dry_run"
        else:
            ok = _download_pdf(arxiv_id, pdf_path, delay_seconds=delay_seconds)
            status = "downloaded" if ok else "failed"

        manifest.append(
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "domain": paper.domain.value,
                "arxiv_id": arxiv_id,
                "status": status,
                "local_path": str(pdf_path) if status == "downloaded" else None,
            }
        )

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"total": len(manifest), "arxiv_backed": sum(1 for m in manifest if m["arxiv_id"])}


def download_domain_papers(
    domain: Domain,
    limit: int,
    out_dir: Path,
    *,
    delay_seconds: float,
    dry_run: bool,
) -> int:
    """Search arXiv for additional papers in a target domain and download their PDFs."""
    query = DOMAIN_SEARCH_QUERIES[domain]
    print(f"Searching arXiv for domain={domain.value} (limit={limit})...")
    if dry_run:
        print(f"  [plan] query={query}")
        return 0

    hits = _search_arxiv(query, max_results=limit, delay_seconds=delay_seconds)
    domain_dir = out_dir / domain.value
    downloaded = 0
    for hit in hits:
        fname = _safe_filename(f"{hit['arxiv_id']}_{hit['title']}") + ".pdf"
        if _download_pdf(hit["arxiv_id"], domain_dir / fname, delay_seconds=delay_seconds):
            downloaded += 1
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Download research PDFs from arXiv for EvoGraph.")
    parser.add_argument(
        "--golden",
        action="store_true",
        help="Download arXiv PDFs for the Golden 30-paper benchmark corpus.",
    )
    parser.add_argument(
        "--domain",
        choices=[
            Domain.MECHANISTIC_INTERPRETABILITY.value,
            Domain.GRAPH_ML.value,
            Domain.CAUSAL_AI.value,
        ],
        help="Search and download additional arXiv papers for a specific domain.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max papers to download when using --domain (default: 10).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/papers"),
        help="Output directory (git-ignored; default: data/papers).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Polite delay in seconds between arXiv requests (default: 3.0s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned downloads without making network requests.",
    )
    args = parser.parse_args()

    if not args.golden and not args.domain:
        parser.error("Specify --golden and/or --domain <domain>.")

    if args.golden:
        summary = download_golden_corpus(
            args.out_dir, delay_seconds=args.delay, dry_run=args.dry_run
        )
        print(f"Summary: {summary}")

    if args.domain:
        count = download_domain_papers(
            Domain(args.domain),
            limit=args.limit,
            out_dir=args.out_dir,
            delay_seconds=args.delay,
            dry_run=args.dry_run,
        )
        print(f"Downloaded {count} papers for domain={args.domain}.")


if __name__ == "__main__":
    main()
