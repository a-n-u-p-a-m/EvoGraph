# EvoGraph

**A Distributed, Cloud-Native, Agentic Research-Evolution GraphRAG Platform** spanning **Mechanistic Interpretability**, **GraphML**, and **Causal AI**.

## Core Documents
- **Specification:** `EvoGraph Project Specification.pdf`
- **Implementation Roadmap:** [ROADMAP.md](ROADMAP.md)
- **End-to-End Execution Pipeline Runbook:** [EXECUTION_PIPELINE.md](EXECUTION_PIPELINE.md)
- **Empirical Execution & Experimentation Report:** [EXPERIMENTS_REPORT.md](EXPERIMENTS_REPORT.md)
- **Living Engineering Walkthrough & Build Log:** [EXPLANATION.md](EXPLANATION.md)

## Quick Start (Local Development)
1. Copy `.env.example` to `.env` and adjust local secrets if needed.
2. Start local stateful backing stores & observability stack:
   ```bash
   docker compose up -d
   ```
3. Run Layer 1 unit tests & lint:
   ```bash
   ruff check src tests
   pytest tests/unit -v
   ```
