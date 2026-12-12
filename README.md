# EvoGraph

**A Distributed, Cloud-Native, Agentic Research-Evolution GraphRAG Platform** spanning **Mechanistic Interpretability**, **GraphML**, and **Causal AI**.

## Core Documents
- **Specification:** `EvoGraph Project Specification.pdf`
- **Implementation Roadmap:** [ROADMAP.md](ROADMAP.md)
- **Execution & Testing Guide (All Experiments & Features):** [EXECUTION_AND_TESTING_GUIDE.md](EXECUTION_AND_TESTING_GUIDE.md)
- **End-to-End Execution Pipeline Runbook:** [EXECUTION_PIPELINE.md](EXECUTION_PIPELINE.md)
- **Empirical Execution & Experimentation Report:** [EXPERIMENTS_REPORT.md](EXPERIMENTS_REPORT.md)
- **Living Engineering Walkthrough & Build Log:** [EXPLANATION.md](EXPLANATION.md)

## Quick Start (Local Development)
1. **Instant Local Mode (No Docker Needed):**
   - Backend: `.\.venv\Scripts\uvicorn.exe evograph.api.main:create_app --factory --port 8000`
   - Frontend: `cd web; npm run dev` → open `http://localhost:3000`
   - Optional local generative LLM (auto-detected): `ollama pull qwen3:4b`
2. **Full Live Infrastructure (Docker Compose):**
   ```powershell
   Copy-Item .env.example .env
   docker compose up -d --build
   ```
3. **Run All Verification Suites (Layers 1, 2, 4, & 5 — 62 Tests):**
   ```powershell
   ruff check src tests scripts
   mypy src
   pytest tests/unit tests/kernels tests/eval tests/chaos -v
   ```
