# Conversational RAG Learning Project (Phase 0 & Phase 1)

A beginner-to-expert, near-production RAG project built step by step with **100% free & local tools**.

- Roadmap: [ARCHITECTURE.md](ARCHITECTURE.md)
- Phase 1 deep-dive guide: [docs/PHASE_1_PLAN.md](docs/PHASE_1_PLAN.md)
- Phase 1 code walkthrough & flowcharts: [docs/PHASE_1_CODE_WALKTHROUGH.md](docs/PHASE_1_CODE_WALKTHROUGH.md)

## Quickstart (Phase 0 & Phase 1)

### 1. Install dependencies (uses Python 3.11 via `uv`)
```bash
uv sync --python 3.11
```

### 2. Run Phase 0 — Embeddings & Cosine Similarity Demo
```bash
uv run python scripts/phase0_embeddings_demo.py
```

### 3. Configure your free LLM (copy `.env.example` → `.env`)
```bash
cp .env.example .env
```
- **Option A (recommended for public/sample PDFs):** Get a free API key at [Google AI Studio](https://aistudio.google.com/) and set `GEMINI_API_KEY` in `.env`. *(Avoid sending confidential PDFs to free cloud API tiers — use Ollama for private files.)*
- **Option B (100% offline & private):** Install [Ollama](https://ollama.com/), run `ollama pull llama3.2:3b`, and set `LLM_PROVIDER=ollama` in `.env`.

### 4. Generate a sample PDF & run Phase 1 Naive RAG
```bash
# Create a clean 3-page sample PDF in data/sample_pdfs/
uv run python scripts/create_sample_pdf.py

# Ingest the PDF (parse -> chunk -> embed -> store in local ChromaDB)
uv run python -m rag_system.cli ingest data/sample_pdfs/

# Test retrieval ONLY (zero LLM API calls!)
uv run python -m rag_system.cli ask "What is the open-book exam analogy?" --no-llm

# Ask with full grounded LLM answer + page citations
uv run python -m rag_system.cli ask "What is the open-book exam analogy?"

# Check vector database stats
uv run python -m rag_system.cli stats
```

### 5. Useful Experiment Flags
```bash
# Test different chunk sizes cleanly
uv run python -m rag_system.cli ingest data/sample_pdfs/ --chunk-size 200 --chunk-overlap 0 --reset
uv run python -m rag_system.cli ingest data/sample_pdfs/ --chunk-size 800 --chunk-overlap 150 --reset

# Compare Top-K retrieval
uv run python -m rag_system.cli ask "What fails in Naive RAG?" --top-k 1 --show-chunks
uv run python -m rag_system.cli ask "What fails in Naive RAG?" --top-k 4 --show-chunks
```

### 6. Run Tests & Linter
```bash
uv run pytest
uv run ruff check src tests scripts
```
