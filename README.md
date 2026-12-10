# PaperLens: cited question answering over AI research papers

Ask a question about ten influential AI papers and get a short answer where **every sentence is cited down to the PDF page**. PaperLens is a production-style retrieval-augmented generation (RAG) system: hybrid search, cross-encoder reranking, citation verification, an evaluation suite, and CI/CD that rebuilds the index when the papers change.

**Live demo:** https://paperlens-delta.vercel.app · **API docs:** https://paperlens-delta.vercel.app/docs

![CI](https://github.com/Waheediqbal-developer/paperlens/actions/workflows/ci.yml/badge.svg)

## The collection

Ten papers on how modern LLMs reason, act, get fine-tuned and use retrieval: ReAct, Chain-of-Thought, Tree of Thoughts, QLoRA, DPO, Mistral 7B, Mamba, Self-RAG, RAPTOR and GraphRAG. All are licensed **CC BY 4.0**, so they can be redistributed here with attribution (see `papers/papers.json` for titles, authors and arXiv IDs). I checked each license before including a paper; well-known papers under arXiv's default licence were left out for that reason.

## How it works

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>keywords]
    Q --> D[BGE-small<br/>embeddings]
    B --> F[Reciprocal Rank Fusion<br/>top 20]
    D --> F
    F --> R[Cross-encoder reranker<br/>MiniLM]
    R --> T[Top 5 sources<br/>max 3 per paper]
    T --> L[LLM with numbered sources<br/>Groq, Gemini fallback]
    L --> V[Citation check<br/>drop invalid refs]
    V --> A[Answer + sources<br/>paper, section, page]
```

**Ingestion** (`paperlens/ingest.py`)
- Extracts text page by page with pypdf, so every chunk keeps its **page number** and nearest **section heading**.
- Cleans the text: re-joins hyphenated words, removes running page headers and reference lists, and repairs small-caps headings that PDF extraction splits apart ("R ECURSIVE" → "RECURSIVE", "QL ORA" → "QLoRA").
- Splits into 220-word chunks with 40-word overlap (677 chunks), and embeds them with `BAAI/bge-small-en-v1.5`.

**Retrieval** (`paperlens/retrieval.py`)
- BM25 catches exact terms (model names, numbers, dataset names); dense embeddings catch paraphrases. Rankings are merged with Reciprocal Rank Fusion.
- A cross-encoder (`ms-marco-MiniLM-L-6-v2`) rescores the top 20 candidates by reading the question and passage together.
- A per-paper cap keeps one paper from filling every slot, which matters for comparison questions.
- Every stage degrades gracefully: without the embedding model it runs BM25 only, without the reranker it keeps the fused order, and `/health` reports what is active.

**Answering** (`paperlens/answer.py`)
- The LLM sees numbered sources labelled with paper, page and section, and must cite every factual sentence or reply that the papers don't answer the question.
- Citations are parsed and verified: references to sources that don't exist are removed, and answers without valid citations are flagged as ungrounded in the UI.

**Serving** (`paperlens/api.py`)
- FastAPI app that serves the web page, `/api/ask`, `/api/papers` and `/health`.
- LRU answer cache (saves free-tier LLM quota), per-visitor rate limiting, per-stage timings in every response, structured JSON logs.
- Runs as a serverless function on Vercel; models and caches live in `/tmp`.

## Evaluation

`eval/questions.jsonl` has 30 questions written against the paper text: 23 single-paper facts, 3 cross-paper comparisons and 4 out-of-scope questions (including a prompt injection) that must be declined. Every expected fact was checked against the extracted text.

```bash
python -m eval.run_eval --retrieval-only   # no API key needed; runs in CI on every push
python -m eval.run_eval --compare          # ablation: BM25 / dense / hybrid / hybrid + rerank
python -m eval.run_eval --judge            # answers + LLM-as-judge faithfulness (needs GROQ_API_KEY)
```

Retrieval ablation on the 26 answerable questions (from the CI run summary):

| Retrieval setup | evidence@5 | paper@5 | MRR |
|---|---|---|---|
| BM25 only | 92% | 100% | 0.81 |
| Dense only (BGE-small) | 73% | 100% | 0.60 |
| Hybrid (BM25 + dense, RRF) | 81% | 100% | 0.69 |
| **Hybrid + cross-encoder rerank (deployed)** | **92%** | **100%** | **0.83** |

What this shows: on technical papers full of exact numbers and model names ("0.37 bits", "PaLM 540B"), dense embeddings alone retrieve noticeably worse than BM25, and naive fusion lets the weaker ranker pull the stronger one down. The cross-encoder reranker reads each question and passage together, recovers the loss, and gives the best ranking quality overall. The two remaining misses are chain-of-thought questions whose supporting numbers sit in figure-heavy pages where text extraction is noisy.

- **evidence@5**: a top-5 passage from the right paper contains the exact supporting text
- **paper@5**: the right paper is in the top 5
- **MRR**: how high the first supporting passage ranks (1.0 = always first)

## CI/CD

- **`ci.yml`**: on every push, runs the unit tests (offline, synthetic PDFs, fake LLM) and the retrieval evaluation, and writes the scores to the run summary.
- **`build-index.yml`**: when papers or ingestion code change, rebuilds the index with embeddings and commits it; Vercel then redeploys automatically.

## Run locally

Python 3.10–3.12.

```bash
pip install -r requirements-dev.txt
python -m paperlens.ingest              # build index/ (add --no-embed for BM25 only)
pytest -q
export GROQ_API_KEY=...                 # free key from console.groq.com
uvicorn index:app --reload --port 8000  # open http://localhost:8000
```

Or with Docker: `docker build -t paperlens . && docker run -p 8000:8000 -e GROQ_API_KEY=... paperlens`

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` / `GROQ_MODEL` | – / `openai/gpt-oss-120b,openai/gpt-oss-20b` | Primary LLM (comma-separated models are tried in order) |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | – / `gemini-flash-latest,...` | Fallback LLM |
| `USE_DENSE`, `USE_RERANK` | `1` | Turn retrieval stages on or off |
| `TOP_K`, `CANDIDATES`, `MAX_PER_PAPER` | `5`, `20`, `3` | Retrieval sizes |
| `ALLOWED_ORIGINS` | portfolio site | CORS allow-list for calling the API from other sites |
| `RATE_LIMIT_PER_MIN` | `8` | Questions per visitor per minute |

## Stack

Python · FastAPI · rank-bm25 · fastembed (ONNX: BGE-small, MiniLM cross-encoder) · NumPy · pypdf · Groq / Gemini · GitHub Actions · Vercel · Docker

## License

Code: MIT. Papers: CC BY 4.0, © their respective authors (see `papers/papers.json`).
