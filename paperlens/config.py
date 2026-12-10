"""Paths and tunable settings, overridable with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = Path(os.getenv("PAPERS_DIR", ROOT / "papers"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "index"))
STATIC_DIR = ROOT / "static"

# Chunking: ~220 words per chunk with 40 words of overlap keeps a chunk to
# roughly one idea while leaving enough context for the reranker.
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "220"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
USE_DENSE = os.getenv("USE_DENSE", "1") == "1"
USE_RERANK = os.getenv("USE_RERANK", "1") == "1"

CANDIDATES = int(os.getenv("CANDIDATES", "20"))   # fused candidates sent to the reranker
TOP_K = int(os.getenv("TOP_K", "5"))              # sources given to the LLM
MAX_PER_PAPER = int(os.getenv("MAX_PER_PAPER", "3"))

ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "https://waheediqbal-developer.github.io,http://localhost:8000"
).split(",") if o.strip()]
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "8"))
