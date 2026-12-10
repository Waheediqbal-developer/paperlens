"""Lazy loaders for the embedding model and the cross-encoder reranker.

Both run on CPU through ONNX (fastembed), with no PyTorch. Model files are
cached under the temp directory, because serverless hosts such as Vercel only
allow writing to /tmp.
"""
from __future__ import annotations

import logging
import os
import tempfile
from functools import lru_cache

import numpy as np

log = logging.getLogger(__name__)

_TMP = tempfile.gettempdir()
os.environ.setdefault("HF_HOME", os.path.join(_TMP, "hf_home"))
CACHE_DIR = os.getenv("FASTEMBED_CACHE_PATH", os.path.join(_TMP, "fastembed_cache"))

# BGE models expect this instruction in front of search queries (not documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def embedder(model_name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=model_name, cache_dir=CACHE_DIR)


@lru_cache(maxsize=2)
def reranker(model_name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=model_name, cache_dir=CACHE_DIR)


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def embed_documents(model_name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vecs = list(embedder(model_name).embed(texts, batch_size=batch_size))
    return _normalize(np.asarray(vecs, dtype=np.float32))


def embed_query(model_name: str, text: str) -> np.ndarray:
    prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
    vec = next(iter(embedder(model_name).embed([prefix + text])))
    return _normalize(np.asarray([vec], dtype=np.float32))[0]


def rerank_scores(model_name: str, query: str, passages: list[str]) -> list[float]:
    return [float(s) for s in reranker(model_name).rerank(query, passages)]
