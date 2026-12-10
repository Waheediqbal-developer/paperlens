"""Hybrid retrieval with reranking.

    query ─┬─ BM25 (keywords) ──────┐
           └─ dense (BGE-small) ────┴─ Reciprocal Rank Fusion ─► top 20
                                                                  │
                         cross-encoder reranker (MiniLM) ◄────────┘
                                   │
                    top 5, at most 3 chunks per paper ─► LLM

Every stage degrades gracefully: without embeddings it uses BM25 only, and
without the reranker it keeps the fused order. /health reports what is active.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .models import embed_query, rerank_scores

log = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = set("""a an and are as at be by can did do does for from has have how i in is it its
of on or paper papers that the their this to was what when where which who why with
you your about does do use used using vs versus between""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    id: str
    paper: str
    page: int
    section: str
    text: str
    score: float = 0.0


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict = field(default_factory=dict)
    stages: list[str] = field(default_factory=list)


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda d: -scores[d])


class Index:
    def __init__(self, index_dir: Path = config.INDEX_DIR, use_dense: bool = config.USE_DENSE,
                 use_rerank: bool = config.USE_RERANK):
        lines = (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.chunks = [Hit(**json.loads(l)) for l in lines if l.strip()]
        self.meta = json.loads((index_dir / "meta.json").read_text())
        self.bm25 = BM25Okapi([tokenize(f"{c.section} {c.text}") for c in self.chunks])
        self.paper_of = np.array([c.paper for c in self.chunks])
        self.errors: dict[str, str] = {}

        self.embeddings = None
        emb_path = index_dir / "embeddings.npy"
        if use_dense and self.meta.get("embed_model") and emb_path.exists():
            try:
                self.embeddings = np.load(emb_path)
                embed_query(self.meta["embed_model"], "warm up")  # load the model now, not on the first visitor
            except Exception as e:
                self.embeddings = None
                self.errors["dense"] = f"{type(e).__name__}: {e}"[:300]
                log.warning("Dense retrieval disabled: %s", e)

        self.use_rerank = use_rerank
        if use_rerank:
            try:
                rerank_scores(config.RERANK_MODEL, "warm up", ["warm up"])
            except Exception as e:
                self.use_rerank = False
                self.errors["rerank"] = f"{type(e).__name__}: {e}"[:300]
                log.warning("Reranker disabled: %s", e)

    @property
    def mode(self) -> dict:
        return {"bm25": True, "dense": self.embeddings is not None, "rerank": self.use_rerank}

    def search(self, query: str, papers: list[str] | None = None, top_k: int = config.TOP_K) -> SearchResult:
        t = time.perf_counter()
        timings, stages = {}, []
        allowed = np.isin(self.paper_of, papers) if papers else np.ones(len(self.chunks), bool)

        rankings = []
        tokens = tokenize(query)
        if tokens:
            s = self.bm25.get_scores(tokens)
            order = [i for i in np.argsort(-s) if s[i] > 0 and allowed[i]]
            rankings.append(order[:50])
            stages.append("bm25")
        if self.embeddings is not None:
            sims = self.embeddings @ embed_query(self.meta["embed_model"], query)
            sims[~allowed] = -np.inf
            rankings.append([int(i) for i in np.argsort(-sims)[:50] if allowed[i]])
            stages.append("dense")
        timings["retrieve"] = round((time.perf_counter() - t) * 1000)

        candidates = rrf(rankings)[:config.CANDIDATES] if rankings else []
        hits = [Hit(**{**self.chunks[i].__dict__}) for i in candidates]
        if len(rankings) > 1:
            stages.append("rrf")

        if self.use_rerank and hits:
            t = time.perf_counter()
            scores = rerank_scores(config.RERANK_MODEL, query,
                                   [f"{h.section}\n{h.text}" if h.section else h.text for h in hits])
            for h, s in zip(hits, scores):
                h.score = s
            hits.sort(key=lambda h: -h.score)
            timings["rerank"] = round((time.perf_counter() - t) * 1000)
            stages.append("rerank")

        # Diversity: don't let one paper fill every slot.
        picked, per_paper = [], {}
        for h in hits:
            if per_paper.get(h.paper, 0) < config.MAX_PER_PAPER:
                picked.append(h)
                per_paper[h.paper] = per_paper.get(h.paper, 0) + 1
            if len(picked) == top_k:
                break
        return SearchResult(hits=picked, timings_ms=timings, stages=stages)
