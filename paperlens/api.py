"""PaperLens HTTP API and web page.

    GET  /             the web page (static/index.html)
    GET  /health       index size and which retrieval stages are active
    GET  /api/papers   the paper collection with licences
    POST /api/ask      {"question": str, "papers": [ids] | null}
"""
from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from .answer import answer_question
from .ingest import load_papers
from .llm import LLMClient, LLMError, providers_from_env
from .retrieval import Index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("paperlens")

app = FastAPI(title="PaperLens", version="1.0.0",
              description="Question answering over AI research papers, with page-level citations.")
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

PAPERS = {p["id"]: p for p in load_papers()}
index = Index()
llm = LLMClient(providers_from_env())

_hits: dict[str, deque] = defaultdict(deque)
_cache: OrderedDict[tuple, dict] = OrderedDict()   # small LRU cache of answers (saves free-tier quota)
CACHE_SIZE = 200


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    papers: list[str] | None = Field(default=None, max_length=len(PAPERS))


def client_id(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def check_rate_limit(cid: str) -> None:
    now, window = time.time(), _hits[cid]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= config.RATE_LIMIT_PER_MIN:
        raise HTTPException(429, "Too many questions in a minute. Wait a moment and ask again.")
    window.append(now)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "papers": len(PAPERS), "chunks": len(index.chunks),
            "stages": index.mode, "embed_model": index.meta.get("embed_model"),
            "rerank_model": config.RERANK_MODEL if index.use_rerank else None,
            "index_built_at": index.meta.get("built_at"),
            "providers": [p.name for p in llm.providers],
            **({"errors": index.errors} if index.errors else {})}


@app.get("/api/papers")
def papers():
    return list(PAPERS.values())


@app.post("/api/ask")
def ask(req: AskRequest, request: Request):
    unknown = set(req.papers or []) - PAPERS.keys()
    if unknown:
        raise HTTPException(422, f"Unknown paper ids: {sorted(unknown)}")
    key = (" ".join(req.question.lower().split()), tuple(sorted(req.papers or [])))
    if key in _cache:
        _cache.move_to_end(key)
        return {**_cache[key], "cached": True}

    check_rate_limit(client_id(request))
    t = time.perf_counter()
    try:
        result = answer_question(req.question, index, llm, PAPERS, req.papers or None)
    except LLMError as e:
        log.error("LLM failure: %s", e)
        raise HTTPException(503, "The language model is unavailable right now. Try again in a minute.")
    body = asdict(result)
    body["timings_ms"]["total"] = round((time.perf_counter() - t) * 1000)
    log.info(json.dumps({"event": "ask", "q_len": len(req.question), "papers": req.papers,
                         "stages": body["stages"], "grounded": body["grounded"],
                         "citations": len(body["citations"]), "timings_ms": body["timings_ms"]}))
    _cache[key] = body
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return {**body, "cached": False}
