"""Build the search index from the PDFs in papers/.

    python -m paperlens.ingest            # chunks + embeddings
    python -m paperlens.ingest --no-embed # chunks only (BM25 works without embeddings)

Output (index/):
    chunks.jsonl     one chunk per line: id, paper, page, section, text
    embeddings.npy   float32 matrix, one L2-normalised row per chunk
    meta.json        build info: models, counts, chunking settings
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config

HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[A-H](?:\.\d+)*)\.?\s+[A-Z][A-Za-z0-9 ,:\-–()/&']{2,70}$")
REFERENCES_RE = re.compile(r"^(?:\d+\.?\s+)?(references|bibliography)$", re.I)
# Names that small-caps typesetting splits during PDF text extraction.
SPLIT_NAMES = {"QL ORA": "QLoRA", "REAC T": "ReAct", "S ELF -RAG": "Self-RAG", "SELF -RAG": "Self-RAG"}
APPENDIX_RE = re.compile(r"^(?:appendix\b|[A-H](?:\.\d+)?\.?\s+[A-Z])", re.I)


@dataclass
class Chunk:
    id: str
    paper: str
    page: int        # 1-based PDF page where the chunk starts
    section: str     # nearest heading seen before the chunk, if any
    text: str


def load_papers() -> list[dict]:
    return json.loads((config.PAPERS_DIR / "papers.json").read_text(encoding="utf-8"))


def read_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader  # build-time dependency only
    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def clean_lines(text: str) -> list[str]:
    text = text.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join hyphenated line breaks
    for broken, name in SPLIT_NAMES.items():
        text = text.replace(broken, name)
    lines = [fix_small_caps(re.sub(r"\s+", " ", l).strip()) for l in text.splitlines()]
    for broken, name in SPLIT_NAMES.items():   # again, after whitespace is normalised
        lines = [l.replace(broken, name) for l in lines]
    return [l for l in lines if l and not re.fullmatch(r"\d{1,3}", l)]  # drop bare page numbers


def fix_small_caps(line: str) -> str:
    """Small-caps headings extract as 'R ECURSIVE P ROCESSING'; re-join them.

    Only applied to lines without lowercase letters, so body text such as
    'A GPU' at the start of a sentence is left alone.
    """
    if re.search(r"[a-z]", line):
        return line
    return re.sub(r"\b([A-Z]) ([A-Z]{2,})", r"\1\2", line)


def running_headers(pages_lines: list[list[str]]) -> set[str]:
    """Lines repeated on many pages (e.g. 'Published as a conference paper at ICLR')."""
    from collections import Counter
    counts = Counter(l for lines in pages_lines for l in set(lines) if len(l) > 15)
    threshold = max(3, len(pages_lines) * 0.3)
    return {l for l, n in counts.items() if n >= threshold}


def page_segments(pages: list[str]) -> list[tuple[int, str, str]]:
    """Yield (page, section, line) for every kept line, skipping reference lists and page headers."""
    out, section, in_refs = [], "", False
    pages_lines = [clean_lines(t) for t in pages]
    headers = running_headers(pages_lines)
    for page_no, lines in enumerate(pages_lines, start=1):
        for line in lines:
            if line in headers:
                continue
            if REFERENCES_RE.match(line):
                in_refs = True
                continue
            if in_refs:
                # Appendices usually follow the references; resume there.
                if APPENDIX_RE.match(line) and HEADING_RE.match(line):
                    in_refs = False
                else:
                    continue
            if HEADING_RE.match(line) and len(line.split()) <= 10:
                section = line
            out.append((page_no, section, line))
    return out


def chunk_paper(paper_id: str, pages: list[str], size: int, overlap: int) -> list[Chunk]:
    words: list[tuple[str, int, str]] = []  # (word, page, section)
    for page, section, line in page_segments(pages):
        words.extend((w, page, section) for w in line.split())
    chunks, step, start = [], max(1, size - overlap), 0
    while start < len(words):
        window = words[start:start + size]
        if len(window) < 30 and chunks:      # tiny tail: already covered by the overlap
            break
        _, page, section = window[0]
        chunks.append(Chunk(
            id=f"{paper_id}-{len(chunks):03d}", paper=paper_id, page=page,
            section=section, text=" ".join(w for w, _, _ in window),
        ))
        start += step
    return chunks


def build(embed: bool = True) -> dict:
    t0 = time.time()
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks: list[Chunk] = []
    for paper in load_papers():
        pdf = config.PAPERS_DIR / paper["file"]
        if not pdf.exists():
            raise FileNotFoundError(f"Missing {pdf}. Download it from https://arxiv.org/abs/{paper['arxiv']}")
        chunks = chunk_paper(paper["id"], read_pdf_pages(pdf), config.CHUNK_WORDS, config.CHUNK_OVERLAP)
        print(f"{paper['id']:<18} {len(chunks):>4} chunks")
        all_chunks.extend(chunks)

    with (config.INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    meta = {"chunks": len(all_chunks), "chunk_words": config.CHUNK_WORDS,
            "chunk_overlap": config.CHUNK_OVERLAP, "embed_model": None,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    emb_path = config.INDEX_DIR / "embeddings.npy"
    if embed:
        import numpy as np
        from .models import embed_documents
        texts = [f"{c.section}\n{c.text}" if c.section else c.text for c in all_chunks]
        np.save(emb_path, embed_documents(config.EMBED_MODEL, texts))
        meta["embed_model"] = config.EMBED_MODEL
    elif emb_path.exists():
        emb_path.unlink()  # stale embeddings would no longer match the chunks
    meta["build_seconds"] = round(time.time() - t0, 1)
    (config.INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Indexed {len(all_chunks)} chunks in {meta['build_seconds']}s (embeddings: {meta['embed_model']})")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-embed", action="store_true", help="skip embeddings (BM25-only index)")
    build(embed=not ap.parse_args().no_embed)
