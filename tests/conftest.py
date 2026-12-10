"""Test setup: build a tiny two-paper corpus from synthetic PDFs.

Runs fully offline: BM25 only (no embedding/reranker downloads) and a fake LLM.
Environment variables must be set before any paperlens module is imported.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TMP = Path(tempfile.mkdtemp(prefix="paperlens-test-"))
os.environ.update({
    "PAPERS_DIR": str(TMP / "papers"), "INDEX_DIR": str(TMP / "index"),
    "USE_DENSE": "0", "USE_RERANK": "0", "RATE_LIMIT_PER_MIN": "100",
    "CHUNK_WORDS": "60", "CHUNK_OVERLAP": "10",
})
for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(key, None)

PAPERS = {
    "alpha": [
        ["1 Introduction",
         "Alpha networks learn sparse routing between experts. We study routing stability "
         "on the Lantern benchmark and report results for three model sizes."],
        ["3 Method",
         "Alpha routing uses a temperature of 0.7 and a capacity factor of 1.25. "
         "Each token is sent to two experts. " + "Routing details repeat here. " * 20,
         "References",
         "[1] Someone et al. A paper about something unrelated. 2020."],
    ],
    "beta": [
        ["1 Introduction",
         "Beta retrieval combines a sparse index with a dense index. The fused ranking "
         "improves recall at ten on the Harbor dataset by 9 points."],
    ],
}


def make_pdf(path: Path, pages: list[list[str]]) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    for page in pages:
        text = c.beginText(50, 800)
        for para in page:
            words, line = para.split(), ""
            for w in words:  # naive wrap at ~90 characters
                if len(line) + len(w) > 90:
                    text.textLine(line)
                    line = ""
                line += w + " "
            text.textLine(line)
            text.textLine("")
        c.drawText(text)
        c.showPage()
    c.save()


def pytest_configure(config):
    papers_dir = TMP / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for pid, pages in PAPERS.items():
        make_pdf(papers_dir / f"{pid}.pdf", pages)
        meta.append({"id": pid, "file": f"{pid}.pdf", "arxiv": "0000.0000", "year": 2024,
                     "title": f"The {pid.title()} Paper", "authors": "Tester et al.", "license": "CC BY 4.0"})
    (papers_dir / "papers.json").write_text(json.dumps(meta))

    from paperlens.ingest import build
    build(embed=False)
