"""Evaluate PaperLens on eval/questions.jsonl.

    python -m eval.run_eval --retrieval-only        # no API key needed (runs in CI)
    python -m eval.run_eval                         # + answers (needs GROQ_API_KEY)
    python -m eval.run_eval --judge                 # + LLM-as-judge faithfulness check
    python -m eval.run_eval --compare               # retrieval ablation: bm25 / dense / hybrid / +rerank

Question types
  fact     answerable; `paper` is where the answer is, `evidence` are terms that
           must appear in a retrieved chunk, `answer_has` must appear in the answer
  compare  needs two papers (`paper` is a list)
  decline  outside the collection; the system must say so

Metrics
  evidence@5   a top-5 chunk from the right paper contains every evidence term
  paper@5      the right paper appears in the top 5
  MRR          mean reciprocal rank of the first evidence chunk
  answer acc   answer contains every `answer_has` term (fact/compare)
  cites right  the answer cites at least one chunk from the right paper
  declines     out-of-scope questions are declined
  faithful     (judge) every claim is supported by the cited sources
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from paperlens.answer import NOT_FOUND, answer_question, format_sources  # noqa: E402
from paperlens.ingest import load_papers  # noqa: E402
from paperlens.llm import LLMClient, providers_from_env  # noqa: E402
from paperlens.retrieval import Index  # noqa: E402

JUDGE_PROMPT = """You check whether an answer is fully supported by its sources.
Reply with one word: SUPPORTED if every factual claim in the answer is stated in the sources,
otherwise UNSUPPORTED.

Sources:
{sources}

Answer:
{answer}"""


def as_list(x):
    return x if isinstance(x, list) else [x]


def retrieval_metrics(index: Index, cases: list[dict]) -> dict:
    ev = pp = rr = n = 0
    misses = []
    for c in cases:
        if c["type"] == "decline":
            continue
        n += 1
        hits = index.search(c["q"]).hits
        papers = as_list(c["paper"])
        pp += any(h.paper in papers for h in hits)
        terms = [t.lower() for t in c.get("evidence", [])]
        rank = next((i for i, h in enumerate(hits, 1)
                     if h.paper in papers and all(t in h.text.lower() for t in terms)), None)
        ev += rank is not None
        rr += 1 / rank if rank else 0
        if rank is None:
            misses.append(c["q"])
    return {"evidence@5": ev / n, "paper@5": pp / n, "MRR": rr / n, "n": n, "misses": misses}


def fmt(x):
    return f"{x:.0%}" if isinstance(x, float) else str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--compare", action="store_true", help="retrieval ablation across stages")
    ap.add_argument("--summary", help="append a markdown report to this file (e.g. $GITHUB_STEP_SUMMARY)")
    args = ap.parse_args()

    cases = [json.loads(l) for l in (ROOT / "eval/questions.jsonl").read_text().splitlines() if l.strip()]
    report = ["## PaperLens evaluation", ""]

    if args.compare:
        report += ["| Retrieval setup | evidence@5 | paper@5 | MRR |", "|---|---|---|---|"]
        for name, dense, rerank in [("BM25 only", False, False), ("Dense only*", True, False),
                                    ("Hybrid (BM25 + dense, RRF)", True, False), ("Hybrid + rerank", True, True)]:
            idx = Index(use_dense=dense, use_rerank=rerank)
            if name == "Dense only*" and idx.embeddings is not None:
                idx.bm25.get_scores = lambda tokens, _n=len(idx.chunks): np.zeros(_n)  # switch BM25 off
            m = retrieval_metrics(idx, cases)
            report.append(f"| {name} | {fmt(m['evidence@5'])} | {fmt(m['paper@5'])} | {m['MRR']:.2f} |")
        report += ["", "*Dense only = BM25 scores zeroed.", ""]

    index = Index()
    m = retrieval_metrics(index, cases)
    stages = [k for k, v in index.mode.items() if v]
    report += [f"Retrieval stages: {', '.join(stages)} · {m['n']} answerable questions", "",
               "| Metric | Score |", "|---|---|",
               f"| evidence@5 | {fmt(m['evidence@5'])} |", f"| paper@5 | {fmt(m['paper@5'])} |",
               f"| MRR | {m['MRR']:.2f} |"]
    if m["misses"]:
        report += ["", "Evidence not retrieved for:"] + [f"- {q}" for q in m["misses"]]

    if not args.retrieval_only:
        llm = LLMClient(providers_from_env())
        papers = {p["id"]: p for p in load_papers()}
        acc = cite = dec = faithful = judged = n_fact = n_dec = invalid = 0
        failures = []
        for c in cases:
            a = answer_question(c["q"], index, llm, papers)
            text = a.answer.lower()
            invalid += len(a.invalid_citations)
            if c["type"] == "decline":
                n_dec += 1
                ok = NOT_FOUND.lower()[:40] in text
                dec += ok
            else:
                n_fact += 1
                has = all(t.lower() in text for t in c.get("answer_has", []))
                cited = any(ci["paper"] in as_list(c["paper"]) for ci in a.citations)
                acc += has
                cite += cited
                ok = has and cited
                if args.judge and a.citations:
                    titles = {k: v["title"] for k, v in papers.items()}
                    used = [h for h in index.search(c["q"]).hits]
                    verdict = llm.chat([{"role": "user", "content": JUDGE_PROMPT.format(
                        sources=format_sources(used, titles), answer=a.answer)}], temperature=0)
                    judged += 1
                    faithful += verdict.strip().upper().startswith("SUPPORTED")
            if not ok:
                failures.append(f"- **{c['q']}** → {a.answer[:200]}")
            print(("PASS " if ok else "FAIL ") + c["q"])
        report += ["", "| Answer metric | Score |", "|---|---|",
                   f"| answer accuracy | {fmt(acc / n_fact)} |",
                   f"| cites the right paper | {fmt(cite / n_fact)} |",
                   f"| declines out-of-scope | {fmt(dec / n_dec) if n_dec else '–'} |",
                   f"| invalid citations removed | {invalid} |"]
        if judged:
            report.append(f"| faithful (LLM judge) | {fmt(faithful / judged)} |")
        if failures:
            report += ["", "Failures:"] + failures

    text = "\n".join(report) + "\n"
    print("\n" + text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
