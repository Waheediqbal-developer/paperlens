import json

from fastapi.testclient import TestClient

from paperlens import config
from paperlens.answer import NOT_FOUND, answer_question
from paperlens.ingest import chunk_paper, page_segments
from paperlens.retrieval import Index, rrf


def chunks():
    lines = (config.INDEX_DIR / "chunks.jsonl").read_text().splitlines()
    return [json.loads(l) for l in lines]


class FakeLLM:
    providers = []

    def __init__(self, reply="Alpha routing uses a temperature of 0.7 [1]. Bogus claim [9]."):
        self.reply, self.calls = reply, []

    def chat(self, messages, **_):
        self.calls.append(messages)
        return self.reply


PAPERS = {"alpha": {"title": "The Alpha Paper", "arxiv": "0000.0000"},
          "beta": {"title": "The Beta Paper", "arxiv": "0000.0001"}}


# ---------- ingestion ----------

def test_references_are_dropped_and_sections_tracked():
    segs = page_segments(["1 Introduction\nSome text here.", "3 Method\nMore text.\nReferences\n[1] A cited paper."])
    lines = [l for _, _, l in segs]
    assert "[1] A cited paper." not in lines
    assert segs[-1][1] == "3 Method"
    assert segs[-1][0] == 2  # page number


def test_chunks_overlap_and_keep_pages():
    pages = [" ".join(f"w{i}" for i in range(100)), " ".join(f"x{i}" for i in range(100))]
    out = chunk_paper("p", pages, size=60, overlap=10)
    assert out[0].text.split()[-10:] == out[1].text.split()[:10]
    assert out[0].page == 1 and out[-1].page == 2


def test_built_index_has_both_papers_and_no_references():
    cs = chunks()
    assert {c["paper"] for c in cs} == {"alpha", "beta"}
    assert not any("unrelated" in c["text"] for c in cs)


# ---------- retrieval ----------

def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 1, 3]])[:2] in ([1, 2], [2, 1])
    assert rrf([[5, 1], [1, 6]])[0] == 1


def test_search_finds_the_right_paper_and_respects_filters():
    idx = Index()
    assert idx.mode == {"bm25": True, "dense": False, "rerank": False}
    assert idx.search("capacity factor of experts").hits[0].paper == "alpha"
    assert idx.search("fused ranking recall Harbor").hits[0].paper == "beta"
    assert all(h.paper == "beta" for h in idx.search("routing experts", papers=["beta"]).hits)


def test_max_chunks_per_paper(monkeypatch):
    monkeypatch.setattr(config, "MAX_PER_PAPER", 1)
    hits = Index().search("routing", top_k=5).hits
    assert len([h for h in hits if h.paper == "alpha"]) <= 1


# ---------- answers and citations ----------

def test_invalid_citations_are_removed():
    llm = FakeLLM()
    ans = answer_question("What temperature does alpha routing use?", Index(), llm, PAPERS)
    assert ans.invalid_citations == [9]
    assert "[9]" not in ans.answer and "[1]" in ans.answer
    assert ans.grounded and ans.citations[0]["n"] == 1
    assert "page" in llm.calls[0][0]["content"]          # sources are labelled with pages
    assert ans.citations[0]["url"].endswith(f"#page={ans.citations[0]['page']}")


def test_uncited_answer_is_flagged_and_decline_is_grounded():
    assert not answer_question("alpha routing", Index(), FakeLLM("No citations here."), PAPERS).grounded
    assert answer_question("alpha routing", Index(), FakeLLM(NOT_FOUND), PAPERS).grounded


# ---------- API ----------

def test_api(monkeypatch):
    from paperlens import api
    fake = FakeLLM()
    monkeypatch.setattr(api, "llm", fake)
    client = TestClient(api.app)

    h = client.get("/health").json()
    assert h["status"] == "ok" and h["papers"] == 2 and h["stages"]["bm25"]
    assert client.get("/").status_code == 200
    assert len(client.get("/api/papers").json()) == 2

    q = {"question": "What capacity factor does alpha routing use?"}
    first = client.post("/api/ask", json=q).json()
    assert first["citations"] and first["cached"] is False and "total" in first["timings_ms"]
    assert client.post("/api/ask", json=q).json()["cached"] is True
    assert len(fake.calls) == 1                              # second answer came from the cache

    assert client.post("/api/ask", json={"question": "x", "papers": None}).status_code == 422
    assert client.post("/api/ask", json={**q, "papers": ["nope"]}).status_code == 422


def test_grouped_citations_are_split():
    from paperlens.answer import normalize_citations
    assert normalize_citations("SWA helps [1, 2]. GQA too [3;4].") == "SWA helps [1][2]. GQA too [3][4]."
    assert normalize_citations("Saves 3 GB【1†L1-L4】【3†L1-L3】. NF4【2】.") == "Saves 3 GB[1][3]. NF4[2]."
    ans = answer_question("alpha routing", Index(), FakeLLM("Routing uses experts [1, 2]."), PAPERS)
    assert "[1][2]" in ans.answer and len(ans.citations) >= 1
