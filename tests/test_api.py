"""Tests for the FastAPI layer (in-process, via TestClient).

We point INDEX_PATH at a non-existent file *before* importing the app so the
engine is built from the committed sample (fast, deterministic) and BERT is
disabled (no dense.pkl next to that path).
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make the top-level `api` package importable
os.environ["INDEX_PATH"] = str(ROOT / "tests" / "_no_such_index.pkl")
os.environ["DISABLE_DOTENV"] = "1"
os.environ.pop("LLM_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402
import api.main as api_main  # noqa: E402
from api.main import app  # noqa: E402
from news_search.rag import AskResponse, Citation  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager runs startup/shutdown (lifespan)
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["documents"] > 100
    assert body["bert_available"] is False
    assert body["rag_available"] is False
    assert "bm25" in body["methods"]


def test_categories(client):
    r = client.get("/api/categories")
    assert r.status_code == 200
    assert isinstance(r.json()["categories"], list)


def test_search_basic(client):
    r = client.get("/api/search", params={"q": "health", "method": "bm25", "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["method"] == "bm25"
    assert len(body["results"]) <= 5
    assert body["total_hits"] >= len(body["results"])


def test_search_default_method_falls_back_to_bm25_without_bert(client):
    # No method given + BERT unavailable in this test deployment -> BM25, not an error.
    r = client.get("/api/search", params={"q": "health"})
    assert r.status_code == 200
    assert r.json()["method"] == "bm25"


def test_search_unknown_method_is_400(client):
    r = client.get("/api/search", params={"q": "health", "method": "nope"})
    assert r.status_code == 400


def test_search_bert_unavailable_is_400(client):
    r = client.get("/api/search", params={"q": "health", "method": "bert"})
    assert r.status_code == 400


def test_search_rejects_empty_query(client):
    r = client.get("/api/search", params={"q": ""})
    assert r.status_code == 422  # violates min_length=1


def test_search_rejects_overlong_query(client):
    r = client.get("/api/search", params={"q": "x" * 1000})
    assert r.status_code == 422  # violates max_length=512


def test_ask_returns_503_when_rag_unconfigured(client):
    r = client.post("/api/ask", json={"query": "What happened with Simone Biles?"})
    assert r.status_code == 503


def test_ask_returns_200_with_mocked_rag(client, monkeypatch):
    class _StubRAG:
        def ask(self, query, *, top_k=5, category=None):
            return AskResponse(
                query=query,
                answer="Simone Biles spoke out about Larry Nassar [13].",
                refused=False,
                refusal_reason=None,
                citations=[
                    Citation(
                        doc_id=13,
                        headline="Simone Biles, 5-Time Olympic Medalist, Says Larry Nassar Sexually Abused Her, Too",
                        category="SPORTS",
                        link="https://www.huffingtonpost.com/entry/simone-biles-larry-nassar_us_5a5d1fe8e4b0fcbc3a12b5dd",
                        score=24.23,
                    )
                ],
                method="bm25",
                elapsed_ms=12.4,
            )

    monkeypatch.setitem(api_main.state, "rag", _StubRAG())

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["rag_available"] is True

    r = client.post("/api/ask", json={"query": "What did Simone Biles say?", "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert body["citations"][0]["doc_id"] == 13
    assert body["method"] == "bm25"


def test_ask_returns_structured_refusal_on_low_evidence(client, monkeypatch):
    class _RefusingRAG:
        def ask(self, query, *, top_k=5, category=None):
            return AskResponse(
                query=query,
                answer="Insufficient evidence in the news corpus to answer this question.",
                refused=True,
                refusal_reason="insufficient_evidence",
                citations=[],
                method="bm25",
                elapsed_ms=3.1,
            )

    monkeypatch.setitem(api_main.state, "rag", _RefusingRAG())
    r = client.post("/api/ask", json={"query": "Who won the 2025 Mars Colony World Cup?"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "insufficient_evidence"
    assert body["citations"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 513},
        {"query": "health", "top_k": 0},
        {"query": "health", "top_k": 11},
    ],
)
def test_ask_rejects_invalid_payloads(client, payload):
    r = client.post("/api/ask", json=payload)
    assert r.status_code == 422
