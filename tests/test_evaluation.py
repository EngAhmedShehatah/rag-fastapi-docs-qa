"""Tests for stage 7: the question file is usable, and the scores are right."""

import importlib.util

import pytest
from langchain_core.documents import Document

from rag import config
from rag.evaluation import expected_rank, hit_rate, load_questions, mrr, outlook
from rag.load import list_pages
from rag.retrieve import RetrievedChunk

spec = importlib.util.spec_from_file_location("evaluate", config.PROJECT_ROOT / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)

QUESTIONS = load_questions()


def chunks_from(*pages):
    return [RetrievedChunk(Document(page_content="text", metadata={"source": page}), 0.8) for page in pages]


def test_questions_are_complete_and_unique():
    assert all(set(q) == {"question", "kind", "sources", "answer"} for q in QUESTIONS)
    assert all(q["question"].strip() and q["answer"].strip() for q in QUESTIONS)
    assert len({q["question"] for q in QUESTIONS}) == len(QUESTIONS)


def test_only_not_in_docs_questions_have_no_source():
    assert {q["kind"] for q in QUESTIONS} == {"direct", "reworded", "not_in_docs"}
    assert all(bool(q["sources"]) == (q["kind"] != "not_in_docs") for q in QUESTIONS)


@pytest.mark.skipif(not config.DOCS_DIR.is_dir(), reason="the docs are not downloaded")
def test_every_source_is_an_indexed_page():
    assert {source for q in QUESTIONS for source in q["sources"]} <= set(list_pages())


def test_expected_rank_accepts_any_expected_page():
    assert expected_rank(chunks_from("a.md", "b.md", "c.md"), ["c.md", "b.md"]) == 2
    assert expected_rank(chunks_from("a.md"), ["b.md"]) is None


def test_hit_rate_and_mrr():
    ranks = [1, 2, None, 4]
    assert hit_rate(ranks) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 1 / 2 + 0 + 1 / 4) / 4)


def test_report_counts_only_questions_with_a_page(monkeypatch):
    monkeypatch.setattr(config, "TOP_K", 2)
    questions = [
        {"question": "Found?", "kind": "direct", "sources": ["a.md"], "answer": "-"},
        {"question": "Missed?", "kind": "reworded", "sources": ["b.md"], "answer": "-"},
        {"question": "Not covered?", "kind": "not_in_docs", "sources": [], "answer": "-"},
    ]
    found = {2: [chunks_from("x.md", "a.md"), chunks_from("x.md", "a.md"), chunks_from("x.md")]}
    text = evaluate.report(questions, found, chunk_count=3)
    assert "| **All** | 1 of 2 | 50% | 0.250 |" in text
    assert "| Missed? | `b.md` | `x.md`, `a.md` |" in text
    assert "Not covered?" not in text


def test_outlook_depends_on_what_the_search_found():
    question = {"sources": ["b.md"]}
    assert outlook(question, chunks_from("a.md", "b.md")) is None
    assert outlook(question, chunks_from("a.md")) == "likely_to_fail"
    assert outlook({"sources": []}, chunks_from("a.md")) == "should_not_know"
