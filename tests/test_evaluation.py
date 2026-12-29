"""Checks that eval/questions.jsonl is usable."""

import pytest

from rag import config
from rag.evaluation import load_questions
from rag.load import list_pages

QUESTIONS = load_questions()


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
