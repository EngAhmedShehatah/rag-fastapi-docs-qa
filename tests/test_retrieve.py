"""Tests for stage 5, with the fake embedding model from test_store.py."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag import config
from rag.chunk import chunk_documents
from rag.retrieve import RetrievedChunk, complete, retrieve, split_question
from rag.store import build_index


def as_chunks(*texts):
    """One chunk per text, each from its own section, as chunk.py would make them."""
    return [
        Document(page_content=text, metadata={"source": "a.md", "url": "u", "section": n, "start": 0})
        for n, text in enumerate(texts)
    ]


def test_only_long_questions_are_split():
    assert split_question("How do I add CORS?") == ["How do I add CORS?"]
    long_question = "\n\n".join(f"Part {n}. " + "Some words. " * 40 for n in range(5))
    pieces = split_question(long_question)
    assert len(pieces) > 1
    assert all(len(piece) <= config.CHUNK_SIZE for piece in pieces)
    assert all(any(f"Part {n}." in piece for piece in pieces) for n in range(5))  # nothing lost


def test_every_piece_of_a_long_question_is_searched(tmp_path):
    start, end = "a " * 390 + "start", "b " * 390 + "end"
    chunks = as_chunks(start, end, "other")
    embeddings = DeterministicFakeEmbedding(size=32)
    index = build_index(chunks, embeddings, persist_dir=tmp_path, collection_name="test")

    hits = retrieve(f"{start}\n\n{end}", index, embeddings, k=1)
    assert {hit.document.page_content for hit in hits} == {start, end}

    # With k=3 every piece finds all three chunks, and each is returned once.
    assert len(retrieve(f"{start}\n\n{end}", index, embeddings, k=3)) == 3


def test_retrieve_returns_k_chunks_best_first(tmp_path):
    chunks = as_chunks("CORS and origins", "Path parameters", "Background tasks", "Uploading files")
    embeddings = DeterministicFakeEmbedding(size=32)
    index = build_index(chunks, embeddings, persist_dir=tmp_path, collection_name="test")

    hits = retrieve("Path parameters", index, embeddings, k=3)

    assert len(hits) == 3
    # The fake model gives identical text the identical vector: similarity 1.
    assert hits[0].document.page_content == "Path parameters"
    assert hits[0].similarity == pytest.approx(1, abs=1e-4)
    assert [h.similarity for h in hits] == sorted((h.similarity for h in hits), reverse=True)


def test_cut_code_examples_are_completed_and_joined():
    code = "```python\n" + "\n".join(f"line_{n} = {n}" for n in range(200)) + "\n```"
    page = Document(page_content=f"# A\n\nIntro.\n\n{code}\n\n# B\n\nOther.", metadata={"source": "a.md"} | {"url": "u"})
    chunks = chunk_documents([page])
    for n, chunk in enumerate(chunks):
        chunk.id = str(n)
    halves = [chunk for chunk in chunks if "line_" in chunk.page_content]
    other = chunks[-1]
    assert len(halves) > 2

    # One half: Claude gets the whole example.
    [result] = complete([RetrievedChunk(halves[1], 0.9)])
    assert code in result.document.page_content

    # Several halves: one source, at the best one's place, with the example once.
    hits = [RetrievedChunk(d, s) for d, s in ((halves[2], 0.9), (other, 0.8), (halves[0], 0.7), (halves[1], 0.6))]
    first, second = complete(hits)
    assert first.document.id == halves[2].id and first.similarity == 0.9
    assert first.document.page_content.count("line_7 = 7\n") == 1
    assert code in first.document.page_content
    assert second.document.page_content == other.page_content
