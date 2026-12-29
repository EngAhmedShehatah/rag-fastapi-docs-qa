"""Tests for stage 5, with the fake embedding model from test_store.py."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag import config
from rag.retrieve import retrieve, split_question
from rag.store import build_index


def test_only_long_questions_are_split():
    assert split_question("How do I add CORS?") == ["How do I add CORS?"]
    long_question = "\n\n".join(f"Part {n}. " + "Some words. " * 40 for n in range(5))
    pieces = split_question(long_question)
    assert len(pieces) > 1
    assert all(len(piece) <= config.CHUNK_SIZE for piece in pieces)
    assert all(any(f"Part {n}." in piece for piece in pieces) for n in range(5))  # nothing lost


def test_every_piece_of_a_long_question_is_searched(tmp_path):
    start, end = "a " * 390 + "start", "b " * 390 + "end"
    chunks = [Document(page_content=t, metadata={"source": "a.md", "url": "u"}) for t in (start, end, "other")]
    embeddings = DeterministicFakeEmbedding(size=32)
    index = build_index(chunks, embeddings, persist_dir=tmp_path, collection_name="test")

    hits = retrieve(f"{start}\n\n{end}", index, embeddings, k=1)
    assert {hit.document.page_content for hit in hits} == {start, end}

    # With k=3 every piece finds all three chunks, and each is returned once.
    assert len(retrieve(f"{start}\n\n{end}", index, embeddings, k=3)) == 3


def test_retrieve_returns_k_chunks_best_first(tmp_path):
    texts = ["CORS and origins", "Path parameters", "Background tasks", "Uploading files"]
    chunks = [Document(page_content=t, metadata={"source": "a.md", "url": t}) for t in texts]
    embeddings = DeterministicFakeEmbedding(size=32)
    index = build_index(chunks, embeddings, persist_dir=tmp_path, collection_name="test")

    hits = retrieve("Path parameters", index, embeddings, k=3)

    assert len(hits) == 3
    # The fake model gives identical text the identical vector: similarity 1.
    assert hits[0].document.page_content == "Path parameters"
    assert hits[0].similarity == pytest.approx(1, abs=1e-4)
    assert [h.similarity for h in hits] == sorted((h.similarity for h in hits), reverse=True)
