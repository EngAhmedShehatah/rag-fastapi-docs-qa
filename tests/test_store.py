"""Tests for stage 4: building and reopening the Chroma index.

Uses a fake embedding model (random but repeatable vectors), so the test runs
offline and fast. It checks the storage, not the quality of the search.
"""

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag.store import build_index, chunk_ids, open_index

CHUNKS = [
    Document(page_content="CORS lets a browser call another origin.", metadata={"source": "cors.md", "url": "u1"}),
    Document(page_content="Origins combine protocol, domain and port.", metadata={"source": "cors.md", "url": "u2"}),
    Document(page_content="Path parameters are declared in the path.", metadata={"source": "path.md", "url": "u3"}),
]


def test_chunk_ids_are_readable_and_unique():
    assert chunk_ids(CHUNKS) == ["cors.md:0", "cors.md:1", "path.md:0"]


def test_build_twice_then_reopen_and_search(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=32)
    build_index(CHUNKS, embeddings, persist_dir=tmp_path, collection_name="test")
    build_index(CHUNKS, embeddings, persist_dir=tmp_path, collection_name="test")  # no duplicates

    index = open_index(embeddings, persist_dir=tmp_path, collection_name="test")
    assert len(index.get(include=[])["ids"]) == len(CHUNKS)

    # The fake model gives identical text the identical vector, so searching
    # for a chunk's exact text must return that chunk with its metadata.
    hit = index.similarity_search(CHUNKS[2].page_content, k=1)[0]
    assert hit.page_content == CHUNKS[2].page_content
    assert hit.metadata == CHUNKS[2].metadata
