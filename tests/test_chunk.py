"""Placeholder test so pytest runs. M2 replaces it with real chunking tests."""

from rag import chunk, config  # noqa: F401  (import check for chunk.py)


def test_chunk_settings_are_sane():
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE
    assert config.TOP_K > 0
