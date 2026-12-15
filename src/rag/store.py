"""Stage 4, Store: build and open the Chroma vector index.

A vector store keeps, for every chunk, its vector, its text and its metadata,
and can quickly find the vectors closest to a question's vector. Chroma saves
it all in config.CHROMA_DIR, so the slow embedding step runs once at indexing
time and every question afterwards reuses the saved index.

Input:  chunk Documents (chunk.py) + the embeddings (embed.py).
Output: a Chroma vector store on disk, in collection config.COLLECTION_NAME.
"""

from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag import config

# Compare vectors by the angle between them (cosine), the measure bge was
# trained for. Chroma's default is squared Euclidean distance.
COLLECTION_METADATA = {"hnsw:space": "cosine"}


def chunk_ids(chunks: list[Document]) -> list[str]:
    """Readable, stable ids: "tutorial/cors.md:0", "tutorial/cors.md:1", ..."""
    seen: Counter[str] = Counter()
    ids = []
    for chunk in chunks:
        source = chunk.metadata["source"]
        ids.append(f"{source}:{seen[source]}")
        seen[source] += 1
    return ids


def open_index(
    embeddings: Embeddings,
    persist_dir: Path = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Open the saved index (creating an empty one if it doesn't exist yet)."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_metadata=COLLECTION_METADATA,
    )


def build_index(
    chunks: list[Document],
    embeddings: Embeddings,
    persist_dir: Path = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> Chroma:
    """Embed every chunk and save it in a fresh Chroma collection.

    Any existing collection with the same name is deleted first, so running
    ingest twice rebuilds the index instead of adding every chunk twice.
    This is where the embedding model does its (slow) work. If it is stopped
    half way, the collection is left incomplete: just run ingest again.
    """
    open_index(embeddings, persist_dir, collection_name).delete_collection()
    return Chroma.from_documents(
        chunks,
        embedding=embeddings,
        ids=chunk_ids(chunks),
        collection_name=collection_name,
        persist_directory=str(persist_dir),
        collection_metadata=COLLECTION_METADATA,
    )
