"""Indexing: run stages 1 to 4 (load, chunk, embed, store).

Usage: python scripts/download_data.py   (once, to get the docs)
       python scripts/ingest.py

Reads the FastAPI docs from data/raw/, and saves a Chroma index in chroma_db/.
Running it again rebuilds the index from scratch. It prints what each stage
did, so you can see the pipeline at work.
"""

import logging
import sys
import time

from rag import config
from rag.chunk import chunk_documents
from rag.embed import get_embeddings
from rag.load import load_documents
from rag.store import build_index


def main() -> None:
    # Show our own pipeline's warnings (like a dropped include) in a short
    # format. Libraries keep their own logging untouched.
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("  %(levelname)s: %(message)s"))
    logging.getLogger("rag").addHandler(handler)
    if not config.DOCS_DIR.is_dir():
        sys.exit(f"No docs in {config.DOCS_DIR}. Run: python scripts/download_data.py")

    start = time.perf_counter()

    print("1. Load: reading Markdown pages")
    pages = load_documents()
    print(f"   {len(pages)} pages loaded ({len(config.EXCLUDED_DOCS)} exclusion rules in config.py)")

    print(f"2. Chunk: headings, then up to {config.CHUNK_SIZE} chars, {config.CHUNK_OVERLAP} overlap")
    chunks = chunk_documents(pages)
    if not chunks:
        sys.exit("No chunks were produced; nothing to index.")
    lengths = [len(chunk.page_content) for chunk in chunks]
    print(
        f"   {len(chunks)} chunks, average {sum(lengths) // len(lengths)} chars, "
        f"longest {max(lengths)}, shortest {min(lengths)}"
    )

    print(f"3. Embed: loading {config.EMBEDDING_MODEL} (downloads on first run)")
    embeddings = get_embeddings()

    print(f"4. Store: embedding {len(chunks)} chunks into Chroma (the slow step)")
    store_start = time.perf_counter()
    index = build_index(chunks, embeddings)
    count = len(index.get(include=[])["ids"])  # ask Chroma what it actually saved
    print(f"   {count} chunks saved in {time.perf_counter() - store_start:.0f}s")

    print(
        f"Done in {time.perf_counter() - start:.0f}s. Index: {config.CHROMA_DIR} "
        f"(collection {config.COLLECTION_NAME!r})"
    )


if __name__ == "__main__":
    main()
