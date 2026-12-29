"""Pipeline: wire retrieve (stage 5) and generate (stage 6) together.

ask(question) is the whole querying phase in one call. scripts/ask.py,
scripts/ui.py and scripts/evaluate.py all go through this module.

The embedding model, the index and the Claude client are slow to set up, so
each is created once, on first use, and reused for every question after that.
"""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from rag import config
from rag.embed import get_embeddings
from rag.generate import Answer, generate, get_llm
from rag.retrieve import retrieve
from rag.store import open_index


@lru_cache(maxsize=1)
def embeddings() -> Embeddings:
    return get_embeddings()


@lru_cache(maxsize=1)
def index() -> Chroma:
    """The saved index. Fails with a clear message if ingest.py hasn't run."""
    hint = "Run: python scripts/download_data.py, then python scripts/ingest.py"
    if not config.CHROMA_DIR.is_dir():
        raise config.SetupError(f"No index in {config.CHROMA_DIR}. {hint}")
    saved = open_index(embeddings())
    first = saved.get(limit=1, include=["metadatas"])["metadatas"]
    if not first:
        raise config.SetupError(f"The index in {config.CHROMA_DIR} is empty. {hint}")
    if "start" not in first[0]:
        raise config.SetupError("The index is from an older version. Run: python scripts/ingest.py")
    return saved


@lru_cache(maxsize=1)
def llm() -> BaseChatModel:
    return get_llm()


def ask(question: str, k: int = config.TOP_K) -> Answer:
    """Answer a question about FastAPI from its docs, with cited sources."""
    client = llm()  # first, so a missing key fails before the slow model loads
    chunks = retrieve(question, index(), embeddings(), k)
    return generate(question, chunks, client)
