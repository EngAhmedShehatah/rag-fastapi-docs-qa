"""Stage 5, Retrieve: find the chunks most relevant to a question.

The question goes through the same steps as a docs page (stages 1 to 4), up to
the store, which is searched instead of added to:
  1. Load: take the text, from the command line or the UI instead of a file.
  2. Chunk: a question of up to config.CHUNK_SIZE characters stays in one
     piece. A longer one is split, by the same rule as a long docs section.
  3. Embed: turn each piece into a vector, with the same model as the chunks,
     so both are points in the same 384-dimensional space.
  4. Search the store: ask Chroma for the k chunk vectors closest to each
     piece's vector. The question itself is not saved.
Then the chunks found for all pieces are put in one list, without duplicates,
and a chunk that cuts a code example is replaced by its completed version.

Why split a long question? bge-small reads at most 512 tokens (about 2,000
characters of English) and silently ignores the rest. And one vector for a long
text that asks several things is a blur of all of them. The price: pieces that
are only background story bring in chunks that don't help.

"Close" means a small angle between two vectors (cosine similarity). 1.0 is the
same direction, and 0 is unrelated. The scores rank chunks for one question.
They are not a percentage of correctness: a question the docs can't answer
still gets its k closest chunks, just less similar ones. Refusing to answer is
the job of the prompt in stage 6.

What k controls (config.TOP_K = 4, for each piece):
  * Small k: a short, focused prompt, but the right chunk may be missed.
  * Large k: the right chunk is more likely to be in there, but so is noise,
    and every chunk costs tokens.

Input:  a question string.
Output: the chunks found, most similar first, with their sources and scores.
"""

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config


@dataclass(frozen=True)
class RetrievedChunk:
    """One search hit: the chunk, and how similar it is to the question."""

    document: Document
    similarity: float


def load_question(text: str) -> str:
    """Step 1: the question as typed, without spaces or blank lines around it."""
    return text.strip()


def split_question(question: str) -> list[str]:
    """Step 2: the question in pieces of <= CHUNK_SIZE characters (often just one)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_text(question)


def embed_question(piece: str, embeddings: Embeddings) -> list[float]:
    """Step 3: turn one piece into a vector (embed.py adds bge's prefix)."""
    return embeddings.embed_query(piece)


def search(vector: list[float], index: Chroma, k: int = config.TOP_K) -> list[RetrievedChunk]:
    """Step 4: the k chunks whose vectors are closest to `vector`."""
    # Despite its name, this method returns cosine distances (0 = identical).
    hits = index.similarity_search_by_vector_with_relevance_scores(vector, k=k)
    return [RetrievedChunk(document, 1 - distance) for document, distance in hits]


def merge(hits_per_piece: list[list[RetrievedChunk]]) -> list[RetrievedChunk]:
    """All chunks found, best first. One found by several pieces is kept once."""
    best: dict[str, RetrievedChunk] = {}
    for hit in (hit for hits in hits_per_piece for hit in hits):
        id_ = hit.document.id
        if id_ not in best or hit.similarity > best[id_].similarity:
            best[id_] = hit
    return sorted(best.values(), key=lambda hit: hit.similarity, reverse=True)


def complete(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """The chunks as Claude gets them: code examples whole, and no text twice.

    chunk.py saved the completed text of every chunk that cuts an example. Two
    chunks of one section can then overlap, for example both halves of an
    example. Those are joined, and keep the place and id of the better one.
    """
    results: list[tuple[int, str, RetrievedChunk]] = []  # (start in section, text, hit)
    for hit in hits:
        meta = hit.document.metadata
        start = meta.get("full_start", meta["start"])
        text = meta.get("full_text", hit.document.page_content)
        place = None
        for i, (other_start, other_text, other) in reversed(list(enumerate(results))):
            same_section = all(meta[key] == other.document.metadata[key] for key in ("source", "section"))
            if same_section and start <= other_start + len(other_text) and other_start <= start + len(text):
                (first_start, first), (second_start, second) = sorted([(start, text), (other_start, other_text)])
                start, text = first_start, first + second[first_start + len(first) - second_start :]
                hit, place = other, i
                del results[i]
        results.insert(len(results) if place is None else place, (start, text, hit))
    return [
        RetrievedChunk(
            Document(id=hit.document.id, page_content=text, metadata=hit.document.metadata), hit.similarity
        )
        for _, text, hit in results
    ]


def retrieve(
    question: str, index: Chroma, embeddings: Embeddings, k: int = config.TOP_K
) -> list[RetrievedChunk]:
    """All steps: the k chunks most similar to each piece, with whole code examples."""
    pieces = split_question(load_question(question))
    return complete(merge([search(embed_question(piece, embeddings), index, k) for piece in pieces]))
