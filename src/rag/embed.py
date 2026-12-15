"""Stage 3, Embed: set up the model that turns text into vectors.

An embedding model maps a piece of text to a list of numbers (a vector; 384 of
them for bge-small) so that texts with similar meaning get vectors that point
in similar directions. Retrieval then becomes "find the chunk vectors closest
to the question's vector".

Uses config.EMBEDDING_MODEL (BAAI/bge-small-en-v1.5), running locally on the
CPU through sentence-transformers. The first call downloads the model (about
130 MB) from Hugging Face and caches it.

The same model must embed the chunks (indexing) and the questions (querying),
or the two kinds of vector would not be comparable.

Input:  text.
Output: an Embeddings object that LangChain and Chroma call for us:
        embed_documents(texts) for chunks, embed_query(text) for questions.
"""

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from rag import config


def get_embeddings() -> Embeddings:
    """The bge-small embedding model, set up the way its model card recommends."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        # Normalised vectors have length 1, so cosine similarity is just a dot
        # product, and scores are comparable between questions.
        encode_kwargs={"normalize_embeddings": True},
        # Questions (not chunks) get bge's search instruction in front.
        query_encode_kwargs={
            "normalize_embeddings": True,
            "prompt": config.BGE_QUERY_INSTRUCTION,
        },
    )
