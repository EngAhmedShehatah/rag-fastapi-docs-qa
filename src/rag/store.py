"""Stage 4, Store: build and open the Chroma vector index.

Saves each chunk's vector, text and metadata in config.CHROMA_DIR under
config.COLLECTION_NAME, so indexing runs once and querying reuses it.

Input:  chunk Documents + the embeddings from embed.py.
Output: a Chroma vector store on disk.

Implemented in M2.
"""
