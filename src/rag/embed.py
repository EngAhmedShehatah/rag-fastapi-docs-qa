"""Stage 3, Embed: set up the model that turns text into vectors.

Uses config.EMBEDDING_MODEL (bge-small), running locally on the CPU.
The same model embeds the chunks (indexing) and the questions (querying).

Input:  text.
Output: an embeddings object that LangChain and Chroma can call.

Implemented in M2.
"""
