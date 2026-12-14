"""Stage 2, Chunk: split Documents into smaller, overlapping pieces.

Splits by Markdown headings first, then recursively down to about
config.CHUNK_SIZE characters with config.CHUNK_OVERLAP characters of overlap.

Input:  Documents from load.py.
Output: chunk Documents, each keeping its source metadata.

Implemented in M2.
"""
