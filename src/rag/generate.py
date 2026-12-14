"""Stage 6, Generate: write a grounded answer with Claude.

Puts the retrieved chunks into a prompt that tells config.LLM_MODEL to answer
only from that context, cite its sources, and say "I don't know" otherwise.

Input:  a question + retrieved chunks.
Output: an answer with cited sources.

Implemented in M3.
"""
