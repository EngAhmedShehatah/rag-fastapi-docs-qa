"""Stage 5, Retrieve: find the chunks most relevant to a question.

Embeds the question and returns the config.TOP_K most similar chunks from
the Chroma index.

Input:  a question string.
Output: the top-k chunk Documents with their sources.

Implemented in M3.
"""
