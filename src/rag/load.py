"""Stage 1, Load: read the FastAPI Markdown files into LangChain Documents.

Input:  Markdown files in config.DATA_DIR.
Output: a list of Document objects (page text + metadata such as file path
        and page title, which later become the answer's citations).

Implemented in M2.
"""
