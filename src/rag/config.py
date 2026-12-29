"""All pipeline settings in one place.

Every stage reads its settings from here, so an experiment (for example a
different chunk size or k) is a one-line change. Secrets and per-machine
overrides come from a `.env` file in the project root (see `.env.example`).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root: src/rag/config.py -> parents[2] is the repo folder.
# This works because the project is installed in editable mode (pip install -e .).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read .env (if present) into environment variables. A missing .env is fine.
load_dotenv(PROJECT_ROOT / ".env")


class SetupError(RuntimeError):
    """Something the user has to do first is missing (the index, the API key)."""


# --- Data -------------------------------------------------------------------
# Where scripts/download_data.py puts the FastAPI Markdown docs (gitignored).
DATA_DIR = PROJECT_ROOT / "data" / "raw"
# Which FastAPI release to take the docs from. Pinned so every run (and every
# reader of this repo) indexes exactly the same text.
FASTAPI_DOCS_VERSION = "0.168.0"
# The download keeps the repo's own layout under DATA_DIR, so the English
# Markdown pages end up here, and the code examples in DATA_DIR / "docs_src".
DOCS_DIR = DATA_DIR / "docs" / "en" / "docs"
# Public site the pages are served from; used to build citation links.
DOCS_BASE_URL = "https://fastapi.tiangolo.com/"
# Pages (paths relative to DOCS_DIR) left out of the index. A path ending in
# "/" skips a whole folder. They are left out because they would crowd out or
# dilute real answers:
EXCLUDED_DOCS = {
    "reference/",  # auto-generated API stubs ("::: fastapi.FastAPI"), almost no text
    "release-notes.md",  # 748 KB changelog, half the corpus, rarely the answer
    # Project and community pages, not about using FastAPI:
    "_llm-test.md",
    "agent-banner.md",
    "translation-banner.md",
    "management.md",
    "fastapi-people.md",
    "external-links.md",
    "newsletter.md",
    "translations.md",
    "contributing.md",
    "help-fastapi.md",
}

# --- Vector store (stage 4) -------------------------------------------------
# Where Chroma saves the index on disk (gitignored).
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
# Name of the collection inside Chroma that holds the doc chunks.
COLLECTION_NAME = "fastapi_docs"

# --- Embeddings (stage 3) ---------------------------------------------------
# Small, free model that runs on a laptop CPU. Questions and chunks must be
# embedded with the same model so they live in the same vector space.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# bge models were trained with this prefix on short search queries (not on the
# passages being searched). The model card recommends adding it to questions.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# --- Chunking (stage 2) -----------------------------------------------------
# Target chunk length in characters, and how many characters neighbouring
# chunks share so a sentence cut at a boundary is not lost.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# --- Retrieval (stage 5) ----------------------------------------------------
# How many of the most similar chunks are handed to the LLM. A question longer
# than CHUNK_SIZE is split, and then this counts for each piece.
TOP_K = 4

# --- Generation (stage 6) ---------------------------------------------------
# Claude model that writes the answer. Override with LLM_MODEL in .env.
# Note: do not add temperature/top_p/top_k settings; this model rejects
# non-default sampling values.
LLM_MODEL = os.getenv("LLM_MODEL") or "claude-sonnet-5-5"  # blank in .env -> default
# US dollars per million tokens: (input, output). The API reports the tokens of
# each call but not its price, so generate.py works the cost out from these.
# Check them against https://claude.com/pricing and, for the judge below,
# https://developers.openai.com/api/docs/pricing (last checked in December 2026).
LLM_PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
    "gpt-6.1-terra": (1.00, 5.00),
}
# Upper limit on response length, in tokens. The model "thinks" before it
# answers and thinking counts toward this limit, so keep it generous.
LLM_MAX_TOKENS = 16000
# Read from .env. None until you add it (a blank value also counts as None);
# generate.py checks it.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY") or None

# --- Evaluation (stage 7) ---------------------------------------------------
QUESTIONS_FILE = PROJECT_ROOT / "eval" / "questions.jsonl"
# The OpenAI model that judges Claude's answers. It comes from another company
# on purpose: a model may go easy on answers written by itself or a sibling.
# Keep the same judge while comparing results, because each judge is a little
# more or less strict.
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "gpt-6.1-terra"
# How long the judge thinks, and its limit per call, thinking included.
JUDGE_EFFORT = "low"
JUDGE_MAX_TOKENS = 8000
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or None  # judge.py checks it
