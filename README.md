# rag-fastapi-docs-qa
Ask questions about the FastAPI docs and get cited answers, built with LangChain.

> Work in progress. This README grows with each milestone.

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # add ".[dev,eval]" for the evaluation tools (M4)
cp .env.example .env               # then put your ANTHROPIC_API_KEY in .env
pytest                             # quick check that the install works
```

The first install downloads PyTorch (needed by the embedding model), so it can take a while. The first indexing run also downloads the `BAAI/bge-small-en-v1.5` model from Hugging Face.

## Project layout

```
src/rag/      the pipeline: one module per RAG stage, plus config.py for all settings
scripts/      the commands you run: download the docs, ingest, ask, evaluate
eval/         evaluation questions and the generated results
notebooks/    a step-by-step walkthrough of the pipeline
docs/         the architecture diagram and other write-up assets
tests/        automated checks, run with pytest
data/raw/     the downloaded FastAPI docs (created locally, gitignored)
chroma_db/    the saved vector index (created locally, gitignored)
```

Inside `src/rag/`, the file order follows the pipeline:

| Stage | Module | Phase |
|---|---|---|
| 1. Load | `load.py` | Indexing (run once) |
| 2. Chunk | `chunk.py` | Indexing |
| 3. Embed | `embed.py` | Indexing |
| 4. Store | `store.py` | Indexing |
| 5. Retrieve | `retrieve.py` | Querying (every question) |
| 6. Generate | `generate.py` | Querying |
| | `pipeline.py` wires 5 and 6 into `ask(question)` | Querying |
| 7. Evaluate | `scripts/evaluate.py` | Measuring quality |

## How RAG works here

Coming in M5: the architecture diagram and one paragraph per phase.

## Usage

Coming in M2 (`ingest.py`) and M3 (`ask.py`).

## Evaluation

Coming in M4: the question set, hit rate and RAGAS scores.

## Experiments

Coming in M4 and M5: what changed when chunk size or `k` changed, with numbers.

## What I learned

Coming in M5.

## Credits and license

The FastAPI documentation is MIT licensed. This repo is MIT licensed too; see [LICENSE](LICENSE).
