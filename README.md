# rag-fastapi-docs-qa
Ask questions about the FastAPI docs and get cited answers, built with LangChain.

> Work in progress. This README grows with each milestone.

## Setup

Requires Python 3.11.4 or newer.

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
scripts/      the commands you run: download the docs, ingest, ask, open the UI, evaluate
ui/           the page that shows what every pipeline step produced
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
| | `trace.py` records every sub-step for the UI | Both |
| 7. Evaluate | `scripts/evaluate.py` | Measuring quality |

## How RAG works here

Coming in M5: the architecture diagram and one paragraph per phase.

## Usage

### Build the index (M2)

```bash
python scripts/download_data.py    # FastAPI 0.168.0 docs into data/raw/ (once)
python scripts/ingest.py           # load, chunk, embed, store into chroma_db/
```

`ingest.py` prints what each stage did. Expect roughly:

```
1. Load: reading Markdown pages
   124 pages loaded (12 exclusion rules in config.py)
2. Chunk: headings, then up to 800 chars, 100 overlap
   2040 chunks, average 530 chars, longest 800, shortest 3
3. Embed: loading BAAI/bge-small-en-v1.5 (downloads on first run)
4. Store: embedding 2040 chunks into Chroma (the slow step)
   2040 chunks saved in ...s
```

The first run downloads the embedding model, and embedding takes a few minutes on a laptop CPU. Running `ingest.py` again rebuilds the index from scratch.

### Ask a question (M3)

```bash
python scripts/ask.py "How do I add CORS?"
```

This prints an answer with numbered citations, the docs pages behind them, and the tokens used. If the docs don't contain the answer, it says "I don't know". Each question makes one billed call to Claude, so it needs `ANTHROPIC_API_KEY` in `.env`. Use `-k 8` to retrieve more chunks. For a long question, try `python scripts/ask.py "$(cat ui/long-question.txt)"`.

### See inside the pipeline

```bash
python scripts/ui.py               # then open http://127.0.0.1:8790
```

The page has two rows. **Indexing** follows a docs page through load, chunk, embed and store. **Querying** follows your question through the matching steps: load, chunk, embed, retrieve and generate. Every card shows what the step really produced. Click one for the full output and its sub-steps: the raw Markdown, the chunks, the vectors, the similarity scores, the exact prompt, and the answer.

The querying row updates while you type, up to the finished prompt, which is free. Only the **Ask Claude** button sends it, which is billed.

### What the indexing stages do

1. **Load** (`load.py`) reads each Markdown page into a LangChain `Document` with its path, title and URL. It skips pages that would crowd out real answers (the 748 KB release notes, auto-generated API stubs, community pages; see `EXCLUDED_DOCS` in `config.py`). It also pastes each code example into the page, because the docs keep their code in separate files.
2. **Chunk** (`chunk.py`) splits each page by its `#`, `##` and `###` headings, then splits long sections into pieces of at most 800 characters. Every chunk keeps a link to its exact section, such as `https://fastapi.tiangolo.com/tutorial/cors/#origin`, for citations later.
3. **Embed** (`embed.py`) sets up `bge-small`, a small model that runs on the CPU and turns text into 384 numbers, so that texts with similar meanings get similar vectors.
4. **Store** (`store.py`) embeds every chunk and saves the vector, text and metadata in Chroma on disk, so this slow step runs once rather than for every question.

### What the querying stages do

5. **Retrieve** (`retrieve.py`) treats the question like a small page: it is loaded, split if it is longer than 800 characters, and embedded with the same model. It is not stored. Instead, Chroma returns the 4 chunks whose vectors are most similar to each piece. Without the split, the embedding model would silently ignore everything after its first 512 tokens (about 2,000 characters). `k` (`TOP_K` in `config.py`) sets how many: too few can miss the right chunk, too many add noise and cost.
6. **Generate** (`generate.py`) puts those chunks in the prompt as numbered sources and tells Claude to use nothing else, to cite them, and to say so when they don't contain the answer. This grounding reduces made-up answers, because the model reads instead of remembering, and every claim can be checked.

### Chunking and the chunk-size trade-off

- **Small chunks** match a question precisely, but they lose the surrounding context and can cut a code example in half.
- **Large chunks** keep context, but they mix several topics into one vector. That blurs the match, and each chunk uses more of the LLM's context window.
- **Overlap** (100 characters) repeats the end of each chunk at the start of the next, so a sentence cut at a boundary still appears whole in one of them.

800 characters is a middle ground; M4 measures it against other sizes.

The first split is by headings because each docs section is written to be about one topic. I wrote a small heading splitter rather than using LangChain's `MarkdownHeaderTextSplitter`, because that one strips the leading spaces from every line. Python examples lost their indentation, and the blank lines between paragraphs (which the second, size-based split relies on) disappeared.

## Evaluation

Coming in M4: the question set, hit rate and RAGAS scores.

## Experiments

Coming in M4 and M5: what changed when chunk size or `k` changed, with numbers.

## What I learned

Coming in M5.

## Credits and license

The FastAPI documentation is MIT licensed. This repo is MIT licensed too; see [LICENSE](LICENSE).
