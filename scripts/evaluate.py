"""Stage 7, Evaluate: run eval/questions.jsonl and write eval/results.md.

Usage: python scripts/evaluate.py

Measures the search only: hit rate and MRR (explained in rag/evaluation.py).
Free, because Claude isn't called. Needs the index (scripts/ingest.py).

To see whether a change helps, run this, make the change (rebuild the index if
it affects stages 1 to 4), run it again, and look at `git diff eval/results.md`.
"""

import sys

from rag import config, pipeline
from rag.evaluation import expected_rank, hit_rate, load_questions, mrr
from rag.retrieve import RetrievedChunk, retrieve

RESULTS_FILE = config.QUESTIONS_FILE.with_name("results.md")
KS = sorted({1, 2, 4, 6, 8, 10, config.TOP_K})
KINDS = {"direct": "Direct, in the docs' words", "reworded": "Reworded, as a user would ask"}


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in lines)


def score_cells(ranks: list[int | None]) -> list[str]:
    found = sum(rank is not None for rank in ranks)
    return [f"{found} of {len(ranks)}", f"{hit_rate(ranks):.0%}", f"{mrr(ranks):.3f}"]


def report(questions: list[dict], found: dict[int, list[list[RetrievedChunk]]], chunk_count: int) -> str:
    """The text of results.md. found[k][i] holds the chunks for question i."""
    # Questions the docs don't answer have no expected page, so they can't be a hit.
    scored = [i for i, question in enumerate(questions) if question["sources"]]
    ranks = {
        k: {i: expected_rank(chunks[i], questions[i]["sources"]) for i in scored}
        for k, chunks in found.items()
    }
    now = ranks[config.TOP_K]
    kinds = {name: [now[i] for i in scored if questions[i]["kind"] == kind] for kind, name in KINDS.items()}
    missed = [i for i in scored if now[i] is None]

    def pages(chunks: list[RetrievedChunk]) -> str:
        return ", ".join(dict.fromkeys(f"`{chunk.document.metadata['source']}`" for chunk in chunks))

    parts = [
        "# Evaluation results",
        "Written by `python scripts/evaluate.py`. Don't edit by hand.",
        "## Search",
        f"FastAPI {config.FASTAPI_DOCS_VERSION} docs, {chunk_count:,} chunks of up to {config.CHUNK_SIZE} "
        f"characters with {config.CHUNK_OVERLAP} overlap, `{config.EMBEDDING_MODEL}`, k = {config.TOP_K}.",
        table(
            ["Questions", "Expected page found", "Hit rate", "MRR"],
            [[name, *score_cells(group)] for name, group in kinds.items() if group]
            + [["**All**", *score_cells(list(now.values()))]],
        ),
        f"The {len(questions) - len(scored)} questions the docs don't answer are left out, because no page is "
        "right for them.",
        "A hit means that the right page was found. It doesn't mean that the right part of the page was found, "
        "or that Claude's answer is right.",
        "### What k changes",
        table(
            ["k", "Expected page found", "Hit rate", "MRR", "Average characters sent to Claude"],
            [
                [
                    f"**{k}** (now)" if k == config.TOP_K else k,
                    *score_cells(list(ranks[k].values())),
                    f"{sum(len(c.document.page_content) for i in scored for c in found[k][i]) // len(scored):,}",
                ]
                for k in found
            ],
        ),
        "### Missed questions",
        table(
            ["Question", "Expected", "Found instead"],
            [
                [
                    questions[i]["question"],
                    " or ".join(f"`{source}`" for source in questions[i]["sources"]),
                    pages(found[config.TOP_K][i]),
                ]
                for i in missed
            ],
        )
        if missed
        else "None.",
        "### Every question",
        table(
            ["Question", "Kind", "Place of the expected page"],
            [[questions[i]["question"], questions[i]["kind"], now[i] or "missed"] for i in scored],
        ),
    ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    questions = load_questions()
    try:
        index, embeddings = pipeline.index(), pipeline.embeddings()
    except config.SetupError as error:
        sys.exit(str(error))
    found = {k: [retrieve(q["question"], index, embeddings, k) for q in questions] for k in KS}
    text = report(questions, found, len(index.get(include=[])["ids"]))
    RESULTS_FILE.write_text(text, encoding="utf-8")
    print(text.split("### Every question")[0])
    print(f"Saved in {RESULTS_FILE.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
