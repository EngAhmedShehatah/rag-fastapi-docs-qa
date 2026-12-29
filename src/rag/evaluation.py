"""Stage 7, Evaluate: the questions, and how a search is scored.

Used by scripts/evaluate.py and the evaluation page.

Each line of eval/questions.jsonl is one question:
  question  what we ask the pipeline
  kind      "direct" (uses the docs' own words), "reworded" (how somebody who
            hasn't read the docs would ask), or "not_in_docs"
  sources   the docs pages that answer it. Finding any one of them is a hit.
            Empty for "not_in_docs", where "I don't know" is the right answer.
  answer    the answer we expect, in short. Claude never sees it.

Two scores for the search, both free because Claude isn't called:
  * Hit rate: for how many questions is an expected page among the chunks
    found? 1.0 is all of them.
  * MRR (mean reciprocal rank): how high up is it? A question scores 1 if the
    expected page comes first, 1/2 if second, 1/3 if third, 0 if it is missing.
    MRR is the average, so it also moves when a page only changes places.
"""

import json

from rag import config
from rag.retrieve import RetrievedChunk


def load_questions() -> list[dict]:
    lines = config.QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def expected_rank(chunks: list[RetrievedChunk], sources: list[str]) -> int | None:
    """The place (from 1) of the first chunk from an expected page, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk.document.metadata["source"] in sources:
            return rank
    return None


def hit_rate(ranks: list[int | None]) -> float:
    return sum(rank is not None for rank in ranks) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / rank for rank in ranks if rank) / len(ranks)


def outlook(question: dict, chunks: list[RetrievedChunk]) -> str | None:
    """What to expect from the answer, judging only by what the search found.

    "likely_to_fail": the docs answer it, but the search misses the right page.
    "should_not_know": the docs don't answer it, so "I don't know" is correct.
    None: nothing special. The answer can still turn out wrong.

    This is for people comparing answers. A judge must never see it, because it
    would give the verdict away.
    """
    if not question["sources"]:
        return "should_not_know"
    return "likely_to_fail" if expected_rank(chunks, question["sources"]) is None else None
