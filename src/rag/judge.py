"""Stage 7, Judge: an OpenAI model evaluates one of Claude's answers.

The judge gets the question, the chunks Claude was given, Claude's answer and
the answer we expect. It gives:

  * Closeness: how many points of the expected answer Claude's answer covers.
    A point that is partly covered counts as half.
  * Verdict: pass, partial or fail, with the reason. It follows from the points,
    so it can't disagree with the closeness: all covered is a pass, none is a
    fail, anything between is partial. A mistake turns a pass into a partial.
  * Faithfulness (RAGAS): how many of the answer's claims the chunks support.
    A low score means that Claude added things from memory.
  * Relevance (RAGAS): does the answer address the question? RAGAS has the
    judge guess, three times, which question the answer belongs to, and
    compares the guesses with the real question by meaning.

Faithfulness and relevance don't look at the expected answer, so an answer can
score high on both and still be wrong. The verdict is there to catch that.

"I don't know" makes no claims, so RAGAS has nothing to measure (it would give
0 for relevance even when "I don't know" is right). It gets a verdict only.

A judge is a model too, and it can be wrong. Read its reason.

Each judgement makes up to 6 billed calls to OpenAI. Needs the eval extra:
pip install -e ".[eval]"
"""

import asyncio
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

# RAGAS reports usage statistics to its makers unless told not to, and reads
# this when it is imported.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import instructor
import openai
from instructor.core.exceptions import InstructorError
from pydantic import BaseModel, Field
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from rag import config
from rag.generate import NO_ANSWER, cost_usd, format_sources
from rag.retrieve import RetrievedChunk

# The question's kind and outlook are left out on purpose: they would give the
# verdict away.
PROMPT = """\
You check an answer written by a question-answering system about the FastAPI \
docs. The system only saw the sources below. Compare its answer with the \
expected answer, which is correct.

1. List the points the expected answer makes, usually 1 to 3. Use only what it \
says, and add nothing from the question or the sources. For each point, say \
whether the system's answer covers it:
- yes: it says the same, in any words or in code, or gives another way that \
does the same job.
- partly: it says some of it, or says it but isn't sure of it.
- no: it doesn't say it, or says the opposite.
2. Say whether the answer has a mistake: something that contradicts the \
expected answer or the sources. Extra correct details aren't mistakes.
3. Explain your marks in one or two short, plain sentences. If a point isn't \
fully covered, say whether the sources contained what was missing. If there is \
a mistake, name it.

If the expected answer says that "I don't know" is right, its only point is \
that the system says it doesn't know, and an answer that claims to solve the \
question doesn't cover it. In every other case "I don't know" covers nothing.

<question>
{question}
</question>

<sources>
{sources}
</sources>

<expected_answer>
{expected}
</expected_answer>

<system_answer>
{answer}
</system_answer>"""


class Point(BaseModel):
    point: str = Field(description="One point of the expected answer, in a few words")
    covered: Literal["yes", "partly", "no"]


COVERED = {"yes": 1.0, "partly": 0.5, "no": 0.0}


class Review(BaseModel):
    """The judge's reply. The reason is last, so it follows from the rest."""

    points: list[Point] = Field(min_length=1)
    has_mistake: bool
    reason: str

    @property
    def closeness(self) -> float:
        return sum(COVERED[point.covered] for point in self.points) / len(self.points)

    @property
    def verdict(self) -> str:
        if self.closeness == 0:
            return "fail"
        return "pass" if self.closeness == 1 and not self.has_mistake else "partial"


class JudgeError(RuntimeError):
    """The judge gave no usable verdict."""


@dataclass(frozen=True)
class Judgement:
    review: Review
    faithfulness: float | None  # 0 to 1. None: the answer makes no claims.
    relevance: float | None
    usage: dict  # input_tokens, output_tokens

    def as_dict(self) -> dict:
        return {
            "verdict": self.review.verdict,
            "reason": self.review.reason,
            "points": [point.model_dump() for point in self.review.points],
            "closeness": self.review.closeness,
            "faithfulness": self.faithfulness,
            "relevance": self.relevance,
            "usage": {"model": config.JUDGE_MODEL, **self.usage, "cost_usd": cost_usd(self.usage, config.JUDGE_MODEL)},
        }


class LocalEmbedding(BaseRagasEmbedding):
    """Lets RAGAS use our own embedding model, which is free."""

    def __init__(self, embed: Callable[[str], list[float]]):
        super().__init__()
        self.embed = embed

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self.embed(text)

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return self.embed(text)


def get_judge(client: openai.AsyncOpenAI, usage: dict) -> InstructorBaseRagasLLM:
    """The judge model. Adds the tokens of every call to `usage`."""
    llm = llm_factory(
        config.JUDGE_MODEL,
        client=client,
        # Has OpenAI enforce the reply's structure. RAGAS's default for OpenAI
        # only asks for JSON.
        mode=instructor.Mode.JSON_SCHEMA,
        max_tokens=config.JUDGE_MAX_TOKENS,
        reasoning_effort=config.JUDGE_EFFORT,
    )

    def count(response) -> None:
        if response.usage:
            usage["input_tokens"] += response.usage.prompt_tokens
            usage["output_tokens"] += response.usage.completion_tokens

    llm.client.on("completion:response", count)
    return llm


async def score(
    question: str,
    expected: str,
    chunks: list[RetrievedChunk],
    answer: str,
    llm: InstructorBaseRagasLLM,
    embed: Callable[[str], list[float]],
) -> tuple[Review, float | None, float | None]:
    """The review, faithfulness and relevance, worked out at the same time."""
    prompt = PROMPT.format(question=question, sources=format_sources(chunks), expected=expected, answer=answer)
    review = llm.agenerate(prompt, Review)
    if answer.strip() == NO_ANSWER:
        return await review, None, None
    contexts = [chunk.document.page_content for chunk in chunks]
    review, faithfulness, relevance = await asyncio.gather(
        review,
        Faithfulness(llm=llm).ascore(user_input=question, response=answer, retrieved_contexts=contexts),
        AnswerRelevancy(llm=llm, embeddings=LocalEmbedding(embed)).ascore(user_input=question, response=answer),
    )
    # RAGAS returns "not a number" when it finds no claims to check.
    supported = None if math.isnan(faithfulness.value) else faithfulness.value
    return review, supported, relevance.value


def judge(
    question: str,
    expected: str,
    chunks: list[RetrievedChunk],
    answer: str,
    embed: Callable[[str], list[float]],
) -> Judgement:
    """Evaluate one answer. This is billed by OpenAI."""
    if not config.OPENAI_API_KEY:
        raise config.SetupError("No OPENAI_API_KEY. Add it to .env to have answers judged.")
    usage = {"input_tokens": 0, "output_tokens": 0}

    async def run():
        async with openai.AsyncOpenAI(api_key=config.OPENAI_API_KEY, timeout=90) as client:
            return await score(question, expected, chunks, answer, get_judge(client, usage), embed)

    try:
        review, faithfulness, relevance = asyncio.run(run())
    except (openai.OpenAIError, InstructorError) as error:
        raise JudgeError(explain(error)) from error
    return Judgement(review, faithfulness, relevance, usage)


def explain(error: BaseException) -> str:
    """A readable message. Instructor wraps OpenAI's errors in its own."""
    cause: BaseException | None = error
    while cause:
        if isinstance(cause, openai.APIStatusError):
            detail = cause.body.get("message") if isinstance(cause.body, dict) else None
            return f"OpenAI API error {cause.status_code}: {detail or cause.message}"
        if isinstance(cause, openai.APIConnectionError):
            return "Could not reach the OpenAI API."
        cause = cause.__cause__ or cause.__context__
    return f"The judge gave no usable verdict ({type(error).__name__})."
