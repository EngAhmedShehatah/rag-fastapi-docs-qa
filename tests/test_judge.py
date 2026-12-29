"""Tests for the judge, with a fake model, so nothing is billed."""

import asyncio

import pytest
from langchain_core.documents import Document

pytest.importorskip("ragas", reason='needs pip install -e ".[eval]"')

from ragas.llms.base import InstructorBaseRagasLLM

from rag import config, judge
from rag.generate import NO_ANSWER
from rag.retrieve import RetrievedChunk

CHUNKS = [RetrievedChunk(Document(page_content="Use CORSMiddleware.", metadata={"title": "CORS", "url": "https://x/"}), 0.9)]


class FakeJudge(InstructorBaseRagasLLM):
    """Replies by the kind of reply asked for, and keeps the prompts."""

    def __init__(self):
        self.prompts = []

    async def agenerate(self, prompt, response_model):
        self.prompts.append(prompt)
        replies = {
            "Review": {
                "points": [{"point": "a", "covered": "yes"}, {"point": "b", "covered": "no"}],
                "has_mistake": False,
                "reason": "One is missing.",
            },
            "StatementGeneratorOutput": {"statements": ["one", "two"]},
            "NLIStatementOutput": {
                "statements": [
                    {"statement": "one", "reason": "", "verdict": 1},
                    {"statement": "two", "reason": "", "verdict": 0},
                ]
            },
            "AnswerRelevanceOutput": {"question": "How?", "noncommittal": 0},
        }
        return response_model(**replies[response_model.__name__])

    def generate(self, prompt, response_model):
        raise NotImplementedError


def score(answer):
    llm = FakeJudge()
    result = asyncio.run(judge.score("How do I add CORS?", "Use {braces}", CHUNKS, answer, llm, lambda text: [1.0, 0.0]))
    return llm, result


def test_the_judge_sees_everything_and_gives_all_scores():
    llm, (review, faithfulness, relevance) = score("Add `{CORSMiddleware}` [1].")
    for part in ("How do I add CORS?", "Use {braces}", "Use CORSMiddleware.", "Add `{CORSMiddleware}` [1]."):
        assert part in llm.prompts[0]
    assert (faithfulness, relevance) == (0.5, 1.0)
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    data = judge.Judgement(review, faithfulness, relevance, usage).as_dict()
    assert (data["verdict"], data["closeness"]) == ("partial", 0.5)


def test_i_dont_know_gets_only_a_verdict():
    llm, (review, faithfulness, relevance) = score(NO_ANSWER)
    assert len(llm.prompts) == 1
    assert review.verdict == "partial"
    assert faithfulness is None and relevance is None


@pytest.mark.parametrize(
    ("covered", "has_mistake", "closeness", "verdict"),
    [
        (["yes", "yes"], False, 1, "pass"),
        (["yes", "yes"], True, 1, "partial"),
        (["yes", "partly"], False, 0.75, "partial"),
        (["partly"], False, 0.5, "partial"),
        (["no", "no"], False, 0, "fail"),
    ],
)
def test_the_verdict_follows_from_the_points(covered, has_mistake, closeness, verdict):
    points = [{"point": "x", "covered": c} for c in covered]
    review = judge.Review(points=points, has_mistake=has_mistake, reason="")
    assert (review.closeness, review.verdict) == (closeness, verdict)


def test_a_missing_key_is_explained(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    with pytest.raises(config.SetupError, match="OPENAI_API_KEY"):
        judge.judge("Q?", "E", CHUNKS, "A", lambda text: [1.0])
