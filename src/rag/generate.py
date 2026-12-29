"""Stage 6, Generate: write a grounded answer with Claude.

The retrieved chunks go into the prompt as numbered sources, and the system
prompt tells Claude to use only those, to cite them as [1], [2], and to say it
doesn't know when they don't contain the answer.

Why grounding reduces hallucination: without sources, a model answers from what
it remembers from training, which can be outdated or wrong, and nobody can
check it. With sources, answering becomes reading comprehension, and every
claim points at a page you can open. It reduces hallucination but doesn't
remove it: the model can still misread a source, and it can't make up for bad
retrieval.

Input:  a question + retrieved chunks.
Output: an Answer: the text, the sources it cites, and the token usage.
"""

import re
from dataclasses import dataclass, field

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from rag import config
from rag.retrieve import RetrievedChunk

NO_ANSWER = "I don't know. The FastAPI docs I searched don't answer this."

SYSTEM_PROMPT = f"""\
You answer questions about the FastAPI web framework, using only the numbered \
sources in the user's message. The sources are excerpts from the FastAPI docs.

- Use only facts stated in the sources. Do not add facts from memory, even if \
you are sure of them.
- After each claim, cite the source it comes from, like [1] or [2][3]. Cite a \
code example in the sentence that introduces it, never on a line of its own.
- If the sources don't contain the answer, reply with exactly this and nothing \
else: {NO_ANSWER}
- If they answer only part of the question, answer that part and say what is \
missing.
- Be brief. Include a short code example when the sources have one that helps."""

# A citation in the answer: "[2]". Code such as `items[0]` or `list[1]` has a
# word character right before the bracket, so it doesn't count.
CITATION_RE = re.compile(r"(?<!\w)\[(\d+)\]")
CODE_BLOCK_RE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)


class GenerationError(RuntimeError):
    """Claude returned no usable answer (it refused, or was cut off)."""


@dataclass(frozen=True)
class Answer:
    """The answer, plus everything needed to check where it came from."""

    text: str
    chunks: list[RetrievedChunk]  # every source Claude was given, in [n] order
    cited: list[int]  # the source numbers the answer uses, e.g. [1, 3]
    usage: dict = field(default_factory=dict)  # input_tokens, output_tokens, ...


def format_sources(chunks: list[RetrievedChunk]) -> str:
    """Number the chunks from 1 and wrap each in a tag with its title and URL."""
    return "\n\n".join(
        f'<source id="{number}" title="{chunk.document.metadata["title"]}" '
        f'url="{chunk.document.metadata["url"]}">\n{chunk.document.page_content}\n</source>'
        for number, chunk in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[BaseMessage]:
    """The full prompt: the rules, then the sources, then the question."""
    return [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(f"{format_sources(chunks)}\n\nQuestion: {question}"),
    ]


def find_citations(text: str, source_count: int) -> list[int]:
    """The source numbers cited in `text`, in order of first use.

    Ignores code blocks, and numbers that match no source.
    """
    numbers = [int(n) for n in CITATION_RE.findall(CODE_BLOCK_RE.sub("", text))]
    return list(dict.fromkeys(n for n in numbers if 1 <= n <= source_count))


def get_llm() -> BaseChatModel:
    """The Claude model from config.py. Needs ANTHROPIC_API_KEY in .env."""
    if not config.ANTHROPIC_API_KEY:
        raise config.SetupError("No ANTHROPIC_API_KEY. Copy .env.example to .env and add your key.")
    return ChatAnthropic(
        model=config.LLM_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        api_key=config.ANTHROPIC_API_KEY,
    )


def cost_usd(usage: dict, model: str = config.LLM_MODEL) -> float | None:
    """What one call cost, or None if config.LLM_PRICES doesn't list the model."""
    if model not in config.LLM_PRICES:
        return None
    price_in, price_out = config.LLM_PRICES[model]
    return (usage.get("input_tokens", 0) * price_in + usage.get("output_tokens", 0) * price_out) / 1e6


def generate(question: str, chunks: list[RetrievedChunk], llm: BaseChatModel) -> Answer:
    """Ask Claude to answer `question` from `chunks`. This is the billed step."""
    reply = llm.invoke(build_messages(question, chunks))
    # These two arrive as normal replies, not as exceptions, so check for them.
    stop_reason = reply.response_metadata.get("stop_reason")
    if stop_reason == "refusal":
        raise GenerationError("Claude declined to answer this question.")
    if stop_reason == "max_tokens":
        raise GenerationError("The answer was cut off. Raise LLM_MAX_TOKENS in config.py.")
    text = reply.text.strip()  # only the answer; "thinking" blocks are skipped
    if not text:
        raise GenerationError(f"Claude returned an empty answer (stop reason: {stop_reason}).")
    return Answer(
        text=text,
        chunks=chunks,
        cited=find_citations(text, len(chunks)),
        usage=dict(reply.usage_metadata or {}),
    )
