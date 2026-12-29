"""Tests for stage 6, with a fake chat model: no API key, no cost."""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from rag import config
from rag.generate import GenerationError, build_messages, find_citations, generate, get_llm
from rag.retrieve import RetrievedChunk

CHUNKS = [
    RetrievedChunk(Document(page_content=text, metadata={"title": title, "url": url}), 0.8)
    for text, title, url in [
        ("Use CORSMiddleware.", "CORS", "https://example.com/cors/"),
        ("Use BackgroundTasks.", "Background Tasks", "https://example.com/background/"),
    ]
]


def fake_llm(content, stop_reason="end_turn"):
    reply = AIMessage(content=content, response_metadata={"stop_reason": stop_reason})
    return FakeMessagesListChatModel(responses=[reply])


def test_prompt_has_rules_numbered_sources_and_question():
    system, human = build_messages("How do I add CORS?", CHUNKS)
    assert "only the numbered sources" in system.content
    assert '<source id="1" title="CORS" url="https://example.com/cors/">\nUse CORSMiddleware.' in human.content
    assert '<source id="2"' in human.content
    assert human.content.endswith("Question: How do I add CORS?")


def test_find_citations():
    assert find_citations("Do this [2]. Then that [1][2].", 2) == [2, 1]
    assert find_citations("No such source [7], [0].", 2) == []
    assert find_citations("Use `items[1]` or:\n```python\nx = [1]\n```\n", 2) == []


def test_generate_skips_thinking_and_finds_cited_sources():
    content = [{"type": "thinking", "thinking": "[2]?"}, {"type": "text", "text": "Add it [1]."}]
    answer = generate("q", CHUNKS, fake_llm(content))
    assert answer.text == "Add it [1]."
    assert answer.cited == [1]
    assert answer.chunks == CHUNKS


@pytest.mark.parametrize("content, stop_reason", [("", "refusal"), ("Half an ans", "max_tokens"), ("", "end_turn")])
def test_generate_rejects_unusable_replies(content, stop_reason):
    with pytest.raises(GenerationError):
        generate("q", CHUNKS, fake_llm(content, stop_reason))


def test_missing_api_key_is_a_setup_error(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", None)
    with pytest.raises(config.SetupError):
        get_llm()
