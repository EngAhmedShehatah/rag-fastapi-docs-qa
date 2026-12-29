"""Tests for the UI records, on a tiny index with fake models (no API call)."""

import json

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from rag import config, pipeline, trace
from rag.chunk import chunk_documents
from rag.load import load_page
from rag.store import build_index

SOURCE = "tutorial/cors.md"
USAGE = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}


@pytest.fixture(autouse=True)
def tiny_pipeline(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs" / "en" / "docs"
    (docs_dir / "tutorial").mkdir(parents=True)
    (docs_dir / SOURCE).write_text("# CORS\n\nIntro.\n\n## Use it { #use-it }\n\nAdd the middleware.\n")
    embeddings = DeterministicFakeEmbedding(size=8)
    chunks = chunk_documents([load_page(SOURCE, docs_dir)])
    index = build_index(chunks, embeddings, persist_dir=tmp_path / "db", collection_name="test")
    llm = FakeMessagesListChatModel(responses=[AIMessage("Add it [2].", usage_metadata=USAGE)])
    monkeypatch.setattr(trace, "read_page", lambda source: (docs_dir / source).read_text())
    monkeypatch.setattr(trace, "load_page", lambda source: load_page(source, docs_dir))
    monkeypatch.setattr(pipeline, "embeddings", lambda: embeddings)
    monkeypatch.setattr(pipeline, "index", lambda: index)
    monkeypatch.setattr(pipeline, "llm", lambda: llm)


def test_trace_page_records_all_indexing_stages():
    records = trace.trace_page(SOURCE)
    assert [r["stage"] for r in records] == ["load", "chunk", "embed", "store"]
    json.dumps(records)  # must be plain data
    chunk, embed, store = records[1:]
    assert [item["label"].split(" ")[0] for item in chunk["output"]["items"]] == [f"{SOURCE}:0", f"{SOURCE}:1"]
    assert len(embed["output"]["items"][0]["values"]) == 8
    # The store stage shows the same vectors as the embed stage, read from Chroma.
    assert [r["values"] for r in store["output"]["items"]] == [v["values"] for v in embed["output"]["items"]]
    checks = store["steps"][1]["outputs"][0]["fields"]
    assert checks["saved text matches step 2"] == "yes"
    assert checks["saved vectors match step 3"] == "yes"


QUERYING = ["question-load", "question-chunk", "question-embed", "retrieve", "generate"]


def test_trace_question_records_every_step_without_calling_claude(monkeypatch):
    monkeypatch.setattr(pipeline, "llm", lambda: pytest.fail("Claude must not be called"))
    records, _ = trace.trace_question("  How do I add CORS?\n")
    json.dumps(records)
    assert [r["stage"] for r in records] == QUERYING
    assert all(r["output"] and r["steps"] for r in records)
    load, chunk, embed, retrieve, prompt = records
    assert load["output"]["text"] == "How do I add CORS?"
    assert load["steps"][1]["outputs"][0]["fields"]["characters removed"] == 3
    assert [item["text"] for item in chunk["output"]["items"]] == ["How do I add CORS?"]
    assert len(embed["output"]["items"][0]["values"]) == 8
    assert len(retrieve["output"]["items"]) == 2
    assert prompt["waiting"] and prompt["output"]["text"].endswith("Question: How do I add CORS?")


def test_trace_question_shows_every_piece_of_a_long_question():
    question = "\n\n".join(f"Part {n}. " + "Some words. " * 40 for n in range(3))
    records, _ = trace.trace_question(question)
    _, chunk, embed, retrieve, _ = records
    assert len(chunk["output"]["items"]) == 3
    assert len(embed["output"]["items"]) == 3
    assert len(retrieve["steps"][0]["outputs"]) == 3  # one ranking per piece


def test_trace_generate_links_the_answer_to_its_source():
    _, chunks = trace.trace_question("How do I add CORS?")
    record = trace.trace_generate("How do I add CORS?", chunks)
    json.dumps(record)
    assert record["output"]["text"] == "Add it [2]."
    [source] = record["output"]["sources"]
    assert source["number"] == 2
    assert source["id"] == chunks[1].document.id


def test_trace_generate_shows_tokens_and_cost(monkeypatch):
    monkeypatch.setattr(config, "LLM_PRICES", {config.LLM_MODEL: (2.0, 10.0)})
    _, chunks = trace.trace_question("How do I add CORS?")
    record = trace.trace_generate("How do I add CORS?", chunks)
    usage = record["output"]["usage"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (1000, 200)
    assert usage["cost_usd"] == pytest.approx(0.004)  # 0.002 in + 0.002 out
    assert record["steps"][3]["outputs"][0]["fields"]["total cost"] == "$0.00400"


def test_trace_generate_works_when_the_price_is_unknown(monkeypatch):
    monkeypatch.setattr(config, "LLM_PRICES", {})
    _, chunks = trace.trace_question("How do I add CORS?")
    record = trace.trace_generate("How do I add CORS?", chunks)
    assert record["output"]["usage"]["cost_usd"] is None
    assert "unknown" in record["steps"][3]["outputs"][0]["fields"]["cost"]
