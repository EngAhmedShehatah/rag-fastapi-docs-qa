"""Tests for the UI server: which requests it accepts, with the pipeline faked."""

import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from rag import config

spec = importlib.util.spec_from_file_location("ui", config.PROJECT_ROOT / "scripts" / "ui.py")
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


@pytest.fixture
def call(monkeypatch):
    """Start the server on a free port. Returns call(method, path, ...) -> (status, body)."""
    monkeypatch.setattr(ui, "list_pages", lambda: ["tutorial/cors.md"])
    monkeypatch.setattr(ui.pipeline, "index", lambda: None)
    monkeypatch.setattr(ui.pipeline, "embeddings", lambda: None)
    monkeypatch.setattr(ui, "retrieve", lambda question, index, embeddings: [])
    ui.evaluation_questions.cache_clear()
    monkeypatch.setattr(ui, "trace_page", lambda source: [{"stage": "load"}])
    monkeypatch.setattr(ui, "trace_question", lambda question: ([{"stage": "retrieve"}], ["chunk"]))
    monkeypatch.setattr(ui, "trace_generate", lambda question, chunks: {"stage": "generate"})
    server = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def call(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        return response.status, response.read().decode()

    yield call
    server.shutdown()
    server.server_close()
    ui.evaluation_questions.cache_clear()


QUESTION = json.dumps({"question": "How do I add CORS?"})


def test_serves_the_page_and_the_stages(call):
    assert call("GET", "/")[0] == 200
    for path in ("/app.js", "/shared.js", "/style.css", "/evaluate", "/evaluate.js"):
        assert call("GET", path)[0] == 200
    assert "load" in call("GET", "/api/index?source=tutorial/cors.md")[1]
    assert "retrieve" in call("POST", "/api/question", QUESTION)[1]
    assert "generate" in call("POST", "/api/generate", QUESTION)[1]


def test_serves_the_evaluation_questions_with_links(call):
    status, body = call("GET", "/api/questions")
    assert status == 200
    first = json.loads(body)["questions"][0]
    assert first["question"] and first["answer"]
    assert first["sources"][0]["url"].startswith("https://fastapi.tiangolo.com/")
    assert first["outlook"] == "likely_to_fail"  # the fake search finds nothing


def test_reads_only_known_files(call):
    assert call("GET", "/../.env")[0] == 404
    assert call("GET", "/api/index?source=../../../../../.env")[0] == 400


@pytest.mark.parametrize("header", [{"Origin": "https://evil.example"}, {"Host": "evil.example"}])
def test_refuses_other_websites(call, header):
    assert call("POST", "/api/generate", QUESTION, header)[0] == 403


@pytest.mark.parametrize("body", ["", "not json", "[]", '{"question": "  "}', '{"question": 5}', '{"question": "%s"}' % ("x" * 10_001)])
def test_bad_questions_get_a_400(call, body):
    assert call("POST", "/api/generate", body)[0] == 400


def test_judges_only_the_evaluation_questions(call, monkeypatch):
    known = ui.load_questions()[0]["question"]
    monkeypatch.setattr(ui, "judge_answer", lambda question, answer: {"verdict": answer})
    body = json.dumps({"question": known, "answer": "pass"})
    assert call("POST", "/api/judge", body) == (200, '{"judgement": {"verdict": "pass"}}')
    assert call("POST", "/api/judge", json.dumps({"question": known}))[0] == 400
    assert call("POST", "/api/judge", body, {"Origin": "https://evil.example"})[0] == 403
    monkeypatch.undo()
    with pytest.raises(ui.RequestError, match="expected answer"):
        ui.judge_answer("Something else?", "An answer")


def test_known_problems_are_shown_as_a_message(call, monkeypatch):
    def fail(question, chunks):
        raise config.SetupError("No ANTHROPIC_API_KEY.")

    monkeypatch.setattr(ui, "trace_generate", fail)
    assert call("POST", "/api/generate", QUESTION) == (500, '{"error": "No ANTHROPIC_API_KEY."}')
