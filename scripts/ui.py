"""Open the pipeline in the browser: look inside every step, or evaluate it.

Usage: python scripts/ui.py [--port 8790]

Shows two rows of steps: indexing, for the docs page you pick, and querying,
for the question you type. Every step shows what it really produced, and opens
to show the same for its sub-steps.

The second page, /evaluate, asks one of the questions in eval/questions.jsonl
and shows Claude's answer next to the expected one. An OpenAI model then judges
the answer.

Needs the index (scripts/ingest.py). Only the Ask button is billed: by Claude on
both pages, and also by OpenAI on /evaluate. Everything else runs on this
computer and is free.

Only the Python standard library is used for the server. It listens on
127.0.0.1, so other computers can't reach it. It also refuses requests that
come from other websites open in your browser, because /api/generate and
/api/judge spend money.
"""

import argparse
import json
import sys
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import anthropic

from rag import config, pipeline
from rag.evaluation import load_questions, outlook
from rag.generate import GenerationError
from rag.load import list_pages, page_url
from rag.retrieve import retrieve
from rag.trace import trace_generate, trace_page, trace_question

UI_DIR = config.PROJECT_ROOT / "ui"
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/shared.js": ("shared.js", "text/javascript"),
    "/app.js": ("app.js", "text/javascript"),
    "/evaluate": ("evaluate.html", "text/html"),
    "/evaluate.js": ("evaluate.js", "text/javascript"),
    "/long-question.txt": ("long-question.txt", "text/plain"),
}
MAX_QUESTION = 10_000  # characters
MAX_BODY = 100_000  # bytes

# The browser can send requests at the same time. The embedding model and
# Chroma take turns; the slow call to Claude happens outside this lock.
local_work = threading.Lock()


@lru_cache(maxsize=1)
def evaluation_questions() -> list[dict]:
    """The questions with links, and an outlook from really searching for each.

    Free, and done once: restart the server after changing the index or the
    questions.
    """
    index, embeddings = pipeline.index(), pipeline.embeddings()
    return [
        question
        | {
            "sources": [{"source": s, "url": page_url(s)} for s in question["sources"]],
            "outlook": outlook(question, retrieve(question["question"], index, embeddings)),
        }
        for question in load_questions()
    ]


def embed_text(text: str) -> list[float]:
    with local_work:
        return pipeline.embeddings().embed_documents([text])[0]


def judge_answer(question: str, answer: str) -> dict:
    """Have the judge evaluate Claude's answer to one of the evaluation questions."""
    expected = {item["question"]: item["answer"] for item in load_questions()}
    if question not in expected:
        raise RequestError("Only the questions in eval/questions.jsonl have an expected answer.")
    try:
        # Here, not at the top: it is slow to load, and only this needs it.
        from rag.judge import JudgeError, judge
    except ImportError as error:
        raise config.SetupError('The judge isn\'t installed. Run: pip install -e ".[eval]"') from error
    with local_work:
        _, chunks = trace_question(question)  # the same chunks Claude got
    try:
        return judge(question, expected[question], chunks, answer, embed_text).as_dict()
    except JudgeError as error:
        raise UpstreamError(str(error)) from error


class UpstreamError(Exception):
    """The judge failed. The message is shown in the page."""


class RequestError(Exception):
    """The request itself is wrong. The message is shown in the page."""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.answer(self.get)

    def do_POST(self) -> None:
        self.answer(self.post)

    def get(self) -> None:
        url = urlsplit(self.path)
        if url.path in FILES:
            name, content_type = FILES[url.path]
            self.send(200, (UI_DIR / name).read_bytes(), content_type)
        elif url.path == "/api/pages":
            self.send_json(200, {"pages": list_pages()})
        elif url.path == "/api/questions":
            with local_work:
                self.send_json(200, {"questions": evaluation_questions()})
        elif url.path == "/api/index":
            source = parse_qs(url.query).get("source", [""])[0]
            # Only known pages, so a path like ../../.env can't be read.
            if source not in list_pages():
                raise RequestError(f"No such page: {source}")
            with local_work:
                self.send_json(200, {"stages": trace_page(source)})
        else:
            self.send_json(404, {"error": "Not found"})

    def post(self) -> None:
        if self.path not in ("/api/question", "/api/generate", "/api/judge"):
            self.send_json(404, {"error": "Not found"})
            return
        body = self.read_body()
        question = self.text_in(body, "question", MAX_QUESTION)
        if self.path == "/api/judge":
            answer = self.text_in(body, "answer", MAX_BODY)
            self.send_json(200, {"judgement": judge_answer(question, answer)})
            return
        with local_work:
            records, chunks = trace_question(question)
        if self.path == "/api/generate":
            records = [trace_generate(question, chunks)]
        self.send_json(200, {"stages": records})

    def read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            raise RequestError("The question is missing or too long.")
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise RequestError('Expected JSON like {"question": "..."}')
        return body

    def text_in(self, body: dict, name: str, limit: int) -> str:
        text = body.get(name)
        if not isinstance(text, str) or not text.strip() or len(text) > limit:
            raise RequestError(f"The {name} must be a text of 1 to {limit:,} characters.")
        return text

    def answer(self, handle) -> None:
        """Run a handler, and turn known problems into a readable message."""
        try:
            if not self.is_own_page():
                self.send_json(403, {"error": "Forbidden"})
                return
            handle()
        except RequestError as error:
            self.send_json(400, {"error": str(error)})
        except (config.SetupError, GenerationError) as error:
            self.send_json(500, {"error": str(error)})
        except UpstreamError as error:
            self.send_json(502, {"error": str(error)})
        except anthropic.APIStatusError as error:
            self.send_json(502, {"error": f"Claude API error {error.status_code}: {error.message}"})
        except anthropic.APIConnectionError:
            self.send_json(502, {"error": "Could not reach the Claude API."})
        except ConnectionError:
            pass  # the browser closed the page before the reply was ready

    def is_own_page(self) -> bool:
        """True if the request comes from this UI, not from another website."""
        port = self.server.server_address[1]
        own = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")  # browsers send it with every POST
        return self.headers.get("Host") in own and (
            origin is None or origin.removeprefix("http://") in own
        )

    def send_json(self, status: int, data: dict) -> None:
        self.send(status, json.dumps(data).encode(), "application/json")

    def send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass  # no line per request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    if not config.DOCS_DIR.is_dir():
        sys.exit(f"No docs in {config.DOCS_DIR}. Run: python scripts/download_data.py")
    print("Loading the embedding model and the index...")
    try:
        pipeline.index()
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except config.SetupError as error:
        sys.exit(str(error))
    except OSError as error:
        sys.exit(f"Could not use port {args.port} ({error.strerror}). Try --port {args.port + 1}")
    server.daemon_threads = True
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
