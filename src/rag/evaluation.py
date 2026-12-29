"""The evaluation questions, for scripts/evaluate.py and the evaluation page.

Each line of eval/questions.jsonl is one question:
  question  what we ask the pipeline
  kind      "direct" (uses the docs' own words), "reworded" (how somebody who
            hasn't read the docs would ask), or "not_in_docs"
  sources   the docs pages that answer it. Finding any one of them is a hit.
            Empty for "not_in_docs", where "I don't know" is the right answer.
  answer    the answer we expect, in short. Claude never sees it.
"""

import json

from rag import config


def load_questions() -> list[dict]:
    lines = config.QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
