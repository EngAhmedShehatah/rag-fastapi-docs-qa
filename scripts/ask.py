"""Ask a question from the command line and print the answer with sources.

Usage: python scripts/ask.py "How do I add CORS?"

Needs the index (scripts/ingest.py) and an ANTHROPIC_API_KEY in .env.
Each question makes one billed call to Claude.
"""

import argparse
import sys

import anthropic

from rag import config
from rag.generate import GenerationError, cost_usd
from rag.pipeline import ask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", help='for example "How do I add CORS?"')
    parser.add_argument(
        "-k",
        type=int,
        default=config.TOP_K,
        help="how many chunks to retrieve (for each piece, if the question is long)",
    )
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("the question is empty")
    if args.k < 1:
        parser.error("k must be at least 1")

    try:
        answer = ask(args.question, k=args.k)
    except (config.SetupError, GenerationError) as error:
        sys.exit(str(error))
    except anthropic.APIStatusError as error:
        sys.exit(f"Claude API error {error.status_code}: {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Claude API. Check your internet connection.")

    print(f"\n{answer.text}\n")
    if answer.cited:
        print("Sources:")
        for number in answer.cited:
            chunk = answer.chunks[number - 1]
            print(f"  [{number}] {chunk.document.metadata['url']}  (similarity {chunk.similarity:.2f})")
    cost = cost_usd(answer.usage)
    print(
        f"\n{config.LLM_MODEL}: {answer.usage.get('input_tokens', 0)} tokens in, "
        f"{answer.usage.get('output_tokens', 0)} tokens out, "
        + ("price unknown" if cost is None else f"${cost:.4f}")
    )


if __name__ == "__main__":
    main()
