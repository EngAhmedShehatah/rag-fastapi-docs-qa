"""Tests for stage 1: loading pages, inlining code, exclusions and URLs."""

from rag import config
from rag.load import is_excluded, load_documents, page_url


def make_docs(tmp_path):
    """A tiny copy of the downloaded layout: data/raw/docs/en/docs + docs_src."""
    docs_dir = tmp_path / "docs" / "en" / "docs"
    (docs_dir / "tutorial").mkdir(parents=True)
    (docs_dir / "reference").mkdir()
    (tmp_path / "docs_src" / "cors").mkdir(parents=True)
    (tmp_path / "docs_src" / "cors" / "tutorial001.py").write_text(
        "def main():\n    return 1\n", encoding="utf-8"
    )
    (docs_dir / "tutorial" / "cors.md").write_text(
        "# CORS { #cors }\n\nText.\n\n"
        "{* ../../docs_src/cors/tutorial001.py hl[2] *}\n\n"
        "{* ../../docs_src/missing.py *}\n",
        encoding="utf-8",
    )
    (docs_dir / "reference" / "fastapi.md").write_text("# Ref\n\n::: fastapi.FastAPI\n")
    (docs_dir / "release-notes.md").write_text("# Release Notes\n")
    return docs_dir


def test_load_inlines_code_and_skips_excluded(tmp_path):
    docs = load_documents(make_docs(tmp_path))
    assert [d.metadata["source"] for d in docs] == ["tutorial/cors.md"]
    doc = docs[0]
    assert "```python\ndef main():\n    return 1\n```" in doc.page_content
    assert "{*" not in doc.page_content  # the missing include is dropped
    assert doc.metadata["title"] == "CORS"
    assert doc.metadata["url"] == config.DOCS_BASE_URL + "tutorial/cors/"


def test_page_url():
    base = config.DOCS_BASE_URL
    assert page_url("index.md") == base
    assert page_url("tutorial/index.md") == base + "tutorial/"
    assert page_url("async.md") == base + "async/"


def test_is_excluded():
    assert is_excluded("reference/fastapi.md")
    assert is_excluded("release-notes.md")
    assert not is_excluded("tutorial/release-notes.md")
    assert not is_excluded("tutorial/cors.md")


def test_page_title_ignores_code_comments():
    from rag.load import page_title

    assert page_title("```bash\n# install\n```\n# Real\n", "fallback") == "fallback"
    assert page_title("# Real { #real }\n```python\n# c\n```", "fallback") == "Real"
