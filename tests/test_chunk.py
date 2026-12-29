"""Tests for stage 2: heading split and size-limited chunks."""

from langchain_core.documents import Document

from rag import config
from rag.chunk import chunk_documents, split_by_headings

PAGE = """# CORS { #cors }

Intro to CORS.

## Origin { #origin }

An origin is protocol, domain and port.

```python
# not a heading, just a comment
def main():
    return {"ok": True}
```

### Wildcards { #wildcards }

Use "*" carefully.

## Empty section { #empty }

## Steps { #steps }

Some steps.
"""

META = {"source": "tutorial/cors.md", "title": "CORS", "url": "https://x/tutorial/cors/"}


def sections():
    return split_by_headings(Document(page_content=PAGE, metadata=META))


def test_chunk_settings_are_sane():
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE
    assert config.TOP_K > 0


def test_one_section_per_heading_and_empty_ones_skipped():
    titles = [s.page_content.splitlines()[0] for s in sections()]
    assert titles == ["# CORS", "## Origin", "### Wildcards", "## Steps"]


def test_heading_metadata_and_anchor_url():
    by_first_line = {s.page_content.splitlines()[0]: s.metadata for s in sections()}
    wildcards = by_first_line["### Wildcards"]
    assert wildcards["h1"] == "CORS"
    assert wildcards["h2"] == "Origin"
    assert wildcards["h3"] == "Wildcards"
    assert wildcards["url"] == "https://x/tutorial/cors/#wildcards"
    assert wildcards["source"] == "tutorial/cors.md"
    # A new ## forgets the old ###.
    assert "h3" not in by_first_line["## Steps"]
    # The page title's section links to the page itself.
    assert by_first_line["# CORS"]["url"] == "https://x/tutorial/cors/"


def test_anchors_removed_from_text():
    assert all("{ #" not in s.page_content for s in sections())


def test_code_is_kept_intact():
    origin = sections()[1].page_content
    assert "# not a heading, just a comment" in origin
    assert "def main():\n    return" in origin  # indentation survives


def test_chunks_respect_size_and_overlap():
    sentences = " ".join(f"Sentence number {i} is here." for i in range(200))
    doc = Document(page_content=f"# Long\n\n{sentences}", metadata=META)
    chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 5
    assert all(len(c.page_content) <= 200 for c in chunks)
    # Neighbouring chunks share text: the start of each chunk repeats the end
    # of the previous one. (The sentence numbers make every phrase unique.)
    # chunks[0] is the "# Long" heading on its own, so start after it.
    body = chunks[1:]
    for previous, current in zip(body, body[1:]):
        assert current.page_content.strip()[:20] in previous.page_content
    assert all(c.metadata["h1"] == "Long" for c in chunks)


def test_a_chunk_that_cuts_a_code_example_remembers_all_of_it():
    code = "```python\n" + "\n".join(f"line_{n} = {n}" for n in range(40)) + "\n```"
    page = f"# Long\n\nBefore the example.\n\n{code}\n\nAfter the example. " + "More text. " * 30
    chunks = chunk_documents([Document(page_content=page, metadata=META)], chunk_size=200, chunk_overlap=20)
    section = split_by_headings(Document(page_content=page, metadata=META))[0].page_content

    assert all(section[c.metadata["start"] :].startswith(c.page_content) for c in chunks)
    in_code = [c for c in chunks if "line_" in c.page_content]
    assert len(in_code) > 1  # the example was cut
    assert all(code in c.metadata["full_text"] for c in in_code)
    assert "full_text" not in chunks[-1].metadata  # only text, nothing to complete
