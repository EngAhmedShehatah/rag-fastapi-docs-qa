"""Stage 2, Chunk: split Documents into smaller, overlapping pieces.

Input:  page Documents from load.py.
Output: chunk Documents. Each keeps the page's metadata (source, title, url)
        and adds the headings it sits under (h1, h2, h3). Its url points at
        the closest heading's anchor, e.g. ".../tutorial/cors/#origin".

Why chunk at all? Retrieval compares one vector per piece of text with the
question's vector. A whole page squeezed into one vector says "this is roughly
about CORS", which is too vague to find the paragraph that answers a question,
and a whole page would also use up the LLM's context. So we cut pages into
pieces small enough to be about one thing.

Two steps:
  1. Split by headings (#, ## and ###). A section is written by the docs'
     authors to be about one topic, so it is the most natural boundary.
  2. Split long sections with LangChain's RecursiveCharacterTextSplitter, down
     to config.CHUNK_SIZE characters. It tries to cut between paragraphs
     ("\\n\\n") first, then between lines, then between words, so it cuts at
     the most natural place that still fits.

Why not LangChain's MarkdownHeaderTextSplitter for step 1? It strips the
leading spaces from every line, inside code blocks too, so Python examples lose
their indentation, and it removes blank lines, which step 2 relies on. The
heading splitter below is small and keeps the text as it was.

The chunk-size trade-off (CHUNK_SIZE = 800 characters, CHUNK_OVERLAP = 100):
  * Small chunks match a question precisely, but they lose the surrounding
    context, and can cut a code example or an explanation in half.
  * Large chunks keep context, but mix several topics into one vector, which
    blurs the match, and each retrieved chunk uses more of the LLM's context.
  * Overlap repeats the last ~100 characters of a chunk at the start of the
    next one, so a sentence cut at a boundary still appears whole in one of
    them.
  800 characters (about 150 to 200 words) is a middle ground; M4 measures it
  against other sizes.
"""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config

# "#", "##" or "###", the title, and an optional anchor: "## Origin { #origin }".
# Deeper headings (####) stay inside their parent section.
HEADING_RE = re.compile(r"^(#{1,3}) (.+?)(?: \{ #([^}]+) \})?[ \t]*$")


def split_by_headings(doc: Document) -> list[Document]:
    """Split one page into sections, one per #, ## or ### heading.

    Each section's text starts with its heading line (without the "{ #anchor }"
    part) and runs until the next heading. Lines inside ``` code fences are
    never treated as headings, because "# a comment" is valid Python.
    Sections with no text under the heading are skipped.
    """
    sections: list[Document] = []
    headings: dict[int, tuple[str, str | None]] = {}  # level -> (title, anchor)
    lines: list[str] = []
    in_code = False

    def close_section() -> None:
        text = "\n".join(lines).strip()
        has_body = "\n" in text if headings else bool(text)  # more than a heading line?
        if not has_body:
            return
        metadata = dict(doc.metadata)
        for level, (title, _) in headings.items():
            metadata[f"h{level}"] = title
        # Link to the closest heading below the page title (the page URL
        # itself already shows the top of the page).
        anchors = [anchor for level, (_, anchor) in sorted(headings.items()) if level > 1 and anchor]
        if anchors:
            metadata["url"] = f"{doc.metadata['url']}#{anchors[-1]}"
        sections.append(Document(page_content=text, metadata=metadata))

    for line in doc.page_content.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING_RE.match(line)
        if match:
            close_section()
            hashes, title, anchor = match.groups()
            level = len(hashes)
            # A new heading ends every deeper one: a new ## forgets the old ###.
            headings = {lvl: h for lvl, h in headings.items() if lvl < level}
            headings[level] = (title.strip(), anchor)
            lines = [f"{hashes} {title.strip()}"]
        else:
            lines.append(line)
    close_section()
    return sections


def chunk_documents(
    docs: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split pages into sections, then sections into chunks of <= chunk_size characters."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # By default the splitter strips spaces from both ends of every chunk,
        # which would remove the indentation of a chunk that starts inside a
        # code block. We turn that off and trim only blank lines below.
        strip_whitespace=False,
    )
    sections = [section for doc in docs for section in split_by_headings(doc)]
    chunks = []
    for chunk in splitter.split_documents(sections):
        chunk.page_content = chunk.page_content.strip("\n").rstrip()
        if chunk.page_content.strip():  # drop chunks that were only whitespace
            chunks.append(chunk)
    return chunks
