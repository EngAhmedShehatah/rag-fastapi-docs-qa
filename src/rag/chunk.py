"""Stage 2, Chunk: split Documents into smaller, overlapping pieces.

Input:  page Documents from load.py.
Output: chunk Documents. Each keeps the page's metadata (source, title, url)
        and adds the headings it sits under (h1, h2, h3). Its url points at
        the closest heading's anchor, e.g. ".../tutorial/cors/#origin".
        "section" and "start" say where in the page the chunk was cut out.
        A chunk that cuts a code example also gets "full_text": the same chunk
        with the whole example, and "full_start", where that begins.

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

Why keep "full_text" beside a cut code example? Half an example is little use to
Claude: the imports are in one chunk and the call in the next. Making chunks
bigger, so that every example fits, was tried first. It made search worse: the
chunk with the CORS example dropped out of the top 4 for "How do I add CORS?",
because one vector then stood for too much text. So search uses the small
chunk, and retrieve.py hands Claude the completed one.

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
# A whole code example, from its opening ``` line to its closing one.
CODE_RE = re.compile(r"^([ \t]*)(`{3,})[^\n]*\n.*?^\1\2`*[ \t]*$", re.DOTALL | re.MULTILINE)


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


def with_whole_code(section: str, start: int, end: int) -> tuple[int, int]:
    """Widen section[start:end] so that it doesn't cut a code example."""
    for code in CODE_RE.finditer(section):
        if code.start() < end and code.end() > start:  # they overlap
            start, end = min(start, code.start()), max(end, code.end())
    return start, end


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
        add_start_index=True,  # where each chunk starts in its section
    )
    sections = [
        (number, section) for doc in docs for number, section in enumerate(split_by_headings(doc))
    ]
    chunks = []
    for number, section in sections:
        for chunk in splitter.split_documents([section]):
            cut = chunk.page_content
            chunk.page_content = cut.strip("\n").rstrip()
            if not chunk.page_content.strip():  # drop chunks that were only whitespace
                continue
            start = chunk.metadata.pop("start_index") + len(cut) - len(cut.lstrip("\n"))
            end = start + len(chunk.page_content)
            chunk.metadata |= {"section": number, "start": start}
            full_start, full_end = with_whole_code(section.page_content, start, end)
            if (full_start, full_end) != (start, end):
                chunk.metadata["full_start"] = full_start
                chunk.metadata["full_text"] = section.page_content[full_start:full_end]
            chunks.append(chunk)
    return chunks
