"""Stage 1, Load: read the FastAPI Markdown files into LangChain Documents.

Input:  Markdown files in config.DOCS_DIR (downloaded by scripts/download_data.py).
Output: a list of Document objects. Each has the page text in `page_content`
        and `metadata` with:
          source  the file path relative to DOCS_DIR, e.g. "tutorial/cors.md"
          title   the page title, e.g. "CORS (Cross-Origin Resource Sharing)"
          url     the page on the public site, e.g.
                  "https://fastapi.tiangolo.com/tutorial/cors/"
        The metadata travels with every chunk, so M3 can cite its sources.

Two clean-ups happen here, before any splitting:
  * Pages listed in config.EXCLUDED_DOCS are skipped (see config.py for why).
  * Code examples are pulled into the text. The docs don't contain their code
    directly; they have lines like
        {* ../../docs_src/cors/tutorial001.py hl[2,6:11] *}
    that the docs website replaces with the file. We do the same, so a
    "how do I ...?" question can be answered with the actual code.
"""

import logging
import re
from pathlib import Path

from langchain_core.documents import Document

from rag import config

logger = logging.getLogger(__name__)

# A whole line of the form "{* <path> <options> *}". Group 1 is the path.
# The options (hl[...] highlights lines, ln[...] picks lines) only matter for
# display, so we ignore them and include the whole file.
INCLUDE_RE = re.compile(r"^\{\* (\S+)(?: [^\n]*?)? \*\}[ \t]*$", re.MULTILINE)

# A Markdown heading with an optional anchor: "# Title { #anchor }".
TITLE_RE = re.compile(r"^# (.+?)(?: \{ #[^}]+ \})?[ \t]*$")


def inline_includes(text: str, docs_root: Path) -> str:
    """Replace every include line with the included file as a ```python block.

    Include paths are relative to `docs_root` (the docs/en/ folder), as on the
    docs website. A file that is missing, or that would resolve outside the
    downloaded data, is dropped with a warning instead of stopping the run.
    """
    data_root = docs_root.parent.parent.resolve()  # data/raw/

    def replace(match: re.Match) -> str:
        target = (docs_root / match.group(1)).resolve()
        if not target.is_relative_to(data_root) or not target.is_file():
            logger.warning("Include not found, dropped: %s", match.group(1))
            return ""
        code = target.read_text(encoding="utf-8").rstrip()
        return f"```python\n{code}\n```"

    return INCLUDE_RE.sub(replace, text)


def page_title(text: str, fallback: str) -> str:
    """The page's "# " heading without its anchor, or `fallback`.

    Only looks before the first code block, where "# " starts a comment.
    """
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            break
        match = TITLE_RE.match(line)
        if match:
            return match.group(1).strip()
    return fallback


def page_url(rel_path: str) -> str:
    """Where the page lives on the docs website.

    The site drops ".md" and serves every page as a folder:
    "tutorial/cors.md" -> ".../tutorial/cors/", "tutorial/index.md" -> ".../tutorial/".
    """
    path = rel_path.removesuffix(".md")
    if path == "index":
        path = ""
    elif path.endswith("/index"):
        path = path.removesuffix("index")
    else:
        path += "/"
    return config.DOCS_BASE_URL + path


def is_excluded(rel_path: str, excluded: set[str] = config.EXCLUDED_DOCS) -> bool:
    """True if the page, or a folder it is in, is in the exclusion list."""
    return any(
        rel_path.startswith(entry) if entry.endswith("/") else rel_path == entry
        for entry in excluded
    )


def list_pages(docs_dir: Path = config.DOCS_DIR) -> list[str]:
    """Relative paths of every non-excluded page, e.g. "tutorial/cors.md"."""
    paths = (path.relative_to(docs_dir).as_posix() for path in docs_dir.rglob("*.md"))
    return sorted(path for path in paths if not is_excluded(path))  # same order every run


def read_page(rel_path: str, docs_dir: Path = config.DOCS_DIR) -> str:
    """The page's Markdown, exactly as downloaded."""
    # utf-8 explicitly: the docs contain emoji, and Windows defaults to
    # another encoding.
    return (docs_dir / rel_path).read_text(encoding="utf-8")


def load_page(rel_path: str, docs_dir: Path = config.DOCS_DIR) -> Document:
    """Read one page into a Document, with its code examples pasted in."""
    raw = read_page(rel_path, docs_dir)
    return Document(
        # docs_dir.parent is docs/en/, which include paths are relative to.
        page_content=inline_includes(raw, docs_dir.parent),
        metadata={
            "source": rel_path,
            "title": page_title(raw, fallback=rel_path),
            "url": page_url(rel_path),
        },
    )


def load_documents(docs_dir: Path = config.DOCS_DIR) -> list[Document]:
    """Read every non-excluded Markdown page under `docs_dir` into a Document."""
    return [load_page(rel_path, docs_dir) for rel_path in list_pages(docs_dir)]
