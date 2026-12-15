"""Download the English FastAPI docs into data/raw/.

Usage: python scripts/download_data.py [--force]

Downloads the source archive of FastAPI release config.FASTAPI_DOCS_VERSION
from GitHub and keeps only what the pipeline needs, in the repo's own layout:

    data/raw/docs/en/docs/**/*.md   the English documentation pages
    data/raw/docs_src/**/*.py       the code examples those pages include

Only the Python standard library is used. If the docs are already there, the
script does nothing unless you pass --force.
"""

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from rag import config


def tarball_url(version: str) -> str:
    """GitHub serves every tagged release as a .tar.gz archive at this URL."""
    return f"https://github.com/fastapi/fastapi/archive/refs/tags/{version}.tar.gz"


def wanted(name: str) -> str | None:
    """Map an archive member to its path under data/raw/, or None to skip it.

    Members look like "fastapi-0.168.0/docs/en/docs/tutorial/cors.md". We drop
    the first folder and keep only English Markdown pages and example code.
    """
    parts = name.split("/", 1)
    if len(parts) != 2:
        return None
    path = parts[1]
    if path.startswith("docs/en/docs/") and path.endswith(".md"):
        return path
    if path.startswith("docs_src/") and path.endswith(".py"):
        return path
    return None


def extract(archive: Path, dest: Path) -> int:
    """Extract the wanted members of the archive into dest. Returns the count."""
    count = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            new_name = wanted(member.name)
            if new_name is None or not member.isfile():
                continue
            member.name = new_name
            # filter="data" refuses absolute paths, ".." and links that point
            # outside dest, so a malicious archive cannot write elsewhere.
            tar.extract(member, dest, filter="data")
            count += 1
    return count


def download(version: str, dest: Path, force: bool = False) -> None:
    """Download and extract the docs for `version` into `dest`."""
    docs_dir = dest / "docs" / "en" / "docs"
    if docs_dir.exists() and not force:
        print(f"Docs already in {docs_dir}, skipping. Use --force to download again.")
        return

    url = tarball_url(version)
    print(f"Downloading FastAPI {version} from {url}")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "fastapi.tar.gz"
        with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as f:
            shutil.copyfileobj(response, f)
        # Extract into a temporary folder first. If the archive is broken, we
        # stop here and any older copy in dest is left untouched.
        staging = Path(tmp) / "raw"
        count = extract(archive, staging)

        # Everything worked: replace any older copy, so files removed upstream
        # don't linger from a previous run.
        dest.mkdir(parents=True, exist_ok=True)
        for folder in ("docs", "docs_src"):
            shutil.rmtree(dest / folder, ignore_errors=True)
            if (staging / folder).exists():
                shutil.move(staging / folder, dest / folder)

    pages = sum(1 for _ in docs_dir.rglob("*.md"))
    print(f"Extracted {count} files: {pages} Markdown pages and {count - pages} example files.")
    print(f"Saved under {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again even if present")
    args = parser.parse_args()
    try:
        download(config.FASTAPI_DOCS_VERSION, config.DATA_DIR, force=args.force)
    except (OSError, tarfile.TarError, EOFError) as error:
        # OSError covers network errors; the others mean a broken archive.
        sys.exit(f"Download failed: {error}")


if __name__ == "__main__":
    main()
