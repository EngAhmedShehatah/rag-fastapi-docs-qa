"""Tests for scripts/download_data.py: which archive files are kept, and where."""

import importlib.util
import io
import tarfile
from pathlib import Path

# scripts/ is not a package, so load the script as a module by its path.
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def test_wanted():
    wanted = download_data.wanted
    assert wanted("fastapi-0.168.0/docs/en/docs/tutorial/cors.md") == "docs/en/docs/tutorial/cors.md"
    assert wanted("fastapi-0.168.0/docs_src/cors/tutorial001.py") == "docs_src/cors/tutorial001.py"
    assert wanted("fastapi-0.168.0/docs/es/docs/index.md") is None  # other languages
    assert wanted("fastapi-0.168.0/docs/en/mkdocs.yml") is None
    assert wanted("fastapi-0.168.0/fastapi/applications.py") is None
    assert wanted("fastapi-0.168.0") is None


def test_extract_keeps_only_wanted_files(tmp_path):
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in [
            "fastapi-0.168.0/docs/en/docs/index.md",
            "fastapi-0.168.0/docs_src/app/main.py",
            "fastapi-0.168.0/README.md",
        ]:
            data = b"content"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    dest = tmp_path / "raw"
    assert download_data.extract(archive, dest) == 2
    assert (dest / "docs/en/docs/index.md").read_bytes() == b"content"
    assert (dest / "docs_src/app/main.py").exists()
    assert not (dest / "README.md").exists()


def test_broken_archive_keeps_old_docs(tmp_path, monkeypatch):
    dest = tmp_path / "raw"
    old_page = dest / "docs" / "en" / "docs" / "index.md"
    old_page.parent.mkdir(parents=True)
    old_page.write_text("old")

    def fake_urlopen(url, timeout):  # a "download" that is not a tar.gz
        return io.BytesIO(b"<html>not an archive</html>")

    monkeypatch.setattr(download_data.urllib.request, "urlopen", fake_urlopen)
    try:
        download_data.download("0.0.0", dest, force=True)
    except tarfile.TarError:
        pass
    assert old_page.read_text() == "old"
