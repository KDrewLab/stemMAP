"""Fetching inputs: local paths, URLs and public Google Drive files ("drive:<file id>")."""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import DRIVE_DOWNLOAD_URL


def resolve_input(spec, cache_dir, filename: str | None = None) -> Path:
    """Return a local path for ``spec``.

    ``spec`` may be a local path, an ``http(s)://`` URL or ``drive:<file id>`` (public Google Drive file).
    Remote files are downloaded once into ``cache_dir`` (reused if already there).
    """
    spec = str(spec)
    if spec.startswith("drive:"):
        url = DRIVE_DOWNLOAD_URL.format(id=spec[len("drive:"):])
        name = filename or spec[len("drive:"):]
    elif spec.startswith(("http://", "https://")):
        url = spec
        name = filename or spec.rstrip("/").split("/")[-1].split("?")[0]
    else:
        path = Path(spec).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        return path
    dest = Path(cache_dir) / name
    if not dest.exists():
        download(url, dest)
    return dest


def download(url: str, dest, chunk_bytes: int = 1 << 22) -> Path:
    """Stream ``url`` to ``dest`` (written to a .part file first, then renamed)."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "text/html" in ctype and "drive" in url:
            raise RuntimeError(f"Google Drive returned a web page instead of the file ({url}); is the file shared publicly?")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_bytes):
                fh.write(chunk)
    shutil.move(tmp, dest)
    return dest
