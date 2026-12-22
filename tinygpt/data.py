"""Downloading datasets and writing token files.

A prepared dataset is a folder with:
    train.bin, val.bin   token ids as uint16 (vocabularies stay below 65536)
    tokenizer.json       the tokenizer that produced them
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(url: str, dest: Path, max_bytes: int | None = None) -> Path:
    """Download url to dest (skipped if dest exists). With max_bytes, stop early.

    urllib uses HTTPS_PROXY from the environment and, on Windows, the system's
    certificate store.
    """
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    done = 0
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        if max_bytes and total:
            total = min(total, max_bytes)
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
            if max_bytes and done >= max_bytes:
                break
    print()
    tmp.replace(dest)
    return dest


def write_ids(ids, path: Path) -> None:
    np.asarray(ids, dtype=np.uint16).tofile(path)
