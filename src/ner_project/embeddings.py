"""Fetch, verify and cache the 100-dimensional GloVe 6B word vectors.

The archive is pinned to a Hugging Face revision of the Stanford NLP release and
checked against its published SHA-256 before any vector is read. Only the
100-dimensional table is kept, as a float32 matrix plus an ordered word list.
"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


REVISION = "1db2080b2d94def6e5b0386a523102f9d8849e9d"
SOURCE = f"https://huggingface.co/stanfordnlp/glove/resolve/{REVISION}/glove.6B.zip"
ARCHIVE_SHA256 = "6471382cdd837544bf3ac72497a38715e845897d265b2b424b4761832009c837"
MEMBER = "glove.6B.100d.txt"
DIMENSIONS = 100
WORDS = 400_001  # rows in glove.6B.100d.txt of the checksummed archive


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_glove(directory, *, archive=None):
    """Return the path of the cached vector table, downloading the archive if needed.

    The cache holds ``glove.6B.100d.npy`` (float32, one row per word),
    ``glove.6B.100d.words.json`` and a manifest with both checksums.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    matrix_path = directory / "glove.6B.100d.npy"
    words_path = directory / "glove.6B.100d.words.json"
    manifest_path = directory / "glove.6B.100d.manifest.json"
    if matrix_path.is_file() and words_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["matrix_sha256"] == _sha256(matrix_path):
            return matrix_path
        raise ValueError(f"{matrix_path} differs from its manifest; delete the cache and rebuild it.")

    archive = Path(archive) if archive else directory / "glove.6B.zip"
    if not archive.is_file():
        with NamedTemporaryFile(dir=directory, prefix="glove.", suffix=".part", delete=False) as part:
            with urlopen(SOURCE, timeout=60) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    part.write(block)
        Path(part.name).replace(archive)
    if _sha256(archive) != ARCHIVE_SHA256:
        raise ValueError(f"{archive} does not match the published GloVe 6B checksum")

    words, rows = [], []
    with ZipFile(archive) as z, z.open(MEMBER) as stream:
        for line in stream:
            parts = line.decode("utf-8").rstrip("\n").split(" ")
            if len(parts) != DIMENSIONS + 1:
                raise ValueError(f"Malformed GloVe row for {parts[0]!r}")
            words.append(parts[0])
            rows.append(np.asarray(parts[1:], dtype=np.float32))
    if len(words) != WORDS or len(set(words)) != WORDS:
        raise ValueError("Unexpected GloVe vocabulary size or duplicate words")
    matrix = np.stack(rows)
    np.save(matrix_path, matrix)
    words_path.write_text(json.dumps(words, ensure_ascii=False))
    manifest = dict(source=SOURCE, archive_sha256=ARCHIVE_SHA256, member=MEMBER,
                    words=WORDS, dimensions=DIMENSIONS, matrix_sha256=_sha256(matrix_path),
                    words_sha256=_sha256(words_path))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return matrix_path


def load_glove(directory):
    """Return (word list, float32 matrix) after checking the cached matrix checksum."""
    directory = Path(directory)
    manifest = json.loads((directory / "glove.6B.100d.manifest.json").read_text())
    matrix_path = directory / "glove.6B.100d.npy"
    words_path = directory / "glove.6B.100d.words.json"
    if (_sha256(matrix_path) != manifest["matrix_sha256"]
            or _sha256(words_path) != manifest["words_sha256"]):
        raise ValueError("Cached GloVe files differ from their manifest")
    return json.loads(words_path.read_text()), np.load(matrix_path)


def fingerprint(directory):
    """Identify the cached table without loading it."""
    manifest = json.loads((Path(directory) / "glove.6B.100d.manifest.json").read_text())
    return manifest["matrix_sha256"]
