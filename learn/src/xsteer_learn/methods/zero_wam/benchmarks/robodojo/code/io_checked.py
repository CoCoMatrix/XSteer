"""Copy through normal streams (OSS FUSE sendfile is unreliable)."""
import hashlib
import time
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash(stream)


def _hash(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def copy_checked(source, destination, expected=None, read_back=False):
    source, destination = Path(source), Path(destination)
    for attempt in range(4):
        try:
            h = hashlib.sha256()
            size = source.stat().st_size
            with source.open("rb") as inp, destination.open("wb") as out:
                for chunk in iter(lambda: inp.read(4 << 20), b""):
                    h.update(chunk)
                    out.write(chunk)
            value = h.hexdigest()
            if destination.stat().st_size != size or (expected and expected != value):
                raise OSError(f"Copy mismatch: {source}")
            if read_back and digest(destination) != value:
                raise OSError(f"Published bytes disagree: {destination}")
            return value
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
