"""Install the five pinned Semantic categories from the public RoboCasa asset archive."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

LOCK = Path(__file__).with_name("semantic-assets.lock.json")


def install(destination: Path):
    lock = json.loads(LOCK.read_text())
    destination.mkdir(parents=True, exist_ok=True)
    categories = {item["category"] for item in lock["ranges"] if "category" in item}
    # The upstream ZIP is 5.8 GB. Only fetch the category records and central directory.
    with TemporaryDirectory(dir=destination) as work:
        part = Path(work) / "range"
        archive = Path(work) / "objs_aigen.zip"
        with archive.open("wb") as dest:
            for item in lock["ranges"]:
                start, end = item["start"], item["end"]
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--range",
                        f"{start}-{end}",
                        "--max-filesize",
                        str(end - start + 1),
                        "--output",
                        str(part),
                        lock["url"],
                    ],
                    check=True,
                )
                if part.stat().st_size != end - start + 1:
                    raise ValueError(f"Incorrect RoboCasa ZIP range size at {start}")
                digest = hashlib.sha256()
                dest.seek(start)
                with part.open("rb") as src:
                    for block in iter(lambda: src.read(1024 * 1024), b""):
                        digest.update(block)
                        dest.write(block)
                if digest.hexdigest() != item["sha256"]:
                    raise ValueError(f"Incorrect RoboCasa ZIP range SHA256 at {start}")

        with ZipFile(archive) as source:
            for name in source.namelist():
                path = Path(name)
                if len(path.parts) >= 2 and path.parts[0] == "aigen_objs":
                    if path.parts[1] in categories:
                        source.extract(name, destination)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
