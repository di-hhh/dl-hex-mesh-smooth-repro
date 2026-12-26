"""Retrieve the primary-source archive of ref. [45], keeping inputs for provenance only."""

import re
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from dlhex.common import file_hash, write_json

URL = "https://www.cs.ubc.ca/labs/imager/tr/2015/untangler/downloads/untangler_res.zip"
DIGEST = "ad4b869bf7c6de0fea4c96ee9fe9e14044113ed5b1f129f107ab52db3534f6f7"


def livesu2015(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "untangler_res.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        request = Request(URL, headers={"User-Agent": "dlhex/0.1 academic reproduction"})
        with urlopen(request, timeout=90) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if file_hash(tmp) != DIGEST:
            raise ValueError("Unexpected download. Check ref. [45] and its checksum.")
        tmp.replace(path)
    if file_hash(path) != DIGEST:
        raise ValueError("Invalid raw archive digest")
    files = {}
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not re.fullmatch(r"models/[\w-]+_(in|out)\.mesh", name):
                continue
            dst = root / name
            dst.parent.mkdir(exist_ok=True)
            with archive.open(name) as src:
                if dst.exists():
                    if dst.read_bytes() != src.read():
                        raise ValueError(f"Raw file was modified: {dst}")
                else:
                    with dst.open("xb") as output:
                        shutil.copyfileobj(src, output)
            files[name] = file_hash(dst)
    write_json(root / "source.json", {"url": URL, "archive_sha256": DIGEST, "files": files})
    return [root / name for name in files if name.endswith("_out.mesh")]


if __name__ == "__main__":
    print(f"Reference candidates: {len(livesu2015(Path('data/raw')))}")
