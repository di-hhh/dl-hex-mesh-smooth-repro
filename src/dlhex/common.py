"""Small persistence helpers shared by preparation and experiment entry points."""

import json
from hashlib import sha256
from pathlib import Path

import yaml


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
