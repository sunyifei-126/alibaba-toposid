"""Data contracts for static item features and ordered sessions."""

import hashlib
import json
import math
from pathlib import Path

import torch


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected nonempty JSON Lines of objects")
    return rows


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def encode(keys, index):
    if not isinstance(keys, list) or any(
        not isinstance(k, str) or k not in index for k in keys
    ):
        raise ValueError("expected an array of known item keys")
    return [index[k] for k in keys]


class Catalog:
    def __init__(self, rows):
        self.keys = []
        self.index = {}
        self.attrs = []
        vectors = []
        for row in rows:
            key, vec, attrs = row.get("id"), row.get("vector"), row.get("attributes", {})
            if not isinstance(key, str) or not key or key in self.index:
                raise ValueError("expected unique nonempty item keys")
            if (
                not isinstance(vec, list)
                or not vec
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vec)
            ):
                raise ValueError(f"invalid item vector for {key}")
            if vectors and len(vec) != len(vectors[0]):
                raise ValueError("inconsistent item feature dimensions")
            if not isinstance(attrs, dict) or any(
                not k or not isinstance(v, str) or not v for k, v in attrs.items()
            ):
                raise ValueError("attributes must map field names to nonempty strings")
            self.index[key] = len(self.keys)
            self.keys.append(key)
            self.attrs.append(attrs)
            vectors.append(vec)
        if not vectors:
            raise ValueError("empty catalog")
        self.x = torch.tensor(vectors, dtype=torch.float32)
        if not self.x.isfinite().all():
            raise ValueError("item features exceed float32 range")


def training_sessions(rows, index):
    sessions = []
    for row in rows:
        if set(row) != {"items"}:
            raise ValueError("expected training prefixes with only an items field")
        seq = encode(row["items"], index)
        if not seq:
            raise ValueError("empty training prefix")
        sessions.append(seq)
    if not sessions:
        raise ValueError("no training sessions")
    return sessions


def split(rows):
    """Hold out the final two events before creating graph edges or prefixes."""
    train, valid, test = [], [], []
    for row in rows:
        seq = row.get("items")
        if (
            not isinstance(seq, list)
            or len(seq) < 3
            or any(not isinstance(x, str) or not x for x in seq)
        ):
            raise ValueError("expected three or more chronological item keys")
        train.append({"items": seq[:-2]})
        valid.append({"history": seq[:-2], "target": seq[-2]})
        test.append({"history": seq[:-1], "target": seq[-1]})
    return train, valid, test


def digest(sessions):
    state = hashlib.sha256()
    for seq in sessions:
        state.update(json.dumps(seq, separators=(",", ":")).encode())
        state.update(b"\n")
    return state.hexdigest()
