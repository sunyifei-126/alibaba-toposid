"""Prepare a compact local sample of Amazon-M2 training sessions."""

import argparse
import csv
import hashlib
import math
import re
from pathlib import Path

from toposid.data import write


def previous_items(text):
    """Read both space-separated NumPy displays and comma-separated lists."""
    if not text.strip().startswith("[") or not text.strip().endswith("]"):
        raise ValueError("expected bracketed prev_items")
    content = text.strip()[1:-1]
    if re.search(r"[^a-zA-Z0-9_,'\s\"-]", content):
        raise ValueError("invalid prev_items format")
    return re.findall(r"[a-zA-Z0-9_-]+", content)


def vector(row, attributes, width=64):
    words = re.findall(r"\w+", (row.get("title") or "").casefold())
    tokens = words + [f"{key}={value}" for key, value in attributes.items()]
    values = [0.0] * width
    for token in tokens:
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % width
        values[index] += 1.0 if digest[4] % 2 else -1.0
    norm = math.sqrt(sum(x * x for x in values)) or 1.0
    return [x / norm for x in values]


def convert(products, sessions, out, locale="UK", limit=24):
    if limit < 1:
        raise ValueError("limit must be positive")
    groups = []
    with Path(sessions).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["locale"] != locale:
                continue
            seq = previous_items(row["prev_items"]) + [row["next_item"].strip()]
            if len(seq) >= 3 and seq[-1]:
                groups.append({"items": seq})
            if len(groups) == limit:
                break
    if not groups:
        raise ValueError("no eligible sessions in this locale")
    wanted = {key for row in groups for key in row["items"]}
    catalog = []
    with Path(products).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            if row["locale"] != locale or key not in wanted:
                continue
            attrs = {}
            for name in ("locale", "brand", "color", "size", "model", "material", "author"):
                value = (row.get(name) or "").strip()
                if value and value.lower() not in {"nan", "null", "none"}:
                    attrs[name] = value
            price = (row.get("price") or "").strip()
            if price:
                amount = float(price)
                if math.isfinite(amount) and amount >= 0:
                    attrs["price_level"] = str(math.floor(math.log2(1 + amount)))
            catalog.append({"id": key, "vector": vector(row, attrs), "attributes": attrs})
            wanted.remove(key)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"metadata missing for {len(wanted)} products")
    write(Path(out) / "catalog.jsonl", sorted(catalog, key=lambda r: r["id"]))
    write(Path(out) / "sessions.jsonl", groups)
    return {"sessions": len(groups), "items": len(catalog)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products")
    parser.add_argument("sessions")
    parser.add_argument("out")
    parser.add_argument("--locale", default="UK")
    parser.add_argument("--limit", type=int, default=24)
    a = parser.parse_args()
    print(convert(a.products, a.sessions, a.out, a.locale, a.limit))
