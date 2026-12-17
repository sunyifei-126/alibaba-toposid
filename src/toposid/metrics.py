"""Token diagnostics and item-level next-event evaluation."""

import math
import random
from collections import Counter, defaultdict

import torch

from .data import encode
from .graph import make_graphs
from .training import sample_pairs, targets


def midranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = (i + j - 1) / 2
        i = j
    return torch.tensor(ranks, dtype=torch.float64)


def spearman(a, b):
    if len(a) != len(b):
        raise ValueError("unaligned scores")
    if len(a) < 2:
        return None
    x, y = midranks(a), midranks(b)
    x, y = x - x.mean(), y - y.mean()
    denom = x.norm() * y.norm()
    return (x @ y / denom).item() if denom else None


def prefix_sharing(codes, attrs, field):
    groups = defaultdict(list)
    for sid, fields in zip(codes, attrs, strict=True):
        if field in fields:
            groups[fields[field]].append(sid)
    total = sum(math.comb(len(g), 2) for g in groups.values())
    if total == 0:
        return None
    result = []
    for length in range(1, len(codes[0]) + 1):
        shared = 0
        for group in groups.values():
            counts = Counter(tuple(path[:length]) for path in group)
            shared += sum(math.comb(n, 2) for n in counts.values())
        result.append(shared / total)
    return result


@torch.no_grad()
def diagnostics(model, catalog, sessions, settings, field="brand"):
    out = model(catalog.x)
    codes = out.codes.tolist()
    usage = []
    for column in out.codes.T:
        hist = column.bincount(minlength=model.cfg.capacity)
        p = hist[hist > 0].double() / len(column)
        usage.append(
            {
                "utilization": len(p) / model.cfg.capacity,
                "entropy_bits": -(p * p.log2()).sum().item(),
            }
        )
    pairs = sample_pairs(len(codes), settings.pair_limit, random.Random(settings.seed))
    cf, attr = targets(
        make_graphs(catalog, sessions, settings.order), list(range(len(codes))), pairs, settings
    )
    combined = settings.cf_weight * cf + settings.attr_weight * attr
    cosine = out.pair_cosines(pairs).tolist()
    distinct = len(set(map(tuple, codes)))
    return {
        "items": len(codes),
        "distinct_sids": distinct,
        "collision_rate": 1 - distinct / len(codes),
        "per_level": usage,
        "reconstruction": (out.reconstruction - catalog.x).square().sum(1).mean().item(),
        "prefix_field": field,
        "prefix_sharing": prefix_sharing(codes, catalog.attrs, field),
        "pairs": len(pairs),
        "spearman": spearman(cosine, combined.tolist()),
        "equal_weight_spearman": spearman(cosine, ((cf + attr) * 0.5).tolist()),
    }


def evaluate(rec, rows, beam=32):
    if not rows:
        raise ValueError("no evaluation examples")
    hits = {5: 0, 10: 0}
    ndcg = {5: 0.0, 10: 0.0}
    recommended = set()
    for row in rows:
        target = row.get("target")
        encode([target], rec.index)
        result = rec.recommend(row.get("history"), k=10, beam=beam)
        ids = [x["id"] for x in result]
        recommended.update(ids)
        if target in ids:
            rank = ids.index(target) + 1
            for k in hits:
                if rank <= k:
                    hits[k] += 1
                    ndcg[k] += 1 / math.log2(rank + 1)
    order = sorted(rec.keys, key=lambda key: (-rec.frequencies[rec.index[key]], key))
    n = max(1, len(order) // 5)
    metrics = {
        "requests": len(rows),
        "coverage@10": len(recommended) / len(order),
        "popular_coverage@10": len(recommended.intersection(order[:n])) / n,
        "tail_coverage@10": len(recommended.intersection(order[-n:])) / n,
    }
    for k in hits:
        metrics[f"recall@{k}"] = hits[k] / len(rows)
        metrics[f"ndcg@{k}"] = ndcg[k] / len(rows)
    return metrics
