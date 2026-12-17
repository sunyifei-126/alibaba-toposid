"""Exact, on-demand walk counting for TopoSID equations 8–12 and 28–30."""

from collections import Counter, defaultdict
from functools import lru_cache

CF_WEIGHTS = (0.1, 0.1, 0.4, 0.1, 0.4)
ATTR_WEIGHTS = (0.1, 0.5, 0.2, 0.1, 0.2)


def overlap(left, right):
    """Probability that two uniformly sampled walks share an endpoint."""
    n = left.total() * right.total()
    if n == 0:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(count * right.get(key, 0) for key, count in left.items()) / n


def expand(front, edges):
    out = Counter()
    for node, count in front.items():
        for dst in edges[node]:
            out[dst] += count
    return out


class WalkGraph:
    """Each row contains one item's neighboring user or typed attribute keys."""

    def __init__(self, neighbors, order=4, cache=8192):
        if not 1 <= order <= 4:
            raise ValueError("order must be in [1,4]")
        self.order = order
        self.forward = [frozenset(row) for row in neighbors]
        self.reverse = defaultdict(list)
        for i, contexts in enumerate(self.forward):
            for context in contexts:
                self.reverse[context].append(i)
        # Cache scalars for recent pairs only, never a dense item similarity table.
        self._cached = lru_cache(maxsize=cache)(self._compute)

    def _compute(self, i, j):
        a, b = Counter(self.forward[i]), Counter(self.forward[j])
        raw = [overlap(a, b)]
        pure = list(raw)
        for k in range(2, self.order + 1):
            edges = self.reverse if k % 2 == 0 else self.forward
            # Counter subtraction removes shared copies, retaining positive excess.
            # Always subtract the *raw* fronts at k-1 before expanding.
            left, right = expand(a - b, edges), expand(b - a, edges)
            pure.append(overlap(left, right))
            shared = expand(a & b, edges)
            a, b = left + shared, right + shared
            raw.append(overlap(a, b))
        return tuple(raw), tuple(pure)

    def profile(self, i, j):
        if not (0 <= i < len(self.forward) and 0 <= j < len(self.forward)):
            raise IndexError("item outside graph")
        return self._cached(min(i, j), max(i, j))

    def score(self, i, j, weights, *, pure=True):
        if len(weights) < self.order + 1:
            raise ValueError("need an intercept and a weight per order")
        values = self.profile(i, j)[int(pure)]
        return weights[0] + sum(
            w * v for w, v in zip(weights[1 : self.order + 1], values, strict=True)
        )


def make_graphs(catalog, sessions, order=4):
    users = [set() for _ in catalog.keys]
    for u, seq in enumerate(sessions):
        for i in seq:
            users[i].add(u)
    # Field names keep e.g. color=blue and brand=blue distinct.
    return WalkGraph(users, order), WalkGraph([attrs.items() for attrs in catalog.attrs], order)


def describe(graph, i, j, weights):
    raw, pure = graph.profile(i, j)
    return {
        "raw": list(raw),
        "pure": list(pure),
        "raw_score": graph.score(i, j, weights, pure=False),
        "pure_score": graph.score(i, j, weights),
    }
