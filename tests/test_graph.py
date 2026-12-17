import itertools
import random
from collections import Counter

import pytest
import torch

from toposid.data import Catalog, split, training_sessions
from toposid.graph import ATTR_WEIGHTS, WalkGraph, make_graphs, overlap
from toposid.training import batches, sample_pairs


def dense_profile(incidence, i, j):
    """Independent reference via dense alternating matrix products."""
    current = torch.eye(len(incidence), dtype=torch.float64)[[i, j]]
    raw, pure = [], []
    for edges in (incidence, incidence.T, incidence, incidence.T):
        difference = (current - current.flip(0)).clamp_min(0)
        residual = difference @ edges
        current = current @ edges
        for result, matrix in ((raw, current), (pure, residual)):
            a, b = matrix
            denom = a.sum() * b.sum()
            result.append((a @ b / denom).item() if denom else 0.0)
    return raw, pure


def test_exact_walk_multiplicities_against_dense_powers():
    rng = random.Random(17)
    for _ in range(8):
        neighbors = [{j for j in range(6) if rng.random() < 0.45} for _ in range(7)]
        graph = WalkGraph(neighbors)
        incidence = torch.tensor(
            [[int(j in row) for j in range(6)] for row in neighbors], dtype=torch.float64
        )
        for i, j in itertools.combinations(range(len(neighbors)), 2):
            expected = dense_profile(incidence, i, j)
            raw, pure = graph.profile(i, j)
            assert raw == pytest.approx(expected[0])
            assert pure == pytest.approx(expected[1])
            assert graph.profile(j, i) == (raw, pure)


def test_shared_walk_occurrences_and_isolates():
    graph = WalkGraph([["x", "x", "y"], ["x", "y"], []])
    raw, pure = graph.profile(0, 1)
    assert raw[0] == 0.5
    assert raw[1] > 0 and pure == (0.5, 0, 0, 0)
    assert graph.score(0, 2, ATTR_WEIGHTS) == 0.1
    assert graph.score(0, 1, ATTR_WEIGHTS) == pytest.approx(0.35)
    assert overlap(Counter(a=2, b=1), Counter(a=3, b=1)) == pytest.approx(7 / 12)


def test_higher_order_link_without_direct_neighbor():
    graph = WalkGraph([{"x"}, {"y"}, {"x", "y"}])
    raw, pure = graph.profile(0, 1)
    assert raw[0] == pure[0] == 0
    assert raw[1] == pure[1] == 0.25


def test_typed_attributes_and_train_only_edges():
    catalog = Catalog(
        [
            {"id": "a", "vector": [1], "attributes": {"brand": "x"}},
            {"id": "b", "vector": [2], "attributes": {"color": "x"}},
            {"id": "c", "vector": [3], "attributes": {"brand": "x"}},
        ]
    )
    train, valid, test = split([{"items": ["a", "a", "b", "c"]}])
    sessions = training_sessions(train, catalog.index)
    cf, attrs = make_graphs(catalog, sessions)
    assert sessions == [[0, 0]]
    assert cf.forward == [{0}, set(), set()]
    assert attrs.profile(0, 1)[0][0] == 0
    assert attrs.profile(0, 2)[0][0] == 1
    assert valid == [{"history": ["a", "a"], "target": "b"}]
    assert test == [{"history": ["a", "a", "b"], "target": "c"}]
    with pytest.raises(ValueError):
        training_sessions(valid, catalog.index)


def test_batch_and_triangular_sampling():
    rng = random.Random(0)
    groups = list(batches([[0, 1, 2], [2, 3, 4]], 7, 3, rng))
    assert sorted(itertools.chain.from_iterable(groups)) == list(range(7))
    assert set(groups[0]) in ({0, 1, 2}, {2, 3, 4})
    assert sample_pairs(1, 20, rng).shape == (0, 2)
    for size in range(2, 18):
        pairs = sample_pairs(size, 1000, rng).tolist()
        assert {tuple(p) for p in pairs} == {(i, j) for i in range(size) for j in range(i)}
    sampled = sample_pairs(100_000, 30, rng)
    assert len(sampled.unique(dim=0)) == 30
    assert (sampled[:, 0] > sampled[:, 1]).all() and sampled.max() < 100_000
