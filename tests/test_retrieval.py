import math

import pytest
import torch

from toposid.data import digest, load
from toposid.metrics import evaluate, prefix_sharing, spearman
from toposid.retrieval import PathModel, Recommender, train_recommender


def fixture():
    keys = ["a", "b", "c", "d", "e"]
    codes = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 2, 1], [2, 0, 2]])
    return Recommender(PathModel(3, 3, width=10), keys, codes, [3, 1, 4, 2, 1])


def test_beam_matches_teacher_forcing_and_collisions():
    rec = fixture()
    results = rec.recommend(["a", "c"], k=5, beam=8)
    assert len(results) == 5
    by_id = {r["id"]: r for r in results}
    for key, code in zip(rec.keys, rec.codes, strict=True):
        seq = torch.stack([rec.codes[0], rec.codes[2], code])
        logits = rec.model(seq[None])[0, -1]
        expected = logits.log_softmax(-1)[torch.arange(3), code].sum()
        assert by_id[key]["path_logp"] == pytest.approx(expected.item(), abs=1e-6)
        assert by_id[key]["sid"] == code.tolist()
    assert by_id["a"]["score"] - by_id["b"]["score"] == pytest.approx(math.log(2))
    total = sum(math.exp(by_id[key]["score"]) for key in ("a", "b"))
    assert total == pytest.approx(math.exp(by_id["a"]["path_logp"]))


def test_right_padding_and_causality():
    model = PathModel(4, 3, width=12)
    x = torch.tensor([[[1, 1, 2], [3, 2, 0], [1, 2, 0]]])
    y = x.clone()
    y[0, 1, 1:] = torch.tensor([1, 3])
    y[0, 2] = torch.tensor([0, 1, 1])
    a, b = model(x), model(y)
    torch.testing.assert_close(a.flatten(1, 2)[:, :5], b.flatten(1, 2)[:, :5])
    padded = torch.cat([x, torch.full_like(x, -1)], 1)
    torch.testing.assert_close(model.loss(x), model.loss(padded))


def test_empty_seen_and_unknown():
    rec = fixture()
    assert rec.recommend([], k=1)
    assert rec.recommend(rec.keys, exclude_seen=True) == []
    assert rec.recommend(["a", "c", "d", "e"], exclude_seen=True, beam=1)[0]["id"] == "b"
    with pytest.raises(ValueError):
        rec.recommend(["unknown"])


def test_checkpoint_and_training_guard(tmp_path):
    rec = fixture()
    path = tmp_path / "rec.pt"
    rec.save(path)
    assert "graph" not in load(path)
    assert Recommender.load(path).recommend([]) == rec.recommend([])
    with pytest.raises(ValueError, match="prefixes"):
        train_recommender({"train_digest": digest([[1, 0]])}, [[1, 0, 2]])


def test_metrics_have_defined_denominators():
    assert spearman([1, 2, 2, 4], [7, 6, 6, 1]) == pytest.approx(-1.0)
    assert spearman([2, 2], [1, 3]) is None
    codes = [[0, 1], [0, 0], [0, 1], [1, 0]]
    attrs = [{"type": "cat"}] * 3 + [{"type": "dog"}]
    assert prefix_sharing(codes, attrs, "type") == pytest.approx([1.0, 1 / 3])
    assert prefix_sharing(codes, attrs, "absent") is None
    rec = fixture()
    third = rec.recommend([])[2]["id"]
    metrics = evaluate(rec, [{"history": [], "target": third}])
    assert metrics["ndcg@5"] == 0.5 and metrics["recall@5"] == 1.0
