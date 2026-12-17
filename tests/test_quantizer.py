import random

import pytest
import torch
from torch import nn

from toposid.data import Catalog, load
from toposid.quantizer import RQVAE, Config, margin_loss, objective
from toposid.training import Settings, export, fit, restore, sample_pairs


def test_two_residual_steps_and_commitment():
    model = RQVAE(Config(2, capacity=2, levels=2, latent=2))
    model.encoder = nn.Identity()
    model.decoder = nn.Identity()
    with torch.no_grad():
        model.books[0].weight.copy_(torch.tensor([[0.0, 0.0], [4.0, 0.0]]))
        model.books[1].weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    x = torch.tensor([[4.0, 1.0], [1.0, 0.0]], requires_grad=True)
    out = model(x)
    assert out.codes.tolist() == [[1, 0], [0, 1]]
    torch.testing.assert_close(out.reconstruction, x)
    assert out.commitment.item() == 2.0
    # The decoded sums have nonzero cosine. The concatenated entries are orthogonal.
    assert out.pair_cosines(torch.tensor([[0, 1]])).item() == 0.0
    out.reconstruction.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert model.books[0].weight.grad is None


def test_margin_and_gradient():
    sim = torch.tensor([0.2, 0.3, -0.5], requires_grad=True)
    target = torch.tensor([0.2, 0.35, 0.1])
    value = margin_loss(sim, target, 0.1)
    assert value.item() == pytest.approx(0.25 / 3)
    value.backward()
    torch.testing.assert_close(sim.grad, torch.tensor([0.0, 0.0, -1 / 3]))


def test_alignment_only_updates_codebooks(catalog):
    model = RQVAE(Config(catalog.x.size(1)))
    model.initialize(catalog.x)
    out = model(catalog.x)
    pairs = sample_pairs(len(catalog.keys), 100, random.Random(4))
    sim = out.pair_cosines(pairs)
    margin_loss(sim, torch.full_like(sim, 0.1), 0.0).backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(book.weight.grad.abs().sum() > 0 for book in model.books)


def test_empty_pair_batch_still_trains_quantizer(catalog):
    model = RQVAE(Config(catalog.x.size(1)))
    x = catalog.x[:1]
    out = model(x)
    parts = objective(
        out, x, torch.empty((0, 2), dtype=torch.long), torch.empty(0), torch.empty(0)
    )
    assert parts["cf"] == parts["attributes"] == 0
    parts["total"].backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "settings",
    [
        Settings(),
        Settings(order=1, attr_weight=0),
        Settings(pure=False, cf_weight=0),
        Settings(cf_weight=0, attr_weight=0),
    ],
)
def test_training_and_export(settings, catalog, sessions, tmp_path):
    model, log = fit(catalog, sessions, Config(catalog.x.size(1)), settings, epochs=2)
    path = tmp_path / "tok.pt"
    rows = export(model, catalog, sessions, settings, path)
    restored, state = restore(path)
    assert torch.isfinite(torch.tensor(log[-1]["total"]))
    assert [r["sid"] for r in rows] == restored(catalog.x).codes.tolist()
    assert torch.equal(load(path)["codes"], state["codes"])
    assert torch.isfinite(model.decoder[0].weight.grad).all()


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"id": "a", "vector": [float("nan")]}],
        [{"id": "a", "vector": [1.0]}, {"id": "a", "vector": [2.0]}],
        [{"id": "a", "vector": [1.0]}, {"id": "b", "vector": [2.0, 3.0]}],
    ],
)
def test_invalid_catalog(rows):
    with pytest.raises(ValueError):
        Catalog(rows)
