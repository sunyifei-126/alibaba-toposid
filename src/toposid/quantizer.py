"""Residual quantization, codebook similarity and pairwise graph supervision."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    features: int
    capacity: int = 4
    levels: int = 3
    latent: int = 16
    hidden: int = 64

    def __post_init__(self):
        if min(self.features, self.latent, self.hidden, self.levels) < 1 or self.capacity < 2:
            raise ValueError("invalid RQ-VAE dimensions")


@dataclass
class Quantized:
    codes: torch.Tensor  # [B,L] integer indices
    vectors: torch.Tensor  # [B,L,D] selected codebook entries
    reconstruction: torch.Tensor
    commitment: torch.Tensor

    def pair_cosines(self, pairs):
        # Eqs. 13–14 use concatenation even though decoding uses a sum.
        flat = self.vectors.flatten(1)
        i, j = pairs.unbind(-1)
        return F.cosine_similarity(flat[i], flat[j], dim=-1)


def squared_distance(x, centers):
    return (
        x.square().sum(1, keepdim=True) + centers.square().sum(1) - 2 * x @ centers.T
    ).clamp_min(0)


class RQVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.features, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.latent)
        )
        self.books = nn.ModuleList(
            nn.Embedding(cfg.capacity, cfg.latent) for _ in range(cfg.levels)
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.features)
        )

    @torch.no_grad()
    def initialize(self, x, iterations=5):
        """Farthest-first seeds and Lloyd steps on successive residuals."""
        if len(x) < self.cfg.capacity:
            raise ValueError("capacity exceeds catalog size")
        residual = self.encoder(x)
        for book in self.books:
            nearest = residual.new_full((len(x),), float("inf"))
            idx = (residual - residual.mean(0)).square().sum(1).argmax()
            for center in book.weight:
                center.copy_(residual[idx])
                nearest = torch.minimum(nearest, (residual - center).square().sum(1))
                idx = nearest.argmax()
            for _ in range(iterations):
                ids = squared_distance(residual, book.weight).argmin(1)
                counts = torch.bincount(ids, minlength=len(book.weight))
                sums = torch.zeros_like(book.weight).index_add_(0, ids, residual)
                used = counts > 0
                book.weight[used] = sums[used] / counts[used, None]
            residual = residual - book(squared_distance(residual, book.weight).argmin(1))

    def forward(self, x):
        z = self.encoder(x)
        residual = z
        indices, entries, penalties = [], [], []
        for book in self.books:
            with torch.no_grad():
                ids = squared_distance(residual, book.weight).argmin(1)
            selected = book(ids)
            # Both sides of Eq. 7. Earlier entries also participate via r.
            penalties.append(
                (residual.detach() - selected).square().sum(-1)
                + (residual - selected.detach()).square().sum(-1)
            )
            residual = residual - selected
            indices.append(ids)
            entries.append(selected)
        vectors = torch.stack(entries, dim=1)
        # Straight-through derivative to the encoder. Codebooks receive their
        # own gradients from commitment and alignment.
        quantized = z + (vectors.sum(1) - z).detach()
        return Quantized(
            torch.stack(indices, dim=1),
            vectors,
            self.decoder(quantized),
            torch.stack(penalties, dim=1).sum(1).mean(),
        )


def margin_loss(cosine, target, epsilon):
    if epsilon < 0:
        raise ValueError("negative tolerance")
    if not cosine.numel():
        return cosine.sum()
    return ((cosine - target).abs() - epsilon).relu().square().mean()


def objective(
    output, x, pairs, cf, attr, *, gamma=0.25, cf_weight=0.5, attr_weight=0.5, epsilon=1e-4
):
    """Eqs. 5–7 and 15–16, using an item mean for the quantizer terms."""
    rec = (x - output.reconstruction).square().sum(-1).mean()
    sim = output.pair_cosines(pairs)
    cf_loss = margin_loss(sim, cf, epsilon)
    attr_loss = margin_loss(sim, attr, epsilon)
    total = rec + gamma * output.commitment + cf_weight * cf_loss + attr_weight * attr_loss
    return {
        "reconstruction": rec,
        "commitment": output.commitment,
        "cf": cf_loss,
        "attributes": attr_loss,
        "total": total,
    }
