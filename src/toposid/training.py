"""Session-local item batching and the two-stage checkpoint boundary."""

import math
import random
from dataclasses import asdict, dataclass

import torch

from .data import digest, load, save
from .graph import ATTR_WEIGHTS, CF_WEIGHTS, make_graphs
from .quantizer import RQVAE, Config, objective


@dataclass(frozen=True)
class Settings:
    order: int = 4
    pure: bool = True
    cf_weight: float = 0.5
    attr_weight: float = 0.5
    epsilon: float = 0.0001
    gamma: float = 0.25
    batch_size: int = 8
    pair_limit: int = 256
    lr: float = 0.001
    seed: int = 17

    def __post_init__(self):
        if not 1 <= self.order <= 4 or self.batch_size < 2 or self.pair_limit < 1:
            raise ValueError("expected order 1–4, batch size >= 2 and positive pair limit")
        weights = (self.cf_weight, self.attr_weight, self.epsilon, self.gamma)
        if min(weights) < 0 or self.lr <= 0 or not all(map(math.isfinite, (*weights, self.lr))):
            raise ValueError("check weights, tolerance and learning rate")


def batches(sessions, size, batch_size, rng):
    """Assign each item to its first shuffled training session for this epoch."""
    groups = list(sessions)
    rng.shuffle(groups)
    observed = dict.fromkeys(i for seq in groups for i in seq)
    rest = [i for i in range(size) if i not in observed]
    rng.shuffle(rest)
    order = [*observed, *rest]
    for i in range(0, size, batch_size):
        yield order[i : i + batch_size]


def sample_pairs(n, limit, rng):
    """Map a uniform sample of triangular indices to distinct unordered pairs."""
    count = n * (n - 1) // 2
    numbers = range(count) if count <= limit else rng.sample(range(count), limit)
    pairs = []
    for t in numbers:
        i = (1 + math.isqrt(1 + 8 * t)) // 2
        pairs.append((i, t - i * (i - 1) // 2))
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def targets(graphs, indices, pairs, settings):
    ixs = [(indices[i], indices[j]) for i, j in pairs.tolist()]
    result = []
    for graph, weights in zip(graphs, (CF_WEIGHTS, ATTR_WEIGHTS), strict=True):
        result.append(
            torch.tensor(
                [graph.score(i, j, weights, pure=settings.pure) for i, j in ixs],
                dtype=torch.float32,
            )
        )
    return result


def fit(catalog, sessions, cfg, settings=Settings(), epochs=12):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    model = RQVAE(cfg)
    model.initialize(catalog.x)
    graphs = make_graphs(catalog, sessions, settings.order)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
    log = []
    for epoch in range(epochs):
        totals = {}
        pair_count = 0
        for indices in batches(sessions, len(catalog.keys), settings.batch_size, rng):
            x = catalog.x[indices]
            pairs = sample_pairs(len(indices), settings.pair_limit, rng)
            pair_count += len(pairs)
            cf, attr = targets(graphs, indices, pairs, settings)
            out = model(x)
            parts = objective(
                out,
                x,
                pairs,
                cf,
                attr,
                gamma=settings.gamma,
                cf_weight=settings.cf_weight,
                attr_weight=settings.attr_weight,
                epsilon=settings.epsilon,
            )
            optimizer.zero_grad(set_to_none=True)
            parts["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value.item() * len(x) / len(catalog.keys)
        log.append({"epoch": epoch + 1, "pairs": pair_count, **totals})
    return model.eval(), log


@torch.no_grad()
def export(model, catalog, sessions, settings, path):
    codes = model(catalog.x).codes
    snapshot = {
        "config": asdict(model.cfg),
        "weights": model.state_dict(),
        "keys": catalog.keys,
        "codes": codes,
        "settings": asdict(settings),
        "train_digest": digest(sessions),
    }
    save(path, snapshot)
    return [
        {"id": key, "sid": sid} for key, sid in zip(catalog.keys, codes.tolist(), strict=True)
    ]


def restore(path):
    state = load(path)
    model = RQVAE(Config(**state["config"]))
    model.load_state_dict(state["weights"])
    return model.eval(), state


def check_training(state, sessions):
    if digest(sessions) != state["train_digest"]:
        raise ValueError("training prefixes differ from those used for tokenization")
