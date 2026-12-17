"""A small autoregressive model for evaluating a frozen SID vocabulary."""

import math
import random
from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import encode, load, save
from .training import check_training


class PathModel(nn.Module):
    """Encode preceding item codes and the current item's observed prefix."""

    def __init__(self, capacity, levels, width=48):
        super().__init__()
        self.capacity = capacity
        self.levels = levels
        self.width = width
        self.bos = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.embedding = nn.Embedding(capacity * levels, width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(width, capacity) for _ in range(levels))

    def embed(self, codes):
        offsets = torch.arange(self.levels, device=codes.device) * self.capacity
        return self.embedding(codes.clamp_min(0) + offsets).flatten(1, 2)

    def forward(self, codes):
        # Right padding follows all valid labels. Each prediction consumes only
        # BOS, earlier items, and the current prefix.
        b, t, levels = codes.shape
        if t == 0 or levels != self.levels:
            raise ValueError("expected nonempty item sequences with matching SID depth")
        shifted = torch.cat([self.bos.expand(b, -1, -1), self.embed(codes)[:, :-1]], dim=1)
        hidden = self.gru(shifted)[0].reshape(b, t, levels, self.width)
        return torch.stack([head(hidden[:, :, i]) for i, head in enumerate(self.heads)], dim=2)

    def loss(self, codes):
        return F.cross_entropy(
            self(codes).reshape(-1, self.capacity), codes.flatten(), ignore_index=-1
        )

    def initial(self, history):
        return self.gru(torch.cat([self.bos, self.embed(history[None])], dim=1))[1]


class Recommender:
    def __init__(self, model, keys, codes, frequencies):
        self.model = model.eval()
        self.keys = keys
        self.codes = codes
        self.index = {key: i for i, key in enumerate(keys)}
        self.frequencies = frequencies
        self.children = defaultdict(set)
        self.buckets = defaultdict(list)
        for i, row in enumerate(codes.tolist()):
            path = tuple(row)
            self.buckets[path].append(i)
            for level, token in enumerate(path):
                self.children[path[:level]].add(token)

    def save(self, path):
        # Serving needs neither walk counts nor feature vectors.
        save(
            path,
            {
                "capacity": self.model.capacity,
                "width": self.model.width,
                "weights": self.model.state_dict(),
                "keys": self.keys,
                "codes": self.codes,
                "frequencies": self.frequencies,
            },
        )

    @classmethod
    def load(cls, path):
        state = load(path)
        model = PathModel(state["capacity"], state["codes"].size(1), state["width"])
        model.load_state_dict(state["weights"])
        return cls(model, state["keys"], state["codes"], state["frequencies"])

    def blocked(self, seen):
        # Prune a prefix only if all of its descendants are unavailable.
        paths = {tuple(self.codes[i].tolist()) for i in seen}
        blocked = {p for p in paths if all(i in seen for i in self.buckets[p])}
        for depth in range(self.model.levels - 1, 0, -1):
            for p in {path[:depth] for path in blocked if len(path) == depth + 1}:
                if all((*p, t) in blocked for t in self.children[p]):
                    blocked.add(p)
        return blocked

    @torch.no_grad()
    def recommend(self, history, k=10, beam=32, exclude_seen=False):
        if k < 1 or beam < 1:
            raise ValueError("positive k and beam required")
        ids = encode(history, self.index)
        seen = set(ids) if exclude_seen else set()
        blocked = self.blocked(seen)
        state = self.model.initial(self.codes[ids])
        paths = [((), 0.0)]
        for level, head in enumerate(self.model.heads):
            logp = head(state[0]).log_softmax(-1).tolist()
            candidates = [
                ((*prefix, t), value + logp[b][t], b)
                for b, (prefix, value) in enumerate(paths)
                for t in self.children[prefix]
                if (*prefix, t) not in blocked
            ]
            best = sorted(candidates, key=lambda entry: (-entry[1], entry[0]))[:beam]
            if not best:
                return []
            paths = [(p, value) for p, value, _ in best]
            if level + 1 < self.model.levels:
                parents = [b for _, _, b in best]
                ids = torch.tensor([p[-1] for p, _ in paths]) + level * self.model.capacity
                token = self.model.embedding(ids)[:, None, :]
                state = self.model.gru(token, state[:, parents].contiguous())[1]
        results = []
        for path, logp in paths:
            bucket = self.buckets[path]
            mass = sum(self.frequencies[i] + 1 for i in bucket)
            for i in bucket:
                if i not in seen:
                    score = logp + math.log((self.frequencies[i] + 1) / mass)
                    results.append(
                        {
                            "id": self.keys[i],
                            "sid": list(path),
                            "path_logp": logp,
                            "score": score,
                        }
                    )
        return sorted(results, key=lambda row: (-row["score"], row["id"]))[:k]


def train_recommender(
    snapshot, sessions, *, epochs=10, width=48, batch_size=32, seed=17, lr=0.003
):
    check_training(snapshot, sessions)
    if min(epochs, batch_size, width) < 1 or lr <= 0:
        raise ValueError("expected positive training parameters")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    codes = snapshot["codes"]
    model = PathModel(snapshot["config"]["capacity"], codes.size(1), width)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    log = []
    order = list(range(len(sessions)))
    for _ in range(epochs):
        rng.shuffle(order)
        nll = tokens = 0
        for start in range(0, len(order), batch_size):
            seqs = [codes[sessions[i]] for i in order[start : start + batch_size]]
            data = pad_sequence(seqs, batch_first=True, padding_value=-1)
            loss = model.loss(data)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            count = sum(seq.numel() for seq in seqs)
            tokens += count
            nll += loss.item() * count
        log.append(nll / tokens)
    counts = Counter(i for seq in sessions for i in seq)
    return Recommender(
        model, snapshot["keys"], codes, [counts[i] for i in range(len(codes))]
    ), log
