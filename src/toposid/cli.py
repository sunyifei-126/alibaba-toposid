"""Train a topology-aligned item tokenizer and predict the next product."""

import argparse
import json
from pathlib import Path

import torch

from .data import Catalog, load, read, split, training_sessions, write
from .graph import ATTR_WEIGHTS, CF_WEIGHTS, describe, make_graphs
from .metrics import diagnostics, evaluate
from .quantizer import Config
from .retrieval import Recommender, train_recommender
from .training import Settings, check_training, export, fit, restore


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="cmd", required=True)
    partition = commands.add_parser("split", help="Hold out validation and test events")
    partition.add_argument("--data", required=True)
    partition.add_argument("--out", type=Path, required=True)

    fit = commands.add_parser("fit", help="Fit the tokenizer and export frozen SIDs")
    fit.add_argument("--sids", required=True)
    fit.add_argument("--levels", type=positive, default=3)
    fit.add_argument("--capacity", type=positive, default=4)
    fit.add_argument("--latent", type=positive, default=16)
    fit.add_argument("--cf-weight", type=float, default=0.5)
    fit.add_argument("--attr-weight", type=float, default=0.5)
    fit.add_argument("--epsilon", type=float, default=1e-4)
    fit.add_argument("--gamma", type=float, default=0.25)
    fit.add_argument("--pair-limit", type=positive, default=256)
    fit.add_argument(
        "--raw", action="store_true", help="Keep overlapping endpoints at every order"
    )
    fit.add_argument("--prefix-field", default="brand")

    inspect = commands.add_parser("pair", help="Inspect the walk similarities of two items")
    inspect.add_argument("keys", nargs=2)
    inspect.add_argument("--tokenizer", help="Compare with the frozen codebook cosine")
    encode = commands.add_parser("encode", help="Assign codes from vectors only")
    encode.add_argument("--sids", required=True)

    train = commands.add_parser("train", help="Train a next-item model on frozen semantic IDs")
    train.add_argument("--width", type=positive, default=48)
    for p in (train, fit):
        p.add_argument("--seed", type=int, default=17)
        p.add_argument("--epochs", type=positive, default=12 if p is fit else 10)
        p.add_argument("--batch-size", type=positive, default=8 if p is fit else 32)
        p.add_argument("--lr", type=float, default=0.001 if p is fit else 0.003)
    for p in (fit, encode, train):
        p.add_argument("--tokenizer", required=True)
    for p in (fit, encode, inspect):
        p.add_argument("--catalog", required=True)
    for p in (fit, inspect):
        p.add_argument("--order", type=int, choices=range(1, 5), default=4)
    for p in (fit, inspect, train):
        p.add_argument("--train", required=True)

    pred = commands.add_parser("predict", help="Rank items with constrained SID decoding")
    pred.add_argument("--k", type=positive, default=10)
    pred.add_argument("--exclude-seen", action="store_true")
    ev = commands.add_parser("evaluate", help="Measure recall, NDCG and catalog coverage")
    for p in (pred, ev):
        p.add_argument("--data", required=True)
        p.add_argument("--beam", type=positive, default=32)
    for p in (pred, ev, train):
        p.add_argument("--checkpoint", required=True)
    return root


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    a = parser().parse_args(argv)
    torch.set_num_threads(1)
    if a.cmd == "split":
        splits = split(read(a.data))
        for name, rows in zip(("train", "valid", "test"), splits, strict=True):
            write(a.out / (name + ".jsonl"), rows)
        emit({"sessions": len(splits[0])})
        return
    if a.cmd in ("evaluate", "predict"):
        rec = Recommender.load(a.checkpoint)
        data = read(a.data)
        if a.cmd == "evaluate":
            emit(evaluate(rec, data, a.beam))
        else:
            for row in data:
                emit(
                    {"results": rec.recommend(row.get("history"), a.k, a.beam, a.exclude_seen)}
                )
        return
    if a.cmd == "train":
        state = load(a.tokenizer)
        index = {k: i for i, k in enumerate(state["keys"])}
        seqs = training_sessions(read(a.train), index)
        rec, log = train_recommender(
            state,
            seqs,
            epochs=a.epochs,
            width=a.width,
            batch_size=a.batch_size,
            seed=a.seed,
            lr=a.lr,
        )
        rec.save(a.checkpoint)
        emit({"token_nll": log})
        return

    catalog = Catalog(read(a.catalog))
    if a.cmd == "encode":
        model, _ = restore(a.tokenizer)
        if model.cfg.features != catalog.x.size(1):
            raise ValueError("feature width differs from training")
        with torch.no_grad():
            codes = model(catalog.x).codes.tolist()
        write(
            a.sids,
            ({"id": key, "sid": sid} for key, sid in zip(catalog.keys, codes, strict=True)),
        )
        emit({"items": len(codes)})
        return

    sessions = training_sessions(read(a.train), catalog.index)
    if a.cmd == "pair":
        if any(k not in catalog.index for k in a.keys):
            raise ValueError("unknown pair member")
        i, j = [catalog.index[k] for k in a.keys]
        cf, attr = make_graphs(catalog, sessions, a.order)
        report = {
            "items": a.keys,
            "cf": describe(cf, i, j, CF_WEIGHTS),
            "attributes": describe(attr, i, j, ATTR_WEIGHTS),
        }
        if a.tokenizer:
            model, snapshot = restore(a.tokenizer)
            if catalog.keys != snapshot["keys"]:
                raise ValueError("expected the original catalog keys in training order")
            check_training(snapshot, sessions)
            codes = snapshot["codes"][[i, j]]
            with torch.no_grad():
                entries = torch.cat(
                    [book(codes[:, n]) for n, book in enumerate(model.books)], dim=1
                )
                report["sids"] = codes.tolist()
                report["sid_cosine"] = torch.nn.functional.cosine_similarity(
                    entries[0], entries[1], dim=0
                ).item()
        emit(report)
        return

    settings = Settings(
        order=a.order,
        pure=not a.raw,
        cf_weight=a.cf_weight,
        attr_weight=a.attr_weight,
        epsilon=a.epsilon,
        gamma=a.gamma,
        batch_size=a.batch_size,
        pair_limit=a.pair_limit,
        lr=a.lr,
        seed=a.seed,
    )
    cfg = Config(catalog.x.size(1), a.capacity, a.levels, a.latent)
    model, log = fit(catalog, sessions, cfg, settings, a.epochs)
    write(a.sids, export(model, catalog, sessions, settings, a.tokenizer))
    emit(
        {
            "first_epoch": log[0],
            "last_epoch": log[-1],
            "diagnostics": diagnostics(model, catalog, sessions, settings, a.prefix_field),
        }
    )
