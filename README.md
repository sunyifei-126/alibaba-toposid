# TopoSID · Graph-aligned semantic IDs in PyTorch

[简体中文](README.zh-CN.md) · [Data and Amazon-M2](docs/data.md) · [Method](docs/method.md) · [Experiments](docs/experiments.md)

TopoSID uses shopping histories and product attributes to shape the discrete codes used for next-item recommendation. This PyTorch project fits an RQ-VAE tokenizer with two graph alignment losses, exports semantic IDs (SIDs) and trains an autoregressive model on the frozen codes. The method follows [TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation](https://arxiv.org/abs/2612.20909).

## What's included

| Step | Implementation |
| --- | --- |
| Separate training events | [Leave-one-out splits](src/toposid/data.py), static catalog checks and a [local Amazon-M2 adapter](examples/amazon_m2.py) |
| Compute pair targets | [Exact walk multiplicities](src/toposid/graph.py), raw and pure-order overlap up to four hops on two bipartite graphs |
| Learn a tokenizer | [Residual codebooks and pairwise alignment](src/toposid/quantizer.py), [session-local batches](src/toposid/training.py) and SID export |
| Predict the next item | [Causal GRU and constrained beam search](src/toposid/retrieval.py) with an explicit rule for SID collisions |
| Measure | [Entropy, utilization, prefix sharing, Spearman correlation, Recall, NDCG and coverage](src/toposid/metrics.py) |

## From sessions to recommendations

Use Python 3.11+ in a fresh environment at the repository root. The synthetic catalog has 16 products and the input contains 20 ordered sessions. The commands create all checkpoints and intermediate files under `artifacts/`.

```bash
python -m pip install -e '.[dev]'
toposid split --data examples/sessions.jsonl --out artifacts
toposid fit --catalog examples/catalog.jsonl --train artifacts/train.jsonl --tokenizer artifacts/rq.pt --sids artifacts/sids.jsonl
toposid train --train artifacts/train.jsonl --tokenizer artifacts/rq.pt --checkpoint artifacts/next.pt
toposid predict --checkpoint artifacts/next.pt --data examples/queries.jsonl --k 3 --exclude-seen
toposid evaluate --checkpoint artifacts/next.pt --data artifacts/test.jsonl
```

Load the serving checkpoint in a separate process. The model needs only the history keys. Graphs and item vectors stay outside the prediction path.

```python
from toposid.retrieval import Recommender

model = Recommender.load("artifacts/next.pt")
print(model.recommend(["tea-bag", "tea-tin"], k=3, exclude_seen=True))
```

The first request produced these three results on the [tested CPU setup](docs/experiments.md). The CLI emits a `results` array per line. Values below are rounded.

| id | sid | path_logp | score |
| --- | --- | ---: | ---: |
| coffee-set | [2, 1, 3] | −2.628 | −2.628 |
| tea-mug | [0, 1, 3] | −2.082 | −2.688 |
| tea-set | [0, 1, 3] | −2.082 | −2.871 |

Why does `coffee-set` rank first? The path `[0, 1, 3]` has higher probability, but two products share it. The scorer splits its probability according to smoothed training counts. The `score` column is the resulting item log score.

## Inspect a pair

```bash
toposid pair --catalog examples/catalog.jsonl --train artifacts/train.jsonl --tokenizer artifacts/rq.pt tea-bag coffee-bag
```

The two products share a format. The command prints the raw and pure overlap at each order, both graph targets, the assigned SIDs and their codebook cosine. Trace `WalkGraph.profile`, then `Quantized.pair_cosines` and `objective`. [The method guide](docs/method.md) works through a two-hop example.

Run `python -m pytest -q` for numerical and pipeline checks. See [experiments](docs/experiments.md) for the matched RQ-VAE baseline and graph ablations. The project uses a compact GRU to evaluate the tokenizer. Reproducing the paper's full REG4Rec results would require the corresponding downstream architecture, input embeddings and benchmark training.

[Paper citation](CITATION.cff) · [MIT license](LICENSE)
