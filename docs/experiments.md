# Experiments and checks

Start with the [quick run](../README.md) to create the train, validation and test splits, the tokenizer and the downstream checkpoint. All commands below use those same files. The CLI defaults to seed 17 and one PyTorch CPU thread.

## Matched RQ-VAE baseline

Turn off both alignment terms. Refit the downstream model on the resulting codes. Sharing one downstream checkpoint across tokenizers would change the meaning of its input and output indices.

```bash
toposid fit --catalog examples/catalog.jsonl --train artifacts/train.jsonl --tokenizer artifacts/base.pt --sids artifacts/baseline.jsonl --cf-weight 0 --attr-weight 0
toposid train --train artifacts/train.jsonl --tokenizer artifacts/base.pt --checkpoint artifacts/base-next.pt
toposid evaluate --checkpoint artifacts/base-next.pt --data artifacts/test.jsonl
```

These are single-run measurements on 16 synthetic products and 20 test queries with Python 3.12.13 and PyTorch 2.15.0 on CPU. Both runs produced 15 distinct SIDs.

| Tokenizer | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Coverage@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TopoSID + RQ-VAE | 0.75 | 0.5314 | 0.85 | 0.5631 | 0.9375 |
| RQ-VAE | 0.55 | 0.3627 | 0.90 | 0.4731 | 1.0000 |

The aligned run retrieved four more targets in the first five positions and one fewer in the first ten. Each query moves recall by 0.05. These numbers check the pipeline on the included fixture only. They cannot establish a ranking improvement on real traffic. Different numerical kernels may also change discrete assignments.

## Ablations

Use separate filenames for each run and repeat all three commands. Replace the two zero weights above with one option from the table. Keep the session split, candidate set, initialization seed and decoder settings fixed.

| Change to `fit` | Question |
| --- | --- |
| `--raw` | How much do shared lower-order paths affect alignment? |
| `--order 1` | How much signal comes from direct neighbors alone? |
| `--attr-weight 0` | How well does interaction supervision work alone? |
| `--cf-weight 0` | How well does metadata supervision work alone? |
| `--epsilon 0` | What changes when every nonzero deviation contributes? |

For a larger catalog, the paper's Amazon-M2 dimensions can be requested with `--levels 3 --capacity 120 --batch-size 512`. Set `--pair-limit 130816` to include every pair in a full batch of 512. These settings require at least 120 products and can be slow with exact walk counting. Start with a small subset, monitor memory and use validation queries for configuration selection. Report repeated seeds and a final held-out test separately. Matching these dimensions alone leaves differences in the input features, graph population and downstream model.

## Reading the metrics

- `fit` reports the first and last epochs plus final catalog diagnostics. Turning off a graph weight removes its gradient contribution. Both graph losses are still measured.
- Utilization is the occupied fraction of each codebook. Entropy uses the observed token frequencies in bits. Collision rate is `1 - distinct_sids / items`.
- `prefix_sharing` gives the fraction of pairs sharing the first one through `L` tokens among pairs with the same observed `--prefix-field` value (default `brand`).
- `spearman` compares codebook cosine with the weighted graph sum using midranks for ties. `equal_weight_spearman` keeps the graph weights at 0.5 for diagnostics, useful when training weights are zero. The graphs still reflect `--order` and `--raw`. Use the same graph definition to compare correlations. Undefined correlations or prefix ratios are `null`.
- `evaluate` uses one target per request. Recall is the hit fraction. NDCG averages `1/log2(rank + 1)` for hits with one-based ranks and zero for misses. Repeats stay eligible. Coverage divides the number of unique recommended products across all top tens by catalog size. Popular and tail coverage restrict that calculation to the top and bottom fifths by training frequency, rounded down to at least one item, with ties ordered by key.

## Validation

```bash
ruff check src tests examples
ruff format --check src tests examples
python -m pytest -q
python -m build
```

[Tests](../tests) compare raw and pure walk overlap to dense calculations across four hops and 168 item pairs from eight random graphs. They also check residual assignments, gradient flow, chronology, checkpoint consistency, padding, beam scores, colliding SIDs, empty histories and the adapter with synthetic CSV rows. The [export check](data.md) compares SIDs from separate processes. The full Amazon-M2 dataset and the industrial benchmark were outside these runs.
