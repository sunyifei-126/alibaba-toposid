# Data and checkpoints

[Run the project](../README.md) · [Method](method.md) · [Experiments](experiments.md)

Use UTF-8 JSON Lines. Each nonempty line must be a JSON object. See [the input reader](../src/toposid/data.py) and the [synthetic examples](../examples).

## Catalog

```json
{"id":"tea-bag","vector":[1,0,0,0,0.7,0,0,0,0.3,0,0],"attributes":{"type":"tea","format":"bag","brand":"ridge"}}
```

- Assign each product a unique nonempty string `id`. Use the same keys everywhere.
- Supply finite numeric features of fixed positive width, representable in float32. Keep feature order, scaling and extraction consistent. Use at least as many products as entries per codebook.
- `attributes` is an optional map of field names to nonempty strings. Omit missing fields to avoid a shared "missing" vertex. The pair `(brand, blue)` is distinct from `(color, blue)`.
- The entire catalog participates in tokenizer fitting. Use only metadata available at prediction time. Fit any preprocessing or behavior-derived features on training data.

## Sessions and time

```json
{"items":["tea-bag","tea-tin","tea-mug","tea-set"]}
```

One row represents a session or user vertex with at least three events. Sort oldest first, resolving timestamp ties consistently before writing the file. For the row above, `toposid split` creates the following records.

| File | Record |
| --- | --- |
| `train.jsonl` | `{"items":["tea-bag","tea-tin"]}` |
| `valid.jsonl` | `{"history":["tea-bag","tea-tin"],"target":"tea-mug"}` |
| `test.jsonl` | `{"history":["tea-bag","tea-tin","tea-mug"],"target":"tea-set"}` |

The validation event becomes visible in the test query. Only training events contribute interaction edges, sequence training labels and frequency counts. Repeats count once per session in the graph and once per occurrence in the sequence model. This split operates within each row. For a global time cut, construct the three files directly with a shared cutoff.

`fit` and `train` both require the same ordered training file. The tokenizer stores a digest of indexed prefixes to check that contract. The training reader rejects evaluation rows. Passing an unsplit `items` file to both stages would still leak future information.

## Predictions and export

Pass `{"history":["tea-bag","tea-tin"]}` to `predict`. An empty array uses the learned start state. Unknown product keys raise an error. The output is a JSON object per request containing sorted `results`. Each result has a product `id`, integer `sid` array, SID log probability `path_logp` and collision-adjusted item `score`. Filtering seen items or a narrow beam may return fewer than `k` products.

The tokenizer checkpoint contains model weights, configuration, ordered keys, frozen codes and the training digest. To recompute codes from features only, run

```bash
toposid encode --catalog examples/catalog.jsonl --tokenizer artifacts/rq.pt --sids artifacts/export.jsonl
cmp artifacts/sids.jsonl artifacts/export.jsonl
```

This also works with new vectors in the same feature space. Exporting a SID leaves the serving vocabulary unchanged. To serve new items with this pipeline, rebuild the tokenizer snapshot and train a matching recommender. The second checkpoint contains the GRU, item keys, SIDs and counts. Neither checkpoint stores optimizer state.

## Amazon-M2 adapter

Read [Jin et al., Amazon-M2](https://arxiv.org/abs/2307.09688) and the [KDD Cup data instructions](https://kddcup23.github.io/#data). Obtain the training CSVs under the [challenge access and usage terms](https://www.aicrowd.com/challenges/amazon-kdd-cup-23-multilingual-recommendation-challenge). Store them locally in `data/`. The project distributes synthetic fixtures only.

```bash
python examples/amazon_m2.py data/products_train.csv data/sessions_train.csv data/m2 --locale UK --limit 24
toposid split --data data/m2/sessions.jsonl --out artifacts/m2
toposid fit --catalog data/m2/catalog.jsonl --train artifacts/m2/train.jsonl --tokenizer artifacts/m2/rq.pt --sids artifacts/m2/sids.jsonl
toposid train --train artifacts/m2/train.jsonl --tokenizer artifacts/m2/rq.pt --checkpoint artifacts/m2/next.pt
toposid evaluate --checkpoint artifacts/m2/next.pt --data artifacts/m2/test.jsonl
```

The [converter](../examples/amazon_m2.py) reads the first eligible sessions for one locale up to the limit. It parses bracketed `prev_items` such as `['a' 'b']` or `["a","b"]`, appends `next_item` and requires at least three events. It joins product rows on `locale` and `id`. The candidate set includes all product identities observed in the selected rows, including held-out identities. This transductive sample has a smaller candidate set than the full challenge.

The adapter keeps locale, brand, color, size, model, material and author when present. For nonnegative finite prices it adds `floor(log2(1 + price))` as a categorical price level. It maps title words and typed attributes to a signed 64-dimensional vector using SHA-256, then normalizes nonzero vectors to unit length. These features make a small CPU run possible. Replace them with your own precomputed vectors to study richer representations. The adapter does not train the paper's representation models or reproduce the challenge evaluation.
