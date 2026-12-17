# From graph walks to next-item scores

[TopoSID, version 2](https://arxiv.org/html/2612.20909v2) supplies the equation numbers below. The tokenizer uses graphs during training. The frozen catalog then connects it to the project’s next-item model.

## 1. Residual quantization

In [RQVAE](../src/toposid/quantizer.py), equations 1–7 operate on a batch of `B` item vectors of width `F`. The encoder uses a 64-unit hidden layer with GELU and produces `z` of shape `[B,D]`. The example sets `D=16`. Starting at `r₀=z`, each of `L=3` codebooks chooses its nearest entry from `V=4` candidates.

```text
c_l = argmin_v ||r_(l-1) - E_l[v]||²
e_l = E_l[c_l]
r_l = r_(l-1) - e_l
```

For initialization, each level uses farthest-first seeds followed by five Lloyd updates on the current residuals. The selected indices form `[B,L]` integer SIDs. The selected vectors stack to `[B,L,D]`.

The decoder reconstructs the input from the **sum** of the selected vectors. The straight-through expression `z + stop_gradient(sum(e_l) - z)` routes reconstruction gradients to the encoder. The reconstruction loss averages squared Euclidean error over items. At each level the commitment term adds both squared distances, one with the residual detached and one with the selected vector detached. Sum over levels and average over items.

## 2. Graph targets

[WalkGraph](../src/toposid/graph.py) implements equations 8–12 and 28–30. One undirected bipartite graph links products to training sessions. A second links products to typed attribute values. Every edge is binary.

For each product, count all length-`k` walks by endpoint. Backtracking is allowed. If three walks reach the same endpoint, its count is three. For two count vectors `a` and `b`, the overlap is

```text
overlap(a,b) = sum_v a[v] b[v] / (sum_v a[v] × sum_v b[v])
```

Return zero if either side is empty. The ratio gives the probability that two independently sampled walks, each drawn uniformly from its starting item's walks, end at the same vertex.

**Raw overlap** uses every walk. **Pure-order overlap** at order one equals raw overlap. At each higher order, take the two raw count vectors from the preceding hop, remove shared copies by positive subtraction in each direction, then expand each remainder one edge. Compare these expansions. To advance the raw counts, add the expansion of the shared copies back to both sides. This preserves the raw counts required for the next subtraction.

### Two hops by hand

Consider three products and two sessions.

```text
A → u
B → v
C → u, v
```

A and B have no common one-hop endpoint. At two hops A reaches A and C, while B reaches B and C. Only C matches, so both raw and pure overlaps equal `1/(2×2) = 0.25`. If A and B have only the same neighbor u, the one-hop overlap is 1. Their one-hop remainders are both empty, making the pure two-hop score zero even though the raw two-hop score is positive. [Graph tests](../tests/test_graph.py) check these cases and compare the counter algorithm with dense matrix products.

The score on each graph is the intercept plus a weighted sum of overlaps. Defaults use the Amazon-M2 coefficients in Appendix E.

| Graph | Intercept | Hop 1 | Hop 2 | Hop 3 | Hop 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interaction | 0.1 | 0.1 | 0.4 | 0.1 | 0.4 |
| Attribute | 0.1 | 0.5 | 0.2 | 0.1 | 0.2 |

`--order` truncates the sum without rescaling. Scores retain the intercept even for isolated items. There is no clipping. Each graph caches up to 8,192 recent unordered pair profiles. Exact expansion can become expensive for high-degree vertices, especially attributes shared by most of the catalog.

## 3. Aligning codebooks

Equations 13–16 use the **concatenation** of selected vectors, shape `[B,L×D]`, to compute pairwise cosines `s`. For each graph with pair target `g`, penalize deviations outside the tolerance band.

```text
align(s,g) = mean_pairs(max(0, |s - g| - epsilon)²)
loss = reconstruction + gamma × commitment
     + cf_weight × align(s,g_cf) + attr_weight × align(s,g_attr)
```

The pair terms update selected codebook entries. Nearest-index lookup is discrete. With no eligible pair, alignment contributes zero. The default tolerance is 0.0001, commitment weight is 0.25 and both graph weights are 0.5.

[Training](../src/toposid/training.py) shuffles sessions each epoch, emits each product at its first occurrence and appends remaining catalog items in shuffled order. Contiguous batches preserve some session locality. All distinct unordered within-batch pairs are eligible. Larger sets are sampled uniformly without replacement up to `--pair-limit` (256). The default batch of eight uses all 28 pairs when full. Adam runs for 12 epochs with learning rate 0.001.

## 4. Decoding product paths

The [downstream model](../src/toposid/retrieval.py) is a compact GRU chosen for CPU evaluation. Frozen codes of shape `[B,T,L]` become a chronological stream of `T×L` tokens with separate embeddings and prediction heads per level. Teacher forcing shifts the input by one token and inserts a learned start vector. Output logits have shape `[B,T,L,V]`. Token cross-entropy includes the first item and ignores right-padded labels of −1. The default GRU width is 48. Adam runs for ten epochs at 0.003 with batch size 32.

At inference, each head scores its full vocabulary using log-softmax. The beam keeps at most 32 legal prefixes in a trie built from the catalog. Invalid children are discarded after normalization. Narrow beams can drop the best path. For a path shared by several products, the model splits its probability using add-one-smoothed training frequencies.

```text
score(i) = path_logp(sid_i) + log((count_i + 1) / sum_{j in bucket(i)}(count_j + 1))
```

`--exclude-seen` filters prior products and prunes exhausted branches. The denominator still includes the whole bucket. Final ties break by product key. This collision rule and the GRU are project choices. The paper's [REG4Rec](https://arxiv.org/abs/2508.15308) evaluation requires a different downstream training setup.
