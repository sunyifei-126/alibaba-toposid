# TopoSID · 用图结构训练生成式推荐的语义 ID

[English](README.md) · [数据与 Amazon-M2](docs/data.md) · [公式与实现](docs/method.md) · [实验记录](docs/experiments.md)

TopoSID 用交互历史和商品属性构建两张图，让商品的语义 ID（SID）保留商品之间的关联。这个 PyTorch 项目将两项图对齐损失加入 RQ-VAE 分词器，导出 SID 后训练自回归模型，预测下一件商品。论文见 [TopoSID: Topological Pairwise Alignment for Semantic ID in Generative Recommendation](https://arxiv.org/abs/2612.20909)。

## 项目内有什么

| 环节 | 实现 |
| --- | --- |
| 数据准备 | [按时间留出验证和测试事件](src/toposid/data.py)、目录校验、[Amazon-M2 本地转换](examples/amazon_m2.py) |
| 图相似度 | [交互图与属性图](src/toposid/graph.py)，精确统计一至四跳的游走次数，分别计算原始重合度和纯阶重合度 |
| 分词器 | [残差量化和商品对对齐损失](src/toposid/quantizer.py)、[按会话组批](src/toposid/training.py)、语义 ID 导出 |
| 下一件商品预测 | [因果 GRU 与前缀树约束的束搜索](src/toposid/retrieval.py)，支持同码商品分配和已见商品过滤 |
| 评估 | [码本利用率、熵、前缀共享率、秩相关、召回率、NDCG 和覆盖率](src/toposid/metrics.py) |

## 从输入到预测

在项目根目录使用 Python 3.11 或以上版本。人工示例包含 16 件商品和 20 段按时间排序的会话。以下命令将切分数据、语义 ID 和检查点写入 `artifacts/`。

```bash
python -m pip install -e '.[dev]'
toposid split --data examples/sessions.jsonl --out artifacts
toposid fit --catalog examples/catalog.jsonl --train artifacts/train.jsonl --tokenizer artifacts/rq.pt --sids artifacts/sids.jsonl
toposid train --train artifacts/train.jsonl --tokenizer artifacts/rq.pt --checkpoint artifacts/next.pt
toposid predict --checkpoint artifacts/next.pt --data examples/queries.jsonl --k 3 --exclude-seen
toposid evaluate --checkpoint artifacts/next.pt --data artifacts/test.jsonl
```

也可以用 Python 单独加载推荐模型。预测只需要历史商品键，推理时无需加载图或原始商品向量。

```python
from toposid.retrieval import Recommender

model = Recommender.load("artifacts/next.pt")
print(model.recommend(["tea-bag", "tea-tin"], k=3, exclude_seen=True))
```

第一条请求在[本次 CPU 验证](docs/experiments.md)中返回以下结果。命令行按请求输出 JSON，每行包含一个 `results` 数组。表中分数保留三位小数。

| id | sid | path_logp | score |
| --- | --- | ---: | ---: |
| coffee-set | [2, 1, 3] | −2.628 | −2.628 |
| tea-mug | [0, 1, 3] | −2.082 | −2.688 |
| tea-set | [0, 1, 3] | −2.082 | −2.871 |

为什么 `coffee-set` 排在第一？虽然路径 `[0, 1, 3]` 的概率更高，但 `tea-mug` 和 `tea-set` 共享这条路径。模型按平滑后的训练频次分配路径概率，最终按每件商品的对数分数 `score` 排序。

## 查看两件商品之间的关联

```bash
toposid pair --catalog examples/catalog.jsonl --train artifacts/train.jsonl --tokenizer artifacts/rq.pt tea-bag coffee-bag
```

这两件商品的包装形式相同。命令会列出两张图上各阶的原始重合度、纯阶重合度、加权总分，以及两个商品的 SID 和码本向量余弦相似度。可依次查看 `WalkGraph.profile`、`Quantized.pair_cosines` 和 `objective`。[方法文档](docs/method.md)还提供了一个可手算的二跳示例。

运行 `python -m pytest -q` 检查数值和端到端流程。[实验记录](docs/experiments.md)包含纯 RQ-VAE 对照和多种消融配置。项目使用小型 GRU 检验分词结果。论文中的 REG4Rec 下游模型、原始预训练特征和全量基准训练尚未复现。

[论文引用](CITATION.cff) · [MIT 许可](LICENSE)
