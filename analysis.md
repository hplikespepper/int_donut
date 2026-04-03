# DONUT refine / overpredict 分析记录

本文档用于记录对原版 DONUT 中 `refine` 模块必要性与性价比的简要分析。核心问题是：

- `refiner` 是否需要与 `proposer` 保持同规模设置
- `refiner` 带来的额外参数是否值得

## 1. 结构与参数观察

从实现上看，`refiner` 不是轻量修正头，而是第二个完整的 `DonutLayer`。它在 proposer 输出基础上做残差式修正，并接收 proposer 特征作为输入。训练时 `best_mode` 由 proposer 输出选定，然后 proposer 和 refiner 都沿该 mode 计算回归损失。因此从职责上看：

- proposer 负责 mode exploration 和初始 proposal
- refiner 负责沿既有假设做 refinement

这意味着 `refiner` 在功能上并不天然要求与 `proposer` 等规模。

原版 DONUT 的参数统计如下：

| 组件 | 参数量 |
| --- | ---: |
| map_encoder | 0.87M |
| proposer | 3.96M |
| refiner | 3.99M |
| to_pi | 0.02M |
| total | 8.83M |

其中：

- `refiner` 单独占总参数约 45.2%
- 移除 `refiner` 后，模型约从 8.83M 降到 4.84M
- 相对无 refine 模型，`refiner` 带来约 `+82.4%` 的参数增量

更重要的是，`refiner` 的主体参数来自完整 attention stack：

- proposer attentions: 3.26M
- refiner attentions: 3.26M

这说明当前设计本质上是在 decoder 侧重复堆叠了一套重型交互建模模块。

## 2. 消融实验结果

四组消融结果如下。

### overpredict=1, refine=1

| b-minFDE_6 | minFDE_6 | minADE_6 | MR_6 |
| ---: | ---: | ---: | ---: |
| 1.807 | 1.176 | 0.722 | 0.144 |

### overpredict=1, refine=0

| b-minFDE_6 | minFDE_6 | minADE_6 | MR_6 |
| ---: | ---: | ---: | ---: |
| 1.838 | 1.193 | 0.728 | 0.146 |

### overpredict=0, refine=1

| b-minFDE_6 | minFDE_6 | minADE_6 | MR_6 |
| ---: | ---: | ---: | ---: |
| 1.835 | 1.218 | 0.751 | 0.150 |

### overpredict=0, refine=0

| b-minFDE_6 | minFDE_6 | minADE_6 | MR_6 |
| ---: | ---: | ---: | ---: |
| 1.838 | 1.198 | 0.745 | 0.145 |

## 3. 结果对比

### `overpredict=1` 时，`refine` 带来稳定收益

对比 `overpredict=1` 下的两组结果：

| 指标 | refine=1 | refine=0 | 改变量 |
| --- | ---: | ---: | ---: |
| b-minFDE_6 | 1.807 | 1.838 | -0.031 |
| minFDE_6 | 1.176 | 1.193 | -0.017 |
| minADE_6 | 0.722 | 0.728 | -0.006 |
| MR_6 | 0.144 | 0.146 | -0.002 |

结论：四项指标全部改善，说明 `refine` 在 `overpredict` 打开时是稳定有效的，但收益量级不大。

### `overpredict=0` 时，`refine` 效果不稳定

对比 `overpredict=0` 下的两组结果：

| 指标 | refine=1 | refine=0 | 改变量 |
| --- | ---: | ---: | ---: |
| b-minFDE_6 | 1.835 | 1.838 | -0.003 |
| minFDE_6 | 1.218 | 1.198 | +0.020 |
| minADE_6 | 0.751 | 0.745 | +0.006 |
| MR_6 | 0.150 | 0.145 | +0.005 |

结论：只有 b-minFDE_6 略有改善，其余三项指标都变差，说明 `refine` 的收益明显依赖 `overpredict`。

## 4. 综合判断

在最佳组合 `overpredict=1, refine=1` 下，模型得到最优结果，这说明保留 `refiner` 是有意义的。但与此同时，其收益幅度如下：

- b-minFDE_6 改善 0.031
- minFDE_6 改善 0.017
- minADE_6 改善 0.006
- MR_6 改善 0.002

相对于额外约 3.99M 参数、约 `+82.4%` 的 decoder 侧增量，这一收益更适合描述为“稳定但有限”。因此：

- `refiner` 是有效模块，但不是无条件必要模块
- `refine` 更像依赖高质量 proposal 的条件性增强项
- 当前同规模 `refiner` 偏保守、偏重，尚不足以证明是性价比最优设计
- 从职责匹配上看，`refiner` 更适合轻量化，而不是默认复制 proposer 的完整配置

## 5. 结论

基于当前代码结构和消融结果，可以得出以下结论：

1. 原版 DONUT 中的 `refiner` 是有效模块，但其收益依赖 `overpredict`。
2. 在 `overpredict=1` 时，`refine` 对四项指标都有一致改善，说明它具备实际价值。
3. 在 `overpredict=0` 时，`refine` 只带来极弱甚至负向收益，说明其能力并不独立稳健。
4. 由于 `refiner` 的参数代价极高，且职责更偏向残差修正，当前“与 proposer 等规模”的设计缺乏足够强的必要性证据。
5. 更合理的后续方向不是直接删除 `refiner`，而是尝试构造轻量化、不对称的 `refiner`。

一句话总结：`refine` 值得保留研究，但当前版本的同规模 `refiner` 大概率偏重，尚不能说明这是性价比最优设计。

## 6. 建议的后续实验

为了验证 `refiner` 是否可以轻量化，建议优先做以下消融：

1. 保留 `overpredict`，将 `refiner` 的 `dec_attn_repetitions` 从 `2` 降为 `1`
2. 保留两阶段结构，但减少 `refiner` 的 attention order 复杂度
3. 为 `refiner` 单独设置更小的 hidden dimension
4. 尝试 proposer 与 refiner 部分权重共享
5. 对比“轻量 refiner”与“移除 refiner”在精度、参数量、推理耗时上的综合收益

## 7. 当前分析的边界

本结论基于现有四组消融结果，可以支持“是否值得”和“是否必须等规模”的判断趋势，但仍有以下边界：

- 目前没有更细粒度的 refiner 轻量化实验
- 目前没有不同随机种子下的方差对照
- 目前结论更偏工程与结构解释，而非严格统计显著性结论

因此，本分析适合作为后续结构改进的依据，但不应被表述为对所有设置都成立的绝对结论。