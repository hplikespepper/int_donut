# DONUT 轻量化 Refiner 方案分析（claude）

基于 [analysis.md](analysis.md) 的消融结论：refiner 有效但收益有限（+82.4% 参数换来 b-minFDE 改善仅 0.031），当前"与 proposer 等规模"的设计缺乏必要性。本文档从架构层面分析可行的轻量化方案。

---

## 1. 当前架构参数拆解

以 `hidden_dim=128, order='trsm', repetitions=2` 为基准，refiner 内部参数分布如下：

| 子模块 | 参数量 | 占比 |
| --- | ---: | ---: |
| Attention stack (trsm × 2 = 8 layers) | ~3.26M | 81.5% |
| Tokenizer (含 feature_mlp) | ~0.60M | 15.0% |
| Detokenizer | ~0.15M | 3.5% |
| **总计** | **~4.01M** | **100%** |

单个 attention 子模块的参数量（含对应 FourierEmbedding）：

| Attention 类型 | 参数量 |
| --- | ---: |
| TemporalAttention | ~432K |
| RoadAttention | ~398K |
| SocialAttention | ~398K |
| ModeAttention | ~402K |
| **单次 repetition (trsm)** | **~1.63M** |

关键观察：**attention stack 占 refiner 参数的 81.5%**，这是轻量化的主要靶点。

---

## 2. Refiner 的功能本质

从代码看，refiner 做的事情非常具体：

1. **输入**：proposer 的预测轨迹（detached）+ proposer 的中间特征 `feats`
2. **处理**：通过完整 attention stack 重新编码
3. **输出**：在 proposer 预测基础上叠加残差修正 `xs['pos'] += prop_pos.detach()`
4. **职责边界**：不负责 mode exploration（best_mode 由 proposer 决定），只做沿既定 mode 的微调

这意味着 refiner 的信息增益来源有限：
- 它看到的输入（proposer 预测 + 历史 + 地图）和 proposer 高度重叠
- 唯一新增信息是 proposer 的**预测轨迹本身**作为"一轮 proposal"
- 其核心价值是"看到初步预测后做二次纠错"，而非"从头重建理解"

因此，refiner **不需要重新构建完整的场景理解**，它只需要在 proposer 已建立的表征上做局部修正。

---

## 3. 轻量化方案

### 方案 A：减少 repetitions（最保守）

**改动**：refiner 的 `dec_attn_repetitions` 从 2 降为 1。

| | 原版 refiner | 方案 A |
| --- | ---: | ---: |
| Attention layers | 8 (trsm×2) | 4 (trsm×1) |
| Attention 参数 | 3.26M | 1.63M |
| 总参数 | 4.01M | 2.38M |
| 相对原 refiner 节省 | — | **40.6%** |
| 模型总参数 | 8.83M | 7.20M |

**优点**：
- 改动量最小，只需在 refiner 实例化时传 `repetitions=1`
- 注意力类型不变，保留所有交互建模能力（temporal/road/social/mode）
- 最容易对比验证

**风险**：
- 节省幅度中等，不够激进
- 1 次 repetition 可能不足以让 road/social 的信息充分传播到 mode 修正中

**实现**：在 `Donut.__init__` 中为 refiner 单独传参：

```python
# 新增参数
parser.add_argument('--ref_attn_repetitions', type=int, default=1)

# 实例化
self.refiner = DonutLayer(
    ...
    repetitions=ref_attn_repetitions,  # 独立于 proposer
    ...
)
```

---

### 方案 B：精简 attention order（中等激进）

**核心判断**：proposer 已经做了完整的 road/social 交互，refiner 不需要重新建模这些关系。Refiner 只需要：
- **Temporal**：把 proposer 的逐步预测串联起来，修正时序连贯性
- **Mode**：在各 mode 间协调修正方向，避免 mode 塌缩

因此 refiner 的 attention order 可以从 `'trsm'` 简化为 `'tm'`。

| | 原版 refiner | 方案 B (tm×2) | 方案 B' (tm×1) |
| --- | ---: | ---: | ---: |
| Attention layers | 8 | 4 | 2 |
| Attention 参数 | 3.26M | 1.67M | 0.83M |
| 总参数 | 4.01M | 2.42M | 1.58M |
| 相对原 refiner 节省 | — | **39.7%** | **60.6%** |
| 模型总参数 | 8.83M | 7.24M | 6.40M |

**优点**：
- 直接剥离 refiner 不需要的 road/social attention，逻辑清晰
- 节省幅度大于方案 A，尤其 `tm×1` 版本
- 减少 road/social 的 edge construction 开销，推理也更快

**风险**：
- 如果 proposer 的场景编码不够完善，refiner 丢掉 road/social 可能导致修正盲目
- 需要验证 `feats`（proposer 传给 refiner 的特征）是否已充分编码了 road/social 信息

**实现**：

```python
parser.add_argument('--ref_attn_order', type=str, default='tm')
parser.add_argument('--ref_attn_repetitions', type=int, default=1)
```

---

### 方案 C：权重共享（参数高效）

**核心思路**：proposer 和 refiner 共享 attention 层权重，只分离 tokenizer（因为输入格式不同，refiner 额外有 feature_input）和 detokenizer（输出职责不同）。

| | 原版 | 方案 C |
| --- | ---: | ---: |
| Proposer attention | 3.26M | 3.26M (共享) |
| Refiner attention | 3.26M | 0 (共享) |
| Refiner tokenizer | 0.60M | 0.60M |
| Refiner detokenizer | 0.15M | 0.15M |
| 新增参数 | 3.99M | **0.75M** |
| 模型总参数 | 8.83M | **5.59M** |

**优点**：
- 参数节省最大（refiner 新增仅 0.75M，原来是 3.99M）
- 保留了全部 attention 类型和层数的建模能力
- 类似于"同一个 encoder 跑两遍"的思路，在 NLP（ALBERT）和 CV 中有先例

**风险**：
- 共享权重意味着 attention 层需要同时适配"初始 proposal"和"残差修正"两种职责，可能互相干扰
- 梯度来自两个 loss 路径的叠加，训练动态可能不稳定
- 实现上需要小心处理 `past` cache，因为 proposer 和 refiner 的 temporal past 是分开的

**实现**：

```python
if self.refine:
    self.refiner = DonutLayer(
        ...
    )
    # 共享 attention 权重
    self.refiner.attentions = self.proposer.attentions
```

---

### 方案 D：MLP 残差修正头（最激进）

**核心思路**：完全移除 refiner 的 attention stack，替换为一个轻量 MLP，直接从 proposer 特征计算残差。

refiner 原来的数据流是：
```
proposer_feats + proposer_traj → Tokenizer → 8 × Attention → Detokenizer → residual
```

方案 D 简化为：
```
proposer_feats → MLP(3 layers) → residual_pos, residual_head, scale, conc
```

参数估算（hidden_dim=128）：

| 子模块 | 参数量 |
| --- | ---: |
| 输入 LayerNorm | 256 |
| MLP (128→256→256→128) | ~99K |
| 输出头 (pos/head/scale/conc) | ~65K |
| **总计** | **~0.17M** |

| | 原版 | 方案 D |
| --- | ---: | ---: |
| Refiner 参数 | 3.99M | ~0.17M |
| 模型总参数 | 8.83M | ~5.01M |
| 相对原 refiner 节省 | — | **95.7%** |

**优点**：
- 极致轻量，几乎不增加模型参数
- 推理速度接近无 refiner 版本
- 如果 proposer 特征已经足够好，MLP 足以学习残差模式

**风险**：
- 完全失去了结构化的空间/时序/社交交互建模
- MLP 的 capacity 可能不足以处理不同场景下的多样修正需求
- 需要验证 proposer 的 `feats` 是否真的包含了足够的空间结构信息

**补充设计**：可以给 MLP head 额外拼接 proposer 的预测轨迹统计量（终点坐标、速度变化、转弯角度等），作为 explicit condition：

```python
class MLPRefiner(nn.Module):
    def __init__(self, hidden_dim, t_per_tok, over_predict):
        super().__init__()
        feat_len = (1 + over_predict) * t_per_tok
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.pos_head = nn.Linear(hidden_dim, 2 * feat_len)
        self.head_head = nn.Linear(hidden_dim, feat_len)
        self.scale_head = nn.Linear(hidden_dim, 2 * feat_len)
        self.conc_head = nn.Linear(hidden_dim, feat_len)
        self.prob_head = nn.Linear(hidden_dim, hidden_dim)
```

---

### 方案 E：单层交叉注意力修正（平衡方案）

**核心思路**：refiner 不做完整的自注意力栈，而是用 1-2 个 cross-attention 层从 proposer 的 temporal cache 中提取修正信号。

数据流：
```
refiner_query (from proposer features) 
    → CrossAttention(Q=refiner_query, KV=proposer_temporal_cache)
    → Detokenizer → residual
```

参数估算：

| 子模块 | 参数量 |
| --- | ---: |
| Tokenizer (含 feature_mlp) | ~0.60M |
| 1 × CrossAttention + FourierEmb | ~0.43M |
| Detokenizer | ~0.15M |
| **总计** | **~1.18M** |

| | 原版 | 方案 E |
| --- | ---: | ---: |
| Refiner 参数 | 3.99M | ~1.18M |
| 模型总参数 | 8.83M | ~6.02M |
| 相对原 refiner 节省 | — | **70.4%** |

**优点**：
- 保留了 attention 机制的结构化建模能力
- 通过 cross-attention 直接复用 proposer 已有的 temporal encoding，无需重建
- 参数节省显著，同时保留了一定的 capacity

**风险**：
- 需要修改 DonutLayer 的 forward 逻辑来支持 cross-attention only 模式
- 实现复杂度高于方案 A/B

**实现思路**：可以复用现有 `TemporalAttention` 的 bipartite 路径（已支持 src≠dst），让 refiner 的当前 token 作为 dst，proposer 的 temporal cache 作为 src。

---

## 4. 方案对比总结

| 方案 | Refiner 参数 | 总参数 | 节省率 | 实现复杂度 | 风险 |
| --- | ---: | ---: | ---: | :---: | :---: |
| 原版 | 3.99M | 8.83M | — | — | — |
| A: rep=1 | 2.38M | 7.20M | 40% | 极低 | 低 |
| B: tm×1 | 1.58M | 6.40M | 60% | 低 | 中 |
| C: 权重共享 | 0.75M | 5.59M | 81% | 中 | 中 |
| D: MLP head | 0.17M | 5.01M | 96% | 中 | 高 |
| E: Cross-attn | 1.18M | 6.02M | 70% | 高 | 中 |

---

## 5. 推荐实验路线

优先级由高到低排序，建议逐步递进验证（后续实验以前序最优结果为 baseline）：

### 第一优先级：方案 A（rep=1）
- 改动成本最低，一行参数改动
- 作为"refiner 是否真的需要那么深"的直接检验
- 预期：如果 rep=1 的精度损失 < rep=2 带来的增量收益的一半，则证明当前设计偏重

### 第二优先级：方案 B（tm×1）
- 在 A 的基础上进一步剥离 road/social attention
- 如果 B 精度接近 A，说明 refiner 确实不需要重复场景建模
- 如果 B 精度明显下降，说明 proposer 的 `feats` 编码不够，需要改进特征传递

### 第三优先级：方案 C（权重共享）
- 如果 A 和 B 都证明 refiner 精度不敏感于 attention 配置，那么共享权重是自然的下一步
- 检验 proposer 和 refiner 是否真的需要独立权重

### 探索性实验：方案 D（MLP head）
- 作为极端对照组，检验"refiner 中 attention 的贡献"
- 如果 D 精度接近 refine=0 baseline，说明 refiner 的价值确实来自 attention
- 如果 D 精度显著优于 refine=0，说明即使 MLP 也能做有效修正，refiner 的 attention 更多是"冗余 capacity"

---

## 6. 补充考量

### 6.1 训练成本节省
Refiner 的训练开销不只是参数量，还包括：
- **Edge construction**：road/social attention 需要 `radius()` 操作，这是 GPU 密集操作
- **Memory**：attention 的 QKV 缓存和 edge 存储是显存大户
- **Autoregressive loop**：refiner 在每个 prediction step 都要完整执行一次前向

方案 B（tm×1）在这三方面都有显著节省，因为它直接去掉了 road/social 的 edge 构建。

### 6.2 与 overpredict 的交互
analysis.md 已指出 refine 的收益依赖 overpredict。轻量化后，如果 overpredict 的增益也缩小，需要考虑同步简化 overpredict（t_per_tok × 2 → t_per_tok × 1），进一步减少 detokenizer 的输出维度。

### 6.3 评估策略
- 所有方案统一使用 `overpredict=1` 为实验条件
- 主指标：b-minFDE_6（核心），minFDE_6, minADE_6, MR_6
- 辅助指标：训练 wall-clock time, 推理 latency, GPU 显存峰值
- 每组实验至少跑 2 个 seed 取均值，以区分噪声和真实差异

---

## 7. 实现状态

方案 A–D 已实现，通过 `--refine_mode` 参数选择：

| 方案 | `--refine_mode` | 额外参数 | 验证参数量 |
| --- | --- | --- | ---: |
| 原版 | `full` | — | 8.834M |
| A: rep=1 | `rep1` | — | 7.204M |
| B: tm×1 | `tm1` | — | 6.407M |
| C: 权重共享 | `shared` | — | 5.575M |
| D: MLP head | `mlp` | — | 5.007M |

所有方案已通过：实例化检查、前向+损失 smoke test、梯度流验证（含 shared 模式共享参数梯度检查）。

### 方案 E（Cross-Attention）——未实现，留作后续方向

**状态**：仅设计，暂不实施。

**实现要点备忘**：
1. 新建 `CrossAttentionRefiner` 模块，包含 Tokenizer + 1-2 个 CrossAttention + Detokenizer
2. CrossAttention 的 Q 来自 refiner 当前 token 特征，KV 来自 proposer 的 temporal cache（`proposer_past` 中的隐状态）
3. 可复用 `TemporalAttention` 的 bipartite 路径（已支持 src≠dst），将 proposer cache 作为 src nodes
4. 需要在 `Donut.forward()` 中将 `proposer_past` 传给 refiner，当前仅传了 `xs['feats']`
5. 预估参数量 ~1.18M（Tokenizer 0.60M + CrossAttn+FourierEmb 0.43M + Detokenizer 0.15M）
6. `--refine_mode cross_attn` 预留为未来选项
