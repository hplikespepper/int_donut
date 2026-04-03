**结论**(gpt)

两个方向都可行，而且都不是“拍脑袋式改动”，都能直接从当前 DONUT 的结构出发做成有约束的工程方案。

1. “先生成场景意图，再指导 6 个 mode”是可行的，而且比现在“复制 6 份后只靠 `ModeAttention` 自己分化”更符合多模态任务本质。
2. “做更小的 refiner”也可行，并且从你现有消融看，这件事的优先级其实比意图建模更高，因为它直接针对当前最明确的瓶颈: 参数过大、训练慢、refiner 收益有限。

---

**问题 1**

当前 6 个 mode 的来源，确实非常“弱条件化”。

在 [`DONUT/predictors/donut.py:230`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L230 ) 到 [`DONUT/predictors/donut.py:233`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L233 )，历史编码结束后，模型是这样做多模态的：

- `x_pos` 直接 `repeat_interleave(self.num_modes, 1)`
- `x_head` 直接 `repeat_interleave(self.num_modes, 1)`
- `x_mask` 直接 `repeat_interleave(self.num_modes, 1)`

也就是说，6 个 mode 在进入预测阶段之前，除了“mode 这个索引身份”外，没有任何显式差异。后续 mode 间差异主要依赖 [`ModeAttention`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/layers/donut_attentions.py ) 里的 `mode_emb` 和 mode 间自注意力慢慢长出来，而不是由场景先验直接拉开。对应代码在 [`DONUT/layers/donut_attentions.py:254`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/layers/donut_attentions.py#L254 ) 之后。

这就带来一个结构性问题：

- 当前 mode 是“先复制，再竞争”
- 而不是“先分工，再生成”

对轨迹预测来说，后者通常更合理。因为多模态差异本来就来自场景层面的潜在意图分叉，比如直行、左转、右转、减速等待、并线、绕障，而不是 6 个完全相同的初始解自己碰撞出分工。

**可行性判断**

可行，而且理论上是正向的。

原因有三点：

1. 当前架构已经有“mode 作为显式维度”的组织方式，插入意图条件不需要推翻整体框架。
2. 当前分类头 `pi` 本质上已经在学“哪个 mode 更可信”，所以引入意图分配后，`pi` 的职责会更清晰，而不是更混乱。
3. `best_mode` 当前是按 proposer 主预测与 GT 的 L2 平均误差选出来的，见 [`DONUT/predictors/donut.py:370`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L370 ) 到 [`DONUT/predictors/donut.py:373`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L373 )。这意味着只要意图条件能让 proposer 更早地产生分化，训练信号会更容易落到“正确 mode”上。

**但有一个关键前提**

你这里说的“意图”，最好不要一开始就定义成需要人工标注的语义标签，比如“左转/右转/直行”。那样工程成本高，而且标签边界未必稳定。

更稳妥的是先做“潜在意图 token / intent prototype”：

- 它不要求额外标注
- 由场景上下文自动生成
- 再用它去条件化每个 mode

**推荐方案**

我建议分三层递进，不要一步上 hardest 版本。

**方案 A: 最稳的版本，场景条件化 mode 初始化**

核心做法：

- 在历史编码后，不是直接把最后一个 token 复制 6 份。
- 先生成 `K=num_modes` 个 intent embedding。
- 每个 mode 初始状态 = 共享历史状态 + 对应 intent embedding。

形式上类似：

- `h_shared`: 单模态历史摘要
- `z_k = IntentGenerator(scene_context, agent_hist, map_context)[k]`
- `h_k^0 = h_shared + z_k`

然后再进入 proposer 的 autoregressive rollout。

这里的 `scene_context` 可以来自：

- agent 历史 token 聚合
- map encoder 输出的局部 lane / polygon 特征
- 当前 agent 周围 social pooling

这类改造对现有框架侵入很小。你甚至不一定要改 `DonutLayer` 内部，只要在 [`DONUT/predictors/donut.py:230`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L230 ) 之前，把 `repeat_interleave` 换成“复制 + intent 偏置注入”即可。

优点：

- 改动最小
- 最容易验证“intent 是否真的帮助 mode 更快分化”
- 不依赖人工意图标签

风险：

- 如果没有额外约束，6 个 intent 可能塌缩得很像

所以需要配一个轻量的多样性约束，比如：

- intent embedding 之间的余弦去相关
- 或 mode proposal final point 的 separation regularization
- 或 soft assignment entropy / balance regularization

**方案 B: lane-aware intent，更贴近驾驶语义**

如果你想让“意图”更接近真实驾驶决策，可以把 intent 建在候选 lane / path 上，而不是抽象 embedding 上。

思路：

- 从 map encoder 附近候选 lane 中选 top-K lane anchors
- 每个 anchor 形成一个 mode intent
- mode 在生成时条件化对应 lane anchor 特征

这更像“scene-conditioned motion anchors”。

优点：

- 解释性强
- 对岔路口、左右转、多出口场景更自然
- 很可能比纯 learnable intent 更稳定

缺点：

- 工程复杂度高于方案 A
- 依赖 map encoder 输出里是否方便抽取 agent 局部相关 lane 候选

如果你的数据是 Argoverse2，这条路其实很有价值，因为地图先验足够强。

**方案 C: 用 proposer 先出粗意图，再分化 mode**

这是更贴近两阶段预测的做法：

- 先用一个极轻量 intent head 预测若干 coarse endpoint / coarse direction / lane choice
- 再把这些 coarse intent 作为 6 个 mode 的条件

例如每个 mode 先预测：

- endpoint anchor
- final heading anchor
- speed profile scalar

再进入完整 rollout。

这个方案的好处是 mode 分工更明确，但训练上会比 A 稍复杂。

**我对问题 1 的总体判断**

可行，且值得做。

更扎实的收益应该是：

- mode 更早分化
- 减少 mode collapse
- 让 proposer 的 best_mode 选择更稳定
- 提高同样 mode 数下的有效覆盖率

也就是说，真正值得追的是“mode 利用率和分工质量提升”，不只是收敛速度。

---

**问题 2**

这个方向不只是可行，而且从你给的证据看，已经非常值得优先做。

当前 proposer 和 refiner 完全对称，见 [`DONUT/predictors/donut.py:118`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L118 ) 到 [`DONUT/predictors/donut.py:142`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L142 )。两者都实例化了同样规模的 [`DonutLayer`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules/donut_layer.py )，只是开关不同：

- proposer: `refine=False`, `has_feature_output=self.refine`
- refiner: `refine=True`, `has_feature_input=True`

而 [`DonutLayer`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules/donut_layer.py#L42 ) 里 attention stack 是按 `order × repetitions` 完整复制的，因此 refiner 的主体成本几乎等于 proposer。

结合你的 `analysis.md`，结论已经很明确：

- refiner 有用，但收益依赖 overpredict
- 收益稳定但幅度不大
- 参数和训练成本过高
- 从职责看，refiner 是 residual correction，不需要和 proposer 等规模

**可行性判断**

完全可行，而且有明确的结构依据。

因为 refiner 当前拿到的输入已经比 proposer 更“容易”：

- proposer 已经给了一个 proposal
- refiner 还拿到了 proposer 的 feature input，见 [`DONUT/predictors/donut.py:226`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L226 ) 和 [`DONUT/predictors/donut.py:269`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py#L269 )
- refiner 输出是对 proposal 的残差修正，见 [`DONUT/modules/donut_layer.py:162`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules/donut_layer.py#L162 ) 到 [`DONUT/modules/donut_layer.py:167`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules/donut_layer.py#L167 )

这说明 refiner 不是从零建模未来，而是在已有假设附近做局部修正。这样的任务天然适合更小模型。

**推荐方案**

优先级我建议这样排。

**方案 2A: 保留 hidden_dim，不对称缩短 refiner attention depth**

这是最稳的第一步。

做法：

- proposer 保持原设置
- refiner 单独设置更小的 `dec_attn_repetitions`
- refiner 单独设置更短的 `dec_attn_order`

例如：

- proposer: `order='trsm', repetitions=2`
- refiner: `order='tsm'` 或 `order='tm'`, `repetitions=1`

为什么这是第一优先级：

1. 不需要处理 hidden dim 不一致的接口问题
2. 不破坏 proposer -> refiner 的 `feature_input` 直连
3. 参数和算力都会立刻下降
4. 实现改动最小，实验解释最干净

从职责上看也合理：

- refiner 不一定需要再做完整 road/social reasoning
- proposer 已经做过重型全局交互
- refiner 更需要 temporal consistency 和少量 mode disambiguation

如果只能先试一个，我建议先试：

- refiner `repetitions: 2 -> 1`
- refiner `order: trsm -> tsm`

因为 road attention 很可能是 proposer 阶段更关键，而不是 refinement 阶段最关键。

**方案 2B: 轻 hidden refiner，加一层 adapter**

如果你想进一步砍参数，真正有效的是给 refiner 单独更小 hidden_dim。

但这不能直接改，因为当前 `feature_input` 来自 proposer 的 `xs['feats']`，两边默认同维度，见 [`DONUT/layers/tokenizers.py:31`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/layers/tokenizers.py#L31 ) 到 [`DONUT/layers/tokenizers.py:35`]( /mnt/beegfs/home/phuang2023/code/argo2/DONUT/layers/tokenizers.py#L35 )。

所以要这样做：

- proposer hidden_dim 维持原值
- refiner hidden_dim 改小，例如 `H -> H/2`
- 增加 `feature_adapter: Linear(H, H_ref)`
- 如果需要，也给 map feature 加 adapter: `pl_adapter: Linear(H, H_ref)`

这样 refiner 就能在更小特征空间里工作。

这是很值得做的版本，因为 attention 和 FFN 的参数都强依赖 hidden_dim，降维会比只减层数更明显地减小参数和训练耗时。

但风险比 2A 大一点：

- 若压得太狠，refiner 可能失去足够表达力
- 需要更 careful 地处理 proposer/refiner 之间的接口

建议不要一开始就从 `H -> H/4`，先试 `H -> 0.5H`。

**方案 2C: 极简 residual refiner，去掉大部分交互，仅保留 token MLP**

这是最激进但可能性很高的方向。

既然 refiner 做的是局部修正，可以直接把它做成：

- 输入 proposer 的 predicted token + proposer feature
- 用一个小 MLP / 小型 temporal block
- 输出 residual delta pos/head/uncertainty

也就是把 refiner 从“第二个 decoder”改成“residual correction head”。

这种设计在逻辑上其实最符合你消融给出的结论：refiner 有价值，但不值得复制整套重型交互。

我认为它有潜力，但不建议作为第一版。因为一旦效果下降，你很难区分是“refine 不重要”还是“删得太狠”。

**方案 2D: proposer/refiner 部分共享权重**

比如共享：

- tokenizer
- 部分 temporal attention
- 或 detokenizer 前的 joint MLP

这能减参数，但不一定减训练时间太多，因为前向仍要跑两次。对你当前“训练慢”的核心问题，性价比不如 2A/2B。

所以我不把它列为首选。

---

**两个问题之间的关系**

这两个方向其实是互补的，不冲突。

更准确地说：

- 问题 1 改的是 proposer 的 mode 生成质量
- 问题 2 改的是 refiner 的效率和职责匹配

而你自己的消融已经说明，refiner 的收益依赖 proposer 质量。`analysis.md` 里的原话就是 `refine 更像依赖高质量 proposal 的条件性增强项`。这点判断是对的。

所以从研究逻辑上，最佳组合其实可能是：

- proposer 通过 intent-guided mode initialization 变得更会“提方案”
- refiner 变得更小，只负责“修方案”

这是比当前“两个同规模 decoder，一个负责提案，一个负责修正”更合理的职责划分。

---

**建议的实验路线**

如果你要控制试验成本，我建议按这个顺序走：

1. 先做小 refiner
2. 再做 intent-guided mode initialization
3. 最后看两者叠加

具体优先级：

1. `refiner repetitions 2 -> 1`
2. `refiner order trsm -> tsm / tm`
3. `refiner hidden_dim -> 0.5x`，加 adapter
4. `intent embedding` 替代纯复制 mode 初始化
5. 给 intent 加 diversity regularization
6. 如果有效，再尝试 lane-aware intent

原因很直接：

- refiner 轻量化是低风险高确定性收益
- intent 建模潜在收益更大，但变量更多、验证周期更长

---

**我认为最可行的一版落地方案**

如果你要一个我最推荐的具体组合，我会选：

- proposer 保持不变
- refiner 改成 `repetitions=1, order='tsm'`
- 如果这版精度掉得不明显，再把 refiner hidden_dim 减半并加 adapter
- 同时在 proposer 的 mode 初始化处加入 `intent generator`
- intent 先不用人工语义标签，只做 6 个 learnable scene-conditioned intent token
- 加一个弱 diversity loss，避免 6 个 intent 塌缩

这是最像“工程上能跑、研究上能讲、结果上有希望”的路线。

如果你愿意，我下一步可以直接帮你把这两件事整理成一份更正式的改进设计文档，或者直接开始改代码，先落地一个“轻量 refiner + intent-conditioned mode init”的最小可运行版本。