# Cross-Attention Refiner 双版本计划

## Summary
在现有 `refiner` ablation 基础上新增一个专门的 `CrossAttentionRefiner`，提供两个可切换版本：

- `cross_cache`：refiner 不再单独重算 `road/social`，只用 proposer 的隐藏状态缓存做 cross-attention，再接一个轻量 mode mixing 和输出头。
- `cross_recompute`：先对 proposer 缓存做 cross-attention，再像原版 refiner 一样基于当前 proposal token 重新构建 `road/social` edge 做修正。

目标是把 refiner 从“再跑一遍缩小版 decoder”改成“用 proposer 表征做条件残差修正”，同时保留一个和原版更接近的对照版本。

## Key Changes
- 在 [`DONUT/predictors/donut.py`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py) 新增两个 `refine_mode`:
  - `cross_cache`
  - `cross_recompute`
- 新增一个独立模块，例如 [`DONUT/modules/cross_attention_refiner.py`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules) 下的 `CrossAttentionRefiner`，不改造成 `DonutLayer` 的分支模式，避免把原有 proposer/refiner 逻辑缠在一起。
- proposer 需要显式暴露一份供 refiner 使用的 cache：
  - 每个 token 的最终隐藏状态 `hidden`
  - 对应 token anchor 的 `tok_pos / tok_head / tok_mask`
  - 该 cache 覆盖 history 编码阶段和 autoregressive 预测阶段
- 在 [`DONUT/modules/donut_layer.py`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules/donut_layer.py) 中给 `DonutLayer.forward()` 增加可选输出：
  - `hidden`: 当前 step 最终 hidden state，shape `[N, M, 1, H]`
  - `token_state`: 当前 step 的 `tok_pos / tok_head / tok_mask`
  - 不改变原始输出 shape；通过可选 flag 控制是否返回这些附加项
- `CrossAttentionRefiner` 的内部结构固定为：
  - `Tokenizer` 风格 query encoder：输入当前 proposal token 的局部轨迹几何 + proposer `feats`
  - `TemporalAttention` 作为 cross-attention：`src = proposer cache`, `dst = current refiner query`
  - 1 个 `ModeAttention` 层做 mode 间协调
  - `Detokenizer` 输出 `pos/head/scale/conc/prob`
- `cross_cache` 版本：
  - 只执行 `cross-attn -> mode-attn -> detokenizer`
  - 不创建新的 road/social edges
  - 地图和社交信息完全依赖 proposer hidden cache 中已经编码的上下文
- `cross_recompute` 版本：
  - 执行 `cross-attn -> road-attn -> social-attn -> mode-attn -> detokenizer`
  - `road/social` edge 按当前 proposal token 的 `x_pos/x_head` 重新构图
  - 使用 proposer 的 map encoder 输出 `pl_x/pl_pos/pl_head/pl_batch`，与原版 refiner 保持一致
- 两个版本都保留 residual 语义：
  - `pos/head` 在 local frame 下加到 proposer proposal 上
  - `scale/conc/prob` 独立输出
- 默认实现细节固定如下：
  - hidden_dim 与 proposer 相同，不做降维
  - cross-attention 只用 1 层
  - mode attention 只用 1 层
  - `cross_recompute` 中 road/social 各 1 层，顺序为 `cross -> road -> social -> mode`
  - proposer cache 不做 `detach`，保留 refiner 到 proposer 的梯度路径；proposal 轨迹残差加法部分继续沿用当前 `detach` 语义

## Implementation Notes
- `TemporalAttention` 已支持 bipartite `src/dst` 形式，可直接复用，不需要新增底层 attention 算子；refiner 只需要构造 `edges_t = TemporalAttention.create_edges(mask_src, mask_dst)`。
- proposer cache 的来源使用“最终 hidden state”，不是复用现有 `past_temps`。原因是 `past_temps` 是每个 temporal attention 前的中间状态，不包含完整 `road/social/mode` 更新；而 cross-attention 想要复用的是 proposer 已完成场景交互后的表示。
- history 阶段：
  - proposer 编完历史 token 后，把历史 hidden/token_state 初始化进 refiner cache
  - 如果启用 refiner，在 history refine 也走对应 cross-attention 版本
- 预测阶段：
  - proposer 每出一个 step，先把 proposer 当前 hidden/token_state append 到 cache
  - refiner 再读取这份更新后的 cache 来修正当前 proposal
  - 下一 step proposer 仍沿用现有逻辑，吃 refined 后的 token 继续 rollout
- `exp_refiner.sh` 新增两个实验条目用于和 `full/rep1/shared/mlp` 对比：
  - `cross_cache`
  - `cross_recompute`

## Test Plan
- 形状测试：
  - `cross_cache` 和 `cross_recompute` 在 train/eval 下都输出与原 refiner 完全一致的 tensor shape
  - `pi`、`pred[1]['pos/head/scale/conc']` 的 shape 与现有训练/评估路径兼容
- cache 正确性测试：
  - history 编码后 cache 长度等于历史 token 数
  - 每个 `pred_step` 后 cache 长度加 1
  - cache 中 `hidden`、`tok_pos/head/mask` 的 batch/mode/step 对齐正确
- 行为差异测试：
  - `cross_cache` 前向过程中不调用 `RoadAttention.create_edges` / `SocialAttention.create_edges`
  - `cross_recompute` 会调用两者并使用当前 proposal token 构图
- 回归测试：
  - `refine_mode=full/shared/rep1/tm1/mlp` 行为不变
  - 新增模式能完成 1 个 batch 的 training step 和 validation step
- 轻量性检查：
  - 记录两种新模式的 `total_params`
  - 验证 `cross_cache < cross_recompute < rep1/full`

## Assumptions
- 不把这两个版本塞回 `DonutLayer` 的 `order` 系统里，而是单独模块实现；这样边界更清晰，也方便继续演化。
- 不做额外 adapter 降维；第一版先只验证“cross-attention 替代重复 decoder”这件事本身。
- `cross_cache` 作为主推版本，`cross_recompute` 作为与原版 refiner 更接近的对照版本。
- 默认保留 mode attention，因为它不属于地图/社交重算，且对多模态残差协调仍有价值。



###第二阶段###
# Cross-Cache Top-1 辅助监督实验计划

## Summary
在 `cross_cache` 模式下新增一个仅作用于 `pi` 的 `top1_cls_loss`，用于缓解当前“轨迹更好但概率更平”的问题。实现上保留现有 `cls_loss` 不变，再额外加入一个 top-1 交叉熵辅助项，并在实验脚本中增加两个新实验，权重分别为 `0.1` 和 `0.2`。

目标成功标准：
- 新实验相对当前 `cross_cache` 明显改善 `val_Brier`
- 同时尽量保持 `minFDE/minADE/MR` 优势不被显著破坏
- 训练/评估接口和旧模式行为保持兼容

## Key Changes
- 在 [`donut.py`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py) 新增两个模型参数：
  - `top1_cls_loss_weight: float = 0.0`
  - `top1_cls_loss_modes: str = 'cross_cache'`
- 在 `compute_loss()` 中复用现有 `best_mode`，新增：
  - `top1_cls_loss = cross_entropy(pi, best_mode)`
  - 仅当 `self.refine_mode == 'cross_cache'` 且 `top1_cls_loss_weight > 0` 时启用
  - 总损失变为：`loss = existing_losses + top1_cls_loss_weight * top1_cls_loss`
- 日志中显式记录：
  - `train_top1_cls_loss`
  - `val_top1_cls_loss`
  - 可选记录一个加权项名，如 `train_top1_cls_loss_weighted`，但默认只记录原始 loss 和总 loss 即可
- `best_mode` 定义保持和现有回归监督一致：
  - 继续使用 proposer 主预测 `pred[0]['pos'][0]` 的 L2 平均误差选择 best mode
  - 不引入新的 top-1 target 规则，避免同时改变两件事
- CLI 暴露：
  - `--top1_cls_loss_weight`
  - `--top1_cls_loss_modes`
- 仅在 `cross_cache` 上跑新实验，不改 `full/rep1/cross_recompute` 的默认行为

## Experiment Changes
- 在 [`exp_refiner.sh`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/exp_refiner.sh) 中新增两个实验条目：
  - `cross_cache_top1w01`
  - `cross_cache_top1w02`
- 每个条目都基于 `refine_mode=cross_cache`，并分别追加：
  - `--top1_cls_loss_weight 0.1`
  - `--top1_cls_loss_weight 0.2`
- 脚本的实验定义从当前两项改为只跑这两个新实验；历史 `cross_cache/cross_recompute/full/...` 保留在汇总列表中，方便统一比较
- 汇总文件中实验名直接体现权重，避免和原始 `cross_cache` 混淆

## Test Plan
- 静态与接口检查：
  - `python -m py_compile` 通过
  - 新 CLI 参数在 train/eval 入口均可被解析
- 功能检查：
  - `top1_cls_loss_weight=0` 时，`cross_cache` 行为与当前版本一致
  - `top1_cls_loss_weight>0` 且 `refine_mode='cross_cache'` 时，日志出现 `top1_cls_loss`
  - 非 `cross_cache` 模式下即使传了非零权重，也默认不启用该 loss
- 烟验：
  - 1 个 batch 的 train/val step 能前向完成，loss 有限
  - `exp_refiner.sh` 语法正确
- 结果验收：
  - 比较 `cross_cache`、`cross_cache_top1w01`、`cross_cache_top1w02`
  - 优先看 `val_Brier` 是否下降
  - 再看 `val_minFDE / val_minADE / val_MR` 是否保持在可接受范围

## Assumptions
- 两个实验权重固定为 `0.1` 和 `0.2`
- top-1 target 继续使用现有 `best_mode`，不单独改成 FDE-best 或 NLL-best
- 这次只验证“辅助监督能否改善校准”，不同时改 `prob` head 结构或 `cls_loss` 主公式
- 若 `0.2` 已明显伤害几何指标，下一轮再考虑更小权重，而不是继续加大
