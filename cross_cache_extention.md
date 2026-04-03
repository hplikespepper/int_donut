# Cross-Cache 扩展与 1 Epoch 实验计划

## Summary
本轮只做 `1 epoch` 短训筛选，不设计完整训练阶段。目标是：

- 在保持 `cross_cache` 立意不变的前提下，扩展 `A1/B2/C1/C2/D1/D2/D3`
- 用一套去重后的唯一实验池覆盖四个逻辑分组：
  - 基线与单模块组
  - 几何优先组
  - 概率优先组
  - 平衡型主力组
- 通过统一脚本完成训练、评估、去重汇总与分组视图生成

## Implementation Changes

### 1. 模型与参数接口
在 [`DONUT/predictors/donut.py`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/predictors/donut.py) 为 `cross_cache` 增加以下配置，默认全关时保持当前行为不变：

- `--cross_cache_summary_cache {none,mean_mode}`，默认 `none`
- `--cross_cache_reader {single,dual}`，默认 `single`
- `--cross_cache_residual {base,conf_gate,split_heads}`，默认 `base`
- `--cross_cache_scoring {base,prior_delta,quality}`，默认 `base`
- `--cross_cache_soft_target {none,nll,fde}`，默认 `none`
- `--cross_cache_soft_target_tau FLOAT`，默认 `1.0`

固定映射：
- `A0 = summary_cache=none`
- `A1 = summary_cache=mean_mode`
- `B0 = reader=single`
- `B2 = reader=dual`
- `C0 = residual=base`
- `C1 = residual=conf_gate`
- `C2 = residual=split_heads`
- `D0 = scoring=base`
- `D1 = scoring=prior_delta`
- `D2 = scoring=quality`
- `D3 = soft_target=nll`

代码内强制校验：
- `reader=dual` 必须配合 `summary_cache != none`
- `soft_target != none` 必须配合 `scoring in {prior_delta, quality}`

### 2. Cache 与 Reader
在当前 proposer fine token cache 基础上新增 `A1` coarse summary cache，且只来源于 proposer cache：

- `summary_hidden`: 时间维 masked mean
- `summary_pos`: `tok_pos` 的 masked mean
- `summary_head`: circular mean
- `summary_mask`: 单 token 有效 mask

在 `Donut.forward()` 中统一维护 fine cache 与 summary cache；每个 rollout step append proposer cache 后同步刷新 summary cache。

在 [`DONUT/modules/cross_attention_refiner.py`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/modules/cross_attention_refiner.py) 扩展 reader：

- `single`: 保持当前 fine cache 单路 cross-attn
- `dual`: query 分别读取 fine cache 与 summary cache，再用 learned gate 融合，之后进入 mode attention

融合固定为：
- `gate = sigmoid(MLP([q_fine, q_coarse]))`
- `q = gate * q_fine + (1 - gate) * q_coarse`

### 3. Residual 与 Scoring
`C1: conf_gate`
- proposer 输出供 refiner 使用的 uncertainty/prob feature
- 用 proposer 的 `scale/conc/prob` 特征生成 residual gate
- gate 只作用于 `pos/head` 残差幅度

`C2: split_heads`
- refiner 输出拆成两条 head：
  - geometry head: `pos/head`
  - uncertainty head: `scale/conc/prob`

`D1: prior_delta`
- proposer 输出 `pi_prop`
- refiner 输出 `delta_pi`
- 最终 `pi = pi_prop.detach() + delta_pi`

`D2: quality`
- 对 rollout 全部 step 的 refined scoring feature 做 pooled summary
- 用 pooled feature 输出 logits，而不是只看最后一步 `xs['prob']`

`D3: soft target`
- 保留现有 `cls_loss`
- 额外加入 soft ranking loss
- 默认首轮实验固定使用 `softmax(-nll / tau)`，不启用 `fde` 版本

## Experiment Plan

### 1. 逻辑分组
**基线与单模块组**
- `cc_base = A0-B0-C0-D0`
- `cc_a1b2 = A1-B2-C0-D0`
- `cc_c1 = A0-B0-C1-D0`
- `cc_c2 = A0-B0-C2-D0`
- `cc_d1 = A0-B0-C0-D1`
- `cc_d2 = A0-B0-C0-D2`
- `cc_d1d3 = A0-B0-C0-D1+D3`
- `cc_d2d3 = A0-B0-C0-D2+D3`

**几何优先组**
- `cc_c1`
- `cc_c2`
- `cc_a1b2c1 = A1-B2-C1-D0`
- `cc_a1b2c2 = A1-B2-C2-D0`

**概率优先组**
- `cc_d1`
- `cc_d2`
- `cc_d1d3`
- `cc_d2d3`
- `cc_c2d1 = A0-B0-C2-D1`
- `cc_c2d2 = A0-B0-C2-D2`

**平衡型主力组**
- `cc_c1d1 = A0-B0-C1-D1`
- `cc_c1d1d3 = A0-B0-C1-D1+D3`
- `cc_a1b2c1d1 = A1-B2-C1-D1`
- `cc_a1b2c1d1d3 = A1-B2-C1-D1+D3`
- `cc_a1b2c2d2 = A1-B2-C2-D2`

### 2. 去重后的唯一实验池
实际只跑以下 17 个唯一实验，各组共享这些结果，不重复执行：

- `cc_base`
- `cc_a1b2`
- `cc_c1`
- `cc_c2`
- `cc_d1`
- `cc_d2`
- `cc_d1d3`
- `cc_d2d3`
- `cc_a1b2c1`
- `cc_a1b2c2`
- `cc_c2d1`
- `cc_c2d2`
- `cc_c1d1`
- `cc_c1d1d3`
- `cc_a1b2c1d1`
- `cc_a1b2c1d1d3`
- `cc_a1b2c2d2`

### 3. 实验脚本
重构 [`DONUT/exp_refiner.sh`](/mnt/beegfs/home/phuang2023/code/argo2/DONUT/exp_refiner.sh)，但只保留短训流程。

脚本固定行为：
- `MAX_EPOCHS=1`
- 通过唯一实验注册表维护实验名到 CLI 参数映射
- 四个逻辑分组单独定义，但实际执行先做实验名去重
- 支持：
  - `--groups baseline,geometry,probability,balanced|all`
  - `--seeds 0,42`
  - `--force_rerun 0|1`
- 结果统一写到：
  - `results/refiner_ablation/screen/...`

脚本输出：
- `manifest.csv`
- `summary.csv`
- `summary_mean.csv`
- `group_summary.csv`

其中：
- `manifest.csv` 记录实验名、A/B/C/D 组合、group、CLI args
- `group_summary.csv` 基于去重结果生成四个逻辑分组视图，不重复训练

## Test Plan
- `A0-B0-C0-D0` 与当前 `cross_cache` 的 1 epoch 行为一致
- `A1` 下 summary cache 在 history 和 rollout 后 shape 正确
- `B2` 在 `A0` 下被显式拒绝
- `C1` gate 只作用于 `pos/head` residual，数值有限
- `C2` 下 geometry/uncertainty 两分支前向、反向正常
- `D1` 使用 `pi_prop.detach() + delta_pi`
- `D2` 的 logits 来自跨 step pooled feature
- `D3` 使用 NLL-based soft target，单独记录 loss
- 脚本按组选择时能正确去重，17 个唯一实验最多各跑一次

## Assumptions
- 本轮只做 1 epoch 短训，不规划 full-train 脚本
- `D3` 首轮固定为 `nll` soft target，不纳入 `fde` 版本
- `A1` 的 summary cache 采用 masked mean hidden / masked mean pos / circular mean head
- `D1` 中 proposer prior 固定 `detach`
- 已有历史 `full` / `cross_cache` 结果可直接用于对比，无需纳入本轮重复训练
