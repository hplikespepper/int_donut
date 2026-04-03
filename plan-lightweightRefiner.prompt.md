# Plan: DONUT Lightweight Refiner

TL;DR: Implement 4 lightweight refiner variants (A/B/C/D) for DONUT, plus document scheme E (deferred). The goal is to reduce refiner parameters (currently 3.99M, 45% of total) while preserving its refinement benefit. Changes are scoped to `predictors/donut.py`, `modules/donut_layer.py`, and a new `modules/mlp_refiner.py` for scheme D. All schemes share via `--refine_mode` arg.

## Phase 1: Argument & Config Scaffolding

**Steps:**

1. In `Donut.add_model_specific_args()` at `predictors/donut.py#L540-L560`, add:
   - `--refine_mode` (str, choices=`['full','rep1','tm1','shared','mlp']`, default=`'full'`)
   - `--ref_attn_order` (str, default=`'trsm'`) — used when `refine_mode='tm1'`
   - `--ref_attn_repetitions` (int, default=`2`) — used when `refine_mode='rep1'`
   If `refine_mode` is set, auto-derive `ref_attn_order` and `ref_attn_repetitions`:
     - `'rep1'` → order=`'trsm'`, repetitions=`1`
     - `'tm1'` → order=`'tm'`, repetitions=`1`
     - `'shared'` / `'full'` → use proposer's defaults
     - `'mlp'` → N/A (different module)

2. In `Donut.__init__()` at `predictors/donut.py#L91-L98`, build a separate `refiner_level_config` dict alongside `level_config` using the new args. *Depends on step 1.*

## Phase 2: Fix DonutLayer for Partial Order Support (Blocker for B)

3. In `DonutLayer.forward()` at `modules/donut_layer.py#L106-L124`, the `edge_limit` block hardcodes `edges_t`, `edges_l`, `edges_s`, `edges_m` in a `max()` call. When order is `'tm'`, `edges_l` and `edges_s` don't exist → `NameError`. Fix: collect only the edges that were actually created into a list, then `max()` over that list. Also guard the per-edge-type limit blocks with `if 'r' in self.order` / `if 's' in self.order`. *No dependency, can parallel with step 1.*

## Phase 3: Scheme A — rep=1

4. In `Donut.__init__()` at `predictors/donut.py#L130-L142`, when `refine_mode == 'rep1'`: pass `refiner_level_config` (with `repetitions=1`) to refiner `DonutLayer` instead of `level_config`. *Depends on steps 1, 2.*

## Phase 4: Scheme B — tm×1

5. Same location as step 4. When `refine_mode == 'tm1'`: pass `refiner_level_config` (with `order='tm', repetitions=1`). No additional code changes needed beyond the edge_limit fix in step 3. *Depends on steps 1, 2, 3.*

## Phase 5: Scheme C — Weight Sharing

6. Same location as step 4. When `refine_mode == 'shared'`: after creating `self.refiner`, replace its attention module list with proposer's: `self.refiner.attentions = self.proposer.attentions`. The tokenizer and detokenizer remain independent. *Depends on steps 1, 2.*

## Phase 6: Scheme D — MLP Refiner

7. Create `modules/mlp_refiner.py` with a new `MLPRefiner(nn.Module)` class:
   - `__init__(hidden_dim, t_per_tok, over_predict)` — 3-layer MLP (128→256→256→128) + separate output heads for pos/head/scale/conc/prob
   - `forward(feature_input, proposed, tok_pos_m, tok_head_m)` — applies MLP to `feature_input`, adds residual to `proposed` in local coords, returns dict matching DonutLayer output format
   - Must handle `global_to_local` / `local_to_global` and ELU+clamp for scale/conc identically to `DonutLayer.forward()` lines 163-177

8. In `Donut.__init__()`: when `refine_mode == 'mlp'`, instantiate `MLPRefiner` as `self.refiner` instead of `DonutLayer`. *Depends on step 7.*

9. In `Donut.forward()` at `predictors/donut.py#L216-L290`, adjust the prediction loop:
   - History encoding: skip refiner history encoding when `refine_mode == 'mlp'` (no past/temporal cache needed)
   - Prediction loop: call `self.refiner(feature_input=xs['feats'], proposed=(xs['pos'], xs['head']), tok_pos_m=..., tok_head_m=...)` instead of the DonutLayer call
   - The rest (pred accumulation, `to_pi`, loss) stays the same — MLPRefiner output matches the expected dict format
   *Depends on step 8.*

## Phase 7: Scheme E — Cross-Attention (Document Only, Deferred)

10. No implementation. Record the design in `analysis_lightweight_refiner.md` as a future direction. The idea: replace refiner's full attention stack with 1 cross-attention layer using proposer's temporal cache as KV source. Reuses existing `TemporalAttention` bipartite path.

## Relevant Files

- `DONUT/predictors/donut.py` — `Donut.__init__()` (L91-L142), `Donut.forward()` (L195-L290), `add_model_specific_args()` (L540-L560): arg parsing, refiner instantiation, prediction loop
- `DONUT/modules/donut_layer.py` — `DonutLayer.__init__()` (L25-L67), `DonutLayer.forward()` (L69-L195): attention stack construction, edge_limit block (L106-L124), residual addition (L163-L177)
- `DONUT/modules/mlp_refiner.py` — **new file** for scheme D
- `DONUT/layers/tokenizers.py` — `Detokenizer` class: reference for output format (pos/head/scale/conc/feats/prob shapes)
- `DONUT/utils/coordinate_transformations.py` — `global_to_local()`, `local_to_global()`: must be reused in MLPRefiner

## Verification

1. **Param count check**: After each scheme, run `sum(p.numel() for p in model.parameters())` and verify against expected totals (A: ~7.20M, B: ~6.40M, C: ~5.59M, D: ~5.01M)
2. **Smoke test**: For each scheme, run 1 training step with `--refine_mode X --over_predict 1` and confirm no crash, loss is finite
3. **Shape consistency**: Verify refiner output dict keys/shapes match those expected by `compute_loss()` — `pred[1]['pos']` shape = `[N, 6, T, 2]`
4. **Scheme C gradient**: Verify shared attention params receive gradients from both proposer and refiner losses (`param.grad is not None` after backward)
5. **Scheme D no past**: Verify MLPRefiner forward works without `past` argument and the prediction loop does not accumulate `refiner_past`
6. **Edge limit fix**: Run scheme B (`order='tm'`) and confirm no NameError during training with `edge_limit < 1`

## Decisions

- `--refine_mode` is the single entry point; individual `--ref_attn_order` / `--ref_attn_repetitions` are also exposed for flexible experimentation
- `refine_mode='full'` is the original behavior (backward compatible)
- Scheme E is documented but not implemented
- All schemes use `--over_predict 1` for evaluation
- MLPRefiner is a separate module (not a DonutLayer subclass) to avoid inheriting unused attention logic
