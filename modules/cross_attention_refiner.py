import torch
import torch.nn as nn
from torch.nn.functional import elu

from layers import Tokenizer, Detokenizer, MLPLayer
from layers import TemporalAttention, RoadAttention, SocialAttention, ModeAttention
from utils import global_to_local, local_to_global


class CrossAttentionRefiner(nn.Module):
    """Residual refiner that reads proposer hidden-state cache via cross-attention."""

    def __init__(
        self,
        hidden_dim,
        t_per_tok,
        type_count,
        over_predict,
        num_modes,
        pred_steps,
        radius_r,
        radius_s,
        recompute_interactions=False,
        reader_mode='single',
        residual_mode='base',
        scoring_mode='base',
    ):
        super().__init__()
        self.recompute_interactions = recompute_interactions
        self.radius_r = radius_r
        self.radius_s = radius_s
        self.reader_mode = reader_mode
        self.residual_mode = residual_mode
        self.scoring_mode = scoring_mode
        self.hidden_dim = hidden_dim
        self.feat_len = (1 + over_predict) * t_per_tok
        self.has_prob_output = scoring_mode != 'quality'

        self.tokenizer = Tokenizer(
            hidden_dim=hidden_dim,
            t_per_tok=t_per_tok,
            type_count=type_count,
            has_feature_input=True,
        )
        self.cross_attn = TemporalAttention(hidden_dim)
        if reader_mode == 'dual':
            self.summary_cross_attn = TemporalAttention(hidden_dim)
            self.reader_gate = MLPLayer(
                input_dim=2 * hidden_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
            )
        if recompute_interactions:
            self.road_attn = RoadAttention(hidden_dim)
            self.social_attn = SocialAttention(hidden_dim)
        self.mode_attn = ModeAttention(
            hidden_dim=hidden_dim,
            num_modes=num_modes,
            pred_steps=pred_steps,
        )

        if residual_mode == 'split_heads':
            self.geom_joint = MLPLayer(hidden_dim, hidden_dim, hidden_dim)
            self.geom_pos = MLPLayer(hidden_dim, hidden_dim, 2 * self.feat_len)
            self.geom_head = MLPLayer(hidden_dim, hidden_dim, self.feat_len)
            self.unc_joint = MLPLayer(hidden_dim, hidden_dim, hidden_dim)
            self.unc_scale = MLPLayer(hidden_dim, hidden_dim, 2 * self.feat_len)
            self.unc_conc = MLPLayer(hidden_dim, hidden_dim, self.feat_len)
            if self.has_prob_output:
                self.unc_prob = MLPLayer(hidden_dim, hidden_dim, hidden_dim)
        else:
            self.detokenizer = Detokenizer(
                hidden_dim=hidden_dim,
                t_per_tok=t_per_tok,
                over_predict=over_predict,
                has_feature_output=False,
                has_prob_output=self.has_prob_output,
            )

        if residual_mode == 'conf_gate':
            self.residual_gate = MLPLayer(
                input_dim=hidden_dim + 2,
                hidden_dim=hidden_dim,
                output_dim=1,
            )

    @staticmethod
    def _repeat_cache_modes(cache, num_modes):
        if cache['hidden'].shape[1] == num_modes:
            return cache
        out = {}
        for key, value in cache.items():
            out[key] = value.repeat_interleave(num_modes, dim=1)
        return out

    def _cross_read(self, query, tok_pos, tok_head, tok_mask, cache, attn):
        edges_t = TemporalAttention.create_edges(cache['tok_mask'], tok_mask)
        return attn(
            cache['hidden'],
            cache['tok_pos'],
            cache['tok_head'],
            edges_t,
            query,
            tok_pos,
            tok_head,
        )

    def _decode_split_heads(self, x):
        geom_x = self.geom_joint(x)
        unc_x = self.unc_joint(x)
        num_agents, num_modes = x.shape[:2]

        xs = {
            'pos': self.geom_pos(geom_x).reshape(
                num_agents, num_modes, -1, self.feat_len, 2),
            'head': self.geom_head(geom_x).reshape(
                num_agents, num_modes, -1, self.feat_len),
            'scale': self.unc_scale(unc_x).reshape(
                num_agents, num_modes, -1, self.feat_len, 2),
            'conc': self.unc_conc(unc_x).reshape(
                num_agents, num_modes, -1, self.feat_len),
        }
        if self.has_prob_output:
            xs['prob'] = self.unc_prob(unc_x)
        return xs

    def _apply_residual_gate(self, xs, proposer_aux):
        if self.residual_mode != 'conf_gate' or proposer_aux is None:
            return xs

        gate_in = torch.cat([
            proposer_aux['prob_feat'],
            proposer_aux['scale_feat'],
            proposer_aux['conc_feat'],
        ], dim=-1)
        gate = torch.sigmoid(self.residual_gate(gate_in)).unsqueeze(-1)
        xs['pos'] = xs['pos'] * gate
        xs['head'] = xs['head'] * gate[..., 0]
        xs['residual_gate'] = gate.squeeze(-1)
        return xs

    def forward(
        self,
        x_pos,
        x_head,
        x_type,
        x_mask,
        x_batch,
        pred_step,
        pl_x,
        pl_pos,
        pl_head,
        pl_batch,
        proposed,
        feature_input,
        proposer_cache,
        summary_cache=None,
        proposer_aux=None,
    ):
        proposer_cache = self._repeat_cache_modes(proposer_cache, x_pos.shape[1])
        if summary_cache is not None:
            summary_cache = self._repeat_cache_modes(summary_cache, x_pos.shape[1])

        tok_pos_m = x_pos[:, :, :, -1:]
        tok_head_m = x_head[:, :, :, -1:]
        x_pos_local, x_head_local = global_to_local(
            x_pos, x_head, tok_pos_m, tok_head_m)
        x = self.tokenizer(x_pos_local, x_head_local, x_type, feature_input)
        tok_pos = tok_pos_m[:, :, :, 0]
        tok_head = tok_head_m[:, :, :, 0]
        tok_mask = x_mask.all(3)

        q_fine = self._cross_read(
            x, tok_pos, tok_head, tok_mask, proposer_cache, self.cross_attn)

        if self.reader_mode == 'dual':
            if summary_cache is None:
                raise ValueError('summary_cache is required when reader_mode="dual"')
            q_coarse = self._cross_read(
                x, tok_pos, tok_head, tok_mask, summary_cache, self.summary_cross_attn)
            gate = torch.sigmoid(self.reader_gate(torch.cat([q_fine, q_coarse], dim=-1)))
            x = gate * q_fine + (1 - gate) * q_coarse
        else:
            x = q_fine

        if self.recompute_interactions:
            edges_l, pl_rel = RoadAttention.create_edges(
                pl_pos, pl_head, pl_batch,
                tok_pos, tok_head, tok_mask, x_batch,
                self.radius_r)
            x = self.road_attn(pl_x, edges_l, pl_rel, x)

            edges_s = SocialAttention.create_edges(
                tok_pos, tok_mask, x_batch, self.radius_s)
            x = self.social_attn(x, tok_pos, tok_head, edges_s)

        edges_m = ModeAttention.create_edges(tok_mask)
        x = self.mode_attn(x, tok_pos, tok_head, edges_m, pred_step=pred_step)

        if self.residual_mode == 'split_heads':
            xs = self._decode_split_heads(x)
        else:
            xs = self.detokenizer(x)

        xs = self._apply_residual_gate(xs, proposer_aux)

        prop_pos, prop_head = global_to_local(
            *proposed, tok_pos_m, tok_head_m)
        xs['pos'] = xs['pos'] + prop_pos.detach().reshape(xs['pos'].shape)
        xs['head'] = xs['head'] + prop_head.detach().reshape(xs['head'].shape)
        xs['scale'] = (1 + elu(xs['scale'])).clamp(min=1e-4)
        xs['conc'] = (1 + elu(xs['conc'])).clamp(min=1e-4)
        xs['pos'], xs['head'] = local_to_global(
            xs['pos'], xs['head'], tok_pos_m, tok_head_m)
        xs['score_feat'] = x.squeeze(2)
        if 'prob' in xs:
            xs['prob_feat'] = xs['prob'].squeeze(2)
        return xs
