# Copyright (c) 2025, Markus Knoche. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
import torch.nn as nn
import pytorch_lightning as pl
from losses import LaplaceNLLLoss, VonMisesNLLLoss
from copy import deepcopy
from itertools import compress, chain

from modules import QCNetMapEncoder, DonutLayer, CrossAttentionRefiner
from modules.mlp_refiner import MLPRefiner
from layers import MLPLayer
from metrics import Brier, MR, minADE, minFDE


class Donut(pl.LightningModule):
    """
    DONUT: A Decoder-Only Model for Trajectory Prediction

    Args:
        t_per_tok:
            Number of timesteps that are aggregated into a single token.
        t_hist:
            Length in timesteps of the history that is supplied to the model.
        t_pred:
            Prediction horizon in timesteps.
        num_modes:
            Number of trajectory hypotheses that are generated per agent.
        refine:
            If True an additional refinement decoder is used.
        over_predict:
            If True the decoders also output an auxiliary "over-prediction".
        hidden_dim:
            Dimensionality of all latent feature vectors.
        edge_limit:
            Relative threshold for pruning edges to limit the required memory
            for huge scenes.
        map_enc_radius:
            Local radius (in metres) that is considered by the map encoder.
        map_enc_layers:
            Number of layers that are used for the map encoder.
        dec_attn_order:
            Decoder attention order: (t)emporal, (s)ocial, (r)oad, (m)ode.
        dec_attn_repetitions:
            How often the attention order is repeated.
        dec_radius_r:
            Radius (in metres) of the road attention.
        dec_radius_s:
            Radius (in metres) of the social attention.
        lr:
            Initial learning rate for AdamW.
        weight_decay:
            L2 weight decay used for regularised parameters.
        decay_epochs:
            Number of decay epochs for the cosine scheduler.
    """

    def __init__(
            self,
            t_per_tok,
            t_hist,
            t_pred,
            num_modes,
            refine,
            over_predict,
            hidden_dim,
            edge_limit,
            map_enc_radius,
            map_enc_layers,
            dec_attn_order,
            dec_attn_repetitions,
            dec_radius_r,
            dec_radius_s,
            lr,
            weight_decay,
            decay_epochs,
            refine_mode='full',
            ref_attn_order=None,
            ref_attn_repetitions=None,
            top1_cls_loss_weight=0.0,
            top1_cls_loss_modes='cross_cache',
            cross_cache_summary_cache='none',
            cross_cache_reader='single',
            cross_cache_residual='base',
            cross_cache_scoring='base',
            cross_cache_soft_target='none',
            cross_cache_soft_target_tau=1.0,
            **kwargs):
        super().__init__()
        self.save_hyperparameters()

        level_config = {
            'order': dec_attn_order,
            'repetitions': dec_attn_repetitions,
            'radius_r': dec_radius_r,
            'radius_s': dec_radius_s,
            'edge_limit': edge_limit
        }

        # Derive refiner-specific config from refine_mode
        if refine_mode == 'rep1':
            ref_order = ref_attn_order or dec_attn_order
            ref_reps = ref_attn_repetitions if ref_attn_repetitions is not None else 1
        elif refine_mode == 'tm1':
            ref_order = ref_attn_order or 'tm'
            ref_reps = ref_attn_repetitions if ref_attn_repetitions is not None else 1
        elif refine_mode in ('cross_cache', 'cross_recompute'):
            ref_order = None
            ref_reps = None
        else:  # 'full', 'shared', 'mlp'
            ref_order = ref_attn_order or dec_attn_order
            ref_reps = ref_attn_repetitions if ref_attn_repetitions is not None else dec_attn_repetitions

        refiner_level_config = {
            'order': ref_order,
            'repetitions': ref_reps,
            'radius_r': dec_radius_r,
            'radius_s': dec_radius_s,
            'edge_limit': edge_limit
        }

        mode_config = {
            'num_modes': num_modes,
            'pred_steps': t_pred // t_per_tok,
        }

        self.t_per_tok = t_per_tok
        self.t_hist = t_hist
        self.t_pred = t_pred
        self.num_modes = num_modes
        self.refine = int(refine)
        self.over_predict = int(over_predict)
        self.refine_mode = refine_mode
        self.cross_refine = refine_mode in ('cross_cache', 'cross_recompute')
        self.cross_cache_summary_cache = cross_cache_summary_cache
        self.cross_cache_reader = cross_cache_reader
        self.cross_cache_residual = cross_cache_residual
        self.cross_cache_scoring = cross_cache_scoring
        self.cross_cache_soft_target = cross_cache_soft_target
        self.cross_cache_soft_target_tau = float(cross_cache_soft_target_tau)
        self.top1_cls_loss_weight = float(top1_cls_loss_weight)
        self.top1_cls_loss_modes = {
            mode.strip() for mode in top1_cls_loss_modes.split(',') if mode.strip()
        }
        if self.cross_refine and self.cross_cache_reader == 'dual' and self.cross_cache_summary_cache == 'none':
            raise ValueError('cross_cache_reader="dual" requires cross_cache_summary_cache != "none"')
        if self.cross_refine and self.cross_cache_soft_target != 'none' and self.cross_cache_scoring not in ('prior_delta', 'quality'):
            raise ValueError('cross_cache_soft_target requires cross_cache_scoring in {"prior_delta", "quality"}')

        proposer_has_prob_output = (
            not self.refine or
            (self.cross_refine and self.cross_cache_scoring == 'prior_delta') or
            (self.cross_refine and self.cross_cache_residual == 'conf_gate')
        )

        self.map_encoder = QCNetMapEncoder(
            hidden_dim=hidden_dim,
            num_historical_steps=t_hist,
            pl2pl_radius=map_enc_radius,
            num_layers=map_enc_layers
        )

        self.proposer = DonutLayer(
            hidden_dim=hidden_dim,
            t_per_tok=t_per_tok,
            type_count=10,
            over_predict=self.over_predict,
            refine=False,
            has_feature_input=False,
            has_feature_output=self.refine,
            has_prob_output=proposer_has_prob_output,
            **level_config,
            mode_config=mode_config
        )
        if self.refine:
            if refine_mode == 'mlp':
                self.refiner = MLPRefiner(
                    hidden_dim=hidden_dim,
                    t_per_tok=t_per_tok,
                    over_predict=self.over_predict
                )
            elif self.cross_refine:
                self.refiner = CrossAttentionRefiner(
                    hidden_dim=hidden_dim,
                    t_per_tok=t_per_tok,
                    type_count=10,
                    over_predict=self.over_predict,
                    num_modes=num_modes,
                    pred_steps=mode_config['pred_steps'],
                    radius_r=dec_radius_r,
                    radius_s=dec_radius_s,
                    recompute_interactions=refine_mode == 'cross_recompute',
                    reader_mode=self.cross_cache_reader,
                    residual_mode=self.cross_cache_residual,
                    scoring_mode=self.cross_cache_scoring,
                )
            else:
                self.refiner = DonutLayer(
                    hidden_dim=hidden_dim,
                    t_per_tok=t_per_tok,
                    type_count=10,
                    over_predict=self.over_predict,
                    refine=True,
                    has_feature_input=True,
                    has_feature_output=False,
                    has_prob_output=True,
                    **refiner_level_config,
                    mode_config=mode_config
                )
                if refine_mode == 'shared':
                    self.refiner.attentions = self.proposer.attentions
        self.to_pi = None
        self.to_pi_prior = None
        self.to_pi_delta = None
        self.to_pi_quality = None
        if self.cross_refine and self.cross_cache_scoring == 'prior_delta':
            self.to_pi_prior = MLPLayer(input_dim=hidden_dim,
                                        hidden_dim=hidden_dim, output_dim=1)
            self.to_pi_delta = MLPLayer(input_dim=hidden_dim,
                                        hidden_dim=hidden_dim, output_dim=1)
        elif self.cross_refine and self.cross_cache_scoring == 'quality':
            self.to_pi_quality = MLPLayer(input_dim=hidden_dim,
                                          hidden_dim=hidden_dim, output_dim=1)
        else:
            self.to_pi = MLPLayer(input_dim=hidden_dim,
                                  hidden_dim=hidden_dim, output_dim=1)

        self.loss_fn_pos = LaplaceNLLLoss(reduction='none')
        self.loss_fn_head = VonMisesNLLLoss(reduction='none')

        self.lr = lr
        self.weight_decay = weight_decay
        self.decay_epochs = decay_epochs

        self.val_metrics = nn.ModuleDict({
            'val_minADE': minADE(max_guesses=num_modes),
            'val_minFDE': minFDE(max_guesses=num_modes),
            'val_Brier': Brier(max_guesses=num_modes),
            'val_MR': MR(max_guesses=num_modes),
        })
        self.train_metrics = nn.ModuleDict({
            'train_minADE': minADE(max_guesses=num_modes),
            'train_minFDE': minFDE(max_guesses=num_modes),
            'train_Brier': Brier(max_guesses=num_modes),
            'train_MR': MR(max_guesses=num_modes),
        })

    @staticmethod
    def _masked_mean(value, mask):
        mask = mask.to(value.dtype)
        denom = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        return (value * mask.unsqueeze(-1)).sum(dim=2, keepdim=True) / denom.unsqueeze(-1)

    @staticmethod
    def _masked_mean_scalar(value, mask):
        mask = mask.to(value.dtype)
        denom = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        return (value * mask).sum(dim=2, keepdim=True) / denom

    @staticmethod
    def _masked_circular_mean(head, mask):
        mask = mask.to(head.dtype)
        sin_mean = Donut._masked_mean_scalar(torch.sin(head), mask)
        cos_mean = Donut._masked_mean_scalar(torch.cos(head), mask)
        return torch.atan2(sin_mean, cos_mean)

    def _build_summary_cache(self, cache):
        tok_mask = cache['tok_mask'].bool()
        return {
            'hidden': self._masked_mean(cache['hidden'], tok_mask),
            'tok_pos': self._masked_mean(cache['tok_pos'], tok_mask),
            'tok_head': self._masked_circular_mean(cache['tok_head'], tok_mask),
            'tok_mask': tok_mask.any(dim=2, keepdim=True),
        }

    def _build_proposer_aux(self, xs):
        if 'prob' not in xs:
            return None
        scale_feat = xs['scale'].mean(dim=-1).mean(dim=-1, keepdim=True)
        conc_feat = xs['conc'].mean(dim=-1, keepdim=True)
        return {
            'prob_feat': xs['prob'],
            'scale_feat': scale_feat,
            'conc_feat': conc_feat,
        }

    def forward(self, inp):
        """Run a forward pass.

        The method first encodes the map and the observed agent history. It
        then autoregressively samples the next t_pred steps for every
        agent and returns raw distribution parameters.

        Args:
            inp:
                Batched HeteroData from the DataLoader.

        Returns:
            Tuple[List[Dict[str, List[torch.Tensor]]], torch.Tensor]
            1. A list containing the prediction dictionaries for proposer
            and refiner. The dictionary keys are the parameters of the
            Laplace and von Mises distributions for position and heading,
            respectively. Each value is again a list with the first entry
            being the normal prediction and the second entry being the
            over-prediction. Position outputs have shape
            [num_agents, num_modes, t_pred, 2],
            heading outputs have shape
            [num_agents, num_modes, t_pred].

            2. Raw unnormalised mode logits pi with shape
            [num_agents, num_modes].
        """
        map_enc = self.map_encoder(inp)

        x_pos = inp['agent']['position'][:, :self.t_hist, :2].contiguous()
        x_head = inp['agent']['heading'][:, :self.t_hist].contiguous()
        x_mask = inp['agent']['valid_mask'][:, :self.t_hist].contiguous()
        x_batch = inp['agent']['batch']
        x_type = inp['agent']['type'].int()

        pl_x = map_enc['x_pl'][:, 0]
        pl_pos = inp['map_polygon']['position'][:, :2].contiguous()
        pl_head = inp['map_polygon']['orientation'].contiguous()
        pl_batch = inp['map_polygon']['batch']

        num_agents = x_pos.shape[0]
        num_hist = self.t_hist // self.t_per_tok
        num_pred = self.t_pred // self.t_per_tok

        x_pos = x_pos.reshape(num_agents, 1, num_hist, self.t_per_tok, 2)
        x_head = x_head.reshape(num_agents, 1, num_hist, self.t_per_tok)
        x_mask = x_mask.reshape(num_agents, 1, num_hist, self.t_per_tok)
        x_type = x_type.reshape(num_agents, 1, 1)

        # encode history
        xs, proposer_past, proposer_cache = self.proposer(
            x_pos[:, :, :-1], x_head[:, :, :-1],
            x_type, x_mask[:, :, :-1], x_batch, 0,
            pl_x, pl_pos, pl_head, pl_batch,
            return_cache=True
        )
        proposer_summary_cache = None
        if self.cross_refine and self.cross_cache_summary_cache != 'none':
            proposer_summary_cache = self._build_summary_cache(proposer_cache)

        refiner_past = None
        if self.refine and self.refine_mode not in ('mlp', 'cross_cache', 'cross_recompute'):
            xs, refiner_past = self.refiner(
                x_pos[:, :, 1:], x_head[:, :, 1:],
                x_type, x_mask[:, :, 1:], x_batch, 0,
                pl_x, pl_pos, pl_head, pl_batch,
                proposed=(xs['pos'], xs['head']),
                feature_input=xs['feats']
            )

        # make multi-modal
        x_pos = x_pos[:, :, -1:].repeat_interleave(self.num_modes, 1)
        x_head = x_head[:, :, -1:].repeat_interleave(self.num_modes, 1)
        x_mask = x_mask[:, :, -1:].repeat_interleave(self.num_modes, 1)
        proposer_cache = self._repeat_cache_modes(proposer_cache, self.num_modes)
        if proposer_summary_cache is not None:
            proposer_summary_cache = self._repeat_cache_modes(proposer_summary_cache, self.num_modes)

        pred = [
            {
                'pos': [],
                'head': [],
                'scale': [],
                'conc': []
            }
            for _ in range(self.refine + 1)
        ]
        ref_score_feats = []
        prop_score_feat = None
        prop_pi = None

        for pred_step in range(1, num_pred+1):
            xs, proposer_past, step_cache = self.proposer(
                x_pos, x_head, x_type, x_mask, x_batch, pred_step,
                pl_x, pl_pos, pl_head, pl_batch,
                past=proposer_past,
                return_cache=True
            )
            proposer_cache = self._append_cache(proposer_cache, step_cache)
            if self.cross_refine and self.cross_cache_summary_cache != 'none':
                proposer_summary_cache = self._build_summary_cache(proposer_cache)
            pred[0]['pos'].append(xs['pos'])
            pred[0]['head'].append(xs['head'])
            pred[0]['scale'].append(xs['scale'])
            pred[0]['conc'].append(1/xs['conc'].clamp(min=1e-4))
            if 'prob' in xs and self.to_pi_prior is not None:
                prop_score_feat = xs['prob'].squeeze(2)
                prop_pi = self.to_pi_prior(prop_score_feat).squeeze(-1)
            x_mask = torch.ones_like(x_mask)

            x_pos = xs['pos'][:, :, :, :self.t_per_tok].detach()
            x_pos = x_pos.reshape(
                num_agents, self.num_modes, 1, self.t_per_tok, 2)
            x_head = xs['head'][:, :, :, :self.t_per_tok].detach()
            x_head = x_head.reshape(
                num_agents, self.num_modes, 1, self.t_per_tok)

            if self.refine:
                if self.refine_mode == 'mlp':
                    xs = self.refiner(
                        feature_input=xs['feats'],
                        proposed=(xs['pos'], xs['head']),
                        x_pos=x_pos,
                        x_head=x_head,
                    )
                elif self.cross_refine:
                    proposer_aux = self._build_proposer_aux(xs)
                    xs = self.refiner(
                        x_pos, x_head, x_type, x_mask, x_batch, pred_step,
                        pl_x, pl_pos, pl_head, pl_batch,
                        proposed=(xs['pos'], xs['head']),
                        feature_input=xs['feats'],
                        proposer_cache=proposer_cache,
                        summary_cache=proposer_summary_cache,
                        proposer_aux=proposer_aux,
                    )
                else:
                    xs, refiner_past = self.refiner(
                        x_pos, x_head, x_type, x_mask, x_batch, pred_step,
                        pl_x, pl_pos, pl_head, pl_batch,
                        proposed=(xs['pos'], xs['head']),
                        past=refiner_past, feature_input=xs['feats']
                    )
                pred[1]['pos'].append(xs['pos'])
                pred[1]['head'].append(xs['head'])
                pred[1]['scale'].append(xs['scale'])
                pred[1]['conc'].append(1/xs['conc'].clamp(min=1e-4))
                if self.cross_refine:
                    ref_score_feats.append(xs['score_feat'])

                x_mask = torch.ones_like(x_mask)
                x_pos = xs['pos'][:, :, :, :self.t_per_tok].detach()
                x_pos = x_pos.reshape(
                    num_agents, self.num_modes, 1, self.t_per_tok, 2)
                x_head = xs['head'][:, :, :, :self.t_per_tok].detach()
                x_head = x_head.reshape(
                    num_agents, self.num_modes, 1, self.t_per_tok)

        if self.cross_refine and self.cross_cache_scoring == 'prior_delta':
            delta_pi = self.to_pi_delta(xs['prob_feat']).squeeze(-1)
            if prop_pi is None:
                raise ValueError('prior_delta scoring requires proposer logits')
            pi = prop_pi + delta_pi
        elif self.cross_refine and self.cross_cache_scoring == 'quality':
            if not ref_score_feats:
                raise ValueError('quality scoring requires refiner score features')
            pooled_feat = torch.stack(ref_score_feats, dim=2).mean(dim=2)
            pi = self.to_pi_quality(pooled_feat).squeeze(-1)
        else:
            prob_source = xs['prob_feat'] if self.cross_refine else xs['prob'].squeeze(2)
            pi = self.to_pi(prob_source).squeeze(-1)

        for layer_pred in pred:
            for key, val in layer_pred.items():
                val = torch.cat(val, dim=2)
                val = torch.split(val, self.t_per_tok, 3)
                val = [x.flatten(2, 3) for x in val]
                layer_pred[key] = val

        for layer_pred in pred:
            layer_pred['scale'][0] = 0.1 + \
                torch.cumsum(layer_pred['scale'][0], dim=2)
            layer_pred['conc'][0] = 1 / \
                (0.02 + torch.cumsum(layer_pred['conc'][0], dim=2))
            if self.over_predict:
                layer_pred['scale'][1] = 0.1 + layer_pred['scale'][1]
                layer_pred['conc'][1] = 1 / (0.02 + layer_pred['conc'][1])

        return pred, pi

    @staticmethod
    def _repeat_cache_modes(cache, num_modes):
        if cache['hidden'].shape[1] == num_modes:
            return cache
        out = {}
        for key, value in cache.items():
            out[key] = value.repeat_interleave(num_modes, dim=1)
        return out

    @staticmethod
    def _append_cache(cache, step_cache):
        return {
            'hidden': torch.cat([cache['hidden'], step_cache['hidden']], dim=2),
            'tok_pos': torch.cat([cache['tok_pos'], step_cache['tok_pos']], dim=2),
            'tok_head': torch.cat([cache['tok_head'], step_cache['tok_head']], dim=2),
            'tok_mask': torch.cat([cache['tok_mask'], step_cache['tok_mask']], dim=2),
        }

    def compute_reg_loss(
        self,
        best_pred_pos, best_scale_pos, gt_pos,
        best_pred_head, best_conc_head, gt_head,
        pred_mask
    ):

        # x pos
        best = torch.cat([
            best_pred_pos[..., :1],
            best_scale_pos[..., :1]
        ], dim=-1)
        gt = gt_pos[..., :1]
        loss_reg = self.loss_fn_pos(best, gt)

        # y pos
        best = torch.cat([
            best_pred_pos[..., 1:],
            best_scale_pos[..., 1:]
        ], dim=-1)
        gt = gt_pos[..., 1:]
        loss_reg += self.loss_fn_pos(best, gt)

        # head
        best = torch.stack([
            best_pred_head,
            best_conc_head
        ], dim=-1)
        gt = gt_head[..., None]
        loss_reg += self.loss_fn_head(best, gt)

        assert loss_reg.shape[-1] == 1
        loss_reg = pred_mask * loss_reg[..., 0]
        loss_reg = loss_reg.sum(0) / pred_mask.sum(0).clamp_(min=1)
        loss_reg = loss_reg.mean()

        return loss_reg

    def compute_cls_nll(self, pred_pos, scale_pos, gt_pos, pred_head, conc_head, gt_head):
        with torch.no_grad():
            last = torch.cat([
                pred_pos[:, :, -1:, :1],
                scale_pos[:, :, -1:, :1]
            ], dim=-1)
            gt = gt_pos[..., None, -1:, :1]
            nll = self.loss_fn_pos(last, gt)
            last = torch.cat([
                pred_pos[:, :, -1:, 1:],
                scale_pos[:, :, -1:, 1:]
            ], dim=-1)
            gt = gt_pos[..., None, -1:, 1:]
            nll += self.loss_fn_pos(last, gt)
            last = torch.stack([
                pred_head[:, :, -1:],
                conc_head[:, :, -1:]
            ], dim=-1)
            gt = gt_head[..., None, -1:, None]
            nll += self.loss_fn_head(last, gt)
        return nll.detach()

    def compute_loss(self, data, pred, pi):

        pred_mask = data['agent']['predict_mask'][:, -self.t_pred:].clone()

        gt_pos = data['agent']['position'][:, -self.t_pred:, :2]
        gt_head = data['agent']['heading'][:, -self.t_pred:]

        l2_norm = torch.linalg.norm(
            pred[0]['pos'][0] - gt_pos[:, None], dim=-1) * pred_mask[:, None]
        best_mode = l2_norm.mean(-1).argmin(dim=-1)
        index0 = torch.arange(len(best_mode))

        losses = {}
        net_names = ['prop', 'ref'][:self.refine+1]
        over_names = ['', '_over'][:self.over_predict+1]

        for net_i, net_name in enumerate(net_names):
            for over_i, over_name in enumerate(over_names):

                pred_pos = pred[net_i]['pos'][over_i]
                pred_head = pred[net_i]['head'][over_i]
                pred_scale = pred[net_i]['scale'][over_i]
                pred_conc = pred[net_i]['conc'][over_i]

                shift = self.t_per_tok * over_i

                loss_reg = self.compute_reg_loss(
                    pred_pos[index0, best_mode, :self.t_pred-shift],
                    pred_scale[index0, best_mode, :self.t_pred-shift],
                    gt_pos[..., shift:, :],
                    pred_head[index0, best_mode, :self.t_pred-shift],
                    pred_conc[index0, best_mode, :self.t_pred-shift],
                    gt_head[..., shift:],
                    pred_mask[:, shift:]
                )

                losses[f'reg_loss_{net_name}{over_name}'] = loss_reg

        ref_pos = pred[-1]['pos'][0]
        ref_head = pred[-1]['head'][0]
        ref_scale = pred[-1]['scale'][0]
        ref_conc = pred[-1]['conc'][0]

        nll = self.compute_cls_nll(
            ref_pos, ref_scale, gt_pos,
            ref_head, ref_conc, gt_head
        )
        nll = nll[..., 0, 0].detach()

        cls_mask = data['agent']['predict_mask'][:, -1]
        nll = (nll * cls_mask[..., None])

        log_pi = nn.functional.log_softmax(pi, dim=-1)
        cls_loss = -torch.logsumexp(log_pi - nll, dim=-1)
        cls_loss = cls_loss.sum() / cls_mask.sum().clamp_(min=1)

        losses['cls_loss'] = cls_loss
        if self.cross_refine and self.cross_cache_soft_target != 'none':
            if self.cross_cache_soft_target == 'nll':
                score_target = nll
            else:
                fde = torch.linalg.norm(
                    ref_pos[:, :, -1] - gt_pos[:, None, -1], dim=-1)
                score_target = fde.detach()
            soft_target = torch.softmax(
                -score_target / max(self.cross_cache_soft_target_tau, 1e-6), dim=-1)
            soft_rank_loss = -(soft_target * log_pi).sum(dim=-1)
            soft_rank_loss = (
                soft_rank_loss * cls_mask).sum() / cls_mask.sum().clamp_(min=1)
            losses['soft_rank_loss'] = soft_rank_loss

        if (
            self.top1_cls_loss_weight > 0 and
            self.refine_mode in self.top1_cls_loss_modes
        ):
            top1_cls_loss = nn.functional.cross_entropy(pi, best_mode)
            losses['top1_cls_loss'] = top1_cls_loss
            losses['loss'] = sum(losses.values()) + \
                self.top1_cls_loss_weight * top1_cls_loss
        else:
            losses['loss'] = sum(losses.values())

        return losses

    def eval_pred(self, data, pred, pi, metrics):
        eval_mask = data['agent']['category'] >= 3
        reg_mask = data['agent']['predict_mask'][:, -self.t_pred:]
        valid_mask_eval = reg_mask[eval_mask]
        pred_eval = pred[-1]['pos'][0][eval_mask]
        gt = data['agent']['position'][:, -self.t_pred:, :2]
        gt_eval = gt[eval_mask]
        agent_type = data['agent']['type']
        agent_type_eval = agent_type[eval_mask]
        batch_eval = data['agent']['batch'][eval_mask]

        pi = pi[eval_mask]
        pi_eval = nn.functional.softmax(pi, dim=-1)

        for metric in metrics.values():
            metric.update(pred=pred_eval, target=gt_eval, batch=batch_eval, prob=pi_eval,
                          valid_mask=valid_mask_eval, agent_type=agent_type_eval)
        self.log_dict(
            metrics, prog_bar=True,
            on_step=False, on_epoch=True, batch_size=gt_eval.size(0), sync_dist=True
        )

    def training_step(self, batch, batch_idx):
        batch = deepcopy(batch)
        pred, pi = self(batch)
        losses = self.compute_loss(batch, pred, pi)
        for loss_name, loss_val in losses.items():
            prog_bar = loss_name == 'loss'
            self.log(
                f'train_{loss_name}', loss_val,
                prog_bar=prog_bar, on_step=True, on_epoch=True, batch_size=1, sync_dist=True
            )

        self.eval_pred(batch, pred, pi, self.train_metrics)

        return losses['loss']

    def validation_step(self, batch, batch_idx):
        pred, pi = self(batch)
        losses = self.compute_loss(batch, pred, pi)
        for loss_name, loss_val in losses.items():
            prog_bar = loss_name == 'loss'
            self.log(
                f'val_{loss_name}', loss_val,
                prog_bar=prog_bar, on_step=False, on_epoch=True, batch_size=1, sync_dist=True
            )

        self.eval_pred(batch, pred, pi, self.val_metrics)

        return self.val_metrics

    def test_step(self, data, batch_idx):
        # single
        pred = self(data)
        traj = pred['preds_pos'][-1]
        pi = pred['pi']
        eval_mask = data['agent']['category'] == 3

        traj_eval = traj[eval_mask]
        pi_eval = nn.functional.softmax(pi[eval_mask], dim=-1)

        traj_eval = traj_eval.cpu().numpy()
        pi_eval = pi_eval.cpu().numpy()
        eval_id = list(
            compress(list(chain(*data['agent']['id'])), eval_mask))
        for i in range(data.num_graphs):
            self.test_predictions[data['scenario_id'][i]] = {
                eval_id[i]: (traj_eval[i], pi_eval[i])}

    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (
            nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM,
            nn.LSTMCell, nn.GRU, nn.GRUCell
        )
        blacklist_weight_modules = (
            nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.Embedding
        )
        for module_name, module in self.named_modules():
            # Only consider parameters owned directly by this module. Recursive
            # traversal creates alias names for shared submodules (e.g. shared
            # proposer/refiner attentions) that are not present in the top-level
            # named_parameters() output used below.
            for param_name, param in module.named_parameters(recurse=False):
                full_param_name = '%s.%s' % (
                    module_name, param_name) if module_name else param_name
                if 'bias' in param_name:
                    no_decay.add(full_param_name)
                elif 'weight' in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ('weight' in param_name or 'bias' in param_name):
                    no_decay.add(full_param_name)
        param_dict = {param_name: param for param_name,
                      param in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0

        optim_groups = [
            {"params": [param_dict[param_name] for param_name in sorted(list(decay))],
             "weight_decay": self.weight_decay},
            {"params": [param_dict[param_name] for param_name in sorted(list(no_decay))],
             "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(
            optim_groups, lr=self.lr, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer, T_max=self.decay_epochs, eta_min=0.0)
        return [optimizer], [scheduler]

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = parent_parser.add_argument_group('QCNet')
        parser.add_argument('--t_per_tok', type=int, default=10)
        parser.add_argument('--t_hist', type=int, default=50)
        parser.add_argument('--t_pred', type=int, default=60)
        parser.add_argument('--num_modes', type=int, default=6)
        parser.add_argument('--refine', type=int, default=1)
        parser.add_argument('--over_predict', type=int, default=1)
        parser.add_argument('--hidden_dim', type=int, default=128)
        parser.add_argument('--map_enc_layers', type=int, default=1)
        parser.add_argument('--map_enc_radius', type=float, default=50)
        parser.add_argument('--edge_limit', type=float, default=0.9999)
        parser.add_argument('--dec_attn_order', type=str, default='trsm')
        parser.add_argument('--dec_attn_repetitions', type=int, default=2)
        parser.add_argument('--dec_radius_r', type=float, default=50)
        parser.add_argument('--dec_radius_s', type=float, default=50)
        parser.add_argument('--refine_mode', type=str, default='full',
                            choices=['full', 'rep1', 'tm1', 'shared', 'mlp',
                                     'cross_cache', 'cross_recompute'])
        parser.add_argument('--ref_attn_order', type=str, default=None)
        parser.add_argument('--ref_attn_repetitions', type=int, default=None)
        parser.add_argument('--top1_cls_loss_weight', type=float, default=0.0)
        parser.add_argument('--top1_cls_loss_modes', type=str, default='cross_cache')
        parser.add_argument('--cross_cache_summary_cache', type=str, default='none',
                            choices=['none', 'mean_mode'])
        parser.add_argument('--cross_cache_reader', type=str, default='single',
                            choices=['single', 'dual'])
        parser.add_argument('--cross_cache_residual', type=str, default='base',
                            choices=['base', 'conf_gate', 'split_heads'])
        parser.add_argument('--cross_cache_scoring', type=str, default='base',
                            choices=['base', 'prior_delta', 'quality'])
        parser.add_argument('--cross_cache_soft_target', type=str, default='none',
                            choices=['none', 'nll', 'fde'])
        parser.add_argument('--cross_cache_soft_target_tau', type=float, default=1.0)
        parser.add_argument('--lr', type=float, default=5e-4)
        parser.add_argument('--acc_batch_size', type=int, default=64)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--decay_epochs', type=int, default=64)
        return parent_parser
