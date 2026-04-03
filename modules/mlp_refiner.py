import torch
import torch.nn as nn
from torch.nn.functional import elu

from utils import global_to_local, local_to_global
from utils import weight_init


class MLPRefiner(nn.Module):
    """Lightweight MLP-based refiner that replaces the full DonutLayer refiner.

    Takes proposer features and produces residual corrections on top of the
    proposer's predicted trajectory.  No attention layers, no temporal cache.
    """

    def __init__(self, hidden_dim, t_per_tok, over_predict):
        super().__init__()
        self.feat_len = (1 + over_predict) * t_per_tok
        self.t_per_tok = t_per_tok

        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.pos_head = nn.Linear(hidden_dim, 2 * self.feat_len)
        self.head_head = nn.Linear(hidden_dim, self.feat_len)
        self.scale_head = nn.Linear(hidden_dim, 2 * self.feat_len)
        self.conc_head = nn.Linear(hidden_dim, self.feat_len)
        self.prob_head = nn.Linear(hidden_dim, hidden_dim)
        self.apply(weight_init)

    def forward(self, feature_input, proposed, x_pos, x_head):
        """
        Args:
            feature_input: [N, M, 1, hidden_dim] from proposer detokenizer.
            proposed: tuple (prop_pos, prop_head) in global coords.
                prop_pos: [N, M, K, feat_len, 2]
                prop_head: [N, M, K, feat_len]
            x_pos: [N, M, 1, t_per_tok, 2] current token positions (for anchor).
            x_head: [N, M, 1, t_per_tok] current token headings (for anchor).

        Returns:
            dict with keys 'pos', 'head', 'scale', 'conc', 'prob' matching
            DonutLayer output format.
        """
        prop_pos, prop_head = proposed
        num_agents, num_modes = feature_input.shape[:2]

        # Anchor = last frame of input token (same convention as DonutLayer)
        tok_pos_m = x_pos[:, :, :, -1:]     # [N, M, 1, 1, 2]
        tok_head_m = x_head[:, :, :, -1:]   # [N, M, 1, 1]

        h = self.mlp(feature_input)  # [N, M, 1, hidden_dim]
        h = h.squeeze(2)             # [N, M, hidden_dim]

        raw_pos = self.pos_head(h)   # [N, M, 2*feat_len]
        raw_head = self.head_head(h) # [N, M, feat_len]
        raw_scale = self.scale_head(h)
        raw_conc = self.conc_head(h)
        prob = self.prob_head(h)     # [N, M, hidden_dim]

        # Reshape to match DonutLayer detokenizer output
        raw_pos = raw_pos.reshape(num_agents, num_modes, 1, self.feat_len, 2)
        raw_head = raw_head.reshape(num_agents, num_modes, 1, self.feat_len)
        raw_scale = raw_scale.reshape(num_agents, num_modes, 1, self.feat_len, 2)
        raw_conc = raw_conc.reshape(num_agents, num_modes, 1, self.feat_len)

        # Residual addition in local coords (same as DonutLayer.forward refine branch)
        prop_pos_local, prop_head_local = global_to_local(
            prop_pos, prop_head, tok_pos_m, tok_head_m)
        pos_local = raw_pos + prop_pos_local.detach().reshape(raw_pos.shape)
        head_local = raw_head + prop_head_local.detach().reshape(raw_head.shape)

        scale = (1 + elu(raw_scale)).clamp(min=1e-4)
        conc = (1 + elu(raw_conc)).clamp(min=1e-4)

        pos, head = local_to_global(pos_local, head_local, tok_pos_m, tok_head_m)

        return {
            'pos': pos,
            'head': head,
            'scale': scale,
            'conc': conc,
            'prob': prob.unsqueeze(2),  # [N, M, 1, hidden_dim]
        }
