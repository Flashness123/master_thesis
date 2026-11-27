"""
The self-playing agent's values (training/self_play.py M3): what a state is worth and what a move is about to cause, learned from the
agent's own play and its world model, without goal frames. Rewards are only what the ARC API reports: a level completed, the game over.
"""

import torch
from torch import nn

from master_thesis.models.lewm.modules import SpatialConditionalBlock


class ValueModel(nn.Module):
  """
  GETS (constructor): token_dim -- numbers per patch token (ViT width); patches -- patch tokens per side (16); slot_dim, width, depth,
           heads, dim_head, mlp_dim -- the small transformer; cond_dim -- size of the state and action latents; outputs -- numbers out.
  DOES:    reads a state as Stage A sees it: the 8 x 8 grid of stacked patch tokens (one shared slot layer per patch token, joined, a learned
           position per place, as PatchGridPredictor) and one token of the state latent; non-causal blocks let every token see every
           other, conditioned (AdaLN-zero) on an action latent (zeros for a state alone); the latent token's output gives `outputs`
           numbers. Spatial input, so a value depends on what lies where, not on which level it is (Value Iteration Networks, Tamar et
           al. 2016: values computed over the map generalise to unseen maps, reactive networks do not). The same class serves as
             value net  outputs 2 for a state: V_e (extrinsic: completions +, game over -) and V_i (intrinsic: uncertainty ahead)
             event net  outputs 2 for a state and a move: logits that the move completes the level / ends the game
  RETURNS: (forward) [N, outputs] for grids [N, 64, 4 * token_dim] (normalised), state latents [N, cond_dim], action latents [N, cond_dim]
           or None.
  """

  def __init__(self, *, token_dim=192, patches=16, slot_dim=32, width=192, depth=3, heads=6, dim_head=32, mlp_dim=768, cond_dim=192, outputs=2):
    super().__init__()
    self.token_dim, self.tokens = token_dim, (patches // 2) ** 2
    self.slot = nn.Linear(token_dim, slot_dim)
    self.join = nn.Linear(4 * slot_dim, width)
    self.position = nn.Parameter(torch.randn(1, self.tokens + 1, width) * 0.02)
    self.latent_in = nn.Linear(cond_dim, width)
    self.condition = nn.Linear(cond_dim, width)
    self.blocks = nn.ModuleList([SpatialConditionalBlock(width, heads, dim_head, mlp_dim) for _ in range(depth)])
    self.norm = nn.LayerNorm(width)
    self.out = nn.Linear(width, outputs)

  def forward(self, grid, latent, action=None):
    places = self.join(self.slot(grid.unflatten(-1, (4, self.token_dim))).flatten(-2))  # [N, 64, width]
    x = torch.cat([places, self.latent_in(latent)[:, None]], dim=1) + self.position  # [N, 65, width]
    c = self.condition(action if action is not None else torch.zeros_like(latent))[:, None].expand(-1, x.shape[1], -1)
    for block in self.blocks:
      x = block(x, c)
    return self.out(self.norm(x)[:, -1])
