"""
Goal distance: how many moves a state is from a goal, learned on top of a frozen LeWM and the discovered factors.

A goal-conditioned value function V(s, g) = -d(s, g) with a cost of 1 per move (no reward from the game), in the shape of a head:
every state gets an embedding from its LeWM latent and its exact discovered factors (training/factor_dynamics.py factor_state),
and d is an asymmetric distance between two embeddings (a quasimetric: d(x, x) = 0, the triangle inequality holds; asymmetric
because a refill taken or a level completed cannot be undone). Trained by training/goal_distance.py with IQL's expectile TD
loss as HILP (Park et al. 2024) and value-guided JEPA (Destrade et al. 2026): V(s, g) should match -1 + gamma * V(s', g) for
every recorded move s -> s', the upper expectile so that the shortest distance is learned from data that also holds random walks.

Why a distance between state and goal and not only factor heads: a head can say which key a frame shows; the goal distance has
to say what a wrong key costs for this goal (the detour over a changer), so it weighs every factor by how much it matters for
reaching the goal, which the latent distance does not.
"""

import torch
import torch.nn.functional as F
from torch import nn


class GoalDistance(nn.Module):
  """
  GETS:    state_dim -- size of the exact factor state of one frame; latent_dim -- size of the LeWM latent (192); hidden -- width;
           symmetric / asymmetric -- sizes of the two parts of the embedding (the MRN quasimetric of Liu et al. 2023, as MQE uses it).
  DOES:    embedding: an MLP on the LayerNormed latent and the factor state; distance: Euclidean distance of the symmetric parts
           plus the largest positive difference of the asymmetric parts.
  RETURNS: (forward) distances [N] -- in discounted moves: a goal n moves away is (1 - gamma^n) / (1 - gamma) at the optimum.
  """

  def __init__(self, state_dim: int, latent_dim: int, hidden: int = 512, symmetric: int = 48, asymmetric: int = 16):
    super().__init__()
    self.symmetric = symmetric
    self.latent_norm = nn.LayerNorm(latent_dim)  # the LeWM's latents are not normalised
    self.embed = nn.Sequential(nn.Linear(latent_dim + state_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
                               nn.Linear(hidden, symmetric + asymmetric))

  def embedding(self, latent, state):
    """latent [..., D], factor state [..., state_dim] -> embedding [..., symmetric + asymmetric]"""
    return self.embed(torch.cat([self.latent_norm(latent.float()), state.float()], dim=-1))

  def distance(self, source, target):
    """embeddings [..., E] of states and goals -> quasimetric distances [...] (0 for equal embeddings)"""
    symmetric = ((source[..., :self.symmetric] - target[..., :self.symmetric]).pow(2).sum(dim=-1) + 1e-8).sqrt() - 1e-4  # smooth at 0
    asymmetric = F.relu(source[..., self.symmetric:] - target[..., self.symmetric:]).amax(dim=-1)
    return symmetric.clamp(min=0) + asymmetric

  def forward(self, latent, state, goal_latent, goal_state):
    return self.distance(self.embedding(latent, state), self.embedding(goal_latent, goal_state))
