"""
Factor dynamics: how the discovered factors (training/factor_discovery.py) change over the next moves, on top of a frozen LeWM.

The factors themselves are read exactly from the grid (training/factor_dynamics.py factor_state: every region's look, every
object family's places, count, area and shapes), so nothing about them is learned and nothing can collapse or explode; only
their change is learned. The LeWM stays as it is: its latent of the current frame and the latents it imagines after each move
tell where the player is and will be (on a changer or not), which decides whether a factor changes. Planning adds the
mismatch between the predicted factors and the goal's exact factors to the latent distance (lewm_analysis.ExhaustivePlanner,
distance "dynamics"), so blind spots of the latent (a key turned, a refill taken) count without reshaping the latent.

Why prediction per move from the current state instead of feeding predicted factors back: objects that move by themselves (a
changer on a track) or many objects of one family would have to be predicted place by place; the network sees where every
object is now (occupancy maps) and learns from the data when the player meets them, and no error piles up over the moves.
"""

import torch
import torch.nn.functional as F
from torch import nn


class FactorDynamics(nn.Module):
  """
  GETS:    state_dim -- size of the exact factor state of one frame (training/factor_dynamics.py factor_state);
           latent_dim -- size of the LeWM latent (192); sizes -- looks per discovered region; templates -- shapes per
           discovered object family; hidden -- width of the network; grid_features -- > 0: the current frame's grid is read
           too (GridEncoder, this many features), so things outside the discovered factors that make them change (a changer
           the player steps on) are visible; 0 = factors and latents only.
  DOES:    an MLP turns the current factor state and latent (and grid features) into a hidden state; a GRU cell takes one move
           at a time (the latent the LeWM imagines after it, the move's action latent, and the grid features); after every
           move a head gives the factors.
  RETURNS: (forward) outputs [N, moves, sum(sizes) + 2 * families + sum(templates)]: per region the logits of its looks,
           per family count and area (divided by its largest count and area in discovery), per family the logits of its shapes.
  """

  def __init__(self, state_dim: int, latent_dim: int, sizes, templates, hidden: int = 512, grid_features: int = 0, spatial_offset: int = -1, spatial_features: int = 256):
    super().__init__()
    from master_thesis.models.lewm.modules import GridEncoder

    self.sizes, self.templates, self.grid_features = [int(size) for size in sizes], [int(count) for count in templates], int(grid_features)
    self.grid = GridEncoder(16, self.grid_features) if self.grid_features else None
    # spatial (spatial_offset >= 0: where the families' occupancy maps start in the factor state): whether a factor changes depends on
    # where the player goes relative to objects (a changer), which a flat network does not learn from a few thousand changes. The
    # LeWM's latent knows where the player is but not where static objects are (probe on syn1000: player 91% of cells right,
    # changers and goals at chance), the exact maps know the objects: per move a decoder turns the imagined latent into every
    # family's map, and a CNN looks at those maps on top of the current frame's exact maps
    self.families, self.spatial_offset = len(self.templates), int(spatial_offset)
    self.spatial_features = int(spatial_features) if self.spatial_offset >= 0 else 0
    if self.spatial_features:
      self.map_decoder = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, self.families * 256))  # latent -> every family's occupancy logits [16 x 16]
      self.map_encoder = nn.Sequential(nn.Conv2d(2 * self.families, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                                       nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(),
                                       nn.Flatten(), nn.Linear(128 * 16, self.spatial_features), nn.GELU())
    step_size = 2 * latent_dim + self.grid_features + self.spatial_features
    self.start = nn.Sequential(nn.Linear(state_dim + latent_dim + self.grid_features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
    self.step_input = nn.LayerNorm(step_size)  # the LeWM's latents are not normalised
    self.step = nn.GRUCell(step_size, hidden)
    self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, sum(self.sizes) + 2 * len(self.templates) + sum(self.templates)))

  def maps(self, state):
    """the exact occupancy maps of the factor state [N, state_dim] -> [N, families, 16, 16] (spatial only)"""
    return state[:, self.spatial_offset:self.spatial_offset + self.families * 256].reshape(-1, self.families, 16, 16)

  def decoded_maps(self, latent):
    """latents [..., D] -> every family's occupancy logits [..., families, 16, 16] (spatial only)"""
    return self.map_decoder(latent.float()).reshape(*latent.shape[:-1], self.families, 16, 16)

  def forward(self, state, latent, path, actions, grid=None):
    """
    GETS:    state -- exact factor states of the current frames [N, state_dim]; latent -- their LeWM latents [N, D];
             path -- the latents the LeWM imagines after each move [N, moves, D]; actions -- the moves' action latents [N, moves, D];
             grid -- the current frames' grids [N, 4096] colour indices (only with grid_features).
    RETURNS: outputs [N, moves, outputs] (class docstring).
    """
    features = [self.grid(grid)] if self.grid is not None else []  # [N, grid_features]
    hidden, outputs = self.start(torch.cat([state, latent] + features, dim=-1)), []
    if self.spatial_features:  # per move: the decoded maps of the imagined latent on top of the current exact maps  -> [N, moves, spatial_features]
      current, moves = self.maps(state.float()), path.shape[1]
      stacked = torch.cat([current[:, None].expand(-1, moves, -1, -1, -1), self.decoded_maps(path).sigmoid()], dim=2)  # [N, moves, 2 * families, 16, 16]
      spatial = self.map_encoder(stacked.flatten(0, 1)).unflatten(0, (len(state), moves))
    for move in range(path.shape[1]):
      step_parts = [path[:, move], actions[:, move]] + features + ([spatial[:, move]] if self.spatial_features else [])
      hidden = self.step(self.step_input(torch.cat(step_parts, dim=-1)), hidden)
      outputs.append(self.head(hidden))
    return torch.stack(outputs, dim=1)

  def map_loss(self, latent, state):
    """spatial only: the decoder reads every family's occupancy map from the real latent of the current frame (binary cross-entropy against the exact maps)"""
    return F.binary_cross_entropy_with_logits(self.decoded_maps(latent), self.maps(state.float()))

  def split(self, outputs):
    """outputs [..., outputs] -> (region logits per region [..., looks], numbers [..., families, 2], shape logits per family [..., shapes])"""
    regions = list(outputs[..., :sum(self.sizes)].split(self.sizes, dim=-1)) if self.sizes else []
    start = sum(self.sizes)
    numbers = outputs[..., start:start + 2 * len(self.templates)].unflatten(-1, (len(self.templates), 2))
    looks = list(outputs[..., start + 2 * len(self.templates):].split(self.templates, dim=-1)) if self.templates else []
    return regions, numbers, looks

  def losses(self, outputs, codes, numbers, shape_counts):
    """
    GETS:    outputs [N, moves, outputs]; the exact factors of the frames after each move: codes [N, moves, regions] (-1 = a look
             not in the codebook), numbers [N, moves, families, 2], shape_counts [N, moves, families, most shapes].
    DOES:    cross-entropy of every region's look, squared error of every family's count and area, cross-entropy of every
             family's shapes against its objects per shape (where it has objects and more than one shape).
    RETURNS: {"regions", "numbers", "looks"} -- the means (0 where there is nothing to predict).
    """
    regions, predicted_numbers, looks = self.split(outputs.float())
    zero = outputs.sum() * 0
    region_losses = [F.cross_entropy(logits.flatten(0, -2), codes[..., index].flatten(), ignore_index=-1) for index, logits in enumerate(regions) if (codes[..., index] >= 0).any()]
    look_losses = []
    for index, logits in enumerate(looks):
      counts = shape_counts[..., index, :logits.shape[-1]]
      present = counts.sum(dim=-1) > 0
      if logits.shape[-1] > 1 and present.any():
        target = counts / counts.sum(dim=-1, keepdim=True).clamp(min=1)
        look_losses.append(-(target * F.log_softmax(logits, dim=-1)).sum(dim=-1)[present].mean())
    return {"regions": torch.stack(region_losses).mean() if region_losses else zero, "numbers": (predicted_numbers - numbers).pow(2).mean(),
            "looks": torch.stack(look_losses).mean() if look_losses else zero}

  def mismatch(self, outputs, goal_codes, goal_numbers, goal_shape_counts):
    """
    GETS:    outputs [..., outputs]; the goal frame's exact factors: goal_codes [regions], goal_numbers [families, 2],
             goal_shape_counts [families, most shapes].
    DOES:    per region the probability that its look differs from the goal's, per family how far count and area are off
             (at most 1 each), per family with more than one shape the probability that its shape differs from the goal's
             where the goal has one of its objects. Positions are not compared: they are the latent distance's job, and a
             changer moving on its own track is not the planner's to steer.
    RETURNS: mismatch [...] -- units of "one factor surely different".
    """
    regions, numbers, looks = self.split(outputs.float())
    total = torch.zeros(outputs.shape[:-1], device=outputs.device)
    for index, logits in enumerate(regions):
      if goal_codes[index] >= 0:
        total = total + 1 - logits.softmax(dim=-1)[..., goal_codes[index]]
    total = total + (numbers - goal_numbers).abs().clamp(max=1).sum(dim=(-1, -2))
    for index, logits in enumerate(looks):
      counts = goal_shape_counts[index, :logits.shape[-1]]
      if logits.shape[-1] > 1 and counts.sum() > 0:
        total = total + 1 - (logits.softmax(dim=-1) * counts / counts.sum()).sum(dim=-1)
    return total
