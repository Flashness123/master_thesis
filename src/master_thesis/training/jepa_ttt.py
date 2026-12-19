"""
JEPA-TTT (Zhang et al. 2026, arXiv:2610.00722) for a trained LeWM: keep training the predictor while the agent plays a
level, on the transitions it plays there ("test-time training"), so the model adapts to dynamics it has never seen, e.g.
the changers moving on tracks in real levels 5-7.

As in the paper (Algorithm 1, Eq. 4, Table 2), only the predictor side learns, with two adaptations to our models:
  trained      the predictor and the prediction projection. The paper also trains the action encoder; here
               that is off by default: its shifts change what an action means (rotated or delayed ctions), 
               in our tested environments a move keeps its meaning in every level and only the state's dynamics change
  frozen       the encoder and its projector
  loss         the run's own prediction loss, for the CLS ViT architecture its the rollout loss and for the GRID on eits the grid loss
  persistence  predictor, optimizer state and buffer carry over every attempt in the level; the next level gets a new TestTimeTrainer
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from master_thesis.training.lewm import ArcActionEncoding, ArcGridToPixels, arc_colours


def prediction_objective(train_config) -> dict:
  """
  reads which prediction losses the run was trained with 
  """
  from omegaconf import OmegaConf

  config = OmegaConf.load(train_config)
  select = lambda key, default: OmegaConf.select(config, key, default=default)
  rollout = bool(select("extensions.rollout_loss", False))
  return {"history_size": int(config.wm.history_size),
          "one_step": float(select("loss.one_step.weight", 1.0)) if bool(select("extensions.one_step_loss", True)) else None,
          "rollout": {"weight": float(config.loss.rollout.weight), "context": int(select("loss.rollout.context", 1)), "num_preds": int(config.wm.num_preds),
                      "discount": float(config.loss.rollout.discount)} if rollout else None,
          "grid": {"weight": float(select("loss.patch.weight", 1.0))} if bool(select("extensions.patch_joint", False)) else None}  # grid models: the weight of their grid loss (patch_loss)


class TestTimeTrainer:
  """
  observe() encodes every played frame once with the frozen encoder
  update() takes one AdamW step of the run's prediction loss (grid models: its grid loss) on a random batch of windows from everything stored so far
  """

  def __init__(self, model, img_size: int, objective: dict, train_action_encoder: bool = False, lr: float = 5e-5, weight_decay: float = 1e-3, batch: int = 64, clip: float = 1.0, seed: int = 0):
    if objective["one_step"] is None and objective["rollout"] is None:
      raise ValueError("the objective has no prediction loss")
    self.model = copy.deepcopy(model).eval()  # eval mode for good: dropout off, BatchNorm statistics fixed (the paper: trainable modules run in eval mode)
    self.model.requires_grad_(False)
    if objective["grid"] is not None:  # grid models: only the grid predictor, the one the planner imagines with (module docstring)
      trainable = [self.model.grid_predictor]
    else:  # encoder and projector always stay frozen
      trainable = [self.model.predictor, self.model.pred_proj] + ([self.model.action_encoder] if train_action_encoder else [])
    for module in trainable:
      module.requires_grad_(True)
    self.parameters = [parameter for module in trainable for parameter in module.parameters()]
    self.optimizer = torch.optim.AdamW(self.parameters, lr=lr, weight_decay=weight_decay)
    self.device = next(self.model.parameters()).device
    self.to_pixels, self.encode_action = ArcGridToPixels(img_size, arc_colours(self.model)), ArcActionEncoding()  # the training's preprocessing of grids and actions
    self.objective, self.batch, self.clip = objective, batch, clip
    rollout = objective["rollout"]
    self.frames = max(objective["history_size"] + 1 if objective["one_step"] is not None else 0, rollout["context"] + rollout["num_preds"] if rollout else 0)  # as training/lewm.py build_dataset: 4 for the one-step loss, 8 for the rollout loss
    self.generator = torch.Generator().manual_seed(seed)
    self.pieces = []  # one entry per continuous piece of play: {"states": every frame encoded (latent, or grid for grid models), "actions": the action id taken in each frame but the last}
    self.windows = []  # (piece, first frame) of every training window: `frames` frames in a row of one piece
    self.losses = []

  @torch.no_grad()
  def encode(self, grid):
    """
    One grid [4096] or [64, 64] -> its latent [192] (grid models: its normalised grid [64, 768]) from the frozen encoder. Each frame is encoded once: the encoder never changes
    """
    pixels = self.to_pixels(torch.as_tensor(np.asarray(grid).reshape(1, -1), device=self.device))  # [1, 3, img, img]
    if self.objective["grid"] is not None:
      return self.model.encode_grid(pixels)[0]  # grid models: the grid of layer-6 patch tokens, 2 x 2 stacked and normalised, as the planner sees it
    return self.model.encode({"pixels": pixels[:, None]})["emb"][0, 0]  # the encoder expects a time axis: here one frame

  def observe(self, grid, action: int, next_grid, new_attempt: bool = False):
    """
    stores next_grid encoded (and grid when on starts) and the action
    """
    if new_attempt or not self.pieces:
      self.pieces.append({"states": [self.encode(grid)], "actions": []})
    piece = self.pieces[-1]
    piece["actions"].append(int(action))
    piece["states"].append(self.encode(next_grid))
    if len(piece["states"]) >= self.frames:  # the newest `frames` frames form a window
      self.windows.append((len(self.pieces) - 1, len(piece["states"]) - self.frames))

  def update(self):
    """
    one optimizer step on `batch` windows drawn uniformly from all stored ones (no window twice in a batch), with the run's prediction loss: one-step, rollout or grid
    """
    if len(self.windows) < self.batch:
      return None
    chosen = [self.windows[index] for index in torch.randperm(len(self.windows), generator=self.generator)[:self.batch].tolist()]
    latents = torch.stack([torch.stack(self.pieces[piece]["states"][first:first + self.frames]) for piece, first in chosen])  # z_0 .. z_(frames-1) of every window  [B, frames, 192] (grid models: their grids  [B, frames, 64, 768])
    ids = torch.tensor([self.pieces[piece]["actions"][first:first + self.frames - 1] for piece, first in chosen], dtype=torch.float32)  # the action taken in each frame but the last  [B, frames - 1]
    actions = self.model.action_encoder(self.encode_action(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(self.device))  # [id, x, y] -> LeWM's 9 numbers -> action latents  [B, frames - 1, 192]
    history_size, loss = self.objective["history_size"], 0.0
    if self.objective["grid"] is not None:  # grid models: the grid loss alone, as training/lewm.py computes it (patch_loss)
      grids, context, steps, discount = latents, self.objective["rollout"]["context"], self.objective["rollout"]["num_preds"], self.objective["rollout"]["discount"]  # context: real frames before the targets (3); steps: 5
      targets = grids[:, context:context + steps]  # the frozen encoder's real grids of frames 3 .. 7, the same for every start length  [B, 5, 64, 768]
      # from the last 1, 2, ..., context real grids, the grids of frames 3 .. 7 along the moves taken, each from the previous imagined one; squared error per step, averaged over windows, places and numbers  [5] per start length
      errors = [(self.model.rollout_grid(grids[:, context - real:context], actions[:, context - real:context + steps - 1], self.model.grid_predictor.num_frames) - targets).pow(2).mean(dim=(0, 2, 3)) for real in range(1, context + 1)]
      weights = discount ** torch.arange(steps, device=self.device, dtype=torch.float32)  # 1, 0.95, 0.95², ...: later steps count a little less
      loss = self.objective["grid"]["weight"] * sum((weights / weights.sum() * error).sum() for error in errors) / context  # normalized as in training
    if self.objective["one_step"] is not None and self.objective["grid"] is None:
      predictions = self.model.predict(latents[:, :history_size], actions[:, :history_size])  # position j predicts z_(j+1) from the real z_0 .. z_j
      loss = loss + self.objective["one_step"] * (predictions - latents[:, 1:history_size + 1]).pow(2).mean()  # squared error averaged over windows, positions and the 192 numbers
    if self.objective["rollout"] is not None and self.objective["grid"] is None:
      context, num_preds, discount = (self.objective["rollout"][key] for key in ("context", "num_preds", "discount"))
      targets = latents[:, context:context + num_preds]  # the same num_preds targets for every start length  [B, num_preds, 192]
      weights = discount ** torch.arange(num_preds, device=self.device, dtype=torch.float32)  # discount^(k-1)
      errors = [(self.model.predict_rollout(latents[:, context - real:context], actions[:, context - real:context + num_preds - 1], history_size) - targets).pow(2).mean(dim=(0, 2)) for real in range(1, context + 1)]  # per start length: error of each step  [num_preds]
      loss = loss + self.objective["rollout"]["weight"] * sum((weights / weights.sum() * error).sum() for error in errors) / context  # normalized as in training: the scale of a single-step error
    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(self.parameters, self.clip)
    self.optimizer.step()
    self.losses.append(loss.item())
    return self.losses[-1]
