"""
The representations the study compares, and one way to turn frames into each of them, shared by every experiment.

  name            run (models/lewm/)                                           what it is
  lewm            ls20_syn1000-no-l3_lewm_120k_1024-1734                       plain LeWM (one-step loss, SIGReg)
  sdt             ls20_syn1000-no-l3_rollout5_tc_delta_120k_1024-1756          S+D+T: rollout loss, TC-SIGReg, Delta-JEPA
  gscratch        ls20_gscratch_nograd_30k_1127-1101                           G-scratch: S+D+T + grid predictor on the layer-6 patches (30k)
  heads           ls20_gscratch_heads_30k_1127-1257                            G-scratch + discovered-fact heads with counterfactual frames (30k)
  gridonly        ls20_gridonly_mix_30k_1127-0125                              grid predictor trained on the frozen arm 5 encoder (30k)
  untrained       S+D+T's architecture with fresh random weights               what the architecture alone gives
Every model gives two views of a frame: "cls", the latent the CLS path makes (192 numbers), and "grid", the encoder's layer-6 patch tokens,
2 x 2 stacked into 64 places of 768 numbers. Models with a grid predictor normalise the grid as their planner sees it (GridPredictor.stack);
the others get the same stacking without normalisation (probes standardise their inputs anyway). Raw pixels are the reference without any
learning: per place its 8 x 8 pixels, one-hot over the 16 colours (1,024 numbers).
"""

from __future__ import annotations

import numpy as np
import torch

from master_thesis.paths import model_dir

RUNS = {"lewm": "ls20_syn1000-no-l3_lewm_120k_1024-1734", "sdt": "ls20_syn1000-no-l3_rollout5_tc_delta_120k_1024-1756",
        "gscratch": "ls20_gscratch_nograd_30k_1127-1101", "heads": "ls20_gscratch_heads_30k_1127-1257", "gridonly": "ls20_gridonly_mix_30k_1127-0125"}
LAYER = 6  # the grid predictor's layer in every grid model


def device() -> str:
  return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load(name: str, dev: str):
  """GETS: a name of RUNS or "untrained". RETURNS: (model in eval mode on dev, info from load_checkpoint)."""
  from hydra.utils import instantiate

  from master_thesis.evaluation.lewm_analysis import load_checkpoint

  if name != "untrained":
    return load_checkpoint(str(model_dir("lewm", RUNS[name]) / "weights.pt"), dev)
  model, info = load_checkpoint(str(model_dir("lewm", RUNS["sdt"]) / "weights.pt"), "cpu")  # the architecture and info of S+D+T ...
  torch.manual_seed(0)
  fresh = instantiate(__import__("json").loads((model_dir("lewm", RUNS["sdt"]) / "model_config.json").read_text()))  # ... with fresh weights
  return fresh.to(dev).eval(), info


@torch.no_grad()
def encode(model, img_size: int, frames, dev: str, batch: int = 128):
  """
  GETS:    a model from load(); its image size (info["img_size"]); frames [N, 4096] uint8; the device.
  RETURNS: cls [N, 192] float32 and grid [N, 64, 768] float16 (module docstring), as numpy arrays.
  """
  from master_thesis.training.lewm import ArcGridToPixels

  to_pixels, has_grid = ArcGridToPixels(img_size), getattr(model, "grid_predictor", None) is not None
  cls, grid = [], []
  for start in range(0, len(frames), batch):
    pixels = to_pixels(torch.as_tensor(np.asarray(frames[start:start + batch]), device=dev)).float()  # [B, 3, img, img]
    output = model.encoder(pixels, interpolate_pos_encoding=True, output_hidden_states=True)
    cls.append(model.projector(output.last_hidden_state[:, 0]).float().cpu().numpy())  # the CLS latent, as JEPA.encode makes it
    tokens = output.hidden_states[LAYER][:, 1:]  # [B, 256, 192] without the CLS token
    if has_grid:
      stacked = model.grid_predictor.stack(tokens)  # normalised, as the planner sees it
    else:
      stacked = tokens.reshape(-1, 8, 2, 8, 2, 192).permute(0, 1, 3, 2, 4, 5).reshape(-1, 64, 768)  # the same 2 x 2 stacking, not normalised
    grid.append(stacked.to(torch.float16).cpu().numpy())
  return np.concatenate(cls), np.concatenate(grid)


def pixel_places(frames):
  """GETS: frames [N, 4096] uint8. RETURNS: per place its 8 x 8 pixels one-hot over 16 colours [N, 64, 1024] uint8 (raw pixels, no learning)."""
  places = np.asarray(frames).reshape(-1, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)  # [N, place, its 64 pixels]
  return (places[..., None] == np.arange(16)).reshape(len(places), 64, 1024).astype(np.uint8)


def place_classes(maps):
  """GETS: object maps [N, 4096] (class per pixel). RETURNS: per place the classes of its 8 x 8 pixels [N, 64, 64], in the same place order as the grid."""
  return np.asarray(maps).reshape(-1, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)


@torch.no_grad()
def imagine(model, start_grids, actions, dev: str, batch: int = 256):
  """
  GETS:    a grid model; start_grids [N, 64, 768] (normalised, from encode); actions [N, K] ARC action ids (1-4) taken from there; the device.
  DOES:    the grid predictor imagines K moves ahead, each step from its own previous prediction (as the planner does).
  RETURNS: the imagined grids [N, K, 64, 768] float16.
  """
  from master_thesis.training.lewm import ArcActionEncoding

  encode_action, out = ArcActionEncoding(), []
  for start in range(0, len(start_grids), batch):
    ids = torch.as_tensor(np.asarray(actions[start:start + batch]), dtype=torch.float32)
    moves = model.action_encoder(encode_action(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(dev))  # [B, K, 192]
    grids = torch.as_tensor(np.asarray(start_grids[start:start + batch]), device=dev).float()[:, None]
    out.append(model.rollout_grid(grids, moves, model.grid_predictor.num_frames).to(torch.float16).cpu().numpy())
  return np.concatenate(out)
