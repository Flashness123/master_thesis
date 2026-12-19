#TODO: Make bit process 64 x 64
#      Do we have to set action_input_dim?
import os
import json
import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
from stable_pretraining import data as dt
from functools import partial
from pathlib import Path
from PIL import Image
from tensorboard.compat.proto.summary_pb2 import Summary
from torchvision.ops import sigmoid_focal_loss
from master_thesis.models.lewm import SIGReg
from master_thesis.paths import model_dir, stablewm_home, timestamp
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import TensorBoardLogger
from master_thesis.evaluation.world_model_metrics import grid_metrics, world_model_metrics


class PlanningEvaluation(Callback):
  """
  Every `every_steps` optimizer steps: evaluate the current model in the real ARC game along the human solutions of planning.dataset
  (evaluation/arc_policies.py, metrics in evaluation/world_model_metrics.py):
    planning/*    can the planner reach single human states (goal_steps after the level start)?
    waypoints/*   can it complete levels, planning from waypoint to waypoint (every waypoint_every-th human state)?
    next_state/*  how well does the model predict the next state of every action (next_state_metrics)? Once for the levels
                  in the training data (_train_levels) and once for the others (_held_out)
  The GIFs of planning/* and waypoints/* go to models/lewm/<run>/planning/step<N>/ and into TensorBoard (tab IMAGES).
  """

  def __init__(self, model, folder: Path, every_steps: int, settings: dict, trained_levels: set):
    self.model = model  # the JEPA (not the spt.Module wrapper)
    self.folder = folder  # models/lewm/<run>/planning: GIFs per evaluation
    self.every_steps = every_steps
    self.goal_steps = settings.pop("goal_steps")  # planning/* only
    self.waypoint_every = settings.pop("waypoint_every")  # waypoints/* only; also how far ahead the goal of next_state/* lies
    self.settings = settings  # dataset, levels, episodes_per_level, samples, ... from the config
    self.trained_levels = trained_levels  # levels in the training data; next_state/* reports the others as held out
    self.to_pixels = ArcGridToPixels(224)  # the planner's preprocessing (LewmRolloutPlanner's default img_size)
    self.next_states = None  # real outcome of every action along the solutions: played at the first evaluation, the same afterwards

  def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
    step = trainer.global_step
    if step == 0 or step % self.every_steps:
      return

    # imported here so training does not depend on the ARC game
    from master_thesis.evaluation.arc_policies import evaluate_planning, evaluate_waypoints, next_state_targets
    from master_thesis.evaluation.world_model_metrics import next_state_metrics, planning_metrics, waypoint_metrics

    gif_dir = self.folder / f"step{step}"
    device = pl_module.device
    was_training = self.model.training
    self.model.eval()  # planning must be deterministic (the predictor has dropout)
    try:
      metrics = planning_metrics(evaluate_planning(self.model, goal_steps=self.goal_steps, gif_dir=gif_dir / "goals", device=str(device), **self.settings))
      metrics.update(waypoint_metrics(evaluate_waypoints(self.model, waypoint_every=self.waypoint_every, gif_dir=gif_dir / "waypoints", device=str(device), **self.settings)))
      pl_module.log_dict({name: value for name, value in metrics.items() if value == value}, on_step=True, on_epoch=False, batch_size=1)  # next to train/* and val/* in the same TensorBoard; drop NaN (e.g. no distance measured)

      writer = next(logger for logger in trainer.loggers if isinstance(logger, TensorBoardLogger)).experiment  # stable-pretraining adds its own CSV logger next to ours
      for path in sorted(gif_dir.glob("*/*.gif")):  # the GIFs just written (goals/, waypoints/), as animations in TensorBoard (tab IMAGES shows GIFs as they are)
        width, height = Image.open(path).size
        tag = f"{path.parent.name}/{path.stem.rsplit('_', 1)[0]}"  # goals/... or waypoints/..., without the outcome (_reached/_completed/...), so one episode keeps one slider over all steps
        image = Summary.Image(height=height, width=width, colorspace=3, encoded_image_string=path.read_bytes())  # the file itself; add_video would need moviepy (breaks on the pygame install)
        writer._get_file_writer().add_summary(Summary(value=[Summary.Value(tag=tag, image=image)]), step)

      # next_state/*: the goal of each state is the next waypoint, waypoint_every states later
      if self.next_states is None:  # the real outcomes do not depend on the model, so the game is played only once
        self.next_states = next_state_targets(dataset=self.settings["dataset"], levels=self.settings["levels"], goal_ahead=self.waypoint_every)
      held_out = torch.tensor([level not in self.trained_levels for level in self.next_states["levels"].tolist()])
      with torch.no_grad():
        encode = lambda grids: torch.cat([self.model.encode({"pixels": self.to_pixels(grids[i:i + 256].to(device))[:, None]})["emb"][:, 0] for i in range(0, len(grids), 256)])  # [frames, 4096] -> [frames, 192], 256 at a time (a multiple of 4, so two blocked moves of one state are encoded together and tie exactly)
        actions = self.model.action_encoder(torch.eye(self.next_states["outcomes"].shape[1], 9, device=device)[:, None])[:, 0]  # ACTION1..4 as the planner encodes them (one-hot, x = y = 0)  [4, 192]
        for group, selected in (("train_levels", ~held_out), ("held_out", held_out)):
          if selected.any():
            states, outcomes, goals = (torch.as_tensor(self.next_states[key])[selected] for key in ("states", "outcomes", "goals"))
            group_metrics = next_state_metrics(self.model, encode(states), actions, encode(outcomes.flatten(0, 1)).unflatten(0, outcomes.shape[:2]), encode(goals))
            pl_module.log_dict({f"next_state/{name}_{group}": value for name, value in group_metrics.items() if value == value}, on_step=True, on_epoch=False, batch_size=1)  # drop NaN (spearman of a group without any order)
    except Exception as error:  # a failing evaluation must not end a long training run
      print(f"Planning evaluation at step {step} failed: {error!r}")
    finally:
      self.model.train(was_training)


class SaveCheckpointEvery(Callback):
  """Every `every_steps` optimizer steps, save a full checkpoint (resumable) and the plain model weights."""

  def __init__(self, model, folder: Path, every_steps: int):
    self.model = model  # the JEPA (not the spt.Module wrapper)
    self.folder = folder  # models/lewm/<run>/checkpoints
    self.every_steps = every_steps

  def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
    step = trainer.global_step  # optimizer steps done so far (one per batch)
    if step > 0 and step % self.every_steps == 0:
      trainer.save_checkpoint(self.folder / f"step{step}.ckpt")  # model, optimizer, lr schedule, step counter (for resuming later)
      torch.save(self.model.state_dict(), self.folder / f"weights_step{step}.pt")  # loadable like weights.pt


class ArcGridToPixels:  # ARC: flattened colour grid → the ViT's input image: normalized RGB, or one channel per colour ID (as WARC)
  """
  Convert an ARC-AGI-3 categorical 64x64 grid into the image the ViT encoder reads.

  GETS:    grids [T, 4096] uint8, straight from the Lance `grid` column (float32 in datasets written before 20.10.26).
           T = 4 during LeWM training (one 4-state window), T = 1 in ppo.py.
           Each value is a colour INDEX 0..15; .long() below makes both dtypes the same indices.
           colours -- "rgb": every cell its palette colour, 3 channels, as LeWM's images (the default). "ids": every cell its colour ID,
                      16 channels with a 1 in the channel of its colour and 0 elsewhere: WARC's one-hot input (models/warc/model.py
                      _patch_tokens), so no two colours start alike (in RGB the palette's 6 greys lie on one line). A run's choice is
                      its config's colours (train/arc_lewm_scaled.yaml: ids); arc_colours(model) reads it off a loaded model.
  DOES:    rgb: index -> RGB via a fixed 16-colour palette, resize 64 -> img_size (nearest,
           so no new colours are invented), then ImageNet-normalize.
           ids: index -> one-hot over the 16 colours, resize 64 -> img_size (nearest), not normalized (WARC feeds plain 0/1).
  RETURNS: pixels [T, 3, img_size, img_size] (rgb) or [T, 16, img_size, img_size] (ids) float32, ready for JEPA.encode's ViT.
  """

  def __init__(self, img_size: int, colours: str = "rgb"):
    if colours not in ("rgb", "ids"):
      raise ValueError(f"colours must be 'rgb' or 'ids', got {colours!r}")
    self.img_size, self.colours = img_size, colours

    # Official ARC-AGI-3 display palette.
    self.palette = torch.tensor(
      [
        [255, 255, 255],  # 0
        [204, 204, 204],  # 1
        [153, 153, 153],  # 2
        [102, 102, 102],  # 3
        [51, 51, 51],  # 4
        [0, 0, 0],  # 5
        [229, 58, 163],  # 6
        [255, 123, 204],  # 7
        [249, 60, 49],  # 8
        [30, 147, 255],  # 9
        [136, 216, 241],  # 10
        [255, 220, 0],  # 11
        [255, 133, 27],  # 12
        [146, 18, 49],  # 13
        [79, 204, 48],  # 14
        [163, 86, 214],  # 15
      ],
      dtype=torch.float32,
    ) / 255.0  # scale 0..255 -> 0..1

    self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, ).view(1, 3, 1, 1)  # ImageNet per-channel mean, shaped to broadcast over [T, 3, H, W]
    self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, ).view(1, 3, 1, 1)  # ImageNet per-channel std (conventional for ViTs; the ViT isn't pretrained here, so it's just a fixed scaling)

  def __call__(self, grids: torch.Tensor, ) -> torch.Tensor:  # grids: [T, 4096] uint8 from Lance, float32 in older datasets (T = 4 in training, 1 in ppo.py)

    if grids.shape[-1] != 64 * 64:
      raise ValueError(f"Expected flattened ARC grids with 4096 values, got shape {tuple(grids.shape)}")

    grids = grids.long().reshape(-1, 64, 64, )

    if torch.any((grids < 0) | (grids > 15)):
      raise ValueError("ARC grid contains values outside 0..15")

    if self.colours == "ids":  # WARC's input: one 0/1 channel per colour
      pixels = F.one_hot(grids, len(self.palette)).permute(0, 3, 1, 2).float()  # [T, 64, 64] indices -> [T, 16, 64, 64]
      return F.interpolate(pixels, size=(self.img_size, self.img_size, ), mode="nearest", )  # img_size 64 (the scaled model): one pixel per cell, unchanged

    palette = self.palette.to(grids.device)

    pixels = palette[grids]  #[T,64,64] indices -> [T,64,64,3] RGB

    pixels = pixels.permute(0, 3, 1, 2, )  # [T, H, W, RGB] -> [T, RGB, H, W]

    pixels = F.interpolate(pixels, size=(self.img_size, self.img_size, ), mode="nearest", )  #resize 64 -> img_size 224  #   mode="nearest" on PURPOSE: bilinear would blend neighbouring cells into colours that are not in the palette, corrupting the categorical structure. Nearest just enlarges pixels.

    mean = self.mean.to(pixels.device)
    std = self.std.to(pixels.device)

    return (pixels - mean) / std  # normalized [T, 3, 224, 224]

def arc_colours(model) -> str:  # the cell input a trained model's ViT reads, for ArcGridToPixels: "ids" if it has 16 input channels (trained with colours: ids), else "rgb" (also models without an HF ViT, as DINO-WM's DINOv2)
  return "ids" if getattr(getattr(getattr(model, "encoder", None), "config", None), "num_channels", 3) == 16 else "rgb"

class ArcActionEncoding:  # ARC: [id, x, y] → 9-D vector (7-way one-hot + normalized x + normalized y)
  """
  Turn one episode's raw actions into the fixed-width vector the action encoder expects.

  GETS:    actions [..., 3] = [action_id, x, y] from the Lance `action` column, as float.
           action_id: 1..7 real ARC actions; 0 is the boundary/dummy on an episode's last state.
           x, y: only meaningful for the click action (id 6); -1 otherwise; 0..63 for a click.
  DOES:    id -> 7-way one-hot; boundary (id 0) -> all zeros; append x/63, y/63 (only for clicks).
  RETURNS: [..., 9] float32 = 7 one-hot dims + normalized x + normalized y.
  """

  def __call__(self, actions: torch.Tensor, ) -> torch.Tensor:

    if actions.shape[-1] != 3:
      raise ValueError(f"Expected ARC actions with shape (..., 3), got {tuple(actions.shape)}")

    action_ids = actions[..., 0, ].long()  # .long(): needed for one_hot and for == comparisons below
    x = actions[..., 1, ]
    y = actions[..., 2, ]

    boundary = (action_ids == 0)  # the synthetic end-of-episode action
    valid = (boundary | ((action_ids >= 1) & (action_ids <= 7)))
    if not torch.all(valid):
      raise ValueError("ARC action IDs must be 0..7")

    safe_ids = torch.where(boundary, torch.ones_like(action_ids), action_ids, )
    one_hot = F.one_hot(safe_ids - 1, num_classes=7, ).float()  # id 1 -> [1,0,..], id 7 -> [..,0,1]

    # Now erase the fake one-hot we gave the boundary: (~boundary) is 0 there, 1 elsewhere.
    # unsqueeze(-1) so the [...,1] mask broadcasts over the 7 one-hot columns.
    one_hot = one_hot * (~boundary).unsqueeze(-1)

    is_click = (action_ids == 6)
    if torch.any(is_click & ((x < 0) | (x > 63) | (y < 0) | (y > 63))):
      raise ValueError("ACTION6 coordinates must be in 0..63")

    x_normalized = torch.where(is_click, x / 63.0, torch.zeros_like(x), )
    y_normalized = torch.where(is_click, y / 63.0, torch.zeros_like(y), )

    return torch.cat([one_hot, x_normalized.unsqueeze(-1), y_normalized.unsqueeze(-1), ], dim=-1, )  # --- assemble the 9-D vector: [7 one-hot | x/63 | y/63] ---

class ZScoreNormalizer:  # benchmarks: continuous actions → z-scores (LeWM's utils.ZScoreNormalizer, a class so DataLoader workers can pickle it)
  """
  GETS:    actions [S, action_dim], the raw actions of a window's S = T * frameskip environment steps (before they are grouped per frame).
  DOES:    (action - mean) / std per number, with the mean and std of the whole dataset (as LeWM). An episode's last action is NaN
           in LeWM's data (there is no step after it) and stays NaN; lewm_forward sets it to 0 and leaves it out of the action loss.
  RETURNS: [S, action_dim] float32.
  """

  def __init__(self, mean, std):
    self.mean = mean
    self.std = std

  def __call__(self, x):
    return ((x - self.mean) / self.std).float()

class FrameChanges:  # both: raw frames → what every move of the window changes (targets of the grid change loss and Delta-JEPA's visible moves)
  """
  Read off the frames, before they become the ViT's input, what each move of a window changes.

  GETS:    sample -- one window; its frames under source: ARC "grid" [T, 4096] colour indices, images "pixels" [T, 3, H, W] uint8.
           places_side -- the grid predictor's places per side (8; the scaled model 32: places of 2 x 2 cells).
  DOES:    per move t -> t+1 (frame t to the next frame of the window, frameskip environment steps later) marks every cell/pixel that
           differs, a pixel by more than tolerance in one of its colour channels (ARC grids are exact: tolerance 0). A place of the grid
           predictor's 8 x 8 grid changes if any of its cells/pixels does (ARC: 8 x 8 cells, a 224 image: 28 x 28 pixels). A move is
           visible if more than min_changed cells/pixels changed (in ls20 a blocked move changes only the step counter, <= 10 cells).
  RETURNS: the sample with "visible_change" [T] bool and "place_changes" [T, places_side^2] float added (today [T, 64]); row t is the move
           after frame t, the window's last frame has no move after it in the window (False / zeros, never used).
  """

  def __init__(self, source: str, tolerance: int, min_changed: int, places_side: int = 8):
    self.source = source  # "grid" (ARC) or "pixels" (images)
    self.tolerance = tolerance
    self.min_changed = min_changed
    self.places_side = places_side

  def __call__(self, sample: dict) -> dict:
    frames = sample[self.source]
    if self.source == "grid":
      changed = frames[1:].reshape(-1, 64, 64) != frames[:-1].reshape(-1, 64, 64)  # [T-1, 64, 64] the cells each move changes
    else:
      changed = (frames[1:].int() - frames[:-1].int()).abs().amax(dim=1) > self.tolerance  # [T-1, H, W] the pixels each move changes (in any colour channel)
    visible = changed.flatten(1).sum(dim=1) > self.min_changed  # [T-1]
    places = F.adaptive_max_pool2d(changed[:, None].float(), self.places_side).flatten(1)  # [T-1, 64] whether any cell/pixel of the place changed, places row by row
    sample["visible_change"] = torch.cat([visible, visible.new_zeros(1)])
    sample["place_changes"] = torch.cat([places, places.new_zeros(1, places.shape[1])])
    return sample

def build_dataset(cfg: DictConfig):  # opens the data as fixed-length windows and attaches the transforms
  """
  Open one dataset (ARC Lance table or a benchmark's HDF5 file) as overlapping fixed-length windows and wire the transforms onto it.

  GETS:    cfg -- the resolved Hydra config. Uses cfg.data.* (which table, frameskip, which columns, type: arc | image, action_type:
           categorical | continuous, changes: thresholds of FrameChanges), the window length (from extensions.rollout_loss and cfg.wm), cfg.img_size.
  DOES:    load_dataset gives a windowed view of the table; then attach the per-sample transforms:
             FrameChanges          -- what each move changes, from the raw frames (both types)
             frames                -- ARC: ArcGridToPixels; images: LeWM's preprocessing (ImageNet-normalised, resized to img_size)
             actions               -- categorical: ArcActionEncoding; continuous: ZScoreNormalizer with the dataset's mean and std (LeWM)
           then record the action sizes back into cfg.
  RETURNS: a stable-worldmodel dataset whose __getitem__ yields one window, AFTER the transforms:
             ARC:    {"pixels":[T,3,224,224], "action":[T,9], "grid":[T,4096], "visible_change":[T], "place_changes":[T,64]}
             images: {"pixels":[T,3,224,224], "action":[T,frameskip*action_dim], "visible_change":[T], "place_changes":[T,64]}
           (T = 4 for LeWM's one-step loss, 8 with the rollout loss.) SIDE EFFECT: sets cfg.model.action_encoder.input_dim and
           cfg.model.action_decoder.output_dim; continuous: also cfg.data.action_mean / action_std (saved with the run, the planner
           normalises its actions with them).
  """
  if cfg.data.type not in ("arc", "image"):
    raise ValueError(f"Unsupported data type: {cfg.data.type!r}; expected 'arc' (colour grids) or 'image' (camera frames)")
  if (cfg.data.type, cfg.data.action_type) not in (("arc", "categorical"), ("image", "continuous")):  # the two kinds of data we have; another needs its own action encoding
    raise ValueError(f"Unsupported data: type {cfg.data.type!r} with action_type {cfg.data.action_type!r}")

  # Frames per sample. LeWM's one-step loss: history_size + 1 = 4 (3 context frames + 1 more target).
  # Rollout loss (Semigroup-JEPA): loss.rollout.context + num_preds = 8 (up to 3 real frames + K imagined steps); with both on, the one-step loss uses the first 4.
  window = cfg.loss.rollout.context + cfg.wm.num_preds if cfg.extensions.rollout_loss else cfg.wm.history_size + 1
  dataset_name = cfg.data.name
  dataset = swm.data.load_dataset(dataset_name, transform=None,  # The windowing call (stable-worldmodel, not our code). num_steps=4 means every sample is 4 frames of ONE episode, frameskip environment steps apart; consecutive windows overlap (slide by 1 step). This is why a 41-state ARC episode yields 38 windows. ARC: frameskip=1 (one ARC step = one transition); benchmarks: 5 as LeWM, the frame's action is then the frameskip actions up to the next frame.
                                  frameskip=cfg.data.frameskip,
                                  num_steps=window,
                                  keys_to_load=list(cfg.data.keys_to_load), )

  arc = cfg.data.type == "arc"
  places_side = OmegaConf.select(cfg, "model.grid_predictor.patches", default=16) // OmegaConf.select(cfg, "model.grid_predictor.stack", default=2)  # the grid predictor's places per side (8; scaled 32); saved configs without one: 8
  changes = FrameChanges(source="grid" if arc else "pixels", tolerance=cfg.data.changes.tolerance, min_changed=cfg.data.changes.min_changed, places_side=places_side)  # first: it reads the raw frames
  if arc:
    frame_transform = dt.transforms.WrapTorchTransform(ArcGridToPixels(cfg.img_size, OmegaConf.select(cfg, "colours", default="rgb")), source="grid", target="pixels", )  # [4096]->[3,224,224] (colours ids: [16,img,img])
  else:  # LeWM's get_img_preprocessor: uint8 -> float in [0, 1], ImageNet-normalised, resized to img_size
    frame_transform = dt.transforms.Compose(dt.transforms.ToImage(**dt.dataset_stats.ImageNet, source="pixels", target="pixels"), dt.transforms.Resize(cfg.img_size, source="pixels", target="pixels"))
  if cfg.data.action_type == "categorical":
    action_transform = dt.transforms.WrapTorchTransform(ArcActionEncoding(), source="action", target="action", )  # [3]->[9]
    action_input_dim, action_output_dim = 9, 7  # in: 7 action one-hot + x + y; Delta-JEPA names one of ACTION1..ACTION7
  else:  # LeWM's get_column_normalizer: the mean and std of every number over the whole dataset, without the NaN actions at the episode ends
    actions = torch.as_tensor(dataset.get_col_data("action")).float()
    actions = actions[~actions.isnan().any(dim=1)]
    mean, std = actions.mean(dim=0, keepdim=True), actions.std(dim=0, keepdim=True)
    action_transform = dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source="action", target="action")
    action_input_dim = action_output_dim = cfg.data.frameskip * dataset.get_dim("action")  # all actions up to the next frame side by side (LeWM); Delta-JEPA reconstructs all of them
    with open_dict(cfg):
      cfg.data.action_mean, cfg.data.action_std = mean[0].tolist(), std[0].tolist()
  dataset.transform = dt.transforms.Compose(changes, frame_transform, action_transform)  # run them in order for every item

  with open_dict(cfg):
    cfg.model.action_encoder.input_dim = action_input_dim
    if "action_decoder" in cfg.model:  # the saved config of a run without Delta-JEPA has none (environments/evaluate.py rebuilds its split)
      cfg.model.action_decoder.output_dim = action_output_dim

  print(f"Dataset: {dataset_name}")
  print(f"Samples: {len(dataset)}")  # number of windows across ALL episodes
  print(f"Action encoder input: {action_input_dim}")
  return dataset

def build_dataloaders(dataset, cfg: DictConfig):
  """
  Split the windows into train/val/test and build the three DataLoaders.
  !!! We split by episodes not by wondows so episodes must be genuinely independent for this to work !!!

  GETS:    dataset -- the windowed Lance view from build_dataset; cfg for split fractions,
           loader settings, seed, and the sampling block.
  DOES:    split by EPISODE (never by window, so no window straddles two splits and no episode
           leaks across them); map every window to its episode's split; build loaders. The train
           loader uses build_arc_sampler (level/success-weighted) instead of plain shuffling.
  RETURNS: (train_loader, val_loader, test_loader).
  """
  train_fraction = cfg.train_split
  val_fraction = cfg.val_split

  if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
    raise ValueError("train_split and val_split must be positive and sum to less than 1")

  episode_ids = sorted({episode for episode, _ in dataset.clip_indices})   # clip_indices is stable-worldmodel's list of (episode, start-in-episode) for every window. An episode shorter than num_steps (e.g. a 3-state episode) yields NO windows and is silently absent here
  # Split on episodes, not windows: two overlapping windows of one episode share 3 of 4 states,
  # so putting them in different splits would leak train info into val/test.
  generator = torch.Generator().manual_seed(cfg.seed)
  order = torch.randperm(len(episode_ids), generator=generator).tolist()  # the same window can appear multiple times in one epoch, and some windows may not appear at all
  episode_ids = [episode_ids[index] for index in order]

  num_train = int(len(episode_ids) * train_fraction)
  num_val = int(len(episode_ids) * val_fraction)
  num_test = len(episode_ids) - num_train - num_val

  if min(num_train, num_val, num_test) < 1:
    raise ValueError("Not enough eligible episodes for these split proportions")

  episode_groups = (episode_ids[:num_train], episode_ids[num_train:num_train + num_val], episode_ids[num_train + num_val:], )

  # Map each episode to one split: 0=train, 1=val, 2=test.
  episode_to_split = {}
  for split_index, episodes in enumerate(episode_groups):
    for episode in episodes:
      episode_to_split[episode] = split_index

  # Assign every window according to its episode.
  window_groups = [[], [], []]
  for window_index, (episode, _) in enumerate(dataset.clip_indices):
    split_index = episode_to_split[episode]
    window_groups[split_index].append(window_index)

  train_set, val_set, test_set = [torch.utils.data.Subset(dataset, indices) for indices in window_groups]

  for name, episodes, indices in zip(("train", "val", "test"), episode_groups, window_groups):
    print(f"{name}: {len(episodes)} episodes, {len(indices)} windows")
  loader_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
  sampling_cfg = cfg.get("sampling")

  if sampling_cfg is not None:
    sampler = build_arc_sampler(dataset=dataset, train_indices=window_groups[0], success_probability_sampling=sampling_cfg.success_probability_sampling, seed=int(cfg.seed) + 1, )
    train_loader_cfg = dict(loader_cfg)
    train_loader_cfg.pop("shuffle", None)  # a sampler and shuffle=True are mutually exclusive in DataLoader
    train_loader = torch.utils.data.DataLoader(train_set, **train_loader_cfg, sampler=sampler, generator=generator, )
  else:
    train_loader = torch.utils.data.DataLoader(train_set, **loader_cfg, generator=generator, )

  eval_loader_cfg = dict(loader_cfg)
  eval_loader_cfg["shuffle"] = False
  eval_loader_cfg["drop_last"] = False

  # Shuffled so each batch mixes episodes; otherwise batch statistics (SIGReg, batch_latent_std) are inflated by consecutive windows of one episode.
  val_loader = torch.utils.data.DataLoader(val_set, **{**eval_loader_cfg, "shuffle": True}, generator=generator, )  # shuffled
  test_loader = torch.utils.data.DataLoader(test_set, **eval_loader_cfg)  # In order
  return train_loader, val_loader, test_loader  # drawn by weighted sampler, shuffled, ordered

def build_arc_sampler(dataset, train_indices, success_probability_sampling, seed):
  """
  Build a weighted sampler so training draws windows by LEVEL and by OUTCOME, not uniformly.

  GETS:    dataset -- the windowed Lance view (used for its metadata columns + episode geometry).
           train_indices -- the window indices that belong to the TRAIN split (from build_dataloaders).
           success_probability_sampling -- p in (0,1): within a level, the share of draws that should
             come from SUCCESSFUL episodes (the rest from failed ones).
           seed -- RNG seed for the sampler (caller passes cfg.seed + 1).
  DOES:    reads start_level + episode_success straight off the Lance table (bypassing the batch),
           groups train episodes by (level, success), then assigns each window a draw weight so that:
             every level is equally likely (1/num_levels), and
             within a level, success vs failure is split p : 1-p.
  RETURNS: a WeightedRandomSampler over the train windows (replacement=True), i.e. an object the
           DataLoader calls to pick which window index to fetch next.

  Important to know:
  The probability mass is split evenly at every level of the hierarchy — level, then outcome, then episode, then window — not by how much data each holds.

  draw prob of one window
  = (1 / num_levels)          ← every level equally likely, even if level 1 has 100x the data
  x (p  or  1-p)              ← success/failure share within the level
  / num_episodes_in_bucket    ← every episode in the bucket equally likely
  / num_windows_in_episode    ← every window in the episode equally likely
  """
  p = float(success_probability_sampling)

  if not 0 < p < 1:
    raise ValueError("success_probability_sampling must be between 0 and 1")

  if not train_indices:
    raise ValueError("The training split contains no windows")

  # Read metadata directly from Lance. These columns do not need to enter model-input batches.
  start_levels = torch.as_tensor(dataset.get_col_data("start_level")).reshape(-1)
  successes = torch.as_tensor(dataset.get_col_data("episode_success")).reshape(-1)

  total_rows = sum(int(length) for length in dataset.lengths)
  if start_levels.numel() != total_rows or successes.numel() != total_rows:
    raise ValueError("Expected one metadata value per stored state")

  eligible_episodes = sorted({episode for episode, _ in dataset.clip_indices})  # episodes that produced at least one window
  metadata = {}

  for episode in eligible_episodes:
    offset = int(dataset.offsets[episode])
    length = int(dataset.lengths[episode])

    episode_levels = start_levels[offset:offset + length]
    episode_successes = successes[offset:offset + length]

    level_value = float(episode_levels[0].item())
    success_value = float(episode_successes[0].item())

    if (not torch.isfinite(episode_levels).all().item() or level_value < 1 or not level_value.is_integer() or not (episode_levels == level_value).all().item()):
      raise ValueError(f"Episode {episode}: starting level is unknown or inconsistent")

    if (success_value not in (0.0, 1.0) or not (episode_successes == success_value).all().item()):
      raise ValueError(f"Episode {episode}: success label must be consistently 0 or 1")

    metadata[episode] = (int(level_value), bool(success_value))  # one clean (level, success) per episode

  # Positions here refer to train_set, not the full dataset.
  episode_positions = {}

  for position, window_index in enumerate(train_indices):
    episode, _ = dataset.clip_indices[window_index]
    episode_positions.setdefault(episode, []).append(position)

  # Group training episodes by starting level and success.
  groups = {}

  for episode in episode_positions:
    level, successful = metadata[episode]
    groups.setdefault(level, {False: [], True: []})
    groups[level][successful].append(episode)

  dataset_levels = {level for level, _ in metadata.values()}
  missing_levels = dataset_levels - set(groups)

  if missing_levels:
    raise ValueError("Eligible levels missing from the training split: "
                     f"{sorted(missing_levels)}. Add coverage or revise the episode split.")

  weights = torch.zeros(len(train_indices), dtype=torch.double)
  level_probability = 1.0 / len(groups)

  for level, outcomes in sorted(groups.items()):
    has_success = bool(outcomes[True])
    has_failure = bool(outcomes[False])

    effective_success_probability = (p if has_success and has_failure else float(has_success))

    print(f"Sampler level {level}: "
          f"{len(outcomes[True])} successful episodes, "
          f"{len(outcomes[False])} unsuccessful episodes; "
          f"level probability={level_probability:.3f}, "
          f"success probability={effective_success_probability:.2f}")

    for successful, episodes in outcomes.items():
      if not episodes:
        continue

      outcome_probability = (effective_success_probability if successful else 1.0 - effective_success_probability)

      episode_probability = (level_probability * outcome_probability / len(episodes))

      for episode in episodes:
        positions = episode_positions[episode]
        weights[positions] = episode_probability / len(positions)

  return torch.utils.data.WeightedRandomSampler(weights=weights, num_samples=len(train_indices), replacement=True, generator=torch.Generator().manual_seed(seed), )

def lewm_forward(self, batch, stage, cfg, ):
  """
  The training/validation step: LeWM, plus the additions from later papers switched on in cfg.extensions.

  GETS:    self  -- the stable-pretraining Module wrapper. Holds self.model (the JEPA),
                    self.sigreg (the SIGReg regularizer), and self.training (train vs eval flag).
           batch -- one DataLoader batch, already transformed (build_dataset):
                    {"pixels":[B,T,3,224,224], "action":[B,T,A], "visible_change":[B,T], "place_changes":[B,T,64]}; ARC also "grid".
                    A = 9 for ARC (categorical), frameskip * action_dim for the benchmarks (continuous, z-scored; NaN at an episode's end).
                    T = 4 for LeWM, loss.rollout.context + wm.num_preds with the rollout loss. Action a_t is the action taken IN state s_t.
           stage -- "fit"/"validate" (unused here, branch on self.training instead).
           cfg   -- resolved config; uses extensions.*, wm.history_size, loss.*, data.action_type.
  DOES:    JEPA.encode -> per-frame latents + action latents, then the loss terms:
             prediction -- LeWM's one-step teacher-forced MSE (extensions.one_step_loss) and/or Semigroup-JEPA's rollout loss (extensions.rollout_loss)
             SIGReg     -- on the latents, or TC-SIGReg on their window-centred version (extensions.tc_sigreg)
             action     -- Delta-JEPA's action decoder (extensions.delta_jepa)
             grid       -- the patch world model's rollout of the grid of patch tokens (extensions.patch_joint)
             grid change -- the grid predictor's change output: per place whether it changes in a move, from the real grids before it; trains the encoder too (extensions.grid_change)
           Logs every term each training step, and world-model metrics once per val epoch.
  RETURNS: {"loss", one entry per term} -- spt backprops on "loss".
  """
  extensions = cfg.extensions
  history_size = cfg.wm.history_size
  missing_action = batch["action"].isnan().any(dim=-1)  # [B, T]: LeWM's data has no action after an episode's last frame (NaN); ARC has none missing
  batch["action"] = torch.nan_to_num(batch["action"], 0.0)  # as LeWM: 0 = the mean action; the losses never use the action after a window's last frame

  # ViT treats all frames as independent images - the encoder never sees context, the predictor does
  if extensions.patch_joint:  # as JEPA.encode, but the same pass also returns the patch tokens of the grid predictor's layer (the grid, below)
    windows_count, frames = batch["pixels"].shape[:2]
    encoded = self.model.encoder(batch["pixels"].flatten(0, 1).float(), interpolate_pos_encoding=True, output_hidden_states=True) # one ViT pass over all B × T frames as independent images ([B·T, 3, 224, 224]), outputs both: tokens after layer 12 and the tokens after every single layer for layer 6
    output = {"emb": self.model.projector(encoded.last_hidden_state[:, 0]).unflatten(0, (windows_count, frames)), "act_emb": self.model.action_encoder(batch["action"])}  # computing the CLS token and the moves of all frames # Inspect this!!!
    patch_tokens = encoded.hidden_states[self.model.grid_predictor.layer][:, 1:]  # [B * T, 256, 192], without the CLS token
  else:
    output = self.model.encode(batch)  # JEPA.encode flattens [B,T,...] -> [B*T,...], runs the ViT + projector, reshapes back. Adds "emb" (state latents) and "act_emb" (action latents) to the dict.
  embeddings = output["emb"]  # z0..z(T-1)   [B, T, 192]
  action_embeddings = output["act_emb"]  # e(a0)..e(a(T-1))  [B, T, 192]
  terms = {}  # every loss term: logged name -> (weight in the total loss, value)
  change_metrics = {}  # the grid change output's hit rates (extensions.grid_change), logged next to the terms

  # --- prediction: one-step, rollout, or both ---
  if extensions.one_step_loss:
    # LeWM: one-step teacher-forced prediction on the window's first history_size + 1 frames. The predictor sees the real z0..z2 (and the actions taken in them)
    # and predicts z1..z3, every position one step ahead. Targets NOT detached: the encoder is trained from both sides, SIGReg alone prevents collapse.
    predictions = self.model.predict(embeddings[:, :history_size], action_embeddings[:, :history_size])  # ẑ1..ẑ3  [B, 3, 192]
    terms["pred_loss"] = (cfg.loss.one_step.weight, (predictions - embeddings[:, 1:history_size + 1]).pow(2).mean())
  if extensions.rollout_loss:
    # Rollout loss (Semigroup-JEPA, Liu et al. 2026, arXiv:2609.10464): imagine K steps from real frames, feeding predictions back as the planner does; the predictor
    # always sees the last history_size latents, so after a few steps only its own predictions. The error at every step flows back into predictor AND encoder,
    # so the encoder has to keep what the predictor needs to carry forward.
    # The paper starts from H real frames. We start from 1, 2, ..., context real frames (the last ones before the targets) and average: every episode starts with a
    # single real frame, the planner then gets up to context of them, and longer real histories teach the predictor to use them, like LeWM's one-step loss trains
    # every context length at once.
    context, num_preds = cfg.loss.rollout.context, cfg.wm.num_preds  # the window: z0..z(context-1) real context, then K targets
    targets = embeddings[:, context:]  # z(context)..z(context+K-1), the same K targets for every start length  [B, K, 192]
    weights = cfg.loss.rollout.discount ** torch.arange(num_preds, device=embeddings.device, dtype=torch.float32)  # gamma^(k-1): later, more uncertain steps count a bit less
    step_errors = {}  # real start frames -> MSE of each step [K]
    for real in range(1, context + 1):
      predictions = self.model.predict_rollout(embeddings[:, context - real:context], action_embeddings[:, context - real:context + num_preds - 1], history_size)  # [B, K, 192]
      step_errors[real] = (predictions - targets).pow(2).mean(dim=(0, 2))  # targets NOT detached, as before and as in the paper
    terms["rollout_pred_loss"] = (cfg.loss.rollout.weight, sum((weights / weights.sum() * errors).sum() for errors in step_errors.values()) / context)  # normalized, so the loss keeps the scale of a single-step MSE

  # --- grid: the patch world model ---
  if extensions.patch_joint:
    # The grid loss (logged as patch_loss) trains the grid predictor, the world model the planner uses. From the last real frames' grids it
    # imagines the next K grids along the moves taken, each step from its own previous prediction (as in planning), and is graded against the
    # encoder's real grids of those frames. As the rollout loss above, it starts from 1, 2, ..., context real frames and averages: the planner
    # starts from as many real frames as the game has shown, up to num_frames. Grids and moves are detached, so this loss trains the grid
    # predictor only; the encoder learns from the CLS losses above (letting the grid loss train the encoder made every place encode the player
    # and lost the local detail: E1-E4) and, with extensions.grid_change, from the grid change loss below.
    grid_predictor, context, grid_steps = self.model.grid_predictor, cfg.loss.rollout.context, cfg.wm.num_preds  # context: real frames before the targets (3); grid_steps: K (5)
    if self.training:  # The CLS losses keep changing the encoder, so the size of its layer-6 tokens drifts, to keep the mean/std accurate: moving averages, 1% per step
      with torch.no_grad():
        raw = grid_predictor.stack(patch_tokens.detach()) * grid_predictor.std + grid_predictor.mean  # the stacked tokens before normalisation  [B * T, 64, 768]
        momentum = 1.0 if self.global_step == 0 else cfg.patch.stats_momentum
        grid_predictor.mean.lerp_(raw.mean(dim=(0, 1)).float(), momentum)
        grid_predictor.std.lerp_(raw.std(dim=(0, 1)).float().clamp(min=1e-3), momentum)
    grids = grid_predictor.stack(patch_tokens.detach()).unflatten(0, embeddings.shape[:2])  # the grids of all frames, cut off from the encoder  [B, T, 64, 768]
    if self.training:  # how often each place changes from one frame to the next (the planner turns down clocks such as the step bar), G-scratch's grid stays local: a far place changes by only 0.01 of its spread per move
      with torch.no_grad():
        grid_predictor.change_rate.lerp_(((grids[:, 1:] - grids[:, :-1]).float().square().mean(dim=-1) > 1e-2).float().mean(dim=(0, 1)), cfg.patch.stats_momentum)
    grid_targets = grids[:, context:context + grid_steps]  # the real grids of frames context .. context+K-1, the same K targets for every start length  [B, K, 64, 768]
    discount = cfg.loss.rollout.discount ** torch.arange(grid_steps, device=embeddings.device, dtype=torch.float32) # 0.95 discount
    imagined_grids, grid_step_errors = {}, {}  # real start frames -> the imagined grids [B, K, 64, 768] and their squared error per step [K]
    split = self.training and OmegaConf.select(cfg, "loss.patch.start_lengths", default="all") == "split"  # ablation: each window from one start length instead of all (configs without the key: all)
    if split and windows_count < context:
      raise ValueError(f"loss.patch.start_lengths=split needs at least {context} windows per batch, got {windows_count}")
    for real in range(1, context + 1):
      rows = slice((real - 1) * windows_count // context, real * windows_count // context) if split else slice(None)  # split: the real-th of context equal parts of the batch; all: every window
      imagined_grids[real] = self.model.rollout_grid(grids[rows, context - real:context], action_embeddings[rows, context - real:context + grid_steps - 1].detach(), grid_predictor.num_frames)
      grid_step_errors[real] = (imagined_grids[real].float() - grid_targets[rows].float()).pow(2).mean(dim=(0, 2, 3))  # over windows, places and numbers
    terms["patch_loss"] = (cfg.loss.patch.weight, sum((discount / discount.sum() * errors).sum() for errors in grid_step_errors.values()) / context)  # the grid loss, normalized as the rollout loss

    if extensions.grid_change:
      # The grid change loss. For every move of the window (frames t -> t+1, all T - 1 of them) the grid predictor also says, per place, whether the
      # place changes; the targets come from the frames (any of its cells/pixels differs: FrameChanges). It reads the REAL grid of frame t WITH its gradient, so this
      # loss trains the encoder (layers 1-6) as well: the layer-6 tokens have to carry what lets the grid predictor tell which places a move changes,
      # the player and the walls next to it, refills, changers, the goal, details the CLS can't hold. Not E1-E4: their targets were the encoder's own
      # tokens, which it could make easy by dropping detail; these come from the frames, so a flatter grid only does worse.
      # One step from real grids, not along the imagined rollout, so the predictor can't pass hints to itself in imagined tokens. With history, in one
      # pass as DINO-WM and LeWM train their one-step loss: the frames before the last go in chunks of num_frames (f0-f2, f3-f5, f6), and the grid
      # predictor answers at every frame from it and the earlier frames of its chunk (a frame only looks back). So each chunk judges its moves from
      # 1, 2, ..., num_frames real frames, for the same work as judging every move from its own frame alone. Moves stay detached as for the grid loss.
      live_grids = grid_predictor.stack(patch_tokens).unflatten(0, embeddings.shape[:2])  # the grids of all frames, NOT cut off from the encoder  [B, T, 64, 768]
      if grid_predictor.fold_history:  # the history folded into the tokens (WARC) has no frame axis to answer along: every move t its own sample, from frames t-2..t
        # (the window's first moves from the 1 and 2 frames the window has, the others padded as at an episode's start; so more moves than above are judged from 3 frames)
        histories = [slice(max(0, t + 1 - grid_predictor.num_frames), t + 1) for t in range(frames - 1)]  # moves 0..T-2: frames 0, 0-1, 0-2, 1-3, ..., 4-6
        grid_change_logits = torch.stack([grid_predictor(live_grids[:, history], action_embeddings[:, history].detach(), with_change=True)[1] for history in histories], dim=1).flatten(0, 1)  # per move, in order  [B * (T-1), places]
      else:
        chunks = [slice(start, min(start + grid_predictor.num_frames, frames - 1)) for start in range(0, frames - 1, grid_predictor.num_frames)]  # frames 0..T-2 (each has a move after it) in chunks: 0-2, 3-5, 6
        grid_change_logits = torch.cat([grid_predictor(live_grids[:, chunk], action_embeddings[:, chunk].detach(), with_change=True, every_frame=True)[1] for chunk in chunks], dim=1).flatten(0, 1)  # per move, in order  [B * (T-1), 64]
      grid_change_targets = batch["place_changes"][:, :-1].flatten(0, 1).float()  # per move t -> t+1 and place whether it changes, from the frames  [B * (T-1), 64]
      # Focal loss (Lin et al. 2017, arXiv:1708.02002): binary cross-entropy times alpha_t (1 - p_t)^gamma, so the many places it already gets right
      # (walls that never change, the step bar that always does) fade out and the rare, hard changes keep the loss. Summed and divided by the number
      # of places that change, as RetinaNet divides by its foreground anchors.
      focal = sigmoid_focal_loss(grid_change_logits.float(), grid_change_targets, alpha=cfg.loss.grid_change.focal_alpha, gamma=cfg.loss.grid_change.focal_gamma, reduction="sum")
      terms["grid_change_loss"] = (cfg.loss.grid_change.weight, focal / grid_change_targets.sum().clamp(min=1))
      with torch.no_grad():  # recall on the places that change, false alarms on those that don't (most places never change, so the loss alone hides misses)
        said, truth = grid_change_logits > 0, grid_change_targets > 0
        change_metrics.update({"grid_change_recall": said[truth].float().mean(), "grid_change_false_alarm": said[~truth].float().mean()})

  # --- SIGReg: anti-collapse ---
  sigreg_input = embeddings  # [B, T, D]; LeWM: SIGReg on the embeddings themselves
  if extensions.tc_sigreg:
    # TC-SIGReg (Liu et al. 2026, arXiv:2607.26924): regularize what changes within the window (embedding minus its mean over the window's frames) instead of the embedding itself, so the level layout (constant within a window) no longer competes with player motion for SIGReg's unit variance
    sigreg_input = embeddings - embeddings.mean(dim=1, keepdim=True)
  terms["sigreg_loss"] = (cfg.loss.sigreg.weight, self.sigreg(sigreg_input.transpose(0, 1)))  # [B, T, D] -> [T, B, D]

  # --- action loss ---
  if extensions.delta_jepa:
    # Delta-JEPA (Zhang et al. 2026, arXiv:2606.31232): a decoder has to name the action from the latent difference alone,
    # which punishes actions that look alike in latent space - exactly the weakness we measured (tiny action_gap, now next_state/action_spread_*).
    action_logits = self.model.decode_action(embeddings[:, :-1], embeddings[:, 1:])  # [B, T-1, 7 or A]: one guess per real transition z_t -> z_t+1 in the window
    usable = ~missing_action[:, :-1]  # [B, T-1]: a_t is the action taken IN state s_t, so it matches transition t; a missing one (NaN) is not asked for
    if cfg.loss.action.only_visible:  # blocked moves look identical whichever direction was pressed, so asking for the action there only teaches noise
      usable = usable & batch["visible_change"][:, :-1]
    if cfg.data.action_type == "categorical":  # ARC: name one of ACTION1..7, cross-entropy
      one_hot = batch["action"][:, :-1, :7]  # the 7-way one-hot part of the 9-D action vector
      usable = usable & (one_hot.sum(dim=-1) > 0)  # an all-zero one-hot is the synthetic end-of-episode action
      action_targets = one_hot.argmax(dim=-1).masked_fill(~usable, -1)  # class 0..6; -1 = ignored
      action_loss = F.cross_entropy(action_logits.flatten(0, 1), action_targets.flatten(), ignore_index=-1) if usable.any() else action_logits.sum() * 0  # a batch without a single usable transition would give NaN
    else:  # benchmarks: reconstruct the z-scored actions up to the next frame, squared error (the paper's Eq. 5, averaged over the numbers)
      action_errors = (action_logits.float() - batch["action"][:, :-1].float()).pow(2).mean(dim=-1)  # [B, T-1]
      action_loss = action_errors[usable].mean() if usable.any() else action_logits.sum() * 0
    terms["action_loss"] = (cfg.loss.action.weight, action_loss)

  loss = sum(weight * value for weight, value in terms.values())

  if self.training:  # training: one value per step, no epoch averages (epochs are short when training by steps) | Now: run(max_epochs)  ⊃  epochs(one training set)  ⊃  steps(batch of windows)  ⊃  windows(T states)
    self.log_dict({"train/loss": loss.detach(), **{f"train/{name}": value.detach() for name, (_, value) in terms.items()}, **{f"train/{name}": value for name, value in change_metrics.items()}, }, on_step=True, on_epoch=False, sync_dist=True, )
  else:  # validation: one value per epoch
    # World-model metrics on the window's first history_size + 1 frames: the same quantities in every configuration, so runs stay comparable.
    # With the rollout loss, their teacher-forced part (3 REAL frames as history) is a situation the model is not trained on.
    context_embeddings, context_actions = embeddings[:, :history_size], action_embeddings[:, :history_size]
    teacher_forced = self.model.predict(context_embeddings, context_actions)
    metrics = world_model_metrics(model=self.model, embeddings=embeddings[:, :history_size + 1], context_embeddings=context_embeddings, context_actions=context_actions, targets=embeddings[:, 1:history_size + 1], predictions=teacher_forced, )
    position_errors = (teacher_forced - embeddings[:, 1:history_size + 1]).pow(2).mean(dim=(0, 2))  # [history_size]: position t predicts from t + 1 real frames (the predictor is causal)
    metrics["pred_loss"] = position_errors.mean()  # one-step teacher-forced MSE (without the rollout loss this is the training term itself)
    metrics.update({f"pred_loss_real{t + 1}": error for t, error in enumerate(position_errors)})  # the same per number of real frames: does real history help? (every model, with or without the rollout loss)
    if extensions.rollout_loss:
      stay = (targets - embeddings[:, context - 1:context]).pow(2).mean(dim=(0, 2))  # baseline per step: "the state stays the last real frame"
      for real, errors in step_errors.items():  # rollout error after k steps relative to that baseline (0 = perfect, 1 = no better than standing still)
        metrics.update({f"rollout_k{k + 1}" + (f"_real{real}" if real > 1 else ""): errors[k] / stay[k] for k in range(num_preds)})  # rollout_k*: from 1 real frame, as the planner and all earlier runs
    if extensions.delta_jepa and cfg.data.action_type == "categorical":  # continuous: the action loss itself is the error (val/action_loss)
      metrics["action_accuracy"] = (action_logits.argmax(dim=-1) == action_targets)[usable].float().mean()  # share of the transitions the action loss used whose action is recovered from the latent difference; 1/7 = chance
    if extensions.patch_joint:  # per step the grid error relative to "nothing changes", over all places and the changing ones, and the collapse detectors
      for real, imagined in imagined_grids.items():  # patch_k*: from 1 real frame, as all earlier runs; patch_k*_real2/3: with real history, as rollout_k*_real2/3
        metrics.update({name + (f"_real{real}" if real > 1 else ""): value for name, value in grid_metrics(grids[:, context - 1], imagined, grid_targets).items()
                        if real == 1 or name.startswith("patch")})  # the collapse detectors don't depend on the start, once is enough
    metrics.update(change_metrics)
    self.log_dict({"val/loss": loss.detach(), **{f"val/{name}": value.detach() for name, (_, value) in terms.items()}, **{f"val/{name}": value for name, value in metrics.items()}, }, on_step=False, on_epoch=True, batch_size=embeddings.shape[0], sync_dist=True, )  # on_epoch=True -> Lightning averages each metric over the whole val set before logging
  return {"loss": loss, **{name: value for name, (_, value) in terms.items()}}

@hydra.main(version_base=None, config_path="../../../configs", config_name=None)
def main(cfg: DictConfig) -> None:
  pl.seed_everything(cfg.seed, workers=True, )
  if "run_name" not in cfg:
    raise ValueError("No training experiment selected. Use --config-name train/arc_lewm.")
  if not (cfg.extensions.one_step_loss or cfg.extensions.rollout_loss):
    raise ValueError("Switch on extensions.one_step_loss and/or extensions.rollout_loss: without a prediction loss the predictor is not trained")
  if cfg.extensions.patch_joint and not cfg.extensions.rollout_loss:
    raise ValueError("extensions.patch_joint imagines the grid over the rollout loss's window (loss.rollout.context + wm.num_preds frames): switch on extensions.rollout_loss")
  if cfg.extensions.grid_change and not cfg.extensions.patch_joint:
    raise ValueError("extensions.grid_change is an output of the grid predictor: switch on extensions.patch_joint")

  dataset = build_dataset(cfg)

  # sample = dataset[0]
  # print("pixels:", sample["pixels"].shape, sample["pixels"].dtype, )
  # print("action:", sample["action"].shape, sample["action"].dtype, )
  # print("action[0]:", sample["action"][0], )

  train_loader, val_loader, test_loader = build_dataloaders(dataset, cfg)

  if not cfg.extensions.delta_jepa:  # the action decoder only exists for Delta-JEPA; dropping it keeps model_config.json (used by planning and PPO) true to the trained model
    with open_dict(cfg):
      cfg.model.pop("action_decoder", None)
  if not cfg.extensions.patch_joint:  # the grid predictor only exists for the patch world model, for the same reason
    with open_dict(cfg):
      cfg.model.pop("grid_predictor", None)
  else:
    with open_dict(cfg):  # its change output only with extensions.grid_change (model_config.json then rebuilds it for evaluation)
      cfg.model.grid_predictor.change_output = bool(cfg.extensions.grid_change)
  if OmegaConf.select(cfg, "colours", default="rgb") == "ids":  # colour IDs (WARC's input, ArcGridToPixels): the ViT reads 16 channels, one per colour; model_config.json keeps it, so evaluation feeds the same (arc_colours)
    if cfg.data.type != "arc":
      raise ValueError("colours: ids is for ARC grids; images stay RGB")
    with open_dict(cfg):
      cfg.model.encoder.num_channels = 16
  model = hydra.utils.instantiate(cfg.model, )
  if cfg.get("encoder_checkpointing"):  # the scaled model (train/arc_lewm_scaled.yaml): the ViT's layers are recomputed in the backward pass, the same gradients for less memory (1,024 frames x 1,025 tokens per step)
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

  init_weights = cfg.get("init_weights")

  if init_weights:
    checkpoint = Path(init_weights)

    saved_model_config = OmegaConf.load(checkpoint.parent / "model_config.json")  # architecture saved next to weights.pt

    if (OmegaConf.to_container(saved_model_config, resolve=True) != OmegaConf.to_container(cfg.model, resolve=True)):
      raise ValueError("Current model configuration differs from the source checkpoint")

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True, )

    model.load_state_dict(state_dict, strict=True)
    print(f"Initialized LeWM from: {checkpoint}")

  max_steps = cfg.trainer.get("max_steps") or -1  # if set (> 0), the run length is given in optimizer steps (use with trainer.max_epochs=-1)
  total_steps = max_steps if max_steps > 0 else cfg.trainer.max_epochs * len(train_loader)  # length of the learning-rate schedule
  total_steps = cfg.get("schedule_steps") or total_steps  # a longer schedule than this run: it stops at trainer.max_steps and can be continued later (resume_from) on the same schedule

  if total_steps < 2:
    raise ValueError("LeWM training needs at least 2 optimizer steps "
                     "for the warmup/cosine scheduler. "
                     "Use a smaller batch size, more epochs, or more data.")

  warmup_steps = max(1, int(0.01 * total_steps), )

  optimizers = {"model_opt": {"modules": "model", "optimizer": dict(cfg.optimizer), "scheduler": {"type": "LinearWarmupCosineAnnealingLR", "warmup_steps": warmup_steps, "max_steps": total_steps, }, "interval": "step", }, }
  module = spt.Module(model=model, sigreg=SIGReg(**cfg.loss.sigreg.kwargs, ), forward=partial(lewm_forward, cfg=cfg, ), optim=optimizers, )

  data_module = spt.data.DataModule(train=train_loader, val=val_loader, )

  run_name = f"{cfg.run_name}_{timestamp()}"  # description from the config/command line + MMDD-HHMM
  run_dir = model_dir("lewm", run_name)  # models/lewm/<run_name>: weights, configs and logs of this run

  run_dir.mkdir(parents=True, exist_ok=False)  # fails if this name already exists

  with open_dict(cfg):
    cfg.run_name = run_name  # store the final folder name in the saved config

  OmegaConf.save(cfg, run_dir / "train_config.yaml", )  # full training config (interpolations unresolved)
  OmegaConf.save(OmegaConf.create(list(HydraConfig.get().overrides.task)), run_dir / "hydra_overrides.yaml")  # exactly what was typed on the command line
  (run_dir / "model_config.json").write_text(json.dumps(OmegaConf.to_container(cfg.model, resolve=True), indent=2), encoding="utf-8")  # architecture needed to rebuild the model (ppo.py, init_weights); written first so intermediate weights are usable

  logger = TensorBoardLogger(save_dir=str(run_dir), name="tensorboard", default_hp_metric=False, )

  # stable-pretraining always has a cache folder (default ~/.cache/stable-pretraining) where it writes its own last.ckpt after every epoch:
  # keep it inside the data root and switch that per-epoch checkpoint off (we save our own below)
  spt.set(cache_dir=str(stablewm_home() / "spt_cache"), requeue_checkpoint=False)

  callbacks = []
  every_steps = cfg.get("checkpoint_every_steps")  # e.g. 10000; None/0 = only the final weights
  if every_steps:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir()
    callbacks.append(SaveCheckpointEvery(model, checkpoint_dir, every_steps))  # -> checkpoints/step10000.ckpt + weights_step10000.pt

  planning_cfg = cfg.get("planning")  # optional: plan in the real ARC game during training
  if planning_cfg and planning_cfg.get("every_steps"):
    settings = {key: value for key, value in OmegaConf.to_container(planning_cfg, resolve=True).items() if key != "every_steps"}  # dataset, goal_steps, episodes_per_level, ...
    trained_levels = set(torch.as_tensor(dataset.get_col_data("start_level")).reshape(-1).long().unique().tolist())  # every level in the training data; next_state/* reports the others as held out
    callbacks.append(PlanningEvaluation(model, run_dir / "planning", planning_cfg.every_steps, settings, trained_levels))

  trainer = pl.Trainer(**cfg.trainer, default_root_dir=run_dir, logger=logger, callbacks=callbacks, )
  trainer.callbacks = [callback for callback in trainer.callbacks if type(callback).__name__ != "HardwareMonitor"]  # drop stable-pretraining's hardware/* curves (CPU, RAM, disk, network)

  # resume_from: a full checkpoint (checkpoints/step<N>.ckpt) to continue from, with its optimizer, learning-rate schedule and step counter, in this
  # new run folder; give the same schedule length as the run it continues (schedule_steps, or trainer.max_steps when that run had none) and a
  # larger trainer.max_steps to train further
  resume = cfg.get("resume_from")
  manager = spt.Manager(trainer=trainer, module=module, data=data_module, ckpt_path=resume, weights_only=not resume, )

  manager()

  torch.save(model.state_dict(), run_dir / "weights.pt")  # final weights (no optimizer state)

  # Everything is written; end the process immediately. Otherwise the persistent dataloader workers keep it
  # alive after training (on SLURM the job then runs into its time limit instead of finishing).
  logger.save()  # flush the TensorBoard events first, os._exit skips all cleanup
  print(f"Training complete: {run_dir}")
  os._exit(0)

if __name__ == "__main__":
  main()
