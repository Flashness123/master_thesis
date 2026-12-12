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
import numpy as np
import lance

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


class ArcGridToPixels:  # ARC: flattened colour grid → normalized RGB image for the ViT
  """
  Convert an ARC-AGI-3 categorical 64x64 grid into RGB pixels for
  vanilla LeWM's existing 3-channel ViT encoder.

  GETS:    grids [T, 4096] uint8, straight from the Lance `grid` column (float32 in datasets written before 20.10.26).
           T = 4 during LeWM training (one 4-state window), T = 1 in ppo.py.
           Each value is a colour INDEX 0..15; .long() below makes both dtypes the same indices.
  DOES:    index -> RGB via a fixed 16-colour palette, resize 64 -> img_size (nearest,
           so no new colours are invented), then ImageNet-normalize.
  RETURNS: pixels [T, 3, img_size, img_size] float32, ready for JEPA.encode's ViT.
  """

  def __init__(self, img_size: int):
    self.img_size = img_size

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

    palette = self.palette.to(grids.device)

    pixels = palette[grids]  #[T,64,64] indices -> [T,64,64,3] RGB

    pixels = pixels.permute(0, 3, 1, 2, )  # [T, H, W, RGB] -> [T, RGB, H, W]

    pixels = F.interpolate(pixels, size=(self.img_size, self.img_size, ), mode="nearest", )  #resize 64 -> img_size 224  #   mode="nearest" on PURPOSE: bilinear would blend neighbouring cells into colours that are not in the palette, corrupting the categorical structure. Nearest just enlarges pixels.

    mean = self.mean.to(pixels.device)
    std = self.std.to(pixels.device)

    return (pixels - mean) / std  # normalized [T, 3, 224, 224]

class BorderNoise:  # distractor experiment (cfg.distractor = "tv"): ArcGridToPixels on grids with TV noise on the border
  """
  GETS:    mask [4096] bool -- the border pixels to cover (pixels that never change in the data); to_pixels -- ArcGridToPixels.
  DOES:    draws new random colours (0..15) on the masked pixels of every frame, then converts to pixels. The noise is unpredictable
           and irrelevant to the game; only the encoder's input sees it (batch["grid"] stays clean for Delta-JEPA's changed cells).
  RETURNS: pixels [T, 3, img_size, img_size], as ArcGridToPixels.
  """

  def __init__(self, mask: torch.Tensor, to_pixels: ArcGridToPixels):
    self.mask, self.to_pixels = mask, to_pixels

  def __call__(self, grids: torch.Tensor) -> torch.Tensor:
    grids = torch.as_tensor(grids).clone()
    grids[:, self.mask] = torch.randint(0, 16, (grids.shape[0], int(self.mask.sum())), dtype=grids.dtype)  # new colours in every frame  [T, border pixels]
    return self.to_pixels(grids)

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

def build_dataset(cfg: DictConfig):  # opens the Lance data as fixed-length windows and attaches the transforms
  """
  Open one Lance dataset as overlapping fixed-length windows and wire the transforms onto it.

  GETS:    cfg -- the resolved Hydra config. Uses cfg.data.* (which Lance table, frameskip,
           which columns), the window length (from extensions.rollout_loss and cfg.wm), cfg.img_size.
  DOES:    load_dataset gives a windowed view of the table; then attach ArcGridToPixels and
           ArcActionEncoding as the per-sample transform; then record the action dim back into cfg.
  RETURNS: a stable-worldmodel dataset whose __getitem__ yields one window as
           {"grid":[T,4096], "action":[T,3], ...} BEFORE transforms, and
           {"pixels":[T,3,224,224], "action":[T,9], "grid":[T,4096]} AFTER them.
           (T = 4 for LeWM's one-step loss, 8 with the rollout loss.) SIDE EFFECT: sets cfg.model.action_encoder.input_dim.
  """
  if cfg.data.type != "arc":  # the training pipeline supports ARC data only
    raise ValueError(f"Unsupported data type: {cfg.data.type!r}; expected 'arc'")

  # Frames per sample. LeWM's one-step loss: history_size + 1 = 4 (3 context frames + 1 more target).
  # Rollout loss (Semigroup-JEPA): loss.rollout.context + num_preds = 8 (up to 3 real frames + K imagined steps); with both on, the one-step loss uses the first 4.
  window = cfg.loss.rollout.context + cfg.wm.num_preds if cfg.extensions.rollout_loss else cfg.wm.history_size + 1
  dataset_name = cfg.data.name
  dataset = swm.data.load_dataset(dataset_name, transform=None,  # The windowing call (stable-worldmodel, not our code). num_steps=4 means every sample is 4 consecutive states of ONE episode; consecutive windows overlap (slide by 1). This is why a 41-state episode yields 38 windows. frameskip=1 -> no frames skipped (one ARC step = one transition).
                                  frameskip=cfg.data.frameskip,
                                  num_steps=window,
                                  keys_to_load=list(cfg.data.keys_to_load), )

  to_pixels = ArcGridToPixels(cfg.img_size)
  if cfg.get("distractor") == "tv":  # distractor experiment: TV noise on the border pixels that never change in the data
    sampled = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:500]  # 500 random windows
    frames = torch.cat([torch.as_tensor(dataset[int(i)]["grid"]).reshape(-1, 4096) for i in sampled])  # their frames  [500 * window, 4096]
    region = torch.zeros(64, 64, dtype=torch.bool)
    region[:48, :8] = True  # the left column of places above the key box (as evaluation/representation_study/distractors.border_mask)
    mask = (frames == frames[0]).all(dim=0) & region.reshape(-1)  # border pixels identical in every sampled frame  [4096]
    to_pixels = BorderNoise(mask, to_pixels)
    print(f"Distractor: TV noise on {int(mask.sum())} border pixels")
  grid_transform = (dt.transforms.WrapTorchTransform(to_pixels, source="grid", target="pixels", ))  # [4096]->[3,224,224]
  action_transform = (dt.transforms.WrapTorchTransform(ArcActionEncoding(), source="action", target="action", ))  # [3]->[9]
  dataset.transform = (dt.transforms.Compose(grid_transform, action_transform, ))  # run them in order for every item
  action_input_dim = 9  # 7 action one-hot + x + y

  with open_dict(cfg):
    cfg.model.action_encoder.input_dim = (action_input_dim)

  print(f"Dataset: {dataset_name}")
  print(f"Samples: {len(dataset)}")  # number of 4-state windows across ALL episodes
  print(f"Action encoder input: {action_input_dim}")
  return dataset  # {"pixels":[T,3,224,224], "action":[T,9], "grid":[T,4096]}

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
    first_target = cfg.loss.rollout.context if cfg.extensions.rollout_loss else cfg.wm.history_size  # the window's first frame the losses predict (3 of 0..7 with the rollout loss)
    sampler = build_arc_sampler(dataset=dataset, train_indices=window_groups[0], success_probability_sampling=sampling_cfg.success_probability_sampling, seed=int(cfg.seed) + 1,
                                event_probability_sampling=sampling_cfg.get("event_probability_sampling"), event_margin=sampling_cfg.get("event_margin", 3),
                                lance_path=cfg.data.name, first_target=first_target, min_changed_cells=cfg.loss.action.min_changed_cells, )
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

def build_arc_sampler(dataset, train_indices, success_probability_sampling, seed, event_probability_sampling=None, event_margin=3, lance_path=None, first_target=None,
                      min_changed_cells=10):
  """
  Build a weighted sampler so training draws windows by LEVEL, by OUTCOME and (optionally) by EVENT, not uniformly.

  GETS:    dataset -- the windowed Lance view (used for its metadata columns + episode geometry).
           train_indices -- the window indices that belong to the TRAIN split (from build_dataloaders).
           success_probability_sampling -- p in (0,1): within a level, the share of draws that should
             come from SUCCESSFUL episodes (the rest from failed ones).
           seed -- RNG seed for the sampler (caller passes cfg.seed + 1).
           event_probability_sampling -- q in (0,1) or None: within an episode, the share of draws from its event windows (None = all windows alike).
           event_margin -- an event: at least this many more of the 64 places change than in the level's median unblocked move.
           lance_path -- the Lance table (cfg.data.name); the per-state change counts are cached next to it.
           first_target -- the window's first frame the losses predict; a window is an event window if a move INTO one of its target frames is an event.
           min_changed_cells -- moves that change at most this many cells are blocked (as for Delta-JEPA) and left out of the level's median.
  DOES:    reads start_level + episode_success straight off the Lance table (bypassing the batch),
           groups train episodes by (level, success), then assigns each window a draw weight so that:
             every level is equally likely (1/num_levels), and
             within a level, success vs failure is split p : 1-p, and
             within an episode, event vs other windows is split q : 1-q (if the episode has both).
  RETURNS: a WeightedRandomSampler over the train windows (replacement=True), i.e. an object the
           DataLoader calls to pick which window index to fetch next.

  Important to know:
  The probability mass is split evenly at every level of the hierarchy — level, then outcome, then episode, then window — not by how much data each holds.

  draw prob of one window
  = (1 / num_levels)          ← every level equally likely, even if level 1 has 100x the data
  x (p  or  1-p)              ← success/failure share within the level
  / num_episodes_in_bucket    ← every episode in the bucket equally likely
  x (q  or  1-q)              ← event/other share within the episode (only with event_probability_sampling, and only if the episode has both)
  / num_windows_in_group      ← every window of its group (event or other; without events: the whole episode) equally likely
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

  # Events (event_probability_sampling): moves where more happens than a plain move (a refill, a changer, the level ending) are rare, so every episode
  # can give its windows with such a move a fixed share q of its draws, as UNREAL samples rewarding moments as often as all others (Jaderberg et al. 2017,
  # arXiv:1611.05397). Found from the frames alone, by how many places a move changes; rarity, not the model's error, so unpredictable noise can't take over.
  is_event = None  # per train window (positions as in train_set): does a move into one of its target frames change clearly more places than a plain move
  if event_probability_sampling is not None:
    q = float(event_probability_sampling)
    if not 0 < q < 1:
      raise ValueError("event_probability_sampling must be between 0 and 1")
    if dataset.frameskip != 1:
      raise ValueError("event_probability_sampling counts the changes between stored states; it needs frameskip 1")
    # Per stored state: how many of its 64 places (8 x 8 cells each) and how many cells differ from the previous state of its episode (0 for an episode's
    # first state). One pass over all frames (8.7M states of syn1000_train: a few minutes), saved next to the Lance table and reused by later runs.
    cache = Path(str(lance_path).removesuffix(".lance") + "_changes.npz")
    if not cache.exists():
      places, cells, previous = [], [], None
      for batch in lance.dataset(str(lance_path)).to_batches(columns=["grid"], batch_size=20000):  # in table order, the order dataset.offsets counts rows in
        grids = batch.column("grid").flatten().to_numpy(zero_copy_only=False).reshape(-1, 4096)  # [rows, 4096] colour indices
        before = np.concatenate([grids[:1] if previous is None else previous, grids[:-1]])  # each row's previous row (the table's first row: itself)
        differs = grids != before  # [rows, 4096]
        cells.append(differs.sum(axis=1).astype(np.uint16))
        places.append(differs.reshape(-1, 8, 8, 8, 8).any(axis=(2, 4)).sum(axis=(1, 2)).astype(np.uint8))  # the 64 x 64 frame row by row: place row, cell row, place column, cell column
        previous = grids[-1:]
      places, cells = np.concatenate(places), np.concatenate(cells)
      places[np.asarray(dataset.offsets)], cells[np.asarray(dataset.offsets)] = 0, 0  # an episode's first state follows the previous episode's last one in the table
      temporary = cache.with_suffix(".tmp.npz")
      np.savez(temporary, places=places, cells=cells)
      os.replace(temporary, cache)  # whole or not at all, also if two runs start at once
      print(f"Sampler events: change counts of {len(places)} states saved to {cache}")
    changes = np.load(cache)
    places, cells = torch.from_numpy(changes["places"].astype(np.int64)), torch.from_numpy(changes["cells"].astype(np.int64))
    if places.numel() != total_rows:
      raise ValueError(f"{cache} has {places.numel()} states, the table {total_rows}: delete it to recount")
    # An event: a move that changes at least event_margin more places than the level's median unblocked move. Median over the level's training episodes;
    # blocked moves (at most min_changed_cells cells, only the step bar) are left out, as random play bumps into walls a lot and would pull it down.
    is_event_row = torch.zeros(total_rows, dtype=torch.bool)  # per stored state: the move INTO it is an event
    for level, outcomes in groups.items():
      rows = torch.cat([torch.arange(int(dataset.offsets[episode]) + 1, int(dataset.offsets[episode]) + int(dataset.lengths[episode])) for episode in outcomes[True] + outcomes[False]])
      unblocked = rows[cells[rows] > min_changed_cells]
      if len(unblocked):
        is_event_row[rows] = places[rows] >= places[unblocked].median() + event_margin
    starts = torch.tensor([dataset.clip_indices[window_index] for window_index in train_indices])  # [windows, 2]: episode, first state in it
    first_rows = torch.as_tensor(np.asarray(dataset.offsets), dtype=torch.long)[starts[:, 0]] + starts[:, 1]  # the window's first state in the table
    is_event = is_event_row[first_rows[:, None] + torch.arange(first_target, dataset.num_steps)].any(dim=1)  # a move into a target frame (3..7) is an event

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
        positions = torch.as_tensor(episode_positions[episode])
        flagged = is_event[positions] if is_event is not None else None
        if flagged is not None and flagged.any() and not flagged.all():  # q of the episode's draws to its event windows, 1 - q to the others
          weights[positions[flagged]] = episode_probability * q / int(flagged.sum())
          weights[positions[~flagged]] = episode_probability * (1 - q) / int((~flagged).sum())
        else:
          weights[positions] = episode_probability / len(positions)

  if is_event is not None:
    print(f"Sampler events: {is_event.double().mean():.3f} of the training windows have an event in their target frames; they get {weights[is_event].sum() / weights.sum():.3f} of the draws")

  return torch.utils.data.WeightedRandomSampler(weights=weights, num_samples=len(train_indices), replacement=True, generator=torch.Generator().manual_seed(seed), )

def lewm_forward(self, batch, stage, cfg, ):
  """
  The training/validation step: LeWM, plus the additions from later papers switched on in cfg.extensions.

  GETS:    self  -- the stable-pretraining Module wrapper. Holds self.model (the JEPA),
                    self.sigreg (the SIGReg regularizer), and self.training (train vs eval flag).
           batch -- one DataLoader batch, already transformed:
                    {"pixels":[B,T,3,224,224], "action":[B,T,9], "grid":[B,T,4096]}; T = 4 for LeWM,
                    loss.rollout.context + wm.num_preds with the rollout loss. Action a_t is the action taken IN state s_t.
           stage -- "fit"/"validate" (unused here, branch on self.training instead).
           cfg   -- resolved config; uses extensions.*, wm.history_size, loss.*.
  DOES:    JEPA.encode -> per-frame latents + action latents, then the loss terms:
             prediction -- LeWM's one-step teacher-forced MSE (extensions.one_step_loss) and/or Semigroup-JEPA's rollout loss (extensions.rollout_loss)
             SIGReg     -- on the latents, or TC-SIGReg on their window-centred version (extensions.tc_sigreg)
             action     -- Delta-JEPA's action decoder (extensions.delta_jepa)
             grid       -- the patch world model's rollout of the grid of patch tokens (extensions.patch_joint)
             change     -- the change head: per place of the grid whether it changes from frame t to t+k, from z_t and the imagined ẑ_t+k (extensions.change_head)
             grid change -- the grid predictor's change output: per place whether it changes in a move, from the real grid before it; trains the encoder too (extensions.grid_change)
             local change -- per place, from only its own two real tokens (frames t and t+1), whether it changed; trains the encoder (extensions.local_change)
           Logs every term each training step, and world-model metrics once per val epoch.
  RETURNS: {"loss", one entry per term} -- spt backprops on "loss".
  """
  extensions = cfg.extensions
  history_size = cfg.wm.history_size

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
  change_metrics = {}  # the change heads' hit rates (extensions.change_head, extensions.grid_change, extensions.local_change), logged next to the terms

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
    # The paper starts from H real frames. We start from 1, 2, ..., context real frames (the last ones before the targets) and average: the planner and every episode
    # start with a single real frame, and longer real histories teach the predictor to use them, like LeWM's one-step loss trains every context length at once.
    context, num_preds = cfg.loss.rollout.context, cfg.wm.num_preds  # the window: z0..z(context-1) real context, then K targets
    targets = embeddings[:, context:]  # z(context)..z(context+K-1), the same K targets for every start length  [B, K, 192]
    weights = cfg.loss.rollout.discount ** torch.arange(num_preds, device=embeddings.device, dtype=torch.float32)  # gamma^(k-1): later, more uncertain steps count a bit less
    step_errors = {}  # real start frames -> MSE of each step [K]
    for real in range(1, context + 1):
      predictions = self.model.predict_rollout(embeddings[:, context - real:context], action_embeddings[:, context - real:context + num_preds - 1], history_size)  # [B, K, 192]
      step_errors[real] = (predictions - targets).pow(2).mean(dim=(0, 2))  # targets NOT detached, as before and as in the paper
      if real == 1:
        imagined_from_one = predictions  # ẑ(context)..ẑ(context+K-1) imagined from the last real frame alone, as the planner imagines; the change head reads them  [B, K, 192]
    terms["rollout_pred_loss"] = (cfg.loss.rollout.weight, sum((weights / weights.sum() * errors).sum() for errors in step_errors.values()) / context)  # normalized, so the loss keeps the scale of a single-step MSE

  # --- grid: the patch world model ---
  if extensions.patch_joint:
    # The grid loss (logged as patch_loss) trains the grid predictor, the world model the planner uses. From the last real frame's grid it
    # imagines the next K grids along the moves taken, each step from its own previous prediction (as in planning), and is graded against the
    # encoder's real grids of those frames. Grids and moves are detached, so this loss trains the grid predictor only; the encoder learns from
    # the CLS losses above (letting the grid loss train the encoder made every place encode the player and lost the local detail: E1-E4).
    grid_predictor, start, grid_steps = self.model.grid_predictor, cfg.loss.rollout.context - 1, cfg.wm.num_preds  # start: the last real frame (2); grid_steps: K (5)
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
    imagined_grids = self.model.rollout_grid(grids[:, start:start + 1], action_embeddings[:, start:start + grid_steps].detach(), grid_predictor.num_frames)  # imagined frames start+1 .. start+K  [B, K, 64, 768]
    grid_targets = grids[:, start + 1:start + 1 + grid_steps]  # the real grids of those frames  [B, K, 64, 768]
    grid_errors = (imagined_grids.float() - grid_targets.float()).pow(2).mean(dim=(0, 2, 3))  # squared error per step, over windows, places and numbers  [K]
    discount = cfg.loss.rollout.discount ** torch.arange(grid_steps, device=embeddings.device, dtype=torch.float32) # 0.95 discount
    terms["patch_loss"] = (cfg.loss.patch.weight, (discount / discount.sum() * grid_errors).sum())  # the grid loss

    if extensions.grid_change or extensions.local_change:  # what both change losses read: the grids WITH their gradient, and per move which places change
      live_grids = grid_predictor.stack(patch_tokens).unflatten(0, embeddings.shape[:2])  # the grids of all frames, NOT cut off from the encoder  [B, T, 64, 768]
      cells = batch["grid"].unflatten(-1, (8, 8, 8, 8))  # [B, T, 8, 8, 8, 8]: place row, cell row in the place, place column, cell column
      move_changes = (cells[:, 1:] != cells[:, :-1]).any(dim=5).any(dim=3).flatten(-2).float()  # per move t -> t+1 and place whether any of its cells differs  [B, T-1, 64]

    if extensions.grid_change:
      # The grid change loss. For every move of the window (frames t -> t+1, all T - 1 of them) the grid predictor also says, per place, whether the
      # place changes; the targets come from the frames (any of its 8 x 8 cells differs). It reads the REAL grid of frame t WITH its gradient, so this
      # loss trains the encoder (layers 1-6) as well: the layer-6 tokens have to carry what lets the grid predictor tell which places a move changes,
      # the player and the walls next to it, refills, changers, the goal, details the CLS can't hold. Not E1-E4: their targets were the encoder's own
      # tokens, which it could make easy by dropping detail (hence SIGReg on every place); these come from the frames, so a flatter grid only does worse.
      # One step from real grids, not along the imagined rollout, so the predictor can't pass hints to itself in imagined tokens. Moves stay detached
      # as for the grid loss. Focal loss as for the change head (rare, hard changes keep the loss).
      _, grid_change_logits = grid_predictor(live_grids[:, :-1].flatten(0, 1)[:, None], action_embeddings[:, :-1].detach().flatten(0, 1)[:, None], with_change=True)  # from frames 0..T-2  [B * (T-1), 64]
      grid_change_targets = move_changes.flatten(0, 1)  # per place whether it changes in the move  [B * (T-1), 64]
      focal = sigmoid_focal_loss(grid_change_logits.float(), grid_change_targets, alpha=cfg.loss.grid_change.focal_alpha, gamma=cfg.loss.grid_change.focal_gamma, reduction="sum")
      terms["grid_change_loss"] = (cfg.loss.grid_change.weight, focal / grid_change_targets.sum().clamp(min=1))
      with torch.no_grad():  # recall on the places that change, false alarms on those that don't
        said, truth = grid_change_logits > 0, grid_change_targets > 0
        change_metrics.update({"grid_change_recall": said[truth].float().mean(), "grid_change_false_alarm": said[~truth].float().mean()})

    if extensions.local_change:
      # The local change detector, the fallback for the grid change loss. For every move t -> t+1 and every place, one small head (the same for all 64
      # places) sees ONLY that place's own two real tokens, in frame t and in frame t+1, and says whether any of the place's 8 x 8 cells changed (targets
      # from the frames, as above). No other place and no move take part: it spots a change, it doesn't predict one. Its loss trains the encoder
      # (layers 1-6) through both tokens, so every change in a place, small ones too (a refill used up, a changer switching), has to move that place's
      # token, which is what the planner's grid distance measures. A token that also carries far-away content (the player elsewhere) changes in moves
      # that leave its place alone, which here only raises false alarms, so unlike E3 nothing rewards spreading the player into every place.
      # It teaches no consequences of moves (that refills fill the bar). Focal loss as for the grid change loss.
      local_change_logits = self.model.local_change_head(torch.cat([live_grids[:, :-1], live_grids[:, 1:]], dim=-1)).squeeze(-1)  # [B, T-1, 64, 1536] -> [B, T-1, 64]
      focal = sigmoid_focal_loss(local_change_logits.float(), move_changes, alpha=cfg.loss.local_change.focal_alpha, gamma=cfg.loss.local_change.focal_gamma, reduction="sum")
      terms["local_change_loss"] = (cfg.loss.local_change.weight, focal / move_changes.sum().clamp(min=1))
      with torch.no_grad():  # recall on the places that change, false alarms on those that don't
        said, truth = local_change_logits > 0, move_changes > 0
        change_metrics.update({"local_change_recall": said[truth].float().mean(), "local_change_false_alarm": said[~truth].float().mean()})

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
    action_logits = self.model.decode_action(embeddings[:, :-1], embeddings[:, 1:])  # [B, T-1, 7]: one guess per real transition z_t -> z_t+1 in the window
    one_hot = batch["action"][:, :-1, :7]  # the 7-way one-hot part of the 9-D action vector; a_t is the action taken IN state s_t, so it matches transition t
    action_targets = one_hot.argmax(dim=-1).masked_fill(one_hot.sum(dim=-1) == 0, -1)  # class 0..6; an all-zero one-hot is the synthetic end-of-episode action -> -1 = ignored
    changed_cells = (batch["grid"][:, 1:] != batch["grid"][:, :-1]).sum(dim=-1)  # [B, T-1]: how much of the screen each transition changed
    action_targets = action_targets.masked_fill(changed_cells <= cfg.loss.action.min_changed_cells, -1)  # blocked moves look identical whichever direction was pressed, so asking for the action there only teaches noise
    action_loss = F.cross_entropy(action_logits.flatten(0, 1), action_targets.flatten(), ignore_index=-1) if (action_targets >= 0).any() else action_logits.sum() * 0  # a batch without a single usable transition would give NaN
    terms["action_loss"] = (cfg.loss.action.weight, action_loss)

  # --- change head ---
  if extensions.change_head:
    # The change head: from the last real frame's latent z_t and the latents the predictor imagines 1..K moves later, say for every place of the
    # 8 x 8 grid whether it changes between frame t and t+k (any of its 8 x 8 cells). The targets come from the window's own frames. Its loss trains
    # the head, the predictor and the encoder, so the latent has to hold whatever decides which places change: the player and the walls in its way,
    # a refill it walks onto, a changer, the goal. A place that changes in every frame (a clock, noise) is learned as "always", without its content.
    # The forward twin of Delta-JEPA's action decoder, which asks only for what tells the moves apart (the player).
    last = cfg.loss.rollout.context - 1  # frame t: the last real frame, where the imagined latents start
    current = embeddings[:, last:last + 1].expand_as(imagined_from_one)  # z_t next to each imagined latent  [B, K, 192]
    change_logits = self.model.change_head(torch.cat([current, imagined_from_one], dim=-1).flatten(0, 1)).unflatten(0, imagined_from_one.shape[:2])  # [B, K, 64]
    cells = batch["grid"].unflatten(-1, (8, 8, 8, 8))  # [B, T, 8, 8, 8, 8]: place row, cell row in the place, place column, cell column (the 64 x 64 frame row by row)
    changed = cells[:, last + 1:last + 1 + num_preds] != cells[:, last:last + 1]  # which cells differ from frame t, k = 1..K moves later  [B, K, 8, 8, 8, 8]
    change_targets = changed.any(dim=5).any(dim=3).flatten(-2).float()  # per place (row by row, as the grid's places) whether any of its cells changed  [B, K, 64]
    # Focal loss (Lin et al. 2017, arXiv:1708.02002): binary cross-entropy times alpha_t (1 - p_t)^gamma, so the many places the head already gets right
    # (walls that never change, the step bar that always does, noise that always changes) fade out and the rare, hard changes keep the loss. Summed and
    # divided by the number of places that change, as RetinaNet divides by its foreground anchors. Not taken over: RetinaNet's start bias (prior 0.01);
    # here about 1 place in 13 changes, so the first steps' loss stays small (1.6 with all places at 0.5)
    focal = sigmoid_focal_loss(change_logits.float(), change_targets, alpha=cfg.loss.change.focal_alpha, gamma=cfg.loss.change.focal_gamma, reduction="sum")
    terms["change_loss"] = (cfg.loss.change.weight, focal / change_targets.sum().clamp(min=1))
    with torch.no_grad():  # recall on the places that change, false alarms on those that don't (most places never change, so the loss alone hides misses)
      said, truth = change_logits > 0, change_targets > 0
      change_metrics.update({"change_recall": said[truth].float().mean(), "change_false_alarm": said[~truth].float().mean()})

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
    if extensions.delta_jepa:
      valid = action_targets >= 0  # entries the action loss was computed on (everything but the end-of-episode action)
      metrics["action_accuracy"] = (action_logits.argmax(dim=-1) == action_targets)[valid].float().mean()  # share of transitions whose action is recovered from the latent difference; 1/7 = chance
    if extensions.patch_joint:  # per step the grid error relative to "nothing changes", over all places and the changing ones, and the collapse detectors
      metrics.update(grid_metrics(grids[:, start], imagined_grids, grid_targets))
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
  if cfg.extensions.get("change_head") and not cfg.extensions.rollout_loss:
    raise ValueError("extensions.change_head reads the latents the rollout loss imagines: switch on extensions.rollout_loss")
  if cfg.extensions.get("grid_change") and not cfg.extensions.patch_joint:
    raise ValueError("extensions.grid_change is an output of the grid predictor: switch on extensions.patch_joint")
  if cfg.extensions.get("local_change") and not cfg.extensions.patch_joint:
    raise ValueError("extensions.local_change reads the grid of layer-6 patch tokens the grid predictor builds: switch on extensions.patch_joint")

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
      cfg.model.grid_predictor.change_output = bool(cfg.extensions.get("grid_change"))
  with open_dict(cfg):  # the change head only exists with extensions.change_head; it reads z_t and an imagined latent side by side
    if cfg.extensions.get("change_head"):
      cfg.model.change_head.input_dim = 2 * cfg.embed_dim
    else:
      cfg.model.pop("change_head", None)
  with open_dict(cfg):  # the local change detector only exists with extensions.local_change; it reads one place's stacked token (2 x 2 patch tokens) in two frames side by side
    if cfg.extensions.get("local_change"):
      cfg.model.local_change_head.input_dim = 2 * 4 * cfg.embed_dim
    else:
      cfg.model.pop("local_change_head", None)
  model = hydra.utils.instantiate(cfg.model, )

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
