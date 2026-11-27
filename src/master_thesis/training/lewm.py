#TODO: Make bit process 64 x 64
#      Do we have to set action_input_dim?
import copy
import os
import json
import hydra
import lightning as pl
import numpy as np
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
from master_thesis.environments.arc_facts import KEY_BOX
from master_thesis.models.lewm import SIGReg
from master_thesis.models.lewm.jepa import ENERGY_SCALE, FACT_HEADS
from master_thesis.paths import facts_data_dir, model_dir, stablewm_home, timestamp
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import TensorBoardLogger
from master_thesis.evaluation.world_model_metrics import world_model_metrics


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


class PlateauStop(Callback):
  """
  Stop training once a validation metric has stopped improving (cfg.plateau_stop): the run is sized by when it is done learning, not
  by a fixed step count. Every validation (trainer.val_check_interval) compares the metric with the previous validation; after
  min_steps, a relative improvement below min_relative stops training (the checkpoint of that step is saved as usual).
  """

  def __init__(self, monitor: str, min_relative: float, min_steps: int):
    self.monitor, self.min_relative, self.min_steps = monitor, min_relative, min_steps
    self.previous = None

  def on_validation_end(self, trainer, pl_module):
    if trainer.sanity_checking or self.monitor not in trainer.callback_metrics:
      return
    value = float(trainer.callback_metrics[self.monitor])
    if self.previous is not None and trainer.global_step >= self.min_steps and self.previous - value < self.min_relative * abs(self.previous):
      print(f"Plateau stop at step {trainer.global_step}: {self.monitor} {self.previous:.5f} -> {value:.5f} (less than {self.min_relative:.1%} better)")
      trainer.should_stop = True
    self.previous = value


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

class WindowFacts:
  """
  A windowed dataset with the game facts of every frame attached (extensions.fact_heads, extensions.latent_shaping).

  GETS:    dataset -- the windowed Lance view of build_dataset; facts -- [rows, F] int16, one row per stored state in the
           table's order (environments/arc_facts.py), -1 where a row has no facts; key_patches -- None or the key box
           of every key shape, colour and rotation [6, 4, 4, 6, 6] (extensions.counterfactual_keys; main hands it to the module).
  DOES:    behaves like the dataset (every other attribute is passed through, so the splits and the sampler work as
           before) and adds the facts of the window's frames: the rows offsets[episode] + start, + frameskip, ...,
           exactly the rows stable-worldmodel's Lance reader loads for that window.
  RETURNS: windows {"pixels", "action", "grid", "facts": [T, F] int64}.
  """

  def __init__(self, dataset, facts, key_patches=None):
    self.dataset, self.facts, self.key_patches = dataset, facts, key_patches

  def __getattr__(self, name):  # clip_indices, offsets, lengths, get_col_data, ...; never for the own attributes (unpickling in the loader workers asks before they exist)
    if name in ("dataset", "facts", "key_patches") or name.startswith("__"):
      raise AttributeError(name)
    return getattr(self.dataset, name)

  def __len__(self):
    return len(self.dataset)

  def window_facts(self, index):
    episode, start = self.dataset.clip_indices[index]
    first = int(self.dataset.offsets[episode]) + start
    return torch.as_tensor(self.facts[first:first + self.dataset.span:self.dataset.frameskip].astype(np.int64))

  def __getitem__(self, index):
    return {**self.dataset[index], "facts": self.window_facts(index)}

  def __getitems__(self, indices):  # the batched read the DataLoader uses (through torch's Subset) when the dataset has one, as the Lance reader does
    return [{**window, "facts": self.window_facts(index)} for index, window in zip(indices, self.dataset.__getitems__(indices))]

class WindowFactorTargets:
  """
  A windowed dataset with the discovered factors' precomputed targets of every frame attached (factors.targets;
  training/factor_targets.py), so lewm_forward reads them instead of matching every frame's objects on every step.

  GETS:    dataset -- the windowed view (possibly already WindowFacts); folder -- the precomputed targets' folder (codes,
           descriptor, looks, maps, objects, change .npy, one row per stored state in the table's order); levels -- [rows] the
           episode's start level of every row (the table's start_level).
  DOES:    behaves like the dataset (every other attribute is passed through) and adds the targets of the window's frames,
           the rows offsets[episode] + start, + frameskip, ..., as WindowFacts; the arrays are memory-mapped, opened on
           first use in each loader worker.
  RETURNS: windows with "ft_codes" [T, regions] int64, "ft_descriptor" [T, families, 4] float32, "ft_looks" [T, L] uint8,
           "ft_maps" [T, families, 32] uint8, "ft_objects" [T, families, M] int64, "ft_change" [T] int64 (bit f: family f
           changes its look from this frame to the next), "ft_level" [T] int64 added; with events also "ft_events" [T] int64
           (training/factor_targets.py events.npy: bit f a look change of family f, bit 16 + f a change of its count, to the next frame).
  """

  NAMES = ("codes", "descriptor", "looks", "maps", "objects", "change")

  def __init__(self, dataset, folder, levels, events=False):
    self.dataset, self.folder, self.levels, self.arrays = dataset, str(folder), levels, None
    self.names = self.NAMES + (("events",) if events else ())

  def __getattr__(self, name):  # as WindowFacts: never for the own attributes (unpickling in the loader workers asks before they exist)
    if name in ("dataset", "folder", "levels", "arrays", "names") or name.startswith("__"):
      raise AttributeError(name)
    return getattr(self.dataset, name)

  def __len__(self):
    return len(self.dataset)

  def window_targets(self, index):
    if self.arrays is None:
      self.arrays = {name: np.load(Path(self.folder) / f"{name}.npy", mmap_mode="r") for name in self.names}
    episode, start = self.dataset.clip_indices[index]
    first = int(self.dataset.offsets[episode]) + start
    rows = slice(first, first + self.dataset.span, self.dataset.frameskip)
    targets = {f"ft_{name}": torch.as_tensor(np.array(self.arrays[name][rows]).astype(np.int64) if name == "events" else np.array(self.arrays[name][rows])) for name in self.names}
    targets["ft_codes"], targets["ft_objects"], targets["ft_change"] = targets["ft_codes"].long(), targets["ft_objects"].long(), targets["ft_change"].long()
    targets["ft_level"] = torch.as_tensor(self.levels[rows].astype(np.int64))
    return targets

  def __getitem__(self, index):
    return {**self.dataset[index], **self.window_targets(index)}

  def __getitems__(self, indices):
    return [{**window, **self.window_targets(index)} for index, window in zip(indices, self.dataset.__getitems__(indices))]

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
           With extensions.fact_heads or extensions.latent_shaping it is wrapped in WindowFacts, which adds
           "facts": [T, F]; SIDE EFFECT: sets cfg.data.fact_names (the F columns).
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

  grid_transform = (dt.transforms.WrapTorchTransform(ArcGridToPixels(cfg.img_size), source="grid", target="pixels", ))  # [4096]->[3,224,224]
  action_transform = (dt.transforms.WrapTorchTransform(ArcActionEncoding(), source="action", target="action", ))  # [3]->[9]
  dataset.transform = (dt.transforms.Compose(grid_transform, action_transform, ))  # run them in order for every item
  action_input_dim = 9  # 7 action one-hot + x + y

  with open_dict(cfg):
    cfg.model.action_encoder.input_dim = (action_input_dim)

  print(f"Dataset: {dataset_name}")
  print(f"Samples: {len(dataset)}")  # number of 4-state windows across ALL episodes
  print(f"Action encoder input: {action_input_dim}")

  if cfg.extensions.counterfactual_keys and not (cfg.extensions.fact_heads or cfg.extensions.latent_shaping):
    raise ValueError("extensions.counterfactual_keys only feeds extensions.fact_heads and extensions.latent_shaping: switch one of them on")
  if cfg.extensions.fact_heads or cfg.extensions.latent_shaping:
    # The game facts of every row, collected once per dataset by replaying its episodes (environments/arc_facts.py, one part per array task):
    # the Lance table stores only grids and actions. Rows no part covers, or whose replay differed from the recording, keep -1 (ignored by both losses).
    folder = facts_data_dir(cfg.data.game, cfg.data.dataset)
    parts = sorted(folder.glob("part*.npz"))
    if not parts:
      raise FileNotFoundError(f"No facts for {cfg.data.dataset} in {folder}: run python -m master_thesis.environments.arc_facts --dataset {cfg.data.dataset} first")
    names = [json.loads(part.with_suffix(".json").read_text(encoding="utf-8"))["facts"] for part in parts]
    if any(part_names != names[0] for part_names in names):
      raise ValueError(f"The parts in {folder} store different facts")
    facts = np.full((int(sum(dataset.lengths)), len(names[0])), -1, dtype=np.int16)
    for part in parts:
      stored = np.load(part)
      facts[stored["rows"]] = stored["facts"]
    print(f"Facts: {folder}, {len(parts)} parts, {(facts[:, names[0].index('level')] < 0).mean():.2%} of the rows without facts")
    key_patches = np.load(folder / "key_patches.npz")["patches"] if cfg.extensions.counterfactual_keys else None  # written by the facts job's task 0
    dataset = WindowFacts(dataset, facts, key_patches)
    with open_dict(cfg):
      cfg.data.fact_names = names[0]
  if cfg.factors.get("targets"):
    # The discovered factors' targets of every row, computed once (training/factor_targets.py) for the factors in factors.path: lewm_forward
    # reads them instead of matching every frame (the m10 fine-tunes ran at 0.6 steps/s matching families of ~100 looks on every step)
    folder = Path(cfg.factors.targets) if Path(cfg.factors.targets).is_absolute() else stablewm_home() / cfg.factors.targets
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta["rows"] != int(sum(dataset.lengths)) or meta["dataset"] != cfg.data.dataset:
      raise ValueError(f"{folder} holds {meta['rows']} rows of {meta['dataset']}, the run reads {int(sum(dataset.lengths))} rows of {cfg.data.dataset}")
    dataset = WindowFactorTargets(dataset, folder, np.asarray(dataset.get_col_data("start_level")).reshape(-1).astype(np.int16), events=bool(cfg.factors.get("events")))
    with open_dict(cfg):
      cfg.factors.targets_meta = {"factors": meta["factors"], "templates": [family["templates"] for family in meta["families"]],
                                  "several_looks": meta["several_looks"], "look_offsets": meta["look_offsets"]}
    print(f"Factor targets: {folder} ({meta['rows']} rows, {len(meta['families'])} families, look changes in {meta['change_share']:.2%} of the rows)")
  return dataset  # {"pixels":[T,3,224,224], "action":[T,9], "grid":[T,4096]} (+ "facts":[T,F]) (+ "ft_*": the factor targets)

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
    change_rows = None
    if sampling_cfg.get("change_share", 0.0) > 0:  # the look changes found by training/factor_targets.py (per row: an object of a family with several looks changes it in place)
      if not cfg.factors.get("targets"):
        raise ValueError("sampling.change_share needs factors.targets (training/factor_targets.py writes change.npy)")
      folder = Path(cfg.factors.targets) if Path(cfg.factors.targets).is_absolute() else stablewm_home() / cfg.factors.targets
      # [rows]: change.npy uint16, bit f = a look change of family f; with factors.events events.npy uint32, also bit 16 + f = a change of family f's count
      flags = np.load(folder / "events.npy").astype(np.int64) if cfg.factors.get("events") else np.load(folder / "change.npy").astype(np.int64)
      rates = {bit: float(((flags >> bit) & 1).mean()) for bit in range(32) if ((flags >> bit) & 1).any()}
      rare = [bit for bit, rate in rates.items() if rate <= sampling_cfg.change_max_rate]  # rare events only: one that happens often is no rare event
      print(f"Events per family (share of rows; look f, count 16 + f): {', '.join(f'{bit}: {rate:.3%}' for bit, rate in rates.items())}; rare (<= {sampling_cfg.change_max_rate:.1%}): {rare}")
      change_rows = (flags & sum(1 << bit for bit in rare)) > 0
    sampler = build_arc_sampler(dataset=dataset, train_indices=window_groups[0], success_probability_sampling=sampling_cfg.success_probability_sampling, seed=int(cfg.seed) + 1,
                                change_share=float(sampling_cfg.get("change_share", 0.0)), change_rows=change_rows, change_exclude_levels=tuple(sampling_cfg.get("change_exclude_levels", ())), )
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

def build_arc_sampler(dataset, train_indices, success_probability_sampling, seed, change_share=0.0, change_rows=None, change_exclude_levels=()):
  """
  Build a weighted sampler so training draws windows by LEVEL and by OUTCOME, not uniformly.

  GETS:    dataset -- the windowed Lance view (used for its metadata columns + episode geometry).
           train_indices -- the window indices that belong to the TRAIN split (from build_dataloaders).
           success_probability_sampling -- p in (0,1): within a level, the share of draws that should
             come from SUCCESSFUL episodes (the rest from failed ones).
           seed -- RNG seed for the sampler (caller passes cfg.seed + 1).
           change_share / change_rows / change_exclude_levels -- with change_share > 0: that share of the draws goes, uniformly, to
             the train windows with a look change inside (change_rows [rows] bool: from this row to the next an object changes its
             look in place, training/factor_targets.py), except windows of the excluded levels (level 4: the training data's only
             shape changer, whose changes must stay unseen); the rest is drawn as below. A rare move that decides the outcome (a key
             that turns) is worth little in the average prediction loss, so the latent never needs what predicts it (the changers).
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

  if change_share > 0:
    counted = np.concatenate([[0], np.cumsum(change_rows)])
    flagged = torch.zeros(len(train_indices), dtype=torch.bool)
    for position, window_index in enumerate(train_indices):
      episode, start = dataset.clip_indices[window_index]
      first = int(dataset.offsets[episode]) + start
      flagged[position] = bool(metadata[episode][0] not in change_exclude_levels and counted[first + dataset.span - 1] - counted[first] > 0)  # a change between two of the window's frames
    if not flagged.any():
      raise ValueError("sampling.change_share: no train window holds a look change")
    weights = (1 - change_share) * weights / weights.sum() + change_share * flagged.double() / flagged.sum()
    print(f"Change sampler: {int(flagged.sum())} of {len(train_indices)} train windows hold a look change (levels {sorted(change_exclude_levels)} left out); they get {change_share:.0%} of the draws")

  return torch.utils.data.WeightedRandomSampler(weights=weights, num_samples=len(train_indices), replacement=True, generator=torch.Generator().manual_seed(seed), )

def region_codes(grids, boxes, books):
  """
  GETS:    grids [N, 64, 64] colour indices; boxes -- per discovered region [row0, row1, col0, col1] (end excluded);
           books -- per region its looks [K, rows, columns] (training/factor_discovery.py).
  DOES:    compares each region's pixels with every look of its codebook.
  RETURNS: codes [N, regions] long: the matching look, -1 = a look not in the codebook.
  """
  codes = []
  for (row0, row1, col0, col1), book in zip(boxes, books):
    match = (grids[:, None, row0:row1, col0:col1] == book[None].to(grids.dtype)).flatten(2).all(dim=-1)  # [N, looks]
    codes.append(torch.where(match.any(dim=-1), match.float().argmax(dim=-1), torch.full((len(grids),), -1, device=grids.device, dtype=torch.long)))
  return torch.stack(codes, dim=-1)

def find_objects(grids, colours, shapes):
  """
  GETS:    grids [N, 64, 64] colour indices; colours -- per discovered object family its colour, or -1 for a family whose
           shapes are colour patterns; shapes -- per family its exact shapes [height, width] uint8: with a colour, masks (1 =
           the object's pixels; training/factor_discovery.py --objects); with -1, patterns (1 + the colour of each of the
           object's pixels, 0 = not the object's; --multicolour, objects of several colours such as a sprite).
  DOES:    an object of a family sits where every pixel of one of its patterns has the pattern's colour and no pixel next to
           the object (4-neighbourhood) continues one of its pixels in that pixel's colour: exactly a connected area of that
           pattern, as discovery found them (one colour: an area of that colour of exactly that shape, nothing of the colour
           around it). Found by two convolutions per colour, over all of a family's patterns at once (outside the grid counts as
           another colour).
  RETURNS: {"descriptor": [N, families, 4] float -- the same four numbers for every family: how many objects, how many pixels
                          they cover, the row and the column of the centre of those pixels (centre 0 without objects),
            "occupancy":  [N, families, 256] float -- which 4x4 patches of the grid hold an object's top-left pixel,
            "pixels":     [N, families, 64, 64] bool -- the objects' pixels,
            "starts":     [N, families, 64, 64] long -- at each object's top-left pixel 1 + the index of its shape, else 0,
            "shape_counts": [N, families, most shapes of a family] float -- how many objects show each of the family's shapes
                          (its look: e.g. which of 16 outlines; zeros beyond a family's own shapes)}
  """
  plus = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=grids.device)[None, None]
  places = torch.arange(64, device=grids.device, dtype=torch.float32)
  most = max(len(family) for family in shapes)
  descriptors, occupancy, pixels, all_starts, all_counts = [], [], [], [], []
  with torch.autocast(device_type=grids.device.type, enabled=False):  # exact counts
    for colour, family in zip(colours, shapes):
      # every pattern of the family padded to the family's largest size (+ a ring for the pixels next to it), below and right of the
      # shape, so the patterns are matched together (in groups of 16: memory); the grid gets as much room below and right, so every
      # shape is tested at every top-left pixel. Output position = the shape's top-left pixel.
      patterns = [shape.long() * (colour + 1) if colour >= 0 else shape.long() for shape in family]  # 1 + the colour of each of the object's pixels, 0 elsewhere
      height, width = max(pattern.shape[0] for pattern in patterns), max(pattern.shape[1] for pattern in patterns)
      stacked = torch.stack([F.pad(pattern, (1, 1 + width - pattern.shape[1], 1, 1 + height - pattern.shape[0])) for pattern in patterns])  # [S, height + 2, width + 2]
      padded = F.pad(grids.long(), (1, 1 + width, 1, 1 + height), value=-1)  # [N, 66 + height, 66 + width], outside the grid: no colour
      starts = torch.zeros(len(grids), 64, 64, device=grids.device, dtype=torch.long)
      covered = torch.zeros(len(grids), 64, 64, device=grids.device)
      counts = torch.zeros(len(grids), most, device=grids.device)
      for first in range(0, len(patterns), 16):
        group = stacked[first:first + 16]  # [s, height + 2, width + 2]
        inside = (group > 0).float()[:, None]  # [s, 1, height + 2, width + 2]
        hits, continued = 0, 0
        for used in (group.unique() - 1).tolist():
          if used < 0:
            continue
          is_colour = (padded == used).float()[:, None]  # [N, 1, 66 + height, 66 + width]
          own = (group == used + 1).float()[:, None]  # the objects' pixels of this colour
          border = ((F.conv2d(own, plus, padding=1) > 0) & (inside == 0)).float()  # the pixels next to them outside the object
          hits = hits + F.conv2d(is_colour, own)  # [N, s, 65, 65]
          continued = continued + F.conv2d(is_colour, border)
        match = ((hits.round() == inside.sum(dim=(1, 2, 3))[None, :, None, None]) & (continued.round() == 0))[:, :, :64, :64].float()  # [N, s, 64, 64] (rounded: batched convolutions are not exact)
        numbers = torch.arange(first + 1, first + 1 + len(group), device=grids.device)
        starts = torch.maximum(starts, (match * numbers[None, :, None, None]).amax(dim=1).long())  # 1 + the index of the shape found there (the last one where two would fit)
        covered = torch.maximum(covered, F.conv_transpose2d(match, inside[:, :, 1:, 1:])[:, 0, :64, :64].clamp(max=1))  # the shapes stamped at every match: [N, 64, 64]
        counts[:, first:first + len(group)] = match.flatten(2).sum(dim=2)
      area = covered.sum(dim=(1, 2))
      centre_row = (covered.sum(dim=2) * places).sum(dim=1) / area.clamp(min=1)
      centre_column = (covered.sum(dim=1) * places).sum(dim=1) / area.clamp(min=1)
      descriptors.append(torch.stack([(starts > 0).sum(dim=(1, 2)).float(), area, centre_row, centre_column], dim=-1))
      occupancy.append(F.max_pool2d((starts > 0).float()[:, None], 4)[:, 0].flatten(1))
      pixels.append(covered > 0)
      all_starts.append(starts)
      all_counts.append(counts)
  return {"descriptor": torch.stack(descriptors, dim=1), "occupancy": torch.stack(occupancy, dim=1), "pixels": torch.stack(pixels, dim=1), "starts": torch.stack(all_starts, dim=1),
          "shape_counts": torch.stack(all_counts, dim=1)}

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
             facts      -- fact heads on real, imagined (and counterfactual) latents (extensions.fact_heads; batch["facts"] [B, T, F])
             shaping    -- latent distances of frame pairs follow D^2 of their facts (extensions.latent_shaping)
             (counterfactual frames: one per window with another key shape, for both of these; extensions.counterfactual_keys)
             factors    -- discovered regions' looks and object families' places and looks (extensions.factor_heads / object_heads / object_looks,
                           training/factor_discovery.py), with counterfactual frames (extensions.counterfactual_factors / counterfactual_objects /
                           swap_objects) and a floor on their room in the latent (extensions.room_floor)
           Logs every term each training step, and world-model metrics once per val epoch.
  RETURNS: {"loss", one entry per term} -- spt backprops on "loss".
  """
  extensions = cfg.extensions
  history_size = cfg.wm.history_size
  channel = extensions.factor_channel  # the source model is frozen, only the factor channel learns (see the discovered factors below): no prediction, SIGReg or action loss of its own

  if extensions.patch_channel:
    # Patch channel: the source model (init_weights) stays frozen and exactly as it was; only model.patch_predictor learns. The ViT's CLS token
    # drops the changers while its patch tokens hold them (eval/changer_diagnostics.py), so the 8 x 8 grid of the frozen encoder's layer-6 patch
    # tokens (2 x 2 stacked: nothing averaged) is imagined next to the state latent, as the planner will (distance "patch"): from the first
    # real frame, num_preds moves along the window's actions, each step from the grid so far, the source model's own imagined state latent there
    # and the action latent. Loss: squared error of every imagined grid against the real frame's (the targets are frozen features: nothing to
    # collapse), discounted per step as the rollout loss.
    num_preds = cfg.wm.num_preds
    for module in (self.model.encoder, self.model.projector, self.model.predictor, self.model.pred_proj, self.model.action_encoder):
      module.eval()  # frozen: no dropout (Lightning puts the whole module back into train mode every epoch)
    pixels = batch["pixels"][:, :num_preds + 1]
    windows_count = pixels.shape[0]
    with torch.no_grad():
      output = self.model.encoder(pixels.flatten(0, 1).float(), interpolate_pos_encoding=True, output_hidden_states=True)  # one pass: CLS and patch tokens
      embeddings = self.model.projector(output.last_hidden_state[:, 0]).unflatten(0, (windows_count, num_preds + 1))  # [B, K + 1, 192]
      grids = self.model.patch_predictor.stack(output.hidden_states[self.model.patch_predictor.layer][:, 1:]).unflatten(0, (windows_count, num_preds + 1))  # [B, K + 1, 64, 768]
      action_embeddings = self.model.action_encoder(batch["action"][:, :num_preds + 1])  # [B, K + 1, 192]
      imagined_states = self.model.predict_rollout(embeddings[:, :1], action_embeddings[:, :num_preds], history_size)  # the source model's rollout from frame 0  [B, K, 192]
      states = torch.cat([embeddings[:, :1], imagined_states[:, :-1]], dim=1)  # the state latent each imagined step starts from  [B, K, 192]
    current, steps = grids[:, 0], []
    for step in range(num_preds):
      current = self.model.predict_grid(current, states[:, step], action_embeddings[:, step])
      steps.append(current)
    imagined_grids = torch.stack(steps, dim=1)  # [B, K, 64, 768]
    step_errors = (imagined_grids.float() - grids[:, 1:].float()).pow(2).mean(dim=(0, 2, 3))  # [K]
    discount = cfg.loss.rollout.discount ** torch.arange(num_preds, device=step_errors.device, dtype=torch.float32)
    patch_loss = (discount / discount.sum() * step_errors).sum()
    loss = cfg.loss.patch.weight * patch_loss
    if self.training:
      self.log_dict({"train/loss": loss.detach(), "train/patch_loss": patch_loss.detach()}, on_step=True, on_epoch=False, sync_dist=True, )
    else:  # per step the error relative to "nothing changes" (0 = perfect, 1 = no better than copying the first grid), over all tokens and over the tokens that change
      stay = (grids[:, 1:].float() - grids[:, :1].float()).pow(2)  # [B, K, 64, 768]
      changes = stay.mean(dim=-1) > 1e-2  # [B, K, 64]: tokens whose content changed since the first frame
      token_errors = (imagined_grids.float() - grids[:, 1:].float()).pow(2).mean(dim=-1)  # [B, K, 64]
      metrics = {"patch_loss": patch_loss}
      for k in range(num_preds):
        metrics[f"patch_k{k + 1}"] = step_errors[k] / stay[:, k].mean().clamp(min=1e-8)
        if changes[:, k].any():
          metrics[f"patch_changed_k{k + 1}"] = token_errors[:, k][changes[:, k]].mean() / stay[:, k].mean(dim=-1)[changes[:, k]].mean().clamp(min=1e-8)
      metrics["patch_changed_share"] = changes.float().mean()
      self.log_dict({f"val/{name}": value for name, value in metrics.items()}, on_step=False, on_epoch=True, sync_dist=True, )
    return {"loss": loss, "patch_loss": patch_loss}

  if extensions.grid_predictor:
    # B1: the source model's encoder stays frozen (init_weights; its predictor is not used), ONE predictor (model.grid_predictor) imagines the
    # state latent and the 8 x 8 grid of the encoder's layer-6 patch tokens together: per frame 64 grid tokens + 1 global token, attention
    # within a frame and to earlier frames, so the latent's prediction can look at the places (Stage A: the grid saw the latent, the latent
    # never the grid). Trained as the rollout loss: from 1, 2, ..., loss.rollout.context real frames num_preds moves along the window's
    # actions, feeding its own predictions back; targets = the frozen encoder's grids and latents of the real frames (frozen features:
    # nothing to collapse). Loss: discounted squared error per step of the grid (loss.grid.weight) and of the latent (loss.grid.global_weight).
    context, num_preds = cfg.loss.rollout.context, cfg.wm.num_preds
    for module in (self.model.encoder, self.model.projector, self.model.predictor, self.model.pred_proj, self.model.action_encoder):
      module.eval()  # frozen: no dropout (Lightning puts the whole module back into train mode every epoch)
    pixels = batch["pixels"][:, :context + num_preds]
    windows_count, frames = pixels.shape[:2]
    with torch.no_grad():
      output = self.model.encoder(pixels.flatten(0, 1).float(), interpolate_pos_encoding=True, output_hidden_states=True)  # one pass: CLS and patch tokens
      embeddings = self.model.projector(output.last_hidden_state[:, 0]).unflatten(0, (windows_count, frames))  # [B, context + K, 192]
      grids = self.model.grid_predictor.stack(output.hidden_states[self.model.grid_predictor.layer][:, 1:]).unflatten(0, (windows_count, frames))  # [B, context + K, 64, 768]
      action_embeddings = self.model.action_encoder(batch["action"][:, :frames])  # [B, context + K, 192]
    discount = cfg.loss.rollout.discount ** torch.arange(num_preds, device=embeddings.device, dtype=torch.float32)
    discount = discount / discount.sum()
    grid_errors, global_errors, first_rollout = {}, {}, None  # real start frames -> MSE of each step [K]
    grid_only = not self.model.grid_predictor.global_token  # grid only: no state latent in or out, no latent loss
    for real in range(1, context + 1):
      imagined_grids, imagined_latents = self.model.rollout_grid(grids[:, context - real:context], None if grid_only else embeddings[:, context - real:context],
                                                                 action_embeddings[:, context - real:context + num_preds - 1], self.model.grid_predictor.num_frames)  # [B, K, 64, 768], [B, K, 192]; history = the frames the grid predictor attends to
      grid_errors[real] = (imagined_grids.float() - grids[:, context:].float()).pow(2).mean(dim=(0, 2, 3))
      global_errors[real] = torch.zeros(num_preds, device=grids.device) if grid_only else (imagined_latents.float() - embeddings[:, context:].float()).pow(2).mean(dim=(0, 2))
      if real == 1:
        first_rollout = (imagined_grids.detach(), None if grid_only else imagined_latents.detach())  # the planner's case: one real frame
    grid_loss = sum((discount * errors).sum() for errors in grid_errors.values()) / context
    global_loss = sum((discount * errors).sum() for errors in global_errors.values()) / context
    loss = cfg.loss.grid.weight * grid_loss + cfg.loss.grid.global_weight * global_loss
    if self.training:
      self.log_dict({"train/loss": loss.detach(), "train/grid_loss": grid_loss.detach(), "train/global_loss": global_loss.detach()}, on_step=True, on_epoch=False, sync_dist=True, )
    else:  # from one real frame, per step the error relative to "nothing changes" (0 = perfect, 1 = no better than copying the last real frame)
      imagined_grids, imagined_latents = first_rollout
      stay = (grids[:, context:].float() - grids[:, context - 1:context].float()).pow(2)  # [B, K, 64, 768]
      changes = stay.mean(dim=-1) > 1e-2  # [B, K, 64]: tokens whose content changed since the last real frame
      token_errors = (imagined_grids.float() - grids[:, context:].float()).pow(2).mean(dim=-1)  # [B, K, 64]
      latent_stay = (embeddings[:, context:].float() - embeddings[:, context - 1:context].float()).pow(2).mean(dim=(0, 2))  # [K]
      metrics = {"loss": loss, "grid_loss": grid_loss, "global_loss": global_loss, "grid_changed_share": changes.float().mean()}
      for k in range(num_preds):
        metrics[f"grid_k{k + 1}"] = token_errors[:, k].mean() / stay[:, k].mean().clamp(min=1e-8)
        if changes[:, k].any():
          metrics[f"grid_changed_k{k + 1}"] = token_errors[:, k][changes[:, k]].mean() / stay[:, k].mean(dim=-1)[changes[:, k]].mean().clamp(min=1e-8)
        if not grid_only:
          metrics[f"global_k{k + 1}"] = global_errors[1][k] / latent_stay[k].clamp(min=1e-8)
      self.log_dict({f"val/{name}": value for name, value in metrics.items()}, on_step=False, on_epoch=True, sync_dist=True, )
    return {"loss": loss, "grid_loss": grid_loss, "global_loss": global_loss}

  shuffled, shuffle_check = None, None  # extensions.shuffle_windows: [B, families] the families moved in every frame of their window; in validation whether their derived targets are exact
  if extensions.shuffle_windows and (self.training or cfg.factors.shuffle_in_validation):
    # Shuffled windows: in a share of the windows (factors.shuffle_share; never sampling.change_exclude_levels, level 4: the shape changer) every movable
    # family that stays exactly as it is in all the window's frames (same places, same looks, so no event) and never comes within one move of the player
    # (factors.player_family; one move = factors.move_step pixels in one of the four directions) gets new places, the same in every frame: floor in every
    # frame, on the movement grid, reachable from the player, touching no other object (as move_family's margin), outside the player's one-move reach in
    # every frame and outside the discovered regions. The player meets such an object neither at its old nor at its new place within the window, so every
    # transition stays the game's own: the prediction loss sees the same dynamics in another layout, and the position heads can only read these places
    # from the frame (elsewhere they can be recalled from the level: every earlier run's maps memorised the levels). Grid, pixels and the stored targets
    # of all the window's frames change with it: the centre shifts by the moved pixels, the family's map and object list are rebuilt.
    grids = batch["grid"].reshape(*batch["grid"].shape[:2], 64, 64).clone()  # [B, T, 64, 64]
    batch_windows, window_length = grids.shape[:2]
    lists, raw = batch["ft_objects"].clone(), batch["ft_descriptor"].float().clone()  # [B, T, families, M], [B, T, families, 4]
    maps = ((batch["ft_maps"].long()[..., None] >> torch.arange(7, -1, -1, device=grids.device)) & 1).flatten(-2)  # [B, T, families, 256] (numpy's packbits: the first patch in the highest bit)
    rows, height, width = torch.arange(batch_windows, device=grids.device), self.object_patterns.shape[-2], self.object_patterns.shape[-1]
    down, across = torch.arange(height, device=grids.device)[None, :, None], torch.arange(width, device=grids.device)[None, None, :]
    stamp = lambda pattern, at: torch.zeros(len(at), 64 + height, 64 + width, dtype=pattern.dtype, device=pattern.device).index_put_(  # as place below, for any number of frames
        (torch.arange(len(at), device=at.device)[:, None, None].expand(-1, height, width), ((at // 64)[:, None, None] + down).expand(-1, -1, width), ((at % 64)[:, None, None] + across).expand(-1, height, -1)), pattern)[:, :64, :64]
    cross = torch.tensor([[[[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]]]], device=grids.device)
    near = lambda mask: F.max_pool2d(mask.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0  # 8-neighbourhood
    player, step = cfg.factors.player_family, cfg.factors.move_step
    chosen = (torch.rand(batch_windows, device=grids.device) < cfg.factors.shuffle_share) & ~torch.isin(batch["ft_level"][:, 0], torch.tensor(list(cfg.sampling.change_exclude_levels), device=grids.device))
    eligible = (lists == lists[:, :1]).all(dim=3).all(dim=1) & (lists[:, 0] > 0).any(dim=-1) & self.movable_families[None] & chosen[:, None]  # [B, families]
    eligible[:, player] = False
    # the player's body in every frame and where one move could take it: an object there could meet it
    body_lists = lists[:, :, player].flatten(0, 1)  # [B T, M]
    body = torch.zeros(batch_windows * window_length, 64, 64, dtype=torch.bool, device=grids.device)
    for slot in range(body_lists.shape[1]):
      body |= stamp(self.object_patterns[player, (body_lists[:, slot] // 4096 - 1).clamp(min=0)] * (body_lists[:, slot] > 0)[:, None, None], body_lists[:, slot] % 4096) > 0
    padded = F.pad(body, (step, step, step, step))
    reach = body | padded[:, :64, step:step + 64] | padded[:, 2 * step:, step:step + 64] | padded[:, step:step + 64, :64] | padded[:, step:step + 64, 2 * step:]
    forbidden = reach.unflatten(0, (batch_windows, window_length)).any(dim=1)  # [B, 64, 64]
    regions = torch.zeros(64, 64, dtype=torch.bool, device=grids.device)
    for row0, row1, col0, col1 in cfg.factors.boxes:
      regions[row0:row1, col0:col1] = True
    places = torch.arange(64, device=grids.device)
    shuffled = torch.zeros(batch_windows, len(cfg.factors.object_templates), dtype=torch.bool, device=grids.device)
    for family in range(len(cfg.factors.object_templates)):
      if not eligible[:, family].any():
        continue
      family_list = lists[:, 0, family]  # [B, M]: the same in every frame
      looks, old = (family_list // 4096 - 1).clamp(min=0), family_list % 4096
      patterns = self.object_patterns[family][looks]  # [B, M, height, width]
      erase = torch.zeros(batch_windows, 64, 64, dtype=torch.bool, device=grids.device)
      for slot in range(family_list.shape[1]):
        erase |= stamp(patterns[:, slot] * (family_list[:, slot] > 0)[:, None, None], old[:, slot]) > 0
      active = eligible[:, family] & ~(near(erase) & forbidden).flatten(1).any(dim=1)  # its old places out of the player's reach in every frame (and not touching it)
      exists = (family_list > 0) & active[:, None]  # [B, M]
      erase &= active[:, None, None]
      ring = (F.conv2d(erase.float()[:, None], cross, padding=1)[:, 0] > 0) & ~erase
      fill = (F.one_hot(grids[:, 0].long(), 16) * ring[..., None]).sum(dim=(1, 2)).argmax(dim=1)  # the floor around them
      grids = torch.where(erase[:, None], fill[:, None, None, None].to(grids.dtype), grids)
      floor = (grids == fill[:, None, None, None].to(grids.dtype)).all(dim=1)  # [B, 64, 64]: floor in every frame
      allowed = ((grids == fill[:, None, None, None].to(grids.dtype)) | torch.isin(grids.long(), self.background_colours)).all(dim=1)
      reachable = (F.conv2d(body.unflatten(0, (batch_windows, window_length))[:, 0].float()[:, None], cross, padding=1)[:, 0] > 0) & floor  # the floor connected to the player (frame 0; walls do not move)
      for _ in range(cfg.factors.move_reach_steps):
        reachable = near(reachable) & floor
      reachable = torch.where(reachable.flatten(1).any(dim=1)[:, None, None], reachable, floor)
      new = old.clone()
      for slot in range(family_list.shape[1]):
        mask = (patterns[:, slot] > 0).float()  # [B, height, width]
        usable = floor & reachable & ~near(~allowed) & ~near(forbidden) & ~regions[None]
        fits = F.conv2d(F.pad(usable.float(), (0, width, 0, height))[None], mask[:, None], groups=batch_windows)[0, :, :64, :64]
        on_grid = ((places[None, :, None] - (old[:, slot] // 64)[:, None, None]) % step == 0) & ((places[None, None, :] - (old[:, slot] % 64)[:, None, None]) % step == 0)
        valid = ((fits.round() == mask.sum(dim=(1, 2))[:, None, None]) & on_grid & exists[:, slot, None, None]).flatten(1)
        valid[rows, old[:, slot]] = False
        can = valid.any(dim=1)
        new[:, slot] = torch.where(can, torch.multinomial(valid.float().masked_fill(~can[:, None], 1.0), 1)[:, 0], old[:, slot])  # no place: it stays where it was
        painted = stamp(patterns[:, slot] * exists[:, slot, None, None], new[:, slot])  # 1 + colour
        grids = torch.where(painted[:, None] > 0, (painted[:, None] - 1).to(grids.dtype), grids)
        floor &= painted == 0
        allowed &= painted == 0
      # its targets in every frame: batch_windows, area and looks stay, the centre shifts by the moved pixels, the map and the object list follow the new places
      area, pixels = raw[:, 0, family, 1], self.template_area[family][looks] * exists  # [B], [B, M]
      raw[:, :, family, 2] += ((pixels * (new // 64 - old // 64)).sum(dim=1) / area.clamp(min=1) * (area > 0))[:, None]
      raw[:, :, family, 3] += ((pixels * (new % 64 - old % 64)).sum(dim=1) / area.clamp(min=1) * (area > 0))[:, None]
      rebuilt = torch.zeros(batch_windows, 256, dtype=maps.dtype, device=maps.device).scatter_add_(1, (new // 256) * 16 + (new % 64) // 4, exists.long()).clamp(max=1)
      maps[:, :, family] = torch.where(exists.any(dim=1)[:, None, None], rebuilt[:, None], maps[:, :, family])
      lists[:, :, family] = torch.where(exists[:, None], ((looks + 1) * 4096 + new)[:, None], lists[:, :, family])
      shuffled[:, family] = ((new != old) & exists).any(dim=1)
    windows_changed = shuffled.any(dim=1)
    if windows_changed.any():
      batch["grid"] = grids.reshape(batch_windows, window_length, -1).to(batch["grid"].dtype)
      batch["pixels"] = batch["pixels"].clone()
      batch["pixels"][windows_changed] = self.grid_to_pixels(grids[windows_changed].reshape(-1, 64 * 64)).reshape(-1, window_length, *batch["pixels"].shape[2:]).to(batch["pixels"].dtype)
      batch["ft_objects"], batch["ft_descriptor"] = lists, raw.to(batch["ft_descriptor"].dtype)
      batch["ft_maps"] = (maps.unflatten(-1, (32, 8)) << torch.arange(7, -1, -1, device=maps.device)).sum(dim=-1).to(batch["ft_maps"].dtype)
    if not self.training:  # validation (factors.shuffle_in_validation): the derived targets of the shuffled windows' frames against matching them afresh
      if windows_changed.any():
        shapes = [[getattr(self, f"object_template_{family}_{index}") for index in range(looks_count)] for family, looks_count in enumerate(cfg.factors.object_templates)]
        check = find_objects(grids[windows_changed].reshape(-1, 64, 64), cfg.factors.object_colours, shapes)
        derived_maps = maps[windows_changed].flatten(0, 1)
        shuffle_check = ((check["descriptor"] - raw[windows_changed].flatten(0, 1)).abs().amax(dim=(1, 2)) < 1e-3) & (check["occupancy"] == derived_maps).flatten(1).all(dim=1)
      else:
        shuffle_check = torch.ones(0, dtype=torch.bool, device=grids.device)

  # ViT treats all frames as independent images - the encoder never sees context, the predictor does
  if channel:
    for module in (self.model.encoder, self.model.projector, self.model.predictor, self.model.pred_proj, self.model.action_encoder):
      module.eval()  # frozen: no dropout, BatchNorm statistics fixed (Lightning puts the whole module back into train mode every epoch)
    with torch.no_grad():
      output = self.model.encode(batch)
  elif extensions.patch_joint:  # as JEPA.encode, but one pass also returns the patch tokens of the grid predictor's layer (the grid, below)
    windows_count, frames = batch["pixels"].shape[:2]
    encoded = self.model.encoder(batch["pixels"].flatten(0, 1).float(), interpolate_pos_encoding=True, output_hidden_states=True)
    output = {"emb": self.model.projector(encoded.last_hidden_state[:, 0]).unflatten(0, (windows_count, frames)), "act_emb": self.model.action_encoder(batch["action"])}
    patch_tokens = encoded.hidden_states[(self.model.grid_predictor if cfg.patch.grid_only else self.model.patch_predictor).layer][:, 1:]  # [B * T, 256, 192]
  else:
    output = self.model.encode(batch)  # JEPA.encode flattens [B,T,...] -> [B*T,...], runs the ViT + projector, reshapes back. Adds "emb" (state latents) and "act_emb" (action latents) to the dict.
  embeddings = output["emb"]  # z0..z(T-1)   [B, T, 192]
  action_embeddings = output["act_emb"]  # e(a0)..e(a(T-1))  [B, T, 192]
  terms = {}  # every loss term: logged name -> (weight in the total loss, value)
  imagined = []  # every prediction made below with the window frames it predicts: (latents [B, n, 192], slice of frames); the fact heads read them too

  # --- prediction: one-step, rollout, or both ---
  if extensions.one_step_loss and not channel:
    # LeWM: one-step teacher-forced prediction on the window's first history_size + 1 frames. The predictor sees the real z0..z2 (and the actions taken in them)
    # and predicts z1..z3, every position one step ahead. Targets NOT detached: the encoder is trained from both sides, SIGReg alone prevents collapse.
    predictions = self.model.predict(embeddings[:, :history_size], action_embeddings[:, :history_size])  # ẑ1..ẑ3  [B, 3, 192]
    terms["pred_loss"] = (cfg.loss.one_step.weight, (predictions - embeddings[:, 1:history_size + 1]).pow(2).mean())
    imagined.append((predictions, slice(1, history_size + 1)))
  if extensions.rollout_loss and not channel:
    # Rollout loss (Semigroup-JEPA, Liu et al. 2026, arXiv:2609.10464): imagine K steps from real frames, feeding predictions back as the planner does; the predictor
    # always sees the last history_size latents, so after a few steps only its own predictions. The error at every step flows back into predictor AND encoder,
    # so the encoder has to keep what the predictor needs to carry forward.
    # The paper starts from H real frames. We start from 1, 2, ..., context real frames (the last ones before the targets) and average: the planner and every episode
    # start with a single real frame, and longer real histories teach the predictor to use them, like LeWM's one-step loss trains every context length at once.
    context, num_preds = cfg.loss.rollout.context, cfg.wm.num_preds  # the window: z0..z(context-1) real context, then K targets
    targets = embeddings[:, context:]  # z(context)..z(context+K-1), the same K targets for every start length  [B, K, 192]
    weights = cfg.loss.rollout.discount ** torch.arange(num_preds, device=embeddings.device, dtype=torch.float32)  # gamma^(k-1): later, more uncertain steps count a bit less
    samples = torch.ones(embeddings.shape[0], num_preds, device=embeddings.device)  # weight of every window's step in the step's mean [B, K]
    if cfg.loss.rollout.change_weight != 1:
      # loss.rollout.change_weight: a target from a look change on (an object keeps its place and shows another look, training/factor_targets.py change: a
      # key that turns) counts this many times, as if such moves were drawn that much more often. Predicting it needs to know what the player stepped
      # on, the changers' places; unweighted it is a small part of the loss (the key box is a few pixels, 7% of the moves), so the encoder has no
      # reason to keep them. Not for the excluded levels (level 4: the training data's only shape changer, whose changes must stay unseen)
      changed = (batch["ft_change"][:, context - 1:context + num_preds - 1] > 0).cumsum(dim=1) > 0  # [B, K]: a change between the last real frame and the target
      excluded = torch.isin(batch["ft_level"][:, 0], torch.tensor(list(cfg.sampling.change_exclude_levels), device=embeddings.device))
      samples = torch.where(changed & ~excluded[:, None], torch.full_like(samples, cfg.loss.rollout.change_weight), samples)
    step_errors = {}  # real start frames -> MSE of each step [K]
    for real in range(1, context + 1):
      predictions = self.model.predict_rollout(embeddings[:, context - real:context], action_embeddings[:, context - real:context + num_preds - 1], history_size)  # [B, K, 192]
      step_errors[real] = ((predictions - targets).pow(2).mean(dim=2) * samples).sum(dim=0) / samples.sum(dim=0)  # targets NOT detached, as before and as in the paper
      imagined.append((predictions, slice(context, context + num_preds)))
      if real == 1:
        rollout_from_one = predictions  # the planner's case (one real frame): the patch channel imagines its grid along it (extensions.patch_joint)
    terms["rollout_pred_loss"] = (cfg.loss.rollout.weight, sum((weights / weights.sum() * errors).sum() for errors in step_errors.values()) / context)  # normalized, so the loss keeps the scale of a single-step MSE

  if extensions.patch_joint:
    # Stage A trained from scratch together with everything else: the patch predictor imagines the 8 x 8 grid of this encoder's layer-6 patch tokens (2 x 2
    # stacked) from the last real frame along the latent predictor's imagined states (the rollout from one real frame above, detached: the grid loss does
    # not move the latent predictor or the action encoder), as the planner does (distance "patch"). The encoder changes during training, so the grid's
    # normalisation (mean / std per number) and how often each grid token changes per move (the planner's steady tokens) follow it as running averages.
    # patch.joint_gradient: false = the grid is read from the encoder without a gradient (the encoder learns only from the losses above, as Stage A's
    # frozen one did); true = the grid loss shapes the encoder too, with SIGReg on every grid position (each one's tokens over the batch an isotropic
    # Gaussian) against tokens made trivially predictable.
    # patch.grid_only: the grid-only predictor (model.grid_predictor, global_token false: 64 grid tokens per frame, no state latent in or out,
    # conditioned on the move alone) imagines the grid from the last real frame along the window's actions instead of the patch predictor along the
    # imagined latents; the state latent and its losses above stay only as the encoder's teacher, the planner plans on the grid alone.
    patch, start, num_preds = self.model.grid_predictor if cfg.patch.grid_only else self.model.patch_predictor, cfg.loss.rollout.context - 1, cfg.wm.num_preds
    if self.training:
      with torch.no_grad():
        raw = patch.stack(patch_tokens.detach()) * patch.std + patch.mean  # the stacked tokens before normalisation  [B * T, 64, 768]
        momentum = 1.0 if self.global_step == 0 else cfg.patch.stats_momentum  # the first step sets them
        patch.mean.lerp_(raw.mean(dim=(0, 1)).float(), momentum)
        patch.std.lerp_(raw.std(dim=(0, 1)).float().clamp(min=1e-3), momentum)
    # With joint_gradient the grid losses reach the encoder, scaled by patch.encoder_gradient_scale (the forward values stay); patch.target says where
    # the targets come from: online (this pass, with its gradient), detached (this pass, stop-gradient), ema (a slowly following encoder copy, kept
    # outside the module's state: not saved, a resumed run restarts it as a copy of the encoder)
    scale = float(cfg.patch.encoder_gradient_scale) if cfg.patch.joint_gradient else 0.0
    tokens = patch_tokens if scale == 1 else patch_tokens.detach() if scale == 0 else patch_tokens.detach() + scale * (patch_tokens - patch_tokens.detach())
    grids = patch.stack(tokens).unflatten(0, embeddings.shape[:2])  # [B, T, 64, 768]
    if self.training:
      with torch.no_grad():
        patch.change_rate.lerp_(((grids[:, 1:] - grids[:, :-1]).float().square().mean(dim=-1) > 1e-2).float().mean(dim=(0, 1)), cfg.patch.stats_momentum)
    if cfg.patch.joint_gradient and cfg.patch.target == "ema":
      target_encoder = self.__dict__.get("grid_target_encoder")
      if target_encoder is None:
        target_encoder = copy.deepcopy(self.model.encoder).requires_grad_(False).eval()
        self.__dict__["grid_target_encoder"] = target_encoder
      elif self.training:  # follows the encoder after every optimizer step
        with torch.no_grad():
          for target_parameter, parameter in zip(target_encoder.parameters(), self.model.encoder.parameters()):
            target_parameter.lerp_(parameter, 1 - cfg.patch.ema_momentum)
      with torch.no_grad():
        target_tokens = target_encoder(batch["pixels"].flatten(0, 1).float(), interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[patch.layer][:, 1:]
      target_grids = patch.stack(target_tokens).unflatten(0, embeddings.shape[:2])  # [B, T, 64, 768]
    elif cfg.patch.joint_gradient and cfg.patch.target == "detached":
      target_grids = grids.detach()
    else:  # online, or the grid read without a gradient (joint_gradient false)
      target_grids = grids
    if cfg.patch.grid_only:  # the grid alone, from the last real frame: no latent in or out
      imagined_grids, _ = self.model.rollout_grid(grids[:, start:start + 1], None, action_embeddings[:, start:start + num_preds].detach(), patch.num_frames)  # [B, K, 64, 768]
    else:
      states = torch.cat([embeddings[:, start:start + 1], rollout_from_one[:, :-1]], dim=1).detach()  # the latent each imagined move starts from  [B, K, 192]
      current, steps = grids[:, start], []
      for step in range(num_preds):
        current = self.model.predict_grid(current, states[:, step], action_embeddings[:, start + step].detach())
        steps.append(current)
      imagined_grids = torch.stack(steps, dim=1)  # [B, K, 64, 768]
    grid_targets = target_grids[:, start + 1:start + 1 + num_preds]  # [B, K, 64, 768]
    patch_errors = (imagined_grids.float() - grid_targets.float()).pow(2).mean(dim=(0, 2, 3))  # [K]
    # per window how badly grid and latent were predicted (from one real frame): the self-play learner's replay priority ("surprise", training/self_play.py)
    self.window_errors = ((imagined_grids.float() - grid_targets.float()).pow(2).mean(dim=(1, 2, 3)).detach() + (rollout_from_one.float() - embeddings[:, start + 1:start + 1 + num_preds].float()).pow(2).mean(dim=(1, 2)).detach())
    discount = cfg.loss.rollout.discount ** torch.arange(num_preds, device=embeddings.device, dtype=torch.float32)
    terms["patch_loss"] = (cfg.loss.patch.weight, (discount / discount.sum() * patch_errors).sum())
    if cfg.patch.joint_gradient:
      terms["patch_sigreg_loss"] = (cfg.loss.patch.sigreg_weight, self.sigreg(grids[:, start].transpose(0, 1)))  # per grid position over the batch: [64, B, 768], the last real frame of every window
    if extensions.patch_ensemble:
      # self-play M2's uncertainty: every member predicts the grid one move ahead from the real grid, real state latent and action (all detached: the
      # ensemble only measures what the model knows), each on its own random half of the windows (bootstrap), so where data is thin they disagree
      transitions = embeddings.shape[1] - 1
      members = self.model.patch_ensemble(grids[:, :-1].detach().flatten(0, 1), embeddings[:, :-1].detach().flatten(0, 1), action_embeddings[:, :-1].detach().flatten(0, 1))  # [K, B * (T-1), 64, 768]
      member_errors = (members.float() - grids[:, 1:].detach().flatten(0, 1).float()[None]).pow(2).mean(dim=(2, 3))  # [K, B * (T-1)]
      halves = (torch.rand(members.shape[0], embeddings.shape[0], device=embeddings.device) < 0.5).float().repeat_interleave(transitions, dim=1)  # per member its windows
      terms["ensemble_loss"] = (cfg.loss.patch.ensemble_weight, (member_errors * halves).sum() / halves.sum().clamp(min=1))
    if cfg.loss.patch.inverse_weight > 0:  # the grid's change has to name the move (model.grid_inverse); labels as Delta-JEPA's: the 7-way action, blocked moves left out
      inverse_logits = self.model.grid_inverse(grids[:, :-1], grids[:, 1:])  # [B, T-1, 7]
      one_hot = batch["action"][:, :-1, :7]
      inverse_targets = one_hot.argmax(dim=-1).masked_fill(one_hot.sum(dim=-1) == 0, -1)
      inverse_targets = inverse_targets.masked_fill((batch["grid"][:, 1:] != batch["grid"][:, :-1]).sum(dim=-1) <= cfg.loss.action.min_changed_cells, -1)
      usable = inverse_targets >= 0
      terms["grid_inverse_loss"] = (cfg.loss.patch.inverse_weight, F.cross_entropy(inverse_logits.flatten(0, 1).float(), inverse_targets.flatten(), ignore_index=-1) if usable.any() else inverse_logits.sum() * 0)
      if not self.training and usable.any():
        self.log("val/grid_inverse_accuracy", (inverse_logits.argmax(dim=-1) == inverse_targets)[usable].float().mean(), on_step=False, on_epoch=True, sync_dist=True)
    if not self.training:  # per step the error relative to "nothing changes" (copying the last real frame's grid), over all tokens and the tokens that change
      stay = (grid_targets.float() - target_grids[:, start:start + 1].float()).pow(2)  # [B, K, 64, 768]
      changes = stay.mean(dim=-1) > 1e-2
      token_errors = (imagined_grids.float() - grid_targets.float()).pow(2).mean(dim=-1)  # [B, K, 64]
      # collapse detector: how much of the grid still changes within a window (share of tokens and mean squared change, normalised units); a grid
      # made static to be trivially predictable shows here first
      self.log("val/grid_change_share", changes.float().mean(), on_step=False, on_epoch=True, sync_dist=True)
      self.log("val/grid_change_size", stay.mean(), on_step=False, on_epoch=True, sync_dist=True)
      for k in range(num_preds):
        self.log(f"val/patch_k{k + 1}", patch_errors[k] / stay[:, k].mean().clamp(min=1e-8), on_step=False, on_epoch=True, sync_dist=True)
        if changes[:, k].any():
          self.log(f"val/patch_changed_k{k + 1}", token_errors[:, k][changes[:, k]].mean() / stay[:, k].mean(dim=-1)[changes[:, k]].mean().clamp(min=1e-8), on_step=False, on_epoch=True, sync_dist=True)

  # --- SIGReg: anti-collapse ---
  sigreg_input = embeddings  # [B, T, D]; LeWM: SIGReg on the embeddings themselves
  if extensions.tc_sigreg:
    # TC-SIGReg (Liu et al. 2026, arXiv:2607.26924): regularize what changes within the window (embedding minus its mean over the window's frames) instead of the embedding itself, so the level layout (constant within a window) no longer competes with player motion for SIGReg's unit variance
    sigreg_input = embeddings - embeddings.mean(dim=1, keepdim=True)
  if not channel:
    terms["sigreg_loss"] = (cfg.loss.sigreg.weight, self.sigreg(sigreg_input.transpose(0, 1)))  # [B, T, D] -> [T, B, D]

  # --- action loss ---
  if extensions.delta_jepa and not channel:
    # Delta-JEPA (Zhang et al. 2026, arXiv:2606.31232): a decoder has to name the action from the latent difference alone,
    # which punishes actions that look alike in latent space - exactly the weakness we measured (tiny action_gap, now next_state/action_spread_*).
    action_logits = self.model.decode_action(embeddings[:, :-1], embeddings[:, 1:])  # [B, T-1, 7]: one guess per real transition z_t -> z_t+1 in the window
    one_hot = batch["action"][:, :-1, :7]  # the 7-way one-hot part of the 9-D action vector; a_t is the action taken IN state s_t, so it matches transition t
    action_targets = one_hot.argmax(dim=-1).masked_fill(one_hot.sum(dim=-1) == 0, -1)  # class 0..6; an all-zero one-hot is the synthetic end-of-episode action -> -1 = ignored
    changed_cells = (batch["grid"][:, 1:] != batch["grid"][:, :-1]).sum(dim=-1)  # [B, T-1]: how much of the screen each transition changed
    action_targets = action_targets.masked_fill(changed_cells <= cfg.loss.action.min_changed_cells, -1)  # blocked moves look identical whichever direction was pressed, so asking for the action there only teaches noise
    action_loss = F.cross_entropy(action_logits.flatten(0, 1), action_targets.flatten(), ignore_index=-1) if (action_targets >= 0).any() else action_logits.sum() * 0  # a batch without a single usable transition would give NaN
    terms["action_loss"] = (cfg.loss.action.weight, action_loss)

  # --- counterfactual keys ---
  if extensions.counterfactual_keys:
    # One frame of every window shown again with another key: the recorded grid with the status bar's key box replaced by the key with one of its shape,
    # colour or rotation changed (chosen at random per window), as the game renders it (environments/arc_facts.py key_patches: they match every recorded
    # frame). The two frames differ in nothing but that one property. The key shape never changes inside a training episode (no shape changers in the
    # training levels), and colour and rotation change only together with a move, so these pairs are where the key terms of D^2 (latent shaping) and key
    # labels within one layout (fact heads) come from cleanly. No transition is added: the predictor never sees one. A frame whose box does not show its
    # key exactly as rendered (or has no facts) gets none.
    names, windows = cfg.data.fact_names, torch.arange(embeddings.shape[0], device=embeddings.device)
    chosen = torch.randint(embeddings.shape[1], (embeddings.shape[0],), device=embeddings.device)  # one frame of each window  [B]
    chosen_facts = batch["facts"][windows, chosen]  # [B, F]
    key = torch.stack([chosen_facts[:, names.index(name)].clamp(min=0) for name in ("key_shape", "key_color", "key_rotation")], dim=1)  # [B, 3]
    sizes = torch.tensor(self.key_patches.shape[:3], device=key.device)  # shapes, colours, rotations (6, 4, 4)
    changed = torch.randint(3, (key.shape[0],), device=key.device)  # which property changes: 0 shape, 1 colour, 2 rotation  [B]
    step = torch.floor(torch.rand(key.shape[0], device=key.device) * (sizes[changed] - 1)).long() + 1  # 1 .. size - 1: any other value, uniformly
    other_key = key.clone()
    other_key[windows, changed] = (key[windows, changed] + step) % sizes[changed]
    grids = batch["grid"][windows, chosen].reshape(-1, 64, 64)
    has_counterfactual = (chosen_facts[:, names.index("level")] >= 0) & (grids[:, KEY_BOX[0], KEY_BOX[1]] == self.key_patches[key[:, 0], key[:, 1], key[:, 2]]).flatten(1).all(dim=1)  # [B]
    counterfactual_grids = grids.clone()
    counterfactual_grids[:, KEY_BOX[0], KEY_BOX[1]] = self.key_patches[other_key[:, 0], other_key[:, 1], other_key[:, 2]].to(grids.dtype)
    counterfactual = self.model.encode({"pixels": self.grid_to_pixels(counterfactual_grids.reshape(-1, 64 * 64))[:, None]})["emb"][:, 0]  # its latent  [B, 192]
    counterfactual_facts = chosen_facts.clone()
    for index, name in enumerate(("key_shape", "key_color", "key_rotation")):
      counterfactual_facts[:, names.index(name)] = other_key[:, index]
    counterfactual_facts[~has_counterfactual] = -1  # no facts: both losses leave it out

  # --- fact heads ---
  if extensions.fact_heads:
    # Fact heads: name the game facts (models/lewm/jepa.py FACT_HEADS: player cell, energy, refills left, key shape, rotation, colour) from every real latent of
    # the window, from every imagined one above and from the counterfactual frame, each against the facts of the frame it shows or predicts. The encoder has
    # to keep the facts readable in the latent, and the predictor has to carry them through its rollouts, so the planner can compare imagined and goal facts
    # (D^2 in lewm_analysis). Cross-entropy for the counted facts, squared error of energy / 42 for the energy; rows without facts are left out; the mean over the heads.
    columns = {name: cfg.data.fact_names.index(name) for name in FACT_HEADS}
    counterfactuals = [(counterfactual[:, None], counterfactual_facts[:, None])] if extensions.counterfactual_keys else []
    fact_latents = torch.cat([embeddings] + [latents for latents, _ in imagined] + [latents for latents, _ in counterfactuals], dim=1)  # [B, T + imagined (+ 1), 192]
    fact_targets = torch.cat([batch["facts"]] + [batch["facts"][:, frames] for _, frames in imagined] + [facts for _, facts in counterfactuals], dim=1)  # [B, T + imagined (+ 1), F]
    has_facts = fact_targets[..., cfg.data.fact_names.index("level")] >= 0  # rows without facts are -1 everywhere (the level tells, since the energy itself goes below 0 on the frame it runs out)
    heads = self.model.decode_facts(fact_latents)
    fact_losses = []
    for name, classes in FACT_HEADS.items():
      target = fact_targets[..., columns[name]]
      if classes == 1:  # the energy, a number; below 0 it shows as an empty bar
        fact_losses.append(((heads[name].float() - target.clamp(min=0)) / ENERGY_SCALE).pow(2)[has_facts].mean() if has_facts.any() else heads[name].sum() * 0)
      else:
        target = target.masked_fill(~has_facts | (target >= classes), -1)  # no facts, or a value beyond the head's classes (none in ls20): ignored
        fact_losses.append(F.cross_entropy(heads[name].flatten(0, 1).float(), target.flatten(), ignore_index=-1) if (target >= 0).any() else heads[name].sum() * 0)
    terms["fact_loss"] = (cfg.loss.facts.weight, torch.stack(fact_losses).mean())

  # --- latent shaping ---
  if extensions.latent_shaping:
    # Latent shaping: the squared latent distance of two frames should follow D^2 of their facts,
    #   D^2 = w_p |dp|^2 + w_e de^2 + w_r [refills left differ] + w_s [key shape differs] + w_c [key colour differs] + w_rot d_rot^2   (dp in cells, de in energy units, d_rot in quarter turns 0-2),
    # so differences the planner must not miss (a refill, the key) get room in the latent instead of hiding below the prediction error.
    # Pairs: frames of the same window that show the same level. They share walls and goals, so D^2 describes everything that differs between them.
    # With counterfactual_keys also each counterfactual frame and its recorded original, which differ only in one key property (D^2 = w_s, w_c or w_rot d_rot^2).
    # Loss: (|z_i - z_j|^2 - s D^2)^2 / m^2, with m the window pairs' mean latent distance and s = m / their mean D^2, both without gradient: TC-SIGReg keeps
    # setting the latent's overall size, this loss only its proportions (a key-shape difference as large relative to one cell as the weights say).
    # The mean over the window pairs plus the mean over the counterfactual pairs, so the one counterfactual pair of a window is not outweighed by its 28 others.
    weights = cfg.loss.shaping.d2
    column = lambda name: batch["facts"][..., cfg.data.fact_names.index(name)].float()  # [B, T]
    pair = lambda values: values[:, :, None] - values[:, None, :]  # [B, T, T]: every frame of the window against every other
    turns = pair(column("key_rotation")).abs() % 4
    turns = torch.minimum(turns, 4 - turns)
    d2 = (weights.position * (pair(column("player_x")).pow(2) + pair(column("player_y")).pow(2)) + weights.energy * pair(column("energy").clamp(min=0)).pow(2)  # energy below 0 = an empty bar
          + weights.refill * (pair(column("refills_left")) != 0).float() + weights.shape * (pair(column("key_shape")) != 0).float() + weights.colour * (pair(column("key_color")) != 0).float()
          + weights.rotation * turns.pow(2))
    distance = (embeddings[:, :, None] - embeddings[:, None, :]).float().pow(2).sum(dim=-1)  # [B, T, T]
    level = column("level")
    frames = embeddings.shape[1]
    paired = torch.ones(frames, frames, dtype=torch.bool, device=embeddings.device).triu(1) & (level[:, :, None] >= 0) & (level[:, None, :] >= 0) & (pair(level) == 0)  # each pair once, both with facts, same level
    shaping = distance.sum() * 0
    if paired.any():
      mean_distance = distance[paired].mean().detach()
      scale = mean_distance / d2[paired].mean().clamp(min=1e-6).detach()
      shaping = shaping + ((distance - scale * d2) / mean_distance).pow(2)[paired].mean()
      if extensions.counterfactual_keys and has_counterfactual.any():
        counterfactual_distance = (embeddings[windows, chosen] - counterfactual).float().pow(2).sum(dim=-1)  # [B]
        counterfactual_turns = torch.minimum(step, 4 - step).float()  # for a changed rotation: quarter turns between the two (0-2)
        counterfactual_d2 = torch.stack([torch.full_like(counterfactual_turns, weights.shape), torch.full_like(counterfactual_turns, weights.colour), weights.rotation * counterfactual_turns.pow(2)], dim=1)[windows, changed]  # [B]
        shaping = shaping + ((counterfactual_distance - scale * counterfactual_d2) / mean_distance).pow(2)[has_counterfactual].mean()
    terms["shaping_loss"] = (cfg.loss.shaping.weight, shaping)

  # --- discovered factors: regions and object families ---
  if extensions.factor_heads or extensions.object_heads:
    # The factors found by training/factor_discovery.py (from the latent's blind spots, without the game engine and without anyone naming what
    # matters), read straight from the grid of each frame:
    #   factor heads  the look of every fixed screen region (region_codes; -1 = a look not in its codebook, left out)
    #   object heads  four numbers per object family (find_objects), the same for every family whatever it is: how many objects, how many pixels
    #                 they cover, the row and the column of their centre -- appearing / disappearing (refills, lives, goal symbols), changing size,
    #                 moving. Divided by the family's largest count and area in discovery and by 64; squared error, the centre only where the
    #                 family has objects
    #   object looks  with object_looks also which of its family's shapes each object shows (the family's objects per shape, as a distribution):
    #                 count, area and centre stay the same when a symbol turns or changes its outline, its look does not
    #   object maps   with object_maps also where every family's objects are: per 4x4 patch of the grid whether an object's top-left pixel lies
    #                 in it (find_objects occupancy, 16 x 16; binary cross-entropy summed over the patches). The centre of two changers is
    #                 their mean, so count, area and centre never made the latent hold where a changer is (probe on S+D+T's latent: the
    #                 player 91% of cells right, changers and goals at chance); the planner can only foresee a key change if the latent
    #                 knows where the player's path meets a changer
    # With loss.heads.warmup_steps the heads first learn on the latents as they are (detached; the encoder and predictor keep their own losses),
    # and only then send gradients into them: fresh heads that bend the features while still random distort them (LP-FT, Kumar et al. 2022).
    # From real latents, every imagined one above (against the frame it predicts) and the counterfactual frames: with counterfactual_factors one
    # frame per window shows another look of one region from its codebook, with counterfactual_objects one frame per window shows one object
    # removed (its pixels get the frame's most common colour, the floor): one refill taken; with swap_objects that object instead gets another
    # shape of its family with the same size, at the same place, where the family has one (another outline of a symbol: looks seen in the data).
    # Their targets are read from the changed frame; no transition is added.
    # With room_floor the latent of each counterfactual frame must also lie at least loss.room.floor moves away from its original (a hinge: it
    # pushes only below the floor), so the planner, which compares squared latent distances, can tell the two apart; heads alone can read a
    # factor from a direction too small to matter for the distance (measured: M2c's refills 0.0065 of a move).
    # With factor_channel all of this acts on the factor channel's own latent instead of the state latent: fine-tuning the state latent for the
    # factors distorts it (Kumar et al. 2022: fresh heads bend pretrained features to the training data; here the level-5 5-step error rose from
    # 0.017 at 5k to 0.025 at 15k steps while planning got worse), so the state latent stays frozen and the factors get a small latent of their
    # own, read from the grid (model.factor_encoder), with as much room as the floor asks for and without touching what the planner walks by.
    # Its predictor (model.factor_predictor) imagines it num_preds moves ahead from 1 real frame along the window's actions, each step from the
    # factor latent, the frozen model's imagined state latent there (as the planner imagines) and the action latent; loss.channel compares the
    # imagined factor latents with those of the real frames. Room is measured in the channel's own units (one move there is 0).
    window_grids = batch["grid"].reshape(*batch["grid"].shape[:2], 64, 64)  # [B, T, 64, 64]
    batch_size, window_frames = window_grids.shape[:2]
    windows = torch.arange(batch_size, device=window_grids.device)
    books = [getattr(self, f"factor_codebook_{index}") for index in range(len(cfg.factors.boxes))] if extensions.factor_heads else []
    shapes = [[getattr(self, f"object_template_{family}_{index}") for index in range(count)] for family, count in enumerate(cfg.factors.object_templates)] if extensions.object_heads else []
    flat = window_grids.flatten(0, 1)
    if channel:
      space = self.model.encode_factors(batch["grid"])  # the factor latents of the window's frames  [B, T, channel]
      num_preds = cfg.wm.num_preds
      with torch.no_grad():
        imagined_states = self.model.predict_rollout(embeddings[:, :1], action_embeddings[:, :num_preds], history_size)  # the frozen model's rollout from frame 0  [B, K, 192]
      states = torch.cat([embeddings[:, :1], imagined_states[:, :-1]], dim=1)  # the state latent each imagined step starts from  [B, K, 192]
      factor_steps, current = [], space[:, 0]
      for step in range(num_preds):
        current = self.model.predict_factors(current, states[:, step], action_embeddings[:, step])
        factor_steps.append(current)
      factor_imagined = torch.stack(factor_steps, dim=1)  # [B, K, channel]
      terms["channel_loss"] = (cfg.loss.channel.weight, (factor_imagined - space[:, 1:1 + num_preds].detach()).pow(2).sum(dim=-1).mean())
      space_imagined = [(factor_imagined, slice(1, 1 + num_preds))]
      encode_frame = lambda grid: self.model.encode_factors(grid.reshape(-1, 1, 64 * 64))  # [B, 1, channel]
    else:
      space, space_imagined = embeddings, imagined
      encode_frame = lambda grid: self.model.encode({"pixels": self.grid_to_pixels(grid.reshape(-1, 64 * 64))[:, None]})["emb"]  # [B, 1, 192]
    factor_latents, region_targets, object_targets, look_targets = [space] + [latents for latents, _ in space_imagined], [], [], []
    precomputed = "ft_descriptor" in batch  # factors.targets: every frame's targets read from the precomputed dataset (training/factor_targets.py) instead of matched here
    if books:
      codes = batch["ft_codes"] if precomputed else region_codes(flat, cfg.factors.boxes, books).unflatten(0, (batch_size, window_frames))  # [B, T, regions]
      region_targets = [codes] + [codes[:, frames] for _, frames in space_imagined]
    if shapes:
      scale = torch.tensor([[count, area, 64.0, 64.0] for count, area in cfg.factors.object_scales], device=window_grids.device)  # [families, 4]
      if precomputed:
        raw = batch["ft_descriptor"].float()  # [B, T, families, 4]: count, area, centre row and column
        bits = (batch["ft_maps"].long()[..., None] >> torch.arange(7, -1, -1, device=raw.device)) & 1  # numpy's packbits: the first patch in the highest bit
        object_maps = bits.flatten(-2).float()  # [B, T, families, 256]
        shape_counts = torch.zeros(*raw.shape[:3], max(cfg.factors.object_templates), device=raw.device)
        shape_counts[..., 0] = raw[..., 0]  # a family with one look: all its objects show it
        offsets = cfg.factors.targets_meta.look_offsets
        for slot, index in enumerate(cfg.factors.targets_meta.several_looks):
          shape_counts[..., index, :] = 0
          shape_counts[..., index, :offsets[slot + 1] - offsets[slot]] = batch["ft_looks"][..., offsets[slot]:offsets[slot + 1]].float()
        object_lists = batch["ft_objects"]  # [B, T, families, M]: (look + 1) * 4096 + the top-left pixel of each object, 0 = none
      else:
        found = find_objects(flat, cfg.factors.object_colours, shapes)
        raw = found["descriptor"].unflatten(0, (batch_size, window_frames))
        object_starts = found["starts"].unflatten(0, (batch_size, window_frames))  # [B, T, families, 64, 64]
        shape_counts = found["shape_counts"].unflatten(0, (batch_size, window_frames))  # [B, T, families, most shapes of a family]
        object_maps = found["occupancy"].unflatten(0, (batch_size, window_frames))  # [B, T, families, 256]
      descriptor = raw / scale  # [B, T, families, 4]
      object_targets = [descriptor] + [descriptor[:, frames] for _, frames in space_imagined]
      look_targets = [shape_counts] + [shape_counts[:, frames] for _, frames in space_imagined]
      map_targets = [object_maps] + [object_maps[:, frames] for _, frames in space_imagined]
    if shapes:  # writes a pattern [B, height, width] (1 + colour per pixel, 0 = not the object's; object_patterns stacks every family's) with its top-left
      # pixel at `at` [B] on a canvas with room below and right  -> [B, 64, 64]; used by the counterfactual frames, without looping over the families' shapes
      height, width = self.object_patterns.shape[-2:]
      down, across = torch.arange(height, device=window_grids.device)[None, :, None], torch.arange(width, device=window_grids.device)[None, None, :]
      place = lambda pattern, at: torch.zeros(batch_size, 64 + height, 64 + width, dtype=pattern.dtype, device=pattern.device).index_put_(
          (windows[:, None, None].expand(-1, height, width), ((at // 64)[:, None, None] + down).expand(-1, -1, width), ((at % 64)[:, None, None] + across).expand(-1, height, -1)), pattern)[:, :64, :64]
    changed_grids, origins, changed_targets = [], [], []  # the counterfactual frames, one per window each [B, 64, 64]; per kind (name, the window frame it changes [B], whether it changed [B]); with precomputed targets their object targets (raw descriptor, shape counts, maps)
    moves, swaps = [], []  # per counterfactual frame and family it moved / swapped a look of: (its number among changed_grids, the family [B], whether it changed [B]); loss.heads.variation_moves
    if extensions.move_objects:
      cross = torch.tensor([[[[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]]]], device=window_grids.device)
      def move_family(grid, lists, targets, exclude=None):
        """
        GETS:    grid    -- [B, 64, 64] one frame per window (recorded, or a counterfactual frame already changed otherwise).
                 lists   -- [B, families, M] the stored objects of the recorded frame it comes from ((look + 1) * 4096 + top-left pixel, 0 = none).
                 targets -- its object targets: raw descriptor [B, families, 4], objects per look [B, families, most looks], maps [B, families, 256].
                 exclude -- [B, families] bool: families not to move (whose stored list the frame's other changes made out of date), or None.
        DOES:    the move counterfactual, factors.move_families_per_frame times: every object of one family whose position varies between
                 levels (movable_families, from the stored object lists: the key box and the status bar always sit at the same place and
                 stay), chosen uniformly among those in the frame and not moved yet, to other free floor places of the frame on the grid
                 objects move on in play (factors.move_step, from the data: ls20's 5 pixels); with factors.move_reachable only floor the
                 player can reach (the floor connected to factors.player_family, the family whose place changes most within episodes),
                 so the moved layouts stay ones the game could show. Without moves, position heads learn which level a frame is and look
                 its objects up (measured in m12: changers' map top-1 77-88% on training levels, 1-7% on unseen ones). Targets from the
                 stored ones: count, area and looks stay; the centre shifts by the moved pixels; the family's map comes from its new places.
        RETURNS: the changed grid [B, 64, 64], its targets (as targets), per moved family (the family [B], whether any of its objects moved [B]).
        """
        exclude = torch.zeros(batch_size, len(shapes), dtype=torch.bool, device=grid.device) if exclude is None else exclude.clone()
        before, counts, maps = (target.clone() for target in targets)
        moved_families = []
        for _ in range(cfg.factors.move_families_per_frame):
          present = ((lists > 0).any(dim=-1) & self.movable_families[None] & ~exclude).float()  # [B, families]
          family = torch.multinomial(present.masked_fill(present.sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]
          family_list = lists[windows, family] * (present.sum(dim=1) > 0)[:, None].long()  # [B, M]: its objects, none where no movable family is left
          exists, old = family_list > 0, family_list % 4096  # [B, M]: an object in the slot; its top-left pixel
          looks = (family_list // 4096 - 1).clamp(min=0)
          patterns = self.object_patterns[family[:, None], looks] * exists[..., None, None]  # [B, M, height, width]
          erase = torch.zeros(batch_size, 64, 64, dtype=torch.bool, device=grid.device)
          for slot in range(family_list.shape[1]):
            erase |= place(patterns[:, slot], old[:, slot]) > 0
          ring = (F.conv2d(erase.float()[:, None], cross, padding=1)[:, 0] > 0) & ~erase
          fill = (F.one_hot(grid.long(), 16) * ring[..., None]).sum(dim=(1, 2)).argmax(dim=1)  # the floor around them
          if cfg.factors.move_margin:  # its objects must not touch another object either: erased, they would leave that one matchable (a count nobody derived; measured: most remaining wrong targets)
            around = (F.max_pool2d(erase.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0) & ~erase  # 8-neighbourhood
            attached = (around & ~((grid == fill[:, None, None].to(grid.dtype)) | torch.isin(grid.long(), self.background_colours))).flatten(1).any(dim=1)  # [B]
            erase &= ~attached[:, None, None]
            exists &= ~attached[:, None]
          grid = torch.where(erase, fill[:, None, None].to(grid.dtype), grid)
          free = grid == fill[:, None, None].to(grid.dtype)  # [B, 64, 64]: floor, where a moved object may go
          allowed = free | torch.isin(grid.long(), self.background_colours)  # factors.move_margin: what a moved object may touch (floor, walls; no other object)
          if cfg.factors.move_reachable:  # only the floor connected to the player (grown from its pixels, 4-neighbourhood, factors.move_reach_steps pixels far)
            player = lists[windows, cfg.factors.player_family]  # [B, M]
            body = torch.zeros(batch_size, 64, 64, dtype=torch.bool, device=grid.device)
            for slot in range(player.shape[1]):
              body |= place(self.object_patterns[cfg.factors.player_family, (player[:, slot] // 4096 - 1).clamp(min=0)] * (player[:, slot] > 0)[:, None, None], player[:, slot] % 4096) > 0
            reach = (F.conv2d(body.float()[:, None], cross, padding=1)[:, 0] > 0) & free
            for _ in range(cfg.factors.move_reach_steps):
              reach = (F.max_pool2d(reach.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0) & free
            free = torch.where(reach.flatten(1).any(dim=1)[:, None, None], reach, free)  # no player in the frame (or nothing reachable): any floor
          places, new = torch.arange(64, device=grid.device), old.clone()
          for slot in range(family_list.shape[1]):  # one object after another: each to a random place where all its pixels lie on free floor
            mask = (patterns[:, slot] > 0).float()  # [B, height, width]
            # with factors.move_margin none of its pixels may lie next to (8-neighbourhood) anything but floor and background colours: object matching needs a
            # border of other colours, so a moved object touching another one would break both matches (measured: ~5% of the move frames' targets off)
            usable = free & ~(F.max_pool2d((~allowed).float()[:, None], 3, stride=1, padding=1)[:, 0] > 0) if cfg.factors.move_margin else free
            fits = F.conv2d(F.pad(usable.float(), (0, width, 0, height))[None], mask[:, None], groups=batch_size)[0, :, :64, :64]  # [B, 64, 64]: its pixels on usable floor with its top-left there
            on_grid = ((places[None, :, None] - (old[:, slot] // 64)[:, None, None]) % cfg.factors.move_step == 0) & ((places[None, None, :] - (old[:, slot] % 64)[:, None, None]) % cfg.factors.move_step == 0)
            valid = ((fits.round() == mask.sum(dim=(1, 2))[:, None, None]) & on_grid & exists[:, slot, None, None]).flatten(1)  # [B, 4096]
            valid[windows, old[:, slot]] = False  # somewhere else
            can = valid.any(dim=1)
            new[:, slot] = torch.where(can, torch.multinomial(valid.float().masked_fill(~can[:, None], 1.0), 1)[:, 0], old[:, slot])  # no free place: it stays
            painted = place(patterns[:, slot], new[:, slot])
            grid = torch.where(painted > 0, (painted - 1).to(grid.dtype), grid)
            free &= painted == 0
            allowed &= painted == 0
          # its targets from the stored ones: count, area and looks stay; the centre shifts by the moved pixels; the family's map from its new places
          area, pixels = before[windows, family, 1], self.template_area[family[:, None], looks] * exists  # [B], [B, M]
          before[windows, family, 2] += (pixels * (new // 64 - old // 64)).sum(dim=1) / area.clamp(min=1) * (area > 0)
          before[windows, family, 3] += (pixels * (new % 64 - old % 64)).sum(dim=1) / area.clamp(min=1) * (area > 0)
          rebuilt = torch.zeros(batch_size, 256, device=maps.device).scatter_add_(1, (new // 256) * 16 + (new % 64) // 4, exists.float()).clamp(max=1)
          maps[windows, family] = torch.where(exists.any(dim=1)[:, None], rebuilt, maps[windows, family])  # unchanged where nothing of it moved (none left to move, or attached)
          exclude[windows, family] = True
          moved_families.append((family, ((new != old) & exists).any(dim=1)))
        return grid, (before, counts, maps), moved_families
    if extensions.swap_in_counterfactuals:
      def swap_look(grid, lists, targets, exclude=None):
        """
        GETS:    grid, lists, targets -- as move_family.
                 exclude -- [B, families] bool: families the frame's other changes touched (their stored lists are out of date), or None.
        DOES:    the look counterfactual of every counterfactual frame (extensions.swap_in_counterfactuals): one object of a family that has
                 another look of the same size (same_size_shapes; a goal symbol, the key) shows that other look at its place, stamped in its
                 colours after its pixels got the floor around them. Moves leave looks alone, and a look that only differs between levels
                 (a goal's symbol) is otherwise recalled from the level, not read. Targets from the stored ones: one object less of the old
                 look and one more of the new; area and centre by the two shapes' pixels; the map stays (the same top-left pixel).
        RETURNS: the changed grid [B, 64, 64], its targets (as targets), the family [B], whether an object was swapped [B].
        """
        families_index = torch.arange(len(shapes), device=grid.device)[None, :, None]
        looks_now = (lists // 4096 - 1).clamp(min=0)  # [B, families, M]
        # objects with another look of their size among their family's swap_looks (a family whose look changes in play: the looks it takes on in play)
        swappable = (self.same_size_shapes[families_index, looks_now] & self.swap_looks[None, :, None, :]).any(dim=-1) & self.swap_looks[families_index, looks_now] & (lists > 0)  # [B, families, M]
        if exclude is not None:
          swappable &= ~exclude[..., None]
        candidates = swappable.any(dim=-1).float()  # [B, families]
        family = torch.multinomial(candidates.masked_fill(candidates.sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]
        slots = swappable[windows, family]  # [B, M]
        slot = torch.multinomial(slots.float().masked_fill(slots.sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]
        code = lists[windows, family, slot]
        pick, old = code % 4096, (code // 4096 - 1).clamp(min=0)  # its top-left pixel, its look
        swapped = slots.any(dim=1)
        alternatives = self.same_size_shapes[family, old] & self.swap_looks[family] & swapped[:, None]  # [B, most shapes]
        new = torch.multinomial(alternatives.float().masked_fill(~swapped[:, None], 1.0), 1)[:, 0]
        erase = place(self.object_patterns[family, old] * swapped[:, None, None], pick) > 0
        ring = (F.conv2d(erase.float()[:, None], torch.tensor([[[[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]]]], device=grid.device), padding=1)[:, 0] > 0) & ~erase
        fill = (F.one_hot(grid.long(), 16) * ring[..., None]).sum(dim=(1, 2)).argmax(dim=1)
        grid = torch.where(erase, fill[:, None, None].to(grid.dtype), grid)
        painted = place(self.object_patterns[family, new] * swapped[:, None, None], pick)
        grid = torch.where(painted > 0, (painted - 1).to(grid.dtype), grid)
        before, counts, maps = (target.clone() for target in targets)
        count, area, centre_row, centre_column = before[windows, family].unbind(-1)
        row, column = (pick // 64).float(), (pick % 64).float()
        out_area, in_area = self.template_area[family, old] * swapped, self.template_area[family, new] * swapped
        new_area = area - out_area + in_area
        new_row = (area * centre_row - out_area * (row + self.template_centre[family, old, 0]) + in_area * (row + self.template_centre[family, new, 0])) / new_area.clamp(min=1)
        new_column = (area * centre_column - out_area * (column + self.template_centre[family, old, 1]) + in_area * (column + self.template_centre[family, new, 1])) / new_area.clamp(min=1)
        before[windows, family] = torch.stack([count, new_area, new_row * (new_area > 0), new_column * (new_area > 0)], dim=-1)
        counts[windows, family, old] -= swapped.float()
        counts[windows, family, new] += swapped.float()
        return grid, (before, counts, maps), family, swapped
    if extensions.counterfactual_factors:
      chosen = torch.randint(window_frames, (batch_size,), device=window_grids.device)
      region = torch.randint(len(books), (batch_size,), device=window_grids.device)
      sizes = torch.tensor(list(cfg.factors.sizes), device=window_grids.device)
      current = codes[windows, chosen][windows, region]
      other = (current.clamp(min=0) + torch.floor(torch.rand(batch_size, device=window_grids.device) * (sizes[region] - 1)).long() + 1) % sizes[region]  # any other look, uniformly
      grid = window_grids[windows, chosen].clone()
      for index, ((row0, row1, col0, col1), book) in enumerate(zip(cfg.factors.boxes, books)):
        pasted = (current >= 0) & (region == index)  # only where the region shows a look from its codebook
        grid[pasted, row0:row1, col0:col1] = book[other[pasted]].to(grid.dtype)
      frame_targets = (raw[windows, chosen], shape_counts[windows, chosen], object_maps[windows, chosen]) if precomputed and shapes else None  # another look of a region leaves the objects as they are
      changed = current >= 0
      touched = torch.zeros(batch_size, len(shapes), dtype=torch.bool, device=window_grids.device) if shapes else None  # families this frame changed (their stored lists are out of date)
      if extensions.swap_in_counterfactuals:  # the same frame also shows one object in another look of its size
        grid, frame_targets, swapped_family, swapped = swap_look(grid, object_lists[windows, chosen], frame_targets)
        swaps.append((len(changed_grids), swapped_family, swapped))
        touched[windows, swapped_family] = touched[windows, swapped_family] | swapped
        changed = changed | swapped
      if extensions.move_in_counterfactuals:  # the same frame also moves movable families: more moved frames, without more frames to encode
        grid, frame_targets, moved_families = move_family(grid, object_lists[windows, chosen], frame_targets, exclude=touched)
        moves.extend((len(changed_grids), family, moved) for family, moved in moved_families)
        changed = changed | torch.stack([moved for _, moved in moved_families]).any(dim=0)
      changed_grids.append(grid)
      origins.append(("regions", chosen, changed))
      if frame_targets is not None:
        changed_targets.append(frame_targets)
    if extensions.counterfactual_objects:
      chosen = torch.randint(window_frames, (batch_size,), device=window_grids.device)
      if precomputed:  # one of the family's stored objects
        lists = object_lists[windows, chosen]  # [B, families, M]
        present = (lists > 0).any(dim=-1).float()  # [B, families]: 1 where the frame has an object of the family
        family = torch.multinomial(present.masked_fill(present.sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]  # a family present in the frame (any, if none is)
        family_list = lists[windows, family]  # [B, M]
        slot = torch.multinomial((family_list > 0).float().masked_fill((family_list > 0).sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]  # one of its objects
        pick, shape_index = family_list[windows, slot] % 4096, family_list[windows, slot] // 4096  # its top-left pixel; 1 + the index of its shape, 0 = no object
      else:
        starts = object_starts[windows, chosen]  # [B, families, 64, 64]
        present = (starts > 0).flatten(2).any(dim=-1).float()  # [B, families]: 1 where the frame has an object of the family
        family = torch.multinomial(present.masked_fill(present.sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]  # a family present in the frame (any, if none is)
        family_starts = starts[windows, family].flatten(1)  # [B, 4096]
        objects = (family_starts > 0).float()
        pick = torch.multinomial(objects.masked_fill(objects.sum(dim=1, keepdim=True) == 0, 1.0), 1)[:, 0]  # one of its objects (if it has none, any pixel: nothing is removed below)
        shape_index = family_starts[windows, pick]  # 1 + the index of that object's shape, 0 = no object there
      erase = place(self.object_patterns[family, (shape_index - 1).clamp(min=0)] * (shape_index > 0)[:, None, None], pick) > 0  # the object's pixels
      grid = window_grids[windows, chosen]
      # the removed object's pixels get the most common colour next to it (4-neighbourhood; what lies under a sprite is the floor around it), as discovery
      # removes objects; the frame's most common colour is often the walls' in ls20 and made a removed sprite a wall piece (12% of the derived targets off)
      ring = (F.conv2d(erase.float()[:, None], torch.tensor([[[[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]]]], device=erase.device), padding=1)[:, 0] > 0) & ~erase
      fill = (F.one_hot(grid.long(), 16) * ring[..., None]).sum(dim=(1, 2)).argmax(dim=1)  # [B]
      changed = torch.where(erase, fill[:, None, None].to(grid.dtype), grid)
      if extensions.swap_objects:  # another shape of the family with the same size, stamped at the same top-left pixel in its colours (the family's colour, or a multi-coloured pattern's own)
        alternatives = self.same_size_shapes[family, (shape_index - 1).clamp(min=0)] & (shape_index > 0)[:, None]  # [B, most shapes]: the other shapes of that size
        swapped = alternatives.any(dim=1)
        new_index = torch.multinomial(alternatives.float().masked_fill(~swapped[:, None], 1.0), 1)[:, 0]  # one of them, uniformly (where there is none: removed above)
        painted = place(self.object_patterns[family, new_index] * swapped[:, None, None], pick)  # 1 + the new shape's colour at each of its pixels, 0 elsewhere
        changed = torch.where(painted > 0, (painted - 1).to(grid.dtype), changed)
      flag = shape_index > 0
      if precomputed:  # the changed frame's targets from the stored ones: only the picked object changed (removed, or another shape of the same size at its place)
        has = shape_index > 0
        added = (swapped & has) if extensions.swap_objects else torch.zeros_like(has)
        old, new = (shape_index - 1).clamp(min=0), (new_index if extensions.swap_objects else torch.zeros_like(shape_index))
        before, counts, maps = raw[windows, chosen].clone(), shape_counts[windows, chosen].clone(), object_maps[windows, chosen].clone()  # [B, families, ...]
        count, area, centre_row, centre_column = before[windows, family].unbind(-1)  # [B] each
        row, column = (pick // 64).float(), (pick % 64).float()
        out_area, in_area = self.template_area[family, old] * has, self.template_area[family, new] * added  # pixels removed / stamped
        new_area = area - out_area + in_area
        new_row = (area * centre_row - out_area * (row + self.template_centre[family, old, 0]) + in_area * (row + self.template_centre[family, new, 0])) / new_area.clamp(min=1)
        new_column = (area * centre_column - out_area * (column + self.template_centre[family, old, 1]) + in_area * (column + self.template_centre[family, new, 1])) / new_area.clamp(min=1)
        before[windows, family] = torch.stack([count - has.float() + added.float(), new_area, new_row * (new_area > 0), new_column * (new_area > 0)], dim=-1)
        counts[windows, family, old] -= has.float()
        counts[windows, family, new] += added.float()
        patch = (pick // 256) * 16 + (pick % 64) // 4  # the 4 x 4 patch of its top-left pixel
        others = family_list % 4096
        shared = ((others // 256) * 16 + (others % 64) // 4 == patch[:, None]) & (family_list > 0) & (torch.arange(family_list.shape[1], device=pick.device) != slot[:, None])
        emptied = has & ~added & ~shared.any(dim=1)  # removed, and no other object of the family starts in that patch
        maps[windows, family, patch] = torch.where(emptied, torch.zeros_like(maps[windows, family, patch]), maps[windows, family, patch])
        touched = torch.zeros(batch_size, len(shapes), dtype=torch.bool, device=window_grids.device)
        touched[windows, family] = has  # the changed object's family: its stored list no longer matches the frame
        if extensions.swap_in_counterfactuals:  # the same frame also shows an object of another family in another look of its size
          changed, (before, counts, maps), swapped_family, swapped = swap_look(changed, lists, (before, counts, maps), exclude=touched)
          swaps.append((len(changed_grids), swapped_family, swapped))
          touched[windows, swapped_family] = touched[windows, swapped_family] | swapped
          flag = flag | swapped
        if extensions.move_in_counterfactuals:  # the same frame also moves movable families the frame did not change otherwise
          changed, (before, counts, maps), moved_families = move_family(changed, lists, (before, counts, maps), exclude=touched)
          moves.extend((len(changed_grids), moved_family, moved) for moved_family, moved in moved_families)
          flag = flag | torch.stack([moved for _, moved in moved_families]).any(dim=0)
        changed_targets.append((before, counts, maps))
      changed_grids.append(changed)
      origins.append(("objects", chosen, flag))
    if extensions.move_objects:  # the move frame: movable families at other places (move_family), with swap_in_counterfactuals also one object in another look
      chosen = torch.randint(window_frames, (batch_size,), device=window_grids.device)
      grid, lists = window_grids[windows, chosen], object_lists[windows, chosen]
      frame_targets, touched, flag = (raw[windows, chosen], shape_counts[windows, chosen], object_maps[windows, chosen]), None, torch.zeros(batch_size, dtype=torch.bool, device=window_grids.device)
      if extensions.swap_in_counterfactuals:
        grid, frame_targets, swapped_family, swapped = swap_look(grid, lists, frame_targets)
        swaps.append((len(changed_grids), swapped_family, swapped))
        touched = torch.zeros(batch_size, len(shapes), dtype=torch.bool, device=window_grids.device)
        touched[windows, swapped_family] = swapped
        flag = swapped
      grid, frame_targets, moved_families = move_family(grid, lists, frame_targets, exclude=touched)
      moves.extend((len(changed_grids), family, moved) for family, moved in moved_families)
      changed_grids.append(grid)
      origins.append(("moves", chosen, flag | torch.stack([moved for _, moved in moved_families]).any(dim=0)))
      changed_targets.append(frame_targets)
    counterfactual_latents, target_checks = [], []  # target_checks: with precomputed targets, in validation, whether the derived targets equal matching the changed frame
    counterfactual_start = sum(latents.shape[1] for latents in factor_latents)  # the first counterfactual latent's place among the heads' latents
    for number, grid in enumerate(changed_grids):
      counterfactual_latents.append(encode_frame(grid))  # [B, 1, 192] (the channel's [B, 1, channel] with factor_channel)
      factor_latents.append(counterfactual_latents[-1])
      if books:
        region_targets.append(region_codes(grid, cfg.factors.boxes, books)[:, None])
      if shapes and precomputed:
        changed_raw, changed_counts, changed_maps = changed_targets[number]
        object_targets.append((changed_raw / scale)[:, None])
        look_targets.append(changed_counts[:, None])
        map_targets.append(changed_maps[:, None])
        if not self.training:  # the derived targets ignore side effects on other families (an erased object's floor joining a pocket): measured here, on validation batches only
          check = find_objects(grid, cfg.factors.object_colours, shapes)
          target_checks.append((origins[number][0], ((check["descriptor"] - changed_raw).abs().amax(dim=(1, 2)) < 1e-3) & (check["shape_counts"] == changed_counts).flatten(1).all(dim=1)
                                & (check["occupancy"] == changed_maps).flatten(1).all(dim=1)))
      elif shapes:
        changed_found = find_objects(grid, cfg.factors.object_colours, shapes)
        object_targets.append((changed_found["descriptor"] / scale)[:, None])
        look_targets.append(changed_found["shape_counts"][:, None])
        map_targets.append(changed_found["occupancy"][:, None])
    if changed_grids:  # room: squared latent distance of each counterfactual frame to its original, in moves (the median of the window's moves that change the grid); in the channel's own units with factor_channel
      steps = (embeddings[:, 1:] - embeddings[:, :-1]).float().pow(2).sum(dim=-1)  # [B, T - 1]
      moved = (batch["grid"][:, 1:] != batch["grid"][:, :-1]).any(dim=-1)
      one_move = torch.ones((), device=embeddings.device) if channel else (steps[moved].median() if moved.any() else steps.mean()).detach().clamp(min=1e-6)
      rooms = [(name, (latent[:, 0].float() - space[windows, chosen].float()).pow(2).sum(dim=-1) / one_move, changed) for latent, (name, chosen, changed) in zip(counterfactual_latents, origins)]
      if extensions.room_floor:  # a hinge on the distance, not its square: the square's gradient vanishes exactly where the two latents are nearly the same (measured: object room stayed ~0.002 under a hinge on it)
        floored = [(room, changed) for name, room, changed in rooms if name in cfg.loss.room.kinds]
        if floored:
          terms["room_loss"] = (cfg.loss.room.weight, torch.stack([F.relu(cfg.loss.room.floor ** 0.5 - (room + 1e-8).sqrt())[changed].mean() if changed.any() else room.sum() * 0 for room, changed in floored]).mean())
    heads_input = torch.cat(factor_latents, dim=1)  # [B, N, 192]
    if self.training and self.global_step < cfg.loss.heads.warmup_steps:  # the heads learn on the latents as they are; no gradient into the encoder and predictor yet
      heads_input = heads_input.detach()
    outputs = self.model.decode_factors(heads_input)  # [B, N, sum of the looks + 4 per family (+ the shapes per family with object_looks) (+ 256 per family with object_maps)]
    looks = sum(cfg.factors.sizes)
    if shapes:  # per latent the weights of every family's numbers and map (loss.heads.variation; all 1 without): with variation_moves "moved" a frame that moved
      # a family gives that family's centre and map head_boosts, there its place can only be read from the frame (elsewhere it can be recalled from the level)
      object_weights = self.head_weights_objects.expand(*heads_input.shape[:2], -1, -1).clone()  # [B, N, families, 4]
      map_weights = self.head_weights_maps.expand(*heads_input.shape[:2], -1).clone()  # [B, N, families]
      look_weights = self.head_weights_looks.expand(*heads_input.shape[:2], -1).clone()  # [B, N, families]
      for number, family, moved in (moves if self.head_boosts is not None else []):
        at = counterfactual_start + number
        object_weights[windows, at, family, 2:] = torch.where(moved[:, None], torch.full_like(object_weights[windows, at, family, 2:], self.head_boosts["objects"]), object_weights[windows, at, family, 2:])
        map_weights[windows, at, family] = torch.where(moved, torch.full_like(map_weights[windows, at, family], self.head_boosts["maps"]), map_weights[windows, at, family])
      for number, family, swapped in (swaps if self.head_boosts is not None else []):  # a frame that swapped a family's look: there its look can only be read from the frame
        at = counterfactual_start + number
        look_weights[windows, at, family] = torch.where(swapped, torch.full_like(look_weights[windows, at, family], self.head_boosts["looks"]), look_weights[windows, at, family])
      if shuffled is not None and self.head_boosts is not None:  # a shuffled window: its moved families' places can only be read from the frame, in all its real and imagined latents
        moved_here = shuffled[:, None, :]  # [B, 1, families]
        head_latents = slice(0, counterfactual_start)
        object_weights[:, head_latents, :, 2:] = torch.where(moved_here[..., None], torch.full_like(object_weights[:, head_latents, :, 2:], self.head_boosts["objects"]), object_weights[:, head_latents, :, 2:])
        map_weights[:, head_latents] = torch.where(moved_here, torch.full_like(map_weights[:, head_latents], self.head_boosts["maps"]), map_weights[:, head_latents])
      if cfg.loss.heads.event_boost != 1:
        # imagined latents after an event of a family (factors.events: from the last real frame before them to the frame they predict): its look (after a
        # look change: the key that turned) or its count, area and map (after a count change: a refill taken, a changer the player stands on) count
        # event_boost times, so the predictor has to foresee what the player's moves cause (a few pixels: a small part of the average loss).
        # Not for the excluded levels (level 4: the training data's only shape changer). Teacher-forced one-step latents (one_step_loss) are marked
        # from their window's first frame on, a little more than their one step
        excluded = torch.isin(batch["ft_level"][:, 0], torch.tensor(list(cfg.sampling.change_exclude_levels), device=heads_input.device))
        bits, boost, at = torch.arange(len(shapes), device=heads_input.device), cfg.loss.heads.event_boost, window_frames  # the imagined latents follow the real ones
        for latents, frames in space_imagined:
          span = batch["ft_events"][:, frames.start - 1:frames.start - 1 + latents.shape[1]]  # [B, k]: the event flags from the last real frame on
          look_after = (((span[..., None] >> bits) & 1).cumsum(dim=1) > 0) & ~excluded[:, None, None]  # [B, k, families]
          count_after = (((span[..., None] >> (16 + bits)) & 1).cumsum(dim=1) > 0) & ~excluded[:, None, None]
          look_weights[:, at:at + latents.shape[1]] *= 1 + (boost - 1) * look_after.float()
          object_weights[:, at:at + latents.shape[1], :, :2] *= 1 + (boost - 1) * count_after[..., None].float()
          map_weights[:, at:at + latents.shape[1]] *= 1 + (boost - 1) * count_after.float()
          at += latents.shape[1]
      if cfg.loss.heads.keep_total:  # the boosts only move weight between latents and targets: each head pulls as much in total as with loss.heads.variation alone (arm 2: heads that pull too hard crowd out motion)
        several = torch.tensor([count > 1 for count in cfg.factors.object_templates], device=heads_input.device)
        object_weights = object_weights * (self.head_weights_objects.mean() / object_weights.mean())
        map_weights = map_weights * (self.head_weights_maps.mean() / map_weights.mean())
        look_weights = look_weights * (self.head_weights_looks[several].mean() / look_weights[..., several].mean()) if several.any() else look_weights
    if books:
      region_logits = outputs[..., :looks].split(list(cfg.factors.sizes), dim=-1)  # per region [B, N, looks]
      all_codes = torch.cat(region_targets, dim=1)  # [B, N, regions]
      factor_losses = [F.cross_entropy(logits.flatten(0, 1).float(), all_codes[..., index].flatten(), ignore_index=-1) if (all_codes[..., index] >= 0).any() else logits.sum() * 0
                       for index, logits in enumerate(region_logits)]
      terms["factor_loss"] = (cfg.loss.factors.weight, (torch.stack(factor_losses) * self.head_weights_regions).mean())  # per region its weight (all 1 without loss.heads.variation)
    if shapes:
      object_outputs = outputs[..., looks:looks + 4 * len(shapes)].unflatten(-1, (len(shapes), 4)).float()  # [B, N, families, 4] (the shapes' classes follow with object_looks)
      all_descriptors = torch.cat(object_targets, dim=1)  # [B, N, families, 4]
      has_objects = (all_descriptors[..., :1] > 0).float()  # the centre counts only where the family has objects
      counted = torch.cat([torch.ones_like(has_objects), torch.ones_like(has_objects), has_objects, has_objects], dim=-1)
      terms["object_loss"] = (cfg.loss.objects.weight, ((object_outputs - all_descriptors).pow(2) * counted * object_weights).sum() / counted.sum().clamp(min=1))  # per family and number its weight
    if shapes and extensions.object_looks:  # cross-entropy against the family's objects per shape (a distribution), where it has objects and more than one shape
      look_logits = outputs[..., looks + 4 * len(shapes):looks + 4 * len(shapes) + sum(cfg.factors.object_templates)].split(list(cfg.factors.object_templates), dim=-1)  # per family [B, N, its shapes]
      all_counts = torch.cat(look_targets, dim=1)  # [B, N, families, most shapes]
      look_losses = []
      for index, logits in enumerate(look_logits):
        if logits.shape[-1] < 2:
          continue  # one shape: no look to tell apart
        counts = all_counts[..., index, :logits.shape[-1]]
        present = counts.sum(dim=-1) > 0
        target = counts / counts.sum(dim=-1, keepdim=True).clamp(min=1)
        look_losses.append(((-(target * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1) * look_weights[..., index])[present].sum() / present.sum() if present.any() else logits.sum() * 0))  # per latent and family its weight
      if look_losses:
        terms["look_loss"] = (cfg.loss.looks.weight, torch.stack(look_losses).mean())
    if shapes and extensions.object_maps:  # where every family's objects are: binary cross-entropy per 4x4 patch, summed over the 256 patches, the mean over families and latents
      map_logits = outputs[..., looks + 4 * len(shapes) + (sum(cfg.factors.object_templates) if extensions.object_looks else 0):].unflatten(-1, (len(shapes), 256)).float()  # [B, N, families, 256]
      all_maps = torch.cat(map_targets, dim=1)  # [B, N, families, 256]
      terms["map_loss"] = (cfg.loss.maps.weight, (F.binary_cross_entropy_with_logits(map_logits, all_maps, reduction="none").sum(dim=-1) * map_weights).mean())  # per latent and family its weight

  loss = sum(weight * value for weight, value in terms.values())

  if self.training:  # training: one value per step, no epoch averages (epochs are short when training by steps) | Now: run(max_epochs)  ⊃  epochs(one training set)  ⊃  steps(batch of windows)  ⊃  windows(T states)
    self.log_dict({"train/loss": loss.detach(), **{f"train/{name}": value.detach() for name, (_, value) in terms.items()}, }, on_step=True, on_epoch=False, sync_dist=True, )
  else:  # validation: one value per epoch
    # World-model metrics on the window's first history_size + 1 frames: the same quantities in every configuration, so runs stay comparable.
    # With the rollout loss, their teacher-forced part (3 REAL frames as history) is a situation the model is not trained on.
    context_embeddings, context_actions = embeddings[:, :history_size], action_embeddings[:, :history_size]
    teacher_forced = self.model.predict(context_embeddings, context_actions)
    metrics = world_model_metrics(model=self.model, embeddings=embeddings[:, :history_size + 1], context_embeddings=context_embeddings, context_actions=context_actions, targets=embeddings[:, 1:history_size + 1], predictions=teacher_forced, )
    position_errors = (teacher_forced - embeddings[:, 1:history_size + 1]).pow(2).mean(dim=(0, 2))  # [history_size]: position t predicts from t + 1 real frames (the predictor is causal)
    metrics["pred_loss"] = position_errors.mean()  # one-step teacher-forced MSE (without the rollout loss this is the training term itself)
    metrics.update({f"pred_loss_real{t + 1}": error for t, error in enumerate(position_errors)})  # the same per number of real frames: does real history help? (every model, with or without the rollout loss)
    if extensions.rollout_loss and not channel:
      stay = (targets - embeddings[:, context - 1:context]).pow(2).mean(dim=(0, 2))  # baseline per step: "the state stays the last real frame"
      for real, errors in step_errors.items():  # rollout error after k steps relative to that baseline (0 = perfect, 1 = no better than standing still)
        metrics.update({f"rollout_k{k + 1}" + (f"_real{real}" if real > 1 else ""): errors[k] / stay[k] for k in range(num_preds)})  # rollout_k*: from 1 real frame, as the planner and all earlier runs
    if channel:  # the factor channel's imagined latents against its real ones, per step, relative to "nothing changes" (0 = perfect, 1 = no better)
      stay = (space[:, 1:1 + num_preds] - space[:, :1]).pow(2).sum(dim=-1).mean(dim=0)
      errors = (factor_imagined - space[:, 1:1 + num_preds]).pow(2).sum(dim=-1).mean(dim=0)
      metrics.update({f"channel_k{k + 1}": errors[k] / stay[k].clamp(min=1e-6) for k in range(num_preds)})
    if extensions.delta_jepa and not channel:
      valid = action_targets >= 0  # entries the action loss was computed on (everything but the end-of-episode action)
      metrics["action_accuracy"] = (action_logits.argmax(dim=-1) == action_targets)[valid].float().mean()  # share of transitions whose action is recovered from the latent difference; 1/7 = chance
    if extensions.fact_heads:  # how well each fact is read from the real latents, the imagined ones (the planner compares imagined with real) and the counterfactual frames
      real_end = embeddings.shape[1]
      imagined_end = real_end + sum(latents.shape[1] for latents, _ in imagined)
      parts = [("real", slice(0, real_end)), ("imagined", slice(real_end, imagined_end))] + ([("counterfactual", slice(imagined_end, None))] if counterfactuals else [])
      for name, classes in FACT_HEADS.items():
        target = fact_targets[..., columns[name]]
        known = has_facts & (target >= 0) & (target < classes) if classes > 1 else has_facts
        score = (heads[name].argmax(dim=-1) == target).float() if classes > 1 else (heads[name].float() - target.clamp(min=0)).abs()  # correct or not; energy: absolute error in energy units
        kind = "accuracy" if classes > 1 else "error"
        for part, positions in parts:
          metrics[f"fact_{name}_{kind}_{part}"] = (score[:, positions] * known[:, positions]).sum() / known[:, positions].sum().clamp(min=1)
    if extensions.counterfactual_keys:
      metrics["counterfactual_share"] = has_counterfactual.float().mean()  # windows that got a counterfactual frame (should be ~1: the key box matched every recorded frame checked)
    if extensions.factor_heads or extensions.object_heads:  # how well the discovered factors are read from real, imagined and counterfactual latents (the channel's with factor_channel)
      real_end = space.shape[1]
      imagined_end = real_end + sum(latents.shape[1] for latents, _ in space_imagined)
      parts = [("real", slice(0, real_end)), ("imagined", slice(real_end, imagined_end))] + ([("counterfactual", slice(imagined_end, None))] if changed_grids else [])
      for index, logits in enumerate(region_logits if books else []):
        target = all_codes[..., index]
        metrics[f"factor{index}_known_share"] = (target[:, :real_end] >= 0).float().mean()
        for part, positions in parts:
          known = target[:, positions] >= 0
          metrics[f"factor{index}_accuracy_{part}"] = ((logits[:, positions].argmax(dim=-1) == target[:, positions]) & known).sum() / known.sum().clamp(min=1)
      for index, (count_scale, area_scale) in enumerate(cfg.factors.object_scales if shapes else []):  # per object family, in game units: count right, area and centre off by how many pixels
        for part, positions in parts:
          predicted, target = object_outputs[:, positions, index], all_descriptors[:, positions, index]
          present = target[..., 0] > 0
          metrics[f"object{index}_count_accuracy_{part}"] = ((predicted[..., 0] * count_scale).round() == (target[..., 0] * count_scale).round()).float().mean()
          metrics[f"object{index}_area_error_{part}"] = ((predicted[..., 1] - target[..., 1]).abs() * area_scale).mean()
          metrics[f"object{index}_centre_error_{part}"] = ((predicted[..., 2:] - target[..., 2:]).pow(2).sum(dim=-1).sqrt() * 64)[present].sum() / present.sum().clamp(min=1)
      for index, logits in enumerate(look_logits if shapes and extensions.object_looks else []):  # the look named right: the most frequent shape of the family's objects
        if logits.shape[-1] < 2:
          continue
        counts = all_counts[..., index, :logits.shape[-1]]
        present = counts.sum(dim=-1) > 0
        for part, positions in parts:
          metrics[f"object{index}_look_accuracy_{part}"] = ((logits[:, positions].argmax(dim=-1) == counts[:, positions].argmax(dim=-1)) & present[:, positions]).sum() / present[:, positions].sum().clamp(min=1)
      for index in range(len(shapes) if shapes and extensions.object_maps else 0):  # where the family is read right: the highest-scoring patch holds one of its objects (frames where it has any)
        for part, positions in parts:
          target = all_maps[:, positions, index]  # [B, n, 256]
          present = target.sum(dim=-1) > 0
          top = target.gather(-1, map_logits[:, positions, index].argmax(dim=-1, keepdim=True))[..., 0] > 0
          metrics[f"object{index}_map_top1_{part}"] = (top & present).sum() / present.sum().clamp(min=1)
      for name, exact in target_checks:  # share of counterfactual frames whose derived targets are exactly what matching the frame gives
        metrics[f"counterfactual_targets_exact_{name}"] = exact.float().mean()
      if shuffle_check is not None:  # the shuffled windows (factors.shuffle_in_validation): share of their frames whose derived targets match the frame, families moved per window
        metrics["shuffle_targets_exact"] = shuffle_check.float().mean() if len(shuffle_check) else torch.ones((), device=embeddings.device)
        metrics["shuffled_families_per_window"] = shuffled.float().sum(dim=1).mean()
        metrics["shuffled_window_share"] = shuffled.any(dim=1).float().mean()
      for name, room, changed in (rooms if changed_grids else []):  # how far the latent moves for a counterfactual change, in moves (the planner's view)
        metrics[f"room_{name}"] = room[changed].median() if changed.any() else room.sum() * 0
        if extensions.room_floor:
          metrics[f"below_floor_{name}"] = (room[changed] < cfg.loss.room.floor).float().mean() if changed.any() else room.sum() * 0
    self.log_dict({"val/loss": loss.detach(), **{f"val/{name}": value.detach() for name, (_, value) in terms.items()}, **{f"val/{name}": value for name, value in metrics.items()}, }, on_step=False, on_epoch=True, batch_size=embeddings.shape[0], sync_dist=True, )  # on_epoch=True -> Lightning averages each metric over the whole val set before logging
  return {"loss": loss, **{name: value for name, (_, value) in terms.items()}}

@hydra.main(version_base=None, config_path="../../../configs", config_name=None)
def main(cfg: DictConfig) -> None:
  pl.seed_everything(cfg.seed, workers=True, )
  if "run_name" not in cfg:
    raise ValueError("No training experiment selected. Use --config-name train/arc_lewm.")
  if not (cfg.extensions.one_step_loss or cfg.extensions.rollout_loss):
    raise ValueError("Switch on extensions.one_step_loss and/or extensions.rollout_loss: without a prediction loss the predictor is not trained")

  dataset = build_dataset(cfg)

  # sample = dataset[0]
  # print("pixels:", sample["pixels"].shape, sample["pixels"].dtype, )
  # print("action:", sample["action"].shape, sample["action"].dtype, )
  # print("action[0]:", sample["action"][0], )

  train_loader, val_loader, test_loader = build_dataloaders(dataset, cfg)

  if not cfg.extensions.delta_jepa:  # the action decoder only exists for Delta-JEPA; dropping it keeps model_config.json (used by planning and PPO) true to the trained model
    with open_dict(cfg):
      cfg.model.pop("action_decoder", None)
  if not (cfg.extensions.patch_joint and cfg.loss.patch.inverse_weight > 0):  # the grid's inverse-dynamics head only exists with its loss
    with open_dict(cfg):
      cfg.model.pop("grid_inverse", None)
  if cfg.extensions.patch_joint and cfg.patch.joint_gradient and cfg.patch.target not in ("online", "detached", "ema"):
    raise ValueError(f"patch.target {cfg.patch.target}: online, detached or ema")
  if not cfg.extensions.fact_heads:  # the same for the fact heads
    with open_dict(cfg):
      cfg.model.pop("fact_decoder", None)
  factor_books, object_shapes = [], []
  if cfg.extensions.factor_heads or cfg.extensions.object_heads:  # what training/factor_discovery.py found: regions with codebooks, object families with shapes
    folder = Path(cfg.factors.path) if Path(cfg.factors.path).is_absolute() else stablewm_home() / cfg.factors.path
    found = json.loads((folder / "factors.json").read_text(encoding="utf-8"))
    stored = np.load(folder / "factors.npz")
    if cfg.extensions.factor_heads:
      factor_books = [stored[f"codebook_{index}"] for index in range(len(found["regions"]))]
      if not factor_books or min(len(book) for book in factor_books) < 2:
        raise ValueError(f"{folder}: factor heads need at least one region with at least two looks")
    if cfg.extensions.object_heads:
      object_shapes = [[stored[f"object_{family}_template_{index}"] for index in range(entry["templates"])] for family, entry in enumerate(found.get("objects", []))]
      if not object_shapes:
        raise ValueError(f"{folder}: object heads need object families (training/factor_discovery.py --objects)")
      if any("max_count" not in entry for entry in found["objects"]):
        raise ValueError(f"{folder}: written before the object heads' four numbers (no max_count / max_area); run training/factor_discovery.py --objects again")
    with open_dict(cfg):
      cfg.model.factor_decoder.output_dim = int(sum(len(book) for book in factor_books) + 4 * len(object_shapes)  # one class per region look, four numbers per object family,
                                                + (sum(len(family) for family in object_shapes) if cfg.extensions.object_looks else 0)  # one class per shape of each family with object_looks,
                                                + (256 * len(object_shapes) if cfg.extensions.object_maps else 0))  # a 16 x 16 map per family with object_maps
      cfg.factors.boxes = [region["box"] for region in found["regions"]] if factor_books else []  # [row0, row1, col0, col1] per region (end excluded); saved with the run
      cfg.factors.sizes = [len(book) for book in factor_books]
      cfg.factors.object_colours = [entry["colour"] for entry in found.get("objects", [])] if object_shapes else []
      cfg.factors.object_templates = [len(family) for family in object_shapes]
      cfg.factors.object_scales = [[max(entry["max_count"], 1), max(entry["max_area"], 1)] for entry in found["objects"]] if object_shapes else []  # the object heads' count and area are divided by these
    print(f"Discovered factors from {folder}: regions {list(cfg.factors.boxes)} with {list(cfg.factors.sizes)} looks; object families with colours {list(cfg.factors.object_colours)} and {list(cfg.factors.object_templates)} shapes")
  else:
    with open_dict(cfg):
      cfg.model.pop("factor_decoder", None)
  if cfg.extensions.counterfactual_factors and not cfg.extensions.factor_heads:
    raise ValueError("extensions.counterfactual_factors needs extensions.factor_heads")
  if cfg.extensions.counterfactual_objects and not cfg.extensions.object_heads:
    raise ValueError("extensions.counterfactual_objects needs extensions.object_heads")
  if cfg.extensions.object_looks and not cfg.extensions.object_heads:
    raise ValueError("extensions.object_looks needs extensions.object_heads")
  if cfg.loss.rollout.change_weight != 1 and not (cfg.extensions.rollout_loss and cfg.factors.get("targets")):
    raise ValueError("loss.rollout.change_weight needs extensions.rollout_loss and factors.targets (the look changes of training/factor_targets.py)")
  if cfg.extensions.move_objects and not (cfg.extensions.object_heads and cfg.factors.get("targets")):
    raise ValueError("extensions.move_objects needs extensions.object_heads and factors.targets (the stored object lists)")
  if cfg.extensions.move_in_counterfactuals and not (cfg.extensions.move_objects and (cfg.extensions.counterfactual_factors or cfg.extensions.counterfactual_objects)):
    raise ValueError("extensions.move_in_counterfactuals adds a move to the region / object counterfactual frames: it needs extensions.move_objects and one of them")
  if cfg.extensions.swap_in_counterfactuals and not (cfg.extensions.swap_objects and cfg.extensions.object_heads and cfg.factors.get("targets") and (cfg.extensions.counterfactual_factors or cfg.extensions.counterfactual_objects or cfg.extensions.move_objects)):
    raise ValueError("extensions.swap_in_counterfactuals needs extensions.swap_objects (the same-size looks), object_heads, factors.targets and counterfactual frames to add it to")
  if cfg.loss.heads.event_boost != 1 and not (cfg.factors.get("events") and cfg.extensions.object_heads):
    raise ValueError("loss.heads.event_boost needs factors.events (training/factor_targets.py events.npy) and extensions.object_heads")
  if (cfg.factors.move_reachable or cfg.factors.move_families_per_frame != 1) and not cfg.extensions.move_objects:
    raise ValueError("factors.move_reachable / move_families_per_frame shape extensions.move_objects: switch it on")
  if cfg.extensions.shuffle_windows and not (cfg.extensions.move_objects and (cfg.extensions.counterfactual_factors or cfg.extensions.counterfactual_objects)):
    raise ValueError("extensions.shuffle_windows needs extensions.move_objects (movable families, movement grid, player) and a counterfactual frame kind (the grid-to-pixels transform)")
  if cfg.loss.heads.variation_moves not in ("moved", "all"):
    raise ValueError(f"loss.heads.variation_moves is 'moved' or 'all', not {cfg.loss.heads.variation_moves!r}")
  if cfg.extensions.object_maps and not cfg.extensions.object_heads:
    raise ValueError("extensions.object_maps needs extensions.object_heads")
  if cfg.extensions.swap_objects and not cfg.extensions.counterfactual_objects:
    raise ValueError("extensions.swap_objects needs extensions.counterfactual_objects")
  if cfg.extensions.room_floor and not (cfg.extensions.counterfactual_objects or cfg.extensions.counterfactual_factors):
    raise ValueError("extensions.room_floor needs counterfactual frames: extensions.counterfactual_objects and / or counterfactual_factors")
  grid_part = "patch_predictor" if cfg.extensions.patch_channel else "grid_predictor" if cfg.extensions.grid_predictor else None  # the one part a grid run trains
  if grid_part:  # the patch channel (Stage A) or B1 next to the frozen source model: its architecture is the source's saved one plus that part
    if cfg.extensions.patch_channel + cfg.extensions.grid_predictor + cfg.extensions.patch_joint > 1:
      raise ValueError("extensions.patch_channel, grid_predictor and patch_joint are alternatives: switch on one")
    if not cfg.get("init_weights"):
      raise ValueError(f"{grid_part} needs init_weights (the source model it stays next to, frozen)")
    if cfg.extensions.factor_channel or cfg.extensions.factor_heads or cfg.extensions.object_heads or cfg.extensions.fact_heads:
      raise ValueError(f"a {grid_part} run trains only the {grid_part}: switch off factor_channel and the heads")
    if cfg.extensions.grid_predictor and not cfg.extensions.rollout_loss:
      raise ValueError("extensions.grid_predictor trains rollouts from up to loss.rollout.context real frames: switch on extensions.rollout_loss (its window)")
    source = Path(cfg.init_weights)
    saved = json.loads((next(parent for parent in source.resolve().parents if (parent / "model_config.json").exists()) / "model_config.json").read_text(encoding="utf-8"))
    with open_dict(cfg):
      cfg.model = OmegaConf.create({**saved, grid_part: OmegaConf.to_container(cfg.model[grid_part], resolve=True)})
  else:
    if cfg.extensions.patch_joint and not cfg.extensions.rollout_loss:
      raise ValueError("extensions.patch_joint imagines the grid along the rollout loss's imagined states: switch on extensions.rollout_loss")
    grid_joint = cfg.extensions.patch_joint and cfg.patch.grid_only  # patch_joint with the grid-only predictor instead of the patch predictor
    if grid_joint and (cfg.model.grid_predictor.global_token or cfg.model.grid_predictor.condition_on_latent):
      raise ValueError("patch.grid_only needs the grid-only predictor: model.grid_predictor.global_token=false condition_on_latent=false")
    with open_dict(cfg):
      if not cfg.extensions.patch_joint or grid_joint:  # patch_joint: the patch predictor (or with patch.grid_only the grid-only predictor) trains with the whole model from scratch
        cfg.model.pop("patch_predictor", None)
      if not (cfg.extensions.patch_joint and cfg.extensions.patch_ensemble):  # the ensemble only exists next to the jointly trained grid predictor
        cfg.model.pop("patch_ensemble", None)
      if not grid_joint:
        cfg.model.pop("grid_predictor", None)
  if cfg.extensions.factor_channel:  # the factor channel next to the frozen source model: the heads read the channel's latent
    if not (cfg.extensions.factor_heads or cfg.extensions.object_heads) or not cfg.get("init_weights"):
      raise ValueError("extensions.factor_channel needs factor / object heads and init_weights (the source model it stays next to, frozen)")
    if cfg.extensions.fact_heads or cfg.extensions.latent_shaping or cfg.extensions.counterfactual_keys:
      raise ValueError("extensions.factor_channel trains only the channel: switch off fact_heads, latent_shaping and counterfactual_keys")
    with open_dict(cfg):
      cfg.model.factor_decoder.input_dim = int(cfg.factors.channel_dim)
      cfg.model.factor_predictor.input_dim = int(cfg.factors.channel_dim + 2 * cfg.embed_dim)  # factor latent + state latent + action latent
  else:
    with open_dict(cfg):
      cfg.model.pop("factor_encoder", None)
      cfg.model.pop("factor_predictor", None)
  model = hydra.utils.instantiate(cfg.model, )

  init_weights = cfg.get("init_weights")

  if init_weights:
    checkpoint = Path(init_weights)

    source_folder = next(parent for parent in checkpoint.resolve().parents if (parent / "model_config.json").exists())  # the run folder (weights.pt or checkpoints/weights_step*.pt)
    saved_model_config = OmegaConf.to_container(OmegaConf.load(source_folder / "model_config.json"), resolve=True)  # architecture saved in the run folder
    current_model_config = OmegaConf.to_container(cfg.model, resolve=True)
    new_heads = [name for name in ("fact_decoder", "factor_decoder", "factor_encoder", "factor_predictor", "patch_predictor", "grid_predictor") if name in current_model_config and name not in saved_model_config]  # parts this run adds to the source (start fresh)

    if saved_model_config != {key: value for key, value in current_model_config.items() if key not in new_heads}:
      raise ValueError("Current model configuration differs from the source checkpoint")

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True, )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected or any(not key.startswith(tuple(f"{name}." for name in new_heads)) for key in missing):
      raise ValueError(f"Source checkpoint does not fit beyond the new heads {new_heads}: missing {missing}, unexpected {unexpected}")
    print(f"Initialized LeWM from: {checkpoint}" + (f" (new heads start fresh: {new_heads})" if new_heads else ""))
  if grid_part:  # only the patch predictor (Stage A) / the grid predictor (B1) learns; the source model stays exactly as it was (lewm_forward also keeps it in eval mode)
    for name, child in model.named_children():
      if name != grid_part:
        child.requires_grad_(False)
    # the grid's normalisation: per number mean and spread of the stacked patch tokens over cfg.patch.stats_batches training batches (all their
    # frames, as running sums); then how often each grid token changes from one frame of a window to the next (normalised mean squared change
    # above 0.01), for the planner's optional weighting of steady tokens (a clock such as the energy bar changes with every move)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    patch, total, squares, frames, windows = getattr(model, grid_part), 0.0, 0.0, 0, []
    grids_of = lambda batch: patch.stack(model.encoder(batch["pixels"].flatten(0, 1).to(device).float(), interpolate_pos_encoding=True, output_hidden_states=True)
                                         .hidden_states[patch.layer][:, 1:]).unflatten(0, batch["pixels"].shape[:2])  # [B, T, 64, 768] (with the current mean / std)
    with torch.no_grad():
      for number, batch in zip(range(cfg.patch.stats_batches), train_loader):
        grids = grids_of(batch).double()
        total, squares, frames = total + grids.sum(dim=(0, 1, 2)), squares + grids.square().sum(dim=(0, 1, 2)), frames + grids.shape[0] * grids.shape[1] * grids.shape[2]
        if number < 2:
          windows.append(batch)
      mean = total / frames
      patch.mean.copy_(mean.float())
      patch.std.copy_((squares / frames - mean.square()).clamp(min=1e-6).sqrt().clamp(min=1e-3).float())
      changes = torch.cat([((grids[:, 1:] - grids[:, :-1]).square().mean(dim=-1) > 1e-2).float().flatten(0, 1) for grids in (grids_of(batch) for batch in windows)])  # [pairs, 64]
      patch.change_rate.copy_(changes.mean(dim=0))
    model.cpu()
    rates = patch.change_rate
    print(f"{'Patch channel' if cfg.extensions.patch_channel else 'Grid predictor (B1)'}: grid of layer {patch.layer}, {patch.tokens} tokens x {4 * patch.token_dim}; normalisation from {frames // patch.tokens} frames; "
          f"tokens changing per move: median {rates.median():.3f}, max {rates.max():.3f}, {(rates > 0.5).sum()} tokens above 0.5; "
          f"{sum(p.numel() for p in patch.parameters())} parameters train, everything else frozen")
  if cfg.extensions.factor_channel:  # only the channel and its heads learn; the source model stays exactly as it was (lewm_forward also keeps it in eval mode)
    for name, child in model.named_children():
      if name not in ("factor_encoder", "factor_predictor", "factor_decoder"):
        child.requires_grad_(False)

  max_steps = cfg.trainer.get("max_steps") or -1  # if set (> 0), the run length is given in optimizer steps (use with trainer.max_epochs=-1)
  total_steps = max_steps if max_steps > 0 else cfg.trainer.max_epochs * len(train_loader)  # length of the learning-rate schedule
  total_steps = cfg.get("schedule_steps") or total_steps  # a longer schedule than this run: it stops at trainer.max_steps and can continue later (resume_from) on the same schedule

  if total_steps < 2:
    raise ValueError("LeWM training needs at least 2 optimizer steps "
                     "for the warmup/cosine scheduler. "
                     "Use a smaller batch size, more epochs, or more data.")

  warmup_steps = max(1, int(0.01 * total_steps), )

  optimizers = {"model_opt": {"modules": "model", "optimizer": dict(cfg.optimizer), "scheduler": {"type": "LinearWarmupCosineAnnealingLR", "warmup_steps": warmup_steps, "max_steps": total_steps, }, "interval": "step", }, }
  module = spt.Module(model=model, sigreg=SIGReg(**cfg.loss.sigreg.kwargs, ), forward=partial(lewm_forward, cfg=cfg, ), optim=optimizers, )
  if cfg.extensions.counterfactual_keys:  # what lewm_forward needs to draw counterfactual frames on the GPU
    module.register_buffer("key_patches", torch.as_tensor(dataset.key_patches), persistent=False)  # [shapes, colours, rotations, 6, 6]; moves with the module, not saved
    module.grid_to_pixels = ArcGridToPixels(cfg.img_size)
  for index, book in enumerate(factor_books):  # the discovered regions' looks, matched against every frame in lewm_forward
    module.register_buffer(f"factor_codebook_{index}", torch.as_tensor(book), persistent=False)  # [looks, rows, columns] uint8
  for family, shapes in enumerate(object_shapes):  # the object families' exact shapes, matched against every frame in lewm_forward
    for index, shape in enumerate(shapes):
      module.register_buffer(f"object_template_{family}_{index}", torch.as_tensor(shape), persistent=False)  # [height, width] uint8, 1 = the object's pixels
  if object_shapes:  # per family and shape its pixel count and the centre of its pixels relative to its top-left pixel: the precomputed path derives a counterfactual frame's targets from them
    most = max(len(shapes) for shapes in object_shapes)
    template_area, template_centre = torch.zeros(len(object_shapes), most), torch.zeros(len(object_shapes), most, 2)
    for family, shapes in enumerate(object_shapes):
      for index, shape in enumerate(shapes):
        pixels = torch.nonzero(torch.as_tensor(shape) > 0).float()  # [pixels, 2] row, column
        template_area[family, index], template_centre[family, index] = len(pixels), pixels.mean(dim=0)
    module.register_buffer("template_area", template_area, persistent=False)  # [families, most shapes]
    height, width = max(shape.shape[0] for shapes in object_shapes for shape in shapes), max(shape.shape[1] for shapes in object_shapes for shape in shapes)
    patterns = torch.zeros(len(object_shapes), most, height, width, dtype=torch.long)  # 1 + the colour of each of a shape's pixels, 0 elsewhere (the counterfactual frames stamp them)
    for family, (colour, shapes) in enumerate(zip(cfg.factors.object_colours, object_shapes)):
      for index, shape in enumerate(shapes):
        shape = torch.as_tensor(shape).long()
        patterns[family, index, :shape.shape[0], :shape.shape[1]] = shape * (colour + 1) if colour >= 0 else shape
    module.register_buffer("object_patterns", patterns, persistent=False)  # [families, most shapes, height, width]
    module.register_buffer("template_centre", template_centre, persistent=False)  # [families, most shapes, 2]
  if cfg.extensions.move_objects:
    # from the stored object lists (a few spread blocks of rows, read in one go each): which families take many places across levels (movable; the key box and
    # the status bar always sit at the same place), and the grid objects move on in play: the most common step of families with one object from a row to the next
    folder = Path(cfg.factors.targets) if Path(cfg.factors.targets).is_absolute() else stablewm_home() / cfg.factors.targets
    stored = np.load(folder / "objects.npy", mmap_mode="r")
    sample = np.concatenate([np.asarray(stored[start:start + 10001]) for start in np.linspace(0, len(stored) - 10002, 40).astype(int)])  # [rows, families, M]
    now, after = sample[:-1], sample[1:]
    distinct = [len(np.unique(now[:, family][now[:, family] > 0] % 4096)) for family in range(now.shape[1])]
    single = ((now > 0).sum(-1) == 1) & ((after > 0).sum(-1) == 1)  # [rows, families]: one object in both rows
    steps = np.abs(np.concatenate([(after[..., 0] % 4096 // 64 - now[..., 0] % 4096 // 64)[single], (after[..., 0] % 64 - now[..., 0] % 64)[single]]))
    steps = steps[steps > 0]
    # with multi-colour factors a one-colour family is an area of a background colour (training/factor_discovery.py --multicolour: a pocket, a platform), part
    # of the level's structure and recognised by what surrounds it: moved elsewhere it is no such area any more (measured: half of the move frames' wrong
    # targets); factors.move_background_pieces=false leaves them in place. Their colours are the background colours a moved object may touch (move_margin)
    multicolour = any(colour < 0 for colour in cfg.factors.object_colours)
    pieces = [multicolour and colour >= 0 for colour in cfg.factors.object_colours]
    movable = [count >= cfg.factors.move_min_places and not (piece and not cfg.factors.move_background_pieces) for count, piece in zip(distinct, pieces)]
    module.register_buffer("background_colours", torch.tensor(sorted({colour for colour, piece in zip(cfg.factors.object_colours, pieces) if piece}), dtype=torch.long), persistent=False)
    with open_dict(cfg):
      cfg.factors.move_step = int(np.bincount(steps).argmax()) if len(steps) else 1
      cfg.factors.movable = movable
    if cfg.factors.move_reachable or cfg.extensions.shuffle_windows:  # the player: the family whose place changes most within episodes (variation.json); the floor connected to it is what it can reach
      with open_dict(cfg):
        cfg.factors.player_family = int(np.argmax(json.loads((folder / "variation.json").read_text(encoding="utf-8"))["maps"]))
    print(f"Move counterfactuals: places per family {distinct}; movable (>= {cfg.factors.move_min_places} places): {[index for index, flag in enumerate(movable) if flag]}; movement grid step {cfg.factors.move_step} pixels; "
          f"{cfg.factors.move_families_per_frame} families per frame" + (f"; only floor connected to family {cfg.factors.player_family} (the player: its place changes most within episodes)" if cfg.factors.move_reachable else ""))
    module.register_buffer("movable_families", torch.as_tensor(movable, dtype=torch.bool), persistent=False)
  if cfg.extensions.factor_heads or cfg.extensions.object_heads:
    # Per-target weights inside every head loss (all 1 without loss.heads.variation). With it, from how each target varies in the training data
    # (training/factor_targets.py, variation.json: the within-episode share of its variance): a target that changes during play (energy, refills,
    # the player's place, the key's look) teaches what the planner must foresee, one fixed per level (a goal symbol's look, a wall piece's shape)
    # mostly which level a frame comes from (arm 2: the looks were 67% of the loss at step 2k; its maps right on 77-88% of training frames, at
    # chance on held-out levels). weight = floor + (1 - floor) x share, divided by its mean over the targets the loss averages: every head keeps
    # its loss.<head>.weight in total, only its targets share it differently. With move_objects a movable family's place (centre and map) counts
    # as varying where the moves show it elsewhere in the same level, so it can only be read from the frame: loss.heads.variation_moves "moved"
    # gives it share 1 only in the frames that moved it (head_boosts; elsewhere its measured share: there it can be recalled from the level),
    # "all" in every frame.
    weights = {"regions": torch.ones(len(factor_books)), "objects": torch.ones(len(object_shapes), 4), "looks": torch.ones(len(object_shapes)), "maps": torch.ones(len(object_shapes))}
    module.head_boosts = None  # {"objects", "maps", "looks"}: the weight of a moved family's centre and map / a swapped family's look in the frame that changed it (variation_moves "moved")
    if cfg.loss.heads.variation:
      folder = Path(cfg.factors.targets) if Path(cfg.factors.targets).is_absolute() else stablewm_home() / cfg.factors.targets
      shares = json.loads((folder / "variation.json").read_text(encoding="utf-8"))
      floor = cfg.loss.heads.variation_floor
      # loss.heads.frame_floor: the floor of places and looks, what the counterfactual frames change (there they can only be read from the frame; in the
      # other frames a place or look fixed per level can be recalled from the level, so a low floor leaves recalling little to gain)
      frame_floor = cfg.loss.heads.frame_floor if cfg.loss.heads.get("frame_floor") is not None else floor
      scaled = lambda share, low=floor: low + (1 - low) * share
      objects, maps = torch.tensor(shares["objects"]), torch.tensor(shares["maps"])  # [families, 4] count, area, centre row, column; [families]
      if cfg.extensions.move_objects and cfg.loss.heads.variation_moves == "all":
        moved = torch.as_tensor(list(cfg.factors.movable), dtype=torch.bool)
        objects[moved, 2:], maps[moved] = 1.0, 1.0
      several = [index for index, shapes in enumerate(object_shapes) if len(shapes) > 1]  # the families the look loss averages
      if factor_books:
        weights["regions"] = scaled(torch.tensor(shares["regions"])) / scaled(torch.tensor(shares["regions"])).mean()
      if object_shapes:
        objects_scaled, maps_scaled = torch.cat([scaled(objects[:, :2]), scaled(objects[:, 2:], frame_floor)], dim=1), scaled(maps, frame_floor)
        weights["objects"], weights["maps"] = objects_scaled / objects_scaled.mean(), maps_scaled / maps_scaled.mean()
        if cfg.loss.heads.variation_moves == "moved":  # share 1, scaled like the rest of its head
          module.head_boosts = {"objects": 1 / objects_scaled.mean().item(), "maps": 1 / maps_scaled.mean().item(), "looks": 1.0}
      if several:
        looks = scaled(torch.tensor([shares["looks"][str(index)] for index in several]), frame_floor)
        weights["looks"][several] = looks / looks.mean()
        if module.head_boosts is not None:
          module.head_boosts["looks"] = 1 / looks.mean().item()
      print(f"Head weights by within-episode variation (floor {floor}, places and looks {frame_floor}): regions {[round(value, 2) for value in weights['regions'].tolist()]}; per family "
            + "; ".join(f"{family}: count/area/centre {[round(value, 2) for value in weights['objects'][family].tolist()]}, map {weights['maps'][family]:.2f}" + (f", look {weights['looks'][family]:.2f}" if family in several else "")
                        for family in range(len(object_shapes)))
            + (f"; a moved family's centre / map in the frames that moved it: {module.head_boosts['objects']:.2f} / {module.head_boosts['maps']:.2f}; a swapped family's look there: {module.head_boosts['looks']:.2f}" if module.head_boosts else ""))
    for name, value in weights.items():
      module.register_buffer(f"head_weights_{name}", value.float(), persistent=False)
  if cfg.factors.get("targets") and cfg.extensions.object_heads and list(cfg.factors.targets_meta.templates) != [len(shapes) for shapes in object_shapes]:
    raise ValueError(f"factors.targets were computed for other factors ({cfg.factors.targets_meta.factors}) than factors.path ({cfg.factors.path})")
  if cfg.extensions.swap_objects:  # per family and shape the family's other shapes of the same height and width: what a swapped object may become
    most = max(len(shapes) for shapes in object_shapes)
    same_size = torch.zeros(len(object_shapes), most, most, dtype=torch.bool)
    for family, shapes in enumerate(object_shapes):
      for i, first in enumerate(shapes):
        for j, second in enumerate(shapes):
          same_size[family, i, j] = i != j and first.shape == second.shape
    module.register_buffer("same_size_shapes", same_size, persistent=False)  # [families, most shapes, most shapes]
  if cfg.extensions.swap_in_counterfactuals:
    # the looks a swap may show, per family: a family whose look changes in place during play (training/factor_targets.py change.npy: the key) only the looks
    # it takes on in play, before or after such a change; a family of one size groups any blobs of that size (measured: swapping the key box to one of
    # its 109 looks painted refills and goal symbols into it in 13% of the frames, a swap among the goal symbols' looks was 98% exact). One-colour areas
    # of a background colour (pockets, platforms: the level's structure) are not swapped with factors.move_background_pieces=false
    folder = Path(cfg.factors.targets) if Path(cfg.factors.targets).is_absolute() else stablewm_home() / cfg.factors.targets
    stored, flags = np.load(folder / "objects.npy", mmap_mode="r"), np.load(folder / "change.npy")
    most = max(len(shapes) for shapes in object_shapes)
    swap_looks = torch.zeros(len(object_shapes), most, dtype=torch.bool)
    multicolour = any(colour < 0 for colour in cfg.factors.object_colours)
    for family, shapes in enumerate(object_shapes):
      rows = np.flatnonzero((flags >> family) & 1)[:20000] if family < 16 else np.zeros(0, int)
      if multicolour and cfg.factors.object_colours[family] >= 0 and not cfg.factors.move_background_pieces:
        continue
      if len(rows):
        seen = np.concatenate([np.asarray(stored[rows, family]), np.asarray(stored[rows + 1, family])]).ravel()
        swap_looks[family, np.unique(seen[seen > 0] // 4096 - 1)] = True
      else:
        swap_looks[family, :len(shapes)] = True
    module.register_buffer("swap_looks", swap_looks, persistent=False)  # [families, most shapes]
    print("Swap looks per family: " + ", ".join(f"{family}: {int(swap_looks[family].sum())} of {len(shapes)}" for family, shapes in enumerate(object_shapes)))
  if cfg.extensions.counterfactual_factors or cfg.extensions.counterfactual_objects:
    module.grid_to_pixels = ArcGridToPixels(cfg.img_size)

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
  plateau = cfg.get("plateau_stop") or {}
  if plateau.get("monitor"):  # stop when the metric improves less than min_relative from one validation to the next (after min_steps)
    callbacks.append(PlateauStop(plateau.monitor, plateau.min_relative, plateau.min_steps))

  planning_cfg = cfg.get("planning")  # optional: plan in the real ARC game during training
  if planning_cfg and planning_cfg.get("every_steps"):
    settings = {key: value for key, value in OmegaConf.to_container(planning_cfg, resolve=True).items() if key != "every_steps"}  # dataset, goal_steps, episodes_per_level, ...
    trained_levels = set(torch.as_tensor(dataset.get_col_data("start_level")).reshape(-1).long().unique().tolist())  # every level in the training data; next_state/* reports the others as held out
    callbacks.append(PlanningEvaluation(model, run_dir / "planning", planning_cfg.every_steps, settings, trained_levels))

  trainer = pl.Trainer(**cfg.trainer, default_root_dir=run_dir, logger=logger, callbacks=callbacks, )
  trainer.callbacks = [callback for callback in trainer.callbacks if type(callback).__name__ != "HardwareMonitor"]  # drop stable-pretraining's hardware/* curves (CPU, RAM, disk, network)

  # resume_from: an absolute path to a full checkpoint (checkpoints/step<N>.ckpt): training continues from it with its optimizer, learning-rate
  # schedule and step counter (weights_only=False), in this new run folder; give the same schedule length as the run it continues (schedule_steps, or
  # trainer.max_steps when that run had none) and a larger trainer.max_steps to train further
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
