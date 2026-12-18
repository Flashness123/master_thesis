"""
Train WARC's world model (models/warc, arXiv:2611.12324) on our ARC data: the tile-space baseline of paper 1.

Data as run A (training/lewm.py): the same table, windows of 8 frames, episode split (seed), level/success sampler and 128
windows per step. Every move of a window whose 3-frame history lies inside the window (moves 2..6), and at an episode's start
also moves 0 and 1 with WARC's padded history, is one WARC sample: ~640 moves per step (WARC: 516).

Training as WARC's agent/VARC/unified_wm/src/offline_train.py: Muon + AdamW at 3e-4 without weight decay, linear warmup over
the first 20% of the schedule then cosine to 0, gradient clip 1, bf16, cross-entropy per cell. Augmentation (augment=true):
WARC's 51 views of a trajectory (as recorded; 5 rotations/flips with the moves renamed, each also under 9 fixed colour
permutations of the trajectory), one view drawn per move. Checkpoints and resuming as lewm.py.

  python -m master_thesis.training.warc --config-name train/arc_warc data.dataset=syn1000_train augment=false
"""

import json
import os
import zlib
from functools import partial

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf, open_dict

from master_thesis.models.warc import PAD_ACTION, PAD_ID, MuonWithAdamW, muon_parameter_ids
from master_thesis.paths import model_dir, stablewm_home, timestamp
from master_thesis.training.lewm import SaveCheckpointEvery, build_dataloaders

# WARC's augmentation (agent/VARC/wm_core/src/varc2/data.py, hist_wm/src/hist_data.py)
GEOMETRIC_TRANSFORMS = ("rotate90_cw", "rotate90_ccw", "rotate180", "flip_vertical", "flip_horizontal")
ACTION_REMAP = {"rotate90_cw": {1: 4, 4: 2, 2: 3, 3: 1}, "rotate90_ccw": {1: 3, 3: 2, 2: 4, 4: 1}, "rotate180": {1: 2, 2: 1, 3: 4, 4: 3},
                "flip_vertical": {1: 2, 2: 1}, "flip_horizontal": {3: 4, 4: 3}}  # the moves renamed so that they still move the same way in the transformed frame (1 up, 2 down, 3 left, 4 right)


def apply_geometric_transform(grid, transform_name):
  """Upstream's apply_geometric_transform on the last two axes of a tensor (rows, columns): torch.rot90 turns as np.rot90."""
  if transform_name == "rotate90_cw":
    return torch.rot90(grid, k=-1, dims=(-2, -1))
  if transform_name == "rotate90_ccw":
    return torch.rot90(grid, k=1, dims=(-2, -1))
  if transform_name == "rotate180":
    return torch.rot90(grid, k=2, dims=(-2, -1))
  if transform_name == "flip_vertical":
    return torch.flip(grid, dims=(-2,))
  if transform_name == "flip_horizontal":
    return torch.flip(grid, dims=(-1,))
  return grid


def transform_action(actions, transform_name):
  """Upstream's transform_action for a tensor [..., 3] of (id, x, y): rename the moves (ACTION_REMAP), move the cell of a click (ACTION6) with the frame."""
  ids, xs, ys = actions.unbind(dim=-1)
  table = torch.arange(8, device=actions.device)
  for old, new in ACTION_REMAP[transform_name].items():
    table[old] = new
  ids = table[ids]
  new_xs, new_ys = {"rotate90_cw": (63 - ys, xs), "rotate90_ccw": (ys, 63 - xs), "rotate180": (63 - xs, 63 - ys), "flip_horizontal": (63 - xs, ys), "flip_vertical": (xs, 63 - ys)}[transform_name]  # upstream transform_action6_coord
  click = (ids == 6) & (xs >= 0)
  return torch.stack([ids, torch.where(click, new_xs, xs), torch.where(click, new_ys, ys)], dim=-1)


class WarcWindows(torch.utils.data.Dataset):
  """
  Run A's windows with what WARC needs on top: whether a window starts its episode, and one of WARC's augmentation views per move.

  GETS:    windows -- the windowed Lance view without transforms (items {"grid": [T, 4096], "action": [T, 3]}); num_color_permute -- 9.
  DOES:    forwards every other attribute (clip_indices, offsets, lengths, get_col_data) to the windows, so lewm's build_dataloaders and
           build_arc_sampler split and sample exactly as for run A. Per item it adds
             "first"     -- the window starts at its episode's first frame (moves 0 and 1 then get WARC's padded history),
             "geometric" [T - 1] -- per move 0 (as recorded) or 1..5 (GEOMETRIC_TRANSFORMS),
             "color_map" [T - 1, 16] -- per move the colour permutation (identity without one),
           a view drawn uniformly from the episode's 51 (WARC's dataset lists every view once per epoch). They are drawn for every item;
           warc_forward applies them in training steps with augment on only.
  RETURNS: items {"grid", "action", "first", "geometric", "color_map"}.
  """

  def __init__(self, windows, num_color_permute=9):
    self.windows = windows
    self.num_color_permute = num_color_permute

  def __getattr__(self, name):  # only for attributes the wrapper itself lacks
    if name == "windows":  # a DataLoader worker unpickles the wrapper before its __dict__ exists
      raise AttributeError(name)
    return getattr(self.windows, name)

  def __len__(self):
    return len(self.windows)

  def __getitem__(self, index):
    return self.__getitems__([index])[0]

  def __getitems__(self, indices):
    items = self.windows.__getitems__(indices)
    per_transform = 1 + self.num_color_permute  # a transform without and with each of its colour permutations
    for index, item in zip(indices, items):
      episode, start = self.windows.clip_indices[index]
      moves = item["grid"].shape[0] - 1
      views = torch.randint(0, 1 + len(GEOMETRIC_TRANSFORMS) * per_transform, (moves,)).tolist()  # torch's RNG: DataLoader seeds it per worker. 0 = as recorded; 1 + per_transform * g + k = transform g with permutation k (0 = none)
      geometric = torch.zeros(moves, dtype=torch.long)
      color_map = torch.arange(16).repeat(moves, 1)
      for move, view in enumerate(views):
        if view == 0:
          continue
        transform, permutation = divmod(view - 1, per_transform)
        geometric[move] = transform + 1
        if permutation > 0:  # upstream TrajSetDataset: 9 fixed permutations per trajectory and transform, seeded by both names
          rng = np.random.RandomState(zlib.crc32(f"{episode}:{GEOMETRIC_TRANSFORMS[transform]}".encode()) & 4294967295)
          for _ in range(permutation):
            perm = rng.permutation(16)
          color_map[move] = torch.as_tensor(perm)
      item["first"] = start == 0
      item["geometric"], item["color_map"] = geometric, color_map
    return items


def warc_forward(self, batch, stage, cfg):
  """
  The training/validation step.

  GETS:    self  -- the stable-pretraining Module; self.model is the WarcWM.
           batch -- from WarcWindows: {"grid": [B, T, 4096], "action": [B, T, 3] (id, x, y; a_t is taken in frame t), "first": [B],
                    "geometric": [B, T - 1], "color_map": [B, T - 1, 16]}.
           stage -- unused (self.training tells training from validation).
           cfg   -- uses augment.
  DOES:    every move t whose history lies in the window (t >= hist_n - 1, or any t when the window starts the episode: WARC pads
           the missing frames with PAD_ID and their actions with PAD_ACTION) becomes one sample: frames t-2, t-1, t, the actions
           a_t-2, a_t-1 between them, a_t -> frame t+1. Training steps with augment on: each sample in its drawn view (colours
           permuted, PAD kept; frames turned or flipped and the moves renamed). Loss: WARC's ffp_loss, cross-entropy per cell.
  RETURNS: {"loss": scalar}; logs loss and accuracies (per cell, per frame, on the cells the move changes).
  """
  model = self.model
  n = model.hist_n
  grids = batch["grid"].long().unflatten(-1, (model.image_size, model.image_size))  # [B, T, 64, 64]
  actions = batch["action"].long()  # [B, T, 3]
  batch_size, moves = grids.shape[0], grids.shape[1] - 1

  padded_grids = torch.cat([grids.new_full((batch_size, n - 1, *grids.shape[2:]), PAD_ID), grids], dim=1)  # [B, n - 1 + T, 64, 64]
  padded_actions = torch.cat([actions.new_tensor(PAD_ACTION).expand(batch_size, n - 1, 3), actions], dim=1)
  hist_obs = torch.stack([padded_grids[:, t:t + n] for t in range(moves)], dim=1)  # [B, moves, n, 64, 64]: frames t-2, t-1, t
  hist_actions = torch.stack([padded_actions[:, t:t + n - 1] for t in range(moves)], dim=1)  # [B, moves, n - 1, 3]: a_t-2, a_t-1
  usable = (torch.arange(moves, device=grids.device) >= n - 1) | batch["first"].bool()[:, None]  # [B, moves]
  hist_obs, hist_actions, current, targets = hist_obs[usable], hist_actions[usable], actions[:, :moves][usable], grids[:, 1:][usable]  # N samples

  if self.training and cfg.augment:
    geometric, color_map = batch["geometric"][usable], batch["color_map"][usable].long()  # [N], [N, 16]
    with_pad = torch.cat([color_map, color_map.new_full((len(color_map), 1), PAD_ID)], dim=1)  # PAD_ID stays PAD_ID
    hist_obs = torch.gather(with_pad, 1, hist_obs.flatten(1)).view_as(hist_obs)
    targets = torch.gather(color_map, 1, targets.flatten(1)).view_as(targets)
    for number, name in enumerate(GEOMETRIC_TRANSFORMS, start=1):
      chosen = geometric == number
      hist_obs[chosen] = apply_geometric_transform(hist_obs[chosen], name)
      targets[chosen] = apply_geometric_transform(targets[chosen], name)
      hist_actions[chosen] = transform_action(hist_actions[chosen], name)
      current[chosen] = transform_action(current[chosen], name)

  logits = model.forward_dynamics(hist_obs[:, -1], None, current[:, 0], current[:, 1], current[:, 2], hist_obs=hist_obs, hist_action_ids=hist_actions[..., 0],
                                  hist_action_xs=hist_actions[..., 1], hist_action_ys=hist_actions[..., 2])  # [N, 16, 64, 64]
  loss = F.cross_entropy(logits, targets)  # = WARC's ffp_loss: summed over the cells / their number (its ignore index never occurs, every cell is a game cell)

  with torch.no_grad():
    correct = logits.argmax(dim=1) == targets  # [N, 64, 64]
    changed = targets != hist_obs[:, -1]  # the cells this move changes
    metrics = {"cell_accuracy": correct.float().mean(),
               "frame_accuracy": correct.flatten(1).all(dim=1).float().mean(),  # the whole next frame right (WARC selects its checkpoints by this)
               "changed_cell_accuracy": correct[changed].float().mean(),  # what the frame-copy baseline gets 0 on
               "moves": torch.tensor(float(len(targets)))}
  if self.training:
    self.log_dict({"train/loss": loss.detach(), **{f"train/{name}": value for name, value in metrics.items()}}, on_step=True, on_epoch=False)
  else:
    self.log_dict({"val/loss": loss.detach(), **{f"val/{name}": value for name, value in metrics.items()}}, on_step=False, on_epoch=True, batch_size=len(targets))
  return {"loss": loss}


@hydra.main(version_base=None, config_path="../../../configs", config_name=None)
def main(cfg: DictConfig) -> None:
  pl.seed_everything(cfg.seed, workers=True)
  if cfg.data.type != "arc":
    raise ValueError("WARC models ARC colour grids: use an ARC dataset (data.type arc)")

  # run A's windows (lewm.build_dataset without its transforms): frames and actions as recorded
  windows = swm.data.load_dataset(cfg.data.name, transform=None, frameskip=cfg.data.frameskip, num_steps=cfg.window, keys_to_load=["grid", "action"])
  dataset = WarcWindows(windows, num_color_permute=cfg.num_color_permute)
  print(f"Dataset: {cfg.data.name}\nWindows: {len(dataset)}")
  train_loader, val_loader, _ = build_dataloaders(dataset, cfg)

  model = hydra.utils.instantiate(cfg.model)
  print(f"WARC: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
  if cfg.compile:  # as WARC (torch.compile), per block in place (weights keep their names); default mode, not WARC's reduce-overhead: its CUDA graphs need one batch size, ours varies
    for block in model.blocks:
      block.compile(dynamic=True)

  total_steps = cfg.get("schedule_steps") or cfg.trainer.max_steps  # a longer schedule than this run: it stops at trainer.max_steps and continues later (resume_from)
  optimizers = {"model_opt": {"modules": "model", "optimizer": partial(MuonWithAdamW, muon_ids=muon_parameter_ids(model), **OmegaConf.to_container(cfg.optimizer, resolve=True)),
                              "scheduler": {"type": "LinearWarmupCosineAnnealingLR", "warmup_steps": int(cfg.warmup_fraction * total_steps), "max_steps": total_steps}, "interval": "step"}}
  module = spt.Module(model=model, forward=partial(warc_forward, cfg=cfg), optim=optimizers)
  data_module = spt.data.DataModule(train=train_loader, val=val_loader)

  run_name = f"{cfg.run_name}_{timestamp()}"
  run_dir = model_dir("warc", run_name)  # models/warc/<run_name>
  run_dir.mkdir(parents=True, exist_ok=False)
  with open_dict(cfg):
    cfg.run_name = run_name
  OmegaConf.save(cfg, run_dir / "train_config.yaml")
  OmegaConf.save(OmegaConf.create(list(HydraConfig.get().overrides.task)), run_dir / "hydra_overrides.yaml")
  (run_dir / "model_config.json").write_text(json.dumps(OmegaConf.to_container(cfg.model, resolve=True), indent=2), encoding="utf-8")  # rebuilds the model for planning

  logger = TensorBoardLogger(save_dir=str(run_dir), name="tensorboard", default_hp_metric=False)
  spt.set(cache_dir=str(stablewm_home() / "spt_cache"), requeue_checkpoint=False)  # as lewm.py: no per-epoch last.ckpt
  callbacks = []
  if cfg.get("checkpoint_every_steps"):
    (run_dir / "checkpoints").mkdir()
    callbacks.append(SaveCheckpointEvery(model, run_dir / "checkpoints", cfg.checkpoint_every_steps))  # checkpoints/step<N>.ckpt + weights_step<N>.pt
  trainer = pl.Trainer(**cfg.trainer, default_root_dir=run_dir, logger=logger, callbacks=callbacks)
  trainer.callbacks = [callback for callback in trainer.callbacks if type(callback).__name__ != "HardwareMonitor"]

  resume = cfg.get("resume_from")  # a full checkpoint: weights, optimizer, schedule and step counter (same schedule_steps as the run it continues)
  spt.Manager(trainer=trainer, module=module, data=data_module, ckpt_path=resume, weights_only=not resume)()

  torch.save(model.state_dict(), run_dir / "weights.pt")
  logger.save()
  print(f"Training complete: {run_dir}", flush=True)  # os._exit skips flushing
  os._exit(0)  # as lewm.py: persistent DataLoader workers would keep the process (and the SLURM job) alive


if __name__ == "__main__":
  main()
