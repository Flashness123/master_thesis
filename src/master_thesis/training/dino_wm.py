"""
Train DINO-WM's world model (models/dino_wm, arXiv:2411.04983) on our ARC data: the pretrained-encoder baseline of paper 1.

Data as run A (training/lewm.py): the same table, episode split (seed), level/success sampler. Windows of DINO-WM's length: num_hist 3 +
num_pred 1 = 4 frames (upstream TrajSlicerDataset; ARC frameskip 1, one frame per move), 32 per step as upstream's batch_size. The
frames are drawn as in run A (training/lewm.py ArcGridToPixels: 224 pixels, nearest, ImageNet-normalised, DINOv2's own pretraining
normalisation; upstream normalises its datasets to [-1, 1]) and given to DINOv2 at 224 pixels (model.encoder_image_size: 16 x 16
patches of exactly 4 x 4 cells; upstream resizes to 196 for its decoder), the actions as run A's 9 numbers (ArcActionEncoding: one-hot over the 7
ARC actions, a click's x and y; upstream z-scores its continuous actions).

Training as upstream train.py: AdamW at 5e-4 with torch's defaults for the predictor and the action encoder (upstream has one AdamW for
each with the same settings, the same updates as one for both), constant learning rate, no gradient clipping, float32 (ours: TF32
matrix products, float32_matmul_precision), encoder frozen, no decoder. Same number of windows as our runs: 120k steps x 32 = our 30k
steps x 128; 480k = our 120k. Checkpoints and resuming as lewm.py.

  python -m master_thesis.training.dino_wm --config-name train/arc_dino_wm data.dataset=syn1000_train
"""

import json
import os
from functools import partial

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf, open_dict

from master_thesis.paths import model_dir, stablewm_home, timestamp
from master_thesis.training.lewm import ArcActionEncoding, ArcGridToPixels, SaveCheckpointEvery, build_dataloaders


def dino_wm_forward(self, batch, stage, cfg):
  """
  The training/validation step.

  GETS:    self  -- the stable-pretraining Module; self.model is the VWorldModel.
           batch -- windows {"grid": [B, 4, 4096] colour indices, "action": [B, 4, 3] (id, x, y; a_t is taken in frame t)}.
           stage -- unused (self.training tells training from validation).
           cfg   -- uses img_size.
  DOES:    frames -> pixels and actions -> 9 numbers as run A (on the GPU), then upstream's loss: frames 0-2 with their actions predict
           the patch tokens of frames 1-3 (teacher forcing, frame-causal), MSE on the visual numbers.
  RETURNS: {"loss": scalar}; logs the loss and relative = loss / copy loss (the error of "the next frame looks like this one"; 0 perfect, 1 no
           better than copying).
  """
  grids = batch["grid"]
  pixels = ArcGridToPixels(cfg.img_size)(grids.flatten(0, 1)).unflatten(0, grids.shape[:2])  # [B, 4, 3, 224, 224]
  actions = ArcActionEncoding()(batch["action"].float())  # [B, 4, 9]; frame 3's action (the boundary at an episode's end included) only reaches the target's action numbers, which the loss leaves out
  _, loss, components = self.model(pixels, actions)
  metrics = {"loss": loss.detach(), "copy_loss": components["z_copy_loss"], "relative": loss.detach() / components["z_copy_loss"].clamp(min=1e-12)}
  if self.training:
    self.log_dict({f"train/{name}": value for name, value in metrics.items()}, on_step=True, on_epoch=False)
  else:
    self.log_dict({f"val/{name}": value for name, value in metrics.items()}, on_step=False, on_epoch=True, batch_size=len(grids))
  return {"loss": loss}


@hydra.main(version_base=None, config_path="../../../configs", config_name=None)
def main(cfg: DictConfig) -> None:
  pl.seed_everything(cfg.seed, workers=True)
  if cfg.data.type != "arc":
    raise ValueError("this port draws ARC colour grids (data.type arc)")
  torch.set_float32_matmul_precision(cfg.float32_matmul_precision)

  window = cfg.model.num_hist + cfg.model.num_pred  # upstream TrajSlicerDataset: num_frames = num_hist + num_pred
  dataset = swm.data.load_dataset(cfg.data.name, transform=None, frameskip=cfg.data.frameskip, num_steps=window, keys_to_load=["grid", "action"])
  print(f"Dataset: {cfg.data.name}\nWindows: {len(dataset)}")
  train_loader, val_loader, _ = build_dataloaders(dataset, cfg)

  model = hydra.utils.instantiate(cfg.model)
  print(f"DINO-WM: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M trained parameters, "
        f"{sum(p.numel() for p in model.encoder.parameters()) / 1e6:.2f}M in the frozen encoder")

  optimizers = {"model_opt": {"modules": "model", "optimizer": partial(torch.optim.AdamW, lr=cfg.optimizer.lr),  # the frozen encoder gets no gradient, so AdamW leaves it alone
                              "scheduler": {"type": "ConstantLR", "factor": 1.0, "total_iters": 0}, "interval": "step"}}  # upstream: no schedule
  module = spt.Module(model=model, forward=partial(dino_wm_forward, cfg=cfg), optim=optimizers)
  data_module = spt.data.DataModule(train=train_loader, val=val_loader)

  run_name = f"{cfg.run_name}_{timestamp()}"
  run_dir = model_dir("dino_wm", run_name)  # models/dino_wm/<run_name>
  run_dir.mkdir(parents=True, exist_ok=False)
  with open_dict(cfg):
    cfg.run_name = run_name
    cfg.window = window  # evaluation/lewm_analysis.load_checkpoint reads it
  OmegaConf.save(cfg, run_dir / "train_config.yaml")
  OmegaConf.save(OmegaConf.create(list(HydraConfig.get().overrides.task)), run_dir / "hydra_overrides.yaml")
  (run_dir / "model_config.json").write_text(json.dumps(OmegaConf.to_container(cfg.model, resolve=True), indent=2), encoding="utf-8")  # rebuilds the model for planning

  logger = TensorBoardLogger(save_dir=str(run_dir), name="tensorboard", default_hp_metric=False)
  spt.set(cache_dir=str(stablewm_home() / "spt_cache"), requeue_checkpoint=False)  # as lewm.py: no per-epoch last.ckpt
  callbacks = []
  if cfg.get("checkpoint_every_steps"):
    (run_dir / "checkpoints").mkdir()
    callbacks.append(SaveCheckpointEvery(model, run_dir / "checkpoints", cfg.checkpoint_every_steps))  # checkpoints/step<N>.ckpt (with the optimizer state) + weights_step<N>.pt
  trainer = pl.Trainer(**cfg.trainer, default_root_dir=run_dir, logger=logger, callbacks=callbacks)
  trainer.callbacks = [callback for callback in trainer.callbacks if type(callback).__name__ != "HardwareMonitor"]

  resume = cfg.get("resume_from")  # a full checkpoint: weights, optimizer and step counter
  spt.Manager(trainer=trainer, module=module, data=data_module, ckpt_path=resume, weights_only=not resume)()

  torch.save(model.state_dict(), run_dir / "weights.pt")
  logger.save()
  print(f"Training complete: {run_dir}", flush=True)  # os._exit skips flushing
  os._exit(0)  # as lewm.py: persistent DataLoader workers would keep the process (and the SLURM job) alive


if __name__ == "__main__":
  main()
