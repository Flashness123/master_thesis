"""
Fairness check for the CLS: are the CLS's poor object maps and pictures the CLS's fault, or the linear decoder's?

A nonlinear decoder replaces the linear one: a small convolutional network that turns the 192 CLS numbers into an 8 x 8 map and upsamples it
three times to the 64 x 64 frame. It has far more capacity than needed to draw a frame, if the information is in the latent.
  numbers   the object map decoded from the CLS (12 classes per pixel), fitted on training levels, IoU per object class on held-out levels,
            for LeWM, S+D+T, G-scratch and the untrained ViT; compare object_map.py's linear values (goal, refill, changers at most 0.02)
  pictures  the gallery's moments (imagination_gallery.py) redrawn for LeWM and S+D+T with the nonlinear decoder (pixel colours): the frame at
            t from the real latent and the 5 imagined steps of the latent predictor, next to the real frames
If the nonlinear decoder still cannot draw refills, goals and changers from the CLS, the CLS does not hold them, and the gallery is fair.

Run:   python -m master_thesis.evaluation.representation_study.cls_decoder        (about an hour on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/cls_decoder.json, gallery/cls_nonlinear_moment*.png
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from master_thesis.evaluation.lewm_analysis import ENERGY_BAR
from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import CLASSES, GAME
from master_thesis.evaluation.representation_study.imagination_gallery import choose_moments, sheet
from master_thesis.evaluation.representation_study.object_map import OBJECTS, iou, with_energy
from master_thesis.paths import evaluation_dir


class ConvDecoder(nn.Module):
  """192 numbers -> scores for C classes at every one of the 64 x 64 pixels: linear to an 8 x 8 x 128 map, then three upsampling steps"""

  def __init__(self, classes: int, latent: int = 192):
    super().__init__()
    self.start = nn.Linear(latent, 128 * 8 * 8)
    self.up = nn.Sequential(nn.GELU(), nn.ConvTranspose2d(128, 96, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(96, 64, 4, 2, 1), nn.GELU(),
                            nn.ConvTranspose2d(64, 48, 4, 2, 1), nn.GELU(), nn.Conv2d(48, classes, 3, padding=1))

  def forward(self, z):
    return self.up(self.start(z).reshape(-1, 128, 8, 8))  # [B, C, 64, 64]


def fit(latents, targets, classes: int, dev: str, epochs: int = 25, batch: int = 128, seed: int = 0):
  """GETS: latents [N, 192], targets [N, 4096] class per pixel. DOES: standardises the latents, fits the decoder by AdamW on the cross-entropy.
  RETURNS: predict(latents) -> [N, 4096] most likely class per pixel."""
  torch.manual_seed(seed)
  mean, std = latents.mean(0), latents.std(0) + 1e-4
  decoder = ConvDecoder(classes).to(dev)
  optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-3, weight_decay=1e-4)
  x_all = torch.as_tensor((latents - mean) / std, dtype=torch.float32, device=dev)
  y_all = torch.as_tensor(np.asarray(targets).reshape(-1, 64, 64), dtype=torch.long, device=dev)
  generator = np.random.default_rng(seed)
  steps = epochs * (len(latents) // batch)
  schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=steps)
  for _ in range(epochs):
    for chosen in np.array_split(generator.permutation(len(latents)), len(latents) // batch):
      loss = nn.functional.cross_entropy(decoder(x_all[chosen]), y_all[chosen])
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      optimizer.step()
      schedule.step()
  decoder.eval()

  @torch.no_grad()
  def predict(z):
    x = torch.as_tensor((np.asarray(z) - mean) / std, dtype=torch.float32, device=dev)
    return np.concatenate([decoder(x[i:i + 256]).argmax(1).reshape(-1, 4096).cpu().numpy().astype(np.uint8) for i in range(0, len(x), 256)])
  return predict


def main() -> None:
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  base = np.load(out_dir / "base.npz")
  frames, held = base["state_frame"], base["state_held_out"].astype(bool)
  step0 = (~base["state_branch"].astype(bool)) & (base["state_step"] == 0)
  bar = np.zeros((64, 64), bool)
  bar[ENERGY_BAR] = True
  maps = with_energy(base["state_map"], frames, int(np.bincount(frames[step0][:, bar.reshape(-1)].reshape(-1)).argmax()))
  train, test = np.flatnonzero(~held), np.flatnonzero(held)  # all training-level states: the decoder has many parameters
  moments = choose_moments(base)
  index = np.array([i for i, _ in moments])
  actions = np.stack([base["state_action"][index + k] for k in range(5)], axis=1)
  dev, results, pictures = rep.device(), {"nonlinear": {}, "n_train": len(train), "n_test": len(test)}, {}
  for name in ("lewm", "sdt", "gscratch", "untrained"):
    model, info = rep.load(name, dev)
    cls_train = rep.encode(model, info["img_size"], frames[train], dev)[0]
    cls_test = rep.encode(model, info["img_size"], frames[test], dev)[0]
    object_decoder = fit(cls_train, maps[train], len(CLASSES), dev)
    results["nonlinear"][name] = iou(object_decoder(cls_test), maps[test])
    print(f"[{time.time() - started:4.0f} s] {name}: object map from the CLS, nonlinear: " + ", ".join(f"{k} {v:.2f}" for k, v in results["nonlinear"][name].items() if v is not None), flush=True)
    if name in ("lewm", "sdt"):  # pictures: pixel colours, the frame at t and the latent predictor's 5 imagined steps
      from master_thesis.training.lewm import ArcActionEncoding

      colour_decoder = fit(cls_train, frames[train], 16, dev)
      cls_now = rep.encode(model, info["img_size"], frames[index], dev)[0]
      ids = torch.as_tensor(actions, dtype=torch.float32)
      moves = model.action_encoder(ArcActionEncoding()(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(dev))
      with torch.no_grad():
        predicted = model.predict_rollout(torch.as_tensor(cls_now, device=dev)[:, None], moves, info["history_size"]).float().cpu().numpy()  # [M, 5, 192]
      pictures[name] = np.stack([colour_decoder(cls_now)] + [colour_decoder(predicted[:, k]) for k in range(5)], axis=1)  # [M, 6, 4096]
  (out_dir / "cls_decoder.json").write_text(json.dumps(results, indent=1))
  for m, (i, what) in enumerate(moments):
    rows = [("real", [frames[i + k] for k in range(6)]), ("S+D+T (CLS, nonlinear)", list(pictures["sdt"][m])), ("LeWM (CLS, nonlinear)", list(pictures["lewm"][m]))]
    sheet(rows, f"nonlinear CLS decoder: held-out level {base['state_level'][i]}, {what} within 5 moves").save(out_dir / "gallery" / f"cls_nonlinear_moment{m + 1}_{what.replace(' ', '_')}.png")
  print(f"\nObject map from the CLS with the nonlinear decoder, IoU on held-out levels ({len(train)} training-level states)")
  print(f"{'model':10s} " + " ".join(f"{o[:9]:>9s}" for o in OBJECTS))
  for name, row in results["nonlinear"].items():
    print(f"{name:10s} " + " ".join(f"{row[o]:9.2f}" if row[o] is not None else f"{'-':>9s}" for o in OBJECTS))


if __name__ == "__main__":
  main()
