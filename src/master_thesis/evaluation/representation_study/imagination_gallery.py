"""
Imagination gallery: what each model imagines, decoded back into frames, next to what really happens.

How:
  1. For every model a linear decoder learns to turn its representation back into the frame's pixel colours (16 per pixel), fitted on real
     frames of the training levels only: from the layer-6 grid (one decoder shared by the 64 places, as probes.LinearProbe), and for the
     models without a grid predictor (LeWM, S+D+T) from the CLS latent.
  2. On held-out solution states before an event (a refill taken, the key changed by a rotator or colour changer within 5 moves, or only
     walking), each model imagines the solution's next 5 moves: the grid models with their grid predictor, LeWM and S+D+T with their latent
     predictor. The decoder renders every imagined step.
  3. One image per moment: the real frames t .. t+5 on top, below each model's decoded frame at t (from the real frame: what its
     representation keeps) and its decoded imagination for t+1 .. t+5 (what its world model predicts). A second image shows one moment for
     G-scratch at 10k, 20k and 30k training steps and patches + heads at 30k.
The decoder is linear on purpose: what it cannot draw is not in the representation in a readable form.

Run:   python -m master_thesis.evaluation.representation_study.imagination_gallery        (about 15 minutes on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/gallery/*.png
"""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from master_thesis.environments.arc_games.levelgen import PALETTE
from master_thesis.evaluation.lewm_analysis import load_checkpoint
from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import GAME
from master_thesis.evaluation.representation_study.probes import LinearProbe
from master_thesis.paths import evaluation_dir, model_dir

SCALE, MARGIN, GAP = 4, 150, 6
MODELS = [("G-scratch", "gscratch", None), ("Patches + heads", "heads", None), ("Grid-only", "gridonly", None), ("S+D+T (CLS)", "sdt", None), ("LeWM (CLS)", "lewm", None)]
TRAINING = [("G-scratch 10k", "gscratch", 10000), ("G-scratch 20k", "gscratch", 20000), ("G-scratch 30k", "gscratch", None), ("Heads 30k", "heads", None)]


def to_image(frame):
  """a frame [4096] of colour indices -> an RGB image, SCALE x larger"""
  rgb = np.array([PALETTE[int(v)] for v in np.asarray(frame).reshape(-1)], np.uint8).reshape(64, 64, 3)
  return Image.fromarray(rgb).resize((64 * SCALE, 64 * SCALE), Image.NEAREST)


def from_places(places):
  """per place its 64 pixel colours [N, 64, 64] -> frames [N, 4096] (inverse of representations.place_classes)"""
  return np.asarray(places).reshape(-1, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 4096)


def sheet(rows, title):
  """rows: [(label, [frame or None] * 6)] -> one image with a label column and the column heads t, t+1, ..., t+5"""
  size = 64 * SCALE
  image = Image.new("RGB", (MARGIN + 6 * (size + GAP), 40 + len(rows) * (size + GAP)), (255, 255, 255))
  draw = ImageDraw.Draw(image)
  draw.text((8, 8), title, fill=(0, 0, 0))
  for column in range(6):
    draw.text((MARGIN + column * (size + GAP) + size // 2 - 10, 24), "t" if column == 0 else f"t+{column}", fill=(0, 0, 0))
  for row, (label, frames) in enumerate(rows):
    top = 40 + row * (size + GAP)
    draw.text((8, top + size // 2), label, fill=(0, 0, 0))
    for column, frame in enumerate(frames):
      if frame is not None:
        image.paste(to_image(frame), (MARGIN + column * (size + GAP), top))
  return image


def choose_moments(base):
  """held-out solution states with 5 more moves, before an event: 2 with a refill taken, 2 with a key change, 1 only walking, each from another level
  -> [(state index, kind)]"""
  frames, held = base["state_frame"], base["state_held_out"].astype(bool)
  episode, step, branch = base["state_episode"], base["state_step"], base["state_branch"].astype(bool)
  fact = lambda name: base[f"state_fact_{name}"]
  starts = [i for i in np.flatnonzero(held & ~branch) if i + 5 < len(frames) and episode[i + 5] == episode[i] and step[i + 5] == step[i] + 5]
  key = lambda i: (fact("key_shape")[i], fact("key_color")[i], fact("key_rotation")[i])
  kind = lambda i: "refill" if fact("refills_left")[i + 5] < fact("refills_left")[i] else "key change" if key(i + 5) != key(i) else "walking"
  moments, used_levels = [], set()
  for wanted, count in (("refill", 2), ("key change", 2), ("walking", 1)):
    for i in starts:
      if kind(i) == wanted and base["state_level"][i] not in used_levels and sum(m[1] == wanted for m in moments) < count:
        moments.append((i, wanted))
        used_levels.add(base["state_level"][i])
  return moments


def main() -> None:
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  gallery = out_dir / "gallery"
  gallery.mkdir(exist_ok=True)
  base = np.load(out_dir / "base.npz")
  frames, held = base["state_frame"], base["state_held_out"].astype(bool)
  step = base["state_step"]
  moments = choose_moments(base)
  index = np.array([i for i, _ in moments])
  actions = np.stack([base["state_action"][index + k] for k in range(5)], axis=1)  # the solution's moves from each moment  [M, 5]
  rng = np.random.default_rng(0)
  train = np.sort(rng.choice(np.flatnonzero(~held), size=4000, replace=False))
  colours = rep.place_classes(frames[train])  # per place its 64 pixel colours: what the decoders learn to draw  [N, 64, 64]
  dev = rep.device()

  def imagine(name, step_number):
    """per moment the decoded frame at t and the decoded imagination for t+1 .. t+5 -> [M, 6, 4096]"""
    weights = model_dir("lewm", rep.RUNS[name]) / ("weights.pt" if step_number is None else f"checkpoints/weights_step{step_number}.pt")
    model, info = load_checkpoint(str(weights), dev)
    cls_train, grid_train = rep.encode(model, info["img_size"], frames[train], dev)
    cls_now, grid_now = rep.encode(model, info["img_size"], frames[index], dev)
    if getattr(model, "grid_predictor", None) is not None:
      decoder = LinearProbe().fit(grid_train, colours, 16, dev)
      imagined = rep.imagine(model, grid_now, actions, dev)  # [M, 5, 64, 768]
      decoded = [from_places(decoder.predict(grid_now))] + [from_places(decoder.predict(imagined[:, k])) for k in range(5)]
    else:  # LeWM, S+D+T: the CLS latent and the latent predictor
      from master_thesis.training.lewm import ArcActionEncoding

      decoder = LinearProbe().fit(cls_train[:, None], frames[train][:, None, :], 16, dev)
      ids = torch.as_tensor(actions, dtype=torch.float32)
      moves = model.action_encoder(ArcActionEncoding()(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(dev))
      with torch.no_grad():
        predicted = model.predict_rollout(torch.as_tensor(cls_now, device=dev)[:, None], moves, info["history_size"]).float().cpu().numpy()  # [M, 5, 192]
      decoded = [decoder.predict(cls_now[:, None])[:, 0]] + [decoder.predict(predicted[:, k][:, None])[:, 0] for k in range(5)]
    print(f"[{time.time() - started:4.0f} s] {name} {step_number or 'final'} done", flush=True)
    return np.stack(decoded, axis=1)

  results = {label: imagine(name, step_number) for label, name, step_number in MODELS}
  for m, (i, what) in enumerate(moments):
    rows = [("real", [frames[i + k] for k in range(6)])] + [(label, list(results[label][m])) for label, _, _ in MODELS]
    sheet(rows, f"held-out level {base['state_level'][i]}, solution step {step[i]}: {what} within 5 moves; rows below: decoded at t, then imagined").save(gallery / f"moment{m + 1}_{what.replace(' ', '_')}.png")
  over_training = {label: imagine(name, step_number) for label, name, step_number in TRAINING}
  for m, (i, what) in enumerate(moments[:2]):
    rows = [("real", [frames[i + k] for k in range(6)])] + [(label, list(over_training[label][m])) for label, _, _ in TRAINING]
    sheet(rows, f"over training: held-out level {base['state_level'][i]}, {what} within 5 moves").save(gallery / f"training_moment{m + 1}_{what.replace(' ', '_')}.png")
  print(f"saved {len(moments) + 2} images in {gallery}")


if __name__ == "__main__":
  main()
