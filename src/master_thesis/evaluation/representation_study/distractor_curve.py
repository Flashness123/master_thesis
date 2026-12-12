"""
Distractor curve: does training with TV noise on the screen border let the patch tokens forget the noise, while the game's objects stay?

The run (training/lewm.py with distractor=tv) saw new random colours on the border pixels that never change in ls20 in every training frame
(distractors.border_mask: the left column of places above the key box; nothing of the game is ever there). For step 0 (the untrained ViT), every
saved checkpoint and the final weights, on frames with TV noise:
  moved     the same held-out state with two different noise draws: their distance in units of one real move (measured on clean frames), for
            the CLS, the grid's border places and its other places (noise leaking through attention moves the other places)
  readable  the noise colours read back by a linear probe, fitted on training levels and scored on held-out levels: from the border places'
            tokens and from the CLS; accuracy on the noisy pixels (chance 1/16 = 0.06)
  objects   the object map decoded from the grid (as object_map.py), IoU per object class: the control, what the game needs should stay
Forgetting = moved and readable fall over training while the objects stay.

Run:   python -m master_thesis.evaluation.representation_study.distractor_curve <run folder in models/lewm>   (about 2 minutes per checkpoint on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/distractor_curve_<run>.json, and the table printed.
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np

from master_thesis.evaluation.lewm_analysis import ENERGY_BAR, load_checkpoint
from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import CLASSES, GAME
from master_thesis.evaluation.representation_study.distractors import Distractor, border_mask
from master_thesis.evaluation.representation_study.object_map import OBJECTS, iou, with_energy
from master_thesis.evaluation.representation_study.probes import LinearProbe
from master_thesis.paths import evaluation_dir, model_dir


def main() -> None:
  parser = argparse.ArgumentParser(description="Distractor curve (module docstring)")
  parser.add_argument("run", help="the run's folder in models/lewm")
  parser.add_argument("--device", default=None)
  cli = parser.parse_args()
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  base = np.load(out_dir / "base.npz")
  frames, held = base["state_frame"], base["state_held_out"].astype(bool)
  step0 = (~base["state_branch"].astype(bool)) & (base["state_step"] == 0)
  bar = np.zeros((64, 64), bool)
  bar[ENERGY_BAR] = True
  maps = with_energy(base["state_map"], frames, int(np.bincount(frames[step0][:, bar.reshape(-1)].reshape(-1)).argmax()))
  mask = border_mask(frames)
  mask_places = rep.place_classes(mask[None].astype(np.uint8))[0].astype(bool)  # per place which of its 64 pixels are noise  [64, 64]
  border_places = np.flatnonzero(mask_places.any(axis=1))
  other_places = np.setdiff1d(np.arange(64), border_places)
  rng = np.random.default_rng(0)
  train = np.sort(rng.choice(np.flatnonzero(~held), size=2000, replace=False))
  test = np.sort(rng.choice(np.flatnonzero(held), size=400, replace=False))
  episode, step, branch = base["state_episode"], base["state_step"], base["state_branch"].astype(bool)
  moves = np.array([i for i in np.flatnonzero(held & ~branch) if i + 1 < len(frames) and episode[i + 1] == episode[i] and step[i + 1] == step[i] + 1])

  def noisy(index, seed):
    """the frames with TV noise, new colours in every frame"""
    distractor = Distractor("tv", mask, seed)
    return np.stack([distractor.add(f) for f in frames[index]])

  train_noisy, test_a, test_b = noisy(train, 1), noisy(test, 2), noisy(test, 3)
  noise_train = rep.place_classes(train_noisy)[:, border_places]  # what the probes learn to read: the border places' pixel colours  [N, places, 64]
  noise_test = rep.place_classes(test_a)[:, border_places]
  dev = cli.device or rep.device()
  grid_distance = lambda a, b, places: ((a[:, places].astype(np.float32) - b[:, places].astype(np.float32)) ** 2).sum(axis=(1, 2))

  def measure(model, info):
    encode = lambda f: rep.encode(model, info["img_size"], f, dev)
    cls_m0, grid_m0 = encode(frames[moves])
    cls_m1, grid_m1 = encode(frames[moves + 1])
    one_cls, one_grid = np.median(((cls_m0 - cls_m1) ** 2).sum(1)), np.median(grid_distance(grid_m0, grid_m1, np.arange(64)))
    (cls_a, grid_a), (cls_b, grid_b) = encode(test_a), encode(test_b)
    cls_train, grid_train = encode(train_noisy)
    row = {"moved_cls": float(np.median(((cls_a - cls_b) ** 2).sum(1)) / one_cls),
           "moved_grid_border": float(np.median(grid_distance(grid_a, grid_b, border_places)) / one_grid),
           "moved_grid_other": float(np.median(grid_distance(grid_a, grid_b, other_places)) / one_grid)}
    on_noise = mask_places[border_places]  # [places, 64]
    predicted = LinearProbe().fit(grid_train[:, border_places], noise_train, 16, dev).predict(grid_a[:, border_places])
    row["readable_grid"] = float((predicted == noise_test)[:, on_noise].mean())
    predicted = LinearProbe().fit(cls_train[:, None], train_noisy[:, mask][:, None], 16, dev).predict(cls_a[:, None])[:, 0]
    row["readable_cls"] = float((predicted == test_a[:, mask]).mean())
    probe = LinearProbe().fit(grid_train, rep.place_classes(maps[train]), len(CLASSES), dev)
    decoded = probe.predict(grid_a).reshape(len(test), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(len(test), 4096)
    row["iou"] = iou(decoded, maps[test])
    row["objects_mean_iou"] = float(np.mean([v for v in row["iou"].values() if v is not None]))
    return row

  run_dir = model_dir("lewm", cli.run)
  points = [("0", None)] + sorted(((m.group(1), path) for path in (run_dir / "checkpoints").glob("weights_step*.pt") if (m := re.search(r"step(\d+)", path.name))), key=lambda p: int(p[0]))
  if (run_dir / "weights.pt").exists():
    points.append(("final", run_dir / "weights.pt"))
  results = {"run": cli.run, "noise_pixels": int(mask.sum()), "border_places": border_places.tolist(), "curve": {}}
  for label, path in points:
    model, info = rep.load("untrained", dev) if path is None else load_checkpoint(str(path), dev)
    results["curve"][label] = measure(model, info)
    (out_dir / f"distractor_curve_{cli.run}.json").write_text(json.dumps(results, indent=1))
    print(f"[{time.time() - started:4.0f} s] step {label} done", flush=True)

  columns = ("moved_cls", "moved_grid_border", "moved_grid_other", "readable_grid", "readable_cls", "objects_mean_iou")
  print(f"\nDistractor curve of {cli.run} (held-out levels, frames with TV noise; readable: chance 0.06; step 0 = untrained ViT)")
  print(f"{'step':>7s} " + " ".join(f"{c:>18s}" for c in columns) + "  " + " ".join(f"{o[:7]:>7s}" for o in OBJECTS))
  for label, row in results["curve"].items():
    print(f"{label:>7s} " + " ".join(f"{row[c]:18.3f}" for c in columns) + "  " + " ".join(f"{row['iou'][o]:7.2f}" if row["iou"][o] is not None else f"{'-':>7s}" for o in OBJECTS))


if __name__ == "__main__":
  main()
