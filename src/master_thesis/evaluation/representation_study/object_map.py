"""
Experiment 1: the object map decoded from real and from imagined grids.

Question: which objects can be read from each representation (player, goal, the key look the goal asks for, refills, rotators, colour
changers, the key box, the energy left), and does the world model keep them when it imagines moves ahead?

How:
  1. Encode 6,000 states of the training levels and every held-out state with each model, as CLS latent and as layer-6 grid
     (representations.py), plus the untrained ViT and raw pixels.
  2. Fit a linear decoder from each view to the object map on the training levels (probes.LinearProbe; for the grid one shared decoder per
     place reads the classes of the place's 8 x 8 pixels).
  3. Real frames of the held-out levels: per object class the IoU of decoded and true map (intersection over union of their pixels).
  4. Imagined frames: from every held-out solution state with 5 more moves, each grid model imagines those 5 moves; the decoder fitted on real
     grids reads the imagined ones. Scored on the pixels whose class really changed between the start and step k (the player moved, a refill
     was taken, energy was used): copying the start ("nothing changes") gets none of them right.
The energy bar's filled pixels are class energy_bar, its empty ones hud, so the decoded map shows how much energy is left.

Run:   python -m master_thesis.evaluation.representation_study.object_map        (about 10 minutes on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/object_map.json, and the tables printed.
"""

from __future__ import annotations

import json
import time

import numpy as np

from master_thesis.evaluation.lewm_analysis import ENERGY_BAR
from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import CLASSES, GAME
from master_thesis.evaluation.representation_study.probes import LinearProbe
from master_thesis.paths import evaluation_dir

OBJECTS = ("player", "goal", "goal_symbol", "refill", "rotator", "colour_changer", "key", "energy_bar")  # the classes a planner needs; floor and wall dominate the pixels
CHANGES = ("player", "refill", "energy")


def with_energy(maps, frames, filled: int):
  """the object maps with the energy bar split: its pixels in the bar's filled colour stay energy_bar, the empty ones become hud"""
  out, bar = np.array(maps), np.zeros((64, 64), bool)
  bar[ENERGY_BAR] = True
  bar = bar.reshape(-1)
  out[:, bar] = np.where(np.asarray(frames)[:, bar] == filled, CLASSES.index("energy_bar"), CLASSES.index("hud"))
  return out


def iou(predicted, true):
  """per class of OBJECTS: pixels both call that class / pixels either calls that class (None when neither has it)"""
  out = {}
  for name in OBJECTS:
    c = CLASSES.index(name)
    union = ((predicted == c) | (true == c)).sum()
    out[name] = float(((predicted == c) & (true == c)).sum() / union) if union else None
  return out


def change_accuracy(predicted, start, true):
  """on the pixels whose class changed from start to true: the share the prediction gets right, per kind of change (CHANGES) and overall"""
  changed = start != true
  bar = np.zeros((64, 64), bool)
  bar[ENERGY_BAR] = True
  bar = np.broadcast_to(bar.reshape(-1), true.shape)
  kinds = {"player": changed & ((start == CLASSES.index("player")) | (true == CLASSES.index("player"))),
           "refill": changed & (start == CLASSES.index("refill")),
           "energy": changed & bar, "all": changed}
  return {name: float((predicted[mask] == true[mask]).mean()) if mask.any() else None for name, mask in kinds.items()}


def main() -> None:
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  data = np.load(out_dir / "base.npz")
  frames, held = data["state_frame"], data["state_held_out"].astype(bool)
  step0 = (~data["state_branch"].astype(bool)) & (data["state_step"] == 0)
  bar = np.zeros((64, 64), bool)
  bar[ENERGY_BAR] = True
  filled = int(np.bincount(frames[step0][:, bar.reshape(-1)].reshape(-1)).argmax())  # the bar's colour at a level start (full energy)
  maps = with_energy(data["state_map"], frames, filled)
  rng = np.random.default_rng(0)
  train = np.sort(rng.choice(np.flatnonzero(~held), size=6000, replace=False))
  test = np.flatnonzero(held)
  # starts of the imagination: held-out solution states with 5 more solution states in the same episode
  episode, step, branch = data["state_episode"], data["state_step"], data["state_branch"].astype(bool)
  starts = np.array([i for i in test if not branch[i] and i + 5 < len(frames) and episode[i + 5] == episode[i] and step[i + 5] == step[i] + 5])
  actions = np.stack([data["state_action"][starts + k] for k in range(5)], axis=1)  # the solution's moves from each start  [S, 5]
  dev, results = rep.device(), {"real": {}, "imagined": {}, "n_train": len(train), "n_test": len(test), "n_starts": len(starts)}
  true_test = maps[test]

  def score(name, view, x_train, x_test, places):
    target = rep.place_classes(maps[train]) if places else maps[train][:, None, :]
    probe = LinearProbe().fit(x_train, target, len(CLASSES), dev)
    predicted = probe.predict(x_test)
    predicted = predicted.reshape(len(x_test), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(len(x_test), 4096) if places else predicted[:, 0]  # places back to the 64 x 64 frame
    results["real"][f"{name}/{view}"] = iou(predicted, true_test)
    return probe

  score("pixels", "grid", rep.pixel_places(frames[train]), rep.pixel_places(frames[test]), True)
  print(f"[{time.time() - started:4.0f} s] pixels done", flush=True)
  for name in ("lewm", "sdt", "gscratch", "heads", "gridonly", "untrained"):
    model, info = rep.load(name, dev)
    cls_train, grid_train = rep.encode(model, info["img_size"], frames[train], dev)
    cls_test, grid_test = rep.encode(model, info["img_size"], frames[test], dev)
    score(name, "cls", cls_train[:, None, :], cls_test[:, None, :], False)
    probe = score(name, "grid", grid_train, grid_test, True)
    if getattr(model, "grid_predictor", None) is not None and name != "untrained":
      start_grids = grid_test[np.searchsorted(test, starts)]
      imagined = rep.imagine(model, start_grids, actions, dev)  # [S, 5, 64, 768]
      start_map = maps[starts]
      start_decoded = probe.predict(start_grids)
      for k in range(5):
        decoded = probe.predict(imagined[:, k]).reshape(len(starts), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(len(starts), 4096)
        copy = start_decoded.reshape(len(starts), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(len(starts), 4096)
        true = maps[starts + k + 1]
        results["imagined"][f"{name}/k{k + 1}"] = {"changed": change_accuracy(decoded, start_map, true), "copy": change_accuracy(copy, start_map, true), "iou": iou(decoded, true)}
    del cls_train, grid_train, cls_test, grid_test
    print(f"[{time.time() - started:4.0f} s] {name} done", flush=True)

  (out_dir / "object_map.json").write_text(json.dumps(results, indent=1))
  show = lambda v: "  -  " if v is None else f"{v:5.2f}"
  print(f"\nReal held-out frames: IoU of the decoded object map per class ({len(train)} training-level states, {len(test)} held-out states)")
  print(f"{'representation':18s} " + " ".join(f"{name[:9]:>9s}" for name in OBJECTS))
  for key, row in results["real"].items():
    print(f"{key:18s} " + " ".join(f"{show(row[name]):>9s}" for name in OBJECTS))
  print(f"\nImagined grids ({len(starts)} held-out starts): share of the pixels that changed since the start decoded right (copying the start: 0)")
  print(f"{'model/step':18s} " + " ".join(f"{name:>9s}" for name in CHANGES + ("all",)) + "   | IoU refill  IoU player")
  for key, row in results["imagined"].items():
    print(f"{key:18s} " + " ".join(f"{show(row['changed'][name]):>9s}" for name in CHANGES + ("all",)) + f"   |  {show(row['iou']['refill'])}      {show(row['iou']['player'])}")


if __name__ == "__main__":
  main()
