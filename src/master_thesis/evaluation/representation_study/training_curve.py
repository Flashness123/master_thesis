"""
Training curve: does training keep the important facts in the patch tokens, and let unimportant information fade?

The untrained ViT already holds the game's details in its layer-6 tokens (object_map.py), so the question is what training does with them. Every
measurement below is taken at several points of each model's training: step 0 (the untrained ViT, the same architecture with random weights),
the saved checkpoints, and the final weights.
  important    objects readable from the grid (IoU of the decoded object map, as object_map.py: player, goal, refill, changers, key box, energy);
               the key's shape and rotation read from the key-box places (balanced accuracy)
  unimportant  walls in cells the player can never reach (no reachable neighbour): how well the grid still tells wall from floor there,
               against the same for cells next to where the player can go (balanced accuracy of the object-map decoder); and how far a
               hidden-wall edit moves the CLS and the grid, in units of one real move (relevance.py)
  comparison   how far a refill-removed and a key-turned edit move the CLS and the grid (relevant: should stay)
In ls20 hidden walls are the only unimportant thing that varies; the clean test of fading is the HPC distractor run with checkpoints.

Run:   python -m master_thesis.evaluation.representation_study.training_curve [--device cpu]   (about 30 minutes on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/training_curve.json, and the table printed.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import CLASSES, EDITS, GAME
from master_thesis.evaluation.representation_study.object_map import OBJECTS, iou, with_energy
from master_thesis.evaluation.representation_study.probes import LinearProbe
from master_thesis.evaluation.lewm_analysis import ENERGY_BAR, load_checkpoint
from master_thesis.paths import evaluation_dir, model_dir

CHECKPOINTS = {"lewm": (10000, 20000, 40000, 80000, None), "sdt": (10000, 20000, 40000, 80000, None), "gscratch": (10000, 20000, None), "heads": (10000, 20000, None)}  # None = the final weights
FINAL_STEP = {"lewm": 120000, "sdt": 120000, "gscratch": 30000, "heads": 30000}


def hidden_and_open_cells(maps, player_x, player_y):
  """
  GETS: object maps [N, 4096] and the player's cell per state.
  RETURNS: two pixel masks [N, 4096]: pixels of cells with no reachable neighbour (hidden), and pixels of cells reachable or next to a reachable one (open);
           a cell is wall when most of its 5 x 5 pixels are wall in the object map.
  """
  wall = CLASSES.index("wall")
  hidden, open_ = np.zeros((len(maps), 64, 64), bool), np.zeros((len(maps), 64, 64), bool)
  for i, m in enumerate(np.asarray(maps).reshape(-1, 64, 64)):
    cells = m[:60, 4:64].reshape(12, 5, 12, 5).transpose(0, 2, 1, 3).reshape(12, 12, 25)  # [row, column, pixels of the cell]
    walls = (cells == wall).mean(axis=2) > 0.5
    start = (int(player_y[i]), int(player_x[i]))
    reachable, todo = {start}, [start]
    while todo:
      r, c = todo.pop()
      for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nxt = (r + dr, c + dc)
        if 0 <= nxt[0] < 12 and 0 <= nxt[1] < 12 and not walls[nxt] and nxt not in reachable:
          reachable.add(nxt)
          todo.append(nxt)
    for r in range(12):
      for c in range(12):
        near = any((r + dr, c + dc) in reachable for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))
        (open_ if near else hidden)[i, 5 * r:5 * r + 5, 4 + 5 * c:4 + 5 * c + 5] = True
  return hidden.reshape(len(maps), -1), open_.reshape(len(maps), -1)


def wall_floor_accuracy(predicted, true, mask):
  """balanced accuracy of wall vs floor on the masked pixels that truly are wall or floor"""
  wall, floor = CLASSES.index("wall"), CLASSES.index("floor")
  scores = [(predicted[mask & (true == c)] == c).mean() for c in (wall, floor) if (mask & (true == c)).any()]
  return float(np.mean(scores)) if scores else None


def main() -> None:
  parser = argparse.ArgumentParser(description="Training curve (module docstring)")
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
  rng = np.random.default_rng(0)
  train, test = np.sort(rng.choice(np.flatnonzero(~held), size=3000, replace=False)), np.flatnonzero(held)
  hidden, open_ = hidden_and_open_cells(maps[test], base["state_fact_player_x"][test], base["state_fact_player_y"][test])
  key_places = np.flatnonzero((rep.place_classes(maps) == CLASSES.index("key")).any(axis=2).mean(axis=0) > 0.5)
  kinds, edit_state = base["edit_kind"], base["edit_state"]
  chosen_edits = {kind: np.flatnonzero(kinds == EDITS.index(kind)) for kind in ("hidden_wall", "refill_removed", "key_turned")}
  episode, step, branch = base["state_episode"], base["state_step"], base["state_branch"].astype(bool)
  moves = np.array([i for i in test if not branch[i] and i + 1 < len(frames) and episode[i + 1] == episode[i] and step[i + 1] == step[i] + 1])
  dev = cli.device or rep.device()
  results = {"n_hidden_pixels": int(hidden.sum()), "curves": {}}

  def measure(model, info):
    encode = lambda f: rep.encode(model, info["img_size"], f, dev)
    cls_train, grid_train = encode(frames[train])
    cls_test, grid_test = encode(frames[test])
    probe = LinearProbe().fit(grid_train, rep.place_classes(maps[train]), len(CLASSES), dev)
    decoded = probe.predict(grid_test).reshape(len(test), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(len(test), 4096)
    objects = iou(decoded, maps[test])
    row = {"objects_mean_iou": float(np.mean([v for v in objects.values() if v is not None])), "iou": objects,
           "hidden_walls": wall_floor_accuracy(decoded, maps[test], hidden), "open_walls": wall_floor_accuracy(decoded, maps[test], open_)}
    for fact in ("key_shape", "key_rotation"):  # the key's look from the key-box places
      y = base[f"state_fact_{fact}"]
      x_train, x_test = grid_train[:, key_places].reshape(len(train), -1).astype(np.float32), grid_test[:, key_places].reshape(len(test), -1).astype(np.float32)
      predicted = LinearProbe().fit(x_train[:, None], y[train][:, None, None], int(y.max()) + 1, dev, epochs=20, weight_decay=1e-3).predict(x_test[:, None])[:, 0, 0]
      row[fact] = float(np.mean([(predicted[y[test] == c] == c).mean() for c in np.unique(y[test])]))
    cls_a, grid_a = encode(frames[moves])
    cls_b, grid_b = encode(frames[moves + 1])
    grid_distance = lambda a, b: ((a.astype(np.float32) - b.astype(np.float32)) ** 2).sum(axis=(1, 2))
    one_cls, one_grid = np.median(((cls_a - cls_b) ** 2).sum(1)), np.median(grid_distance(grid_a, grid_b))
    for kind, index in chosen_edits.items():
      (c0, g0), (c1, g1) = encode(frames[edit_state[index]]), encode(base["edit_frame"][index])
      row[f"{kind}_cls_moves"] = float(np.median(((c0 - c1) ** 2).sum(1)) / one_cls)
      row[f"{kind}_grid_moves"] = float(np.median(grid_distance(g0, g1)) / one_grid)
    return row

  model, info = rep.load("untrained", dev)
  untrained = measure(model, info)
  print(f"[{time.time() - started:4.0f} s] step 0 (untrained) done", flush=True)
  for name, steps in CHECKPOINTS.items():
    curve = {"0": untrained}
    for step_number in steps:
      weights = model_dir("lewm", rep.RUNS[name]) / ("weights.pt" if step_number is None else f"checkpoints/weights_step{step_number}.pt")
      model, info = load_checkpoint(str(weights), dev)
      curve[str(step_number or FINAL_STEP[name])] = measure(model, info)
      print(f"[{time.time() - started:4.0f} s] {name} step {step_number or FINAL_STEP[name]} done", flush=True)
    results["curves"][name] = curve
    (out_dir / "training_curve.json").write_text(json.dumps(results, indent=1))

  columns = ("objects_mean_iou", "key_shape", "key_rotation", "open_walls", "hidden_walls", "hidden_wall_grid_moves", "hidden_wall_cls_moves",
             "refill_removed_grid_moves", "key_turned_grid_moves", "key_turned_cls_moves")
  print(f"\nTraining curves (held-out levels; step 0 = untrained ViT). Important: objects, key look, refill/key edits. Unimportant: hidden walls")
  print(f"{'model':9s} {'step':>7s} " + " ".join(f"{c[:14]:>14s}" for c in columns))
  for name, curve in results["curves"].items():
    for step_number, row in curve.items():
      print(f"{name:9s} {step_number:>7s} " + " ".join(f"{row[c]:14.3f}" if row[c] is not None else f"{'-':>14s}" for c in columns))


if __name__ == "__main__":
  main()
