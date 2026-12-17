"""
Distractor experiment, phase 0 (no training): the existing models, trained without distractors, on frames with a distractor drawn on the screen
border that never changes in ls20 (pixels identical in every frame of base_dataset.py, in the left column of places: nothing of the game is
ever there, so the distractor covers nothing).
  tv      every frame the border pixels get random colours: unpredictable and irrelevant
  walker  a 3 x 3 sprite walks up and down the border at random, one step per frame: it moves by itself, whatever the action

Three measurements:
  1. moved     the same held-out state with two different distractor draws: the distance between them in units of one real move, for the CLS and
               for the grid (all places, only the border places, all other places: noise leaking through attention moves the other places)
  2. readable  the walker's height (8 bins), read by a linear probe from the CLS (fitted on training levels, scored on held-out levels)
  3. planning  the held-out waypoint test (independent: every waypoint from the solution's state at the previous one, at most 15 moves, reached when
               the engine's facts equal the solution's), with the distractor in the frames the planner sees and in its goal frames, for three
               weightings of the planner's grid distance:
                 all         every place counts
                 steady      places weighted by 1 - change rate learned in training (the border never changed there, so this alone cannot help)
                 remeasured  the change rate re-measured during play from the frames the planner sees (starting from the trained one, counted
                             as 5 moves): places that change by themselves lose their weight. A small, general extension of the planner.

Run:   python -m master_thesis.evaluation.representation_study.distractors [--skip-planning]   (planning: about 1-2 hours on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/distractors.json, and the tables printed.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import GAME, HELD_OUT
from master_thesis.evaluation.representation_study.probes import LinearProbe
from master_thesis.paths import arc_environments_dir, evaluation_dir


class Distractor:
  """
  GETS:    kind ("none", "tv" or "walker"); the border mask [4096] bool; a seed.
  DOES:    add(frame) returns the frame with the distractor drawn on the border; the walker keeps its height from one add() to the next (reset()
           puts it at a random height), the tv draws new colours every time.
  """

  def __init__(self, kind: str, mask, seed: int):
    self.kind, self.mask, self.rng = kind, mask.reshape(64, 64), np.random.default_rng(seed)
    self.reset()

  def reset(self):
    self.height = int(self.rng.integers(0, 45))

  def add(self, frame):
    frame = np.asarray(frame, np.uint8).reshape(64, 64).copy()
    if self.kind == "tv":
      frame[self.mask] = self.rng.integers(0, 16, int(self.mask.sum()))
    elif self.kind == "walker":
      self.height = int(np.clip(self.height + self.rng.choice([-3, 3]), 0, 45))
      sprite = np.zeros((64, 64), bool)
      sprite[self.height:self.height + 3, 1:4] = True
      frame[sprite & self.mask] = 8
    return frame.reshape(-1)


def border_mask(frames):
  """the pixels identical in every frame, in the left column of places above the key box (x 0-7, y 0-47)"""
  frames = np.asarray(frames).reshape(-1, 64, 64)
  constant = (frames == frames[0]).all(axis=0)
  region = np.zeros((64, 64), bool)
  region[:48, :8] = True
  return (constant & region).reshape(-1)


def main() -> None:
  parser = argparse.ArgumentParser(description="Distractor experiment, phase 0 (module docstring)")
  parser.add_argument("--skip-planning", action="store_true")
  parser.add_argument("--planning-models", default="gscratch,heads")
  parser.add_argument("--resume", action="store_true", help="keep the measurements and planning runs saved in distractors.json, play only the missing runs")
  cli = parser.parse_args()
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  base = np.load(out_dir / "base.npz")
  frames, held = base["state_frame"], base["state_held_out"].astype(bool)
  mask = border_mask(frames)
  border_places = np.unique(np.flatnonzero(mask.reshape(64, 64).reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64).any(axis=1)))  # the places the border pixels fall into
  other_places = np.setdiff1d(np.arange(64), border_places)
  rng = np.random.default_rng(0)
  test = np.sort(rng.choice(np.flatnonzero(held), size=400, replace=False))
  train = np.sort(rng.choice(np.flatnonzero(~held), size=3000, replace=False))
  episode, step, branch = base["state_episode"], base["state_step"], base["state_branch"].astype(bool)
  moves = np.array([i for i in np.flatnonzero(held & ~branch) if i + 1 < len(frames) and episode[i + 1] == episode[i] and step[i + 1] == step[i] + 1])
  dev, results = rep.device(), {"border_pixels": int(mask.sum()), "border_places": border_places.tolist(), "moved": {}, "readable": {}, "planning": {}}
  if cli.resume and (out_dir / "distractors.json").exists():
    results = json.loads((out_dir / "distractors.json").read_text())
  draws = {kind: [np.stack([Distractor(kind, mask, seed).add(f) for f in frames[test]]) for seed in (1, 2)] for kind in ("tv", "walker")}
  walker = Distractor("walker", mask, 3)
  walker_train, walker_test = [], []
  for index, store in ((train, walker_train), (test, walker_test)):
    for f in frames[index]:
      walker.reset()
      store.append((walker.add(f), walker.height // 6))
  grid_distance = lambda a, b, places: ((a[:, places].astype(np.float32) - b[:, places].astype(np.float32)) ** 2).sum(axis=(1, 2))

  for name in ("lewm", "sdt", "gscratch", "heads", "gridonly", "untrained"):
    if name in results["moved"]:  # resumed: already measured
      continue
    model, info = rep.load(name, dev)
    encode = lambda f: rep.encode(model, info["img_size"], f, dev)
    cls_m0, grid_m0 = encode(frames[moves])
    cls_m1, grid_m1 = encode(frames[moves + 1])
    one_cls, one_grid = np.median(((cls_m0 - cls_m1) ** 2).sum(1)), np.median(grid_distance(grid_m0, grid_m1, np.arange(64)))
    row = {}
    for kind in ("tv", "walker"):
      (cls_a, grid_a), (cls_b, grid_b) = encode(draws[kind][0]), encode(draws[kind][1])
      row[kind] = {"cls": float(np.median(((cls_a - cls_b) ** 2).sum(1)) / one_cls), "grid all": float(np.median(grid_distance(grid_a, grid_b, np.arange(64))) / one_grid),
                   "grid border places": float(np.median(grid_distance(grid_a, grid_b, border_places)) / one_grid),
                   "grid other places": float(np.median(grid_distance(grid_a, grid_b, other_places)) / one_grid)}
    results["moved"][name] = row
    x_train = encode(np.stack([f for f, _ in walker_train]))[0]
    x_test = encode(np.stack([f for f, _ in walker_test]))[0]
    y_train, y_test = np.array([h for _, h in walker_train]), np.array([h for _, h in walker_test])
    predicted = LinearProbe().fit(x_train[:, None], y_train[:, None, None], 8, dev, epochs=20).predict(x_test[:, None])[:, 0, 0]
    results["readable"][name] = float((predicted == y_test).mean())
    print(f"[{time.time() - started:4.0f} s] {name}: moved and readable done", flush=True)

  (out_dir / "distractors.json").write_text(json.dumps(results, indent=1))  # saved now, so a crash in the long planning part keeps these
  if not cli.skip_planning:
    if dev == "mps":
      torch.mps.empty_cache()  # the encoders of the measurements above are gone; give their memory back before the planner needs it
    from arcengine import GameAction, GameState

    from master_thesis.environments.arc_games.arc_collection import reset_at_level
    from master_thesis.environments.arc_games.levelgen import make_game
    from master_thesis.evaluation import lewm_analysis as la
    from master_thesis.evaluation.heldout_levels import FACTS
    from master_thesis.training.lewm import ArcGridToPixels

    solutions = {int(k): v["solution"] for k, v in json.loads((arc_environments_dir() / "ls20" / "syn1000" / "levels.json").read_text())["levels"].items()}
    env, grid_of = make_game(GAME), lambda observation: np.asarray(observation.frame[-1], dtype=np.uint8).reshape(-1)
    recorded = {}
    for level in HELD_OUT:  # the solution's frames and engine states, once
      observation = reset_at_level(env, level)
      grids, states = [grid_of(observation)], [la.read_game_state(env._game)]
      for action in solutions[level]:
        observation = env.step(GameAction.from_id(int(action)))
        grids.append(grid_of(observation))
        states.append(la.read_game_state(env._game))
      recorded[level] = {"actions": [int(a) for a in solutions[level]], "grids": grids, "states": states}
    for name in cli.planning_models.split(","):
      model, info = rep.load(name, dev)
      trained_rate = model.grid_predictor.change_rate.clone()
      to_pixels = ArcGridToPixels(info["img_size"])
      for kind in ("none", "tv", "walker"):
        for weighting in ("all", "steady", "remeasured"):
          if f"{name}/{kind}/{weighting}" in results["planning"]:  # resumed: already played
            continue
          parameters = argparse.Namespace(**la.EXPERIMENT_PARAMETERS["full"], device=dev, distance="grid", patch_tokens="all" if weighting == "all" else "steady",
                                          plan_chunk=256)  # 256 of the 1,024 plans at a time: the M3 has 8 GB for everything
          distractor, reached, total = Distractor(kind, mask, 7), 0, 0
          for level, episode in recorded.items():
            targets = list(range(parameters.waypoint_every, len(episode["grids"]), parameters.waypoint_every)) + ([len(episode["grids"]) - 1] if (len(episode["grids"]) - 1) % parameters.waypoint_every else [])
            model.grid_predictor.change_rate.copy_(trained_rate)
            seen = 5.0  # the trained change rate counts as 5 moves of evidence
            for number, target in enumerate(targets):
              observation = reset_at_level(env, level)
              for move in range(targets[number - 1] if number else 0):
                observation = env.step(GameAction.from_id(episode["actions"][move]))
              distractor.reset()
              goal = Distractor(kind, mask, 1000 + total).add(episode["grids"][target])
              planner = la.ExhaustivePlanner(model, info["img_size"], goal, parameters)
              want, frame, used = episode["states"][target], distractor.add(grid_of(observation)), 0
              wrong = lambda: [fact for state in [la.read_game_state(env._game)] for fact in FACTS if state[fact] != want[fact]]
              while wrong() and used < 3 * parameters.waypoint_every and observation.state not in (GameState.GAME_OVER, GameState.WIN):
                observation = env.step(GameAction.from_id(planner.act(frame)))
                new_frame, used = distractor.add(grid_of(observation)), used + 1
                if weighting == "remeasured":  # which places changed with this move, as training's change_rate counts it; running mean
                  with torch.no_grad():
                    pair = model.encode_grid(to_pixels(torch.as_tensor(np.stack([frame, new_frame]), device=dev)))
                  changed = ((pair[1] - pair[0]).float().square().mean(dim=-1) > 1e-2).float()
                  rate = model.grid_predictor.change_rate
                  rate.copy_((rate * seen + changed) / (seen + 1))
                  seen += 1
                frame = new_frame
              reached, total = reached + (not wrong()), total + 1
          results["planning"][f"{name}/{kind}/{weighting}"] = {"reached": reached, "total": total}
          (out_dir / "distractors.json").write_text(json.dumps(results, indent=1))  # after every condition, so finished ones survive a crash
          print(f"[{time.time() - started:5.0f} s] planning {name} {kind:6s} {weighting:10s}: {reached}/{total} waypoints", flush=True)
      model.grid_predictor.change_rate.copy_(trained_rate)

  (out_dir / "distractors.json").write_text(json.dumps(results, indent=1))
  print(f"\nMoved: distance between two distractor draws on the same state, in units of one real move ({len(test)} held-out states, "
        f"{int(mask.sum())} border pixels in {len(border_places)} places)")
  print(f"{'model':10s} {'distractor':10s} {'cls':>8s} {'grid all':>9s} {'border':>8s} {'other':>8s}")
  for name, row in results["moved"].items():
    for kind, values in row.items():
      print(f"{name:10s} {kind:10s} {values['cls']:8.3f} {values['grid all']:9.3f} {values['grid border places']:8.3f} {values['grid other places']:8.3f}")
  print("\nReadable: the walker's height (8 bins, chance 0.125) from the CLS: " + ", ".join(f"{name} {value:.2f}" for name, value in results["readable"].items()))
  if results["planning"]:
    print("\nPlanning: held-out waypoints reached (independent)")
    for key, value in results["planning"].items():
      print(f"  {key:28s} {value['reached']}/{value['total']}")


if __name__ == "__main__":
  main()
