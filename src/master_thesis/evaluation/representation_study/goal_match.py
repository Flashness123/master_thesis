"""
Experiment 2: does a model learn how the goal looks, or that the key matches it?

In ls20 the goal opens only for a key of the same shape, colour and rotation; the generated levels draw both looks at random, so look and match
are separate in the data.

Part A, probes (fitted on training levels, scored on held-out levels):
  looks     the goal's shape / colour / rotation, read from the grid places the goal's symbol touches (up to 4); the key's, from the places of the key box;
            the CLS latent for comparison
  relation  "key matches goal" and "rotations still needed" ((goal - key) mod 4), read from the key-box places and the goal place together.
            Compositional split: the probe is fitted only on states whose goal rotation is 0 or 1 and tested on held-out states whose goal rotation
            is 2 or 3, so it can only pass if the representation holds the relation, not the looks it saw. Raw pixels of the same places are the
            reference: they hold both looks, but a linear probe cannot compare them.
Part B, the world model, on the 20 held-out goal steps (the last move onto the goal): with the matching key the level completes, with the key
  turned the goal blocks like a wall and the player stays. Each model imagines that move from both frames; its prediction is compared, in its
  own space, with two references: "blocked" (the frame before, unchanged) and "walked onto the goal" (the player drawn on the goal cell, the
  goal still there). A model that learned the match predicts blocked for the wrong key only.

Run:   python -m master_thesis.evaluation.representation_study.goal_match        (about 5 minutes on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/goal_match.json, and the tables printed.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import CLASSES, GAME, render
from master_thesis.evaluation.representation_study.probes import LinearProbe
from master_thesis.paths import arc_environments_dir, evaluation_dir


def balanced_accuracy(predicted, true):
  """mean over the true classes of the share predicted right (chance = 1 / number of classes, whatever the class sizes)"""
  return float(np.mean([(predicted[true == c] == c).mean() for c in np.unique(true)]))


def walked_onto_goal(levels, solutions):
  """per held-out goal step, the frame with the player drawn on the goal cell (goal still there), with the matching and with the turned key"""
  from arcengine import GameAction

  from master_thesis.environments.arc_games.arc_collection import reset_at_level
  from master_thesis.environments.arc_games.levelgen import make_game
  from master_thesis.evaluation.lewm_analysis import read_game_state
  from master_thesis.evaluation.representation_study.base_dataset import pixel_of, set_key

  env, out = make_game(GAME), {"match": [], "wrong": []}
  for level in levels:
    reset_at_level(env, level)
    for action in solutions[level][:-1]:
      env.step(GameAction.from_id(int(action)))
    game = env._game
    state, player = read_game_state(game), game.gudziatsk
    start = (player.x, player.y)
    player.set_position(*pixel_of((state["goal_x"], state["goal_y"])))
    out["match"].append(render(game))
    set_key(game, game.fwckfzsyc, game.hiaauhahz, (game.cklxociuu + 1) % 4)
    out["wrong"].append(render(game))
    player.set_position(*start)
  return {name: np.stack(frames) for name, frames in out.items()}


def main() -> None:
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  data = np.load(out_dir / "base.npz")
  meta = json.loads((out_dir / "base.json").read_text())
  frames, maps, held = data["state_frame"], data["state_map"], data["state_held_out"].astype(bool)
  fact = lambda name: data[f"state_fact_{name}"]
  has_goal = fact("goal_shape") >= 0
  # the places of the key box (where its pixels are in most states) and, per state, the place holding most of the goal symbol's pixels
  place_of = rep.place_classes(maps)  # [N, 64 places, 64 pixels]
  key_places = np.flatnonzero((place_of == CLASSES.index("key")).any(axis=2).mean(axis=0) > 0.5)
  symbol_pixels = (place_of == CLASSES.index("goal_symbol")).sum(axis=2)  # per state and place, how many goal-symbol pixels it holds  [N, 64]
  goal_places = np.argsort(-symbol_pixels, axis=1)[:, :4]  # the up to 4 places the symbol touches, most pixels first (a 3 x 3 symbol can straddle a place corner)
  goal_weight = np.take_along_axis(symbol_pixels, goal_places, axis=1) > 0  # which of those 4 really hold symbol pixels (the others are zeroed)
  usable = has_goal & ((place_of == CLASSES.index("goal_symbol")).sum(axis=(1, 2)) > 0)
  rotation_gap = (fact("goal_rotation") - fact("key_rotation")) % 4
  match = fact("key_matches_goal")
  rng = np.random.default_rng(0)
  train_all = np.sort(rng.choice(np.flatnonzero(~held & usable), size=min(6000, int((~held & usable).sum())), replace=False))
  test_all = np.flatnonzero(held & usable)
  split = {"train": train_all[fact("goal_rotation")[train_all] <= 1], "test": test_all[fact("goal_rotation")[test_all] >= 2]}  # the compositional split
  dev, results = rep.device(), {"looks": {}, "relation": {}, "blocked": {}, "key_places": key_places.tolist(),
                                "n": {"train": len(train_all), "test": len(test_all), "train_rot01": len(split["train"]), "test_rot23": len(split["test"])}}

  def probe(name, x_train, y_train, x_test, y_test, classes):
    predicted = LinearProbe().fit(x_train[:, None, :], y_train[:, None, None], classes, dev, epochs=20, weight_decay=1e-3).predict(x_test[:, None, :])[:, 0, 0]
    return balanced_accuracy(predicted, y_test)

  def views(grid, cls, index):
    """per state: the goal place, the key-box places, both together (grid), and the CLS"""
    rows = np.arange(len(index))[:, None]
    goal = (grid[rows, goal_places[index]].astype(np.float32) * goal_weight[index][..., None]).reshape(len(index), -1)  # the symbol's places, most pixels first, empty ones zero
    key = grid[:, key_places].reshape(len(index), -1).astype(np.float32)
    return {"goal place": goal, "key places": key, "key + goal places": np.concatenate([key, goal], axis=1), "cls": cls}

  def run(name, encode_frames):
    feats = {part: views(*encode_frames(frames[index]), index) for part, index in (("train", train_all), ("test", test_all))}
    looks = {}
    for target, part in (("goal_shape", "goal place"), ("goal_color", "goal place"), ("goal_rotation", "goal place"),
                         ("key_shape", "key places"), ("key_color", "key places"), ("key_rotation", "key places")):
      for view in (part, "cls"):
        if feats["train"][view] is None:
          continue
        y = fact(target)
        looks[f"{target} from {view}"] = probe(name, feats["train"][view], y[train_all], feats["test"][view], y[test_all], int(y.max()) + 1)
    results["looks"][name] = looks
    relation = {}
    in_train, in_test = np.isin(train_all, split["train"]), np.isin(test_all, split["test"])
    for target, y, classes in (("key matches goal", match, 2), ("rotations needed", rotation_gap, 4)):
      for view in ("key + goal places", "cls"):
        if feats["train"][view] is None:
          continue
        x_train, x_test = feats["train"][view], feats["test"][view]
        relation[f"{target} from {view}, unseen rotations"] = probe(name, x_train[in_train], y[split["train"]], x_test[in_test], y[split["test"]], classes)
        relation[f"{target} from {view}, all"] = probe(name, x_train, y[train_all], x_test, y[test_all], classes)
    results["relation"][name] = relation
    print(f"[{time.time() - started:4.0f} s] {name} probes done", flush=True)

  run("pixels", lambda f: (rep.pixel_places(f), None))
  walked = None  # the "walked onto the goal" frames, made once by the engine
  for name in ("lewm", "sdt", "gscratch", "heads", "gridonly", "untrained"):
    model, info = rep.load(name, dev)
    run(name, lambda f: rep.encode(model, info["img_size"], f, dev)[::-1])
    if name == "untrained":
      continue
    # part B: imagine the step onto the goal with the matching and with the turned key
    if walked is None:
      solutions = {int(k): v["solution"] for k, v in json.loads((arc_environments_dir() / "ls20" / "syn1000" / "levels.json").read_text())["levels"].items()}
      walked = walked_onto_goal([int(level) for level in data["goal_level"]], solutions)
    actions = data["goal_action"]
    verdicts = {}
    for key in ("match", "wrong"):
      before, onto = data[f"goal_before_{key}"], walked[key]
      cls_before, grid_before = rep.encode(model, info["img_size"], before, dev)
      cls_onto, grid_onto = rep.encode(model, info["img_size"], onto, dev)
      if getattr(model, "grid_predictor", None) is not None:  # imagined grid vs the two references, squared distance summed over places and numbers
        imagined = rep.imagine(model, grid_before, actions[:, None], dev)[:, 0].astype(np.float32)
        to_blocked = ((imagined - grid_before.astype(np.float32)) ** 2).sum(axis=(1, 2))
        to_onto = ((imagined - grid_onto.astype(np.float32)) ** 2).sum(axis=(1, 2))
      else:  # the latent predictor from one frame: predicted latent vs the latents of the two references
        from master_thesis.training.lewm import ArcActionEncoding

        ids = torch.as_tensor(actions, dtype=torch.float32)[:, None]
        moves = model.action_encoder(ArcActionEncoding()(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(dev))
        with torch.no_grad():
          predicted = model.predict(torch.as_tensor(cls_before, device=dev)[:, None], moves)[:, -1].float().cpu().numpy()
        to_blocked, to_onto = ((predicted - cls_before) ** 2).sum(1), ((predicted - cls_onto) ** 2).sum(1)
      verdicts[key] = {"predicts_blocked": float((to_blocked < to_onto).mean()), "to_blocked": float(np.median(to_blocked)), "to_onto": float(np.median(to_onto))}
    results["blocked"][name] = verdicts
    print(f"[{time.time() - started:4.0f} s] {name} goal steps done", flush=True)

  (out_dir / "goal_match.json").write_text(json.dumps(results, indent=1))
  print(f"\nLooks (balanced accuracy on held-out levels; chance: shape 1/{int(fact('goal_shape').max()) + 1}, colour 1/{int(fact('goal_color').max()) + 1}, rotation 1/4)")
  for name, row in results["looks"].items():
    print(f"  {name:10s} " + ", ".join(f"{key} {value:.2f}" for key, value in row.items()))
  print(f"\nRelation (balanced accuracy; chance: match 0.50, rotations 0.25); 'unseen rotations' = fitted on goal rotations 0-1, tested on 2-3")
  for name, row in results["relation"].items():
    print(f"  {name:10s} " + ", ".join(f"{key} {value:.2f}" for key, value in row.items()))
  print(f"\nStep onto the goal: share of the 20 held-out levels where the model predicts 'blocked' (real: matching key completes, turned key blocks)")
  for name, row in results["blocked"].items():
    print(f"  {name:10s} matching key {row['match']['predicts_blocked']:.2f}   turned key {row['wrong']['predicts_blocked']:.2f}")


if __name__ == "__main__":
  main()
