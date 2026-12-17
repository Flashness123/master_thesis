"""
Experiment 6: how well does each representation's distance serve planning, and how few numbers per place carry that?

Two planning qualities, on the held-out solutions (the encoder only, no predictor, so they test the representation itself):
  progress     along a solution, the distance from each state to the level's last state should shrink as the moves left shrink:
               Spearman correlation of distance and moves left, per level, averaged (1 = always closer, 0 = unrelated)
  move choice  from each solution state the engine plays all 4 moves; the representation picks the outcome closest to the waypoint 5 moves
               ahead (as the planner's goal); right if that is the solution's move (moves leading to the same frame count as one)
Compactness: every place's 768 numbers are projected onto their top k principal components (fitted on training levels, the same for all
places), k = 1 ... 768, and both qualities are measured again. Raw pixels (one-hot colours, 1,024 per place) get the same treatment. If the
planning quality of the grid is reached with a few components, the planning information is compact, not a copy of the pixels.
Also reported: each representation's effective number of dimensions per place (participation ratio of the principal components' variances).

Run:   python -m master_thesis.evaluation.representation_study.compactness       (about 10 minutes on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/compactness.json, and the tables printed.
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy.stats import spearmanr

from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import GAME, HELD_OUT
from master_thesis.paths import arc_environments_dir, evaluation_dir

KS = (1, 2, 4, 8, 16, 32, 64, 128, 768)
WAYPOINT = 5


def outcomes(solutions):
  """
  DOES:    for every state of every held-out solution but the last, plays each of the 4 moves in the local game (RESET + replay of the solution
           up to that state before each), and keeps the frame it leads to.
  RETURNS: {"level", "step", "action": the solution's move, "start", "outcomes" [S, 4, 4096], "waypoint": the solution state WAYPOINT moves later
           (at most the last one)} and per level the frames of all its solution states.
  """
  from arcengine import GameAction

  from master_thesis.environments.arc_games.arc_collection import reset_at_level
  from master_thesis.environments.arc_games.levelgen import make_game

  env, grid_of = make_game(GAME), lambda observation: np.asarray(observation.frame[-1], dtype=np.uint8).reshape(-1)
  rows, sequences = {"level": [], "step": [], "action": [], "start": [], "outcomes": [], "waypoint": []}, {}
  for level in HELD_OUT:
    solution = [int(a) for a in solutions[level]]
    observation = reset_at_level(env, level)
    frames = [grid_of(observation)]
    for action in solution[:-1]:
      frames.append(grid_of(env.step(GameAction.from_id(action))))
    sequences[level] = np.stack(frames)  # the solution's states before each move  [L, 4096]
    for step in range(len(solution) - 1):
      outs = []
      for action in (1, 2, 3, 4):
        env.step(GameAction.RESET)  # back to the level start (the game is mid-level here, so RESET restarts only this level)
        for move in solution[:step]:
          env.step(GameAction.from_id(move))
        outs.append(grid_of(env.step(GameAction.from_id(action))))
      for name, value in (("level", level), ("step", step), ("action", solution[step]), ("start", frames[step]), ("outcomes", np.stack(outs)),
                          ("waypoint", frames[min(step + WAYPOINT, len(frames) - 1)])):
        rows[name].append(value)
  return {name: np.asarray(values) for name, values in rows.items()}, sequences


def gather(encode, data, sequences):
  """every frame the two qualities need, encoded once: per level its solution states, the 4 outcomes of every state, the waypoints"""
  return {"sequences": [encode(frames) for frames in sequences.values()], "outcomes": encode(data["outcomes"].reshape(-1, 4096)), "waypoint": encode(data["waypoint"])}


def qualities(feats, distance, data):
  """progress (mean Spearman over levels) and move choice (share right; and chance) from features of gather(); distance(a, b) -> [N]"""
  correlations = []
  for features in feats["sequences"]:
    d = distance(features, np.repeat(features[-1:], len(features), axis=0))
    correlations.append(spearmanr(d[:-1], np.arange(len(features) - 1, 0, -1)).correlation)  # distance vs moves left, without the last state itself
  outs = data["outcomes"]
  d = distance(feats["outcomes"], np.repeat(feats["waypoint"], 4, axis=0)).reshape(-1, 4)
  right, chance = [], []
  for i in range(len(outs)):
    distinct = {outs[i, a].tobytes(): a for a in range(4)}  # moves leading to the same frame count as one
    best = min(distinct.values(), key=lambda a: d[i, a])
    right.append(outs[i, best].tobytes() == outs[i, data["action"][i] - 1].tobytes())
    chance.append(1 / len(distinct))
  return {"progress": float(np.nanmean(correlations)), "move_choice": float(np.mean(right)), "chance": float(np.mean(chance))}


def principal_components(features_of_places):
  """GETS: place vectors [M, D] (float). RETURNS: mean [D], components [D, D] (columns, largest variance first), variances [D]."""
  mean = np.zeros(features_of_places.shape[1])
  cov = np.zeros((features_of_places.shape[1],) * 2)
  for start in range(0, len(features_of_places), 20000):
    chunk = features_of_places[start:start + 20000].astype(np.float64)
    mean += chunk.sum(0)
    cov += chunk.T @ chunk
  mean /= len(features_of_places)
  cov = cov / len(features_of_places) - np.outer(mean, mean)
  variances, vectors = np.linalg.eigh(cov)
  order = np.argsort(variances)[::-1]
  return mean, vectors[:, order], np.maximum(variances[order], 0)


def main() -> None:
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  base = np.load(out_dir / "base.npz")
  solutions = {int(k): v["solution"] for k, v in json.loads((arc_environments_dir() / "ls20" / "syn1000" / "levels.json").read_text())["levels"].items()}
  data, sequences = outcomes(solutions)
  print(f"[{time.time() - started:4.0f} s] outcomes of {len(data['start'])} held-out solution states played", flush=True)
  rng = np.random.default_rng(0)
  train_frames = base["state_frame"][np.sort(rng.choice(np.flatnonzero(~base["state_held_out"].astype(bool)), size=3000, replace=False))]
  dev, results = rep.device(), {"full": {}, "compact": {}, "dimensions": {}, "n_states": len(data["start"])}
  squared = lambda weight: (lambda a, b: (((a.astype(np.float32) - b.astype(np.float32)) ** 2).sum(-1) * weight).sum(-1))  # summed over numbers, weighted per place, summed over places

  def compact(name, feats, train_places):
    """top-k components per place: both qualities for every k, and the effective dimensions"""
    mean, vectors, variances = principal_components(train_places.reshape(-1, train_places.shape[-1]))
    results["dimensions"][name] = {"participation_ratio": float(variances.sum() ** 2 / (variances ** 2).sum()),
                                   "k_for_90_percent": int(np.searchsorted(np.cumsum(variances) / variances.sum(), 0.9) + 1)}
    for k in KS:
      if k > vectors.shape[1]:
        continue
      project = lambda x, k=k: ((x.astype(np.float32) - mean) @ vectors[:, :k]).astype(np.float32)
      projected = {"sequences": [project(x) for x in feats["sequences"]], "outcomes": project(feats["outcomes"]), "waypoint": project(feats["waypoint"])}
      results["compact"][f"{name}/k{k}"] = qualities(projected, squared(np.ones(64)), data)

  pixel_feats = gather(rep.pixel_places, data, sequences)
  results["full"]["pixels"] = qualities(pixel_feats, squared(np.ones(64)), data)
  compact("pixels", pixel_feats, rep.pixel_places(train_frames))
  del pixel_feats
  print(f"[{time.time() - started:4.0f} s] pixels done", flush=True)
  for name in ("lewm", "sdt", "gscratch", "heads", "gridonly", "untrained"):
    model, info = rep.load(name, dev)
    both = gather(lambda frames: rep.encode(model, info["img_size"], frames, dev), data, sequences)  # (cls, grid) per entry
    cls_feats = {"sequences": [x[0] for x in both["sequences"]], "outcomes": both["outcomes"][0], "waypoint": both["waypoint"][0]}
    grid_feats = {"sequences": [x[1] for x in both["sequences"]], "outcomes": both["outcomes"][1], "waypoint": both["waypoint"][1]}
    results["full"][f"{name}/cls"] = qualities(cls_feats, lambda a, b: ((a - b) ** 2).sum(-1), data)
    results["full"][f"{name}/grid"] = qualities(grid_feats, squared(np.ones(64)), data)
    if getattr(model, "grid_predictor", None) is not None:
      steady = 1 - model.grid_predictor.change_rate.float().cpu().numpy()  # the planner's steady weights
      results["full"][f"{name}/grid steady"] = qualities(grid_feats, squared(steady), data)
    compact(name, grid_feats, rep.encode(model, info["img_size"], train_frames, dev)[1])
    del both, cls_feats, grid_feats
    print(f"[{time.time() - started:4.0f} s] {name} done", flush=True)

  (out_dir / "compactness.json").write_text(json.dumps(results, indent=1))
  print(f"\nPlanning quality of the full representations ({len(data['start'])} held-out solution states; move choice chance about "
        f"{results['full']['pixels']['chance']:.2f})")
  for key, row in results["full"].items():
    print(f"  {key:22s} progress {row['progress']:5.2f}   move choice {row['move_choice']:5.2f}")
  print("\nCompactness: progress / move choice with the top k components per place")
  names = sorted({key.split("/k")[0] for key in results["compact"]}, key=list(results["dimensions"]).index)
  print(f"  {'representation':12s} " + " ".join(f"{'k=' + str(k):>11s}" for k in KS) + "   effective dims (90% variance)")
  for name in names:
    cells = [results["compact"].get(f"{name}/k{k}") for k in KS]
    dims = results["dimensions"][name]
    print(f"  {name:12s} " + " ".join("     -     " if c is None else f"{c['progress']:5.2f}/{c['move_choice']:4.2f}" for c in cells)
          + f"   {dims['participation_ratio']:6.1f} ({dims['k_for_90_percent']})")


if __name__ == "__main__":
  main()
