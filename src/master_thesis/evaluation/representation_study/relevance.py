"""
Experiment 3: does a representation react to what matters for planning, or to how many pixels changed?

Data: the held-out edits of base_dataset.py, each frame next to the same frame with one thing changed (player moved, refill removed, key turned,
key given the goal's look, goal moved: relevant; a cell the player can never reach toggled between wall and floor: irrelevant).
Measure: per representation the distance between the two frames, in units of one real move (the median distance between consecutive held-out
solution states in that same representation, as the planner normalises), so models with different scales can be compared:
  CLS     squared distance of the latents
  grid    squared distance summed over the 64 places and their numbers (the planner's grid distance, all places)
  pixels  the number of changed pixels
Two summaries:
  relevance ratio   median distance of each relevant edit kind / median distance of the irrelevant one: 1 = no preference
  per pixel         distance per changed pixel, relevant / irrelevant: a hidden wall changes 25 pixels, a turned key 8, so raw pixels react three
                    times more to the irrelevant edit, a planning representation the other way round
Run:   python -m master_thesis.evaluation.representation_study.relevance         (about 3 minutes on an M3)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/relevance.json, and the table printed.
"""

from __future__ import annotations

import json
import time

import numpy as np

from master_thesis.evaluation.representation_study import representations as rep
from master_thesis.evaluation.representation_study.base_dataset import EDITS, GAME, RELEVANT
from master_thesis.paths import evaluation_dir


def main() -> None:
  started = time.time()
  out_dir = evaluation_dir(GAME) / "representation_study"
  data = np.load(out_dir / "base.npz")
  frames, kinds, pixels = data["state_frame"], data["edit_kind"], data["edit_pixels_changed"]
  originals, edited = frames[data["edit_state"]], data["edit_frame"]
  episode, step, branch, held = data["state_episode"], data["state_step"], data["state_branch"].astype(bool), data["state_held_out"].astype(bool)
  moves = np.array([i for i in np.flatnonzero(held & ~branch) if i + 1 < len(frames) and episode[i + 1] == episode[i] and step[i + 1] == step[i] + 1])  # one real move: state i -> i + 1
  irrelevant = [k for k in range(len(EDITS)) if not RELEVANT[EDITS[k]]]
  dev, results = rep.device(), {}

  def summarise(distance, one_move):
    units = distance / one_move
    per_kind = {EDITS[k]: float(np.median(units[kinds == k])) for k in range(len(EDITS)) if (kinds == k).any()}
    hidden = float(np.median(units[np.isin(kinds, irrelevant)]))
    per_pixel = units / pixels
    relevant_mask = ~np.isin(kinds, irrelevant)
    return {"one_move": float(one_move), "median_in_moves": per_kind, "relevance_ratio": {kind: value / hidden for kind, value in per_kind.items() if RELEVANT[kind]},
            "per_pixel_relevant_vs_irrelevant": float(np.median(per_pixel[relevant_mask]) / np.median(per_pixel[~relevant_mask]))}

  changed = lambda a, b: (np.asarray(a) != np.asarray(b)).sum(axis=1).astype(np.float64)
  results["pixels"] = summarise(changed(originals, edited), np.median(changed(frames[moves], frames[moves + 1])))
  for name in ("lewm", "sdt", "gscratch", "heads", "gridonly", "untrained"):
    model, info = rep.load(name, dev)
    cls_a, grid_a = rep.encode(model, info["img_size"], originals, dev)
    cls_b, grid_b = rep.encode(model, info["img_size"], edited, dev)
    cls_m0, grid_m0 = rep.encode(model, info["img_size"], frames[moves], dev)
    cls_m1, grid_m1 = rep.encode(model, info["img_size"], frames[moves + 1], dev)
    grid_distance = lambda a, b: ((a.astype(np.float32) - b.astype(np.float32)) ** 2).sum(axis=(1, 2))
    results[f"{name}/cls"] = summarise(((cls_a - cls_b) ** 2).sum(1), np.median(((cls_m0 - cls_m1) ** 2).sum(1)))
    results[f"{name}/grid"] = summarise(grid_distance(grid_a, grid_b), np.median(grid_distance(grid_m0, grid_m1)))
    print(f"[{time.time() - started:4.0f} s] {name} done", flush=True)

  (out_dir / "relevance.json").write_text(json.dumps(results, indent=1))
  relevant = [kind for kind in EDITS if RELEVANT[kind]]
  print(f"\nMedian distance of each edit, in units of one real move ({len(kinds)} edits on held-out levels; pixels changed: "
        + ", ".join(f"{EDITS[k]} {int(np.median(pixels[kinds == k]))}" for k in range(len(EDITS))) + ")")
  print(f"{'representation':16s} " + " ".join(f"{kind[:12]:>12s}" for kind in EDITS) + "   per pixel: relevant / irrelevant")
  for key, row in results.items():
    print(f"{key:16s} " + " ".join(f"{row['median_in_moves'].get(kind, float('nan')):12.3f}" for kind in EDITS) + f"   {row['per_pixel_relevant_vs_irrelevant']:8.2f}")


if __name__ == "__main__":
  main()
