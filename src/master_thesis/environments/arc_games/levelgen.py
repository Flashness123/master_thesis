"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
levelgen.py -- steps 1 and 2, for every game: draw, solve and keep levels; write the game version; certify.

Synthetic levels for an ARC-AGI-3 game: generate random levels, solve them, emit them into a new version of the game,
certify them. The part all games share; each game's layouts, tiers and solver live in its game module next to this
file (ls20.py, tu93.py, wa30.py; see __init__.py).

A level is plain data (sprites + a settings dict), so we never reimplement a game: we write new Level(...) entries
after the real ones and the original game code runs them. The dynamics are therefore identical to the real game by
construction.

Pipeline (main):
  game.random_spec(tier)  -> game.solve()  -> keep if solvable, of about its target length, and game.check() finds the
                             tier's mechanic in the solution
  write_game_version()    -> $STABLEWM_HOME/arc_environments/<game>/<version>/<game>.py: real levels first, synthetic after
  certify()               -> replay every solution in the REAL engine; only levels whose solution completes are kept

Every tier's levels are spread evenly over the tier's solution lengths (game.TIERS), see generate_level. --workers
generates levels in parallel processes; every level has its own random stream (seed, place in the plan), so the levels
are the same for any number of workers.

Usage:
  python -m master_thesis.environments.arc_games.levelgen --game ls20 --check-real    # validate the game's solver on its real levels
  python -m master_thesis.environments.arc_games.levelgen --game ls20 --version syn30 --tiers 15 15 --seed 0
  python -m master_thesis.environments.arc_games.levelgen --game tu93 --version syn1000 --tiers 300 350 350 --seed 0 --workers 100
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import random
from pathlib import Path

from master_thesis.environments.arc_games import GAMES, game_module
from master_thesis.paths import arc_environments_dir

# the ARC-AGI-3 palette, same as ArcGridToPixels in training/lewm.py
PALETTE = [(255, 255, 255), (204, 204, 204), (153, 153, 153), (102, 102, 102), (51, 51, 51), (0, 0, 0), (229, 58, 163), (255, 123, 204), (249, 60, 49), (30, 147, 255), (136, 216, 241), (255, 220, 0), (255, 133, 27), (146, 18, 49), (79, 204, 48), (163, 86, 214)]


def load_game_module(path):
  """Import a game file (e.g. the real ls20.py) as a module, to read its levels and sprite templates."""
  spec = importlib.util.spec_from_file_location(f"{Path(path).stem}_{Path(path).parent.name}", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def source_game_file(game_id):
  """Path of a game version's source file, e.g. arc_environments/ls20/9607627b/ls20.py for "ls20-9607627b"."""
  name, version = game_id.split("-", 1)
  return arc_environments_dir() / name / version / f"{name}.py"


def generate_level(game, rng, tier, target_length, max_tries=20000):
  """
  Rejection sampling until a candidate is solvable, has about the target length and shows its tier's mechanic.

  GETS:    game -- the game module; rng; tier; target_length -- wanted solution length; max_tries -- give up after
           this many candidates.
  DOES:    most random candidates are short, so accepting the first one in a range would bunch the levels at the
           range's lower end; a per-level target spreads the difficulty instead (main() spaces the targets evenly).
           A candidate is accepted within game.LENGTH_TOLERANCE moves of the target.
  RETURNS: (spec, solution, mechanics) with the solution as a list of action ids.
  """
  for _ in range(max_tries):
    spec = game.random_spec(rng, tier)
    solution = game.solve(spec)
    if solution is None or abs(len(solution) - target_length) > game.LENGTH_TOLERANCE:
      continue
    mechanics = game.check(spec, solution, tier)
    if mechanics is None:
      continue
    return spec, solution, mechanics
  raise RuntimeError(f"no tier-{tier} {game.NAME} level of about {target_length} moves found in {max_tries} tries")


def generate_planned_level(job):
  """
  One level of the generation plan, run in a worker process (main, --workers).

  GETS:    job -- (game name, seed, index, tier, target_length); index is the level's place in the plan.
  DOES:    gives the level its own random stream, seeded by (seed, index), so a level is the same whichever worker
           makes it and however many workers run; takes the game by name, since a module cannot be sent to a worker.
  RETURNS: (tier, target_length, spec, solution, mechanics), see generate_level.
  """
  name, seed, index, tier, target = job
  return (tier, target, *generate_level(game_module(name), random.Random(f"{seed}-{index}"), tier, target))


def write_game_version(game, version, specs):
  """
  A new local version of a game: the real game file with the synthetic levels appended after the real ones.

  GETS:    game -- the game module; version -- folder / version name, e.g. "syn30"; specs -- the synthetic specs.
  DOES:    copies the real game file and inserts the emitted levels at the end of its `levels = [ ... ]` list;
           writes metadata.json so arc_agi finds the game as "<game>-<version>" (same class and file name).
  RETURNS: the version folder. Synthetic level i (0-based) is game level game.NUM_REAL_LEVELS + 1 + i.
  """
  source = source_game_file(game.SOURCE_GAME).read_text(encoding="utf-8")
  end = source.rfind("]", 0, source.index("\nBACKGROUND_COLOR"))  # the closing bracket of the levels list
  game_text = source[:end] + "    # ---- synthetic levels (master_thesis.environments.arc_games.levelgen) ----\n" + "".join(game.level_source(s) for s in specs) + source[end:]

  folder = arc_environments_dir() / game.NAME / version
  folder.mkdir(parents=True, exist_ok=True)
  (folder / f"{game.NAME}.py").write_text(game_text, encoding="utf-8")
  metadata = json.loads((source_game_file(game.SOURCE_GAME).parent / "metadata.json").read_text(encoding="utf-8"))
  metadata.update({"game_id": f"{game.NAME}-{version}", "title": f"{game.NAME.upper()} + {len(specs)} synthetic levels", "baseline_actions": None})
  metadata.pop("local_dir", None)
  (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
  return folder


###################
## Certification ##
###################


def make_game(game_id):
  """
  A local game to play many levels in, made once and reused.

  GETS:    game_id -- e.g. "ls20-syn30" (a version made by write_game_version) or a real game, e.g. "ls20-9607627b".
  DOES:    making a game copies every level of its game file, which takes seconds for a file with 1000 levels, so
           callers make it once and start every level with reset_at_level, which restores all levels as in a new game.
  RETURNS: the arc_agi LocalEnvironmentWrapper.
  """
  import arc_agi
  from arc_agi import OperationMode

  return arc_agi.Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(arc_environments_dir())).make(game_id, seed=0, include_frame_data=True)


def certify(env, level_number, actions):
  """
  The ground truth: replay a solution in the real engine.

  GETS:    env -- the game (make_game); level_number -- 1-based game level; actions -- action ids.
  DOES:    resets the game to that level (as arc_collection does) and plays the actions.
  RETURNS: (completed, first_frame) -- whether the level is completed, and the level's start frame (64 x 64)
           for the preview.
  """
  import numpy as np
  from arcengine import GameAction, GameState

  from master_thesis.environments.arc_games.arc_collection import reset_at_level

  observation = reset_at_level(env, level_number)
  first_frame = np.asarray(observation.frame[-1])
  for action in actions:
    observation = env.step(GameAction.from_id(action))
    if observation.state is GameState.GAME_OVER:
      return False, first_frame
  return observation.levels_completed >= 1 or observation.state is GameState.WIN, first_frame


def save_preview(frames, labels, path, columns=6, scale=4):
  """A contact sheet of the levels' start frames, to look at the generated levels."""
  from PIL import Image, ImageDraw

  rows = (len(frames) + columns - 1) // columns
  size = 64 * scale
  sheet = Image.new("RGB", (columns * (size + 8), rows * (size + 22)), (40, 40, 40))
  draw = ImageDraw.Draw(sheet)
  for index, (frame, label) in enumerate(zip(frames, labels)):
    image = Image.new("RGB", (64, 64))
    image.putdata([PALETTE[int(v)] for v in frame.reshape(-1)])
    x, y = (index % columns) * (size + 8), (index // columns) * (size + 22)
    sheet.paste(image.resize((size, size), Image.NEAREST), (x, y + 18))
    draw.text((x + 2, y + 3), label, fill=(230, 230, 230))
  sheet.save(path)


def spaced_targets(count, low, high):
  """count target lengths evenly spaced over [low, high]."""
  return [round(low + (high - low) * i / max(1, count - 1)) for i in range(count)]


def main():
  parser = argparse.ArgumentParser(description="Generate, solve and certify synthetic levels of an ARC-AGI-3 game")
  parser.add_argument("--game", choices=GAMES, default="ls20")
  parser.add_argument("--version", default="syn30", help="game version folder; the game id becomes <game>-<version>")
  parser.add_argument("--tiers", type=int, nargs="+", default=[15, 15], help="number of levels per tier, in tier order (see the game module's TIERS), e.g. ls20: --tiers 15 15")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--workers", type=int, default=1, help="levels generated in parallel processes (the levels do not depend on it)")
  parser.add_argument("--check-real", action="store_true", help="only validate the game's solver on its real levels, generate nothing")
  args = parser.parse_args()
  game = game_module(args.game)

  if args.check_real:
    raise SystemExit(0 if game.check_real_levels() else 1)
  if len(args.tiers) > len(game.TIERS):
    parser.error(f"{game.NAME} has {len(game.TIERS)} tiers")

  plan = [(tier, target) for tier, count in zip(sorted(game.TIERS), args.tiers) for target in spaced_targets(count, *game.TIERS[tier])]
  generated = [None] * len(plan)  # in plan order (sorted by tier and target length), whatever order the workers finish in
  with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
    places = {pool.submit(generate_planned_level, (game.NAME, args.seed, index, tier, target)): index for index, (tier, target) in enumerate(plan)}
    for done, future in enumerate(concurrent.futures.as_completed(places), 1):
      generated[places[future]] = tier, target, _, solution, _ = future.result()
      print(f"generated {done}/{len(plan)}: tier {tier}, {len(solution)} moves (target {target})", flush=True)
  folder = write_game_version(game, args.version, [spec for _, _, spec, _, _ in generated])

  game_id, records, frames, labels = f"{game.NAME}-{args.version}", {}, [], []
  env = make_game(game_id)  # one game for all certifications
  for index, (tier, target, spec, solution, mechanics) in enumerate(generated):
    level = game.NUM_REAL_LEVELS + 1 + index
    completed, frame = certify(env, level, solution)
    if not completed:
      raise RuntimeError(f"level {level}: the solver's solution does not complete it in the real engine")
    records[level] = {"tier": tier, "target_length": target, "solution": solution, "length": len(solution), "mechanics": sorted(mechanics), "spec": game.spec_to_json(spec)}
    frames.append(frame)
    labels.append(f"L{level} tier {tier} | {len(solution)} moves")
    print(f"level {level:3d}  tier {tier}  solution {len(solution):2d} moves  mechanics {records[level]['mechanics']}  -> certified")

  (folder / "levels.json").write_text(json.dumps({"seed": args.seed, "source_game": game.SOURCE_GAME, "levels": records}, indent=1), encoding="utf-8")
  save_preview(frames, labels, folder / "preview.png")
  print(f"\n{len(records)} levels certified -> {folder} (game id {game_id}, levels {game.NUM_REAL_LEVELS + 1}-{game.NUM_REAL_LEVELS + len(records)})")


if __name__ == "__main__":
  main()
