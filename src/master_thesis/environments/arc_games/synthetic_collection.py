"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
                                              ^^^^^^^^^^^^^^^^^^^^^^^^
synthetic_collection.py -- step 3, for every game: each synthetic level's solution and walk runs.

Training data for the synthetic levels of a game (made by levelgen; ls20, tu93, wa30): each level's solution, and
runs that start anywhere in the level. In ls20 the real levels 1-4 work the same way (their spec is read from the game
file and solved here); the real levels of tu93 and wa30 are only for test time and evaluation (human runs).

One call creates one collection, structured like the real recordings so arc_recording converts it unchanged:
$STABLEWM_HOME/synthetic_data/<game>/
└── <name>_<MMDD-HHMM>/                  one collection (name defaults to <version>_walk-reachable_<levels>)
    ├── collection.json                  settings of this call
    ├── level_8/
    │   ├── solution.jsonl               the level's solution (certified), recorded from the start
    │   ├── walk_seed80042.jsonl         one run from a situation no earlier run of the level visited; seed = seed + level * 10000 + run
    │   └── ...
    └── level_37/

Where runs start: the game's level search (arc_games.<game>.LevelSearch) lists the situations of the level (what the frame
shows apart from the energy / step bar and lives), each with a path that gets there with the most energy or steps
left: in ls20 every situation one life can reach (ls20_solver.reachable), in tu93 every reachable situation
(breadth-first search on the real engine), in wa30 the first 100,000 states a search guided towards the solution finds
(wa30_solver; its levels have too many states to list all). Runs can start in those with at least MIN_MOVES_LEFT moves left (the
start situations). Each run draws one uniformly among the start situations that no earlier run of the level has
visited, replays (not records) its path from the level start, and the walk plays from there. So every run begins where
the data has nothing yet, and the runs cover the level instead of revisiting its well-known parts (most situations lie
deep in the level, where runs that branch off the solution rarely get).
How many runs: a level is done when every start situation has been visited (or after max_runs). The number of runs
therefore grows with the level's size by itself: simulated on ls20's syn30 (30 levels), 30-722 runs (median 111, about
one run per 4-5 situations), covering a median 94 % of the reachable situations (min 73 %: the rest can only be reached
with almost no energy left, so no run starts there and walks rarely arrive). A fixed number per level would waste runs
on small levels and leave large ones thin (60 runs covered 16-45 % of the largest).
Rounds (--rounds R, default 1): a covered level can start over. The visited situations are forgotten, runs again draw
among all start situations (with new seeds, so new walks), until the level has been covered R times. Round 1 is the
same data as a collection with R = 1. All games get about the same number of states (ls20's syn1000_train: 8.66M over
980 levels): tu93's levels are small (~1.1M states with 1 round), so it is collected with 8 rounds; wa30's are large
(every level reaches 1000 runs, 40M states), so only the first 215 runs of each level are converted (the same data as
--max-runs 215, because a run depends only on the runs before it).
When a run ends (arc_games.<game>.run_over): ls20 -- at the first life loss (the level would restart at its start, and
with all 3 lives most of a run were such replays of the start); tu93 / wa30 -- at the game over (no lives: the step
counter ran out, or in tu93 the player was removed). Always when the level is completed.
Policy: a SolverWalk per run (solver_walk), which moves uniformly among the moves that change something and makes
any move with probability 0.1. It replaced Goose here: in ls20 Goose wastes a third of its moves on walls, and once
trained not to, its choices become one-sided and it explores less (see solver_walk). The walk also reports the
situations it was in, which decides where the next runs start.
The paths are played by the real engine, so every recorded state is real. Before every run its path is replayed and
checked (LevelSearch.check_start): a run raises if the replay does not end where the level search says (ls20: the
energy it predicts and all 3 lives; tu93 / wa30: the same situation and steps left).

Usage:
  python -m master_thesis.environments.arc_games.synthetic_collection ls20-syn30 --max-runs 1000 --max-steps 500 --seed 42
  python -m master_thesis.environments.arc_games.synthetic_collection tu93-syn1000 --split train --name syn1000_train --rounds 8 --max-runs 100000
  python -m master_thesis.environments.arc_games.synthetic_collection tu93-syn1000 --split validation --name syn1000_validation --rounds 8 --max-runs 100000
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from arcengine import GameAction

from master_thesis.environments.arc_games.arc_collection import SEED_LEVEL_OFFSET, collect_game, levels_tag, record_frame, reset_at_level
from master_thesis.environments.arc_games.levelgen import make_game, source_game_file
from master_thesis.environments.arc_games import game_module, validation_levels
from master_thesis.paths import synthetic_dir, timestamp
from master_thesis.environments.arc_games.solver_walk import SolverWalk

MIN_MOVES_LEFT = 5  # a run starts only where at least 5 moves are left: training windows had 6 states (1 + wm.num_preds) when this was set (now 8 with the rollout loss), so a run that ends sooner yields none


def load_levels(game_id):
  """
  The spec and solution of every synthetic level of a game version.

  GETS:    game_id -- a version made by levelgen, e.g. "ls20-syn30".
  DOES:    reads the version's levels.json and turns each spec back into the game's spec (game.spec_from_json).
  RETURNS: {level number: (spec, solution as a list of action ids)}.
  """
  game = game_module(game_id)
  records = json.loads((source_game_file(game_id).parent / "levels.json").read_text(encoding="utf-8"))["levels"]
  return {int(level): (game.spec_from_json(record["spec"]), record["solution"]) for level, record in records.items()}


def record_solution(env, level, actions, output_path):
  """
  Play a level's solution in the real engine and record it as one JSONL episode, like the human recordings.

  GETS:    env -- the game (levelgen.make_game); level -- 1-based game level; actions -- the solution;
           output_path -- the .jsonl file to create.
  DOES:    resets to the level, records the start frame, then every frame an action produces. The last recorded frame
           is the completion frame, which already shows the next level (arc_recording keeps it in this episode).
  RETURNS: output_path. Raises if the solution does not complete the level.
  """
  observation = reset_at_level(env, level)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open("x", encoding="utf-8") as file:  # "x": never overwrite a recording
    record_frame(file, observation, start_level=level, extra={"source": "solution"})
    for action in actions:
      observation = env.step(GameAction.from_id(action))
      record_frame(file, observation, start_level=level)
  if observation.levels_completed < 1:
    raise RuntimeError(f"level {level}: the recorded solution does not complete the level")
  return output_path


def collect_synthetic(game_id, max_runs, max_steps, seed, levels=None, name=None, rounds=1):
  """
  Record the solution and walk runs for every synthetic level until each level is covered, into one new collection folder.

  GETS:    game_id -- e.g. "ls20-syn30"; max_runs -- most runs per level; max_steps -- walk actions per run;
           seed -- base seed (run seed = seed + level * SEED_LEVEL_OFFSET + run index, as in arc_collection);
           levels -- level numbers to collect (default: all synthetic levels; ls20's real levels 1-4 can be added);
           name -- collection name without timestamp; rounds -- how often each level is covered.
  DOES:    per level: solution.jsonl, then runs that each start in a start situation no earlier run of the level has
           visited in this round (see the module docstring) and end when game.run_over says so, until every start
           situation has been visited, `rounds` times (each new round forgets the visited situations), or max_runs is
           reached. All recordings share one game (levelgen.make_game).
  RETURNS: the collection folder.
  """
  game = game_module(game_id)
  synthetic_levels = load_levels(game_id)
  levels = sorted(synthetic_levels) if levels is None else levels
  version = game_id.split("-", 1)[1]
  collection_dir = synthetic_dir(game_id) / f"{name or f'{version}_walk-reachable_{levels_tag(levels)}'}_{timestamp()}"
  collection_dir.mkdir(parents=True, exist_ok=False)  # never mix two collections
  settings = {"game_id": game_id, "levels": levels, "policy": "SolverWalk per run, seeded with the run seed: uniform over the moves that change something, any move with probability 0.1", "max_runs_per_level": max_runs, "max_steps": max_steps, "seed": seed,
              "seed_rule": f"seed + level * {SEED_LEVEL_OFFSET} + run_index", "start": "uniform over the start situations (found by the level search, >= min_moves_left moves left) no earlier run of the level has visited, via the path with the most moves left",
              "min_moves_left": MIN_MOVES_LEFT, "rounds": rounds, "level_end": "every start situation visited, rounds times (each new round forgets the visited situations), or max_runs_per_level", "run_end": "game.run_over (ls20: first life loss; tu93 / wa30: game over), level completion or max_steps"}
  (collection_dir / "collection.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

  env = make_game(game_id)  # one game for all recordings: making one per run would copy all levels of the game file every time
  for level in levels:
    spec, solution = game.real_level(level) if level <= game.NUM_REAL_LEVELS else synthetic_levels[level]  # levels.json has only the synthetic levels: the real ones come from the game file
    level_dir = collection_dir / f"level_{level}"
    record_solution(env, level, solution, level_dir / "solution.jsonl")
    search = game.LevelSearch(spec)
    starts = search.starts(MIN_MOVES_LEFT)  # where runs can start: {situation: (energy or steps left, path)}
    visited = set()  # every situation a run of this level has been in during this round (SolverWalk.visited)
    runs, round_number = 0, 1
    for run_index in range(max_runs):
      unvisited = [situation for situation in starts if situation not in visited]  # in the order found, so the draw below is reproducible
      if not unvisited and round_number < rounds:  # covered, but more rounds wanted: start over with every start situation unvisited
        round_number, visited = round_number + 1, set()
        unvisited = list(starts)
      if not unvisited:  # the level is covered (rounds times): runs from here on would only start where the data already is
        break
      run_seed = seed + level * SEED_LEVEL_OFFSET + run_index
      situation = unvisited[int(np.random.default_rng(run_seed).integers(len(unvisited)))]  # uniform over the start situations nobody has visited yet
      left, path = starts[situation]
      print(f"\n--- level {level}, run {run_index + 1} (seed={run_seed}, start {len(path)} moves from the level start, {left} energy / steps left; {len(unvisited)} of {len(starts)} start situations unvisited) ---")
      observation = reset_at_level(env, level)
      for action in path:  # replay the path once to check where it leads; collect_game replays it again before the run
        observation = env.step(GameAction.from_id(action))
      search.check_start(env, situation, observation)
      walk = SolverWalk(search, search.start_state(situation), seed=run_seed)  # starts at the situation the path leads to
      collect_game(game_id=game_id, max_steps=max_steps, seed=run_seed, mode="offline", output_path=level_dir / f"walk_seed{run_seed}.jsonl", policy_name="walk", start_level=level,
                   prefix=path, branch=search.branch(situation), env=env, stop=game.run_over, policy=walk)
      visited |= walk.visited  # the start situation and everything the walk reached from it
      runs += 1
    print(f"level {level}: {runs} runs, {len(visited)} of {len(search.situations)} situations visited (round {round_number} of {rounds})")

  print(f"\nCollection complete: {len(levels)} levels x (1 solution + up to {max_runs} walk runs) in {collection_dir}")
  return collection_dir


def main():
  parser = argparse.ArgumentParser(description="Record solutions and walk runs for the synthetic levels of a game version, until each level is covered")
  parser.add_argument("game", help="a version made by levelgen, e.g. ls20-syn30 or tu93-syn1000")
  parser.add_argument("--max-runs", type=int, default=1000, help="most runs per level; a level ends earlier once every start situation has been visited (--rounds times) (ls20 syn30, simulated: 30-722 runs)")
  parser.add_argument("--max-steps", type=int, default=500, help="maximum walk actions per run")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--rounds", type=int, default=1, help="how often each level is covered: each new round forgets the visited situations and starts runs anywhere again (tu93: 8, for about ls20's number of states; raise --max-runs with it)")
  parser.add_argument("--levels", type=int, nargs="+", default=None, help="levels to collect (default: all synthetic levels); ls20's real levels 1-4 work too, e.g. --levels 1 2 4")
  parser.add_argument("--split", choices=["train", "validation"], default=None, help="instead of --levels: the synthetic levels models train on (train), or every 50th, which none trains on (validation, games.validation_levels)")
  parser.add_argument("--name", default=None, help="collection name without timestamp; default <version>_walk-reachable_<levels>")
  args = parser.parse_args()
  if args.max_runs < 1 or args.max_steps < 1 or args.rounds < 1:
    parser.error("--max-runs, --max-steps and --rounds must be positive")
  if args.split and args.levels:
    parser.error("give --levels or --split, not both")
  levels = args.levels
  if args.split:
    validation = validation_levels(game_module(args.game))
    levels = validation if args.split == "validation" else [level for level in sorted(load_levels(args.game)) if level not in validation]
  collect_synthetic(args.game, max_runs=args.max_runs, max_steps=args.max_steps, seed=args.seed, levels=levels, name=args.name, rounds=args.rounds)


if __name__ == "__main__":
  main()
