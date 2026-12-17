"""
The ARC level pipeline: synthetic levels of real ARC-AGI-3 games, and training data on them. ls20 is the template;
every game goes through the same steps and gives the same kind of dataset.

 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
arc_games -- steps 1 to 4, for the synthetic levels (training) and the real levels (test time and evaluation only);
step 5 is training/lewm.py.

  1 LEVELS        levelgen.py draws random levels of a game (<game>.random_spec), solves them (<game>.solve, with
                  ls20_solver, wa30_solver or, for tu93, engine_search) and keeps those of about their target length
                  whose solution uses the tier's mechanic (<game>.check).
  2 GAME VERSION  levelgen.py writes $STABLEWM_HOME/arc_environments/<game>/<version>/<game>.py: the real game file
                  with the synthetic levels after the real ones, so the game's own code plays them; then it replays
                  every solution in the real engine (certify). Next to it: levels.json (specs, solutions), preview.png.
  3 RUNS          synthetic_collection.py records per level its solution, then walk runs (solver_walk) that each start
                  in a situation no earlier run of the level has been in (<game>.LevelSearch), as JSONL under
                  $STABLEWM_HOME/synthetic_data/<game>/. --split train or validation (every 50th level, validation_levels).
  4 DATASET       arc_recording.py turns the runs into datasets/<game>/syn1000_train.lance and
                  syn1000_validation.lance.
  5 TRAIN         training/lewm.py with configs/data/arc_<game>.yaml.

Commands, for wa30 (ls20 and tu93 alike):
  python -m master_thesis.environments.arc_games.levelgen --game wa30 --version syn1000 --tiers 300 350 350 --workers 100
  python -m master_thesis.environments.arc_games.synthetic_collection wa30-syn1000 --split train --name syn1000_train
  python -m master_thesis.environments.arc_games.synthetic_collection wa30-syn1000 --split validation --name syn1000_validation
  python -m master_thesis.environments.arc_games.arc_recording $STABLEWM_HOME/synthetic_data/wa30/<collection> --dataset syn1000_train

The real levels take a shorter path (steps 3-4 only; their game version is the real game):
  human runs (ARC Prize recordings, JSONL) ─────────────────────────────────────► arc_recording ─► human_l1-9.lance
  arc_collection --branch-from human_l1-9: random runs off the human runs (JSONL) ► arc_recording ─► <name>.lance

Files:
  levelgen.py                 steps 1 and 2, every game
  synthetic_collection.py     step 3 for the synthetic levels, every game
  solver_walk.py              step 3: the walk policy of the synthetic runs
  arc_collection.py           step 3 for the real levels: runs of a policy (random, Goose, PPO), also branched off
                              recorded runs; its helpers (start a game at a level, record a line) are shared
  arc_recording.py            step 4, every game and every kind of run: JSONL -> Lance
  ls20.py, tu93.py, wa30.py   one per game: layouts and tiers, solving and checking (step 1), where runs start (step 3)
  ls20_solver.py              ls20's rules rewritten in Python, and breadth-first search over them
  wa30_solver.py              wa30's rules rewritten in Python, and search over them
  engine_search.py            search on the real game engine, for tu93 (small levels, so no rewritten rules needed)

The real levels are only for test time and evaluation, never for training.

Each game holds back one mechanic from its synthetic levels, so it is only met at test time (in the later real levels):
  ls20  the shape changer   (real levels 4-7)
  tu93  the followers       (real levels 7-9)
  wa30  the thieves         (real levels 6-9)

What a game module provides (ls20.py, tu93.py, wa30.py):
  NAME, SOURCE_GAME, NUM_REAL_LEVELS, TIERS        TIERS = {tier: (shortest, longest solution)}: the levels of a tier are
                                                   spread over these solution lengths
  LENGTH_TOLERANCE                                 a candidate is kept within this many moves of its level's target length
  random_spec(rng, tier)                           one random candidate level of a tier (plain data, not yet solved)
  level_source(spec)                               its Level(...) entry, in the style of the real game file
  solve(spec)                                      a solution (list of action ids), or None
  check(spec, solution, tier)                      the mechanics the solution depends on, or None if the tier's mechanic
                                                   does not matter (the candidate is dropped)
  spec_to_json(spec), spec_from_json(data)         for levels.json
  real_level(number)                               (spec, solution) of a real level, where the collection supports it
  LevelSearch(spec)                                a level for the collection: run starts, walk moves, replay check
  run_over(observation)                            when a collection run ends
  check_real_levels()                              validates the game's solver on the real levels
"""

import importlib

GAMES = ("ls20", "tu93", "wa30")


def game_module(name):
  """The module of a game, by its name ("ls20") or any of its game ids ("tu93-syn1000")."""
  name = name.split("-", 1)[0]
  if name not in GAMES:
    raise ValueError(f"no synthetic levels for game {name}; known games: {', '.join(GAMES)}")
  return importlib.import_module(f"master_thesis.environments.arc_games.{name}")


def validation_levels(game):
  """
  The synthetic validation levels, which no model trains on (dataset syn1000_validation): every 50th of the 1000
  synthetic levels.

  GETS:    game -- a game module.
  RETURNS: the level numbers, e.g. ls20 57, 107, ..., 1007 (7 real levels first) and tu93 / wa30 59, 109, ..., 1009.
           Every 50th and not the last 20, because the levels are generated sorted by tier and solution length.
  """
  return list(range(game.NUM_REAL_LEVELS + 50, game.NUM_REAL_LEVELS + 1001, 50))
