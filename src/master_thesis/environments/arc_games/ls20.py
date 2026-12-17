"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^                            ^^^^^^^^^^^^^^^^^^^^^^^^
ls20.py -- steps 1 and 3 for ls20: layouts, tiers, solving and checking; where runs start.

ls20 for the synthetic-level pipeline (see arc_games/__init__.py): its level layouts, tiers and solver.

A level is a 12 x 12 cell grid: walls, the player, a goal that needs a certain symbol (shape, colour, rotation),
rotation crosses, colour changers, refills and push platforms. The rules are reimplemented in ls20_solver (fast
breadth-first search, validated on the real levels 1-4, every solution certified in the real engine).

Tiers (along the real level progression):
  1 -- like levels 1-2: walls, rotation cross, refills. The goal needs a different rotation than the start.
  2 -- like level 3: + colour changer and push platforms. The optimal solution must use both.
Held back: the shape changer (real levels 4-7) and the changers moving on tracks (levels 5-7), which ls20_solver lacks.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from master_thesis.environments.arc_games.ls20_solver import COLORS, GRID, NUM_SHAPES, PUSH_DIRECTIONS, ROTATIONS, Goal, LevelSpec, mechanics_used, reachable, solve as solver_solve, transition, ACTIONS

NAME = "ls20"
SOURCE_GAME = "ls20-9607627b"  # the real game; its file is copied and its 7 levels stay levels 1-7
NUM_REAL_LEVELS = 7
TIERS = {1: (12, 40), 2: (25, 50)}  # optimal solution lengths the levels are spread over; real optima: 13 (L1), 45 (L2), 39 (L3)
LENGTH_TOLERANCE = 3  # levelgen accepts a candidate within this many moves of its level's target length
TIER_MECHANICS = {1: {"rotation"}, 2: {"color", "platform"}}  # what the optimal solution must use

# sprite templates of the real game (names are obfuscated in the original)
WALL = "ihdgageizm"
PLAYER = "sfqyzhzkij"
GOAL = "rjlbuycveu"
REFILL = "npxgalaybz"
ROTATOR = "rhsxkxzdjz"
COLORER = "soyhouuebz"
PLATFORM = {"t": "lujfinsby_t", "b": "kapcaakvb_b", "l": "tihiodtoj_l", "r": "yjgargdic_r"}
PLATFORM_MOUNT = {"t": "krdypjjivz", "b": "mxfhnkdzvf", "l": "ubyunwkbpx", "r": "fesygzfqui"}  # the wall piece behind each platform direction (as in every real level)


def pixel(cell):
  """Cell (col, row) -> pixel origin (x, y) of the 5x5 cell on the 64x64 frame."""
  return 4 + 5 * cell[0], 5 * cell[1]


def lives(frame):
  """Lives left (3 at the start) in an ls20 frame [64, 64]: the HUD shows one pair of red pixels per life, right of the energy bar."""
  return int((np.asarray(frame)[61, 56:64] == 8).sum()) // 2


################
## Real levels ##
################


def spec_from_level(level, number):
  """
  Read a real Level into a LevelSpec (used to validate the solver on the real levels).

  GETS:    level -- an arcengine Level from the game file; number -- its 1-based level number (level 1 has a
           tutorial rule, see LevelSpec.first_level).
  DOES:    maps every sprite to its cell. Walls use the cell their origin falls into, exactly as the engine's
           movement check does (one real wall, in level 2, is off the grid). Refills sit 1 px inside their cell,
           platforms 1 px behind it (in their push direction).
  RETURNS: the LevelSpec. Raises ValueError for moving changers on tracks (levels 5-7), which the solver lacks.
  """
  tagged = lambda tag: [s for s in level._sprites if s.tags and tag in s.tags]
  if tagged("xfmluydglp"):
    raise ValueError("moving changers on tracks are not supported")
  as_list = lambda value: value if isinstance(value, list) else [value]
  cell = lambda x, y: ((x - 4) // 5, y // 5)
  shapes, colors, rotations = (as_list(level.get_data(key)) for key in ("kvynsvxbpi", "GoalColor", "GoalRotation"))
  platforms = {}
  for sprite in tagged("gbvqrjtaqo"):
    dcol, drow = PUSH_DIRECTIONS[sprite.name[-1]]
    platforms[cell(sprite.x + dcol, sprite.y + drow)] = sprite.name[-1]
  decrement = level.get_data("StepsDecrement")
  player = tagged(PLAYER)[0]
  return LevelSpec(
    walls={cell(s.x, s.y) for s in tagged(WALL)},
    start=cell(player.x, player.y),
    goals=[Goal(cell(g.x, g.y), shapes[i], COLORS.index(colors[i]), ROTATIONS.index(rotations[i])) for i, g in enumerate(tagged(GOAL))],
    refills=[cell(s.x - 1, s.y - 1) for s in tagged(REFILL)],
    rotators={cell(s.x, s.y) for s in tagged(ROTATOR)},
    colorers={cell(s.x, s.y) for s in tagged(COLORER)},
    shapers={cell(s.x, s.y) for s in tagged("ttfwljgohq")},
    platforms=platforms,
    start_shape=level.get_data("StartShape"),
    start_color=COLORS.index(level.get_data("StartColor")),
    start_rotation=ROTATIONS.index(level.get_data("StartRotation")),
    step_counter=level.get_data("StepCounter"),
    steps_decrement=2 if decrement is None else decrement,
    first_level=number == 1,
  )


def real_level(number):
  """(spec, optimal solution) of a real level, for the collection; raises ValueError for levels 5-7 (moving changers)."""
  from master_thesis.environments.arc_games.levelgen import load_game_module, source_game_file

  spec = spec_from_level(load_game_module(source_game_file(SOURCE_GAME)).levels[number - 1], number)
  return spec, solver_solve(spec)  # the collection replays it in the real engine, as certify does for the synthetic levels


def check_real_levels(levels=(1, 2, 3, 4)):
  """
  Validate the solver against the real game: solve real levels and replay each solution in the real engine.

  GETS:    levels -- real level numbers without moving changers (levels 5-7 have tracks).
  RETURNS: True if every solution completes its level. Rerun this after any change to ls20_solver.
  """
  from master_thesis.environments.arc_games.levelgen import certify, load_game_module, make_game, source_game_file

  module = load_game_module(source_game_file(SOURCE_GAME))
  env = make_game(SOURCE_GAME)
  all_ok = True
  for number in levels:
    spec = spec_from_level(module.levels[number - 1], number)
    solution = solver_solve(spec)
    completed = solution is not None and certify(env, number, solution)[0]
    all_ok &= completed
    print(f"real level {number}: optimal {len(solution) if solution else '-':>3} moves, mechanics {sorted(mechanics_used(spec, solution)) if solution else []} -> {'completes in the real engine' if completed else 'FAILS'}")
  return all_ok


###############
## Generation ##
###############


def random_walls(rng):
  """
  A layout in the style of the real levels: complete border, open rooms and corridors inside.

  GETS:    rng -- a random.Random.
  DOES:    scatters horizontal / vertical wall segments over the 10 x 10 interior until 30-60 interior cells are
           walls (the real levels have 35-63), then walls in every floor cell that is not connected to the largest
           floor region, so every floor cell is reachable.
  RETURNS: the set of wall cells.
  """
  walls = {(c, r) for c in range(GRID) for r in range(GRID) if c in (0, GRID - 1) or r in (0, GRID - 1)}
  walls.add((1, 10))  # covered by the bottom-left symbol box in every real level
  target = rng.randint(30, 60)
  interior = lambda cell: 0 < cell[0] < GRID - 1 and 0 < cell[1] < GRID - 1
  while sum(1 for w in walls if interior(w)) < target:
    col, row = rng.randint(1, GRID - 2), rng.randint(1, GRID - 2)
    dcol, drow = rng.choice([(1, 0), (0, 1)])
    for k in range(rng.randint(1, 5)):
      if interior((col + dcol * k, row + drow * k)):
        walls.add((col + dcol * k, row + drow * k))

  floor = {(c, r) for c in range(GRID) for r in range(GRID)} - walls
  regions, seen = [], set()
  for cell in floor:
    if cell in seen:
      continue
    region, stack = set(), [cell]
    while stack:
      current = stack.pop()
      if current in seen or current not in floor:
        continue
      seen.add(current)
      region.add(current)
      stack.extend((current[0] + dc, current[1] + dr) for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    regions.append(region)
  largest = max(regions, key=len)
  return walls | (floor - largest)


def random_spec(rng, tier):
  """
  One random candidate level of a tier (not yet checked for solvability).

  GETS:    rng; tier -- 1 or 2.
  DOES:    layout, then start, goal and objects on distinct floor cells. The goal's symbol differs from the start
           in rotation (tier 1) or in colour, and sometimes rotation (tier 2), so the changers are needed. Platforms
           sit on floor cells with a wall behind them (that wall becomes the platform's mount).
           The cell diagonally up-left of the goal stays free of objects and mounts: the goal's frame sprite has no
           tag, and the engine's per-cell check stops at it, which would hide anything listed after it.
  RETURNS: a LevelSpec.
  """
  while True:  # the real levels have 37-65 floor cells; redraw layouts that are too closed
    walls = random_walls(rng)
    floor = sorted({(c, r) for c in range(GRID) for r in range(GRID)} - walls)
    if len(floor) >= 30:
      break
  rng.shuffle(floor)
  goal_cell, start = floor.pop(), floor.pop()
  blocked = {(goal_cell[0] - 1, goal_cell[1] - 1)}
  free = [cell for cell in floor if cell not in blocked]

  shape, color, rotation = rng.randrange(NUM_SHAPES), rng.randrange(len(COLORS)), rng.randrange(len(ROTATIONS))
  if tier == 1:
    goal = Goal(goal_cell, shape, color, (rotation + rng.randint(1, 3)) % len(ROTATIONS))
  else:
    goal = Goal(goal_cell, shape, (color + rng.randint(1, 3)) % len(COLORS), (rotation + rng.choice([0, 0, 1, 2, 3])) % len(ROTATIONS))

  spec = LevelSpec(walls=walls, start=start, goals=[goal], start_shape=shape, start_color=color, start_rotation=rotation, steps_decrement=rng.choice([1, 2]))
  take = lambda: free.pop()
  if goal.rotation != rotation:
    spec.rotators = {take() for _ in range(rng.randint(1, 2))}
  if tier == 2:
    spec.colorers = {take()}
    mountable = walls - blocked  # each wall can be the mount of one platform only
    for _ in range(rng.randint(1, 3)):
      candidates = [cell for cell in free if any((cell[0] - dc, cell[1] - dr) in mountable for dc, dr in PUSH_DIRECTIONS.values())]
      if not candidates:
        break
      cell = rng.choice(candidates)
      free.remove(cell)
      direction = rng.choice([d for d, (dc, dr) in PUSH_DIRECTIONS.items() if (cell[0] - dc, cell[1] - dr) in mountable])
      spec.platforms[cell] = direction
      dcol, drow = PUSH_DIRECTIONS[direction]
      mountable.discard((cell[0] - dcol, cell[1] - drow))
  spec.refills = [take() for _ in range(rng.randint(0, 2 if tier == 1 else 3))]
  return spec


def solve(spec):
  """The optimal solution (action ids 1..4) or None; candidates whose search grows past 2 million states are dropped."""
  return solver_solve(spec, max_states=2_000_000)


def check(spec, solution, tier):
  """
  The mechanics a candidate's optimal solution uses, or None to drop the candidate.

  GETS:    spec; solution -- its optimal solution; tier.
  DOES:    the solution must use its tier's mechanics (TIER_MECHANICS), and every platform must be able to push at
           least 2 cells (the engine stops a push before the next wall or goal).
  RETURNS: the set of mechanics used, or None.
  """
  mechanics = mechanics_used(spec, solution)
  if not TIER_MECHANICS[tier] <= mechanics:
    return None
  stops = spec.walls | {goal.cell for goal in spec.goals}
  for cell, direction in spec.platforms.items():  # a useless platform
    dcol, drow = PUSH_DIRECTIONS[direction]
    if (cell[0] + dcol, cell[1] + drow) in stops or (cell[0] + 2 * dcol, cell[1] + 2 * drow) in stops:
      return None
  return mechanics


def level_source(spec):
  """
  The Python source of one Level(...) entry, in the exact style of the real game file.

  GETS:    spec -- a LevelSpec with one goal.
  DOES:    the fixed interface sprites (symbol box, frame), the goal with its decoration sprites at the same offsets
           as in the real levels, walls (mount pieces behind platforms), player and objects, listed alphabetically
           by template name like the real levels (the engine processes a cell's sprites in this order). Settings
           as the real data dict; StepsDecrement is omitted for 2, which is what the game then uses.
  RETURNS: the source text, ready to be placed inside `levels = [ ... ]`.
  """
  (goal,) = spec.goals
  gx, gy = pixel(goal.cell)
  entries = [
    ("eqatonpohu", (1, 53), ""), ("ghizzeqtoh", (1, 53), ""), ("wgmbtyhvbc", (3, 55), ".set_scale(2)"), ("xvrpzkggig", None, ""),
    (GOAL, (gx, gy), ""), ("kvynsvxbpi", (gx + 1, gy + 1), ""), ("nszegiawib", (gx - 2, gy - 2), ""), ("hoswmpiqkw", (gx - 1, gy - 1), ""), ("vjotnebuqo", (gx - 1, gy - 1), ""),
    (PLAYER, pixel(spec.start), ""),
  ]
  mounts = {}
  for cell, direction in spec.platforms.items():
    dcol, drow = PUSH_DIRECTIONS[direction]
    mounts[(cell[0] - dcol, cell[1] - drow)] = PLATFORM_MOUNT[direction]
    x, y = pixel(cell)
    entries.append((PLATFORM[direction], (x - dcol, y - drow), ""))
  entries += [(mounts.get(cell, WALL), pixel(cell), "") for cell in spec.walls]
  entries += [(REFILL, (pixel(cell)[0] + 1, pixel(cell)[1] + 1), "") for cell in spec.refills]
  entries += [(ROTATOR, pixel(cell), "") for cell in spec.rotators]
  entries += [(COLORER, pixel(cell), "") for cell in spec.colorers]

  lines = []
  for name, position, extra in sorted(entries, key=lambda e: (e[0], e[1] or (0, 0))):
    placed = "" if position is None else f".set_position({position[0]}, {position[1]})"
    lines.append(f'            sprites["{name}"].clone(){placed}{extra},')
  data = {"StepCounter": spec.step_counter, "kvynsvxbpi": goal.shape, "GoalColor": COLORS[goal.color], "GoalRotation": ROTATIONS[goal.rotation],
          "StartShape": spec.start_shape, "StartColor": COLORS[spec.start_color], "StartRotation": ROTATIONS[spec.start_rotation], "Fog": False}
  if spec.steps_decrement != 2:
    data["StepsDecrement"] = spec.steps_decrement
  data_lines = "\n".join(f'            "{key}": {value},' for key, value in data.items())
  return "    Level(\n        sprites=[\n" + "\n".join(lines) + f"\n        ],\n        grid_size=(64, 64),\n        data={{\n{data_lines}\n        }},\n    ),\n"


def spec_to_json(spec):
  """A LevelSpec as plain JSON data for levels.json: cells as lists, sets as sorted lists, platforms as [cell, direction] pairs (the order of the refills is kept: the solver's refill bitmask indexes them)."""
  data = asdict(spec)
  data.update(walls=sorted(spec.walls), rotators=sorted(spec.rotators), colorers=sorted(spec.colorers), shapers=sorted(spec.shapers),
              platforms=[[list(cell), direction] for cell, direction in spec.platforms.items()])
  return data


def spec_from_json(spec):
  """The LevelSpec of a levels.json entry (inverse of spec_to_json)."""
  cells = lambda values: {tuple(value) for value in values}
  return LevelSpec(**{**spec, "walls": cells(spec["walls"]), "start": tuple(spec["start"]), "refills": [tuple(cell) for cell in spec["refills"]],
                      "goals": [Goal(tuple(goal["cell"]), goal["shape"], goal["color"], goal["rotation"]) for goal in spec["goals"]],
                      "rotators": cells(spec["rotators"]), "colorers": cells(spec["colorers"]), "shapers": cells(spec["shapers"]),
                      "platforms": {tuple(cell): direction for cell, direction in spec["platforms"]}})


###############
## Collection ##
###############


def run_over(observation):
  """A collection run is one life on its level: it ends at the first life loss (the level would restart at its start, and with all 3 lives most of a run were such replays of the start) or when the level is completed."""
  return lives(observation.frame[-1]) < 3 or observation.levels_completed >= 1


class LevelSearch:
  """
  An ls20 level for the collection (synthetic_collection): where runs can start, and the moves a walk run can
  make (solver_walk). Same interface as engine_search.EngineLevelSearch.

  GETS:    spec -- the LevelSpec.
  DOES:    situations = ls20_solver.reachable(spec): every situation one life can reach (a cell, a symbol and the
           refills taken: the frame apart from energy and lives), each with the path that gets there with the most
           energy left, as {situation: (energy, path)}.
           A walk state is a solver state (cell, shape, color, rotation, energy, taken refills, reached goals) whose
           energy is held at full: energy only decides when a life ends, which the collector's stop condition (run_over)
           handles, while the moves that change something do not depend on it.
  """

  def __init__(self, spec):
    self.spec = spec
    self.situations = reachable(spec)

  def starts(self, min_moves_left):
    """The situations a run can start in: those reachable with at least min_moves_left moves of energy left, in BFS order."""
    return {situation: value for situation, value in self.situations.items() if value[0] // self.spec.steps_decrement >= min_moves_left}

  def start_state(self, situation):
    return (*situation[:4], self.spec.step_counter, *situation[4:])

  def situation(self, state):
    return state[:4] + state[5:]

  def outcomes(self, state):
    """{action: the state after it (energy at full), "SOLVED", or None for a wall or a goal the current symbol cannot enter}."""
    outcomes = {}
    for action in ACTIONS:
      outcome = transition(self.spec, state, action)
      outcomes[action] = outcome if outcome in (None, "SOLVED") else (*outcome[:4], self.spec.step_counter, *outcome[5:])
    return outcomes

  def branch(self, situation):
    """What the first recorded line of a run stores about its start; prefix = the replayed path, so the run's start can be rebuilt in the engine (evaluation/lewm_analysis)."""
    energy, path = self.situations[situation]
    return {"source": "reachable", "cell": list(situation[0]), "path_length": len(path), "energy": energy, "prefix": path}

  def check_start(self, env, situation, observation):
    """Raises if the replayed path did not end with the energy the solver predicts and all 3 lives (the energy bar has one yellow pixel per unit of energy, 42 at the start)."""
    start = np.asarray(observation.frame[-1])
    if int((start[61, 13:55] == 11).sum()) != self.situations[situation][0] or lives(start) != 3:
      raise RuntimeError(f"the replayed path did not end with energy {self.situations[situation][0]} and 3 lives, so the solver and the engine disagree")
