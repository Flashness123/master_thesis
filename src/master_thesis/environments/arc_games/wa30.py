"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^                            ^^^^^^^^^^^^^^^^^^^^^^^^
wa30.py -- steps 1 and 3 for wa30: layouts, tiers, solving and checking; where runs start.

wa30 for the synthetic-level pipeline (see arc_games/__init__.py): its level layouts, tiers and solving.

The game: a 16 x 16 field of 4-px cells. The player (green) walks one cell per move and faces where it walks; ACTION5
picks up the box in front of it (the box then moves with the player, which keeps its facing) or puts it down. The
level is completed when every box (blue) lies in a target zone (blue frame) and nobody carries it; the step counter
(the bar at the bottom) limits the actions. Helpers (orange) walk to a free box, pick it up and carry it into a target
zone by themselves, one cell per action of the player. Walls (black) block everyone; barriers (hatched) block the
player but not a carried box, so the player can hand a box across to a helper on the other side.
Thieves (purple) carry boxes away to their own zones -- held back.

Synthetic levels look like the real ones. The real levels 1-5: an open field with 3-7 boxes, one target zone holding
3-8 boxes (or several one- and two-cell zones), 0-3 helpers; level 3 splits the field with a full barrier column (zone
and helper on the far side, boxes on the near side and on the barrier), level 4 encloses player and boxes in a barrier
ring (zones and helpers outside), level 5 has a wall line with a doorway (zone and helper on the far side). Their step
counters (70-200) leave about 20-30% of the solution length spare (level 1: far more), so a synthetic level gets its
counter from its solution (solve).
Tiers (along the real level progression):
  1 -- 2-4 boxes on an open field (like level 1)
  2 -- + 1-2 helpers, 3-6 boxes (like level 2); a helper must carry a box in the solution
  3 -- a barrier column or row, a barrier ring, or a wall line with a doorway (like levels 3-5), 3-6 boxes; behind
       barriers the solution must hand a box to a helper, a wall line must make the solution longer
Held back: the thieves (real levels 6-9).
Searched on wa30's rules rewritten in Python (wa30_solver: validated move by move against the engine on about two
million moves; 1-40 us per move, the engine 2-3 ms), guided by an estimate of the actions still needed (SEARCHES). The
levels are too large for a breadth-first search, so a solution is not always a shortest one. On the real levels 1-4 it
finds 26, 54, 80 and 55 actions (best human runs 35, 49, 76, 66); real level 5 (6 boxes far behind a doorway) is
beyond its limit, so synthetic levels of that size are dropped.
"""

from __future__ import annotations

import functools

from master_thesis.environments.arc_games import wa30_solver
from master_thesis.environments.arc_games.engine_search import level_from_source, one_level_game, run_over  # noqa: F401 (run_over is part of the game interface)
from master_thesis.environments.arc_games.levelgen import load_game_module, source_game_file

NAME = "wa30"
SOURCE_GAME = "wa30-ee6fef47"  # the real game; its file is copied and its 9 levels stay levels 1-9
NUM_REAL_LEVELS = 9
CLASS_NAME = "Wa30"
ACTIONS = (1, 2, 3, 4, 5)
TIERS = {1: (28, 52), 2: (35, 58), 3: (40, 85)}  # solution lengths the levels are spread over; random candidates: tier 1 27-55, tier 2 34-54, tier 3 37-106 (search); real (search): 26 (L1), 56 (L2), 80 and 82 (L3-4)
LENGTH_TOLERANCE = 6  # levelgen accepts a candidate within this many actions of its level's target length; wider
# than ls20 / tu93 (3), since a wa30 candidate costs seconds to search and the guided search's lengths vary more
SEARCHES = ((1.0, 300_000), (2.0, 100_000), (10.0, 100_000))  # (weight of the estimate, most states) per try, in order; a candidate no try solves is dropped.
# Weight 1 finds the shortest solutions (real levels 1, 2, 4: 26, 54, 55 actions; weight 2: 26, 56, 82); where it runs
# out of states (real level 3), weight 2 still finds one (80); where that gets lost (a wall line: the player waits for a
# helper behind the doorway), the almost greedy weight 10. A breadth-first search (shortest solutions) does not finish:
# a million states hold no solution even on real level 1.
SEARCH_STEPS = 250  # the step counter candidates are searched with; the level then gets one of STEP_COUNTERS (solve)
STEP_COUNTERS = (50, 70, 100, 125, 150, 200, 250)  # real levels 1-5: 200, 70, 100, 100, 125
START_SITUATIONS = 100_000  # collection: run starts are drawn from the first 100,000 states the search finds (weight SEARCHES[0])

# sprite templates and tags of the real game (names are obfuscated in the original)
PLAYER, BOX, HELPER, WALL, BARRIER = "wppuejnwhl", "pktgsotzmw", "byigobxzpg", "uasmnkbzmm", "pmargquscu"
PLAYER_TAG, BOX_TAG, HELPER_TAG = "wbmdvjhthc", "geezpjgiyd", "kdweefinfi"
ZONES = {(1, 1): "xxmzyqktqy", (2, 1): "wkmuwhjqyo", (1, 2): "ofwegeqknn", (3, 1): "jigtxgzhwt", (2, 2): "ghklglzjuf", (2, 3): "doijajrgdi", (4, 2): "vikkhnsrzd", (2, 4): "ktghqrydvd", (3, 3): "peimznrlqd"}  # target zone templates by (width, height) in cells
CELL = 4  # pixels per cell


@functools.cache
def real_game():
  """The real game file as a module (its sprite templates, Level class and real levels)."""
  return load_game_module(source_game_file(SOURCE_GAME))


def start_game(spec):
  """A one-level game at the start of the level a spec describes, built from its emitted source (so it is exactly the written level)."""
  return one_level_game(real_game(), CLASS_NAME, level_from_source(real_game(), level_source(spec)))


def find_solution(level, start):
  """A solution (action ids 1..5) of a level (wa30_solver.from_game) by the guided search on the rules, one try per entry of SEARCHES, or None."""
  guide = wa30_solver.estimate(level, start)
  for weight, max_situations in SEARCHES:
    solution = wa30_solver.search(level, start, guide, weight, max_situations)[0]
    if solution is not None:
      return solution
  return None


################
## Real levels ##
################


def real_level(number):
  raise ValueError("the real wa30 levels are only for test time and evaluation: record them from human runs (arc_recording) and branch off them (arc_collection --branch-from)")


def check_real_levels(levels=(1, 2, 3, 4)):
  """
  Validate the solver on the real levels: solve each (wa30_solver) and replay the solution in the real game.

  RETURNS: True if every solution completes its level. Level 5 (6 boxes far behind a doorway) is beyond the search:
           no solution within 1.5 million states, at weights 3, 5 and 10 either.
  """
  from master_thesis.environments.arc_games.levelgen import certify, make_game

  env, all_ok = make_game(SOURCE_GAME), True
  for number in levels:
    solution = find_solution(*wa30_solver.from_game(one_level_game(real_game(), CLASS_NAME, real_game().levels[number - 1])))
    completed = solution is not None and certify(env, number, solution)[0]
    all_ok &= completed
    print(f"real level {number}: found {len(solution) if solution else '-':>3} actions -> {'completes in the real engine' if completed else 'FAILS'}")
  return all_ok


###############
## Generation ##
###############


def random_spec(rng, tier):
  """
  One random candidate level of a tier (not yet solved).

  GETS:    rng -- a random.Random; tier -- 1, 2 or 3.
  DOES:    the layout (tier 3, like real levels 3-5, one of):
             barrier line -- a full barrier column or row at cell 4-11; the zones and 1-2 helpers on one side, the
                             player and the boxes on the other or on the barriers
             barrier ring -- a ring of barriers around a 5-7 x 5-7 room; player and boxes inside or on the ring, the
                             zones and 1-3 helpers outside
             wall line    -- a full wall column or row with a 2-cell doorway; the zones and 1 helper on one side, the
                             player and the boxes on the other
           then the target zones: usually one zone holding 0-3 more boxes than there are (templates of 1-9 cells),
           sometimes several one- and two-cell zones holding exactly the boxes, as in real level 4. Boxes, player and
           helpers on free cells (boxes not in a zone). Objects stay in rows 0-14 (row 15 lies under the step bar).
  RETURNS: the spec, plain JSON data (cells as [x, y]): player, boxes, zones [[x, y, template]], helpers, walls,
           barriers, layout, step_counter (SEARCH_STEPS until solve sets the level's own).
  """
  while True:  # redraw when the objects do not fit
    box_count = rng.randint(2, 4) if tier == 1 else rng.randint(3, 6)
    layout = "open" if tier < 3 else rng.choice(["barrier line", "barrier ring", "wall line"])
    field = [(x, y) for y in range(15) for x in range(16)]
    walls, barriers = [], []
    player_side, zone_side = field, field  # where the player / the zones and helpers may go
    if layout in ("barrier line", "wall line"):
      vertical, at = rng.random() < 0.5, rng.randint(4, 11)
      line = [(at, i) if vertical else (i, at) for i in range(16)]
      if layout == "wall line":
        door = rng.randint(1, 13)
        walls = [cell for i, cell in enumerate(line) if i not in (door, door + 1)]
      else:
        barriers = line
      sides = [[cell for cell in field if cell[0 if vertical else 1] < at], [cell for cell in field if cell[0 if vertical else 1] > at]]
      rng.shuffle(sides)
      player_side, zone_side = sides
    elif layout == "barrier ring":
      width, height = rng.randint(5, 7), rng.randint(5, 7)
      left, top = rng.randint(1, 15 - width), rng.randint(1, 14 - height)
      barriers = [(x, y) for x in range(left, left + width) for y in range(top, top + height) if x in (left, left + width - 1) or y in (top, top + height - 1)]
      player_side = [(x, y) for x in range(left + 1, left + width - 1) for y in range(top + 1, top + height - 1)]
      zone_side = [cell for cell in field if not (left <= cell[0] < left + width and top <= cell[1] < top + height)]
    blocked = set(walls) | set(barriers)

    if rng.random() < 0.75:
      sizes = [rng.choice([size for size in ZONES if box_count <= size[0] * size[1] <= box_count + 3] or [(3, 3)])]
    else:
      sizes, left_over = [], box_count
      while left_over:
        sizes.append(rng.choice([size for size in ZONES if size[0] * size[1] <= min(2, left_over)]))
        left_over -= sizes[-1][0] * sizes[-1][1]
    zones, zone_cells = [], set()
    for width, height in sizes:
      places = [(x, y) for x, y in zone_side if all((x + i, y + j) in zone_side and (x + i, y + j) not in blocked | zone_cells for i in range(width) for j in range(height))]
      if not places:
        break
      x, y = rng.choice(places)
      zones.append([x, y, ZONES[(width, height)]])
      zone_cells |= {(x + i, y + j) for i in range(width) for j in range(height)}
    if len(zones) < len(sizes):
      continue

    used = set()
    free = lambda cells: [cell for cell in cells if cell not in blocked and cell not in zone_cells and cell not in used]
    box_cells = [cell for cell in (field if layout == "open" else player_side + barriers) if cell not in zone_cells]  # boxes start on the player's side or on the barriers, as in real levels 3-5
    helper_count = rng.randint(*{"open": (0, 0) if tier == 1 else (1, 2), "barrier line": (1, 2), "barrier ring": (1, 3), "wall line": (1, 1)}[layout])
    if len(box_cells) < box_count or len(free(player_side)) < box_count + 1 or len(free(zone_side)) < helper_count:
      continue
    boxes = rng.sample(box_cells, box_count)
    used |= set(boxes)
    player = rng.choice(free(player_side))
    used.add(player)
    helpers = rng.sample(free(zone_side), helper_count)
    return {"player": list(player), "boxes": [list(cell) for cell in boxes], "zones": zones, "helpers": [list(cell) for cell in helpers],
            "walls": [list(cell) for cell in walls], "barriers": [list(cell) for cell in barriers], "layout": layout, "step_counter": SEARCH_STEPS}


def solve(spec):
  """
  A solution of a candidate, and the level's step counter.

  GETS:    spec -- see random_spec.
  DOES:    searches with the counter at SEARCH_STEPS (find_solution); then sets spec["step_counter"] like the real
           levels: the smallest of STEP_COUNTERS that leaves at least 20% of the solution length spare. The rules
           read the counter only at 0, so the solution still completes the level.
  RETURNS: the solution (action ids 1..5), or None (no try of SEARCHES found one, or it is too long for any counter).
  """
  solution = find_solution(*wa30_solver.from_game(start_game({**spec, "step_counter": SEARCH_STEPS})))
  counters = [counter for counter in STEP_COUNTERS if solution is not None and counter >= 1.2 * len(solution)]
  if not counters:
    return None
  spec["step_counter"] = counters[0]
  return solution


def check(spec, solution, tier):
  """
  The mechanics a candidate's solution depends on, or None to drop the candidate.

  GETS:    spec; solution; tier.
  DOES:    replays the solution on the rules (wa30_solver) and notes whether a helper carries a box ("helper") and whether a box
           the player carried is later carried by a helper ("handover", across barriers). A wall line matters
           ("wall") if the level without its walls has a solution at least 3 actions shorter.
           Tier 2 needs "helper"; tier 3 needs "handover" behind barriers, "wall" behind a wall line.
  RETURNS: the set of mechanics ("box", "helper", "handover", "wall"), or None.
  """
  level, state = wa30_solver.from_game(start_game(spec))
  mechanics, carried_by_player = {"box"}, set()
  for action in solution:
    state = wa30_solver.step(level, state, action)[0]
    for box, carrier in enumerate(state[4]):  # carriers: -1 nobody, 0 the player, 1 + i helper i
      if carrier == 0:
        carried_by_player.add(box)
      elif carrier > 0:
        mechanics.add("helper")
        if box in carried_by_player:
          mechanics.add("handover")
  if spec["walls"]:
    without = solve({**spec, "walls": []})
    if without is not None and len(without) + 3 <= len(solution):
      mechanics.add("wall")
  needed = {1: set(), 2: {"helper"}, 3: {"wall"} if spec["layout"] == "wall line" else {"handover"}}[tier]
  return mechanics if needed <= mechanics else None


def level_source(spec):
  """
  The Python source of one Level(...) entry, in the style of the real game file.

  GETS:    spec -- see random_spec.
  DOES:    one line per sprite (cell -> pixel position), listed by template name like the real levels.
  RETURNS: the source text, ready to be placed inside `levels = [ ... ]`.
  """
  entries = [(PLAYER, spec["player"])] + [(BOX, cell) for cell in spec["boxes"]] + [(name, [x, y]) for x, y, name in spec["zones"]]
  entries += [(HELPER, cell) for cell in spec["helpers"]] + [(WALL, cell) for cell in spec["walls"]] + [(BARRIER, cell) for cell in spec["barriers"]]
  lines = [f'            sprites["{name}"].clone().set_position({CELL * x}, {CELL * y}),' for name, (x, y) in sorted(entries)]
  return "    Level(\n        sprites=[\n" + "\n".join(lines) + f'\n        ],\n        grid_size=(64, 64),\n        data={{\n            "StepCounter": {spec["step_counter"]},\n        }},\n    ),\n'


def spec_to_json(spec):
  return spec  # already plain JSON data


def spec_from_json(spec):
  return spec


###############
## Collection ##
###############


class LevelSearch:
  """
  A wa30 level for the collection (synthetic_collection): where runs can start, and the moves a walk run can make
  (solver_walk). Same interface as ls20.LevelSearch and engine_search.EngineLevelSearch.

  GETS:    spec -- the level (see random_spec).
  DOES:    searches the level once on the rules (wa30_solver), guided like the generation (weight SEARCHES[0]),
           without stopping at the solution, until START_SITUATIONS states are known: the levels are too large to
           list every reachable state, and the guided search reaches the whole way from the start to the solved level.
           situations = {state: (steps left, path)}, with the path that reaches the state as the search last found it.
           A state is a situation: the rules keep no counter (see wa30_solver).
  """

  def __init__(self, spec):
    self.level, start = wa30_solver.from_game(start_game(spec))
    parents = wa30_solver.search(self.level, start, wa30_solver.estimate(self.level, start), SEARCHES[0][0], START_SITUATIONS, until_solved=False)[1]
    self.situations = {}
    for state in parents:  # in the order found
      path = wa30_solver.path(parents, state)
      self.situations[state] = (self.level.step_counter - len(path), path)

  def starts(self, min_moves_left):
    """The situations a run can start in: those with at least min_moves_left steps left, in the order found."""
    return {state: value for state, value in self.situations.items() if value[0] >= min_moves_left}

  def start_state(self, situation):
    return situation

  def situation(self, state):
    return state

  def outcomes(self, state):
    """{action: the state after it, "SOLVED", or None if nothing changes (a blocked move or an empty pick-up while no helper moves)}."""
    outcomes = {}
    for action in ACTIONS:
      child, won = wa30_solver.step(self.level, state, action)
      outcomes[action] = "SOLVED" if won else None if child == state else child
    return outcomes

  def branch(self, situation):
    """What the first recorded line of a run stores about its start; prefix = the replayed path, so the start can be rebuilt (evaluation/lewm_analysis)."""
    steps, path = self.situations[situation]
    return {"source": "searched", "path_length": len(path), "steps_left": steps, "prefix": path}

  def check_start(self, env, situation, observation):
    """Raises if the real game, after replaying the start's path, is not in that state with those steps left (the rules and the engine disagree)."""
    if wa30_solver.from_game(env._game)[1] != situation or env._game.kuncbnslnm.current_steps != self.situations[situation][0]:
      raise RuntimeError(f"the replayed path did not lead to its state with {self.situations[situation][0]} steps left, so wa30_solver and the engine disagree")
