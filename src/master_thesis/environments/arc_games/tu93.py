"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^                            ^^^^^^^^^^^^^^^^^^^^^^^^
tu93.py -- steps 1 and 3 for tu93: layouts, tiers, solving and checking; where runs start.

tu93 for the synthetic-level pipeline (see arc_games/__init__.py): its level layouts, tiers and search.

The game: a maze of nodes (white) and corridors (grey). The player (blue) moves from node to node (6 px); a move into
a missing corridor is blocked but still costs a step. It must reach the exit (green) before the step counter (the bar
at the bottom) runs out. Enemies stand on nodes and face a direction (their marker pixel):
  sentries (red)        lunge one node forward when the player stops on the node in front of them
  patrollers (orange)   move one node per player move, straight on; where the corridor ends they turn around
  followers (dark red)  copy the player's moves (with a delay) once it stops two nodes in front of them  -- held back
Whoever arrives on a node removes what stands there: the player removes an enemy by stepping onto it, an enemy the
player by moving onto it.

Synthetic levels look like the real ones. The real levels 1-9 have mazes of 12-33 nodes on 3 x 7 to 7 x 8 node grids
(42-89 % of the grid), drawn as long winding corridors with 2-6 dead ends and 1-6 loops, the exit mostly at the node
farthest from the start, step counters of 20-60 and grids of 39-51 px. Every synthetic maze is new: a depth-first
random walk over the grid (which gives long corridors and few dead ends) plus a few loops.
Tiers (along the real level progression):
  1 -- maze only (like level 1)
  2 -- + 1-4 sentries (like levels 2-3); they must change the shortest solution (a detour, or the player removes one)
  3 -- + 1-4 patrollers and 0-3 sentries (like levels 4-6); the patrollers must change the shortest solution
Held back: the followers (real levels 7-9).
Solved by breadth-first search on the real engine (engine_search): the solutions are shortest ones. On the real levels
1-6 they match the best human runs (shortest 18, 10, 19, 17, 29, 28 moves; best human 18, 12, 19, 17, 29, 39).
"""

from __future__ import annotations

import functools

import numpy as np

from master_thesis.environments.arc_games.levelgen import load_game_module, source_game_file
from master_thesis.environments.arc_games.engine_search import EngineLevelSearch, level_from_source, one_level_game, play, run_over, search  # noqa: F401 (run_over is part of the game interface)

NAME = "tu93"
SOURCE_GAME = "tu93-0768757b"  # the real game; its file is copied and its 9 levels stay levels 1-9
NUM_REAL_LEVELS = 9
CLASS_NAME = "Tu93"
ACTIONS = (1, 2, 3, 4)
TIERS = {1: (8, 25), 2: (8, 25), 3: (12, 30)}  # shortest solution lengths the levels are spread over; real: 18 (L1), 10 and 19 (L2-3), 17, 29 and 28 (L4-6)
LENGTH_TOLERANCE = 3  # levelgen accepts a candidate within this many moves of its level's target length

# sprite templates and tags of the real game (names are obfuscated in the original)
PLAYER, EXIT, SENTRY, PATROLLER = "0016ihgrljrgpq", "0014mzhhvzrazi", "0018rquzkxccdu", "0019zkgjxlirss"
MAZE_TAG, SENTRY_TAG, PATROLLER_TAG = "0005uvnhiglpvh", "0001haidilggfh", "0020npxxteirsg"
MAZE = "synmaze"  # name of a synthetic level's maze sprite (each real level has its own maze template)
NODE = 6  # pixels from node to node; a node is a 3 x 3 block, the corridor to its neighbour the 3 x 3 block after it
HEADINGS = {0: (-1, 0), 90: (0, 1), 180: (1, 0), 270: (0, -1)}  # rotation -> (row, column) step: up (ACTION1), right (ACTION4), down (ACTION2), left (ACTION3)
STEP_COUNTERS = (20, 30, 35, 50, 50, 50, 60)  # drawn from; real levels: 50, 50, 35, 20, 50, 60, 30, 50, 50


@functools.cache
def real_game():
  """The real game file as a module (its sprite templates, Level class and real levels)."""
  return load_game_module(source_game_file(SOURCE_GAME))


def hidden(game):
  """What tu93 keeps outside its sprites: the move phase (0 between actions) and the followers' queues of moves still to copy."""
  return game.kdkehgjrzq, sorted((sprite.name, sprite.x, sprite.y, tuple(moves)) for sprite, moves in game.ylmdnwbdyy.items())


def steps_left(game):
  return game.ksulgrfyqx.current_steps


def start_game(spec):
  """A one-level game at the start of the level a spec describes, built from its emitted source (so it is exactly the written level)."""
  return one_level_game(real_game(), CLASS_NAME, level_from_source(real_game(), level_source(spec)))


################
## Real levels ##
################


def real_level(number):
  raise ValueError("the real tu93 levels are only for test time and evaluation: record them from human runs (arc_recording) and branch off them (arc_collection --branch-from)")


def check_real_levels(levels=(1, 2, 3, 4, 5, 6)):
  """
  Validate the search on the real levels without followers: solve each by breadth-first search on the engine and replay the solution in the real game.

  RETURNS: True if every solution completes its level.
  """
  from master_thesis.environments.arc_games.levelgen import certify, make_game

  env, all_ok = make_game(SOURCE_GAME), True
  for number in levels:
    solution = search(one_level_game(real_game(), CLASS_NAME, real_game().levels[number - 1]), ACTIONS, hidden, steps_left)[0]
    completed = solution is not None and certify(env, number, solution)[0]
    all_ok &= completed
    print(f"real level {number}: shortest {len(solution) if solution else '-':>3} moves -> {'completes in the real engine' if completed else 'FAILS'}")
  return all_ok


###############
## Generation ##
###############


def random_spec(rng, tier):
  """
  One random candidate level of a tier (not yet solved).

  GETS:    rng -- a random.Random; tier -- 1, 2 or 3.
  DOES:    a maze on a 3-7 x 5-8 node grid with 45-90 % of the grid's nodes (at least 12): a depth-first random walk
           from a random node (it goes on from its newest node while it can and backs up when stuck, which draws long
           winding corridors), then 1-6 extra corridors between neighbouring nodes (loops). The start is a random node,
           facing along one of its corridors; the exit a random node at least 70 % of the farthest distance away.
           Enemies stand on other nodes, each facing along one of its corridors (a patroller facing a wall would walk
           off the maze). The maze is placed roughly centred in a 39-51 px grid, as in the real levels.
  RETURNS: the spec, plain JSON data: nodes [[row, col]], edges [[[row, col], [row, col]]], start, start_rotation,
           exit, sentries / patrollers [[row, col, rotation]], origin [x, y] (the maze's top-left pixel), grid_size,
           step_counter.
  """
  rows, cols = rng.randint(3, 7), rng.randint(5, 8)
  grid = [(r, c) for r in range(rows) for c in range(cols)]
  wanted = max(12, round(rng.uniform(0.45, 0.9) * len(grid)))
  first = rng.choice(grid)
  nodes, taken, edges, stack = [first], {first}, set(), [first]
  while len(nodes) < wanted and stack:
    r, c = stack[-1]
    options = [(r + dr, c + dc) for dr, dc in HEADINGS.values() if 0 <= r + dr < rows and 0 <= c + dc < cols and (r + dr, c + dc) not in taken]
    if not options:
      stack.pop()
      continue
    node = rng.choice(options)
    nodes.append(node)
    taken.add(node)
    edges.add(tuple(sorted(((r, c), node))))
    stack.append(node)
  loops = sorted({(a, b) for a in nodes for b in ((a[0] + 1, a[1]), (a[0], a[1] + 1)) if b in taken} - edges)  # neighbouring nodes without a corridor
  rng.shuffle(loops)
  edges |= set(loops[:rng.randint(1, 6)])

  top, left = min(r for r, _ in nodes), min(c for _, c in nodes)  # the maze sprite spans exactly its nodes
  nodes = [(r - top, c - left) for r, c in nodes]
  edges = sorted(((a[0] - top, a[1] - left), (b[0] - top, b[1] - left)) for a, b in edges)
  neighbours = {node: set() for node in nodes}
  for a, b in edges:
    neighbours[a].add(b)
    neighbours[b].add(a)
  facing = lambda node: rng.choice([rotation for rotation, (dr, dc) in HEADINGS.items() if (node[0] + dr, node[1] + dc) in neighbours[node]])

  start = rng.choice(nodes)
  distance, queue = {start: 0}, [start]  # breadth-first distances from the start, in nodes
  for node in queue:
    for neighbour in sorted(neighbours[node]):
      if neighbour not in distance:
        distance[neighbour] = distance[node] + 1
        queue.append(neighbour)
  farthest = max(distance.values())
  exit_node = rng.choice([node for node in nodes if node != start and distance[node] >= 0.7 * farthest])
  start_rotation = facing(start)

  free = [node for node in nodes if node not in (start, exit_node)]
  rng.shuffle(free)
  sentry_count, patroller_count = {1: (0, 0), 2: (rng.randint(1, 4), 0), 3: (rng.randint(0, 3), rng.randint(1, 4))}[tier]
  sentries = [[*node, facing(node)] for node in (free.pop() for _ in range(sentry_count))]
  patrollers = [[*node, facing(node)] for node in (free.pop() for _ in range(patroller_count))]

  height, width = NODE * (max(r for r, _ in nodes) + 1) - 3, NODE * (max(c for _, c in nodes) + 1) - 3
  grid_size = rng.randint(max(39, max(height, width) + 4), 51)
  origin = [min(max(1, (grid_size - width) // 2 + rng.randint(-2, 2)), grid_size - width - 1), min(max(1, (grid_size - height) // 2 + rng.randint(-2, 2)), grid_size - height - 1)]
  return {"nodes": [list(node) for node in nodes], "edges": [[list(a), list(b)] for a, b in edges], "start": list(start), "start_rotation": start_rotation, "exit": list(exit_node),
          "sentries": sentries, "patrollers": patrollers, "origin": origin, "grid_size": grid_size, "step_counter": rng.choice(STEP_COUNTERS)}


def solve(spec):
  """A shortest solution (action ids 1..4) by breadth-first search on the engine, or None."""
  return search(start_game(spec), ACTIONS, hidden, steps_left)[0]


def check(spec, solution, tier):
  """
  The mechanics a candidate's shortest solution depends on, or None to drop the candidate.

  GETS:    spec; solution -- its shortest solution; tier.
  DOES:    an enemy kind matters if the solution removes one of them, or if the level without them has a shorter
           solution (they force a detour). Tier 2 needs the sentries to matter, tier 3 the patrollers.
  RETURNS: the set of mechanics ("maze", "sentry", "patroller"), or None.
  """
  end = start_game(spec)
  for action in solution:
    end = play(end, action)
  mechanics = {"maze"}
  for kind, key, tag in (("sentry", "sentries", SENTRY_TAG), ("patroller", "patrollers", PATROLLER_TAG)):
    if not spec[key]:
      continue
    removed = len(end.current_level.get_sprites_by_tag(tag)) < len(spec[key])
    without = solve({**spec, key: []})
    if removed or without is None or len(without) < len(solution):
      mechanics.add(kind)
  return mechanics if {1: set(), 2: {"sentry"}, 3: {"patroller"}}[tier] <= mechanics else None


def level_source(spec):
  """
  The Python source of one Level(...) entry, in the style of the real game file.

  GETS:    spec -- see random_spec.
  DOES:    draws the maze sprite (nodes 0 = white, corridors 2 = grey, -1 transparent) and lists it first, then the
           exit, player and enemies by template name, like the real levels; rotations as .set_rotation (omitted for 0).
  RETURNS: the source text, ready to be placed inside `levels = [ ... ]`.
  """
  rows, cols = max(r for r, _ in spec["nodes"]) + 1, max(c for _, c in spec["nodes"]) + 1
  pixels = np.full((NODE * rows - 3, NODE * cols - 3), -1)
  for r, c in spec["nodes"]:
    pixels[NODE * r:NODE * r + 3, NODE * c:NODE * c + 3] = 0
  for (r1, c1), (r2, c2) in spec["edges"]:  # the corridor block between two neighbouring nodes
    r, c = min(r1, r2), min(c1, c2)
    if r1 == r2:
      pixels[NODE * r:NODE * r + 3, NODE * c + 3:NODE * c + 6] = 2
    else:
      pixels[NODE * r + 3:NODE * r + 6, NODE * c:NODE * c + 3] = 2
  x, y = spec["origin"]
  place = lambda node: (x + NODE * node[1], y + NODE * node[0])
  entries = [(EXIT, place(spec["exit"]), 0), (PLAYER, place(spec["start"]), spec["start_rotation"])]
  entries += [(SENTRY, place(enemy), enemy[2]) for enemy in spec["sentries"]] + [(PATROLLER, place(enemy), enemy[2]) for enemy in spec["patrollers"]]

  maze_rows = "\n".join("                    [" + ", ".join(str(value) for value in row) + "]," for row in pixels.tolist())
  lines = [f'            Sprite(\n                pixels=[\n{maze_rows}\n                ],\n                name="{MAZE}",\n                visible=True,\n                collidable=True,\n                tags=["{MAZE_TAG}"],\n                layer=-1,\n            ).set_position({x}, {y}),']
  for name, (px, py), rotation in sorted(entries):
    lines.append(f'            sprites["{name}"].clone().set_position({px}, {py})' + (f".set_rotation({rotation})" if rotation else "") + ",")
  size = spec["grid_size"]
  return "    Level(\n        sprites=[\n" + "\n".join(lines) + f'\n        ],\n        grid_size=({size}, {size}),\n        data={{\n            "StepCounter": {spec["step_counter"]},\n        }},\n    ),\n'


def spec_to_json(spec):
  return spec  # already plain JSON data


def spec_from_json(spec):
  return spec


###############
## Collection ##
###############


class LevelSearch(EngineLevelSearch):
  """A tu93 level for the collection: every reachable situation, found by breadth-first search on the engine (see engine_search.EngineLevelSearch)."""

  def __init__(self, spec):
    super().__init__(start_game(spec), ACTIONS, hidden, steps_left)
