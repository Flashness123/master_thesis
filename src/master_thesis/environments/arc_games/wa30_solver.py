"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^                            ^^^^^^^^^^^^^^^^^^^^^^^^
wa30_solver.py -- steps 1 and 3 for wa30: the rules and the search behind solving and the run starts.

wa30's rules rewritten in plain Python, and a search over them, instead of searching through the real
engine (engine_search: about 2-3 ms per move, mostly copying the game). Measured per move: about 1 us without helpers
(like ls20_solver), 15-40 us with helpers (their path searches).

The rules follow Wa30.step() in the original game file, step by step (obfuscated names in brackets):
  the player's action (yygfcvqoyx)
    ACTION1-4   not carrying: turn to the direction, then step if the cell is free (no wall, no barrier, nobody there);
                carrying: the player and its box step together if both cells are free (the box may cross barriers,
                the player not), without turning
    ACTION5     carrying: put the box down; else pick up the box in front (also from a helper, who then lets go)
  then every helper in the level's order (ynmgxjqkgh)
    carrying    its box lies in a zone: let go; else one step along the game's path search to a place where the
                box is in a zone (cyjrduhzmz)
    not         a free box next to it (not carried, not in a zone): pick it up, and no later helper moves in this
                action; else one step along the path search to a cell next to such a box (czrprbohhe)
  then the level is won if every box lies in a zone and nobody carries it; else lost if the step counter is at 0.
The path searches are the game's: breadth first, neighbours in the order left, right, up, down, the first goal found
wins; helpers move one after the other, so a later helper sees where the earlier ones went. Thieves (held back from
the synthetic levels) are not implemented; a level with thieves raises.
Every action uses one step of the counter, and the rules read the counter only at 0, so a state leaves it out (the
search counts the actions).

Cells are numbered on a padded grid (two cells of margin around the 16 x 16 field), so a neighbour is an index
offset. A state is (player, facing, boxes, helpers, carriers): cell indices, the facing in degrees, boxes and helpers
in the level's sprite order (which the helpers' order and the pick-up order depend on), and per box who carries it
(-1 nobody, 0 the player, 1 + i helper i).

Not trusted on its own, like ls20_solver: every solution is replayed in the real engine (levelgen.certify), and the
collection checks each run's start against the engine. Validated against the engine move by move: random walks (some
along a solution first) on the real levels 1-5 and 246 random synthetic levels of all tiers, about two million moves
(180,000 with the player carrying, 1,300 boxes taken from a helper, 25,000 helper pick-ups), no difference in any state.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass

CELL = 4  # pixels per cell
SIDE = 20  # cells per row of the padded grid: x and y from -2 to 17
LEFT, RIGHT, UP, DOWN = -1, 1, -SIDE, SIDE
NEIGHBOURS = (LEFT, RIGHT, UP, DOWN)  # the order of the game's path searches (x - 4, x + 4, y - 4, y + 4)
MOVES = {1: UP, 2: DOWN, 3: LEFT, 4: RIGHT}  # ACTION1-4
FACING = {UP: 0, RIGHT: 90, DOWN: 180, LEFT: 270}  # the player's rotation after a step without a box (pjedoipwee)
FRONT = {0: UP, 180: DOWN, 90: RIGHT}  # the cell in front of the player by rotation; any other rotation faces left (vwiozbtqgi)
PLAYER_TAG, BOX_TAG, HELPER_TAG, THIEF_TAG = "wbmdvjhthc", "geezpjgiyd", "kdweefinfi", "ysysltqlke"


def cell_index(x, y):
  """Pixel position -> cell index on the padded grid."""
  return (x // CELL + 2) + (y // CELL + 2) * SIDE


@dataclass(frozen=True)
class Level:
  """
  What never changes in a level.

  GETS:    walls -- per cell index, True where something collidable never moves (walls, the field's border);
           barriers -- cells the player and the helpers cannot enter (a carried box can); zone -- cells where a box
           lies in a target zone; step_counter -- actions available; area -- per cell index, which connected area of
           cells without walls and barriers it belongs to (-1 for walls and barriers). A helper's path search can
           only enter cells of its own area (people and boxes block more cells, never fewer), so a helper whose area
           holds no goal does not need to search.
  """
  walls: tuple
  barriers: frozenset
  zone: frozenset
  step_counter: int
  area: tuple


def from_game(game):
  """
  A level and its start state, read from the real game at the level's start.

  GETS:    game -- a wa30 game object at the start of a level (engine_search.one_level_game).
  DOES:    reads the game's own sets, so the rules start from exactly what the engine uses: its collidable positions
           (pkbufziase) without the player, boxes and helpers are the walls, its barrier positions (qthdiggudy) the
           barriers, its zone pixels (wyzquhjerd) the zone cells. Positions that are not on the 4-pixel grid are left
           out: no player, box or helper can ever be there.
  RETURNS: (Level, state).
  """
  level = game.current_level
  if level.get_sprites_by_tag(THIEF_TAG):
    raise ValueError("wa30_solver does not implement the thieves")
  player = level.get_sprites_by_tag(PLAYER_TAG)[0]
  boxes, helpers = level.get_sprites_by_tag(BOX_TAG), level.get_sprites_by_tag(HELPER_TAG)
  movers = [(sprite.x, sprite.y) for sprite in [player, *boxes, *helpers]]
  if any(x % CELL or y % CELL for x, y in movers) or any(position not in game.pkbufziase for position in movers):
    raise ValueError("expected the player, boxes and helpers on the 4-pixel grid and collidable")
  walls = [False] * SIDE * SIDE
  for x, y in set(game.pkbufziase) - set(movers):
    if x % CELL == 0 and y % CELL == 0:
      walls[cell_index(x, y)] = True
  on_grid = lambda positions: frozenset(cell_index(x, y) for x, y in positions if x % CELL == 0 and y % CELL == 0)
  barriers = on_grid(game.qthdiggudy)
  area = [-1] * SIDE * SIDE  # connected areas of the cells without walls and barriers
  for seed in range(SIDE * SIDE):
    if area[seed] == -1 and not walls[seed] and seed not in barriers:
      area[seed], queue = seed, deque([seed])
      while queue:
        cell = queue.popleft()
        for offset in NEIGHBOURS:
          neighbour = cell + offset
          if 0 <= neighbour < SIDE * SIDE and area[neighbour] == -1 and not walls[neighbour] and neighbour not in barriers:
            area[neighbour] = seed
            queue.append(neighbour)
  carriers = []
  for box in boxes:  # nsevyuople: carrier -> box
    carrier = next((sprite for sprite, carried in game.nsevyuople.items() if carried is box), None)
    carriers.append(-1 if carrier is None else 0 if carrier is player else 1 + helpers.index(carrier))
  state = (cell_index(player.x, player.y), player.rotation, tuple(cell_index(b.x, b.y) for b in boxes), tuple(cell_index(h.x, h.y) for h in helpers), tuple(carriers))
  return Level(tuple(walls), barriers, on_grid(game.wyzquhjerd), game.kuncbnslnm.current_steps, tuple(area)), state


def walk_first_step(start, targets, walls, occupied, barriers):
  """
  The first cell of the path the game's search finds for a helper without a box (czrprbohhe).

  GETS:    start -- the helper's cell; targets -- cells next to a box it may take; walls, occupied, barriers -- see step.
  DOES:    the game's search: breadth first (first in, first out), neighbours in the order left, right, up, down,
           every cell entered once, a cell tested for the goal when it is taken out. The game keeps whole paths; here
           every cell keeps the first step of its path, which is all the game uses. Written out without function
           calls per cell: it runs for every helper on every move.
  RETURNS: the first cell after start (start itself if start is a goal), or None if no target can be reached.
  """
  first, queue = {start: start}, deque([start])
  while queue:
    cell = queue.popleft()
    if cell in targets:
      return first[cell]
    head = first[cell]
    for offset in NEIGHBOURS:
      neighbour = cell + offset
      if neighbour in first or walls[neighbour] or neighbour in occupied or neighbour in barriers:
        continue
      first[neighbour] = neighbour if cell == start else head
      queue.append(neighbour)
  return None


def carry_first_step(start, box, zone, walls, occupied, barriers):
  """
  The first cell of the path the game's search finds for a helper carrying a box (cyjrduhzmz).

  GETS:    start -- the helper's cell; box -- its box's cell; zone, walls, occupied, barriers -- see step.
  DOES:    as walk_first_step, but the goals are the helper's places where its box lies in a zone, and a cell is
           passable as step's pair_free allows (judged from where helper and box are now, as the game does).
  RETURNS: the first cell after start (start itself if the box already lies in a zone), or None.
  """
  offset = box - start
  first, queue = {start: start}, deque([start])
  while queue:
    cell = queue.popleft()
    if cell + offset in zone:
      return first[cell]
    head = first[cell]
    for step_offset in NEIGHBOURS:
      neighbour = cell + step_offset
      if neighbour in first or neighbour in barriers or (neighbour != box and (walls[neighbour] or neighbour in occupied)):
        continue
      target = neighbour + offset
      if target != start and (walls[target] or target in occupied):
        continue
      first[neighbour] = neighbour if cell == start else head
      queue.append(neighbour)
  return None


def step(level, state, action):
  """
  One action of the game.

  GETS:    level; state; action -- 1..5.
  DOES:    the player's action, then every helper in the level's order (see the module docstring). occupied is the
           game's collidable set apart from the walls: it changes as soon as someone moves, so a later helper's
           search sees where the earlier ones went.
  RETURNS: (state after the action, won) -- won: every box lies in a zone and nobody carries it.
  """
  player, facing, boxes, helpers, carriers = state
  boxes, helpers, carriers = list(boxes), list(helpers), list(carriers)
  walls, barriers, zone = level.walls, level.barriers, level.zone
  occupied = {player, *boxes, *helpers}

  def free(cell):  # kblzhbvysd: someone without a box may enter
    return not walls[cell] and cell not in occupied and cell not in barriers

  def pair_free(carrier, box, cell):  # fuykgiiwit: a carrier at carrier with its box at box may step to cell
    if not (cell == box or (not walls[cell] and cell not in occupied)) or cell in barriers:
      return False
    target = cell + box - carrier
    return target == carrier or (not walls[target] and target not in occupied)

  def move_pair(carrier, box, cell):  # wqwsvmhhzj with a box: returns the new box cell
    target = cell + box - carrier
    occupied.difference_update((carrier, box))
    occupied.update((cell, target))
    return target

  # the player's action
  carried = carriers.index(0) if 0 in carriers else -1
  if action in MOVES:
    offset = MOVES[action]
    if carried < 0:
      facing = FACING[offset]
      if free(player + offset):
        occupied.discard(player)
        player += offset
        occupied.add(player)
    elif pair_free(player, boxes[carried], player + offset):
      boxes[carried] = move_pair(player, boxes[carried], player + offset)
      player += offset
  elif action == 5:
    if carried >= 0:
      carriers[carried] = -1
    else:
      front = player + FRONT.get(facing, LEFT)
      if front in boxes:  # the first box in the level's order (boxes never share a cell)
        carriers[boxes.index(front)] = 0  # taken from a helper, too: it lets go
  else:
    raise ValueError(f"wa30 has actions 1-5, not {action}")

  # the helpers, in the level's order
  for number, helper in enumerate(helpers, start=1):
    box = carriers.index(number) if number in carriers else -1
    if box >= 0:
      if boxes[box] in zone:
        carriers[box] = -1
        continue
      cell = carry_first_step(helper, boxes[box], zone, walls, occupied, barriers)
      if cell is not None and cell != helper:
        boxes[box] = move_pair(helper, boxes[box], cell)
        helpers[number - 1] = cell
      continue
    loose = [index for index, cell in enumerate(boxes) if carriers[index] == -1 and cell not in zone]  # free boxes a helper may take
    adjacent = next((index for index in loose if boxes[index] - helper in NEIGHBOURS), None)
    if adjacent is not None:
      carriers[adjacent] = number
      break  # the game returns from the helpers' turn after a pick-up
    home = level.area[helper]
    targets = {boxes[index] + offset for index in loose for offset in NEIGHBOURS}
    if not any(level.area[target] == home for target in targets):  # no goal it could ever reach: the search would find none
      continue
    cell = walk_first_step(helper, targets, walls, occupied, barriers)
    if cell is not None and cell != helper:
      occupied.discard(helper)
      occupied.add(cell)
      helpers[number - 1] = cell

  won = all(cell in zone for cell in boxes) and all(carrier == -1 for carrier in carriers)
  return (player, facing, tuple(boxes), tuple(helpers), tuple(carriers)), won


def search(level, start, heuristic=None, weight=1.0, max_situations=1_000_000, until_solved=True):
  """
  Best-first search over the rules, from a level's start.

  GETS:    level, start -- from from_game; heuristic -- function state -> estimated actions still needed, or None
           for a breadth-first search, whose first solution is a shortest one; weight -- situations are expanded in
           the order actions so far + weight * estimate; max_situations -- stop once this many states are known;
           until_solved -- True: stop at the first solution; False: go on until every reachable state is known or
           max_situations (the collection's run starts).
  DOES:    as engine_search.search, on states instead of game copies: a state reached after the last action of the
           counter without winning is a game over and not followed; a weighted search can later find a shorter path
           to a known state, which then replaces the old one.
  RETURNS: (solution, parents) -- solution: list of action ids, or None; parents: {state: (state before, action,
           actions from the start)} for every state found, in the order found (path rebuilds a state's path).
  """
  order = itertools.count()  # among equal priorities: first found, first expanded (breadth-first order without heuristic)
  parents = {start: (None, None, 0)}
  heap = [(0.0 if heuristic is None else weight * heuristic(start), next(order), 0, start)]
  solution = None
  while heap and len(parents) < max_situations and (solution is None or not until_solved):
    _, _, depth, state = heapq.heappop(heap)
    if depth > parents[state][2]:  # a shorter path to this state was found after this entry was queued
      continue
    for action in (1, 2, 3, 4, 5):
      child, won = step(level, state, action)
      if won:
        if solution is None:
          solution = path(parents, state) + [action]
        continue
      if depth + 1 >= level.step_counter:  # the counter is at 0: game over
        continue
      if child not in parents or depth + 1 < parents[child][2]:
        parents[child] = (state, action, depth + 1)
        heapq.heappush(heap, (depth + 1 + (0.0 if heuristic is None else weight * heuristic(child)), next(order), depth + 1, child))
  return solution, parents


def path(parents, state):
  """The actions from the level's start to a state found by search."""
  actions = []
  while parents[state][0] is not None:
    state, action = parents[state][0], parents[state][1]
    actions.append(action)
  return actions[::-1]


def estimate(level, start):
  """
  The guide of the weighted search: an estimate of the actions still needed from a state.

  GETS:    level, start -- from from_game.
  DOES:    precomputes walking distances around the walls: box_distance -- every cell's distance to the nearest zone
           cell (a carried box crosses barriers); player_distance -- per cell, the distance to every cell around walls
           and barriers. Boxes in the way are ignored.
  RETURNS: a function state -> per box not resting in a zone, its box distance plus 2 (pick up, put down), plus
           (unless the player carries a box) the player's distance to the nearest cell next to such a box that nobody
           carries. Not a lower bound (helpers carry boxes without the player's actions), so a weighted search with it
           does not always find a shortest solution.
  """
  def distances(sources, blocked):
    distance, queue = {cell: 0 for cell in sources if not blocked(cell)}, deque(cell for cell in sources if not blocked(cell))
    while queue:
      cell = queue.popleft()
      for offset in NEIGHBOURS:
        if cell + offset not in distance and not blocked(cell + offset):
          distance[cell + offset] = distance[cell] + 1
          queue.append(cell + offset)
    return distance

  wall = lambda cell: level.walls[cell]
  wall_or_barrier = lambda cell: level.walls[cell] or cell in level.barriers
  box_distance = distances(level.zone, wall)
  field = [cell_index(CELL * x, CELL * y) for y in range(16) for x in range(16)]
  player_distance = {cell: distances([cell], wall_or_barrier) for cell in field if not wall_or_barrier(cell)}

  def actions_needed(state):
    player, _, boxes, _, carriers = state
    loose = [index for index, cell in enumerate(boxes) if cell not in level.zone or carriers[index] != -1]
    total = sum(box_distance.get(boxes[index], 64) + 2 for index in loose)  # 64: a box no zone can be reached from
    if not loose or 0 in carriers:
      return total
    reach = player_distance.get(player, {})
    return total + min((reach[boxes[index] + offset] for index in loose if carriers[index] == -1 for offset in NEIGHBOURS if boxes[index] + offset in reach), default=0)

  return actions_needed
