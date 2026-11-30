"""
Go-Explore for ARC games (Ecoffet et al., Nature 2021: "first return, then explore"), the self-playing agent's memory of where it has been
(training/self_play.py). The two failures of exploration it fixes are forgetting how to reach the frontier (detachment) and exploring
before returning there (derailment): the archive keeps one cell per kind of state with the shortest action sequence that reaches it,
and every attempt first returns to a chosen cell, then explores from it.

Only what the ARC API gives an agent is used: frames, the available actions, RESET (restarts the current level, counts as an action),
GAME_OVER / WIN and levels_completed.
  return    RESET + replay the cell's stored actions from the level start (ARC games are deterministic; measured locally: RESET 2 ms,
            a move 0.4 ms). Exactly what an agent can do on the real API, so the moves it costs are counted.
  cells     a frame with its clock pixels blanked. Clock pixels are learned, not named: pixels whose change does not depend on the
            action (from a state where every action has been tried, the pixels that change under all of them to the same value, in
            at least 80% of the states where they change at all; in ls20 the energy bar and the lives display). Without them every
            move would be a new state (the energy differs), with them a cell is "everything the actions control": where things are,
            which looks they have, what is left. Of all ways into a cell the shortest is kept, so the clock (energy) is spent least.
            Something that moves on its own is not a clock even though no action changes where it goes (wa30's helpers carrying boxes
            into zones): a change in which a colour leaves some pixels and enters touching ones is motion and never counts as alike, a
            counter only empties or fills its pixels. Pixel verdicts start fresh in every level (pixel (r, c) is a wall in one level and
            a path in the next); only the fixed boxes' evidence (status bars sit at the same place in every level) carries over.
            Until the clock is known a cell is the exact frame. The share matters: the energy bar also changes differently for one move
            (onto a refill) but alike in almost every other state, so its amount stays out of the cells, while the refill itself (it
            disappears only when stepped on) and the key's look (it changes only with the move onto a changer) stay in.
  tests     the evidence comes from frames where several actions were tried. A cell's representative gets them over time; rare changes
            (losing a life when the energy runs out) happen in frames nobody returns to. So when a move changes pixels outside the
            discovered player that have too little evidence, the archive tests it: it returns to the frame before the move (RESET +
            replay) and tries every other action once (the agent's own experiment: did my choice cause that?). The tests cost real
            moves, at most test_budget per level.
  situation with situations=True (and the player discovered, environments/arc_objects.py FrameObjects) a cell's key has two parts: the
            situation (the frame without clock pixels and without the player: key look, refills left, goals opened) and the player's
            place. Selection then first draws a situation, the rarely chosen and rarely seen ones more often, then a cell in it: a new
            situation (the key matches the goal, a refill taken) is one of a few dozen situations instead of one of thousands of cells
            and is explored at once, from all its places.
  selection a cell is chosen with probability proportional to count-based novelty (rarely chosen, rarely seen), a bonus while it has
            untried actions (the graph explorer of Rudakov et al. 2025, 3rd in the ARC-AGI-3 preview) and its productivity (new
            cells per attempt started there).
  explore   the first move from the cell is one of its untried actions, then moves untried from that state within the attempt, else
            random ("untried"), or uniformly random moves ("random", the baseline).
The worker functions (init_worker, run_attempt) play attempts in local games, one game per process, so many run in parallel.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

CONTEXT = 7  # replayed frames kept before an attempt's start frame (the replay buffer's windows need their history: window 8)


def frame_hash(grid) -> bytes:
  """the exact frame's identity (16 bytes)"""
  return hashlib.blake2b(np.asarray(grid, np.uint8).tobytes(), digest_size=16).digest()


@dataclass
class Cell:
  grid: np.ndarray  # the frame reached by the shortest prefix [4096] uint8 (its representative)
  prefix: tuple  # the shortest action sequence from the level start that reaches it
  chosen: int = 0  # attempts started here
  seen: int = 0  # times a frame of this cell was reached
  found: int = 0  # new cells found by attempts started here
  tried: set = field(default_factory=set)  # actions tried from any frame of this cell


class Archive:
  """
  GETS (constructor): level -- the level it explores; clock -- a clock mask to start from (e.g. a saved one), or None; situations --
           two-part cell keys and two-stage selection (module docstring); tests -- test rare changes by trying the other actions;
           test_budget -- most real moves per level spent on tests; minimum -- states of evidence before a pixel can be clock; boxes --
           the fixed boxes' evidence of the game's earlier levels {box: [alike, changed]} (its verdicts are the start mask), or None.
  DOES:    add_attempt() files an attempt's frames into cells (new cells, shorter prefixes, tried actions), collects per-pixel evidence
           from frames where every action was tried and queues tests of rare changes; take_tests() hands out the queued tests;
           select() draws cells to return to; update_clock() recomputes the clock mask and refile() files every cell under its key
           again (after a new mask or a new player): cells that become one keep the shortest prefix.
  RETURNS: (object) .cells -- {key: Cell}; .clock -- [4096] bool; .solution -- the actions that completed the level (or None);
           .objects -- FrameObjects set by the caller (situations and tests need the player), or None.
  """

  def __init__(self, level: int, clock=None, situations: bool = False, tests: bool = False, test_budget: int = 0, minimum: int = 3, boxes=None):
    self.level, self.situations, self.tests, self.test_budget, self.minimum = level, situations, tests, test_budget, minimum
    self.clock = np.zeros(4096, bool) if clock is None else np.asarray(clock, bool).copy()
    self.cells: dict[bytes, Cell] = {}
    self.actions: list[int] = []  # the level's available actions (from the API)
    self.changes: dict[bytes, dict[int, np.ndarray]] = {}  # per cell: from its representative frame exactly, the frame each action led to
    # per pixel: states where every action changed it to the same value / where some action changed it, in this level only: the layout differs
    # between levels, so an earlier level's pixel evidence would speak about other things (a helper's path there is a wall or a goal here)
    # tests are aimed at rare changes (a refill, a life lost), so their evidence is biased towards the exceptions: it only decides pixels that ordinary
    # evidence (the representatives', drawn as exploration comes) leaves undecided, it never overrules it (else a refill test unmasks the energy bar)
    self.alike, self.changed, self.test_alike, self.test_changed = (np.zeros(4096, np.int64) for _ in range(4))
    # per fixed box (the discovered objects' fixed places: a status bar, a key box) the same evidence for the box as a whole: a bar that a refill fills
    # at once gives controlled evidence to all its pixels in one state, while each pixel changes alike only when the bar passes it; as a whole the bar
    # changes alike under almost every move. {box (row, column, height, width): [alike, changed]}. A fixed box is at the same place in most levels
    # (that is how it was found), so its evidence carries over: the energy bar is masked from a new level's first move
    self.box_evidence = {} if boxes is None else {box: list(counts) for box, counts in boxes.items()}
    if self.box_evidence:
      self.update_clock()
    self.pending: dict[bytes, dict] = {}  # tests: per frame (frame_hash) its prefix, the frame and the frame each action led to so far
    self.queue: list[bytes] = []  # tests not handed out yet
    self.tested: set[bytes] = set()  # frames already tested (or being tested)
    self.test_moves = 0  # real moves spent on tests (the caller adds them)
    self.objects = None
    self.solution = None

  def situation(self, grid):
    """GETS: a frame [4096]. RETURNS: (the hash of the frame with its clock pixels blanked and the player's sprite painted over with the floor colour
    around it (the most common colour of its ring) -- the same wherever the player stands; the player's place (row, column)), or (None, None)
    while no single player is found (objects unknown yet)."""
    if self.objects is None or not self.objects.ready:
      return None, None
    original = np.asarray(grid, np.uint8).reshape(64, 64)
    players = [(row, column, mask) for kind, row, column, mask in self.objects.objects(original) if kind == self.objects.player]  # found in the frame as shown
    if len(players) != 1:
      return None, None
    row, column, mask = players[0]
    sprite = np.zeros((64, 64), bool)
    sprite[row:row + mask.shape[0], column:column + mask.shape[1]] = mask
    painted = np.where(self.clock.reshape(64, 64), 255, original)
    painted[sprite] = np.bincount(original[ndimage.binary_dilation(sprite) & ~sprite], minlength=16).argmax()
    return frame_hash(painted), (row, column)

  def content(self, grid):
    """GETS: a frame [4096]. RETURNS: what a move's event changes, without singling out any object (None while the objects are unknown): the colour
    histogram of the pixels off the clock that are neither background nor a colour of a mobile type (FrameObjects player_free: whatever moves often,
    merged with what it touches or not), and the pixels of the fixed boxes that are not clock. Something moving changes neither; an object gone or
    added, or a fixed box showing another look (a key turned), does."""
    if self.objects is None or not self.objects.ready:
      return None
    frame, clock = np.asarray(grid, np.uint8).reshape(64, 64), self.clock.reshape(64, 64)
    keep = ~clock & ~np.isin(frame, self.objects.background) & ~np.isin(frame, list(self.objects.mobile_colours))
    boxes = b"".join(frame[r:r + h, c:c + w].tobytes() for r, c, h, w in self.objects.fixed if clock[r:r + h, c:c + w].mean() < 0.5)
    return np.bincount(frame[keep], minlength=16).astype(np.int32).tobytes() + boxes

  def key(self, grid) -> bytes:
    """the cell of a frame (18 bytes): with situations its situation and the player's place; else (or while no player is known) the hash of the
    frame with its clock pixels blanked and 255, 255"""
    if self.situations:
      situation, place = self.situation(grid)
      if situation is not None:
        return situation + bytes(place)
    return frame_hash(np.where(self.clock, 255, np.asarray(grid, np.uint8).reshape(-1))) + bytes((255, 255))

  def evidence(self, grid, outcomes: dict, test: bool = False):
    """GETS: a frame [4096], {action: the frame it led to} for at least two actions, whether it comes from a test. DOES: per pixel, counts the
    state as changed (some action changed it) and as alike (every action changed it, all to the same value, and not as part of something
    moving), as ordinary or test evidence."""
    before = np.asarray(grid, np.uint8).reshape(-1)
    acted = [np.asarray(frame, np.uint8).reshape(-1) for frame in outcomes.values() if (np.asarray(frame, np.uint8).reshape(-1) != before).any()]
    if len(acted) < 2 or all(np.array_equal(frame, acted[0]) for frame in acted[1:]):  # a move that changed nothing at all (the goal with the wrong key), or
      return  # every move leading to the same frame (a life lost: the level restarts whatever is pressed): the choice made no difference, so no evidence
    after = np.stack(acted)
    changed = (after != before).any(axis=0)
    # motion: per outcome, a piece of the change (touching changed pixels) in which some colour was there before at one pixel and is there after at
    # another has moved (a helper stepping: its colour leaves its old pixels and enters the new ones, the floor's the other way round); a bar
    # that shrinks or fills only loses or gains its colour. Moving pixels never count as alike: where things are stays in the cells
    moving = np.zeros(4096, bool)
    for frame in after:
      pieces, count = ndimage.label((frame != before).reshape(64, 64), structure=np.ones((3, 3), bool))
      pieces = pieces.reshape(-1)
      inside = pieces > 0
      colours_before, colours_after = np.zeros((count + 1, 16), bool), np.zeros((count + 1, 16), bool)
      colours_before[pieces[inside], before[inside]] = True
      colours_after[pieces[inside], frame[inside]] = True
      moved = (colours_before & colours_after).any(axis=1)  # per piece
      moving |= inside & moved[pieces]
    alike = changed & ~moving & (after != before).all(axis=0) & (after == after[0]).all(axis=0)
    if test:
      self.test_changed += changed
      self.test_alike += alike
      return
    self.changed += changed
    self.alike += alike
    for row, column, height, width in (self.objects.fixed if self.objects is not None and self.objects.ready else []):  # the fixed boxes as wholes (ordinary evidence only)
      box_before = before.reshape(64, 64)[row:row + height, column:column + width]
      box_after = after.reshape(-1, 64, 64)[:, row:row + height, column:column + width]
      moved = (box_after != box_before).reshape(len(box_after), -1).any(axis=1)  # per action: did the box change
      if moved.any():
        counts = self.box_evidence.setdefault((row, column, height, width), [0, 0])
        counts[0] += bool(moved.all() and (box_after == box_after[0]).all() and not moving.reshape(64, 64)[row:row + height, column:column + width].any())
        counts[1] += 1

  def take_tests(self, limit: int) -> list:
    """RETURNS: up to `limit` tests [(prefix, frame_hash, action)]: per queued frame every action not tried from it yet (while the test
    budget lasts)."""
    handed, planned = [], 0  # planned: the real moves the handed tests will cost (RESET + replay + the action each)
    while self.queue and len(handed) < limit:
      here = self.queue[0]
      test = self.pending.get(here)
      if test is None or not (test["rare"] & ~self.clock & (self.changed < self.minimum) & (self.test_changed < self.minimum)).any():  # meanwhile decided: nothing left to learn
        self.queue.pop(0)
        self.pending.pop(here, None)
        continue
      untested = [action for action in self.actions if action not in test["outcomes"]]
      cost = len(untested) * (len(test["prefix"]) + 2)
      if self.test_moves + planned + cost > self.test_budget:
        break
      self.queue.pop(0)
      handed += [(test["prefix"], here, action) for action in untested]
      planned += cost
    return handed

  def add_attempt(self, start_prefix: tuple, frames, actions, game_over: bool, completed: bool, available) -> int:
    """
    GETS:    start_prefix -- the prefix the attempt replayed; frames [T + 1, 4096] -- the start frame and the frames after each explored
             move; actions [T] -- the explored moves; game_over / completed -- how the attempt ended (in its last frame);
             available -- the level's available actions.
    DOES:    every frame reached becomes a cell or a shorter way into one (a game-over frame or a completed level is no cell to return
             to; a completion stores the solution); the start cell gets credit for the new cells; transitions from a cell's
             representative frame record the frame each action led to, and a representative with every action tried adds its evidence
             (once); the same for a frame under test; with tests, a move that changes pixels outside the player with too little
             evidence (fewer than `minimum` states, not clock) queues its frame for a test.
    RETURNS: the number of new cells.
    """
    self.actions = list(available)
    frames = np.asarray(frames, np.uint8).reshape(-1, 4096)
    start_key, new = self.key(frames[0]), 0
    for step, action in enumerate(actions):
      key = self.key(frames[step])
      cell = self.cells.get(key)
      if cell is not None:
        cell.tried.add(int(action))
        if np.array_equal(cell.grid, frames[step]) and key in self.changes:  # from the representative exactly: the frame this action leads to
          self.changes[key][int(action)] = frames[step + 1].copy()
          if set(self.changes[key]) >= set(self.actions):
            self.evidence(cell.grid, self.changes.pop(key))
      here = frame_hash(frames[step])
      test = self.pending.get(here)
      if test is not None:  # a frame under test: one more action's outcome
        test["outcomes"].setdefault(int(action), frames[step + 1].copy())
        if set(test["outcomes"]) >= set(self.actions):
          self.evidence(test["grid"], self.pending.pop(here)["outcomes"], test=True)
      elif self.tests and here not in self.tested and self.objects is not None and self.objects.ready:
        rare = (frames[step + 1] != frames[step]) & ~self.clock & (self.changed < self.minimum) & (self.test_changed < self.minimum)  # changed pixels with too little evidence
        if rare.any():
          rare = rare.reshape(64, 64)
          for grid in (frames[step], frames[step + 1]):  # not the player's own pixels (where it was and where it is): moving is no news
            for kind, row, column, mask in self.objects.objects(grid):
              if kind == self.objects.player:
                rare[max(row - 1, 0):row + mask.shape[0] + 1, max(column - 1, 0):column + mask.shape[1] + 1] = False
          if rare.any():
            self.tested.add(here)
            self.pending[here] = {"prefix": tuple(start_prefix) + tuple(int(a) for a in actions[:step]), "grid": frames[step].copy(), "rare": rare.reshape(-1),
                                  "outcomes": {int(action): frames[step + 1].copy()}}
            self.queue.append(here)
      last = step == len(actions) - 1
      if last and completed:
        if self.solution is None or len(start_prefix) + len(actions) < len(self.solution):
          self.solution = tuple(start_prefix) + tuple(int(a) for a in actions)
        continue
      if last and game_over:
        continue
      prefix, grid = tuple(start_prefix) + tuple(int(a) for a in actions[:step + 1]), frames[step + 1]
      next_key = self.key(grid)
      cell = self.cells.get(next_key)
      if cell is None:
        self.cells[next_key] = Cell(grid=grid.copy(), prefix=prefix, seen=1)
        self.changes[next_key] = {}
        new += 1
      else:
        cell.seen += 1
        if len(prefix) < len(cell.prefix):  # a shorter way in: it becomes the representative (its transitions start anew)
          cell.grid, cell.prefix = grid.copy(), prefix
          self.changes[next_key] = {}
    if start_key in self.cells:
      self.cells[start_key].found += new
    return new

  def add_start(self, grid, available):
    """the level's start frame is the first cell (prefix: nothing)"""
    self.actions = list(available)
    key = self.key(grid)
    if key not in self.cells:
      self.cells[key] = Cell(grid=np.asarray(grid, np.uint8).copy(), prefix=(), seen=1)
      self.changes[key] = {}

  def select(self, count: int, rng, untried_bonus: float = 1.0, productivity_weight: float = 1.0, bonus=None):
    """
    GETS:    count -- cells to draw (with replacement); rng; the weights of the untried-action bonus and of productivity; bonus -- an extra
             weight per cell key (M3: the cell's value), or None.
    DOES:    weight = 1 / sqrt(1 + chosen) + 1 / sqrt(1 + seen) + untried_bonus x (an action untried) + productivity_weight x
             new cells per attempt started there (at most 1) + bonus; draws in proportion, counts the choice. With situations (and more
             than one): first a situation, weighted 1 / sqrt(1 + its cells' chosen) + 1 / sqrt(1 + its cells' seen), then a cell in it
             by the weights above.
    RETURNS: the chosen keys.
    """
    keys = list(self.cells)
    weights = np.array([1 / np.sqrt(1 + c.chosen) + 1 / np.sqrt(1 + c.seen) + untried_bonus * bool(set(self.actions) - c.tried)
                        + productivity_weight * min(c.found / max(c.chosen, 1), 1.0) + (bonus or {}).get(k, 0.0) for k, c in ((k, self.cells[k]) for k in keys)])
    groups = {}
    for index, key in enumerate(keys):
      groups.setdefault(key[:16], []).append(index)  # the situation: the first 16 bytes of the key
    if self.situations and len(groups) > 1:
      members = list(groups.values())
      situation_weights = np.array([1 / np.sqrt(1 + sum(self.cells[keys[i]].chosen for i in group)) + 1 / np.sqrt(1 + sum(self.cells[keys[i]].seen for i in group)) for group in members])
      chosen = []
      for picked in rng.choice(len(members), size=count, p=situation_weights / situation_weights.sum()):
        group = members[picked]
        chosen.append(keys[group[rng.choice(len(group), p=weights[group] / weights[group].sum())]])
    else:
      chosen = [keys[i] for i in rng.choice(len(keys), size=count, p=weights / weights.sum())]
    for key in chosen:
      self.cells[key].chosen += 1
    return chosen

  def update_clock(self, share: float = 0.8, box_share: float = 0.5) -> bool:
    """
    GETS:    share -- a pixel is a clock pixel if every action changed it to the same value in at least this share of the states where
             it changed at all (and that in at least `minimum` states); box_share -- the same for a fixed box as a whole: a status bar changes
             alike under most moves (measured 67-80% of the states: one move can also add to it), a key box only at restarts (about 10%), so
             the majority decides.
    DOES:    recomputes the clock mask; a pixel with too little evidence in this level keeps its verdict from before (from earlier in this
             level, or the start mask); test evidence decides only pixels with too little ordinary evidence; a fixed box (environments/
             arc_objects.py) with enough evidence, also from earlier levels, is decided as a whole (all its pixels clock or none); if it
             changed, files every cell under its new key (refile).
    RETURNS: whether the mask changed.
    """
    by_tests = np.where(self.test_changed >= self.minimum, self.test_alike >= share * np.maximum(self.test_changed, 1), self.clock)  # only where ordinary evidence is thin
    clock = np.where(self.changed >= self.minimum, self.alike >= share * np.maximum(self.changed, 1), by_tests).reshape(64, 64)
    for (row, column, height, width), (alike, changed) in self.box_evidence.items():  # a fixed box with enough evidence: its verdict as a whole decides all its pixels
      if changed >= self.minimum:
        clock[row:row + height, column:column + width] = alike >= box_share * changed
    clock = clock.reshape(-1)
    if np.array_equal(clock, self.clock):
      return False
    self.clock = clock
    self.refile()
    return True

  def refile(self):
    """files every cell under its current key (new clock mask, newly discovered player): cells that fall together keep the one with the
    shortest prefix as representative and add up their counts and tried actions"""
    cells, changes = {}, {}
    for old_key, cell in sorted(self.cells.items(), key=lambda item: len(item[1].prefix)):  # shortest first: it stays the representative
      key = self.key(cell.grid)
      if key in cells:
        kept = cells[key]
        kept.chosen, kept.seen, kept.found, kept.tried = kept.chosen + cell.chosen, kept.seen + cell.seen, kept.found + cell.found, kept.tried | cell.tried
      else:
        cells[key] = cell
        changes[key] = self.changes.get(old_key, {})
    self.cells, self.changes = cells, changes


# --- worker side: one local game per process ---------------------------------------------------------------------------------------

_worker = {}


def init_worker(game_id: str):
  """multiprocessing initializer: makes this process's local game once (seconds for a version with many levels)"""
  from master_thesis.environments.arc_levelgen import make_game

  _worker.update(env=make_game(game_id), level=None)


def run_attempt(spec: dict) -> dict:
  """
  GETS:    spec -- {"level": the level, "prefix": the cell's actions from the level start, "expected": its representative's frame_hash
           (None: not checked), "tried": actions already tried from the cell, "explore": moves to explore, "policy": "untried" |
           "random", "clock": packed clock mask (np.packbits) or None, "seed", optionally "plan": moves chosen in imagination (M2), played
           first, and "kind": a label echoed back}.
  DOES:    returns to the cell (RESET + replay; the level is selected with the experiment harness reset_at_level only when this process is
           not on it yet, e.g. at the start or after a completion moved the game on), then explores: the first move one of the cell's
           untried actions, then per state (clock blanked) an action not yet tried there in this attempt, else random ("untried"), or
           uniformly random ("random"); a plan is played before that; stops at GAME_OVER, a completed level or after `explore` moves.
  RETURNS: {"prefix": the replayed prefix, "context": [up to CONTEXT replayed frames before the start] uint8, "context_actions",
           "frames": [start frame + explored frames], "actions": explored moves, "game_over", "completed", "moves": real moves this
           attempt (RESET + replay + explored), "replay_ok": the replay reached the expected frame, "available": the level's actions}.
  """
  from arcengine import GameAction, GameState

  from master_thesis.environments.arc_collection import reset_at_level

  env, rng = _worker["env"], np.random.default_rng(spec["seed"])
  grid_of = lambda observation: np.asarray(observation.frame[-1], dtype=np.uint8).reshape(-1)
  moves = 0
  if _worker["level"] != spec["level"]:  # harness: select the level (a fresh level needs no RESET; RESET before any move can restart the whole game)
    observation = reset_at_level(env, spec["level"])
    _worker["level"], _worker["baseline"] = spec["level"], observation.levels_completed
  else:
    observation = env.step(GameAction.RESET)
    moves += 1
  frames = [grid_of(observation)]
  for action in spec["prefix"]:
    observation = env.step(GameAction.from_id(int(action)))
    frames.append(grid_of(observation))
    moves += 1
  replay_ok = spec["expected"] is None or frame_hash(frames[-1]) == spec["expected"]
  available = [int(a) for a in observation.available_actions]
  context, context_actions = frames[-CONTEXT - 1:-1], list(spec["prefix"])[-CONTEXT:][:len(frames[-CONTEXT - 1:-1])]
  clock = np.unpackbits(spec["clock"])[:4096].astype(bool) if spec["clock"] is not None else np.zeros(4096, bool)
  local = lambda grid: frame_hash(np.where(clock, 255, grid))
  explored, actions, tried_here = [frames[-1]], [], {local(frames[-1]): set(spec["tried"])}
  game_over = completed = False
  plan = list(spec.get("plan", ()))
  for step in range(max(spec["explore"], len(plan))):
    here = local(explored[-1])
    untried = [a for a in available if a not in tried_here.setdefault(here, set())]
    action = plan[step] if step < len(plan) else int(rng.choice(untried)) if spec["policy"] == "untried" and untried else int(rng.choice(available))
    tried_here[here].add(action)
    observation = env.step(GameAction.from_id(action))
    moves += 1
    explored.append(grid_of(observation))
    actions.append(action)
    completed = observation.levels_completed > _worker["baseline"] or observation.state == GameState.WIN
    game_over = observation.state == GameState.GAME_OVER
    if completed or game_over:
      break
  if completed:
    _worker["level"] = None  # the game moved on to the next level: the next attempt selects its level again
  return {"prefix": tuple(spec["prefix"]), "kind": spec.get("kind", "explore"), "context": np.asarray(context, np.uint8).reshape(-1, 4096), "context_actions": context_actions, "frames": np.asarray(explored, np.uint8),
          "actions": actions, "game_over": game_over, "completed": completed, "moves": moves, "replay_ok": replay_ok, "available": available}
