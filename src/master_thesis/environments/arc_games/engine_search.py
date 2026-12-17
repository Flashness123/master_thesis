"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
 ^^^^^^^^^^^^^^^^^                            ^^^^^^^^^^^^^^^^^^^^^^^^
engine_search.py -- steps 1 and 3 for tu93: solving a level and listing where runs start, on the real engine.

Search on the real game engine, for the games whose rules we do not rewrite (tu93; ls20 and wa30 have their own
solvers, ls20_solver and wa30_solver).

A level is played by the game's own code: a game object that holds only this level is copied, and the copy makes the
move. Every transition the search follows is therefore the real one, so a solution found here completes the level in
the real game (levelgen.certify still replays it in the written game version).

A situation identifies a state for the search: every sprite of the level (name, place, rotation, visibility, pixels)
and the state the game keeps outside its sprites (each game module says which), hashed to 16 bytes. The step counter
is left out, so a situation is what the frame shows apart from the step bar, plus that hidden state. This is exact for
games that take exactly one step per action and only read the counter to end the game at 0, as tu93 does: then
of two paths to a situation the shorter one is never worse, so the search keeps every situation once, with its
shortest path found, and the steps left after it are the counter at the start minus the path's length.

Cost (measured on the real levels): about 1 ms per situation. tu93's real levels 1-6 have 37-2,451 situations (complete
breadth-first search, shortest solutions 10-29 moves), so tu93 needs no rewritten rules. wa30's levels are far larger;
the engine took 2-3 ms per wa30 state, which is why wa30's rules are rewritten (wa30_solver, 1-40 us per move).
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import itertools

from arcengine import ActionInput, GameAction, GameState


def one_level_game(module, class_name, level):
  """
  A game object that holds only one level, to search it.

  GETS:    module -- the loaded game file (levelgen.load_game_module); class_name -- its game class, e.g. "Tu93";
           level -- an arcengine Level (a real one from module.levels, or a synthetic one from level_from_source).
  DOES:    makes the game as its file defines it, then replaces its levels by this one; completing it wins the game.
  RETURNS: the game, at the level's start.
  """
  game = getattr(module, class_name)()
  game._levels, game._clean_levels = [level.clone()], [level.clone()]
  game._win_score = 1
  game.set_level(0)
  return game


def level_from_source(module, source):
  """The arcengine Level that a Level(...) entry creates in the game file (source as a game module emits it), so the searched level is exactly the written one."""
  return eval(source.strip().rstrip(","), vars(module))


def play(game, action):
  """A copy of the game after one action (id 1..7); the game itself stays as it was."""
  child = copy.deepcopy(game)
  child.perform_action(ActionInput(id=GameAction.from_id(action)), raw=True)
  return child


def situation(game, hidden):
  """
  The situation of a game state.

  GETS:    game; hidden -- function game -> the state the game keeps outside its sprites, as plain values (per game).
  RETURNS: 16 bytes, a digest of every sprite of the current level and of the hidden state (not of the step counter).
  """
  digest = hashlib.blake2b(digest_size=16)
  for sprite in game.current_level.get_sprites():
    digest.update(f"{sprite.name},{sprite.x},{sprite.y},{sprite.rotation},{sprite.is_visible},{sprite.pixels.shape};".encode())
    digest.update(sprite.pixels.tobytes())
  digest.update(repr(hidden(game)).encode())
  return digest.digest()


def search(game, actions, hidden, steps_left, heuristic=None, weight=1.0, max_situations=1_000_000, until_solved=True):
  """
  Best-first search over the situations of one level.

  GETS:    game -- a one-level game at the level's start (one_level_game); actions -- the action ids to try;
           hidden, steps_left -- functions game -> its hidden state (see situation) / the steps left on its counter;
           heuristic -- function game -> estimated actions still needed, or None for breadth-first search, whose first
                        solution is a shortest one;
           weight -- weight of the estimate: situations are expanded in the order actions so far + weight * estimate,
                     so a weight above 1 finds solutions faster, but longer ones;
           max_situations -- stop once this many situations are known;
           until_solved -- True: stop at the first solution (generation); False: go on until every reachable
                           situation is known or max_situations (the run starts of the collection).
  DOES:    expands one situation after the other. Each action is played on a copy of its state (play): a win is a
           solution, a game over (counter at 0, player removed) is not followed, any other state is a situation. A
           situation is kept with the shortest path found to it so far; a weighted search can find a shorter one
           later, which then replaces the old path, and the situation is expanded again.
  RETURNS: (solution, situations) -- solution: list of action ids, or None (none found, or max_situations reached
           first); situations: {situation: (steps left, path)} for every situation found, in the order found (the
           level start has path []; steps left = steps at the start - path length).
  """
  order = itertools.count()  # second sort key of the heap: among equal priorities, first found, first expanded (breadth-first order without heuristic)
  start = situation(game, hidden)
  parents = {start: (None, None, 0)}  # situation -> (situation before, action from it, actions from the start)
  heap = [(0.0 if heuristic is None else weight * heuristic(game), next(order), 0, start, game)]
  solution = None
  while heap and len(parents) < max_situations and (solution is None or not until_solved):
    _, _, depth, key, state = heapq.heappop(heap)
    if depth > parents[key][2]:  # a shorter path to this situation was found after this entry was queued; that entry is expanded instead
      continue
    for action in actions:
      child = play(state, action)
      if child._state is GameState.WIN:
        if solution is None:
          solution, step = [action], key
          while parents[step][0] is not None:
            solution.append(parents[step][1])
            step = parents[step][0]
          solution.reverse()
        continue
      if child._state is not GameState.NOT_FINISHED:  # game over: this path costs the run
        continue
      child_key = situation(child, hidden)
      if child_key not in parents or depth + 1 < parents[child_key][2]:
        parents[child_key] = (key, action, depth + 1)
        heapq.heappush(heap, (depth + 1 + (0.0 if heuristic is None else weight * heuristic(child)), next(order), depth + 1, child_key, child))

  start_steps, situations = steps_left(game), {}
  for key in parents:  # in the order found
    path, step = [], key
    while parents[step][0] is not None:
      path.append(parents[step][1])
      step = parents[step][0]
    situations[key] = (start_steps - len(path), path[::-1])
  return solution, situations


def run_over(observation):
  """A collection run ends at a game over (no lives in tu93 and wa30: the counter ran out, or in tu93 the player was removed) or when the level is completed."""
  return observation.state is GameState.GAME_OVER or observation.levels_completed >= 1


class EngineLevelSearch:
  """
  A level of an engine-searched game, for the collection (synthetic_collection): where runs can start, and the
  moves a walk run can make (solver_walk). Same interface as arc_games.ls20.LevelSearch.

  GETS:    game -- the one-level game at the level's start; actions; hidden; steps_left; heuristic, weight,
           max_situations -- how the level is searched (see search; without heuristic: every reachable situation).
  DOES:    searches the level once, without stopping at the solution.
           situations = {situation: (steps left, path)} of every situation found.
  """

  def __init__(self, game, actions, hidden, steps_left, heuristic=None, weight=1.0, max_situations=1_000_000):
    self.game, self.actions, self.hidden, self.steps_left = game, actions, hidden, steps_left
    self.situations = search(game, actions, hidden, steps_left, heuristic, weight, max_situations, until_solved=False)[1]
    self.complete = heuristic is None and len(self.situations) < max_situations  # every reachable situation is known

  def starts(self, min_moves_left):
    """The situations a run can start in: those with at least min_moves_left steps left, in the order found."""
    return {key: value for key, value in self.situations.items() if value[0] >= min_moves_left}

  def start_state(self, key):
    """The game state of a situation, for the walk: its path played from the level start."""
    state = self.game
    for action in self.situations[key][1]:
      state = play(state, action)
    return state

  def situation(self, state):
    return situation(state, self.hidden)

  def outcomes(self, state):
    """
    GETS:    state -- a game state of the walk.
    RETURNS: {action: the state after it, "SOLVED", or None if its situation stays the same (only the counter moves)}.
             A game over counts as a change: the frame shows it (the player removed, the bar empty), and the run ends.
    """
    before, outcomes = self.situation(state), {}
    for action in self.actions:
      child = play(state, action)
      outcomes[action] = "SOLVED" if child._state is GameState.WIN else None if child._state is GameState.NOT_FINISHED and self.situation(child) == before else child
    return outcomes

  def branch(self, key):
    """What the first recorded line of a run stores about its start; prefix = the replayed path, so the start can be rebuilt (evaluation/lewm_analysis)."""
    steps, path = self.situations[key]
    return {"source": "reachable" if self.complete else "searched", "path_length": len(path), "steps_left": steps, "prefix": path}

  def check_start(self, env, key, observation):
    """Raises if the real game, after replaying the start's path, is not in that situation with those steps left (the search and the written game version disagree)."""
    if self.situation(env._game) != key or self.steps_left(env._game) != self.situations[key][0]:
      raise RuntimeError(f"the replayed path did not lead to its situation with {self.situations[key][0]} steps left, so the search and the engine disagree")
