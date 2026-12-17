"""
 ┌───────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌──────────┐
 │ 1 LEVELS      │──►│ 2 GAME VERSION     │──►│ 3 RUNS               │──►│ 4 DATASET     │──►│ 5 TRAIN  │
 │ draw, solve,  │   │ real + synthetic   │   │ solution + walk runs │   │ JSONL → Lance │   │ lewm.py  │
 │ keep          │   │ levels, certified  │   │ per level (JSONL)    │   │ arc_recording │   │          │
 └───────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └──────────┘
                                              ^^^^^^^^^^^^^^^^^^^^^^^^
solver_walk.py -- step 3: the walk policy of the runs.

A random walk over the moves that change something, for synthetic levels (levelgen), whose rules are known: ls20
through its solver (ls20_solver), wa30 through its solver (wa30_solver), tu93 through the real engine (engine_search).

Goose cannot give this: in ls20 every move uses energy, so with Goose's reward (did the frame change?) walking into a
wall counts as a change; with that masked out, Goose learns to avoid walls but its choices become one-sided (its loss
only raises rewarded actions), and a level's runs repeat the same paths. In the synthetic pilot (6 levels, 60 one-life
runs each) a fresh Goose wasted 34 % of its moves, a trained one 5 %, but found a third fewer situations.
"""

from __future__ import annotations

import numpy as np
from arcengine import GameAction


class SolverWalk:
  """
  Picks uniformly among the moves that change the situation, and sometimes any move.

  GETS:    level -- the level's search (arc_games.<game>.LevelSearch): level.outcomes(state) gives every action's next
           state, "SOLVED" or None (nothing changes), level.situation(state) the situation of a state;
           state -- the state at the run's start (level.start_state); seed; explore -- chance of a uniformly random
           move instead (so the data keeps some wall bumps, whose outcome the world model must learn too).
  DOES:    follows the run with the level's rules (the same the engine plays: replayed paths always match the
           engine's frames). A move changes something unless the situation stays the same: in ls20 a wall or a goal
           the current symbol cannot enter, in tu93 a blocked move, in wa30 a blocked move without turning, or picking
           up where there is no box, while no helper moves. A move that ends the game (tu93: the player is removed)
           also counts as a change; the run ends there.
           visited collects the situations the run has really been in, for the collector to steer later runs to
           situations nobody has visited yet.
  """

  def __init__(self, level, state, seed: int, explore: float = 0.1):
    self.level = level
    self.state = state
    self.rng = np.random.default_rng(seed)
    self.explore = explore
    self.visited = set()

  def choose_action(self, frame, available_actions):
    """
    GETS:    frame -- the current grid (unused: the walk knows the state); available_actions -- unused, the level's
             search knows the game's actions.
    DOES:    marks the tracked situation as visited, draws the next move and advances the tracked state by it.
             A situation is only marked when the walk is asked for its next move there, i.e. when the engine really got
             there: the move that ends the run (life lost, game over) is never marked.
    RETURNS: (GameAction, {}) like the other policies.
    """
    self.visited.add(self.level.situation(self.state))
    outcomes = self.level.outcomes(self.state)
    useful = [action for action, outcome in outcomes.items() if outcome is not None]
    action = int(self.rng.choice(list(outcomes))) if not useful or self.rng.random() < self.explore else int(self.rng.choice(useful))
    if outcomes[action] not in (None, "SOLVED"):  # "SOLVED" ends the run (level completed), None changes nothing
      self.state = outcomes[action]
    return GameAction.from_id(action), {}
