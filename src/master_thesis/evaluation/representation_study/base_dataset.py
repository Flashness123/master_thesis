"""
The shared data of the representation study: game states of training and held-out levels, the engine's facts about each, a per-pixel object
map of every frame, and counterfactual frames (the same state with one thing changed). Engine facts only score the models, they never train one.

How it is collected, per level of ls20-syn1000 (200 training levels drawn at random, the 20 held-out levels 57, 107, ..., 1007):
  solution     the solver's solution, played in the local game: every state before a move, the move taken, the engine's facts
  branches     from every 4th state of the solution, up to 4 random moves (stopping before a game over or a completed level): states off the
               solution path, so the probes also see players, keys and energies the solution never shows
  edits        held-out levels only, every 2nd state of the solution: the same frame with one thing changed, rendered by the engine without a move
                 player_moved    the player one cell further, onto a free neighbour cell               relevant
                 refill_removed  one refill gone                                                        relevant
                 key_turned      the key turned by 90 degrees                                           relevant
                 key_to_goal     the key given the goal's look (shape, colour, rotation)                relevant
                 goal_moved      the goal moved one cell, onto a free neighbour cell                    relevant
                 hidden_wall     a cell the player can never reach toggled between wall and floor        irrelevant (the reachable cells stay the same)
               each with the number of pixels it changed (for the pairs with equal pixel counts)
  goal steps   held-out levels only: the last move of the solution, onto the goal, once with the matching key (completes the level) and once with
               the key turned (the goal blocks like a wall): the frame before, the move, the frame the engine shows after it

Object classes per pixel (CLASSES): floor, wall, player, goal, goal_symbol (the key look the goal asks for), refill, rotator, colour_changer,
platform, key (the key box), energy_bar, hud. Exact: each class's pixels are those that differ between the frame rendered with all sprites and
rendered without that class's sprites.

Run:   python -m master_thesis.evaluation.representation_study.base_dataset      (about 10 minutes on a laptop CPU)
Output: <STABLEWM_HOME>/evaluation/ls20/representation_study/base.npz and base.json (names of the classes, edit kinds, facts, levels)
"""

from __future__ import annotations

import argparse
import json

import time

import numpy as np

from master_thesis.evaluation.lewm_analysis import ENERGY_BAR, read_game_state
from master_thesis.paths import arc_environments_dir, evaluation_dir

GAME = "ls20-syn1000"
HELD_OUT = [57 + 50 * i for i in range(20)]
CLASSES = ("floor", "wall", "player", "goal", "goal_symbol", "refill", "rotator", "colour_changer", "platform", "key", "energy_bar", "hud")
EDITS = ("player_moved", "refill_removed", "key_turned", "key_to_goal", "goal_moved", "hidden_wall")
RELEVANT = {"player_moved": True, "refill_removed": True, "key_turned": True, "key_to_goal": True, "goal_moved": True, "hidden_wall": False}

# sprite names of the ls20 game (obfuscated in the original, see environments/arc_games/ls20.py), grouped into the object classes
WALL, PLAYER, GOAL, GOAL_SYMBOL, REFILL, ROTATOR, COLORER = "ihdgageizm", "sfqyzhzkij", "rjlbuycveu", "kvynsvxbpi", "npxgalaybz", "rhsxkxzdjz", "soyhouuebz"
GOAL_PARTS = ("nszegiawib", "hoswmpiqkw", "vjotnebuqo")  # the goal's frame and markers around it
PLATFORMS = ("lujfinsby_t", "kapcaakvb_b", "tihiodtoj_l", "yjgargdic_r")
MOUNTS = ("krdypjjivz", "mxfhnkdzvf", "ubyunwkbpx", "fesygzfqui")  # the wall piece behind a platform
KEY_BOX = "wgmbtyhvbc"
HUD = ("eqatonpohu", "ghizzeqtoh", "xvrpzkggig", "sqpmiygfvh")
CLASS_SPRITES = {"wall": (WALL,) + MOUNTS, "platform": PLATFORMS, "goal": (GOAL,) + GOAL_PARTS, "goal_symbol": (GOAL_SYMBOL,), "refill": (REFILL,),
                 "rotator": (ROTATOR,), "colour_changer": (COLORER,), "player": (PLAYER,), "hud": HUD, "key": (KEY_BOX,)}  # painted in this order: later ones win

cell_of = lambda x, y: ((x - 4) // 5, y // 5)  # pixel position of a sprite -> cell (column, row) of the 12 x 12 field, as the game's movement uses it
pixel_of = lambda cell: (4 + 5 * cell[0], 5 * cell[1])
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def render(game, sprites=None):
  """the frame the game would show now, from all sprites (or only the given ones) [4096] uint8, without making a move"""
  return np.asarray(game.camera.render(game.current_level.get_sprites() if sprites is None else sprites), dtype=np.uint8).reshape(-1)


def object_map(game, frame):
  """per pixel the object class index (CLASSES) [4096] uint8: a class's pixels are those that change when its sprites are left out of the render"""
  sprites = game.current_level.get_sprites()
  classes = np.zeros(4096, np.uint8)  # 0 = floor
  for name, members in CLASS_SPRITES.items():
    without = render(game, [s for s in sprites if s.name not in members])
    classes[without != frame] = CLASSES.index(name)
  bar = np.zeros((64, 64), bool)
  bar[ENERGY_BAR] = True
  classes[bar.reshape(-1)] = CLASSES.index("energy_bar")
  return classes


def set_key(game, shape: int, color: int, rotation: int):
  """give the key another look and redraw the key box, as the game does at a level start"""
  base_colour = type(game).step.__globals__["epeqflmtfc"]  # the game file holds the key's base colour as a module constant (its module is not importable by name)
  game.fwckfzsyc, game.hiaauhahz, game.cklxociuu = shape, color, rotation
  game.htkmubhry.pixels = game.ijessuuig[shape].pixels.copy()
  game.htkmubhry.color_remap(base_colour, game.tnkekoeuk[color])
  game.htkmubhry.set_rotation(game.dhksvilbb[rotation])


def layout(game):
  """the field as cells: walls, cells holding an object or the player, and the cells the player can reach (walking, platforms ignored)"""
  sprites = game.current_level.get_sprites()
  walls = {cell_of(s.x, s.y) for s in sprites if s.name in (WALL,) + MOUNTS}
  objects = {cell_of(s.x - (s.name == REFILL), s.y - (s.name == REFILL)) for s in sprites if s.name in (GOAL, REFILL, ROTATOR, COLORER) + PLATFORMS}
  player = cell_of(game.gudziatsk.x, game.gudziatsk.y)
  reachable, todo = {player}, [player]
  while todo:
    column, row = todo.pop()
    for dc, dr in NEIGHBOURS:
      nxt = (column + dc, row + dr)
      if 0 <= nxt[0] < 12 and 0 <= nxt[1] < 12 and nxt not in walls and nxt not in reachable:
        reachable.add(nxt)
        todo.append(nxt)
  return walls, objects | {player}, reachable, any(s.name in PLATFORMS for s in sprites)


def edited_frames(game, rng):
  """
  GETS: the game at some state; rng.
  DOES: makes each edit of EDITS that is possible here, renders the frame, reads the facts and the object map, and undoes the edit.
  RETURNS: [(edit kind, frame [4096], object map [4096], facts)].
  """
  out, original = [], render(game)
  record = lambda kind: out.append((kind, render(game), object_map(game, render(game)), read_game_state(game)))
  walls, occupied, reachable, has_platforms = layout(game)
  free = lambda cell: 0 <= cell[0] < 12 and 0 <= cell[1] < 12 and cell not in walls and cell not in occupied
  player = game.gudziatsk
  start = (player.x, player.y)
  steps = [(dc, dr) for dc, dr in NEIGHBOURS if free((cell_of(*start)[0] + dc, cell_of(*start)[1] + dr))]
  if steps:  # player_moved
    dc, dr = steps[rng.integers(len(steps))]
    player.set_position(start[0] + 5 * dc, start[1] + 5 * dr)
    record("player_moved")
    player.set_position(*start)
  refills = game.current_level.get_sprites_by_tag(REFILL)
  if refills:  # refill_removed
    refill = refills[rng.integers(len(refills))]
    game.current_level.remove_sprite(refill)
    record("refill_removed")
    game.current_level.add_sprite(refill)
  key = (game.fwckfzsyc, game.hiaauhahz, game.cklxociuu)
  set_key(game, key[0], key[1], (key[2] + 1) % 4)  # key_turned
  record("key_turned")
  set_key(game, *key)
  state = read_game_state(game)
  if state["goal_shape"] >= 0 and (state["goal_shape"], state["goal_color"], state["goal_rotation"]) != key:  # key_to_goal (only when it does not match already)
    set_key(game, state["goal_shape"], state["goal_color"], state["goal_rotation"])
    record("key_to_goal")
    set_key(game, *key)
  if state["goal_x"] >= 0:  # goal_moved: the goal and its frame sprites together, one cell
    goal_pixel = pixel_of((state["goal_x"], state["goal_y"]))
    parts = [s for s in game.current_level.get_sprites() if s.name in (GOAL, GOAL_SYMBOL) + GOAL_PARTS and abs(s.x - goal_pixel[0]) <= 3 and abs(s.y - goal_pixel[1]) <= 3]
    moves = [(dc, dr) for dc, dr in NEIGHBOURS if free((state["goal_x"] + dc, state["goal_y"] + dr))]
    if moves:
      dc, dr = moves[rng.integers(len(moves))]
      for s in parts:
        s.set_position(s.x + 5 * dc, s.y + 5 * dr)
      record("goal_moved")
      for s in parts:
        s.set_position(s.x - 5 * dc, s.y - 5 * dr)
  if not has_platforms:  # hidden_wall: a cell with no reachable neighbour (platforms could carry the player elsewhere, so not in their levels)
    hidden = lambda cell: cell not in reachable and cell not in occupied and all((cell[0] + dc, cell[1] + dr) not in reachable for dc, dr in NEIGHBOURS)
    removable = [s for s in game.current_level.get_sprites_by_tag(WALL) if s.name == WALL and hidden(cell_of(s.x, s.y))]
    floors = [(c, r) for c in range(12) for r in range(12) if (c, r) not in walls and hidden((c, r))]
    if removable and (not floors or rng.random() < 0.5):  # a wall turned into floor
      wall = removable[rng.integers(len(removable))]
      game.current_level.remove_sprite(wall)
      record("hidden_wall")
      game.current_level.add_sprite(wall)
    elif floors:  # a floor cell turned into wall
      template = game.current_level.get_sprites_by_tag(WALL)[0]
      wall = template.clone().set_position(*pixel_of(floors[rng.integers(len(floors))]))
      game.current_level.add_sprite(wall)
      record("hidden_wall")
      game.current_level.remove_sprite(wall)
  assert np.array_equal(render(game), original), "an edit was not undone"
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description="Base data of the representation study (module docstring)")
  parser.add_argument("--train-levels", type=int, default=200)
  parser.add_argument("--branch-every", type=int, default=4)
  parser.add_argument("--branch-moves", type=int, default=4)
  parser.add_argument("--edit-every", type=int, default=2)
  parser.add_argument("--seed", type=int, default=0)
  cli = parser.parse_args()

  from arcengine import GameAction, GameState

  from master_thesis.environments.arc_games.arc_collection import reset_at_level
  from master_thesis.environments.arc_games.levelgen import make_game

  rng = np.random.default_rng(cli.seed)
  solutions = {int(level): entry["solution"] for level, entry in json.loads((arc_environments_dir() / "ls20" / "syn1000" / "levels.json").read_text())["levels"].items()}
  train = sorted(int(level) for level in rng.choice([level for level in range(8, 1008) if level % 50 != 7], size=cli.train_levels, replace=False))
  env = make_game(GAME)
  grid_of = lambda observation: np.asarray(observation.frame[-1], dtype=np.uint8).reshape(-1)
  states = {"frame": [], "map": [], "facts": [], "level": [], "held_out": [], "branch": [], "episode": [], "step": [], "action": [], "moves_to_go": []}
  edits = {"state": [], "kind": [], "frame": [], "map": [], "facts": [], "pixels_changed": []}
  goal_steps = {"level": [], "action": [], "before_match": [], "after_match": [], "before_wrong": [], "after_wrong": [], "completed_match": [], "completed_wrong": []}
  started, episode = time.time(), 0

  def add_state(frame, game, level, branch, step, action, moves_to_go):
    states["frame"].append(frame)
    states["map"].append(object_map(game, frame))
    states["facts"].append(read_game_state(game))
    for name, value in (("level", level), ("held_out", level in HELD_OUT), ("branch", branch), ("episode", episode), ("step", step), ("action", action), ("moves_to_go", moves_to_go)):
      states[name].append(value)
    return len(states["frame"]) - 1

  for number, level in enumerate(train + HELD_OUT):
    solution = [int(a) for a in solutions[level]]
    observation = reset_at_level(env, level)
    game, baseline = env._game, observation.levels_completed
    for step, action in enumerate(solution):  # the solution: every state before a move
      index = add_state(grid_of(observation), game, level, False, step, action, len(solution) - step)
      if level in HELD_OUT and step % cli.edit_every == 0:
        for kind, frame, classes, facts in edited_frames(game, rng):
          for name, value in (("state", index), ("kind", EDITS.index(kind)), ("frame", frame), ("map", classes), ("facts", facts),
                              ("pixels_changed", int((frame != states["frame"][index]).sum()))):
            edits[name].append(value)
      if level in HELD_OUT and step == len(solution) - 1:  # the step onto the goal, with the matching key
        goal_steps["before_match"].append(grid_of(observation))
      observation = env.step(GameAction.from_id(action))
    if level in HELD_OUT:
      goal_steps["after_match"].append(grid_of(observation))
      goal_steps["completed_match"].append(observation.levels_completed > baseline)
      observation = reset_at_level(env, level)  # again, with the key turned before the last move
      for action in solution[:-1]:
        observation = env.step(GameAction.from_id(action))
      game = env._game
      set_key(game, game.fwckfzsyc, game.hiaauhahz, (game.cklxociuu + 1) % 4)
      goal_steps["before_wrong"].append(render(game))
      observation = env.step(GameAction.from_id(solution[-1]))
      goal_steps["after_wrong"].append(grid_of(observation))
      goal_steps["completed_wrong"].append(observation.levels_completed > baseline)
      goal_steps["level"].append(level)
      goal_steps["action"].append(solution[-1])
    episode += 1
    for start in range(0, len(solution) - 1, cli.branch_every):  # branches off the solution
      observation = reset_at_level(env, level)
      for action in solution[:start]:
        observation = env.step(GameAction.from_id(action))
      game, frame, step = env._game, grid_of(observation), 0
      for _ in range(cli.branch_moves):
        action = int(rng.choice([int(a) for a in observation.available_actions]))
        before = (frame, read_game_state(game), object_map(game, frame))
        observation = env.step(GameAction.from_id(action))
        if observation.state == GameState.GAME_OVER or observation.levels_completed > baseline:
          break
        states["frame"].append(before[0]); states["facts"].append(before[1]); states["map"].append(before[2])
        for name, value in (("level", level), ("held_out", level in HELD_OUT), ("branch", True), ("episode", episode), ("step", step), ("action", action), ("moves_to_go", -1)):
          states[name].append(value)
        frame, step = grid_of(observation), step + 1
      episode += 1
    if number % 20 == 0:
      print(f"[{time.time() - started:5.0f} s] level {level} ({number + 1} of {len(train) + len(HELD_OUT)}): {len(states['frame'])} states, {len(edits['frame'])} edits", flush=True)

  fact_names = list(states["facts"][0])
  out = evaluation_dir(GAME) / "representation_study"
  out.mkdir(parents=True, exist_ok=True)
  arrays = {f"state_{name}": np.asarray(values) for name, values in states.items() if name not in ("facts",)}
  arrays.update({f"state_fact_{name}": np.asarray([facts[name] for facts in states["facts"]]) for name in fact_names})
  arrays.update({f"edit_{name}": np.asarray(values) for name, values in edits.items() if name != "facts"})
  arrays.update({f"edit_fact_{name}": np.asarray([facts[name] for facts in edits["facts"]]) for name in fact_names})
  arrays.update({f"goal_{name}": np.asarray(values) for name, values in goal_steps.items()})
  np.savez_compressed(out / "base.npz", **arrays)
  (out / "base.json").write_text(json.dumps({"classes": CLASSES, "edits": EDITS, "relevant": RELEVANT, "facts": fact_names, "train_levels": train,
                                             "validation_levels": HELD_OUT, "seed": cli.seed}, indent=1))
  kinds = np.asarray(edits["kind"])
  print(f"saved {out / 'base.npz'}: {len(states['frame'])} states ({int(np.sum(states['held_out']))} held-out), "
        + ", ".join(f"{EDITS[k]} {int((kinds == k).sum())}" for k in range(len(EDITS)))
        + f"; goal steps {len(goal_steps['level'])} (completed with matching key {int(np.sum(goal_steps['completed_match']))}, with turned key {int(np.sum(goal_steps['completed_wrong']))})")


if __name__ == "__main__":
  main()
