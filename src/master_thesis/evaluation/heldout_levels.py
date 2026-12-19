"""
Two tests of a trained world model on the 20 held-out synthetic levels of a game, which no model trained on (every 50th generated level,
syn1000_validation: ls20 57, 107, ..., 1007; tu93 and wa30 59, 109, ..., 1009). Both first replay the solver's solution of every level in the
game, so we have its frames and the game's facts after every move (ls20: player cell, key look, refills left, lives, ...). The model only ever
sees frames; the facts are only used to score and to sort moves.

planning: can the model play levels it has never seen?
  The model plays through the planner, and the game's facts decide whether it got where it should.
  1. Every 5th frame of a solution is a waypoint (and the last frame, where the level is completed).
  2. The planner gets the waypoint's frame as its goal and at most 15 moves to get there. It plans 5 moves and plays the first
     --replan-every of them (5: the whole plan, as LeWM and DINO-WM's CEM; 1: one move), then plans again.
  3. The waypoint counts as reached when the game's facts equal the solution's at that point (FACTS; the step bar never counts):
       ls20  player cell, key (shape, colour, rotation), refills left, lives, goal, level
       tu93  the exact situation: player node and facing, every sentry and patroller (node and facing; removed ones are gone), the move
             phase, level (engine_search.situation, as the data pipeline tells situations apart)
       wa30  the exact situation: player cell and facing, every box (cell, and who carries it), every helper's cell, level (wa30_solver's
             state, as the data pipeline tells situations apart)
     Once the game is won (the last level completed, where the game stays) only that counts: the helpers or patrollers may stand anywhere.
  Two ways of counting:
    chained      start at the beginning of the level and go from waypoint to waypoint; stop at the first miss. If every waypoint is
                 reached, the planner completed the level on its own.
    independent  try every waypoint on its own, starting from the solution's state at the previous one, so one miss doesn't spoil the rest.
  The independent run also counts loosely: were the player's facts reached at some point of the attempt, whatever the autonomous movers did?
  In tu93 and wa30 the patrollers and helpers move one step with every move of the player, so arriving a move early or late puts them
  elsewhere and misses the exact waypoint. Loose leaves that timing out:
       ls20  the same as reached (nothing moves by itself)
       tu93  player node, how many sentries and patrollers are left (the player removes them), level
       wa30  player cell and facing, every box (cell, and whether the player carries it) that no helper carries in either state, level
  It also reports which kinds of stretches were missed (only walking, a key change, an enemy removed, a box picked up, ...).

events: does the model foresee the small things that decide the game? (needs a grid predictor)
  It doesn't play. It looks directly into the model's imagination at the moments that decide the game. Take the move where an ls20 solution
  steps onto a rotator:
  1. From the frame before that move (and, like the planner, the real frames before it), the model imagines every move of the game (ls20 and
     tu93: up, down, left, right; wa30 also ACTION5, pick up / put down).
  2. In reality, stepping onto the rotator turns the key in the key box at the top of the screen.
  3. Two questions:
     - Does the imagined key box change like the real one? Error 1 = the model imagines no change at all; 0 = exactly right.
     - Is the move onto the rotator the one that changes the key box most of all moves (top-1)? If the model changed the key box for every
       move, or for a random one, it wouldn't understand what causes the event.
  4. The same from up to 5 moves earlier, imagined step by step, as the planner does.
  The events (KINDS), each caused by the player's move, and their places (where the event shows in the frame):
    ls20  rotator, colour changer   the places that changed, without the player and without the step bar (the key box)
          refill                    the places that changed, with the step bar (it fills up again)
    tu93  sentry / patroller removed  the player steps onto the enemy's node: the places under the player afterwards (the node shows the
                                      player instead of the enemy)
    wa30  pick-up, put-down         the places under the box the player takes or lets go of (the box changes colour: in front of the
                                    player 3, carried by the player 0). Walking away from a box in front changes it too (3 -> 4), so the
                                    other moves are not always 0 there: error and cosine say more than top-1
  Not events here: completing a level (the next frame is the next level), and what the patrollers and helpers do by themselves (every move
  of the player lets them step, so no move causes it more than another); part 0 measures those.
  That's part 1. Two smaller parts complete it:
    part 0  where the imagined grid is wrong: at the player (ls20 sprite; wa30 also the box it carries), at the autonomous movers
            (tu93 patrollers; wa30 helpers and the boxes they carry), at the step bar (clock), at the other places that changed (event),
            or elsewhere (static)
    part 2  how highly the planner's distance ranks the solution's own moves among all plans of 5 moves (4^5 = 1,024; wa30 5^5 = 3,125)
  The planner can only plan through an event if the model imagines it, so this explains the misses of the planning test.

Usage: python -m master_thesis.evaluation.heldout_levels <weights.pt> [<weights.pt> ...] [--game ls20|tu93|wa30] [--tests planning events]
       [--distance grid|latent|tiles|patches] [--patch-tokens all|steady] [--levels 57,107] [--device cuda]
"""
import argparse
import itertools
import json
import time

import numpy as np
import torch
from arcengine import GameAction, GameState

from master_thesis.environments.arc_games import GAMES, engine_search, game_module, tu93, validation_levels, wa30, wa30_solver
from master_thesis.environments.arc_games.arc_collection import reset_at_level
from master_thesis.environments.arc_games.levelgen import make_game
from master_thesis.evaluation import lewm_analysis as la
from master_thesis.paths import arc_environments_dir
from master_thesis.training.lewm import ArcGridToPixels, arc_colours

FACTS = {  # per game the engine facts that must all equal the solution's for a waypoint to count as reached (the step bar is never one of them)
  "ls20": ("level", "player_x", "player_y", "key_shape", "key_color", "key_rotation", "refills_left", "lives", "goal_x", "goal_y"),
  "tu93": ("level", "player", "player_rotation", "sentries", "patrollers", "situation"),  # situation: engine_search's digest of every sprite and the move phase, so nothing else may differ either
  "wa30": ("level", "player", "facing", "boxes", "helpers"),  # together exactly wa30_solver's state
}
MISSED = {  # per game: what the miss report calls a fact the closest state got wrong (facts not listed keep their name)
  "ls20": {"player_x": "position", "player_y": "position", "level": "level not completed", "key_shape": "key", "key_color": "key", "key_rotation": "key", "goal_x": "goal", "goal_y": "goal"},
  "tu93": {"player": "position", "player_rotation": "facing", "level": "level not completed", "situation": "other (looks, move phase)"},
  "wa30": {"player": "position", "level": "level not completed"},
}
KINDS = {"ls20": ("rotator", "colour changer", "refill"), "tu93": ("sentry removed", "patroller removed"), "wa30": ("pick-up", "put-down")}  # the event moves the event check looks at
PLACE_KINDS = ("player", "movers", "event", "clock", "static")  # event check part 0: the kinds of grid places the error is split into
BAR_ROWS = {"ls20": slice(61, 63), "tu93": slice(63, 64), "wa30": slice(63, 64)}  # the pixel rows the step bar is drawn in (by the game's interface, over the bottom of the field)


def read_state(game_name, game):
  """The game's facts now (FACTS and more), and where the player's and the autonomous movers' sprites are in the frame, as pixel boxes
  (x, y, width, height): "player_pixels" (wa30: with the box it carries), "mover_pixels" (tu93 patrollers; wa30 helpers and the boxes they
  carry) and, for wa30, "box_pixels" (every box, in the order of "boxes"). Once the game is won every fact reads "won"."""
  level = game.current_level
  scale, dx, dy = game.camera._calculate_scale_and_offset()  # level pixels -> frame pixels as the camera draws them: tu93's levels are smaller than 64 x 64 and drawn centred
  box = lambda sprite: (dx + scale * (sprite.x - game.camera.x), dy + scale * (sprite.y - game.camera.y), scale * sprite.width, scale * sprite.height)
  if game_name == "ls20":
    state = la.read_game_state(game)  # player cell, key, refills, lives, goal
    state |= {"player_pixels": [(4 + 5 * state["player_x"], 5 * state["player_y"], 5, 5)], "mover_pixels": []}  # the player's sprite: 5 x 5 pixels at (4 + 5 * column, 5 * row) of the 12 x 12 field
  elif game_name == "tu93":
    player = next(iter(level.get_sprites_by_name(tu93.PLAYER)), None)  # None once an enemy has removed the player (game over)
    sentries, patrollers = level.get_sprites_by_tag(tu93.SENTRY_TAG), level.get_sprites_by_tag(tu93.PATROLLER_TAG)
    state = {"level": game.level_index + 1, "player": (player.x, player.y) if player else None, "player_rotation": player.rotation if player else None,
             "sentries": tuple(sorted((sprite.x, sprite.y, sprite.rotation) for sprite in sentries)), "patrollers": tuple(sorted((sprite.x, sprite.y, sprite.rotation) for sprite in patrollers)),
             "situation": engine_search.situation(game, tu93.hidden), "player_pixels": [box(player)] if player else [], "mover_pixels": [box(sprite) for sprite in patrollers]}
  else:
    _, (player, facing, boxes, helpers, carriers) = wa30_solver.from_game(game)  # cells on wa30_solver's padded grid; carriers: per box -1 nobody, 0 the player, 1 + i helper i
    box_sprites = level.get_sprites_by_tag(wa30.BOX_TAG)  # in the order of boxes (from_game reads them the same way)
    state = {"level": game.level_index + 1, "player": player, "facing": facing, "boxes": tuple(zip(boxes, carriers)), "helpers": helpers,
             "player_pixels": [box(sprite) for sprite in level.get_sprites_by_tag(wa30.PLAYER_TAG)] + [box(sprite) for sprite, carrier in zip(box_sprites, carriers) if carrier == 0],
             "mover_pixels": [box(sprite) for sprite in level.get_sprites_by_tag(wa30.HELPER_TAG)] + [box(sprite) for sprite, carrier in zip(box_sprites, carriers) if carrier > 0],
             "box_pixels": [box(sprite) for sprite in box_sprites]}
  if game._state == GameState.WIN:  # the last level completed: the game stays in it, and where the movers stand no longer matters
    state |= {fact: "won" for fact in FACTS[game_name]}
  return state


def places_under(boxes, margin=0):
  """The grid places (8 x 8 pixels each) that pixel boxes (x, y, width, height) cover, each box grown by margin pixels on every side. -> [64]"""
  covered = np.zeros((8, 8), bool)
  for x, y, width, height in boxes:
    covered[max(y - margin, 0) // 8:min(y + height - 1 + margin, 63) // 8 + 1, max(x - margin, 0) // 8:min(x + width - 1 + margin, 63) // 8 + 1] = True
  return covered.reshape(-1)  # places row by row, as in the grid


def changed_places(before_grid, after_grid, before, after):
  """For one move: per grid place (8 x 8 pixels each), how many pixels changed, leaving out the player's own sprite (wa30: and the box it
  carries) where it was and where it is now. Plain walking then counts 0 everywhere but at the step bar and the autonomous movers; a key box
  that turns, a refill that vanishes or the shrinking step bar count. -> [64]"""
  diff = before_grid.reshape(64, 64) != after_grid.reshape(64, 64)  # True where a pixel differs between the two frames  [64, 64]
  for x, y, width, height in before["player_pixels"] + after["player_pixels"]:  # the player in both frames, blanked with 1 pixel around it
    diff[max(y - 1, 0):y + height + 1, max(x - 1, 0):x + width + 1] = False
  return diff.reshape(8, 8, 8, 8).sum(axis=(1, 3)).reshape(-1)  # [64, 64] -> 8 x 8 places of 8 x 8 pixels -> changed pixels per place, places row by row as in the grid  [64]


def main() -> None:
  parser = argparse.ArgumentParser(description="Tests on the 20 held-out synthetic levels of a game: planning and grid events")
  parser.add_argument("checkpoints", nargs="+", help="weights files (absolute, or relative to models/lewm)")
  parser.add_argument("--game", choices=GAMES, default="ls20", help="the game the models were trained on")
  parser.add_argument("--tests", nargs="+", choices=["planning", "events"], default=["planning", "events"])
  parser.add_argument("--distance", choices=["grid", "latent", "tiles", "patches"], default="grid", help="planning: what the planner measures the distance to a waypoint with (tiles: WARC runs, patches: DINO-WM runs, --tests planning)")
  parser.add_argument("--patch-tokens", choices=["all", "steady"], default="all", help="planning with distance grid: every place alike, or 1 - how often it changes")
  parser.add_argument("--replan-every", type=int, default=5, help="planning: moves of a plan played before planning again (5 = the whole plan, as LeWM's and DINO-WM's CEM; 1 = plan 5, play 1, plan again)")
  parser.add_argument("--levels", default=None, help="comma-separated levels (default: the game's 20 held-out ones)")
  parser.add_argument("--device", default="cuda")
  cli = parser.parse_args()
  name, actions = cli.game, game_module(cli.game).ACTIONS  # the game and its moves (ls20, tu93: 1-4; wa30: 1-5)
  device, levels = cli.device, [int(level) for level in cli.levels.split(",")] if cli.levels else validation_levels(game_module(name))  # the levels from --levels, else the 20 held-out ones
  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)  # print with the seconds since the start, so a long run shows its progress
  specs = json.loads((arc_environments_dir() / name / "syn1000" / "levels.json").read_text())["levels"]  # every generated level: its layout ("spec": ls20 where the rotators, colour changers, ... are) and the solver's solution
  env = make_game(f"{name}-syn1000")  # the local game with all generated levels, made once; reset_at_level jumps to any level
  grid_of = lambda observation: np.asarray(observation.frame[-1], dtype=np.uint8).reshape(-1)  # the frame the game shows after a move (the last frame of its animation) as 4,096 colour numbers
  bar = np.zeros((64, 64), bool)
  bar[BAR_ROWS[name]] = True  # the step bar's pixels  [64, 64]

  recorded = {}  # per level everything both tests need, recorded once for all models
  for level in levels:
    solution = [int(action) for action in specs[str(level)]["solution"]]  # the solver's moves
    observation = reset_at_level(env, level)  # start the level
    grids, states = [grid_of(observation)], [read_state(name, env._game)]  # its first frame, and the engine's state then, read straight from the game
    for action in solution:  # replay the solution move by move, keeping every frame and every state
      observation = env.step(GameAction.from_id(action))
      grids.append(grid_of(observation))
      states.append(read_state(name, env._game))
    kinds, event_pixels = [], []  # what each move of the solution did, from the engine states before and after it; for tu93 and wa30 where its event shows (pixel boxes)
    for before, after in zip(states[:-1], states[1:]):
      kind, pixels = None, []
      if after["level"] != before["level"]:  # the level changed (completed): not used
        pass
      elif name == "ls20":
        spec = specs[str(level)]["spec"]
        cell, previous = (after["player_x"], after["player_y"]), (before["player_x"], before["player_y"])  # the player's cell after and before the move
        same = all(after[fact] == before[fact] for fact in ("key_shape", "key_color", "key_rotation", "refills_left", "goal_x", "goal_y", "lives"))  # nothing but the player's place changed
        kind = (None if cell == previous  # the player didn't move (walked into a wall): not used
                else "refill" if after["refills_left"] < before["refills_left"]  # a refill was taken
                else "rotator" if cell in {tuple(c) for c in spec["rotators"]} else "colour changer" if cell in {tuple(c) for c in spec["colorers"]}  # stepped onto one (positions from the layout)
                else "plain" if same else None)  # only walked; anything else (a life lost, ...) is not used
      elif name == "tu93":
        kind = (None if after["player"] == before["player"]  # the move was blocked (it still costs a step): not used
                else "sentry removed" if len(after["sentries"]) < len(before["sentries"]) else "patroller removed" if len(after["patrollers"]) < len(before["patrollers"])  # the player stepped onto an enemy
                else "plain")  # only walked (the patrollers stepped too)
        pixels = after["player_pixels"]  # an enemy is removed where the player arrives: that node now shows the player instead of the enemy
      else:
        changed = [index for index, (old, new) in enumerate(zip(before["boxes"], after["boxes"])) if (old[1] == 0) != (new[1] == 0)]  # the box the player took or let go of (carrier 0 = the player)
        kind = ("pick-up" if changed and after["boxes"][changed[0]][1] == 0 else "put-down" if changed  # ACTION5 with a box in front, or with the box carried
                else "plain" if after["player"] != before["player"] else None)  # only walked (the helpers may have stepped); a turn without a step, or an ACTION5 that did nothing: not used
        pixels = [after["box_pixels"][index] for index in changed]  # that box: it changes colour where it stands
      kinds.append(kind)
      event_pixels.append(pixels)
    places = [changed_places(grids[t], grids[t + 1], states[t], states[t + 1]) for t in range(len(solution))]  # per move: changed pixels per grid place, the player left out  [moves, 64]
    plain = [t for t, kind in enumerate(kinds) if kind == "plain"]  # the moves that only walked
    # clock places: the places of the step bar that change even when the player only walks  [64]
    clock = np.any([((grids[t] != grids[t + 1]).reshape(64, 64) & bar).reshape(8, 8, 8, 8).any(axis=(1, 3)).reshape(-1) for t in plain], axis=0) if plain else np.zeros(64, bool)
    events = {t: ((places[t] > 0) & (~clock if kind != "refill" else True)) if name == "ls20" else places_under(event_pixels[t])  # per event move the places it shows in: ls20 rotator / colour changer without the step bar (leaves the key box), a refill with it (the bar fills up)
              for t, kind in enumerate(kinds) if kind in KINDS[name]}
    recorded[level] = {"actions": solution, "grids": grids, "states": states, "kinds": kinds, "places": places, "plain": plain, "clock": clock, "events": events}
  counts = {kind: sum(r["kinds"].count(kind) for r in recorded.values()) for kind in KINDS[name] + ("plain",)}  # how many moves of each kind, over all levels
  say(f"{name}: {len(levels)} levels recorded, {sum(len(r['actions']) for r in recorded.values())} moves: " + ", ".join(f"{kind} {count}" for kind, count in counts.items()))

  for checkpoint in cli.checkpoints:  # every model gets the same tests on the same recordings
    net, info = la.load_checkpoint(checkpoint, device)

    if "planning" in cli.tests:
      parameters = argparse.Namespace(**{**la.EXPERIMENT_PARAMETERS["full"], "replan_every": cli.replan_every}, device=device, distance=cli.distance, patch_tokens=cli.patch_tokens, actions=actions)  # the standard planner settings (plans of 5 moves, cost = closest approach, waypoint every 5) + how many moves are played per plan, the distance and the game's moves
      # the frame numbers of a solution's waypoints: every 5th frame, plus the last one (the level completed) if it isn't one already; e.g. 23 frames -> [5, 10, 15, 20, 22]
      waypoints = lambda count: list(range(parameters.waypoint_every, count, parameters.waypoint_every)) + ([count - 1] if (count - 1) % parameters.waypoint_every else [])
      loosely = {  # the loose count: the player's facts reached, whatever the autonomous movers did (see the module docstring)
        "ls20": lambda now, want: all(now[fact] == want[fact] for fact in FACTS["ls20"]),  # nothing moves by itself: the same as reached
        "tu93": lambda now, want: all(now[fact] == want[fact] for fact in ("level", "player")) and all(len(now[fact]) == len(want[fact]) for fact in ("sentries", "patrollers")),  # the same node, the same enemies removed
        "wa30": lambda now, want: all(now[fact] == want[fact] for fact in ("level", "player", "facing")) and (now["boxes"] == want["boxes"] or all(  # the same cell and facing, and
          box == wanted for box, wanted in zip(now["boxes"], want["boxes"]) if box[1] < 1 and wanted[1] < 1)),  # every box no helper carries (carrier -1 nobody, 0 the player) where it should be
      }[name]

      def attempt(episode, observation, target, played):
        """Let the planner play towards one waypoint, from wherever the game is now, for at most 15 moves (3 plans). Reached when the game's facts
        equal the solution's at the waypoint. played: the frames and moves before the current frame, so the planner starts with the real history.
        Returns (reached or not, loosely reached at some point or not, the game's observation afterwards, the facts its closest state still got
        wrong, the frames and moves played so far)."""
        grid, planner, steps = grid_of(observation), la.ExhaustivePlanner(net, info["img_size"], episode["grids"][target], parameters, played=played), 0  # a new planner whose goal is the waypoint's frame
        want = episode["states"][target]  # the solution's engine state at the waypoint
        now = read_state(name, env._game)
        current = closest = [fact for fact in FACTS[name] if now[fact] != want[fact]]  # which facts of the game now differ from the wanted ones (empty list = reached)
        loose = loosely(now, want)
        while current and steps < 3 * parameters.waypoint_every and observation.state not in (GameState.GAME_OVER, GameState.WIN):  # until reached, 15 moves used, or the game ended
          observation = env.step(GameAction.from_id(planner.act(grid)))  # the planner chooses a move, the real game plays it
          grid, steps, now = grid_of(observation), steps + 1, read_state(name, env._game)
          current = [fact for fact in FACTS[name] if now[fact] != want[fact]]
          loose = loose or loosely(now, want)
          closest = current if len(current) < len(closest) else closest  # remember the state with the fewest wrong facts, for the miss report
        return not current, loose, observation, closest, (planner.frames, planner.moves)

      rows, misses, totals = [], {}, {}  # per level its counts; per kind of miss how often; per kind of stretch (all, missed)
      for level in levels:
        episode = recorded[level]
        targets = waypoints(len(episode["grids"]))  # this level's waypoints (frame numbers)
        observation, chained, played = reset_at_level(env, level), 0, ((), ())
        for target in targets:  # chained: from the level start, one waypoint after another, each attempt going on from where the last one ended (with its history)
          hit, _, observation, _, played = attempt(episode, observation, target, played)
          if not hit:  # the first miss ends the chain
            break
          chained += 1
        independent = loose_count = 0
        for number, target in enumerate(targets):  # independent: every waypoint on its own, from the solution's state at the previous waypoint, so one miss doesn't spoil the rest
          observation = reset_at_level(env, level)
          replayed = targets[number - 1] if number else 0  # replay the solution up to the previous waypoint (the first waypoint starts at the level start)
          for step in range(replayed):
            observation = env.step(GameAction.from_id(episode["actions"][step]))
          hit, loose, _, closest, _ = attempt(episode, observation, target, (episode["grids"][:replayed], episode["actions"][:replayed]))  # the replayed frames and moves are the history
          independent, loose_count = independent + hit, loose_count + loose
          # what this stretch of the solution did besides moving the player, e.g. "key" or "refills_left" (ls20: from the facts at the previous and
          # this waypoint), "pick-up, with helpers" (tu93, wa30: its event moves, the level completed, and whether autonomous movers are there)
          before, after = episode["states"][replayed], episode["states"][target]
          if name == "ls20":
            changed = {"level completed" if fact == "level" else "key" if fact.startswith("key") else "goal" if fact.startswith("goal") else fact
                       for fact in FACTS[name] if fact not in ("player_x", "player_y") and before[fact] != after[fact]}
          else:
            movers = "patrollers" if name == "tu93" else "helpers"
            changed = ({episode["kinds"][t] for t in range(replayed, target)} & set(KINDS[name])) | ({"level completed"} if after["level"] != before["level"] else set()) | ({f"with {movers}"} if before[movers] else set())
          kind = ", ".join(sorted(changed) or ["only the player moves"])
          so_far = totals.get(kind, [0, 0, 0])
          totals[kind] = [so_far[0] + 1, so_far[1] + (not hit), so_far[2] + (not loose)]  # per kind of stretch: how many there were, how many were missed, how many missed loosely too
          if not hit:  # a miss: what its closest state still got wrong (tu93's situation only when nothing else is wrong), counted per kind of stretch
            got_wrong = sorted({MISSED[name].get(fact, fact) for fact in closest if fact != "situation" or closest == ["situation"]})
            key = f"segment: {kind} | closest state wrong in: {', '.join(got_wrong)}"
            misses[key] = misses.get(key, 0) + 1
        rows.append((level, len(targets), chained, independent, loose_count, chained == len(targets)))  # level, waypoints, chained reached, independent reached, independent loosely reached, completed (the chain reached them all)
      total = sum(row[1] for row in rows)  # all waypoints of all levels
      say(f"{info['id']} {name} planning [{cli.distance}, {cli.patch_tokens} tokens, replan every {cli.replan_every}]: chained {sum(row[2] for row in rows)}/{total}, independent {sum(row[3] for row in rows)}/{total}, "
          f"independent loosely {sum(row[4] for row in rows)}/{total}, levels completed {sum(row[5] for row in rows)}/{len(rows)} | "
          + " ".join(f"L{level} {chained}/{independent}/{loose}/{count}" for level, count, chained, independent, loose, _ in rows))  # per level chained / independent / loosely / waypoints
      say(f"{info['id']}: independent waypoints by what the solution's stretch did (missed / missed loosely / all): "
          + "; ".join(f"{kind} {missed}/{missed_loosely}/{count}" for kind, (count, missed, missed_loosely) in sorted(totals.items(), key=lambda item: -item[1][0])))
      say(f"{info['id']}: independent misses by what the stretch did and what the closest state got wrong:")
      for key, count in sorted(misses.items(), key=lambda item: -item[1]):
        say(f"    {count:3d}  {key}")

    if "events" in cli.tests:
      if getattr(net, "grid_predictor", None) is None:  # this test looks at the imagined grid, so the model needs a grid predictor
        raise ValueError(f"{info['id']} has no grid predictor (train it with extensions.patch_joint)")
      with torch.no_grad():  # only imagining, no training: no gradients
        to_pixels = ArcGridToPixels(info["img_size"], arc_colours(net))
        one_hot = lambda moves: torch.nn.functional.one_hot(torch.as_tensor(moves, device=device).long() - 1, la.ACTION_DIM).float()  # moves as LeWM's 9 numbers each: move 1 -> [1, 0, 0, 0, 0, 0, 0, 0, 0], ...
        imagine = lambda grids, moves: net.rollout_grid(grids, net.action_encoder(one_hot(moves)))  # from real grids [S, F, 64, 768] (the start frame last), the moves played in them and then the K moves to imagine [S, F - 1 + K] -> the grid after each of the K moves [S, K, 64, 768]
        frames = net.grid_predictor.num_frames  # like the planner, every imagination starts from the start frame and up to frames - 1 real frames before it
        first = lambda s: max(s - frames + 1, 0)  # the oldest real frame an imagination from frame s starts from
        patch = {level: torch.cat([net.encode_grid(to_pixels(torch.as_tensor(np.stack(r["grids"][start:start + 64]), device=device))) for start in range(0, len(r["grids"]), 64)])
                 for level, r in recorded.items()}  # the encoder's grid of every recorded frame, 64 frames at a time (the "real" grids the imagination is compared with)  [frames, 64, 768]
        say(f"== {info['id']} {name} events: grid of layer {net.grid_predictor.layer}; clock places per level: median {np.median([r['clock'].sum() for r in recorded.values()]):.0f}")

        # part 0: where is the imagined grid wrong? From many states of the solutions the model imagines the next 5 moves; its error at every
        # place is compared with the error of "nothing changes" there, separately for the kinds of places
        sums = {(kind, k): np.zeros(3) for kind in PLACE_KINDS for k in range(5)}  # per kind of place and step: [model's error, error of "nothing changes", number of places], added up over everything
        for level, r in recorded.items():
          starts = list(range(max(2, frames - 1), len(r["actions"]) - 4))  # every state of the solution that has 5 more moves after it and the full history before it
          if not starts:
            continue
          real = torch.stack([patch[level][s + 1:s + 6] for s in starts])  # the real grids of the 5 frames after each start  [S, 5, 64, 768]
          copy_error = (real - patch[level][starts][:, None]).square().mean(dim=-1).cpu().numpy()  # error of "nothing changes" (keep the start grid), per place  [S, 5, 64]
          error = (imagine(torch.stack([patch[level][first(s):s + 1] for s in starts]), torch.as_tensor([r["actions"][first(s):s + 5] for s in starts])) - real).square().mean(dim=-1).cpu().numpy()  # the model's error, imagining the solution's next 5 moves, per place  [S, 5, 64]
          kinds = np.zeros((len(starts), 5, 64), int)  # which kind every place is, per start and step: 0 player, 1 movers, 2 event, 3 clock, 4 static
          for i, s in enumerate(starts):
            for k in range(5):
              begin, end = r["states"][s], r["states"][s + k + 1]  # the states at the start and after k + 1 moves
              player = places_under(begin["player_pixels"] + end["player_pixels"], margin=1)  # the places under the player's sprite (with a 1-pixel margin), where it starts and where it is after k + 1 moves
              movers = places_under(begin["mover_pixels"] + end["mover_pixels"], margin=1)  # the same for the autonomous movers (none in ls20)
              changed = changed_places(r["grids"][s], r["grids"][s + k + 1], begin, end) > 0  # places that changed since the start, the player left out
              kinds[i, k] = np.where(player, 0, np.where(movers, 1, np.where(r["clock"], 3, np.where(changed, 2, 4))))  # player first; then the movers; else the step bar (clock); else changed (event); else static
          for k in range(5):  # add this level's errors to the sums, per kind of place
            for index, kind in enumerate(PLACE_KINDS):
              chosen = kinds[:, k] == index
              sums[(kind, k)] += [error[:, k][chosen].sum(), copy_error[:, k][chosen].sum(), chosen.sum()]
        say("part 0: grid error per kind of place (imagined error / error of copying the start frame; static: mean imagined error per place x 1000; kinds without places left out)")
        for k in range(5):
          parts = []
          for kind in PLACE_KINDS:  # player, movers, event, clock: model's error / error of "nothing changes" (1 = no better); static places don't change, so there it is the model's own error x 1000
            error, copy, count = sums[(kind, k)]
            if count:
              parts.append(f"{kind} {error / max(copy, 1e-9):.2f}" if kind != "static" else f"static {1000 * error / count:.1f}")
          say(f"   k={k + 1}: " + ", ".join(parts))

        # part 1: for every event move of a solution (ls20 onto a rotator, ...; see KINDS): does the imagined grid change at the event's places
        # like the real one, and does the move that causes the event change them more than the game's other moves would?
        results = {(kind, k): [] for kind in KINDS[name] for k in range(1, 6)}  # per kind of event and how many moves ahead it is imagined: one result per event
        false_alarms, empty = {kind: [] for kind in KINDS[name]}, {kind: 0 for kind in KINDS[name]}
        for level, r in recorded.items():
          plain_imagined = torch.cat([imagine(patch[level][first(t):t + 1][None], torch.as_tensor([r["actions"][first(t):t + 1]]))[:, 0] for t in r["plain"]]) if r["plain"] else None  # the model's grid after each plain move (only walking), imagined from the real grids before it  [plain moves, 64, 768]
          for t, event in r["events"].items():  # every event move of the solution; t = its number, event = its places  [64]
            kind = r["kinds"][t]
            if not event.any():  # nothing visible changed (rare): counted, not measured
              empty[kind] += 1
              continue
            places = torch.as_tensor(np.flatnonzero(event), device=device)  # those places' numbers (0-63)
            before, after = patch[level][t][places], patch[level][t + 1][places]  # their real grid before and after the event move
            real = (after - before).flatten()  # the real change at those places, all numbers in one vector
            if plain_imagined is not None:  # false alarm: how much the model changes these places after moves that only walk, relative to the real event's change (should be ~0)
              false_alarms[kind].append(((plain_imagined[:, places] - patch[level][r["plain"]][:, places]).flatten(1).norm(dim=1) / real.norm()).median().item())
            for k in range(1, 6):  # imagine the event from k - 1 moves before it (k = 1: from the real frame right before)
              s = t - k + 1  # the frame the imagination starts from
              if s < 0:  # the solution doesn't go back that far
                break
              moves = torch.as_tensor([r["actions"][first(s):t] + [move] for move in actions])  # one move list per move of the game: the moves played in the real frames before s, the solution's moves up to the event, then that move as the event move  [moves, s - first(s) + k]
              grids = imagine(patch[level][first(s):s + 1][None].expand(len(actions), -1, -1, -1), moves)  # the model imagines them all from the real frame s and the ones before it  [moves, k, 64, 768]
              previous = (patch[level][s] if k == 1 else grids[0, k - 2])[places]  # the grid right before the event move: real for k = 1, else imagined (the same for all: same moves so far)
              changes = (grids[:, k - 1][:, places] - previous).flatten(1)  # how much each move changes the event's places in the imagination  [moves, event places x 768]
              solution = actions.index(r["actions"][t])  # which of them is the solution's move (the one that causes the event)
              norms = changes.norm(dim=1)  # the size of each move's imagined change  [moves]
              results[(kind, k)].append({"error": ((grids[solution, k - 1][places] - after).square().sum() / real.square().sum()).item(),  # imagined vs real after the event, relative to the real change: 1 = no better than imagining no change, 0 = exact
                                         "change": (norms[solution] / real.norm()).item(),  # size of the imagined change / size of the real change (1 = as big as in reality)
                                         "cosine": torch.nn.functional.cosine_similarity(changes[solution], real, dim=0).item(),  # direction: 1 = changes the same way as reality, 0 = unrelated
                                         "top1": float(norms.argmax().item() == solution),  # 1 if the solution's move changes the event places most of all moves
                                         "ratio": (norms[solution] / torch.cat([norms[:solution], norms[solution + 1:]]).mean().clamp(min=1e-8)).item()})  # its change / the other moves' mean change
        say(f"part 1: imagined grid on the event places (median over events; error 1 = no better than 'nothing changes'; top-1 = the solution's move changes them most of the {len(actions)})")
        for kind in KINDS[name]:  # per kind of event and per k: the median of each number over all events (top-1: the share of events)
          alarms = np.median(false_alarms[kind]) if false_alarms[kind] else float("nan")
          say(f"   {kind}: {counts[kind]} moves, {empty[kind]} without visible event places; plain moves change the same places by {alarms:.2f} of the real event change")
          for k in range(1, 6):
            rows = results[(kind, k)]
            if rows:
              median = lambda column: np.median([row[column] for row in rows])
              say(f"      k={k} ({len(rows):3d}): error {median('error'):.2f}, change {median('change'):.2f}, cosine {median('cosine'):.2f}, "
                  f"top-1 {np.mean([row['top1'] for row in rows]):.0%}, ratio to the other moves {median('ratio'):.1f}")

        # part 2: would the planner's distance choose the solution? For every stretch between two waypoints (as in the planning test) all plans
        # of 5 moves are imagined and ordered exactly as ExhaustivePlanner orders them; we look up where the solution's moves come in
        sequences = torch.tensor(list(itertools.product(actions, repeat=5)), device=device)  # all plans (4^5 = 1,024; wa30 5^5 = 3,125), in the planner's order  [plans, 5]
        weights = {"grid all": torch.ones_like(net.grid_predictor.change_rate), "grid steady": 1 - net.grid_predictor.change_rate}  # both ways of weighing the places, as in the planner
        ranks = []  # per stretch: which kinds of moves it holds, and the solution's rank under each weighing
        for level, r in recorded.items():
          count = len(r["grids"])
          targets = list(range(5, count, 5)) + ([count - 1] if (count - 1) % 5 else [])  # the waypoints, as in the planning test
          for number, target in enumerate(targets):
            start = targets[number - 1] if number else 0  # the stretch runs from the previous waypoint (or the level start) to this one
            played = torch.as_tensor(r["actions"][first(start):start], device=device, dtype=sequences.dtype)  # the moves played in the real frames before the start
            grids = imagine(patch[level][first(start):start + 1][None].expand(len(sequences), -1, -1, -1), torch.cat([played[None].expand(len(sequences), -1), sequences], dim=1))  # all plans imagined from the real frame at the start and the ones before it  [plans, 5, 64, 768]
            place_distance = (grids - patch[level][target]).square().sum(dim=-1)  # distance of every imagined grid to the waypoint's grid, per place  [plans, 5, 64]
            place_moves = torch.cat([patch[level][start][None, None].expand(len(sequences), 1, -1, -1), grids], dim=1).diff(dim=1).square().sum(dim=-1)  # size of every imagined move, per place  [plans, 5, 64]
            solution = torch.as_tensor(r["actions"][start:target], device=device)  # the solution's moves in this stretch (5, or fewer in the last stretch)
            matches = (sequences[:, :len(solution)] == solution).all(dim=1)  # which plans begin with exactly the solution's moves  [plans] True / False
            stretch = {"kinds": {r["kinds"][t] for t in range(start, target)}}  # what happens in this stretch: e.g. {"plain", "rotator"}
            for weighing, weight in weights.items():  # distance and order exactly as in ExhaustivePlanner.act
              grid_moves = (place_moves * weight).sum(dim=-1).flatten()
              distance = (place_distance * weight).sum(dim=-1) / grid_moves[grid_moves > 1e-3 * grid_moves.max()].median().clamp(min=1e-8)  # in imagined moves  [plans, 5]
              cost = distance.min(dim=-1).values  # closest approach to the waypoint
              by_end = torch.argsort(distance[:, -1], stable=True)
              order = by_end[torch.argsort(cost[by_end], stable=True)]  # all plans, best first
              stretch[weighing] = int(torch.nonzero(matches[order]).min().item())  # the position of the first plan that begins with the solution's moves (0 = the planner would choose it)
            ranks.append(stretch)
        say(f"part 2: rank of the solution's moves among {len(sequences):,} sequences ({len(ranks)} stretches; median rank, rank 1, top 10)")
        for kind in KINDS[name] + ("none",):  # separately for stretches with each kind of event, or none of these (only walking)
          chosen = [s for s in ranks if (kind in s["kinds"] if kind != "none" else not (s["kinds"] & set(KINDS[name])))]
          if chosen:
            say(f"   stretches with {kind} ({len(chosen)}):")
            for weighing in weights:
              values = np.array([s[weighing] for s in chosen])
              say(f"      {weighing:12s} median {np.median(values) + 1:6.0f}, rank 1 {np.mean(values == 0):4.0%}, top 10 {np.mean(values < 10):4.0%}")  # median rank (counted from 1), share ranked first, share in the top 10
  say("done")


if __name__ == "__main__":
  main()
