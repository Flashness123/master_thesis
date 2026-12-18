"""
Two tests of a trained world model on the 20 held-out ls20 levels (57, 107, ..., 1007), which no model trained on. Both first replay the
solver's solution of every level in the game, so we have its frames and the game's facts after every move (player cell, key look, refills
left, lives, ...). The model only ever sees frames; the facts are only used to score and to sort moves.

planning: can the model play levels it has never seen?
  The model plays through the planner, and the game's facts decide whether it got where it should.
  1. Every 5th frame of a solution is a waypoint (and the last frame, where the level is completed).
  2. The planner gets the waypoint's frame as its goal and at most 15 moves to get there.
  3. The waypoint counts as reached when the game's facts equal the solution's at that point (the step bar doesn't count).
  Two ways of counting:
    chained      start at the beginning of the level and go from waypoint to waypoint; stop at the first miss. If every waypoint is
                 reached, the planner completed the level on its own.
    independent  try every waypoint on its own, starting from the solution's state at the previous one, so one miss doesn't spoil the rest.
  It also reports which kinds of stretches were missed (only walking, a key change, a refill, ...).

events: does the model foresee the small things that decide the game? (needs a grid predictor)
  It doesn't play. It looks directly into the model's imagination at the moments that decide the game. Take the move where the solution
  steps onto a rotator:
  1. From the frame before that move (and, like the planner, the real frames before it), the model imagines all four moves (up, down, left, right).
  2. In reality, stepping onto the rotator turns the key in the key box at the top of the screen.
  3. Two questions:
     - Does the imagined key box change like the real one? Error 1 = the model imagines no change at all; 0 = exactly right.
     - Is the move onto the rotator the one that changes the key box most of the four (top-1)? If the model changed the key box for every
       move, or for a random one, it wouldn't understand what causes the event.
  4. The same from up to 5 moves earlier, imagined step by step, as the planner does.
  That's done for rotators, colour changers and refills (part 1). Two smaller parts complete it:
    part 0  where the imagined grid is wrong: at the player, at the places an event changed, at the step bar, or elsewhere
    part 2  how highly the planner's distance ranks the solution's own moves among all 1,024 plans of 5 moves
  The planner can only plan through a key change or a refill if the model imagines it, so this explains the misses of the planning test.

Usage: python -m master_thesis.evaluation.heldout_levels <weights.pt> [<weights.pt> ...] [--tests planning events] [--distance grid|latent|tiles|patches]
       [--patch-tokens all|steady] [--levels 57,107] [--device cuda]
"""
import argparse
import itertools
import json
import time

import numpy as np
import torch
from arcengine import GameAction, GameState

from master_thesis.environments.arc_games.arc_collection import reset_at_level
from master_thesis.environments.arc_games.levelgen import make_game
from master_thesis.evaluation import lewm_analysis as la
from master_thesis.paths import arc_environments_dir
from master_thesis.training.lewm import ArcGridToPixels

HELD_OUT_LEVELS = list(range(57, 1008, 50))  # the 20 levels no model trained on: 57, 107, ..., 1007 (every 50th generated level, syn1000_validation)
FACTS = ("level", "player_x", "player_y", "key_shape", "key_color", "key_rotation", "refills_left", "lives", "goal_x", "goal_y")  # engine facts that must all equal the solution's for a waypoint to count as reached (the step bar is not one of them)
KINDS = ("rotator", "colour changer", "refill")  # the event moves the event check looks at
PLACE_KINDS = ("player", "event", "clock", "static")  # event check part 0: the four kinds of grid places the error is split into


def changed_places(before_grid, after_grid, before, after):
  """For one move: per grid place (8 x 8 pixels each), how many pixels changed, leaving out the player's own sprite where it was and where it
  is now. Plain walking then counts 0 everywhere; a key box that turns, a refill that vanishes or the shrinking step bar count. -> [64]"""
  diff = before_grid.reshape(64, 64) != after_grid.reshape(64, 64)  # True where a pixel differs between the two frames  [64, 64]
  for state in (before, after):  # the player's sprite in both frames: 5 x 5 pixels at (x, y) = (4 + 5 * column, 5 * row) of the 12 x 12 field, blanked with 1 pixel around it
    x, y = 4 + 5 * state["player_x"], 5 * state["player_y"]
    diff[max(y - 1, 0):y + 6, max(x - 1, 0):x + 6] = False
  return diff.reshape(8, 8, 8, 8).sum(axis=(1, 3)).reshape(-1)  # [64, 64] -> 8 x 8 places of 8 x 8 pixels -> changed pixels per place, places row by row as in the grid  [64]


def main() -> None:
  parser = argparse.ArgumentParser(description="Tests on the 20 held-out synthetic ls20 levels: planning and grid events")
  parser.add_argument("checkpoints", nargs="+", help="weights files (absolute, or relative to models/lewm)")
  parser.add_argument("--tests", nargs="+", choices=["planning", "events"], default=["planning", "events"])
  parser.add_argument("--distance", choices=["grid", "latent", "tiles", "patches"], default="grid", help="planning: what the planner measures the distance to a waypoint with (tiles: WARC runs, patches: DINO-WM runs, --tests planning)")
  parser.add_argument("--patch-tokens", choices=["all", "steady"], default="all", help="planning with distance grid: every place alike, or 1 - how often it changes")
  parser.add_argument("--levels", default=None, help="comma-separated levels (default: the 20 held-out ones)")
  parser.add_argument("--device", default="cuda")
  cli = parser.parse_args()
  device, levels = cli.device, [int(level) for level in cli.levels.split(",")] if cli.levels else HELD_OUT_LEVELS  # the levels from --levels, else the 20 held-out ones
  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)  # print with the seconds since the start, so a long run shows its progress
  specs = json.loads((arc_environments_dir() / "ls20" / "syn1000" / "levels.json").read_text())["levels"]  # every generated level: its layout ("spec": where the rotators, colour changers, ... are) and the solver's solution
  env = make_game("ls20-syn1000")  # the local ls20 game with all generated levels, made once; reset_at_level jumps to any level
  grid_of = lambda observation: np.asarray(observation.frame[-1], dtype=np.uint8).reshape(-1)  # the frame the game shows after a move (the last frame of its animation) as 4,096 colour numbers

  recorded = {}  # per level everything both tests need, recorded once for all models
  for level in levels:
    actions, spec = specs[str(level)]["solution"], specs[str(level)]["spec"]  # the solver's moves (1-4) and the level's layout
    observation = reset_at_level(env, level)  # start the level
    grids, states = [grid_of(observation)], [la.read_game_state(env._game)]  # its first frame, and the engine's state then (player cell, key, refills, lives, goal), read straight from the game
    for action in actions:  # replay the solution move by move, keeping every frame and every state
      observation = env.step(GameAction.from_id(int(action)))
      grids.append(grid_of(observation))
      states.append(la.read_game_state(env._game))
    kinds = []  # what each move of the solution did, from the engine states before and after it
    for before, after in zip(states[:-1], states[1:]):
      cell, previous = (after["player_x"], after["player_y"]), (before["player_x"], before["player_y"])  # the player's cell after and before the move
      same = all(after[fact] == before[fact] for fact in ("key_shape", "key_color", "key_rotation", "refills_left", "goal_x", "goal_y", "lives"))  # nothing but the player's place changed
      kinds.append(None if after["level"] != before["level"] or cell == previous  # the level changed, or the player didn't move (walked into a wall): not used
                   else "refill" if after["refills_left"] < before["refills_left"]  # a refill was taken
                   else "rotator" if cell in {tuple(c) for c in spec["rotators"]} else "colour changer" if cell in {tuple(c) for c in spec["colorers"]}  # stepped onto one (positions from the layout)
                   else "plain" if same else None)  # only walked; anything else (a life lost, ...) is not used
    places = [changed_places(grids[t], grids[t + 1], states[t], states[t + 1]) for t in range(len(actions))]  # per move: changed pixels per grid place, the player left out  [moves, 64]
    plain = [t for t, kind in enumerate(kinds) if kind == "plain"]  # the moves that only walked
    recorded[level] = {"actions": [int(a) for a in actions], "grids": grids, "states": states, "kinds": kinds, "places": places, "plain": plain,
                       "clock": np.any([places[t] > 0 for t in plain], axis=0) if plain else np.zeros(64, bool)}  # clock places: those that change even when the player only walks (the step bar)  [64]
  counts = {kind: sum(r["kinds"].count(kind) for r in recorded.values()) for kind in KINDS + ("plain",)}  # how many moves of each kind, over all levels
  say(f"{len(levels)} levels recorded, {sum(len(r['actions']) for r in recorded.values())} moves: " + ", ".join(f"{kind} {count}" for kind, count in counts.items()))

  for checkpoint in cli.checkpoints:  # every model gets the same tests on the same recordings
    net, info = la.load_checkpoint(checkpoint, device)

    if "planning" in cli.tests:
      parameters = argparse.Namespace(**la.EXPERIMENT_PARAMETERS["full"], device=device, distance=cli.distance, patch_tokens=cli.patch_tokens)  # the standard planner settings (plans of 5 moves, replan every 5, cost = closest approach, waypoint every 5) + the distance
      # the frame numbers of a solution's waypoints: every 5th frame, plus the last one (the level completed) if it isn't one already; e.g. 23 frames -> [5, 10, 15, 20, 22]
      waypoints = lambda count: list(range(parameters.waypoint_every, count, parameters.waypoint_every)) + ([count - 1] if (count - 1) % parameters.waypoint_every else [])

      def attempt(episode, observation, target, played):
        """Let the planner play towards one waypoint, from wherever the game is now, for at most 15 moves (3 plans). Reached when the game's facts
        equal the solution's at the waypoint. played: the frames and moves before the current frame, so the planner starts with the real history.
        Returns (reached or not, the game's observation afterwards, the facts its closest state still got wrong, the frames and moves played so far)."""
        grid, planner, steps = grid_of(observation), la.ExhaustivePlanner(net, info["img_size"], episode["grids"][target], parameters, played=played), 0  # a new planner whose goal is the waypoint's frame
        want = episode["states"][target]  # the solution's engine state at the waypoint
        wrong = lambda: [fact for state in [la.read_game_state(env._game)] for fact in FACTS if state[fact] != want[fact]]  # which facts of the game now differ from the wanted ones (empty list = reached)
        current = closest = wrong()
        while current and steps < 3 * parameters.waypoint_every and observation.state not in (GameState.GAME_OVER, GameState.WIN):  # until reached, 15 moves used, or the game ended
          observation = env.step(GameAction.from_id(planner.act(grid)))  # the planner chooses a move, the real game plays it
          grid, steps = grid_of(observation), steps + 1
          current = wrong()
          closest = current if len(current) < len(closest) else closest  # remember the state with the fewest wrong facts, for the miss report
        return not current, observation, closest, (planner.frames, planner.moves)

      rows, misses, totals = [], {}, {}  # per level its counts; per kind of miss how often; per kind of stretch (all, missed)
      for level in levels:
        episode = recorded[level]
        targets = waypoints(len(episode["grids"]))  # this level's waypoints (frame numbers)
        observation, chained, played = reset_at_level(env, level), 0, ((), ())
        for target in targets:  # chained: from the level start, one waypoint after another, each attempt going on from where the last one ended (with its history)
          hit, observation, _, played = attempt(episode, observation, target, played)
          if not hit:  # the first miss ends the chain
            break
          chained += 1
        independent = 0
        for number, target in enumerate(targets):  # independent: every waypoint on its own, from the solution's state at the previous waypoint, so one miss doesn't spoil the rest
          observation = reset_at_level(env, level)
          replayed = targets[number - 1] if number else 0  # replay the solution up to the previous waypoint (the first waypoint starts at the level start)
          for step in range(replayed):
            observation = env.step(GameAction.from_id(int(episode["actions"][step])))
          hit, _, closest, _ = attempt(episode, observation, target, (episode["grids"][:replayed], episode["actions"][:replayed]))  # the replayed frames and moves are the history
          independent += hit
          # what this stretch of the solution changed besides the player's place, from the facts at the previous and this waypoint, e.g. "key" or "refills_left"
          before, after = episode["states"][targets[number - 1] if number else 0], episode["states"][target]
          changed = sorted({"level completed" if fact == "level" else "key" if fact.startswith("key") else "goal" if fact.startswith("goal") else fact
                            for fact in FACTS if fact not in ("player_x", "player_y") and before[fact] != after[fact]}) or ["only the player moves"]
          kind = ", ".join(changed)
          totals[kind] = [totals.get(kind, [0, 0])[0] + 1, totals.get(kind, [0, 0])[1] + (not hit)]  # per kind of stretch: how many there were, how many were missed
          if not hit:  # a miss: what its closest state still got wrong, counted per kind of stretch
            got_wrong = sorted({"position" if fact.startswith("player") else "level not completed" if fact == "level" else "key" if fact.startswith("key") else "goal" if fact.startswith("goal") else fact for fact in closest})
            key = f"segment: {kind} | closest state wrong in: {', '.join(got_wrong)}"
            misses[key] = misses.get(key, 0) + 1
        rows.append((level, len(targets), chained, independent, chained == len(targets)))  # level, waypoints, chained reached, independent reached, completed (the chain reached them all)
      total = sum(row[1] for row in rows)  # all waypoints of all levels
      say(f"{info['id']} planning [{cli.distance}, {cli.patch_tokens} tokens]: chained {sum(row[2] for row in rows)}/{total}, independent {sum(row[3] for row in rows)}/{total}, "
          f"levels completed {sum(row[4] for row in rows)}/{len(rows)} | " + " ".join(f"L{level} {chained}/{independent}/{count}" for level, count, chained, independent, _ in rows))
      say(f"{info['id']}: independent waypoints by what the solution's stretch changed (missed / all): "
          + "; ".join(f"{kind} {missed}/{count}" for kind, (count, missed) in sorted(totals.items(), key=lambda item: -item[1][0])))
      say(f"{info['id']}: independent misses by what the stretch changed and what the closest state got wrong:")
      for key, count in sorted(misses.items(), key=lambda item: -item[1]):
        say(f"    {count:3d}  {key}")

    if "events" in cli.tests:
      if getattr(net, "grid_predictor", None) is None:  # this test looks at the imagined grid, so the model needs a grid predictor
        raise ValueError(f"{info['id']} has no grid predictor (train it with extensions.patch_joint)")
      with torch.no_grad():  # only imagining, no training: no gradients
        to_pixels = ArcGridToPixels(info["img_size"])
        one_hot = lambda moves: torch.nn.functional.one_hot(torch.as_tensor(moves, device=device).long() - 1, la.ACTION_DIM).float()  # moves 1-4 as LeWM's 9 numbers each: move 1 -> [1, 0, 0, 0, 0, 0, 0, 0, 0], ...
        imagine = lambda grids, moves: net.rollout_grid(grids, net.action_encoder(one_hot(moves)))  # from real grids [S, F, 64, 768] (the start frame last), the moves played in them and then the K moves (1-4) to imagine [S, F - 1 + K] -> the grid after each of the K moves [S, K, 64, 768]
        frames = net.grid_predictor.num_frames  # like the planner, every imagination starts from the start frame and up to frames - 1 real frames before it
        first = lambda s: max(s - frames + 1, 0)  # the oldest real frame an imagination from frame s starts from
        patch = {level: torch.cat([net.encode_grid(to_pixels(torch.as_tensor(np.stack(r["grids"][start:start + 64]), device=device))) for start in range(0, len(r["grids"]), 64)])
                 for level, r in recorded.items()}  # the encoder's grid of every recorded frame, 64 frames at a time (the "real" grids the imagination is compared with)  [frames, 64, 768]
        say(f"== {info['id']} events: grid of layer {net.grid_predictor.layer}; clock places per level: median {np.median([r['clock'].sum() for r in recorded.values()]):.0f}")

        # part 0: where is the imagined grid wrong? From many states of the solutions the model imagines the next 5 moves; its error at every
        # place is compared with the error of "nothing changes" there, separately for four kinds of places
        sums = {(kind, k): np.zeros(3) for kind in PLACE_KINDS for k in range(5)}  # per kind of place and step: [model's error, error of "nothing changes", number of places], added up over everything
        for level, r in recorded.items():
          starts = list(range(max(2, frames - 1), len(r["actions"]) - 4))  # every state of the solution that has 5 more moves after it and the full history before it
          if not starts:
            continue
          real = torch.stack([patch[level][s + 1:s + 6] for s in starts])  # the real grids of the 5 frames after each start  [S, 5, 64, 768]
          copy_error = (real - patch[level][starts][:, None]).square().mean(dim=-1).cpu().numpy()  # error of "nothing changes" (keep the start grid), per place  [S, 5, 64]
          error = (imagine(torch.stack([patch[level][first(s):s + 1] for s in starts]), torch.as_tensor([r["actions"][first(s):s + 5] for s in starts])) - real).square().mean(dim=-1).cpu().numpy()  # the model's error, imagining the solution's next 5 moves, per place  [S, 5, 64]
          kinds = np.zeros((len(starts), 5, 64), int)  # which kind every place is, per start and step: 0 player, 1 event, 2 clock, 3 static
          for i, s in enumerate(starts):
            for k in range(5):
              player = np.zeros((8, 8), bool)  # the places under the player's sprite (5 x 5 pixels plus a 1-pixel margin), where it starts and where it is after k + 1 moves
              for state in (r["states"][s], r["states"][s + k + 1]):
                x, y = 4 + 5 * state["player_x"], 5 * state["player_y"]
                player[max(y - 1, 0) // 8:min(y + 5, 63) // 8 + 1, max(x - 1, 0) // 8:min(x + 5, 63) // 8 + 1] = True  # pixel rows / columns -> grid places (8 pixels each)
              changed = changed_places(r["grids"][s], r["grids"][s + k + 1], r["states"][s], r["states"][s + k + 1]) > 0  # places that changed since the start, the player left out
              kinds[i, k] = np.where(player.reshape(-1), 0, np.where(r["clock"], 2, np.where(changed, 1, 3)))  # player first; else the step bar (clock); else changed (event); else static
          for k in range(5):  # add this level's errors to the sums, per kind of place
            for index, kind in enumerate(PLACE_KINDS):
              chosen = kinds[:, k] == index
              sums[(kind, k)] += [error[:, k][chosen].sum(), copy_error[:, k][chosen].sum(), chosen.sum()]
        say("part 0: grid error per kind of place (imagined error / error of copying the start frame; static: mean imagined error per place x 1000)")
        for k in range(5):
          parts = []
          for kind in PLACE_KINDS:  # player, event, clock: model's error / error of "nothing changes" (1 = no better); static places don't change, so there it is the model's own error x 1000
            error, copy, count = sums[(kind, k)]
            parts.append(f"{kind} {error / max(copy, 1e-9):.2f}" if kind != "static" else f"static {1000 * error / max(count, 1):.1f}")
          say(f"   k={k + 1}: " + ", ".join(parts))

        # part 1: for every event move of a solution (onto a rotator, onto a colour changer, taking a refill): does the imagined grid change at the
        # event's places like the real one, and does the move that causes the event change them more than the other three moves would?
        results = {(kind, k): [] for kind in KINDS for k in range(1, 6)}  # per kind of event and how many moves ahead it is imagined: one result per event
        false_alarms, empty = {kind: [] for kind in KINDS}, {kind: 0 for kind in KINDS}
        for level, r in recorded.items():
          plain_imagined = torch.cat([imagine(patch[level][first(t):t + 1][None], torch.as_tensor([r["actions"][first(t):t + 1]]))[:, 0] for t in r["plain"]]) if r["plain"] else None  # the model's grid after each plain move (only walking), imagined from the real grids before it  [plain moves, 64, 768]
          for t, kind in enumerate(r["kinds"]):  # every move of the solution; t = its number
            if kind not in KINDS:  # only the event moves
              continue
            event = (r["places"][t] > 0) & (~r["clock"] if kind != "refill" else True)  # the places this event changed: rotator / colour changer without the step bar (leaves the key box); a refill with it (the bar fills up)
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
              moves = torch.as_tensor([r["actions"][first(s):t] + [move] for move in la.ACTIONS])  # 4 move lists: the moves played in the real frames before s, the solution's moves up to the event, then each of the four moves as the event move  [4, s - first(s) + k]
              grids = imagine(patch[level][first(s):s + 1][None].expand(4, -1, -1, -1), moves)  # the model imagines all four from the real frame s and the ones before it  [4, k, 64, 768]
              previous = (patch[level][s] if k == 1 else grids[0, k - 2])[places]  # the grid right before the event move: real for k = 1, else imagined (the same for all four: same moves so far)
              changes = (grids[:, k - 1][:, places] - previous).flatten(1)  # how much each of the four moves changes the event's places in the imagination  [4, event places x 768]
              solution = la.ACTIONS.index(r["actions"][t])  # which of the four is the solution's move (the one that causes the event)
              norms = changes.norm(dim=1)  # the size of each move's imagined change  [4]
              results[(kind, k)].append({"error": ((grids[solution, k - 1][places] - after).square().sum() / real.square().sum()).item(),  # imagined vs real after the event, relative to the real change: 1 = no better than imagining no change, 0 = exact
                                         "change": (norms[solution] / real.norm()).item(),  # size of the imagined change / size of the real change (1 = as big as in reality)
                                         "cosine": torch.nn.functional.cosine_similarity(changes[solution], real, dim=0).item(),  # direction: 1 = changes the same way as reality, 0 = unrelated
                                         "top1": float(norms.argmax().item() == solution),  # 1 if the solution's move changes the event places most of the four
                                         "ratio": (norms[solution] / torch.cat([norms[:solution], norms[solution + 1:]]).mean().clamp(min=1e-8)).item()})  # its change / the other three's mean change
        say("part 1: imagined grid on the event places (median over events; error 1 = no better than 'nothing changes'; top-1 = the solution's move changes them most of the four)")
        for kind in KINDS:  # per kind of event and per k: the median of each number over all events (top-1: the share of events)
          alarms = np.median(false_alarms[kind]) if false_alarms[kind] else float("nan")
          say(f"   {kind}: {counts[kind]} moves, {empty[kind]} without visible event places; plain moves change the same places by {alarms:.2f} of the real event change")
          for k in range(1, 6):
            rows = results[(kind, k)]
            if rows:
              median = lambda name: np.median([row[name] for row in rows])
              say(f"      k={k} ({len(rows):3d}): error {median('error'):.2f}, change {median('change'):.2f}, cosine {median('cosine'):.2f}, "
                  f"top-1 {np.mean([row['top1'] for row in rows]):.0%}, ratio to the other moves {median('ratio'):.1f}")

        # part 2: would the planner's distance choose the solution? For every stretch between two waypoints (as in the planning test) all 1,024
        # plans of 5 moves are imagined and ordered exactly as ExhaustivePlanner orders them; we look up where the solution's moves come in
        sequences = torch.tensor(list(itertools.product(la.ACTIONS, repeat=5)), device=device)  # all 1,024 plans, moves 1-4, in the planner's order  [1024, 5]
        weights = {"grid all": torch.ones_like(net.grid_predictor.change_rate), "grid steady": 1 - net.grid_predictor.change_rate}  # both ways of weighing the places, as in the planner
        ranks = []  # per stretch: which kinds of moves it holds, and the solution's rank under each weighing
        for level, r in recorded.items():
          count = len(r["grids"])
          targets = list(range(5, count, 5)) + ([count - 1] if (count - 1) % 5 else [])  # the waypoints, as in the planning test
          for number, target in enumerate(targets):
            start = targets[number - 1] if number else 0  # the stretch runs from the previous waypoint (or the level start) to this one
            played = torch.as_tensor(r["actions"][first(start):start], device=device, dtype=sequences.dtype)  # the moves played in the real frames before the start
            grids = imagine(patch[level][first(start):start + 1][None].expand(len(sequences), -1, -1, -1), torch.cat([played[None].expand(len(sequences), -1), sequences], dim=1))  # all 1,024 plans imagined from the real frame at the start and the ones before it  [1024, 5, 64, 768]
            place_distance = (grids - patch[level][target]).square().sum(dim=-1)  # distance of every imagined grid to the waypoint's grid, per place  [1024, 5, 64]
            place_moves = torch.cat([patch[level][start][None, None].expand(len(sequences), 1, -1, -1), grids], dim=1).diff(dim=1).square().sum(dim=-1)  # size of every imagined move, per place  [1024, 5, 64]
            solution = torch.as_tensor(r["actions"][start:target], device=device)  # the solution's moves in this stretch (5, or fewer in the last stretch)
            matches = (sequences[:, :len(solution)] == solution).all(dim=1)  # which plans begin with exactly the solution's moves  [1024] True / False
            stretch = {"kinds": {r["kinds"][t] for t in range(start, target)}}  # what happens in this stretch: e.g. {"plain", "rotator"}
            for name, weight in weights.items():  # distance and order exactly as in ExhaustivePlanner.act
              grid_moves = (place_moves * weight).sum(dim=-1).flatten()
              distance = (place_distance * weight).sum(dim=-1) / grid_moves[grid_moves > 1e-3 * grid_moves.max()].median().clamp(min=1e-8)  # in imagined moves  [1024, 5]
              cost = distance.min(dim=-1).values  # closest approach to the waypoint
              by_end = torch.argsort(distance[:, -1], stable=True)
              order = by_end[torch.argsort(cost[by_end], stable=True)]  # all plans, best first
              stretch[name] = int(torch.nonzero(matches[order]).min().item())  # the position of the first plan that begins with the solution's moves (0 = the planner would choose it)
            ranks.append(stretch)
        say(f"part 2: rank of the solution's moves among 1,024 sequences ({len(ranks)} stretches; median rank, rank 1, top 10)")
        for kind in KINDS + ("none",):  # separately for stretches with a rotator, a colour changer, a refill, or none of these (only walking)
          chosen = [s for s in ranks if (kind in s["kinds"] if kind != "none" else not (s["kinds"] & set(KINDS)))]
          if chosen:
            say(f"   stretches with {kind} ({len(chosen)}):")
            for name in weights:
              values = np.array([s[name] for s in chosen])
              say(f"      {name:12s} median {np.median(values) + 1:6.0f}, rank 1 {np.mean(values == 0):4.0%}, top 10 {np.mean(values < 10):4.0%}")  # median rank (counted from 1), share ranked first, share in the top 10
  say("done")


if __name__ == "__main__":
  main()
