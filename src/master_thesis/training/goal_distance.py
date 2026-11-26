"""
Fit the goal distance (models/lewm/goal_distance.py) on top of one frozen LeWM checkpoint and the factors one discovery run
found (training/factor_discovery.py), without the game engine, and test whether it sees what matters for reaching a goal.

Steps:
  1. episodes from the checkpoint's own split: training episodes to fit (a tenth of them held out to pick the best update),
     validation episodes to test; successful episodes (they end with the level completed, mostly near-shortest solutions) in a
     larger share (success_share). Every frame of them with its LeWM latent and its exact factor state (factor_state).
  2. TD training: per batch, recorded moves s -> s' of the fit episodes and a goal g: a later frame of the same episode (the
     number of moves geometric with mean goal_mean, at most to the episode's end) or, with probability random_goals, a frame
     of another episode of the same level (so far goals are seen too). IQL's expectile loss (tau) on
     delta = (-1 + gamma * V'(s', g)) - V(s, g), V = -d, V' from a slowly updated copy (EMA); pairs whose frames show the same
     grid are left out (their distance is 0 by construction). A loss that is not finite stops it with an error.
  3. gate on the test episodes, each also for the LeWM's squared latent distance as the planner uses it:
     a. distance: along successful episodes, the rank correlation between d(s_t, s_t+k) and k (k = 1 .. 30)
     b. factors: goal = the frame before a successful episode's last, state = 6 moves earlier; one object of a family whose
        shape is the same in both is given another shape of the family with the same size (the swap counterfactual of
        training/lewm.py), so the changed goal can only be reached by changing that object; how often d rises, per family
     c. pull: along successful episodes towards the frame before their last, the share of moves after which d falls, over all
        moves and over the 5 moves before a family's count or shape changes (e.g. walking to a changer, which can lead away
        from the goal: the latent distance rises there, a goal distance that sees the factors should still fall)
Output: models/goal_distance/<checkpoint id>/distance.pt (state_dict) and config.json (settings, gate, history).

Usage: python -m master_thesis.training.goal_distance --checkpoint <run>/weights.pt --factors <discovery output folder>
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from master_thesis.paths import model_dir


def load_goal_distance(folder, device):
  """
  GETS:    folder -- an output folder of this script (distance.pt, config.json); device.
  RETURNS: {"module" (GoalDistance, eval mode), "factors" (load_factors of its discovery run), "gamma"} for the planner
           (lewm_analysis.ExhaustivePlanner, distance "goal" / "goal+latent").
  """
  from master_thesis.models.lewm.goal_distance import GoalDistance
  from master_thesis.training.factor_dynamics import load_factors

  folder = Path(folder)
  config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
  module = GoalDistance(config["state_dim"], config["latent_dim"], config["hidden"]).to(device)
  module.load_state_dict(torch.load(folder / "distance.pt", map_location=device, weights_only=True))
  return {"module": module.eval(), "factors": load_factors(config["factors"], device), "gamma": config["settings"]["gamma"]}


def fit(args):
  """
  GETS:    args -- checkpoint, factors, device, episodes, test_episodes, success_share, steps, batch, lr, weight_decay, gamma, tau,
           ema, goal_mean, random_goals, hidden, evaluate_every, swap_pairs, seed, output (see main).
  DOES:    the steps of the module docstring.
  RETURNS: the output folder.
  """
  from scipy.stats import spearmanr

  from master_thesis.evaluation import lewm_analysis as la
  from master_thesis.models.lewm.goal_distance import GoalDistance
  from master_thesis.training.factor_dynamics import factor_state, load_factors
  from master_thesis.training.lewm import find_objects

  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)
  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)
  device = args.device
  model, info = la.load_checkpoint(args.checkpoint, device)
  episodes, version, _ = la.rebuild_training_split(info)
  factors = load_factors(args.factors, device)
  count_scale = torch.tensor([scale[0] for scale in factors["scales"]], device=device)

  def load(part, count, keep_grids):
    """`count` episodes of `part`, successful ones in the share success_share -> every frame's latent, factor state, ... on the device"""
    table = episodes[(episodes.part == part) & (episodes.length >= 2)].reset_index(drop=True)
    success = table.success.to_numpy()
    wanted = min(int(success.sum()), int(count * args.success_share))
    picked = np.concatenate([rng.choice(np.flatnonzero(success), wanted, replace=False), rng.choice(np.flatnonzero(~success), min(count - wanted, int((~success).sum())), replace=False)])
    table = table.iloc[picked].reset_index(drop=True)
    rows = np.concatenate([np.arange(offset, offset + length) for offset, length in zip(table.offset, table.length)])
    grids = np.concatenate([la.read_recorded_rows(info["dataset"], version, rows[c:c + 100000])[0] for c in range(0, len(rows), 100000)])
    latent = torch.as_tensor(la.encode_grids(model, info["img_size"], grids, device), device=device).half()
    states, counts, shapes = [], [], []
    for c in range(0, len(grids), 2048):
      state, _, numbers, shape_counts = factor_state(torch.as_tensor(grids[c:c + 2048], device=device).reshape(-1, 64, 64), factors)
      states.append(state.half())
      counts.append((numbers[..., 0] * count_scale).round().long())  # [n, families]
      shapes.append(shape_counts.argmax(dim=-1).masked_fill(shape_counts.sum(dim=-1) == 0, -1))  # the most frequent shape, -1 = no object
    _, grid_id = np.unique(grids, axis=0, return_inverse=True)  # frames showing the same grid share an id
    lengths = table.length.to_numpy()
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    data = {"latent": latent, "state": torch.cat(states), "count": torch.cat(counts), "shape": torch.cat(shapes), "grid_id": torch.as_tensor(grid_id.reshape(-1), device=device),
            "start": torch.as_tensor(starts, device=device), "length": torch.as_tensor(lengths, device=device), "success": success[picked],
            "level": torch.as_tensor(table.level.to_numpy(), device=device), "episode": torch.as_tensor(np.repeat(np.arange(len(table)), lengths), device=device)}
    data["position"] = torch.arange(len(grids), device=device) - data["start"][data["episode"]]
    if keep_grids:
      data["grids"] = grids
    say(f"{part}: {len(table)} episodes ({int(success[picked].sum())} successful), {len(grids)} frames")
    return data

  fit_set, test_set = load("train", args.episodes, False), load("val", args.test_episodes, True)
  held_episodes = torch.as_tensor(rng.choice(len(fit_set["length"]), len(fit_set["length"]) // 10, replace=False), device=device)
  held_frame = torch.isin(fit_set["episode"], held_episodes)
  has_next = fit_set["position"] < fit_set["length"][fit_set["episode"]] - 1
  moves = torch.nonzero(has_next & ~held_frame)[:, 0]  # recorded moves s -> s' of the fit episodes
  fit_frames = torch.nonzero(~held_frame)[:, 0]
  by_level = fit_frames[torch.argsort(fit_set["level"][fit_set["episode"][fit_frames]], stable=True)]  # fit frames sorted by level
  levels_sorted = fit_set["level"][fit_set["episode"][by_level]]
  unique_levels, level_counts = torch.unique_consecutive(levels_sorted, return_counts=True)
  level_first = torch.cumsum(level_counts, 0) - level_counts
  level_slot = {int(level): index for index, level in enumerate(unique_levels.tolist())}
  frame_slot = torch.as_tensor([level_slot.get(int(level), -1) for level in fit_set["level"].tolist()], device=device)[fit_set["episode"]]  # per frame: index of its level in unique_levels

  distance = GoalDistance(fit_set["state"].shape[1], la.D, args.hidden).to(device)
  target = copy.deepcopy(distance).requires_grad_(False)
  optimizer = torch.optim.AdamW(distance.parameters(), lr=args.lr, weight_decay=args.weight_decay)
  pair = lambda net, data, s, g: net(data["latent"][s], data["state"][s], data["latent"][g], data["state"][g])

  def successful_pairs(data, episodes_index):  # (s, g, k) of every pair k = 1..30 moves apart in the given successful episodes
    sources, goals, gaps = [], [], []
    for episode in episodes_index:
      start, length = int(data["start"][episode]), int(data["length"][episode])
      for k in range(1, min(30, length - 1) + 1):
        position = torch.arange(start, start + length - k, device=device)
        sources.append(position), goals.append(position + k), gaps.append(torch.full_like(position, k))
    return torch.cat(sources), torch.cat(goals), torch.cat(gaps)

  @torch.no_grad()
  def rank_correlation(data, sources, goals, gaps):  # (goal distance, latent distance) Spearman with the number of moves
    learned = torch.cat([pair(distance, data, sources[c:c + 65536], goals[c:c + 65536]) for c in range(0, len(sources), 65536)])
    latent = (data["latent"][sources].float() - data["latent"][goals].float()).pow(2).sum(dim=-1)
    return float(spearmanr(learned.cpu(), gaps.cpu())[0]), float(spearmanr(latent.cpu(), gaps.cpu())[0])

  held_successful = [int(e) for e in held_episodes.tolist() if fit_set["success"][e]]
  held_pairs = successful_pairs(fit_set, held_successful)
  say(f"{len(moves)} recorded moves to fit, {len(held_episodes)} episodes held out ({len(held_successful)} successful, {len(held_pairs[0])} pairs to pick the best update)")
  best, best_score, history = None, -2.0, []
  for step in range(1, args.steps + 1):
    s = moves[torch.randint(len(moves), (args.batch,), device=device)]
    episode = fit_set["episode"][s]
    remaining = fit_set["start"][episode] + fit_set["length"][episode] - 1 - s  # moves until the episode's last frame (>= 1)
    gap = (1 + torch.floor(torch.log(torch.rand(args.batch, device=device).clamp(min=1e-9)) / np.log(1 - 1 / args.goal_mean))).long().clamp(max=remaining).clamp(min=1)
    slot = frame_slot[s]
    random_goal = by_level[(level_first[slot] + (torch.rand(args.batch, device=device) * level_counts[slot]).long()).clamp(max=len(by_level) - 1)]
    g = torch.where(torch.rand(args.batch, device=device) < args.random_goals, random_goal, s + gap)
    valid = fit_set["grid_id"][s] != fit_set["grid_id"][g]
    learned = pair(distance, fit_set, s, g)
    with torch.no_grad():
      following = pair(target, fit_set, s + 1, g)  # d'(s', g); 0 where s' shows the goal's grid
    delta = (-1 - args.gamma * following) - (-learned)  # target value - value
    loss = ((args.tau - (delta < 0).float()).abs() * delta.pow(2))[valid].mean()
    if not torch.isfinite(loss):
      raise RuntimeError(f"step {step}: the loss is {loss.item()}, not finite")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(distance.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
      for online, slow in zip(distance.parameters(), target.parameters()):
        slow.mul_(args.ema).add_(online, alpha=1 - args.ema)
    if step % args.evaluate_every == 0 or step == args.steps:
      distance.eval()
      learned_rank, latent_rank = rank_correlation(fit_set, *held_pairs)
      distance.train()
      history.append({"step": step, "loss": float(loss), "held_out_rank_correlation": learned_rank})
      say(f"step {step}: TD loss {loss.item():.4f}, held-out rank correlation with the moves {learned_rank:.3f} (latent distance {latent_rank:.3f})")
      if learned_rank > best_score:
        best_score, best = learned_rank, copy.deepcopy(distance.state_dict())
  distance.load_state_dict(best)
  distance.eval()
  folder = Path(args.output) if args.output else model_dir("goal_distance", info["id"])
  folder.mkdir(parents=True, exist_ok=True)
  torch.save(distance.state_dict(), folder / "distance.pt")  # before the gate: a failing gate keeps the trained distance
  write_config = lambda gate: (folder / "config.json").write_text(json.dumps({"checkpoint": info["id"], "factors": factors["folder"], "state_dim": int(fit_set["state"].shape[1]), "latent_dim": la.D,
                                                                               "hidden": args.hidden, "settings": {key: value for key, value in vars(args).items() if key not in ("checkpoint", "factors", "output")},
                                                                               "gate": gate, "history": history}, indent=2), encoding="utf-8")
  write_config({})
  say(f"written {folder / 'distance.pt'}")

  # gate
  test_successful = [episode for episode in range(len(test_set["length"])) if test_set["success"][episode] and int(test_set["length"][episode]) >= 8]
  gate = {}
  learned_rank, latent_rank = rank_correlation(test_set, *successful_pairs(test_set, test_successful))
  gate["a_rank_correlation"] = {"goal_distance": learned_rank, "latent_distance": latent_rank, "episodes": len(test_successful)}
  say(f"gate a, distance: rank correlation with the number of moves on {len(test_successful)} successful test episodes: goal distance {learned_rank:.3f}, latent distance {latent_rank:.3f}")

  # b: swap one object's shape in the goal (a shape it shares with the state); can only be reached by changing it
  same_size = [[[j for j, other in enumerate(family) if j != i and other.shape == shape.shape] for i, shape in enumerate(family)] for family in factors["shapes"]]
  items = []  # (state frame, goal frame, family, changed goal grid)
  for episode in test_successful:
    start, length = int(test_set["start"][episode]), int(test_set["length"][episode])
    goal, source = start + length - 2, start + length - 8
    grid = test_set["grids"][goal].reshape(64, 64)
    found = find_objects(torch.as_tensor(grid, device=device)[None], factors["colours"], factors["shapes"])["starts"][0]  # [families, 64, 64]
    for family, alternatives in enumerate(same_size):
      shape_now = int(test_set["shape"][goal, family])
      if shape_now < 0 or shape_now != int(test_set["shape"][source, family]) or not alternatives[shape_now]:
        continue
      where = torch.nonzero(found[family] == shape_now + 1)
      if not len(where):
        continue
      row, column = (int(value) for value in where[0])
      old, new = factors["shapes"][family][shape_now].cpu().numpy().astype(bool), factors["shapes"][family][alternatives[shape_now][0]].cpu().numpy().astype(bool)
      changed = grid.copy()
      changed[row:row + old.shape[0], column:column + old.shape[1]][old] = np.bincount(grid.reshape(-1)).argmax()  # the floor
      changed[row:row + new.shape[0], column:column + new.shape[1]][new] = factors["colours"][family]
      items.append((source, goal, family, changed.reshape(-1), alternatives[shape_now][0]))
      if len(items) >= args.swap_pairs:
        break
    if len(items) >= args.swap_pairs:
      break
  if items:  # keep only changed goals that really show the wanted shape (a stamped shape can merge with pixels of the same colour next to it)
    changed = np.stack([item[3] for item in items])
    read = [factor_state(torch.as_tensor(changed[c:c + 2048], device=device).reshape(-1, 64, 64), factors) for c in range(0, len(changed), 2048)]
    changed_state, changed_counts = torch.cat([part[0] for part in read]), torch.cat([part[3] for part in read])
    shows = [bool(changed_counts[index, item[2]].sum() > 0) and int(changed_counts[index, item[2]].argmax()) == item[4] and bool((item[3] != test_set["grids"][item[1]]).any())
             for index, item in enumerate(items)]
    say(f"gate b: {sum(shows)} of {len(items)} changed goals show the wanted shape")
    items, changed, changed_state = [item for item, ok in zip(items, shows) if ok], changed[shows], changed_state[torch.as_tensor(shows, device=device)]
  if items:
    changed_latent = torch.as_tensor(la.encode_grids(model, info["img_size"], changed, device), device=device)
    sources, goals = torch.as_tensor([item[0] for item in items], device=device), torch.as_tensor([item[1] for item in items], device=device)
    families = np.array([item[2] for item in items])
    with torch.no_grad():
      original = pair(distance, test_set, sources, goals)
      swapped = distance(test_set["latent"][sources], test_set["state"][sources], changed_latent, changed_state)
    latent_original = (test_set["latent"][sources].float() - test_set["latent"][goals].float()).pow(2).sum(dim=-1)
    latent_swapped = (test_set["latent"][sources].float() - changed_latent.float()).pow(2).sum(dim=-1)
    rise, latent_rise = (swapped - original).cpu().numpy(), (latent_swapped - latent_original).cpu().numpy()
    gate["b_swap"] = []
    say("gate b, factors: goal changed by one object's shape (state 6 moves before, same shape there); goal distance before -> after, share risen (latent distance alike):")
    for family in sorted(set(families.tolist())):
      selected = families == family
      entry = {"family": factors["names"][family], "pairs": int(selected.sum()), "goal_distance_before": float(original.cpu().numpy()[selected].mean()), "goal_distance_rise": float(rise[selected].mean()),
               "goal_distance_risen_share": float((rise[selected] > 0).mean()), "latent_rise_per_mean_distance": float(latent_rise[selected].mean() / latent_original.cpu().numpy()[selected].mean()),
               "latent_risen_share": float((latent_rise[selected] > 0).mean())}
      gate["b_swap"].append(entry)
      say(f"  family {family} ({entry['family']}), {entry['pairs']} pairs: goal distance {entry['goal_distance_before']:.2f} + {entry['goal_distance_rise']:.2f}, risen in {entry['goal_distance_risen_share']:.0%} | "
          f"latent distance +{entry['latent_rise_per_mean_distance']:.1%} of itself, risen in {entry['latent_risen_share']:.0%}")

  # c: does the distance fall with every move of a successful episode towards the frame before its last?
  falls, latent_falls, before_change = [], [], []
  with torch.no_grad():
    for episode in test_successful:
      start, length = int(test_set["start"][episode]), int(test_set["length"][episode])
      frames = torch.arange(start, start + length - 1, device=device)  # up to the frame before the last (the goal)
      goal = frames[-1:].expand(len(frames))
      learned = pair(distance, test_set, frames, goal)
      latent = (test_set["latent"][frames].float() - test_set["latent"][goal].float()).pow(2).sum(dim=-1)
      moved = test_set["grid_id"][frames[1:]] != test_set["grid_id"][frames[:-1]]  # moves that changed the frame
      changes = ((test_set["count"][frames[1:]] != test_set["count"][frames[:-1]]) | (test_set["shape"][frames[1:]] != test_set["shape"][frames[:-1]])).any(dim=1)  # a family changes with this move
      soon = torch.zeros_like(changes)
      for offset in range(1, 6):  # the 5 moves before a change
        soon[:-offset] |= changes[offset:]
      falls.append((learned[1:] < learned[:-1])[moved]), latent_falls.append((latent[1:] < latent[:-1])[moved]), before_change.append((soon & ~changes)[moved])
  falls, latent_falls, before_change = torch.cat(falls).float(), torch.cat(latent_falls).float(), torch.cat(before_change)
  gate["c_falls"] = {"all_moves": {"moves": int(len(falls)), "goal_distance": float(falls.mean()), "latent_distance": float(latent_falls.mean())},
                     "before_a_change": {"moves": int(before_change.sum()), "goal_distance": float(falls[before_change].mean()) if before_change.any() else None,
                                         "latent_distance": float(latent_falls[before_change].mean()) if before_change.any() else None}}
  say(f"gate c, pull: share of moves after which the distance to the goal falls (successful test episodes): all {len(falls)} moves: goal distance {falls.mean():.3f}, latent distance {latent_falls.mean():.3f} | "
      f"the {int(before_change.sum())} moves before a family changes: goal distance {gate['c_falls']['before_a_change']['goal_distance']}, latent distance {gate['c_falls']['before_a_change']['latent_distance']}")

  write_config(gate)
  say(f"written {folder / 'config.json'}")
  return folder


def main():
  parser = argparse.ArgumentParser(description="Fit a goal distance (moves to a goal) on top of a frozen LeWM and discovered factors, with its gate (no game engine)")
  parser.add_argument("--checkpoint", required=True, help="LeWM weights file (absolute or below models/lewm/)")
  parser.add_argument("--factors", required=True, help="output folder of training/factor_discovery.py")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
  parser.add_argument("--episodes", type=int, default=6000, help="training episodes to fit (a tenth held out)")
  parser.add_argument("--test-episodes", type=int, default=1500, help="validation episodes for the gate")
  parser.add_argument("--success-share", type=float, default=0.3, help="share of successful episodes among those taken (as far as there are)")
  parser.add_argument("--steps", type=int, default=30000)
  parser.add_argument("--batch", type=int, default=1024)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--gamma", type=float, default=0.95, help="discount: distances are in discounted moves, at most 1 / (1 - gamma)")
  parser.add_argument("--tau", type=float, default=0.8, help="expectile (> 0.5: the shortest distance in data with random walks)")
  parser.add_argument("--ema", type=float, default=0.995, help="update rate of the slowly updated copy for the TD targets")
  parser.add_argument("--goal-mean", type=float, default=8.0, help="mean number of moves to a goal from the same episode (geometric)")
  parser.add_argument("--random-goals", type=float, default=0.25, help="share of goals from other episodes of the same level")
  parser.add_argument("--hidden", type=int, default=512)
  parser.add_argument("--evaluate-every", type=int, default=2500)
  parser.add_argument("--swap-pairs", type=int, default=2000, help="gate b: at most this many changed goals")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--output", default=None, help="output folder (default models/goal_distance/<checkpoint id>/)")
  fit(parser.parse_args())


if __name__ == "__main__":
  main()
