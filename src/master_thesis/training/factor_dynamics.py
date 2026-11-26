"""
Fit the factor dynamics (models/lewm/factor_dynamics.py) on top of one frozen LeWM checkpoint, for the factors one discovery
run found (training/factor_discovery.py), without the game engine.

Steps:
  1. windows from the checkpoint's own split (lewm_analysis.rebuild_training_split): a start frame and the next `moves` moves
     (moves 1-4 only), every window inside one episode; from training episodes to fit (a tenth of those episodes held out to
     stop the training) and from validation episodes to test.
  2. per window: the exact factor state of the start frame (factor_state: every region's look, every family's occupancy map,
     count, area and shapes), the exact factors after every move (the targets), the checkpoint's latent of the start frame and
     the latents it imagines after every move from that one frame (predict_rollout, as the planner imagines).
  3. training: AdamW (lr, weight decay, batch, gradient clip 1) for at most `epochs` epochs, kept at the epoch with the lowest
     held-out loss; a loss that is not finite stops it with an error. With --balance a share of every epoch's windows is drawn
     from those where some family's count or shape changes (rare: otherwise "nothing changes" is right ~97% of the time and
     the network need not learn the changes). With --grid-features the start frame's grid is an input too (things outside the
     discovered factors that make them change, such as a changer the player steps on, become visible). With --spatial, per
     move a CNN looks at every family's occupancy map decoded from the latent the LeWM imagines (it knows where the player
     will be) on top of the start frame's exact maps (where the changers are): whether a factor changes is where the player's
     path meets an object. With --cache the windows of steps 1-2 are written to / read from one file (reading them takes most
     of the time).
  4. gate, on the test windows: per factor (a region's look, a family's count, a family's shape) the share of right predictions
     after moves 1..moves, separately where the factor changed since the start frame and where it did not. "Nothing changes"
     is always right where nothing changed and never where something did, so the changed cases show what was learned.
Output: models/factor_dynamics/<checkpoint id>/dynamics.pt (state_dict) and config.json (factors folder, layout, settings,
gate results, training history).

Usage: python -m master_thesis.training.factor_dynamics --checkpoint <run>/weights.pt --factors <discovery output folder>
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from master_thesis.paths import model_dir


def load_factors(folder, device):
  """
  GETS:    folder -- a discovery output folder (factors.json, factors.npz); device.
  RETURNS: {"folder", "boxes", "books" (per region its looks [K, rows, columns] on the device), "colours", "shapes" (per family its
           shapes [height, width] on the device), "scales" (per family [largest count, largest area]), "sizes" (looks per region),
           "templates" (shapes per family), "most" (most shapes of a family), "names" (per family "colour c, height h")}
  """
  folder = Path(folder)
  found = json.loads((folder / "factors.json").read_text(encoding="utf-8"))
  stored = np.load(folder / "factors.npz")
  regions, families = found["regions"], found.get("objects", [])
  books = [torch.as_tensor(stored[f"codebook_{index}"], device=device) for index in range(len(regions))]
  shapes = [[torch.as_tensor(stored[f"object_{family}_template_{index}"], device=device) for index in range(entry["templates"])] for family, entry in enumerate(families)]
  return {"folder": str(folder), "boxes": [region["box"] for region in regions], "books": books, "colours": [entry["colour"] for entry in families], "shapes": shapes,
          "scales": [[max(entry["max_count"], 1), max(entry["max_area"], 1)] for entry in families], "sizes": [len(book) for book in books],
          "templates": [len(family) for family in shapes], "most": max((len(family) for family in shapes), default=1),
          "names": [entry.get("name", f"colour {entry['colour']}, height {entry['height']}") for entry in families]}


@torch.no_grad()
def factor_state(grids, factors):
  """
  GETS:    grids [N, 64, 64] colour indices on the device; factors -- load_factors.
  DOES:    reads every discovered factor exactly (training/lewm.py region_codes and find_objects).
  RETURNS: state [N, state size] -- per region its look one-hot (one more class: a look not in the codebook), per family its
           occupancy map [256], count and area divided by its largest, its objects per shape as a distribution [most];
           codes [N, regions] long (-1 = a look not in the codebook); numbers [N, families, 2] (count and area, divided);
           shape_counts [N, families, most] (objects per shape).
  """
  from master_thesis.training.lewm import find_objects, region_codes

  count, parts = len(grids), []
  codes = region_codes(grids, factors["boxes"], factors["books"]) if factors["boxes"] else torch.zeros(count, 0, dtype=torch.long, device=grids.device)
  for index, size in enumerate(factors["sizes"]):
    parts.append(F.one_hot(torch.where(codes[:, index] >= 0, codes[:, index], torch.full_like(codes[:, index], size)), size + 1).float())
  if factors["shapes"]:
    found = find_objects(grids, factors["colours"], factors["shapes"])
    numbers = found["descriptor"][..., :2] / torch.tensor(factors["scales"], device=grids.device, dtype=torch.float32)
    shape_counts = found["shape_counts"]
    parts += [found["occupancy"].flatten(1), numbers.flatten(1), (shape_counts / shape_counts.sum(dim=-1, keepdim=True).clamp(min=1)).flatten(1)]
  else:
    numbers, shape_counts = torch.zeros(count, 0, 2, device=grids.device), torch.zeros(count, 0, factors["most"], device=grids.device)
  return torch.cat(parts, dim=1), codes, numbers, shape_counts


def load_factor_dynamics(folder, device):
  """
  GETS:    folder -- an output folder of this script (dynamics.pt, config.json); device.
  RETURNS: {"module" (FactorDynamics, eval mode), "factors" (load_factors of its discovery run), "moves"} for the planner
           (lewm_analysis.ExhaustivePlanner, distance "dynamics").
  """
  from master_thesis.models.lewm.factor_dynamics import FactorDynamics

  folder = Path(folder)
  config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
  module = FactorDynamics(config["state_dim"], config["latent_dim"], config["sizes"], config["templates"], config["hidden"], config.get("grid_features", 0),
                          config.get("spatial_offset", -1), config.get("spatial_features", 256)).to(device)
  module.load_state_dict(torch.load(folder / "dynamics.pt", map_location=device, weights_only=True))
  return {"module": module.eval(), "factors": load_factors(config["factors"], device), "moves": config["moves"]}


def fit(args):
  """
  GETS:    args -- checkpoint, factors, device, moves, windows, test_windows, epochs, batch, lr, weight_decay, hidden, seed, output.
  DOES:    the steps of the module docstring.
  RETURNS: the output folder.
  """
  from master_thesis.evaluation import lewm_analysis as la
  from master_thesis.models.lewm.factor_dynamics import FactorDynamics

  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)
  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)
  model, info = la.load_checkpoint(args.checkpoint, args.device)
  episodes, version, _ = la.rebuild_training_split(info)
  factors, moves = load_factors(args.factors, args.device), args.moves
  with torch.no_grad():
    move_latents = model.action_encoder(torch.eye(len(la.ACTIONS), la.ACTION_DIM, device=args.device)[:, None])[:, 0]  # the action latent of each move  [4, D]

  def build(part, count):
    """`count` windows of the episodes of `part` (fewer: windows with other actions drop out) -> dict of tensors on the device"""
    chosen_episodes = episodes[(episodes.part == part) & (episodes.length > moves)].reset_index(drop=True)
    starts = chosen_episodes.length.to_numpy() - moves  # valid start frames per episode
    chosen = rng.choice(len(chosen_episodes), count, p=starts / starts.sum())  # every valid window equally likely
    rows = chosen_episodes.offset.to_numpy()[chosen][:, None] + (rng.random(count) * starts[chosen]).astype(int)[:, None] + np.arange(moves + 1)[None]
    grids, actions = [], []
    for chunk in range(0, count, 20000):
      chunk_grids, chunk_actions, _ = la.read_recorded_rows(info["dataset"], version, rows[chunk:chunk + 20000].reshape(-1))
      grids.append(chunk_grids.reshape(-1, moves + 1, 4096))
      actions.append(chunk_actions.reshape(-1, moves + 1)[:, :moves])  # the action taken in each frame but the last
    grids, actions = np.concatenate(grids), np.concatenate(actions)
    keep = ((actions >= 1) & (actions <= 4)).all(axis=1)
    grids, actions, chosen = grids[keep], actions[keep], chosen[keep]
    states, codes, numbers, shape_counts = [], [], [], []
    for chunk in range(0, len(grids), 512):  # find_objects keeps [frames, families, 64, 64] per shape: 512 windows at a time
      block = torch.as_tensor(grids[chunk:chunk + 512], device=args.device)
      state, code, number, counts = factor_state(block.reshape(-1, 64, 64), factors)
      states.append(state.reshape(len(block), moves + 1, -1)[:, 0].half())  # the start frame's state is the input
      codes.append(code.reshape(len(block), moves + 1, -1))
      numbers.append(number.reshape(len(block), moves + 1, -1, 2))
      shape_counts.append(counts.reshape(len(block), moves + 1, *counts.shape[1:]))
    latent = torch.as_tensor(la.encode_grids(model, info["img_size"], grids[:, 0], args.device), device=args.device)  # [n, D]
    with torch.no_grad():
      action_latents = move_latents[torch.as_tensor(actions - 1, device=args.device)]  # [n, moves, D]
      path = torch.cat([model.predict_rollout(latent[c:c + 1024, None], action_latents[c:c + 1024], info["history_size"]).float() for c in range(0, len(latent), 1024)])  # after each move  [n, moves, D]
    return {"state": torch.cat(states), "latent": latent, "path": path, "actions": action_latents.float(), "codes": torch.cat(codes), "numbers": torch.cat(numbers),
            "shape_counts": torch.cat(shape_counts), "grid": torch.as_tensor(grids[:, 0], device=args.device), "episode": chosen}

  key = {"checkpoint": info["id"], "factors": factors["folder"], "moves": moves, "windows": args.windows, "test_windows": args.test_windows, "seed": args.seed}  # what the windows depend on
  if args.cache and Path(args.cache).exists():
    cached = torch.load(args.cache, map_location=args.device, weights_only=False)
    if cached["key"] != key:
      raise ValueError(f"{args.cache} holds windows for {cached['key']}, not {key}")
    fit_set, test_set = cached["fit"], cached["test"]
    say(f"windows read from {args.cache}")
  else:
    fit_set, test_set = build("train", args.windows), build("val", args.test_windows)
    if args.cache:
      torch.save({"key": key, "fit": fit_set, "test": test_set}, args.cache)
      say(f"windows written to {args.cache}")
  fit_episodes = np.unique(fit_set["episode"])
  held = torch.as_tensor(np.isin(fit_set["episode"], np.random.default_rng(args.seed + 1).choice(fit_episodes, max(1, len(fit_episodes) // 10), replace=False)), device=args.device)  # a tenth of the episodes
  train_index, held_index = torch.nonzero(~held)[:, 0], torch.nonzero(held)[:, 0]
  say(f"{info['id']}: {len(train_index)} windows to fit, {len(held_index)} held out, {len(test_set['latent'])} to test; factor state {fit_set['state'].shape[1]} numbers, "
      f"{len(factors['sizes'])} regions and {len(factors['templates'])} families from {factors['folder']}; grid features {args.grid_features}, balance {args.balance}")

  # windows where some family's count or shape changes over the moves (regions left out: the energy bar changes with every move)
  counts = (fit_set["numbers"][..., 0] * torch.tensor([scale[0] for scale in factors["scales"]], device=args.device)).round()  # [n, moves + 1, families]
  shapes = fit_set["shape_counts"].argmax(dim=-1).masked_fill(fit_set["shape_counts"].sum(dim=-1) == 0, -1)  # [n, moves + 1, families]
  changing = ((counts[:, 1:] != counts[:, :1]) | (shapes[:, 1:] != shapes[:, :1])).flatten(1).any(dim=1)[train_index]  # [fit windows]
  weights = torch.where(changing, args.balance / changing.sum().clamp(min=1), (1 - args.balance) / (~changing).sum().clamp(min=1)) if args.balance else torch.ones(len(train_index), device=args.device)
  say(f"{int(changing.sum())} of {len(train_index)} fit windows have a family change; " + (f"drawn as {args.balance:.0%} of every epoch" if args.balance else "drawn uniformly"))

  spatial_offset = sum(size + 1 for size in factors["sizes"]) if args.spatial else -1  # the families' occupancy maps follow the regions' one-hot looks in the factor state
  dynamics = FactorDynamics(fit_set["state"].shape[1], la.D, factors["sizes"], factors["templates"], args.hidden, args.grid_features, spatial_offset, args.spatial_features).to(args.device)
  optimizer = torch.optim.AdamW(dynamics.parameters(), lr=args.lr, weight_decay=args.weight_decay)
  run = lambda data, index: dynamics(data["state"][index].float(), data["latent"][index], data["path"][index], data["actions"][index],
                                     data["grid"][index] if args.grid_features else None)  # outputs [n, moves, outputs]
  losses = lambda data, index, outputs: {**dynamics.losses(outputs, data["codes"][index, 1:], data["numbers"][index, 1:], data["shape_counts"][index, 1:]),
                                         **({"maps": args.map_weight * dynamics.map_loss(data["latent"][index], data["state"][index])} if args.spatial else {})}  # spatial: the decoder learns the maps from real latents
  best, best_loss, history = None, float("inf"), []
  for epoch in range(1, args.epochs + 1):
    dynamics.train()
    for batch in torch.multinomial(weights, len(train_index), replacement=True).split(args.batch):
      index = train_index[batch]
      loss = sum(losses(fit_set, index, run(fit_set, index)).values())
      if not torch.isfinite(loss):
        raise RuntimeError(f"epoch {epoch}: the loss is {loss.item()}, not finite")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0)
      optimizer.step()
    dynamics.eval()
    with torch.no_grad():
      parts = [losses(fit_set, held_index[c:c + 4096], run(fit_set, held_index[c:c + 4096])) for c in range(0, len(held_index), 4096)]
    held_loss = {name: float(np.mean([part[name].item() for part in parts])) for name in parts[0]}
    history.append({"epoch": epoch, **held_loss})
    say(f"epoch {epoch}: held-out loss " + ", ".join(f"{name} {value:.4f}" for name, value in held_loss.items()))
    if sum(held_loss.values()) < best_loss:
      best_loss, best = sum(held_loss.values()), copy.deepcopy(dynamics.state_dict())
  dynamics.load_state_dict(best)
  dynamics.eval()

  # gate: right predictions where the factor changed since the start frame and where it did not, over moves 1..moves
  with torch.no_grad():
    count = len(test_set["latent"])
    outputs = torch.cat([run(test_set, torch.arange(c, min(c + 4096, count), device=args.device)) for c in range(0, count, 4096)])
  regions, numbers, looks = dynamics.split(outputs.float())
  codes, true_numbers, shape_counts = test_set["codes"], test_set["numbers"], test_set["shape_counts"]  # [n, moves + 1, ...]
  gate = []

  def record(name, right, changed, valid):  # [n, moves] bool each
    share = lambda selected: float(right[selected].float().mean()) if selected.any() else None
    gate.append({"factor": name, "changed": int((changed & valid).sum()), "right_changed": share(changed & valid), "unchanged": int((~changed & valid).sum()), "right_unchanged": share(~changed & valid)})

  for index, logits in enumerate(regions):
    truth, start = codes[:, 1:, index], codes[:, :1, index]
    record(f"region {index}", logits.argmax(dim=-1) == truth, truth != start, (truth >= 0) & (start >= 0))
  for index, (count_scale, _) in enumerate(factors["scales"]):
    truth, start = (true_numbers[:, 1:, index, 0] * count_scale).round(), (true_numbers[:, :1, index, 0] * count_scale).round()
    record(f"family {index} ({factors['names'][index]}) count", (numbers[..., index, 0] * count_scale).round() == truth, truth != start, torch.ones_like(truth, dtype=torch.bool))
    if factors["templates"][index] > 1:
      counts = shape_counts[:, :, index, :factors["templates"][index]]
      truth, start = counts[:, 1:].argmax(dim=-1), counts[:, :1].argmax(dim=-1)
      record(f"family {index} ({factors['names'][index]}) shape", looks[index].argmax(dim=-1) == truth, truth != start, (counts[:, 1:].sum(dim=-1) > 0) & (counts[:, :1].sum(dim=-1) > 0))
  say(f"gate on {count} test windows (validation episodes), moves 1-{moves}: right predictions where the factor changed / where it did not ('nothing changes': 0 / 1)")
  for entry in sorted(gate, key=lambda entry: -entry["changed"]):
    show = lambda value: "-" if value is None else f"{value:.3f}"
    say(f"  {entry['factor']}: changed {entry['changed']} cases, right {show(entry['right_changed'])} | unchanged {entry['unchanged']} cases, right {show(entry['right_unchanged'])}")

  folder = Path(args.output) if args.output else model_dir("factor_dynamics", info["id"])
  folder.mkdir(parents=True, exist_ok=True)
  torch.save(dynamics.state_dict(), folder / "dynamics.pt")
  (folder / "config.json").write_text(json.dumps({"checkpoint": info["id"], "factors": factors["folder"], "state_dim": int(fit_set["state"].shape[1]), "latent_dim": la.D,
                                                  "sizes": factors["sizes"], "templates": factors["templates"], "hidden": args.hidden, "grid_features": args.grid_features, "moves": moves,
                                                  "spatial_offset": spatial_offset, "spatial_features": args.spatial_features,
                                                  "settings": {key: value for key, value in vars(args).items() if key not in ("checkpoint", "factors", "output")},
                                                  "windows": {"fit": len(train_index), "held_out": len(held_index), "test": count}, "gate": gate, "history": history}, indent=2), encoding="utf-8")
  say(f"written {folder}")
  return folder


def main():
  parser = argparse.ArgumentParser(description="Fit how the discovered factors change over the next moves, on top of a frozen LeWM (no game engine)")
  parser.add_argument("--checkpoint", required=True, help="LeWM weights file (absolute or below models/lewm/)")
  parser.add_argument("--factors", required=True, help="output folder of training/factor_discovery.py (factors.json, factors.npz)")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
  parser.add_argument("--moves", type=int, default=5, help="moves predicted from one start frame (the planner's horizon)")
  parser.add_argument("--windows", type=int, default=60000, help="windows from training episodes (a tenth of the episodes held out)")
  parser.add_argument("--test-windows", type=int, default=12000, help="windows from validation episodes, for the gate")
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--batch", type=int, default=256)
  parser.add_argument("--lr", type=float, default=1e-3, help="the network learns from scratch; the LeWM stays frozen")
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--hidden", type=int, default=512)
  parser.add_argument("--grid-features", type=int, default=0, help="> 0: the start frame's grid is an input too (GridEncoder with this many features)")
  parser.add_argument("--spatial", action="store_true", help="per move a CNN on the families' maps decoded from the imagined latent on top of the current exact maps")
  parser.add_argument("--spatial-features", type=int, default=256, help="features of that CNN")
  parser.add_argument("--map-weight", type=float, default=1.0, help="weight of the decoder's map loss (binary cross-entropy against the exact maps of real latents)")
  parser.add_argument("--balance", type=float, default=0.5, help="share of every epoch's windows drawn from those where some family changes (0 = uniform)")
  parser.add_argument("--cache", default=None, help="file the windows are written to, or read from when it exists")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--output", default=None, help="output folder (default models/factor_dynamics/<checkpoint id>/)")
  fit(parser.parse_args())


if __name__ == "__main__":
  main()
