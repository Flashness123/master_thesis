"""
Fit Latent Projection (models/lewm/latent_projection.py; Jang & Ryoo 2026, code github.com/yjang43/lp2 fit.py) on one frozen
LeWM checkpoint and test, offline, whether the projected cost makes the exhaustive planner choose better plans.

Steps:
  1. windows from the checkpoint's own split (training episodes to fit, validation episodes to report the fit): an anchor frame
     and the next h frames (h = 4, upstream's multi-step fit), every frame's latent from the frozen encoder. With whiten the
     latents are first whitened with the fit latents' mean and covariance: S+D+T is trained with TC-SIGReg (SIGReg on the
     window-centred latents), so its latents need not be standard Gaussian, which the method assumes (I - A A^T is the
     transition covariance only for a unit-covariance latent); without, as upstream.
  2. fit A (NormalDrift, planes only): the mean over lags t = 1 .. h of ||A^t z_0 - z_t||^2 (upstream drift_forward), AdamW
     lr 1e-3, batch 1024, a cosine schedule with 1% warm-up, as upstream. Reported on the validation windows against two
     baselines: A = I (nothing moves) and A = 0 (the mean).
  3. gate on the planner's own decision, the D-JEPA situation collections (environments/d_jepa_collection.py: per situation a
     start, a goal 5 moves ahead and the real outcome of all 1,024 five-move plans; engine only for these labels): the
     checkpoint imagines every plan as ExhaustivePlanner does; per cost the plan it chooses (the closest approach to the goal,
     ties by the end distance, then enumeration order, as the planner) and whether it reaches the goal. Costs: the plain
     squared latent distance, the projected one for k = 2, 4, ..., dim (one cumulative sum over the basis ordered from the
     least to the most transition noise gives every k at once), and the same on a random orthonormal basis (upstream's
     RandomGoalMSE control). k is chosen on each collection's calibration situations; its test situations decide nothing.

Output: models/latent_projection/<checkpoint id>[_whiten]/drift.pt (state_dict), config.json (settings, whitening, spectrum,
fit errors, gate results, chosen k).

Usage: python -m master_thesis.training.latent_projection --checkpoint <run>/weights.pt [--whiten]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from master_thesis.paths import d_jepa_data_dir, model_dir

GAME = "ls20"
COLLECTIONS = ("syn1000", "level5_foldA_changer_ignored")  # datasets/ls20/d_jepa_<name>


def load_latent_projection(folder, device):
  """
  GETS:    folder -- an output folder of this script; device.
  RETURNS: {"basis" [D, D] (columns ordered from the least to the most transition noise, in the whitened space if it was
           fitted there), "whiten" [D, D] (identity without whitening), "k" (chosen on the syn1000 calibration situations),
           "folder"} for ExhaustivePlanner's distance "projected": ||((z - z_goal) @ whiten) @ basis[:, :k]||^2.
  """
  from master_thesis.models.lewm.latent_projection import NormalDrift

  folder = Path(folder)
  config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
  drift = NormalDrift(config["dim"], config["p"], config["horizon"])
  drift.load_state_dict(torch.load(folder / "drift.pt", map_location="cpu", weights_only=True))
  basis, _ = drift.basis()
  whiten = torch.as_tensor(np.asarray(config["whitening"]["matrix"], dtype=np.float32)) if config["whiten"] else torch.eye(config["dim"])
  return {"basis": basis.to(device), "whiten": whiten.to(device), "k": config["chosen_k"], "folder": str(folder)}


def fit(args):
  """
  GETS:    args -- checkpoint, device, windows, val_windows, horizon, epochs, batch, lr, weight_decay, whiten, max_situations, seed,
           output (see main).
  DOES:    the steps of the module docstring.
  RETURNS: the output folder.
  """
  from master_thesis.evaluation import lewm_analysis as la
  from master_thesis.models.lewm.latent_projection import NormalDrift
  from master_thesis.training.lewm import ArcGridToPixels

  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)
  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)
  device = args.device
  model, info = la.load_checkpoint(args.checkpoint, device)
  episodes, version, _ = la.rebuild_training_split(info)

  # 1. windows: an anchor and the next h frames of one episode, every start equally likely; latents of every frame
  def windows(part, count):
    table = episodes[(episodes.part == part) & (episodes.length > args.horizon)].reset_index(drop=True)
    starts_per_episode = table.length.to_numpy() - args.horizon
    episode = rng.choice(len(table), count, p=starts_per_episode / starts_per_episode.sum())
    start = (rng.random(count) * starts_per_episode[episode]).astype(np.int64)
    rows = (table.offset.to_numpy()[episode] + start)[:, None] + np.arange(args.horizon + 1)[None]  # [count, 1 + h]
    grids = np.concatenate([la.read_recorded_rows(info["dataset"], version, chunk)[0] for chunk in np.array_split(rows.reshape(-1), max(1, rows.size // 100000))])
    return torch.as_tensor(la.encode_grids(model, info["img_size"], grids, device), dtype=torch.float32).reshape(count, args.horizon + 1, -1)  # on the CPU

  fit_latents, val_latents = windows("train", args.windows), windows("val", args.val_windows)
  dim = fit_latents.shape[-1]
  say(f"{len(fit_latents)} fit and {len(val_latents)} validation windows of 1 + {args.horizon} frames from {info['dataset']} ({info['id']})")
  flat = fit_latents.reshape(-1, dim).double()
  mean, covariance = flat.mean(0), torch.cov(flat.T)
  eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
  say(f"latent mean norm {mean.norm():.3f}; covariance eigenvalues min {eigenvalues.min():.4f}, median {eigenvalues.median():.4f}, max {eigenvalues.max():.4f} "
      f"(standard Gaussian: all 1); mean variance {covariance.diagonal().mean():.4f}")
  whiten = (eigenvectors @ torch.diag(eigenvalues.clamp(min=1e-6) ** -0.5) @ eigenvectors.T).float() if args.whiten else torch.eye(dim)  # z -> (z - mean) @ whiten
  centre = mean.float() if args.whiten else torch.zeros(dim)
  fit_x, val_x = ((fit_latents - centre) @ whiten).to(device), ((val_latents - centre) @ whiten).to(device)

  # 2. fit A
  drift = NormalDrift(dim, None, args.horizon).to(device)
  optimizer = torch.optim.AdamW(drift.parameters(), lr=args.lr, weight_decay=args.weight_decay)
  steps_per_epoch = max(1, len(fit_x) // args.batch)
  total = args.epochs * steps_per_epoch
  schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / max(1, int(0.01 * total))) * 0.5 * (1 + np.cos(np.pi * min(step, total) / total)))
  drift_loss = lambda x: (drift(x[:, :1]) - x[:, 1:]).pow(2).mean()
  for epoch in range(1, args.epochs + 1):
    drift.train()
    for batch in torch.randperm(len(fit_x), device=device).split(args.batch):
      loss = drift_loss(fit_x[batch])
      if not torch.isfinite(loss):
        raise RuntimeError(f"drift loss {loss.item()} in epoch {epoch}")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      optimizer.step()
      schedule.step()
    if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
      with torch.no_grad():
        say(f"epoch {epoch}: fit loss {loss.item():.4f}, validation loss {drift_loss(val_x).item():.4f}")
  with torch.no_grad():
    drift.train()
    errors = {"normal A": [float((drift(val_x[:, :1])[:, t] - val_x[:, 1 + t]).pow(2).mean()) for t in range(args.horizon)],
              "A = I (nothing moves)": [float((val_x[:, 0] - val_x[:, 1 + t]).pow(2).mean()) for t in range(args.horizon)],
              "A = 0 (the mean)": [float(val_x[:, 1 + t].pow(2).mean()) for t in range(args.horizon)]}
  basis, singular = drift.basis()
  say("validation error per lag 1 .. h: " + "; ".join(f"{name} {', '.join(f'{error:.4f}' for error in values)}" for name, values in errors.items()))
  say(f"singular values of A (sorted): top {singular[:4].tolist()}, at k = 8 / 32 / 96: {singular[7]:.3f} / {singular[31]:.3f} / {singular[95]:.3f}, smallest {singular[-1]:.4f}")

  # 3. gate: the planner's choice on the situation collections, for every cost
  ks = sorted({2 ** power for power in range(1, int(np.log2(dim)) + 1)} | {dim})
  random_basis = torch.linalg.qr(torch.randn(dim, dim, generator=torch.Generator().manual_seed(args.seed)))[0].to(device)
  to_pixels = ArcGridToPixels(info["img_size"])
  pixels = lambda grid: to_pixels(torch.as_tensor(np.asarray(grid).reshape(1, -1), device=device))[None]
  horizon = 5
  sequences = torch.tensor(list(itertools.product(range(len(la.ACTIONS)), repeat=horizon)), device=device)  # the plans, in the order of `reached`
  plans = F.pad(F.one_hot(sequences, len(la.ACTIONS)).float(), (0, la.ACTION_DIM - len(la.ACTIONS)))[None]
  dummy_action = torch.zeros(1, 1, la.ACTION_DIM, device=device)
  whiten_device = whiten.to(device)

  def choice(distance):
    """the planner's choice for squared distances [P, horizon]: the closest approach, ties by the end distance, then enumeration order"""
    by_end = torch.argsort(distance[:, -1], stable=True)
    return by_end[torch.argsort(distance.min(dim=-1).values[by_end], stable=True)[0]]

  gate = {}
  for name in COLLECTIONS:
    folder = d_jepa_data_dir(GAME, name)
    parts = [np.load(path) for path in sorted(folder.glob("part*.npz"))]
    if not parts:
      say(f"{name}: no collection, skipped")
      continue
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0].files}
    if args.max_situations:  # a random subset (quick checks)
      keep = np.sort(rng.permutation(len(data["part"]))[:args.max_situations])
      data = {key: value[keep] for key, value in data.items()}
    successes = {"plain": [], **{f"projected k={k}": [] for k in ks}, **{f"random k={k}": [] for k in ks}}
    with torch.no_grad():
      for start, goal, reached in zip(data["start"], data["goal"], data["reached"]):
        batch = {key: value.unsqueeze(1).expand(1, len(sequences), *value.shape[1:]) for key, value in (("pixels", pixels(start)), ("goal", pixels(goal)), ("action", dummy_action))}
        model.get_cost(batch, plans)
        difference = (batch["predicted_emb"][0, :, 1:] - batch["goal_emb"][0, -1]).float()  # [P, horizon, D]
        reached = torch.as_tensor(reached, device=device) > 0
        successes["plain"].append(bool(reached[choice(difference.pow(2).sum(-1))]))
        for label, basis_used in (("projected", basis.to(device)), ("random", random_basis)):
          cumulative = ((difference @ whiten_device) @ basis_used).pow(2).cumsum(-1) if label == "projected" else (difference @ basis_used).pow(2).cumsum(-1)  # [P, horizon, D]
          for k in ks:
            successes[f"{label} k={k}"].append(bool(reached[choice(cumulative[..., k - 1])]))
    part = data["part"]
    gate[name] = {cost: {split: float(np.mean(np.asarray(values)[part == split])) for split in ("fit", "calibration", "test") if (part == split).any()} for cost, values in successes.items()}
    calibration = {k: gate[name][f"projected k={k}"]["calibration"] for k in ks}
    best_k = max(ks, key=lambda k: (calibration[k], -k))  # the most calibration successes, then the smaller k
    gate[name]["chosen_k"] = best_k
    say(f"{name} ({len(part)} situations): share of situations whose chosen plan reaches the goal (calibration / test)")
    say(f"   plain {gate[name]['plain']['calibration']:.3f} / {gate[name]['plain']['test']:.3f}")
    for k in ks:
      say(f"   k={k:3d}: projected {gate[name][f'projected k={k}']['calibration']:.3f} / {gate[name][f'projected k={k}']['test']:.3f} | "
          f"random basis {gate[name][f'random k={k}']['calibration']:.3f} / {gate[name][f'random k={k}']['test']:.3f}")
    say(f"   chosen on calibration: k={best_k} -> test {gate[name][f'projected k={best_k}']['test']:.3f} (plain {gate[name]['plain']['test']:.3f})")

  chosen_k = gate.get(COLLECTIONS[0], {}).get("chosen_k", dim)
  folder = Path(args.output) if args.output else model_dir("latent_projection", info["id"] + ("_whiten" if args.whiten else ""))
  folder.mkdir(parents=True, exist_ok=True)
  torch.save(drift.state_dict(), folder / "drift.pt")
  (folder / "config.json").write_text(json.dumps({
      "checkpoint": str(args.checkpoint), "id": info["id"], "dim": dim, "p": drift.p, "horizon": args.horizon, "whiten": bool(args.whiten),
      "whitening": {"mean": centre.tolist(), "matrix": whiten.tolist(), "covariance_eigenvalues": eigenvalues.tolist()},
      "settings": {key: value for key, value in vars(args).items() if key not in ("checkpoint", "output")},
      "singular_values": singular.tolist(), "validation_errors": errors, "gate": gate, "chosen_k": chosen_k}, indent=1), encoding="utf-8")
  say(f"written {folder} (chosen k = {chosen_k}, on the syn1000 calibration situations)")
  return folder


def main():
  parser = argparse.ArgumentParser(description="Fit Latent Projection on a frozen LeWM and gate it on the planner's choice (D-JEPA situation collections)")
  parser.add_argument("--checkpoint", required=True, help="LeWM weights file")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--windows", type=int, default=200000, help="fit windows (anchor + h frames) from the checkpoint's training episodes")
  parser.add_argument("--val-windows", type=int, default=20000, help="validation windows from its validation episodes")
  parser.add_argument("--horizon", type=int, default=4, help="lags fitted from one anchor (upstream: 4)")
  parser.add_argument("--epochs", type=int, default=50)
  parser.add_argument("--batch", type=int, default=1024)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--weight-decay", type=float, default=0.0)
  parser.add_argument("--whiten", action="store_true", help="whiten the latents (mean, covariance of the fit latents) before fitting A")
  parser.add_argument("--max-situations", type=int, default=0, help="gate on at most this many situations per collection (0 = all; for quick checks)")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--output", default=None, help="output folder (default models/latent_projection/<checkpoint id>[_whiten])")
  fit(parser.parse_args())


if __name__ == "__main__":
  main()
