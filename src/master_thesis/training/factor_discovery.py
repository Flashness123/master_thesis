"""
Blind-spot discovery: which screen regions hold outcome-relevant information that a trained LeWM's latent has lost?
Found from frames, actions and the episode ends alone (level completed, or a lost life), without the game engine and
without anyone naming what matters. The regions, and every look each of them takes in the data, become the targets of
factor heads (training/lewm.py extensions.factor_heads).

Windows of recorded play from the validation episodes of the checkpoint's own split (the model never trained on them):
a start frame o_t and the next 25 actions, with outcome targets for k = 1, 5, 10, 25 moves that do not depend on the
encoder's blind spots (25 because some details matter only much later, e.g. a refill when the energy runs out):
  change    which 4x4 patches of the 64x64 grid differ between o_t and o_t+k (256 bits; the episode's last frame when it
            ends earlier)
  events    level completed / game over within k moves (an episode's last row: completed if it succeeded, else a lost
            life; on syn1000 every unsuccessful episode ends with one)
  residual  the model's own k-step error E(o_t+k) - rollout_k(z_t, a), standardised per dimension (only while the
            episode lasts k moves)
Window sampling: rare things are rare in uniform windows (a refill pickup lies in 7% of them on syn1000, a completed level
within 25 moves in 1%), so a share of the windows (event_share) starts within 25 moves before a large change: a
transition inside an episode that changes more pixels than the event_quantile of all of them (pickups, key changes, ...;
the transition into an episode's last row is not counted, episode ends are frequent anyway); and a share
(completion_share) starts within 25 moves before a completed level (the API's flag: a successful episode's last row).
Almost all large changes are lost lives, while whether walking into the goal completes the level depends on details the
other windows hardly test (on syn1000 the key: next to the goal it is wrong 20 times as often as right). The validation
episodes hold only a few hundred completions; with completions_from_train these windows are also drawn from the training
episodes' completions (about 10 times as many), without the residual target (the model trained on them). The rest start
anywhere.
Two small networks predict all of them, one from the latent z_t, one from z_t and the one-hot grid, each kept at the epoch
with the lowest loss on a held-out tenth of the fitting episodes (the pixel network overfits rare windows). Where the second
does better, the pixels hold outcome information the latent lost.
Regions, one after another: each 4x4 patch of o_t is replaced in turn by the same patch of another frame, on the test
windows with the largest remaining gap; how much worse the second network gets per patch is a heat map (z_t stays the
latent of the real frame, so the map shows reliance on pixels beyond the latent). Neighbouring hot patches form candidate
regions, each tested with its whole box covered: importance = how much worse the second network predicts (outcome targets
+ weighted futures of the factors found before), room = how far the latent moves, in moves. The candidate that is
reliably important (t >= min_t) and small in the latent (importance / (room + 0.01) >= min_score) with the highest score
becomes a region; every distinct look of it in the sampled frames that occurs often enough is one code. Then both
networks are retrained with the regions found so far as known input (their codes in o_t) and their codes in o_t+k as
further targets, so covering a found region costs nothing any more and the next heat map shows what is still missing (a
dominant region, the energy bar, no longer hides smaller ones). It stops when no candidate passes. A candidate next to a
found region is its missing part (the rest of a bar whose first patches were hot enough) and makes it grow, one box around
both, instead of becoming a new factor. A found factor's future passes on importance, per window, only up to what the
pixels add to predicting it (the latent network's loss minus the latent + pixels network's): covering pixels can take away
at most the information they give, so a factor passes on at most its own importance and nothing grows from round to round.

Output (--output, default models/lewm/<checkpoint id>/factors/):
  factors.npz   heat [region rounds, 4, 16, 16] (change, events, residual, the found factors' futures), share [region
                rounds, 16, 16], per region i its codebook codebook_<i> [K_i, rows, columns] uint8, and with --objects per
                object family k its exact shapes object_<k>_template_<j> [height, width] uint8 (1 = the object's pixels; for a
                family of several colours, colour -1 in factors.json, its pattern: 1 + the colour of each pixel, 0 = not the object's)
  factors.json  settings, test losses, per region its pixel box [row0, row1, col0, col1] (end excluded), share of the
                heat map in its round, codebook size, importance, t, room and score, per object family its colour, size,
                number of shapes, importance (t-value), room (fraction of one move) and max_count / max_area (its largest
                count and area in the windows' frames; the object heads in training divide by them), and per round (stage
                regions or objects) the remaining gap and the weights of the found factors' futures

With --objects a second stage finds objects that sit in different places (refills, goal symbols, pushers, ...), one family
after another, in the same way. Each round retrains the two networks with everything found so far as known input (the regions' looks and
the found families' occupancy maps in o_t), so what they explain no longer counts, and with the found factors' values in
o_t+k as further targets (a region's look; a family's four numbers as the object heads in training: count, area, centre
row and column): whatever changes an important factor is important itself (a refill makes the energy bar jump, which the
outcome targets alone do not show: the bar changes with every move anyway). Each found factor has an importance
in outcome units (a region: how much worse the latent + pixels network predicts with it covered; a family: its mean
importance when found), and its future counts with weight importance / (the latent network's loss on that future, over
the windows where the factor is there). A family needs objects in at least min_windows of the windows tested.
Every object of the windows with the largest remaining gap is removed in turn, from the frame and its latent; per family
of one colour and height: importance = how much worse the latent + pixels network predicts without it (outcome targets +
weighted factor futures), room = how far the latent moves without it. Two tests per family, over all its objects and over
those touched within the window (its pixels change: picked up, pushed, ...), each at the Bonferroni threshold for two
tests; the family with the highest importance / (room + 0.01) that passes one (t >= threshold, score >= min_score) is
added; else it stops. The remaining gap (mean over all test windows) is only logged, not a stop: rare details (a refill)
hardly move a mean, but they show in the windows where they occur.

With --multicolour an object may have several colours. The changers are sprites of several colours (a 3 x 3 pinwheel of 5
colours, a rotator of 2), so one-colour objects split them into pieces that land in families of other things (thin lines, the
status bar), and the latent never learnt where they are (probe on S+D+T: player 91% of cells right, changers at chance). Here
the background colours are those whose pixels lie mostly in one-colour areas of more than 200 pixels (floor and walls; found
from the data). An object is a connected area (8-neighbourhood) of the other colours, kept as its colour pattern, or a
one-colour area of a background colour as before (a platform, a pocket). Objects of several colours form families by size: one
family whose patterns are its looks (every goal symbol, every look of the key), unless the size group consists mostly of looks
that are each common, which are then different kinds of object of the same size (changer, rotator, refill), one family each.
On 200 syn1000 start frames: 3 x 3 objects show exactly three patterns (rotator, colour changer, refill), each the same in every
level. Families with several looks also get their look as known input and future target (a key that turns keeps count, area and
centre). With --keep-common, once no family passes the test, every common sprite left (one look, the same pixels in many windows)
is kept as well: on syn1000 the test never picks the rotator and the colour changer (they act only where the player steps on them,
which the small networks do not learn from the windows), the objects the planner's key changes depend on.

Usage: python -m master_thesis.training.factor_discovery --checkpoint <weights.pt> [--windows 20000] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import NormalDist

import lance
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from master_thesis.paths import dataset_path, model_dir

GAME = "ls20"
K = (1, 5, 10, 25)  # moves ahead
SPAN = 25  # actions per window (the largest k)
PATCH = 4  # the 64x64 grid as 16x16 patches
KINDS = ("change", "events", "residual")


class Outcome(nn.Module):
  """
  GETS:    pixels / latent -- whether the network sees the one-hot grid and / or the latent; extra -- values given with
           the latent (the current values of factors found before, so that they are explained away; 0 = none);
           targets -- outputs per k for the found factors' future values (0 = none).
  DOES:    a small CNN on the grid (16 colours x 64 x 64 -> 512) and / or a dense layer on the latent and the extra values
           (192 + extra -> 512), joined with the 25 actions (one-hot, 0 = none after the episode's end) and an MLP.
  RETURNS: (change logits [n, 4, 256], event logits [n, 4, 2], residual [n, 4, 192], factor logits [n, 4, targets]) for
           k = 1, 5, 10, 25.
  """

  def __init__(self, pixels: bool, latent: bool, latent_dim: int, extra: int = 0, targets: int = 0):
    super().__init__()
    self.pixels, self.latent, self.latent_dim = pixels, latent, latent_dim
    width = 0
    if pixels:
      self.cnn = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 4, stride=4), nn.GELU(), nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                               nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 16, 512), nn.GELU())
      width += 512
    if latent:
      self.dense = nn.Sequential(nn.Linear(latent_dim + extra, 512), nn.LayerNorm(512), nn.GELU())
      width += 512
    self.act = nn.Linear(SPAN * 5, 64)
    self.trunk = nn.Sequential(nn.Linear(width + 64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU())
    self.heads = nn.Linear(512, len(K) * (256 + 2 + latent_dim + targets))

  def forward(self, grid, z, action):
    parts = []
    if self.pixels:
      parts.append(self.cnn(F.one_hot(grid.long(), 16).reshape(-1, 64, 64, 16).permute(0, 3, 1, 2).float()))
    if self.latent:
      parts.append(self.dense(z))
    parts.append(self.act(F.one_hot(action.long(), 5).reshape(len(action), -1).float()))
    out = self.heads(self.trunk(torch.cat(parts, dim=1))).reshape(len(action), len(K), -1)
    return out[..., :256], out[..., 256:258], out[..., 258:258 + self.latent_dim], out[..., 258 + self.latent_dim:]


def discover(checkpoint: str, windows_wanted: int, device: str, output: Path | None, seed: int, epochs: int, threshold: float, min_share: float, min_count: int, max_codes: int,
             objects: bool = False, min_t: float = 2.0, min_score: float = 1.0, max_templates: int = 16, max_families: int = 16,
             event_quantile: float = 0.98, event_share: float = 0.5, min_windows: float = 0.05, completion_share: float = 0.25, max_regions: int = 8,
             completions_from_train: bool = False, multicolour: bool = False, keep_common: bool = False, change_share: float = 0.0, changes_from: str | None = None,
             add_passing: bool = False):
  """
  GETS:    checkpoint -- a LeWM weights file; windows_wanted -- windows sampled from its validation episodes;
           device; output -- folder for factors.npz / .json (None = models/lewm/<checkpoint id>/factors/); seed;
           epochs -- training epochs of the two networks; threshold -- a patch belongs to a candidate region when its heat
           share is at least threshold / 256; min_share -- a candidate region needs this much of its round's heat map;
           min_count -- a look of a region becomes a code when it occurs this often in the sampled frames; max_codes -- at
           most this many codes per region (the most frequent); objects -- also find object families (below); min_t /
           min_score -- a region or family is kept when its importance has at least this t-value (families: Bonferroni for
           their two tests) and importance / (room + 0.01) is at least min_score; max_templates -- at most this many exact
           shapes per family (the most frequent); max_families / max_regions -- at most this many rounds / families /
           regions; event_quantile -- a transition is a large change when it changes more pixels than this quantile of all
           transitions; event_share -- share of the windows that start within 25 moves before one; completion_share --
           share of the windows that start within 25 moves before a completed level; min_windows -- a family needs objects
           in at least this share of the windows its objects are removed in; completions_from_train -- draw those windows
           from the training episodes' completions too (without their residual target); multicolour -- objects may have
           several colours (a sprite: connected areas of the colours other than the background's; below); keep_common -- with
           multicolour, once no family passes any more, also keep every common sprite left (one look, in at least min_windows of
           the windows), one per round, marked test "common"; change_share / changes_from -- share of the windows that start within
           25 moves before an object of a family found by an earlier run (its output folder; families with several looks) shows
           another look at the same place (a key that turns), and that folder; add_passing -- add every family that passes in a
           round (best score first), not only the best one.
  DOES:    the module docstring's steps: windows and targets, latents and the model's k-step errors, then one region after
           another (retrain the latent and the latent + pixels networks with everything found as known input and the found
           factors' futures as targets, weighted by their importance; heat map; add the best candidate; stop when none is
           reliably important and small in the latent), codebooks. With objects, one family after another in the same way.
  RETURNS: the output folder.
  """
  from master_thesis.evaluation import lewm_analysis as la

  rng = np.random.default_rng(seed)
  torch.manual_seed(seed)
  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)
  model, info = la.load_checkpoint(checkpoint, device)
  episodes, version, _ = la.rebuild_training_split(info)
  dataset = info["dataset"]
  val = episodes[(episodes.part == "val") & (episodes.length >= 2)].reset_index(drop=True)
  order = rng.permutation(len(val))
  fit_episodes = set(order[: int(0.8 * len(order))].tolist())

  # look changes (changes_from): rows where an object of a family with several looks found by an earlier run stays where it is but shows another look
  # (a key that turns or changes colour), per row and family a projection of where its objects are and of its objects per look (equal = unchanged)
  if changes_from:
    from master_thesis.training.factor_dynamics import load_factors
    from master_thesis.training.lewm import find_objects
    earlier = load_factors(changes_from, device)
    looking = [index for index, count in enumerate(earlier["templates"]) if count > 1]
    look_colours, look_shapes = [earlier["colours"][index] for index in looking], [earlier["shapes"][index] for index in looking]
    place_projection, look_projection = torch.randn(256, dtype=torch.float64, device=device), torch.randn(max(len(family) for family in look_shapes), dtype=torch.float64, device=device)
    place_key, look_key = np.zeros((0, len(looking))), np.zeros((0, len(looking)))
  # large changes: changed pixels of every transition of the validation episodes (all of them read once, in chunks; one row of overlap per chunk)
  lengths_all = val.length.to_numpy()
  episode_start = np.concatenate([[0], np.cumsum(lengths_all)[:-1]])  # position of each episode's first row in all_rows
  episode_last = episode_start + lengths_all - 1
  all_rows = np.concatenate([np.arange(offset, offset + length) for offset, length in zip(val.offset, lengths_all)])
  changed = np.zeros(len(all_rows), np.int32)  # pixels that differ from row i to row i + 1
  for chunk in range(0, len(all_rows) - 1, 100000):
    part = la.read_recorded_rows(dataset, version, all_rows[chunk:chunk + 100001])[0]
    changed[chunk:chunk + len(part) - 1] = (part[:-1] != part[1:]).sum(1)
    if changes_from:
      own = len(part) - 1 if chunk + len(part) < len(all_rows) else len(part)  # every row once: the overlap row belongs to the next chunk
      with torch.no_grad():
        for first in range(0, own, 4096):
          found = find_objects(torch.as_tensor(part[first:min(first + 4096, own)].reshape(-1, 64, 64), device=device), look_colours, look_shapes)
          place_key = np.concatenate([place_key, (found["occupancy"].double() @ place_projection).cpu().numpy()])
          look_key = np.concatenate([look_key, (found["shape_counts"].double() @ look_projection[:found["shape_counts"].shape[-1]]).cpu().numpy()])
  inner = np.ones(len(all_rows), bool)
  inner[episode_last] = False  # across two episodes
  inner[episode_last - 1] = False  # into an episode's last row (episode ends are events of their own, and frequent)
  limit = np.quantile(changed[inner], event_quantile)
  large = inner & (changed > limit)
  episode_of = np.repeat(np.arange(len(val)), lengths_all)
  start_positions = np.flatnonzero(np.isin(np.arange(len(all_rows)), episode_last, invert=True))  # every row with a next move
  counted = np.concatenate([[0], np.cumsum(large)])
  ends = np.minimum(start_positions + SPAN, episode_last[episode_of[start_positions]])
  event_positions = start_positions[counted[ends] - counted[start_positions] > 0]  # a large change within the next 25 moves
  change_positions = np.zeros(0, np.int64)
  if changes_from:
    if len(place_key) != len(all_rows):
      raise RuntimeError(f"look keys for {len(place_key)} of {len(all_rows)} rows")
    look_change = np.zeros(len(all_rows), bool)
    look_change[:-1] = inner[:-1] & ((place_key[:-1] == place_key[1:]) & (look_key[:-1] != look_key[1:])).any(axis=1)  # from row i to row i + 1
    counted_changes = np.concatenate([[0], np.cumsum(look_change)])
    change_positions = start_positions[counted_changes[ends] - counted_changes[start_positions] > 0]  # a look change within the next 25 moves
    say(f"look changes of the {len(looking)} families with several looks of {changes_from}: {int(look_change.sum())} of {int(inner.sum())} transitions, {len(change_positions)} window starts before one")

  # windows: event_share of them start before a large change, completion_share within 25 moves before a completed level (a successful episode's
  # last row; with completions_from_train drawn from the training episodes' completions too, which are about 10 times as many: the validation
  # episodes hold only a few hundred, too few different levels and keys to learn from; their residual target is left out, the model trained on
  # them), the rest anywhere (every move of every episode equally likely)
  episode_success = val.success.to_numpy().astype(bool)
  completion_positions = start_positions[episode_success[episode_of[start_positions]] & (episode_last[episode_of[start_positions]] - start_positions <= SPAN)]
  train_done = episodes[(episodes.part == "train") & (episodes.length >= 2) & episodes.success.astype(bool)].reset_index(drop=True) if completions_from_train else episodes.iloc[:0]
  train_starts = np.array([(j, s) for j, length in enumerate(train_done.length) for s in range(max(0, length - 1 - SPAN), length - 1)], dtype=np.int64).reshape(-1, 2)  # (training episode, start)
  wanted_shares = [event_share if len(event_positions) else 0.0, completion_share if len(completion_positions) + len(train_starts) else 0.0, change_share if len(change_positions) else 0.0]
  events_wanted, completions_wanted, changes_wanted, _ = (int(count) for count in rng.multinomial(windows_wanted, wanted_shares + [1.0 - sum(wanted_shares)]))
  picked = rng.choice(len(completion_positions) + len(train_starts), completions_wanted)  # the validation and training completions together, every start equally likely
  positions = np.concatenate([rng.choice(event_positions, events_wanted), completion_positions[picked[picked < len(completion_positions)]],
                              rng.choice(change_positions, changes_wanted) if changes_wanted else np.zeros(0, np.int64),
                              rng.choice(start_positions, windows_wanted - events_wanted - completions_wanted - changes_wanted)])
  from_train = train_starts[picked[picked >= len(completion_positions)] - len(completion_positions)]  # [n, 2]
  episode_index = episode_of[positions]
  train_fit = rng.random(len(train_done)) < 0.8  # the training episodes' own fit / test split, by episode as for the validation episodes
  offsets = np.concatenate([val.offset.to_numpy()[episode_index], train_done.offset.to_numpy()[from_train[:, 0]]])
  lengths = np.concatenate([lengths_all[episode_index], train_done.length.to_numpy()[from_train[:, 0]]])
  starts = np.concatenate([positions - episode_start[episode_index], from_train[:, 1]])
  success = np.concatenate([episode_success[episode_index], np.ones(len(from_train), bool)])
  fit_mask = np.concatenate([np.isin(episode_index, list(fit_episodes)), train_fit[from_train[:, 0]]])
  episode_key = np.concatenate([episode_index, len(val) + from_train[:, 0]])  # one number per episode: validation ones, then training ones
  trained_on = np.concatenate([np.zeros(len(positions), bool), np.ones(len(from_train), bool)])  # windows from episodes the model trained on
  shuffle = rng.permutation(len(offsets))
  offsets, lengths, starts, success, fit_mask, episode_key, trained_on = (column[shuffle] for column in (offsets, lengths, starts, success, fit_mask, episode_key, trained_on))
  windows = np.arange(len(offsets))
  left = lengths - 1 - starts  # moves until the episode's last row
  valid = np.stack([left >= k for k in K], axis=1) & ~trained_on[:, None]  # [N, 4]: the window has the k-th frame (needed by the residual), not on training episodes
  frame_rows = offsets[:, None] + np.minimum(starts[:, None] + np.array((0,) + K)[None], lengths[:, None] - 1)  # frames t, t+1, t+5, t+10, t+25 (clipped to the episode's last row)
  grids = la.read_recorded_rows(dataset, version, frame_rows.reshape(-1))[0].reshape(len(windows), 1 + len(K), 4096)
  action_rows = offsets[:, None] + np.minimum(starts[:, None] + np.arange(SPAN)[None], lengths[:, None] - 1)
  table = lance.dataset(str(dataset_path(GAME, dataset)), version=version)
  actions = table.take(action_rows.reshape(-1), columns=["action"]).column("action").combine_chunks().flatten().to_numpy().reshape(len(windows), SPAN, 3)[:, :, 0].astype(int)
  actions = np.where((np.arange(SPAN)[None] < left[:, None]) & (actions >= 1) & (actions <= 4), actions, 0)  # no action after the episode's end
  completed = np.stack([success & (left <= k) for k in K], axis=1).astype(np.float32)
  game_over = np.stack([~success & (left <= k) for k in K], axis=1).astype(np.float32)
  change = np.stack([(grids[:, 0] != grids[:, 1 + i]).reshape(-1, 16, PATCH, 16, PATCH).any(axis=(2, 4)).reshape(-1, 256) for i in range(len(K))], axis=1).astype(np.float32)
  say(f"{len(windows)} windows from {len(val)} validation episodes of {dataset} ({events_wanted} before a large change: > {limit:.0f} changed pixels, "
      f"{large.sum()} of {inner.sum()} transitions; {completions_wanted} before a completed level, {len(from_train)} of them from training episodes, "
      f"from {len(completion_positions)} validation and {len(train_starts)} training such starts; {changes_wanted} before a look change); "
      f"completed / game over within 25 moves: {int(completed[:, -1].sum())} / {int(game_over[:, -1].sum())}")

  # latents and the model's own k-step errors (rollouts from one real frame, as the planner)
  latents = la.encode_grids(model, info["img_size"], grids.reshape(-1, 4096), device).reshape(len(windows), 1 + len(K), la.D)
  with torch.no_grad():
    moves = model.action_encoder(torch.eye(len(la.ACTIONS), la.ACTION_DIM, device=device)[:, None])[:, 0]
    rolled = np.concatenate([model.predict_rollout(torch.as_tensor(latents[c:c + 1024, 0][:, None], device=device), moves[torch.as_tensor(np.maximum(actions[c:c + 1024], 1) - 1, device=device)],
                                                   info["history_size"]).float().cpu().numpy()[:, [k - 1 for k in K]] for c in range(0, len(windows), 1024)])
  residual = latents[:, 1:] - rolled  # [N, 4, 192]
  residual = residual / (np.stack([residual[fit_mask & valid[:, i], i].std(axis=0) for i in range(len(K))])[None] + 1e-6)  # per k and dimension, over the windows that last k moves
  say("latents and rollouts done")

  fit_keys = np.unique(episode_key[fit_mask])
  held_mask = fit_mask & np.isin(episode_key, rng.choice(fit_keys, max(1, len(fit_keys) // 10), replace=False))  # a tenth of the fitting episodes: when to stop training
  fit, held, test = np.flatnonzero(fit_mask & ~held_mask), np.flatnonzero(held_mask), np.flatnonzero(~fit_mask)
  moved = np.sum((latents[fit, 1] - latents[fit, 0]) ** 2, axis=1)
  one_move = float(np.median(moved[valid[fit, 0] & (moved > 1e-6)]))  # squared latent distance of one move: room is measured in it
  frames = grids.reshape(-1, 64, 64)
  arrays, regions, families, rounds, heats, shares = {}, [], [], [], [], []
  # known input: the found factors' values in o_t (one-hot code per region; occupancy map per family), so the gap measures what is missing beyond them.
  # targets: the found factors' values in o_t+k, so whatever changes an important factor becomes important itself (a refill: the energy bar jumps)
  known, factor_targets = np.zeros((len(windows), 0), np.float32), []

  def region_code(index, frame):  # code of region `index` in frame `frame` of every window (0 = o_t, 1.. = o_t+k); len(codebook) = a look not in it  -> [N]
    row0, row1, col0, col1 = regions[index]["box"]
    book = arrays[f"codebook_{index}"].reshape(len(arrays[f"codebook_{index}"]), -1)
    code = np.full(len(windows), len(book))
    for chunk in range(0, len(windows), 2048):
      content = grids[chunk:chunk + 2048, frame].reshape(-1, 64, 64)[:, row0:row1, col0:col1].reshape(-1, book.shape[1])
      match = (content[:, None] == book[None]).all(-1)
      code[chunk:chunk + 2048] = np.where(match.any(1), match.argmax(1), len(book))
    return code

  def known_losses(net, index, grid=None, z=None):  # per window: change, events (every k), residual (the k the episode lasts) loss summed over k, then one loss per found factor's future value  -> [n, 3 + factors]
    g = torch.as_tensor(grids[index, 0] if grid is None else grid, device=device)
    zk = torch.as_tensor(np.concatenate([latents[index, 0] if z is None else z, known[index]], axis=1), device=device)  # the found factors' values in o_t given next to the latent
    change_logits, event_logits, residual_prediction, factor_logits = net(g, zk, torch.as_tensor(actions[index], device=device))
    m = torch.as_tensor(valid[index], device=device).float()
    change_loss = F.binary_cross_entropy_with_logits(change_logits, torch.as_tensor(change[index], device=device), reduction="none").mean(-1)
    event_loss = F.binary_cross_entropy_with_logits(event_logits, torch.as_tensor(np.stack([completed[index], game_over[index]], axis=-1), device=device), reduction="none").sum(-1)
    residual_loss = (residual_prediction - torch.as_tensor(residual[index], device=device)).pow(2).mean(-1)
    parts, start = [change_loss.sum(1), event_loss.sum(1), (residual_loss * m).sum(1)], 0
    for target in factor_targets:
      logits, future = factor_logits[..., start:start + target["classes"]], torch.as_tensor(target["future"][index], device=device)
      if target["kind"] == "code":  # the region's look after k moves
        parts.append(F.cross_entropy(logits.reshape(-1, target["classes"]), future.reshape(-1).long(), reduction="none").reshape(len(future), len(K)).sum(1))
      elif target["kind"] == "look":  # which of the family's looks its objects show after k moves (cross-entropy against the distribution; 0 where it has no objects)
        parts.append((-(future * F.log_softmax(logits, dim=-1)).sum(-1) * (future.sum(-1) > 0).float()).sum(1))
      else:  # the family's four numbers after k moves (count, area, centre row, centre column; normalised as the object heads; the centre only where it has objects)
        has_objects = (future[..., :1] > 0).float()
        counted = torch.cat([torch.ones_like(has_objects), torch.ones_like(has_objects), has_objects, has_objects], dim=-1)
        parts.append(((logits - future).pow(2) * counted).sum(-1).sum(1))
      start += target["classes"]
    return torch.stack(parts, dim=1)

  def train_round():
    """
    The latent and the latent + pixels networks, trained with everything found so far as known input and its futures as targets (every round
    the same start values and batch order: rounds differ only in what is known, not in training noise), each kept at the epoch with the lowest
    loss on the held-out fitting episodes (the pixel network overfits rare windows, e.g. a few hundred completions, and would then predict worse
    than the latent alone, a negative gap).
    Returns the networks, their losses on the test windows {name: [n_test, 3 + factors]}, the found factors' weights, the remaining gap per test
    window, its t-value and the epochs kept {name: epoch}.
    """
    nets, kept = {}, {}
    for name, pixels in (("latent", False), ("both", True)):
      torch.manual_seed(seed + 1)
      order_rng = np.random.default_rng(seed + 1)
      net = Outcome(pixels, True, la.D, known.shape[1], sum(target["classes"] for target in factor_targets)).to(device)
      optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
      best_loss, best = np.inf, None
      for epoch in range(1, epochs + 1):
        net.train()
        for batch in np.array_split(order_rng.permutation(fit), max(1, len(fit) // 256)):
          optimizer.zero_grad()
          known_losses(net, batch).sum(1).mean().backward()
          optimizer.step()
        net.eval()
        with torch.no_grad():
          held_loss = float(torch.cat([known_losses(net, b) for b in np.array_split(held, max(1, len(held) // 512))]).sum(1).mean())
        if held_loss < best_loss:
          best_loss, best, kept[name] = held_loss, {key: value.detach().clone() for key, value in net.state_dict().items()}, epoch
      net.load_state_dict(best)
      nets[name] = net.eval()
    with torch.no_grad():
      test_losses = {name: torch.cat([known_losses(net, b) for b in np.array_split(test, max(1, len(test) // 512))]).cpu().numpy() for name, net in nets.items()}
    # a found factor's future counts by the factor's importance (outcome units) per unit of the latent network's loss on it: a candidate that makes the
    # future of an important factor as hard to predict as the latent alone finds it inherits the factor's whole importance
    # (the latent network's loss only over the windows where the factor is there, now or within the 25 moves: a family that is almost never there has a
    # trivially predictable future elsewhere, which would make its weight explode)
    weights = np.array([max(target["importance"], 0.0) / (test_losses["latent"][target["present"][test], 3 + i].mean() + 1e-6) if target["present"][test].any() else 0.0
                        for i, target in enumerate(factor_targets)])
    remaining = (test_losses["latent"] - test_losses["both"]) @ np.concatenate([[1.0, 1.0, 0.0], weights])  # change + events + the found factors' futures, per test window
    return nets, test_losses, weights, remaining, float(remaining.mean() / (remaining.std() / np.sqrt(len(remaining)) + 1e-9)), kept

  def log_round(stage, number, weights, remaining, gap_t, kept):
    rounds.append({"stage": stage, "round": number, "known_regions": len(regions), "known_families": len(families), "remaining_gap": float(remaining.mean()), "gap_t": gap_t,
                   "epochs_kept": kept, "factor_weights": {target["name"]: float(weight) for target, weight in zip(factor_targets, weights)}})
    say(f"{stage} round {number}: known {len(regions)} regions + {len(families)} families; remaining gap (change + events + factor futures) {remaining.mean():.4f} (t {gap_t:.1f}); "
        f"epochs kept: latent {kept['latent']}, both {kept['both']}" + "".join(f", {target['name']} weight {weight:.4f}" for target, weight in zip(factor_targets, weights)))

  def cover(net, index, donor, rows, columns):  # o_t of the windows `index` with [rows, columns] taken from the donor frames  -> (those grids [n, 4096], the network's losses on them [n, 3 + factors])
    occluded = grids[index, 0].reshape(-1, 64, 64).copy()
    occluded[:, rows, columns] = donor[:, rows, columns]
    with torch.no_grad():
      return occluded.reshape(-1, 4096), known_losses(net, index, occluded.reshape(-1, 4096)).cpu().numpy()

  # regions, one after another (module docstring)
  for region_round in range(max_regions + 1):
    nets, test_losses, factor_weights, remaining, gap_t, kept = train_round()
    if region_round == 0:  # nothing known yet: the plain gap
      test_loss = {name: loss[:, :len(KINDS)] for name, loss in test_losses.items()}
      say("test loss " + " | ".join(f"{kind}: latent {test_loss['latent'][:, i].mean():.4f}, both {test_loss['both'][:, i].mean():.4f}" for i, kind in enumerate(KINDS)))
    log_round("regions", region_round, factor_weights, remaining, gap_t, kept)
    if region_round == max_regions:
      say(f"stop: {max_regions} regions")
      break

    # occlusion heat map on the test windows with the largest remaining gap: per patch and kind, how much worse the latent + pixels network gets.
    # A found factor's future passes on importance only up to what the pixels add to predicting it in that window (the latent network's loss
    # minus the latent + pixels network's): covering pixels can take away at most the information they give, so a factor passes on at most its
    # own importance and nothing grows from round to round (without the cap the pieces of one bar inherited ever more: 22, 183, 218)
    top = test[np.argsort(-remaining)[:512]]
    donors = grids[rng.permutation(test)[: len(top)], 0].reshape(-1, 64, 64)
    with torch.no_grad():
      base = known_losses(nets["both"], top).cpu().numpy()
      cap = np.maximum(known_losses(nets["latent"], top).cpu().numpy() - base, 0)[:, len(KINDS):]  # [n, factors]
    heat = np.zeros((len(KINDS) + 1, 16, 16))  # change, events, residual, the found factors' futures (weighted as in the remaining gap)
    for pr in range(16):
      for pc in range(16):
        worse = cover(nets["both"], top, donors, slice(pr * PATCH, (pr + 1) * PATCH), slice(pc * PATCH, (pc + 1) * PATCH))[1] - base
        heat[:, pr, pc] = np.concatenate([worse[:, :len(KINDS)], np.minimum(worse[:, len(KINDS):], cap) @ factor_weights[:, None]], axis=1).mean(0)
    positive = np.clip(heat, 0, None)
    totals = positive.sum(axis=(1, 2))
    share = (positive[totals > 0] / totals[totals > 0, None, None]).mean(0)  # each kind's heat map normalised to 1, averaged over the kinds that have any
    heats.append(heat)
    shares.append(share)

    # candidates: connected patches (4-neighbourhood) with share >= threshold / 256 outside the regions found before, >= min_share in total; each
    # tested with its whole box covered: importance per window (outcome targets + weighted factor futures, capped), its t-value, room in the
    # latent. A candidate next to a found region is that region's missing part (the rest of a bar whose first patches were hot enough) and
    # makes it grow instead of becoming a new factor
    owner_map = np.full((16, 16), -1)  # the found region each patch belongs to, -1 = none
    for number, region in enumerate(regions):
      owner_map[region["box"][0] // PATCH:region["box"][1] // PATCH, region["box"][2] // PATCH:region["box"][3] // PATCH] = number
    selected, seen, candidates = (share >= threshold / 256) & (owner_map < 0), np.zeros((16, 16), bool), []
    for r in range(16):
      for c in range(16):
        if not selected[r, c] or seen[r, c]:
          continue
        stack, cells = [(r, c)], []
        seen[r, c] = True
        while stack:
          cr, cc = stack.pop()
          cells.append((cr, cc))
          for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
            if 0 <= nr < 16 and 0 <= nc < 16 and selected[nr, nc] and not seen[nr, nc]:
              seen[nr, nc] = True
              stack.append((nr, nc))
        if sum(share[cr, cc] for cr, cc in cells) < min_share:
          continue
        rows, columns = [cell[0] for cell in cells], [cell[1] for cell in cells]
        box = [min(rows) * PATCH, (max(rows) + 1) * PATCH, min(columns) * PATCH, (max(columns) + 1) * PATCH]
        occluded, covered_losses = cover(nets["both"], top, donors, slice(box[0], box[1]), slice(box[2], box[3]))
        worse = covered_losses - base
        values = worse[:, :len(KINDS)].sum(1) + np.minimum(worse[:, len(KINDS):], cap) @ factor_weights
        room = float(np.median(np.sum((la.encode_grids(model, info["img_size"], occluded, device) - latents[top, 0]) ** 2, axis=1))) / one_move
        touching = sorted({int(owner_map[nr, nc]) for cr, cc in cells for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1))
                           if 0 <= nr < 16 and 0 <= nc < 16 and owner_map[nr, nc] >= 0})
        candidates.append({"box": box, "share": float(sum(share[cr, cc] for cr, cc in cells)), "patches": len(cells), "importance": float(values.mean()),
                           "t": float(values.mean() / (values.std() / np.sqrt(len(values)) + 1e-9)), "room": room, "score": float(values.mean() / (room + 0.01)),
                           "grows": touching[0] if touching else None})
    passed = [candidate for candidate in candidates if candidate["t"] >= min_t and candidate["score"] >= min_score]
    for candidate in sorted(candidates, key=lambda candidate: -candidate["score"])[:8]:  # the best candidates, also the rejected ones
      r0, r1, c0, c1 = candidate["box"]
      say(f"  candidate region rows {r0}-{r1 - 1}, columns {c0}-{c1 - 1}: {candidate['share']:.0%} of the heat map, importance {candidate['importance']:.4f}, t {candidate['t']:.1f}, "
          f"room {candidate['room']:.5f} of a move, score {candidate['score']:.2f}" + (f", next to region {candidate['grows']}" if candidate["grows"] is not None else "")
          + ("" if candidate in passed else "  -> rejected"))
    if not passed:
      say("stop: no region is reliably important and small in the latent any more")
      break
    best = max(passed, key=lambda candidate: candidate["score"])
    if best["grows"] is None:  # a new region
      index = len(regions)
      regions.append({key: value for key, value in best.items() if key != "grows"} | {"round": region_round, "grown": []})
    else:  # the found region grows by the candidate's patches: one box around both; it stays one factor, worth the more important of the two
      index = best["grows"]
      old = regions[index]
      box = [min(old["box"][0], best["box"][0]), max(old["box"][1], best["box"][1]), min(old["box"][2], best["box"][2]), max(old["box"][3], best["box"][3])]
      old.update(box=box, patches=old["patches"] + best["patches"], importance=max(old["importance"], best["importance"]), grown=old["grown"] + [region_round])
    region = regions[index]
    # codebook: every look of the region in the sampled frames that occurs at least min_count times (at most max_codes, the most frequent)
    r0, r1, c0, c1 = region["box"]
    looks, counts = np.unique(frames[:, r0:r1, c0:c1].reshape(len(frames), -1), axis=0, return_counts=True)
    keep = np.argsort(-counts)[:max_codes]
    keep = keep[counts[keep] >= min_count]
    arrays[f"codebook_{index}"] = looks[keep].reshape(-1, r1 - r0, c1 - c0).astype(np.uint8)
    region.update(codes=int(len(keep)), frames_covered=float(counts[keep].sum() / len(frames)))
    say(f"region {index} {'grown' if region['grown'] and region['grown'][-1] == region_round else 'found'}: pixel rows {r0}-{r1 - 1}, columns {c0}-{c1 - 1}, {len(keep)} codes covering "
        f"{region['frames_covered']:.1%} of the sampled frames, importance {region['importance']:.4f} (t {best['t']:.1f}), room {best['room']:.5f} of a move")
    # every region from now on known (its code in o_t) and a target (its code in o_t+k), with its importance for passing on (all rebuilt: a grown
    # region has a new codebook; before the object stage only regions are known)
    known = np.concatenate([np.eye(len(arrays[f"codebook_{number}"]) + 1, dtype=np.float32)[region_code(number, 0)] for number in range(len(regions))], axis=1)
    factor_targets = [{"name": f"region {number}", "kind": "code", "classes": len(arrays[f"codebook_{number}"]) + 1, "future": np.stack([region_code(number, 1 + i) for i in range(len(K))], axis=1),
                       "importance": regions[number]["importance"], "present": np.ones(len(windows), bool)} for number in range(len(regions))]
  if not regions:
    say("no region found")
  if heats:
    arrays.update(heat=np.stack(heats), share=np.stack(shares))

  # objects: blind spots that sit in different places (refills, goal symbols, pushers, ...), with the regions found above explained away
  if objects:
    from scipy import ndimage

    from master_thesis.training.lewm import find_objects

    # one family after another: each round retrains the two networks with everything found so far as known input (the regions' codes and the
    # found families' occupancy maps) and adds the one family that is most important for the outcome relative to its room in the latent, until no
    # family is reliably important and small in the latent any more
    if multicolour:  # background colours: those whose pixels lie mostly in one-colour areas of more than 200 pixels (floor, walls), over the start frames of up to 2,000 windows
      in_big, total = np.zeros(16), np.zeros(16)
      for window in rng.choice(len(windows), min(2000, len(windows)), replace=False):
        grid = grids[window, 0].reshape(64, 64)
        for colour in np.unique(grid):
          labels, _ = ndimage.label(grid == colour)
          sizes = np.bincount(labels.ravel())[1:]
          in_big[colour] += sizes[sizes > 200].sum()
          total[colour] += sizes.sum()
      background = np.flatnonzero((total > 0) & (in_big > 0.5 * np.maximum(total, 1)))
      say(f"background colours (their pixels mostly in one-colour areas of > 200 pixels): {background.tolist()}")

    def family_name(key):  # a family key as text (log, factors.json)
      if not multicolour:
        return f"colour {key[0]}, height {key[1]}"
      if key[0] == 0:
        return f"colour {key[1]}, height {key[2]}"
      return f"several colours, {key[1]}x{key[2]}" + (f", one look (colours {sorted({value - 1 for value in np.frombuffer(key[3], np.uint8).tolist() if value})})" if key[3] else "")

    found_keys = []
    for round_index in range(max_families + 1):
      if round_index > 0:  # round 0 uses the networks of the last region round: they had the same known input
        nets, test_losses, factor_weights, remaining, gap_t, kept = train_round()
      log_round("objects", round_index, factor_weights, remaining, gap_t, kept)
      if round_index == max_families or len(families) >= max_families:  # no stop on the remaining gap itself: it is a mean over all windows, and rare details (a refill) hardly move it
        say(f"stop: {len(families)} families")
        break

      # every object (connected area of one colour, up to 200 pixels) of the start frames of the windows with the largest remaining gap, removed one at a time.
      # With multicolour an object is a connected area (8-neighbourhood) of the colours other than the background's, kept as its colour pattern (a sprite
      # of several colours is one object, not one piece per colour), or a one-colour area of a background colour as before (a platform, a pocket)
      top_objects = test[np.argsort(-remaining)[:1024]]
      signatures, members, removed = {}, [], []
      for window in top_objects:
        grid = grids[window, 0].reshape(64, 64)
        pieces = []  # (colour, or -1 for several; box; mask; what identifies its type: the mask, or the pattern 1 + colour per pixel, 0 = not the object's)
        if multicolour:
          labels, _ = ndimage.label(~np.isin(grid, background), structure=np.ones((3, 3), bool))
          pieces += [(-1, box, labels[box] == label_index, np.where(labels[box] == label_index, grid[box] + 1, 0).astype(np.uint8)) for label_index, box in enumerate(ndimage.find_objects(labels), start=1)]
        for colour in (np.intersect1d(np.unique(grid), background) if multicolour else np.unique(grid)):
          labels, _ = ndimage.label(grid == colour)
          pieces += [(int(colour), box, labels[box] == label_index, labels[box] == label_index) for label_index, box in enumerate(ndimage.find_objects(labels), start=1)]
        for colour, box, mask, identity in pieces:
          if mask.sum() > 200:
            continue  # floor, walls, frames
          type_id = signatures.setdefault((colour, mask.shape[0], mask.shape[1], identity.tobytes()), len(signatures))
          full = np.zeros((64, 64), bool)
          full[box] = mask
          ring = ndimage.binary_dilation(full) & ~full
          without = grid.copy()
          without[full] = np.bincount(grid[ring]).argmax() if ring.any() else grid.flat[0]
          inside_known = any(box[0].start < r1 and box[0].stop > r0 and box[1].start < c1 and box[1].stop > c0 for r0, r1, c0, c1 in (region["box"] for region in regions))
          touched = bool((grids[window, 1:].reshape(-1, 64, 64)[:, full] != grid[full]).any())  # its pixels change within the window (picked up, pushed, drawn over, ...)
          members.append((window, type_id, inside_known, touched))
          removed.append(without.reshape(-1))
      removed = np.stack(removed)
      owner = np.array([m[0] for m in members])
      removed_latents = la.encode_grids(model, info["img_size"], removed, device)
      with torch.no_grad():
        base = {int(w): b for w, b in zip(top_objects, torch.cat([known_losses(nets["both"], c) for c in np.array_split(top_objects, max(1, len(top_objects) // 512))]).cpu().numpy())}
        latent_base = {int(w): b for w, b in zip(top_objects, torch.cat([known_losses(nets["latent"], c) for c in np.array_split(top_objects, max(1, len(top_objects) // 512))]).cpu().numpy())}
        by_kind = np.concatenate([known_losses(nets["both"], owner[c:c + 512], removed[c:c + 512], removed_latents[c:c + 512]).cpu().numpy()
                                  - np.stack([base[int(w)] for w in owner[c:c + 512]]) for c in range(0, len(members), 512)])  # [members, 3 + factors]: per target how much worse the prediction gets without the object (frame and latent)
      cap = np.stack([np.maximum(latent_base[int(w)] - base[int(w)], 0)[3:] for w in owner])  # per member and found factor: what the pixels add to its future in that window (as for the regions)
      via_factors = np.minimum(by_kind[:, 3:], cap) @ factor_weights  # importance passed on by the found factors whose future the object changes, at most what they are worth
      importance = by_kind[:, :3].sum(1) + via_factors
      touched = np.array([m[3] for m in members])
      room = np.sum((removed_latents - latents[owner, 0]) ** 2, axis=1) / one_move  # how far the latent moves without the object, relative to one move

      # families: types of one colour and height, whatever their width or cutout (every goal symbol; every length of a bar, so a bar that is only partly
      # inside a found region does not come back as one family per length); the best one that is reliably important (t >= min_t) and small in the latent (score >= min_score)
      signature_of = {type_id: signature for signature, type_id in signatures.items()}
      family_of = {type_id: (colour, height) for type_id, (colour, height, width, _) in signature_of.items()}
      if multicolour:  # one-colour objects as above, (0, colour, height); objects of several colours by size, (1, height, width): one family whose patterns are its looks (every
        # goal symbol, every look of the key), unless the size group consists mostly (>= 90% of its objects) of looks that are each common (in >= min_windows of the windows):
        # then those are different kinds of object (a changer, a rotator, a refill of the same size) and each common look is a family of its own, (1, height, width, pattern)
        windows_of, objects_of, groups = {}, {}, {}
        for member in members:
          windows_of.setdefault(member[1], set()).add(member[0])
          objects_of[member[1]] = objects_of.get(member[1], 0) + 1
        family_of = {type_id: (0, colour, height, b"") for type_id, (colour, height, width, _) in signature_of.items() if colour >= 0}
        for type_id, (colour, height, width, _) in signature_of.items():
          if colour < 0:
            groups.setdefault((height, width), []).append(type_id)
        for (height, width), type_ids in groups.items():
          common = {type_id for type_id in type_ids if len(windows_of[type_id]) >= min_windows * len(top_objects)}
          split = len(type_ids) > 1 and sum(objects_of[type_id] for type_id in common) >= 0.9 * sum(objects_of[type_id] for type_id in type_ids)
          for type_id in type_ids:
            alone = (1, height, width, signature_of[type_id][3])
            family_of[type_id] = alone if (split and type_id in common) or alone in found_keys else (1, height, width, b"")  # a look found as a family of its own stays one
      # two tests per family, over all its objects and over those touched within the window (an object acts only where the player gets to it; the
      # untouched ones dilute the mean); both use the Bonferroni threshold for two tests (t 2.27 for min_t 2)
      t_needed = NormalDist().inv_cdf(1 - (1 - NormalDist().cdf(min_t)) / 2)
      best, candidates = None, []
      for key in sorted({family_of[m[1]] for m in members} - set(found_keys)):
        chosen = np.array([family_of[m[1]] == key for m in members])
        if len(set(owner[chosen].tolist())) < min_windows * len(top_objects) or np.mean([m[2] for m, c in zip(members, chosen) if c]) >= 0.5:
          continue  # in too few of the windows (a handful of objects is no basis for a test, and its future would be trivially predictable), or inside a region found before
        tests = {}
        for test_name, selected in (("all", chosen), ("touched", chosen & touched)):
          if selected.sum() >= 5:
            values = importance[selected]
            tests[test_name] = {"t": float(values.mean() / (values.std() / np.sqrt(len(values)) + 1e-9)), "score": float(values.mean() / (np.median(room[selected]) + 0.01)), "objects": int(selected.sum()),
                                "importance": float(values.mean()), "via_factors": float(via_factors[selected].mean())}
        if not tests:
          continue  # fewer than 5 objects: nothing to test
        passed =[name for name, test_result in tests.items() if test_result["t"] >= t_needed and test_result["score"] >= min_score]
        rank = max((tests[name]["score"] for name in passed), default=max(test_result["score"] for test_result in tests.values()))
        candidates.append((rank, key, tests, passed))
        if passed and (best is None or rank > best[0]):
          best = (rank, key, chosen, tests, max(passed, key=lambda name: tests[name]["score"]))
      for rank, key, tests, passed in sorted(candidates, key=lambda c: -c[0])[:12]:  # the best candidates, also the rejected ones
        say(f"  candidate {family_name(key)}: " + " | ".join(f"{name}: score {r['score']:.2f}, t {r['t']:.1f}, {r['objects']} objects, importance {r['importance']:.4f} (via factors {r['via_factors']:.4f})" for name, r in tests.items())
            + ("" if passed else "  -> rejected"))
      if best is None and keep_common:  # no family passes any more: the common sprites left (one look: the same pixels in many windows, e.g. a changer) are kept anyway,
        # one per round, the most important first. The test misses objects whose effect its small networks never learn (a changer turns the key only where
        # the player steps on it, rare in the windows), and a sprite that recurs pixel for pixel is an object, not noise; merged blobs (rare patterns) are left out
        common = [(rank, key, tests) for rank, key, tests, passed in candidates if key[0] == 1 and key[3]]
        if common:
          rank, key, tests = max(common, key=lambda candidate: candidate[0])
          best = (rank, key, np.array([family_of[m[1]] == key for m in members]), tests, "common")
      if best is None:
        say("stop: no family is reliably important and small in the latent any more" + (" and no common sprite is left" if keep_common else ""))
        break
      # the best family of the round; with add_passing every family that passes in this round (best score first): the estimates are noisy from round to
      # round, and one family per round can pass over an object that passed (on syn1000 the rotator and the colour changer pass right after the key box is
      # known, while a platform with a higher score is taken, and no longer pass a round later)
      chosen_families = [best]
      if add_passing and best[4] != "common":
        chosen_families += [(rank, key, np.array([family_of[m[1]] == key for m in members]), tests, max(passed, key=lambda name: tests[name]["score"]))
                            for rank, key, tests, passed in sorted(candidates, key=lambda c: -c[0]) if passed and key != best[1]][:max(0, max_families - len(families) - 1)]
      for score, key, chosen, tests, test_name in chosen_families:
        t_value, values = tests[test_name if test_name in tests else "all"]["t"], importance[chosen]
        type_counts = {}
        for m, c in zip(members, chosen):
          if c:
            type_counts[m[1]] = type_counts.get(m[1], 0) + 1
        templates = sorted(type_counts, key=lambda type_id: -type_counts[type_id])[:max_templates]
        index = len(families)
        shapes = []
        family_colour = int(key[0]) if not multicolour else int(key[1]) if key[0] == 0 else -1  # -1: the templates are colour patterns (training/lewm.py find_objects)
        for j, type_id in enumerate(templates):
          colour, height, width, packed = signature_of[type_id]
          arrays[f"object_{index}_template_{j}"] = (np.frombuffer(packed, dtype=bool).reshape(height, width).astype(np.uint8) if colour >= 0
                                                   else np.frombuffer(packed, dtype=np.uint8).reshape(height, width).copy())
          shapes.append(torch.as_tensor(arrays[f"object_{index}_template_{j}"], device=device))
        families.append({"colour": family_colour, "height": int(signature_of[templates[0]][1]), "name": family_name(key), "widths": sorted({int(signature_of[type_id][2]) for type_id in templates}), "templates": len(templates), "objects": int(chosen.sum()), "round": round_index,
                         "windows": int(len(set(owner[chosen].tolist()))), "importance": float(values.mean()), "t": float(t_value), "test": test_name, "tests": tests, "room": float(np.median(room[chosen])), "score": float(score)})
        found_keys.append(key)
        say(f"object family {index}: {family_name(key)}, widths {sorted({signature_of[type_id][2] for type_id in templates})}, {len(templates)} shapes, {int(chosen.sum())} objects | "
            + (f"passed the {test_name} test" if test_name != "common" else "kept as a common sprite, not shown important") + f" (t {t_value:.1f}, score {score:.2f}), importance over all its objects {values.mean():.4f}, room {np.median(room[chosen]):.4f} of a move")
        # from now on known: where this family's objects are in every start frame (16x16 occupancy: the position, so a pickup ahead can be foreseen); and a
        # target: its four numbers after k moves, as the object heads in training (find_objects; count and area divided by their largest value in these
        # windows, the centre by 64). Its importance for passing on is the mean over all its objects (not the touched ones only: what it is worth on average)
        occupancy, descriptor, looks = [], [], []
        with torch.no_grad():
          for frame in range(1 + len(K)):
            parts = [find_objects(torch.as_tensor(grids[c:c + 4096, frame].reshape(-1, 64, 64), device=device), [family_colour], [shapes]) for c in range(0, len(windows), 4096)]
            occupancy.append(np.concatenate([part["occupancy"][:, 0].cpu().numpy() for part in parts]))
            descriptor.append(np.concatenate([part["descriptor"][:, 0].cpu().numpy() for part in parts]))
            looks.append(np.concatenate([part["shape_counts"][:, 0, :len(shapes)].cpu().numpy() for part in parts]))
        descriptor = np.stack(descriptor, axis=1)  # [N, 1 + len(K), 4]
        max_count, max_area = float(descriptor[..., 0].max()), float(descriptor[..., 1].max())
        families[-1].update(max_count=max_count, max_area=max_area)
        looks = np.stack(looks, axis=1)  # [N, 1 + len(K), shapes]: its objects per look
        looks = (looks / np.maximum(looks.sum(-1, keepdims=True), 1)).astype(np.float32)  # as a distribution (0 where it has no objects)
        several = len(shapes) > 1 and multicolour  # with --multicolour also its look, now known and after k moves as a target (as the object looks in training): a key that
        # turns or changes colour keeps count, area and centre, so a changer, which acts only on the key's look, would never inherit importance through them
        known = np.concatenate([known, occupancy[0].astype(np.float32)] + ([looks[:, 0]] if several else []), axis=1)
        factor_targets.append({"name": f"family {index}", "kind": "descriptor", "classes": 4, "importance": float(values.mean()),
                               "future": (descriptor[:, 1:] / np.array([max(max_count, 1), max(max_area, 1), 64.0, 64.0])).astype(np.float32),
                               "present": (descriptor[..., 0] > 0).any(axis=1)})
        if several:
          factor_targets.append({"name": f"family {index} look", "kind": "look", "classes": len(shapes), "importance": float(values.mean()), "future": looks[:, 1:],
                                 "present": (descriptor[..., 0] > 0).any(axis=1)})
    if not families:
      say("no object family found")

  folder = Path(output) if output else model_dir("lewm", info["id"]) / "factors"
  folder.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(folder / "factors.npz", **arrays)
  (folder / "factors.json").write_text(json.dumps({"checkpoint": info["id"], "dataset": dataset, "version": version, "windows": len(windows), "seed": seed, "epochs": epochs, "threshold": threshold,
                                                   "min_share": min_share, "min_count": min_count, "max_codes": max_codes, "k": list(K), "event_quantile": event_quantile, "event_share": event_share,
                                                   "large_change_pixels": float(limit), "event_windows": events_wanted, "completion_share": completion_share, "completion_windows": completions_wanted,
                                                   "completions_from_train": completions_from_train, "completion_windows_from_train": int(len(from_train)),
                                                   "min_windows": min_windows, "max_regions": max_regions, "multicolour": multicolour, "keep_common": keep_common, "change_share": change_share, "changes_from": changes_from, "add_passing": add_passing, "max_templates": max_templates,
                                                   "test_loss": {name: {kind: float(loss[:, i].mean()) for i, kind in enumerate(KINDS)} for name, loss in test_loss.items()},
                                                   "regions": regions, "objects": families, "rounds": rounds}, indent=2), encoding="utf-8")
  say(f"written {folder}")
  return folder


def main():
  parser = argparse.ArgumentParser(description="Find the screen regions whose outcome-relevant information a LeWM's latent lost (no game engine), with a codebook of their looks")
  parser.add_argument("--checkpoint", required=True, help="LeWM weights file (absolute or below models/lewm/)")
  parser.add_argument("--windows", type=int, default=20000, help="windows sampled from the checkpoint's validation episodes")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
  parser.add_argument("--output", default=None, help="output folder (default models/lewm/<checkpoint id>/factors/)")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--epochs", type=int, default=15, help="training epochs of the two outcome networks")
  parser.add_argument("--threshold", type=float, default=4.0, help="a patch joins a candidate region when its heat share is at least threshold / 256 (4 = four times an even spread)")
  parser.add_argument("--min-share", type=float, default=0.05, help="a candidate region needs at least this share of its round's heat map (then it is tested for importance and room)")
  parser.add_argument("--max-regions", type=int, default=8, help="at most this many region rounds / regions")
  parser.add_argument("--min-count", type=int, default=3, help="a look of a region becomes a code when it occurs at least this often in the sampled frames")
  parser.add_argument("--max-codes", type=int, default=256, help="at most this many codes per region (the most frequent)")
  parser.add_argument("--objects", action="store_true", help="also find object families (objects that sit in different places), with the regions explained away")
  parser.add_argument("--min-t", type=float, default=2.0, help="a region or object family needs at least this t-value of its importance (families: Bonferroni for their two tests)")
  parser.add_argument("--min-score", type=float, default=1.0, help="a region or object family needs importance / (room + 0.01) of at least this")
  parser.add_argument("--max-templates", type=int, default=16, help="at most this many exact shapes per object family")
  parser.add_argument("--max-families", type=int, default=16, help="at most this many rounds / object families")
  parser.add_argument("--event-quantile", type=float, default=0.98, help="a transition is a large change when it changes more pixels than this quantile of all transitions")
  parser.add_argument("--event-share", type=float, default=0.5, help="share of the windows that start within 25 moves before a large change")
  parser.add_argument("--min-windows", type=float, default=0.05, help="an object family needs objects in at least this share of the windows its objects are removed in")
  parser.add_argument("--completion-share", type=float, default=0.25, help="share of the windows that start within 25 moves before a completed level (0 = none)")
  parser.add_argument("--completions-from-train", action="store_true", help="draw those windows from the training episodes' completions too (about 10x more; their residual target is left out)")
  parser.add_argument("--change-share", type=float, default=0.0, help="share of the windows that start within 25 moves before an object of a family found by --changes-from shows another look at the same place")
  parser.add_argument("--changes-from", default=None, help="output folder of an earlier discovery run (its families with several looks) for --change-share")
  parser.add_argument("--add-passing", action="store_true", help="add every object family that passes in a round (best score first), not only the best one")
  parser.add_argument("--keep-common", action="store_true", help="with --multicolour: once no family passes, also keep every common sprite left (one look, in at least min_windows of the windows)")
  parser.add_argument("--multicolour", action="store_true", help="objects may have several colours: connected areas of the colours other than the background's (a sprite), grouped by size; small one-colour areas of a background colour as before")
  args = parser.parse_args()
  discover(args.checkpoint, args.windows, args.device, args.output, args.seed, args.epochs, args.threshold, args.min_share, args.min_count, args.max_codes,
           args.objects, args.min_t, args.min_score, args.max_templates, args.max_families, args.event_quantile, args.event_share, args.min_windows,
           args.completion_share, args.max_regions, args.completions_from_train, args.multicolour, args.keep_common, args.change_share, args.changes_from, args.add_passing)


if __name__ == "__main__":
  main()
