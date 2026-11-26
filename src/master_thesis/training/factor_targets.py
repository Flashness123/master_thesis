"""
The discovered factors' training targets for every row of a recorded dataset, computed once and stored next to it, so that
training (training/lewm.py, factors.targets) reads them by row instead of matching every frame's objects on every step (the
m10 fine-tunes ran at 0.6 steps/s, mostly matching families of ~100 looks). Like the game facts (environments/arc_facts.py)
it needs no model: one collection serves every run on the dataset with these factors, and the dataset stays unchanged.

Per row (the Lance table's order, as stable-worldmodel numbers the rows):
  codes       [N, regions] int16      region_codes: the look of every discovered region (-1 = a look not in its codebook)
  descriptor  [N, families, 4] float32 find_objects: per family how many objects, how many pixels, the centre row and column
                                       (raw; training divides by the family's max_count, max_area and 64)
  looks       [N, L] uint8             per family with more than one look its objects per look (families after one another,
                                       offsets in meta.json; families with one look have nothing to tell apart)
  maps        [N, families, 32] uint8  the 16 x 16 occupancy (which 4 x 4 patches hold an object's top-left pixel), bit-packed
  objects     [N, families, M] int32   the family's objects in row-major order of their top-left pixel: (look + 1) * 4096 +
                                       row * 64 + column, 0 = none; at most M per family (rows with more counted in meta.json):
                                       the counterfactual frames of training pick and change one of them
  change      [N] uint16               bit f set: from this row to the next of the same episode an object of family f (one with
                                       several looks) keeps its place and shows another look (a key that turns or changes colour):
                                       training's change sampler (sampling.change_share) shows such moves more often, for the
                                       families whose look changes are rare (sampling.change_max_rate)
Output: datasets/<game>/<dataset>_factors/<tag>/ with these .npy files (memory-mapped by training) and meta.json (dataset,
version, factors folder and families, M, counts).

Usage: python -m master_thesis.training.factor_targets --dataset syn1000_train --factors <discovery output folder> --tag multi
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from master_thesis.paths import dataset_path, factor_targets_dir

GAME = "ls20"


def collect(args):
  """
  GETS:    args -- dataset, factors, tag, device, max_objects, chunk, rows, output (see main).
  DOES:    the module docstring's targets for every row, chunk by chunk, into memory-mapped .npy files; then the change flags.
  RETURNS: the output folder.
  """
  import lance

  from master_thesis.training.factor_dynamics import load_factors
  from master_thesis.training.lewm import find_objects, region_codes

  started = time.time()
  say = lambda text: print(f"[{time.time() - started:6.0f} s] {text}", flush=True)
  device, M = args.device, args.max_objects
  factors = load_factors(args.factors, device)
  table = lance.dataset(str(dataset_path(GAME, args.dataset)))
  total = table.count_rows() if not args.rows else min(args.rows, table.count_rows())
  families, regions = len(factors["shapes"]), len(factors["boxes"])
  several = [index for index, count in enumerate(factors["templates"]) if count > 1]  # families whose look is a target
  look_offsets = np.concatenate([[0], np.cumsum([factors["templates"][index] for index in several])]).astype(int)
  folder = Path(args.output) if args.output else factor_targets_dir(GAME, args.dataset, args.tag)
  folder.mkdir(parents=True, exist_ok=True)
  arrays = {name: np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=dtype, shape=shape) for name, dtype, shape in (
      ("codes", np.int16, (total, regions)), ("descriptor", np.float32, (total, families, 4)), ("looks", np.uint8, (total, int(look_offsets[-1]))),
      ("maps", np.uint8, (total, families, 32)), ("objects", np.int32, (total, families, M)))}
  episode = np.zeros(total, np.int64)
  overflow = np.zeros(families, np.int64)
  say(f"{args.dataset}: {total} rows, {regions} regions, {families} families ({len(several)} with several looks, {int(look_offsets[-1])} looks), at most {M} objects per family -> {folder}")
  places = torch.arange(4096, 0, -1, device=device)  # 4096 for the first pixel: the largest score goes to the earliest object
  for first in range(0, total, args.chunk):
    rows = np.arange(first, min(first + args.chunk, total))
    read = table.take(rows, columns=["grid", "episode_idx"])
    grids = torch.as_tensor(read.column("grid").combine_chunks().flatten().to_numpy().reshape(-1, 4096).astype(np.uint8), device=device)
    episode[rows] = read.column("episode_idx").to_numpy()
    with torch.no_grad():
      if regions:
        arrays["codes"][rows] = region_codes(grids.reshape(-1, 64, 64), factors["boxes"], factors["books"]).cpu().numpy().astype(np.int16)
      for part in range(0, len(rows), 4096):
        found = find_objects(grids[part:part + 4096].reshape(-1, 64, 64), factors["colours"], factors["shapes"])
        at = rows[part:part + 4096]
        arrays["descriptor"][at] = found["descriptor"].cpu().numpy()
        for slot, index in enumerate(several):
          arrays["looks"][at, look_offsets[slot]:look_offsets[slot + 1]] = found["shape_counts"][:, index, :factors["templates"][index]].clamp(max=255).cpu().numpy().astype(np.uint8)
        arrays["maps"][at] = np.packbits(found["occupancy"].cpu().numpy().astype(bool), axis=-1)
        starts = found["starts"].flatten(2)  # [n, families, 4096]: 1 + the look of the object whose top-left pixel is there, 0 elsewhere
        score, position = ((starts > 0) * places).topk(M, dim=-1)  # the first M objects in row-major order
        look = starts.gather(-1, position)
        arrays["objects"][at] = torch.where(score > 0, look * 4096 + position, torch.zeros_like(position)).cpu().numpy().astype(np.int32)
        overflow += ((starts > 0).sum(dim=-1) > M).sum(dim=0).cpu().numpy()
    if (first // args.chunk) % 50 == 0:
      say(f"{rows[-1] + 1} / {total} rows")

  # change flags: from row t to t + 1 of the same episode, a family with several looks has its objects at the same places but another look (one bit per family)
  if families > 16:
    raise ValueError(f"{families} families: the change flags hold 16")
  change = np.zeros(total, np.uint16)
  for first in range(0, total - 1, args.chunk):
    t = np.arange(first, min(first + args.chunk, total - 1))
    now, after = arrays["objects"][t][:, several], arrays["objects"][t + 1][:, several]  # [n, several, M]
    same_places = ((now % 4096) == (after % 4096)).all(axis=-1) & (now > 0).any(axis=-1)
    other_look = ((now // 4096) != (after // 4096)).any(axis=-1)
    changed = (episode[t] == episode[t + 1])[:, None] & same_places & other_look  # [n, several]
    change[t] = (changed.astype(np.uint16) << np.array(several, dtype=np.uint16)).sum(axis=1).astype(np.uint16)
  np.save(folder / "change.npy", change)
  for array in arrays.values():
    array.flush()
  meta = {"dataset": args.dataset, "version": int(table.version), "rows": int(total), "factors": str(args.factors), "max_objects": M,
          "families": [{"name": name, "colour": int(colour), "templates": int(count), "scale": scale} for name, colour, count, scale in zip(factors["names"], factors["colours"], factors["templates"], factors["scales"])],
          "several_looks": several, "look_offsets": look_offsets.tolist(), "regions": [{"box": box, "looks": int(size)} for box, size in zip(factors["boxes"], factors["sizes"])],
          "rows_with_more_objects_than_stored": overflow.tolist(), "change_share": float((change > 0).mean()),
          "change_rate_per_family": {int(index): float(((change >> index) & 1).mean()) for index in several}}
  (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
  say(f"look changes: {(change > 0).mean():.2%} of the rows; per family with several looks: " + ", ".join(f"{factors['names'][index]} {((change >> index) & 1).mean():.3%}" for index in several)
      + f"; rows with more than {M} objects per family: {overflow.tolist()}")
  variation(folder, episode, args.chunk * 2)
  events(folder, episode)
  say(f"written {folder}")
  return folder


def events(folder, episode, chunk=1048576):
  """
  GETS:    folder  -- a collection written by collect (its objects.npy, descriptor.npy and meta.json).
           episode -- [N] the episode of every row (rows of one episode follow one another).
           chunk   -- rows at once.
  DOES:    flags the rows from which, to the next row of the same episode, something happens that the game decides and that changes a
           target during play: bit f (f < 16) an object of family f keeps its place and shows another look (as change.npy: a key that
           turns), bit 16 + f the number of family f's objects changes (a refill taken, a goal reached, an object covered by the player).
           Training samples windows with rare events more often (sampling.change_share with factors.events), weights the rollout
           targets after an event (loss.rollout.change_weight) and the event family's heads on the imagined latents after it
           (loss.heads.event_boost): what the player's moves cause is a small part of the average loss.
  RETURNS: the flags [N] uint32, also written to <folder>/events.npy; the share of rows per bit in <folder>/events.json.
  """
  meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
  total, several = meta["rows"], meta["several_looks"]
  if len(meta["families"]) > 16:
    raise ValueError(f"{len(meta['families'])} families: the event flags hold 16")
  objects, descriptor = np.load(folder / "objects.npy", mmap_mode="r"), np.load(folder / "descriptor.npy", mmap_mode="r")
  flags = np.zeros(total, np.uint32)
  for first in range(0, total - 1, chunk):
    t = np.arange(first, min(first + chunk, total - 1))
    same = (episode[t] == episode[t + 1])[:, None]
    now, after = np.asarray(objects[first:t[-1] + 2]), np.asarray(descriptor[first:t[-1] + 2, :, 0])  # [n + 1, families, M], [n + 1, families]
    look = np.zeros((len(t), len(meta["families"])), bool)
    if several:
      before_lists, after_lists = now[:-1][:, several], now[1:][:, several]
      look[:, several] = ((before_lists % 4096) == (after_lists % 4096)).all(axis=-1) & (before_lists > 0).any(axis=-1) & ((before_lists // 4096) != (after_lists // 4096)).any(axis=-1)
    count = after[:-1] != after[1:]  # [n, families]
    bits = (look & same).astype(np.uint32) << np.arange(look.shape[1], dtype=np.uint32) | (count & same).astype(np.uint32) << (16 + np.arange(count.shape[1], dtype=np.uint32))
    flags[t] = np.bitwise_or.reduce(bits, axis=1)
  np.save(folder / "events.npy", flags)
  rates = {bit: float(((flags >> np.uint32(bit)) & 1).mean()) for bit in range(32) if ((flags >> np.uint32(bit)) & 1).any()}
  names = [family["name"] for family in meta["families"]]
  (folder / "events.json").write_text(json.dumps({"rows": int(total), "share_per_bit": {str(bit): rate for bit, rate in rates.items()},
                                                  "bits": "f < 16: family f changes its look in place; 16 + f: family f's count changes"}, indent=1), encoding="utf-8")
  print("events (share of rows): " + ", ".join(f"{'look' if bit < 16 else 'count'} {names[bit % 16]} {rate:.3%}" for bit, rate in rates.items()), flush=True)
  return flags


def variation(folder, episode, chunk=32768):
  """
  GETS:    folder  -- a collection written by collect (its .npy files and meta.json).
           episode -- [N] the episode of every row (rows of one episode follow one another, as the Lance table stores them).
           chunk   -- about this many rows at once (whole episodes).
  DOES:    splits every target's variance over the rows into the part within episodes and the part between them (law of total variance:
           total = within + between, between = the variance of the episode means) and keeps the within share per target, pooled over
           the target's columns: a target that changes during play (energy, refills, the player's place, the key's look) has a large
           share, one that is fixed per level and only differs between levels (a goal symbol's look, where the changers sit) ~0, so
           its head mostly learns which level a frame comes from. Training weights its heads by these shares (loss.heads.variation).
           Targets that never vary get share 0. The centre counts only rows where the family has objects (as its loss).
  RETURNS: the shares, also written to <folder>/variation.json:
             regions [regions] (the one-hot look), objects [families][4] (count, area, centre row, centre column),
             looks {family: share} (families with several looks, their objects per look), maps [families] (the 256 occupancy bits).
  """
  meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
  total = meta["rows"]
  arrays = {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("codes", "descriptor", "looks", "maps")}
  families, regions = len(meta["families"]), arrays["codes"].shape[1]
  region_looks = [region["looks"] for region in meta["regions"]]
  several, offsets = meta["several_looks"], meta["look_offsets"]
  starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])  # the first row of every episode
  if len(starts) != len(np.unique(episode)):
    raise ValueError("the rows of an episode do not follow one another")
  # per group of columns: sum of x, of x^2, of (episode sum)^2 / episode rows, and the rows counted
  groups = {"regions": sum(region_looks), "objects": families * 4, "looks": int(offsets[-1]), "maps": families * 256}
  sums = {name: np.zeros((4, width)) for name, width in groups.items()}
  bounds = np.unique(np.r_[starts[np.minimum(np.searchsorted(starts, np.arange(0, total, chunk)), len(starts) - 1)], total])  # chunks of whole episodes
  for first, last in zip(bounds[:-1], bounds[1:]):
    local = starts[(starts >= first) & (starts < last)] - first  # the episodes' first rows within the chunk
    codes = np.asarray(arrays["codes"][first:last]).astype(np.int64)  # [n, regions]
    onehot = np.concatenate([(codes[:, [index]] == np.arange(size)[None]) for index, size in enumerate(region_looks)], axis=1) if regions else np.zeros((last - first, 0))
    descriptor = np.asarray(arrays["descriptor"][first:last], dtype=np.float64)  # [n, families, 4]
    present = np.repeat((descriptor[..., :1] > 0), 4, axis=-1)
    present[..., :2] = True  # count and area count on every row, the centre only where the family has objects
    maps = np.unpackbits(np.asarray(arrays["maps"][first:last]), axis=-1)  # [n, families, 256]
    for name, values, counted in (("regions", onehot, None), ("objects", descriptor.reshape(len(descriptor), -1), present.reshape(len(descriptor), -1)),
                                  ("looks", np.asarray(arrays["looks"][first:last]), None), ("maps", maps.reshape(len(maps), -1), None)):
      values = values.astype(np.float64)
      counted = np.ones_like(values) if counted is None else counted.astype(np.float64)
      values = values * counted
      episode_sums, episode_rows = np.add.reduceat(values, local, axis=0), np.add.reduceat(counted, local, axis=0)
      sums[name] += np.stack([values.sum(axis=0), (values ** 2).sum(axis=0), (episode_sums ** 2 / np.maximum(episode_rows, 1)).sum(axis=0), counted.sum(axis=0)])
    print(f"variation: {last} / {total} rows", flush=True)
  shares = {}
  for name, (x, x2, between, rows) in sums.items():
    total_ss = x2 - x ** 2 / np.maximum(rows, 1)  # per column: rows x the total variance
    within_ss = x2 - between  # per column: rows x the mean within-episode variance
    shares[name] = (total_ss, within_ss, x2)
  # the within share of a group of columns; 0 where they do not vary (beyond rounding: x2 - x^2 / n of a constant column is only rounding)
  pooled = lambda total_ss, within_ss, x2: float(np.clip(within_ss.sum() / total_ss.sum(), 0, 1)) if total_ss.sum() > 1e-9 * max(x2.sum(), 1) else 0.0
  region_bounds = np.r_[0, np.cumsum(region_looks)].astype(int)
  objects_total, objects_within, objects_x2 = (part.reshape(families, 4) for part in shares["objects"])
  maps_total, maps_within, maps_x2 = (part.reshape(families, 256) for part in shares["maps"])
  result = {"regions": [pooled(*(part[a:b] for part in shares["regions"])) for a, b in zip(region_bounds[:-1], region_bounds[1:])],
            "objects": [[pooled(objects_total[family, q:q + 1], objects_within[family, q:q + 1], objects_x2[family, q:q + 1]) for q in range(4)] for family in range(families)],
            "looks": {str(index): pooled(*(part[offsets[slot]:offsets[slot + 1]] for part in shares["looks"])) for slot, index in enumerate(several)},
            "maps": [pooled(maps_total[family], maps_within[family], maps_x2[family]) for family in range(families)],
            "episodes": int(len(starts)), "rows": int(total)}
  (folder / "variation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
  names = [family["name"] for family in meta["families"]]
  print("within-episode share of the variance (1 = changes only during play, 0 = fixed within an episode):")
  print("  regions: " + ", ".join(f"{share:.3f}" for share in result["regions"]))
  for family in range(families):
    print(f"  family {family} ({names[family]}): count {result['objects'][family][0]:.3f}, area {result['objects'][family][1]:.3f}, centre {result['objects'][family][2]:.3f} / {result['objects'][family][3]:.3f}, "
          f"map {result['maps'][family]:.3f}" + (f", look {result['looks'][str(family)]:.3f}" if str(family) in result["looks"] else ""))
  return result


def main():
  parser = argparse.ArgumentParser(description="Precompute the discovered factors' training targets for every row of a dataset")
  parser.add_argument("--dataset", required=True, help="Lance dataset of the game (e.g. syn1000_train)")
  parser.add_argument("--factors", required=True, help="output folder of training/factor_discovery.py")
  parser.add_argument("--tag", required=True, help="name of this collection (datasets/<game>/<dataset>_factors/<tag>/)")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--max-objects", type=int, default=8, help="objects stored per family and row (for the counterfactual frames)")
  parser.add_argument("--chunk", type=int, default=16384, help="rows read at once")
  parser.add_argument("--rows", type=int, default=0, help="only the first this many rows (quick checks; 0 = all)")
  parser.add_argument("--output", default=None, help="output folder (default datasets/<game>/<dataset>_factors/<tag>/)")
  parser.add_argument("--variation-only", action="store_true", help="only the within-episode shares (variation.json) of an existing collection")
  parser.add_argument("--events-only", action="store_true", help="only the event flags (events.npy) of an existing collection")
  args = parser.parse_args()
  if args.variation_only or args.events_only:  # the targets exist already: only the episode of every row is read from the dataset
    import lance

    folder = Path(args.output) if args.output else factor_targets_dir(GAME, args.dataset, args.tag)
    episode = lance.dataset(str(dataset_path(GAME, args.dataset))).to_table(columns=["episode_idx"]).column("episode_idx").to_numpy()
    episode = episode[:json.loads((folder / "meta.json").read_text(encoding="utf-8"))["rows"]]
    if args.variation_only:
      variation(folder, episode, args.chunk * 2)
    if args.events_only:
      events(folder, episode)
  else:
    collect(args)


if __name__ == "__main__":
  main()
