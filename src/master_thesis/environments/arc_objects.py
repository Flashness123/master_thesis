"""
Objects in the self-playing agent's own frames (training/self_play.py M4), found without names: the multi-colour rule of
training/factor_discovery.py --multicolour, refitted on the replay buffer while the agent plays (rediscovery on every new level).
  background  colours whose pixels lie mostly in one-colour areas (4-neighbourhood) of more than 200 pixels: floor, walls
  objects     connected areas (8-neighbourhood) of the other colours; a type is the exact colour pattern (a sprite of several colours is
              one object; a rotator, a refill, every look of the key are each a type)
  player      the type whose single object moves between consecutive frames most often (at least 30% of the transitions)
  step        the player's most common move in pixels: the grid objects stand on
  fixed       places (boxes) where an object other than the player stands in at least half of the levels played (and two or more): the frame
              around the play (key box, energy bar), whatever look they show; every other object but the player is movable (goals,
              changers, refills stand elsewhere in other levels)
shuffle() gives a frame with a few movable objects moved to free floor on the movement grid, out of the player's one-move reach (as arm 7's
shuffled windows, CoDA, Pitis et al. 2020): the same objects and mechanics in another layout, so values learned on it cannot be recalled
from the level's layout, only read from what lies where.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


class FrameObjects:
  """
  GETS:    player_free -- no single player: any number of mobile object types (each changing its place in at least 30% of the transitions it
           is seen in: an avatar, several movers, or none in a click game), their largest usual displacement as the reach; ready as soon as the
           background is known.
  DOES:    fit(frames, pieces, levels) learns background colours, object types, the player (or the mobile types), its step (their reach), the
           fixed boxes and where objects of each size were seen from the agent's own frames; objects(grid) lists a frame's objects;
           shuffle(grid, rng, count) and shuffle_window(grids, rng, count) move movable objects (see the module docstring).
  RETURNS: (object) .ready -- fit found a player and a step (player_free: the background); .background, .player, .step, .mobile (types),
           .reach, .fixed (boxes (row, column, height, width)), .places ({(height, width): top-left places seen}).
  """

  def __init__(self, player_free: bool = False):
    self.ready, self.background, self.player, self.step, self.fixed = False, np.zeros(0, np.int64), None, 0, []
    self.player_free, self.mobile, self.reach, self.places, self.mobile_colours = player_free, set(), 0, {}, set()

  def objects(self, grid):
    """GETS: a frame [4096] or [64, 64]. RETURNS: [(type bytes, top row, left column, mask [h, w] bool)] of its objects."""
    grid = np.asarray(grid, np.uint8).reshape(64, 64)
    labels, _ = ndimage.label(~np.isin(grid, self.background), structure=np.ones((3, 3), bool))
    found = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
      mask = labels[box] == index
      if mask.sum() > 200:
        continue
      pattern = np.where(mask, grid[box] + 1, 0).astype(np.uint8)
      found.append((bytes([pattern.shape[0], pattern.shape[1]]) + pattern.tobytes(), box[0].start, box[1].start, mask))
    return found

  def fit(self, frames, pieces, levels, rng, samples: int = 400):
    """
    GETS:    frames [N, 4096] uint8 (the replay buffer's); pieces [N] -- piece id per frame (consecutive frames of one piece are moves); levels
             [N] -- the level each frame was played in; rng; samples -- frames / transitions looked at.
    DOES:    background colours over `samples` frames; over `samples` consecutive pairs how often each type's single object moved and in
             which levels each box held an object; the player, its step, the fixed boxes.
    """
    count = len(frames)
    if count < 10:
      return
    in_big, total = np.zeros(16), np.zeros(16)
    for index in rng.choice(count, min(samples, count), replace=False):
      grid = frames[index].reshape(64, 64)
      for colour in np.unique(grid):
        labels, _ = ndimage.label(grid == colour)
        sizes = np.bincount(labels.ravel())[1:]
        in_big[colour] += sizes[sizes > 200].sum()
        total[colour] += sizes.sum()
    self.background = np.flatnonzero((total > 0) & (in_big > 0.5 * np.maximum(total, 1)))
    boxes, moved, present, steps = {}, {}, {}, {}
    pairs = [index for index in rng.choice(count - 1, min(samples, count - 1), replace=False) if pieces[index] == pieces[index + 1]]
    for index in pairs:
      before, after = {}, {}
      for kind, row, column, mask in self.objects(frames[index]):
        before.setdefault(kind, []).append((row, column))
        boxes.setdefault((row, column) + mask.shape, set()).add((int(levels[index]), kind))
        self.places.setdefault(mask.shape, set()).add((row, column))
      for kind, row, column, _ in self.objects(frames[index + 1]):
        after.setdefault(kind, []).append((row, column))
      for kind, spots in before.items():
        if len(spots) == 1 and len(after.get(kind, [])) == 1:  # one object of the type in both frames: did it move?
          present[kind] = present.get(kind, 0) + 1
          (r0, c0), (r1, c1) = spots[0], after[kind][0]
          if (r0, c0) != (r1, c1):
            moved[kind] = moved.get(kind, 0) + 1
            steps.setdefault(kind, []).extend(value for value in (abs(r1 - r0), abs(c1 - c0)) if value)
    shares = {kind: moved.get(kind, 0) / present[kind] for kind in present if present[kind] >= 10}
    played = len({int(levels[index]) for index in pairs})
    if self.player_free:  # every type that moves often is mobile; none is singled out; the fixed boxes: held by an immobile object in half the levels
      self.mobile = {kind for kind, share in shares.items() if share >= 0.3}
      self.mobile_colours = {int(value) - 1 for kind in self.mobile for value in kind[2:] if value > 0}  # a type's bytes: height, width, then 1 + colour per pixel (0 = not the object's)
      self.reach = max((int(np.bincount(steps[kind]).argmax()) for kind in self.mobile if steps.get(kind)), default=0)
      held = {box: {level for level, kind in seen if kind not in self.mobile} for box, seen in boxes.items()}
      self.fixed = [box for box, seen in held.items() if len(seen) >= max(2, 0.5 * played)]
      self.ready = True
      return
    if not shares or max(shares.values()) < 0.3:
      return
    self.player = max(shares, key=shares.get)
    self.step = int(np.bincount(steps[self.player]).argmax())
    held = {box: {level for level, kind in seen if kind != self.player} for box, seen in boxes.items()}  # levels in which something other than the player stood there
    self.fixed = [box for box, seen in held.items() if len(seen) >= max(2, 0.5 * played)]
    self.ready = True

  def shuffle(self, grid, rng, count: int = 2, tries: int = 60):
    """
    GETS:    a frame [4096] uint8; rng; count -- most objects to move; tries -- places tried per object.
    DOES:    for up to `count` movable objects (not the player, not on a fixed box; in random order): erase it (its pixels get the floor colour around it) and paste it at a free
             place on the movement grid (its original place + multiples of the step): every pixel there floor, no other object there, and
             more than one step away from the player's box.
    RETURNS: the new frame [4096] uint8, or None if no object could be moved.
    """
    if not self.ready:
      return None
    grid = np.asarray(grid, np.uint8).reshape(64, 64).copy()
    found = self.objects(grid)
    players = [(row, column, mask.shape) for kind, row, column, mask in found if kind == self.player]
    if len(players) != 1:
      return None
    (pr, pc, (ph, pw)), step = players[0], self.step
    occupied = np.zeros((64, 64), bool)
    for _, row, column, mask in found:
      occupied[row:row + mask.shape[0], column:column + mask.shape[1]] |= mask
    overlaps_fixed = lambda row, column, mask: any(row < r + h and r < row + mask.shape[0] and column < c + w and c < column + mask.shape[1] for r, c, h, w in self.fixed)
    candidates = [item for item in found if item[0] != self.player and not overlaps_fixed(item[1], item[2], item[3])]
    moved = 0
    for kind, row, column, mask in [candidates[i] for i in rng.permutation(len(candidates))][:count]:
      height, width = mask.shape
      full = np.zeros((64, 64), bool)
      full[row:row + height, column:column + width] = mask
      ring = ndimage.binary_dilation(full) & ~full  # the pixels around the object: its floor colour
      floor = int(np.bincount(grid[ring], minlength=16).argmax())
      pattern = grid[row:row + height, column:column + width].copy()
      rows = [row + step * k for k in range(-(row // step), (64 - height - row) // step + 1)]  # grid places inside the frame
      columns = [column + step * k for k in range(-(column // step), (64 - width - column) // step + 1)]
      for _ in range(tries):
        r, c = rows[int(rng.integers(len(rows)))], columns[int(rng.integers(len(columns)))]
        if (r, c) == (row, column):
          continue
        if not (grid[r:r + height, c:c + width][mask] == floor).all() or occupied[r:r + height, c:c + width].any():
          continue
        if r < pr + ph + step and pr < r + height + step and c < pc + pw + step and pc < c + width + step:  # within one step of the player
          continue
        grid[row:row + height, column:column + width][mask] = floor
        occupied[row:row + height, column:column + width][mask] = False
        grid[r:r + height, c:c + width][mask] = pattern[mask]
        occupied[r:r + height, c:c + width][mask] = True
        moved += 1
        break
    return grid.reshape(-1) if moved else None

  def shuffle_window(self, grids, rng, count: int = 2, tries: int = 60):
    """
    GETS:    a training window's frames [T, 4096] uint8 (consecutive moves of one piece); rng; count -- most objects to move; tries -- places
             tried per object.
    DOES:    the world model's shuffle (arm 7's shuffled windows, from the agent's own objects): an object may move if it is not the player, not
             on a fixed box, shows exactly the same pixels at the same place in every frame of the window and is never within one step of the
             player (so nothing in the window touches it). Up to `count` of them (in random order) move to the same new place in every frame:
             a place on the movement grid whose pixels are floor (the object's ring colour) in every frame, at least one pixel away from other
             objects, not on a fixed box and more than one step from the player in every frame; the old place gets the floor colour. The moves stay valid moves of the
             same level mechanics, in a layout the agent never played.
             player_free: no player and no movement grid. An object may move if it is of no mobile type, static in the window and more than the
             reach away from every mobile object (in every frame) and from every pixel that changes anywhere in the window (whatever acts there:
             an avatar, a click, a mover); new places only where objects of its size were seen in the data (a grid where the game has one, without
             assuming one), under the same conditions.
    RETURNS: the new frames [T, 4096] uint8, or None if no object could be moved (or the player is not exactly once in every frame).
    """
    if not self.ready:
      return None
    grids = np.asarray(grids, np.uint8).reshape(-1, 64, 64).copy()
    if self.player_free:  # the actors: every mobile object in every frame and every pixel that changes in the window, kept the reach apart
      margin = max(self.reach, 1)
      active = np.zeros((64, 64), bool)
      for before, after in zip(grids[:-1], grids[1:]):
        active |= before != after
      for grid in grids:
        for kind, row, column, mask in self.objects(grid):
          if kind in self.mobile:
            active[row:row + mask.shape[0], column:column + mask.shape[1]] |= mask
      active = ndimage.binary_dilation(active, iterations=margin)
      step = 0
      near_player = lambda row, column, height, width: active[row:row + height, column:column + width].any()
    else:
      players = []
      for grid in grids:
        found = [(row, column, mask.shape) for kind, row, column, mask in self.objects(grid) if kind == self.player]
        if len(found) != 1:
          return None
        players.append(found[0])
      step = self.step
      near_player = lambda row, column, height, width: any(row < pr + ph + step and pr < row + height + step and column < pc + pw + step and pc < column + width + step
                                                          for pr, pc, (ph, pw) in players)
    on_fixed = lambda row, column, height, width: any(row < r + h and r < row + height and column < c + w and c < column + width for r, c, h, w in self.fixed)
    occupied = np.zeros((64, 64), bool)
    for grid in grids:
      for _, row, column, mask in self.objects(grid):
        occupied[row:row + mask.shape[0], column:column + mask.shape[1]] |= mask
    candidates = []
    for kind, row, column, mask in self.objects(grids[0]):
      height, width = mask.shape
      if kind == self.player or kind in self.mobile or on_fixed(row, column, height, width) or near_player(row, column, height, width):
        continue
      pattern = grids[0, row:row + height, column:column + width]
      if all((grid[row:row + height, column:column + width][mask] == pattern[mask]).all() for grid in grids[1:]):  # the same pixels in every frame: static
        candidates.append((row, column, mask))
    moved = 0
    for row, column, mask in [candidates[i] for i in rng.permutation(len(candidates))][:count]:
      height, width = mask.shape
      full = np.zeros((64, 64), bool)
      full[row:row + height, column:column + width] = mask
      ring = ndimage.binary_dilation(full) & ~full
      floor = int(np.bincount(grids[0][ring], minlength=16).argmax())
      pattern = grids[0, row:row + height, column:column + width].copy()
      if self.player_free:  # places where objects of this size were seen
        seen = sorted(self.places.get((height, width), set()))
        if not seen:
          continue
      else:
        rows = [row + step * k for k in range(-(row // step), (64 - height - row) // step + 1)]
        columns = [column + step * k for k in range(-(column // step), (64 - width - column) // step + 1)]
      for _ in range(tries):
        r, c = seen[int(rng.integers(len(seen)))] if self.player_free else (rows[int(rng.integers(len(rows)))], columns[int(rng.integers(len(columns)))])
        if (r, c) == (row, column) or on_fixed(r, c, height, width) or near_player(r, c, height, width) or occupied[max(r - 1, 0):r + height + 1, max(c - 1, 0):c + width + 1].any():
          continue  # one pixel of clearance: touching another object would merge the two into one
        if not all((grid[r:r + height, c:c + width][mask] == floor).all() for grid in grids):
          continue
        for grid in grids:
          grid[row:row + height, column:column + width][mask] = floor
          grid[r:r + height, c:c + width][mask] = pattern[mask]
        occupied[row:row + height, column:column + width][mask] = False
        occupied[r:r + height, c:c + width][mask] = True
        moved += 1
        break
    return grids.reshape(len(grids), -1) if moved else None
