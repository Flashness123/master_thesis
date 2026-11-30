"""
The self-playing agent's replay buffer (training/self_play.py): everything it played itself, the only data its world model and value
function learn from. Dreamer-like: the agent plays in the (local) game, every move it makes lands here, the learner trains on windows
drawn from here.

Stored as pieces of continuous play: an exploration attempt is a piece; it starts with up to `window - 1` frames of the replayed prefix
that brought the agent back to its starting state (replayed moves are real moves too, and a window needs its history), followed by the
moves it explored. A training window is `window` frames in a row of one piece that contain at least one newly explored move (windows
inside the replayed context would repeat what is stored already).

Priorities (prioritised experience replay, Schaul et al. 2016), per window: a mix of
  surprise    how badly the world model predicts it (Curious Replay, Kauvar et al. 2023; PMER 2026), set by the learner
  td          the value function's TD error there (PER; PLR, Jiang et al. 2021), set by the learner
  staleness   how long ago it was last drawn (PLR's staleness term), so nothing is forgotten
  events      a fixed share of the drawing goes uniformly to windows that contain an event (a frame flagged by the caller: something the actions
              control changed besides the player's place -- a key look, a refill, a goal, a restart; training/self_play.py), so the rare moves the
              world model must learn are replayed often from the start (as the change sampler of the offline training)
plus a uniform floor. A window nobody has scored yet counts as the highest score seen so far (PER: new data is drawn soon). Importance
weights (N p)^-beta / max correct the bias of the drawing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FIELDS = ("grids", "actions", "piece", "new", "game_over", "completed", "level", "event")  # per frame


class PrioritisedReplay:
  """
  GETS (constructor): window -- frames per training window (8: up to 3 real frames + 5 predicted, training/lewm.py);
           alpha -- priority exponent; floor -- share of the drawing that is uniform; stale -- share drawn by staleness;
           surprise_weight, td_weight -- how the two scores mix into one; event_share -- share drawn uniformly from windows with an event.
  DOES:    add_piece() appends a piece of play; sample() draws window starts by priority and returns importance weights;
           windows() gathers the frames of drawn windows; update() stores the learner's scores; save() / load() keep it on disk.
  RETURNS: (object) .size -- frames stored; .valid -- per frame whether a window may start there.
  """

  def __init__(self, window: int = 8, alpha: float = 0.6, floor: float = 0.1, stale: float = 0.1, surprise_weight: float = 1.0, td_weight: float = 1.0, event_share: float = 0.0):
    self.window, self.alpha, self.floor, self.stale, self.event_share = window, alpha, floor, stale, event_share
    self.surprise_weight, self.td_weight = surprise_weight, td_weight
    self.size, self.pieces, self.draws = 0, 0, 0
    self.data = {"grids": np.zeros((0, 4096), np.uint8), "actions": np.zeros(0, np.int16), "piece": np.zeros(0, np.int32), "new": np.zeros(0, bool),
                 "game_over": np.zeros(0, bool), "completed": np.zeros(0, bool), "level": np.zeros(0, np.int16), "event": np.zeros(0, bool)}
    self._valid = np.zeros(0, bool)  # a window may start here (arrays have spare capacity beyond size: they grow by doubling)
    self._surprise = np.zeros(0, np.float32)  # nan = never scored
    self._td = np.zeros(0, np.float32)
    self._last_drawn = np.zeros(0, np.int64)  # draw count when last drawn (or added)

  valid = property(lambda self: self._valid[:self.size])
  surprise = property(lambda self: self._surprise[:self.size])
  td = property(lambda self: self._td[:self.size])
  last_drawn = property(lambda self: self._last_drawn[:self.size])

  def add_piece(self, grids, actions, new, game_over, completed, level: int, event=None):
    """
    GETS:    grids [T, 4096] uint8 -- the piece's frames; actions [T] -- the action taken in each frame (-1 in the last one);
             new [T] bool -- frame t was reached by a newly explored move (False for the replayed context and the start frame);
             game_over [T], completed [T] bool -- frame t is a game-over frame / follows a completed level; level -- the level played;
             event [T] bool -- the move into frame t was an event (None: none).
    DOES:    appends the frames; every window that lies inside the piece and contains a new move becomes drawable, unscored.
    """
    count = len(grids)
    if count == 0:
      return
    piece = {"grids": np.asarray(grids, np.uint8).reshape(count, 4096), "actions": np.asarray(actions, np.int16), "piece": np.full(count, self.pieces, np.int32),
             "new": np.asarray(new, bool), "game_over": np.asarray(game_over, bool), "completed": np.asarray(completed, bool), "level": np.full(count, level, np.int16),
             "event": np.zeros(count, bool) if event is None else np.asarray(event, bool)}
    valid = np.zeros(count, bool)
    for start in range(count - self.window + 1):
      valid[start] = piece["new"][start + 1:start + self.window].any()
    end = self.size + count
    if end > len(self._valid):  # grow every array to twice what is needed (appending in place stays linear)
      capacity = max(2 * end, 4096)
      grow = lambda array: np.concatenate([array, np.zeros((capacity - len(array),) + array.shape[1:], array.dtype)])
      self.data = {name: grow(array) for name, array in self.data.items()}
      self._valid, self._surprise, self._td, self._last_drawn = grow(self._valid), grow(self._surprise), grow(self._td), grow(self._last_drawn)
    for name in FIELDS:
      self.data[name][self.size:end] = piece[name]
    self._valid[self.size:end] = valid
    self._surprise[self.size:end] = np.nan
    self._td[self.size:end] = np.nan
    self._last_drawn[self.size:end] = self.draws
    self.size, self.pieces = end, self.pieces + 1

  def probabilities(self):
    """the drawing probability of every frame as a window start [size] (0 where no window starts)"""
    starts = np.flatnonzero(self.valid)
    p = np.zeros(self.size)
    if len(starts) == 0:
      return p
    scores = []
    for values, weight in ((self.surprise[starts], self.surprise_weight), (self.td[starts], self.td_weight)):
      if weight > 0 and np.isfinite(values).any():  # a score nobody sets yet (td before the values train) is left out: as a constant it only flattened the other
        scores.append(weight * np.where(np.isnan(values), np.nanmax(values), values))
    score = np.maximum(sum(scores), 1e-6) ** self.alpha if scores else np.ones(len(starts))
    age = (self.draws - self.last_drawn[starts] + 1).astype(np.float64)
    events = np.concatenate([[0], np.cumsum(self.data["event"][:self.size])])
    has_event = (events[np.minimum(starts + self.window, self.size)] - events[starts + 1]) > 0  # an event among the window's frames 1 .. window - 1
    share = self.event_share if has_event.any() else 0.0
    p[starts] = (1 - self.floor - self.stale - share) * score / score.sum() + self.stale * age / age.sum() + self.floor / len(starts) + share * has_event / max(has_event.sum(), 1)
    return p

  def sample(self, batch: int, rng, beta: float = 0.4):
    """
    GETS:    batch -- windows to draw; rng -- np.random.Generator; beta -- importance-weight exponent (0 = none, 1 = full correction).
    RETURNS: (starts [batch] -- the frames the windows start at, weights [batch] -- importance weights, largest 1).
    """
    p = self.probabilities()
    starts = rng.choice(self.size, size=batch, p=p / p.sum())
    weights = (len(np.flatnonzero(self.valid)) * p[starts]) ** -beta
    self.draws += 1
    self._last_drawn[starts] = self.draws
    return starts, weights / weights.max()

  def terminal_starts(self, count: int, rng):
    """GETS: count; rng. RETURNS: up to `count` window starts [n] whose window ends in a frame after a completed level or a game over (half each
    when both exist), for the value function's event net: the rare moves it must learn."""
    if count <= 0 or self.size == 0:
      return np.zeros(0, np.int64)
    chosen = []
    kinds = [self.data[name][:self.size] for name in ("completed", "game_over")]
    for flags, share in zip(kinds, (count - count // 2, count // 2) if all(flags.any() for flags in kinds) else (count, count)):
      ends = np.flatnonzero(flags)
      starts = ends - (self.window - 1)
      keep = starts >= 0
      starts, ends = starts[keep], ends[keep]
      starts = starts[self.data["piece"][starts] == self.data["piece"][ends]]  # the whole window inside the piece
      if len(starts) and share:
        chosen.append(rng.choice(starts, size=share))
      if not all(flags.any() for flags in kinds) and chosen:
        break
    return np.concatenate(chosen) if chosen else np.zeros(0, np.int64)

  def windows(self, starts):
    """GETS: window starts [B]. RETURNS: {field: [B, window, ...]} the windows' frames (grids [B, window, 4096] uint8, actions, flags)."""
    index = np.asarray(starts)[:, None] + np.arange(self.window)
    return {name: self.data[name][index] for name in FIELDS}

  def update(self, starts, surprise=None, td=None):
    """GETS: window starts [B] and the learner's new scores there (world-model prediction error, value TD error), each optional."""
    if surprise is not None:
      self._surprise[starts] = np.asarray(surprise, np.float32)
    if td is not None:
      self._td[starts] = np.asarray(td, np.float32)

  def save(self, folder: Path):
    """writes everything into <folder>/replay.npz (compressed: ARC frames compress well)"""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "replay.npz", **{name: array[:self.size] for name, array in self.data.items()}, valid=self.valid, surprise=self.surprise,
                        td=self.td, last_drawn=self.last_drawn, meta=np.array([self.window, self.pieces, self.draws]))

  @classmethod
  def load(cls, folder: Path, **settings):
    """GETS: a folder written by save(), and the constructor's settings. RETURNS: the buffer as it was saved."""
    stored = np.load(Path(folder) / "replay.npz")
    buffer = cls(window=int(stored["meta"][0]), **settings)
    buffer.data = {name: stored[name] if name in stored else np.zeros(len(stored["valid"]), bool) for name in FIELDS}  # older buffers have no events
    buffer._valid, buffer._surprise, buffer._td, buffer._last_drawn = stored["valid"], stored["surprise"], stored["td"], stored["last_drawn"]
    buffer.size, buffer.pieces, buffer.draws = len(stored["valid"]), int(stored["meta"][1]), int(stored["meta"][2])  # (buffer.valid is sliced to size: not yet set)
    return buffer
