"""
The self-playing agent: it learns an ARC game from nothing but its own play (no solver, no human data, no goal frames).

Plan (self-play-agent branch): M0 Go-Explore without a model -> M1 Stage A world model trained Dreamer-like from the replay buffer
-> M2 exploring in imagination first -> M3 value function and planner without goal frames -> M4 the full loop with rediscovery.

The loop (M0): many local games play in parallel (one per process, environments/arc_archive.py run_attempt); each round the archive
(Go-Explore) chooses cells, every attempt returns to its cell (RESET + replay) and explores, the archive files what was reached, and every
frame lands in the prioritised replay buffer (training/replay_buffer.py). A level ends when it is completed (its solution is kept) or its move
budget is spent; with --progress the next level follows, as in the real game (the fixed boxes' clock evidence carries over).
  explorer "go"      Go-Explore: return to a chosen cell, explore from it (untried actions first; at least --explore-ratio x the replayed moves)
  explorer "random"  the baseline: from the level start, uniformly random moves until game over (or --random-moves)
On top, each switched on by a flag:
  --learn    M1  the world model (Stage A from scratch, Learner) trains from the buffer after every round; windows drawn by surprise
  --imagine  M2  from chosen cells the model imagines every plan (Imagination: novelty + ensemble uncertainty); only the best are played
  --values   M3  event and value nets (Values: Bellman backup through the model, ARC rewards only); exploit attempts by the value planner
                 without goal frames; values steer imagination and cell selection once a level was completed
  --shuffle  M4  objects found in the agent's own frames (environments/arc_objects.py, rediscovered every --discover-every rounds); values
                 also train on shuffled layouts of them
Moves are counted as on the real API: every RESET, replayed and explored move. Choosing a level with the harness (reset_at_level) is
the only shortcut; on the real API the agent would be on that level after solving the ones before.

Outputs in $STABLEWM_HOME/selfplay/<game>/<run>/: progress.jsonl (per round: moves, new moves, cells, depth, solved), solutions.json,
clock_<level>.npy, archive_<level>.json (per cell its prefix length and counts), replay/replay.npz.

Usage: python -m master_thesis.training.self_play --game ls20 --levels 1 --progress --workers 16 --budget 200000
       python -m master_thesis.training.self_play --game ls20-syn1000 --levels 57,107 --explorer random --workers 16
       python -m master_thesis.training.self_play --game ls20-syn1000 --levels random:40 --learn --imagine --values --shuffle --workers 12
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from master_thesis.environments.arc_archive import Archive, frame_hash, init_worker, run_attempt
from master_thesis.paths import selfplay_dir, timestamp
from master_thesis.training.replay_buffer import PrioritisedReplay

HELD_OUT = lambda level: level <= 7 or level % 50 == 7  # never trained on: the real ls20 levels 1-7 (the final test) and syn1000_unseen (57, 107, ..., 1007)


def tolerant(action, *args, **kwargs):
  """runs a logging / saving action; a failing write (the cluster file system's I/O errors, a broken output pipe) is reported, not fatal:
  a long self-play run must not die because one log line or one save could not be written (26 Nov: both M1/M2 arms died that way)"""
  try:
    return action(*args, **kwargs)
  except (OSError, BrokenPipeError) as error:
    try:
      print(f"(write failed, run continues: {error})", flush=True)
    except (OSError, BrokenPipeError):
      pass


class Learner:
  """
  M1: the world model learns Dreamer-like from the agent's own replay buffer, while the agent keeps playing.

  GETS (constructor): device; folder -- where the model is saved (model_config.json, train_config.yaml, checkpoints/: loadable like any run,
           evaluation/lewm_analysis.py load_checkpoint); joint_gradient -- patch.joint_gradient (the grid loss also trains the encoder);
           warmup -- optimizer steps of linear learning-rate warm-up (then constant: the data keeps growing, no schedule end);
           ensemble -- extensions.patch_ensemble; grid_only -- G-scratch instead of Stage A: the grid-only predictor (64 grid tokens of
           layer 6, no latent in or out, the move alone, local 3 x 3 mixing; patch.grid_only) imagines the grid, the state latent and its
           losses stay as the encoder's teacher (and for the values).
  DOES:    composes configs/train/arc_lewm.yaml with the S+D+T recipe (rollout loss from 1-3 real frames, TC-SIGReg, Delta-JEPA) and
           extensions.patch_joint (Stage A trained from scratch: the patch predictor next to the latent predictor; with ensemble also
           extensions.patch_ensemble, the uncertainty M2 explores by), builds the model from
           scratch and trains it with training/lewm.py lewm_forward itself, so the losses are exactly those of every other run (this
           object stands in for the Lightning module: model, sigreg, training, global_step, and silent log calls). step() takes buffer
           windows (8 frames: 3 real + 5 predicted) and returns the losses and each window's prediction error (grid + latent from one
           real frame), the buffer's surprise priority. Importance weights are not applied (lewm_forward averages over the batch).
  RETURNS: (object) .model, .global_step; next_grid() imagines the grid one move ahead with whichever predictor the model has.
  """

  def __init__(self, device: str, folder, joint_gradient: bool = False, warmup: int = 1000, ensemble: bool = False, grid_only: bool = False):
    from pathlib import Path

    import hydra
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    from master_thesis.models.lewm import SIGReg
    from master_thesis.training.lewm import ArcActionEncoding, ArcGridToPixels

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[3] / "configs"), version_base=None):
      cfg = compose(config_name="train/arc_lewm", overrides=["extensions.one_step_loss=false", "extensions.rollout_loss=true", "extensions.tc_sigreg=true",
                                                             "extensions.delta_jepa=true", "extensions.patch_joint=true", f"patch.joint_gradient={str(joint_gradient).lower()}",
                                                             f"extensions.patch_ensemble={str(ensemble).lower()}",
                                                             "planning.every_steps=null", "run_name=selfplay"]
                    + (["patch.grid_only=true", "model.grid_predictor.global_token=false", "model.grid_predictor.condition_on_latent=false",
                        "model.grid_predictor.local_mixing=true", "model.grid_predictor.num_frames=1"] if grid_only else []))
    with open_dict(cfg):
      cfg.model.action_encoder.input_dim = 9  # ArcActionEncoding: 7-way one-hot + click x, y
      for part in ("fact_decoder", "factor_decoder", "factor_encoder", "factor_predictor", "grid_inverse", "patch_predictor" if grid_only else "grid_predictor") + (() if ensemble else ("patch_ensemble",)):  # as training/lewm.py main drops what a run does not train
        cfg.model.pop(part, None)
    self.cfg, self.device, self.warmup, self.grid_only = cfg, device, warmup, grid_only
    self.model = hydra.utils.instantiate(cfg.model).to(device).train()
    self.grid_module = self.model.grid_predictor if grid_only else self.model.patch_predictor  # what reads (stack, layer) and imagines the grid
    self.objects, self.shuffle_share, self.shuffle_rng = None, 0.0, np.random.default_rng(0)  # --wm-shuffle: environments/arc_objects.py FrameObjects (set by main), share of windows
    self.sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(device)
    self.training, self.global_step = True, 0
    self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    self.to_pixels, self.encode_action = ArcGridToPixels(cfg.img_size), ArcActionEncoding()
    self.folder = Path(folder)
    (self.folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, self.folder / "train_config.yaml")
    (self.folder / "model_config.json").write_text(json.dumps(OmegaConf.to_container(cfg.model, resolve=True), indent=2))

  def log_dict(self, *args, **kwargs):  # lewm_forward logs through Lightning; the self-play loop reports the returned losses itself
    pass

  def log(self, *args, **kwargs):
    pass

  def step(self, windows: dict):
    """
    GETS:    windows -- PrioritisedReplay.windows(): grids [B, 8, 4096] uint8, actions [B, 8] (-1 in a piece's last frame).
    DOES:    one AdamW step of lewm_forward's loss (bf16 autocast on a GPU, gradient clip as the training config); with shuffle_share a share
             of the windows is shuffled first (FrameObjects.shuffle_window: static objects out of the player's reach moved, the same in every
             frame), so the model sees the same mechanics in layouts the agent never played.
    RETURNS: ({loss name: value, "shuffled": share of windows shuffled}, per-window prediction error [B] numpy).
    """
    import torch

    from master_thesis.training.lewm import lewm_forward

    frames_np, shuffled = windows["grids"], 0
    if self.shuffle_share > 0 and self.objects is not None and self.objects.ready:
      frames_np = frames_np.copy()
      for window in range(len(frames_np)):
        if self.shuffle_rng.random() < self.shuffle_share:
          moved = self.objects.shuffle_window(frames_np[window], self.shuffle_rng)
          if moved is not None:
            frames_np[window], shuffled = moved, shuffled + 1
    grids = torch.as_tensor(frames_np, device=self.device)
    count, frames = grids.shape[:2]
    ids = torch.as_tensor(np.maximum(windows["actions"], 0), dtype=torch.float32)  # -1 (no action in the last frame) -> 0, ArcActionEncoding's boundary
    actions = self.encode_action(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(self.device)  # [B, 8, 9]
    batch = {"pixels": self.to_pixels(grids.reshape(-1, 4096)).reshape(count, frames, 3, self.cfg.img_size, self.cfg.img_size), "action": actions, "grid": grids}
    for group in self.optimizer.param_groups:
      group["lr"] = self.cfg.optimizer.lr * min(1.0, (self.global_step + 1) / self.warmup)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
      output = lewm_forward(self, batch, "fit", self.cfg)
    self.optimizer.zero_grad(set_to_none=True)
    output["loss"].backward()
    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.trainer.gradient_clip_val)
    self.optimizer.step()
    self.global_step += 1
    return {**{name: float(value.detach()) for name, value in output.items()}, "shuffled": shuffled / len(frames_np)}, self.window_errors.float().cpu().numpy()

  def errors(self, windows: dict):
    """GETS: windows (as step). RETURNS: per window the prediction error from one real frame (grid + latent, as the surprise) [B] numpy, without
    training (no gradient, the model's validation mode)."""
    import torch

    from master_thesis.training.lewm import lewm_forward

    grids = torch.as_tensor(windows["grids"], device=self.device)
    count, frames = grids.shape[:2]
    ids = torch.as_tensor(np.maximum(windows["actions"], 0), dtype=torch.float32)
    actions = self.encode_action(torch.stack([ids, -torch.ones_like(ids), -torch.ones_like(ids)], dim=-1)).to(self.device)
    batch = {"pixels": self.to_pixels(grids.reshape(-1, 4096)).reshape(count, frames, 3, self.cfg.img_size, self.cfg.img_size), "action": actions, "grid": grids}
    self.model.eval()
    self.training = False
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
      lewm_forward(self, batch, "validate", self.cfg)
    self.model.train()
    self.training = True
    return self.window_errors.float().cpu().numpy()

  def embed(self, grids):
    """grids [N, 4096] uint8 -> state latents [N, 192] and normalised patch grids [N, 64, 768] of the current model (call under no_grad)"""
    import torch

    output = self.model.encoder(self.to_pixels(torch.as_tensor(np.asarray(grids), device=self.device)).float(), interpolate_pos_encoding=True, output_hidden_states=True)
    return self.model.projector(output.last_hidden_state[:, 0]), self.grid_module.stack(output.hidden_states[self.grid_module.layer][:, 1:])

  def next_grid(self, grids, latents, actions):
    """GETS: normalised grids [N, 64, 768], the state latents there [N, 192], action latents [N, 192]. RETURNS: the grids one move ahead
    [N, 64, 768]: G-scratch's grid-only predictor from the grid and the move alone, Stage A's patch predictor along the state latent."""
    if self.grid_only:
      return self.model.rollout_grid(grids[:, None], None, actions[:, None], 1)[0][:, 0]
    return self.model.predict_grid(grids, latents, actions)

  def load(self, weights: str):
    """starts from a world model trained before by the agent itself (e.g. M1's weights.pt; parts it lacks, such as the ensemble, start fresh)"""
    import torch

    missing, unexpected = self.model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True), strict=False)
    if unexpected or any(not key.startswith("patch_ensemble.") for key in missing):
      raise ValueError(f"{weights} does not fit this world model: missing {missing[:5]}, unexpected {unexpected[:5]}")

  def save(self, name: str):
    """GETS: a file name, e.g. "weights_step5000.pt" (in checkpoints/) or "weights.pt" (in the run folder)."""
    import torch

    torch.save(self.model.state_dict(), self.folder / ("checkpoints" if name != "weights.pt" else "") / name)


class Values:
  """
  M3: what states are worth and what moves cause, learned from the agent's own play and its world model, without goal frames. Rewards are
  only the ARC API's: a completed level (+completion_reward) and game over (-1).

  GETS (constructor): learner -- the world model (values read its encoder and imagine with its predictors; they do not train it); gamma,
           gamma_i -- discounts of the extrinsic and intrinsic value; completion_reward; lr; tau -- target network update rate.
  DOES:    two ValueModels (models/lewm/value.py):
             event net  for a state and a move, the logits that the move completes the level / ends the game; trained on the buffer's real
                        transitions plus windows ending in a completion / game over (plain cross-entropy), its probabilities corrected for that
                        oversampling (event_probabilities)
             value net  V_e and V_i of a state; trained by a Bellman optimality backup through the world model (fitted value iteration;
                        ARC games are deterministic): for buffer states the model imagines all moves one step ahead, and
                          V_e(s) <- max_a [p_complete R - p_over + (1 - p_complete - p_over) gamma V_e'(s')]
                          V_i(s) <- max_a [uncertainty(s, a) / its running median + (1 - p_over) gamma_i V_i'(s')]
                        with V' a slowly following target network (tau) and the uncertainty the world model's ensemble disagreement (0
                        without one). Value spreads back from completed levels into states, also ones only ever imagined.
           step(windows) trains both on buffer windows and returns each window's TD error (the buffer's td priority); plan(grid) is the
           planner without goal frames: every plan of `horizon` moves imagined, scored by its predicted completions and game overs
           (discounted, while the game survives) plus the discounted end value, the best returned; values(latents, grids) gives V_e and
           V_i of encoded states. active: a completion has been seen in the buffer (until then values carry no extrinsic signal).
  RETURNS: (step) ({loss name: value}, td [B]); (plan) (moves, score); (values) [N, 2].
  """

  def __init__(self, learner, gamma: float = 0.97, gamma_i: float = 0.9, completion_reward: float = 1.0, lr: float = 3e-4, tau: float = 0.01):
    import copy

    import torch

    from master_thesis.models.lewm.value import ValueModel

    self.learner, self.gamma, self.gamma_i, self.reward, self.tau = learner, gamma, gamma_i, completion_reward, tau
    self.event_net, self.value_net = ValueModel().to(learner.device), ValueModel(outputs=4).to(learner.device)  # value net: two estimates of V_e and of V_i (TD3's
    # clipped double estimate: the backup takes their minimum, against the maximisation's optimism that drove M4's V_e to +0.8 without completions)
    self.target_net = copy.deepcopy(self.value_net).requires_grad_(False)
    self.optimizer = torch.optim.AdamW(list(self.event_net.parameters()) + list(self.value_net.parameters()), lr=lr, weight_decay=1e-4)
    self.rates = None  # the true share of completions / game overs among the moves: set by main from the whole buffer's counts (batches are too small and biased)
    self.train_rates = None  # the same among all transitions the event net trains on (with the terminal windows: far more completions and game overs)
    self.scale = None  # running median of the ensemble disagreement
    self.steps, self.active = 0, False
    self.objects, self.shuffle_count, self.rng, self.shuffled = None, 16, np.random.default_rng(0), 0  # M4: environments/arc_objects.py FrameObjects (set by main), shuffled states per step

  def actions(self, ids):
    """action ids (1-7) -> the world model's action latents (LeWM's 9 numbers per move)"""
    import torch
    import torch.nn.functional as F

    ids = torch.as_tensor(ids, device=self.learner.device).long()
    encoded = self.learner.model.action_encoder(F.pad(F.one_hot(ids.reshape(-1, 1) - 1, 7).float(), (0, 2)))  # the encoder wants a time axis: [N, 1, 9]
    return encoded.reshape(*ids.shape, encoded.shape[-1])

  def values(self, latents, grids):
    """GETS: state latents [N, 192], normalised grids [N, 64, 768]. RETURNS: [N, 2]: V_e (the smaller of its two estimates) and V_i (their mean)."""
    import torch

    out = self.value_net(grids.float(), latents.float()).float()
    return torch.stack([torch.minimum(out[:, 0], out[:, 1]), (out[:, 2] + out[:, 3]) / 2], dim=1)

  def event_probabilities(self, logits):
    """GETS: the event net's logits [..., 2]. RETURNS: the probabilities that a move completes the level / ends the game [..., 2], corrected for
    the terminal windows' oversampling (prior shift, Saerens et al. 2002: logit - log(training odds / true odds)): the backup needs them as they
    are, not inflated."""
    import torch

    if self.rates is None or self.train_rates is None:
      return torch.sigmoid(logits)
    odds = lambda rates: rates.float().clamp(1e-6, 1 - 1e-6) / (1 - rates.float().clamp(1e-6, 1 - 1e-6))
    return torch.sigmoid(logits.float() - torch.log(odds(self.train_rates) / odds(self.rates)).to(logits.device))

  def step(self, windows: dict, available, prioritised: int | None = None):
    import torch
    import torch.nn.functional as F

    model, device = self.learner.model, self.learner.device
    count, frames = windows["grids"].shape[:2]
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
      latents, grids = self.learner.embed(windows["grids"].reshape(-1, 4096))
      latents, grids = latents.float().view(count, frames, -1), grids.float().view(count, frames, *grids.shape[1:])
    completed = torch.as_tensor(windows["completed"], device=device)
    over = torch.as_tensor(windows["game_over"], device=device)
    taken = torch.as_tensor(windows["actions"], device=device).long()
    # 1. events on real transitions t -> t+1: plain cross-entropy on all windows (the terminal windows after the first `prioritised` balance the rare
    # classes); the true rates come from the prioritised windows alone and correct the probabilities where they are used (event_probabilities)
    moved = taken[:, :-1] >= 1  # [B, T-1]
    all_labels = torch.stack([completed[:, 1:], over[:, 1:]], dim=-1).float()  # [B, T-1, 2]
    labels = all_labels[moved]  # [M, 2]
    true_labels = all_labels[:prioritised][moved[:prioritised]] if prioritised is not None else labels
    self.active = self.active or bool(completed.any())
    event_loss = torch.zeros((), device=device)  # stays 0 for windows without a move (cannot happen inside pieces; an empty mean would be NaN)
    if len(labels):
      self.train_rates = labels.mean(dim=0) if self.train_rates is None else 0.99 * self.train_rates + 0.01 * labels.mean(dim=0)
      if self.rates is None and len(true_labels):  # main sets the true rates from the buffer; this is the fallback
        self.rates = true_labels.mean(dim=0)
      with torch.no_grad():
        move_latents = self.actions(taken[:, :-1][moved])
      logits = self.event_net(grids[:, :-1][moved], latents[:, :-1][moved], move_latents)
      event_loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
    # 2. values by a one-step optimality backup through the world model, on every non-terminal frame of the windows (M4: and on shuffled versions
    # of some of them: the same objects elsewhere, so a value cannot be recalled from a level's layout, only read from what lies where)
    states = ~(completed | over)  # [B, T]
    state_latents, state_grids = latents[states], grids[states]
    real_states = len(state_latents)
    if self.objects is not None and self.objects.ready:
      picked = torch.nonzero(states).cpu().numpy()
      picked = picked[self.rng.permutation(len(picked))[:self.shuffle_count]]
      moved = [frame for frame in (self.objects.shuffle(windows["grids"][b, t], self.rng) for b, t in picked) if frame is not None]
      self.shuffled = len(moved)
      if moved:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
          shuffled_latents, shuffled_grids = self.learner.embed(np.stack(moved))
        state_latents, state_grids = torch.cat([state_latents, shuffled_latents.float()]), torch.cat([state_grids, shuffled_grids.float()])
    # hindsight: a window with a completed level gives its states before the completing move their actual return gamma^k R (k moves to go, no game
    # over on the way): real value targets where the backup alone spreads value slowly from the rare completions
    returns = np.full((count, frames), np.nan, np.float32)
    for window, step in zip(*np.nonzero(windows["completed"][:, 1:])):
      for t in range(step, -1, -1):  # the move from frame step to step + 1 completed the level
        if windows["game_over"][window, t] or (t < step and windows["completed"][window, t + 1]):
          break
        returns[window, t] = self.reward * self.gamma ** (step - t)
    returns = torch.as_tensor(returns, device=device)[states]  # [real states], nan where none
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
      q_e, q_i, disagreements = [], [], []
      for action in available:
        move = self.actions([action] * len(state_latents))
        p = self.event_probabilities(self.event_net(state_grids, state_latents, move).float())
        next_latents = model.predict_rollout(state_latents[:, None], move[:, None], self.learner.cfg.wm.history_size)[:, 0]
        next_grids = self.learner.next_grid(state_grids, state_latents, move)
        out = self.target_net(next_grids.float(), next_latents.float()).float()
        target = torch.stack([torch.minimum(out[:, 0], out[:, 1]), torch.minimum(out[:, 2], out[:, 3])], dim=1)  # the smaller estimate
        unsure = model.patch_ensemble(state_grids, state_latents, move).float().var(dim=0).mean(dim=(1, 2)) if getattr(model, "patch_ensemble", None) is not None else torch.zeros_like(p[:, 0])
        disagreements.append(unsure)
        survive = (1 - p[:, 0] - p[:, 1]).clamp(min=0)
        q_e.append(p[:, 0] * self.reward - p[:, 1] + survive * self.gamma * target[:, 0])
        q_i.append((1 - p[:, 1]) * self.gamma_i * target[:, 1])  # the intrinsic reward (uncertainty / its running median) is added below
      median = torch.cat(disagreements).median().clamp(min=1e-8)
      self.scale = median if self.scale is None else 0.99 * self.scale + 0.01 * median
      target_e = torch.stack(q_e).max(dim=0).values.clamp(-1.0, self.reward)  # no state is worth more than a completion or less than a game over
      target_i = (torch.stack(disagreements) / self.scale + torch.stack(q_i)).max(dim=0).values
    model.train()
    out = self.value_net(state_grids, state_latents).float()  # [states, 4]
    value_loss = sum(F.mse_loss(out[:, i], target_e) for i in (0, 1)) + sum(F.mse_loss(out[:, i], target_i) for i in (2, 3))
    known = torch.zeros(len(out), dtype=torch.bool, device=device)
    known[:real_states] = ~torch.isnan(returns)
    if known.any():  # hindsight returns (real states only)
      value_loss = value_loss + sum(F.mse_loss(out[known, i], returns[~torch.isnan(returns)]) for i in (0, 1))
    predicted = torch.stack([torch.minimum(out[:, 0], out[:, 1]), (out[:, 2] + out[:, 3]) / 2], dim=1)
    self.optimizer.zero_grad(set_to_none=True)
    (event_loss + value_loss).backward()
    torch.nn.utils.clip_grad_norm_(list(self.event_net.parameters()) + list(self.value_net.parameters()), 1.0)
    self.optimizer.step()
    with torch.no_grad():
      for target_parameter, parameter in zip(self.target_net.parameters(), self.value_net.parameters()):
        target_parameter.lerp_(parameter, self.tau)
    self.steps += 1
    errors = torch.zeros(count, frames, device=device)
    errors[states] = (predicted[:real_states, 0] - target_e[:real_states]).abs().detach()  # the buffer's td priority: real states only
    td = (errors.sum(dim=1) / states.sum(dim=1).clamp(min=1)).cpu().numpy()  # per window its mean TD error
    return {"event_loss": float(event_loss.detach()), "value_loss": float(value_loss.detach()), "v_e": float(predicted[:, 0].mean().detach()), "hindsight": int(known.sum()),
            "v_i": float(predicted[:, 1].mean().detach()), "completion_rate": float(self.rates[0]) if self.rates is not None else 0.0, "shuffled": self.shuffled}, td

  def plan(self, grid, available, horizon: int = 5):
    import itertools

    import torch

    model, device = self.learner.model, self.learner.device
    model.eval()
    sequences = torch.tensor(list(itertools.product(available, repeat=horizon)), device=device)  # [S, H]
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
      moves = self.actions(sequences)  # [S, H, 192]
      latent, current = self.learner.embed(np.asarray(grid)[None])
      count = len(sequences)
      imagined = model.predict_rollout(latent[:, None].expand(count, 1, -1), moves, self.learner.cfg.wm.history_size)  # [S, H, 192]
      states = torch.cat([latent[:, None].expand(count, 1, -1), imagined[:, :-1]], dim=1)
      current = current.expand(count, -1, -1)
      score, survive = torch.zeros(count, device=device), torch.ones(count, device=device)
      for step in range(horizon):
        p = self.event_probabilities(self.event_net(current.float(), states[:, step].float(), moves[:, step].float()).float())
        score = score + survive * self.gamma ** step * (p[:, 0] * self.reward - p[:, 1])
        survive = survive * (1 - p[:, 0] - p[:, 1]).clamp(min=0)
        current = self.learner.next_grid(current, states[:, step], moves[:, step])
      score = score + survive * self.gamma ** horizon * self.values(imagined[:, -1], current)[:, 0]
    model.train()
    best = int(torch.argmax(score))
    return [int(a) for a in sequences[best].tolist()], float(score[best])

  def save(self, folder):
    import torch

    torch.save({"event_net": self.event_net.state_dict(), "value_net": self.value_net.state_dict()}, folder / "values.pt")

  def load(self, path):
    """starts from values the agent learned before (a values.pt written by save); the target network starts as the value net"""
    import torch

    stored = torch.load(path, map_location=self.learner.device, weights_only=True)
    self.event_net.load_state_dict(stored["event_net"])
    self.value_net.load_state_dict(stored["value_net"])
    self.target_net.load_state_dict(stored["value_net"])
    self.active = True  # they were learned from completions


class Imagination:
  """
  M2: explore in imagination first and play for real only what is worth it (MAX, Shyam et al. 2019: plan to observe novel events inside
  the model; PEG, Hu et al. 2023 / CE2, Duan et al. 2024: simulate Go-Explore in the world model to choose where to explore).

  GETS (constructor): learner -- the world model being trained (its model, device, pixel transform); horizon -- moves per imagined plan
           (5: all 4^5 = 1,024 plans, as the planner); kappa -- weight of uncertainty against novelty; projection -- numbers kept per
           grid token for novelty (a fixed random projection of its 768); seed.
  DOES:    refresh(archive) encodes every cell's representative frame: where the archive has been, in the model's eyes (state latent and
           projected grid). propose(archive, keys, per_cell, threshold) imagines every plan from each chosen cell with the current model
           (latents by the latent predictor, grids by the patch predictor along them, as the planner's distance "patch") and scores
           every imagined step:
             novelty      squared distance to the nearest archived cell, latent and grid each in units of one imagined move (as the
                          planner's distances): ~0 for a state the archive holds, ~1 one move beyond it
             uncertainty  the ensemble's disagreement on that move (variance of its members' next grids), divided by its running median
           step score = novelty + kappa x uncertainty, a plan's score is its best step. Per cell it keeps the best plans whose best
           imagined states differ (at least half a move apart), or none when even the best plan scores below the skip_share quantile of the
           previous round's best scores (relative, as the scores' scale drifts with the model): nothing new expected there, so no real moves
           are spent.
  RETURNS: (propose) ({key: [plans]}, {"cells", "skipped", "best": mean best score}).
  """

  def __init__(self, learner, horizon: int = 5, kappa: float = 1.0, projection: int = 16, seed: int = 0):
    import torch

    self.learner, self.horizon, self.kappa = learner, horizon, kappa
    self.projection = (torch.randn(768, projection, generator=torch.Generator().manual_seed(seed)) / projection ** 0.5).to(learner.device)
    self.scale = None  # running median of the ensemble disagreement
    self.keys, self.latents, self.grids = [], None, None
    self.values, self.value_weight, self.intrinsic_weight, self.cell_values = None, 1.0, 0.1, {}  # M3: set by main (Values), weights of V_e and V_i in the score
    self.last_best = []  # the previous round's best plan score per cell: its quantile is this round's skipping threshold

  def refresh(self, archive):
    import torch

    self.learner.model.eval()
    self.keys, latents, grids, worth = list(archive.cells), [], [], []
    valued = self.values is not None and self.values.active  # M3: also each cell's extrinsic value (the archive prefers valuable cells), from the same encoding
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.learner.device.startswith("cuda")):
      for start in range(0, len(self.keys), 256):
        z, g = self.learner.embed(np.stack([archive.cells[key].grid for key in self.keys[start:start + 256]]))
        latents.append(z.float())
        grids.append((g.float() @ self.projection).flatten(1))
        if valued:
          worth.append(self.values.values(z, g)[:, 0])
    self.latents, self.grids = torch.cat(latents), torch.cat(grids)
    if valued:
      self.cell_values = dict(zip(self.keys, torch.cat(worth).cpu().numpy().tolist()))
    self.learner.model.train()

  def propose(self, archive, keys, per_cell: int, skip_share: float):
    import itertools

    import torch
    import torch.nn.functional as F

    model, device = self.learner.model, self.learner.device
    model.eval()
    sequences = torch.tensor(list(itertools.product(archive.actions, repeat=self.horizon)), device=device)  # [S, H] action ids
    proposals, stats, best_scores, disagreements = {}, {"cells": 0, "skipped": 0}, [], []
    threshold = float(np.quantile(self.last_best, skip_share)) if self.last_best and skip_share > 0 else -np.inf  # cells scoring below the previous round's quantile cost no real moves
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
      actions = model.action_encoder(F.pad(F.one_hot(sequences - 1, 7).float(), (0, 2)))  # [S, H, 192], as LeWM's 9 numbers per move
      for key in dict.fromkeys(keys):
        z0, g0 = self.learner.embed(archive.cells[key].grid[None])
        count = len(sequences)
        imagined = model.predict_rollout(z0[:, None].expand(count, 1, -1), actions, self.learner.cfg.wm.history_size).float()  # [S, H, 192]
        states = torch.cat([z0.float()[:, None].expand(count, 1, -1), imagined[:, :-1]], dim=1)
        current, steps, uncertainty, worth = g0.expand(count, -1, -1), [], [], []
        for step in range(self.horizon):
          if getattr(model, "patch_ensemble", None) is not None:
            uncertainty.append(model.patch_ensemble(current, states[:, step], actions[:, step]).float().var(dim=0).mean(dim=(1, 2)))  # [S]
          current = self.learner.next_grid(current, states[:, step], actions[:, step])
          steps.append((current.float() @ self.projection).flatten(1))
          if self.values is not None:  # M3: V_e (once a completion was seen) and V_i of the imagined state
            v = self.values.values(imagined[:, step], current)
            worth.append(self.value_weight * v[:, 0] * float(self.values.active) + self.intrinsic_weight * v[:, 1])
        grids = torch.stack(steps, dim=1)  # [S, H, 64 x projection]
        path_z, path_g = torch.cat([z0.float()[:, None].expand(count, 1, -1), imagined], 1), torch.cat([((g0.float() @ self.projection).flatten(1))[:, None].expand(count, 1, -1), grids], 1)
        one_move = []
        for path in (path_z, path_g):  # the squared distance of one imagined move (blocked moves left out), as the planner normalises
          moves = path.diff(dim=1).square().sum(dim=-1).flatten()
          one_move.append(moves[moves > 1e-3 * moves.max()].median().clamp(min=1e-8) if moves.max() > 0 else torch.ones((), device=device))  # nothing moves yet (untrained): unit scale
        distance = torch.cdist(imagined.flatten(0, 1), self.latents).square() / one_move[0] + torch.cdist(grids.flatten(0, 1), self.grids).square() / one_move[1]  # [S x H, cells]
        novelty = distance.min(dim=1).values.view(count, self.horizon)
        unsure = torch.stack(uncertainty, dim=1) if uncertainty else torch.zeros_like(novelty)
        disagreements.append(unsure.median())
        scale = self.scale if self.scale is not None else unsure.median().clamp(min=1e-8)
        score, best_step = torch.nan_to_num(novelty + self.kappa * unsure / scale + (torch.stack(worth, dim=1) if worth else 0), nan=0.0).max(dim=1)
        stats["cells"] += 1
        best_scores.append(float(score.max()))
        if score.max() < threshold:
          stats["skipped"] += 1
          continue
        targets = torch.cat([imagined, grids], dim=-1)[torch.arange(count, device=device), best_step]  # each plan's best imagined state
        picked = []
        for index in torch.argsort(score, descending=True)[:256].tolist():
          gap = [float(((targets[index] - targets[other])[:192].square().sum() / one_move[0] + (targets[index] - targets[other])[192:].square().sum() / one_move[1])) for other in picked]
          if all(value > 0.5 for value in gap):
            picked.append(index)
          if len(picked) == per_cell:
            break
        proposals[key] = [tuple(int(a) for a in sequences[index].tolist()) for index in picked]
    self.last_best = best_scores
    if disagreements:
      median = max(float(torch.stack(disagreements).median()), 1e-8)  # never 0 (members still identical): uncertainty / scale must stay finite
      self.scale = median if self.scale is None else 0.9 * self.scale + 0.1 * median
    model.train()
    stats["best"] = float(np.mean(best_scores)) if best_scores else 0.0
    return proposals, stats


def main():
  parser = argparse.ArgumentParser(description="Self-play M0: Go-Explore without a model, filling the replay buffer")
  parser.add_argument("--game", default="ls20", help="local game id, e.g. ls20 or ls20-syn1000")
  parser.add_argument("--levels", default="1", help="comma-separated levels to play (each its own archive), or random:<n> = n random syn1000 levels the agent may "
                                                     "train on (not the real levels 1-7, not the held-out 57, 107, ...)")
  parser.add_argument("--progress", action="store_true", help="after a completed level go on with the next one, as the real game does")
  parser.add_argument("--max-levels", type=int, default=7, help="with --progress: at most this many levels")
  parser.add_argument("--explorer", default="go", choices=["go", "random"])
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--batch", type=int, default=64, help="attempts per round")
  parser.add_argument("--explore", type=int, default=8, help="go: moves explored per attempt after returning")
  parser.add_argument("--random-moves", type=int, default=1000, help="random: most moves per episode (it ends earlier at game over)")
  parser.add_argument("--budget", type=int, default=200000, help="most real moves per level (RESETs and replays included)")
  parser.add_argument("--clock-every", type=int, default=5, help="rounds between clock-mask updates")
  parser.add_argument("--save-every", type=int, default=500, help="rounds between saving the replay buffer (compressed, GBs late in a run)")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--run", default=None, help="run name (default: <explorer>_<levels>_<timestamp>)")
  parser.add_argument("--learn", action="store_true", help="M1: the world model (Stage A from scratch) trains from the replay buffer after every round")
  parser.add_argument("--train-steps", type=int, default=16, help="--learn: optimizer steps per round (the train ratio)")
  parser.add_argument("--train-batch", type=int, default=64, help="--learn: windows per optimizer step")
  parser.add_argument("--joint-gradient", action="store_true", help="--learn: the grid loss also trains the encoder (patch.joint_gradient)")
  parser.add_argument("--grid-only", action="store_true", help="--learn: G-scratch instead of Stage A (grid-only predictor; the state latent stays as the encoder's teacher)")
  parser.add_argument("--train-while-playing", action="store_true", help="--learn: the world model trains while the workers play the round (at least --train-steps per round, "
                                                                         "at most --max-round-steps), instead of after it")
  parser.add_argument("--max-round-steps", type=int, default=200, help="--train-while-playing: most optimizer steps per round")
  parser.add_argument("--wm-shuffle", type=float, default=0.0, help="--learn: share of training windows shuffled (static objects out of the player's reach moved, "
                                                                   "the same in every frame; environments/arc_objects.py shuffle_window)")
  parser.add_argument("--replay-from", default=None, help="--learn without playing: train the world model on a saved replay buffer (<run folder>/replay, with "
                                                          "events.npz from data_events if present) for --max-steps; held-out levels stay out of training and "
                                                          "measure generalisation every --model-every steps")
  parser.add_argument("--player-free", action="store_true", help="objects without a player: mobile types instead of one player, events = the colours off the "
                                                                 "clock or a fixed box's look changed (not the situation without the player), shuffles away from everything that acts")
  parser.add_argument("--events-file", default="events.npz", help="--replay-from: the event flags' file in <run>/replay (data_events.py; events_free.npz: player-free)")
  parser.add_argument("--event-share", type=float, default=0.0, help="share of the replay drawing that goes to windows with an event (the situation -- the frame "
                                                                     "without clock and player -- changed: a key look, a refill, a goal, a restart)")
  parser.add_argument("--model-every", type=int, default=5000, help="--learn: optimizer steps between saved model weights")
  parser.add_argument("--max-steps", type=int, default=0, help="--learn: stop after this many optimizer steps (0 = when the levels are played)")
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--explore-ratio", type=float, default=1.0, help="go: explore at least this many moves per replayed move (returning costs at most half)")
  parser.add_argument("--imagine", action="store_true", help="M2 (with --learn): plans chosen in imagination by novelty + uncertainty, played for real only if worth it")
  parser.add_argument("--imagine-after", type=int, default=2000, help="--imagine: optimizer steps before imagination takes over (until then M0's explorer)")
  parser.add_argument("--plans-per-cell", type=int, default=4)
  parser.add_argument("--explore-share", type=float, default=0.25, help="--imagine: share of the attempts that stay model-free (the model can be confidently wrong)")
  parser.add_argument("--skip-share", type=float, default=0.5, help="--imagine: a cell whose best imagined plan scores below this quantile of the previous round's best "
                                                                   "scores costs no real moves")
  parser.add_argument("--imagined-explore", type=int, default=8, help="--imagine: moves explored after an imagined plan (M4 explored ratio x prefix: 97% model-free)")
  parser.add_argument("--kappa", type=float, default=1.0, help="--imagine: weight of the ensemble's uncertainty against novelty")
  parser.add_argument("--values", action="store_true", help="M3 (with --learn): event and value nets, value planner for exploit attempts, values in imagination and selection")
  parser.add_argument("--value-steps", type=int, default=8, help="--values: value optimizer steps per round")
  parser.add_argument("--value-after", type=int, default=0, help="--values: world-model steps before the values train")
  parser.add_argument("--exploit-every", type=int, default=10, help="--values: rounds between exploit attempts (and one at the start of every level), once a completion was seen")
  parser.add_argument("--exploit-moves", type=int, default=300, help="--values: most moves of an exploit attempt")
  parser.add_argument("--exploit-epsilon", type=float, default=0.1, help="--values: share of an exploit attempt's moves chosen at random (M4's planner repeated one walk)")
  parser.add_argument("--terminal-windows", type=int, default=16, help="--values: windows per value step that end in a completed level or a game over (half each when "
                                                                       "there are both), added to the prioritised ones: the event net sees the rare moves")
  parser.add_argument("--value-weight", type=float, default=1.0, help="--values: weight of V_e in imagination and of the cells' values in selection")
  parser.add_argument("--intrinsic-weight", type=float, default=0.1, help="--values: weight of V_i in imagination")
  parser.add_argument("--init-model", default=None, help="--learn: start from a world model the agent trained before (e.g. M1's weights.pt)")
  parser.add_argument("--init-values", default=None, help="--values: start from values the agent learned before (values.pt)")
  parser.add_argument("--shuffle", action="store_true", help="M4 (with --values): objects found in the agent's own frames (environments/arc_objects.py, refitted "
                                                             "every --discover-every rounds); values also train on shuffled layouts")
  parser.add_argument("--discover-every", type=int, default=20, help="--shuffle / --situations / --cell-tests: rounds between refits of the objects (rediscovery on new levels)")
  parser.add_argument("--situations", action="store_true", help="go: cells keyed by situation (frame without clock and player) and the player's place; selection draws a "
                                                                "situation first, rare ones more often (environments/arc_archive.py)")
  parser.add_argument("--cell-tests", action="store_true", help="go: a move that changes pixels outside the player with too little evidence is tested: return to the frame "
                                                                "before it and try every other action (evidence for the clock mask: what the actions control)")
  parser.add_argument("--test-share", type=float, default=0.05, help="--cell-tests: most share of a level's move budget spent on tests")
  parser.add_argument("--evidence-minimum", type=int, default=3, help="states of evidence before a pixel can become clock")
  parser.add_argument("--eval-run", action="store_true", help="--learn on the evaluation levels (held-out syn / real 1-7): the agent learns online while it "
                                                              "plays them, as on real ARC; this run's model is never used for other evaluations")
  cli = parser.parse_args()

  if cli.levels.startswith("random:"):  # syn levels the agent may train on, in a random order
    candidates = [level for level in range(8, 1008) if not HELD_OUT(level)]
    levels = [int(level) for level in np.random.default_rng(cli.seed).choice(candidates, size=int(cli.levels.split(":")[1]), replace=False)]
  else:
    levels = [int(level) for level in cli.levels.split(",")]
  if cli.learn and not cli.eval_run and not cli.replay_from and any(HELD_OUT(level) for level in levels):
    raise ValueError("--learn trains the world model on what it plays: not on the real levels 1-7 or the held-out syn levels (the evaluation)")
  run = cli.run or f"{'m1' if cli.learn else 'm0'}_{cli.explorer}_{cli.levels.replace(',', '-').replace(':', '')}{'_progress' if cli.progress else ''}_{timestamp()}"
  folder = selfplay_dir(cli.game, run)
  folder.mkdir(parents=True, exist_ok=True)
  (folder / "settings.json").write_text(json.dumps({**vars(cli), "level_list": levels}, indent=1))
  rng, buffer, solutions, boxes = np.random.default_rng(cli.seed), PrioritisedReplay(event_share=cli.event_share), {}, None  # the fixed boxes' clock evidence carries over from level to level (pixel evidence does not: the layout changes)
  started = time.time()
  say = lambda text: tolerant(print, f"[{time.time() - started:7.0f} s] {text}", flush=True)
  say(f"run {folder}")
  if cli.imagine and not cli.learn:
    raise ValueError("--imagine needs --learn (the world model it imagines with)")
  learner = Learner(cli.device, folder / f"wm_{run}", joint_gradient=cli.joint_gradient, ensemble=cli.imagine, grid_only=cli.grid_only) if cli.learn else None  # the folder name is the model's id in evaluations
  if cli.values and not cli.learn:
    raise ValueError("--values needs --learn (the world model the values imagine with)")
  if learner is not None and cli.init_model:
    learner.load(cli.init_model)
    say(f"world model from {cli.init_model}")
  imagination = Imagination(learner, seed=cli.seed) if cli.imagine else None
  values = Values(learner) if cli.values else None
  if cli.shuffle and values is None:
    raise ValueError("--shuffle needs --values (the shuffled layouts train the value net)")
  objects = None  # objects found in the agent's own frames (environments/arc_objects.py): the archive's player (situations, tests, events), its fixed boxes (clock
  # evidence per box) and the values' shuffles
  if cli.explorer == "go" or cli.shuffle:
    from master_thesis.environments.arc_objects import FrameObjects

    objects = FrameObjects(player_free=cli.player_free)
  if values is not None and cli.shuffle:
    values.objects, values.rng = objects, np.random.default_rng(cli.seed + 1)
  if values is not None and cli.init_values:
    values.load(cli.init_values)
    say(f"values from {cli.init_values}")
  if imagination is not None and values is not None:
    imagination.values, imagination.value_weight, imagination.intrinsic_weight = values, cli.value_weight, cli.intrinsic_weight
  main_env, main_level, main_baseline = None, None, 0  # M3's exploit attempts play here, in this process, with the model on the GPU
  if learner is not None:
    say(f"learner: {'G-scratch' if cli.grid_only else 'Stage A'} from scratch ({sum(p.numel() for p in learner.model.parameters()) / 1e6:.1f}M parameters), "
        + (f"{cli.train_steps}-{cli.max_round_steps} steps (while the workers play)" if cli.train_while_playing else f"{cli.train_steps} steps") + f" of {cli.train_batch} windows per round")
  if learner is not None:
    learner.objects, learner.shuffle_share = objects, cli.wm_shuffle
  if cli.replay_from:  # M1 without playing: the world model learns from a saved buffer of the agent's own play; held-out levels measure generalisation
    from pathlib import Path

    if learner is None or not cli.max_steps:
      raise ValueError("--replay-from needs --learn and --max-steps")
    source = Path(cli.replay_from)
    buffer = PrioritisedReplay.load(source / "replay", event_share=cli.event_share)
    if (source / "replay" / cli.events_file).exists():  # per frame whether the move into it was an event (data_events.py, computed on the CPU cluster)
      buffer.data["event"] = np.load(source / "replay" / cli.events_file)["event"][:buffer.size]
    elif cli.event_share > 0:
      raise ValueError(f"--event-share needs {source / 'replay' / cli.events_file} (data_events.py)")
    if objects is not None:
      objects.fit(buffer.data["grids"][:buffer.size], buffer.data["piece"][:buffer.size], buffer.data["level"][:buffer.size], rng, samples=2000)
    held = np.array([HELD_OUT(int(level)) for level in buffer.data["level"][:buffer.size]])
    events = np.concatenate([[0], np.cumsum(buffer.data["event"][:buffer.size])])
    has_event = lambda starts: (events[np.minimum(starts + buffer.window, buffer.size)] - events[starts + 1]) > 0
    test_starts = np.flatnonzero(buffer.valid & held)  # windows of the held-out levels: never trained on
    buffer._valid[:buffer.size] &= ~held
    train_starts = np.flatnonzero(buffer.valid)
    pick = lambda starts: starts[rng.permutation(len(starts))[:512]] if len(starts) else starts
    samples = {"train": pick(train_starts), "held_out": pick(test_starts), "train_events": pick(train_starts[has_event(train_starts)]), "held_out_events": pick(test_starts[has_event(test_starts)])}
    say(f"replay {source}: {buffer.size} frames, {len(train_starts)} training windows ({has_event(train_starts).mean():.1%} with an event), {len(test_starts)} held-out "
        f"windows; objects {'found' if objects is not None and objects.ready else 'none'}, shuffled share {cli.wm_shuffle}")
    with open(folder / "progress.jsonl", "a") as log:
      sums, steps, shuffled = {}, 0, 0.0
      while learner.global_step < cli.max_steps:
        starts, _ = buffer.sample(cli.train_batch, rng)
        losses, errors = learner.step(buffer.windows(starts))
        buffer.update(starts, surprise=errors)
        steps, shuffled = steps + 1, shuffled + losses.pop("shuffled")
        for name, value in losses.items():
          sums[name] = sums.get(name, 0.0) + value
        if learner.global_step % cli.model_every == 0 or learner.global_step == cli.max_steps:
          tolerant(learner.save, f"weights_step{learner.global_step}.pt")
          error = {name: float(np.mean(np.concatenate([learner.errors(buffer.windows(chosen[i:i + 64])) for i in range(0, len(chosen), 64)]))) if len(chosen) else None
                   for name, chosen in samples.items()}
          row = {"steps": learner.global_step, **{name: round(value / steps, 5) for name, value in sums.items()}, "shuffled": round(shuffled / steps, 3),
                 **{f"error_{name}": value for name, value in error.items()}}
          tolerant(log.write, json.dumps(row) + "\n")
          tolerant(log.flush)
          gap = lambda a, b: f"{error[b] / error[a]:.2f}x" if error[a] and error[b] else "-"
          say(f"step {learner.global_step}: loss {row['loss']:.4f}, grid {row.get('patch_loss', 0):.4f}, shuffled {row['shuffled']:.0%} | prediction error train "
              f"{error['train']:.4f}, held-out {error['held_out']:.4f} ({gap('train', 'held_out')}); event windows train {error['train_events'] or 0:.4f}, held-out "
              f"{error['held_out_events'] or 0:.4f} ({gap('train_events', 'held_out_events')})")
          sums, steps, shuffled = {}, 0, 0.0
    tolerant(learner.save, "weights.pt")
    say(f"model after {learner.global_step} optimizer steps: {learner.folder / 'weights.pt'}")
    return
  queue, played = list(levels), 0
  stop = lambda: learner is not None and cli.max_steps and learner.global_step >= cli.max_steps
  with Pool(cli.workers, initializer=init_worker, initargs=(cli.game,)) as pool, open(folder / "progress.jsonl", "a") as log:
    while queue and played < (cli.max_levels if cli.progress else len(levels)) and not stop():
      level, archive, moves, new_moves, rounds = queue.pop(0), None, 0, 0, 0
      archive = Archive(level, situations=cli.situations, tests=cli.cell_tests, test_budget=int(cli.test_share * cli.budget), minimum=cli.evidence_minimum, boxes=boxes)
      archive.objects = objects
      solved_at, solved_by = None, None
      while moves < cli.budget and solved_at is None and not stop():
        # the attempts of this round: Go-Explore returns to chosen cells; the baseline always starts from the level start
        imagined_stats = {}
        if not archive.cells or cli.explorer == "random":
          specs = [{"level": level, "prefix": (), "expected": None, "tried": (), "policy": "random" if cli.explorer == "random" else "untried",
                    "explore": cli.random_moves if cli.explorer == "random" else cli.explore} for _ in range(cli.batch)]
        else:
          specs = [{"level": level, "prefix": prefix, "expected": expected, "tried": (), "policy": "untried", "explore": 1, "plan": [action], "kind": "test"}
                   for prefix, expected, action in archive.take_tests(cli.batch // 4)]  # --cell-tests: the other actions from frames with rare changes
          explore_moves = lambda cell: max(cli.explore, int(cli.explore_ratio * len(cell.prefix)))  # returning costs at most 1 / (1 + ratio) of an attempt's moves
          if imagination is not None and learner.global_step >= cli.imagine_after:  # M2: the model proposes what to try for real
            imagination.refresh(archive)
            wanted = int(round(cli.batch * (1 - cli.explore_share)))
            bonus = {key: cli.value_weight * max(worth, 0.0) for key, worth in imagination.cell_values.items()} if values is not None and values.active else None
            proposals, imagined_stats = imagination.propose(archive, archive.select(max(1, wanted // cli.plans_per_cell), rng, bonus=bonus), cli.plans_per_cell, cli.skip_share)
            for key, plans in proposals.items():
              cell = archive.cells[key]
              for plan in plans:
                specs.append({"level": level, "prefix": cell.prefix, "expected": frame_hash(cell.grid), "tried": tuple(cell.tried), "policy": "untried",
                              "explore": len(plan) + cli.imagined_explore, "plan": plan, "kind": "imagined"})
          for key in archive.select(max(1, cli.batch - len(specs)) if imagination is None or learner.global_step < cli.imagine_after else int(round(cli.batch * cli.explore_share)), rng):
            cell = archive.cells[key]
            specs.append({"level": level, "prefix": cell.prefix, "expected": frame_hash(cell.grid), "tried": tuple(cell.tried), "policy": "untried", "explore": explore_moves(cell)})
        packed = np.packbits(archive.clock) if archive.clock.any() else None
        for spec in specs:
          spec.update(clock=packed, seed=int(rng.integers(2 ** 31)))
        new_cells, mismatches, by_kind = 0, 0, {}
        playing = pool.map_async(run_attempt, specs)  # the workers play the round in the background
        sums, surprises = {}, []  # M1: losses and surprise of this round's optimizer steps

        def train_step():
          """M1: one optimizer step of the world model on prioritised windows of everything played so far; their prediction errors become the
          windows' surprise priority"""
          starts, _ = buffer.sample(cli.train_batch, rng)
          losses, errors = learner.step(buffer.windows(starts))
          buffer.update(starts, surprise=errors)
          surprises.append(errors.mean())
          for name, value in losses.items():
            sums[name] = sums.get(name, 0.0) + value
          if learner.global_step % cli.model_every == 0:
            tolerant(learner.save, f"weights_step{learner.global_step}.pt")
            if values is not None:
              tolerant(values.save, learner.folder)

        trainable = learner is not None and np.count_nonzero(buffer.valid) >= cli.train_batch and not stop()
        while cli.train_while_playing and trainable and not playing.ready() and len(surprises) < cli.max_round_steps:
          train_step()
        for result in playing.get():
          moves += result["moves"]
          if result["kind"] == "test":
            archive.test_moves += result["moves"]
          kind = by_kind.setdefault(result["kind"], {"attempts": 0, "moves": 0, "new_cells": 0})
          kind["attempts"], kind["moves"] = kind["attempts"] + 1, kind["moves"] + result["moves"]
          new_moves += len(result["actions"])
          mismatches += not result["replay_ok"]
          if not archive.cells:
            archive.add_start(result["frames"][0], result["available"])
          found = archive.add_attempt(result["prefix"], result["frames"], result["actions"], result["game_over"], result["completed"], result["available"])
          new_cells, kind["new_cells"] = new_cells + found, kind["new_cells"] + found
          frames = np.concatenate([result["context"], result["frames"]])
          count, explored = len(frames), len(result["actions"])
          event = None
          if cli.event_share > 0 and objects is not None and objects.ready and archive.clock.any():  # the move into frame t changed the situation (frame without clock and
            # player; player-free: the colours off the clock and the fixed boxes' looks); not before a clock mask exists, else every move (the energy bar) would be one
            states = [archive.content(frame) if cli.player_free else archive.situation(frame)[0] for frame in frames]
            event = [False] + [before is not None and after is not None and before != after for before, after in zip(states[:-1], states[1:])]
          buffer.add_piece(grids=frames, actions=list(result["context_actions"]) + list(result["actions"]) + [-1],
                           new=[False] * (count - explored) + [True] * explored, game_over=[False] * (count - 1) + [result["game_over"]],
                           completed=[False] * (count - 1) + [result["completed"]], level=level, event=event)
          if result["completed"] and solved_at is None:
            solved_at, solved_by = moves, result["kind"]
        if values is not None:  # extrinsic values count once the agent has completed a level anywhere (its buffer holds a completion)
          values.active = values.active or bool(buffer.data["completed"][:buffer.size].any())
        if objects is not None and buffer.size and (not objects.ready or rounds % cli.discover_every == 0):  # M4 / situations / tests: (re)discover objects
          player = objects.player
          objects.fit(buffer.data["grids"][:buffer.size], buffer.data["piece"][:buffer.size], buffer.data["level"][:buffer.size], rng)
          if objects.ready and objects.player != player and cli.situations:  # a (new) player: the cells' keys change
            archive.refile()
            say(f"level {level}: player found; {len(archive.cells)} cells in {len({key[:16] for key in archive.cells})} situations")
          if rounds % cli.discover_every == 0 and objects.ready:
            say(f"level {level}: objects refitted: background {objects.background.tolist()}, step {objects.step}, {len(objects.fixed)} fixed boxes")
        if values is not None and values.active and values.steps > 0 and solved_at is None and (rounds == 0 or rounds % cli.exploit_every == 0):
          # M3 exploit: from the level start the value planner plays straight on (no RESET between moves), replanning after every move
          from arcengine import GameAction, GameState

          from master_thesis.environments.arc_collection import reset_at_level
          from master_thesis.environments.arc_levelgen import make_game

          main_env = main_env or make_game(cli.game)
          if main_level != level:  # harness: select the level (a fresh level needs no RESET)
            observation = reset_at_level(main_env, level)
            main_level, main_baseline, spent = level, observation.levels_completed, 0
          else:
            observation, spent = main_env.step(GameAction.RESET), 1
          available = [int(a) for a in observation.available_actions]
          frames, actions, game_over, completed = [np.asarray(observation.frame[-1], np.uint8).reshape(-1)], [], False, False
          for _ in range(cli.exploit_moves):
            plan, _ = values.plan(frames[-1], available)
            if rng.random() < cli.exploit_epsilon:
              plan = [int(rng.choice(available))]
            observation = main_env.step(GameAction.from_id(plan[0]))
            frames.append(np.asarray(observation.frame[-1], np.uint8).reshape(-1))
            actions.append(plan[0])
            completed = observation.levels_completed > main_baseline or observation.state == GameState.WIN
            game_over = observation.state == GameState.GAME_OVER
            if completed or game_over:
              break
          if completed:
            main_level = None  # the game moved on to the next level
          spent += len(actions)
          moves, new_moves = moves + spent, new_moves + len(actions)
          found = archive.add_attempt((), frames, actions, game_over, completed, available)
          kind = by_kind.setdefault("exploit", {"attempts": 0, "moves": 0, "new_cells": 0})
          kind["attempts"], kind["moves"], kind["new_cells"], new_cells = kind["attempts"] + 1, kind["moves"] + spent, kind["new_cells"] + found, new_cells + found
          buffer.add_piece(grids=np.stack(frames), actions=actions + [-1], new=[False] + [True] * len(actions), game_over=[False] * len(actions) + [game_over],
                           completed=[False] * len(actions) + [completed], level=level)
          if completed and solved_at is None:
            solved_at, solved_by = moves, "exploit"
          say(f"level {level} exploit attempt: {len(actions)} moves, " + ("COMPLETED" if completed else "game over" if game_over else "stopped"))
        rounds += 1
        learned = {}
        if learner is not None and np.count_nonzero(buffer.valid) >= cli.train_batch:  # M1: the steps still missing to --train-steps (all of them without --train-while-playing)
          while len(surprises) < cli.train_steps and not stop():
            train_step()
          learned = {"steps": learner.global_step, "round_steps": len(surprises), "surprise": float(np.mean(surprises)) if surprises else None,
                     **{name: round(value / max(len(surprises), 1), 5) for name, value in sums.items()}}
          if values is not None and learner.global_step >= cli.value_after:  # M3: event and value nets on prioritised windows; their TD error becomes the td priority
            value_sums = {}
            for _ in range(cli.value_steps):
              starts, _ = buffer.sample(cli.train_batch, rng)
              windows = buffer.windows(starts)
              extra = buffer.terminal_starts(cli.terminal_windows, rng)
              if len(extra):
                windows = {name: np.concatenate([windows[name], buffer.windows(extra)[name]]) for name in windows}
              import torch

              transitions = max(buffer.size - buffer.pieces, 1)  # moves in the buffer (a piece of n frames holds n - 1)
              values.rates = torch.tensor([buffer.data["completed"][:buffer.size].sum() / transitions, buffer.data["game_over"][:buffer.size].sum() / transitions],
                                          device=learner.device, dtype=torch.float32)
              value_losses, td = values.step(windows, archive.actions or [1, 2, 3, 4], prioritised=len(starts))
              buffer.update(starts, td=td[:len(starts)])
              for name, value in value_losses.items():
                value_sums[name] = value_sums.get(name, 0.0) + value / cli.value_steps
            learned.update({name: round(value, 5) for name, value in value_sums.items()}, value_steps=values.steps, values_active=values.active)
        if rounds % cli.clock_every == 0 and archive.update_clock():
          say(f"level {level}: clock mask now {int(archive.clock.sum())} pixels; {len(archive.cells)} cells after re-filing")
        depth = max(len(cell.prefix) for cell in archive.cells.values()) if archive.cells else 0
        row = {"level": level, "round": rounds, "moves": moves, "new_moves": new_moves, "cells": len(archive.cells), "new_cells": new_cells, "depth": depth,
               "situations": len({key[:16] for key in archive.cells}), "test_moves": archive.test_moves, "tests_pending": len(archive.pending),
               "clock_pixels": int(archive.clock.sum()), "replay_mismatches": mismatches, "solved_at": solved_at, "buffer_frames": buffer.size, **learned,
               "by_kind": by_kind, **({"imagined": imagined_stats} if imagined_stats else {})}
        tolerant(log.write, json.dumps(row) + "\n")
        tolerant(log.flush)
        if rounds % 10 == 0 or solved_at is not None:
          say(f"level {level} round {rounds}: {moves} moves ({new_moves} explored), {len(archive.cells)} cells, depth {depth}, clock {int(archive.clock.sum())} px"
              + (f", {mismatches} replay mismatches" if mismatches else "") + (f" -> SOLVED at {solved_at} moves, solution {len(archive.solution)} moves" if solved_at else "")
              + "".join(f" | {name}: {1000 * k['new_cells'] / max(k['moves'], 1):.1f} new cells per 1k moves" for name, k in by_kind.items() if len(by_kind) > 1)
              + (f" (imagined {imagined_stats['cells']} cells, skipped {imagined_stats['skipped']}, best score {imagined_stats['best']:.2f})" if imagined_stats else "")
              + (f" | values: event {learned['event_loss']:.3f}, value {learned['value_loss']:.4f}, V_e {learned['v_e']:.3f}, V_i {learned['v_i']:.2f}" if "event_loss" in learned else "")
              + (f" | learner step {learned['steps']} (+{learned['round_steps']}): loss {learned['loss']:.4f}, rollout {learned.get('rollout_pred_loss', 0):.4f}, grid {learned.get('patch_loss', 0):.4f}, surprise {learned['surprise']:.4f}" if "loss" in learned else ""))
        if rounds % cli.save_every == 0:
          tolerant(buffer.save, folder / "replay")
      solutions[level] = {"solved_at_moves": solved_at, "solved_by": solved_by, "moves": moves, "explored_moves": new_moves, "solution": list(archive.solution) if archive.solution else None,
                          "cells": len(archive.cells), "rounds": rounds}
      tolerant((folder / "solutions.json").write_text, json.dumps(solutions, indent=1))
      tolerant(np.save, folder / f"clock_{level}.npy", archive.clock)
      tolerant((folder / f"archive_{level}.json").write_text, json.dumps([{"prefix": len(c.prefix), "chosen": c.chosen, "seen": c.seen, "found": c.found, "tried": sorted(c.tried)}
                                                                         for c in archive.cells.values()]))
      boxes, played = archive.box_evidence, played + 1
      say(f"level {level} done: " + (f"solved after {solved_at} real moves (solution {len(archive.solution)} moves)" if solved_at else f"not solved in {moves} moves")
          + f", {len(archive.cells)} cells")
      if cli.progress and solved_at is not None and not queue:
        queue.append(level + 1)
  tolerant(buffer.save, folder / "replay")
  if learner is not None:
    tolerant(learner.save, "weights.pt")
    if values is not None:
      tolerant(values.save, learner.folder)
    say(f"model after {learner.global_step} optimizer steps: {learner.folder / 'weights.pt'}")
  say(f"done: {buffer.size} frames in the replay buffer, solutions {json.dumps({k: v['solved_at_moves'] for k, v in solutions.items()})}")


if __name__ == "__main__":
  main()
