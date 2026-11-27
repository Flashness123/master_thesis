#TODO: DO we really want to keep only the CLS token?
#      Should we measure the affect of the history size of CEM?
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def detach_clone(v):
  return v.detach().clone() if torch.is_tensor(v) else v

# Fact heads (extensions.fact_heads): the game facts read from a latent, with their number of classes (1 = a number).
# fact_decoder.output_dim in configs/model/lewm.yaml is their sum (47). Names as environments/arc_facts.py stores them.
# key_color came last (17 Nov): runs before have 43 outputs and no colour head, decode_facts reads them without it.
FACT_HEADS = {"player_x": 12, "player_y": 12, "energy": 1, "refills_left": 8, "key_shape": 6, "key_rotation": 4, "key_color": 4}
ENERGY_SCALE = 42.0  # a full energy bar: the energy head is trained on energy / 42, decode_facts returns game units

class JEPA(nn.Module):
  """
  Joint-Embedding Predictive Architecture:
    encoder        -- ViT-tiny; turns a 224x224 image into a CLS token [.,192].
    action_encoder -- Embedder; turns the 9-D action into an action latent [.,192].
    predictor      -- ARPredictor; causal transformer, predicts the next state latent given history+actions.
    projector      -- MLP 192->2048->192 (BatchNorm); post-processes the CLS token into the state latent.
    pred_proj      -- MLP 192->2048->192; post-processes the predictor's output.
    action_decoder -- optional (Delta-JEPA): MLP 192->512->7, the action behind a latent difference.
    fact_decoder   -- optional (fact heads): MLP 192->512->47, the game facts of FACT_HEADS from one latent.
    factor_decoder -- optional (factor heads): the discovered factors from one latent (or from the factor channel's latent).
    factor_encoder / factor_predictor -- optional (factor channel): a small latent of the discovered factors read from the grid
                      (GridEncoder) next to the frozen state latent, and its one-move predictor; the planner adds its distance.
    patch_predictor -- optional (patch channel): PatchGridPredictor, the 8 x 8 grid of the encoder's patch tokens one move ahead, next to
                      the frozen state latent; the planner adds its distance (distance "patch").
    grid_predictor  -- optional (B1): GridPredictor, ONE predictor for the state latent and that grid together, in place of predictor +
                      patch_predictor; the planner imagines both with it (distance "grid").
    patch_ensemble  -- optional (self-play M2): GridEnsemble, small one-move grid predictors whose disagreement on an imagined move is the
                      agent's uncertainty (training/self_play.py).

  Training uses only encode() + predict()
  Inference uses CEM = rollout()/criterion()/get_cost()
  """
  def __init__(self, encoder, predictor, action_encoder, projector=None, pred_proj=None, action_decoder=None, fact_decoder=None, factor_decoder=None,
               factor_encoder=None, factor_predictor=None, patch_predictor=None, grid_predictor=None, patch_ensemble=None, grid_inverse=None, ):
    super().__init__()
    self.patch_ensemble = patch_ensemble  # self-play M2 (optional): uncertainty of imagined moves. None = none.
    self.grid_inverse = grid_inverse  # (optional) names the move between two grids, the grid gradient's anti-collapse anchor (training/lewm.py loss.patch.inverse_weight). None = none.
    self.patch_predictor = patch_predictor  # patch channel (optional): the grid of patch tokens one move ahead. None = none, so older runs still load.
    self.grid_predictor = grid_predictor  # B1 (optional): the state latent and the grid of patch tokens one move ahead, by one predictor. None = none.
    self.factor_decoder = factor_decoder  # factor heads (optional): the look of the screen regions and four numbers per object family found by training/factor_discovery.py. None = none.
    self.factor_encoder = factor_encoder  # factor channel (optional): the discovered factors' own small latent, from the grid. None = none, so older runs still load.
    self.factor_predictor = factor_predictor  # factor channel (optional): that latent one move ahead

    self.encoder = encoder
    self.predictor = predictor
    self.action_encoder = action_encoder
    self.action_decoder = action_decoder  # Delta-JEPA's LDAD (optional): names the action behind a latent difference. None = plain LeWM, so older runs still load.
    self.fact_decoder = fact_decoder  # fact heads (optional): read the game facts from a latent. None = no fact heads, so older runs still load.
    self.projector = projector or nn.Identity()  # 192->2048->192  optional: fall back to a no-op if not configured, but they are configured by ARC config
    self.pred_proj = pred_proj or nn.Identity()  # 192->2048->192

  def encode(self, info):
    """
    Encode a batch of image sequences (and their actions) into latents.

    GETS:    info -- a dict with at least "pixels" [B, T, 3, 224, 224]; optionally "action" [B, T, 9].
             In training T=4; the dict is the DataLoader batch itself.
    DOES:    flatten (B,T) into one axis so the ViT sees B*T independent images, run encoder+projector,
             reshape back to [B, T, D]; if actions are present, encode them too.
    RETURNS: the SAME dict, with "emb" [B, T, 192] added (and "act_emb" [B, T, 192] if actions given).
             Mutates and returns info in place.
    """

    pixels = info['pixels'].float()
    b = pixels.size(0)
    pixels = rearrange(pixels, "b t ... -> (b t) ...")  # [B, T, 3, H, W] -> [B*T, 3, H, W]. Every frame is encoded independently no temporal mixing here
    output = self.encoder(pixels, interpolate_pos_encoding=True)  # interpolate_pos_encoding resizes the positional encoding to work with 224x224
    pixels_emb = output.last_hidden_state[:, 0]  # take the CLS token (index 0) as the whole-image summary
    emb = self.projector(pixels_emb)  # MLP projection -> the state latent, still [B*T, 192]
    info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)  #unflatten, remember b

    if "action" in info:
      info["act_emb"] = self.action_encoder(info["action"])  # [B, T, 9] -> [B, T, 192]
    return info

  def predict(self, emb, act_emb):
    """
    Predict the next-state latent at every position of a history.

    GETS:    emb     -- state latents   [B, T, 192]  (in training: the 3 context latents z0,z1,z2).
             act_emb -- action latents  [B, T, 192]  (the 3 action latents e(a0),e(a1),e(a2)).
    DOES:    run the causal ARPredictor (position t attends to 0..t, conditioned on actions via AdaLN),
             then post-project each output through pred_proj.
    RETURNS: predicted next-state latents [B, T, 192]. Position t = the prediction of state t+1.
    """
    preds = self.predictor(emb, act_emb)
    preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))  # pred_proj is an MLP over the feature dim only, so flatten (B,T) to apply it per-token, then restore
    preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
    return preds

  def decode_action(self, emb, next_emb):
    """
    Delta-JEPA's Latent Difference Action Decoder (Zhang et al. 2026, arXiv:2606.31232).

    GETS:    emb      -- latents of the states the actions were taken in  [B, T, 192]  (z_t).
             next_emb -- latents of the states they led to                [B, T, 192]  (z_t+1).
    DOES:    form the displacement z_t+1 - z_t and classify the action from THAT ALONE. The decoder never
             sees z_t itself, so the action cannot be read off state-specific cues: the only way to solve the
             task is for different actions to move the latent in distinguishable directions (the paper's point,
             and its ablation shows this beats decoding from the two endpoints).
    RETURNS: action logits [B, T, num_actions] (for ARC: 7 = ACTION1..ACTION7).
    """
    delta = next_emb - emb  # the encoder gets this gradient: it is what shapes the transition geometry
    logits = self.action_decoder(rearrange(delta, "b t d -> (b t) d"))  # the decoder is an MLP over the feature dim, so flatten (B,T) as in predict()
    return rearrange(logits, "(b t) a -> b t a", b=emb.size(0))

  def decode_facts(self, emb):
    """
    The fact heads: read the game facts of FACT_HEADS from latents, real (encoder) or imagined (predictor).

    GETS:    emb -- latents [..., 192], any leading shape (e.g. [B, T, 192] in training, [S, K, 192] in planning).
    DOES:    one MLP over the feature dim gives every head at once (flattened as in decode_action), split into one block
             per fact in FACT_HEADS order, as many as the decoder has outputs for (runs before 17 Nov: no key_color).
             Training puts a loss on these outputs, so the encoder has to keep the facts readable in the latent and the
             predictor has to carry them through its rollouts.
    RETURNS: {fact: logits [..., classes]} for player_x, player_y, refills_left, key_shape, key_rotation (and key_color),
             and {"energy": [...]} in game units (0 = empty, 42 = full).
    """
    outputs = self.fact_decoder(emb.reshape(-1, emb.size(-1))).reshape(*emb.shape[:-1], -1)  # [..., 47] (43 before 17 Nov)
    heads, start = {}, 0
    for name, size in FACT_HEADS.items():
      if start + size > outputs.shape[-1]:
        break
      heads[name], start = outputs[..., start:start + size], start + size
    heads["energy"] = heads["energy"].squeeze(-1) * ENERGY_SCALE
    return heads

  def decode_factors(self, emb):
    """
    The factor heads: read which look every discovered screen region has, and four numbers per discovered object family
    (training/factor_discovery.py found both without the game engine; each look in a region's codebook is a class; per
    family: count, area, centre row and column of its objects, normalised).

    GETS:    emb -- latents [..., 192], real or imagined.
    DOES:    one MLP over the feature dim, flattened as in decode_facts.
    RETURNS: outputs [..., sum of the codebook sizes + 4 per family (+ one class per shape of each family, extensions.object_looks)];
             training/lewm.py splits them per region (cfg.factors.sizes) and per family (cfg.factors.object_templates).
    """
    return self.factor_decoder(emb.reshape(-1, emb.size(-1))).reshape(*emb.shape[:-1], -1)

  def encode_factors(self, grids):
    """
    The factor channel's encoder (training/lewm.py extensions.factor_channel): a small latent of the discovered factors, read from
    the grid itself, next to the state latent, which stays as it was (frozen): the discovered factors get room there without
    distorting the state latent the planner walks by.

    GETS:    grids -- colour indices [..., 4096], any leading shape.
    DOES:    the GridEncoder on every grid.
    RETURNS: factor latents [..., channel size].
    """
    return self.factor_encoder(grids.reshape(-1, grids.shape[-1])).reshape(*grids.shape[:-1], -1)

  def encode_grid(self, pixels):
    """
    The grid of the patch channel (training/lewm.py extensions.patch_channel) or of B1 (extensions.grid_predictor): the encoder's patch
    tokens of that predictor's layer, 2 x 2 of them stacked into one grid token and normalised (PatchGridPredictor.stack).

    GETS:    pixels -- images [N, 3, 224, 224].
    RETURNS: grids [N, 64, 4 * 192].
    """
    module = self.patch_predictor if self.patch_predictor is not None else self.grid_predictor
    output = self.encoder(pixels.float(), interpolate_pos_encoding=True, output_hidden_states=True)
    return module.stack(output.hidden_states[module.layer][:, 1:])

  def predict_grid(self, grid, emb, act_emb):
    """
    The patch channel's predictor: the grid one move ahead.

    GETS:    grid -- grids [N, 64, 4 * 192]; emb -- the state latents of the same states [N, 192] (where the source model puts the player);
             act_emb -- the action latents of the moves taken there [N, 192].
    RETURNS: the grids after the moves [N, 64, 4 * 192].
    """
    return self.patch_predictor(grid, emb, act_emb)

  def rollout_grid(self, grids, emb, act_emb, history_size: int = 3):
    """
    B1: imagine grid and state latent together, autoregressively with grid_predictor (with gradients in training, under no_grad in the
    planner).

    GETS:    grids        -- the real starting grids [B, T0, 64, 4 * 192] (normalised, encode_grid).
             emb          -- the state latents of the same frames [B, T0, 192] (None for a grid-only predictor: global_token False).
             act_emb      -- action latents [B, T0 + K - 1, 192]: e(a_i) is the action taken in frame i, as in predict_rollout.
             history_size -- most frames the predictor sees; older ones drop out, as in predict_rollout.
    DOES:    from the last history_size frames (grids, latents) and their actions predict the next frame's grid and latent, append
             them, repeat K times.
    RETURNS: the K imagined grids [B, K, 64, 4 * 192] and latents [B, K, 192] (None for grid only).
    """
    start = grids.size(1)
    for _ in range(act_emb.size(1) - start + 1):
      n = grids.size(1)  # frames so far: real ones, then our own predictions
      next_grid, next_emb = self.grid_predictor(grids[:, -history_size:], None if emb is None else emb[:, -history_size:], act_emb[:, :n][:, -history_size:])
      grids = torch.cat([grids, next_grid[:, None]], dim=1)
      emb = None if emb is None else torch.cat([emb, next_emb[:, None]], dim=1)
    return grids[:, start:], (None if emb is None else emb[:, start:])

  def predict_factors(self, factors, emb, act_emb):
    """
    The factor channel's predictor: the factor latent one move ahead.

    GETS:    factors -- factor latents [..., channel size]; emb -- the state latents of the same states [..., 192] (where the
             player is: on a changer or not); act_emb -- the action latents of the moves taken there [..., 192].
    DOES:    an MLP on the three joined gives the change of the factor latent (zero when nothing changes is easy to learn).
    RETURNS: the next factor latents [..., channel size].
    """
    joined = torch.cat([factors, emb, act_emb], dim=-1)
    return factors + self.factor_predictor(joined.reshape(-1, joined.shape[-1])).reshape(*factors.shape)

  def predict_rollout(self, emb, act_emb, history_size: int = 3):
    """
    Imagine the future autoregressively, WITH gradients (the training counterpart of rollout(), which the planner uses).

    GETS:    emb          -- the real starting latents [B, T0, 192] (in training: only z0, as the planner starts from one frame).
             act_emb      -- action latents [B, T0 + K - 1, 192]: e(a_i) is the action taken in state i, one per latent to feed in.
             history_size -- the predictor sees at most this many latents; older ones drop out, exactly as in rollout().
    DOES:    predict the next latent from the last `history_size` latents and their actions, append it, repeat K times.
    RETURNS: the K imagined latents [B, K, 192] (in training: ẑ1..ẑK).
    """
    start = emb.size(1)
    for _ in range(act_emb.size(1) - start + 1):
      n = emb.size(1)  # latents so far: real ones, then our own predictions
      next_emb = self.predict(emb[:, -history_size:], act_emb[:, :n][:, -history_size:])[:, -1:]  # the last position predicts the next state
      emb = torch.cat([emb, next_emb], dim=1)  # feed the prediction back in
    return emb[:, start:]

  ####################
  ## Inference only ##
  ####################

  def rollout(self, info, action_sequence, history_size: int = 3):
    """
    Autoregressively imagine the future latents for many candidate action plans at once.

    GETS:    info -- dict with "pixels" [/ideB, S, T_hist, 3, H, W]: the SAME initial history repeated
                     across S candidates
             action_sequence -- [B, S, T, action_dim]: for each of S candidates, a full plan of T
                     actions. Its first T_hist entries are the actions already taken in the history;
                     the rest are the proposed future actions.
             history_size -- how many past latents the predictor is allowed to attend to per step
                     (HS below). NOTE: this is the PREDICTOR's context window, a DIFFERENT thing from
                     T_hist (how many real frames we were handed). HS caps attention; T_hist is data.
    DOES:    encode the initial history ONCE (shared across candidates), then step forward T-T_hist
             times feeding predictions back in as context, consuming one planned action per step.
    RETURNS: info with "predicted_emb" [B, S, T+1, D] added: the real history latents followed by the
             imagined latents, ending at the latent AFTER the last planned action.
    """
    assert "pixels" in info, "pixels not in info_dict"
    H = info["pixels"].size(2)  # T_hist: number of REAL history frames we were given
    B, S, T = action_sequence.shape[:3]   # B batch, S candidates, T total plan length
    act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
    info["action"] = act_0
    n_steps = T - H

    # All S plans share the same start, so encoding sample 0 and expanding avoids S redundant ViT passes.
    _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}  # drop the S axis: [B, T_hist, ...]
    _init = self.encode(_init)
    emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)   # [B, 1, T_hist, D] -> [B, S, T_hist, D]   introduce S again
    _init = {k: detach_clone(v) for k, v in _init.items()}  # no gradients during planning

    # flatten (B, S) into one axis so the predictor treats each candidate as an independent sequence
    emb = rearrange(emb, "b s ... -> (b s) ...").clone()
    act = rearrange(act_0, "b s ... -> (b s) ...")
    act_future = rearrange(act_future, "b s ... -> (b s) ...")

    # rollout predictor autoregressively for n_steps
    HS = history_size
    for t in range(n_steps):
      act_emb = self.action_encoder(act)
      emb_trunc = emb[:, -HS:]  # (BS, HS, D)
      act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
      pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)  the one new action
      emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D) hisotry grows by +1

      next_act = act_future[:, t:t + 1, :]   # the next planned action [BS, 1, action_dim]
      act = torch.cat([act, next_act], dim=1)  # queue it so the NEXT iteration predicts through it

    # The loop appends a future action AFTER each prediction, so after the last iteration there is one queued action that has not been "applied" yet. This trailing predict consumes it -> the true final state
    act_emb = self.action_encoder(act)  # (BS, T, A_emb)
    emb_trunc = emb[:, -HS:]  # (BS, HS, D)
    act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
    pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
    emb = torch.cat([emb, pred_emb], dim=1)

    # unflatten batch and sample dimensions
    pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
    info["predicted_emb"] = pred_rollout
    return info

  def criterion(self, info_dict: dict):
    """
    Score each candidate by how close its FINAL imagined latent is to the goal latent.
    GETS:    info_dict with "predicted_emb" [B, S, *, D] (from rollout) and "goal_emb" [B, S, *, D].
    DOES:    take the goal's last frame, compare it to the rollout's last frame by summed MSE.
    RETURNS: cost [B, S] -- one scalar per candidate (lower = ends closer to the goal). CEM minimizes this.
    """
    pred_emb = info_dict["predicted_emb"]  # (B,S, T-1, dim)
    goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

    goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

    # return last-step cost per action candidate
    cost = F.mse_loss(pred_emb[..., -1:, :], goal_emb[..., -1:, :].detach(), reduction="none", ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S
    return cost

  def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
    """
    CEM's cost function: given a goal and a batch of candidate action plans, return each plan's cost.
    GETS:    info_dict -- must contain "goal" (the goal image) plus the current "pixels"/"action" history;
                          goal-side extras are passed as "goal_*" keys.
             action_candidates -- [B, S, T, action_dim]: S candidate plans to evaluate.
    DOES:    encode the goal image into a goal latent, roll every candidate forward, score with criterion.
    RETURNS: cost [B, S]. This is the single call the CEM planner in arc_policies.py optimizes over.
    """
    assert "goal" in info_dict, "goal not in info_dict"

    device = next(self.parameters()).device
    for k in list(info_dict.keys()):
      if torch.is_tensor(info_dict[k]):
        info_dict[k] = info_dict[k].to(device)

    goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
    goal["pixels"] = goal["goal"]

    for k in info_dict:
      if k.startswith("goal_"):
        goal[k[len("goal_"):]] = goal.pop(k)

    goal.pop("action")
    goal = self.encode(goal)

    info_dict["goal_emb"] = goal["emb"]
    info_dict = self.rollout(info_dict, action_candidates)

    cost = self.criterion(info_dict)

    return cost
