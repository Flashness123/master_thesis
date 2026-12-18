"""
DINO-WM (Zhou et al. 2025, "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning", arXiv:2411.04983), the
world model without its decoder, ported from github.com/gaoyuezhou/dino_wm (commit 0a9492f, MIT License, Copyright (c) 2025 gaoyuezhou):
models/visual_world_model.py (VWorldModel), models/vit.py (ViTPredictor), models/dino.py (DinoV2Encoder) and models/proprio.py
(ProprioceptiveEmbedding, here the action encoder as in conf/action_encoder/proprio.yaml).

The pretrained-encoder baseline: a frozen DINOv2 ViT-S/14 turns every frame into patch tokens (384 numbers each); a causal ViT
predicts the next frame's tokens from the last 3 frames, each token with the frame's action appended. Parameter names, creation order
and arithmetic are upstream's. Left out, for ARC: the decoder (only for visualisation; upstream trains it on detached latents, so it
never changes the predictor) and the proprio encoder (ARC frames have no proprioception), so a token is 384 visual + 10 action numbers
instead of 384 + 10 proprio + 10 action. Two changes: the predictor's attention mask is a buffer of the module instead of a CUDA tensor
built from module globals (the same mask; runs on any device, two predictors can differ in size); and encoder_image_size can set the
size DINOv2 gets. Upstream resizes 224-pixel frames to 196 (14 x 14 patches), a size chosen for its decoder (16x downscaling); without
the decoder our ARC runs give DINOv2 the 224-pixel frames as drawn: 16 x 16 patches of 14 pixels, each exactly 4 x 4 ARC cells (as our
own encoder sees them), no resampling that cuts cells or blends their colours, and DINOv2's pretraining crop size.
"""

from pathlib import Path

import torch
from einops import rearrange, repeat
from torch import nn
from torchvision import transforms

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True  # as upstream models/dino.py: skips a GitHub API call (rate limits) when torch.hub downloads the repo


class DinoV2Encoder(nn.Module):
  """
  Upstream's DinoV2Encoder: a pretrained DINOv2 from torch.hub (frozen by VWorldModel, train_encoder false).

  GETS:    name -- the hub model ("dinov2_vits14": ViT-S/14, 384 numbers per token); feature_key -- "x_norm_patchtokens" (every
           patch token after the final norm) or "x_norm_clstoken".
  DOES:    loads the model as upstream (torch.hub.load("facebookresearch/dinov2", name)). Ours: when torch.hub's folder already holds
           the repo (facebookresearch_dinov2_main, e.g. TORCH_HOME on a compute node without internet), it is loaded from there with
           source "local", so nothing is fetched; the weights then come from torch.hub's checkpoint folder as well.
  RETURNS: forward: images [N, 3, H, W] -> tokens [N, (H/14) * (W/14), 384] ([N, 1, 384] for the CLS token).
  """

  def __init__(self, name, feature_key):
    super().__init__()
    self.name = name
    cached = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    self.base_model = torch.hub.load(str(cached), name, source="local") if cached.is_dir() else torch.hub.load("facebookresearch/dinov2", name)
    self.feature_key = feature_key
    self.emb_dim = self.base_model.num_features
    if feature_key == "x_norm_patchtokens":
      self.latent_ndim = 2
    elif feature_key == "x_norm_clstoken":
      self.latent_ndim = 1
    else:
      raise ValueError(f"Invalid feature key: {feature_key}")
    self.patch_size = self.base_model.patch_size

  def forward(self, x):
    emb = self.base_model.forward_features(x)[self.feature_key]
    if self.latent_ndim == 1:
      emb = emb.unsqueeze(1)  # dummy patch dim
    return emb


class ProprioceptiveEmbedding(nn.Module):
  """
  Upstream's ProprioceptiveEmbedding, used as the action encoder: one linear map per frame (a Conv1d with kernel 1).

  GETS:    in_chans -- numbers per action (ours: 9, training/lewm.py ArcActionEncoding); emb_dim -- numbers out (upstream
           action_emb_dim 10); num_frames, tubelet_size (1), use_3d_pos (False) as upstream's config.
  DOES:    maps every frame's action vector to emb_dim numbers.
  RETURNS: forward: actions [B, T, in_chans] -> [B, T, emb_dim].
  """

  def __init__(self, num_frames=16, tubelet_size=1, in_chans=8, emb_dim=384, use_3d_pos=False):
    super().__init__()
    self.num_frames = num_frames
    self.tubelet_size = tubelet_size
    self.in_chans = in_chans
    self.emb_dim = emb_dim
    self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=tubelet_size, stride=tubelet_size)

  def forward(self, x):
    x = x.permute(0, 2, 1)
    x = self.patch_embed(x)
    x = x.permute(0, 2, 1)
    return x


def generate_mask_matrix(npatch, nwindow):
  """Upstream's frame-causal mask [1, 1, nwindow * npatch, nwindow * npatch]: a token sees every token of its own frame and of the frames before."""
  zeros = torch.zeros(npatch, npatch)
  ones = torch.ones(npatch, npatch)
  rows = []
  for i in range(nwindow):
    row = torch.cat([ones] * (i + 1) + [zeros] * (nwindow - i - 1), dim=1)
    rows.append(row)
  mask = torch.cat(rows, dim=0).unsqueeze(0).unsqueeze(0)
  return mask


class FeedForward(nn.Module):
  """Upstream's pre-norm MLP block: LayerNorm, Linear, GELU, Dropout, Linear, Dropout."""

  def __init__(self, dim, hidden_dim, dropout=0.):
    super().__init__()
    self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

  def forward(self, x):
    return self.net(x)


class Attention(nn.Module):
  """
  Upstream's pre-norm multi-head attention with the frame-causal mask.

  GETS:    dim, heads, dim_head, dropout as upstream; num_patches, num_frames -- the mask's size (upstream: module globals NUM_PATCHES,
           NUM_FRAMES set by ViTPredictor).
  DOES:    softmax(q k^T / sqrt(dim_head)) v with -inf where the mask is 0, as upstream (explicit matmuls, not SDPA).
  RETURNS: forward: tokens [B, T, dim] (T <= num_frames * num_patches; a window of fewer frames uses the mask's top-left corner) -> [B, T, dim].
  """

  def __init__(self, dim, heads=8, dim_head=64, dropout=0., num_patches=1, num_frames=1):
    super().__init__()
    inner_dim = dim_head * heads
    project_out = not (heads == 1 and dim_head == dim)
    self.heads = heads
    self.scale = dim_head ** -0.5
    self.norm = nn.LayerNorm(dim)
    self.attend = nn.Softmax(dim=-1)
    self.dropout = nn.Dropout(dropout)
    self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
    self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()
    self.register_buffer("bias", generate_mask_matrix(num_patches, num_frames), persistent=False)  # upstream: generate_mask_matrix(NUM_PATCHES, NUM_FRAMES).to('cuda'), not in the state dict either

  def forward(self, x):
    B, T, C = x.size()
    x = self.norm(x)
    qkv = self.to_qkv(x).chunk(3, dim=-1)
    q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
    dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
    dots = dots.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))  # causal over frames
    attn = self.attend(dots)
    attn = self.dropout(attn)
    out = torch.matmul(attn, v)
    out = rearrange(out, 'b h n d -> b n (h d)')
    return self.to_out(out)


class Transformer(nn.Module):
  """Upstream's Transformer: depth x (attention + residual, MLP + residual), then a final LayerNorm."""

  def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., num_patches=1, num_frames=1):
    super().__init__()
    self.norm = nn.LayerNorm(dim)
    self.layers = nn.ModuleList([])
    for _ in range(depth):
      self.layers.append(nn.ModuleList([Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout, num_patches=num_patches, num_frames=num_frames),
                                        FeedForward(dim, mlp_dim, dropout=dropout)]))

  def forward(self, x):
    for attn, ff in self.layers:
      x = attn(x) + x
      x = ff(x) + x
    return self.norm(x)


class ViTPredictor(nn.Module):
  """
  Upstream's ViTPredictor (conf/predictor/vit.yaml: depth 6, heads 16, mlp_dim 2048, dropout 0.1, emb_dropout 0, pool 'mean').

  GETS:    num_patches -- tokens per frame (196); num_frames -- frames per window (num_hist 3); dim -- numbers per token (384 visual + 10
           action here); depth, heads, mlp_dim, dim_head, dropout, emb_dropout; pool (checked, unused, as upstream).
  DOES:    adds a learned position embedding (one per token of the window, randn init), then the frame-causal transformer.
  RETURNS: forward: tokens [B, frames * num_patches, dim] (frames <= num_frames) -> [B, frames * num_patches, dim]; token block f is the
           prediction of frame f + 1.
  """

  def __init__(self, *, num_patches, num_frames, dim, depth, heads, mlp_dim, pool='cls', dim_head=64, dropout=0., emb_dropout=0.):
    super().__init__()
    assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
    self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * (num_patches), dim))  # dim for the pos encodings
    self.dropout = nn.Dropout(emb_dropout)
    self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout, num_patches=num_patches, num_frames=num_frames)
    self.pool = pool

  def forward(self, x):  # x: (b, window_size * H/patch_size * W/patch_size, dim)
    b, n, _ = x.shape
    x = x + self.pos_embedding[:, :n]
    x = self.dropout(x)
    x = self.transformer(x)
    return x


class VWorldModel(nn.Module):
  """
  Upstream's VWorldModel with concat_dim 1, no decoder and no proprio encoder.

  GETS:    image_size -- frames in (224); num_hist -- frames the predictor sees (3); num_pred -- frames predicted ahead (1, the only value
           upstream supports); encoder (DinoV2Encoder), action_encoder (ProprioceptiveEmbedding), predictor (ViTPredictor); action_dim --
           the action encoder's emb_dim (10); concat_dim -- 1: the action embedding appended to every patch token (upstream's setting);
           num_action_repeat (1); train_encoder (False: frozen, as upstream), train_predictor (True); encoder_image_size -- the size
           DINOv2 gets (None: upstream's (image_size // 16) * 14 = 196 for 224; ours for ARC: 224, the frames as drawn, no resize).
  DOES:    encode: frames resized to encoder_image_size (upstream's encoder_transform, bilinear and antialiased; left out when the frames
           already have that size), DINOv2 patch tokens, each with the frame's action embedding appended. predict: the predictor over a window. forward: the
           training loss of upstream (teacher forcing): frames 0..num_hist-1 predict frames num_pred..num_hist, MSE on the visual numbers
           (the action numbers left out), targets detached.
  RETURNS: see each method.
  """

  def __init__(self, image_size, num_hist, num_pred, encoder, action_encoder, predictor, action_dim=0, concat_dim=1, num_action_repeat=1,
               train_encoder=False, train_predictor=True, encoder_image_size=None):
    super().__init__()
    if concat_dim != 1:
      raise ValueError("only concat_dim 1 (the action appended to every patch token, upstream's setting) is ported")
    self.num_hist = num_hist
    self.num_pred = num_pred
    self.encoder = encoder
    self.action_encoder = action_encoder
    self.predictor = predictor
    self.train_encoder = train_encoder
    self.train_predictor = train_predictor
    self.num_action_repeat = num_action_repeat
    self.action_dim = action_dim * num_action_repeat
    self.emb_dim = self.encoder.emb_dim + self.action_dim * concat_dim
    self.concat_dim = concat_dim
    if predictor.pos_embedding.shape[-1] != self.emb_dim:
      raise ValueError(f"predictor dim {predictor.pos_embedding.shape[-1]} != encoder {self.encoder.emb_dim} + action {self.action_dim}")
    if not train_encoder:  # upstream train.py: the encoder's parameters get no gradient
      for param in self.encoder.parameters():
        param.requires_grad = False
    if not train_predictor:
      for param in self.predictor.parameters():
        param.requires_grad = False

    if encoder_image_size is None:  # upstream
      decoder_scale = 16  # from vqvae
      num_side_patches = image_size // decoder_scale
      encoder_image_size = num_side_patches * encoder.patch_size
    self.encoder_image_size = encoder_image_size
    if self.encoder_image_size == image_size:  # the frames already have DINOv2's size (upstream's identity transform for non-DINO encoders)
      self.encoder_transform = lambda x: x
    else:
      self.encoder_transform = transforms.Compose([transforms.Resize(self.encoder_image_size)])  # bilinear, antialiased (torchvision >= 0.17, upstream 0.18)
    num_patches = (self.encoder_image_size // encoder.patch_size) ** 2
    if predictor.pos_embedding.shape[1] % num_patches:
      raise ValueError(f"predictor positions {predictor.pos_embedding.shape[1]} are not whole frames of {num_patches} patches")
    self.emb_criterion = nn.MSELoss()

  def encode(self, obs, act):
    """
    GETS:    obs -- frames [b, t, 3, image_size, image_size]; act -- actions [b, t, in_chans], act[:, i] taken in frame i.
    RETURNS: z [b, t, num_patches, 384 + action_dim]: frame i's patch tokens, each with act[:, i]'s embedding appended.
    """
    z_visual = self.encode_obs(obs)
    act_emb = self.encode_act(act)
    act_tiled = repeat(act_emb.unsqueeze(2), "b t 1 a -> b t f a", f=z_visual.shape[2])
    act_repeated = act_tiled.repeat(1, 1, 1, self.num_action_repeat)
    return torch.cat([z_visual, act_repeated], dim=3)

  def encode_act(self, act):
    return self.action_encoder(act)  # (b, num_frames, action_emb_dim)

  def encode_obs(self, obs):
    """
    GETS:    obs -- frames [b, t, 3, image_size, image_size] (upstream: obs["visual"]).
    RETURNS: patch tokens [b, t, num_patches, 384].
    """
    b = obs.shape[0]
    visual = rearrange(obs, "b t ... -> (b t) ...")
    visual = self.encoder_transform(visual)
    visual_embs = self.encoder.forward(visual)
    return rearrange(visual_embs, "(b t) p d -> b t p d", b=b)

  def predict(self, z):
    """
    GETS:    z -- a window [b, t, num_patches, emb_dim], t <= num_hist.
    RETURNS: [b, t, num_patches, emb_dim]: block i is the prediction of the frame after frame i.
    """
    T = z.shape[1]
    z = rearrange(z, "b t p d -> b (t p) d")
    z = self.predictor(z)
    return rearrange(z, "b (t p) d -> b t p d", t=T)

  def forward(self, obs, act):
    """
    GETS:    obs -- frames [b, num_hist + num_pred, 3, image_size, image_size]; act -- actions [b, num_hist + num_pred, in_chans].
    DOES:    upstream's loss without decoder and proprio: z_pred = predict(z of frames 0..num_hist-1), compared with z of frames
             num_pred..num_hist on the visual numbers. Ours, logged only: z_copy_loss, the same error for "the next frame looks like
             this one" (z of frames 0..num_hist-1 as the prediction).
    RETURNS: z_pred [b, num_hist, num_patches, emb_dim], loss (scalar), loss_components {"z_loss", "z_copy_loss", "loss"}.
    """
    loss_components = {}
    z = self.encode(obs, act)
    z_src = z[:, : self.num_hist, :, :]  # (b, num_hist, num_patches, dim)
    z_tgt = z[:, self.num_pred:, :, :]  # (b, num_hist, num_patches, dim)
    z_pred = self.predict(z_src)
    z_loss = self.emb_criterion(z_pred[:, :, :, :-self.action_dim], z_tgt[:, :, :, :-self.action_dim].detach())  # visual numbers only (upstream: visual + proprio; its z_visual_loss is this here)
    loss = z_loss
    loss_components["z_loss"] = z_loss
    with torch.no_grad():
      loss_components["z_copy_loss"] = self.emb_criterion(z_src[:, :, :, :-self.action_dim], z_tgt[:, :, :, :-self.action_dim])
    loss_components["loss"] = loss
    return z_pred, loss, loss_components

  def replace_actions_from_z(self, z, act):
    """Upstream's replace_actions_from_z: write act's embedding [b, t, in_chans] into the action numbers of z [b, t, num_patches, emb_dim], in place; returns z."""
    act_emb = self.encode_act(act)
    act_tiled = repeat(act_emb.unsqueeze(2), "b t 1 a -> b t f a", f=z.shape[2])
    act_repeated = act_tiled.repeat(1, 1, 1, self.num_action_repeat)
    z[..., -self.action_dim:] = act_repeated
    return z

  def rollout(self, obs_0, act):
    """
    Upstream's rollout.

    GETS:    obs_0 -- real frames [b, n, 3, image_size, image_size]; act -- actions [b, n + t, in_chans]: those taken in the n real frames,
             then t more.
    DOES:    encodes the real frames with their actions; then t times: predict from the last num_hist frames, take the newest prediction,
             give it the next action, append it; finally one more prediction.
    RETURNS: z_visual [b, n + t + 1, num_patches, 384] (the real frames, then the imagined ones), z [b, n + t + 1, num_patches, emb_dim].
    """
    num_obs_init = obs_0.shape[1]
    act_0 = act[:, :num_obs_init]
    action = act[:, num_obs_init:]
    z = self.encode(obs_0, act_0)
    t = 0
    inc = 1
    while t < action.shape[1]:
      z_pred = self.predict(z[:, -self.num_hist:])
      z_new = z_pred[:, -inc:, ...]
      z_new = self.replace_actions_from_z(z_new, action[:, t: t + inc, :])
      z = torch.cat([z, z_new], dim=1)
      t += inc
    z_pred = self.predict(z[:, -self.num_hist:])
    z_new = z_pred[:, -1:, ...]  # take only the next pred
    z = torch.cat([z, z_new], dim=1)
    return z[..., :-self.action_dim], z
