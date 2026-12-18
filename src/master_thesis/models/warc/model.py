"""
WARC (Onoda et al. 2026, "How Many Exposures Does a World Model Need?", arXiv:2611.12324), the world model only, ported from
github.com/third-intelligence/WARC (branch paper-v2, CC0): agent/warc_model/model.py (WarcWM) on its backbone
agent/VARC/unified_wm/src/model.py (UnifiedHistWM), with the transformer block of agent/VARC/wm_core/src/policy_model.py
(AdaLNEncoderLayer, SDPASelfAttention) and the rotary embedding of agent/VARC/vit_vendor/vendor/pos_embed.py.

The tile-space baseline: it predicts the next 64 x 64 frame cell by cell (a distribution over the 16 colours of every cell) from
the last 3 frames and the actions, instead of a latent. Parameter names, creation order and arithmetic are upstream's, so a
released WARC checkpoint loads here and a seeded model starts from the same weights. One addition: checkpoint_blocks recomputes
each block in the backward pass instead of storing its activations (the same gradients, less memory: upstream spread its batch
of 516 over 6 GPUs, we train ~640 moves on one).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

PAD_ID = 16  # the "no frame" colour: history slots older than the episode's start
NUM_INPUT_COLORS = 17  # the 16 game colours + PAD_ID
PAD_ACTION = (0, -1, -1)  # the action (id, x, y) between two padded history slots (upstream hist_data.PAD_ACTION)


def rotate_half(x):
  """Rotate each pair of numbers (x1, x2) of the last axis to (-x2, x1) (upstream pos_embed.rotate_half, without einops)."""
  x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
  return torch.stack((-x2, x1), dim=-1).flatten(-2)


class VisionRotaryEmbeddingFast(nn.Module):
  """
  2-D rotary position embedding of the patch grid (upstream pos_embed.VisionRotaryEmbeddingFast with its defaults: freqs_for
  'lang', theta 10000, no_rope 0, ft_seq_len = pt_seq_len).

  GETS:    dim -- half the head dimension; pt_seq_len -- the patch grid's side (32).
  DOES:    the first half of every head rotates with the token's row, the second half with its column.
  RETURNS: forward(t [B, heads, tokens, head_dim]) -> the same, rotated.
  """

  def __init__(self, dim, pt_seq_len=16, theta=10000):
    super().__init__()
    freqs = 1.0 / theta ** (torch.arange(0, dim, 2)[:dim // 2].float() / dim)
    t = torch.arange(pt_seq_len) / pt_seq_len * pt_seq_len
    freqs = torch.einsum("..., f -> ... f", t, freqs).repeat_interleave(2, dim=-1)  # every frequency twice, for the pair it rotates  [side, dim]
    side = freqs.shape[0]
    freqs = torch.cat((freqs[:, None, :].expand(side, side, -1), freqs[None, :, :].expand(side, side, -1)), dim=-1)  # row frequencies, then column frequencies  [side, side, 2 * dim]
    self.register_buffer("freqs_cos", freqs.cos().view(-1, freqs.shape[-1]))  # [tokens, head_dim]
    self.register_buffer("freqs_sin", freqs.sin().view(-1, freqs.shape[-1]))

  def forward(self, t):
    return t * self.freqs_cos + rotate_half(t) * self.freqs_sin


class SDPASelfAttention(nn.Module):
  """
  Multi-head self-attention with rotary positions on queries and keys (upstream arc_vit.MultiHeadSelfAttention's layers with
  policy_model.SDPASelfAttention's forward: torch's scaled_dot_product_attention, scale 1/sqrt(head_dim)).

  GETS:    x [B, tokens, embed_dim].
  RETURNS: [B, tokens, embed_dim].
  """

  def __init__(self, embed_dim, num_heads, max_seq_len, dropout=0.1):
    super().__init__()
    if embed_dim % num_heads != 0:
      raise ValueError("embed_dim must be divisible by num_heads")
    self.embed_dim, self.num_heads, self.head_dim = embed_dim, num_heads, embed_dim // num_heads
    self.scale = self.head_dim ** -0.5
    if self.head_dim % 2 != 0:
      raise ValueError("Rotary embeddings require the head dimension to be even")
    self.qkv = nn.Linear(embed_dim, embed_dim * 3)
    self.proj = nn.Linear(embed_dim, embed_dim)
    self.attn_dropout = nn.Dropout(dropout)
    self.proj_dropout = nn.Dropout(dropout)
    self.rotary = VisionRotaryEmbeddingFast(dim=embed_dim // num_heads // 2, pt_seq_len=int(max_seq_len ** 0.5))

  def forward(self, x):
    batch_size, seq_len, _ = x.shape
    q, k, v = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # each [B, heads, tokens, head_dim]
    context = F.scaled_dot_product_attention(self.rotary(q), self.rotary(k), v, dropout_p=self.attn_dropout.p if self.training else 0.0)
    return self.proj_dropout(self.proj(context.transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)))


class AdaLNEncoderLayer(nn.Module):
  """
  Pre-norm transformer block whose norms are shifted, scaled and gated by the action (adaLN-Zero: the modulation starts at zero,
  so an untrained block is the identity) (upstream policy_model.AdaLNEncoderLayer).

  GETS:    x [B, tokens, embed_dim]; c [B, embed_dim] -- the action condition.
  RETURNS: [B, tokens, embed_dim].
  """

  def __init__(self, embed_dim, num_heads, mlp_dim, dropout, max_seq_len):
    super().__init__()
    self.self_attn = SDPASelfAttention(embed_dim=embed_dim, num_heads=num_heads, max_seq_len=max_seq_len, dropout=dropout)
    self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False)
    self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False)
    self.dropout1 = nn.Dropout(dropout)
    self.linear1 = nn.Linear(embed_dim, mlp_dim)
    self.activation = nn.GELU()
    self.dropout2 = nn.Dropout(dropout)
    self.linear2 = nn.Linear(mlp_dim, embed_dim)
    self.dropout3 = nn.Dropout(dropout)
    self.ada_mod = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim))
    nn.init.zeros_(self.ada_mod[1].weight)
    nn.init.zeros_(self.ada_mod[1].bias)

  def forward(self, x, c):
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada_mod(c).unsqueeze(1).chunk(6, dim=-1)
    h = self.norm1(x) * (1 + scale_a) + shift_a
    x = x + gate_a * self.dropout1(self.self_attn(h))
    h = self.norm2(x) * (1 + scale_m) + shift_m
    return x + gate_m * self.dropout3(self.linear2(self.dropout2(self.activation(self.linear1(h)))))


class WarcWM(nn.Module):
  """
  WARC's world model: the last hist_n frames, embedded jointly per patch_size x patch_size patch, go through depth adaLN blocks
  conditioned on the current action and the hist_n - 1 actions between the frames; a linear head gives every cell 16 colour logits.
  A click (ACTION6) also adds a learned vector to the token of the clicked patch (zero at the start). Upstream UnifiedHistWM +
  WarcWM in one class, with their names.

  GETS:    forward_dynamics(pixel_values [B, 64, 64] -- the current frame, only used without hist_obs; task_ids -- unused (None);
                            action_ids [B] -- the action in the current frame (1..7; 0 = none); action_xs, action_ys [B] -- its click
                            cell (-1 without a click); hist_obs [B, hist_n, 64, 64] long -- the frames, oldest first, the current one
                            last, PAD_ID for slots before the episode's start; hist_action_ids/xs/ys [B, hist_n - 1] -- the actions
                            between them, (0, -1, -1) in padded slots)
  DOES:    one-hot colours x patch embedding (a 3-D convolution over hist_n frames x 2 x 2 cells, in float32) -> 32 x 32 tokens
           -> click marker -> dropout -> blocks with the action condition -> norm -> head, unpatchified to cells.
  RETURNS: logits [B, 16, 64, 64] over the next frame's colour of every cell.
  """

  def __init__(self, *, hist_n=3, image_size=64, num_colors=16, patch_size=2, embed_dim=512, depth=10, num_heads=8, mlp_dim=512, dropout=0.1, num_actions=8,
               checkpoint_blocks=False):
    super().__init__()
    if hist_n < 1:
      raise ValueError(f"hist_n must be >= 1, got {hist_n}")
    self.hist_n, self.image_size, self.num_colors, self.patch_size = int(hist_n), image_size, num_colors, patch_size
    self.patch_grid = image_size // patch_size
    self.seq_length = self.patch_grid ** 2
    self.embed_dim, self.num_actions = embed_dim, num_actions
    self.checkpoint_blocks = checkpoint_blocks  # ours: recompute each block in the backward pass (memory only)
    d = embed_dim
    self.color_embed = nn.Embedding(NUM_INPUT_COLORS, d)
    self.patch_embed3d = nn.Conv3d(d, d, kernel_size=(self.hist_n, patch_size, patch_size), stride=(self.hist_n, patch_size, patch_size), bias=True)
    self.dropout = nn.Dropout(dropout)
    self.action_type_embed = nn.Embedding(num_actions, d)
    self.action_coord_embed_x = nn.Embedding(64, d // 2)
    self.action_coord_embed_y = nn.Embedding(64, d // 2)
    self.w_hist = nn.Linear((self.hist_n - 1) * d, d, bias=False) if self.hist_n >= 2 else None
    self.blocks = nn.ModuleList([AdaLNEncoderLayer(d, num_heads, mlp_dim, dropout, max_seq_len=self.seq_length) for _ in range(depth)])
    self.norm = nn.LayerNorm(d)
    self.head = nn.Linear(d, num_colors * patch_size ** 2)
    nn.init.trunc_normal_(self.color_embed.weight, std=0.02)
    nn.init.trunc_normal_(self.patch_embed3d.weight, std=0.02)
    nn.init.zeros_(self.patch_embed3d.bias)
    nn.init.trunc_normal_(self.action_type_embed.weight, std=0.02)
    nn.init.trunc_normal_(self.action_coord_embed_x.weight, std=0.02)
    nn.init.trunc_normal_(self.action_coord_embed_y.weight, std=0.02)
    if self.w_hist is not None:
      nn.init.zeros_(self.w_hist.weight)
    nn.init.zeros_(self.head.bias)
    self.click_embed = nn.Parameter(torch.zeros(self.patch_size ** 2, self.embed_dim))  # one vector per cell of a patch, zero: the untrained model is the backbone

  def _default_window(self, pixel_values):
    """Without hist_obs: the current frame alone, the older slots PAD_ID and their actions (0, -1, -1)."""
    batch, device, m = pixel_values.size(0), pixel_values.device, max(self.hist_n - 1, 0)
    hist_obs = torch.full((batch, self.hist_n, self.image_size, self.image_size), PAD_ID, dtype=torch.long, device=device)
    hist_obs[:, -1] = pixel_values.long()
    return hist_obs, torch.zeros(batch, m, dtype=torch.long, device=device), torch.full((batch, m), -1, dtype=torch.long, device=device), torch.full((batch, m), -1, dtype=torch.long, device=device)

  def _patch_tokens(self, hist_obs):
    """[B, hist_n, 64, 64] colour indices -> [B, 1024, embed_dim]: the colour embedding folded into the 3-D patch convolution, in float32."""
    with torch.autocast(device_type=hist_obs.device.type, enabled=False):
      weight = torch.einsum("odnyx,cd->ocnyx", self.patch_embed3d.weight.float(), self.color_embed.weight.float())
      one_hot = (hist_obs.long().unsqueeze(-1) == torch.arange(NUM_INPUT_COLORS, device=hist_obs.device)).permute(0, 4, 1, 2, 3).float()  # [B, 17, hist_n, 64, 64]
      x = F.conv3d(one_hot, weight, self.patch_embed3d.bias.float(), stride=self.patch_embed3d.stride)
    return x.squeeze(2).flatten(2).transpose(1, 2)

  def _action_embed(self, action_ids, action_xs, action_ys):
    """Action type embedding, plus the click cell's x and y embeddings (side by side) where there is a click."""
    emb = self.action_type_embed(action_ids.long())
    if action_xs is not None and action_ys is not None:
      valid = (action_xs >= 0).to(emb.dtype).unsqueeze(-1)
      coord = torch.cat([self.action_coord_embed_x(action_xs.clamp(min=0).long()), self.action_coord_embed_y(action_ys.clamp(min=0).long())], dim=-1)
      emb = emb + coord * valid
    return emb

  def _build_condition(self, action_ids, action_xs, action_ys, hist_aid, hist_ax, hist_ay):
    """The blocks' condition: the current action's embedding + w_hist of the earlier actions' embeddings side by side (float32)."""
    c = self._action_embed(action_ids, action_xs, action_ys)
    if self.w_hist is None or hist_aid is None or hist_aid.size(1) == 0:
      return c
    earlier = [self._action_embed(hist_aid[:, k], hist_ax[:, k], hist_ay[:, k]) for k in range(hist_aid.size(1))]
    with torch.autocast(device_type=c.device.type, enabled=False):
      c_hist = self.w_hist(torch.cat(earlier, dim=-1).float())
    return c + c_hist

  def _ffp_logits(self, h):
    """[B, 1024, embed_dim] -> [B, 16, 64, 64]: every token's head output is its patch's 2 x 2 cells x 16 colours."""
    batch, p, g = h.size(0), self.patch_size, self.patch_grid
    logits = self.head(h).reshape(batch, g, g, p, p, self.num_colors).permute(0, 1, 3, 2, 4, 5).reshape(batch, self.image_size, self.image_size, self.num_colors)
    return logits.permute(0, 3, 1, 2)

  def add_click_embed(self, x, action_xs, action_ys):
    """Add click_embed[cell] to the token of the clicked patch of every sample with a click (x = column, y = row)."""
    if action_xs is None or action_ys is None:
      return x
    valid = (action_xs >= 0) & (action_ys >= 0)
    xs, ys = action_xs.clamp(min=0).long(), action_ys.clamp(min=0).long()
    p, g = self.patch_size, self.patch_grid
    token, cell = (ys // p) * g + (xs // p), (ys % p) * p + (xs % p)
    add = self.click_embed[cell] * valid.to(self.click_embed.dtype).unsqueeze(-1)
    return x.index_put((torch.arange(x.size(0), device=x.device), token), add.to(x.dtype), accumulate=True)

  def forward_dynamics(self, pixel_values, task_ids, action_ids, action_xs=None, action_ys=None, attention_mask=None, hist_obs=None, hist_action_ids=None,
                       hist_action_xs=None, hist_action_ys=None):
    if attention_mask is not None:
      raise ValueError("WARC does not take an attention mask")
    if pixel_values.dim() != 3:
      raise ValueError("`pixel_values` must be (batch, 64, 64).")
    if hist_obs is None:
      hist_obs, hist_action_ids, hist_action_xs, hist_action_ys = self._default_window(pixel_values)
    x = self.dropout(self.add_click_embed(self._patch_tokens(hist_obs), action_xs, action_ys))
    c = self._build_condition(action_ids, action_xs, action_ys, hist_action_ids, hist_action_xs, hist_action_ys)
    for block in self.blocks:
      x = checkpoint(block, x, c, use_reentrant=False) if self.checkpoint_blocks and self.training else block(x, c)
    return self._ffp_logits(self.norm(x))

  def forward(self, *args, **kwargs):
    return {"ffp_logits": self.forward_dynamics(*args, **kwargs)}
