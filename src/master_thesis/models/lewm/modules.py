import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

def modulate(x, shift, scale):
    """AdaLN-zero modulation = LayerNorm but the parameters come again form a condition vector, so n an action-conditioned world model, different actions can produce different scaling and shifting parameters, even when the input observation is identical"""
    return x * (1 + scale) + shift

class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""
    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        # sample random projections
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean() # average over projections and time
    
class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True, mask=None):
        """
        x : (B, T, D)
        mask : optional (T, T) bool, True where a token (row) may attend to another (column); use with causal=False
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)

class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditionin, causal attention over time - has history, predicts next CLS, latent predictor = 6x ConditionalBlock"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout) # communication between the 64 patches, later in the predictor we limit this to just its neighbours (3x3)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)                       # mlp for each of the patches by itself
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)          
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))  # getting the shift, scale, gate parameters for adaLN-zero 

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (self.adaLN_modulation(c).chunk(6, dim=-1))
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(self, x, c=None):

        if hasattr(self, "input_proj"):
            x = self.input_proj(x)

        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)

        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)

        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        return x

class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (B, T, D)
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x

class SpatialConditionalBlock(ConditionalBlock):
    """Transformer block with AdaLN-zero conditionin, spatial attention - has no history, predicts next grid (64x768), Grid predictor = 6x SpatialConditionalBlock""" # Why 768? ,  We need to add history later, to see things moving on top of each other

    def forward(self, x, c, mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), causal=False, mask=mask)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class GridPredictor(nn.Module):
    """
    The patch world model imagines the 8x8 grid of the encoder's patch tokens one move ahead - used to be able to attend to details.

    GETS:    which encoder output to read (layer 6; 16 x 16 patch tokens of 192 numbers), how many patch tokens per side make one place
             (stack: 2 = 2 x 2 tokens, today's 64 places of 8 x 8 cells; 1 = every token is a place, the scaled model's 1,024 places of 2 x 2 cells
             at 32 x 32 tokens), the size of the network (slot_dim, width, depth, heads, dim_head, mlp_dim), the size of the action latent
             (cond_dim), how many frames it sees (num_frames: the current one and up to num_frames - 1 before it, as the latent predictor's
             history), whether it also has the change output (change_output, extensions.grid_change), how the history goes in (fold_history)
             and whether the blocks are recomputed in the backward pass (checkpoint_blocks: the same gradients, less memory, as WARC's port).
    DOES:    stack() creates the grid that is predicted and that the planner compares: one place per stack x stack patch tokens, their tokens side by side, normalised - done to save computation during attention
             forward() predicts how every place changes after a move: full attention between all places to see information from far away; Predictor starts as "nothing changes" and learns only the changes.
             The history, two ways:
               fold_history false -- every frame's places are their own tokens (num_frames x places tokens), a token sees its own frame and
                                     the earlier ones; one condition per frame (its move)
               fold_history true  -- as WARC (models/warc: its patch convolution over hist_n frames): per place the num_frames frames' readings
                                     side by side (frames missing before the start: a learned pad) become ONE token, so attention runs over the
                                     places only; one condition per sample: the move + w_hist of the earlier moves (WARC's names; zero at the start)
             change_rate (kept by the training step) says how often each place changes, so the planner can turn down clocks such as the step bar.
             With change_output, forward(..., with_change=True) also says per place whether it changes in this move (one logit), which training
             grades against the frames; the planner doesn't use it.
    RETURNS: (forward) the grid after the move [N, places, stack^2 * token_dim] (today [N, 64, 768]); with with_change also the change logits [N, places].
    """




    def __init__(self, *, token_dim=192, layer=6, patches=16, slot_dim=64, width=256, depth=6, heads=8, dim_head=32, mlp_dim=1024, cond_dim=192, num_frames=1,
                 dropout=0.0, change_output=False, stack=2, fold_history=False, checkpoint_blocks=False):
        super().__init__()
        self.layer, self.patches, self.token_dim, self.num_frames = layer, patches, token_dim, num_frames
        self.stack_side, self.fold_history, self.checkpoint_blocks = stack, fold_history, checkpoint_blocks
        self.quarters = stack * stack  # patch tokens per place: 4 (2 x 2), or 1 when every token is a place
        self.tokens = (patches // stack) ** 2  # places: 64 grid tokens; 1,024 for the scaled model
        self.slot = nn.Linear(token_dim, slot_dim)  # one layer that reads each of the four patch tokens of a place, with the same weights for all four. An object then looks the same whichever quarter it sits in
        self.join = nn.Linear((num_frames if fold_history else 1) * self.quarters * slot_dim, width)  # joins the four 64-number readings into one 256-number vector per place. Its weights are different for each quarter, so which quarter held what is kept; folded also for each frame
        self.position = nn.Parameter(torch.randn(1, self.tokens, width) * 0.02)  # per place
        self.condition = nn.Linear(cond_dim, width)  # turns the move's action latent 192 into the 256-number condition c that each block's AdaLN reads
        self.blocks = nn.ModuleList([SpatialConditionalBlock(width, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]) # the 6 blocks, each with attention over places plus an MLP, steered by c
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, self.quarters * token_dim)
        self.change_out = nn.Linear(width, 1) if change_output else None  # per place: does it change in this move (extensions.grid_change); zero at the start (p = 0.5 everywhere)
        if not fold_history:
            self.frame_position = nn.Parameter(torch.randn(1, num_frames, 1, width) * 0.02)  # per frame of the history
        self.mixers = nn.ModuleList([nn.Conv2d(width, width, 3, padding=1, groups=width) for _ in range(depth)])  # one 3×3 convolution per block, run over the 8×8 arrangement of places, meant as an additional bias towards local effects, didnt have any effect, kept for legacy functionality - can be removed if no models loaded
        for module in (self.out, *self.mixers, *([self.change_out] if change_output else [])):  # zero at the start: "nothing changes"
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        if fold_history:  # WARC's padding and action history (models/warc: PAD_ID, PAD_ACTION, w_hist)
            self.pad = nn.Parameter(torch.randn(self.quarters * slot_dim) * 0.02)  # the reading of a frame missing from the history (before the start)
            self.pad_action = nn.Parameter(torch.randn(cond_dim) * 0.02)  # the move in such a frame
            self.w_hist = nn.Linear((num_frames - 1) * cond_dim, width, bias=False) if num_frames >= 2 else None  # the earlier moves side by side -> added to the condition
            if self.w_hist is not None:
                nn.init.zeros_(self.w_hist.weight)  # as WARC: at the start only the current move conditions
        self.register_buffer("mean", torch.zeros(self.quarters * token_dim))
        self.register_buffer("std", torch.ones(self.quarters * token_dim))
        self.register_buffer("change_rate", torch.zeros(self.tokens))

    def stack(self, patch_tokens):
        """
        turns the encoder's patch tokens into the grid's places: 256 tokens -> 64 places 8x8 x (2×2); with stack 1 every token is a place
        GETS:    patch_tokens -- [N, patches * patches, token_dim] (row by row, without the CLS token).
        RETURNS: the normalised grid [N, (patches / stack)^2, stack^2 * token_dim]: per stack x stack block its tokens side by side (top-left,
                 top-right, bottom-left, bottom-right), the blocks row by row.
        """
        side, k = self.patches // self.stack_side, self.stack_side
        blocks = patch_tokens.reshape(-1, side, k, side, k, self.token_dim).permute(0, 1, 3, 2, 4, 5).reshape(-1, side * side, k * k * self.token_dim)
        return (blocks - self.mean) / self.std

    def forward(self, grids, act_emb, with_change=False, every_frame=False):
        """
        the last T frames' grids + the moves taken in them → the grid after the last move
        GETS:    grids -- normalised grids [N, T, places, stack^2 * token_dim] (today [N, T, 64, 768]) of T <= num_frames frames, oldest first, real
                 or imagined; act_emb -- the action latents of the moves taken in them [N, T, cond_dim]; with_change -- also return the change
                 logits (needs change_output); every_frame -- answer at every frame, not only the last: at frame t from frames 0..t (a frame only
                 looks back), so one pass answers from 1, 2, ..., T frames, as DINO-WM and LeWM train every history length at once (the grid
                 change loss; not with fold_history, where every move is its own sample).
        RETURNS: the grid after the last frame's move [N, places, stack^2 * token_dim]; with with_change also per place the logit of "changes in this
                 move" [N, places]. With every_frame both get a frame axis: [N, T, places, stack^2 * token_dim] and [N, T, places], entry t for frame t's move.
        """
        count, frames = grids.shape[:2]
        readings = self.slot(grids.unflatten(-1, (self.quarters, self.token_dim))).flatten(-2)  # each place's numbers split back into its quarters (the order stack made: TL, TR, BL, BR), the same layer reads each quarter  [N, T, places, quarters * slot_dim]
        if self.fold_history:  # WARC: the frames of the history go into one token per place
            if every_frame:
                raise ValueError("every_frame needs the frames as tokens (fold_history false); folded, give every move its own sample")
            missing = self.num_frames - frames  # frames the history lacks (fewer real frames so far): WARC's PAD, oldest first
            if missing < 0:
                raise ValueError(f"the grid predictor sees at most {self.num_frames} frames, got {frames}")
            readings = torch.cat([self.pad.expand(count, missing, self.tokens, -1), readings], dim=1)  # [N, num_frames, places, quarters * slot_dim]
            x = self.join(readings.permute(0, 2, 1, 3).flatten(-2)) + self.position  # per place its frames side by side, merged with frame- and quarter-specific weights  [N, places, width]
            c = self.condition(act_emb[:, -1])  # the move whose result is predicted  [N, width]
            if self.w_hist is not None:  # + the earlier moves (between the frames of the history), missing ones padded
                c = c + self.w_hist(torch.cat([self.pad_action.expand(count, missing, -1), act_emb[:, :-1]], dim=1).flatten(1))
            c, mask, frames = c[:, None], None, 1  # one condition for all places; the tokens are one "frame" of places
        else:
            x = self.join(readings) + self.position[:, None]  # merged into one vector per place, with quarter-specific weights
            x = (x + self.frame_position[:, :frames]).flatten(1, 2)  # [N, T x 64, width], one vector per frame, added to all 64 places of that frame
            c = self.condition(act_emb)[:, :, None].expand(-1, -1, self.tokens, -1).flatten(1, 2)  # every token of a frame gets its frame's move
            frame = torch.arange(frames, device=x.device).repeat_interleave(self.tokens)
            mask = frame[None, :] <= frame[:, None]  # a token sees its own frame and the earlier ones
        side = self.patches // self.stack_side
        for mixer, block in zip(self.mixers, self.blocks):
            places = x.reshape(count * frames, side, side, -1).permute(0, 3, 1, 2)  # [N x T, width, 8, 8]
            x = x + mixer(places).permute(0, 2, 3, 1).reshape(count, frames * self.tokens, -1)  # each token adds what its 8 neighbours hold
            x = checkpoint(block, x, c, mask, use_reentrant=False) if self.checkpoint_blocks and self.training else block(x, c, mask)  # checkpoint: recomputed in the backward pass (memory only)
        last = self.norm(x).unflatten(1, (frames, self.tokens))  # [N, T, places, width]: at every frame, read from it and the earlier frames (folded: T = 1)
        if not every_frame:  # [N, 64, width] keep only the last frame's 64 tokens; that frame's move is the one we predict the result of
            last, grids = last[:, -1], grids[:, -1]
        next_grid = grids + self.out(last) # for each place, the change of its four patch tokens added to the real input grid of the last frame. This is the "learn only the changes"
        if with_change:
            return next_grid, self.change_out(last).squeeze(-1)  # [N, 64, 768], [N, 64]: read from the same 64 place vectors as the next grid
        return next_grid


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)

class ARPredictor(nn.Module):
    """Autoregressive predictor predicting the CLS token, used to teach the embeddings"""

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, d)
        c: (B, T, act_dim)
        """
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        x = self.transformer(x, c)
        return x
