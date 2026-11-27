import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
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
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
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
    """ConditionalBlock whose attention sees every token (the tokens are places in one frame, not moments in time), or the tokens a mask
    allows (GridPredictor: places of the same and earlier frames)"""

    def forward(self, x, c, mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), causal=False, mask=mask)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class PatchGridPredictor(nn.Module):
    """
    The patch channel (training/lewm.py extensions.patch_channel): the 8 x 8 grid of the frozen encoder's patch tokens one move ahead.
    The ViT's CLS token drops the changers while its patch tokens hold them (eval/changer_diagnostics.py: rotator AP 0.998 in layer 6 on
    levels no model trained on, chance in the CLS token), so the planner gets this grid next to the state latent.

    GETS (constructor): token_dim -- numbers per patch token (the ViT width); layer -- which ViT layer's patch tokens (hidden_states index);
             patches -- patch tokens per side (16 for 224 / 14); slot_dim -- what the shared slot layer keeps of each patch token; width,
             depth, heads, dim_head, mlp_dim -- the transformer over the 64 grid tokens; cond_dim -- size of the state and action latents.
    DOES:    each grid token stacks the 2 x 2 patch tokens under it (768 numbers, nothing averaged, so nothing lost); forward reads each
             of its four patch tokens with one shared linear layer (a rotator reads alike in every slot), joins them to the width, adds
             a learned position per token, runs blocks with attention between all 64 tokens, each conditioned (AdaLN-zero) on the
             source model's state latent and the action latent, and adds the predicted change (zero at the start: "nothing changes").
             mean / std normalise the stacked tokens per number, change_rate is how often each grid token changes from one move to the
             next (both set from training frames by training/lewm.py before training; the planner can weigh tokens by 1 - change_rate).
    """

    def __init__(self, *, token_dim=192, layer=6, patches=16, slot_dim=64, width=256, depth=4, heads=8, dim_head=32, mlp_dim=1024, cond_dim=192, dropout=0.0):
        super().__init__()
        self.layer, self.patches, self.token_dim = layer, patches, token_dim
        self.tokens = (patches // 2) ** 2
        self.slot = nn.Linear(token_dim, slot_dim)
        self.join = nn.Linear(4 * slot_dim, width)
        self.position = nn.Parameter(torch.randn(1, self.tokens, width) * 0.02)
        self.condition = nn.Linear(2 * cond_dim, width)
        self.blocks = nn.ModuleList([SpatialConditionalBlock(width, heads, dim_head, mlp_dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 4 * token_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("mean", torch.zeros(4 * token_dim))
        self.register_buffer("std", torch.ones(4 * token_dim))
        self.register_buffer("change_rate", torch.zeros(self.tokens))  # per grid token: how often it changes from one move to the next in training data (a clock like the energy bar ~1)

    def stack(self, patch_tokens):
        """
        GETS:    patch_tokens -- [N, patches * patches, token_dim] (row by row, without the CLS token).
        RETURNS: the normalised grid [N, (patches / 2)^2, 4 * token_dim]: per 2 x 2 block its tokens side by side (top-left, top-right,
                 bottom-left, bottom-right).
        """
        side = self.patches // 2
        blocks = patch_tokens.reshape(-1, side, 2, side, 2, self.token_dim).permute(0, 1, 3, 2, 4, 5).reshape(-1, side * side, 4 * self.token_dim)
        return (blocks - self.mean) / self.std

    def forward(self, grid, emb, act_emb):
        """
        GETS:    grid -- the normalised grid [N, tokens, 4 * token_dim]; emb -- the state latent there [N, cond_dim]; act_emb -- the action
                 latent of the move [N, cond_dim].
        RETURNS: the grid after the move [N, tokens, 4 * token_dim].
        """
        x = self.join(self.slot(grid.unflatten(-1, (4, self.token_dim))).flatten(-2)) + self.position
        c = self.condition(torch.cat([emb, act_emb], dim=-1))[:, None].expand(-1, x.shape[1], -1)
        for block in self.blocks:
            x = block(x, c)
        return grid + self.out(self.norm(x))


class GridEnsemble(nn.Module):
    """
    The self-playing agent's uncertainty (training/self_play.py M2; training/lewm.py extensions.patch_ensemble): `count` small
    PatchGridPredictors, each trained on its own random half of the windows to predict the grid one move ahead from the real grid,
    the real state latent and the action (everything detached: they only measure what the model knows). Where they agree on an imagined
    move its outcome is known; where they disagree the model has not seen anything like it (Plan2Explore, Sekar et al. 2020:
    disagreement approximates the information a real try would bring).

    GETS (constructor): count -- members; the rest as PatchGridPredictor (smaller: each member is a cheap one-move model).
    RETURNS: (forward) the members' next grids [count, N, tokens, 4 * token_dim] for grids [N, tokens, 4 * token_dim] and state and
             action latents [N, cond_dim] (normalised as the patch predictor's grids).
    """

    def __init__(self, *, count=4, token_dim=192, layer=6, patches=16, slot_dim=32, width=128, depth=2, heads=4, dim_head=32, mlp_dim=512, cond_dim=192):
        super().__init__()
        self.members = nn.ModuleList([PatchGridPredictor(token_dim=token_dim, layer=layer, patches=patches, slot_dim=slot_dim, width=width, depth=depth, heads=heads,
                                                         dim_head=dim_head, mlp_dim=mlp_dim, cond_dim=cond_dim) for _ in range(count)])

    def forward(self, grid, emb, act_emb):
        return torch.stack([member(grid, emb, act_emb) for member in self.members])


class GridPredictor(PatchGridPredictor):
    """
    B1 (training/lewm.py extensions.grid_predictor): ONE predictor for the state latent and the 8 x 8 grid of the frozen encoder's patch
    tokens together. In Stage A (PatchGridPredictor) the grid predictor read the source model's imagined latent, but the latent was
    imagined without the grid: after a step onto a rotator the grid can show the key change, the latent cannot. Here both are tokens of
    one transformer, so the latent's prediction can attend to the places where the changers are.

    GETS (constructor): as PatchGridPredictor (depth is the number of blocks), plus num_frames -- most frames it attends to (the history
             size); cond_dim -- size of the state latent and of the action latent; condition_on_latent -- condition every token on its
             frame's state latent and action latent (True), or on the action latent alone (False, the first B1 run).
    DOES:    per frame 65 tokens: the 64 grid tokens, read as in PatchGridPredictor (one shared slot layer per stacked patch token,
             joined, a learned position per place), and one global token (the state latent through a linear layer, with a learned
             position of its own); every token also gets a learned position of its frame. Each block lets every token attend to all
             tokens of its own and of earlier frames (causal over frames, all places within a frame), conditioned (AdaLN-zero) on its
             frame's action latent, with condition_on_latent together with its state latent as in PatchGridPredictor. Why the latent:
             a move changes only the tiles at and next to the player, so a tile needs to know where the player is; with the action
             alone it has to find that out by attention, and the first B1 run learned an average over the moves instead (its imagined
             grid changed alike for all four moves at 10k and 20k; the ladder later showed the cause was the latent loss swamping the
             shared network, not the conditioning). The last frame's tokens give the next frame as changes of its grid and of its
             latent (zero at the start: "nothing changes"). mean / std / change_rate as in PatchGridPredictor.
             global_token False (grid only): no global token and no state latent anywhere, per frame only the 64 grid tokens, conditioned
             on the move alone; the state is the grid (the latent is passed and returned as None). local_mixing: before every block each
             grid token adds a depthwise 3 x 3 convolution of its 8 neighbours' tokens (zero at the start), so a token sees directly what
             lies next to it (a move takes the player into a neighbouring tile); attention still reaches every token for far effects.
    """

    def __init__(self, *, token_dim=192, layer=6, patches=16, slot_dim=64, width=256, depth=6, heads=8, dim_head=32, mlp_dim=1024, cond_dim=192, num_frames=3,
                 condition_on_latent=False, global_token=True, local_mixing=False, dropout=0.0):
        super().__init__(token_dim=token_dim, layer=layer, patches=patches, slot_dim=slot_dim, width=width, depth=depth, heads=heads, dim_head=dim_head,
                         mlp_dim=mlp_dim, cond_dim=cond_dim, dropout=dropout)
        if condition_on_latent and not global_token:
          raise ValueError("GridPredictor: condition_on_latent needs the global token (grid only has no state latent)")
        self.num_frames, self.condition_on_latent, self.global_token, self.local_mixing = num_frames, condition_on_latent, global_token, local_mixing
        self.per_frame = self.tokens + int(global_token)  # tokens per frame: 64 (+ 1 global)
        if not condition_on_latent:
          self.condition = nn.Linear(cond_dim, width)  # the action latent alone (the parent's condition layer reads state latent + action latent)
        if global_token:
          self.global_in = nn.Linear(cond_dim, width)
          self.global_position = nn.Parameter(torch.randn(1, 1, width) * 0.02)
          self.global_out = nn.Linear(width, cond_dim)
          nn.init.zeros_(self.global_out.weight)
          nn.init.zeros_(self.global_out.bias)
        self.frame_position = nn.Parameter(torch.randn(1, num_frames, 1, width) * 0.02)
        if local_mixing:
          self.mixers = nn.ModuleList([nn.Conv2d(width, width, 3, padding=1, groups=width) for _ in range(depth)])  # depthwise 3 x 3 over the token grid
          for mixer in self.mixers:
            nn.init.zeros_(mixer.weight)
            nn.init.zeros_(mixer.bias)

    def forward(self, grids, latents, act_emb):
        """
        GETS:    grids -- normalised grids [N, T, tokens, 4 * token_dim] of T <= num_frames frames, real or imagined; latents -- the state
                 latents of the same frames [N, T, cond_dim] (None for grid only); act_emb -- the action latents of the moves taken in them
                 [N, T, cond_dim].
        RETURNS: the grid [N, tokens, 4 * token_dim] and the state latent [N, cond_dim] after the last frame's move (None for grid only).
        """
        count, frames = grids.shape[:2]
        x = self.join(self.slot(grids.unflatten(-1, (4, self.token_dim))).flatten(-2)) + self.position[:, None]  # [N, T, 64, width]
        if self.global_token:
            x = torch.cat([x, self.global_in(latents)[:, :, None] + self.global_position[:, None]], dim=2)  # [N, T, 65, width]
        x = (x + self.frame_position[:, :frames]).flatten(1, 2)  # [N, T x per_frame, width], frame by frame
        c = self.condition(torch.cat([latents, act_emb], dim=-1) if self.condition_on_latent else act_emb)  # [N, T, width]: per frame its move (and state latent)
        c = c[:, :, None].expand(-1, -1, self.per_frame, -1).flatten(1, 2)  # every token of a frame gets its frame's condition
        frame = torch.arange(frames, device=x.device).repeat_interleave(self.per_frame)
        mask = frame[None, :] <= frame[:, None]  # a token sees its own frame and the earlier ones
        side = self.patches // 2
        for number, block in enumerate(self.blocks):
            if self.local_mixing:  # each grid token adds what its 8 neighbours hold (the global token is left out)
                tokens = x.unflatten(1, (frames, self.per_frame))
                places = tokens[:, :, :self.tokens].reshape(count * frames, side, side, -1).permute(0, 3, 1, 2)  # [N x T, width, 8, 8]
                mixed = self.mixers[number](places).permute(0, 2, 3, 1).reshape(count, frames, self.tokens, -1)
                x = torch.cat([tokens[:, :, :self.tokens] + mixed, tokens[:, :, self.tokens:]], dim=2).flatten(1, 2)
            x = block(x, c, mask)
        last = self.norm(x).unflatten(1, (frames, self.per_frame))[:, -1]  # the last frame's tokens [N, per_frame, width]
        next_grid = grids[:, -1] + self.out(last[:, :self.tokens])
        return next_grid, (latents[:, -1] + self.global_out(last[:, self.tokens]) if self.global_token else None)


class GridInverseDynamics(nn.Module):
    """
    GETS (constructor): grid_dim -- numbers per grid token (4 x 192: 2 x 2 patch tokens stacked); hidden -- width; actions -- classes (7).
    DOES:    names the move between two grids: per grid token an MLP on its content and its change [grid_t, grid_t+1 - grid_t], pooled over the 64
             tokens by max and mean (a move changes few places; the max finds them). Trained together with a grid loss that reaches the
             encoder (training/lewm.py loss.patch.inverse_weight), it makes the grid's change show which move was made, so the encoder
             cannot make the grid static to make it trivially predictable (LeWAM, arXiv 2610.12818: action supervision as anti-collapse anchor).
    RETURNS: (forward) action logits [..., actions] for grids before and after [..., 64, grid_dim].
    """

    def __init__(self, *, grid_dim=768, hidden=256, actions=7):
        super().__init__()
        self.tokens = nn.Sequential(nn.Linear(2 * grid_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.out = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, actions))

    def forward(self, grid, next_grid):
        hidden = self.tokens(torch.cat([grid, next_grid - grid], dim=-1))  # [..., 64, hidden]
        return self.out(torch.cat([hidden.max(dim=-2).values, hidden.mean(dim=-2)], dim=-1))


class GridEncoder(nn.Module):
    """
    A small CNN on the colour grid itself, the encoder of the factor channel (models/lewm/jepa.py encode_factors): the discovered
    factors are exact grid content (a symbol's outline, a refill, the energy bar), which the grid shows directly, so it needs no ViT.

    GETS:    colours -- grid colours (16 in ARC); output_dim -- size of the factor latent; hidden -- width of the last hidden layer.
    DOES:    one-hot 64 x 64 grid -> four convolutions (16 x 16, 8 x 8, 4 x 4) -> MLP, as the latent + pixels network of
             training/factor_discovery.py.
    RETURNS: (forward) grids [N, 4096] colour indices -> factor latents [N, output_dim].
    """

    def __init__(self, colours=16, output_dim=32, hidden=512):
        super().__init__()
        self.colours = colours
        self.net = nn.Sequential(nn.Conv2d(colours, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 4, stride=4), nn.GELU(),
                                 nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Flatten(), nn.Linear(128 * 16, hidden), nn.GELU(), nn.Linear(hidden, output_dim))

    def forward(self, grids):
        return self.net(F.one_hot(grids.long().reshape(-1, 64, 64), self.colours).permute(0, 3, 1, 2).float())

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
    """Autoregressive predictor for next-step embedding prediction."""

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
