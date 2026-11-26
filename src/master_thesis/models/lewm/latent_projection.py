"""
Latent Projection (Jang & Ryoo 2026, "Latent Projection for Latent Planning", arXiv:2610.26979; code github.com/yjang43/lp2,
module.py NormalDrift and cost.py LP2GoalMSE, mirrored here): a frozen LeWM's planning cost restricted to the latent directions
its dynamics carry forward with the least uncertainty.

SIGReg drives the latent towards a standard Gaussian at every step. If the latent sequence is Gauss-Markov, the transition
is linear with its covariance fixed by the map itself: z' | z ~ N(A z, I - A A^T). With A normal, one orthonormal basis holds
for every horizon (A^t (A^t)^T = (A A^T)^t), and each direction's uncertainty is 1 - s^2 (s its singular value). SIGReg also
fills directions that carry no signal (s ~ 0); the plain squared latent distance counts them as much as the ones that do.
The cost keeps only the k directions with the largest s: ||U_k^T (z - z_goal)||^2. k = all directions is the plain cost.

A = Q B Q^T: Q = exp(S - S^T) orthogonal (S free), B block diagonal with l static 1x1 lines (lambda in (-1, 1)) and p / 2
2x2 planes (radius r in [0, 1), a rotation by theta); B's entries squashed so that A is normal and I - A A^T is positive
semidefinite by construction. Fitting keeps the lines; the cost uses A* with the lines zeroed (eval mode), as upstream: a
line can be predictable and still static. The paper's default and ours: p = dim (planes only, no lines).
"""

import torch
from torch import nn


class NormalDrift(nn.Module):
  """
  GETS:    dim -- latent size (192); p -- dimensions spent on 2x2 planes (even, at most dim; None = dim, no lines);
           h -- fit horizon (lags 1 .. h predicted from one anchor latent).
  DOES:    the parameterised normal map A = Q B Q^T above; forward predicts lags 1 .. h by A^t in closed form.
  RETURNS: (forward) predictions [..., h, dim] for anchors [..., 1, dim] (the anchor's frame axis of length 1 broadcasts).
  """

  def __init__(self, dim: int, p: int | None = None, h: int = 1):
    super().__init__()
    p = dim if p is None else p
    if p % 2 or p > dim:
      raise ValueError(f"p={p} must be even and at most dim={dim}")
    self.input_dim, self.h, self.p, self.l = dim, h, p, dim - p
    self.skew = nn.Parameter(torch.randn(dim, dim) * (dim ** -0.5))
    self.r_ = nn.Parameter(torch.randn(p // 2))
    self.theta = nn.Parameter(torch.rand(p // 2) * torch.pi)
    self.lam_ = nn.Parameter(torch.randn(self.l))

  def orthogonal(self):
    """Q: the orthogonal frame, the eigenbasis of A A^T  [dim, dim]"""
    return torch.linalg.matrix_exp(self.skew - self.skew.T)

  def spectrum(self):
    """line scales in (-1, 1), plane radii in [0, 1), plane angles (lines first, then planes)"""
    return self.lam_ / torch.sqrt(1.0 + self.lam_ ** 2), self.r_.abs() / torch.sqrt(1.0 + self.r_ ** 2), self.theta

  def block_diag(self, t: int = 1):
    """B^t [dim, dim]; the lines only in train mode (eval mode: A*, the dynamics the cost measures along)"""
    lam, r, theta = self.spectrum()
    B = self.skew.new_zeros(self.input_dim, self.input_dim)
    if self.training:
      line = torch.arange(self.l, device=B.device)
      B[line, line] = lam ** t
    a, b = r ** t * torch.cos(t * theta), r ** t * torch.sin(t * theta)
    plane = self.l + torch.arange(self.p // 2, device=B.device) * 2
    B[plane, plane], B[plane + 1, plane + 1], B[plane, plane + 1], B[plane + 1, plane] = a, a, -b, b
    return B

  @property
  def weight(self):
    """A in train mode, A* (lines zeroed) in eval mode  [dim, dim]"""
    Q = self.orthogonal()
    return Q @ self.block_diag() @ Q.T

  def forward(self, x):
    Q = self.orthogonal()
    lam, r, theta = self.spectrum()
    k = torch.arange(1, self.h + 1, device=x.device, dtype=x.dtype)[:, None]  # [h, 1]
    w = x @ Q
    out = w.new_empty(w.shape[:-2] + (self.h, self.input_dim))
    out[..., :self.l] = lam ** k * w[..., :self.l]
    w1, w2 = w[..., self.l:].unflatten(-1, (self.p // 2, 2)).unbind(-1)
    r_k, cos, sin = r ** k, torch.cos(k * theta), torch.sin(k * theta)
    out[..., self.l:] = torch.stack((r_k * (cos * w1 - sin * w2), r_k * (sin * w1 + cos * w2)), dim=-1).flatten(-2)
    return out @ Q.T

  @torch.no_grad()
  def basis(self):
    """
    RETURNS: (U [dim, dim], s [dim]) -- the left singular vectors of A* ordered from the least to the most transition noise
             (largest singular value s first; upstream cost.py takes U[:, :k] of torch.linalg.svd(A*)).
    """
    training = self.training
    self.eval()
    U, s, _ = torch.linalg.svd(self.weight.detach().float())
    self.train(training)
    return U, s
