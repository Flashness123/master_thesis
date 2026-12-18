"""
WARC's optimizer: Muon for the 2-D weights of the transformer blocks (except the adaLN modulation), AdamW for everything else,
both at the same learning rate and weight decay. Muon is upstream's agent/warc_model/varc2_optim.py (a copy of their training
code's wm_core/src/varc2/optim.py; zeropower_via_newtonschulz5 is Keller Jordan's, github.com/KellerJordan/Muon, MIT).

Upstream steps two optimizers (Muon, torch.optim.AdamW) with the same schedule; here both live in ONE optimizer, because
stable-pretraining drives one optimizer with one learning-rate schedule. The AdamW groups repeat torch.optim.AdamW's update
(single-tensor form), so the arithmetic is the same as upstream's pair.
"""

import math

import torch

# Quintic Newton-Schulz coefficients (Keller Jordan): push the singular values of a unit-norm matrix towards 1 in ~5 steps
_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315


@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5):
  """Approximate the orthogonal factor of a 2-D matrix G by 5 Newton-Schulz steps, in bfloat16 (upstream, unchanged)."""
  assert G.ndim == 2, f"expected a 2D matrix, got shape {tuple(G.shape)}"
  X = G.bfloat16()
  transposed = G.size(0) > G.size(1)
  if transposed:  # work on the shorter side (fewer flops)
    X = X.T
  X = X / (X.norm() + 1e-7)
  for _ in range(steps):
    A = X @ X.T
    B = _NS_B * A + _NS_C * (A @ A)
    X = _NS_A * X + B @ X
  if transposed:
    X = X.T
  return X


def _lr_adjust(adjust_lr_fn, rows, cols):
  """Per-matrix learning-rate factor: 'match_rms_adamw' -> 0.2 * sqrt(max(rows, cols)) (update RMS as AdamW's); else sqrt(max(1, rows / cols))."""
  if adjust_lr_fn == "match_rms_adamw":
    return 0.2 * (max(rows, cols) ** 0.5)
  return max(1.0, rows / cols) ** 0.5


def muon_parameter_ids(model, stack="blocks"):
  """The parameters upstream gives Muon (offline_train.build_optimizers, final_ttt.split_params): 2-D `.weight`s of the transformer blocks except the adaLN modulation."""
  return {id(p) for name, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and name.endswith(".weight") and name.split(".", 1)[0] == stack and "ada_mod" not in name}


class MuonWithAdamW(torch.optim.Optimizer):
  """
  GETS:    params -- every trainable parameter; muon_ids -- ids of those Muon updates (muon_parameter_ids); lr, weight_decay -- for
           both (upstream pretraining 3e-4 and 0; test-time training 3e-4 and 0.01); momentum, nesterov, ns_steps, adjust_lr_fn --
           Muon's (upstream 0.95, True, 5, 'match_rms_adamw'); betas, eps -- AdamW's (torch defaults, as upstream).
  DOES:    two parameter groups (use_muon True / False); step() applies Muon to the first and AdamW to the second.
  RETURNS: a torch optimizer; schedulers scale both groups' lr together.
  """

  def __init__(self, params, muon_ids, lr=3e-4, weight_decay=0.0, momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw", betas=(0.9, 0.999), eps=1e-8):
    params = [p for p in params if p.requires_grad]
    groups = [dict(params=[p for p in params if id(p) in muon_ids], use_muon=True), dict(params=[p for p in params if id(p) not in muon_ids], use_muon=False)]
    if not groups[0]["params"]:
      raise ValueError("no parameter for Muon: muon_ids does not match the given parameters")
    super().__init__(groups, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn, betas=tuple(betas), eps=eps))

  @torch.no_grad()
  def step(self, closure=None):
    loss = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()
    for group in self.param_groups:
      lr, wd = group["lr"], group["weight_decay"]
      for p in group["params"]:
        if p.grad is None:
          continue
        g, state = p.grad, self.state[p]
        if group["use_muon"]:  # upstream Muon.step
          if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(g)
          buf = state["momentum_buffer"]
          buf.lerp_(g, 1 - group["momentum"])  # EMA: buf = mom * buf + (1 - mom) * g
          d = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf  # Nesterov lookahead
          d = zeropower_via_newtonschulz5(d, steps=group["ns_steps"])
          if wd != 0:
            p.mul_(1 - lr * wd)  # decoupled weight decay (base lr)
          p.add_(d.to(p.dtype), alpha=-lr * _lr_adjust(group["adjust_lr_fn"], p.size(0), p.size(1)))
        else:  # torch.optim.AdamW (single-tensor, no amsgrad)
          if "step" not in state:
            state["step"] = torch.tensor(0.0)
            state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
          beta1, beta2 = group["betas"]
          state["step"] += 1
          step = state["step"].item()
          p.mul_(1 - lr * wd)
          state["exp_avg"].lerp_(g, 1 - beta1)
          state["exp_avg_sq"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
          denom = (state["exp_avg_sq"].sqrt() / math.sqrt(1 - beta2 ** step)).add_(group["eps"])
          p.addcdiv_(state["exp_avg"], denom, value=-lr / (1 - beta1 ** step))
    return loss
