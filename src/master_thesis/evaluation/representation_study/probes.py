"""
Linear probes for the representation study: a linear map from a representation to labels, fitted on training levels, scored on held-out levels.
Linear on purpose: it shows what a representation holds in readable form, not what a large network could dig out of it.

One probe shape covers every experiment: the input has P places of D numbers each, the output Q labels with C classes each per place, and the
weights are shared by all places (only a bias per place differs), so the same reading works wherever an object stands.
  object map from the grid   P = 64 places, D = 768, Q = 64 pixels per place, C = 12 object classes
  object map from the CLS    P = 1, D = 192, Q = 4096 pixels, C = 12
  one fact from anything     P = 1, D = what the representation has (flattened), Q = 1, C = the fact's values
"""

from __future__ import annotations

import numpy as np
import torch


class LinearProbe:
  """
  GETS (fit): x [N, P, D] (any float or int dtype), y [N, P, Q] class indices, classes C, the device; epochs, batch, lr, weight_decay.
  DOES:   standardises every input number with the training mean and spread, then fits softmax weights by AdamW on the cross-entropy.
  RETURNS (predict): the class with the highest score [N, P, Q]; (scores): the softmax probabilities [N, P, Q, C].
  """

  def fit(self, x, y, classes: int, dev: str, epochs: int = 8, batch: int = 128, lr: float = 1e-3, weight_decay: float = 1e-4, seed: int = 0):
    torch.manual_seed(seed)
    n, p, d = x.shape
    q = y.shape[2]
    total, square = np.zeros(d), np.zeros(d)
    for start in range(0, n, 512):  # mean and spread of every input number, in chunks (the grids do not fit in memory as float32)
      chunk = np.asarray(x[start:start + 512], dtype=np.float64).reshape(-1, d)
      total, square = total + chunk.sum(0), square + (chunk ** 2).sum(0)
    count = n * p
    self.mean = torch.tensor(total / count, dtype=torch.float32, device=dev)
    self.std = torch.tensor(np.sqrt(np.maximum(square / count - (total / count) ** 2, 1e-4)), dtype=torch.float32, device=dev)  # floor 0.01: a colour seen in few pixels must not be blown up
    self.q, self.c, self.dev = q, classes, dev
    self.weight = torch.zeros(d, q * classes, device=dev, requires_grad=True)
    self.bias = torch.zeros(p, q * classes, device=dev, requires_grad=True)  # one bias per place: walls are likelier at the border, the key box always bottom left
    optimizer = torch.optim.AdamW([self.weight, self.bias], lr=lr, weight_decay=weight_decay)
    generator = np.random.default_rng(seed)
    for _ in range(epochs):
      for chosen in np.array_split(generator.permutation(n), max(1, n // batch)):
        scores = self._scores(x[np.sort(chosen)])
        target = torch.as_tensor(np.asarray(y[np.sort(chosen)]), dtype=torch.long, device=dev)
        loss = torch.nn.functional.cross_entropy(scores.reshape(-1, classes), target.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return self

  def _scores(self, x):
    inputs = (torch.as_tensor(np.asarray(x), device=self.dev).float() - self.mean) / self.std  # [B, P, D]
    return (inputs @ self.weight + self.bias).reshape(len(inputs), inputs.shape[1], self.q, self.c)  # [B, P, Q, C]

  @torch.no_grad()
  def scores(self, x, batch: int = 256):
    return np.concatenate([torch.softmax(self._scores(x[start:start + batch]), dim=-1).cpu().numpy() for start in range(0, len(x), batch)])

  @torch.no_grad()
  def predict(self, x, batch: int = 256):
    return np.concatenate([self._scores(x[start:start + batch]).argmax(-1).cpu().numpy().astype(np.uint8) for start in range(0, len(x), batch)])
