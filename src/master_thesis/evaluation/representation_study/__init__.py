"""
Representation study (paper 1): what the patch world model learns, compared with plain LeWM and S+D+T, and that it is not a pixel copy.

Every experiment reads the same data, made once by base_dataset.py (game states of training and held-out levels, the engine's facts, a
per-pixel object map, counterfactual pairs). Engine facts only score the models; no model is trained on them. Probes and decoders are fitted
on training levels and scored on the 20 held-out levels (57, 107, ..., 1007).

  file              experiment                                                           claim it supports
  base_dataset.py   the shared data (run first)                                          -
  object_map.py     object map decoded from real and from imagined grids                 the grid holds refills, goals, changers; the CLS does not;
                                                                                         imagination keeps them
  goal_match.py     goal look vs "key matches goal", on key/goal combinations never seen;  the model learns the relation, not only the looks
                    matching vs wrong key on the step onto the goal
  relevance.py      relevant vs irrelevant edits, incl. pairs with the same pixel count   the representation reacts to what matters, pixels to
                                                                                         how many pixels changed
  pixel_detail.py   pixel detail removed by training (vs untrained ViT, pixel autoencoder) training throws irrelevant pixel detail away
  relational.py     facts that need computation across the screen, grid vs raw pixels     the grid computes what pixels only hold implicitly
  compactness.py    planning quality vs the number of components kept per place          the planning information is compact, not a pixel copy

Representations compared: plain LeWM, S+D+T, G-scratch, patches + heads, grid-only on the frozen arm 5 encoder (each as CLS latent and as
layer-6 grid), an untrained ViT with the same architecture, raw pixels, a pixel autoencoder.
"""
