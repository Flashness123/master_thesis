"""
Train a world model on Reacher: training/lewm.py with configs/train/benchmark_lewm.yaml and configs/data/reacher.yaml.
Further Hydra overrides as for ARC, e.g.
  python -m master_thesis.environments.reacher.train extensions.rollout_loss=true trainer.max_steps=30000 trainer.max_epochs=-1
"""

import runpy
import sys

if __name__ == "__main__":
  sys.argv[1:1] = ["--config-name", "train/benchmark_lewm", "data=reacher"]  # before the overrides from the command line, so they can change anything
  runpy.run_module("master_thesis.training.lewm", run_name="__main__")  # as python -m master_thesis.training.lewm (Hydra finds configs/ from there)
