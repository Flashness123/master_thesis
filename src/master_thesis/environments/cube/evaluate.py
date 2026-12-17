"""
Evaluate a trained world model on Cube with LeWM's protocol (environments/evaluate.py), e.g.
  python -m master_thesis.environments.cube.evaluate --run cube_1217-2127 --starts held_out
"""

from master_thesis.environments import evaluate

if __name__ == "__main__":
  evaluate.main("cube")
