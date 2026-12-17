"""
Evaluate a trained world model on TwoRoom with LeWM's protocol (environments/evaluate.py), e.g.
  python -m master_thesis.environments.tworoom.evaluate --run tworoom_1217-2127 --starts held_out
"""

from master_thesis.environments import evaluate

if __name__ == "__main__":
  evaluate.main("tworoom")
