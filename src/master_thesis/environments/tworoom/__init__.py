"""
TwoRoom, one of LeWM's benchmarks (stable-worldmodel's swm/TwoRoom-v1): a point agent moves from one room to a goal position, through
the door in the wall between two rooms. The action is the agent's 2-D move, so it is continuous. Data and evaluation as LeWM
(github.com/lucas-maes/le-wm).

  python -m master_thesis.environments.prepare tworoom         download and unpack the data (environments/prepare.py)
  python -m master_thesis.environments.tworoom.train ...      train (training/lewm.py with configs/train/benchmark_lewm.yaml + configs/data/tworoom.yaml)
  python -m master_thesis.environments.tworoom.evaluate ...   plan in the environment with LeWM's protocol (environments/evaluate.py)

The settings below are read by the shared scripts; the training data settings are in configs/data/tworoom.yaml.
"""

DATA = "tworoom"  # configs/data/<DATA>.yaml: dataset, frameskip, change thresholds
DOWNLOAD = {"repo": "quentinll/lewm-tworooms", "file": "tworoom.tar.zst"}  # LeWM's data on Hugging Face (3.4 GB compressed, 13 GB unpacked)
ENVIRONMENT = {"env_name": "swm/TwoRoom-v1"}  # swm.World arguments (LeWM's config/eval/tworoom.yaml world)
EVALUATION = {  # LeWM's config/eval/tworoom.yaml: 50 recorded states, the goal is the recorded state 25 steps later, 50 steps to reach it
  "num_eval": 50,
  "goal_offset_steps": 25,
  "eval_budget": 50,
  "callables": [{"method": "_set_state", "args": {"state": {"value": "proprio"}}},  # put the agent where it was recorded
                {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}}],  # and its goal where it was 25 steps later
}
