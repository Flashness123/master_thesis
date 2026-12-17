"""
PushT, one of LeWM's benchmarks (stable-worldmodel's swm/PushT-v1): a round agent pushes a block onto a goal pose. The action
says where the agent should move (2 numbers), so it is continuous. Data and evaluation as LeWM (github.com/lucas-maes/le-wm).

  python -m master_thesis.environments.prepare pusht        download and unpack the data (environments/prepare.py)
  python -m master_thesis.environments.pusht.train ...      train (training/lewm.py with configs/train/benchmark_lewm.yaml + configs/data/pusht.yaml)
  python -m master_thesis.environments.pusht.evaluate ...   plan in the environment with LeWM's protocol (environments/evaluate.py)

The settings below are read by the shared scripts; the training data settings are in configs/data/pusht.yaml.
"""

DATA = "pusht"  # configs/data/<DATA>.yaml: dataset, frameskip, change thresholds
DOWNLOAD = {"repo": "quentinll/lewm-pusht", "file": "pusht_expert_train.h5.zst"}  # LeWM's data on Hugging Face (13 GB compressed)
ENVIRONMENT = {"env_name": "swm/PushT-v1"}  # swm.World arguments: the stable-worldmodel environment the planner plays (LeWM's config/eval/pusht.yaml world)
EVALUATION = {  # LeWM's config/eval/pusht.yaml: 50 recorded states, the goal is the recorded state 25 steps later, 50 steps to reach it
  "num_eval": 50,
  "goal_offset_steps": 25,
  "eval_budget": 50,
  "callables": [{"method": "_set_state", "args": {"state": {"value": "state"}}},  # put the environment into the recorded state
                {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}}],  # and its goal into the recorded state 25 steps later
}
