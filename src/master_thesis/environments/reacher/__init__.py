"""
Reacher, one of LeWM's benchmarks (stable-worldmodel's swm/ReacherDMControl-v0, the DeepMind Control Suite reacher): a two-joint arm
has to take the joint angles of a goal (task qpos_match). The action is the torque of the 2 joints, so it is continuous. Data and
evaluation as LeWM (github.com/lucas-maes/le-wm).

  python -m master_thesis.environments.prepare reacher         download and unpack the data (environments/prepare.py)
  python -m master_thesis.environments.reacher.train ...      train (training/lewm.py with configs/train/benchmark_lewm.yaml + configs/data/reacher.yaml)
  python -m master_thesis.environments.reacher.evaluate ...   plan in the environment with LeWM's protocol (environments/evaluate.py)

The settings below are read by the shared scripts; the training data settings are in configs/data/reacher.yaml.
"""

DATA = "reacher"  # configs/data/<DATA>.yaml: dataset, frameskip, change thresholds
DOWNLOAD = {"repo": "quentinll/lewm-reacher", "file": "reacher.tar.zst"}  # LeWM's data on Hugging Face (24 GB compressed, 99 GB unpacked)
ENVIRONMENT = {"env_name": "swm/ReacherDMControl-v0", "task": "qpos_match"}  # swm.World arguments (LeWM's config/eval/reacher.yaml world): success = the goal's joint angles
EVALUATION = {  # LeWM's config/eval/reacher.yaml: 50 recorded states, the goal is the recorded state 25 steps later, 50 steps to reach it
  "num_eval": 50,
  "goal_offset_steps": 25,
  "eval_budget": 50,
  "callables": [{"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},  # put the arm into the recorded joint angles and velocities
                {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}}],  # its goal: the joint angles 25 steps later
}
