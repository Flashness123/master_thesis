"""
Cube, one of LeWM's benchmarks (stable-worldmodel's swm/OGBCube-v0, OGBench cube-single): a robot arm has to move a cube to a goal
pose. The action is the arm's 5 controls (effector position, yaw, gripper), so it is continuous. Data and evaluation as LeWM
(github.com/lucas-maes/le-wm).

  python -m master_thesis.environments.prepare cube         download and unpack the data (environments/prepare.py)
  python -m master_thesis.environments.cube.train ...      train (training/lewm.py with configs/train/benchmark_lewm.yaml + configs/data/cube.yaml)
  python -m master_thesis.environments.cube.evaluate ...   plan in the environment with LeWM's protocol (environments/evaluate.py)

The settings below are read by the shared scripts; the training data settings are in configs/data/cube.yaml.
"""

DATA = "cube"  # configs/data/<DATA>.yaml: dataset, frameskip, change thresholds
DOWNLOAD = {"repo": "quentinll/lewm-cube", "file": "cube_single_expert.tar.zst"}  # LeWM's data on Hugging Face (46 GB compressed, 102 GB unpacked)
ENVIRONMENT = {"env_name": "swm/OGBCube-v0", "env_type": "single", "ob_type": "states", "multiview": False,  # swm.World arguments (LeWM's config/eval/cube.yaml world)
               "width": 224, "height": 224, "visualize_info": False, "terminate_at_goal": True}
EVALUATION = {  # LeWM's config/eval/cube.yaml: 50 recorded states, the goal is the recorded state 25 steps later, 50 steps to reach it
  "num_eval": 50,
  "goal_offset_steps": 25,
  "eval_budget": 50,
  "callables": [{"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},  # put arm and cube into the recorded state
                {"method": "set_target_pos", "args": {"cube_id": {"value": 0, "in_dataset": False},  # its goal: where the cube was 25 steps later
                                                      "target_pos": {"value": "goal_privileged_block_0_pos"}, "target_quat": {"value": "goal_privileged_block_0_quat"}}}],
}
