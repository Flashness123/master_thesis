"""
Evaluate a trained world model on a LeWM benchmark by planning in the benchmark's environment, with LeWM's protocol (eval.py and
config/eval/<benchmark>.yaml of github.com/lucas-maes/le-wm). Started through the benchmark's folder:
  python -m master_thesis.environments.pusht.evaluate --run pusht_1217-2127
  python -m master_thesis.environments.pusht.evaluate --run pusht_1217-2127 --starts held_out --distance latent

The protocol: num_eval recorded states (LeWM: 50) are put into the environment (the benchmark's callables); each one's goal is the
recorded state goal_offset_steps environment steps later in the same recording (25), and the planner gets eval_budget environment
steps to reach it (50). Success is the environment's own goal test (PushT: the block within 20 px and 20 degrees of the goal).
The planner is CEM as in LeWM: 300 action sequences per round, 30 rounds, the best 30 set the next round's sampling; a plan is
horizon world-model steps long (5, each frameskip environment steps), and its first receding_horizon steps are played before it
plans again.

Where the start states come from (--starts):
  lewm      as LeWM: from all recordings of the dataset, which are also the training data (LeWM's numbers are measured so).
  held_out  the same sampling, from our test episodes only (training/lewm.py holds out 10% of the recordings, by episode).

Where we differ from LeWM's eval.py, so that every model is planned the same way:
  history   the model starts from the current frame and up to history - 1 real frames before it, frameskip environment steps apart
            as in training, with the actions played between them. LeWM plans from the current frame only (stable-worldmodel's
            WorldModelPolicy ignores PlanConfig.history_len). At the start there is only one frame.
  distance  grid: the grid predictor imagines the encoder's 8 x 8 grid of patch tokens and a plan is scored by the squared difference
            of the imagined grid to the goal frame's grid, over all 64 places (our method); latent: the latent predictor imagines the
            CLS latent and a plan is scored by its squared difference to the goal frame's latent (LeWM, S+D+T).
  cost_on   end: the last imagined state counts (LeWM); path: the closest imagined state counts (our ARC planners).

Results go to $STABLEWM_HOME/evaluation/<game>/<run>_<starts>_<distance>_<cost_on>.json.
"""

import argparse
import importlib
import json
import os
import sys
import time
from types import SimpleNamespace

if sys.platform == "linux":  # the MuJoCo benchmarks (Reacher, Cube) render without a screen on the cluster, as in LeWM's eval.py
  os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from stable_pretraining import data as dt
from stable_worldmodel.planning.solver.cem import CEMSolver

from master_thesis.evaluation.arc_policies import load_lewm
from master_thesis.paths import model_dir, stablewm_home


class HistoryPlanner(swm.policy.BasePolicy):
  """
  The planner as a stable-worldmodel policy, for all environments of the evaluation at once.

  It keeps, per environment, every frame it is shown and every action it returns. When an environment's plan is used up, it plans
  again: from the current frame and the real frames frameskip environment steps apart before it (at most history frames, the same
  spacing the model was trained on), with the actions played between them, CEM searches plans of horizon world-model steps, and the
  first receding_horizon steps of the best plan (frameskip actions each) are queued.
  CEM searches in the z-scored action space the model was trained in (the run's data.action_mean and data.action_std); the planner
  turns the plan back into environment actions and the played actions into z-scores again for the history.
  """

  def __init__(self, model, distance: str, cost_on: str, history: int, frameskip: int, action_mean, action_std, img_size: int, plan, solver_settings: dict, device: str):
    super().__init__()
    self.type = "world_model"
    self.model, self.distance, self.cost_on, self.frameskip, self.plan, self.device = model, distance, cost_on, frameskip, plan, device
    self.history = min(history, model.grid_predictor.num_frames if distance == "grid" else model.predictor.pos_embedding.shape[1])  # never more real frames than the predictor sees
    self.action_mean, self.action_std = np.asarray(action_mean, dtype=np.float32), np.asarray(action_std, dtype=np.float32)
    self.preprocess = dt.transforms.Compose(dt.transforms.ToImage(**dt.dataset_stats.ImageNet, source="pixels", target="pixels"), dt.transforms.Resize(img_size, source="pixels", target="pixels"))  # the same as training (build_dataset): LeWM's preprocessing
    self.solver = CEMSolver(cost=SimpleNamespace(get_cost=self.cost), device=device, **solver_settings)  # the cost object must not have get_action, or CEM would ask it for actions (stable-worldmodel's Actionable)

  def set_env(self, env) -> None:
    self.env = env
    self.solver.configure(action_space=env.action_space, n_envs=env.num_envs, config=self.plan)  # CEM's action: frameskip environment actions side by side (action_block)
    self.frames, self.actions, self.queue = ([[] for _ in range(env.num_envs)] for _ in range(3))  # per environment: frames seen, actions played (environment units), actions still to play

  def pixels(self, frames) -> torch.Tensor:
    return self.preprocess({"pixels": torch.as_tensor(np.stack(frames)).permute(0, 3, 1, 2)})["pixels"]  # [N, H, W, 3] uint8 -> [N, 3, img, img] as in training

  @torch.no_grad()
  def cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
    """CEM's cost of every candidate plan [B, S, horizon, A]: how far the imagined states get from the goal ([B, S])."""
    pixels, goal, past = info["pixels"][:, 0], info["goal"][:, 0], info["past"][:, 0]  # the same for every candidate: real frames [B, real, 3, img, img], goal [B, 1, ...], actions between the real frames [B, real - 1, A]
    count, samples, real = candidates.shape[0], candidates.shape[1], pixels.shape[1]
    actions = torch.cat([past[:, None].expand(-1, samples, -1, -1), candidates], dim=2)  # the actions played between the real frames, then the plan  [B, S, real - 1 + horizon, A]
    if self.distance == "grid":
      start = self.model.encode_grid(pixels.flatten(0, 1)).unflatten(0, (count, real))  # the real frames' grids  [B, real, 64, 768]
      target = self.model.encode_grid(goal.flatten(0, 1))  # the goal frame's grid  [B, 64, 768]
      imagined = self.model.rollout_grid(start[:, None].expand(-1, samples, -1, -1, -1).flatten(0, 1), self.model.action_encoder(actions.flatten(0, 1)), self.history)  # every plan's grids after step 1..horizon  [B * S, horizon, 64, 768]
      distance = (imagined.unflatten(0, (count, samples)) - target[:, None, None]).square().sum(dim=(-2, -1))  # per plan and step: summed over the 64 places and their numbers  [B, S, horizon]
    else:
      imagined = self.model.rollout({"pixels": pixels[:, None].expand(-1, samples, -1, -1, -1, -1)}, actions, history_size=self.history)["predicted_emb"][:, :, real:]  # the latents after step 1..horizon (the first real ones are the real frames)  [B, S, horizon, D]
      target = self.model.encode({"pixels": goal})["emb"]  # the goal frame's latent  [B, 1, D]
      distance = (imagined - target[:, None]).square().sum(dim=-1)  # [B, S, horizon]
    return distance[..., -1] if self.cost_on == "end" else distance.min(dim=-1).values

  def get_action(self, info_dict: dict, **kwargs) -> np.ndarray:
    count = self.env.num_envs
    dead = np.asarray(info_dict["terminated"], dtype=bool).reshape(count, -1)[:, -1]  # environments that reached their goal stop (World.evaluate's "wait" mode)
    flush = info_dict.get("_needs_flush")  # an environment that was reset starts a new history
    for env in range(count):
      if flush is not None and flush[env]:
        self.frames[env], self.actions[env], self.queue[env] = [], [], []
      self.frames[env].append(np.asarray(info_dict["pixels"][env]).reshape(-1, *info_dict["pixels"].shape[-3:])[-1].copy())  # the newest frame  [H, W, 3]; a copy: stable-worldmodel overwrites its observation buffer every step

    replan = [env for env in range(count) if not self.queue[env] and not dead[env]]
    groups = {}  # environments with the same number of real frames are planned together (in "wait" mode: all of them)
    for env in replan:
      groups.setdefault(min(self.history, 1 + (len(self.frames[env]) - 1) // self.frameskip), []).append(env)
    for real, envs in groups.items():
      now = [len(self.frames[env]) - 1 for env in envs]  # the current environment step of each
      pixels = torch.stack([self.pixels([self.frames[env][step - self.frameskip * back] for back in reversed(range(real))]) for env, step in zip(envs, now)])  # [n, real, 3, img, img], oldest first
      goal = torch.stack([self.pixels([np.asarray(info_dict["goal"][env]).reshape(-1, *info_dict["goal"].shape[-3:])[-1]]) for env in envs])  # [n, 1, 3, img, img]
      past = torch.stack([torch.as_tensor((np.asarray(self.actions[env][step - self.frameskip * (real - 1):step], dtype=np.float32).reshape(-1, len(self.action_mean)) - self.action_mean) / self.action_std).reshape(real - 1, self.frameskip * len(self.action_mean))
                          for env, step in zip(envs, now)])  # the actions between the real frames, z-scored and frameskip of them side by side as in training  [n, real - 1, A]
      plan = self.solver({"pixels": pixels, "goal": goal, "past": past})["actions"][:, :self.plan.receding_horizon]  # the best plans' first steps, z-scored  [n, receding_horizon, A]
      plan = plan.reshape(len(envs), -1, len(self.action_mean)).numpy() * self.action_std + self.action_mean  # environment actions, one per environment step  [n, receding_horizon * frameskip, action_dim]
      for env, actions in zip(envs, plan):
        self.queue[env] = list(actions)

    action = np.full(self.env.action_space.shape, np.nan, dtype=np.float32)  # environments without an action (reached their goal) get NaN, as WorldModelPolicy
    for env in range(count):
      if not dead[env] and self.queue[env]:
        action[env] = self.queue[env].pop(0)
        self.actions[env].append(action[env].copy())
    return action


def main(benchmark: str) -> None:
  """Evaluate one run on one benchmark (environments/<benchmark>/__init__.py) and save the results; called by <benchmark>/evaluate.py."""
  settings = importlib.import_module(f"master_thesis.environments.{benchmark}")
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--run", required=True, help="run folder under $STABLEWM_HOME/models/lewm/")
  parser.add_argument("--weights", default="weights.pt", help="weights file in the run folder, e.g. checkpoints/weights_step30000.pt")
  parser.add_argument("--starts", choices=("lewm", "held_out"), default="lewm", help="start states from all recordings (LeWM) or from our test episodes")
  parser.add_argument("--distance", choices=("grid", "latent"), default=None, help="score plans on the grid or the latent (default: grid if the run has a grid predictor)")
  parser.add_argument("--cost-on", choices=("end", "path"), default="end", help="the last imagined state counts (LeWM) or the closest one")
  parser.add_argument("--history", type=int, default=3, help="most real frames a plan starts from")
  parser.add_argument("--num-eval", type=int, default=settings.EVALUATION["num_eval"])
  parser.add_argument("--samples", type=int, default=300, help="CEM: action sequences per round (LeWM)")
  parser.add_argument("--iterations", type=int, default=30, help="CEM: rounds per plan (LeWM)")
  parser.add_argument("--topk", type=int, default=30, help="CEM: best sequences that set the next round (LeWM)")
  parser.add_argument("--batch-size", type=int, default=1, help="CEM: environments planned at once (LeWM: 1; more is faster and needs more GPU memory)")
  parser.add_argument("--seed", type=int, default=42, help="start-state sampling and CEM (LeWM: 42)")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  args = parser.parse_args()

  run = model_dir("lewm", args.run)
  cfg = OmegaConf.load(run / "train_config.yaml")  # the run's data (dataset, frameskip, action statistics) and split
  model = load_lewm(args.run, args.weights, args.device)
  model.requires_grad_(False)
  distance = args.distance or ("grid" if getattr(model, "grid_predictor", None) is not None else "latent")
  if distance == "grid" and getattr(model, "grid_predictor", None) is None:
    raise ValueError("--distance grid needs a run trained with extensions.patch_joint (a grid predictor)")
  frameskip, goal_offset, budget = int(cfg.data.frameskip), settings.EVALUATION["goal_offset_steps"], settings.EVALUATION["eval_budget"]
  plan = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=frameskip)  # LeWM: 5 world-model steps, all of them played
  if plan.horizon * plan.action_block > budget:
    raise ValueError("The plan is longer than the evaluation budget")

  # LeWM's start states (eval.py): every step with goal_offset more steps after it in its recording can be a start; num_eval of
  # them at random (seed 42), in dataset order. LeWM leaves out the last possible start, kept here so the same 50 come out.
  recordings = swm.data.load_dataset(cfg.data.name)  # every environment step, all columns (the callables read the recorded state)
  episodes = range(len(recordings.lengths))
  if args.starts == "held_out":  # the test episodes of the run's split (training/lewm.py: by episode, cfg.seed)
    from master_thesis.training.lewm import build_dataloaders, build_dataset
    windows = build_dataset(cfg)
    test_loader = build_dataloaders(windows, cfg)[2]
    episodes = sorted({windows.clip_indices[index][0] for index in test_loader.dataset.indices})
  possible = [(episode, step) for episode in episodes for step in range(int(recordings.lengths[episode]) - goal_offset)]
  chosen = np.sort(np.random.default_rng(args.seed).choice(len(possible) - 1, size=args.num_eval, replace=False))
  starts = [possible[index] for index in chosen]

  world = swm.World(**settings.ENVIRONMENT, num_envs=args.num_eval, image_shape=(224, 224), max_episode_steps=2 * budget)  # LeWM: 224 px, twice the budget
  policy = HistoryPlanner(model, distance, args.cost_on, args.history, frameskip, cfg.data.action_mean, cfg.data.action_std, cfg.img_size, plan,
                          {"num_samples": args.samples, "n_steps": args.iterations, "topk": args.topk, "batch_size": args.batch_size, "seed": args.seed}, args.device)
  # stable-worldmodel skips a callable whose method the environment lacks or whose value is not in the data, without a word; the
  # evaluation would then start from the environment's own random state. So check every method and every value first.
  environment, columns = world.envs.envs[0].unwrapped, set(recordings.column_names)
  for call in settings.EVALUATION["callables"]:
    missing = [] if hasattr(environment, call["method"]) else [f"method {call['method']}"]
    missing += [f"value {argument['value']}" for argument in call["args"].values() if argument.get("in_dataset", True) and argument["value"] not in columns | {f"goal_{column}" for column in columns}]
    if missing:
      raise ValueError(f"{benchmark}: the start states cannot be set, missing {missing} ({type(environment).__name__}, dataset columns {sorted(columns)})")
  world.set_policy(policy)
  started = time.time()
  results = world.evaluate(dataset=recordings, episodes_idx=[episode for episode, _ in starts], start_steps=[step for _, step in starts], goal_offset=goal_offset, eval_budget=budget,
                           callables=settings.EVALUATION["callables"])
  seconds = time.time() - started

  output = stablewm_home() / "evaluation" / cfg.data.game / f"{run.name}_{args.starts}_{distance}_{args.cost_on}.json"
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps({"success_rate": results["success_rate"], "successes": np.asarray(results["episode_successes"]).astype(bool).tolist(), "start_states": [[int(e), int(s)] for e, s in starts],  # (episode, step) of each start
                                "run": run.name, "weights": args.weights, "benchmark": benchmark, "distance": distance, "seconds": round(seconds), **{key: value for key, value in vars(args).items() if key not in ("run", "weights", "distance")}}, indent=2))
  print(f"{benchmark} {run.name} ({args.starts}, {distance}, {args.cost_on}): success {results['success_rate']:.1f}% of {args.num_eval} in {seconds:.0f} s -> {output}")
