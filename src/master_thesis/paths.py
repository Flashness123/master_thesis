"""
Storage layout below $STABLEWM_HOME (the only place that knows it).

$STABLEWM_HOME/
├── arc_environments/                   ARC game files (managed by arc_agi)
├── recordings/<game>/<collection>/     raw JSONL episodes + collection.json
├── synthetic_data/<game>/<collection>/ the same for the synthetic levels (arc_levelgen): solutions + Goose branches
├── datasets/<game>/<dataset>.lance     converted Lance datasets (+ <dataset>.json provenance)
├── datasets/<game>/d_jepa_<name>/      labelled plans for D-JEPA's ranker (environments/d_jepa_collection.py)
├── datasets/<game>/<dataset>_facts/    the game's facts (player cell, energy, key, ...) for every row of a dataset (environments/arc_facts.py)
├── evaluation/<game>/                  evaluation outputs, file names start with the dataset/model name
├── selfplay/<game>/<run>/              the self-playing agent's runs (training/self_play.py): its own replay buffer, archives, solutions, progress
└── models/<kind>/<run>/                everything of one trained model; kind = "lewm", "ppo" or "d_jepa"

<game> is the base game id without version ("ls20-9607627b" -> "ls20").
Collections and model runs end with a local MMDD-HHMM timestamp.
"""

import os
from datetime import datetime
from pathlib import Path

MODEL_KINDS = ("lewm", "ppo", "d_jepa", "factor_dynamics", "goal_distance", "latent_projection")  # allowed sub-folders of models/ (d_jepa: rankers fitted on top of a LeWM checkpoint, training/d_jepa.py; factor_dynamics / goal_distance / latent_projection: training/factor_dynamics.py, training/goal_distance.py, training/latent_projection.py)


def stablewm_home() -> Path:
  """Return the data root from the STABLEWM_HOME environment variable."""
  try:
    return Path(os.environ["STABLEWM_HOME"])  # e.g. /home/lukas/TU_Dresden/master_thesis/data/stable_worldmodel
  except KeyError as exc:  # variable not exported in this shell
    raise RuntimeError("STABLEWM_HOME is not set") from exc  # clearer than a bare KeyError


def game_folder(game_id: str) -> str:
  """Folder name of a game: the id without its version hash."""
  return game_id.split("-")[0]  # "ls20-9607627b" -> "ls20"; "ls20" stays "ls20"


def timestamp() -> str:
  """Local time as MMDD-HHMM, appended to collection and run names."""
  return datetime.now().strftime("%m%d-%H%M")  # e.g. "0916-1432"


def arc_environments_dir() -> Path:
  """Folder where arc_agi looks for (and downloads) game files."""
  return stablewm_home() / "arc_environments"


def recordings_dir(game_id: str) -> Path:
  """Folder holding all recording collections of one game."""
  return stablewm_home() / "recordings" / game_folder(game_id)  # e.g. recordings/ls20


def synthetic_dir(game_id: str) -> Path:
  """Folder holding the recording collections of a game's synthetic levels (made by arc_levelgen)."""
  return stablewm_home() / "synthetic_data" / game_folder(game_id)  # e.g. synthetic_data/ls20


def dataset_path(game_id: str, name: str) -> Path:
  """Lance table path of a dataset of one game."""
  return stablewm_home() / "datasets" / game_folder(game_id) / f"{name}.lance"  # e.g. datasets/ls20/goose_l1-7.lance


def d_jepa_data_dir(game_id: str, name: str) -> Path:
  """Folder of a D-JEPA dataset: situations with the outcome of every plan (environments/d_jepa_collection.py)."""
  return stablewm_home() / "datasets" / game_folder(game_id) / f"d_jepa_{name}"  # e.g. datasets/ls20/d_jepa_syn1000


def facts_data_dir(game_id: str, dataset: str) -> Path:
  """Folder of the game facts of every row of a dataset (environments/arc_facts.py), read by training/lewm.py."""
  return stablewm_home() / "datasets" / game_folder(game_id) / f"{dataset}_facts"  # e.g. datasets/ls20/syn1000_train_facts


def factor_targets_dir(game_id: str, dataset: str, tag: str) -> Path:
  """Folder of the discovered factors' training targets for every row of a dataset (training/factor_targets.py), read by training/lewm.py."""
  return stablewm_home() / "datasets" / game_folder(game_id) / f"{dataset}_factors" / tag  # e.g. datasets/ls20/syn1000_train_factors/multi


def evaluation_dir(game_id: str) -> Path:
  """Folder for evaluation outputs (tables, plots, GIFs) of one game; file names start with the dataset or model name."""
  return stablewm_home() / "evaluation" / game_folder(game_id)  # e.g. evaluation/ls20


def selfplay_dir(game_id: str, run: str) -> Path:
  """Folder of one self-play run (training/self_play.py): the agent's own replay buffer, archives, solutions and progress log."""
  return stablewm_home() / "selfplay" / game_folder(game_id) / run


def model_dir(kind: str, name: str) -> Path:
  """Folder of one trained model run."""
  if kind not in MODEL_KINDS:  # guard against typos such as "lewn"
    raise ValueError(f"Unknown model kind {kind!r}; expected one of {MODEL_KINDS}")
  return stablewm_home() / "models" / kind / name  # e.g. models/lewm/ls20_goose-l1-7_10ep_0914-0027
