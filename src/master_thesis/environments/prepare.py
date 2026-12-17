"""
Download a LeWM benchmark's data from Hugging Face and unpack it where training looks for it:
  python -m master_thesis.environments.prepare pusht

The benchmark's folder (environments/<benchmark>/__init__.py) names the download (DOWNLOAD) and its data config (DATA);
the data config (configs/data/<DATA>.yaml) names the folder and the file: $STABLEWM_HOME/datasets/<game>/<dataset>.h5.
The archive itself stays in $STABLEWM_HOME/downloads/ (Hugging Face cache), so a second run only unpacks again.
Archives are zstd-compressed, either one HDF5 file (<name>.h5.zst) or a tar archive (<name>.tar.zst).
"""

import argparse
import importlib
import tarfile
from pathlib import Path

import zstandard
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from master_thesis.paths import stablewm_home


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("benchmark", help="folder under environments/, e.g. pusht")
  args = parser.parse_args()

  settings = importlib.import_module(f"master_thesis.environments.{args.benchmark}")
  data = OmegaConf.load(Path(__file__).parents[3] / "configs" / "data" / f"{settings.DATA}.yaml")  # game and dataset name (repo/configs, as training/lewm.py)
  target = stablewm_home() / "datasets" / data.game
  target.mkdir(parents=True, exist_ok=True)

  archive = Path(hf_hub_download(repo_id=settings.DOWNLOAD["repo"], filename=settings.DOWNLOAD["file"], repo_type="dataset", cache_dir=stablewm_home() / "downloads"))
  print(f"Archive: {archive} ({archive.stat().st_size / 1e9:.1f} GB)")

  with archive.open("rb") as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as stream:  # unpacked while reading, never the whole file in memory
    if archive.name.endswith(".tar.zst"):
      with tarfile.open(fileobj=stream, mode="r|") as tar:  # r|: a stream, read once from start to end
        tar.extractall(target, filter="data")  # "data": nothing outside target, no links or devices (the archive is downloaded, so not trusted)
    elif archive.name.endswith(".h5.zst"):
      with (target / f"{data.dataset}.h5").open("wb") as out:
        while chunk := stream.read(1 << 24):  # 16 MB at a time
          out.write(chunk)
    else:
      raise ValueError(f"Unknown archive type: {archive.name}")

  expected = target / f"{data.dataset}.h5"
  print("Unpacked:", *sorted(str(path.relative_to(target)) for path in target.rglob("*") if path.is_file()), sep="\n  ")
  if not expected.exists():  # a tar archive may name its file differently from the data config
    raise FileNotFoundError(f"Training reads {expected} (configs/data/{settings.DATA}.yaml): set dataset there to one of the files above")
  print(f"Ready: {expected}")


if __name__ == "__main__":
  main()
