"""Fetch DeepPCB from its public GitHub repository (about 120 MB).

    python -m boardsight.download

The dataset is by Tang et al. The repository carries an MIT licence and its README asks
that the data be used for research only, so it is downloaded here rather than copied.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

REPOSITORY = "https://github.com/tangsanli5201/DeepPCB"


def download(out: str) -> None:
    if Path(out, "PCBData").exists():
        print(f"{out}/PCBData already exists")
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        clone = Path(temporary) / "DeepPCB"
        subprocess.run(["git", "clone", "--depth", "1", REPOSITORY, str(clone)], check=True)
        shutil.copytree(clone / "PCBData", Path(out) / "PCBData")
    print(f"Saved to {out}/PCBData")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    download(parser.parse_args().out)
