"""Copy six test pairs for the web app: the first pair of each of six board designs.

python -m boardsight.samples --data data/PCBData
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .data import read_labels


def copy(data: str, out: str, count: int = 6) -> None:
    root, folder = Path(data), Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    known = {line.split("/")[0] for line in (root / "trainval.txt").read_text().splitlines()}
    rows, used = [], set()
    # Designs the network never saw go first, because they are the harder and fairer demo.
    lines = sorted((root / "test.txt").read_text().splitlines(), key=lambda x: x.split("/")[0] in known)  # fmt: skip
    for line in filter(str.strip, lines):
        image, labels = line.split()
        group, stem = image.split("/")[0], root / image.removesuffix(".jpg")
        if group in used or len(rows) == count:
            continue
        used.add(group)
        shutil.copy2(f"{stem}_test.jpg", folder / f"{stem.name}_board.jpg")
        shutil.copy2(f"{stem}_temp.jpg", folder / f"{stem.name}_reference.jpg")
        rows.append({"id": stem.name, "design": group.removeprefix("group"), "seen_in_training": group in known, "labels": read_labels(root / labels)})  # fmt: skip
    (folder / "samples.json").write_text(json.dumps(rows, indent=1))
    print([(r["id"], r["seen_in_training"]) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/PCBData")
    parser.add_argument("--out", default="samples")
    args = parser.parse_args()
    copy(args.data, args.out)
