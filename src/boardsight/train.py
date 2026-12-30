"""Train the network and save it.

    python -m boardsight.train --data data/PCBData

The 1,000 training pairs are split again: 850 to learn from and 150 to choose the
confidence threshold. The 500 test pairs are never opened here.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .crops import box_to_target, cut
from .data import Pair, hold_out, load_split
from .detector import decode
from .model import DefectNet
from .regions import find_regions, overlap
from .scoring import score


def make_examples(pairs: list[Pair], rng: random.Random):
    """Crops with their answers. Labelled boxes are also added with a random nudge."""
    crops, kinds, targets = [], [], []

    def add(pair: Pair, box, kind: int, truth) -> None:
        crops.append(cut(pair.board, pair.reference, box))
        kinds.append(kind)
        targets.append(box_to_target(box, truth) if truth else [0.0] * 4)

    for pair in pairs:
        for box in find_regions(pair.board, pair.reference):
            shares = [overlap(box, t[:4]) for t in pair.truth]
            best = int(np.argmax(shares)) if shares else -1
            if best >= 0 and shares[best] >= 0.35:
                add(pair, box, pair.truth[best][4], pair.truth[best][:4])
            elif best < 0 or shares[best] < 0.1:
                add(pair, box, 0, None)
            # In between it is unclear what the right answer is, so it is left out.
        for *box, kind in pair.truth:
            w, h = box[2] - box[0], box[3] - box[1]
            dx, dy = rng.uniform(-0.2, 0.2) * w, rng.uniform(-0.2, 0.2) * h
            grow = rng.uniform(-3, 5)
            nudged = (box[0] + dx - grow, box[1] + dy - grow, box[2] + dx + grow, box[3] + dy + grow)  # fmt: skip
            add(pair, nudged, kind, tuple(box))
    return (
        torch.from_numpy(np.stack(crops)),
        torch.tensor(kinds),
        torch.tensor(targets, dtype=torch.float32),
    )


def turn_and_flip(x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A defect is the same defect upside down. Eight views from every crop, for free."""
    if random.random() < 0.5:
        x, t = x.flip(3), t * torch.tensor([-1.0, 1.0, 1.0, 1.0])
    if random.random() < 0.5:
        x, t = x.flip(2), t * torch.tensor([1.0, -1.0, 1.0, 1.0])
    if random.random() < 0.5:
        x, t = x.transpose(2, 3), t[:, [1, 0, 3, 2]]
    return x, t


@torch.no_grad()
def predict(model: DefectNet, pairs: list[Pair]):
    """(predictions, truth) for each pair, ready for scoring."""
    model.eval()
    results = []
    for pair in pairs:
        boxes = find_regions(pair.board, pair.reference)
        found = []
        if boxes:
            crops = np.stack([cut(pair.board, pair.reference, b) for b in boxes])
            scores, targets = model(torch.from_numpy(crops).float() / 255)
            found = decode(boxes, scores.numpy(), targets.numpy(), pair.board.shape)
        results.append(([(d.box, d.kind, d.confidence) for d in found], pair.truth))
    return results


def best_threshold(results) -> float:
    options = [round(0.05 * i, 2) for i in range(4, 20)]
    return max(options, key=lambda t: score(results, t)["f1"])


def train(data: str, out: str, epochs: int, seed: int = 0) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    validation, training = hold_out(load_split(data, "trainval"), rng)
    x, kind, target = make_examples(training, rng)
    print(f"{len(training)} pairs gave {len(x):,} crops, {int((kind > 0).sum()):,} of them defects")

    model = DefectNet().to(memory_format=torch.channels_last)
    batch = 128
    # Rough edges outnumber defects by more than two to one and most are easy to spot, so each
    # round uses every defect and a different random half of the rest.
    defects, others = torch.where(kind > 0)[0], torch.where(kind == 0)[0]
    per_epoch = len(defects) + len(others) // 2
    steps = (per_epoch + batch - 1) // batch
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=4e-3, epochs=epochs, steps_per_epoch=steps
    )
    what_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    where_loss = nn.SmoothL1Loss(beta=0.05)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        started, running = time.time(), 0.0
        some = others[torch.randperm(len(others))[: len(others) // 2]]
        order = torch.cat([defects, some])
        for rows in order[torch.randperm(len(order))].split(batch):
            crops, boxes = turn_and_flip(x[rows].float() / 255, target[rows])
            scores, where = model(crops.contiguous(memory_format=torch.channels_last))
            loss = what_loss(scores, kind[rows])
            real = kind[rows] > 0  # a non-defect has no box to correct
            if real.any():
                loss = loss + 2 * where_loss(where[real], boxes[real])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            running += loss.item() * len(rows)
        row = {"epoch": epoch, "loss": running / per_epoch, "seconds": time.time() - started}
        if epoch % 4 == 0 or epoch == epochs:
            row["validation_f1"] = score(predict(model, validation), 0.5)["f1"]
        history.append(row)
        print("  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)

    results = predict(model, validation)
    threshold = best_threshold(results)
    checked = score(results, threshold)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "defectnet.pt")
    info = {
        "threshold": threshold,
        "validation": checked,
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "crops": len(x),
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
    }
    (folder / "training.json").write_text(json.dumps(info, indent=2))
    export(model, folder / "defectnet.onnx")
    print(f"validation F1 {checked['f1']:.4f} at threshold {threshold}")
    return info


def export(model: DefectNet, path: Path) -> None:
    """Save in ONNX, a format that runs without PyTorch."""
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(2, 3, 64, 64),),
        str(path),
        input_names=["crops"],
        output_names=["scores", "boxes"],
        dynamic_axes={"crops": {0: "n"}, "scores": {0: "n"}, "boxes": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/PCBData")
    parser.add_argument("--out", default="models")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train(args.data, args.out, args.epochs)
