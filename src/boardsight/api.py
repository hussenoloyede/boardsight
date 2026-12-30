"""The web app: pick a sample or upload a board and its reference, see the defects.

uvicorn boardsight.api:app
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .classes import CLASSES, EXPLAIN
from .detector import Detector

ROOT = Path(__file__).resolve().parents[2]
PAGE = Path(__file__).with_name("page.html")
SAMPLES = ROOT / "samples"
MAX_BYTES = 10 * 1024 * 1024
SMALLEST, LARGEST = 64, 2000  # pixels per side
LOWEST = 0.2  # the page can lower its threshold to this, and no further
state: dict = {}


@asynccontextmanager
async def start(_: FastAPI):
    state["detector"] = Detector()
    state["threshold"] = json.loads((ROOT / "models" / "training.json").read_text())["threshold"]
    state["results"] = json.loads((ROOT / "reports" / "test.json").read_text())
    state["samples"] = {s["id"]: s for s in json.loads((SAMPLES / "samples.json").read_text())}
    yield
    state.clear()


app = FastAPI(title="BoardSight", version="1.0.0", lifespan=start)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/setup")
def setup() -> dict:
    every, new = state["results"]["all"], state["results"]["board_designs_never_seen"]
    return {
        "threshold": state["threshold"],
        "lowest": LOWEST,
        "explain": EXPLAIN,
        "samples": [
            {k: s[k] for k in ("id", "design", "seen_in_training")}
            for s in state["samples"].values()
        ],
        "results": {
            "images": every["images"],
            "precision": every["precision"],
            "recall": every["recall"],
            "new_images": new["images"],
            "new_precision": new["precision"],
            "new_recall": new["recall"],
        },
    }


def inspect(board: np.ndarray, reference: np.ndarray) -> dict:
    started = time.perf_counter()
    try:
        found, shift = state["detector"].inspect(board, reference, LOWEST)
    except ValueError as problem:
        raise HTTPException(422, str(problem)) from problem
    return {
        "width": board.shape[1],
        "height": board.shape[0],
        "milliseconds": round((time.perf_counter() - started) * 1000),
        "shift": list(shift),
        "defects": [
            {
                "kind": d.name,
                "confidence": round(d.confidence, 3),
                "box": [round(v, 1) for v in d.box],
            }
            for d in found
        ],
    }


def sample(name: str) -> dict:
    if name not in state["samples"]:
        raise HTTPException(404, "That sample doesn't exist.")
    return state["samples"][name]


@app.get("/api/samples/{name}/{side}.jpg", include_in_schema=False)
def sample_image(name: str, side: str) -> FileResponse:
    sample(name)
    if side not in ("board", "reference"):
        raise HTTPException(404, "Choose board or reference.")
    return FileResponse(SAMPLES / f"{name}_{side}.jpg")


@app.get("/api/samples/{name}")
def sample_result(name: str) -> dict:
    row = sample(name)
    images = [cv2.imread(str(SAMPLES / f"{name}_{side}.jpg"), cv2.IMREAD_GRAYSCALE) for side in ("board", "reference")]  # fmt: skip
    labels = [{"kind": CLASSES[kind], "box": box} for *box, kind in row["labels"]]
    return inspect(*images) | {"labels": labels}


async def read_image(file: UploadFile) -> np.ndarray:
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, f"{file.filename} is over 10 MB.")
    try:
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(
            422, f"{file.filename} isn't an image this app can read. Use JPG or PNG."
        )
    if min(image.shape) < SMALLEST or max(image.shape) > LARGEST:
        raise HTTPException(422, f"{file.filename} must be between {SMALLEST} and {LARGEST} pixels on each side.")  # fmt: skip
    return image


@app.post("/api/inspect")
async def inspect_upload(board: UploadFile = File(...), reference: UploadFile = File(...)) -> dict:
    return inspect(await read_image(board), await read_image(reference))
