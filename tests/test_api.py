import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from boardsight.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


def test_page_setup_and_samples(client):
    assert "BoardSight" in client.get("/").text
    setup = client.get("/api/setup").json()
    assert len(setup["samples"]) == 6
    name = setup["samples"][0]["id"]
    body = client.get(f"/api/samples/{name}").json()
    assert body["defects"] and body["labels"]
    assert client.get(f"/api/samples/{name}/board.jpg").headers["content-type"] == "image/jpeg"


def test_unknown_sample_and_path_tricks(client):
    assert client.get("/api/samples/nope").status_code == 404
    assert client.get("/api/samples/..%2F..%2Fpyproject/board.jpg").status_code == 404


def test_upload(client, board, reference):
    files = {"board": ("b.png", png(board)), "reference": ("r.png", png(reference))}
    body = client.post("/api/inspect", files=files).json()
    assert {d["kind"] for d in body["defects"] if d["confidence"] > 0.5} == {"open", "spurious copper"}  # fmt: skip


@pytest.mark.parametrize(
    ("content", "words"),
    [(b"not an image", "isn't an image"), (b"", "isn't an image"), (None, "pixels")],
)
def test_bad_uploads_get_a_readable_message(client, reference, content, words):
    content = png(np.zeros((20, 20), np.uint8)) if content is None else content
    files = {"board": ("b.png", content), "reference": ("r.png", png(reference))}
    reply = client.post("/api/inspect", files=files)
    assert reply.status_code == 422 and words in reply.json()["detail"]


def test_images_of_different_sizes(client, board, reference):
    files = {"board": ("b.png", png(board)), "reference": ("r.png", png(reference[:200]))}
    reply = client.post("/api/inspect", files=files)
    assert reply.status_code == 422 and "same size" in reply.json()["detail"]
