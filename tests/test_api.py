import base64
import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ["FACES_API_KEY"] = "test-key"
os.environ["DETECTOR_MODEL"] = "/nonexistent/det.onnx"
os.environ["RECOGNIZER_MODEL"] = "/nonexistent/rec.onnx"
os.environ["MAX_IMAGES"] = "3"
os.environ["MAX_PIXELS"] = "1000000"

from app import main  # noqa: E402

KEY = {"Authorization": "Bearer test-key"}


class FakeEngine:
    dimensions = 4

    def faces(self, image, *, min_size=0.0, max_faces=0):
        # One face per 100 pixels of width, so a test picks the count by the picture's size.
        return [
            {"box": [0.1, 0.2, 0.3, 0.4], "landmarks": [[0.2, 0.3]] * 5, "score": 0.9, "vector": np.array([1, 0, 0, 0], np.float32)}
            for _ in range(image.width // 100)
        ]


def picture(width=100, height=80, fmt="JPEG"):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 90, 60)).save(buffer, fmt)
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def ready(client):
    main.state.engine, main.state.problem = FakeEngine(), ""
    main.state.hashes = {"detector": "d", "recognizer": "r"}
    yield client
    main.state.engine = None


def post(client, body, headers=KEY):
    return client.post("/v1/embeddings", json=body, headers=headers)


def test_health_is_503_until_models_load(client):
    main.state.engine = None
    assert client.get("/health").status_code == 503


def test_key_required_everywhere(client):
    for response in (client.get("/v1/status"), client.get("/v1/models"), post(client, {"input": picture()}, {})):
        assert response.status_code == 401 and response.json()["error"]["reason"] == "unauthorized"
    assert post(client, {"input": picture()}, {"Authorization": "Bearer wrong"}).status_code == 401


def test_not_ready_is_503_with_retry_after(client):
    main.state.engine = None
    response = post(client, {"input": picture()})
    assert response.status_code == 503 and response.json()["error"]["reason"] == "not_ready"
    assert response.headers["retry-after"] == "30"


def test_one_face_per_entry_with_its_image_index(ready):
    response = post(ready, {"model": "faces", "input": [picture(200), picture(50), "data:image/png;base64," + picture(100, fmt="PNG")]})
    body = response.json()
    assert response.status_code == 200 and body["object"] == "list" and body["model"] == "faces"
    assert [(d["index"], d["image"]) for d in body["data"]] == [(0, 0), (1, 0), (2, 2)]
    assert body["data"][0]["embedding"] == [1.0, 0.0, 0.0, 0.0] and body["data"][0]["box"] == [0.1, 0.2, 0.3, 0.4]
    assert body["data"][2]["face_model"] == "insightface/buffalo_l@v0.7#scrfd-arcface-aligned-v1"
    assert [i["faces"] for i in body["images"]] == [2, 0, 1] and body["images"][0]["width"] == 200
    assert body["face_model"]["method"] == "scrfd-arcface-aligned-v1" and body["face_model"]["dimensions"] == 4


def test_no_face_is_an_empty_list_not_an_error(ready):
    body = post(ready, {"input": picture(50)}).json()
    assert body["data"] == [] and body["images"] == [{"index": 0, "width": 50, "height": 80, "faces": 0}]


def test_base64_encoding_is_little_endian_float32(ready):
    body = post(ready, {"input": picture(100), "encoding_format": "base64"}).json()
    assert np.frombuffer(base64.b64decode(body["data"][0]["embedding"]), "<f4").tolist() == [1.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "body, status, reason",
    [
        ({"input": "ping"}, 400, "not_an_image"),
        ({"input": base64.b64encode(b"not a picture").decode()}, 400, "not_an_image"),
        ({"input": "data:image/jpeg," + "abcd"}, 400, "not_an_image"),
        ({"input": []}, 400, "bad_request"),
        ({"input": 7}, 400, "bad_request"),
        ({}, 400, "bad_request"),
        ({"input": "x", "encoding_format": "hex"}, 400, "bad_request"),
        ({"input": ["a", "b", "c", "d"]}, 413, "too_many_images"),
    ],
)
def test_caller_errors(ready, body, status, reason):
    response = post(ready, body)
    assert response.status_code == status and response.json()["error"]["reason"] == reason
    assert response.json()["error"]["code"] == reason


def test_formats_and_size_limits(ready):
    assert post(ready, {"input": picture(100, fmt="GIF")}).json()["error"]["reason"] == "unsupported_format"
    assert post(ready, {"input": picture(2000, 600)}).json()["error"]["reason"] == "image_too_large"


def test_body_must_be_json_object(ready):
    assert ready.post("/v1/embeddings", content=b"nope", headers=KEY).json()["error"]["reason"] == "bad_request"
    assert ready.post("/v1/embeddings", json=[1], headers=KEY).json()["error"]["reason"] == "bad_request"


def test_status_reports_model_and_limits(ready):
    body = ready.get("/v1/status", headers=KEY).json()
    assert body["ready"] is True and body["face_model"]["recognizer_sha256"] == "r" and body["limits"]["max_images"] == 3


def test_models_listing_declares_the_face_capability(ready):
    assert ready.get("/v1/models", headers=KEY).json()["data"][0] == {"id": "faces", "object": "model", "owned_by": "faces", "capabilities": ["face"]}


def test_unknown_path_has_the_error_shape(client):
    assert client.get("/nope").json()["error"]["reason"] == "not_found"
