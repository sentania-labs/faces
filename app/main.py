"""faces: CPU face detection and face embeddings, in the OpenAI embeddings shape.

POST /v1/embeddings with `input` = one image or a list of images (base64, or a
`data:image/...;base64,` URL). Every face found in every image comes back as one
entry in `data`: the usual `embedding` (a unit vector) plus `image` (which input it
came from), `box` and `landmarks` (fractions of the picture), `score` and
`face_model` (the model, version and method the vector belongs to). An image with
no face adds nothing to `data`; `images` lists every input with its face count
either way. Two faces are the same person when their vectors' cosine similarity is
high (README.md has the thresholds).

GET /v1/status reports the models with hashes and the limits. Every error is
{"error": {"reason", "message", ...}} with a stable reason.

Privacy: no image and no vector is ever logged or kept. Logs carry counts, sizes,
timings and reasons only.
"""
import asyncio
import base64
import binascii
import contextlib
import hmac
import io
import json
import logging
import os
import threading
import time

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.engine import Engine, file_sha256

log = logging.getLogger("faces")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

API_KEY = os.environ.get("FACES_API_KEY", "")
if not API_KEY:
    # An empty key would compare equal to a missing header: refuse to run open.
    raise SystemExit("FACES_API_KEY is not set; refusing to start without a key")
DETECTOR_PATH = os.environ.get("DETECTOR_MODEL", "/models/buffalo_l/det_10g.onnx")
DETECTOR_SHA256 = os.environ.get("DETECTOR_SHA256", "")
RECOGNIZER_PATH = os.environ.get("RECOGNIZER_MODEL", "/models/buffalo_l/w600k_r50.onnx")
RECOGNIZER_SHA256 = os.environ.get("RECOGNIZER_SHA256", "")
# What callers store beside a vector. Vectors compare only within one model + version + method.
MODEL_ID = os.environ.get("MODEL_ID", "insightface/buffalo_l")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v0.7")
METHOD = "scrfd-arcface-aligned-v1"
SERVED_NAME = os.environ.get("SERVED_MODEL_NAME", "faces")
# The detector weights are exported for a fixed 640 x 640 input.
DET_EDGE = 640
MIN_SCORE = float(os.environ.get("MIN_SCORE", 0.5))
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", 16))
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", 8 * 1024 * 1024))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", 40_000_000))
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", 96 * 1024 * 1024))
MAX_FACES = int(os.environ.get("MAX_FACES", 64))
MAX_JOBS = int(os.environ.get("MAX_JOBS", 1))
# Requests allowed to wait for a slot, each holding its body in memory; beyond it, 429.
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", 4))
# MPO is what Pillow calls a JPEG with extra frames (cameras, phone HDR); the first frame is the picture.
FORMATS = {"JPEG", "MPO", "PNG", "WEBP"}
# The pixel cap is enforced on the header in decode_image; Pillow's own warning would only add log noise.
Image.MAX_IMAGE_PIXELS = None


def cpu_limit():
    """CPUs this container may use (cgroup v2 cpu.max), else the machine's count."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


THREADS = int(os.environ.get("THREADS", 0)) or cpu_limit()


class Problem(Exception):
    def __init__(self, status, reason, message):
        self.status, self.reason, self.message = status, reason, message


def error(status, reason, message, headers=None):
    kind = "invalid_request_error" if status < 500 else "server_error"
    body = {"error": {"reason": reason, "message": message, "type": kind, "code": reason}}
    return JSONResponse(body, status_code=status, headers=headers)


class State:
    engine = None
    problem = "starting"
    hashes = {}


state = State()
slots = None
inflight = 0


def load():
    missing = [p for p in (DETECTOR_PATH, RECOGNIZER_PATH) if not os.path.isfile(p)]
    if missing:
        state.problem = "model files missing: " + ", ".join(missing)
        return False
    hashes = {"detector": file_sha256(DETECTOR_PATH), "recognizer": file_sha256(RECOGNIZER_PATH)}
    for name, want in (("detector", DETECTOR_SHA256), ("recognizer", RECOGNIZER_SHA256)):
        if want and hashes[name] != want.lower():
            state.problem = f"{name} model sha256 is {hashes[name]}, expected {want.lower()}; refusing to serve"
            return False
    if not (DETECTOR_SHA256 and RECOGNIZER_SHA256):
        log.warning("model hashes are not pinned (DETECTOR_SHA256, RECOGNIZER_SHA256): serving whatever is on disk as %s %s", MODEL_ID, MODEL_VERSION)
    state.hashes = hashes
    state.engine = Engine(DETECTOR_PATH, RECOGNIZER_PATH, det_edge=DET_EDGE, min_score=MIN_SCORE, threads=THREADS)
    state.problem = ""
    log.info("models loaded: %s %s, %d dimensions, %d threads", MODEL_ID, MODEL_VERSION, state.engine.dimensions, THREADS)
    return True


def load_until_ready():
    while True:
        try:
            if load():
                return
        except Exception as exc:  # noqa: BLE001 - a bad model file must not kill the server
            state.problem = f"model load failed: {type(exc).__name__}: {exc}"
        log.warning("not ready: %s", state.problem)
        time.sleep(30)


@contextlib.asynccontextmanager
async def lifespan(_):
    global slots
    slots = asyncio.Semaphore(MAX_JOBS)
    threading.Thread(target=load_until_ready, daemon=True).start()
    yield


app = FastAPI(title="faces", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.exception_handler(Problem)
async def problem_handler(_, exc):
    return error(exc.status, exc.reason, exc.message)


@app.exception_handler(StarletteHTTPException)
async def http_handler(_, exc):
    reason = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "bad_request")
    return error(exc.status_code, reason, str(exc.detail))


@app.exception_handler(Exception)
async def crash_handler(_, exc):
    log.error("unhandled %s", type(exc).__name__)
    return error(500, "internal", "the service failed on this request")


def authorize(request):
    header = request.headers.get("authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else ""
    if not token or not hmac.compare_digest(token.encode(), API_KEY.encode()):
        raise Problem(401, "unauthorized", "a valid bearer key is required")


def model_block():
    return {
        "model": MODEL_ID,
        "version": MODEL_VERSION,
        "method": METHOD,
        "dimensions": state.engine.dimensions if state.engine else None,
        "detector_sha256": state.hashes.get("detector"),
        "recognizer_sha256": state.hashes.get("recognizer"),
    }


@app.get("/health")
async def health():
    if state.engine is None:
        # No detail here: this route takes no key. /v1/status has the reason.
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok"}


@app.get("/v1/status")
async def status(request: Request):
    authorize(request)
    return {
        "ready": state.engine is not None,
        "error": state.problem or None,
        "served_model": SERVED_NAME,
        "face_model": model_block(),
        "limits": {
            "max_images": MAX_IMAGES,
            "max_image_bytes": MAX_IMAGE_BYTES,
            "max_pixels": MAX_PIXELS,
            "max_body_bytes": MAX_BODY_BYTES,
            "max_faces_per_image": MAX_FACES,
            "max_jobs": MAX_JOBS,
            "max_queue": MAX_QUEUE,
            "formats": sorted(FORMATS),
        },
        "detector": {"input_edge": DET_EDGE, "min_score": MIN_SCORE},
        "threads": THREADS,
    }


@app.get("/v1/models")
async def models(request: Request):
    authorize(request)
    return {"object": "list", "data": [{"id": SERVED_NAME, "object": "model", "owned_by": "faces", "capabilities": ["face"]}]}


def decode_image(index, text):
    """One `input` string to an upright RGB image."""
    if not isinstance(text, str) or not text:
        raise Problem(400, "not_an_image", f"input {index} is not a base64 image")
    if text.startswith("data:"):
        head, _, text = text.partition(",")
        if ";base64" not in head:
            raise Problem(400, "not_an_image", f"input {index}: a data URL must be base64")
    if len(text) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise Problem(413, "image_too_large", f"input {index} is over {MAX_IMAGE_BYTES} bytes")
    try:
        raw = base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError):
        raise Problem(400, "not_an_image", f"input {index} is not base64; this model takes images, not text") from None
    try:
        image = Image.open(io.BytesIO(raw))
        if image.format not in FORMATS:
            raise Problem(400, "unsupported_format", f"input {index} is {image.format}; send JPEG, PNG or WebP")
        if image.width * image.height > MAX_PIXELS:
            raise Problem(413, "image_too_large", f"input {index} is over {MAX_PIXELS} pixels")
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Problem:
        raise
    except Image.DecompressionBombError:
        raise Problem(413, "image_too_large", f"input {index} is over {MAX_PIXELS} pixels") from None
    except Exception:  # noqa: BLE001 - Pillow raises many types on damaged files (struct.error in EXIF, ...)
        raise Problem(400, "not_an_image", f"input {index} could not be read as an image") from None
    return image


def model_tag():
    """One string naming everything a vector depends on; every face carries it."""
    return f"{MODEL_ID}@{MODEL_VERSION}#{METHOD}"


def encode_vector(vector, encoding):
    if encoding == "base64":
        return base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode()
    return [float(v) for v in vector]


def work(inputs, encoding):
    engine = state.engine
    tag = model_tag()
    data, images = [], []
    for index, text in enumerate(inputs):
        image = decode_image(index, text)
        found = engine.faces(image, max_faces=MAX_FACES)
        images.append({"index": index, "width": image.width, "height": image.height, "faces": len(found)})
        for face in found:
            data.append(
                {
                    "object": "embedding",
                    "index": len(data),
                    "embedding": encode_vector(face["vector"], encoding),
                    "image": index,
                    "box": [round(v, 6) for v in face["box"]],
                    "landmarks": [[round(x, 6), round(y, 6)] for x, y in face["landmarks"]],
                    "score": round(face["score"], 4),
                    "face_model": tag,
                }
            )
    return data, images


async def read_body(request):
    """The body, refused once it passes the cap whatever Content-Length claimed."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise Problem(413, "body_too_large", f"the request is over {MAX_BODY_BYTES} bytes")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise Problem(413, "body_too_large", f"the request is over {MAX_BODY_BYTES} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    global inflight
    authorize(request)
    if state.engine is None:
        return error(503, "not_ready", "the models are not loaded yet", {"Retry-After": "30"})
    # Every request past this line holds its body in memory until it is done.
    if inflight >= MAX_JOBS + MAX_QUEUE:
        # Take the upload and drop it before answering: a refusal sent while the
        # caller is still writing reaches it as a connection reset, not a 429.
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                break
        return error(429, "busy", "too many requests are waiting; try again shortly", {"Retry-After": "5"})
    inflight += 1
    try:
        raw = await read_body(request)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise Problem(400, "bad_request", "the body is not JSON") from None
        del raw
        if not isinstance(body, dict):
            raise Problem(400, "bad_request", "the body must be a JSON object")
        inputs = body.get("input")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list) or not inputs:
            raise Problem(400, "bad_request", "input must be a base64 image or a list of them")
        if len(inputs) > MAX_IMAGES:
            raise Problem(413, "too_many_images", f"at most {MAX_IMAGES} images per request")
        encoding = body.get("encoding_format") or "float"
        if encoding not in ("float", "base64"):
            raise Problem(400, "bad_request", "encoding_format must be float or base64")
        started = time.monotonic()
        async with slots:
            waited = time.monotonic() - started
            try:
                data, images = await asyncio.to_thread(work, inputs, encoding)
            except Problem:
                raise
            except Exception as exc:  # noqa: BLE001 - answered here so no traceback is written
                log.error("failed: %s", type(exc).__name__)
                return error(500, "internal", "the service failed on this request")
        log.info(
            "done: %d image(s), %d face(s), %.2f s (%.2f s queued)",
            len(images), len(data), time.monotonic() - started, waited,
        )
    finally:
        inflight -= 1
    return {
        "object": "list",
        "model": SERVED_NAME,
        "data": data,
        "images": images,
        "face_model": model_block(),
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }
