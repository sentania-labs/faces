"""Face detection and embedding on the CPU: SCRFD finds faces and five landmarks,
ArcFace turns each aligned face into a 512-float unit vector.

Pure numpy + Pillow around two onnxruntime sessions. The pre- and post-processing
follows insightface's reference code (scrfd.py, face_align.py, arcface_onnx.py) so
the vectors match what that library produces from the same weights; the functions
that carry that contract (decode, nms, similarity, align) take plain arrays and are
tested without a model.
"""
import hashlib

import numpy as np
from PIL import Image

#: Where ArcFace expects the eyes, nose and mouth corners in its 112x112 input.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float64,
)
ALIGNED_EDGE = 112
STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def letterbox(image, edge):
    """Fit an RGB image into the top-left of an edge x edge black square. Returns (array HxWx3 uint8, scale)."""
    width, height = image.size
    scale = min(edge / width, edge / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = image.resize((new_w, new_h), Image.BILINEAR) if (new_w, new_h) != (width, height) else image
    canvas = np.zeros((edge, edge, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = np.asarray(resized)
    return canvas, new_w / width


def anchor_centers(edge, stride):
    cells = edge // stride
    ys, xs = np.mgrid[:cells, :cells]
    centers = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 2) * stride
    return np.repeat(centers, ANCHORS_PER_CELL, axis=0)


def decode(outputs, edge, min_score):
    """SCRFD's nine outputs (scores, boxes, landmarks per stride) to arrays in letterbox pixels.

    Returns (boxes Nx4 as x1,y1,x2,y2, scores N, landmarks Nx5x2), unsorted, before NMS.
    """
    levels = len(STRIDES)
    boxes, scores, points = [], [], []
    for index, stride in enumerate(STRIDES):
        score = np.asarray(outputs[index]).reshape(-1)
        box = np.asarray(outputs[index + levels]).reshape(-1, 4) * stride
        kps = np.asarray(outputs[index + 2 * levels]).reshape(-1, 10) * stride
        centers = anchor_centers(edge, stride)
        keep = score >= min_score
        if not keep.any():
            continue
        c, b, k = centers[keep], box[keep], kps[keep]
        boxes.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=1))
        scores.append(score[keep])
        points.append(k.reshape(-1, 5, 2) + c[:, None, :])
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0, 5, 2), np.float32)
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(points)


def nms(boxes, scores, threshold):
    """Indices to keep, best score first."""
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    keep = []
    while order.size:
        best = order[0]
        keep.append(int(best))
        rest = order[1:]
        x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
        overlap = inter / (areas[best] + areas[rest] - inter)
        order = rest[overlap <= threshold]
    return keep


def similarity(src, dst):
    """The 2x3 similarity transform (rotation, uniform scale, shift) taking src points onto dst (Umeyama)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[1] = -1
    rotation = u @ np.diag(d) @ vt
    variance = src_c.var(axis=0).sum()
    scale = (s * d).sum() / variance if variance > 0 else 1.0
    matrix = np.zeros((2, 3))
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = dst_mean - scale * rotation @ src_mean
    return matrix


def align(image, landmarks):
    """Warp the face onto ArcFace's template. Returns a 112x112 RGB PIL image."""
    forward = similarity(landmarks, ARCFACE_TEMPLATE)
    full = np.vstack([forward, [0, 0, 1]])
    inverse = np.linalg.inv(full)
    # PIL maps OUTPUT pixels to INPUT pixels, so it takes the inverse transform. It
    # also samples at pixel centres (x + 0.5) where the reference (OpenCV) samples at
    # whole coordinates; the shift below makes the two agree.
    a, b, c, d, e, f = inverse[:2].reshape(-1)
    c += 0.5 - 0.5 * (a + b)
    f += 0.5 - 0.5 * (d + e)
    return image.transform((ALIGNED_EDGE, ALIGNED_EDGE), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BILINEAR)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


class Engine:
    """The two models, loaded once. `faces(image)` is the whole job for one picture."""

    def __init__(self, detector_path, recognizer_path, *, det_edge=640, min_score=0.5, nms_threshold=0.4, threads=0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # Idle threads that spin burn the pod's CPU quota between requests.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        self.detector = ort.InferenceSession(str(detector_path), options, providers=providers)
        self.recognizer = ort.InferenceSession(str(recognizer_path), options, providers=providers)
        self.det_input = self.detector.get_inputs()[0].name
        self.rec_input = self.recognizer.get_inputs()[0].name
        self.det_edge = det_edge
        self.min_score = min_score
        self.nms_threshold = nms_threshold
        self.dimensions = int(self.recognizer.get_outputs()[0].shape[-1])
        self.runtime = ort.__version__

    def detect(self, image):
        """Faces in an RGB PIL image: [(box x1,y1,x2,y2, score, landmarks 5x2)] in image pixels, best first."""
        canvas, scale = letterbox(image, self.det_edge)
        blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outputs = self.detector.run(None, {self.det_input: blob})
        boxes, scores, points = decode(outputs, self.det_edge, self.min_score)
        found = []
        for index in nms(boxes, scores, self.nms_threshold):
            found.append((boxes[index] / scale, float(scores[index]), points[index] / scale))
        return found

    def embed(self, image, landmarks):
        aligned = np.asarray(align(image, landmarks), dtype=np.float32)
        blob = ((aligned - 127.5) / 127.5).transpose(2, 0, 1)[None]
        return unit(self.recognizer.run(None, {self.rec_input: blob})[0])

    def faces(self, image, *, min_size=0.0, max_faces=0):
        """Detect and embed. Each face: box and landmarks as fractions of the picture, score, unit vector."""
        width, height = image.size
        result = []
        for box, score, points in self.detect(image):
            x1, y1, x2, y2 = (float(v) for v in box)
            if min(x2 - x1, y2 - y1) < min_size:
                continue
            x1c, y1c = min(max(x1, 0.0), width), min(max(y1, 0.0), height)
            x2c, y2c = min(max(x2, 0.0), width), min(max(y2, 0.0), height)
            result.append(
                {
                    "box": [x1c / width, y1c / height, (x2c - x1c) / width, (y2c - y1c) / height],
                    "landmarks": [[float(px) / width, float(py) / height] for px, py in points],
                    "score": score,
                    "vector": self.embed(image, points),
                }
            )
            if max_faces and len(result) >= max_faces:
                break
        return result
