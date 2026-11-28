import numpy as np
from PIL import Image

from app.engine import ARCFACE_TEMPLATE, align, anchor_centers, decode, letterbox, nms, similarity, unit


def test_letterbox_keeps_aspect_and_pads_bottom_right():
    canvas, scale = letterbox(Image.new("RGB", (1280, 640), (255, 0, 0)), 640)
    assert canvas.shape == (640, 640, 3) and scale == 0.5
    assert canvas[319, 639, 0] == 255 and canvas[320:, :, :].max() == 0


def test_anchor_centers_two_per_cell_in_row_order():
    centers = anchor_centers(64, 32)
    assert centers.tolist() == [[0, 0], [0, 0], [32, 0], [32, 0], [0, 32], [0, 32], [32, 32], [32, 32]]


def fake_outputs(edge, hits):
    """Nine SCRFD outputs, all zero score but for `hits`: {(stride, anchor index): (score, box distances, kps)}."""
    scores, boxes, points = [], [], []
    for stride in (8, 16, 32):
        count = (edge // stride) ** 2 * 2
        s, b, k = np.zeros((count, 1), np.float32), np.zeros((count, 4), np.float32), np.zeros((count, 10), np.float32)
        for (hit_stride, index), (score, box, kps) in hits.items():
            if hit_stride == stride:
                s[index], b[index], k[index] = score, box, kps
        scores.append(s), boxes.append(b), points.append(k)
    return scores + boxes + points


def test_decode_turns_distances_into_pixels():
    # stride 16, anchor 2 is cell (1, 0): centre (16, 0).
    outputs = fake_outputs(64, {(16, 2): (0.9, [1, 0, 2, 3], [0.5, 0.5] * 5)})
    boxes, scores, points = decode(outputs, 64, 0.5)
    assert boxes.tolist() == [[0.0, 0.0, 48.0, 48.0]]
    assert np.allclose(scores, [0.9]) and points.shape == (1, 5, 2)
    assert points[0, 0].tolist() == [24.0, 8.0]


def test_decode_nothing_above_threshold():
    boxes, scores, points = decode(fake_outputs(64, {}), 64, 0.5)
    assert boxes.shape == (0, 4) and scores.shape == (0,) and points.shape == (0, 5, 2)


def test_nms_drops_the_weaker_overlap_and_keeps_best_first():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300]], np.float32)
    assert nms(boxes, np.array([0.8, 0.9, 0.7], np.float32), 0.4) == [1, 2]


def test_similarity_recovers_rotation_scale_and_shift():
    angle, scale, shift = 0.4, 2.5, np.array([30.0, -12.0])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    src = (ARCFACE_TEMPLATE - shift) @ rotation / scale  # so that scale * R @ src + shift == template
    matrix = similarity(src, ARCFACE_TEMPLATE)
    assert np.allclose(matrix[:, :2], scale * rotation, atol=1e-6) and np.allclose(matrix[:, 2], shift, atol=1e-6)


def test_align_puts_the_landmarks_on_the_template():
    # A white dot at each landmark of a face three times the template's size, shifted.
    landmarks = ARCFACE_TEMPLATE * 3 + [40, 25]
    picture = np.zeros((420, 420, 3), np.uint8)
    for x, y in landmarks:
        picture[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3] = 255
    aligned = np.asarray(align(Image.fromarray(picture), landmarks))
    assert aligned.shape == (112, 112, 3)
    for x, y in ARCFACE_TEMPLATE:
        assert aligned[round(y), round(x)].min() > 128
    assert aligned[5, 5].max() == 0


def test_unit_length():
    assert np.isclose(np.linalg.norm(unit([3.0, 4.0])), 1.0) and unit([0.0, 0.0]).tolist() == [0.0, 0.0]
