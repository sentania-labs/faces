# faces

CPU face detection and face embeddings behind the OpenAI embeddings shape. Send
pictures, get back every face in them: where it is and a 512-float vector that says
whose face it is. Two vectors of the same person point the same way; grouping and
naming people is the caller's job.

- **Detector**: SCRFD-10GF (`det_10g.onnx`), five landmarks per face.
- **Recognizer**: ArcFace ResNet-50 trained on WebFace600K (`w600k_r50.onnx`), 512
  floats, unit length.
- Both are from insightface's `buffalo_l` pack and run on `onnxruntime` (CPU). The
  pre- and post-processing here follows insightface's reference code; vectors agree
  with that library's to a cosine of 0.997 or better (the difference is image
  resampling).
- **The weights are not in this repository or its image.** The insightface model
  packs are published for non-commercial research use only. This service reads them
  from `/models` at runtime; whoever runs it supplies them and answers for the use.

## API

Every route but `/health` needs `Authorization: Bearer <FACES_API_KEY>`.

### `POST /v1/embeddings`

```json
{"model": "faces", "input": ["<base64 JPEG>", "data:image/png;base64,..."], "encoding_format": "float"}
```

`input` is one image or a list (JPEG, PNG or WebP; base64 or a base64 data URL).
The detector looks at the picture scaled to fit 640 x 640, so a face needs to be
roughly a fortieth of the long edge or more to be found.
EXIF rotation is applied first, so boxes are in the picture as a person sees it.
`encoding_format` is `float` (default) or `base64` (little-endian float32, the
OpenAI convention; about a third of the size).

```json
{
  "object": "list",
  "model": "faces",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.0123, "... 512 floats, unit length"],
      "image": 0,
      "box": [0.412, 0.180, 0.095, 0.171],
      "landmarks": [[0.44, 0.24], [0.48, 0.24], [0.46, 0.27], [0.44, 0.30], [0.48, 0.30]],
      "score": 0.91,
      "face_model": "insightface/buffalo_l@v0.7#scrfd-arcface-aligned-v1"
    }
  ],
  "images": [{"index": 0, "width": 1280, "height": 886, "faces": 1}],
  "face_model": {"model": "insightface/buffalo_l", "version": "v0.7", "method": "scrfd-arcface-aligned-v1", "dimensions": 512, "detector_sha256": "...", "recognizer_sha256": "..."},
  "usage": {"prompt_tokens": 0, "total_tokens": 0}
}
```

- **One entry per face, not per input.** `image` is the position of the input the
  face came from. A picture with no face adds no entry: that is an answer, not an
  error. Faces of one image are in detector-confidence order.
- `box` is `[x, y, width, height]`; `landmarks` are `[x, y]` for the eye on the
  picture's left, the eye on its right, the nose, the mouth corner on the left and
  the mouth corner on the right. All are fractions of the picture's width and height.
- `score` is the detector's confidence (0.5 and up are returned; filter higher
  yourself). Small or blurred faces score lower and embed worse.
- `face_model` on each face names the model, its version and the method. **Compare
  vectors only when this string is equal**, and store it beside every vector.
- Behind a gateway that rebuilds the response (LiteLLM does), the top-level `images`
  and `face_model` objects are dropped and `model` is renamed; everything inside
  `data` survives. Use the per-face fields.

A whole picture finds more than a crop does: the detector wants context around a
face. Send the picture (a long edge of about 1280 is plenty), not tight crops. A
crop works when it keeps a margin of about half the face's width on every side.

### Comparing

Cosine similarity of two faces is their dot product (the vectors are unit length).

| similarity | meaning |
|---|---|
| 0.5 and up | same person, safe to group without asking |
| 0.3 to 0.5 | probably the same person: suggest it, let a person confirm |
| under 0.3 | different people, or a face too small, turned or blurred to tell |

These are the conventional operating points for this recognizer; `docs/lfw-eval.md`
has what this service measured on a public benchmark. Children and people decades
apart in age sit lower than adults photographed in one year: compare against a
person's several confirmed faces (or their mean, re-normalized), not one.

### Errors

`{"error": {"reason": "...", "message": "...", "type": "...", "code": "<reason>"}}`

| status | reason | when |
|---|---|---|
| 400 | `not_an_image` | the input is text, bad base64 or unreadable |
| 400 | `unsupported_format` | not JPEG, PNG or WebP |
| 400 | `bad_request` | body is not the shape above |
| 401 | `unauthorized` | missing or wrong key |
| 413 | `image_too_large`, `too_many_images`, `body_too_large` | over a limit in `/v1/status` |
| 429 | `busy` | too many requests already waiting (`Retry-After: 5`) |
| 503 | `not_ready` | models not loaded (`Retry-After: 30`) |
| 500 | `internal` | anything else |

### `GET /v1/status`, `GET /v1/models`, `GET /health`

`/v1/status`: ready or the reason not, the model block with both weight hashes, the
limits, the detector settings. `/v1/models`: one model, with `"capabilities":
["face"]`. `/health`: 200 once both models are loaded, 503 before (no key, no detail).

## Running it

```sh
docker run -e FACES_API_KEY=... -v /path/to/models:/models:ro -p 8000:8000 ghcr.io/sentania-labs/faces:<version>
```

`/models/buffalo_l/det_10g.onnx` and `/models/buffalo_l/w600k_r50.onnx` come from
insightface's `buffalo_l.zip` (release v0.7 of github.com/deepinsight/insightface).
Until both are there the service answers 503 and looks again every 30 s.

| variable | default | |
|---|---|---|
| `FACES_API_KEY` | required | the bearer key |
| `DETECTOR_MODEL`, `RECOGNIZER_MODEL` | `/models/buffalo_l/...` | paths |
| `DETECTOR_SHA256`, `RECOGNIZER_SHA256` | unset | when set, a file that does not match is refused; set both in any real deployment |
| `MODEL_ID`, `MODEL_VERSION` | `insightface/buffalo_l`, `v0.7` | reported with every vector; change them when the weights change |
| `SERVED_MODEL_NAME` | `faces` | the name in `/v1/models` and responses |
| `MIN_SCORE` | `0.5` | detector confidence floor |
| `MAX_IMAGES`, `MAX_IMAGE_BYTES`, `MAX_PIXELS`, `MAX_BODY_BYTES`, `MAX_FACES` | 16, 8 MiB, 40 MP, 96 MiB, 64 | limits |
| `MAX_JOBS`, `MAX_QUEUE` | 1, 4 | requests worked at once, and how many may wait (each holds its body in memory); beyond that 429 |
| `THREADS` | the container's CPU limit | onnxruntime threads |

Nothing is kept: no image and no vector is logged or stored. The service's own
log line per request has counts and timings only.

## Checks

`scripts/check.sh` (syntax and the tests, no model needed) and
`scripts/smoke.sh IMAGE [MODEL_DIR [PHOTO]]` (boots the image; with a model
directory it also finds real faces). CI runs both without models. A release is a
`vX.Y.Z` tag on `main`; the image is published once per version and never
overwritten.
