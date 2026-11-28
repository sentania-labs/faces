# CPU-only face detection and embedding. No model weights in the image: the
# insightface model packs are licensed for non-commercial research use only and
# must never be published here. Both models are read from /models at runtime
# (see README.md).
FROM python:3.12-slim-trixie@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
COPY requirements.txt constraints.txt /tmp/
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt \
 && pip check \
 && python -c "import onnxruntime, numpy, PIL, fastapi; print('ok', onnxruntime.__version__, numpy.__version__, PIL.__version__)"
RUN useradd --uid 10001 --create-home --home-dir /home/app app
COPY app /opt/faces/app
WORKDIR /opt/faces
USER 10001
# HOME on the writable tmpfs: libraries that write under it must not fail on a read-only root.
ENV PYTHONUNBUFFERED=1 \
    HOME=/tmp
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "75"]
