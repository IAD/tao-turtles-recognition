# Tao Turtles Recognition

[![CI](https://github.com/IAD/tao-turtles-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/IAD/tao-turtles-recognition/actions/workflows/ci.yml)
[![GHCR](https://img.shields.io/badge/GHCR-ghcr.io%2Fiad%2Ftao--turtles--recognition-blue?logo=docker&logoColor=white)](https://github.com/IAD/tao-turtles-recognition/pkgs/container/tao-turtles-recognition)
[![Rust](https://img.shields.io/badge/Rust-1.100%2B-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-blueviolet)](https://onnxruntime.ai/)

**Turtle detection on photos — fast, compact, and entirely on CPU.**

Tao Turtles Recognition is a lightweight computer vision service that finds turtles
in photographs. It accepts an image over HTTP, runs the **YOLO11n** model, and
returns either coordinates and confidence scores as JSON or an annotated photo with
bounding boxes and labels. The service is written in **Rust**, runs inference with
**ONNX Runtime** without PyTorch or a Python runtime, ships as a small Docker
image, and is ready for Kubernetes deployment.

Compared with the original Python/PyTorch implementation, the Rust service is
faster end-to-end, uses ~95 MB RSS instead of ~370 MB, and avoids heavy ML
dependencies in the container. The HTTP API remains compatible with the previous
FastAPI service.

## Example

<p align="center">
  <img src="src/assets/turtle-detection.jpg" alt="Turtle detection result: a red bounding box around the detected turtle" width="720">
</p>

<p align="center">
  <em>Photo <code>photos/Darnell/Darnell-3.jpg</code>: a turtle detected with 94.5% confidence —
  the red bounding box and <code>turtle: 94%</code> label are produced by
  <code>/img_object_detection_to_img</code> or <code>turtle-detect --out</code>.</em>
</p>

## Features

- **Web UI and HTTP API**: open `/` for a focused turtle-photo upload page that
  detects turtles automatically and shows clickable cropped regions at full size;
  open `/about` (also `/docs`) for API reference and technical details. HTTP
  endpoints include `/img_object_detection_to_json`,
  `/img_object_detection_to_img`, and `/healthcheck`.
- **`turtle-detect` CLI**: batch detection over files/directories, JSON output,
  annotated JPEG export, and a built-in latency/throughput benchmark.
- **CPU-only and low memory footprint**: one ONNX Runtime session per process,
  configurable via `THREADS` and `SESSIONS`.
- **Production-ready packaging**: compact Docker image (~161 MB), Compose,
  Kubernetes manifest with probes and a non-root security context, CI, and
  automated image publishing to GHCR.
- **Verified accuracy**: unit tests for preprocessing and NMS, an integration test
  on a real photo, and bounding boxes matching the original Ultralytics model.

The Rust project lives at the repository root; the previous Python implementation
has been removed. Test data and training artifacts are kept at the root in
`datasets/`, `photos/`, and `runs/` (excluded from the Docker build context via
`.dockerignore`). The Go utility in `scripts/crop.go` and its dependencies are
preserved as well.

## Project layout

- `src/` — library and two binaries:
  - `turtle-server` — HTTP API:
    - `GET /` — built-in web UI focused on uploading a turtle photo and viewing
      detected regions;
    - `GET /about` and `GET /docs` — API reference, example request, performance
      highlights and technical details;
    - `GET /healthcheck` → `{"healthcheck":"Everything OK!"}`;
    - `POST /img_object_detection_to_json` — multipart, field `file`; returns
      `{"detect_objects": [...], "detect_objects_names": "..."}`;
    - `POST /img_object_detection_to_img` — multipart, field `file`; returns a JPEG
      with drawn boxes and labels (quality 85);
    - `GET /assets/turtle-detection.jpg`, `GET /assets/sample-input.jpg` — example
      images embedded into the server binary.
  - `turtle-detect` — CLI: detection on files/directories, JSON output, annotated
    JPEG export, and benchmarking.
- `models/best.onnx` — YOLO11n model (one class `turtle`, `1x3x640x640`, opset 17,
  ~11 MB), exported from `runs/detect/train/weights/best.pt`.
- `datasets/` — YOLO dataset (`train`/`valid`/`test` + `data.yaml`).
- `photos/` — turtle photos for validation and benchmarks.
- `runs/` — training artifacts and original weights
  (`runs/detect/train/weights/best.pt`, `last.pt`) used to re-export the model.
- `scripts/export_model.py` — re-exports `.pt → .onnx` via Ultralytics (needed only
  when preparing the model; Python is not used at runtime).
- `scripts/bench_python.py` — optional Python baseline for comparison.
- `scripts/crop.go`, `go.mod`, `go.sum`, `scripts/vendor/` — preserved Go utility
  for cropping detected turtles via the API (not used in build or deployment).
- `tests/` — library unit tests and an integration test on a real photo
  (`tests/fixtures/yak-4.jpg`; `test_image.jpg` is also kept there).
- `src/assets/index.html` — built-in web UI (served at `/` and `/docs`).
- `src/assets/turtle-detection.jpg` — example detection result used in this README
  and on the web UI.
- `src/assets/sample-input.jpg` — example input photo for the "Try example turtle"
  button on the web UI.
- `Dockerfile`, `docker-compose.yaml` — containerization.
- `deploy/kubernetes.yaml` — example Deployment + Service for Kubernetes.
- `.github/workflows/ci.yml` — CI: formatting, clippy, tests, build, CLI smoke
  test, Docker image build, and container smoke test.
- `.github/workflows/publish.yml` — on PR merge to `main`: tests, creation of the
  next `vX.Y.Z` tag, image build (`linux/amd64`), and publishing to GHCR
  (`latest` + version tag).
- `Makefile`, `Cargo.toml`, `Cargo.lock`, `LICENSE`.
- `bin/` — locally built release binaries from `make build` (ignored by git; see
  `.gitignore`).

## Requirements

- Rust >= 1.92 (MSRV of `ort 2.0.0-rc.15`; tested with Rust 1.100).
- Linux x86-64. The Docker images are based on Debian 13 trixie; a local build
  needs a similarly recent Linux toolchain (Debian 13 / Ubuntu 24.04+).
- ONNX Runtime 1.31 official Microsoft CPU build is loaded dynamically at
  runtime via `ORT_DYLIB_PATH`. Unlike `ort`'s statically linked pyke prebuilt,
  this official build uses runtime CPU feature dispatch and works on x86-64 CPUs
  **without AVX/AVX2** (e.g. older Celeron/Pentium nodes). Run `make ort` to
  download the pinned build into `.onnxruntime/`; Docker images include it
  automatically.
- Network access is required for `make ort` / Docker build to download ONNX
  Runtime and for Cargo to fetch crates.
- Docker with BuildKit (or Docker Compose) for `docker-*` targets.
- Python with `ultralytics` (and `torch` for the PyTorch baseline) for
  `export-model` / `bench-python`.

## Quick start

All commands are run from the repository root:

```bash
make build          # cargo build --release --locked + bin/turtle-server, bin/turtle-detect
make ort            # download official ONNX Runtime into .onnxruntime/
make test           # unit tests + integration test on a real photo
make lint           # cargo fmt --check + clippy -D warnings

make run            # starts the server with ORT_DYLIB_PATH configured
# or directly:
ORT_DYLIB_PATH="$PWD/.onnxruntime/lib/libonnxruntime.so.1.31.0" \
  ./bin/turtle-server --model models/best.onnx --port 8001
```

API check:

```bash
curl http://127.0.0.1:8001/healthcheck
curl -X POST -F "file=@tests/fixtures/yak-4.jpg" \
  http://127.0.0.1:8001/img_object_detection_to_json
curl -X POST -F "file=@tests/fixtures/yak-4.jpg" \
  -o annotated.jpg http://127.0.0.1:8001/img_object_detection_to_img
```

CLI:

```bash
# `make ort` and export ORT_DYLIB_PATH as shown above when running binaries directly
# Text / JSON output
./bin/turtle-detect --model models/best.onnx tests/fixtures/yak-4.jpg
./bin/turtle-detect --model models/best.onnx --json tests/fixtures/yak-4.jpg

# Annotated JPEG
./bin/turtle-detect --model models/best.onnx \
  tests/fixtures/yak-4.jpg --out annotated.jpg

# Benchmark over directories
./bin/turtle-detect --model models/best.onnx \
  --threads 8 --bench 5 --warmup 2 --json tests/fixtures

# Via make
make detect INPUTS="tests/fixtures/yak-4.jpg" ARGS="--json"
make bench INPUTS="tests/fixtures" BENCH=5 THREADS=8
```

Photos and datasets are stored in `photos/` and `datasets/`; for benchmarking you
can point at specific directories (default `PHOTOS_DIR ?= photos`):

```bash
make bench INPUTS="photos/Yak photos/Kamon" BENCH=5 THREADS=8
make bench-python BACKEND=torch INPUTS="photos/Yak photos/Kamon"
```

### Runtime options

Both binaries support:

| Flag | Env | Default | Description |
|---|---|---|---|
| `--model` | `MODEL` | `models/best.onnx` | path to the ONNX model |
| `--conf` | `CONF` | `0.5` | confidence threshold |
| `--iou` | `IOU` | `0.7` | NMS IoU threshold |
| `--max-det` | `MAX_DET` | `300` | maximum detections per image |
| `--threads` | `THREADS` | `0` (auto) | intra-op threads per ORT session; auto = `min(available_parallelism, 8)` |
| `--sessions` | `SESSIONS` | `1` | number of independent ORT sessions in the pool (for concurrent requests) |
| `--names` | `NAMES` | from model metadata | comma-separated class name override |

`turtle-server` additionally supports `--host`/`HOST` (default `0.0.0.0`) and
`--port`/`PORT` (default `8001`).

## Docker

```bash
make docker-build
make docker-run PORT=8001 THREADS=8

# Manual publish (after docker login ghcr.io)
make docker-publish

# Or with Compose
make docker-compose-up
make docker-compose-down
```

Or directly:

```bash
docker build -t ghcr.io/iad/tao-turtles-recognition:latest .
docker run --rm -p 8001:8001 -e THREADS=8 ghcr.io/iad/tao-turtles-recognition:latest
```

The `Dockerfile` is multi-stage:

- builder: `rust:1.100-slim-trixie` (downloads the verified official ONNX Runtime
  tarball and builds `turtle-server` and `turtle-detect`);
- runtime: `debian:trixie-slim` with only the required runtime libraries
  (`libstdc++6`, `ca-certificates`, `curl` for the healthcheck);
- ONNX Runtime shared library is copied to `/usr/local/lib/onnxruntime/` and
  configured via `ORT_DYLIB_PATH`;
- runs as unprivileged `USER 65532:65532`;
- model is baked into `/models/best.onnx`;
- includes a `HEALTHCHECK` against `/healthcheck`;
- CI builds and publishes `linux/amd64` images.

`docker-compose.yaml` runs the service with a `read_only` root filesystem,
`cap_drop: ALL`, `no-new-privileges`, and a healthcheck.

## Publishing (CI/CD)

Workflows live in `.github/workflows/`:

1. **CI** (`.github/workflows/ci.yml`) — on push/PR to `main`:
   - `cargo fmt --check`;
   - `cargo clippy -D warnings`;
   - `cargo test --locked`;
   - release build and CLI smoke test;
   - Docker image build and container smoke test (healthcheck, JSON, JPEG).
2. **Publish** (`.github/workflows/publish.yml`) — on PR merge to `main`:
   - re-runs tests;
   - creates and pushes the next `vX.Y.Z` tag (increments patch from the latest tag);
   - builds and pushes the image to GHCR:
     - `ghcr.io/<owner>/<repo>:latest`
     - `ghcr.io/<owner>/<repo>:vX.Y.Z`.

For publishing, the repository must allow the GitHub Actions token to use
`contents: write` and `packages: write` (declared in the workflow). After the
first push, the GHCR package can be made public manually if needed
(package Settings → Change visibility) and linked to the repository.

Pull the image:

```bash
docker pull ghcr.io/iad/tao-turtles-recognition:latest
docker run --rm -p 8001:8001 -e THREADS=4 ghcr.io/iad/tao-turtles-recognition:latest
```

## Kubernetes

An example manifest is provided in `deploy/kubernetes.yaml` (Deployment +
ClusterIP Service):

```bash
kubectl apply -f deploy/kubernetes.yaml
kubectl rollout status deployment/tao-turtles-recognition
```

The manifest includes:

- `readinessProbe`/`livenessProbe` on `/healthcheck`;
- `readOnlyRootFilesystem: true`, `runAsNonRoot`, `runAsUser: 65532`,
  `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`;
- `requests: cpu 500m / memory 128Mi`, `limits: cpu 1 / memory 512Mi`;
- `THREADS=1` matching the CPU limit; adjust `THREADS` if you change the CPU
  limit (typically no more than the CPU count and no more than 8 for this small
  model);
- replace the `ghcr.io/iad/tao-turtles-recognition:latest` image with a specific
  tag if needed.

### Production deployment

The production cluster runs the service from the `home.iadlab.ru` deployment
manifests (`~/dev/servers/home.iadlab.ru/isturtle.iadlab.ru/isturtle.yml`):
a single replica exposed on port `8001` behind the `isturtle.iadlab.ru` ingress
with cert-manager TLS. The deployment pulls
`ghcr.io/iad/tao-turtles-recognition:latest` (with `imagePullPolicy: Always`)
and expects the server to listen on port `8001`. The `home.iadlab.ru` Makefile
provides the `deploy-isturtle` target for applying that manifest.

To release a new image:

1. Open and merge a PR into `main`. The publish workflow runs tests, creates
   the next `vX.Y.Z` tag, and pushes both `:latest` and `:vX.Y.Z` images to GHCR.
2. Wait for the publish workflow to finish, then apply/restart the production
   deployment so it pulls the new image. From this repository run:

```bash
make deploy
```

or do the same steps manually:

```bash
# Apply the manifest from the home.iadlab.ru repository.
make -C ~/dev/servers/home.iadlab.ru deploy-isturtle

# Restart the deployment to pull the fresh :latest image and wait for rollout.
kubectl rollout restart deployment/isturtleiadlabru
kubectl rollout status deployment/isturtleiadlabru --timeout=120s

# Check the deployed service.
curl https://isturtle.iadlab.ru/healthcheck
```

Individual Makefile targets are available as well:

| Target | Action |
|---|---|
| `make deploy-apply` | Run `make -C ~/dev/servers/home.iadlab.ru deploy-isturtle`. |
| `make deploy-restart` | Restart `deployment/isturtleiadlabru` and wait for the rollout. |
| `make deploy-verify` | Check `https://isturtle.iadlab.ru/healthcheck`. |
| `make deploy` | Run all three steps in order. |

Override `HOME_IADLAB_DIR`, `KUBECTL`, or `ISTURTLE_URL` if your paths or
cluster connection differ (for example, `make deploy KUBECTL=/path/to/bin/k`).

## Compatibility with the previous API

- Preprocessing matches Ultralytics YOLO11:
  - RGB channel order;
  - aspect-preserving letterbox with padding color 114 and bilinear resize
    (`fast_image_resize`, close to OpenCV `INTER_LINEAR`);
  - normalization to `0..1`, NCHW layout.
- Postprocessing: `conf` filtering, xywh→xyxy conversion, class-aware NMS (`iou`),
  `max_det`, and rescaling/clipping boxes back to the original image size.
- JSON response fields match: `name`, `confidence`, `xmin`, `xmax`, `ymin`, `ymax`,
  plus `detect_objects_names`.
- On `tests/fixtures/yak-4.jpg`:
  - Python + Ultralytics ONNX Runtime: `conf=0.9171`,
    bbox `[1219.70, 435.92, 1474.40, 651.38]`;
  - Rust + ONNX Runtime: `conf=0.9177`,
    bbox `[1219.67, 435.91, 1474.48, 651.42]`.

Differences: `/` and `/docs` serve an interactive human-friendly web UI instead of
Swagger/OpenAPI; there is no machine-readable OpenAPI schema. Boxes and labels are
rendered with a minimal built-in renderer instead of Ultralytics Annotator.

## Local benchmark results

Measured on an AMD Ryzen 9 9955HX (16 cores / 32 threads), Linux x86_64.
19 photos from `photos/Yak` and `photos/Kamon`, 3 iterations after 2 warmup runs,
one image at a time (latency without the HTTP layer). Timings include JPEG
reading, decoding, preprocessing, inference, and postprocessing.

| Implementation | mean, ms | p50, ms | p95, ms | img/s |
|---|---:|---:|---:|---:|
| Python + Ultralytics + PyTorch (original) | 36.47 | 38.13 | 45.23 | 27.4 |
| Python + Ultralytics + ONNX Runtime | 36.10 | 37.81 | 44.10 | 27.7 |
| Rust + ONNX Runtime, `--threads 8` | 31.3 | 32.1 | 37.2 | 32.0 |

Memory: the Rust server uses ~95 MB RSS after the first request, compared with
~370 MB for a Python process with Ultralytics/PyTorch loaded. Tune `THREADS` to
the pod CPU limit in Kubernetes; INT8/OpenVINO/NCNN could be evaluated as a next
optimization step.

Reproduce the baseline (in an environment with Ultralytics):

```bash
make bench-python BACKEND=torch INPUTS="photos/Yak photos/Kamon"
make bench-python BACKEND=onnx INPUTS="photos/Yak photos/Kamon"
```

## Model export

```bash
# in an environment with ultralytics, from the repository root
python scripts/export_model.py \
  --pt runs/detect/train/weights/best.pt \
  --out models/best.onnx --imgsz 640 --opset 17
# or
make export-model
```

By default, the script and `make export-model` use the checkpoint at
`runs/detect/train/weights/best.pt`.

## Limitations and next steps

- The model has a static input (`1x3x640x640`); a different or dynamic input size
  requires a separate export and shape-handling changes.
- No INT8/OpenVINO/NCNN execution provider yet — the standard CPUExecutionProvider
  from `ort` is used.
- EXIF orientation of JPEGs is not applied (same as the previous Python version
  with PIL `.convert("RGB")`).
- No machine-readable OpenAPI schema or Prometheus metrics; `/` and `/docs` serve
  the built-in web UI, and logging is handled by `tracing` to stderr.
- For Kubernetes: keep `THREADS` <= CPU limit and `SESSIONS=1` for sequential
  workloads; scale horizontally with replicas.
