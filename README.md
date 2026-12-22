# Tao Turtles Recognition

[![CI](https://github.com/IAD/tao-turtles-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/IAD/tao-turtles-recognition/actions/workflows/ci.yml)
[![GHCR](https://img.shields.io/badge/GHCR-ghcr.io%2Fiad%2Ftao--turtles--recognition-blue?logo=docker&logoColor=white)](https://github.com/IAD/tao-turtles-recognition/pkgs/container/tao-turtles-recognition)
[![Rust](https://img.shields.io/badge/Rust-1.100%2B-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-blueviolet)](https://onnxruntime.ai/)

**Распознавание черепах на фотографиях — быстро, компактно и полностью на CPU.**

Tao Turtles Recognition — лёгкий сервис компьютерного зрения для поиска черепах на
фотографиях. Он принимает изображение по HTTP, находит черепах нейросетью
**YOLO11n** и возвращает координаты и уверенность в JSON либо готовую фотографию с
рамками и подписями. Сервис написан на **Rust**, инференс работает через
**ONNX Runtime** без PyTorch и Python в рантайме, упакован в небольшой
multi-arch Docker-образ и готов к деплою в Kubernetes.

По сравнению с исходной Python/PyTorch-версией Rust-сервис быстрее в end-to-end
бенчмарке, потребляет ~95 МБ RSS вместо ~370 МБ и не тянет в контейнер тяжёлые
ML-зависимости. API полностью совместим с прежним FastAPI-сервисом.

## Пример работы

<p align="center">
  <img src="docs/images/turtle-detection.jpg" alt="Распознавание черепахи: красная рамка вокруг найденной черепахи" width="720">
</p>

<p align="center">
  <em>Фото <code>photos/Darnell/Darnell-3.jpg</code>: найдена черепаха с уверенностью 94.5% —
  красная рамка и подпись <code>turtle: 94%</code> добавляются эндпоинтом
  <code>/img_object_detection_to_img</code> или CLI <code>turtle-detect --out</code>.</em>
</p>

## Возможности

- **HTTP API**: `/img_object_detection_to_json` для координат и `/img_object_detection_to_img`
  для аннотированного JPEG; есть `/healthcheck` для Kubernetes-проб.
- **CLI `turtle-detect`**: пакетная детекция по файлам/директориям, JSON, сохранение
  результата с рамками и встроенный бенчмарк латентности/пропускной способности.
- **CPU-only и низкое потребление памяти**: один ONNX Runtime session на процесс,
  настраиваемые `THREADS`/`SESSIONS`.
- **Готовность к эксплуатации**: компактный Docker-образ (~161 МБ), Compose,
  Kubernetes-манифест с probes и non-root security context, CI и автоматическая
  публикация multi-arch образа в GHCR.
- **Проверенное качество**: тесты препроцессинга и NMS, интеграционный тест на
  реальном фото, совпадение координат с оригинальной моделью Ultralytics.

Rust-проект находится в корне репозитория; прежняя Python-версия удалена.
Тестовые данные и артефакты возвращены в корень: `datasets/`, `photos/`, `runs/`
(они не участвуют в сборке Docker-образа и исключены из контекста через
`.dockerignore`). Go-утилита `scripts/crop.go` с зависимостями также сохранена.

## Что внутри

- `src/` — библиотека и два бинарника:
  - `turtle-server` — HTTP API:
    - `GET /healthcheck` → `{"healthcheck":"Everything OK!"}`
    - `POST /img_object_detection_to_json` — multipart, поле `file`; возвращает
      `{"detect_objects": [...], "detect_objects_names": "..."}`;
    - `POST /img_object_detection_to_img` — multipart, поле `file`; возвращает
      JPEG с нарисованными bbox (quality 85);
    - `GET /` — редирект на `/healthcheck`.
  - `turtle-detect` — CLI: детекция на файлах/директориях, JSON, сохранение
    аннотированного JPEG, бенчмарк.
- `models/best.onnx` — YOLO11n (1 класс `turtle`, `1x3x640x640`, opset 17, ~11 МБ),
  экспорт `runs/detect/train/weights/best.pt`.
- `datasets/` — датасет YOLO (`train`/`valid`/`test` + `data.yaml`).
- `photos/` — фотографии черепах для проверки и бенчмарков.
- `runs/` — артефакты обучения и исходные веса (`runs/detect/train/weights/best.pt`,
  `last.pt`), используются для повторного экспорта модели.
- `scripts/export_model.py` — повторный экспорт `.pt → .onnx` через Ultralytics
  (нужен только при подготовке модели, в рантайме Python не используется).
- `scripts/bench_python.py` — опциональный Python-baseline для сравнения.
- `scripts/crop.go`, `go.mod`, `go.sum`, `scripts/vendor/` — сохранённая
  Go-утилита для обрезки найденных черепах через API (в сборке/деплое не участвует).
- `tests/` — unit-тесты библиотеки и интеграционный тест на реальном фото
  (`tests/fixtures/yak-4.jpg`; там же сохранён `test_image.jpg`).
- `docs/images/turtle-detection.jpg` — пример результата распознавания для README.
- `Dockerfile`, `docker-compose.yaml` — контейнеризация.
- `deploy/kubernetes.yaml` — пример Deployment + Service для Kubernetes.
- `.github/workflows/ci.yml` — CI: форматирование, clippy, тесты, сборка,
  CLI smoke-test, сборка Docker-образа и smoke-test контейнера.
- `.github/workflows/publish.yml` — при мердже PR в `main`: тесты, создание
  следующего тега `vX.Y.Z`, сборка multi-arch образа (`linux/amd64`,
  `linux/arm64`) и публикация в GHCR (`latest` + тег версии).
- `Makefile`, `Cargo.toml`, `Cargo.lock`, `LICENSE`.
- `bin/` — локально собранные release-бинарники после `make build`
  (в git не коммитятся, см. `.gitignore`).

## Требования

- Rust >= 1.92 (MSRV `ort 2.0.0-rc.15`; проверено на Rust 1.100).
- Linux-окружение сборки/рантайма должно иметь glibc >= 2.38 и libstdc++ с
  `GLIBCXX_3.4.31` (Debian 13 trixie / Ubuntu 24.04+): предсобранный ONNX Runtime
  1.31 для `ort` требует эти символы. Поэтому Docker-образы основаны на trixie.
- На этапе сборки нужен доступ в сеть: `ort` с фичей `download-binaries`
  скачивает ONNX Runtime и линкует его в бинарник. Отдельный `onnxruntime.so`
  в рантайме не нужен.
- Для `docker-*` — Docker с BuildKit (или Docker Compose).
- Для `export-model` / `bench-python` — Python с `ultralytics` (и `torch` для
  PyTorch-baseline).

## Быстрый старт

Все команды выполняются из корня репозитория:

```bash
make build          # cargo build --release --locked + bin/turtle-server, bin/turtle-detect
make test           # unit-тесты + интеграционный тест на фото
make lint           # cargo fmt --check + clippy -D warnings

./bin/turtle-server --model models/best.onnx --port 8001
```

Проверка API:

```bash
curl http://127.0.0.1:8001/healthcheck
curl -X POST -F "file=@tests/fixtures/yak-4.jpg" \
  http://127.0.0.1:8001/img_object_detection_to_json
curl -X POST -F "file=@tests/fixtures/yak-4.jpg" \
  -o annotated.jpg http://127.0.0.1:8001/img_object_detection_to_img
```

CLI:

```bash
# Текст / JSON
./bin/turtle-detect --model models/best.onnx tests/fixtures/yak-4.jpg
./bin/turtle-detect --model models/best.onnx --json tests/fixtures/yak-4.jpg

# Аннотированный JPEG
./bin/turtle-detect --model models/best.onnx \
  tests/fixtures/yak-4.jpg --out annotated.jpg

# Бенчмарк по директориям
./bin/turtle-detect --model models/best.onnx \
  --threads 8 --bench 5 --warmup 2 --json tests/fixtures

# Через make
make detect INPUTS="tests/fixtures/yak-4.jpg" ARGS="--json"
make bench INPUTS="tests/fixtures" BENCH=5 THREADS=8
```

Фото и датасеты лежат в `photos/` и `datasets/`; для бенчмарка можно указать
конкретные директории (по умолчанию `PHOTOS_DIR ?= photos`):

```bash
make bench INPUTS="photos/Yak photos/Kamon" BENCH=5 THREADS=8
make bench-python BACKEND=torch INPUTS="photos/Yak photos/Kamon"
```

### Параметры запуска

Оба бинарника поддерживают:

| Флаг | Env | По умолчанию | Описание |
|---|---|---|---|
| `--model` | `MODEL` | `models/best.onnx` | путь к ONNX-модели |
| `--conf` | `CONF` | `0.5` | порог уверенности |
| `--iou` | `IOU` | `0.7` | IoU для NMS |
| `--max-det` | `MAX_DET` | `300` | максимум детекций на фото |
| `--threads` | `THREADS` | `0` (auto) | intra-op потоков на сессию ORT; auto = `min(available_parallelism, 8)` |
| `--sessions` | `SESSIONS` | `1` | число независимых ORT-сессий в пуле (для параллельных запросов) |
| `--names` | `NAMES` | из metadata модели | переопределение имён классов через запятую |

У `turtle-server` дополнительно `--host`/`HOST` (по умолчанию `0.0.0.0`) и
`--port`/`PORT` (по умолчанию `8001`).

## Docker

```bash
make docker-build
make docker-run PORT=8001 THREADS=8

# ручная публикация (после docker login ghcr.io)
make docker-publish

# или через Compose
make docker-compose-up
make docker-compose-down
```

Или напрямую:

```bash
docker build -t ghcr.io/iad/tao-turtles-recognition:latest .
docker run --rm -p 8001:8001 -e THREADS=8 ghcr.io/iad/tao-turtles-recognition:latest
```

`Dockerfile` — multi-stage:

- сборка на `rust:1.100-slim-trixie` (компиляция `turtle-server` и `turtle-detect`);
- рантайм на `debian:trixie-slim`, только необходимые runtime-библиотеки
  (`libstdc++6`, `ca-certificates`, `curl` для healthcheck);
- процесс работает под непривилегированным `USER 65532:65532`;
- модель запечена в `/models/best.onnx`;
- есть `HEALTHCHECK` на `/healthcheck`;
- поддерживает multi-arch сборку (`linux/amd64`, `linux/arm64`).

`docker-compose.yaml` поднимает сервис с `read_only` rootfs, `cap_drop: ALL`,
`no-new-privileges` и healthcheck.

## Публикация (CI/CD)

Workflow лежат в `.github/workflows/`:

1. **CI** (`.github/workflows/ci.yml`) — на push/PR в `main`:
   - `cargo fmt --check`;
   - `cargo clippy -D warnings`;
   - `cargo test --locked`;
   - release-сборка и CLI smoke-test;
   - сборка Docker-образа и smoke-test контейнера (healthcheck, JSON, JPEG).
2. **Publish** (`.github/workflows/publish.yml`) — при мердже PR в `main`:
   - повторно прогоняет тесты;
   - создаёт и пушит следующий тег `vX.Y.Z` (инкремент patch от последнего тега);
   - собирает и пушит multi-arch образ в GHCR:
     - `ghcr.io/<owner>/<repo>:latest`
     - `ghcr.io/<owner>/<repo>:vX.Y.Z`.

Для публикации в настройках репозитория должен быть разрешён GitHub Actions
token с правами `contents: write` и `packages: write` (указаны в workflow).
После первого пуша пакет в GHCR при необходимости можно сделать публичным вручную
(Settings пакета → Change visibility) и привязать к репозиторию.

Pull образа:

```bash
docker pull ghcr.io/iad/tao-turtles-recognition:latest
docker run --rm -p 8001:8001 -e THREADS=4 ghcr.io/iad/tao-turtles-recognition:latest
```

## Kubernetes

Пример манифеста — `deploy/kubernetes.yaml` (Deployment + ClusterIP Service):

```bash
kubectl apply -f deploy/kubernetes.yaml
kubectl rollout status deployment/tao-turtles-recognition
```

В манифесте:

- `readinessProbe`/`livenessProbe` на `/healthcheck`;
- `readOnlyRootFilesystem: true`, `runAsNonRoot`, `runAsUser: 65532`,
  `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`;
- `requests: cpu 500m / memory 128Mi`, `limits: cpu 1 / memory 512Mi`;
- `THREADS=1` согласован с CPU-limit; при изменении лимита CPU меняйте `THREADS`
  (обычно не больше числа CPU и не больше 8 для этой маленькой модели);
- образ `ghcr.io/iad/tao-turtles-recognition:latest` при необходимости замените
  на конкретный тег.

## Соответствие прежнему API

- Препроцессинг повторяет Ultralytics YOLO11:
  - RGB-порядок каналов;
  - letterbox с сохранением пропорций, padding цветом 114, билинейный resize
    (`fast_image_resize`, близко к OpenCV `INTER_LINEAR`);
  - нормализация `0..1`, NCHW.
- Постпроцессинг: фильтр по `conf`, xywh→xyxy, class-aware NMS (`iou`), `max_det`,
  масштабирование координат обратно к исходному размеру и клиппинг.
- JSON-поля ответа совпадают: `name`, `confidence`, `xmin`, `xmax`, `ymin`, `ymax`,
  а также `detect_objects_names`.
- На `tests/fixtures/yak-4.jpg`:
  - Python + Ultralytics ONNX Runtime: `conf=0.9171`,
    bbox `[1219.70, 435.92, 1474.40, 651.38]`;
  - Rust + ONNX Runtime: `conf=0.9177`,
    bbox `[1219.67, 435.91, 1474.48, 651.42]`.

Отличия: нет `/docs` (OpenAPI) и используется собственный минимальный рендерер
bbox/подписей вместо Ultralytics Annotator.

## Локальные результаты бенчмарка

Замер на AMD Ryzen 9 9955HX (16 ядер / 32 потока), Linux x86_64.
19 фото из `photos/Yak` и `photos/Kamon`, 3 итерации после 2 warmup, одна
картинка за раз (latency без HTTP-слоя). Время включает чтение JPEG,
декодирование, препроцессинг, инференс и постпроцессинг.

| Реализация | mean, ms | p50, ms | p95, ms | img/s |
|---|---:|---:|---:|---:|
| Python + Ultralytics + PyTorch (исходный вариант) | 36.47 | 38.13 | 45.23 | 27.4 |
| Python + Ultralytics + ONNX Runtime | 36.10 | 37.81 | 44.10 | 27.7 |
| Rust + ONNX Runtime, `--threads 8` | 31.3 | 32.1 | 37.2 | 32.0 |

Память: Rust-сервер после первого запроса ~95 МБ RSS против ~370 МБ у
Python-процесса с загруженным Ultralytics/PyTorch. В Kubernetes стоит подобрать
`THREADS` под CPU-limit пода; при необходимости проверить INT8/OpenVINO/NCNN
как следующий шаг оптимизации.

Повтор baseline (в окружении с Ultralytics):

```bash
make bench-python BACKEND=torch INPUTS="photos/Yak photos/Kamon"
make bench-python BACKEND=onnx INPUTS="photos/Yak photos/Kamon"
```

## Экспорт модели

```bash
# в окружении с ultralytics, из корня репозитория
python scripts/export_model.py \
  --pt runs/detect/train/weights/best.pt \
  --out models/best.onnx --imgsz 640 --opset 17
# или
make export-model
```

По умолчанию скрипт и `make export-model` используют чекпоинт
`runs/detect/train/weights/best.pt`.

## Ограничения и дальнейшие шаги

- Модель статическая (`1x3x640x640`); для другого размера/динамического входа
  нужен отдельный экспорт и доработка чтения формы.
- Нет INT8/OpenVINO/NCNN execution provider — используется стандартный
  CPUExecutionProvider из `ort`.
- EXIF-ориентация JPEG не применяется (как и в прежней Python-версии с PIL
  `.convert("RGB")`).
- Нет `/docs` и метрик Prometheus; логирование через `tracing` в stderr.
- Для Kubernetes: `THREADS` <= CPU limit, `SESSIONS=1` при последовательной
  нагрузке; масштабирование репликами.
