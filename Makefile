SHELL := /bin/bash

CARGO ?= cargo
PYTHON ?= python3
MODEL ?= models/best.onnx

PT ?= runs/detect/train/weights/best.pt
PHOTOS_DIR ?= photos

IMGSZ ?= 640
OPSET ?= 17
BIN_DIR := bin
TARGET_DIR := target
SERVER := $(BIN_DIR)/turtle-server
DETECT := $(BIN_DIR)/turtle-detect

HOST ?= 0.0.0.0
PORT ?= 8001
CONF ?= 0.5
IOU ?= 0.7
MAX_DET ?= 300
THREADS ?= 0
SESSIONS ?= 1
INPUTS ?= tests/fixtures/yak-4.jpg
BENCH ?= 5
WARMUP ?= 3
ARGS ?=

DOCKER_IMAGE ?= ghcr.io/iad/tao-turtles-recognition:latest
VERSION ?= dev
REVISION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
COMPOSE ?= docker compose
ORT_DIR ?= .onnxruntime
ORT_LIB := $(ORT_DIR)/lib/libonnxruntime.so.1.31.0
HOME_IADLAB_DIR ?= $(HOME)/dev/servers/home.iadlab.ru
KUBECTL ?= kubectl
ISTURTLE_DEPLOYMENT ?= isturtleiadlabru
ISTURTLE_URL ?= https://isturtle.iadlab.ru

.PHONY: all build test check fmt lint run detect bench bench-python export-model \
	ort docker-build docker-run docker-publish docker-compose-up docker-compose-down \
	deploy deploy-apply deploy-restart deploy-verify clean

all: build

ort:
	scripts/fetch_onnxruntime.sh $(ORT_DIR)

build:
	$(CARGO) build --release --locked --manifest-path Cargo.toml
	mkdir -p $(BIN_DIR)
	cp $(TARGET_DIR)/release/turtle-server $(SERVER)
	cp $(TARGET_DIR)/release/turtle-detect $(DETECT)
	chmod +x $(SERVER) $(DETECT)

test: ort
	ORT_DYLIB_PATH=$(abspath $(ORT_LIB)) $(CARGO) test --locked --manifest-path Cargo.toml

check:
	$(CARGO) check --locked --manifest-path Cargo.toml

fmt:
	$(CARGO) fmt --all -- --check

lint:
	$(CARGO) clippy --all-targets --locked --manifest-path Cargo.toml -- -D warnings

run: build ort
	ORT_DYLIB_PATH=$(abspath $(ORT_LIB)) $(SERVER) --model $(MODEL) --host $(HOST) --port $(PORT) \
		--conf $(CONF) --iou $(IOU) --max-det $(MAX_DET) \
		--threads $(THREADS) --sessions $(SESSIONS)

# Example: make detect INPUTS="$(PHOTOS_DIR)/Yak/Yak-4.jpg" ARGS="--json"
detect: build ort
	ORT_DYLIB_PATH=$(abspath $(ORT_LIB)) $(DETECT) --model $(MODEL) --conf $(CONF) --iou $(IOU) --max-det $(MAX_DET) \
		--threads $(THREADS) --sessions $(SESSIONS) $(ARGS) $(INPUTS)

# Example: make bench INPUTS="$(PHOTOS_DIR)/Yak $(PHOTOS_DIR)/Kamon" BENCH=5 THREADS=8
bench: build ort
	ORT_DYLIB_PATH=$(abspath $(ORT_LIB)) $(DETECT) --model $(MODEL) --conf $(CONF) --iou $(IOU) --max-det $(MAX_DET) \
		--threads $(THREADS) --sessions $(SESSIONS) \
		--bench $(BENCH) --warmup $(WARMUP) --json $(INPUTS)

# Optional comparison baseline (requires ultralytics/torch/onnxruntime in $(PYTHON)).
# Example: make bench-python BACKEND=torch INPUTS="$(PHOTOS_DIR)/Yak $(PHOTOS_DIR)/Kamon"
BACKEND ?= torch
bench-python:
	$(PYTHON) scripts/bench_python.py --backend $(BACKEND) --conf $(CONF) \
		--imgsz $(IMGSZ) --iterations $(BENCH) --warmup $(WARMUP) --json $(INPUTS)

export-model:
	$(PYTHON) scripts/export_model.py --pt $(PT) --out $(MODEL) \
		--imgsz $(IMGSZ) --opset $(OPSET)

docker-build:
	docker build \
		--build-arg VERSION=$(VERSION) \
		--build-arg REVISION=$(REVISION) \
		-t $(DOCKER_IMAGE) .

docker-run:
	docker run --rm --init --read-only --cap-drop ALL \
		--security-opt no-new-privileges:true \
		-p $(PORT):8001 \
		-e THREADS=$(THREADS) \
		-e SESSIONS=$(SESSIONS) \
		-e CONF=$(CONF) \
		-e IOU=$(IOU) \
		$(DOCKER_IMAGE)

# Manual publish; automatic publish happens in CI on PR merge to main.
docker-publish: docker-build
	docker push $(DOCKER_IMAGE)

docker-compose-up:
	$(COMPOSE) up --build -d

docker-compose-down:
	$(COMPOSE) down

# Production deployment (home.iadlab.ru cluster, manifest in HOME_IADLAB_DIR).
# The image is published to GHCR automatically when a PR is merged into main;
# restarting the deployment makes it pull the new :latest image.
deploy-apply:
	$(MAKE) -C $(HOME_IADLAB_DIR) deploy-isturtle

deploy-restart:
	$(KUBECTL) rollout restart deployment/$(ISTURTLE_DEPLOYMENT)
	$(KUBECTL) rollout status deployment/$(ISTURTLE_DEPLOYMENT) --timeout=120s

deploy-verify:
	curl -fsS $(ISTURTLE_URL)/healthcheck

deploy: deploy-apply deploy-restart deploy-verify

clean:
	$(CARGO) clean --manifest-path Cargo.toml
	rm -rf $(BIN_DIR)
