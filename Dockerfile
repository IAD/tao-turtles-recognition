FROM rust:1.100-slim-trixie AS builder

ARG ORT_VERSION=1.31.0
ARG ORT_SHA256=cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Official Microsoft ONNX Runtime CPU build: unlike pyke's statically linked
# prebuilt, it uses runtime CPU feature dispatch and works on x86-64 CPUs
# without AVX/AVX2 (e.g. older Celeron/Pentium hosts).
RUN curl -fsSL -o /tmp/onnxruntime.tgz \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    && printf '%s  %s\n' "${ORT_SHA256}" /tmp/onnxruntime.tgz > /tmp/onnxruntime.sha256 \
    && sha256sum -c /tmp/onnxruntime.sha256 \
    && mkdir -p /opt/onnxruntime \
    && tar -xzf /tmp/onnxruntime.tgz -C /opt/onnxruntime --strip-components=1 \
    && rm -f /tmp/onnxruntime.tgz /tmp/onnxruntime.sha256

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN cargo build --release --locked --bin turtle-server --bin turtle-detect \
    && mkdir -p /out \
    && cp target/release/turtle-server target/release/turtle-detect /out/

FROM debian:trixie-slim

ARG VERSION=dev
ARG REVISION=unknown

LABEL org.opencontainers.image.title="tao-turtles-recognition" \
      org.opencontainers.image.description="Turtle detection API using Rust and ONNX Runtime (CPU)" \
      org.opencontainers.image.source="https://github.com/IAD/tao-turtles-recognition" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

# hadolint ignore=DL3008
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/turtle-server /usr/local/bin/turtle-server
COPY --from=builder /out/turtle-detect /usr/local/bin/turtle-detect
COPY --from=builder /opt/onnxruntime/lib/libonnxruntime.so.1.31.0 /usr/local/lib/onnxruntime/
COPY --from=builder /opt/onnxruntime/lib/libonnxruntime_providers_shared.so /usr/local/lib/onnxruntime/
COPY models/best.onnx /models/best.onnx

WORKDIR /
USER 65532:65532
EXPOSE 8001

ENV MODEL=/models/best.onnx \
    ORT_DYLIB_PATH=/usr/local/lib/onnxruntime/libonnxruntime.so.1.31.0 \
    HOST=0.0.0.0 \
    PORT=8001 \
    CONF=0.5 \
    IOU=0.7 \
    MAX_DET=300 \
    THREADS=0 \
    SESSIONS=1 \
    RUST_LOG=info

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthcheck" || exit 1

ENTRYPOINT ["turtle-server"]
