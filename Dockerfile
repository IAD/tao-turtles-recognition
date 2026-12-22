FROM rust:1.100-slim-trixie AS builder

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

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
COPY models/best.onnx /models/best.onnx

WORKDIR /
USER 65532:65532
EXPOSE 8001

ENV MODEL=/models/best.onnx \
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
