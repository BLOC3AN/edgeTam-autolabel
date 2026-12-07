# syntax=docker/dockerfile:1.7

# ---- Stage 1: Builder (CUDA 12.6 + Rust) ----
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04 AS builder

# RTX 3060 (Ampere GA106) = 86. Override via --build-arg CUDA_COMPUTE_CAP=<cc>
ARG CUDA_COMPUTE_CAP=86
ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP} \
    PATH="/root/.cargo/bin:/usr/local/cuda/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain stable --profile minimal

WORKDIR /app

COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    --mount=type=cache,target=/app/target \
    cargo build --release --locked --features cuda --bin edgetam-server \
    && cp /app/target/release/edgetam-server /usr/local/bin/edgetam-server \
    && strip /usr/local/bin/edgetam-server

# ---- Stage 2: Ultra-Minimal CUDA 12.6 Runtime (base + required libs only) ----
FROM nvidia/cuda:12.6.3-base-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    SERVER_HOST=0.0.0.0 \
    SERVER_PORT=8091 \
    EDGETAM_DEVICE=cuda \
    EDGETAM_GPU_INDEX=0 \
    EDGETAM_IMG_SIZE=1024 \
    EDGETAM_MODEL_PATH=/app/models/edgetam.safetensors \
    DINOV3_MODEL_PATH=/app/models/dinov3_vits16.safetensors \
    OSNET_MODEL_PATH=/app/models/osnet_x0_25.safetensors \
    SESSION_TTL_SECS=1800 \
    RUST_LOG=info

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    cuda-cudart-12-6 \
    libcublas-12-6 \
    libcurand-12-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /usr/local/bin/edgetam-server /app/edgetam-server

EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${SERVER_PORT}/health" || exit 1

ENTRYPOINT ["/app/edgetam-server"]
