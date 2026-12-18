# syntax=docker/dockerfile:1
ARG RUST_VERSION=1.99.1
FROM rust:${RUST_VERSION}-slim-bookworm AS toolchain

FROM toolchain AS gateway-build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY gateway gateway
COPY cli cli
COPY inference inference
RUN cargo build --release --locked -p gateway

FROM debian:bookworm-slim AS gateway
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libssl3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=gateway-build /src/target/release/gateway /usr/local/bin/gateway
USER 10001:10001
ENV GATEWAY_BIND_ADDR=0.0.0.0:8080
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s \
    CMD curl --fail --silent http://127.0.0.1:8080/healthz || exit 1
ENTRYPOINT ["gateway"]

FROM nvidia/cuda:13.5.1-devel-ubuntu24.04 AS inference-build
COPY --from=toolchain /usr/local/cargo /usr/local/cargo
COPY --from=toolchain /usr/local/rustup /usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential pkg-config ca-certificates libssl-dev \
    && rm -rf /var/lib/apt/lists/*
ARG CUDA_COMPUTE_CAP=75
ARG CARGO_BUILD_JOBS=2
ENV CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS}
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY gateway gateway
COPY cli cli
COPY inference inference
RUN cargo build --release --locked -p inference --features cuda

FROM nvidia/cuda:13.5.1-runtime-ubuntu24.04 AS inference
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libssl3t64 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=inference-build /src/target/release/inference /usr/local/bin/inference
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=5 \
    CMD curl --fail --silent http://127.0.0.1:8080/readyz || exit 1
ENTRYPOINT ["inference"]
CMD ["--model", "/models", "--bind", "0.0.0.0:8080"]
