# VISTRUM3D: the solver, the web interface and the MCP server in one image.
#
#   docker build -t vistrum .
#   docker run --rm --init -p 127.0.0.1:8080:8080 -v "$PWD:/work" vistrum
#
# GPU runs (Linux with the NVIDIA Container Toolkit): add `--gpus all`.

# The web interface is the same on every platform, so it is built on the
# platform of the build machine.
FROM --platform=$BUILDPLATFORM node:22-bookworm-slim AS ui
WORKDIR /src/ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
COPY --from=ui /src/ui/dist ui/dist
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked && cp target/release/vistrum /usr/local/bin/

FROM nvidia/cuda:12.9.1-base-ubuntu24.04
# NVRTC compiles the GPU kernels when a run starts; the driver comes from
# the host. Without a GPU, runs use the CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvrtc-12-9 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/bin/vistrum /usr/local/bin/vistrum
WORKDIR /work
EXPOSE 8080
ENTRYPOINT ["vistrum"]
# The container listens on all its addresses so the published port reaches
# it, and still accepts only requests addressed to localhost.
CMD ["serve", "--root", "/work", "--host", "0.0.0.0", "--localhost-only"]
