# syntax=docker/dockerfile:1
#
# qix container image: qix-serve on an NVIDIA GPU host, listening on 0.0.0.0:8000.
#
#   docker build -f deploy/container/Dockerfile -t qix deploy
#   docker run --gpus all -p 127.0.0.1:8000:8000 qix --model Qwen/Qwen2.5-0.5B-Instruct
#
# The build context is deploy/: the image is the Linux package's bundle (deploy/packages/build-bundle.sh) built at
# /opt/qix from the published CUDA wheel, so the container runs the same Python, torch, FlashInfer and prebuilt
# FlashInfer kernels as the .deb and .rpm packages. The wheel is pinned by version and by its PyPI SHA-256.
#
# The host needs the NVIDIA driver and the NVIDIA container toolkit; the image carries no driver. Every argument
# after the image name goes to qix-serve, after the --host and --port the entrypoint sets.

# ============================================================================
# Stage 1: build the bundle at /opt/qix
# ============================================================================
FROM ubuntu:noble-20261120.1@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS builder

ARG QIX_VERSION=0.1.0
# SHA-256 of iturai_qix-${QIX_VERSION}-cp312-cp312-manylinux_2_28_x86_64.whl on PyPI. Change it with QIX_VERSION.
ARG QIX_WHEEL_SHA256=63025f3af4cbd473687fb047802c7d6894db2e2ef9abe3fc30a75bd437de17da

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        python3 \
    && rm -rf /var/lib/apt/lists/*

# The same uv release the packages workflow builds the bundle with.
COPY --from=ghcr.io/astral-sh/uv:0.10.4@sha256:4cac394b6b72846f8a85a7a0e577c6d61d4e17fe2ccee65d9451a8b3c9efb4ac /uv /usr/local/bin/uv

COPY packages/build-bundle.sh packages/jit-cache-version.py /build/
COPY packages/qix-serve /build/qix-serve

# A download that does not match the pinned hash stops the build before the wheel is installed.
RUN set -eu; \
    wheel="iturai_qix-${QIX_VERSION}-cp312-cp312-manylinux_2_28_x86_64.whl"; \
    url=$(curl -sSf "https://pypi.org/pypi/iturai-qix/${QIX_VERSION}/json" \
        | python3 -I -c "import json, sys; print(next(f['url'] for f in json.load(sys.stdin)['urls'] if f['filename'] == sys.argv[1]))" "$wheel"); \
    curl -sSfL -o "/build/$wheel" "$url"; \
    echo "${QIX_WHEEL_SHA256}  /build/$wheel" | sha256sum -c -; \
    /build/build-bundle.sh "/build/$wheel" /opt/qix; \
    install -D -m 0755 /build/qix-serve /opt/qix/bin/qix-serve; \
    cat /opt/qix/BUNDLE

# ============================================================================
# Stage 2: runtime
# ============================================================================
FROM ubuntu:noble-20261120.1@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

# Triton compiles a small C launcher for each kernel when it first loads it, so the runtime carries a C compiler.
# qix-serve reads a Hugging Face checkpoint's config.json with curl to pick its serving profile, and ca-certificates
# lets curl and huggingface_hub reach the hub over HTTPS.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# The bundle records its interpreter's absolute path, so it runs only from /opt/qix, where it was built.
COPY --from=builder /opt/qix /opt/qix

# XDG_CACHE_HOME holds the start-up, FlashInfer, Triton and torch compile caches. Mount a volume there so a restart
# reuses them. HF_HOME is where checkpoints are downloaded; mount a volume there to keep them.
ENV PATH="/opt/qix/venv/bin:/opt/qix/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    XDG_CACHE_HOME=/var/cache/qix \
    HF_HOME=/var/cache/huggingface

# The container runs as root. Kubernetes inference pods that share a node's model cache through a hostPath volume
# write to it as root, and a qix pod mounting the same volume has to write there too. Run with --user to drop it
# where no such shared volume is mounted.

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD ["/opt/qix/venv/bin/python", "-I", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]

# --host 0.0.0.0: the server is reached through the container's published port. qix has no authentication and no
# TLS (docs/user/trusted-network.md): keep the port on a trusted network. The 0.1.0 wheel reads no QIX_HOST or
# QIX_PORT variable, so both are flags.
ENTRYPOINT ["/opt/qix/bin/qix-serve", "--host", "0.0.0.0", "--port", "8000"]
