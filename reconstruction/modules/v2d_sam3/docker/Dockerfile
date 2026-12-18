# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modernized SAM 3.1 container image (Python 3.12 + uv + PyTorch cu128 + ModelScope).
FROM python:3.12-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv pip install --system --no-cache \
    --index-url https://download.pytorch.org/whl/cu128 \
    "torch>=2.7.0" "torchvision>=0.22.0"

RUN uv pip install --system --no-cache \
    "setuptools<81" \
    "sam3 @ git+https://github.com/facebookresearch/sam3.git" \
    "opencv-python-headless" "psutil" "einops" "pycocotools" "decord" "Pillow" \
    "h5py" "omegaconf" "modelscope"

COPY v2d_common /workspace/v2d_common
COPY v2d_mv /workspace/v2d_mv
COPY v2d_sam3 /workspace/v2d_sam3

RUN uv pip install --system --no-cache --no-deps \
    -e "/workspace/v2d_common[io]" -e /workspace/v2d_mv -e /workspace/v2d_sam3/lib
