# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Depth Pro 2-L container image (https://github.com/apple-aiml-research/ml-depth-pro-2)
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG DEPTH_PRO2_COMMIT=aa389cbb0b74341664ed663a0966c859905cd6c0

RUN uv venv --python 3.12 /opt/venvs/depth_pro2 && \
    uv pip install --python /opt/venvs/depth_pro2/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cu128 \
      --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" && \
    uv pip install --python /opt/venvs/depth_pro2/bin/python --no-cache \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      --index-strategy unsafe-best-match \
      "scipy>=1.13,<2" "safetensors>=0.4.5" "huggingface-hub>=1.0" \
      "depth_pro_2 @ git+https://github.com/apple-aiml-research/ml-depth-pro-2.git@${DEPTH_PRO2_COMMIT}"

COPY v2d_common /workspace/v2d_common
COPY v2d_depth_pro2 /workspace/v2d_depth_pro2

RUN uv pip install --python /opt/venvs/depth_pro2/bin/python --no-cache --no-deps \
    -e /workspace/v2d_common -e /workspace/v2d_depth_pro2/lib

ENV PATH=/opt/venvs/depth_pro2/bin:${PATH}
