# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ViPE4D container image: NVIDIA ViPE (main venv) + isolated Pi4 4D prior venv.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    cmake \
    ninja-build \
    libeigen3-dev \
    libopenexr-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0 12.0+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV FORCE_CUDA=1

# 1. Isolated Pi4 4D prior environment (requires torch 2.12.1 + triton 3.7.1 + flex_gemm).
ARG PI4_COMMIT=32dfbea9ce6268ea17446208a804710df9475c32
RUN git clone https://github.com/yyfz/Pi4.git /opt/pi4 && \
    git -C /opt/pi4 checkout --detach "${PI4_COMMIT}"

RUN uv venv --python 3.12 /opt/venvs/pi4 && \
    uv pip install --python /opt/venvs/pi4/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cu128 \
      --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      "torch==2.12.1" "triton==3.7.1" "safetensors>=0.4" "huggingface-hub>=0.27" \
      numpy Pillow opencv-python-headless setuptools wheel ninja && \
    uv pip install --python /opt/venvs/pi4/bin/python --no-cache --no-build-isolation \
      "flex_gemm @ git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf" && \
    uv pip install --python /opt/venvs/pi4/bin/python --no-cache --no-deps -e /opt/pi4

# 2. Main ViPE4D environment (nv-tlabs/vipe + CUDA dense-BA extensions).
RUN git clone --depth 1 https://github.com/nv-tlabs/vipe.git /opt/vipe && \
    sed -i 's/"gtsam-develop==[^"]*"/"gtsam-develop"/g' /opt/vipe/pyproject.toml

RUN uv venv --python 3.12 /opt/venvs/vipe4d && \
    uv pip install --python /opt/venvs/vipe4d/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cu128 \
      --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
      setuptools wheel ninja && \
    CPATH=/usr/include/eigen3 USE_SYSTEM_EIGEN=1 \
      uv pip install --python /opt/venvs/vipe4d/bin/python --no-cache --no-build-isolation \
      --prerelease=allow \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      --index-strategy unsafe-best-match \
      -e /opt/vipe

COPY v2d_common /workspace/v2d_common
COPY v2d_vipe4d /workspace/v2d_vipe4d
RUN /opt/venvs/vipe4d/bin/python /workspace/v2d_vipe4d/lib/apply_calibration_patch.py /opt/vipe

RUN uv pip install --python /opt/venvs/vipe4d/bin/python --no-cache --no-deps \
    -e /workspace/v2d_common -e /workspace/v2d_vipe4d/lib

ENV PATH=/opt/venvs/vipe4d/bin:${PATH}
ENV PI4_ROOT=/opt/pi4
ENV PI4_PYTHON=/opt/venvs/pi4/bin/python
