# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# GenIA container image (https://github.com/facebookresearch/GenIA, CC BY-NC 4.0)
# Built on Python 3.12 + PyTorch 2.8.0 + CUDA 12.8 with patched SAM 3D Objects.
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
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    build-essential \
    cmake \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0 12.0+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV FORCE_CUDA=1

ARG GENIA_COMMIT=502e0ecafd04f269ced216e83cae35db74ad739b
RUN git clone https://github.com/facebookresearch/GenIA.git /opt/genia && \
    git -C /opt/genia checkout --detach "${GENIA_COMMIT}" && \
    git -C /opt/genia submodule update --init --depth 1 \
      submodules/sam-3d-objects submodules/map-anything && \
    git -C /opt/genia/submodules/sam-3d-objects apply ../sam-3d-objects.patch

RUN uv venv --python 3.12 /opt/venvs/genia && \
    uv pip install --python /opt/venvs/genia/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cu128 \
      --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" \
      "setuptools==81.0.0" wheel ninja packaging cython && \
    uv pip install --python /opt/venvs/genia/bin/python --no-cache \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      --index-strategy unsafe-best-match \
      "numpy==1.26.4" "scipy==1.16.3" "Pillow==11.3.0" "opencv-python==4.9.0.80" \
      "astor==0.8.1" "easydict==1.13" "einops==0.8.1" "huggingface-hub[cli]==0.36.0" \
      "hydra-core==1.3.8" "imageio==2.37.2" "imageio-ffmpeg==0.6.0" "lightning==2.6.6" \
      "loguru==0.7.2" "lpips==0.1.4" "matplotlib==3.10.8" "moviepy==1.0.3" \
      "numba==0.63.1" "omegaconf==2.3.0" "open3d==0.19.0" "optree==0.14.1" \
      "peft==0.19.1" "plotly==6.5.0" "pytorch-msssim==1.0.0" "pyvista==0.46.4" \
      "PyYAML==6.0.3" "rich==14.2.0" safetensors "scikit-image==0.23.1" \
      "seaborn==0.13.2" tifffile "timm==1.0.24" "torchmetrics==1.8.2" \
      "tqdm==4.67.1" "transformers==4.57.6" "trimesh==4.10.1" "xatlas==0.0.9" \
      "ccimport==0.4.4" "fire==0.7.1" "pccm==0.4.16" "natsort==8.4.0" \
      "orjson==3.13.0" "python-box==7.3.2" "requests==2.34.2" \
      "iopath==0.1.10" "networkx" modelscope && \
    uv pip install --python /opt/venvs/genia/bin/python --no-cache --no-deps \
      "xformers==0.0.32.post2" "spconv-cu126==2.3.8" "cumm-cu126==0.7.11" \
      "uniception==0.1.6" \
      "moge @ git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8" \
      "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183" && \
    uv pip install --python /opt/venvs/genia/bin/python --no-cache --no-build-isolation \
      "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" \
      "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3" \
      "git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0" && \
    uv pip install --python /opt/venvs/genia/bin/python --no-cache --no-build-isolation --no-deps \
      "git+https://github.com/rahul-goel/fused-ssim.git" && \
    uv pip install --python /opt/venvs/genia/bin/python --no-cache --no-deps \
      -e /opt/genia/submodules/map-anything \
      -e /opt/genia

COPY v2d_common /workspace/v2d_common
COPY v2d_genia /workspace/v2d_genia

RUN uv pip install --python /opt/venvs/genia/bin/python --no-cache --no-deps \
    -e /workspace/v2d_common -e /workspace/v2d_genia/lib

ENV PATH=/opt/venvs/genia/bin:${PATH}
ENV GENIA_ROOT=/opt/genia
ENV HYDRA_FULL_ERROR=1
ENV LIDRA_SKIP_INIT=1
ENV PYOPENGL_PLATFORM=egl
