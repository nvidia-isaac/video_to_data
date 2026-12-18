# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Gaussian Wrapping static scene reconstruction container
# (https://github.com/diego1401/GaussianWrapping, ECCV 2026)
# Built on Python 3.11 + PyTorch 2.7.0 + CUDA 12.8 with custom oriented-Gaussian
# rasterizers and CGAL tetrahedral triangulation.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    ninja-build \
    libcgal-dev \
    libgmp-dev \
    libmpfr-dev \
    libboost-all-dev \
    libeigen3-dev \
    libgl1 \
    libgl-dev \
    libegl1 \
    libegl-dev \
    libgles2 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0 12.0+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV FORCE_CUDA=1
ENV MAX_JOBS=8

ARG GAUSSIAN_WRAPPING_COMMIT=11e3b6fb5ca6f0a54e2b5587a09693488f3655af
RUN git clone https://github.com/diego1401/GaussianWrapping.git /opt/gaussian_wrapping && \
    git -C /opt/gaussian_wrapping checkout --detach "${GAUSSIAN_WRAPPING_COMMIT}" && \
    git -C /opt/gaussian_wrapping submodule update --init --depth 1 \
      submodules/nvdiffrast \
      submodules/Geometry-Grounded-Gaussian-Splatting && \
    sed -i 's|#include "simple_knn.h"|#include "simple_knn.h"\n#include <cfloat>|' \
      /opt/gaussian_wrapping/submodules/simple-knn/simple_knn.cu && \
    for sub in diff-gaussian-rasterization diff-gaussian-rasterization_ours diff-gaussian-rasterization_ms diff-gaussian-rasterization_sof; do \
      sed -i 's|#pragma once|#pragma once\n#include <cstdint>|' \
        "/opt/gaussian_wrapping/submodules/${sub}/cuda_rasterizer/rasterizer_impl.h"; \
    done && \
    sed -i -e 's|from dataclasses import dataclass, asdict\r\?$|from dataclasses import dataclass, asdict, field|' \
           -e 's|= SortQueueSizes()|= field(default_factory=SortQueueSizes)|g' \
           -e 's|= SortSettings()|= field(default_factory=SortSettings)|g' \
           -e 's|= CullingSettings()|= field(default_factory=CullingSettings)|g' \
           -e 's|= MeshingSettings()|= field(default_factory=MeshingSettings)|g' \
      /opt/gaussian_wrapping/submodules/diff-gaussian-rasterization_sof/diff_gaussian_rasterization_sof/__init__.py

RUN uv venv --python 3.11 --seed /opt/venvs/gaussian_wrapping && \
    uv pip install --python /opt/venvs/gaussian_wrapping/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cu128 \
      --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
      "setuptools<81" wheel ninja packaging cython && \
    uv pip install --python /opt/venvs/gaussian_wrapping/bin/python --no-cache \
      "numpy>=1.26,<2" "scipy>=1.13,<2" Pillow \
      "open3d==0.19.0" "trimesh>=4.6,<5" "scikit-image>=0.24" \
      opencv-python-headless "plyfile>=1.1" "tqdm>=4.67" \
      matplotlib einops scikit-learn dacite PyYAML torch_geometric && \
    uv pip install --python /opt/venvs/gaussian_wrapping/bin/python --no-cache --no-build-isolation \
      /opt/gaussian_wrapping/submodules/diff-gaussian-rasterization_ours \
      /opt/gaussian_wrapping/submodules/diff-gaussian-rasterization \
      /opt/gaussian_wrapping/submodules/diff-gaussian-rasterization_ms \
      /opt/gaussian_wrapping/submodules/diff-gaussian-rasterization_sof \
      /opt/gaussian_wrapping/submodules/simple-knn \
      /opt/gaussian_wrapping/submodules/fused-ssim \
      /opt/gaussian_wrapping/submodules/nvdiffrast \
      /opt/gaussian_wrapping/submodules/Geometry-Grounded-Gaussian-Splatting/submodules/warp-patch-ncc

RUN cd /opt/gaussian_wrapping/submodules/tetra_triangulation && \
    TORCH_CMAKE_DIR="$(/opt/venvs/gaussian_wrapping/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)')" && \
    TORCH_CXX11_ABI="$(/opt/venvs/gaussian_wrapping/bin/python -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')" && \
    sed -i "s|-D_GLIBCXX_USE_CXX11_ABI=0|-D_GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}|" cmake/FindTorch.cmake && \
    cmake . \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_PREFIX_PATH="${TORCH_CMAKE_DIR}" \
      -DPYTHON_EXECUTABLE=/opt/venvs/gaussian_wrapping/bin/python \
      -DPython_EXECUTABLE=/opt/venvs/gaussian_wrapping/bin/python && \
    make -j"${MAX_JOBS}" && \
    uv pip install --python /opt/venvs/gaussian_wrapping/bin/python --no-cache --no-build-isolation --no-deps -e .

COPY v2d_common /workspace/v2d_common
COPY v2d_gaussian_wrapping /workspace/v2d_gaussian_wrapping

RUN uv pip install --python /opt/venvs/gaussian_wrapping/bin/python --no-cache --no-deps \
    -e /workspace/v2d_common -e /workspace/v2d_gaussian_wrapping/lib && \
    /opt/venvs/gaussian_wrapping/bin/python -m v2d.gaussian_wrapping.lib.apply_static_mask_patch \
      --root /opt/gaussian_wrapping

ENV PATH=/opt/venvs/gaussian_wrapping/bin:${PATH}
ENV GAUSSIAN_WRAPPING_ROOT=/opt/gaussian_wrapping
ENV PYOPENGL_PLATFORM=egl
