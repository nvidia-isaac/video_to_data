# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

##############################################################
# Base Stage
##############################################################

FROM nvcr.io/nvidia/isaac-lab:3.0.0 AS base

# Isaac Lab 3.0 base image ends with USER isaaclab; switch to root for system
# packages, venv setup, and wrapper installation.
USER root

# Set working directory
WORKDIR /workspace/video_to_data/robotic_grounding

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    tmux \
    htop \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

##############################################################
# Install Python Dependencies (before source copy for caching)
##############################################################
# Isaac Lab 3.0 (Python 3.12, PyTorch 2.11 + CUDA 13.0, numpy>=2) already ships
# uv (/usr/local/bin/uv), /opt/isaaclab-venv, tensordict, mujoco, pin, scipy,
# trimesh, coacd, rsl-rl-lib 5.5.1, newton 1.6.1, and usd-exchange (pxr).
# Do NOT install usd-core (conflicts with usd-exchange's pxr) or numpy<2.0.0.

# Install general & robotic_grounding dependencies into Isaac Lab's venv
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" --no-cache \
    pyarrow \
    wandb \
    importlib_metadata \
    plotly \
    "viser>=1.0.15" \
    scikit-learn \
    tzdata \
    deprecation \
    "py-soma-x==0.2.1" \
    imageio \
    imageio-ffmpeg \
    moviepy \
    pyrender \
    pytorch-ignite \
    pytest \
    boto3 \
    pyzmq \
    msgpack-numpy && \
    if [ "$(dpkg --print-architecture)" = "amd64" ]; then \
        uv pip install --python "${VIRTUAL_ENV}/bin/python" --no-cache "onnxruntime-gpu>=1.24.0"; \
    else \
        uv pip install --python "${VIRTUAL_ENV}/bin/python" --no-cache "onnxruntime>=1.24.0"; \
    fi

# GPL hand-model deps (chumpy + MANO layers) removed — the Stage-1 dataset load
# (raw -> loaded Parquet via hand FK) moved to reconstruction's
# v2d_task_library_loader. robotic_grounding consumes the loaded Parquet only.

# Install EMR retargeting backend in an isolated Python 3.11 venv (/opt/emr-venv)
# to keep JAX/EMR CPU runtime isolated from Isaac Lab's Torch/CUDA stack.
RUN uv venv --python 3.11 --seed /opt/emr-venv && \
    uv pip install --python /opt/emr-venv/bin/python --no-cache \
        "numpy>=2.0,<3" \
        "scipy>=1.11,<2" \
        "torch>=2.7,<2.12" \
        "trimesh>=4.0,<6" \
        "smplx>=0.1.28,<0.2" \
        "pyyaml>=6.0,<7" \
        "pillow>=10,<14" \
        "jax>=0.9.1,<0.13" \
        "elastiqp[jax]>=0.2,<0.3" \
        "frax @ git+https://github.com/StanfordASL/frax@f5e87ab59a0b82ba43095e882c1b88c9b0dacf07" \
        "emr @ git+https://github.com/Beat-in-our-hearts/EMR.git" \
        coacd \
        pyarrow \
        py-soma-x==0.2.1 \
        "viser>=1.0.15" \
        tqdm \
        pytest

##############################################################
# Copy source code and scripts
##############################################################

COPY pyproject.toml ./
COPY README.md ./

COPY source/ ./source/
COPY scripts/ ./scripts/

# The E2E tests run on the fully synthetic, license-free ``synthbox`` fixture,
# whose assets (articulated box URDF + meshes + loaded/processed parquets) are
# committed under source/ and thus already present from ``COPY source/``. Its
# object is articulated, so there is no rigid-URDF generation step to run.

# Install the project in editable mode (both Isaac Lab env and EMR retarget env)
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" --no-cache --no-build-isolation --no-deps \
    -e ./source/robotic_grounding && \
    uv pip install --python /opt/emr-venv/bin/python --no-cache --no-deps \
    -e ./source/robotic_grounding && \
    chmod -R a+rX "${VIRTUAL_ENV}" /opt/emr-venv

# Create wrapper scripts for python (Isaac Lab) and emr-python (EMR retargeting)
RUN echo '#!/bin/bash' > /usr/local/bin/python && \
    echo "exec ${ISAACLAB_PATH}/isaaclab.sh -p \"\$@\"" >> /usr/local/bin/python && \
    chmod +x /usr/local/bin/python && \
    printf '#!/bin/bash\nexport JAX_PLATFORMS=cpu\nexport JAX_ENABLE_X64=1\nexport OPENBLAS_NUM_THREADS=1\nexport XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"\nexec /opt/emr-venv/bin/python "$@"\n' > /usr/local/bin/emr-python && \
    chmod +x /usr/local/bin/emr-python && \
    echo "alias python='${ISAACLAB_PATH}/isaaclab.sh -p'" >> /etc/skel/.bashrc && \
    echo "alias python='${ISAACLAB_PATH}/isaaclab.sh -p'" >> /root/.bashrc

# Set the default command
CMD ["/bin/bash"]
