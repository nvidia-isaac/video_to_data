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

FROM nvcr.io/nvidia/isaac-lab:2.3.2 AS base

# Set working directory
WORKDIR /workspace/video_to_data/robotic_grounding

RUN apt-get update && apt-get install -y \
    curl \
    ffmpeg \
    tmux \
    htop \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

##############################################################
# Install Python Dependencies (before source copy for caching)
##############################################################

# Install general dependencies
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --upgrade pip
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --no-cache-dir \
    tensordict==0.8.3 \
    datasets==2.19.0 \
    wandb==0.22.2 \
    importlib_metadata \
    plotly \
    viser==1.0.15 \
    dearpygui \
    scipy \
    scikit-learn \
    tzdata

# GPL hand-model deps (chumpy + MANO layers) removed — the Stage-1 dataset load
# (raw -> loaded Parquet via hand FK) moved to reconstruction's
# v2d_task_library_loader. robotic_grounding consumes the loaded Parquet only.

# Install py-soma-x for SOMA body model used by `scripts/retarget/soma_to_g1.py`.
# Assets are staged by `scripts/setup_soma_assets.py` (pinned SOMA-X revision) into
# `data_root=BODY_MODELS_DIR / "soma"` inside the bind-mounted repo. Pin the package
# to the same release as reconstruction (v2d_sam3d_body, v2d_cari4d Dockerfiles) so
# the exporter and read_soma share one joint contract; bump both sides together.
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --no-cache-dir \
    py-soma-x==0.2.1

# Optional Pinocchio visualization dependencies (vis_retargeted.py / _offline_video.py).
# Retargeting itself now runs via Beat-in-our-hearts/EMR in /opt/emr-venv below
# (Pinocchio and pink are no longer required for retargeting).
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --no-cache-dir \
    mujoco \
    judo-rai>=0.0.5 \
    pin==3.7.0 \
    coal==3.0.1 \
    eigenpy==3.10.3 \
    cmeel==0.57.3 \
    cmeel-boost==1.87.0.1 \
    cmeel-urdfdom==4.0.1 \
    cmeel-console-bridge==1.0.2.3 \
    cmeel-tinyxml2==10.0.0 \
    cmeel-tinyxml==2.6.2.3 \
    cmeel-assimp==5.4.3.1 \
    cmeel-octomap==1.10.0 \
    cmeel-qhull==8.0.2.1 \
    cmeel-zlib==1.3.1 \
    usd-core \
    deprecation

# Install EMR retargeting backend in an isolated Python 3.11 venv (/opt/emr-venv)
# because EMR requires jax>=0.9.1 (numpy>=2) whereas Isaac Lab pins numpy<2.0.0.
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    /root/.local/bin/uv venv --python 3.11 --seed /opt/emr-venv && \
    /root/.local/bin/uv pip install --python /opt/emr-venv/bin/python \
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
        viser==1.0.15 \
        tqdm \
        pytest

# Install Robotic Grounding dependencies
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --no-cache-dir \
    onnxruntime-gpu==1.24.4 \
    imageio \
    imageio-ffmpeg \
    pyrender \
    pytorch-ignite \
    pytest \
    boto3 \
    pyzmq \
    msgpack-numpy

# Install numpy < 2.0.0 to avoid compatibility issues in Isaac Lab
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --no-cache-dir \
    "numpy<2.0.0"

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
RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install --no-cache-dir --no-build-isolation \
    -e ./source/robotic_grounding && \
    /root/.local/bin/uv pip install --python /opt/emr-venv/bin/python --no-deps \
    -e ./source/robotic_grounding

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
