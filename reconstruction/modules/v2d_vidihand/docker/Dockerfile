# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ViDiHand2 inference image.
#
# Upstream: https://github.com/NTUYWANG103/ViDiHand (no LICENSE file upstream;
# redistribution terms are tracked in reconstruction/NOTICE).
#
# Only the inference path is installed. Upstream's requirements.txt also pulls
# gradio, depth-anything-3, pycolmap, evo, nvdiffrast and a prebuilt x86_64
# flash-attn wheel; none of those are imported by the model code we run
# (``vidihand_v2/inference.py`` -> ``archs/*`` and ``utils/{io,mano}.py``).
# ``nvdiffrast`` is only used by ``utils/visualizer.py`` and
# ``depth-anything-3`` only by ``utils/camera.py``, both of which we skip.
# Dropping them keeps the image buildable on aarch64 (GB10) as well as x86_64.
FROM python:3.10-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive
ENV VIDIHAND_ROOT=/opt/vidihand
ENV PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg libgl1 libglib2.0-0 libxrender1 libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

ARG VIDIHAND_REPO=https://github.com/NTUYWANG103/ViDiHand.git
ARG VIDIHAND_COMMIT=main
RUN git clone ${VIDIHAND_REPO} ${VIDIHAND_ROOT} && \
    cd ${VIDIHAND_ROOT} && git checkout ${VIDIHAND_COMMIT}

# torch is pinned to the same build upstream pins (2.7.0+cu128), installed from
# the PyTorch index so the aarch64 wheel is selected on ARM hosts. torchvision
# is omitted: nothing on the inference path imports it, and the cu128 index has
# no 0.22.0+cu128 aarch64 wheel.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.7.0+cu128"

RUN pip install --no-cache-dir \
    "numpy==1.26.4" \
    "scipy==1.12.0" \
    "smplx==0.1.28" \
    "PyYAML>=6,<7" \
    "opencv-python==4.10.0.84" \
    "Pillow==10.2.0" \
    "imageio-ffmpeg==0.6.0" \
    "huggingface-hub[cli]==0.36.2" \
    "tqdm>=4.66,<5" \
    "safetensors==0.8.0"

# MANO pickles from the official distribution carry chumpy arrays. ViDiHand's
# own MANO_RIGHT.pkl (mirrored from the WiLoR baseline) may not need it, so the
# install is best-effort and the smoke test below reports which case applies.
RUN pip install --no-cache-dir "chumpy @ git+https://github.com/mattloper/chumpy.git" \
    || echo "WARNING: chumpy install failed; MANO pickles must be chumpy-free"

COPY . /workspace
RUN pip install --no-cache-dir -e /workspace/v2d_vidihand/lib

# Fail the build on a broken install rather than at run time.
RUN python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
import smplx, safetensors, yaml, cv2, scipy, numpy
print("numpy", numpy.__version__)
try:
    import chumpy
    print("chumpy import OK")
except Exception as exc:
    print("chumpy import unavailable:", exc)
PY

# The runner stages checkpoints into ${VIDIHAND_ROOT}/checkpoints at run time and
# the container runs as a non-root user.
RUN chmod -R a+w ${VIDIHAND_ROOT}
