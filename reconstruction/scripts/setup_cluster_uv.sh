#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Provision per-module isolated uv virtualenvs for modernized Ego Reconstruction
# (SAM 3.1 + ViDiHand2 + Depth Pro 2-L + GenIA + Point2Pose + ViPE4D + GeoCalib + EgoMatrix + Gaussian Wrapping + gsplat)
# on a shared-storage Linux GPU cluster without Docker or sudo.
#
# Usage:
#   V2D_CLUSTER_ROOT=/data/shared/human2sim bash reconstruction/scripts/setup_cluster_uv.sh [module...]
#
# Examples:
#   bash reconstruction/scripts/setup_cluster_uv.sh              # provision all modules
#   bash reconstruction/scripts/setup_cluster_uv.sh v2d_sam3 v2d_vidihand
set -euo pipefail

ROOT="${V2D_CLUSTER_ROOT:-/data/shared/human2sim}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_RECON="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$REPO_RECON/.." && pwd)"
MODS="$REPO_RECON/modules"
ENVS="$ROOT/envs"
REPOS="$ROOT/repos"
BIN="$ROOT/bin"
TC="$ROOT/toolchain"

export PATH="$TC/bin:$BIN:$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/uv_cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"
export UV_LOCK_TIMEOUT="${UV_LOCK_TIMEOUT:-1800}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"

export CUDA_HOME="$TC"
export CC="$TC/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$TC/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export CPATH="$TC/targets/x86_64-linux/include:$TC/include:$TC/include/eigen3:${CPATH:-}"
export LIBRARY_PATH="$TC/targets/x86_64-linux/lib:$TC/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$TC/targets/x86_64-linux/lib:$TC/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export FORCE_CUDA=1
export MAX_JOBS="${MAX_JOBS:-32}"

# Ensure $CUDA_HOME/include and $CUDA_HOME/lib expose target CUDA headers/libs
if [ -d "$TC/targets/x86_64-linux/include" ] && [ ! -e "$TC/include/cuda_runtime_api.h" ]; then
  ln -sfn "$TC/targets/x86_64-linux/include/"* "$TC/include/" || true
fi
if [ -d "$TC/targets/x86_64-linux/lib" ] && [ ! -e "$TC/lib/libcudart.so" ]; then
  ln -sfn "$TC/targets/x86_64-linux/lib/"* "$TC/lib/" || true
fi

PT_INDEX="${V2D_PYTORCH_INDEX:-https://mirror.nju.edu.cn/pytorch/whl/cu128/}"
PYPI_INDEX="${V2D_PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
KAOLIN_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu128.html"
PYG_LINKS="https://data.pyg.org/whl/torch-2.7.0+cu128.html"

mkdir -p "$ENVS" "$REPOS" "$BIN" "$UV_CACHE_DIR"

clone_retry() {
  local url="$1" dst="$2" recursive="${3:-0}"
  if [ -d "$dst/.git" ]; then return 0; fi
  rm -rf "$dst"
  local -a extra=()
  if [ "$recursive" = "1" ]; then extra+=(--recursive); fi
  for _ in 1 2 3; do
    if git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 clone --depth 1 "${extra[@]}" "$url" "$dst"; then
      return 0
    fi
    rm -rf "$dst"
    sleep 3
  done
  return 1
}

uv_install_torch() {
  local py="$1"
  shift
  uv pip install --python "$py" \
    --index-url "$PT_INDEX" \
    --extra-index-url "$PYPI_INDEX" \
    --extra-index-url "https://pypi.org/simple" \
    --index-strategy unsafe-best-match \
    "$@"
}

uv_install_pkgs() {
  local py="$1"
  shift
  uv pip install --python "$py" \
    --index-url "$PYPI_INDEX" \
    --extra-index-url "https://pypi.org/simple" \
    --index-strategy unsafe-best-match \
    "$@"
}

uv_install_chumpy() {
  local py="$1"
  uv_install_pkgs "$py" six
  uv pip install --python "$py" --no-build-isolation --no-deps \
    "chumpy @ git+https://github.com/mattloper/chumpy.git"
}

uv_install_manotorch() {
  local py="$1"
  uv_install_chumpy "$py"
  uv pip install --python "$py" --no-build-isolation --no-deps \
    "manotorch @ git+https://github.com/lixiny/manotorch.git"
}

build_v2d_host() {
  echo ">>> [1/13] v2d_host (Python 3.12)"
  uv venv --python 3.12 --seed "$ENVS/v2d_host" --allow-existing
  local PY="$ENVS/v2d_host/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" "scipy>=1.13,<2" Pillow opencv-python-headless trimesh imageio imageio-ffmpeg six
  uv_install_manotorch "$PY"
  uv pip install --python "$PY" --no-deps \
    -e "$MODS/v2d_common" \
    -e "$MODS/v2d_docker" \
    -e "$MODS/v2d_depth" \
    -e "$MODS/v2d_anycalib/docker" \
    -e "$MODS/v2d_geocalib/docker" \
    -e "$MODS/v2d_vipe4d/docker" \
    -e "$MODS/v2d_gaussian_wrapping/docker" \
    -e "$MODS/v2d_egomatrix/docker" \
    -e "$MODS/v2d_gsplat_refinement/docker" \
    -e "$MODS/v2d_hamer/docker" \
    -e "$MODS/v2d_depth_pro2/docker" \
    -e "$MODS/v2d_sam3/docker" \
    -e "$MODS/v2d_genia/docker" \
    -e "$MODS/v2d_vidihand/docker" \
    -e "$MODS/v2d_wilor/docker" \
    -e "$MODS/v2d_task_library_loader/docker" \
    -e "$MODS/v2d_pipelines"
  "$PY" -c "from v2d.docker.container import resolve_runtime; from v2d.depth_pro2.docker.run_video_to_depth import run_video_to_depth; from v2d.sam3.docker.run_video_to_masks import run_video_to_masks; from v2d.vidihand.docker.run_vidihand import run_vidihand; from v2d.gaussian_wrapping.docker.run_reconstruct_scene import run_reconstruct_scene; from v2d.task_library_loader.docker.run_loader import run_loader; print('v2d_host OK')"
}

build_v2d_anycalib() {
  echo ">>> [2/11] v2d_anycalib (Python 3.12)"
  uv venv --python 3.12 --seed "$ENVS/v2d_anycalib" --allow-existing
  local PY="$ENVS/v2d_anycalib/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" Pillow opencv-python-headless scipy huggingface-hub \
    "anycalib @ git+https://github.com/javrtg/AnyCalib.git"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_anycalib/lib"
  printf '{"PATH": "%s"}\n' "$BIN" > "$ENVS/v2d_anycalib/v2d_env.json"
  "$PY" -c "import anycalib; from v2d.anycalib.lib import video_to_calibration; print('v2d_anycalib OK')"
}

build_v2d_depth_pro2() {
  echo ">>> [3/13] v2d_depth_pro2 (Python 3.12: Apple Depth Pro 2-L)"
  uv venv --python 3.12 --seed "$ENVS/v2d_depth_pro2" --allow-existing
  local PY="$ENVS/v2d_depth_pro2/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "scipy>=1.13,<2" "safetensors>=0.4.5" "huggingface-hub>=1.0" \
    "timm>=1.0.27,<1.1" "av>=14.1" "Pillow>=11.3" pillow-heif \
    "depth_pro_2 @ git+https://github.com/apple-aiml-research/ml-depth-pro-2.git@aa389cbb0b74341664ed663a0966c859905cd6c0"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_depth_pro2/lib"
  printf '{"PATH": "%s"}\n' "$BIN" > "$ENVS/v2d_depth_pro2/v2d_env.json"
  "$PY" -c "import depth_pro_2; from v2d.depth_pro2.lib import video_to_depth; print('v2d_depth_pro2 OK')"
}

build_v2d_geocalib() {
  echo ">>> [4/11] v2d_geocalib (Python 3.12)"
  uv venv --python 3.12 --seed "$ENVS/v2d_geocalib" --allow-existing
  local PY="$ENVS/v2d_geocalib/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" Pillow opencv-python-headless scipy \
    "geocalib @ git+https://github.com/cvg/GeoCalib.git"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_geocalib/lib"
  printf '{"PATH": "%s"}\n' "$BIN" > "$ENVS/v2d_geocalib/v2d_env.json"
  "$PY" -c "import geocalib; from v2d.geocalib.lib import video_to_calibration; print('v2d_geocalib OK')"
}

build_v2d_sam3() {
  echo ">>> [5/13] v2d_sam3 (Python 3.12: SAM 3.1 facebook/sam3.1 via ModelScope)"
  clone_retry https://github.com/facebookresearch/sam3.git "$REPOS/sam3"
  uv venv --python 3.12 --seed "$ENVS/v2d_sam3" --allow-existing
  local PY="$ENVS/v2d_sam3/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "setuptools<81" "numpy>=1.26,<2" Pillow opencv-python-headless psutil einops pycocotools scipy h5py omegaconf av imageio tqdm modelscope \
    -e "$REPOS/sam3"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_mv" -e "$MODS/v2d_sam3/lib"
  printf '{"PATH": "%s"}\n' "$BIN" > "$ENVS/v2d_sam3/v2d_env.json"
  "$PY" -c "from sam3.model_builder import build_sam3_multiplex_video_predictor; from v2d.sam3.lib import video_to_masks, download_weights; print('v2d_sam3 (SAM 3.1) OK')"
}

build_v2d_vidihand() {
  echo ">>> [6/11] v2d_vidihand (Python 3.11)"
  clone_retry https://github.com/NTUYWANG103/ViDiHand.git "$REPOS/ViDiHand"
  uv venv --python 3.11 --seed "$ENVS/v2d_vidihand" --allow-existing
  local PY="$ENVS/v2d_vidihand/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy==1.26.4" "scipy==1.12.0" "smplx==0.1.28" "PyYAML>=6,<7" \
    "opencv-python-headless==4.10.0.84" "Pillow==10.2.0" "imageio-ffmpeg==0.6.0" \
    "huggingface-hub==0.36.2" "tqdm>=4.66,<5" "safetensors>=0.4.5"
  uv_install_chumpy "$PY"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_vidihand/lib"
  printf '{"VIDIHAND_ROOT": "%s", "PATH": "%s"}\n' "$REPOS/ViDiHand" "$BIN" > "$ENVS/v2d_vidihand/v2d_env.json"
  VIDIHAND_ROOT="$REPOS/ViDiHand" "$PY" -c "import torch, smplx, safetensors, chumpy; from v2d.vidihand.lib import run_vidihand; print('v2d_vidihand OK')"
}

build_v2d_hand_utils() {
  echo ">>> [7/11] v2d_hand_utils (Python 3.11)"
  uv venv --python 3.11 --seed "$ENVS/v2d_hand_utils" --allow-existing
  local PY="$ENVS/v2d_hand_utils/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" Pillow opencv-python-headless tqdm scipy trimesh "pyrender==0.1.45" "pyglet==2.1.15"
  uv_install_manotorch "$PY"
  uv pip install --python "$PY" --no-deps \
    -e "$MODS/v2d_common" -e "$MODS/v2d_hamer/lib" -e "$MODS/v2d_wilor/lib"
  printf '{"PYOPENGL_PLATFORM": "egl", "LIBGL_ALWAYS_SOFTWARE": "1", "PATH": "%s"}\n' "$BIN" > "$ENVS/v2d_hand_utils/v2d_env.json"
  PYOPENGL_PLATFORM=egl "$PY" -c "import pyrender, trimesh; from manotorch.manolayer import ManoLayer; from v2d.hamer.lib import align_hands; from v2d.wilor.lib import tracks_interpolate; print('v2d_hand_utils OK')"
}

build_v2d_egomatrix() {
  echo ">>> v2d_egomatrix (Python 3.12)"
  uv venv --python 3.12 --seed "$ENVS/v2d_egomatrix" --allow-existing
  local PY="$ENVS/v2d_egomatrix/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128"
  uv_install_pkgs "$PY" -e "$MODS/v2d_common" -e "$MODS/v2d_egomatrix/lib[replay]"
  "$PY" -m v2d.egomatrix.lib.install_point2pose
  "$PY" -c "from point2pose.modules.tracker.tapir_tracker import TapirTracker; from point2pose.modules.register.pnp_cluster_ransac_register import PnPClusterRANSACRegister"
  "$PY" -m v2d.egomatrix.lib.run --help
}

build_v2d_gsplat_refinement() {
  echo ">>> [8/11] v2d_gsplat_refinement (Python 3.11)"
  uv venv --python 3.11 --seed "$ENVS/v2d_gsplat_refinement" --allow-existing
  local PY="$ENVS/v2d_gsplat_refinement/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" Pillow opencv-python-headless tqdm trimesh imageio imageio-ffmpeg scipy roma rtree \
    setuptools wheel ninja
  uv_install_manotorch "$PY"
  uv_install_pkgs "$PY" --no-build-isolation --no-binary gsplat "gsplat==1.4.0"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_gsplat_refinement/lib"
  cat > "$ENVS/v2d_gsplat_refinement/v2d_env.json" <<EOF
{
  "CUDA_HOME": "$TC",
  "PATH": "$TC/bin:$BIN",
  "CC": "$CC",
  "CXX": "$CXX",
  "CUDAHOSTCXX": "$CXX",
  "CPATH": "$TC/targets/x86_64-linux/include:$TC/include",
  "LD_LIBRARY_PATH": "$TC/targets/x86_64-linux/lib:$TC/lib",
  "TORCH_CUDA_ARCH_LIST": "$TORCH_CUDA_ARCH_LIST",
  "PYOPENGL_PLATFORM": "egl",
  "LIBGL_ALWAYS_SOFTWARE": "1"
}
EOF
  "$PY" -c "import gsplat; from gsplat.rendering import rasterization; from manotorch.manolayer import ManoLayer; from v2d.gsplat_refinement.lib import refine_simple; print('v2d_gsplat_refinement OK')"
}

build_v2d_vipe4d() {
  echo ">>> [9/11] v2d_vipe4d (Python 3.12: ViPE4D + isolated Pi4 prior env)"
  clone_retry https://github.com/nv-tlabs/vipe.git "$REPOS/vipe"
  python3 "$MODS/v2d_vipe4d/lib/apply_calibration_patch.py" "$REPOS/vipe"
  if [ ! -d "$REPOS/Pi4/.git" ]; then
    rm -rf "$REPOS/Pi4"
    git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 clone https://github.com/yyfz/Pi4.git "$REPOS/Pi4"
  fi
  git -C "$REPOS/Pi4" checkout --detach 32dfbea9ce6268ea17446208a804710df9475c32

  # 1. Isolated Pi4 4D prior venv (torch==2.12.1 + triton==3.7.1 + flex_gemm).
  uv venv --python 3.12 --seed "$ENVS/v2d_vipe4d_pi4" --allow-existing
  local PI4_PY="$ENVS/v2d_vipe4d_pi4/bin/python"
  uv_install_torch "$PI4_PY" "torch==2.12.1" "triton==3.7.1"
  uv_install_pkgs "$PI4_PY" \
    "safetensors>=0.4" "huggingface-hub>=0.27" numpy Pillow opencv-python-headless \
    setuptools wheel ninja
  uv pip install --python "$PI4_PY" --no-build-isolation \
    "flex_gemm @ git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf"
  uv pip install --python "$PI4_PY" --no-deps -e "$REPOS/Pi4"
  "$PI4_PY" -c "import torch, flex_gemm; from pi4 import Pi4; print('v2d_vipe4d_pi4 OK')"

  # 2. Main ViPE4D venv (nv-tlabs/vipe + CUDA dense-BA extensions).
  uv venv --python 3.12 --seed "$ENVS/v2d_vipe4d" --allow-existing
  local PY="$ENVS/v2d_vipe4d/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" setuptools wheel ninja modelscope
  # Upstream nv-tlabs/vipe pins an expired gtsam-develop nightly wheel; relax to latest available.
  sed -i 's/"gtsam-develop==[^"]*"/"gtsam-develop"/g' "$REPOS/vipe/pyproject.toml"
  USE_SYSTEM_EIGEN=1 uv pip install --python "$PY" \
    --prerelease=allow \
    --index-url "$PYPI_INDEX" \
    --extra-index-url "$PT_INDEX" \
    --extra-index-url "https://pypi.org/simple" \
    --index-strategy unsafe-best-match \
    --no-build-isolation \
    -e "$REPOS/vipe"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_vipe4d/lib"
  cat > "$ENVS/v2d_vipe4d/v2d_env.json" <<EOF
{
  "PI4_ROOT": "$REPOS/Pi4",
  "PI4_PYTHON": "$PI4_PY",
  "CUDA_HOME": "$TC",
  "PATH": "$TC/bin:$BIN",
  "LD_LIBRARY_PATH": "$TC/targets/x86_64-linux/lib:$TC/lib"
}
EOF
  PI4_ROOT="$REPOS/Pi4" PI4_PYTHON="$PI4_PY" "$PY" -c "import torch, vipe, vipe_ext; from vipe.pipeline.vipe4d import ViPE4DPipeline; from v2d.vipe4d.lib import video_to_slam; print('v2d_vipe4d OK')"
}

build_v2d_genia() {
  echo ">>> [10/11] v2d_genia (Python 3.12: GenIA + patched SAM 3D Objects)"
  if [ ! -d "$REPOS/GenIA/.git" ]; then
    rm -rf "$REPOS/GenIA"
    git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 clone https://github.com/facebookresearch/GenIA.git "$REPOS/GenIA"
  fi
  git -C "$REPOS/GenIA" checkout --detach 502e0ecafd04f269ced216e83cae35db74ad739b
  git -C "$REPOS/GenIA" submodule update --init --depth 1 \
    submodules/sam-3d-objects submodules/map-anything
  if ! git -C "$REPOS/GenIA/submodules/sam-3d-objects" apply --reverse --check ../sam-3d-objects.patch 2>/dev/null; then
    git -C "$REPOS/GenIA/submodules/sam-3d-objects" checkout -- .
    git -C "$REPOS/GenIA/submodules/sam-3d-objects" apply ../sam-3d-objects.patch
  fi

  uv venv --python 3.12 --seed "$ENVS/v2d_genia" --allow-existing
  local PY="$ENVS/v2d_genia/bin/python"
  uv_install_torch "$PY" "torch==2.8.0+cu128" "torchvision==0.23.0+cu128"
  uv_install_pkgs "$PY" \
    "setuptools==81.0.0" wheel ninja packaging cython \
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
    "iopath==0.1.10" networkx modelscope
  uv pip install --python "$PY" --no-deps \
    --index-url "$PYPI_INDEX" \
    --extra-index-url "$PT_INDEX" \
    --extra-index-url "https://pypi.org/simple" \
    --index-strategy unsafe-best-match \
    "xformers==0.0.32.post2" "spconv-cu126==2.3.8" "cumm-cu126==0.7.11" \
    "uniception==0.1.6" \
    "moge @ git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8" \
    "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"
  uv pip install --python "$PY" --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" \
    "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3" \
    "git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0"
  uv pip install --python "$PY" --no-build-isolation --no-deps \
    "git+https://github.com/rahul-goel/fused-ssim.git"
  uv pip install --python "$PY" --no-deps \
    -e "$REPOS/GenIA/submodules/map-anything" \
    -e "$REPOS/GenIA" \
    -e "$MODS/v2d_common" \
    -e "$MODS/v2d_genia/lib"
  cat > "$ENVS/v2d_genia/v2d_env.json" <<EOF
{
  "GENIA_ROOT": "$REPOS/GenIA",
  "PYOPENGL_PLATFORM": "egl",
  "LIBGL_ALWAYS_SOFTWARE": "1",
  "HYDRA_FULL_ERROR": "1",
  "LIDRA_SKIP_INIT": "1",
  "CUDA_HOME": "$TC",
  "PATH": "$TC/bin:$BIN",
  "CC": "$CC",
  "CXX": "$CXX",
  "CUDAHOSTCXX": "$CXX",
  "CPATH": "$TC/targets/x86_64-linux/include:$TC/include",
  "LD_LIBRARY_PATH": "$TC/targets/x86_64-linux/lib:$TC/lib",
  "TORCH_CUDA_ARCH_LIST": "$TORCH_CUDA_ARCH_LIST"
}
EOF
  GENIA_ROOT="$REPOS/GenIA" LIDRA_SKIP_INIT=1 "$PY" -c "import torch, pytorch3d, nvdiffrast, gsplat, spconv, tifffile, genia.core; from v2d.genia.lib import reconstruct_object; print('v2d_genia OK')"
}

build_v2d_sam3d() {
  echo ">>> [10/11] v2d_sam3d (Python 3.11)"
  clone_retry https://github.com/NVlabs/nvdiffrast.git "$REPOS/nvdiffrast"
  clone_retry https://github.com/facebookresearch/sam-3d-objects.git "$REPOS/sam-3d-objects"
  clone_retry https://github.com/facebookresearch/pytorch3d.git "$REPOS/pytorch3d"
  uv venv --python 3.11 --seed "$ENVS/v2d_sam3d" --allow-existing
  local PY="$ENVS/v2d_sam3d/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" "setuptools<81" wheel ninja packaging cython \
    Pillow opencv-python-headless trimesh omegaconf hydra-core seaborn loguru timm \
    open3d astor easydict networkx lightning xatlas pyvista pymeshfix igraph imageio \
    "pyrender==0.1.45" "pyglet==2.1.15" huggingface-hub modelscope optree scipy einops \
    cumm-cu126 spconv-cu126 \
    "moge @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"
  uv pip install --python "$PY" --find-links "$KAOLIN_LINKS" "kaolin==0.18.0"
  uv_install_pkgs "$PY" --no-build-isolation --no-binary gsplat "gsplat==1.4.0"
  uv pip install --python "$PY" --no-build-isolation "$REPOS/nvdiffrast"
  uv pip install --python "$PY" --no-build-isolation "$REPOS/pytorch3d"
  uv pip install --python "$PY" --no-deps "$REPOS/sam-3d-objects"
  uv pip install --python "$PY" --no-deps -e "$MODS/v2d_common" -e "$MODS/v2d_sam3d/lib"
  cat > "$ENVS/v2d_sam3d/v2d_env.json" <<EOF
{
  "PYOPENGL_PLATFORM": "egl",
  "LIBGL_ALWAYS_SOFTWARE": "1",
  "HYDRA_FULL_ERROR": "1",
  "LIDRA_SKIP_INIT": "1",
  "CUDA_HOME": "$TC",
  "PATH": "$TC/bin:$BIN",
  "CC": "$CC",
  "CXX": "$CXX",
  "CUDAHOSTCXX": "$CXX",
  "CPATH": "$TC/targets/x86_64-linux/include:$TC/include",
  "LD_LIBRARY_PATH": "$TC/targets/x86_64-linux/lib:$TC/lib",
  "TORCH_CUDA_ARCH_LIST": "$TORCH_CUDA_ARCH_LIST"
}
EOF
  PYOPENGL_PLATFORM=egl LIDRA_SKIP_INIT=1 "$PY" -c "import torch, kaolin, pytorch3d, nvdiffrast, gsplat, spconv, pyrender, networkx; print('v2d_sam3d OK')"
}

# Explicit opt-in for legacy multiview workflows.
build_v2d_foundation_pose() {
  uv_install_pkgs "$ENVS/v2d_host/bin/python" -e "$MODS/v2d_foundation_pose/docker"
  echo ">>> [11/11] v2d_foundation_pose (Python 3.11)"
  clone_retry https://github.com/NVlabs/nvdiffrast.git "$REPOS/nvdiffrast"
  clone_retry https://github.com/facebookresearch/pytorch3d.git "$REPOS/pytorch3d"
  uv venv --python 3.11 --seed "$ENVS/v2d_foundation_pose" --allow-existing
  local PY="$ENVS/v2d_foundation_pose/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" "setuptools<81" wheel ninja packaging cython \
    scipy joblib scikit-learn ruamel.yaml trimesh pyyaml opencv-contrib-python-headless \
    imageio open3d transformations warp-lang einops kornia \
    "pyrender==0.1.45" "pyglet==2.1.15" scikit-image meshcat webdataset omegaconf \
    pypng roma seaborn openpyxl h5py av tqdm pydantic pytransform3d fast_simplification gdown "tensorrt-cu12>=10.7"
  uv pip install --python "$PY" --find-links "$KAOLIN_LINKS" "kaolin==0.18.0"
  uv pip install --python "$PY" --no-build-isolation "$REPOS/nvdiffrast"
  uv pip install --python "$PY" --no-build-isolation "$REPOS/pytorch3d"

  local MYCPP="$MODS/v2d_foundation_pose/lib/FoundationPose/mycpp"
  rm -rf "$MYCPP/build"
  mkdir -p "$MYCPP/build"
  (
    cd "$MYCPP/build"
    cmake .. \
      -DPYTHON_EXECUTABLE="$PY" \
      -DPython_EXECUTABLE="$PY" \
      -DCMAKE_PREFIX_PATH="$TC" \
      -DEIGEN3_INCLUDE_DIR="$TC/include/eigen3" \
      -DBOOST_ROOT="$TC" \
      -Dpybind11_DIR="$TC/share/cmake/pybind11"
    make -j"$MAX_JOBS"
  )

  uv pip install --python "$PY" --no-build-isolation -e "$MODS/v2d_foundation_pose/lib/FoundationPose/bundlesdf/mycuda"
  uv pip install --python "$PY" --no-deps \
    -e "$MODS/v2d_common" \
    -e "$MODS/v2d_mv" \
    -e "$MODS/v2d_mesh/lib" \
    -e "$MODS/v2d_foundation_pose/lib"

  local TRT_LIBS
  TRT_LIBS="$("$PY" -c "import os, tensorrt_libs; print(os.path.dirname(tensorrt_libs.__file__))" 2>/dev/null || echo "")"
  local LD_PATH="$TC/lib"
  if [ -n "$TRT_LIBS" ]; then
    LD_PATH="$TRT_LIBS:$LD_PATH"
  fi
  cat > "$ENVS/v2d_foundation_pose/v2d_env.json" <<EOF
{
  "PYOPENGL_PLATFORM": "egl",
  "LIBGL_ALWAYS_SOFTWARE": "1",
  "OPENCV_IO_ENABLE_OPENEXR": "1",
  "CUDA_HOME": "$TC",
  "PATH": "$TC/bin:$BIN",
  "CC": "$CC",
  "CXX": "$CXX",
  "CUDAHOSTCXX": "$CXX",
  "CPATH": "$TC/include",
  "LD_LIBRARY_PATH": "$LD_PATH",
  "TORCH_CUDA_ARCH_LIST": "$TORCH_CUDA_ARCH_LIST"
}
EOF
  LD_LIBRARY_PATH="$LD_PATH" PYOPENGL_PLATFORM=egl "$PY" -c "import torch, kaolin, pytorch3d, nvdiffrast, tensorrt, common; print('v2d_foundation_pose OK, trt:', tensorrt.__version__)"
}

build_v2d_task_library_loader() {
  echo ">>> [12/13] v2d_task_library_loader (Python 3.12: MANO FK loader)"
  uv venv --python 3.12 --seed "$ENVS/v2d_task_library_loader" --allow-existing
  local PY="$ENVS/v2d_task_library_loader/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128"
  uv_install_pkgs "$PY" \
    "numpy<2" "scipy>=1.13,<2" opencv-python-headless deprecation trimesh "pyarrow<20" tqdm viser PyYAML rtree
  uv_install_manotorch "$PY"
  uv pip install --python "$PY" --no-deps \
    -e "$MODS/v2d_common" \
    -e "$MODS/v2d_task_library_loader/lib"
  cat > "$ENVS/v2d_task_library_loader/v2d_env.json" <<EOF
{
  "PYTHONPATH": "$REPO_ROOT/robotic_grounding/source/robotic_grounding",
  "PATH": "$BIN"
}
EOF
  PYTHONPATH="$REPO_ROOT/robotic_grounding/source/robotic_grounding" \
    "$PY" -c "import torch, pyarrow, trimesh; from manotorch.manolayer import ManoLayer; from v2d.task_library_loader.lib import run_loader; print('v2d_task_library_loader OK')"
}

build_v2d_retarget_emr() {
  echo ">>> [13/13] v2d_retarget_emr (Python 3.11: Beat-in-our-hearts/EMR + frax + ElastiQP)"
  clone_retry https://github.com/Beat-in-our-hearts/EMR.git "$REPOS/EMR"
  uv venv --python 3.11 --seed "$ENVS/v2d_retarget_emr" --allow-existing
  local PY="$ENVS/v2d_retarget_emr/bin/python"
  uv_install_pkgs "$PY" \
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
    coacd \
    pyarrow \
    py-soma-x==0.2.1 \
    viser==1.0.15 \
    tqdm \
    pytest
  uv pip install --python "$PY" --no-deps -e "$REPOS/EMR" -e "$REPO_ROOT/robotic_grounding/source/robotic_grounding"
  if [ -f "$REPOS/EMR/scripts/setup/fetch_assets.py" ]; then
    "$PY" "$REPOS/EMR/scripts/setup/fetch_assets.py" --groups sharpa_wave unitree_ros || true
  fi
  cat > "$ENVS/v2d_retarget_emr/v2d_env.json" <<EOF
{
  "JAX_PLATFORMS": "cpu",
  "JAX_ENABLE_X64": "1",
  "OPENBLAS_NUM_THREADS": "1",
  "OMP_NUM_THREADS": "1",
  "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
  "EMR_ASSETS_DIR": "$REPOS/EMR/assets",
  "EMR_CACHE_DIR": "$ROOT/emr_cache",
  "PATH": "$BIN"
}
EOF
  JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 EMR_ASSETS_DIR="$REPOS/EMR/assets" \
    "$PY" -c "import emr, frax, elastiqp; from robotic_grounding.retarget.emr_backend import SharpaMJCFFK; print('v2d_retarget_emr OK, emr:', emr.__file__)"
}

build_v2d_gaussian_wrapping() {
  echo ">>> [14/14] v2d_gaussian_wrapping (Python 3.11: diego1401/GaussianWrapping)"
  if [ ! -d "$REPOS/GaussianWrapping/.git" ]; then
    rm -rf "$REPOS/GaussianWrapping"
    git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 clone https://github.com/diego1401/GaussianWrapping.git "$REPOS/GaussianWrapping"
  fi
  git -C "$REPOS/GaussianWrapping" checkout --detach 11e3b6fb5ca6f0a54e2b5587a09693488f3655af
  git -C "$REPOS/GaussianWrapping" submodule update --init --depth 1 \
    submodules/nvdiffrast submodules/Geometry-Grounded-Gaussian-Splatting
  if ! grep -q '<cfloat>' "$REPOS/GaussianWrapping/submodules/simple-knn/simple_knn.cu"; then
    sed -i 's|#include "simple_knn.h"|#include "simple_knn.h"\n#include <cfloat>|' \
      "$REPOS/GaussianWrapping/submodules/simple-knn/simple_knn.cu"
  fi
  for sub in diff-gaussian-rasterization diff-gaussian-rasterization_ours diff-gaussian-rasterization_ms diff-gaussian-rasterization_sof; do
    local hdr="$REPOS/GaussianWrapping/submodules/${sub}/cuda_rasterizer/rasterizer_impl.h"
    if [ -f "$hdr" ] && ! grep -q '<cstdint>' "$hdr"; then
      sed -i 's|#pragma once|#pragma once\n#include <cstdint>|' "$hdr"
    fi
  done
  local sof_init="$REPOS/GaussianWrapping/submodules/diff-gaussian-rasterization_sof/diff_gaussian_rasterization_sof/__init__.py"
  if [ -f "$sof_init" ] && grep -q '= SortQueueSizes()' "$sof_init"; then
    sed -i \
      -e 's|from dataclasses import dataclass, asdict\r\?$|from dataclasses import dataclass, asdict, field|' \
      -e 's|= SortQueueSizes()|= field(default_factory=SortQueueSizes)|g' \
      -e 's|= SortSettings()|= field(default_factory=SortSettings)|g' \
      -e 's|= CullingSettings()|= field(default_factory=CullingSettings)|g' \
      -e 's|= MeshingSettings()|= field(default_factory=MeshingSettings)|g' \
      "$sof_init"
  fi

  uv venv --python 3.11 --seed "$ENVS/v2d_gaussian_wrapping" --allow-existing
  local PY="$ENVS/v2d_gaussian_wrapping/bin/python"
  uv_install_torch "$PY" "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
  uv_install_pkgs "$PY" \
    "setuptools<81" wheel ninja packaging cython \
    "numpy>=1.26,<2" "scipy>=1.13,<2" Pillow \
    "open3d==0.19.0" "trimesh>=4.6,<5" "scikit-image>=0.24" \
    opencv-python-headless "plyfile>=1.1" "tqdm>=4.67" \
    matplotlib einops scikit-learn dacite PyYAML torch_geometric
  uv pip install --python "$PY" --no-build-isolation \
    "$REPOS/GaussianWrapping/submodules/diff-gaussian-rasterization_ours" \
    "$REPOS/GaussianWrapping/submodules/diff-gaussian-rasterization" \
    "$REPOS/GaussianWrapping/submodules/diff-gaussian-rasterization_ms" \
    "$REPOS/GaussianWrapping/submodules/diff-gaussian-rasterization_sof" \
    "$REPOS/GaussianWrapping/submodules/simple-knn" \
    "$REPOS/GaussianWrapping/submodules/fused-ssim" \
    "$REPOS/GaussianWrapping/submodules/nvdiffrast" \
    "$REPOS/GaussianWrapping/submodules/Geometry-Grounded-Gaussian-Splatting/submodules/warp-patch-ncc"

  local TORCH_CMAKE_DIR TORCH_CXX11_ABI
  TORCH_CMAKE_DIR="$("$PY" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
  TORCH_CXX11_ABI="$("$PY" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
  (
    cd "$REPOS/GaussianWrapping/submodules/tetra_triangulation"
    sed -i "s|-D_GLIBCXX_USE_CXX11_ABI=0|-D_GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}|" cmake/FindTorch.cmake
    rm -rf CMakeCache.txt CMakeFiles
    cmake . \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_PREFIX_PATH="${TORCH_CMAKE_DIR};${TC}" \
      -DPYTHON_EXECUTABLE="$PY" \
      -DPython_EXECUTABLE="$PY"
    make -j"$MAX_JOBS"
    uv pip install --python "$PY" --no-build-isolation --no-deps -e .
  )

  uv pip install --python "$PY" --no-deps \
    -e "$MODS/v2d_common" \
    -e "$MODS/v2d_gaussian_wrapping/lib"
  "$PY" -m v2d.gaussian_wrapping.lib.apply_static_mask_patch --root "$REPOS/GaussianWrapping"

  cat > "$ENVS/v2d_gaussian_wrapping/v2d_env.json" <<EOF
{
  "GAUSSIAN_WRAPPING_ROOT": "$REPOS/GaussianWrapping",
  "CUDA_HOME": "$TC",
  "PATH": "$TC/bin:$BIN",
  "CC": "$CC",
  "CXX": "$CXX",
  "CUDAHOSTCXX": "$CXX",
  "CPATH": "$TC/targets/x86_64-linux/include:$TC/include",
  "LD_LIBRARY_PATH": "$TC/targets/x86_64-linux/lib:$TC/lib",
  "TORCH_CUDA_ARCH_LIST": "$TORCH_CUDA_ARCH_LIST",
  "PYOPENGL_PLATFORM": "egl"
}
EOF
  GAUSSIAN_WRAPPING_ROOT="$REPOS/GaussianWrapping" "$PY" -c "import torch, matplotlib, diff_gaussian_rasterization_ours, diff_gaussian_rasterization, diff_gaussian_rasterization_ms, diff_gaussian_rasterization_sof, simple_knn, fused_ssim, nvdiffrast; from tetranerf.utils.extension import cpp; from v2d.gaussian_wrapping.lib import reconstruct_scene; print('v2d_gaussian_wrapping OK')"
}

ALL_MODULES=(
  v2d_host
  v2d_anycalib
  v2d_depth_pro2
  v2d_geocalib
  v2d_sam3
  v2d_vidihand
  v2d_hand_utils
  v2d_gaussian_wrapping
  v2d_egomatrix
  v2d_gsplat_refinement
  v2d_vipe4d
  v2d_genia
  v2d_task_library_loader
  v2d_retarget_emr
)

if [ "$#" -gt 0 ]; then
  TARGETS=("$@")
else
  TARGETS=("${ALL_MODULES[@]}")
fi

for mod in "${TARGETS[@]}"; do
  "build_${mod}"
done

echo "=== ALL REQUESTED UV ENVS READY (${TARGETS[*]}) ==="
