#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Download model weights required by run_ego_reconstruction.py
# (AnyCalib + Depth Pro 2-L + SAM 3.1 + ViDiHand2 + GenIA + FoundationPose + ViPE4D + GeoCalib + gsplat).
#
# Run from reconstruction/ or repo root after building containers (Docker) or
# provisioning uv environments (V2D_RUNTIME=uv).
# GenIA reuses gated facebook/sam-3d-objects weights and requires HF_TOKEN or a
# prior `huggingface-cli login`.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
# Run download wrappers from the same interpreter environment as run_e2e.sh.
PYTHON_BIN="${PYTHON:-python3}"

MODE="vidihand_sam3"
# FoundationPose model-license acceptance must always be explicit.
ACCEPT_NVIDIA_MODEL_EULA=false
usage() {
  echo "Usage: $0 [--mode vidihand_sam3|vidihand_mesh] [--accept-nvidia-model-eula]" >&2
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      if [[ $# -lt 2 ]]; then
        usage
        exit 2
      fi
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#--mode=}"
      shift
      ;;
    --accept-nvidia-model-eula)
      ACCEPT_NVIDIA_MODEL_EULA=true
      shift
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

case "$MODE" in
  vidihand_sam3|vidihand_mesh) ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 2
    ;;
esac

run_common_core() {
  local -a foundation_pose_args=(--output_dir data/weights/foundation_pose)
  "$PYTHON_BIN" -m v2d.depth_pro2.docker.run_download_weights --output_dir data/weights/depth_pro2 --model_preset depthpro2-l
  if [[ "$ACCEPT_NVIDIA_MODEL_EULA" == true ]]; then
    foundation_pose_args+=(--accept_nvidia_model_eula)
  fi
  "$PYTHON_BIN" -m v2d.foundation_pose.docker.run_download_weights "${foundation_pose_args[@]}"
  "$PYTHON_BIN" -m v2d.anycalib.docker.run_download_weights --output_dir data/weights/anycalib
}

run_sam3() {
  "$PYTHON_BIN" -m v2d.sam3.docker.run_download_weights \
    --output_dir data/weights/sam3 \
    --repo_id facebook/sam3.1 \
    --source "${V2D_WEIGHT_SOURCE:-modelscope}"
}

run_vidihand() {
  "$PYTHON_BIN" -m v2d.vidihand.docker.run_download_weights --weights_dir data/weights/vidihand
}

run_postprocess() {
  "$PYTHON_BIN" -m v2d.vipe4d.docker.run_download_weights --output_dir data/weights/vipe4d
  "$PYTHON_BIN" -m v2d.geocalib.docker.run_download_weights --output_dir data/weights/geocalib
  "$PYTHON_BIN" -m v2d.gsplat_refinement.docker.run_download_weights --weights_path data/weights/gsplat_refinement
}

run_common_core
run_sam3
if [[ "$MODE" == "vidihand_sam3" ]]; then
  "$PYTHON_BIN" -m v2d.genia.docker.run_download_weights --output_dir data/weights/genia
fi
run_vidihand
run_postprocess

echo ""
echo "Weight download complete (mode: $MODE)."
