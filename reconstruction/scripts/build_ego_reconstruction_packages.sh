#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build Docker images required by run_ego_reconstruction.py
# (AnyCalib + Depth Pro 2-L + SAM 3.1 + ViDiHand2 + GenIA + FoundationPose + ViPE4D + GeoCalib + EgoMatrix + Gaussian Wrapping + gsplat).
#
# Run from reconstruction/ or repo root. Requires Docker and NVIDIA Container Toolkit.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
# Build modules with the same interpreter environment that runs run_e2e.sh.
PYTHON_BIN="${PYTHON:-python3}"

MODE="vidihand_sam3"
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 2 || "$1" != "--mode" ]]; then
    echo "Usage: $0 [--mode vidihand_sam3|all]" >&2
    exit 2
  fi
  MODE="$2"
fi

case "$MODE" in
  vidihand_sam3|all)
    # Note: hamer and wilor images are retained solely for their shared MANO
    # alignment/interpolation/rendering helpers invoked by run_ego_wilor.py
    # under Docker runtime (under V2D_RUNTIME=uv these map to v2d_hand_utils).
    MODULES=(anycalib depth_pro2 sam3 genia foundation_pose vidihand hamer wilor geocalib vipe4d gaussian_wrapping egomatrix gsplat_refinement)
    ;;
  *)
    echo "Unknown mode: $MODE (expected vidihand_sam3 or all)" >&2
    exit 2
    ;;
esac

for module in "${MODULES[@]}"; do
  echo "Building v2d_${module}..."
  "$PYTHON_BIN" -m "v2d.${module}.docker.build"
done

echo "Ego reconstruction containers built successfully (mode: $MODE)."
