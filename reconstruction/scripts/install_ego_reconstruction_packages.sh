#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Install host-side packages required by run_ego_reconstruction.py.
#
# Run from reconstruction/ or repo root.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
# Install into the same interpreter environment that runs run_e2e.sh.
PYTHON_BIN="${PYTHON:-python3}"

echo "Installing host packages for ego reconstruction..."
# Ubuntu's SciPy 1.8 binary is incompatible when dependency resolution selects NumPy 2.
"$PYTHON_BIN" -m pip install Pillow "scipy>=1.13,<2" \
  -e modules/v2d_common \
  -e modules/v2d_docker \
  -e modules/v2d_depth \
  -e modules/v2d_anycalib/docker \
  -e modules/v2d_geocalib/docker \
  -e modules/v2d_vipe4d/docker \
  -e modules/v2d_foundation_pose/docker \
  -e modules/v2d_gaussian_wrapping/docker \
  -e modules/v2d_egomatrix/docker \
  -e modules/v2d_gsplat_refinement/docker \
  -e modules/v2d_hamer/docker \
  -e modules/v2d_depth_pro2/docker \
  -e modules/v2d_sam3/docker \
  -e modules/v2d_genia/docker \
  -e modules/v2d_vidihand/docker \
  -e modules/v2d_wilor/docker \
  -e modules/v2d_task_library_loader/docker \
  -e modules/v2d_pipelines

echo "Done. Next: build Docker images with ./scripts/build_ego_reconstruction_packages.sh --mode vidihand_sam3"
