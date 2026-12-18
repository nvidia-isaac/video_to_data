# SPDX-License-Identifier: Apache-2.0
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128
COPY . /workspace
RUN pip install --no-cache-dir -e /workspace/v2d_common -e /workspace/v2d_egomatrix/lib \
    && python -m v2d.egomatrix.lib.install_point2pose \
    && python -c "from point2pose.modules.tracker.tapir_tracker import TapirTracker; from point2pose.modules.register.pnp_cluster_ransac_register import PnPClusterRANSACRegister" \
    && python -m v2d.egomatrix.lib.run --help
