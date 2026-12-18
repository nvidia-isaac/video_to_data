# SPDX-License-Identifier: Apache-2.0
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128
COPY . /workspace
RUN pip install --no-cache-dir -e /workspace/v2d_common -e /workspace/v2d_egomatrix/lib \
    && python -m v2d.egomatrix.lib.run --help
