# SPDX-License-Identifier: Apache-2.0
"""Download the official online BootsTAPIR PyTorch checkpoint for Point2Pose."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

NAME = "causal_bootstapir_checkpoint.pt"
URL = f"https://storage.googleapis.com/dm-tapnet/bootstap/{NAME}"
SHA256 = "87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f"


def check(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != SHA256:
        raise ValueError(f"BootsTAPIR SHA-256 mismatch for {path}")


def download(output_dir):
    output_dir.mkdir(exist_ok=True, parents=True)
    target = output_dir / NAME
    if target.is_file():
        check(target)
        return
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        path = Path(tmp) / NAME
        with urllib.request.urlopen(URL, timeout=120) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        check(path)
        path.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=Path("data/weights/point2pose"))
    download(parser.parse_args().output_dir)
