# SPDX-License-Identifier: Apache-2.0
"""Host wrapper for the two EgoMatrix passes. No ML imports."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from v2d.docker.container import run_in_container

from ._config import IMAGE_NAME, MODULES_DIR


def run_haco(root: str, haco_root: str) -> str:
    """Generate frame-aligned contact scores without mixing upstream dependencies."""
    checkout = Path(haco_root).resolve()
    checkpoint = checkout / "release_checkpoint/haco_neurips_hamer_checkpoint.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    script = Path(__file__).resolve().with_name("haco.py")
    output = Path(root).resolve() / "egomatrix/haco.npz"
    venv = checkout / ".venv/bin/python"
    python = os.environ.get("V2D_HACO_PYTHON", str(venv) if venv.exists() else sys.executable)
    subprocess.run(
        [
            python,
            str(script),
            "--root",
            str(Path(root).resolve()),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ],
        cwd=checkout,
        check=True,
    )
    return str(output)


def run_point2pose(
    *,
    root: str,
    mesh_path: str,
    depth_dir: str,
    output_dir: str,
    weights_dir: str,
    slam_dir: str | None = None,
    mano_assets_root: str | None = None,
    trust_scale: bool = False,
    dev: bool = False,
) -> None:
    """Run the model-based tracker in the same isolated environment as EgoMatrix."""
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.egomatrix.lib.point2pose_tracking",
        inputs={
            "root": root,
            "mesh_path": mesh_path,
            "depth_dir": depth_dir,
            "weights_dir": weights_dir,
            "slam_dir": slam_dir,
            "mano_assets_root": mano_assets_root,
        },
        outputs={"output_dir": output_dir},
        extra_args={"trust_scale": trust_scale},
        gpus=True,
        dev=dev,
        modules_dir=MODULES_DIR,
    )


def run_egomatrix(
    stage: str,
    root: str,
    output_dir: str,
    mano_assets_root: str,
    haco_npz: str | None = None,
    coarse_steps: int = 45,
    local_steps: int = 1000,
    device: str | None = None,
    dev: bool = False,
) -> None:
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.egomatrix.lib.run",
        inputs={"root": root, "mano_assets_root": mano_assets_root, "haco_npz": haco_npz},
        outputs={"output_dir": output_dir},
        extra_args={
            "stage": stage,
            "coarse_steps": coarse_steps,
            "local_steps": local_steps,
            "device": device,
        },
        gpus=stage == "refine" and device != "cpu",
        dev=dev,
        modules_dir=MODULES_DIR,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("anchor", "refine"), required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--mano_assets_root", required=True)
    p.add_argument("--haco_npz")
    p.add_argument("--coarse_steps", type=int, default=45)
    p.add_argument("--local_steps", type=int, default=1000)
    p.add_argument("--device")
    p.add_argument("--dev", action="store_true")
    run_egomatrix(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
