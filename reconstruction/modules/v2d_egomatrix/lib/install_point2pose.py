# SPDX-License-Identifier: Apache-2.0
"""Install the PyTorch-only Point2Pose runtime in the dedicated worker environment."""

import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path

POINT2POSE = "51856226610df75e5c06e8de545bd27f7c4ba99c"
TAPNET = "ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b"


def checkout(destination, repo, revision, paths):
    # Avoid the demo registry's eager imports (RealSense, SAM, GTSAM, visualization).
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args):
            subprocess.run(["git", "-C", tmp, *args], check=True)

        git("init", "-q")
        git("remote", "add", "origin", f"https://github.com/{repo}.git")
        git("fetch", "--depth=1", "--filter=blob:none", "origin", revision)
        git("checkout", revision, "--", "LICENSE", *paths)
        for name in paths:
            target = destination / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(Path(tmp) / name, target)
            for directory in target.parents:
                if directory == destination:
                    break
                (directory / "__init__.py").touch()
        shutil.copyfile(Path(tmp) / "LICENSE", destination / (repo.split("/")[1] + ".LICENSE"))


def install():
    site = Path(sysconfig.get_path("purelib"))
    dest = site / "v2d_point2pose_runtime"
    checkout(
        dest,
        "tzuyuan/point-to-pose",
        POINT2POSE,
        [
            "point2pose/core/base_tracker.py",
            "point2pose/core/base_register.py",
            "point2pose/core/module_registry.py",
            "point2pose/data_types/query_feature.py",
            "point2pose/modules/tracker/tapir_tracker.py",
            "point2pose/modules/register/pnp_cluster_ransac_register.py",
            "point2pose/utils/camera.py",
            "point2pose/utils/lie.py",
            "point2pose/utils/transform.py",
        ],
    )
    checkout(
        dest,
        "google-deepmind/tapnet",
        TAPNET,
        [
            "tapnet/torch/nets.py",
            "tapnet/torch/utils.py",
            "tapnet/torch/tapir_model.py",
        ],
    )
    # Use TAPNet's identical PyTorch coordinate conversion. Drop the unused JAX
    # visualizer and only request pinned memory on hosts with a CUDA driver.
    path = dest / "point2pose/modules/tracker/tapir_tracker.py"
    code = path.read_text()
    for old, new in [
        ("from tapnet.utils import transforms", "from tapnet.torch import utils as transforms"),
        ("from tapnet.utils import viz_utils", ""),
        (
            "torch.from_numpy(rgb_resize).pin_memory()",
            "torch.from_numpy(rgb_resize)\n        if torch.cuda.is_available():\n            rgb_resize_pinned = rgb_resize_pinned.pin_memory()",
        ),
        (
            "torch.load(checkpoint_path)",
            'torch.load(checkpoint_path, map_location="cpu", weights_only=True)',
        ),
    ]:
        if code.count(old) != 1:
            raise ValueError(f"Unexpected Point2Pose source for {old}")
        code = code.replace(old, new)
    path.write_text(code)
    (site / "v2d_point2pose.pth").write_text(dest.name + "\n")


if __name__ == "__main__":
    install()
