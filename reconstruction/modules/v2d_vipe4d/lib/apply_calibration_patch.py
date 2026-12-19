# SPDX-License-Identifier: Apache-2.0
"""Add a per-instance calibration hook where ViPE4D replaces stream intrinsics."""
import sys
from pathlib import Path


def patch_pipeline(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if "v2d_prepare_prior" in text:
        return False
    anchor = "        slam_intrinsics = prior.shared_intrinsics()"
    if text.count(anchor) != 1 or "slam_intrinsics[2:] += 0.5" not in text:
        raise RuntimeError(f"Unsupported ViPE4D intrinsics convention in {path}")
    text = text.replace(anchor, """        prepare = getattr(self, "v2d_prepare_prior", None)
        slam_intrinsics = prepare(prior) if prepare is not None else prior.shared_intrinsics()""")
    # Loader can check this without inspecting or changing shared module state at runtime.
    cls = "class ViPE4DPipeline(Pipeline):"
    if text.count(cls) != 1:
        raise RuntimeError(f"Unsupported ViPE4D pipeline in {path}")
    text = text.replace(cls, cls + "\n    v2d_prepare_prior = None\n")
    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")
    return True


if __name__ == "__main__":
    patch_pipeline(Path(sys.argv[1]) / "vipe" / "pipeline" / "vipe4d.py")
