"""Validate and report a reconstruction bundle before retargeting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .config import RECONSTRUCTION_BUNDLE_FILES, validate_input_path


def inspect_bundle(bundle: Path) -> tuple[Path, ...]:
    """Return the validated required files in ``bundle``."""
    validated = validate_input_path("reconstruction_bundle", bundle)
    return tuple(validated / relative for relative in RECONSTRUCTION_BUNDLE_FILES)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate a bundle and print its release-relevant artifacts."""
    args = build_parser().parse_args(argv)
    bundle = args.bundle.expanduser().resolve()
    files = inspect_bundle(bundle)
    print(f"Reconstruction bundle OK: {bundle}")
    for path in files:
        print(
            f"  {path.relative_to(bundle).as_posix()}: {path.stat().st_size} bytes"
        )
    for rel in (
        "contacts.npz",
        "scene_mesh.ply",
        "scene_mesh.obj",
        "scene_gaussians.ply",
        "scene_collision_mesh.obj",
    ):
        optional = bundle / rel
        if optional.is_file():
            print(f"  {rel}: {optional.stat().st_size} bytes")
    manifest = json.loads((bundle / "manifest.json").read_text())
    sources = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    tracking = sources.get("object_tracking") if isinstance(sources.get("object_tracking"), dict) else {}
    if tracking.get("backend") == "point2pose":
        counts = tracking.get("counts") if isinstance(tracking.get("counts"), dict) else {}
        measured = counts.get("visual", 0) + counts.get("reacquired", 0)
        mesh_scale = tracking.get("mesh_scale")
        scale_str = f"{float(mesh_scale):.5f}" if isinstance(mesh_scale, (int, float)) else "unknown"
        print(
            f"Point2Pose mesh scale {scale_str}, "
            f"{measured} measured frames ({counts.get('reacquired', 0)} reacquired), "
            f"{counts.get('hand', 0)} hand-assisted, {counts.get('hold', 0)} held, "
            f"{counts.get('missing', 0)} missing"
        )
    if (bundle / "contacts.npz").is_file():
        info = manifest.get("egomatrix") if isinstance(manifest.get("egomatrix"), dict) else {}
        if info:
            depth_scale = info.get("depth_scale")
            depth_str = f"{float(depth_scale):.5f}" if isinstance(depth_scale, (int, float)) else "unknown"
            contact_source = info.get("contact_source", "unknown")
            print(f"EgoMatrix scale {depth_str}, contact source {contact_source}")
            for side in ("left", "right"):
                if f"{side}_contact_frames" in info:
                    print(
                        f"  {side} has {info.get(side + '_contact_frames', 0)} contact frames, "
                        f"{info.get(side + '_target_frames', 0)} with stable targets"
                    )
    print(f"Three.js scene: {(bundle / 'threejs_scene/index.html')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
