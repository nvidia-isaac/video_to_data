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
    files = inspect_bundle(args.bundle)
    print(f"Reconstruction bundle OK: {args.bundle.resolve()}")
    for path in files:
        print(
            f"  {path.relative_to(args.bundle.resolve()).as_posix()}: {path.stat().st_size} bytes"
        )
    for rel in (
        "contacts.npz",
        "scene_mesh.ply",
        "scene_mesh.obj",
        "scene_gaussians.ply",
        "scene_collision_mesh.obj",
    ):
        optional = args.bundle.resolve() / rel
        if optional.is_file():
            print(f"  {rel}: {optional.stat().st_size} bytes")
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    tracking = manifest.get("sources", {}).get("object_tracking", {})
    if tracking.get("backend") == "point2pose":
        counts = tracking["counts"]
        measured = counts.get("visual", 0) + counts.get("reacquired", 0)
        print(
            f"Point2Pose mesh scale {tracking['mesh_scale']:.5f}, "
            f"{measured} measured frames ({counts.get('reacquired', 0)} reacquired), "
            f"{counts.get('hand', 0)} hand-assisted, {counts.get('hold', 0)} held, "
            f"{counts.get('missing', 0)} missing"
        )
    if (args.bundle / "contacts.npz").is_file():
        info = manifest.get("egomatrix", {})
        if info:
            print(f"EgoMatrix scale {info['depth_scale']:.5f}, contact source {info['contact_source']}")
            for side in ("left", "right"):
                if f"{side}_contact_frames" in info:
                    print(
                        f"  {side} has {info[side + '_contact_frames']} contact frames, "
                        f"{info[side + '_target_frames']} with stable targets"
                    )
    print(f"Three.js scene: {(args.bundle.resolve() / 'threejs_scene/index.html')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
