"""Convert selected NVlabs/SimFoundry stage 11/12 rigid props to fixed Vega colliders."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def _rigid(value, label: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(matrix[:3, :3]) < 0
    ):
        raise ValueError(f"expected rigid {label} transform")
    return matrix


def _vector(value, length: int = 3) -> np.ndarray:
    vec = np.asarray(value.split() if isinstance(value, str) else value, dtype=float)
    if vec.shape != (length,) or not np.isfinite(vec).all():
        raise ValueError(f"expected {length} finite numbers, got {value!r}")
    return vec


def _canonical_camera(scene: Path, frame: int | None) -> tuple[np.ndarray, int]:
    selection = scene / "s3_ground/frame_selection.json"
    if selection.is_file():
        idx = int(json.loads(selection.read_text())["selected_idx"])
        if idx < 0:
            raise ValueError("negative SimFoundry frame index")
        camera = scene / f"s4_frame/image_{idx}_cam2world.npy"
    else:
        cameras = list((scene / "s4_frame").glob("image_*_cam2world.npy"))
        if len(cameras) != 1:
            raise ValueError("expected frame_selection.json or exactly one stage 4 camera")
        camera = cameras[0]
        idx = int(camera.name.split("_")[1])
    if frame is None:
        # Stage 3 indexes the sorted depth input, NOT the original video.
        dirs = list((scene / "s1_video").glob("frames_subsampled_*"))
        frames = sorted(dirs[0].glob("*.png")) if len(dirs) == 1 else []
        match = re.fullmatch(r"frame_(\d+)\.png", frames[idx].name) if 0 <= idx < len(frames) else None
        if not match:
            raise ValueError("cannot map canonical frame, pass --source-frame (zero-based)")
        frame = int(match[1]) - 1
        if frame < 0:
            raise ValueError("expected one-based SimFoundry video names, pass --source-frame")
    return _rigid(np.load(camera, allow_pickle=False), "SimFoundry camera"), frame


def _load_placement_file(placement: Path) -> tuple[np.ndarray, float]:
    path = Path(placement).expanduser().resolve()
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        place = _rigid(payload["T_place"], "Vega placement")
        robot_scale = float(payload.get("scene_scale", 1.0))
        return place, robot_scale
    with np.load(path, allow_pickle=False) as qa:
        place = _rigid(qa["T_place"], "Vega placement")
        robot_scale = float(qa["scene_scale"].item())
        return place, robot_scale


def _registration(scene, result, placement, frame, scale):
    scene = Path(scene).expanduser()
    result = Path(result).expanduser()
    placement = Path(placement).expanduser()
    automatic = frame is None
    sf, frame = _canonical_camera(scene, frame)
    with np.load(result, allow_pickle=False) as data:
        valid = data["camera_is_valid"]
        if automatic:
            frames = scene / "s1_video/frames_all"
            if frames.is_dir() and sum(1 for _ in frames.glob("frame_*.png")) != len(valid):
                raise ValueError("video frame counts disagree, verify correspondence and pass --source-frame")
        if not 0 <= frame < len(valid) or not valid[frame]:
            raise ValueError(f"invalid Human2Sim camera at frame {frame}")
        bundle = _rigid(data["camera_to_world_transform"][frame], "bundle camera")
        if "gravity_alignment_applied" in data and not bool(
            np.asarray(data["gravity_alignment_applied"]).item()
        ):
            raise ValueError("expected the gravity-aligned reconstruction")
    place, robot_scale = _load_placement_file(placement)
    if not (np.isfinite([robot_scale, scale]).all() and min(scale, robot_scale) > 0):
        raise ValueError("scene scales must be finite and positive")
    # Column vectors. Scale around the shared camera, then scale the entire
    # metric bundle before applying the same reduced-world placement as Vega.
    world = place @ np.diag([robot_scale] * 3 + [1]) @ bundle
    world = world @ np.diag([scale] * 3 + [1]) @ np.linalg.inv(sf)
    normal = world[:3, 2] / np.linalg.norm(world[:3, 2])
    if normal[2] < np.cos(np.deg2rad(15)):
        raise ValueError("support tilted over 15 degrees, check frame mapping and camera convention")
    return world, frame, np.r_[normal, -normal @ world[:3, 3]]


def _inside(root, path):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"asset escapes SimFoundry model directory: {path}")
    return resolved


def _box(size):
    if np.any(size <= 0):
        raise ValueError("box sizes must be positive")
    return np.array(list(product((-0.5, 0.5), repeat=3))) * size


def _parts(scene: Path, info: dict):
    category, model = info["category"], info["model"]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (category, model)):
        raise ValueError("invalid SimFoundry category/model name")
    root = _inside(scene, scene / "s11_sim/objects" / category / model)
    urdf = _inside(root, root / "urdf" / f"{model}.urdf")
    robot = ET.parse(urdf).getroot()
    if info.get("is_articulated") or len(robot.findall("link")) != 1 or robot.find("joint") is not None:
        raise ValueError(f"{info['name']}: only single-link rigid props are supported")
    collisions = robot.findall("./link/collision")
    if not collisions:
        raise ValueError(f"no collisions in {urdf}")
    for col in collisions:
        mesh, box = col.find("geometry/mesh"), col.find("geometry/box")
        if mesh is not None:
            path = _inside(root, urdf.parent / mesh.attrib["filename"])
            if path.suffix.lower() != ".obj":
                raise ValueError(f"expected a SimFoundry collision OBJ: {path}")
            # Upstream writes one convex piece per OBJ with a per-axis URDF scale.
            # Only read positions. Never resolve materials or visual assets.
            with path.open() as stream:
                vertices = np.array(
                    [_vector(row[1:4]) for line in stream if (row := line.split()) and row[0] == "v"]
                )
            scale = _vector(mesh.get("scale", "1 1 1"))
            if len(vertices) < 4 or np.any(scale <= 0):
                raise ValueError(f"invalid collision vertices or scale in {path}")
            vertices *= scale
        elif box is not None:
            vertices = _box(_vector(box.attrib["size"]))
        else:
            raise ValueError(f"unsupported collision geometry in {urdf}")
        origin = col.find("origin")
        if origin is not None:
            rotation = Rotation.from_euler("xyz", _vector(origin.get("rpy", "0 0 0")))
            vertices = rotation.apply(vertices) + _vector(origin.get("xyz", "0 0 0"))
        yield vertices


def _convex_piece(vertices):
    """Triangulate this piece only. Orient the faces outwards for Newton."""
    if not np.isfinite(vertices).all():
        raise ValueError("non-finite collision coordinates")
    try:
        hull = ConvexHull(vertices)
    except QhullError as exc:
        raise ValueError("degenerate SimFoundry collision piece") from exc
    faces = hull.simplices.copy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    return vertices.astype(np.float32), faces.astype(np.int32)


def inventory(scene: Path) -> dict:
    scene = Path(scene).expanduser()
    entries = json.loads((scene / "s11_sim/scene_objects_info.json").read_text())
    named = {item["name"]: item for item in entries.values()}
    if not named or len(named) != len(entries):
        raise ValueError("empty or duplicate SimFoundry object names")
    return named


def compile_scene(
    *,
    scene: Path,
    result: Path,
    placement: Path,
    output: Path,
    fixed: list[str],
    frame=None,
    scale=1.0,
    table_bounds=None,
):
    scene = Path(scene).expanduser()
    result = Path(result).expanduser()
    placement = Path(placement).expanduser()
    output = Path(output).expanduser()
    objects = inventory(scene)
    if not fixed or not set(fixed) <= objects.keys() or len(fixed) != len(set(fixed)):
        raise ValueError(f"select unique --fixed object names from {sorted(objects)}")
    poses = json.loads((scene / "s12_physics/pb_scene_poses.json").read_text())
    world, frame, plane = _registration(scene, result, placement, frame, scale)
    parts = []
    arrays = {}

    def add(name, vertices, mu):
        i = len(parts)
        transformed = vertices @ world[:3, :3].T + world[:3, 3]
        arrays[f"v{i}"], arrays[f"f{i}"] = _convex_piece(transformed)
        parts.append({"name": name, "friction": mu})

    if table_bounds is not None:
        x0, y0, x1, y1 = _vector(table_bounds, 4)
        table = _box(np.array([x1 - x0, y1 - y0, 0.03]))
        add("support", table + [(x0 + x1) / 2, (y0 + y1) / 2, -0.015], None)
    for name in fixed:
        info = objects[name]
        if name not in poses:
            raise ValueError(f"missing settled pose for {name}")
        pos, xyzw = poses[name]
        rotation = Rotation.from_quat(_vector(xyzw, 4))
        mu = float(info["friction"])
        if not np.isfinite(mu) or mu < 0:
            raise ValueError(f"invalid friction for {name}")
        for vertices in _parts(scene, info):
            add(name, rotation.apply(vertices) + _vector(pos), mu)

    meta = {
        "version": 1,
        "frame": frame,
        "fixed": fixed,
        "parts": parts,
        "plane": plane.tolist() if table_bounds is None else None,
        "simfoundry_to_vega": world.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(meta, allow_nan=False), **arrays)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return meta


def print_inventory(scene: Path):
    for name, obj in inventory(scene.expanduser()).items():
        print(f"{name}: {obj['category']} ({obj['model']})")
    print("Select background props with --fixed. Omit the moving target and hands.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-frame", type=int, dest="frame")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--table-bounds", type=float, nargs=4)
    parser.add_argument("--fixed", nargs="+")
    args = parser.parse_args()
    if not args.fixed:
        print_inventory(args.scene)
    else:
        if not (args.result and args.placement and args.output):
            parser.error("compilation requires --result, --placement and --output")
        print(json.dumps(compile_scene(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
