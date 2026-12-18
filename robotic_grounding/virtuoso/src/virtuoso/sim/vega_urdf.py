# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Self-contained Vega Sharpa 58-DoF URDF loader and collision filter for Newton/MuJoCo-Warp."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import newton
import numpy as np

_ROBOTIC_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_VEGA_URDF_CANDIDATES = (
    _ROBOTIC_ROOT / "flash_chord" / "src" / "flash_chord" / "assets" / "urdfs" / "vega_sharpa" / "v2" / "vega_sharpa_58dof.urdf",
    _ROBOTIC_ROOT / "source" / "robotic_grounding" / "robotic_grounding" / "assets" / "urdfs" / "vega_sharpa" / "vega_sharpa_reduced_fixed.urdf",
)

_DIGITS = ("thumb", "index", "middle", "ring", "pinky")
_PALM_MOUNT_JOINTS = ("L_hand_mount", "R_hand_mount")

# Calibrated mechanical self-collision exclusions for SharpaWave hands.
_SHARPA_EXCLUDED_CONTACTS: tuple[tuple[str, str], ...] = (
    ("hand_C_MC", "thumb_MC"),
    ("thumb_MC", "thumb_PP"),
    ("hand_C_MC", "index_PP"),
    ("hand_C_MC", "middle_PP"),
    ("hand_C_MC", "ring_PP"),
    ("hand_C_MC", "pinky_MC"),
    ("pinky_MC", "pinky_PP"),
    ("hand_C_MC", "thumb_PP"),
    ("hand_C_MC", "pinky_PP"),
    ("index_DP", "index_MCP_VL"),
    ("index_DP", "index_PP"),
    ("index_DP", "middle_MCP_VL"),
    ("index_DP", "pinky_MC"),
    ("index_DP", "pinky_MCP_VL"),
    ("index_DP", "ring_MCP_VL"),
    ("index_MCP_VL", "index_MP"),
    ("index_MCP_VL", "middle_DP"),
    ("index_MCP_VL", "middle_MP"),
    ("index_MCP_VL", "pinky_DP"),
    ("index_MCP_VL", "pinky_MC"),
    ("index_MCP_VL", "pinky_MCP_VL"),
    ("index_MCP_VL", "pinky_MP"),
    ("index_MCP_VL", "pinky_PP"),
    ("index_MCP_VL", "ring_DP"),
    ("index_MCP_VL", "ring_MCP_VL"),
    ("index_MCP_VL", "ring_MP"),
    ("index_MCP_VL", "ring_PP"),
    ("index_MCP_VL", "thumb_MC"),
    ("index_MP", "middle_MCP_VL"),
    ("index_MP", "pinky_MC"),
    ("index_MP", "pinky_MCP_VL"),
    ("index_MP", "ring_MCP_VL"),
    ("index_PP", "pinky_MC"),
    ("index_PP", "pinky_MCP_VL"),
    ("index_PP", "ring_MCP_VL"),
    ("middle_DP", "middle_MCP_VL"),
    ("middle_DP", "middle_PP"),
    ("middle_DP", "pinky_MC"),
    ("middle_DP", "pinky_MCP_VL"),
    ("middle_DP", "ring_MCP_VL"),
    ("middle_MCP_VL", "middle_MP"),
    ("middle_MCP_VL", "pinky_DP"),
    ("middle_MCP_VL", "pinky_MC"),
    ("middle_MCP_VL", "pinky_MCP_VL"),
    ("middle_MCP_VL", "pinky_MP"),
    ("middle_MCP_VL", "pinky_PP"),
    ("middle_MCP_VL", "ring_DP"),
    ("middle_MCP_VL", "ring_MP"),
    ("middle_MCP_VL", "thumb_MC"),
    ("middle_MP", "pinky_MC"),
    ("middle_MP", "pinky_MCP_VL"),
    ("middle_MP", "ring_MCP_VL"),
    ("middle_PP", "pinky_MC"),
    ("middle_PP", "pinky_MCP_VL"),
    ("pinky_DP", "pinky_MCP_VL"),
    ("pinky_DP", "pinky_PP"),
    ("pinky_DP", "ring_MCP_VL"),
    ("pinky_MC", "pinky_MP"),
    ("pinky_MC", "ring_MP"),
    ("pinky_MC", "thumb_MC"),
    ("pinky_MCP_VL", "pinky_MP"),
    ("pinky_MCP_VL", "ring_DP"),
    ("pinky_MCP_VL", "ring_MP"),
    ("pinky_MCP_VL", "thumb_MC"),
    ("pinky_MP", "ring_MCP_VL"),
    ("ring_DP", "ring_MCP_VL"),
    ("ring_DP", "ring_PP"),
    ("ring_MCP_VL", "ring_MP"),
    ("ring_MCP_VL", "thumb_MC"),
    ("thumb_DP", "thumb_MC"),
)

_ARM_PARAMS = (
    (48.68459466964289, 41.15447085114586, 0.55100, 100.0),
    (27.43237011630257, 23.159532675972144, 0.55100, 100.0),
    (29.62593291473207, 24.986205930444992, 0.19072, 80.0),
    (23.134317278891867, 19.532232049454098, 0.19072, 80.0),
    (2.5463846202007985, 2.148072759799482, 0.07232, 25.0),
    (4.227251607475805, 3.5765041461700604, 0.07232, 25.0),
    (3.4862647411242134, 2.9439891209118327, 0.07232, 25.0),
)

_FINGER_DEFAULTS = {
    "kp": 1.74533,
    "kd": 0.01745,
    "armature": 0.0006,
    "effort_limit": 0.638,
    "velocity_limit": 11.62,
    "friction": 0.01276,
}

_FINGER_OVERRIDES = (
    (r"_CMC_(?:FE|AA)$", {"armature": 0.0032, "effort_limit": 3.3, "friction": 0.132}),
    (r"_pinky_CMC$", {"armature": 0.00012, "effort_limit": 0.5285, "friction": 0.012}),
    (r"_MCP_(?:FE|AA)$", {"armature": 0.00265, "effort_limit": 1.864, "friction": 0.07456}),
    (r"_(?:thumb_)?IP$", {"armature": 0.0006, "effort_limit": 0.638, "friction": 0.01276}),
    (r"_PIP$", {"armature": 0.0006, "effort_limit": 0.638, "friction": 0.01276}),
    (r"_DIP$", {"armature": 0.00042, "effort_limit": 0.18937, "friction": 0.00378738}),
)


@dataclass(frozen=True)
class BodyFrameBinding:
    """One semantic frame resolved to a surviving body plus local position offset."""

    name: str
    body_id: int
    local_pos: np.ndarray  # [3] float32


@dataclass(frozen=True)
class VegaRobotLayout:
    """Resolved Newton indices for Vega Sharpa ordered strictly by contract joint names."""

    joint_names: tuple[str, ...]
    q_ids: tuple[int, ...]
    dof_ids: tuple[int, ...]
    arm_indices: tuple[int, ...]  # indices into joint_names
    finger_indices: tuple[int, ...]
    lower_limits: np.ndarray  # [J]
    upper_limits: np.ndarray  # [J]
    kp: np.ndarray  # [J]
    kd: np.ndarray  # [J]
    effort_limit: np.ndarray  # [J]
    fingertips: tuple[BodyFrameBinding, ...]  # 10 tips: right (5) then left (5)
    palms: tuple[BodyFrameBinding, ...]  # 2 palms: right then left


def resolve_vega_urdf(urdf_path: Path | None = None) -> Path:
    if urdf_path is not None:
        resolved = Path(urdf_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Vega URDF not found: {resolved}")
        return resolved
    env_urdf = os.environ.get("VIRTUOSO_VEGA_URDF")
    if env_urdf:
        resolved = Path(env_urdf).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"VIRTUOSO_VEGA_URDF does not exist: {resolved}")
        return resolved
    for candidate in _DEFAULT_VEGA_URDF_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "unable to locate vega_sharpa_58dof.urdf; set VIRTUOSO_VEGA_URDF or pass urdf_path"
    )


def _terminal(label: str) -> str:
    return str(label).rsplit("/", 1)[-1]


def _clean_link_name(label: str) -> str:
    name = _terminal(label)
    for prefix in ("left_", "right_", "L_", "R_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _side_of(label: str) -> str | None:
    name = _terminal(label)
    if name.startswith(("left_", "L_")):
        return "left"
    if name.startswith(("right_", "R_")):
        return "right"
    return None


def _incoming_joints(builder: newton.ModelBuilder) -> dict[int, tuple[int, int]]:
    incoming: dict[int, tuple[int, int]] = {}
    for j, (parent, child) in enumerate(zip(builder.joint_parent, builder.joint_child, strict=True)):
        if child >= 0:
            incoming[int(child)] = (int(parent), int(builder.joint_type[j]))
    return incoming


def _fold_fixed_body(body_id: int, incoming: dict[int, tuple[int, int]], protected: frozenset[int]) -> int:
    cur = body_id
    while cur >= 0 and cur not in protected:
        entry = incoming.get(cur)
        if entry is None:
            break
        parent, jtype = entry
        if jtype != int(newton.JointType.FIXED) or parent < 0:
            break
        cur = parent
    return cur


def _capture_body_ids(builder: newton.ModelBuilder, names: tuple[str, ...]) -> dict[str, int]:
    by_name: dict[str, int] = {}
    for bid, label in enumerate(builder.body_label):
        term = _terminal(label)
        if term in names:
            by_name[term] = bid
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"Vega URDF missing expected semantic frames: {missing}")
    return by_name


_SHARPA_OBJECT_CONTACT_LINKS: frozenset[str] = frozenset(
    {
        "hand_C_MC",
        "thumb_MC",
        "thumb_PP",
        "thumb_DP",
        "index_PP",
        "index_MP",
        "index_DP",
        "middle_PP",
        "middle_MP",
        "middle_DP",
        "ring_PP",
        "ring_MP",
        "ring_DP",
        "pinky_MC",
        "pinky_PP",
        "pinky_MP",
        "pinky_DP",
    }
)


def _filter_sharpa_self_collisions(
    builder: newton.ModelBuilder,
    palm_body_ids: dict[str, int],
    *,
    contact_only: bool = True,
) -> None:
    incoming = _incoming_joints(builder)
    protected = frozenset(palm_body_ids.values())
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)

    # 1. Logical adjacent body shapes
    body_shapes: dict[int, list[int]] = defaultdict(list)
    for shape, body in enumerate(builder.shape_body):
        if body < 0 or not (int(builder.shape_flags[shape]) & collide):
            continue
        owner = _fold_fixed_body(int(body), incoming, protected)
        if owner >= 0:
            body_shapes[owner].append(shape)

    pairs: set[tuple[int, int]] = set()
    for parent, child in zip(builder.joint_parent, builder.joint_child, strict=True):
        lp = _fold_fixed_body(int(parent), incoming, protected)
        lc = _fold_fixed_body(int(child), incoming, protected)
        if lp < 0 or lp == lc:
            continue
        for sa in body_shapes.get(lp, ()):
            for sb in body_shapes.get(lc, ()):
                pairs.add((min(sa, sb), max(sa, sb)))

    # 2. Curated Sharpa mechanical exclusions per hand + contact_only shape mask
    children: dict[int, list[int]] = defaultdict(list)
    for parent, child in zip(builder.joint_parent, builder.joint_child, strict=True):
        if child >= 0:
            children[int(parent)].append(int(child))

    contact_shapes: set[int] = set()
    for side, palm_id in palm_body_ids.items():
        stack = [palm_id]
        desc: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in desc:
                continue
            desc.add(cur)
            stack.extend(children.get(cur, ()))

        by_clean: dict[str, list[int]] = defaultdict(list)
        for shape, body in enumerate(builder.shape_body):
            if int(body) not in desc:
                continue
            owner = _fold_fixed_body(int(body), incoming, protected)
            if owner in desc:
                clean = _clean_link_name(builder.body_label[owner])
                by_clean[clean].append(shape)
                if clean in _SHARPA_OBJECT_CONTACT_LINKS:
                    contact_shapes.add(shape)

        for link_a, link_b in _SHARPA_EXCLUDED_CONTACTS:
            for sa in by_clean.get(link_a, ()):
                for sb in by_clean.get(link_b, ()):
                    if sa != sb:
                        pairs.add((min(sa, sb), max(sa, sb)))

    existing = {tuple(sorted(pair)) for pair in builder.shape_collision_filter_pairs}
    for pair in sorted(pairs):
        if pair not in existing:
            builder.add_shape_collision_filter_pair(*pair)
            existing.add(pair)

    if contact_only:
        for shape in range(len(builder.shape_body)):
            if shape not in contact_shapes and (int(builder.shape_flags[shape]) & collide):
                builder.shape_flags[shape] &= ~collide


def _resolve_joint_spec(label: str, arm_feedback_scale: float) -> dict[str, float | None]:
    term = _terminal(label)
    m = re.search(r"(?:^|/)(?:L|R)_arm_j([1-7])$", term)
    if m is not None:
        kp, kd, armature, effort = _ARM_PARAMS[int(m.group(1)) - 1]
        return {
            "kp": arm_feedback_scale * kp,
            "kd": arm_feedback_scale * kd,
            "armature": armature,
            "effort_limit": effort,
            "velocity_limit": 2.4,
            "friction": None,
        }
    spec: dict[str, float | None] = dict(_FINGER_DEFAULTS)
    for pattern, override in _FINGER_OVERRIDES:
        if re.search(pattern, term):
            spec.update(override)
    return spec


def _resolve_collapsed_frame(
    name: str,
    orig_body_id: int,
    collapse_result: dict,
) -> BodyFrameBinding:
    body_remap = collapse_result.get("body_remap", {})
    if orig_body_id in body_remap:
        new_body_id = int(body_remap[orig_body_id])
        xform = collapse_result.get("body_transforms", {}).get(orig_body_id)
        if xform is not None:
            pos = np.asarray([float(xform[0]), float(xform[1]), float(xform[2])], dtype=np.float32)
        else:
            pos = np.zeros(3, dtype=np.float32)
        return BodyFrameBinding(name=name, body_id=new_body_id, local_pos=pos)

    # Newton 1.2 returns merged body mapping under `merged_bodies` or `body_parent_map` depending on version.
    if isinstance(collapse_result, dict):
        for key in ("merged_body_remap", "body_map"):
            if key in collapse_result and orig_body_id in collapse_result[key]:
                entry = collapse_result[key][orig_body_id]
                if isinstance(entry, tuple) and len(entry) == 2:
                    new_id, xform = entry
                    pos = np.asarray([float(xform[0]), float(xform[1]), float(xform[2])], dtype=np.float32)
                    return BodyFrameBinding(name=name, body_id=int(new_id), local_pos=pos)
    return BodyFrameBinding(name=name, body_id=orig_body_id, local_pos=np.zeros(3, dtype=np.float32))


def build_vega_in_builder(
    builder: newton.ModelBuilder,
    joint_names: tuple[str, ...],
    *,
    urdf_path: Path | None = None,
    arm_feedback_scale: float = 20.0,
    gravity_compensation: bool = True,
) -> VegaRobotLayout:
    """Import Vega Sharpa URDF into a fresh single-world ``newton.ModelBuilder``."""
    resolved_urdf = resolve_vega_urdf(urdf_path)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.default_shape_cfg.ke = 1.0e3
    builder.default_shape_cfg.kd = 1.0e2
    builder.default_shape_cfg.margin = 0.0
    builder.default_shape_cfg.gap = 0.0

    builder.add_urdf(
        source=str(resolved_urdf),
        floating=False,
        collapse_fixed_joints=False,
        enable_self_collisions=True,
        ignore_inertial_definitions=False,
        force_position_velocity_actuation=True,
    )

    tip_names = tuple(
        f"{side}_{digit}_fingertip" for side in ("right", "left") for digit in _DIGITS
    )
    palm_names = ("right_hand_C_MC", "left_hand_C_MC")
    semantic_ids = _capture_body_ids(builder, tip_names + palm_names)
    palm_body_ids = {
        "right": semantic_ids["right_hand_C_MC"],
        "left": semantic_ids["left_hand_C_MC"],
    }
    _filter_sharpa_self_collisions(builder, palm_body_ids)

    # Keep palm mount fixed joints so palms survive fixed-joint collapse intact.
    joints_to_keep = [
        label for label in builder.joint_label if _terminal(label) in _PALM_MOUNT_JOINTS
    ]
    collapse_result = builder.collapse_fixed_joints(joints_to_keep=joints_to_keep or None)

    # Resolve fingertips & palms across Newton's fixed-joint collapse.
    body_remap = collapse_result["body_remap"]
    merged_parent = collapse_result["body_merged_parent"]
    merged_transform = collapse_result["body_merged_transform"]

    def _bind_frame(name: str) -> BodyFrameBinding:
        orig = semantic_ids[name]
        if orig in body_remap:
            return BodyFrameBinding(
                name=name,
                body_id=int(body_remap[orig]),
                local_pos=np.zeros(3, dtype=np.float32),
            )
        if orig not in merged_parent or orig not in merged_transform:
            raise ValueError(f"semantic body {name!r} ({orig}) was neither retained nor merged")
        anchor = merged_parent[orig]
        if anchor == -1 or anchor not in body_remap:
            raise ValueError(f"semantic body {name!r} ({orig}) has unresolved anchor {anchor}")
        xform = merged_transform[orig]
        pos = np.asarray([float(v) for v in xform.p], dtype=np.float32)
        return BodyFrameBinding(name=name, body_id=int(body_remap[anchor]), local_pos=pos)

    fingertips = tuple(_bind_frame(name) for name in tip_names)
    palms = tuple(_bind_frame(name) for name in palm_names)

    # Apply calibrated actuator parameters and build name -> (q_id, dof_id) map.
    joint_map: dict[str, tuple[int, int, float, float, float, float, float]] = {}
    for j, label in enumerate(builder.joint_label):
        if builder.joint_type[j] == newton.JointType.FIXED:
            continue
        term = _terminal(label)
        spec = _resolve_joint_spec(label, arm_feedback_scale)
        q_id = int(builder.joint_q_start[j])
        dof_id = int(builder.joint_qd_start[j])
        builder.joint_target_ke[dof_id] = float(spec["kp"])
        builder.joint_target_kd[dof_id] = float(spec["kd"])
        builder.joint_target_mode[dof_id] = int(newton.JointTargetMode.POSITION_VELOCITY)
        builder.joint_target_pos[dof_id] = 0.0
        builder.joint_armature[dof_id] = float(spec["armature"])
        builder.joint_effort_limit[dof_id] = float(spec["effort_limit"])
        if spec["velocity_limit"] is not None:
            builder.joint_velocity_limit[dof_id] = float(spec["velocity_limit"])
        if spec["friction"] is not None:
            builder.joint_friction[dof_id] = float(spec["friction"])
        builder.joint_q[q_id] = 0.0
        lower = float(builder.joint_limit_lower[dof_id])
        upper = float(builder.joint_limit_upper[dof_id])
        joint_map[term] = (
            q_id,
            dof_id,
            lower,
            upper,
            float(spec["kp"]),
            float(spec["kd"]),
            float(spec["effort_limit"]),
        )

    if gravity_compensation:
        actgravcomp = builder.custom_attributes["mujoco:jnt_actgravcomp"].values
        for dof in range(builder.joint_dof_count):
            actgravcomp[dof] = True
        body_gravcomp = builder.custom_attributes["mujoco:gravcomp"].values
        for b in range(len(builder.body_label)):
            body_gravcomp[b] = 1.0

    missing = [name for name in joint_names if name not in joint_map]
    if missing:
        raise ValueError(f"Vega URDF missing requested contract joints: {missing[:8]}")

    q_ids = tuple(joint_map[name][0] for name in joint_names)
    dof_ids = tuple(joint_map[name][1] for name in joint_names)
    lower = np.asarray([joint_map[name][2] for name in joint_names], dtype=np.float32)
    upper = np.asarray([joint_map[name][3] for name in joint_names], dtype=np.float32)
    kp = np.asarray([joint_map[name][4] for name in joint_names], dtype=np.float32)
    kd = np.asarray([joint_map[name][5] for name in joint_names], dtype=np.float32)
    effort = np.asarray([joint_map[name][6] for name in joint_names], dtype=np.float32)
    arm_indices = tuple(i for i, name in enumerate(joint_names) if "_arm_j" in name)
    finger_indices = tuple(i for i, name in enumerate(joint_names) if "_arm_j" not in name)

    return VegaRobotLayout(
        joint_names=joint_names,
        q_ids=q_ids,
        dof_ids=dof_ids,
        arm_indices=arm_indices,
        finger_indices=finger_indices,
        lower_limits=lower,
        upper_limits=upper,
        kp=kp,
        kd=kd,
        effort_limit=effort,
        fingertips=fingertips,
        palms=palms,
    )
