# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EMR (Efficient and High-Fidelity Motion Retargeting) backend for robotic_grounding.

Replaces the legacy Pink + Pinocchio per-frame IK stack with Beat-in-our-hearts/EMR
(frax CPU float64 kinematics + ElastiQP SQP/DiffIK) for:

- **Sharpa Wave dexterous hands** (MANO 21 keypoints + optional object meshes):
  - Object-aware sequence retargeting via EMR ``InteractionMeshRetargeter``
    (Delaunay interaction mesh + convex-part hand-object collision avoidance +
    self-collision + bimanual hand separation).
  - Object-free / single-frame retargeting via EMR ``DexterousTeleopRetargeter``
    (21-keypoint SQP + thumb affine map + self-collision + bimanual mirroring).
- **Unitree G1 whole-body** (SOMA 77 joints -> 29/43 DoF):
  - Sequence retargeting via EMR ``LocomotionRetargeter("unitree_g1", human_model="soma")``
    (capsule self-collision CBF + foot/body floor constraints + no-slip stance).

Also provides pure-NumPy MJCF and URDF forward-kinematics evaluators so the
downstream Parquet contracts (``ManoSharpaData`` 67-frame poses and ``motion_v1``)
are populated with zero Pinocchio dependency.
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation as R

from robotic_grounding.retarget import (
    ASSETS_DIR,
    G1_URDF_DIR,
    INTERMEDIATE_DATA_DIR,
    MESHES_DIR,
    SHARPA_WAVE_XMLS_DIR,
)
from robotic_grounding.retarget.joint_limits import clamp_position_limits
from robotic_grounding.retarget.params import (
    MANO_JOINTS_ORDER,
    SHARPA_TO_MANO_MAPPING,
    SOMA_JOINTS_ORDER,
)

LOGGER = logging.getLogger(__name__)

EMRMode = Literal["auto", "interaction_mesh", "interaction_mesh_fast", "keypoints"]

_SHARPA_URDF_DIR = ASSETS_DIR / "urdfs" / "sharpawave"
_SHARPA_URDF_MESHES_DIR = ASSETS_DIR / "urdfs" / "meshes"
_G1_XML_DIR = ASSETS_DIR / "xmls" / "g1"

# Cached heavy EMR engines (avoid re-compiling JAX programs across sequences)
_ROBOT_HAND_CACHE: dict[str, Any] = {}
_INTERACTION_MESH_CACHE: dict[tuple[str, bool], Any] = {}
_TELEOP_HAND_CACHE: dict[tuple[str, bool], Any] = {}
_LOCOMOTION_CACHE: dict[tuple[str, str, bool, bool], Any] = {}
_SHARPA_FK_CACHE: dict[str, SharpaMJCFFK] = {}
_URDF_FK_CACHE: dict[tuple[str, bool], URDFFK] = {}


# ---------------------------------------------------------------------------
# Helpers: LFS pointer detection, path staging, JAX/EMR environment bootstrap
# ---------------------------------------------------------------------------


def _is_git_lfs_pointer(path: Path) -> bool:
    """Return True when *path* is an unpulled Git LFS pointer stub."""
    try:
        if not path.is_file() or path.stat().st_size > 1024:
            return False
        head = path.read_bytes()[:64]
        return head.startswith(b"version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def _symlink_or_replace(src: Path, dst: Path) -> None:
    """Create or refresh a symlink from *dst* -> *src*."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        return
    dst.symlink_to(src.resolve())


def _resolve_urdf_mesh_path(urdf: Path, filename: str) -> Path:
    """Resolve a URDF ``<mesh filename="...">`` path (including ``package://`` URIs)."""
    if filename.startswith("package://"):
        rest = filename[len("package://") :]
        # Strip the package prefix (e.g. `right_sharpa_wave/meshes/foo.STL` -> `meshes/foo.STL`)
        rel = rest.split("/", 1)[1] if "/" in rest else rest
        return (urdf.parent / rel).resolve()
    return (urdf.parent / filename).resolve()


def _has_real_sharpa_assets(assets_dir: Path) -> bool:
    """Return True if *assets_dir* contains a usable Sharpa Wave URDF and real STL meshes."""
    urdf = assets_dir / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf"
    if not urdf.is_file() or _is_git_lfs_pointer(urdf):
        return False
    # Check at least one referenced collision/visual mesh is real (not an LFS pointer).
    root = ET.parse(urdf).getroot()
    for mesh_el in root.iter("mesh"):
        fname = mesh_el.attrib.get("filename", "")
        if not fname:
            continue
        mesh_path = _resolve_urdf_mesh_path(urdf, fname)
        if not mesh_path.is_file() or _is_git_lfs_pointer(mesh_path):
            return False
        return True
    return True


def _has_real_g1_assets(assets_dir: Path) -> bool:
    """Return True if *assets_dir* contains a usable Unitree G1 URDF."""
    urdf = assets_dir / "robots" / "unitree_g1" / "g1_29dof_rev_1_0.urdf"
    return urdf.is_file() and not _is_git_lfs_pointer(urdf)


def _stage_local_emr_assets(stage_root: Path) -> Path:
    """Stage EMR-compatible symlinks backed by in-repo robotic_grounding assets."""
    robots_dir = stage_root / "robots"
    # Sharpa Wave: URDF references ../meshes/sharpa_wave/right_cvx/*.STL, so placing
    # robots/sharpa_wave/right_sharpa_wave.urdf beside robots/meshes -> assets/urdfs/meshes
    # resolves every mesh path identically.
    src_sharpa_urdf = _SHARPA_URDF_DIR / "right_sharpa_wave.urdf"
    if src_sharpa_urdf.is_file() and _SHARPA_URDF_MESHES_DIR.is_dir():
        _symlink_or_replace(
            src_sharpa_urdf,
            robots_dir / "sharpa_wave" / "right_sharpa_wave.urdf",
        )
        src_left_urdf = _SHARPA_URDF_DIR / "left_sharpa_wave.urdf"
        if src_left_urdf.is_file():
            _symlink_or_replace(
                src_left_urdf,
                robots_dir / "sharpa_wave" / "left_sharpa_wave.urdf",
            )
        _symlink_or_replace(_SHARPA_URDF_MESHES_DIR, robots_dir / "meshes")

    # Unitree G1: main.urdf matches g1_29dof_rev_1_0.urdf (exact 29 body DoFs).
    src_g1_urdf = G1_URDF_DIR / "main.urdf"
    if src_g1_urdf.is_file():
        _symlink_or_replace(
            src_g1_urdf,
            robots_dir / "unitree_g1" / "g1_29dof_rev_1_0.urdf",
        )
    src_g1_xml = _G1_XML_DIR / "g1_29dof_rev_1_0.xml"
    if src_g1_xml.is_file():
        _symlink_or_replace(
            src_g1_xml,
            robots_dir / "unitree_g1" / "g1_29dof_rev_1_0.xml",
        )
    return stage_root


def ensure_emr_environment(
    robot_group: Literal["sharpa_wave", "unitree_g1", "any"] = "any",
) -> Path:
    """Configure CPU/x64 JAX flags, ``EMR_CACHE_DIR``, and ``EMR_ASSETS_DIR``.

    Respects user-specified ``EMR_ASSETS_DIR`` when valid; otherwise stages
    symlinks from ``robotic_grounding/assets`` into a writable cache directory.
    Synchronizes ``emr.paths`` module globals if ``emr.paths`` was already imported.

    Returns:
        Resolved ``EMR_ASSETS_DIR`` path.
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    xla_flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_cpu_multi_thread_eigen=false" not in xla_flags:
        os.environ["XLA_FLAGS"] = (
            f"{xla_flags} --xla_cpu_multi_thread_eigen=false".strip()
        )

    cache_dir = Path(
        os.environ.get("EMR_CACHE_DIR") or (INTERMEDIATE_DATA_DIR / "emr_cache")
    ).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["EMR_CACHE_DIR"] = str(cache_dir)

    def _ready(root: Path) -> bool:
        if robot_group == "sharpa_wave":
            return _has_real_sharpa_assets(root)
        if robot_group == "unitree_g1":
            return _has_real_g1_assets(root)
        return _has_real_sharpa_assets(root) or _has_real_g1_assets(root)

    chosen_assets: Path | None = None
    env_assets = os.environ.get("EMR_ASSETS_DIR")
    if env_assets:
        cand = Path(env_assets).expanduser().resolve()
        if _ready(cand):
            chosen_assets = cand

    if chosen_assets is None:
        stage_root = (INTERMEDIATE_DATA_DIR / "emr_assets").expanduser().resolve()
        _stage_local_emr_assets(stage_root)
        if _ready(stage_root):
            chosen_assets = stage_root
        elif env_assets:
            chosen_assets = Path(env_assets).expanduser().resolve()
        else:
            chosen_assets = stage_root

    os.environ["EMR_ASSETS_DIR"] = str(chosen_assets)

    # Keep emr.paths module-level constants synchronized if already imported.
    try:
        import emr.paths as emr_paths  # noqa: PLC0415

        emr_paths.ASSETS_DIR = chosen_assets
        emr_paths.CACHE_DIR = cache_dir
        import emr.robots.config as emr_robot_cfg  # noqa: PLC0415

        emr_robot_cfg.ASSETS_DIR = chosen_assets
    except ImportError:
        pass

    if robot_group == "sharpa_wave" and not _has_real_sharpa_assets(chosen_assets):
        raise FileNotFoundError(
            "EMR Sharpa Wave assets are missing or still Git LFS pointer stubs at "
            f"{chosen_assets}. Either run `git lfs pull` in the repository or set "
            "EMR_ASSETS_DIR to a directory populated via EMR's "
            "`scripts/setup/fetch_assets.py --groups sharpa_wave`."
        )
    if robot_group == "unitree_g1" and not _has_real_g1_assets(chosen_assets):
        raise FileNotFoundError(
            "EMR Unitree G1 assets are missing or still Git LFS pointer stubs at "
            f"{chosen_assets}. Either run `git lfs pull` in the repository or set "
            "EMR_ASSETS_DIR to a directory populated via EMR's "
            "`scripts/setup/fetch_assets.py --groups unitree_ros`."
        )

    return chosen_assets


def _import_emr() -> None:
    """Ensure ``emr`` is importable and raise an actionable error if not."""
    try:
        import emr  # noqa: F401, PLC0415
    except ImportError as exc:
        raise ImportError(
            "The 'emr' package is required for retargeting. Install it via:\n"
            "  pip install 'emr @ git+https://github.com/Beat-in-our-hearts/EMR.git'\n"
            "or rebuild the robotic-grounding Docker / uv environment."
        ) from exc


# ---------------------------------------------------------------------------
# Pure-NumPy Forward Kinematics: Sharpa MJCF (67 frames) & Generic URDF
# ---------------------------------------------------------------------------


def _rotvec_to_matrices_batch(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrices ``(T, 3, 3)`` around unit *axis* ``(3,)`` by *angles* ``(T,)``."""
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    c = np.cos(angles)
    s = np.sin(angles)
    omc = 1.0 - c
    T = len(angles)
    out = np.empty((T, 3, 3), dtype=np.float64)
    out[:, 0, 0] = c + x * x * omc
    out[:, 0, 1] = x * y * omc - z * s
    out[:, 0, 2] = x * z * omc + y * s
    out[:, 1, 0] = y * x * omc + z * s
    out[:, 1, 1] = c + y * y * omc
    out[:, 1, 2] = y * z * omc - x * s
    out[:, 2, 0] = z * x * omc - y * s
    out[:, 2, 1] = z * y * omc + x * s
    out[:, 2, 2] = c + z * z * omc
    return out


def _matrices_to_wxyz_batch(rotations: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` rotation matrices to ``(..., 4)`` wxyz quaternions."""
    shape = rotations.shape[:-2]
    quats = R.from_matrix(rotations.reshape(-1, 3, 3)).as_quat(scalar_first=True)
    return quats.reshape(*shape, 4)


@dataclass(frozen=True)
class _MJCFOp:
    """One forward-kinematics node parsed from a Sharpa Wave MJCF."""

    kind: Literal["universe", "root_joint", "body", "joint", "site"]
    name: str
    parent_idx: int
    pos: np.ndarray  # (3,)
    rot: np.ndarray  # (3, 3)
    joint_col: int = -1  # index into [0..21] for hinge joints
    axis: np.ndarray | None = None


class SharpaMJCFFK:
    """Vectorized pure-NumPy FK matching Pinocchio's MJCF 67-frame Sharpa model."""

    def __init__(self, side: Literal["right", "left"], xml_path: Path | None = None) -> None:
        """Parse ``{side}_sharpawave.xml`` and cache its kinematic tree."""
        self.side = side
        self.xml_path = (
            Path(xml_path)
            if xml_path is not None
            else SHARPA_WAVE_XMLS_DIR / f"{side}_sharpawave.xml"
        )
        if not self.xml_path.is_file():
            raise FileNotFoundError(f"Sharpa MJCF not found: {self.xml_path}")

        root = ET.parse(self.xml_path).getroot()
        wb = root.find("worldbody")
        if wb is None:
            raise ValueError(f"MJCF missing <worldbody>: {self.xml_path}")
        root_body = wb.find("body")
        if root_body is None:
            raise ValueError(f"MJCF missing root <body>: {self.xml_path}")

        ops: list[_MJCFOp] = []
        joint_names: list[str] = []
        joint_lower: list[float] = []
        joint_upper: list[float] = []

        eye3 = np.eye(3, dtype=np.float64)
        zero3 = np.zeros(3, dtype=np.float64)

        # Frame 0: universe, Frame 1: root_joint (free-flyer)
        ops.append(_MJCFOp("universe", "universe", -1, zero3, eye3))
        ops.append(_MJCFOp("root_joint", "root_joint", 0, zero3, eye3))

        def _parse_pos_rot(elem: ET.Element) -> tuple[np.ndarray, np.ndarray]:
            pos = np.fromstring(elem.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
            quat = np.fromstring(
                elem.attrib.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64
            )
            rot = R.from_quat(quat, scalar_first=True).as_matrix()
            return pos, rot

        def _walk(body_elem: ET.Element, parent_frame_idx: int, is_root: bool) -> None:
            bname = body_elem.attrib["name"]
            bpos, brot = _parse_pos_rot(body_elem)
            j_elem = body_elem.find("joint")
            if is_root:
                # Root body sits directly at root_joint frame.
                body_idx = len(ops)
                ops.append(_MJCFOp("body", bname, parent_frame_idx, bpos, brot))
                # Pinocchio's MJCF loader omits `*_hand_wrist_site` on the root body,
                # giving the canonical SHARPA_NUM_FRAMES = 67 contract.
            else:
                if j_elem is not None:
                    jname = j_elem.attrib["name"]
                    axis = np.fromstring(
                        j_elem.attrib.get("axis", "0 0 1"), sep=" ", dtype=np.float64
                    )
                    jrange = np.fromstring(
                        j_elem.attrib.get("range", "-3.14159 3.14159"),
                        sep=" ",
                        dtype=np.float64,
                    )
                    jcol = len(joint_names)
                    joint_names.append(jname)
                    joint_lower.append(float(jrange[0]))
                    joint_upper.append(float(jrange[1]))

                    joint_frame_idx = len(ops)
                    ops.append(
                        _MJCFOp(
                            "joint",
                            jname,
                            parent_frame_idx,
                            bpos,
                            brot,
                            joint_col=jcol,
                            axis=axis,
                        )
                    )
                    body_idx = len(ops)
                    ops.append(_MJCFOp("body", bname, joint_frame_idx, zero3, eye3))
                else:
                    body_idx = len(ops)
                    ops.append(_MJCFOp("body", bname, parent_frame_idx, bpos, brot))

                for s_elem in body_elem.findall("site"):
                    spos, srot = _parse_pos_rot(s_elem)
                    ops.append(_MJCFOp("site", s_elem.attrib["name"], body_idx, spos, srot))

            for child_body in body_elem.findall("body"):
                _walk(child_body, body_idx, is_root=False)

        _walk(root_body, parent_frame_idx=1, is_root=True)

        self._ops = ops
        self.joint_names: list[str] = joint_names
        self.q_lower = np.asarray(joint_lower, dtype=np.float64)
        self.q_upper = np.asarray(joint_upper, dtype=np.float64)
        self.frame_names: list[str] = [op.name for op in ops]
        self.frame_index: dict[str, int] = {
            name: idx for idx, name in enumerate(self.frame_names)
        }

    def forward(
        self,
        wrist_pos: np.ndarray,
        wrist_wxyz: np.ndarray,
        finger_joints: np.ndarray,
    ) -> np.ndarray:
        """Compute world poses ``(T, 67, 7)`` as ``[x, y, z, qw, qx, qy, qz]``."""
        pos_w = np.asarray(wrist_pos, dtype=np.float64).reshape(-1, 3)
        quat_w = np.asarray(wrist_wxyz, dtype=np.float64).reshape(-1, 4)
        joints = np.asarray(finger_joints, dtype=np.float64).reshape(-1, len(self.joint_names))
        T = pos_w.shape[0]
        F = len(self._ops)

        rot_world = np.zeros((T, F, 3, 3), dtype=np.float64)
        pos_world = np.zeros((T, F, 3), dtype=np.float64)

        rot_world[:, 0] = np.eye(3, dtype=np.float64)
        pos_world[:, 0] = 0.0
        rot_world[:, 1] = R.from_quat(quat_w, scalar_first=True).as_matrix()
        pos_world[:, 1] = pos_w

        for idx in range(2, F):
            op = self._ops[idx]
            p_rot = rot_world[:, op.parent_idx]
            p_pos = pos_world[:, op.parent_idx]
            pos_world[:, idx] = p_pos + np.einsum("tij,j->ti", p_rot, op.pos)
            base_rot = p_rot @ op.rot
            if op.kind == "joint" and op.joint_col >= 0 and op.axis is not None:
                j_rot = _rotvec_to_matrices_batch(op.axis, joints[:, op.joint_col])
                rot_world[:, idx] = np.einsum("tij,tjk->tik", base_rot, j_rot)
            else:
                rot_world[:, idx] = base_rot

        quat_all = _matrices_to_wxyz_batch(rot_world)
        return np.concatenate([pos_world, quat_all], axis=-1)


def get_sharpa_mjcf_fk(side: Literal["right", "left"]) -> SharpaMJCFFK:
    """Return a cached :class:`SharpaMJCFFK` for *side*."""
    if side not in _SHARPA_FK_CACHE:
        _SHARPA_FK_CACHE[side] = SharpaMJCFFK(side)
    return _SHARPA_FK_CACHE[side]


@dataclass(frozen=True)
class _URDFJointInfo:
    """Parsed URDF joint record."""

    name: str
    joint_type: str
    parent: str
    child: str
    xyz: np.ndarray  # (3,)
    rot: np.ndarray  # (3, 3)
    axis: np.ndarray  # (3,)
    lower: float
    upper: float
    velocity: float


class URDFFK:
    """Vectorized pure-NumPy URDF forward kinematics (floating or fixed base)."""

    def __init__(self, urdf_path: str | Path, *, floating_base: bool = True) -> None:
        """Parse *urdf_path* and build its topological traversal order."""
        self.urdf_path = Path(urdf_path)
        self.floating_base = bool(floating_base)
        root = ET.parse(self.urdf_path).getroot()

        links = [el.attrib["name"] for el in root.findall("link")]
        joints_by_child: dict[str, _URDFJointInfo] = {}
        movable_joints: list[_URDFJointInfo] = []
        all_joints: list[_URDFJointInfo] = []

        for j_el in root.findall("joint"):
            jname = j_el.attrib["name"]
            jtype = j_el.attrib.get("type", "fixed")
            parent = j_el.find("parent").attrib["link"]  # type: ignore[union-attr]
            child = j_el.find("child").attrib["link"]  # type: ignore[union-attr]
            org = j_el.find("origin")
            xyz = (
                np.fromstring(org.attrib["xyz"], sep=" ", dtype=np.float64)
                if org is not None and "xyz" in org.attrib
                else np.zeros(3, dtype=np.float64)
            )
            rpy = (
                np.fromstring(org.attrib["rpy"], sep=" ", dtype=np.float64)
                if org is not None and "rpy" in org.attrib
                else np.zeros(3, dtype=np.float64)
            )
            rot = R.from_euler("xyz", rpy).as_matrix()
            ax_el = j_el.find("axis")
            axis = (
                np.fromstring(ax_el.attrib["xyz"], sep=" ", dtype=np.float64)
                if ax_el is not None and "xyz" in ax_el.attrib
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            lim_el = j_el.find("limit")
            lower = (
                float(lim_el.attrib["lower"])
                if lim_el is not None and "lower" in lim_el.attrib
                else -np.inf
            )
            upper = (
                float(lim_el.attrib["upper"])
                if lim_el is not None and "upper" in lim_el.attrib
                else np.inf
            )
            vel = (
                float(lim_el.attrib["velocity"])
                if lim_el is not None and "velocity" in lim_el.attrib
                else np.inf
            )
            info = _URDFJointInfo(
                name=jname,
                joint_type=jtype,
                parent=parent,
                child=child,
                xyz=xyz,
                rot=rot,
                axis=axis,
                lower=lower,
                upper=upper,
                velocity=vel,
            )
            joints_by_child[child] = info
            all_joints.append(info)
            if jtype != "fixed":
                movable_joints.append(info)

        children_of: dict[str, list[_URDFJointInfo]] = {lk: [] for lk in links}
        for info in all_joints:
            children_of.setdefault(info.parent, []).append(info)
        root_links = [lk for lk in links if lk not in joints_by_child]
        if not root_links:
            raise ValueError(f"URDF has no root link: {self.urdf_path}")
        self.root_link = root_links[0]

        # Build DFS order matching Pinocchio's URDF joint/frame traversal.
        ordered_joints: list[_URDFJointInfo] = []
        ordered_links: list[str] = [self.root_link]
        frame_names: list[str] = ["universe"]
        if self.floating_base:
            frame_names.append("root_joint")
        frame_names.append(self.root_link)

        def _dfs(link_name: str) -> None:
            for jinfo in children_of.get(link_name, []):
                ordered_joints.append(jinfo)
                ordered_links.append(jinfo.child)
                frame_names.append(jinfo.name)
                frame_names.append(jinfo.child)
                _dfs(jinfo.child)

        _dfs(self.root_link)

        self._joints_by_child = joints_by_child
        self._ordered_joints = ordered_joints
        self.movable_joints = [j for j in ordered_joints if j.joint_type != "fixed"]
        self.joint_names: list[str] = [j.name for j in self.movable_joints]
        self.joint_index: dict[str, int] = {
            n: i for i, n in enumerate(self.joint_names)
        }
        self.q_lower = np.array([j.lower for j in self.movable_joints], dtype=np.float64)
        self.q_upper = np.array([j.upper for j in self.movable_joints], dtype=np.float64)
        self.v_limit = np.array([j.velocity for j in self.movable_joints], dtype=np.float64)
        self.link_names: list[str] = ordered_links
        self.frame_names: list[str] = frame_names
        self.frame_index: dict[str, int] = {
            name: idx for idx, name in enumerate(self.frame_names)
        }

    def parent_movable_joint_and_offset(
        self, frame_name: str
    ) -> tuple[str | None, np.ndarray]:
        """Resolve *frame_name* to ``(movable_joint_name_or_None, 4x4 fixed offset)``.

        Walking up fixed joints from *frame_name* yields the nearest actuated
        ancestor joint (or ``None`` if fixed directly to the root link) and the
        exact homogeneous transform from that joint's child link to *frame_name*.
        """
        # If frame_name is a joint name, start from its child link.
        link = frame_name
        for j in self._ordered_joints:
            if j.name == frame_name:
                link = j.child
                break
        tf = np.eye(4, dtype=np.float64)
        while link in self._joints_by_child:
            j = self._joints_by_child[link]
            if j.joint_type != "fixed":
                return j.name, tf
            t_local = np.eye(4, dtype=np.float64)
            t_local[:3, :3] = j.rot
            t_local[:3, 3] = j.xyz
            tf = t_local @ tf
            link = j.parent
        return None, tf

    def forward_dict(
        self,
        joint_positions: np.ndarray,
        base_pos: np.ndarray | None = None,
        base_wxyz: np.ndarray | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Compute ``{frame_name: (pos [T, 3], rot [T, 3, 3])}`` for all frames."""
        q_act = np.asarray(joint_positions, dtype=np.float64)
        if q_act.ndim == 1:
            q_act = q_act[None, :]
        T = q_act.shape[0]
        if base_pos is None:
            p0 = np.zeros((T, 3), dtype=np.float64)
        else:
            p0 = np.asarray(base_pos, dtype=np.float64).reshape(T, 3)
        if base_wxyz is None:
            r0 = np.broadcast_to(np.eye(3, dtype=np.float64), (T, 3, 3)).copy()
        else:
            r0 = R.from_quat(
                np.asarray(base_wxyz, dtype=np.float64).reshape(T, 4),
                scalar_first=True,
            ).as_matrix()

        out: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "universe": (
                np.zeros((T, 3), dtype=np.float64),
                np.broadcast_to(np.eye(3, dtype=np.float64), (T, 3, 3)).copy(),
            ),
            self.root_link: (p0, r0),
        }
        if self.floating_base:
            out["root_joint"] = (p0, r0)

        for j in self._ordered_joints:
            p_pos, p_rot = out[j.parent]
            j_pos = p_pos + np.einsum("tij,j->ti", p_rot, j.xyz)
            j_base_rot = p_rot @ j.rot
            if j.joint_type in ("revolute", "continuous"):
                col = self.joint_index[j.name]
                j_rot = np.einsum(
                    "tij,tjk->tik",
                    j_base_rot,
                    _rotvec_to_matrices_batch(j.axis, q_act[:, col]),
                )
            elif j.joint_type == "prismatic":
                col = self.joint_index[j.name]
                ax = j.axis / max(float(np.linalg.norm(j.axis)), 1e-12)
                j_pos = j_pos + np.einsum("tij,j->ti", j_base_rot, ax) * q_act[:, col : col + 1]
                j_rot = j_base_rot
            else:
                j_rot = j_base_rot
            out[j.name] = (j_pos, j_rot)
            out[j.child] = (j_pos, j_rot)
        return out

    def forward_frames(
        self,
        joint_positions: np.ndarray,
        base_pos: np.ndarray | None = None,
        base_wxyz: np.ndarray | None = None,
        frame_names: list[str] | None = None,
    ) -> np.ndarray:
        """Compute ``(T, F, 7)`` world poses ``[x, y, z, qw, qx, qy, qz]``."""
        poses = self.forward_dict(joint_positions, base_pos=base_pos, base_wxyz=base_wxyz)
        names = self.frame_names if frame_names is None else frame_names
        T = next(iter(poses.values()))[0].shape[0]
        F = len(names)
        pos_arr = np.empty((T, F, 3), dtype=np.float64)
        rot_arr = np.empty((T, F, 3, 3), dtype=np.float64)
        for i, name in enumerate(names):
            p, r = poses[name]
            pos_arr[:, i] = p
            rot_arr[:, i] = r
        quat_arr = _matrices_to_wxyz_batch(rot_arr)
        return np.concatenate([pos_arr, quat_arr], axis=-1)


def get_urdf_fk(urdf_path: str | Path, *, floating_base: bool = True) -> URDFFK:
    """Return a cached :class:`URDFFK` instance."""
    key = (str(Path(urdf_path).resolve()), bool(floating_base))
    if key not in _URDF_FK_CACHE:
        _URDF_FK_CACHE[key] = URDFFK(urdf_path, floating_base=floating_base)
    return _URDF_FK_CACHE[key]


# ---------------------------------------------------------------------------
# Object Mesh & Convex-Parts Preparation for EMR Dexterous Retargeting
# ---------------------------------------------------------------------------


@dataclass
class _ObjectBodyShim:
    """Minimal articulated-body object duck-type expected by EMR InteractionMeshRetargeter."""

    name: str
    mesh: Any
    poses: np.ndarray  # (T, 4, 4)


def _resolve_mesh_path(path: str | Path | None) -> Path | None:
    """Resolve an object mesh path, tolerating container-baked paths."""
    if not path:
        return None
    p = Path(path)
    if p.is_file() and not _is_git_lfs_pointer(p):
        return p
    parts = p.parts
    if "meshes" in parts:
        cand = MESHES_DIR.joinpath(*parts[parts.index("meshes") + 1 :])
        if cand.is_file() and not _is_git_lfs_pointer(cand):
            return cand
    return None


def _decompose_mesh_convex_parts(
    mesh: Any, *, max_parts: int = 16, threshold: float = 0.08
) -> list[np.ndarray]:
    """Decompose *mesh* into convex part vertex arrays for EMR ``ConvexPartsObject``.

    Uses CoACD when installed; falls back to connected-component convex hulls
    (or the mesh's own convex hull) when CoACD is unavailable.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) < 4 or len(faces) == 0:
        return []

    try:
        import coacd  # noqa: PLC0415

        coacd.set_log_level("error")
        cmesh = coacd.Mesh(verts, faces)
        raw_parts = coacd.run_coacd(
            cmesh,
            threshold=threshold,
            max_convex_hull=max_parts,
            preprocess_mode="auto",
        )
        parts = [
            np.asarray(pv, dtype=np.float64)
            for pv, _pf in raw_parts
            if len(np.unique(np.asarray(pv, dtype=np.float64), axis=0)) >= 4
        ]
        if parts:
            return parts
    except Exception:  # noqa: BLE001
        pass

    # Fallback: split disconnected components if any, else single convex hull.
    try:
        comps = mesh.split(only_watertight=False)
        parts = [
            np.asarray(c.vertices, dtype=np.float64)
            for c in comps
            if len(np.unique(np.asarray(c.vertices, dtype=np.float64), axis=0)) >= 4
        ]
        if parts:
            return parts[:max_parts]
    except Exception:  # noqa: BLE001
        pass

    return [verts] if len(np.unique(verts, axis=0)) >= 4 else []


def _poses_from_pos_wxyz(pos: np.ndarray, wxyz: np.ndarray) -> np.ndarray:
    """Convert ``(T, 3)`` + ``(T, 4)`` wxyz into ``(T, 4, 4)`` homogeneous transforms."""
    p = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(wxyz, dtype=np.float64).reshape(-1, 4)
    T = p.shape[0]
    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    mats[:, :3, :3] = R.from_quat(q, scalar_first=True).as_matrix()
    mats[:, :3, 3] = p
    return mats


def build_emr_object_inputs(
    object_mesh_paths: list[str | Path] | None,
    object_body_names: list[str] | None,
    object_body_position: np.ndarray | None,
    object_body_wxyz: np.ndarray | None,
    *,
    vertex_scale: float = 1.0,
) -> tuple[Any, Any, Any, Any, Any, Any] | None:
    """Build right- and left-mirrored object inputs for EMR ``InteractionMeshRetargeter``.

    Returns ``None`` when no usable object meshes are available (e.g. missing files
    or unpulled LFS pointers), signaling callers to fall back cleanly to EMR's
    object-free keypoint solver.
    """
    if (
        not object_mesh_paths
        or object_body_position is None
        or object_body_wxyz is None
    ):
        return None

    import trimesh  # noqa: PLC0415
    from emr.tasks.dexterous.bimanual import MIRROR_X  # noqa: PLC0415
    from emr.tasks.dexterous.object_parts import (  # noqa: PLC0415
        ConvexPartsObject,
        mirror_convex_parts_object,
    )

    body_pos = np.asarray(object_body_position, dtype=np.float64)  # (T, B, 3)
    body_wxyz = np.asarray(object_body_wxyz, dtype=np.float64)  # (T, B, 4)
    if body_pos.ndim != 3 or body_wxyz.ndim != 3:
        return None
    T, num_bodies = body_pos.shape[:2]
    names = (
        list(object_body_names)
        if object_body_names
        else [f"body_{i}" for i in range(num_bodies)]
    )

    loaded_bodies_r: list[tuple[str, Any, list[np.ndarray], np.ndarray]] = []
    for b_idx in range(min(num_bodies, len(object_mesh_paths))):
        resolved = _resolve_mesh_path(object_mesh_paths[b_idx])
        if resolved is None:
            continue
        try:
            mesh = trimesh.load(str(resolved), force="mesh")
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 4:
                continue
        except Exception:  # noqa: BLE001
            continue
        mesh = mesh.copy()
        scale = float(vertex_scale)
        if scale == 1.0 and str(resolved).endswith("_cm.obj"):
            scale = 0.01
        if scale != 1.0:
            mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale

        parts = _decompose_mesh_convex_parts(mesh)
        if not parts:
            continue
        poses = _poses_from_pos_wxyz(body_pos[:, b_idx], body_wxyz[:, b_idx])
        loaded_bodies_r.append((names[b_idx], mesh, parts, poses))

    if not loaded_bodies_r:
        return None

    def _mirror_mesh(mesh_r: Any) -> Any:
        m = mesh_r.copy()
        m.vertices = np.asarray(m.vertices, dtype=np.float64) @ MIRROR_X
        if len(m.faces):
            m.faces = m.faces[:, ::-1]
        return m

    def _mirror_poses(poses_r: np.ndarray) -> np.ndarray:
        # Mirroring a rigid transform T by M = diag(-1, 1, 1):
        # M T M has det(M R M) = +1 (proper rotation) and translation M t.
        out = poses_r.copy()
        out[:, :3, :3] = MIRROR_X @ poses_r[:, :3, :3] @ MIRROR_X
        out[:, :3, 3] = poses_r[:, :3, 3] @ MIRROR_X
        return out

    if len(loaded_bodies_r) == 1:
        _bname, mesh_r, parts_r, poses_r = loaded_bodies_r[0]
        obj_parts_r = ConvexPartsObject(parts_r, poses_r)
        poses_l = _mirror_poses(poses_r)
        obj_parts_l = mirror_convex_parts_object(obj_parts_r, poses_l)
        mesh_l = _mirror_mesh(mesh_r)
        return mesh_r, poses_r, obj_parts_r, mesh_l, poses_l, obj_parts_l

    # Multi-body articulated object (e.g. ARCTIC, synthbox)
    body_parts_r = [(parts, poses) for _n, _m, parts, poses in loaded_bodies_r]
    obj_parts_r = ConvexPartsObject.from_bodies(body_parts_r)

    bodies_r = [
        _ObjectBodyShim(name=bname, mesh=mesh_r, poses=poses_r)
        for bname, mesh_r, _parts, poses_r in loaded_bodies_r
    ]
    bodies_l = [
        _ObjectBodyShim(name=bname, mesh=_mirror_mesh(mesh_r), poses=_mirror_poses(poses_r))
        for bname, mesh_r, _parts, poses_r in loaded_bodies_r
    ]
    body_parts_l = [
        ([p @ MIRROR_X for p in parts], _mirror_poses(poses))
        for _n, _m, parts, poses in loaded_bodies_r
    ]
    obj_parts_l = ConvexPartsObject.from_bodies(body_parts_l)
    poses_r_root = loaded_bodies_r[0][3]
    poses_l_root = _mirror_poses(poses_r_root)
    return bodies_r, poses_r_root, obj_parts_r, bodies_l, poses_l_root, obj_parts_l


# ---------------------------------------------------------------------------
# EMR Sharpa Wave Retargeting (Sequence & Single-Frame)
# ---------------------------------------------------------------------------


def get_emr_sharpa_robot() -> Any:
    """Return cached EMR ``RobotHand`` for ``sharpa_wave``."""
    ensure_emr_environment("sharpa_wave")
    _import_emr()
    if "sharpa_wave" not in _ROBOT_HAND_CACHE:
        from emr.robots import RobotHand  # noqa: PLC0415

        _ROBOT_HAND_CACHE["sharpa_wave"] = RobotHand.from_config("sharpa_wave")
    return _ROBOT_HAND_CACHE["sharpa_wave"]


def get_emr_interaction_mesh_retargeter(*, fast: bool = False) -> Any:
    """Return cached EMR ``InteractionMeshRetargeter`` for ``sharpa_wave``."""
    key = ("sharpa_wave", bool(fast))
    if key not in _INTERACTION_MESH_CACHE:
        robot = get_emr_sharpa_robot()
        from emr.tasks.dexterous.config import InteractionMeshSettings  # noqa: PLC0415
        from emr.tasks.dexterous.interaction_mesh import (  # noqa: PLC0415
            InteractionMeshRetargeter,
        )

        settings = InteractionMeshSettings.fast() if fast else InteractionMeshSettings()
        _INTERACTION_MESH_CACHE[key] = InteractionMeshRetargeter(robot, settings=settings)
    return _INTERACTION_MESH_CACHE[key]


def get_emr_teleop_hand_retargeter(*, bimanual: bool = True) -> Any:
    """Return cached EMR ``DexterousTeleopRetargeter`` for ``sharpa_wave``."""
    ensure_emr_environment("sharpa_wave")
    _import_emr()
    key = ("sharpa_wave", bool(bimanual))
    if key not in _TELEOP_HAND_CACHE:
        from emr.tasks.teleop.dexterous import DexterousTeleopRetargeter  # noqa: PLC0415

        _TELEOP_HAND_CACHE[key] = DexterousTeleopRetargeter(
            "sharpa_wave",
            bimanual=bimanual,
            input_mode="keypoints",
        )
    return _TELEOP_HAND_CACHE[key]


def _card_q_to_wrist_and_joints(
    q_card: np.ndarray,
    fk: SharpaMJCFFK,
    *,
    joint_limit_margin: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert EMR ``q_card [T, 6 + 22]`` (xyz, rotvec, joints) to wrist pos, wxyz, clamped joints."""
    q_arr = np.asarray(q_card, dtype=np.float64)
    wrist_pos = q_arr[:, :3].copy()
    wrist_wxyz = R.from_rotvec(q_arr[:, 3:6]).as_quat(scalar_first=True)
    # Enforce canonical positive-w hemisphere continuity frame-to-frame.
    for t in range(1, len(wrist_wxyz)):
        if float(np.dot(wrist_wxyz[t], wrist_wxyz[t - 1])) < 0.0:
            wrist_wxyz[t] *= -1.0
    joints = clamp_position_limits(
        q_arr[:, 6:],
        fk.q_lower,
        fk.q_upper,
        joint_limit_margin,
    )
    return wrist_pos, wrist_wxyz, joints


def _compute_sharpa_task_errors(
    side: Literal["right", "left"],
    fk: SharpaMJCFFK,
    frames_pose: np.ndarray,
    source_joints: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Compute per-frame position errors ``(T, 11)`` for ``SHARPA_TO_MANO_MAPPING``."""
    task_names: list[str] = []
    errors_cols: list[np.ndarray] = []
    for frame_pattern, (mano_joint_name, _pc, _oc) in SHARPA_TO_MANO_MAPPING.items():
        frame_name = frame_pattern.replace(".*", side)
        task_names.append(frame_name)
        f_idx = fk.frame_index[frame_name]
        m_idx = MANO_JOINTS_ORDER.index(mano_joint_name)
        err = np.linalg.norm(
            frames_pose[:, f_idx, :3] - source_joints[:, m_idx, :], axis=-1
        )
        errors_cols.append(err)
    return task_names, np.stack(errors_cols, axis=-1)


def _solve_sharpa_keypoints_teleop(
    keypoints_r: np.ndarray,
    keypoints_l: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve both hands using EMR's object-free ``DexterousTeleopRetargeter``."""
    from emr.tasks.teleop.types import HandTeleopFrame  # noqa: PLC0415

    retargeter = get_emr_teleop_hand_retargeter(bimanual=True)
    retargeter.reset()
    T = len(keypoints_r)
    dt = 1.0 / max(float(fps), 1.0)

    r_pos = np.zeros((T, 3), dtype=np.float64)
    r_wxyz = np.zeros((T, 4), dtype=np.float64)
    r_joints = np.zeros((T, 22), dtype=np.float64)
    l_pos = np.zeros((T, 3), dtype=np.float64)
    l_wxyz = np.zeros((T, 4), dtype=np.float64)
    l_joints = np.zeros((T, 22), dtype=np.float64)

    for t in range(T):
        ts = t * dt
        step_r = retargeter.step(
            HandTeleopFrame(side="right", keypoints=keypoints_r[t], timestamp=ts)
        )
        r_pos[t] = step_r.wrist_pose.pos
        r_wxyz[t] = step_r.wrist_pose.quat_wxyz
        r_joints[t] = step_r.joint_pos

        step_l = retargeter.step(
            HandTeleopFrame(side="left", keypoints=keypoints_l[t], timestamp=ts)
        )
        l_pos[t] = step_l.wrist_pose.pos
        l_wxyz[t] = step_l.wrist_pose.quat_wxyz
        l_joints[t] = step_l.joint_pos

    return r_pos, r_wxyz, r_joints, l_pos, l_wxyz, l_joints


def retarget_mano_sequence_to_sharpa(
    right_mano_joints: np.ndarray,
    left_mano_joints: np.ndarray,
    *,
    fps: float = 30.0,
    object_mesh_paths: list[str | Path] | None = None,
    object_body_names: list[str] | None = None,
    object_body_position: np.ndarray | None = None,
    object_body_wxyz: np.ndarray | None = None,
    vertex_scale: float = 1.0,
    emr_mode: EMRMode = "auto",
    bimanual_separate_mm: float = 0.5,
) -> dict[str, Any]:
    """Retarget a full bimanual MANO sequence to Sharpa Wave using EMR.

    When object meshes are available and *emr_mode* is ``"auto"``,
    ``"interaction_mesh"``, or ``"interaction_mesh_fast"``, runs EMR's
    object-aware ``InteractionMeshRetargeter`` (with convex-part hand-object
    collision avoidance, self-collision avoidance, and bimanual separation).
    Otherwise runs EMR's object-free ``DexterousTeleopRetargeter``.

    Returns:
        Dictionary matching every ``robot_*`` metadata & time-series field of
        :class:`~robotic_grounding.retarget.data_logger.ManoSharpaData`, plus
        ``emr_method_used`` and ``right_qpos`` / ``left_qpos`` arrays in
        Pinocchio ``[x, y, z, qx, qy, qz, qw, j0..j21]`` convention for viewer
        compatibility.
    """
    ensure_emr_environment("sharpa_wave")
    _import_emr()

    kp_r = np.asarray(right_mano_joints, dtype=np.float64)
    kp_l = np.asarray(left_mano_joints, dtype=np.float64)
    if kp_r.ndim != 3 or kp_r.shape[1:] != (21, 3):
        raise ValueError(f"right_mano_joints must have shape (T, 21, 3), got {kp_r.shape}")
    if kp_l.shape != kp_r.shape:
        raise ValueError(f"left_mano_joints shape {kp_l.shape} != right shape {kp_r.shape}")
    T = kp_r.shape[0]

    fk_r = get_sharpa_mjcf_fk("right")
    fk_l = get_sharpa_mjcf_fk("left")

    use_im = emr_mode in ("auto", "interaction_mesh", "interaction_mesh_fast")
    obj_inputs = (
        build_emr_object_inputs(
            object_mesh_paths,
            object_body_names,
            object_body_position,
            object_body_wxyz,
            vertex_scale=vertex_scale,
        )
        if use_im
        else None
    )

    if emr_mode in ("interaction_mesh", "interaction_mesh_fast") and obj_inputs is None:
        raise FileNotFoundError(
            f"emr_mode={emr_mode!r} requested object-aware retargeting, but no usable "
            f"object meshes were found in {object_mesh_paths!r}."
        )

    if obj_inputs is not None:
        from emr.tasks.dexterous.bimanual import (  # noqa: PLC0415
            MIRROR_X,
            left_from_mirrored,
            separate_hands,
        )

        mesh_r, poses_r, parts_r, mesh_l, poses_l, parts_l = obj_inputs
        fast = emr_mode == "interaction_mesh_fast"
        im = get_emr_interaction_mesh_retargeter(fast=fast)
        res_r = im.retarget(kp_r, mesh_r, poses_r, parts_r, fps=fps)
        res_l_mir = im.retarget(kp_l @ MIRROR_X, mesh_l, poses_l, parts_l, fps=fps)

        q_r_card = np.asarray(res_r.q, dtype=np.float64)
        q_l_mir_card = np.asarray(res_l_mir.q, dtype=np.float64)
        if bimanual_separate_mm > 0.0 and T > 0:
            q_r_card, q_l_mir_card, _sep_report = separate_hands(
                im.robot,
                q_r_card,
                q_l_mir_card,
                margin_mm=bimanual_separate_mm,
            )
        q_l_card = left_from_mirrored(q_l_mir_card, robot="sharpa_wave")

        r_pos, r_wxyz, r_joints = _card_q_to_wrist_and_joints(q_r_card, fk_r)
        l_pos, l_wxyz, l_joints = _card_q_to_wrist_and_joints(q_l_card, fk_l)
        method_used = "interaction_mesh_fast" if fast else "interaction_mesh"
        iters_r = [int(im.settings.iters)] * T
        iters_l = [int(im.settings.iters)] * T
    else:
        r_pos, r_wxyz, r_joints, l_pos, l_wxyz, l_joints = _solve_sharpa_keypoints_teleop(
            kp_r, kp_l, fps=fps
        )
        r_joints = clamp_position_limits(r_joints, fk_r.q_lower, fk_r.q_upper, 1e-4)
        l_joints = clamp_position_limits(l_joints, fk_l.q_lower, fk_l.q_upper, 1e-4)
        method_used = "keypoints"
        iters_r = [1] * T
        iters_l = [1] * T

    r_frames = fk_r.forward(r_pos, r_wxyz, r_joints)  # (T, 67, 7)
    l_frames = fk_l.forward(l_pos, l_wxyz, l_joints)  # (T, 67, 7)
    r_task_names, r_task_errs = _compute_sharpa_task_errors("right", fk_r, r_frames, kp_r)
    l_task_names, l_task_errs = _compute_sharpa_task_errors("left", fk_l, l_frames, kp_l)

    r_xyzw = r_wxyz[:, [1, 2, 3, 0]]
    l_xyzw = l_wxyz[:, [1, 2, 3, 0]]
    right_qpos = np.concatenate([r_pos, r_xyzw, r_joints], axis=-1)
    left_qpos = np.concatenate([l_pos, l_xyzw, l_joints], axis=-1)

    return {
        "emr_method_used": method_used,
        "right_robot_finger_joint_names": list(fk_r.joint_names),
        "right_robot_frame_names": list(fk_r.frame_names),
        "right_robot_frame_task_names": r_task_names,
        "left_robot_finger_joint_names": list(fk_l.joint_names),
        "left_robot_frame_names": list(fk_l.frame_names),
        "left_robot_frame_task_names": l_task_names,
        "robot_right_wrist_position": r_pos.tolist(),
        "robot_right_wrist_wxyz": r_wxyz.tolist(),
        "robot_right_finger_joints": r_joints.tolist(),
        "robot_right_frames": r_frames.tolist(),
        "robot_right_frame_task_errors": r_task_errs.tolist(),
        "robot_right_num_optimization_iterations": iters_r,
        "robot_left_wrist_position": l_pos.tolist(),
        "robot_left_wrist_wxyz": l_wxyz.tolist(),
        "robot_left_finger_joints": l_joints.tolist(),
        "robot_left_frames": l_frames.tolist(),
        "robot_left_frame_task_errors": l_task_errs.tolist(),
        "robot_left_num_optimization_iterations": iters_l,
        "right_qpos": right_qpos,
        "left_qpos": left_qpos,
    }


# ---------------------------------------------------------------------------
# EMR Unitree G1 Whole-Body Retargeting (SOMA -> G1)
# ---------------------------------------------------------------------------


def get_emr_locomotion_retargeter(
    robot: str = "unitree_g1",
    *,
    human_model: str = "soma",
    self_collision: bool = True,
    floor: bool = True,
) -> Any:
    """Return cached EMR ``LocomotionRetargeter``."""
    ensure_emr_environment("unitree_g1" if robot == "unitree_g1" else "any")
    _import_emr()
    key = (robot, human_model, bool(self_collision), bool(floor))
    if key not in _LOCOMOTION_CACHE:
        from emr.tasks.locomotion import LocomotionRetargeter  # noqa: PLC0415

        _LOCOMOTION_CACHE[key] = LocomotionRetargeter(
            robot,
            human_model=human_model,
            self_collision=self_collision,
            floor=floor,
        )
    return _LOCOMOTION_CACHE[key]


def _estimate_soma_rest_from_sequence(
    positions_zup: np.ndarray,
    r_world: np.ndarray,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Derive SOMA Y-up rest-pose joint positions for EMR scaling when T-pose isn't supplied.

    EMR's ``LocomotionRetargeter`` uses ``rest_positions`` solely to measure the
    subject's leg chain length (``LeftLeg -> LeftShin -> LeftFoot``) and upper-body
    chain length (``Hips -> Spine1 -> Spine2 -> Chest -> Neck1 -> Head``) and
    ankle-above-ground height. Measuring those rigid bone segment lengths from
    frame 0 (invariant to pose!) gives accurate subject scaling without needing
    ``SOMALayer``.
    """
    from emr.human.soma import SOMA_JOINT_NAMES  # noqa: PLC0415

    idx = {n: i for i, n in enumerate(SOMA_JOINT_NAMES)}
    p0 = np.asarray(positions_zup[0], dtype=np.float64) * float(scale)

    def _dist(a: str, b: str) -> float:
        return float(np.linalg.norm(p0[idx[b]] - p0[idx[a]]))

    # Reconstruct an upright Y-up rest skeleton preserving exact segment lengths.
    d_thigh_l, d_shin_l = _dist("LeftLeg", "LeftShin"), _dist("LeftShin", "LeftFoot")
    d_thigh_r, d_shin_r = _dist("RightLeg", "RightShin"), _dist("RightShin", "RightFoot")
    ankle_h = max(0.04, min(float(p0[idx["LeftFoot"], 2]), float(p0[idx["RightFoot"], 2])))
    leg_len = 0.5 * ((d_thigh_l + d_shin_l) + (d_thigh_r + d_shin_r))
    if leg_len < 0.2:
        # Degenerate synthetic pose fallback: use canonical adult SOMA proportions.
        leg_len = 0.82
        d_thigh_l = d_thigh_r = 0.42
        d_shin_l = d_shin_r = 0.40
        ankle_h = 0.08

    hip_y = ankle_h + leg_len
    d_s1 = max(_dist("Hips", "Spine1"), 0.08)
    d_s2 = max(_dist("Spine1", "Spine2"), 0.08)
    d_ch = max(_dist("Spine2", "Chest"), 0.08)
    d_n1 = max(_dist("Chest", "Neck1"), 0.08)
    d_hd = max(_dist("Neck1", "Head"), 0.08)
    hip_w = max(0.5 * _dist("LeftLeg", "RightLeg"), 0.08)

    rest = np.zeros((len(SOMA_JOINT_NAMES), 3), dtype=np.float64)
    rest[idx["Hips"]] = [0.0, hip_y, 0.0]
    rest[idx["Spine1"]] = [0.0, hip_y + d_s1, 0.0]
    rest[idx["Spine2"]] = [0.0, hip_y + d_s1 + d_s2, 0.0]
    rest[idx["Chest"]] = [0.0, hip_y + d_s1 + d_s2 + d_ch, 0.0]
    rest[idx["Neck1"]] = [0.0, hip_y + d_s1 + d_s2 + d_ch + d_n1, 0.0]
    rest[idx["Head"]] = [0.0, hip_y + d_s1 + d_s2 + d_ch + d_n1 + d_hd, 0.0]
    rest[idx["LeftLeg"]] = [hip_w, hip_y, 0.0]
    rest[idx["LeftShin"]] = [hip_w, hip_y - d_thigh_l, 0.0]
    rest[idx["LeftFoot"]] = [hip_w, ankle_h, 0.0]
    rest[idx["LeftToeBase"]] = [hip_w, 0.02, 0.14]
    rest[idx["RightLeg"]] = [-hip_w, hip_y, 0.0]
    rest[idx["RightShin"]] = [-hip_w, hip_y - d_thigh_r, 0.0]
    rest[idx["RightFoot"]] = [-hip_w, ankle_h, 0.0]
    rest[idx["RightToeBase"]] = [-hip_w, 0.02, 0.14]

    # Populate arm chains from frame 0 bone lengths.
    for sign, prefix in ((1.0, "Left"), (-1.0, "Right")):
        y_sh = float(rest[idx["Chest"], 1])
        d_sh = max(_dist("Chest", f"{prefix}Shoulder"), 0.10)
        d_ua = max(_dist(f"{prefix}Shoulder", f"{prefix}Arm"), 0.06)
        d_fa = max(_dist(f"{prefix}Arm", f"{prefix}ForeArm"), 0.24)
        d_ha = max(_dist(f"{prefix}ForeArm", f"{prefix}Hand"), 0.24)
        rest[idx[f"{prefix}Shoulder"]] = [sign * d_sh, y_sh, 0.0]
        rest[idx[f"{prefix}Arm"]] = [sign * (d_sh + d_ua), y_sh, 0.0]
        rest[idx[f"{prefix}ForeArm"]] = [sign * (d_sh + d_ua + d_fa), y_sh, 0.0]
        rest[idx[f"{prefix}Hand"]] = [sign * (d_sh + d_ua + d_fa + d_ha), y_sh, 0.0]

    _ = r_world
    return rest, 0.0


def retarget_soma_sequence_to_g1(
    soma_positions: np.ndarray,
    soma_rotations_wxyz: np.ndarray,
    *,
    r_world: np.ndarray,
    fps: float = 30.0,
    source_to_robot_scale: float = 1.0,
    soma_t_pose_orient: np.ndarray | None = None,
    soma_rest_positions: np.ndarray | None = None,
    soma_rest_ground: float = 0.0,
    r_per_bone: dict[str, np.ndarray] | None = None,
    self_collision: bool = True,
    floor: bool = True,
    window_repair: bool = False,
    smooth_output: bool = False,
    urdf_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retarget a SOMA 77-joint trajectory to Unitree G1 via EMR ``LocomotionRetargeter``.

    Args:
        soma_positions: ``(T, 77, 3)`` SOMA joint positions in source (Y-up) frame.
        soma_rotations_wxyz: ``(T, 77, 4)`` SOMA global joint quaternions (wxyz)
            in source frame.
        r_world: ``(3, 3)`` rotation from SOMA source world into robot Z-up world
            (e.g. ``config.r_world``).
        fps: Motion frame rate.
        source_to_robot_scale: Optional global position scale override.
        soma_t_pose_orient: Optional ``(77, 3, 3)`` SOMA T-pose bone orientations
            (``soma.layer.t_pose_world[1:, :3, :3]``) used to strip bone-local
            frames produced by ``read_soma.py`` so orientations match EMR's
            canonical T-pose convention.
        soma_rest_positions: Optional ``(77, 3)`` SOMA Y-up rest joint positions.
        soma_rest_ground: Lowest rest-pose mesh Y coordinate in SOMA Y-up frame.
        r_per_bone: Optional ``{soma_joint: (3, 3)}`` per-bone alignment matrices
            from ``frame_alignment.json``; used when *soma_t_pose_orient* is None
            so ``read_soma.py`` bone frames map identically onto EMR's link offsets.
        self_collision: Enable EMR capsule self-collision CBF (default True).
        floor: Enable EMR floor-contact constraints (default True).
        window_repair: Run EMR's optional 21-frame window spike repair.
        smooth_output: Run EMR's optional collision-safe Savitzky-Golay smoothing.
        urdf_path: Target G1 URDF (defaults to ``main_with_hand.urdf`` so output
            matches the 43-DoF ``soma_to_g1`` contract, zeroing Dex3 hand joints).

    Returns:
        Dict with ``q`` ``(T, 7 + n_urdf)`` in Pinocchio ``[xyz, xyzw, joints]``
        layout, ``root_pos`` ``(T, 3)``, ``root_wxyz`` ``(T, 4)``,
        ``joint_positions`` ``(T, n_urdf)``, ``joint_names``, ``frame_names``,
        ``frame_pose`` ``(T, F, 7)``, ``emr_result``, and ``timing``.
    """
    engine = get_emr_locomotion_retargeter(
        "unitree_g1",
        human_model="soma",
        self_collision=self_collision,
        floor=floor,
    )
    from emr.human.body import HumanMotion  # noqa: PLC0415
    from emr.human.soma import SOMA_JOINT_NAMES, SOMA_PARENTS, SOMA_UP  # noqa: PLC0415

    pos_src = np.asarray(soma_positions, dtype=np.float64)
    wxyz_src = np.asarray(soma_rotations_wxyz, dtype=np.float64)
    if pos_src.ndim == 2:
        pos_src = pos_src[None, :, :]
        wxyz_src = wxyz_src[None, :, :]
    T, J = pos_src.shape[:2]
    if J != len(SOMA_JOINT_NAMES):
        raise ValueError(f"Expected {len(SOMA_JOINT_NAMES)} SOMA joints, got {J}")

    R_w = np.asarray(r_world, dtype=np.float64)
    pos_zup = np.einsum("ij,tkj->tki", R_w, pos_src)
    rot_src = (
        R.from_quat(wxyz_src.reshape(-1, 4), scalar_first=True)
        .as_matrix()
        .reshape(T, J, 3, 3)
    )

    # Convert SOMA rotations into EMR's canonical T-pose orientation convention in
    # robot Z-up world frame.
    if soma_t_pose_orient is not None:
        t_orient = np.asarray(soma_t_pose_orient, dtype=np.float64)
        rot_canonical = np.einsum("tkij,kjl->tkil", rot_src, t_orient.transpose(0, 2, 1))
        rot_zup = np.einsum("ij,tkjl->tkil", R_w, rot_canonical)
    elif r_per_bone:
        # Map each EMR-tracked SOMA joint so that `rot_zup @ emr_rot_offset ==
        # R_w @ rot_src @ r_per_bone[soma_joint]`.
        rot_zup = np.einsum("ij,tkjl->tkil", R_w, rot_src)
        soma_idx = {name: i for i, name in enumerate(SOMA_JOINTS_ORDER)}
        for frame_spec in engine.config.frames:
            jname = frame_spec.rot_joint
            if jname in r_per_bone and jname in soma_idx:
                k = soma_idx[jname]
                corr = r_per_bone[jname] @ frame_spec.rot_offset_matrix().T
                rot_zup[:, k] = np.einsum("tij,jk->tik", rot_zup[:, k], corr)
    else:
        rot_zup = np.einsum("ij,tkjl->tkil", R_w, rot_src)

    if soma_rest_positions is not None:
        rest_pos = np.asarray(soma_rest_positions, dtype=np.float64)
        rest_ground = float(soma_rest_ground)
    else:
        rest_pos, rest_ground = _estimate_soma_rest_from_sequence(
            pos_zup, R_w, scale=source_to_robot_scale
        )

    motion = HumanMotion(
        human_model="soma",
        fps=float(fps),
        joint_names=SOMA_JOINT_NAMES,
        parents=np.asarray(SOMA_PARENTS, dtype=np.int64),
        positions=pos_zup,
        rotations=rot_zup,
        rest_positions=rest_pos,
        rest_up=SOMA_UP,
        rest_ground=rest_ground,
        floor_z=0.0,
    )

    emr_res = engine.retarget(motion)
    if window_repair and hasattr(engine, "repair"):
        emr_res = engine.repair(motion, emr_res)
    if smooth_output:
        emr_res = engine.smooth(emr_res)

    target_urdf = (
        Path(urdf_path) if urdf_path is not None else G1_URDF_DIR / "main_with_hand.urdf"
    )
    urdf_fk = get_urdf_fk(target_urdf, floating_base=True)

    emr_joint_idx = {n: i for i, n in enumerate(emr_res.joint_names)}
    q_urdf_joints = np.zeros((T, len(urdf_fk.joint_names)), dtype=np.float64)
    for col, jname in enumerate(urdf_fk.joint_names):
        if jname in emr_joint_idx:
            q_urdf_joints[:, col] = emr_res.dof_pos[:, emr_joint_idx[jname]]

    root_pos = np.asarray(emr_res.root_pos, dtype=np.float64)
    root_wxyz = np.asarray(emr_res.root_quat, dtype=np.float64)
    root_xyzw = root_wxyz[:, [1, 2, 3, 0]]
    q_pin = np.concatenate([root_pos, root_xyzw, q_urdf_joints], axis=-1)
    frame_pose = urdf_fk.forward_frames(
        q_urdf_joints, base_pos=root_pos, base_wxyz=root_wxyz
    )

    return {
        "q": q_pin,
        "root_pos": root_pos,
        "root_wxyz": root_wxyz,
        "joint_positions": q_urdf_joints,
        "joint_names": list(urdf_fk.joint_names),
        "frame_names": list(urdf_fk.frame_names),
        "frame_pose": frame_pose,
        "emr_result": emr_res,
        "timing": dict(emr_res.timing),
    }


__all__ = [
    "EMRMode",
    "SharpaMJCFFK",
    "URDFFK",
    "build_emr_object_inputs",
    "ensure_emr_environment",
    "get_emr_interaction_mesh_retargeter",
    "get_emr_locomotion_retargeter",
    "get_emr_sharpa_robot",
    "get_emr_teleop_hand_retargeter",
    "get_sharpa_mjcf_fk",
    "get_urdf_fk",
    "retarget_mano_sequence_to_sharpa",
    "retarget_soma_sequence_to_g1",
]
