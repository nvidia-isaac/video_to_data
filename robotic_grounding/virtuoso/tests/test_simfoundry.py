# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU integration from the SimFoundry file convention to actual MuJoCo contacts."""

import json
from pathlib import Path

import mujoco
import newton
import numpy as np
import pytest
import trimesh
import warp as wp
from virtuoso.schema import SceneSpec, SimConfig
from virtuoso.sim.mujoco_warp import _solver_options
from virtuoso.sim.simfoundry import add_fixed_scene


@pytest.mark.parametrize(
    "finite,warp_backend",
    [
        (True, False),
        (False, False),
        pytest.param(True, True, marks=pytest.mark.slow),
    ],
)
def test_placed_tray_is_open_and_has_a_separate_support(tmp_path, monkeypatch, finite, warp_backend):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from tools.e2e.simfoundry import compile_scene

    # 12 mm base and four raised rims. A single convex hull would fill the cavity.
    info = {"name": "iter_2", "category": "tray", "model": "abc", "friction": 0.47}
    sim = tmp_path / "s11_sim"
    urdf = sim / "objects/tray/abc/urdf/abc.urdf"
    urdf.parent.mkdir(parents=True)
    (sim / "scene_objects_info.json").write_text(json.dumps({"2": info}))
    pieces = [
        ("0 0 .006", ".20 .16 .012"),
        (".095 0 .036", ".01 .16 .048"),
        ("-.095 0 .036", ".01 .16 .048"),
        ("0 .075 .036", ".18 .01 .048"),
        ("0 -.075 .036", ".18 .01 .048"),
    ]
    # Stage 11 exports unit-bounds convex OBJs and per-axis scales.
    mesh = urdf.parent / "shape/collision/cube.obj"
    mesh.parent.mkdir(parents=True)
    trimesh.creation.box().export(mesh)
    collisions = "".join(
        f'<collision><origin xyz="{xyz}"/><geometry>'
        f'<mesh filename="shape/collision/cube.obj" scale="{size}"/>'
        "</geometry></collision>"
        for xyz, size in pieces
    )
    urdf.write_text(f'<robot name="tray"><link name="base">{collisions}</link></robot>')
    poses = tmp_path / "s12_physics/pb_scene_poses.json"
    poses.parent.mkdir()
    poses.write_text(json.dumps({"iter_2": [[0, 0, 0], [0, 0, 0, 1]]}))
    (tmp_path / "s4_frame").mkdir()
    np.save(tmp_path / "s4_frame/image_0_cam2world.npy", np.eye(4))
    result, placement, archive = (tmp_path / s for s in ("result.npz", "ik.npz", "fixed.npz"))
    np.savez(result, camera_to_world_transform=np.eye(4)[None], camera_is_valid=[True])
    place = np.eye(4)
    place[:3, 3] = [0.4, -0.1, 0.25]
    np.savez(placement, T_place=place, scene_scale=1.0)
    compile_scene(
        scene=tmp_path,
        fixed=["iter_2"],
        frame=0,
        result=result,
        placement=placement,
        output=archive,
        table_bounds=[-0.3, -0.2, 0.3, 0.2] if finite else None,
    )

    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=-9.81)
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.4, -0.1, 0.4), wp.quat_identity()))
        builder.add_shape_box(body=body, hx=0.015, hy=0.015, hz=0.015)
        add_fixed_scene(builder, archive, 0.9)
        cfg = SimConfig(device="cpu", num_envs=1)
        options = _solver_options(cfg, SceneSpec(simfoundry_scene=archive, ground_plane=False))
        world = builder.finalize()
        solver = newton.solvers.SolverMuJoCo(world, use_mujoco_cpu=not warp_backend, **options)
        if warp_backend:
            current, nxt, control = world.state(), world.state(), world.control()
            contacts = newton.Contacts(
                rigid_contact_max=solver.get_max_contact_count(),
                soft_contact_max=0,
                device="cpu",
                requested_attributes={"force"},
            )
            for _ in range(round(1.0 / cfg.sim_dt)):
                solver.step(current, nxt, control, contacts, cfg.sim_dt)
                current, nxt = nxt, current
            assert current.body_q.numpy()[body, 2] == pytest.approx(0.277, abs=0.002)
            return
    model = solver.mj_model
    model.opt.timestep = cfg.sim_dt
    assert model.ngeom == 7  # free box + support + five convex parts
    assert np.count_nonzero(np.isclose(model.geom_friction[:, 0], 0.47)) == 5

    def drop(x):
        data = mujoco.MjData(model)
        data.qpos[:3] = [x, -0.1, 0.40]
        data.qpos[3:7] = [1, 0, 0, 0]
        mujoco.mj_step(model, data, nstep=int(1.0 / model.opt.timestep))
        return data.qpos[2]

    assert drop(0.4) == pytest.approx(0.25 + 0.012 + 0.015, abs=0.002)
    assert drop(0.6) == pytest.approx(0.25 + 0.015, abs=0.002)
    beyond = drop(0.8)
    if finite:
        assert beyond < 0
    else:
        assert beyond == pytest.approx(0.25 + 0.015, abs=0.002)
