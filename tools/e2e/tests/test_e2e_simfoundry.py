"""Exercise the integration with local upstream-format data, without model calls."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from tools.e2e import cli
from tools.e2e.config import load_config, update_stage_config
from tools.e2e.simfoundry import compile_scene
from tools.e2e.stages import (
    collect_stages,
    pilot_collection_stage,
    simulate_stages,
    train_expert_stages,
)
from tools.e2e.tests.test_e2e import Fixture


class SimFoundryTests(Fixture):
    def setUp(self):
        super().setUp()
        self.cfg = self.make_ready_config()
        self.result = self.cfg.host_path("bundle") / "result.npz"
        self.result.parent.mkdir(parents=True)
        self.placement = self.cfg.run_root / "vega_retarget_qa/tissue_box_simple_vega_sharpa_ik.npz"
        self.placement.parent.mkdir()
        self.scene = self.root / "scene with spaces"
        self.output = self.cfg.run_root / "simfoundry/fixed_scene.npz"
        self.scene.mkdir()
        for folder in ["s1_video/frames_subsampled_15", "s3_ground", "s4_frame", "s11_sim", "s12_physics"]:
            (self.scene / folder).mkdir(parents=True)
        for frame in ["frame_0001.png", "frame_0004.png"]:
            (self.scene / "s1_video/frames_subsampled_15" / frame).touch()
        (self.scene / "s3_ground/frame_selection.json").write_text('{"selected_idx": 1}')
        sf = np.eye(4)
        sf[:3, 3] = [1, 2, 3]
        np.save(self.scene / "s4_frame/image_1_cam2world.npy", sf)
        bundle = np.repeat(np.eye(4)[None], 4, axis=0)
        bundle[3, :3, 3] = [2, 0, 3]
        np.savez(self.result, camera_to_world_transform=bundle, camera_is_valid=[False] * 3 + [True])
        place = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        np.savez(self.placement, T_place=place, scene_scale=2.0, T_reduced_to_fixed=np.eye(4) * 99)
        self.info = self.scene / "s11_sim/scene_objects_info.json"
        self.info.write_text(
            json.dumps(
                {
                    "1": {"name": "iter_1", "model": "def", "category": "target", "friction": 1.0},
                    "2": {"name": "iter_2", "model": "abc", "category": "tray", "friction": 0.5},
                }
            )
        )
        self.poses = self.scene / "s12_physics/pb_scene_poses.json"
        self.poses.write_text(json.dumps({"iter_2": [[1, 3, 0], [0, 0, 1, 0]]}))
        self.urdf = self.scene / "s11_sim/objects/tray/abc/urdf/abc.urdf"
        self.urdf.parent.mkdir(parents=True)
        mesh = self.urdf.parent / "shape/collision/base.obj"
        mesh.parent.mkdir(parents=True)
        mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3\n")
        self.urdf.write_text(
            '<robot name="tray"><link name="root"><collision>'
            '<origin xyz=".1 0 0" rpy="0 0 1.570796326795"/>'
            '<geometry><mesh filename="shape/collision/base.obj" scale=".2 .3 .4"/></geometry></collision>'
            '<collision><geometry><box size=".1 .2 .05"/></geometry></collision></link></robot>'
        )
        self.kwargs = {
            "scene": self.scene,
            "result": self.result,
            "placement": self.placement,
            "output": self.output,
            "fixed": ["iter_2"],
            "scale": 0.5,
        }

    def run_cli(self, *args, expected=0):
        log = io.StringIO()
        with redirect_stderr(log), redirect_stdout(log):
            code = cli.main(["--config", str(self.cfg.path), *args])
        self.assertEqual(code, expected, log.getvalue())
        return log.getvalue()

    def test_dry_run_explicit_upstream_only(self):
        ordinary = self.run_cli("reconstruct", "--dry-run")
        self.assertNotIn("SimFoundry", ordinary)
        plan = self.run_cli("reconstruct", "--dry-run", "--simfoundry-repo", str(self.root))
        for fragment in [
            "A_reconstruction/run.sh",
            "--pipeline video",
            str(self.video),
            "1b,2,3,4,5,6,7,8,10,11,12",
            "simfoundry.inventory",
        ]:
            self.assertIn(fragment, plan)
        offline = self.run_cli("simfoundry", "--scene", str(self.scene), "--fixed", "iter_2", "--dry-run")
        self.assertNotIn("run.sh", offline)
        self.assertFalse(self.output.exists())
        self.assertFalse(load_config(self.cfg.path).stage("simfoundry"))

    def test_frame_scale_and_transform_order(self):
        meta = compile_scene(**self.kwargs)
        self.assertEqual(meta["frame"], 3)
        self.assertEqual(meta["fixed"], ["iter_2"])
        self.assertEqual(len(meta["parts"]), 2)
        np.testing.assert_allclose(meta["plane"], [0, 0, 1, -6])
        with np.load(self.output, allow_pickle=False) as data:
            # Mesh scale -> URDF origin -> settled xyzw -> shared camera
            # -> bundle scale -> reduced robot placement (never fixed URDF).
            np.testing.assert_allclose(
                data["v0"], [[0, 5.9, 6], [0.2, 5.9, 6], [0, 6.2, 6], [0, 5.9, 6.4]], atol=1e-6
            )
            self.assertEqual(data["f0"].shape, (4, 3))
            self.assertNotIn("v2", data)

    def test_ambiguous_inputs_fail_without_overwriting(self):
        compile_scene(**self.kwargs)
        old = self.output.read_bytes()
        for overrides, error in [
            ({"frame": 1}, "invalid Human2Sim camera"),
            ({"scale": float("nan")}, "positive"),
            ({"fixed": ["iter_1"]}, "missing settled"),
            ({"fixed": ["absent"]}, "select unique"),
            ({"table_bounds": [1, 2, 1, 2]}, "positive"),
        ]:
            with self.assertRaisesRegex(ValueError, error):
                compile_scene(**(self.kwargs | overrides))
        self.urdf.write_text(self.urdf.read_text().replace("</robot>", "<joint/></robot>"))
        with self.assertRaisesRegex(ValueError, "single-link"):
            compile_scene(**self.kwargs)
        self.assertEqual(self.output.read_bytes(), old)

    def test_reject_escaping_mesh(self):
        outside = self.root / "outside.obj"
        outside.touch()
        self.urdf.write_text(self.urdf.read_text().replace("shape/collision/base.obj", str(outside)))
        with self.assertRaisesRegex(ValueError, "escapes"):
            compile_scene(**self.kwargs)

    def test_frame_count_mismatch_needs_explicit_correspondence(self):
        (self.scene / "s1_video/frames_all").mkdir()
        with self.assertRaisesRegex(ValueError, "frame counts"):
            compile_scene(**self.kwargs)
        self.assertEqual(compile_scene(**self.kwargs, frame=3)["frame"], 3)

    def test_inventory_resume_and_failed_compile_do_not_activate(self):
        for _ in range(2):
            log = self.run_cli("simfoundry", "--scene", str(self.scene))
            self.assertIn("iter_2: tray", log)
        self.run_cli("simfoundry", "--scene", str(self.scene), "--fixed", "absent", expected=2)
        self.assertFalse(load_config(self.cfg.path).stage("simfoundry"))
        self.assertFalse(self.output.exists())

    def test_compile_activate_consume_and_disable(self):
        mesh = self.result.parent / "scene_collision_mesh.obj"
        mesh.write_text("legacy")
        self.run_cli("simfoundry", "--scene", str(self.scene))
        self.assertFalse(load_config(self.cfg.path).stage("simfoundry"))
        self.run_cli(
            "simfoundry",
            "--scene",
            str(self.scene),
            "--fixed",
            "iter_2",
            "--scale",
            "0.5",
            "--table-bounds",
            "-1",
            "-1",
            "1",
            "1",
        )
        cfg = load_config(self.cfg.path)
        self.assertTrue(cfg.stage("simfoundry")["enabled"])
        with np.load(self.output, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            self.assertEqual(len(meta["parts"]), 3)
            self.assertIsNone(meta["plane"])
        checkpoint = self.root / "policy.safetensors"
        checkpoint.write_bytes(b"stub")
        cfg = update_stage_config(cfg, "collect", {}, inputs={"rl_checkpoint": checkpoint})
        stages = [
            simulate_stages(cfg, "vega", rl_backend="virtuoso")[0],
            train_expert_stages(cfg, "vega", rl_backend="virtuoso", max_iterations=64, num_envs=1)[0],
            pilot_collection_stage(cfg),
            next(s for s in collect_stages(cfg) if "scripts/export_rollouts.py" in s.commands[0].argv),
        ]
        for stage in stages:
            command = " ".join(stage.commands[0].argv)
            self.assertIn(str(self.output), command)
            self.assertIn(self.output, stage.inputs)
            self.assertNotIn(str(mesh), command)
        self.placement.write_bytes(b"new retarget")
        with self.assertRaisesRegex(ValueError, "Recompile"):
            simulate_stages(cfg, "vega", rl_backend="virtuoso")
        self.run_cli("simfoundry", "--disable")
        default = simulate_stages(load_config(cfg.path), "vega", rl_backend="virtuoso")[0]
        self.assertIn(mesh, default.inputs)
        self.assertNotIn(self.output, default.inputs)
