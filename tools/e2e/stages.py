"""Stage definitions and internal command construction for ``run_e2e.sh``."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import RECONSTRUCTION_BUNDLE_FILES, REPO_ROOT, E2EConfig
from .runner import Command, Stage, fingerprint

RECONSTRUCTION_ROOT = REPO_ROOT / "reconstruction"
ROBOTIC_ROOT = REPO_ROOT / "robotic_grounding"
FLASH_CHORD_ROOT = ROBOTIC_ROOT / "flash_chord"
VIRTUOSO_ROOT = ROBOTIC_ROOT / "virtuoso"
FLASH_CHORD_RUNNER = FLASH_CHORD_ROOT / "docker" / "run.sh"
WORKFLOW_RUNNER = ROBOTIC_ROOT / "workflow" / "run.sh"
CANONICAL_TOOLS = ROBOTIC_ROOT / "groot_finetune" / "tools"
CANONICAL_EVAL = ROBOTIC_ROOT / "groot_finetune" / "closed_loop" / "run_eval.sh"
REPOSITORY_ASSETS_DIR = (
    ROBOTIC_ROOT / "source/robotic_grounding/robotic_grounding/assets"
)
REPOSITORY_HUMAN_MOTION_DATA = REPOSITORY_ASSETS_DIR / "human_motion_data"
CONTAINER_REPOSITORY_HUMAN_MOTION_DATA = Path(
    "/workspace/video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data"
)
OPEN_LOOP_EVAL_BOOTSTRAP = (
    "import logging, runpy; "
    "logging.basicConfig(level=logging.INFO, force=True); "
    "runpy.run_path('gr00t/eval/open_loop_eval.py', run_name='__main__')"
)


def _command(
    argv: Iterable[str | Path],
    *,
    cwd: Path,
    label: str,
    env: dict[str, str] | None = None,
) -> Command:
    return Command(tuple(str(value) for value in argv), cwd, label, env or {})


def _container_command(
    config: E2EConfig,
    argv: Iterable[str | Path],
    *,
    label: str,
    workdir: str = "/workspace/video_to_data/robotic_grounding",
) -> Command:
    prefix: list[str | Path] = [
        WORKFLOW_RUNNER,
        "e2e-run",
        str(config.runtime["image_version"]),
        str(config.runtime["gpu"]),
        "--run-data",
        config.run_root,
    ]
    if config.has_input("mano_dir"):
        prefix.extend(("--mano-dir", config.input_path("mano_dir")))
    if config.has_input("rl_checkpoint"):
        prefix.extend(("--checkpoint", config.input_path("rl_checkpoint")))
    prefix.extend(("--workdir", workdir, "--recreate-on-mount-change", "--"))
    return _command((*prefix, *argv), cwd=ROBOTIC_ROOT, label=label)


def _container_env(config: E2EConfig) -> list[str]:
    return [
        "env",
        f"HUMAN_MOTION_DATA_DIR={config.container_path('human_motion_data')}",
        f"ROBOTIC_GROUNDING_INTERMEDIATE_DIR={config.container_path('run_root') / 'intermediate'}",
    ]


def _uv_env_python(config: E2EConfig, env_name: str) -> Path:
    return config.uv_env_root / env_name / "bin" / "python"


def _uv_runtime_env(config: E2EConfig) -> dict[str, str]:
    return {
        "V2D_RUNTIME": "uv",
        "V2D_UV_ENV_ROOT": str(config.uv_env_root),
    }


def _uv_emr_env(config: E2EConfig) -> dict[str, str]:
    cluster_root = config.uv_env_root.parent
    return {
        "HUMAN_MOTION_DATA_DIR": str(config.host_path("human_motion_data")),
        "ROBOTIC_GROUNDING_INTERMEDIATE_DIR": str(config.run_root / "intermediate"),
        "JAX_PLATFORMS": "cpu",
        "JAX_ENABLE_X64": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
        "EMR_ASSETS_DIR": str(cluster_root / "repos" / "EMR" / "assets"),
        "EMR_CACHE_DIR": str(cluster_root / "emr_cache"),
    }


def _virtuoso_command(
    config: E2EConfig,
    argv: Iterable[str | Path],
    *,
    label: str,
) -> Command:
    gpu = str(config.runtime["gpu"])
    return _command(
        ("uv", "run", "python", *argv),
        cwd=VIRTUOSO_ROOT,
        label=label,
        env={
            "CUDA_VISIBLE_DEVICES": gpu,
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
    )


def _flash_chord_command(
    config: E2EConfig,
    argv: Iterable[str | Path],
    *,
    label: str,
) -> Command:
    gpu = str(config.runtime["gpu"])
    if config.runtime_backend == "uv":
        return _command(
            ("uv", "run", "--extra", "train", "python", *argv),
            cwd=FLASH_CHORD_ROOT,
            label=label,
            env={
                "CUDA_VISIBLE_DEVICES": gpu,
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
            },
        )
    image_version = str(config.runtime["image_version"])
    return _command(
        (
            "docker",
            "run",
            "--rm",
            "--runtime=nvidia",
            "--gpus",
            f"device={gpu}",
            "-e",
            "MUJOCO_GL=egl",
            "-e",
            "PYOPENGL_PLATFORM=egl",
            "-v",
            f"{FLASH_CHORD_ROOT}:/workspace",
            "-v",
            f"{config.run_root}:/workspace/e2e",
            "-v",
            f"{REPOSITORY_ASSETS_DIR}:/v2d/assets:ro",
            f"flash_chord:{image_version}",
            "python",
            *argv,
        ),
        cwd=FLASH_CHORD_ROOT,
        label=label,
    )


def _motion_partition_relative(workflow: Mapping[str, Any], robot_name: str) -> Path:
    """Return the canonical partition path relative to human_motion_data."""
    sequence = str(workflow["sequence_id"])
    return (
        Path("ego_recon/processed")
        / f"sequence_id={sequence}"
        / f"robot_name={robot_name}"
    )


def _motion_partition_host(config: E2EConfig, robot_name: str) -> Path:
    sequence = str(config.workflow["sequence_id"])
    return (
        config.processed_path() / f"sequence_id={sequence}" / f"robot_name={robot_name}"
    )


def setup_stages(
    config: E2EConfig,
    *,
    skip_reconstruction: bool = False,
) -> list[Stage]:
    """Build setup stages for reconstruction and robotic-grounding runtimes."""
    weight_command = [
        "bash",
        "scripts/download_ego_reconstruction_weights.sh",
        "--mode",
        "vidihand_sam3",
    ]

    if config.runtime_backend == "uv":
        uv_env = _uv_runtime_env(config)
        uv_env["V2D_CLUSTER_ROOT"] = str(config.uv_env_root.parent)
        uv_setup_args: tuple[str, ...] = (
            (
                "bash",
                "scripts/setup_cluster_uv.sh",
                "v2d_host",
                "v2d_task_library_loader",
                "v2d_retarget_emr",
            )
            if skip_reconstruction
            else ("bash", "scripts/setup_cluster_uv.sh")
        )
        uv_commands: list[Command] = [
            _command(
                uv_setup_args,
                cwd=RECONSTRUCTION_ROOT,
                label="provision isolated uv virtualenvs",
                env=uv_env,
            )
        ]
        if not skip_reconstruction:
            weight_env = dict(uv_env)
            weight_env["PYTHON"] = str(_uv_env_python(config, "v2d_host"))
            uv_commands.append(
                _command(
                    tuple(weight_command),
                    cwd=RECONSTRUCTION_ROOT,
                    label="download ViDiHand2 + SAM 3.1 + GenIA reconstruction weights",
                    env=weight_env,
                )
            )
        stages = [
            Stage(
                "setup.uv-environments",
                tuple(uv_commands),
                inputs=(config.input_path("mano_dir"),),
                description="provision isolated uv environments and reconstruction weights",
            )
        ]
        if config.rl_backend == "flash_chord":
            stages.append(
                Stage(
                    "setup.flash-chord",
                    (
                        _command(
                            ("uv", "sync", "--frozen", "--extra", "train", "--extra", "dev"),
                            cwd=FLASH_CHORD_ROOT,
                            label="sync FlashCHORD uv environment",
                        ),
                    ),
                    inputs=(config.input_path("mano_dir"),),
                    description="provision the local FlashCHORD uv environment",
                )
            )
        elif config.rl_backend == "virtuoso":
            stages.append(
                Stage(
                    "setup.virtuoso",
                    (
                        _command(
                            ("uv", "sync", "--extra", "dev"),
                            cwd=VIRTUOSO_ROOT,
                            label="sync standalone Virtuoso uv environment",
                        ),
                    ),
                    inputs=(config.input_path("mano_dir"),),
                    description="provision the standalone Virtuoso uv environment",
                )
            )
        return stages

    reconstruction_host = Stage(
        "setup.reconstruction-host",
        (
            _command(
                ("bash", "scripts/install_ego_reconstruction_packages.sh"),
                cwd=RECONSTRUCTION_ROOT,
                label="install reconstruction host wrappers",
            ),
            _command(
                (
                    "bash",
                    "scripts/build_ego_reconstruction_packages.sh",
                    "--mode",
                    "vidihand_sam3",
                ),
                cwd=RECONSTRUCTION_ROOT,
                label="build ViDiHand2 + SAM 3.1 + GenIA reconstruction images",
            ),
            _command(
                tuple(weight_command),
                cwd=RECONSTRUCTION_ROOT,
                label="download reconstruction weights",
            ),
        ),
        inputs=(config.input_path("mano_dir"),),
        description="install host wrappers, build reconstruction images, and fetch weights",
    )
    loader = Stage(
        "setup.reconstruction-loader",
        (
            _command(
                (
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-e",
                    "modules/v2d_task_library_loader/docker",
                ),
                cwd=RECONSTRUCTION_ROOT,
                label="install loader host wrapper",
            ),
            _command(
                (
                    sys.executable,
                    "modules/v2d_task_library_loader/docker/build.py",
                ),
                cwd=RECONSTRUCTION_ROOT,
                label="build reconstruction loader image",
            ),
        ),
        inputs=(config.input_path("mano_dir"),),
        description="install and build the reconstruction loader required by retargeting",
    )
    robotic_grounding = Stage(
        "setup.robotic-grounding",
        (
            _command(
                (
                    WORKFLOW_RUNNER,
                    "build",
                    str(config.runtime["image_version"]),
                    str(config.runtime["gpu"]),
                ),
                cwd=ROBOTIC_ROOT,
                label="build the Robotic Grounding image",
            ),
            _container_command(
                config, ("true",), label="start or reuse the E2E container"
            ),
        ),
        inputs=(config.input_path("mano_dir"),),
        description="build and start the reusable Robotic Grounding container",
    )
    stages = [loader, robotic_grounding] if skip_reconstruction else [
        reconstruction_host,
        loader,
        robotic_grounding,
    ]
    if config.rl_backend == "flash_chord":
        stages.append(
            Stage(
                "setup.flash-chord",
                (
                    _command(
                        (
                            FLASH_CHORD_RUNNER,
                            "build",
                            str(config.runtime["image_version"]),
                            str(config.runtime["gpu"]),
                        ),
                        cwd=FLASH_CHORD_ROOT,
                        label="build the FlashCHORD image",
                    ),
                ),
                inputs=(config.input_path("mano_dir"),),
                description="build the FlashCHORD Newton/Warp RL image",
            )
        )
    elif config.rl_backend == "virtuoso":
        stages.append(
            Stage(
                "setup.virtuoso",
                (
                    _command(
                        ("uv", "sync", "--extra", "dev"),
                        cwd=VIRTUOSO_ROOT,
                        label="sync standalone Virtuoso uv environment",
                    ),
                ),
                inputs=(config.input_path("mano_dir"),),
                description="provision the standalone Virtuoso uv environment",
            )
        )
    return stages


def doctor_stages(config: E2EConfig) -> list[Stage]:
    """Build preflight stages that validate the configured E2E runtimes."""
    inputs: list[Path] = [config.input_path("mano_dir")]
    if config.has_input("isaac_groot_dir"):
        inputs.append(config.input_path("isaac_groot_dir"))

    if config.runtime_backend == "uv":
        checks: list[Command] = [
            _command(("git", "lfs", "fsck"), cwd=REPO_ROOT, label="verify Git LFS objects"),
            _command(("nvidia-smi",), cwd=REPO_ROOT, label="verify NVIDIA GPU"),
            _command(("uv", "--version"), cwd=REPO_ROOT, label="verify uv CLI"),
            _command(
                (
                    _uv_env_python(config, "v2d_host"),
                    "-c",
                    (
                        "from v2d.docker.container import resolve_runtime; "
                        "from v2d.sam3.docker.run_video_to_masks import run_video_to_masks; "
                        "from v2d.vidihand.docker.run_vidihand import run_vidihand; "
                        "print('v2d_host OK')"
                    ),
                ),
                cwd=RECONSTRUCTION_ROOT,
                label="verify v2d_host uv environment",
                env=_uv_runtime_env(config),
            ),
            _command(
                (
                    _uv_env_python(config, "v2d_task_library_loader"),
                    "-c",
                    "from v2d.task_library_loader.lib import run_loader; print('loader uv OK')",
                ),
                cwd=RECONSTRUCTION_ROOT,
                label="verify v2d_task_library_loader uv environment",
                env=_uv_runtime_env(config),
            ),
            _command(
                (
                    _uv_env_python(config, "v2d_retarget_emr"),
                    "-c",
                    "import emr, frax, elastiqp; print('v2d_retarget_emr OK')",
                ),
                cwd=ROBOTIC_ROOT,
                label="verify v2d_retarget_emr uv environment",
                env=_uv_emr_env(config),
            ),
        ]
        if config.rl_backend == "flash_chord":
            checks.append(
                _command(
                    (
                        "uv",
                        "run",
                        "--extra",
                        "train",
                        "python",
                        "-c",
                        "import flash_chord, newton, warp, jax; print('FlashCHORD uv OK')",
                    ),
                    cwd=FLASH_CHORD_ROOT,
                    label="verify FlashCHORD uv environment",
                )
            )
        elif config.rl_backend == "virtuoso":
            checks.append(
                _command(
                    (
                        "uv",
                        "run",
                        "python",
                        "-c",
                        "import virtuoso, newton, warp, jax; print('Virtuoso uv OK')",
                    ),
                    cwd=VIRTUOSO_ROOT,
                    label="verify standalone Virtuoso uv environment",
                )
            )
        if config.has_input("isaac_groot_dir"):
            checks.append(
                _command(
                    ("uv", "run", "python", "--version"),
                    cwd=config.input_path("isaac_groot_dir"),
                    label="verify Isaac-GR00T environment",
                )
            )
        return [
            Stage(
                "doctor",
                tuple(checks),
                inputs=tuple(inputs),
                description="validate local tools, inputs, GPU, and isolated uv runtimes",
            )
        ]

    docker_checks: list[Command] = [
        _command(("git", "lfs", "fsck"), cwd=REPO_ROOT, label="verify Git LFS objects"),
        _command(("nvidia-smi",), cwd=REPO_ROOT, label="verify NVIDIA GPU"),
        _command(("docker", "version"), cwd=REPO_ROOT, label="verify Docker daemon"),
        _command(
            ("docker", "image", "inspect", "v2d_task_library_loader:latest"),
            cwd=REPO_ROOT,
            label="verify the reconstruction loader image",
        ),
        _container_command(
            config,
            (
                "python",
                "-c",
                "import msgpack_numpy, zmq; print('IsaacLab E2E dependencies OK')",
            ),
            label="verify the mounted Isaac Lab container",
        ),
        _container_command(
            config,
            (
                "emr-python",
                "-c",
                "import emr, frax, elastiqp; print('EMR retarget dependencies OK')",
            ),
            label="verify the EMR retargeting environment inside Robotic Grounding",
        ),
    ]
    if config.rl_backend == "flash_chord":
        docker_checks.append(
            _command(
                (
                    "docker",
                    "image",
                    "inspect",
                    f"flash_chord:{config.runtime['image_version']}",
                ),
                cwd=REPO_ROOT,
                label="verify the FlashCHORD Docker image",
            )
        )
    elif config.rl_backend == "virtuoso":
        docker_checks.append(
            _command(
                (
                    "uv",
                    "run",
                    "python",
                    "-c",
                    "import virtuoso, newton, warp, jax; print('Virtuoso uv OK')",
                ),
                cwd=VIRTUOSO_ROOT,
                label="verify standalone Virtuoso uv environment",
            )
        )
    if config.has_input("isaac_groot_dir"):
        docker_checks.append(
            _command(
                ("uv", "run", "python", "--version"),
                cwd=config.input_path("isaac_groot_dir"),
                label="verify Isaac-GR00T environment",
            )
        )
    return [
        Stage(
            "doctor",
            tuple(docker_checks),
            inputs=tuple(inputs),
            description="validate local tools, inputs, GPU, Docker, mounts, and runtimes",
        )
    ]


def reconstruct_stages(config: E2EConfig) -> list[Stage]:
    """Build stages that reconstruct and validate an input video."""
    output = config.host_path("reconstruction")
    workflow = config.workflow
    parameters = config.stage("reconstruct")
    bundle = config.host_path("bundle")
    python_exe: str | Path = (
        _uv_env_python(config, "v2d_host")
        if config.runtime_backend == "uv"
        else sys.executable
    )
    argv: list[str | Path] = [
        python_exe,
        "modules/v2d_pipelines/run_ego_reconstruction.py",
        "--video",
        config.input_path("video"),
        "--object_prompt",
        str(workflow["object_prompt"]),
        "--output_dir",
        output,
        "--reference_frame",
        "0",
        "--point2pose_weights",
        "data/weights/point2pose",
        "--undistort",
        "--hand_tracking",
        "vidihand",
        "--segmentation_backend",
        "sam3",
        "--run_slam",
        "--run_gravity_alignment",
    ]
    stage_inputs: list[Path] = [config.input_path("video")]
    if config.has_input("mano_dir"):
        mano_dir = config.input_path("mano_dir")
        argv.extend(("--mano_weights", mano_dir))
        stage_inputs.append(mano_dir)
    if config.has_input("object_mesh"):
        object_mesh = config.input_path("object_mesh")
        argv.extend(("--object_mesh", object_mesh))
        stage_inputs.append(object_mesh)
        if bool(parameters.get("skip_object_scale_estimation", False)):
            argv.append("--skip_object_scale_estimation")
    egomatrix = not parameters.get("run_gsplat_refinement", False)
    if egomatrix:
        for name, default in (("egomatrix_coarse_steps", 45), ("egomatrix_local_steps", 1000)):
            argv.extend((f"--{name}", str(parameters.get(name, default))))
        for name in ("haco_npz", "haco_root"):
            if parameters.get(name):
                contact = config.input_path(name)
                argv.extend((f"--{name}", contact))
                stage_inputs.append(contact)
    else:
        argv.append("--run_gsplat_refinement")
    run_static_scene = bool(parameters.get("run_static_scene", False))
    if run_static_scene:
        argv.append("--run_static_scene")
        if parameters.get("gw_rasterizer"):
            argv.extend(("--gw_rasterizer", str(parameters["gw_rasterizer"])))
        if parameters.get("gw_iterations") is not None:
            argv.extend(("--gw_iterations", str(int(parameters["gw_iterations"]))))
        if bool(parameters.get("gw_use_pam", False)):
            argv.append("--gw_use_pam")
        if bool(parameters.get("gw_difix_enhance", False)):
            argv.append("--gw_difix_enhance")
    argv.append("--export_threejs_result")
    if bool(parameters.get("dev", False)):
        argv.append("--dev")
    stage_outputs = [
        bundle / "result.npz",
        bundle / "mesh.obj",
        bundle / "manifest.json",
        bundle / "threejs_scene/index.html",
    ]
    if egomatrix:
        stage_outputs.append(bundle / "contacts.npz")
    if run_static_scene:
        stage_outputs.extend(
            (
                bundle / "scene_mesh.ply",
                bundle / "scene_mesh.obj",
                bundle / "scene_collision_mesh.obj",
            )
        )
    command = _command(
        argv,
        cwd=RECONSTRUCTION_ROOT,
        label="reconstruct the egocentric video with " + ("EgoMatrix" if egomatrix else "2DGS"),
        env=_uv_runtime_env(config) if config.runtime_backend == "uv" else None,
    )
    return [
        Stage(
            "reconstruct",
            (command,),
            inputs=tuple(stage_inputs),
            outputs=tuple(stage_outputs),
            description="produce the ViPE4D SLAM- and gravity-aligned reconstruction bundle",
        )
    ]


def _simfoundry_paths(config: E2EConfig) -> tuple[Path, Path, Path]:
    sequence = config.workflow["sequence_id"]
    return (
        config.host_path("bundle") / "result.npz",
        config.run_root / "vega_retarget_qa" / f"{sequence}_vega_sharpa_ik.npz",
        config.run_root / "simfoundry" / "fixed_scene.npz",
    )


def simfoundry_signature(config: E2EConfig) -> list[str]:
    """Bind a compiled world to the exact bundle, retarget and collision archive."""
    return [fingerprint(path)["sha256"] for path in _simfoundry_paths(config)]


def simfoundry_stages(
    config: E2EConfig, *, repo: Path | None = None, scene: Path | None = None,
    fixed: Sequence[str] = (), source_frame: int | None = None, scale: float = 1.0,
    table_bounds: Sequence[float] | None = None,
) -> list[Stage]:
    """Generate or reuse an upstream scene, then optionally compile selected props."""
    result, placement, output = _simfoundry_paths(config)
    root = output.parent
    if repo and scene:
        raise ValueError("choose either --repo or --scene")
    scene = scene.expanduser().resolve() if scene else root / "source"
    info = scene / "s11_sim/scene_objects_info.json"
    poses = scene / "s12_physics/pb_scene_poses.json"
    stages = []
    if repo:
        repo = repo.expanduser().resolve()
        launcher = repo / "scripts/pipeline/A_reconstruction/run.sh"
        video = config.input_path("video")
        commands = []
        upstream_video = video
        if video.name == "scene.mp4":
            # Stage 1b copies the input by basename and transcodes to scene.mp4.
            # Give it a distinct input name so ffmpeg never writes over its input.
            upstream_video = root / "human2sim_input.mp4"
            commands.extend((
                _command(("mkdir", "-p", root), cwd=REPO_ROOT, label="prepare SimFoundry workspace"),
                _command(("ln", "-sfnT", video, upstream_video), cwd=REPO_ROOT, label="alias scene.mp4"),
            ))
        # The upstream runner switches mamba envs itself. Do not pull its GPU
        # stack into V2D or the standalone Virtuoso environment.
        command = _command(
            ("bash", launcher, "--pipeline", "video", "--root-dir", root,
             "--scene-name", scene.name, "--video-fpath", upstream_video,
             "--include", "1b,2,3,4,5,6,7,8,10,11,12", "--", "visualize=false"),
            cwd=repo, label="run SimFoundry video reconstruction through physics settling",
            env={"CUDA_VISIBLE_DEVICES": str(config.runtime["gpu"])},
        )
        stages.append(Stage(
            "simfoundry.generate", (*commands, command,),
            inputs=(launcher, repo / "scripts/cfg/real2sim_cfg.yaml", video),
            outputs=(info, poses, scene / "s4_frame", scene / "s11_sim/objects"),
            description="generate rigid assets with SimFoundry (may use remote VLMs)",
        ))

    argv = [sys.executable, "-m", "tools.e2e.simfoundry", "--scene", scene]
    if not fixed:
        stages.append(Stage(
            "simfoundry.inventory",
            (_command(argv, cwd=REPO_ROOT, label="list available props and instance names"),),
            inputs=(info,), description="inspect SimFoundry objects without enabling collisions",
        ))
        return stages
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("--scale must be finite and positive")
    argv.extend(("--result", result, "--placement", placement, "--output", output,
                 "--scale", str(scale), "--fixed", *fixed))
    if source_frame is not None:
        argv.extend(("--source-frame", str(source_frame)))
    if table_bounds is not None:
        argv.extend(("--table-bounds", *map(str, table_bounds)))
    if output.is_relative_to(scene):
        raise ValueError("--scene must point to the upstream scene directory, not the run root")
    stages.append(Stage(
        "simfoundry.compile",
        (_command(argv, cwd=REPO_ROOT, label="register fixed props in the Vega motion frame"),),
        inputs=(scene, info, poses, result, placement), outputs=(output,),
        description="compile selected stage 11 collision pieces at stage 12 settled poses",
    ))
    return stages


def _bundle_static_collision_mesh(config: E2EConfig) -> Path | None:
    """Resolve the active static collision mesh from manifest.json, never stale disk files."""
    bundle = config.host_path("bundle")
    manifest_path = bundle / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        static_scene = manifest.get("static_scene")
        if not isinstance(static_scene, dict):
            return None
        rel = static_scene.get("collision_mesh")
        if not rel or not isinstance(rel, str):
            return None
        candidate = (bundle / rel).resolve()
        return candidate if candidate.is_file() else None
    # Legacy/minimal test bundles without manifest.json
    fallback = bundle / "scene_collision_mesh.obj"
    return fallback if fallback.is_file() else None


def _vega_placement_path(config: E2EConfig) -> Path | None:
    """Return authoritative placement.json if present, else the legacy Vega IK .npz sidecar."""
    qa_dir = config.run_root / "vega_retarget_qa"
    placement_json = qa_dir / "placement.json"
    if placement_json.is_file():
        return placement_json
    sequence = config.workflow["sequence_id"]
    ik_npz = qa_dir / f"{sequence}_vega_sharpa_ik.npz"
    if ik_npz.is_file():
        return ik_npz
    return None


def _virtuoso_scene(config: E2EConfig) -> tuple[list[str], tuple[Path, ...]]:
    active = config.stage("simfoundry")
    if active.get("enabled"):
        paths = _simfoundry_paths(config)
        if active["signature"] != simfoundry_signature(config):
            raise ValueError("SimFoundry scene, reconstruction or placement changed. Recompile with --force.")
        return ["--simfoundry-scene", str(paths[-1])], paths
    mesh = _bundle_static_collision_mesh(config)
    if mesh is None:
        return [], ()
    args = ["--static-scene-mesh", str(mesh)]
    inputs: list[Path] = [mesh]
    placement = _vega_placement_path(config)
    if placement is not None:
        args.extend(("--static-scene-placement", str(placement)))
        inputs.append(placement)
    return args, tuple(inputs)


def isaac_scene_usd_stage(config: E2EConfig) -> Stage | None:
    """Optional Isaac Lab unified scene USD generation via v2d_dataset.usd_export."""
    sf_active = bool(config.stage("simfoundry").get("enabled"))
    static_mesh = _bundle_static_collision_mesh(config)
    if not sf_active and static_mesh is None:
        return None
    bundle = config.host_path("bundle")
    sequence = str(config.workflow["sequence_id"])
    qa_dir = config.run_root / "vega_retarget_qa"
    placement = qa_dir / "placement.json"
    ik_npz = qa_dir / f"{sequence}_vega_sharpa_ik.npz"
    simfoundry_npz = config.run_root / "simfoundry" / "fixed_scene.npz"
    out_usd = config.run_root / "isaac_scene.usd"
    export_code = (
        "from pathlib import Path; "
        "import importlib; "
        "mod = None\n"
        "for name in ('v2d_dataset.usd_export', 'v2d.dataset.usd_export'):\n"
        "    try:\n"
        "        mod = importlib.import_module(name)\n"
        "        break\n"
        "    except ModuleNotFoundError:\n"
        "        pass\n"
        "if mod is None or not hasattr(mod, 'export_isaac_usd'):\n"
        "    print('[skip] isaac_scene.usd export (optional v2d_dataset.usd_export not installed)')\n"
        "else:\n"
        "    import inspect\n"
        f"    bundle_dir = Path({str(bundle)!r})\n"
        f"    out_path = Path({str(out_usd)!r})\n"
        f"    pl = Path({str(placement)!r})\n"
        f"    if not pl.is_file(): pl = Path({str(ik_npz)!r})\n"
        f"    sf = Path({str(simfoundry_npz)!r}) if {sf_active!r} else None\n"
        "    fn = mod.export_isaac_usd\n"
        "    sig = inspect.signature(fn)\n"
        "    kwargs = {}\n"
        "    for k, v in (('placement_path', pl if pl.is_file() else None), ('simfoundry_scene', sf)):\n"
        "        if v is not None and (k in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())):\n"
        "            kwargs[k] = v\n"
        "    fn(bundle_dir, out_path, **kwargs)\n"
        "    print(f'Wrote Isaac scene USD: {out_path}')\n"
    )
    python_exe: str | Path = (
        _uv_env_python(config, "v2d_host")
        if config.runtime_backend == "uv"
        else sys.executable
    )
    inputs: list[Path] = [bundle]
    if sf_active:
        inputs.append(simfoundry_npz)
    elif static_mesh is not None:
        inputs.append(static_mesh)
    return Stage(
        "scene.export_isaac_usd",
        (
            _command(
                (python_exe, "-c", export_code),
                cwd=REPO_ROOT,
                label="export unified Isaac Lab scene USD when v2d_dataset is installed",
                env=_uv_runtime_env(config) if config.runtime_backend == "uv" else None,
            ),
        ),
        inputs=tuple(inputs),
        outputs=(),
        description="emit optional unified isaac_scene.usd aligned to the Vega robot world",
    )


def _rollout_scene_inputs(config: E2EConfig) -> tuple[Path, ...]:
    if config.input_path("rl_checkpoint").suffix == ".safetensors":
        return _virtuoso_scene(config)[1]
    return ()


def import_reconstruction_stages(config: E2EConfig) -> list[Stage]:
    """Build the stage that imports a precomputed reconstruction bundle."""
    source = config.input_path("reconstruction_bundle")
    destination = config.host_path("bundle")
    command = _command(
        (
            sys.executable,
            "-m",
            "tools.e2e.import_reconstruction",
            "--source",
            source,
            "--destination",
            destination,
        ),
        cwd=REPO_ROOT,
        label="copy the validated reconstruction bundle into the active run",
    )
    return [
        Stage(
            "reconstruction.import",
            (command,),
            inputs=(source,),
            outputs=tuple(
                destination / relative for relative in RECONSTRUCTION_BUNDLE_FILES
            ),
            description="import a precomputed reconstruction bundle",
        )
    ]


def inspect_stages(config: E2EConfig) -> list[Stage]:
    """Build the stage that inspects an active reconstruction bundle."""
    bundle = config.host_path("bundle")
    return [
        Stage(
            "inspect.reconstruction",
            (
                _command(
                    (
                        sys.executable,
                        "-m",
                        "tools.e2e.inspect_reconstruction",
                        "--bundle",
                        bundle,
                    ),
                    cwd=REPO_ROOT,
                    label="validate and report the reconstruction bundle",
                ),
            ),
            inputs=(bundle,),
            outputs=(
                bundle / "result.npz",
                bundle / "mesh.obj",
                bundle / "manifest.json",
                bundle / "threejs_scene/index.html",
            ),
            description="verify the reconstruction bundle before manual Three.js review",
        )
    ]


def _embodiments(value: str) -> tuple[str, ...]:
    if value == "both":
        return ("floating", "vega")
    if value not in {"floating", "vega"}:
        raise ValueError(f"unsupported embodiment: {value}")
    return (value,)


def retarget_stages(
    config: E2EConfig,
    embodiment: str,
    *,
    force: bool = False,
) -> list[Stage]:
    """Build retargeting stages for the selected embodiment."""
    selected = _embodiments(embodiment)
    workflow = config.workflow
    sequence = str(workflow["sequence_id"])
    bundle_host = config.host_path("bundle")
    # Track the contact-refined MANO keypoints with EMR. Legacy imports
    # retain the retargeter's automatic mesh/keypoint selection.
    emr_args = ("--emr_mode", "keypoints") if (bundle_host / "contacts.npz").is_file() else ()
    loaded_host = config.host_path("loaded")
    processed_host = config.processed_path()
    use_uv = config.runtime_backend == "uv"
    bundle_runtime = bundle_host if use_uv else config.container_path("bundle")
    loaded_runtime = loaded_host if use_uv else config.container_path("loaded")
    processed_runtime = processed_host if use_uv else config.processed_path(container=True)
    run_root_runtime = config.run_root if use_uv else config.container_path("run_root")
    commands: list[Stage] = []

    def _retarget_command(
        argv: Iterable[str | Path],
        *,
        label: str,
        extra_env: dict[str, str] | None = None,
    ) -> Command:
        if use_uv:
            env = _uv_emr_env(config)
            if extra_env:
                env.update(extra_env)
            return _command(
                (_uv_env_python(config, "v2d_retarget_emr"), *argv),
                cwd=ROBOTIC_ROOT,
                label=label,
                env=env,
            )
        env_prefix = list(_container_env(config))
        if extra_env:
            for key, value in sorted(extra_env.items()):
                env_prefix.append(f"{key}={value}")
        return _container_command(
            config,
            (*env_prefix, "emr-python", *argv),
            label=label,
        )

    if "floating" in selected or "vega" in selected:
        loader_python: str | Path = (
            _uv_env_python(config, "v2d_host") if use_uv else sys.executable
        )
        prepare = Stage(
            "retarget.prepare",
            (
                _command(
                    ("mkdir", "-p", loaded_host, processed_host),
                    cwd=REPO_ROOT,
                    label="create run data layout",
                ),
                _command(
                    (
                        loader_python,
                        "-m",
                        "v2d.task_library_loader.docker.run_loader",
                        "--dataset",
                        "ego_recon",
                        "--output_dir",
                        loaded_host,
                        "--mano_model_dir",
                        config.input_path("mano_dir"),
                        "--human_motion_data_dir",
                        config.host_path("human_motion_data"),
                        "--dataset_root",
                        bundle_host,
                        "--result_subpath",
                        ".",
                        "--no_ground_align",
                        "--sequence_name",
                        sequence,
                        "--object_name",
                        sequence,
                        "--sequence_id",
                        sequence,
                        "--save",
                        *(("--overwrite_object_assets",) if force else ()),
                    ),
                    cwd=RECONSTRUCTION_ROOT,
                    label="load the reconstructed MANO and object data",
                    env=_uv_runtime_env(config) if use_uv else None,
                ),
            ),
            inputs=(bundle_host, config.input_path("mano_dir")),
            outputs=(loaded_host,),
            description="prepare and load the ego reconstruction dataset",
        )
        commands.append(prepare)
    if "floating" in selected:
        floating_video_dir_runtime = run_root_runtime / "floating_retarget_qa"
        floating = Stage(
            "retarget.floating",
            (
                _retarget_command(
                    (
                        "scripts/retarget/ego_recon_to_sharpa.py",
                        *emr_args,
                        "--input_dir",
                        loaded_runtime,
                        "--output_dir",
                        processed_runtime,
                        "--sequence_id",
                        sequence,
                        "--save",
                    ),
                    label="retarget to floating-hand Sharpa via EMR",
                ),
                _retarget_command(
                    (
                        "scripts/generate_rigid_urdfs.py",
                        "--dataset",
                        "ego_recon",
                    ),
                    label="generate rigid object assets",
                ),
                _retarget_command(
                    (
                        "scripts/retarget/vis_retargeted.py",
                        "--input_dir",
                        processed_runtime,
                        "--robot",
                        "sharpa_wave",
                        "--sequence_id",
                        sequence,
                        "--save_mp4",
                        "--mp4_dir",
                        floating_video_dir_runtime,
                    ),
                    label="render the floating-hand verification video",
                ),
            ),
            inputs=(loaded_host,),
            outputs=(
                _motion_partition_host(config, "sharpa_wave"),
                config.run_root / "floating_retarget_qa" / f"{sequence}.mp4",
            ),
            description=(
                "retarget and publish the floating-hand motion, assets, and verification video"
            ),
        )
        commands.append(floating)

    if "vega" in selected:
        vega_args: list[str | Path] = [
            "scripts/retarget/ego_recon_to_dexmate_sharpa.py",
            *emr_args,
            "--bundle_dir",
            bundle_runtime,
            "--loaded_dir",
            loaded_runtime,
            "--sequence_id",
            sequence,
            "--object_name",
            sequence,
            "--output_root",
            processed_runtime,
            "--artifact_dir",
            run_root_runtime / "vega_retarget_qa",
            *(("--reuse_object_assets",) if "floating" in selected else ()),
            "--save",
            "--video",
        ]
        commands.append(
            Stage(
                "retarget.vega",
                (
                    _retarget_command(
                        vega_args,
                        label="retarget to Vega/Dexmate Sharpa via EMR",
                        extra_env={
                            "PYTHONUNBUFFERED": "1",
                            "PYTHONFAULTHANDLER": "1",
                        },
                    ),
                ),
                inputs=(bundle_host, loaded_host),
                outputs=(
                    _motion_partition_host(config, "vega_sharpa"),
                    config.run_root / "vega_retarget_qa",
                ),
                description="retarget the reconstruction to the Vega whole-body embodiment",
            )
        )
        usd_stage = isaac_scene_usd_stage(config)
        if usd_stage is not None:
            commands.append(usd_stage)
    return commands


def simulate_stages(
    config: E2EConfig,
    embodiment: str,
    *,
    rl_backend: str | None = None,
) -> list[Stage]:
    """Build simulator smoke-test stages for the selected embodiment."""
    backend = rl_backend or config.rl_backend
    stages: list[Stage] = []
    for name in _embodiments(embodiment):
        robot_name = "sharpa_wave" if name == "floating" else "vega_sharpa"
        motion_rel = _motion_partition_relative(config.workflow, robot_name)
        motion_host = _motion_partition_host(config, robot_name)
        if backend == "virtuoso":
            if name != "vega":
                raise ValueError("virtuoso requires --embodiment vega")
            fps = int(config.workflow["fps"])
            scene_args, scene_inputs = _virtuoso_scene(config)
            scene_kwargs: list[str] = []
            idx = 0
            while idx < len(scene_args):
                flag = scene_args[idx]
                val = scene_args[idx + 1]
                if flag == "--simfoundry-scene":
                    scene_kwargs.append(f"simfoundry_scene={val!r}")
                elif flag == "--static-scene-mesh":
                    scene_kwargs.append(f"static_collision_mesh={val!r}")
                elif flag == "--static-scene-placement":
                    scene_kwargs.append(f"static_collision_placement={val!r}")
                idx += 2
            scene_kw = (", " + ", ".join(scene_kwargs)) if scene_kwargs else ""
            smoke_code = (
                "import numpy as np; "
                "from virtuoso.schema import SimConfig; "
                "from virtuoso.sim.mujoco_warp import MuJoCoWarpBackend; "
                "from virtuoso.tasks import load_motion_v1_task; "
                f"t = load_motion_v1_task({str(motion_host)!r}, fps={fps}, contract_path={str(config.host_path('embodiment_contract'))!r}{scene_kw}); "
                f"sim = MuJoCoWarpBackend(t, SimConfig(device='cuda:0', num_envs=1, fps={fps})); "
                "s, _ = sim.reset(first=True); "
                "sim.step(np.zeros_like(s.q)); sim.step(np.zeros_like(s.q)); sim.close(); print('Virtuoso sim OK')"
            )
            command = _virtuoso_command(
                config,
                ("-c", smoke_code),
                label=f"run the {name} standalone Virtuoso MuJoCo-Warp smoke",
            )
            stages.append(
                Stage(
                    f"simulate.{name}",
                    (command,),
                    inputs=(motion_host, *scene_inputs),
                    description=f"verify the {name} standalone Virtuoso MuJoCo-Warp scene builds and steps",
                )
            )
            continue

        if backend == "flash_chord":
            parquet_path = (
                motion_host
                if config.runtime_backend == "uv"
                else config.container_path("human_motion_data") / motion_rel
            )
            embodiment_overrides = (
                (
                    "embodiment=sharpa_hands",
                    "action=residual_hand_pose",
                    "collision=training",
                )
                if name == "floating"
                else (
                    "embodiment=dexmate_sharpa",
                    "action=residual_joint_position",
                    "collision=manipulation",
                )
            )
            command = _flash_chord_command(
                config,
                (
                    "scripts/debug/replay.py",
                    f"task.parquet='{parquet_path}'",
                    *embodiment_overrides,
                    "viewer.backend=null",
                    "viewer.num_frames=2",
                    "viewer.realtime=false",
                ),
                label=f"run the {name} FlashCHORD smoke",
            )
            stages.append(
                Stage(
                    f"simulate.{name}",
                    (command,),
                    inputs=(motion_host,),
                    description=f"verify the {name} FlashCHORD scene builds and steps",
                )
            )
            continue

        task = (
            "Sharpa-V2D-v0-Play"
            if name == "floating"
            else "VegaSharpa-WholeBody-Manip-v0"
        )
        command = _container_command(
            config,
            (
                *_container_env(config),
                "python",
                "scripts/rsl_rl/dummy_agent.py",
                "--headless",
                "--task",
                task,
                "--motion_file",
                motion_rel,
                "--num_envs",
                "1",
                "--max_steps",
                "2",
            ),
            label=f"run the {name} Isaac Lab smoke",
        )
        stages.append(
            Stage(
                f"simulate.{name}",
                (command,),
                inputs=(motion_host,),
                description=f"verify the {name} task registers and advances",
            )
        )
    return stages


def train_expert_stages(
    config: E2EConfig,
    embodiment: str,
    *,
    rl_backend: str | None = None,
    algo: str = "flash_sac",
    max_iterations: int,
    num_envs: int,
) -> list[Stage]:
    """Build source-expert training stages for the selected embodiment."""
    backend = rl_backend or config.rl_backend
    if backend == "virtuoso" and embodiment != "vega":
        raise ValueError("virtuoso requires --embodiment vega")
    stages: list[Stage] = []
    for name in _embodiments(embodiment):
        robot_name = "sharpa_wave" if name == "floating" else "vega_sharpa"
        motion_rel = _motion_partition_relative(config.workflow, robot_name)
        motion_host = _motion_partition_host(config, robot_name)
        output_host = config.run_root / "train_expert" / name
        output_container = config.container_path("run_root") / "train_expert" / name

        if backend == "virtuoso":
            output_host = output_host / "virtuoso"
            fps = int(config.workflow["fps"])
            argv: list[str | Path] = [
                "scripts/train.py",
                "--parquet",
                motion_host,
                "--output-dir",
                output_host,
                "--contract",
                config.host_path("embodiment_contract"),
                "--fps",
                str(fps),
                "--num-envs",
                str(num_envs),
                "--iterations",
                str(max_iterations),
                "--device",
                "cuda:0",
            ]
            scene_args, scene_inputs = _virtuoso_scene(config)
            argv.extend(scene_args)
            command = _virtuoso_command(
                config,
                argv,
                label=f"train the {name} source expert with standalone Virtuoso",
            )
            stages.append(
                Stage(
                    f"train-expert.{name}",
                    (command,),
                    inputs=(motion_host, *scene_inputs),
                    outputs=(output_host,),
                    description=f"train the {name} standalone Virtuoso world-model policy",
                )
            )
            continue

        if backend == "flash_chord":
            use_uv = config.runtime_backend == "uv"
            parquet_path = (
                motion_host
                if use_uv
                else config.container_path("human_motion_data") / motion_rel
            )
            output_runtime = output_host if use_uv else output_container
            if algo == "ppo":
                if name != "floating":
                    raise ValueError(
                        "FlashCHORD PPO recipe is only available for floating Sharpa; use flash_sac for vega"
                    )
                script = "scripts/train_rl.py"
                experiment = "sharpa_ppo"
                budget_override = f"training.max_iterations={max_iterations}"
            elif algo == "flash_sac":
                script = "scripts/train_flash_sac.py"
                experiment = (
                    "sharpa_flash_sac"
                    if name == "floating"
                    else "dexmate_sharpa_flash_sac"
                )
                budget_override = (
                    f"training.total_environment_steps={max_iterations * num_envs}"
                )
            else:
                raise ValueError(f"unsupported FlashCHORD algorithm: {algo}")

            command = _flash_chord_command(
                config,
                (
                    script,
                    f"experiment={experiment}",
                    f"task.parquet='{parquet_path}'",
                    f"output_dir={output_runtime}",
                    f"scene.world_count={num_envs}",
                    budget_override,
                    "logging.mode=disabled",
                    f"logging.run_name={config.workflow['sequence_id']}_{name}_e2e",
                    f"hydra.run.dir={output_runtime}/hydra/${{now:%Y-%m-%d_%H-%M-%S}}",
                ),
                label=f"train the {name} source expert with FlashCHORD ({algo})",
            )
            stages.append(
                Stage(
                    f"train-expert.{name}",
                    (command,),
                    inputs=(motion_host,),
                    outputs=(output_host,),
                    description=f"train the {name} FlashCHORD ({algo}) source expert",
                )
            )
            continue

        rewards = ()
        if name == "vega" and (config.host_path("bundle") / "contacts.npz").is_file():
            rewards = ("--egomatrix_rewards",)
        smoke_video_args: tuple[str, ...] = ()
        if max_iterations == 1 and num_envs == 1:
            smoke_video_args = (
                "--video",
                "--video_length",
                "8",
                "--video_interval",
                "8",
            )
        task = (
            "Sharpa-V2D-v0"
            if name == "floating"
            else "VegaSharpa-WholeBody-Manip-v0"
        )
        command = _container_command(
            config,
            (
                *_container_env(config),
                "python",
                "scripts/rsl_rl/train.py",
                "--headless",
                "--task",
                task,
                "--motion_file",
                motion_rel,
                "--output_root",
                output_container,
                "--num_envs",
                str(num_envs),
                "--max_iterations",
                str(max_iterations),
                "--logger",
                "tensorboard",
                "--run_name",
                f"{config.workflow['sequence_id']}_{name}_e2e",
                *rewards,
                *smoke_video_args,
                f"hydra.run.dir={output_container}/hydra/${{now:%Y-%m-%d_%H-%M-%S}}",
            ),
            label=f"train the {name} source expert",
        )
        stages.append(
            Stage(
                f"train-expert.{name}",
                (command,),
                inputs=(motion_host,),
                outputs=(output_host,),
                description=f"train the {name} RL source expert",
            )
        )
    return stages


def collection_env_count(config: E2EConfig) -> int:
    """Return the planned number of source-policy collection environments."""
    workflow = config.workflow
    return math.ceil(
        int(workflow["target_successes"])
        / float(workflow["measured_success_rate"])
        * float(workflow["collection_safety_factor"])
    )


def optimizer_step_count(config: E2EConfig) -> int:
    """Return the fine-tuning optimizer steps implied by the run contract."""
    workflow = config.workflow
    frames = int(workflow["frames_per_episode"])
    horizon = int(workflow["action_horizon"])
    if horizon > frames:
        raise ValueError(f"action horizon {horizon} exceeds episode frames {frames}")
    usable = frames - horizon + 1
    return math.ceil(
        float(workflow["epochs"])
        * int(workflow["target_successes"])
        * usable
        / int(workflow["global_batch_size"])
    )


def _rollout_command(
    config: E2EConfig,
    *,
    output: Path,
    host_output: Path | None = None,
    num_envs: int,
    seed: int,
    label: str,
) -> Command:
    workflow = config.workflow
    if config.has_input("rl_checkpoint") and config.input_path("rl_checkpoint").suffix == ".safetensors":
        motion_host = _motion_partition_host(config, "vega_sharpa")
        export_dir = host_output if host_output is not None else output
        argv: list[str | Path] = [
            "scripts/export_rollouts.py",
            "--parquet",
            motion_host,
            "--checkpoint",
            config.input_path("rl_checkpoint"),
            "--contract",
            config.host_path("embodiment_contract"),
            "--export-dir",
            export_dir,
            "--fps",
            str(int(workflow["fps"])),
            "--num-envs",
            str(min(num_envs, 32)),
            "--num-episodes",
            str(num_envs),
            "--max-steps",
            str(workflow["collection_max_steps"]),
            "--seed",
            str(seed),
            "--reset-arm-noise-rad",
            str(workflow["reset_arm_noise_rad"]),
            "--reset-finger-noise-rad",
            str(workflow["reset_finger_noise_rad"]),
            "--reset-object-xy-noise-m",
            str(workflow["reset_object_xy_noise_m"]),
            "--reset-object-yaw-noise-rad",
            str(workflow["reset_object_yaw_noise_rad"]),
            "--replace-export",
        ]
        argv.extend(_virtuoso_scene(config)[0])
        return _virtuoso_command(config, argv, label=label)

    motion_rel = _motion_partition_relative(workflow, "vega_sharpa")
    return _container_command(
        config,
        (
            *_container_env(config),
            "python",
            "scripts/rsl_rl/export_parallel_rollouts.py",
            "--headless",
            "--task",
            str(config.data["contracts"]["embodiment"]["source_task"]),
            "--checkpoint",
            config.container_path("rl_checkpoint"),
            "--motion_file",
            motion_rel,
            "--num_envs",
            str(num_envs),
            "--num_steps",
            str(workflow["collection_max_steps"]),
            "--seed",
            str(seed),
            "--export_dir",
            output,
            "--contract",
            config.container_path("embodiment_contract"),
            "--reset_arm_noise_rad",
            str(workflow["reset_arm_noise_rad"]),
            "--reset_finger_noise_rad",
            str(workflow["reset_finger_noise_rad"]),
            "--reset_object_xy_noise_m",
            str(workflow["reset_object_xy_noise_m"]),
            "--reset_object_yaw_noise_rad",
            str(workflow["reset_object_yaw_noise_rad"]),
            "--replace_export",
            f"hydra.run.dir={output}/hydra",
        ),
        label=label,
    )


def pilot_collection_stage(config: E2EConfig) -> Stage:
    """Build the camera-free pilot used to measure source-policy success."""
    pilot_host = config.host_path("source") / "pilot"
    pilot_container = config.container_path("source") / "pilot"
    processed_host = _motion_partition_host(config, "vega_sharpa")
    attempts = int(config.workflow["pilot_attempts"])
    return Stage(
        "collect.pilot",
        (
            _rollout_command(
                config,
                output=pilot_container,
                host_output=pilot_host,
                num_envs=attempts,
                seed=41,
                label="measure source-policy success on a camera-free pilot",
            ),
        ),
        inputs=(processed_host, config.input_path("rl_checkpoint"), *_rollout_scene_inputs(config)),
        outputs=(pilot_host / "manifest.json",),
        description=f"measure timeout eligibility over {attempts} source attempts",
    )


def read_pilot_measurement(path: Path) -> tuple[float, int, int, int]:
    """Return rate, completed, successful, and the uniform pilot frame count."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read pilot manifest {path}: {exc}") from exc
    completed = int(manifest.get("episode_count", 0))
    successful = int(manifest.get("source_successful_episode_count", -1))
    if completed <= 0 or successful < 0 or successful > completed:
        raise ValueError(
            f"pilot manifest has invalid counts: completed={completed}, successful={successful}"
        )
    if successful == 0:
        raise ValueError(
            f"pilot completed {completed} attempts with zero timeout-eligible sources; "
            "inspect termination counts before full collection"
        )
    length_values = [int(value) for value in manifest.get("episode_lengths", [])]
    if len(length_values) != completed:
        raise ValueError(
            f"pilot manifest has {len(length_values)} episode lengths for {completed} completed attempts"
        )
    if any(value <= 0 for value in length_values):
        raise ValueError(f"pilot episode lengths must be positive: {length_values}")
    diversity = manifest.get("successful_trajectory_diversity", {})
    frames = int(diversity.get("horizon", 0)) if isinstance(diversity, dict) else 0
    lengths = set(length_values)
    if frames <= 0 and len(lengths) == 1:
        frames = next(iter(lengths))
    if frames <= 0:
        raise ValueError(
            f"pilot manifest does not declare the successful episode horizon; attempt lengths were {sorted(lengths)}"
        )
    return successful / completed, completed, successful, frames


def collect_stages(
    config: E2EConfig,
    *,
    extra_sources: Sequence[Path] = (),
    render_envs: int | None = None,
) -> list[Stage]:
    """Build source rollout, selection, recording, and audit stages."""
    workflow = config.workflow
    target = int(workflow["target_successes"])
    frames = int(workflow["frames_per_episode"])
    collection_envs = collection_env_count(config)
    motion_rel = _motion_partition_relative(workflow, "vega_sharpa")
    processed_host = _motion_partition_host(config, "vega_sharpa")
    source_host = config.host_path("source")
    selected_host = config.host_path("selected")
    recording_host = config.host_path("recording")
    source_container = config.container_path("source")
    selected_container = config.container_path("selected")
    recording_container = config.container_path("recording")
    container_env = _container_env(config)
    plan_command = _container_command(
        config,
        (
            "python",
            "-m",
            "groot_finetune.tools.plan_groot_run",
            "--target-successes",
            str(target),
            "--measured-success-rate",
            str(workflow["measured_success_rate"]),
            "--collection-safety-factor",
            str(workflow["collection_safety_factor"]),
        ),
        label="calculate camera-free collection quantity",
    )
    rollout_command = _rollout_command(
        config,
        output=source_container,
        host_output=source_host,
        num_envs=collection_envs,
        seed=42,
        label="collect camera-free source rollouts",
    )
    sources_host = (source_host, *extra_sources)
    sources_container = [source_container]
    for source in extra_sources:
        try:
            relative = source.resolve().relative_to(config.run_root.resolve())
        except ValueError as exc:
            raise ValueError(
                f"extra source must be inside the active run root: {source}"
            ) from exc
        sources_container.append(config.container_path("run_root") / relative)
    selector_args: list[str | Path] = [
        "python",
        "-m",
        "groot_finetune.tools.select_successful_episodes",
    ]
    for source in sources_container:
        selector_args.extend(("--input", source))
    selector_args.extend(
        (
            "--output",
            selected_container,
            "--target",
            str(target),
            "--expected-frames",
            str(frames),
            "--replace",
        )
    )
    replay_command = _container_command(
        config,
        (
            *container_env,
            "python",
            "scripts/rsl_rl/replay_record.py",
            "--headless",
            "--export_dir",
            selected_container,
            "--motion_file",
            motion_rel,
            "--contract",
            config.container_path("embodiment_contract"),
            "--task_profile",
            config.container_path("task_profile"),
            "--num_envs",
            str(render_envs or workflow["render_envs"]),
            "--num_demos",
            str(target),
            "--save_on",
            "source_success",
            "--record_output",
            recording_container,
            "--verify",
        ),
        label="replay selected episodes with cameras",
    )
    audit_command = _container_command(
        config,
        (
            "python",
            "-m",
            "groot_finetune.tools.audit_groot_run",
            "--root",
            config.container_path("run_root"),
            "--episodes",
            str(target),
            "--frames",
            str(frames),
            "--contract",
            config.container_path("embodiment_contract"),
            "--task-profile",
            config.container_path("task_profile"),
            "--selected-export",
            "selected",
            "--hdf5",
            "recording/data.h5",
            "--json-output",
            config.container_path("run_root") / "semantic_audit.json",
        ),
        label="audit selected and semantic artifacts",
    )
    return [
        Stage(
            "collect.plan",
            (plan_command,),
            description="calculate collection attempts from the measured success rate",
        ),
        Stage(
            "collect.rollouts",
            (rollout_command,),
            inputs=(processed_host, config.input_path("rl_checkpoint"), *_rollout_scene_inputs(config)),
            outputs=(source_host / "manifest.json",),
            description="collect bounded Vega source-policy attempts",
        ),
        Stage(
            "collect.select",
            (
                _container_command(
                    config, selector_args, label="select exact successful episodes"
                ),
            ),
            inputs=tuple(sources_host),
            outputs=(selected_host / "manifest.json",),
            description="validate and select the requested number of successes",
        ),
        Stage(
            "collect.replay",
            (replay_command,),
            inputs=(selected_host, processed_host),
            outputs=(recording_host / "data.h5",),
            description="create marker-free semantic recordings with fixed per-demo visuals",
        ),
        Stage(
            "collect.audit",
            (audit_command,),
            inputs=(selected_host, recording_host / "data.h5"),
            outputs=(config.run_root / "semantic_audit.json",),
            description="enforce exact selection and HDF5 contracts",
        ),
    ]


def finetune_stages(
    config: E2EConfig,
    *,
    checkpoint: Path | None = None,
    include_open_loop: bool = True,
) -> list[Stage]:
    """Build dataset conversion, fine-tuning, and open-loop stages."""
    workflow = config.workflow
    configured_horizon = int(workflow["action_horizon"])
    contract_horizon = int(config.data["contracts"]["embodiment"]["action_horizon"])
    if configured_horizon != contract_horizon:
        raise ValueError(
            f"The embodiment contract uses action horizon {contract_horizon}; got {configured_horizon}."
        )
    target = int(workflow["target_successes"])
    frames = int(workflow["frames_per_episode"])
    optimizer_steps = optimizer_step_count(config)
    recording_host = config.host_path("recording") / "data.h5"
    dataset_host = config.host_path("dataset")
    dataset_container = config.container_path("dataset")
    groot = config.input_path("isaac_groot_dir")
    modality = (
        ROBOTIC_ROOT / str(config.data["contracts"]["embodiment"]["modality_config"])
    ).resolve()
    if not modality.is_relative_to(ROBOTIC_ROOT):
        raise ValueError("embodiment modality config must stay under robotic_grounding")
    if not modality.is_file():
        raise FileNotFoundError(
            f"embodiment modality config does not exist: {modality}"
        )
    convert = _container_command(
        config,
        (
            "python",
            "-m",
            "groot_finetune.convert_to_gr00t",
            "--input",
            config.container_path("recording") / "data.h5",
            "--output",
            dataset_container,
            "--contract",
            config.container_path("embodiment_contract"),
            "--task-profile",
            config.container_path("task_profile"),
        ),
        label="convert semantic HDF5 to LeRobot",
    )
    audit = _container_command(
        config,
        (
            "python",
            "-m",
            "groot_finetune.tools.audit_groot_run",
            "--root",
            config.container_path("run_root"),
            "--episodes",
            str(target),
            "--frames",
            str(frames),
            "--contract",
            config.container_path("embodiment_contract"),
            "--task-profile",
            config.container_path("task_profile"),
            "--selected-export",
            "selected",
            "--hdf5",
            "recording/data.h5",
            "--dataset",
            "gr00t_dataset",
            "--json-output",
            config.container_path("run_root") / "dataset_audit.json",
        ),
        label="audit the complete dataset chain",
    )
    statistics = _command(
        (
            "uv",
            "run",
            "python",
            "gr00t/data/stats.py",
            "--dataset-path",
            dataset_host,
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--modality-config-path",
            modality,
        ),
        cwd=groot,
        label="generate GR00T dataset statistics",
        env={"PYTHONPATH": f"{groot}:{ROBOTIC_ROOT}"},
    )
    train = _command(
        (
            "uv",
            "run",
            "python",
            "gr00t/experiment/launch_finetune.py",
            "--base-model-path",
            str(workflow["base_model"]),
            "--dataset-path",
            dataset_host,
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--modality-config-path",
            modality,
            "--num-gpus",
            "1",
            "--output-dir",
            config.host_path("finetune"),
            "--max-steps",
            str(optimizer_steps),
            "--global-batch-size",
            str(workflow["global_batch_size"]),
            "--save-steps",
            str(optimizer_steps),
        ),
        cwd=groot,
        label="fine-tune GR00T N1.7",
        env={"PYTHONPATH": f"{groot}:{ROBOTIC_ROOT}"},
    )
    stages = [
        Stage(
            "finetune.convert",
            (convert,),
            inputs=(recording_host,),
            outputs=(dataset_host / "meta/info.json",),
            description="convert recordings to the GR00T LeRobot contract",
        ),
        Stage(
            "finetune.statistics",
            (statistics,),
            inputs=(
                dataset_host / "meta/info.json",
                dataset_host / "meta/modality.json",
                dataset_host / "meta/episodes.jsonl",
                dataset_host / "data",
                modality,
            ),
            outputs=(dataset_host / "meta/stats.json",),
            description=(
                f"generate statistics for the {config.data['contracts']['embodiment']['contract_id']} contract"
            ),
        ),
        Stage(
            "finetune.audit-dataset",
            (audit,),
            inputs=(
                dataset_host / "meta/info.json",
                dataset_host / "meta/modality.json",
                dataset_host / "meta/stats.json",
                dataset_host / "data",
                dataset_host / "videos",
                recording_host,
                config.host_path("selected"),
            ),
            outputs=(config.run_root / "dataset_audit.json",),
            description="prove exact row, frame, video, state, and action counts",
        ),
        Stage(
            "finetune.train",
            (train,),
            inputs=(dataset_host / "meta/stats.json", modality),
            outputs=(config.host_path("finetune"),),
            description=f"train for {optimizer_steps} optimizer steps",
        ),
    ]
    if include_open_loop:
        resolved = checkpoint or (
            config.host_path("finetune") / f"checkpoint-{optimizer_steps}"
        )
        open_loop_plot = config.host_path("open_loop") / "trajectory_0.png"
        action_keys = [
            str(field["key"])
            for field in config.data["contracts"]["embodiment"]["action_fields"]
        ]
        open_loop = _command(
            (
                "uv",
                "run",
                "python",
                "-c",
                OPEN_LOOP_EVAL_BOOTSTRAP,
                "--dataset-path",
                dataset_host,
                "--embodiment-tag",
                "NEW_EMBODIMENT",
                "--model-path",
                resolved,
                "--modality-keys",
                *action_keys,
                "--action-horizon",
                str(contract_horizon),
                "--save-plot-path",
                open_loop_plot,
            ),
            cwd=groot,
            env={"PYTHONPATH": f"{groot}:{ROBOTIC_ROOT}"},
            label="run Isaac-GR00T open-loop evaluation for every action key",
        )
        stages.append(
            Stage(
                "finetune.open-loop",
                (open_loop,),
                inputs=(dataset_host, resolved),
                outputs=(open_loop_plot,),
                description="measure finite open-loop MSE/MAE for every action key",
            )
        )
    return stages


def evaluate_stages(
    config: E2EConfig,
    *,
    checkpoint: Path,
    episodes: int,
    num_envs: int,
    motion_source: str = "run",
    model_seed: int = 0,
    non_headless: bool = False,
    execution_length: int = 4,
    evaluation_horizon: int | None = None,
) -> list[Stage]:
    """Build a closed-loop evaluation stage for a fine-tuned checkpoint."""
    workflow = config.workflow
    embodiment_contract = config.data["contracts"]["embodiment"]
    horizon = int(
        evaluation_horizon
        if evaluation_horizon is not None
        else workflow["frames_per_episode"]
    )
    if motion_source == "run":
        human_motion_host = config.host_path("human_motion_data")
        human_motion_container = config.container_path("human_motion_data")
    elif motion_source == "repository":
        human_motion_host = REPOSITORY_HUMAN_MOTION_DATA
        human_motion_container = CONTAINER_REPOSITORY_HUMAN_MOTION_DATA
    else:
        raise ValueError(f"unsupported evaluation motion source: {motion_source}")
    motion_rel = _motion_partition_relative(workflow, "vega_sharpa")
    motion_host = human_motion_host / motion_rel
    output_host = config.host_path("closed_loop") / f"evaluation_{episodes}.json"
    output_container = (
        config.container_path("closed_loop") / f"evaluation_{episodes}.json"
    )
    videos_container = config.container_path("closed_loop") / f"success_{episodes}"
    ensure = _container_command(
        config, ("true",), label="start or reuse the E2E container"
    )
    evaluate = _command(
        (
            "bash",
            CANONICAL_EVAL,
            "--gr00t-dir",
            config.input_path("isaac_groot_dir"),
            "--model",
            checkpoint,
            "--container",
            str(config.runtime["container_name"]),
            "--expected-mount-source",
            REPO_ROOT,
            "--client-workdir",
            "/workspace/video_to_data/robotic_grounding",
            "--task",
            str(embodiment_contract["inference_task"]),
            "--contract",
            config.container_path("embodiment_contract"),
            "--task-profile",
            config.container_path("task_profile"),
            "--motion-file",
            motion_rel,
            "--human-motion-data-dir",
            human_motion_container,
            "--expected-sequence-id",
            str(workflow["sequence_id"]),
            "--expected-robot-name",
            str(embodiment_contract["robot_name"]),
            "--output-json",
            output_container,
            "--episodes",
            str(episodes),
            "--num-envs",
            str(num_envs),
            "--episode-horizon",
            str(horizon),
            "--execution-length",
            str(execution_length),
            "--model-seed",
            str(model_seed),
            *(("--non-headless",) if non_headless else ()),
            "--success-video-dir",
            videos_container,
            "--success-video-camera",
            str(embodiment_contract["cameras"][0]["key"]),
            "--max-success-videos",
            "1" if episodes == 1 else "3",
            "--server-log",
            config.run_root / "logs" / f"groot-server-{episodes}.log",
            # The client resolves its task config through Hydra, whose default output
            # directory is relative to the in-container working directory and is not
            # writable there. Route it into the run root, as the collection commands do.
            "--client-extra-arg",
            f"hydra.run.dir={config.container_path('closed_loop')}/hydra_{episodes}",
            "--client-extra-arg",
            "hydra.output_subdir=null",
        ),
        cwd=REPO_ROOT,
        label="run the managed GR00T server and Isaac Lab client",
    )
    return [
        Stage(
            "evaluate.container",
            (ensure,),
            inputs=(config.input_path("mano_dir"),),
            description="ensure the exact configured container and mounts are active",
        ),
        Stage(
            f"evaluate.closed-loop-{episodes}",
            (evaluate,),
            inputs=(checkpoint, motion_host),
            outputs=(output_host,),
            description=f"run {episodes} task-level closed-loop episode(s)",
        ),
    ]
