# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

_UV_FALLBACK_ALIASES: dict[str, tuple[str, ...]] = {
    "v2d_hamer": ("v2d_hand_utils",),
    "v2d_wilor": ("v2d_hand_utils",),
    "v2d_sam2": ("v2d_sam3",),
}

_PATH_PREPEND_KEYS = {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH"}


def _base_dir(path: str) -> str:
    """
    Return the deepest directory component of path that contains no glob characters.
    For plain paths this equals dirname(path). For paths like /out/*/*.glb it
    returns /out, so the container mount covers the full glob subtree.
    """
    parts = Path(path).parts
    clean = []
    for part in parts[:-1]:  # skip the filename/last component
        if "*" in part or "?" in part:
            break
        clean.append(part)
    return str(Path(*clean)) if clean else str(Path(path).parent)


def _strip_image_tag(image: str) -> str:
    return image.split(":", 1)[0]


def _uv_env_roots() -> list[Path]:
    roots: list[Path] = []
    configured = os.environ.get("V2D_UV_ENV_ROOT")
    if configured:
        roots.append(Path(configured).expanduser())
    # Default repo-local and shared-cluster roots
    repo_root = Path(__file__).resolve().parents[2]
    roots.append(repo_root / ".uv_envs")
    roots.append(Path("/data/shared/human2sim/envs"))
    return roots


def _resolve_uv_python(image: str) -> tuple[Path, Path] | None:
    """Resolve ``(python_exe, env_dir)`` for a module image under ``V2D_UV_ENV_ROOT``."""
    base = _strip_image_tag(image)

    raw_map = os.environ.get("V2D_UV_ENV_MAP")
    if raw_map:
        try:
            mapping = json.loads(raw_map)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in V2D_UV_ENV_MAP: {exc}") from exc
        override = mapping.get(image) or mapping.get(base)
        if override:
            candidate = Path(override).expanduser()
            if candidate.is_file():
                return candidate, candidate.parent.parent
            py = candidate / "bin" / "python"
            if py.is_file():
                return py, candidate

    names = [base, *_UV_FALLBACK_ALIASES.get(base, ())]
    for root in _uv_env_roots():
        for name in names:
            env_dir = root / name
            py = env_dir / "bin" / "python"
            if py.is_file():
                return py, env_dir
    return None


def resolve_runtime(image: str) -> str:
    """Return ``'uv'`` or ``'docker'`` for the requested module image."""
    mode = os.environ.get("V2D_RUNTIME", "auto").strip().lower()
    if mode in {"uv", "docker"}:
        return mode
    if mode != "auto":
        raise ValueError(f"Unsupported V2D_RUNTIME={mode!r}; expected 'auto', 'uv', or 'docker'")

    has_uv_env = _resolve_uv_python(image) is not None
    if os.environ.get("V2D_UV_ENV_ROOT") and has_uv_env:
        return "uv"
    if not os.path.exists("/var/run/docker.sock") and has_uv_env:
        return "uv"
    return "docker"


def _read_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        return token_path.read_text().strip() or None
    return None


def _build_uv_env(
    env_dir: Path,
    extra_env: dict[str, str] | None,
    *,
    pass_hf_token: bool = False,
) -> dict[str, str]:
    proc_env = os.environ.copy()
    # Prevent host venv pollution from leaking into isolated module venvs.
    proc_env.pop("PYTHONHOME", None)
    proc_env["VIRTUAL_ENV"] = str(env_dir)

    venv_bin = str(env_dir / "bin")
    proc_env["PATH"] = f"{venv_bin}:{proc_env.get('PATH', '')}" if proc_env.get("PATH") else venv_bin

    # Load declarative per-venv environment config (mirrors Dockerfile ENV directives).
    env_file = env_dir / "v2d_env.json"
    if env_file.is_file():
        env_cfg = json.loads(env_file.read_text())
        for key, value in env_cfg.items():
            val = os.path.expandvars(str(value))
            if key in _PATH_PREPEND_KEYS:
                existing = proc_env.get(key, "")
                proc_env[key] = f"{val}:{existing}" if existing else val
            else:
                proc_env[key] = val

    proc_env.setdefault("PYOPENGL_PLATFORM", "egl")
    proc_env.setdefault("PYTHONUNBUFFERED", "1")

    if pass_hf_token and not proc_env.get("HF_TOKEN"):
        token = _read_hf_token()
        if token:
            proc_env["HF_TOKEN"] = token

    if extra_env:
        for key, value in extra_env.items():
            if key in _PATH_PREPEND_KEYS:
                existing = proc_env.get(key, "")
                proc_env[key] = f"{value}:{existing}" if existing else value
            else:
                proc_env[key] = str(value)

    return proc_env


def _append_cli_args(
    cmd: list[str],
    arg_paths: dict[str, str],
    extra_args: dict[str, object] | None,
) -> None:
    for arg_name, path in arg_paths.items():
        cmd += [f"--{arg_name}", path]

    if extra_args:
        for arg_name, value in extra_args.items():
            if value is None or value is False:
                continue
            if value is True:
                cmd += [f"--{arg_name}"]
            else:
                cmd += [f"--{arg_name}", str(value)]


def _translate_docker_env_paths(
    env: dict[str, str] | None,
    arg_paths: dict[str, str],
) -> dict[str, str] | None:
    """Translate ``/data/<arg_name>/...`` container paths in ``env`` to real host paths."""
    if not env:
        return env
    # Build the exact same mount table Docker would build (first arg claims each host dir).
    dir_to_mount: dict[str, str] = {}
    for arg_name, path in arg_paths.items():
        host_dir = _base_dir(path)
        if host_dir not in dir_to_mount:
            dir_to_mount[host_dir] = f"/data/{arg_name}"
    mount_to_dir = {mount: host_dir for host_dir, mount in dir_to_mount.items()}
    # Longest prefixes first to avoid partial prefix matches.
    ordered = sorted(mount_to_dir.items(), key=lambda kv: len(kv[0]), reverse=True)

    translated: dict[str, str] = {}
    for key, value in env.items():
        val = str(value)
        for mount, host_dir in ordered:
            if val == mount:
                val = host_dir
                break
            if val.startswith(mount + "/"):
                val = host_dir + val[len(mount):]
                break
        translated[key] = val
    return translated


def _run_in_uv_env(
    image: str,
    module: str,
    inputs: dict[str, str],
    outputs: dict[str, str],
    extra_args: dict[str, object] | None = None,
    env: dict[str, str] | None = None,
    pass_hf_token: bool = False,
) -> None:
    resolved = _resolve_uv_python(image)
    if resolved is None:
        searched = ", ".join(str(r) for r in _uv_env_roots())
        raise FileNotFoundError(
            f"No uv virtualenv found for module image {image!r} (searched: {searched}). "
            f"Provision it or set V2D_UV_ENV_ROOT / V2D_UV_ENV_MAP."
        )
    python_exe, env_dir = resolved
    all_paths = {**inputs, **outputs}
    translated_env = _translate_docker_env_paths(env, all_paths)
    proc_env = _build_uv_env(env_dir, translated_env, pass_hf_token=pass_hf_token)

    cmd = [str(python_exe), "-m", module]
    _append_cli_args(cmd, all_paths, extra_args)
    subprocess.run(cmd, check=True, env=proc_env)


def _run_in_docker(
    image: str,
    module: str,
    inputs: dict[str, str],
    outputs: dict[str, str],
    extra_args: dict[str, object] | None = None,
    dev: bool = False,
    modules_dir: str | None = None,
    gpus: bool = False,
    env: dict[str, str] | None = None,
    extra_volumes: list[str] | None = None,
    pass_hf_token: bool = False,
) -> None:
    # Map each unique host directory to a container mount point.
    # First arg to reference a directory claims the mount name.
    dir_to_mount: dict[str, str] = {}
    for arg_name, path in {**inputs, **outputs}.items():
        host_dir = _base_dir(path)
        if host_dir not in dir_to_mount:
            dir_to_mount[host_dir] = f"/data/{arg_name}"

    cmd = ["docker", "run", "--rm"]
    if gpus:
        cmd += ["--runtime=nvidia", "--gpus", "all"]
    cmd += [
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/tmp",
    ]
    run_env = os.environ.copy()
    if env:
        for key, value in env.items():
            cmd += ["-e", f"{key}={value}"]
    if pass_hf_token:
        token = _read_hf_token()
        if token:
            run_env["HF_TOKEN"] = token
            cmd += ["-e", "HF_TOKEN"]
    for host_dir, container_dir in dir_to_mount.items():
        cmd += ["-v", f"{host_dir}:{container_dir}"]
    if dev:
        if modules_dir is None:
            raise ValueError("modules_dir must be provided when dev=True")
        cmd += ["-v", f"{modules_dir}:/workspace"]
    if extra_volumes:
        for vol in extra_volumes:
            cmd += ["-v", vol]

    cmd += [image, "python", "-m", module]

    container_paths: dict[str, str] = {}
    for arg_name, path in {**inputs, **outputs}.items():
        host_dir = _base_dir(path)
        rel = os.path.relpath(path, host_dir)
        container_paths[arg_name] = f"{dir_to_mount[host_dir]}/{rel}"

    _append_cli_args(cmd, container_paths, extra_args)
    subprocess.run(cmd, check=True, env=run_env)


def run_in_container(
    image: str,
    module: str,
    inputs: dict[str, str],
    outputs: dict[str, str],
    extra_args: dict[str, object] | None = None,
    dev: bool = False,
    modules_dir: str | None = None,
    gpus: bool = False,
    env: dict[str, str] | None = None,
    extra_volumes: list[str] | None = None,
    pass_hf_token: bool = False,
) -> None:
    """
    Run a Python module inside an isolated runtime (Docker container or uv venv).

    Set ``V2D_RUNTIME=uv`` (or ``V2D_UV_ENV_ROOT=<dir>``) to execute directly
    in per-module isolated ``uv`` virtualenvs without requiring a Docker daemon.
    Set ``V2D_RUNTIME=docker`` to force Docker execution.

    inputs:     arg_name → host_path  (read file mounts; None values are skipped)
    outputs:    arg_name → host_path  (write file mounts; parent dirs created; None skipped)
    extra_args: arg_name → value      (non-path CLI args)
                  None or False → omit entirely
                  True          → add as a bare flag (--arg_name, no value)
                  other         → add as --arg_name str(value)
    env:        extra environment variables passed to the module process
    extra_volumes: raw Docker -v arguments (Docker backend only)
    pass_hf_token: forward HF_TOKEN from environment or ~/.cache/huggingface/token
    """
    inputs = {k: os.path.abspath(v) for k, v in inputs.items() if v is not None}
    outputs = {k: os.path.abspath(v) for k, v in outputs.items() if v is not None}

    for path in outputs.values():
        os.makedirs(_base_dir(path), exist_ok=True)

    runtime = resolve_runtime(image)
    if runtime == "uv":
        _run_in_uv_env(
            image=image,
            module=module,
            inputs=inputs,
            outputs=outputs,
            extra_args=extra_args,
            env=env,
            pass_hf_token=pass_hf_token,
        )
        return

    _run_in_docker(
        image=image,
        module=module,
        inputs=inputs,
        outputs=outputs,
        extra_args=extra_args,
        dev=dev,
        modules_dir=modules_dir,
        gpus=gpus,
        env=env,
        extra_volumes=extra_volumes,
        pass_hf_token=pass_hf_token,
    )
