# Virtuoso (Standalone Differentiable World-Model RL)

Standalone Stage 3 training framework for Human2Sim, decoupled from `flash_chord` via the `SimBackend` protocol and built directly on `newton.ModelBuilder` + `SolverMuJoCo` (MuJoCo-Warp) and JAX.

## Architecture

- `src/virtuoso/schema.py`: engine-agnostic contracts (`TaskSpec`, `SceneSpec`, `ControlParams`, `SimState`, `SimStep`, `ResetNoiseSpec`).
- `src/virtuoso/tasks.py`: direct Stage 2 `motion_v1` Parquet loader with resampling, contract-ordered joint binding, URDF resolution, and optional Stage 1 `scene_collision_mesh.obj` wiring.
- `src/virtuoso/control.py`: unified residual control chain (`command_jax` / `command_np` + `TargetDelayQueue`) shared by the simulator and world model.
- `src/virtuoso/sim/protocol.py` & `src/virtuoso/sim/mujoco_warp.py`: pluggable `SimBackend` protocol and lightweight native `MuJoCoWarpBackend` (zero `flash_chord` dependency, supports static scene collision meshes, frame-zero tabletop ground inference, initial reset perturbations, and CUDA DLPack zero-copy state reads).
- `src/virtuoso/world_model/dynamics.py`: modular differentiable world model (robot dynamics MLP + object interaction MLP), multi-step autoregressive supervision, imagined rollouts, TD($\lambda$) critic, and `safetensors` I/O.
- `src/virtuoso/rl/`: episode-safe ring replay buffer (host NumPy or on-device JAX) and Virtuoso training loop.
- `src/virtuoso/export/rollouts.py`: single deterministic and parallel perturbed rollout export in `groot_finetune` `joint_rollout` format (`manifest.json` + `episode_XXXXXX.npz`).

## Quickstart

```bash
cd robotic_grounding/virtuoso
uv sync --extra dev

# Run unit tests
JAX_PLATFORMS=cpu uv run pytest

# Train on a Stage 2 Vega motion_v1 parquet
uv run python scripts/train.py \
  --parquet /path/to/sequence_id=<seq>/robot_name=vega_sharpa \
  --output-dir logs/virtuoso_run \
  --device cuda:0 --num-envs 32 --iterations 256

# Export parallel perturbed rollouts for Stage 4 (groot_finetune)
uv run python scripts/export_rollouts.py \
  --parquet /path/to/sequence_id=<seq>/robot_name=vega_sharpa \
  --checkpoint logs/virtuoso_run/virtuoso_policy_8192.safetensors \
  --contract /path/to/contracts/embodiment.json \
  --export-dir logs/virtuoso_rollouts \
  --num-envs 16 --num-episodes 32 \
  --reset-arm-noise-rad 0.03 --reset-object-xy-noise-m 0.01

# Tissue-box single-env closed-loop verification
JAX_PLATFORMS=cpu uv run python scripts/verify_tissue.py \
  --device cpu --compare-zero --output-dir logs/tissue_cpu
```
