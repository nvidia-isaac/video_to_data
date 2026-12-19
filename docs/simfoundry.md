# SimFoundry scenes for Vega / Virtuoso

Use Human2Sim to track the manipulated object and retarget the hands. Use [NVlabs/SimFoundry](https://github.com/NVlabs/SimFoundry/tree/9e34ebefcd020583fbb755a8b57268dce78eca26) to reconstruct surrounding rigid props and the support surface from the **same video**. Virtuoso keeps the original free object and adds the selected props as fixed colliders before replicating the world.

This is an opt-in physics integration. The fixed props do not move when pushed. Articulated assets, Isaac Lab / FlashCHORD, camera rendering and GR00T images are outside this path. Do not assume a camera recording contains these props. The existing EgoMatrix support fit is unchanged.

## Generate from a video

Start with an initialized [Human2Sim run](e2e_workflow.md). The host Python used by `run_e2e.sh` needs NumPy and SciPy. For generation, install the [upstream environments, model checkpoints and service credentials](https://github.com/NVlabs/SimFoundry/blob/9e34ebefcd020583fbb755a8b57268dce78eca26/README.md#quick-start) separately. The upstream launcher uses mamba, ffmpeg and an NVIDIA GPU. Its model stages may send video frames or crops to remote services including Gemini and incur charges. Use offline import for existing scenes. No credentials belong in the command line or run configuration.

```bash
git clone https://github.com/NVlabs/SimFoundry.git ../SimFoundry
git -C ../SimFoundry checkout 9e34ebefcd020583fbb755a8b57268dce78eca26
# Complete upstream setup in that checkout before launching generation.
./run_e2e.sh reconstruct --video "$VIDEO" --simfoundry-repo ../SimFoundry --dry-run
./run_e2e.sh reconstruct --video "$VIDEO" --simfoundry-repo ../SimFoundry
```

If the video is already configured and reconstructed, `./run_e2e.sh simfoundry --repo ../SimFoundry` runs just the SimFoundry branch. Both paths use upstream stages 1b, 2–8 and 10–12, then list the resulting names and categories. The launcher writes under `<run_root>/simfoundry/source`. Running `reconstruct` alone never starts SimFoundry. Use a new run root for a different capture to prevent mixing frame directories.

Prefer a clip with a sharp, unobstructed view of all desired props on a shared surface. A stationary prop occluded in the canonical frame may be missing. Inspect the inventory with `./run_e2e.sh simfoundry`.

## Import existing results offline

Point at the upstream scene directory containing `s11_sim`, not the parent dataset directory. There is no upstream checkout, GPU or API key requirement for this conversion.

```bash
./run_e2e.sh simfoundry --scene "$SCENE"
./run_e2e.sh retarget --embodiment vega
./run_e2e.sh simfoundry --scene "$SCENE" --fixed iter_2 iter_4
```

Replace the names with the desired fixed props in **your** inventory. Leave out the manipulated object, the human, and any object that should move. This explicit selection prevents the pipeline from assuming everything in a static snapshot belongs in the background. A prop included by mistake will remain fixed even if the demonstration picks it up.

## Activate and run

For results generated under the current run root, omit `--scene`. Compile after retargeting so the actual robot placement is available. If you have already activated an offline scene above, go straight to `simulate`.

```bash
./run_e2e.sh retarget --embodiment vega
./run_e2e.sh simfoundry --fixed iter_2 iter_4
./run_e2e.sh simulate --embodiment vega --rl-backend virtuoso
./run_e2e.sh train-expert --embodiment vega --rl-backend virtuoso
```

The default support is the upstream infinite plane at SimFoundry z = 0. For a finite 60 × 40 cm tabletop centered at the SimFoundry origin use `--table-bounds -0.30 -0.20 0.30 0.20` when compiling. These values are the lower and upper XY corners in **SimFoundry metres**. The resulting table is a 3 cm slab with its top at z = 0. Adjust the bounds to your scene. A finite slab replaces the infinite plane so an object can fall past the edge.

A successful compile atomically writes `<run_root>/simfoundry/fixed_scene.npz` and activates it for Virtuoso simulation, training, pilot and camera-free `.safetensors` rollout export. It takes precedence over `scene_collision_mesh.obj`. The run records the SHA-256 of the reconstruction, placement and archive. Recompile with `--force` when changing them or the selection. Use `./run_e2e.sh simfoundry --disable` to restore the normal scene selection without removing assets. The regular E2E resume checks also apply when rerunning downstream stages.

## Data and coordinates

| Input | Interpretation |
|---|---|
| `s3_ground/frame_selection.json` and `s4_frame/image_<i>_cam2world.npy` | `selected_idx` indexes the sorted sampled PNGs. A single stage 4 camera is also accepted when no selection file exists. |
| `s1_video/frames_subsampled_*/frame_NNNN.png` | The one-based filename maps to the zero-based Human2Sim source frame. For trimmed, variable-rate or re-encoded clips verify the correspondence and pass `--source-frame N` explicitly. |
| `s11_sim/scene_objects_info.json` | `name`, `category`, `model` and per-prop friction. Each single-link URDF collision OBJ is a separate convex piece. The importer honors per-axis mesh scales and collision origins. URDF boxes are also supported. |
| `s12_physics/pb_scene_poses.json` | Settled object position and XYZW quaternion in the SimFoundry world. These are link poses with the inertial offset already removed. |
| `result.npz` and `vega_retarget_qa/<sequence>_vega_sharpa_ik.npz` | Valid gravity-aligned camera, `scene_scale` and `T_place` from the active run. |

With column vectors, the world mapping is `T_place @ S(scene_scale) @ T_bundle_camera @ S(scale) @ inv(T_sf_camera)`. Here `S` scales XYZ with a homogeneous last entry of one. `--scale` defaults to 1.0. If the two depth estimates disagree, use a verified physical dimension to set the ratio of bundle metres to SimFoundry units. The camera must correspond to the same optical view. A different recording requires independent registration. The converter rejects a support normal tilted over 15° from the robot's up axis. Inspect alignment before training even when this check passes.

The archive stores the transform, frame, fixed names, plane and per-piece friction in JSON metadata plus typed vertex and triangle arrays. Load with `allow_pickle=False`. The runtime passes separate shapes to Newton and enables multi-contact collision detection for this scene type. Strict replay validation includes the archive contents.

## Tests

```bash
python3 -m unittest discover -s tools/e2e/tests
cd robotic_grounding/virtuoso
uv run --extra dev python -m pytest -q tests
```

The integration tests create upstream-format files locally. They exercise registration, separate convex pieces, a free box landing inside a tray with a 12 mm base, the table edge and MuJoCo-Warp on CPU. They do not download weights or exercise video inference.
