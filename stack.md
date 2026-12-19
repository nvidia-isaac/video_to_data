# Human2Sim 技术栈现状（`stack.md`）

> 本文档维护本仓库 **Human2Sim** 端到端 Pipeline 的**当前技术栈现状**，用于逐个组件替换为现代替代方案。

---

## 1. 项目目标与输入约束

- **项目目标**：对标 [Persim Labs Human2Sim](https://persimlabs.ai/blog/announcement/)，从人类第一视角操作视频自动重建完整仿真环境，支持机器人策略闭环 Rollout 与大规模并行 RL 训练。
- **RL 训练目标**：对标 [Virtuoso](https://virtuoso-piano.github.io/)（*Sim-to-Real Piano Playing by Practicing in a Differentiable World Model*），基于 MuJoCo-Warp 并行仿真采集交互轨迹并训练模块化可微世界模型（机器人动力学网络 + 物体/环境交互网络，多步自回归 Rollout 监督），在可微想象轨迹中结合 TD($\lambda$) Critic 通过一阶梯度直接反传优化策略，实现相对 model-free PPO/SAC 的高样本与时间效率、通用策略预训练、新任务分钟级微调及高频平滑/前馈 Sim-to-Real 部署。
- **输入约束**：
  - 普通单目 RGB 视频（质量可能低于 `Gen-HumanEgo` 等专业采集数据）。
  - 存在手部遮挡、动态物体、运动模糊、相机抖动、视角覆盖不足等问题。
  - 不假设有 RGB-D、相机标定、多视角采集或额外场景扫描。
- **核心待解决问题**：
  1. **视觉保真**：完整环境的照片级外观、材质、光照、阴影、遮挡及新视角渲染。
  2. **物理保真**：真实尺度、场景几何、碰撞体、支撑关系、多物体、铰接结构及物理参数。
  3. **闭环一致性**：机器人执行与原视频不同的动作时，整个场景的物理状态与视觉观测随 Rollout 同步变化。
  4. **高效灵巧策略学习与迁移**：用基于可微世界模型的想象 Rollout 策略优化替代纯 model-free RL，支撑跨任务预训练、快速适配与真机部署。

---

## 2. 端到端 Pipeline 现状

仓库基于 NVIDIA Isaac Video to Data (V2D) 架构，由 [`run_e2e.sh`](run_e2e.sh) / [`tools/e2e/stages.py`](tools/e2e/stages.py) 与 [`reconstruction/modules/v2d_pipelines/run_ego_reconstruction.py`](reconstruction/modules/v2d_pipelines/run_ego_reconstruction.py) 编排：

```text
[Stage 0: 数据接入与语义切分]
  单目 RGB 视频 / Gen-HumanEgo MCAP (Double-Sphere 鱼眼去畸变)
  └─ 可选（默认关闭）: NVIDIA Flora (Flora-TempSeg + Flora-Captioner 时序语义切分)
        │
        ▼
[Stage 1: 单目第一视角 4D 重建 (reconstruction/)]
  AnyCalib → Depth Pro 2-L → ViDiHand2 原始 MANO + SAM 3.1 手和物体掩码
        ├─► EgoMatrix 尺度标定 → 校正深度 → ViPE4D + Pi4 相机轨迹
        ├─► GenIA 两轮物体建模或外部 Mesh → Point2Pose 追踪 → 手部运动辅助与时序优化
        ├─► EgoMatrix 手物交互重建 → 源视图对齐、接触时段、支撑面、多起点搜索、手指精修
        ├─► 可选 Gaussian Wrapping 静态场景 → GeoCalib 重力对齐 → Three.js 接触预览
        │  产出 result[_slam][_gravity_aligned]/ 下的 result.npz、contacts.npz、mesh.obj、manifest.json 和可选场景资产
        ▼
[Stage 2: 资产转换与机器人 Retargeting (v2d_task_library_loader + robotic_grounding/)]
  MANO FK + 稳定接触点 → 物体 URDF → EMR 关键点重定向 → Vega 双臂 IK + 逐手接触复核
        │  产出: processed parquet + object URDF
        ▼
[Stage 3: 物理仿真与大规模 RL 训练]
  ├─ Virtuoso (robotic_grounding/virtuoso/, 独立包, 无 FlashCHORD 依赖, 一等后端 --rl-backend virtuoso)
  │   └─ SimBackend 协议 ─► 原生 MuJoCoWarpBackend (Newton ModelBuilder + SolverMuJoCo，支持 Stage 1 静态碰撞网格)
  │       └─ 仿真交互 → Episode-safe Replay (支持 GPU) → 机器人 / 物体动力学世界模型 → 可微想象 Rollout + TD(λ)
  ├─ Isaac Lab 3.0.0 (Isaac Sim 6.2 / USD / PhysX) + RSL-RL 5.5.1 PPO，Vega 按参考接触跟踪并惩罚关节功率
  └─ FlashCHORD (Newton 1.2.0 + MuJoCo-Warp 3.8.1 + JAX 0.10.2) + PPO / FlashSAC
        │  产出: Virtuoso .safetensors（支持 Stage 4 并行扰动 joint_rollout 导出）或 RSL-RL / FlashCHORD 策略
        ▼
[Stage 4: 视觉采数、VLA 微调与闭环评估 (robotic_grounding/groot_finetune/)]
  并行 Rollout → 相机重放录制 HDF5 → LeRobot 数据集 → Isaac-GR00T N1.7 微调 → 闭环评估
        └─► 可选 EgoMatrix 回放 → 源视频或新背景下的 RGB 视频和同步状态、动作
```

---

## 3. 主线单目 Pipeline 组件清单

| 阶段 / 能力 | 当前组件 | 版本 / 关键权重 | 仓库路径 | 运行时 | 现状与局限 |
|---|---|---|---|---|---|
| **数据预处理（MCAP）** | `extract_gen_humanego_clip.py` | Double-Sphere (`ds`) 去畸变 | `reconstruction/scripts/extract_gen_humanego_clip.py` | Host Python | 支持将 Gen-HumanEgo MCAP 解码并去畸变为针孔 MP4 |
| **视频语义切分** | **NVIDIA Flora**（默认关闭） | `nvidia/Flora-TempSeg` (`Qwen3.5-9B` + LoRA) + `nvidia/Flora-Captioner` (`Qwen3.5-27B`) | 外部 `NVlabs/Flora`（待接入） | 独立 Python / `uv`（默认关闭） | 当前默认不运行、未接入 `run_e2e.sh`；启用前需补齐面向 SAM 3.1 的 `target_object` 抽取，并按显存权衡 27B Captioner 或轻量 VLM |
| **去畸变 / 初始标定** | **AnyCalib** | `javrtg/AnyCalib` | `reconstruction/modules/v2d_anycalib/` | Docker / `uv` | 可选 `--undistort` 预处理 |
| **单目深度与内参** | **Depth Pro 2-L** | `apple/DepthPro2-L` (334M) + `apple/DepthPro2-focal` (23.5M)（Apple 非商业研究许可） | `reconstruction/modules/v2d_depth_pro2/` | Docker / `uv` | 原生全分辨率、窗口跨帧注意力（`infer_video` buffered 模式）输出时序一致的真实尺度深度与视频级一致内参 `intrinsics_stable.json` |
| **重力对齐** | **GeoCalib** | `cvg/GeoCalib` (`pinhole` / `distorted`) | `reconstruction/modules/v2d_geocalib/` | Docker / `uv` | 将世界坐标系对齐至重力方向（默认 `z_up`） |
| **视频分割与追踪** | **SAM 3.1**（Object Multiplex） | ModelScope [`facebook/sam3.1`](https://www.modelscope.cn/models/facebook/sam3.1) (`sam3.1_multiplex.pt`) | `reconstruction/modules/v2d_sam3/`（`v2d_sam2/` 兼容层、MV-HOI 与 `v2d_sam3d_body` 2D 分割均调用此模块） | Docker / `uv` | 默认直连 ModelScope 下载；使用 `build_sam3_multiplex_video_predictor`，支持文本/框 PCS、点/掩码 PVS、单图与多视角 HDF5 分割（非 Hopper GPU 自动回退 SDPA） |
| **相机位姿 / 动态 SLAM** | **ViPE4D + Pi4** | `nv-tlabs/vipe` + `yyfz233/Pi4` (`model.safetensors`) + `droid.pth` | `reconstruction/modules/v2d_vipe4d/` | Docker / 双 `uv` env（Pi4 独立 `torch 2.12.1`） | 结合动态掩码在静态像素上与 MANO 标定后的 Depth Pro 2-L 深度对齐全局尺度 |
| **3D 手部追踪** | **ViDiHand2** | `WANG-XIXI/ViDiHand` (`vidihand_v2` vdm + projector) + MANO | `reconstruction/modules/v2d_vidihand/` | Docker / `uv` | 支持可见性感知 seed-frame 选择，输出时序 MANO 手部姿态 |
| **目标物体 3D 重建** | **GenIA** | `facebookresearch/GenIA`（基于冻结 `facebook/sam-3d-objects` 权重 + MoGe v1 + DINOv2 + LPIPS，CC BY-NC 4.0） | `reconstruction/modules/v2d_genia/` | Docker / `uv`（独立 `torch 2.8.0+cu128`） | 支持单视角与多视角（Pass 1 静态视角 + Pass 2 根据 Point2Pose 视觉观测选取物体局部坐标系下的等效视角），输出规范 Mesh 与 3DGS PLY（可用 `--object_mesh` 覆盖） |
| **物体 6-DoF 追踪** | [Point2Pose](https://github.com/tzuyuan/point-to-pose) 模型追踪 | [BootsTAPIR](https://github.com/google-deepmind/tapnet) + PnP-RANSAC | [`point2pose_tracking.py`](reconstruction/modules/v2d_egomatrix/lib/point2pose_tracking.py) | EgoMatrix 的 Docker / `uv` 环境 | 单刚体多视图点图，基于深度估计全局尺度，短时遮挡用 MANO 运动或世界坐标保持，联合优化重投影与时序约束 |
| **手物交互重建（默认）** | [EgoMatrix](https://arxiv.org/abs/2610.18822) 方法的 Human2Sim 实现 | PyTorch + libigl 2.6，支持 [HACO](https://github.com/dqj5182/HACO_RELEASE) HaMeR 权重或离线概率 | [`v2d_egomatrix`](reconstruction/modules/v2d_egomatrix/README.md) | Docker / `uv` | 单手或双手操作一个刚体。通过 MANO 校准尺度，在物体坐标系稳定接触点，固定物体精修手腕和 15 个关节。未配置 HACO 时显式记录为几何估计 |
| **静态场景重建** | **Gaussian Wrapping**（`--run_static_scene`） | `diego1401/GaussianWrapping`（ECCV 2026，定向 3DGS + Pivot Marching Tetrahedra + 可选 PAM + 纹理精修；含动态前景掩码排除补丁） | `reconstruction/modules/v2d_gaussian_wrapping/` | Docker / `uv`（独立 `v2d_gaussian_wrapping` env + CGAL `tetra_triangulation`） | 从 Depth Pro 2-L 静态深度点云 + ViPE4D/精修相机位姿 + SAM 3.1 动态掩码重建封闭纹理静态场景 `scene_mesh.{ply,obj}`、定向高斯 `scene_gaussians.ply` 与轻量化碰撞网格 `scene_collision_mesh.obj`，随 GeoCalib 同步重力对齐并导出 Three.js 预览；单目视角覆盖不足区域的补全与多物体/铰接结构拆解仍缺失 |
| **Retargeting** | **EMR** (`Beat-in-our-hearts/EMR`) + `v2d_task_library_loader` | `emr==0.2.6` + `frax==0.2.0` + `elastiqp[jax]`（CPU float64） | `robotic_grounding/.../retarget/emr_backend.py`、`robotic_grounding/scripts/retarget/` | Docker (`/opt/emr-venv`) / `uv` (`v2d_retarget_emr`) | 支持物体交互网格感知双手 Sharpa Wave (`InteractionMeshRetargeter` / `DexterousTeleopRetargeter`)、SOMA→G1 全身 (`LocomotionRetargeter`)、Vega Sharpa（EMR hand-first + `frax` 双臂 IK）及 Dex3 (`frax` DiffIK) |
| **仿真与 RL（Virtuoso）** | **Virtuoso**（独立包） + 原生 `MuJoCoWarpBackend` | JAX `0.10.2`, `optax 0.2.8`, `newton 1.2.0`, `mujoco-warp 3.8.1`, `warp-lang 1.14.0`, `safetensors 0.8.0` | `robotic_grounding/virtuoso/` | 独立 `uv` | 脱离 FlashCHORD，通过 `SimBackend` 协议解耦仿真；直读 Stage 2 `motion_v1` Parquet 与可选 Stage 1 `scene_collision_mesh.obj`；支持 GPU 回放与 Stage 4 并行扰动 `joint_rollout` 导出（当前适配 Vega 单刚体） |
| **仿真与 RL（Isaac Lab）** | **Isaac Lab 3.0.0** + RSL-RL 5.5.1 | `nvcr.io/nvidia/isaac-lab:3.0.0`（Isaac Sim 6.2 / Python 3.12 / PyTorch 2.11 + CUDA 13.0 / USD / PhysX） | `robotic_grounding/` | Docker | 当前为 model-free PPO 训练（Vega 支持参考接触跟踪与关节功率惩罚奖励）、相机渲染与 GR00T 采数 |
| **仿真与 RL（FlashCHORD）** | **Newton 1.2.0 + MuJoCo-Warp 3.8.1** | JAX `0.10.2`, `warp-lang 1.14.0`, `coacd 1.0.11`, `usd-core 26.5`, `viser 1.0.30` | `robotic_grounding/flash_chord/` | Docker / `uv` | 保留 model-free FlashSAC / PPO 基线与调试工具 |
| **源视角回放与背景迁移** | EgoMatrix 回放 | Vega Sharpa 58 关节、URDF FK、libigl、OpenCV | [`egomatrix_replay.py`](robotic_grounding/groot_finetune/egomatrix_replay.py) | `v2d_egomatrix` 的 `replay` 依赖 | 离线导出筛选后的单物体轨迹，使用预清理背景或掩码修补，支持给定目标相机与刚体变换 |
| **策略微调与闭环评估** | **Isaac-GR00T N1.7** + LeRobot | 外部 `Isaac-GR00T` checkout (`uv run python`) | `robotic_grounding/groot_finetune/` | 独立 Python 3.10 | 当前仅配置 `vega_sharpa_joint` 与 `lift_hold` 任务评估 |
| **基础设施 / 运行时** | Docker + `uv` 双后端 | PyTorch `2.7.0+cu128`（GenIA 独立 `2.8.0+cu128`，Pi4 独立 `2.12.1`），CUDA 12.8 / 13.0 | `reconstruction/modules/v2d_docker/container.py`、`reconstruction/scripts/setup_cluster_uv.sh`、`tools/e2e/` | `V2D_RUNTIME=auto\|uv\|docker`、`run_e2e.sh --runtime docker\|uv` | 支持单机 Docker 与无 Docker/sudo GPU 集群（15 个按模块隔离的 `uv` 环境 + HF / Apple CDN / ModelScope 多源权重下载） |

### 3.1 单目手物交互的输入与验收

`./run_e2e.sh reconstruct` 默认运行 EgoMatrix。已配置 [E2E 工作流](docs/e2e_workflow.md) 的运行目录可以直接使用以下命令。

```bash
./run_e2e.sh reconstruct --video "$VIDEO" --haco-npz "$CONTACT_NPZ"
./run_e2e.sh inspect
./run_e2e.sh retarget --embodiment vega
```

- `--haco-root` 可直接调用已配置的 HACO_RELEASE。`--haco-npz` 接收按视频帧对齐的左右手逐顶点概率。两者只能选一个。都省略时，使用距离和法向估计接触。
- `manifest.json` 的 `sources.object_tracking` 记录物体尺度、每帧内点数和重投影误差。`hand` 和 `hold` 表示短时推算，`reacquired` 表示恢复视觉追踪，`missing` 帧没有有效位姿。
- `result.npz` 保持原接口。`contacts.npz` 保存左右手接触区间、目标点、法向、权重、间隙和穿透量。先看 `manifest.json` 中的接触来源与稳定目标帧数，再用 Three.js 的 `Contacts` 开关核对抓取、持物和松手。
- [模块说明](reconstruction/modules/v2d_egomatrix/README.md) 列出安装、重跑、精修参数、回放命令和与论文的差异。

### 3.2 静态场景重建与旧结果检查

**先用同一次训练的结果检查导出。** 用新版 Viewer 打开包含 `result.npz`、`manifest.json` 和原始 `scene_gaussians.ply` 的结果目录。Viewer 会在内存中应用 Gaussian Wrapping 的 `filter_3D`，同时修正尺度和透明度。只保留了旧 SPZ 的场景无法恢复已丢失的滤波半径。若旧 `.h2s` 的清单还指向带该字段的 PLY，Viewer 会优先用它恢复。

要单独重导出，在仓库根目录用安装了 `v2d_dataset` 依赖的 Python 运行下面的命令。将 `RESULT` 换成实际的结果目录，确认清单中的 `static_scene.gaussians_ply` 指向与相机同坐标系的 PLY。新目录里的 `dataset.json` 应包含 `metadata.scene_export_version = 2`。

```bash
RESULT=/path/to/result_slam_gravity_aligned
PYTHONPATH=reconstruction/modules python - "$RESULT" "$RESULT-fixed.h2s" <<'PY'
import sys
from v2d_dataset import legacy_bundle_to_h2s
legacy_bundle_to_h2s(sys.argv[1], sys.argv[2])
PY
```

**相机和静态几何的修复需要重跑。** Docker 用户重建 `v2d_vipe4d` 和 `v2d_gaussian_wrapping` 镜像。集群用户执行 `bash reconstruction/scripts/setup_cluster_uv.sh v2d_vipe4d v2d_gaussian_wrapping`。随后按原参数重新运行启用 `--run_slam` 和 `--run_static_scene` 的重建。ViPE4D 固定相机内参，使用 Pi4 动态预测和 SAM 前景掩码。GW 仅平移训练图像和掩码以匹配居中主点，深度仍沿原图射线反投影。训练、邻帧匹配与纹理精修都排除被遮挡区域。

- 检查 `slam_poses/slam_intrinsics_report.json` 的 `fixed_intrinsics` 和 `scale_alignment.scale_aligned`。`static_track_transfer` 用偶数帧三角化、奇数帧测量 Pi4 静态轨迹的像素误差。它只衡量内部一致性。样本不足或视差退化时误差为空。
- 检查 `static_scene/colmap_dataset/colmap_manifest.json` 的 `training_offsets_xy` 和 `depth_consistency`。至少两个邻帧支持时才融合深度。至少两个邻帧观测到更远的表面且没有支持时才剔除种子点。更近的遮挡物不会单独触发剔除。
- 在同一帧、相同相机参数下对照原始视频、GW 原生渲染、新 PLY 和 SPZ，再小幅移动 Orbit 检查桌边、托盘和手移开后的区域。重导出只能修正表示差异，缺少观测的区域仍可能有孔洞。

### 可选 SimFoundry 场景

用 `reconstruct --simfoundry-repo ../SimFoundry` 在同一视频上追加上游重建，或用 `simfoundry --scene "$SCENE"` 离线查看已有场景。上游生成可能调用 Gemini 等远程服务。完成 Vega 重定向后，用 `simfoundry --fixed iter_2` 选择要固定的背景物体，离线导入时同时指定 `--scene`。实例名以实际清单为准，避开手和被操作物体。

[接入说明](docs/simfoundry.md) 覆盖相机配准、有限桌面、分件碰撞、仿真和训练。当前仅接入 Vega / Virtuoso 的物理场景，保留一个动态刚体。未接入多动态物体、关节、Isaac Lab 或相机渲染。

---

## 4. 仓库内置的其他非主线模块

除上述主线外，`reconstruction/modules/` 中同时包含以下可选或专用模块：

- **旧版联合位姿精修** 通过 `--run-gsplat-refinement` 显式启用 `v2d_gsplat_refinement` 的 2DGS 路径，保留旧数据集和对照实验的入口。
- **备选单目模块**：`v2d_foundation_pose`、`v2d_moge`、`v2d_sam2`（SAM 3.1 兼容层）、`v2d_sam3d`、`v2d_grounding_dino`、`v2d_wilor`、`v2d_hamer`、`v2d_hawor`、`v2d_mediapipe`、`v2d_hand_alignment`、`v2d_ego_hand_reconstruction`（ViPE + Dyn-HaMR）、`v2d_unidepth`、`v2d_depth_anything`、`v2d_cari4d`
- **多视角 / 立体视觉模块**：`v2d_rosbag`、`v2d_mv`、`v2d_mv_calibration`、`v2d_mv_preprocess`、`v2d_mv_postprocess`、`v2d_foundation_stereo`、`v2d_cusfm`、`v2d_bundlesdf`、`v2d_hoi_object_reconstruction`、`v2d_detectron2`、`v2d_sam3d_body`、`v2d_face_detector`
- **基础库与工具**：`v2d_common`、`v2d_docker`、`v2d_depth`、`v2d_mesh`、`v2d_viz`、`v2d_pipelines`

---

## 5. 当前核心缺口与待替换项

1. **完整 Sim-Ready 场景重建与仿真接入（P0）**
   - 静态碰撞网格 `scene_collision_mesh.obj` 已可在 Virtuoso (`MuJoCoWarpBackend`) 中自动加载，但完整静态场景资产（`scene_mesh.{ply,obj}`、`scene_gaussians.ply`、`scene_collision_mesh.obj`）尚未接入 Isaac Lab / FlashCHORD 的仿真加载与闭环视觉渲染。
   - SimFoundry 可导入固定道具的摩擦和静置位姿。低视角覆盖区域补全、时变支撑关系、铰接结构及物理参数辨识仍待实现。
2. **可微世界模型 RL 训练范式（P0，目标对标 [Virtuoso](https://virtuoso-piano.github.io/)）**
   - 已将 Virtuoso 抽离为与 `flash_chord/` 平级的独立包 [`robotic_grounding/virtuoso/`](robotic_grounding/virtuoso/)，通过 `--rl-backend virtuoso` 成为 Stage 3 一等后端，不再依赖 `flash_chord`。
   - 通过 `SimBackend` 协议解耦物理引擎，内置轻量原生 `MuJoCoWarpBackend`（直连 `newton.ModelBuilder + SolverMuJoCo`），支持直接加载 Stage 2 `motion_v1` Parquet、可选 Stage 1 `scene_collision_mesh.obj` 碰撞网格、设备端回放以及面向 Stage 4 `collect`（`.safetensors` 自动路由）的并行扰动 `joint_rollout` 批量导出。
   - 待继续推进：多任务 `Sequence[TaskSpec]` 预训练与新任务分钟级微调、接触/终止预测头、长期接触稳定性与同预算对比评测、多物体/铰接体支持及真机高频平滑/前馈控制接口。
3. **重建链路其余待升级组件（P1）**
   - 标定/深度/重力串联链路（AnyCalib + Depth Pro 2-L + GeoCalib）的一体化精度与鲁棒性。
   - 评估 Point2Pose 在低纹理、对称物体及长时间遮挡场景中的重定位质量，并扩展到多物体。
   - EgoMatrix 需要在真实视频上评估接触目标覆盖、穿透、间隙与物理回放成功率。手物优化目前依赖单个刚体和单个支撑平面。
4. **Stage 0 视频语义切分接入（P2）**
   - NVIDIA Flora 当前默认关闭且未接入 `run_e2e.sh`，启用前需补齐编排入口与面向 SAM 3.1 的结构化物体短语抽取。
