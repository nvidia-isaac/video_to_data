# EgoMatrix 单目手物交互重建

这是根据 [EgoMatrix 论文第 3 节和附录 A、B](https://arxiv.org/html/2610.18822v1) 在 Human2Sim 中独立实现的版本。输入为单目视频和一个目标物体的提示词，支持单手操作以及双手共同操作同一个刚体。结果可以在 Three.js 中逐帧检查，也可以送到 EMR、Vega Sharpa 和 Isaac Lab。

## 运行入口

首次使用按 [E2E 工作流](../../../docs/e2e_workflow.md#route-a-reconstruct-a-raw-video) 完成 `init` 和 `setup`，为每条新视频使用单独的运行目录。已有安装需要更新宿主机包、EgoMatrix 和数据加载器。Docker 的构建列表和集群的 `setup_cluster_uv.sh` 都已包含新模块。在已有完整 uv 环境的机器上可以单独更新以下环境。

```bash
export V2D_CLUSTER_ROOT=/data/shared/human2sim
export V2D_UV_ENV_ROOT="$V2D_CLUSTER_ROOT/envs"
bash reconstruction/scripts/setup_cluster_uv.sh v2d_host v2d_egomatrix v2d_task_library_loader
"$V2D_UV_ENV_ROOT/v2d_host/bin/python" -m v2d.egomatrix.docker.download_point2pose \
  --output_dir reconstruction/data/weights/point2pose
```

在仓库根目录运行。以下示例使用已有的 tissue_box 任务配置和离线 HACO 概率。

```bash
VIDEO="$PWD/reconstruction/assets/tissue_box.mp4"
./run_e2e.sh reconstruct --video "$VIDEO" --haco-npz /data/tissue_box_contacts.npz
./run_e2e.sh inspect
./run_e2e.sh retarget --embodiment vega
```

若更换已完成阶段的求解器，用 `--force --egomatrix` 重新运行并更新后续阶段。`--run-gsplat-refinement` 选择旧版 2DGS。底层统一入口 `v2d_pipelines/run_ego_reconstruction.py` 也默认选择 EgoMatrix，使用下划线形式的参数。`--object-mesh` 可以提供 OBJ，已知尺寸正确且单位为米时再加 `--skip-object-scale-estimation`。仅在快速连通性检查时缩短默认的 `--egomatrix-coarse-steps 45 --egomatrix-local-steps 1000`。

### Point2Pose 追踪

安装脚本从 [Point2Pose](https://github.com/tzuyuan/point-to-pose/tree/51856226610df75e5c06e8de545bd27f7c4ba99c) 和 [TAPNet](https://github.com/google-deepmind/tapnet/tree/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b) 固定版本提取运行所需的 PyTorch 模块和许可证。需要 Git 和网络。`setup` 下载官方 `causal_bootstapir_checkpoint.pt` 并校验 SHA-256。底层入口的 `--point2pose_weights` 可指定其他权重目录。已有 Docker 环境需要重新安装宿主机包并重建 `v2d_egomatrix` 镜像。

- **点图与定位。** 在 OBJ 自身坐标系中，用 libigl 从球面 42 个方向渲染网格，支持 UV 纹理和顶点色。去除背景并校正曝光后，选取最多 8 个视频帧与渲染缩略图比较，按 15 度间隔搜索平面内旋转。分配 16 个候选视角，每个视角最多 28 个角点和补充表面点，交给上游 `TapirTracker`。每帧按物体掩码裁剪，恢复到原图像素坐标后排除手、遮挡与高不确定度的点。用上游 `PnPClusterRANSACRegister` 估计绝对位姿。EPnP 共识不足时使用 AP3P 重试。两者均要求至少 8 个内点且内点率至少为 15%，并检查重投影、正深度和可见表面覆盖率。建图与筛选针对单目视频实现，未使用上游 RealSense 演示程序。
- **尺度与视角。** 用同一像素的实测深度和射线首交深度求比值，按帧和序列取对数中位数。尺度只写入一次网格和位姿平移，旋转保持刚体变换。标记为可信尺寸的外部 OBJ 使用倍率 1。GenIA 第二轮只用有视觉观测的帧构造等效相机。参考帧失跟或视角增益不足时直接采用第一轮模型。
- **手部运动。** 借鉴 [ComPose](https://arxiv.org/abs/2605.23523) 的手部辅助思路，自行实现几何估计。使用物体附近的 MANO 蒙皮区域，各区域投一票，根据刚体残差迭代降权。至少三个分布足够分散的区域支持同一运动时，使用该手传播位姿。双手时选择支持度更高的一侧。未接入 ComPose 的学习式校正器。手部证据不足时在世界坐标系中保持物体，关闭 SLAM 时按静止相机处理。最多连续推算 12 帧，之后保留无效标记，直到重新获得视觉定位。最后联合优化内点重投影、刚体探针在世界坐标系的加速度和遮挡期运动约束。
- **诊断。** `egomatrix/point2pose-*/{provided,pass1,pass2}/tracking.json` 和最终 `manifest.json` 的 `sources.object_tracking` 包含每帧 `mode`、内点数和中位重投影误差（像素）。`visual` 与 `reacquired` 表示视觉观测，`hand` 与 `hold` 表示推算，`missing` 表示无效。旋转对称、纹理稀少或模型外观与视频差异大时容易失跟。完全无法定位时会报错。

### 接触概率

| 参数 | 数据和行为 |
|---|---|
| `--haco-npz FILE` | 每个有效手侧一个 `left` 或 `right` 数组，形状 `[T,778]`，有限概率在 [0,1] 内。按解码帧从 0 排列，保留遮挡帧，按 MANO_RIGHT 顶点顺序，左手镜像不重排顶点。输入错误会中止运行。 |
| `--haco-root DIR` | 使用已安装的 [HACO_RELEASE](https://github.com/dqj5182/HACO_RELEASE) 及其 HaMeR 主干、MANO 资源和 `release_checkpoint/haco_neurips_hamer_checkpoint.ckpt`。从 ViDiHand2 读取手框并翻转左手裁剪。优先用 `V2D_HACO_PYTHON`，其次使用 `DIR/.venv/bin/python`，最后使用宿主机 Python。该推理在宿主机的独立 CUDA 环境执行，生成 `egomatrix/haco.npz`。 |
| 不提供 | 通过表面距离和法向估计逐顶点置信度。`manifest.json` 的 `egomatrix.contact_source` 为 `geometry`，有学习预测时为 `haco`。这个估计依赖初始几何，容易遗漏相距较远的真实接触。 |

两种 HACO 输入互斥。仓库不分发 MANO、HACO 或 HaMeR 权重。仅使用来自可信来源且已获授权的模型和代码。

## 求解步骤

1. **标定尺度。** `observations.py` 在可见手掩码中向原始 MANO 表面发射相机射线，统计手深度与 Depth Pro 2-L 深度的对数比，先对每个手帧取中位数，再对序列取中位数并取指数。校正深度写到 `egomatrix/depth/`，供 ViPE4D、物体建模和追踪、静态场景与预览共享。没有有效重叠会报错。原始深度保留。
2. **初始化与支撑。** 使用 Point2Pose 的米制网格和轨迹。用采样轮廓、可见性、深度顺序和间隔优化平移。右手有效时固定右腕。GeoCalib 提供世界向上方向，至少三个稳定的非接触帧才估计支撑高度，抓握时允许抬离桌面。
3. **逐手分段。** 将掩码邻近度 `P` 与附近顶点置信度 `H` 合成 `(0.65 H + 0.35 P) P`，用五帧中值滤波。保留阈值为 0.38，区间须含至少三个达到 0.68 的帧，邻近度足够且连续有效时合并至多八帧的间隙。
4. **多起点刚体优化。** 对概率大于 0.8 的顶点沿视线从 −85 到 85 mm 每 5 mm 扫描。利用连通片的射线交点次序、命中率和间隙，保留零偏移及四个多样化起点。没有候选顶点或未接触时仅保留零偏移。双手共有一个物体位姿，每帧最多联合求解 25 个组合。射线目标逐步过渡到最近表面和法向约束。优先选择满足几何阈值的候选，否则保留违反量最小者。二阶动态规划考虑相对手物运动和世界坐标系下的加速度，随后做时序精修。接近和释放时在相邻帧中点加做穿透采样，不能保证连续时间内完全无碰撞。
5. **固定物体，精修手。** 保留深度差不超过 15 mm 且反向法向相似度大于 0.5 的交点。在局部稳定的抓握分段内，按每个 MANO 顶点在物体坐标系中用 DBSCAN 聚类，半径 5 mm，最少 3 个样本。主簇的中心样本作为固定表面目标。根据蒙皮区域补充对向支撑，逐连通片归一化。优化腕平移、腕旋转和 15 个指关节，Adam 学习率分别为 0.001、0.005 和 0.0055，残差上限分别为 60 mm、0.35 rad 和每关节 0.45 rad。松手时关闭接触吸引，保留双向穿透、桌面和运动约束。

## 结果与验收

`$RUN/reconstruction/egomatrix/initial/` 保存精修前的输入。E2E 的最终目录为 `$RUN/reconstruction/result_slam_gravity_aligned/`。`result.npz` 沿用现有的位姿、MANO 参数、有效性和相机接口。物体尺度已烘焙到 `mesh.obj`，禁止二次放大。`contacts.npz` 中将下表的 `side` 替换成 `left` 或 `right`，整段缺失的手没有对应键。

| 字段 | 形状 | 语义 |
|---|---|---|
| `side_score`、`side_contact` | T | 滤波得分和接触布尔值 |
| `side_target_object`、`side_normal_object` | T × 778 × 3 | 物体局部坐标下的表面目标（米）和朝外单位法向。使用同帧 `object_to_world_transform` 变换，法向只旋转 |
| `side_weight` | T × 778 | 正权重标识稳定目标。无目标帧全零 |
| `side_gap_m`、`side_penetration_m` | T | 加权目标间隙与手顶点最大穿透深度。统计间隙时仅用正权重帧，统计穿透时仅用有效帧 |
| `candidate_count`、`chosen_candidate`、`violation_m` | T | 刚体候选数、选中下标及其约束违反量。无效帧候选数为零 |

`manifest.json` 的 `egomatrix` 记录尺度、接触来源、每侧接触帧和稳定目标帧数、间隙与穿透的第 95 百分位（毫米）。有接触而无稳定目标意味着几何证据不足。用 `threejs_scene/index.html` 中的 **Contacts** 查看黄色目标点，特别检查抓取前后、手被遮挡和物体刚离开支撑面的时刻。

### 重定向与物理训练

Three.js 在状态栏显示追踪方式并隐藏无效物体。固定频率的重定向需要连续参考，数据加载器只在读取时对缺帧的手和物体做世界坐标插值，首尾空缺采用最近有效姿态。原始有效性与接触标签保持不变。长时间缺帧的插值可能失真，重定向前用 `inspect` 检查缺帧数。存在 `contacts.npz` 时，E2E 为浮动手和 Vega 选择 EMR 关键点模式。Vega 将左右手接触区间映射到重采样时间轴，再通过机器人正向运动学探针与物体表面距离复核。Isaac Lab 的 Vega 训练在手物关键点和力闭合奖励上增加接触跟踪、误接触、漏接触与机械功率项，权重是本仓库初值。FlashCHORD 保留原训练配方。

### 成功轨迹的同步视频

运行现有 `collect` 之后，在装有 `lib[replay]` 的环境中执行。`RUN` 指向已完成采集的绝对运行目录。需要 Git LFS 的 Vega 视觉网格。

```bash
cd robotic_grounding
"$V2D_UV_ENV_ROOT/v2d_egomatrix/bin/python" -m groot_finetune.egomatrix_replay \
  --export-dir "$RUN/selected" \
  --bundle "$RUN/reconstruction/result_slam_gravity_aligned" \
  --frames "$RUN/reconstruction/frames" --masks "$RUN/reconstruction/masks" \
  --urdf source/robotic_grounding/robotic_grounding/assets/urdfs/vega_sharpa/vega_sharpa_reduced.urdf \
  --output "$RUN/paired"
```

只读取通过现有 `source_success` 筛选的单物体 Vega 轨迹。每条轨迹输出 `rgb.mp4` 和 `paired.npz`，包含完整关节状态、动作目标、物体位姿与每张画面的状态和相机下标。该输出独立于三相机 GR00T 录制。`source_success` 沿用采集器的超时判定，任务完成度仍需单独评估。

建议传入预先清理好的逐帧背景并省略 `--masks`。传入掩码时使用 OpenCV 逐帧修补，未分割的手臂可能残留。源视角默认按首个有效物体位姿配准。新背景需要同时给 `--camera-bundle`、对应背景帧目录和 `--placement world_from_sim.npy`，后者是已对齐支撑面的 4×4 刚体变换。`--table-z` 可显式指定仿真坐标系下桌面高度。

## 验证与适用范围

在装好宿主机编排包的隔离 Python 3.12 环境中，从仓库根目录运行以下 CPU 测试。测试使用合成手网格和短序列，编排测试替代上游感知模型，回放使用合成 URDF。

```bash
python -m pip install -e reconstruction/modules/v2d_common \
  -e 'reconstruction/modules/v2d_egomatrix/lib[replay]' pytest rtree
PYTHONPATH="$PWD/robotic_grounding:$PYTHONPATH" python -m pytest -q \
  reconstruction/modules/v2d_egomatrix/tests tools/e2e/tests \
  reconstruction/modules/v2d_common/tests/test_result_bundle_gravity.py \
  robotic_grounding/tests/test_egomatrix_contacts.py \
  robotic_grounding/groot_finetune/test_egomatrix_replay.py
```

运行实际权重测试时，先在上述隔离测试环境执行 `python -m v2d.egomatrix.lib.install_point2pose`，再指定权重目录。测试渲染带顶点色的旋转网格，检查未知尺度、全遮挡、重新定位以及输出变换。未安装运行模块时，涉及上游 PnP 的测试会跳过。未指定权重目录时，神经网络测试会跳过。

```bash
V2D_POINT2POSE_WEIGHTS="$PWD/reconstruction/data/weights/point2pose" \
  python -m pytest -q reconstruction/modules/v2d_egomatrix/tests/test_point2pose.py
```

本实现使用 ViDiHand2、Depth Pro 2-L、ViPE4D、GenIA、Point2Pose 和现有机器人。它没有实现双物体独立关联、SpatialTracker 候选生成或 SVOR 视频修补。源视角损失采用采样近似，穿透符号依赖网格法向，开放或自交网格会降低可信度。局部优化分窗运行，跨窗口保留前两帧的时间约束。回放使用 CPU 射线投射与方向光阴影，复杂照明和背景遮挡需要额外处理。真实视频、授权权重推理与 Isaac Lab 训练仍需在配置好的 GPU 机器上验收。
