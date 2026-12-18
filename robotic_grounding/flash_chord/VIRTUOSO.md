# Human2Sim 如何用可微世界模型训练 Vega 抓取策略

Stage 3 支持实验选项 `--algo virtuoso`。选择后，FlashCHORD 的仿真器继续运行，新的 JAX 训练器接管原先由 FlashSAC 或 PPO 完成的专家策略训练。Stage 0–2 保持原样。Stage 4 可以读取单独导出的关节轨迹。现有算法和默认值保留，便于比较训练效果和切回原方案。

**适用范围**　首个例子选用 `tissue_box_simple`、Vega Sharpa 和一个自由刚体。实验版不支持浮动双手、G1、多物体或铰接物体。

**代码来源**　[Virtuoso 方法页](https://virtuoso-piano.github.io/)公开了训练目标、网络分工和钢琴实验参数。核对的[网站源码](https://github.com/virtuoso-piano/virtuoso-piano.github.io/tree/efc34cd4c98cedbff1b995d7d35cfec095d1fe7c/policy)包含浏览器端推理、钢琴仿真和 Actor 权重。没有在这个版本中找到完整的训练入口、世界模型训练器或 Critic 训练器。这个训练器依据公开方法独立实现，没有引入钢琴权重。若需对照完整的同类训练代码，可看官网引用的 [SuperMimic](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/learners)，其任务和框架是 G1、mjlab 和 PyTorch。

## 1. 从弹琴迁移到抓取

| 钢琴任务中的信号 | Vega 实验版如何处理 |
| --- | --- |
| 乐谱、未来音符与指法 | 从 Stage 2 的 Parquet 构建参考关节、指尖、物体位姿。策略读取当前帧和 4 帧后的误差，20 Hz 下前瞻 0.2 秒 |
| 双手与琴键的动态状态 | 按关节名绑定 58 个关节的位置与速度、10 个指尖、物体位置与四元数、物体线速度和角速度、动作滤波状态 |
| 机器人网络与琴键网络 | 机器人 MLP 预测关节和指尖运动，物体 MLP 接收物体状态、指尖相对位置和预测指尖位移，预测刚体运动 |
| 按键准确度与手指跟踪 | 用物体位置和朝向、指尖与关节跟踪误差、目标变化及动作幅度构成可微代价。没有复刻全部 Warp 接触奖励 |
| 策略输出 | 生成 58 维归一化残差。经过有理映射、残差 EMA、参考目标叠加、关节限位及最终目标 EMA 后交由底层控制器执行 |
| 演奏评估 | 在关闭虚拟物体辅助力的仿真中从第 0 帧独立执行。另用任务定义判断抬升、保持和放置是否成功 |

EMR 轨迹提供目标与初始姿态。世界模型需要学习机器人改动作以后物体怎样运动，因此训练标签来自策略和探索噪声驱动的物理交互。只读取示范轨迹无法覆盖抓偏、打滑、掉落等状态。

## 2. 复现 Vega Sharpa 抓纸巾盒

### 单环境 CPU 验证

在仓库根目录执行。Git LFS 需要拉取机器人网格、物体资产和实际 Parquet。示例数据位于 `robotic_grounding/source`，验证入口同时使用同一仓库的 `groot_finetune`。命令假设已安装 FlashCHORD 的 `train` 依赖。使用自身 Python 环境时可以省略 `uv run --extra train`。

```bash
DATA=robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/processed
MESH=robotic_grounding/flash_chord/src/flash_chord/assets/meshes/vega_sharpa/v2
git lfs pull --include="$MESH/**,$DATA/tissue_box_simple*,$DATA/sequence_id=tissue_box_simple/robot_name=vega_sharpa/**"

cd robotic_grounding/flash_chord
PYTHONPATH=.. JAX_PLATFORMS=cpu uv run --extra train python scripts/verify_virtuoso_tissue.py \
  --device cpu --compare-zero --output-dir logs/vega_tissue_cpu
```

使用空输出目录。脚本训练后重新建场景，从第 0 帧执行确定性策略，调用 `load_replay_export` 校验 58 个关节及物体顺序，再调用仓库的 [纸巾盒评估配置](../groot_finetune/task_profiles/tissue_box_lift_hold.json) 检查物体高度。跟踪失败、轨迹不完整或放置失败都会返回非零退出码。传入 `--checkpoint /path/to/virtuoso_policy_256.safetensors` 可跳过训练。输出包括权重、`embodiment.json`、`rollout/` 和 `metrics.json`。带 `--compare-zero` 时还会独立运行零残差控制，并保存高度曲线 `lift.csv`。

**场景假设**　这段序列开始时纸巾盒静止在桌上。原操作场景关闭了地面，关掉物体辅助力后盒子会先于抓取下落。该实验用盒子首帧碰撞网格的最低点确定固定平面高度，约为 0.809 m。盒子采用单个凸包。平面不会跟随轨迹，整个仿真不施加虚拟物体辅助力。其他配方保持原有地面设置。若物体初始悬空、需要凹形碰撞或桌面并非水平，需重新设置支撑和碰撞几何。

**本次核验**　仓库自带的 `tissue_box_simple`，默认随机种子 42，单环境训练 256 步，预热 32 步，策略更新 224 次。Actor 输出层从零开始，学习率为 `5e-7`。第二轮只将训练器的 `training.seed` 改为 43，重置种子仍为 42。另一次保持种子 42，将学习率改成 `2e-6` 时出现跟踪失败。下表使用 20 Hz 的动作前物体位置，连续保持时间按高度至少 5 cm 的最长连续帧数计算。

| 物理仿真 | 记录帧数 | 最大抬升 | 连续保持 | 结束时相对初始高度 | 任务结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| 训练后策略，种子 42 | 518 | 10.70 cm | 135 帧（6.75 s） | −0.33 mm | 通过 |
| 训练后策略，种子 43 | 518 | 10.55 cm | 131 帧（6.55 s） | −0.33 mm | 通过 |
| 零残差，执行参考关节目标 | 518 | 10.54 cm | 131 帧（6.55 s） | −0.33 mm | 通过 |
| 较大学习率 `2e-6` | 256 | 9.94 cm | 48 帧 | 跟踪提前终止 | 失败 |

零残差也能完成任务。种子 42 的策略与零残差对照之间，实际关节目标的均方根差仅为 0.000262 rad。这里的结果来自调参用的同一条示范，说明训练、物理回放、数据导出和任务判定能连通，无法据此估计跨场景成功率或与 FlashSAC 的性能差距。该任务按高度判定抬起、保持和稳定放置，没有独立验证抓握力或最终水平位置。

### 使用已有 E2E run

回到仓库根目录。当前 run 需已完成 Vega 重定向，且 FlashCHORD 环境和资产已就绪。

```bash
./run_e2e.sh train-expert --rl-backend flash_chord \
  --embodiment vega --algo virtuoso --num-envs 32 --max-iterations 256 --dry-run
```

输出应包含 `scripts/train_virtuoso.py` 和 `experiment=dexmate_sharpa_virtuoso`。去掉 `--dry-run` 才会启动训练。建议在单独的实验 run 中测试，E2E 会保存该 run 最近使用的算法。如要直接运行多环境训练，可用下面的独立入口。

```bash
cd robotic_grounding/flash_chord
MOTION="$PWD/../source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/processed/sequence_id=tissue_box_simple/robot_name=vega_sharpa"
OUT="$PWD/logs/virtuoso_tissue"
uv run --extra train python scripts/train_virtuoso.py \
  "task.parquet='${MOTION}'" "output_dir='${OUT}'" \
  scene.world_count=32 training.iterations=256
```

每轮每个环境前进一个控制步。这个示例产生 8,192 条物理转移，前 32 轮仅更新世界模型，之后每轮做两次模型更新和一次策略与价值更新。上表的成功结果只覆盖单环境 CPU 配置，多环境训练会改变采样分布，需要重新评估。默认的模型监督长度为 4 步，策略想象长度为 8 步，分别对应 0.2 和 0.4 秒。钢琴项目使用 50 Hz、10 步监督和 32 步想象。这里先用较短的想象窗口控制接触预测的累积误差。

E2E 输出目录是当前 run 下的 `train_expert/vega/virtuoso/`。独立入口写入上面的 `OUT`。文件名后缀是总转移数。实验策略文件 `virtuoso_policy_8192.safetensors` 用于下节导出，`virtuoso_models_8192.safetensors` 保存动力学网络和 Critic。两者都没有保存优化器或回放池，暂不支持断点续训。请为每次独立实验选不同输出目录。

## 3. 看代码时从这里开始

以下路径均相对于 `robotic_grounding/flash_chord/`。外层调度位于仓库根目录的 `tools/e2e/cli.py` 和 `tools/e2e/stages.py`。

| 路径 | 作用 |
| --- | --- |
| `scripts/train_virtuoso.py` | 按参数选择训练或导出 |
| `scripts/verify_virtuoso_tissue.py` | 用现有任务合同对独立仿真结果判分，可同时运行零残差对照 |
| `src/flash_chord/configs/train_virtuoso.yaml` | 训练预算、模型宽度、学习率、回放窗口、预热和导出参数 |
| `src/flash_chord/configs/experiment/dexmate_sharpa_virtuoso.yaml` | 20 Hz、每步 10 个物理子步、Vega 动作与控制、关闭虚拟物体辅助力 |
| `src/flash_chord/training/virtuoso/vega.py` | 复用 `setup_scene`、`RLEnv` 和 `WarpRLEnv`，绑定仿真状态、参考轨迹、指尖坐标和目标动作。将 Newton 的 xyzw 四元数转为 wxyz |
| `src/flash_chord/training/virtuoso/runner.py` | 按时间和环境编号存储回放。先复制终态，再局部重置。采样窗口在终止或截断后屏蔽剩余步 |
| `src/flash_chord/training/virtuoso/model.py` | 残差控制、双网络、开环多步监督、可微奖励、策略更新与 TD(λ) |
| `src/flash_chord/training/virtuoso/export.py` | 验证策略和场景配置，单环境从第 0 帧执行，写出回放文件 |

训练世界模型时，从真实物理状态起步，依次输入回放池记录的动作，后面的状态使用模型自己的预测。更新 Actor 时改用当前策略产生新动作。优化目标为沿模型轨迹累积的折扣奖励与最后一步的价值估计之和。梯度通过动作、动力学预测和终点价值回到策略参数。此时只更新 Actor 权重。Critic 单独拟合停止梯度的 TD(λ) 目标，使用 Huber 损失。物理仿真器无需可微。

## 4. 用单条轨迹打通 Stage 4 的数据边界

现有 `collect --rl-checkpoint` 走 Isaac 的 RSL-RL / ONNX 加载器，原有 FlashCHORD 评估器也只识别 PPO 和 FlashSAC。新策略请使用下方的专用导出模式。以下命令按已有 E2E run 举例。在仓库根目录把 `RUN` 设为本次实验的绝对路径，序列名需与训练相同。

```bash
RUN=/absolute/path/to/your/run
MOTION="$RUN/human_motion_data/ego_recon/processed/sequence_id=tissue_box_simple/robot_name=vega_sharpa"
OUT="$RUN/train_expert/vega/virtuoso"
cd robotic_grounding/flash_chord
uv run --extra train python scripts/train_virtuoso.py \
  "task.parquet='${MOTION}'" scene.world_count=1 \
  "export.checkpoint='${OUT}/virtuoso_policy_8192.safetensors'" \
  "export.contract='${RUN}/contracts/embodiment.json'" \
  "export.directory='${RUN}/virtuoso_rollout'"
```

独立训练时可保留上一节的 `MOTION` 和 `OUT`，另提供匹配的 Vega 合同 JSON。导出目录必须为空。输出的 `manifest.json` 和 `episode_000000.npz` 供 `groot_finetune/replay_export.py` 校验和 `scripts/rsl_rl/replay_record.py` 相机回放使用。

- 每帧记录动作前的 `joint_pos[T,58]`、`object_pose[T,1,7]` 和最后一个物理子步的绝对位置目标 `action_target[T,58]`。依合同重排为右臂 7、右手 22、左臂 7、左手 22。
- 只有无跟踪失败地走完整段参考才标为回放候选。这个标记不能证明任务成功。纸巾盒示例还要按 `tissue_box_lift_hold.json` 检查 10 cm 抬升、连续 20 帧至少 5 cm、稳定放置和下降限制。
- 核对 Isaac 场景物体名、根坐标系、时长及关节顺序。若 Isaac 使用清洗后的名称，需要显式映射。保留配置中的 `task.motion_speed=0.5` 时，帧数由参考重采样决定，批量选择前要与目标帧数核对。
- 当前只导出确定性单条轨迹。未接入自动批量 `collect`、相机录制或 GR00T 微调，也未修改 Isaac 的策略加载器。

## 5. 决定何时替换默认算法

先在现有 FlashCHORD 环境做 CPU 单测。

```bash
cd robotic_grounding/flash_chord
uv run --extra train --extra dev python -m pytest -q tests/training/test_virtuoso.py
```

再用相同的场景、控制频率、初态分布和真实仿真步数对比零残差、FlashSAC 与实验策略。Vega 的现有 FlashCHORD 配方是 FlashSAC，PPO 配方只适用于浮动双手。各策略最终评估都应关闭辅助力，训练阶段使用的辅助力和奖励差异要单列。

1. 留出独立物理轨迹，分别测第 1、4、8 步的物体位置、角度和指尖误差，单列接触开始、松脱和掉落实例。
2. 从首帧比较无辅助的实际任务成功率、物体漂移、动作抖动、总仿真步数和墙钟时间。检查想象回报上升时物理成功率是否也提高。
3. 用 Isaac 重放核对首帧与末帧，确认没有坐标轴、关节顺序、时间偏移或终态被重置的问题。通过后再扩展扰动采数和批量合约验证。

原型使用 CPU 回放和同步快照，速度受主机传输限制。仿真保留执行延迟和积分控制，模型只显式复现残差映射与目标滤波，其余部分通过数据拟合。想象中按参考结束截断，尚未单独预测接触失效或提前终止。跨任务预训练、分钟级适配和真机部署均未验证。若接触误差过大，优先补充控制器内部状态、接触与失效预测，再增加想象长度。
