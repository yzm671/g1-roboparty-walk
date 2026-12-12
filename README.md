# G1 步行 V3 固定检查点复测

本分支记录 V3 第 600、700、1300、1600 轮的仿真诊断。沿用第 1300 轮的既定选模结果。训练数据、奖励、终止逻辑和原评测清单均保持不变。下文保留原续训实验说明。

## 重建回放与离线查看页

在项目的 MuJoCo 环境运行，使用原实验的 V3_RUN 和 EXT_RUN。LAFAN_DIR 指向获授权的 BVH 目录，GMR_PYTHON 为已配置 GMR 的解释器绝对路径。WORK 为新建的独立输出目录。渲染需 Xvfb、Mesa 软件渲染、Pillow、Noto Sans CJK 和 FFmpeg。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B diagnose_walk.py "$PROJECT_ROOT" "$V3_RUN" "$EXT_RUN" "$WORK/frames"
python -B analyze_review.py "$PROJECT_ROOT/data/g1_multi_v2" "$LAFAN_DIR" "$WORK/frames"
xvfb-run -a python -B render_review.py "$PROJECT_ROOT" "$WORK" original holdout_05 dev_00 --stride 2
xvfb-run -a python -B render_review.py "$PROJECT_ROOT" "$WORK" test_02 holdout_01
bash merge_review.sh "$WORK"
python -B screen_walk.py "$PROJECT_ROOT" "$LAFAN_DIR" "$GMR_PYTHON" "$WORK/candidates.json"
python -B probe_candidates.py "$PROJECT_ROOT" "$EXT_RUN" "$WORK"
python -B make_review.py "$WORK"
```

- 64 次固定起点回放中有 42 次可与历史结果精确对照，另 22 次为诊断补测。动作在首次终止后冻结。平面误差比较推进一步后的目标，躯干高度差保留评测器检查当前指令帧的逻辑。两段慢放每个控制步均有一帧，其余段落每两步取一帧并保留末步。
- 从原训练来源选取独立窗口，检查同源重叠和评测集同步窗口，包含 60 帧预热。IK 中断时，可给原筛选命令加 `--resume "$CANDIDATE_DIR"`。恢复前检查脚本、动作计划、已完成片段的来源哈希和关节数据。仅在新目录写候选，不重建当前训练集。
- 在间隔 0.4 秒的两个 0.2 秒平均平面速度之间计算向量差的模。两次速度均至少 0.25 m/s、方向差至少 90° 且变化幅度超过原训练集所有窗口最大值的合格片段，写入 `shortlist.json`。筛选只使用参考运动学。第 1300 轮的候选补测单列，不作为未见动作验收。
- `make_review.py` 为这次已归档的四个策略制作单文件 `G1-review.html`，核对策略哈希与关键事件，内嵌 MP4、曲线和表格。也可将视频放在本地输出目录根部，将 diagnostics、details、candidates 和 probe 四个 JSON 放入其 `metrics` 目录后，在本地用 Python 生成。其他实验需先重新核对数据和文字标注。

---

# G1 多段步行 V3 续训实验

本分支检验第 1100 轮出现平台期后继续训练 500 轮能否改善步行。下方的原实验说明适用于未传入 `--extend` 的入口。

## 续训协议

从已完成的 V3 受力组末次检查点恢复 actor、critic、观测归一化、Adam 状态和自适应学习率。仿真环境及采样器按原种子 43 重新初始化。上游检查点不保存正在执行的轨迹和所有随机数生成器状态，因此不能保证逐步等同于未中断的训练。

- 使用 `extension.json`，训练集仍为 60 段动作，受力足滑惩罚、网络和 PPO 超参数保持原值。CPU 64 环境 6 次更新，GPU 128 环境 16 次更新与 4096 环境 12 次更新均独立从原检查点加载。测试权重不进入正式训练。
- 正式续训使用 4096 环境。第 1100 轮已完成，下一次更新编号为 1101，预算上限为 1600。按 100 轮间隔复测原始步行及 4 段开发动作。续训独立计算早停历史，保留连续两次全部达标和连续三次完全退化的停止条件。
- 在新增检查点中按原优先级选模。固定选中策略后才评测 5 段历史测试及 6 段留出动作。两组均已用于先前的最终评测，本次作为回归测试。新目录 `final/base_*.json` 是上一轮选中的 V3 第 600 轮，`final/selected_*.json` 为续训候选。
- `final/selection.json` 保留相对 V2 的开发集改进标准。另与 V3 第 600 轮比较，要求原始步行仍通过、4 段开发动作均走完、达标数不减少、综合分上升、终点和最大足滑均值不增加。另查测试和留出动作是否出现新的提前终止。检查点原件及此前导出均保留。

已完成的 V3 运行目录由 `V3_RUN` 指定，其中需保留 `formal`、`preflight.json` 和 `final`。新目录由 `EXT_RUN` 指定。使用下文原实验对应的环境和数据，在同一仓库中执行。

```bash
SOURCE="$V3_RUN/formal/ppo/model_1100.pt"
TEACHER="$V3_RUN/formal/reviews/1100/policy.pt"
(
  set -e
  export CUDA_VISIBLE_DEVICES=""
  python -m unittest test_monitor test_stance
  python pipeline.py cpu "$PROJECT_ROOT" "$EXT_RUN/preflight" --source "$SOURCE" --teacher "$TEACHER" --extend
)
# CPU 验证通过并在已登记的单卡环境中执行
python pipeline.py gpu "$PROJECT_ROOT" "$EXT_RUN" --source "$SOURCE" --teacher "$TEACHER" --extend
# GPU 释放后执行
CUDA_VISIBLE_DEVICES="" python pipeline.py final "$PROJECT_ROOT" "$EXT_RUN" --source "$SOURCE" --teacher "$TEACHER" --extend
```

---

# G1 多段步行实验 v3 · 支撑期足滑

以 [RoboParty roboparty_train](https://github.com/Roboparty/roboparty_train/tree/6ae2b90c78aa2b30f4c99f2322a2f38f2a656612) 为基础的独立仿真实验，针对 Unitree G1 29 自由度版本。代码复用上游的 RoboLab、RSL-RL 和运动转换工具。没有实机执行入口。

## 动作准备

需要独立准备 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)、[GMR](https://github.com/YanjieZe/GMR)、[Unitree ROS](https://github.com/unitreerobotics/unitree_ros/tree/382cc78ce359d789ed26c7ecdc29b638d9fcd776/robots/g1_description) 与上游仿真环境，按各项目的使用条款获取。仓库不分发原始动捕、模型资产和检查点。

优先复用 [v2 固定版本](https://github.com/yzm671/g1-roboparty-walk/tree/300919b3b0c5f634d4d3bd92ab2c0efc85b43d20) 的 `data/g1_multi_v2`、第 1000 轮检查点与同一模型的 TorchScript 导出。若要从头生成，v2 以 [v1 固定版本](https://github.com/yzm671/g1-roboparty-walk/tree/1110ba14fcb671098ba567c05fb1b86bc68ef4ad) 的多动作检查点为起点。先按 v1 准备动作并保留其 `data/g1_multi_v1`。原 4 段开发集及 5 段历史测试仍读取同一批参考文件。此外保留 6 段从未用于选模的动作，测试人物 4、5 均不参与训练。三组分别报告。

设定环境变量 `PROJECT_ROOT`、`LAFAN_DIR`、`GMR_PYTHON`、`UV_PROJECT_ENVIRONMENT`。上游位于 `$PROJECT_ROOT/repo`，Unitree 源码位于 `$PROJECT_ROOT/data/g1_walk_pilot/unitree_ros`。仅在需要重新生成数据时，在本仓库下执行 `bash prepare.sh`。只使用 CPU，数据写入 `$PROJECT_ROOT/data/g1_multi_v2`。

按首帧的骨盆位置及朝向初始化 GMR，然后每段取 60 帧 IK 预热，随后取 121 帧 30 Hz 原始动捕，重采样到 201 帧 50 Hz。用官方足部碰撞球检查最低点，按平地步行假设平滑校正根高度，重新计算所有位置和速度。此处理不适合腾空动作。以片段为单位隔离训练、开发和测试数据。测试组保留给最终验收。

`quality.json` 记录初始姿态调整前后的几何检查。在连续两帧距地面均不足 8 mm 的足底碰撞球中，取水平速度最小值。若其有效区间中超过 20% 快于 0.4 m/s、中位数超过 0.12 m/s，或峰值关节速度超过 20 rad/s，候选片段不进训练。此项为参考轨迹质量筛查。仿真验收仍基于实际接触力和支撑期积分。保留旧开发及测试集时，`seeded` 字段只代表额外的几何对照。

## 多动作训练

上游子模块锁定 RoboLab `594049c` 和 RSL-RL `9fb0cc6`。训练沿用原来 G1 仿真实验的工程结构，需要用户自行准备对应的本地环境和以下输入。

- `$PROJECT_ROOT/data/g1_walk_pilot/ground.usda` 为本地平面场景。
- `$PROJECT_ROOT/outputs/g1_walk_pilot/g1_walk_official_50hz.npz` 为原始步行回归动作。其哈希记录在 `interface.json`。
- `SOURCE` 指向 v2 多动作第 1000 轮 PPO 检查点，`TEACHER` 指向同一策略的 TorchScript 导出。必须使用可信权重。原始 actor 和 critic 输入分别为 167 和 305 维。
- `RUN` 为新实验的绝对输出路径。在项目 Python 环境中执行以下命令。使用 GPU 前，须先在计算环境内分配单张 GPU，并完成所需登记。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES=""
  python -m unittest test_monitor test_stance
  mkdir -p "$RUN"
  python audit_slip.py "$PROJECT_ROOT" "$TEACHER" "$RUN/slip_comparison.json"
  python pipeline.py cpu "$PROJECT_ROOT" "$RUN/preflight" --source "$SOURCE" --teacher "$TEACHER"
)
# CPU 检查通过后，在已登记的单卡环境中运行，CUDA_VISIBLE_DEVICES 由分配结果指定
python pipeline.py gpu "$PROJECT_ROOT" "$RUN" --source "$SOURCE" --teacher "$TEACHER"
# 固定最佳开发集检查点并释放 GPU 后，单独执行最终 CPU 验收
CUDA_VISIBLE_DEVICES="" python pipeline.py final "$PROJECT_ROOT" "$RUN" --source "$SOURCE" --teacher "$TEACHER"
```

`profile.json` 的每行依次为阶段、并行环境数、PPO 更新上限、评测间隔、足滑惩罚模式。各阶段从同一个 v2 第 1000 轮检查点开始，重建优化器。初始学习率设为 0.0001，目标 KL 为 0.006。保留 v2 全部权重并验证训练前动作与旧策略一致。策略和价值网络输入分别为 167、305 维。策略输出仍为 29 个关节动作。

v2 增加的 10 维中，前两维为骨盆当前航向坐标系内的参考与实际水平质心速度差。随后分别取 0.2 秒、0.4 秒后的参考位置相对当前参考位置的平面位移除以 0.4 米，附上相对参考航向变化的正弦和 1 减余弦。逐维裁剪至 ±3。预览索引不越过本段末帧。此方案依赖将来的参考动作和当前仿真位姿，尚未验证实机定位误差及延迟。

平面位置跟踪采用 0.12 米、0.60 米两个尺度，另计航向和速度误差。初批重置分层覆盖各片段，后续均匀抽样并以 5% 概率替换为原步行。40% 从起点开始，其余从随机帧开始。各段单独计算速度。最后一帧按回合终止处理，禁止跨段连接或跨段计算回报。完整自碰撞、9 项随机化、观测噪声和重置扰动保持启用。

## 足滑对照实验

`audit_slip.py` 在同一批 MuJoCo 状态上比较两种足滑定义。使用原始动作、4 段开发动作与 8 段训练动作。v2 基线共有 3847 个近地的单足采样点，其中 417 个的受力低于 20 N。旧惩罚总量的 38.17% 落在验收统计的有效支撑期以外。按受力加权的足底速度与 MuJoCo 验收速度在受力帧上的平均绝对差约为 0.00107 m/s。该对照只验证测量近似，不能据此判断训练收益。

两个训练组都启用地面接触传感器，检查每个环境左右脚各 4 个碰撞球的顺序及其对应地面。传感器数据只用于训练奖励和诊断，不增加策略输入。

- `geometry` 沿用 v2。对离地小于 6 mm 的球底计算水平速度平方与其加上 0.16² 之比，在两脚所有近地球间取均值。
- `pressure` 先按各球的地面法向载荷加权合成单脚水平速度向量，再取模。单脚合力达到 20 N 且连续至少 5 帧才计入。按 50 Hz 做梯形积分，第 5 帧补计前 4 个间隔，其后逐帧累计。在脱离支撑或回合重置时清空。每脚每帧上限 2 cm，以 2 mm 为单位求和。两组权重均为 −0.15，数值尺度及代价曲线不同。因此对比的是两套完整足滑惩罚，不能单独归因于接触阈值，也不能直接以两组训练回报的高低判优。

GPU 依次运行 128 环境 16 次更新的冒烟、4096 环境 12 次更新的短测、4096 环境的几何对照组与受力实验组。两组均从同一权重和种子 43 开始。使用 `control/reviews/100/results.json` 和 `formal/reviews/100/results.json` 比较前 101 次更新。训练完成后生成 `paired_100.json`。仅实验组继续训练，后续轮次没有等预算几何对照。

## 验收与停止

实验组最多进行 1200 次更新，每 100 轮在 CPU MuJoCo 评原始步行及 4 段开发动作，保存最近 100 个回合的平均回报。检查点编号从 0 开始，实际更新次数为编号加 1。每次固定起点执行 201 步，失败立即终止。达标需完整执行，且对齐后的身体平均位置误差、P95、终点平面误差、单次支撑最大足滑分别不超过 5、10、5、2 厘米。缺少有效双足支撑统计时不能达标。

连续两次全部达标后提前停止。从第 400 轮起，若连续三次原步行未通过且开发集无一走完则停止。从第 800 轮开始，如果最近 4 次评测的最高分相对之前最高分提升不超过 0.01，也会在保存后停止。评分由开发集平均分占 80%、原始步行占 20% 组成，兼顾存活步数、跟踪精度、足滑及达标情况，公式见 `monitor.py`。平台期停止仅表示收益有限。达到预算同样不代表验收通过。

选模时依次优先考虑全通过、原步行达标、开发集达标数和综合评分。选定的 v3 需同时满足原步行达标、4 段开发动作全部走完、开发集达标数与综合评分不低于 v2、平均终点误差不增、各段最大足滑的均值下降至少 10%，才标为开发集改进。最终结果和比较记录分别位于 `final/` 和 `final/selection.json`。最后检查点及最佳检查点均保留在 `formal/ppo`，最佳策略导出到 `formal/ppo/exported`。选择记录见 `formal/reviews/state.json`。训练与定期评测均不加载测试动作。最终测试对比同一协议下的原始策略与选出的策略。此项目仅验证仿真步行，不覆盖跳跃、跑酷或硬件部署。
