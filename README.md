# G1 多段步行实验

以 [RoboParty roboparty_train](https://github.com/Roboparty/roboparty_train/tree/6ae2b90c78aa2b30f4c99f2322a2f38f2a656612) 为基础的独立仿真实验，针对 Unitree G1 29 自由度版本。代码复用上游的 RoboLab、RSL-RL 和运动转换工具。没有实机执行入口。

## 动作准备

需要独立准备 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)、[GMR](https://github.com/YanjieZe/GMR)、[Unitree ROS](https://github.com/unitreerobotics/unitree_ros/tree/382cc78ce359d789ed26c7ecdc29b638d9fcd776/robots/g1_description) 与上游仿真环境，按各项目的使用条款获取。仓库不分发原始动捕、模型资产和检查点。

设定环境变量 `PROJECT_ROOT`、`LAFAN_DIR`、`GMR_PYTHON`、`UV_PROJECT_ENVIRONMENT`。上游位于 `$PROJECT_ROOT/repo`，Unitree 源码位于 `$PROJECT_ROOT/data/g1_walk_pilot/unitree_ros`。在本仓库下执行 `bash prepare.sh`。只使用 CPU，数据写入 `$PROJECT_ROOT/data/g1_multi_v1`。

每段取 60 帧 IK 预热，随后取 121 帧 30 Hz 原始动捕，重采样到 201 帧 50 Hz。用官方足部碰撞球检查最低点，按平地步行假设平滑校正根高度，重新计算所有位置和速度。此处理不适合腾空动作。以片段为单位隔离训练、开发和测试数据。测试组保留给最终验收。

## 多动作训练

上游子模块锁定 RoboLab `594049c` 和 RSL-RL `9fb0cc6`。训练沿用原来 G1 仿真实验的工程结构，需要用户自行准备对应的本地环境和以下输入。

- `$PROJECT_ROOT/data/g1_walk_pilot/ground.usda` 为本地平面场景。
- `$PROJECT_ROOT/outputs/g1_walk_pilot/g1_walk_official_50hz.npz` 为原始步行回归动作。其哈希记录在 `interface.json`。
- `SOURCE` 指向单动作第 4600 轮 PPO 检查点，`TEACHER` 指向同一策略的 TorchScript 导出。必须使用可信权重。原始 actor 和 critic 输入分别为 151 和 289 维。
- `RUN` 为新实验的绝对输出路径。在项目 Python 环境中执行以下命令。使用 GPU 前，须先在计算环境内分配单张 GPU，并完成所需登记。

```bash
python -m unittest test_monitor
python pipeline.py cpu "$PROJECT_ROOT" "$RUN/preflight" --source "$SOURCE" --teacher "$TEACHER"
# CPU 检查通过并获得单卡资源后运行
python pipeline.py gpu "$PROJECT_ROOT" "$RUN" --source "$SOURCE" --teacher "$TEACHER"
# 固定最佳开发集检查点后，单独执行最终 CPU 验收
python pipeline.py final "$PROJECT_ROOT" "$RUN" --source "$SOURCE" --teacher "$TEACHER"
```

`profile.json` 的每行依次为阶段、并行环境数、PPO 更新上限、评测间隔。每阶段从同一个 4600 检查点开始，重建优化器。输入层增加的 6 列权重置零，验证训练前的动作与原始导出一致。新增输入依次为当前骨盆航向坐标系下的目标位置差 XY 除以 0.3 米、目标航向差的正弦和 1 减余弦、参考平面速度 XY，逐维裁剪至 ±3。增加权重为 0.5 的位置航向奖励。输出仍为 29 个关节动作。仿真使用实际骨盆状态，部署前还需验证定位误差与延迟。

每次重置等概率选择一段训练动作，25% 从起点开始，其余从随机帧开始。各段单独计算速度。最后一帧按回合终止处理，禁止跨段连接或跨段计算回报。完整自碰撞、9 项随机化、观测噪声和重置扰动保持启用。

## 验收与停止

正式训练每 250 轮在 CPU MuJoCo 评原始步行及 4 段开发动作，保存最近 100 个回合的平均回报。检查点编号从 0 开始，实际更新次数为编号加 1。每次固定起点执行 201 步，失败立即终止。达标需完整执行，且对齐后的身体平均位置误差、P95、终点平面误差、单次支撑最大足滑分别不超过 5、10、5、2 厘米。缺少有效双足支撑统计时不能达标。

连续两次全部达标后提前停止。从第 1500 轮开始，如果最近 3 次评测的最高分相对之前最高分提升不超过 0.01，也会在保存后停止。评分由开发集平均分占 80%、原始步行占 20% 组成，兼顾存活步数、跟踪精度、足滑及达标情况，公式见 `monitor.py`。平台期停止仅表示收益有限。达到预算同样不代表验收通过。

最后检查点及最佳检查点均保留在 `formal/ppo`，最佳策略导出到 `formal/ppo/exported`。选择记录见 `formal/reviews/state.json`。训练与定期评测均不加载测试动作。最终测试对比同一协议下的原始策略与选出的策略。此项目仅验证仿真步行，不覆盖跳跃、跑酷或硬件部署。
