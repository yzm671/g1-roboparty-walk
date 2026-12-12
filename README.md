# G1 多段步行实验

以 [RoboParty roboparty_train](https://github.com/Roboparty/roboparty_train/tree/6ae2b90c78aa2b30f4c99f2322a2f38f2a656612) 为基础的独立仿真实验，针对 Unitree G1 29 自由度版本。代码复用上游的 RoboLab、RSL-RL 和运动转换工具。没有实机执行入口。

## 动作准备

需要独立准备 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)、[GMR](https://github.com/YanjieZe/GMR)、[Unitree ROS](https://github.com/unitreerobotics/unitree_ros/tree/382cc78ce359d789ed26c7ecdc29b638d9fcd776/robots/g1_description) 与上游仿真环境，按各项目的使用条款获取。仓库不分发原始动捕、模型资产和检查点。

设定环境变量 `PROJECT_ROOT`、`LAFAN_DIR`、`GMR_PYTHON`、`UV_PROJECT_ENVIRONMENT`。上游位于 `$PROJECT_ROOT/repo`，Unitree 源码位于 `$PROJECT_ROOT/data/g1_walk_pilot/unitree_ros`。在本仓库下执行 `bash prepare.sh`。只使用 CPU，数据写入 `$PROJECT_ROOT/data/g1_multi_v1`。

每段取 60 帧 IK 预热，随后取 121 帧 30 Hz 原始动捕，重采样到 201 帧 50 Hz。用官方足部碰撞球检查最低点，按平地步行假设平滑校正根高度，重新计算所有位置和速度。此处理不适合腾空动作。以片段为单位隔离训练、开发和测试数据。测试组保留给最终验收。
