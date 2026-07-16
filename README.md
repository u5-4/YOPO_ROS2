# YOPO ROS2

基于天津大学空中机器人团队官方
[YOPO-Simple](https://github.com/TJU-Aerial-Robotics/YOPO/tree/YOPO-Simple)
移植的 ROS 2 版本。项目保留官方 YOPO 网络、轨迹原语、状态变换、训练方法和预训练权重，
仅重构 ROS 运行接口与构建方式。

原始论文：
[You Only Plan Once: A Learning-Based One-Stage Planner With Guidance Learning](https://ieeexplore.ieee.org/document/10528860)

> 当前状态：ROS 2 Humble 接口移植已经完成，并已在 WSL2 完成 `colcon` 构建、
> 消息生成、官方权重加载和被动模式启动。Jetson CUDA/TensorRT、真实深度相机、
> 里程计对齐和主动飞行控制属于目标平台部署阶段，不包含在当前 WSL 验收范围内。

## 已完成内容

- 将 YOPO 推理节点从 `rospy` 迁移到 `rclpy`。
- 增加 `ament_python` 包和 ROS 2 launch。
- 将 `PositionCommand` 转换为独立 ROS 2 `rosidl` 接口。
- 保留官方 `policy/`、网络结构、轨迹算法和模型权重格式。
- 深度图支持 `32FC1`（米）和 `16UC1`（毫米）。
- 深度与里程计订阅使用 ROS 2 SensorDataQoS。
- 话题、模型、坐标系和运行模式全部改为 ROS 2 参数。
- PyTorch权重与 TensorRT权重使用独立参数。
- 增加里程计帧名、接收超时、有限值和四元数基本检查。
- 默认 `output_enabled: false`，首次部署只进行被动推理。
- ROS 1 `Controller/Simulator`通过 `COLCON_IGNORE`隔离，不参与 ROS 2构建。

## 数据链

```text
/depth_image (sensor_msgs/Image)
          +
/state/odom (nav_msgs/Odometry)
          +
/move_base_simple/goal (geometry_msgs/PoseStamped)
          |
          v
     yopo_planner
          |
          +--> /yopo_net/*_visual (PointCloud2)
          |
          `--> /so3_control/pos_cmd (PositionCommand, 默认不发布)
```

网络不会直接输出电机控制量。它预测候选轨迹的终端位置、速度、加速度及代价，
ROS节点选择最低代价轨迹并生成连续五次多项式参考状态。

## 目录结构

```text
YOPO/
|-- YOPO/                         # yopo_planner (ament_python)
|   |-- policy/                   # 官方网络与轨迹算法
|   |-- config/
|   |   |-- traj_opt.yaml         # 官方轨迹参数
|   |   `-- yopo_runtime.yaml     # ROS 2运行参数
|   |-- launch/yopo_real.launch.py
|   |-- test_yopo_ros.py          # ROS 2推理节点
|   |-- package.xml
|   `-- setup.py
|-- ros2_interfaces/
|   `-- quadrotor_msgs/           # ROS 2 PositionCommand
|-- Controller/                   # 官方 ROS 1参考代码，不参与 colcon
`-- Simulator/                    # 官方 ROS 1参考代码，不参与 colcon
```

## 环境

当前接口版本已验证：

```text
Ubuntu / WSL2
ROS 2 Humble
Python 3
colcon
```

ROS依赖：

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-ruamel.yaml \
  python3-numpy \
  python3-scipy \
  python3-opencv \
  ros-humble-cv-bridge \
  ros-humble-sensor-msgs-py
```

PyTorch必须与运行平台匹配。不要在 Jetson上直接安装官方 `requirements.txt`中的
x86 CUDA 11.8 wheel；Jetson应使用与 JetPack/CUDA对应的 NVIDIA ARM64 PyTorch包。

## 构建

```bash
git clone https://github.com/u5-4/YOPO_ROS2.git ~/YOPO
cd ~/YOPO

source /opt/ros/humble/setup.bash

colcon build --symlink-install \
  --packages-select quadrotor_msgs yopo_planner \
  --event-handlers console_direct+

source install/setup.bash
```

验证包与消息：

```bash
colcon list
ros2 interface show quadrotor_msgs/msg/PositionCommand
ros2 pkg executables yopo_planner
```

预期发现：

```text
quadrotor_msgs
yopo_planner yopo_node
```

## 被动启动

仓库附带的预训练权重位于：

```text
YOPO/saved/YOPO_1/epoch50.pth
```

默认参数文件中的控制输出为关闭状态：

```yaml
output_enabled: false
```

启动：

```bash
source /opt/ros/humble/setup.bash
source ~/YOPO/install/setup.bash
ros2 launch yopo_planner yopo_real.launch.py
```

正常日志示例：

```text
YOPO node ready: PASSIVE (control output disabled)
```

被动模式会加载网络并处理输入，但不会向 `/so3_control/pos_cmd`发布控制参考。

## 主要参数

参数文件：`YOPO/config/yopo_runtime.yaml`

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `weight_path` | 官方 epoch-50 权重 | PyTorch权重路径 |
| `trt_weight_path` | `yopo_trt.pth` | TensorRT权重路径 |
| `use_tensorrt` | `false` | 使用 TensorRT |
| `odom_topic` | `/state/odom` | 世界系里程计 |
| `depth_topic` | `/depth_image` | 深度图 |
| `goal_topic` | `/move_base_simple/goal` | 目标点 |
| `ctrl_topic` | `/so3_control/pos_cmd` | 轨迹控制参考 |
| `world_frame` | `map` | 期望世界坐标系 |
| `plan_from_reference` | `true` | 从上一参考状态继续规划 |
| `output_enabled` | `false` | 是否发布控制参考 |
| `odom_timeout_sec` | `0.20` | 里程计接收超时 |
| `pitch_angle_deg` | `0.0` | 相机安装俯仰角 |

## 输入约定

### 深度图

- `32FC1`：单位必须为米。
- `16UC1`：单位必须为毫米，节点自动除以 1000。
- 默认有效距离为 `0.04~20 m`。
- 相机分辨率会缩放到网络输入尺寸 `160x96`。

### 里程计

- `header.frame_id`应与 `world_frame`一致，默认是 `map`。
- pose必须表示机体在世界系中的状态。
- 当前规划器将 `twist.twist.linear`解释为世界系线速度。
- 四元数采用 ROS标准 `xyzw`字段顺序。

## Jetson部署阶段

以下工作应在目标 Jetson上完成，避免在 WSL和 Jetson重复配置两套 CUDA环境：

- 安装与 JetPack匹配的 PyTorch、CUDA和 TensorRT。
- 在目标 Jetson生成并验证 TensorRT engine。
- 接入真实 D435i或其他深度相机并完成内外参标定。
- 验证真实深度 encoding、视场角、频率和时间戳。
- 接入经过坐标对齐的真实里程计。
- 测量推理延迟、消息延迟和长时间运行稳定性。

在完成控制器、超时监督和拆桨验证前，应保持：

```yaml
output_enabled: false
```

## 当前边界

这个仓库当前提供的是已完成 ROS 2接口迁移的 YOPO规划器，不宣称已经完成具体飞行器的
主动控制适配。VINS、PX4 external vision、MAVROS、实机控制器和故障恢复监督器属于后续
系统集成层。

## 训练与算法

训练流程、数据集生成、损失函数和算法说明请参考官方仓库：

- [TJU-Aerial-Robotics/YOPO](https://github.com/TJU-Aerial-Robotics/YOPO)
- [YOPO-Simple branch](https://github.com/TJU-Aerial-Robotics/YOPO/tree/YOPO-Simple)

## License与引用

本项目继承上游项目许可证。使用本项目时请同时保留官方作者信息并引用原论文：

```bibtex
@article{YOPO,
  title={You Only Plan Once: A Learning-based One-stage Planner with Guidance Learning},
  author={Lu, Junjie and Zhang, Xuewei and Shen, Hongming and Xu, Liwen and Tian, Bailing},
  journal={IEEE Robotics and Automation Letters},
  year={2024},
  publisher={IEEE}
}
```
