# YOPO ROS2

基于天津大学空中机器人团队官方
[YOPO-Simple](https://github.com/TJU-Aerial-Robotics/YOPO/tree/YOPO-Simple)
移植的 ROS 2 版本。项目保留官方 YOPO 网络、轨迹原语、状态变换、训练方法和预训练权重，
仅重构 ROS 运行接口与构建方式。

原始论文：
[You Only Plan Once: A Learning-Based One-Stage Planner With Guidance Learning](https://ieeexplore.ieee.org/document/10528860)

> 当前状态：ROS 2 Humble 被动规划已在 Jetson 完成 10 分钟运行验证。
> MAVROS 状态合同和双重低速限幅已实现，但 PX4 输出默认关闭；必须先完成拆桨
> shadow 验收、PX4 参数限速和定位来源检查，才能单独批准实际输出。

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
- 里程计 profile 显式固定 parent/child frame、源时间戳和速度表达语义。
- 三维控制速度使用向量范数硬限幅，代码层绝对上限为 `0.5 m/s`。
- 增加 position-only PX4 bridge，使用 PX4 内部位置控制器，不使用 SO3。
- PX4 bridge 的 MAVROS publisher 默认不存在，shadow 与实际输出分离。
- 默认 `output_enabled: false`，首次部署只进行被动推理。
- ROS 1 `Controller/Simulator`通过 `COLCON_IGNORE`隔离，不参与 ROS 2构建。

## 数据链

```text
/depth_image (sensor_msgs/Image)
          +
/mavros/local_position/odom (nav_msgs/Odometry)
          +
/yopo_net/goal (geometry_msgs/PoseStamped)
          |
          v
     yopo_planner
          |
          +--> /yopo_net/*_visual (PointCloud2)
          |
          `--> /yopo_net/safe_position_command (默认不发布)
                         |
                         v
                 yopo_px4_bridge
                    |         |
                    |         `--> /yopo_net/px4_setpoint_shadow
                    `--> /mavros/setpoint_position/local
                         (默认 publisher=0)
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
|-- yopo_px4_bridge/              # position-only PX4 bridge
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
git clone https://github.com/Aphra-neck/YOPO_ROS2.git ~/YOPO
cd ~/YOPO

source /opt/ros/humble/setup.bash

colcon build --symlink-install \
  --packages-select quadrotor_msgs yopo_planner yopo_px4_bridge \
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

被动模式会加载网络并处理输入，但不会向
`/yopo_net/safe_position_command`发布控制参考。

## 主要参数

参数文件：`YOPO/config/yopo_runtime.yaml`

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `weight_path` | 官方 epoch-50 权重 | PyTorch权重路径 |
| `trt_weight_path` | `yopo_trt.pth` | TensorRT权重路径 |
| `use_tensorrt` | `false` | 使用 TensorRT |
| `odom_topic` | `/mavros/local_position/odom` | PX4/MAVROS 本地状态 |
| `depth_topic` | `/depth_image` | 深度图 |
| `goal_topic` | `/yopo_net/goal` | 独立的 YOPO 目标点，避免 MAVROS publisher 冲突 |
| `ctrl_topic` | `/yopo_net/safe_position_command` | 已限速的内部参考 |
| `world_frame` | `map` | 期望世界坐标系 |
| `odom_child_frame` | `base_link` | 期望机体 frame |
| `odom_profile` | 必须显式指定 | planner 与 bridge 共用的版本化速度合同 |
| `plan_from_reference` | `true` | 从上一参考状态继续规划 |
| `output_enabled` | `false` | 是否发布控制参考 |
| `odom_timeout_sec` | `0.20` | 里程计接收超时 |
| `max_depth_odom_skew_sec` | `0.20` | 深度与状态最大源时间差 |
| `command_speed_limit_mps` | `0.30` | 三维速度范数上限 |
| `command_acceleration_limit_mps2` | `0.30` | 三维加速度范数上限 |
| `pitch_angle_deg` | `0.0` | 相机安装俯仰角 |

## 输入约定

### 深度图

- `32FC1`：单位必须为米。
- `16UC1`：单位必须为毫米，节点自动除以 1000。
- 默认有效距离为 `0.04~20 m`。
- 相机分辨率会缩放到网络输入尺寸 `160x96`。

### 里程计

- `header.frame_id`必须为 `map`，`child_frame_id`必须为 `base_link`，空值也拒绝。
- pose必须表示机体在世界系中的状态。
- 速度表达由版本化 `odom_profile`固定，不在运行时猜测。
- 源时间戳必须非零、严格递增、不过期，深度帧必须与状态时间对齐。
- 四元数采用 ROS标准 `xyzw`字段顺序。

部署前必须对录包运行：

```bash
python3 tools/analyze_mavros_odom_velocity.py /path/to/bag_0.db3
```

输出的 `ODOM_PROFILE` 必须与参数一致；`AMBIGUOUS` 禁止启用控制输出。

## PX4 低速桥

第一阶段只启动 shadow，不创建 MAVROS publisher：

```bash
ros2 launch yopo_px4_bridge yopo_low_speed_shadow.launch.py \
  odom_profile:=<录包分析输出的 ODOM_PROFILE>
```

要求 `/yopo_net/px4_setpoint_shadow` 的相邻位置步进和三维速度均不超过
`0.30 m/s`。只有显式使用 active 启动入口，将
`mavros_output_enabled` 设为 `true` 时，bridge 才创建
`/mavros/setpoint_position/local` publisher。bridge 不解锁、不切换模式，且只有
PX4 已经处于 `OFFBOARD` 且 armed 时才跟随 YOPO；其他状态只预发送当前位置 hold。

完成 shadow 验收并确认 PX4 侧速度上限后，第二阶段使用名字明确的 active 入口：

```bash
ros2 launch yopo_px4_bridge yopo_low_speed_active.launch.py \
  odom_profile:=standard_odometry_child_velocity
```

active 启动会创建 MAVROS setpoint publisher，但仍不会解锁或切换模式。先在手动模式
稳定悬停，再向 `/yopo_net/goal` 发布以当前高度计算的新目标；确认当前位置 hold 已连续
预发送后，才由飞手手动切入 `OFFBOARD`。禁止复用地面 shadow 阶段的目标高度。

## Jetson部署阶段

以下工作应在目标 Jetson上完成，避免在 WSL和 Jetson重复配置两套 CUDA环境：

- 安装与 JetPack匹配的 PyTorch、CUDA和 TensorRT。
- 在目标 Jetson生成并验证 TensorRT engine。
- 接入真实 D435i或其他深度相机并完成内外参标定。
- 验证真实深度 encoding、视场角、频率和时间戳。
- 接入经过坐标对齐的真实里程计。
- 测量推理延迟、消息延迟和长时间运行稳定性。

在完成拆桨 shadow 验证和 PX4 侧速度参数限制前，应保持：

```yaml
output_enabled: false
```

## 当前边界

当前 bridge 只提供低速 position-only 接口并复用 PX4 内部位置控制器。它不构成飞行
授权，也不负责解锁、模式切换、起降或定位故障恢复。实际输出仍需要拆桨测试、PX4 参数
复核和独立批准。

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
