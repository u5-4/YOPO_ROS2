# Official YOPO ROS 2 Port

This first port keeps the official YOPO-Simple network and trajectory code and
replaces only the runtime ROS interface.

Safety defaults:

- `output_enabled` is `false`.
- Odometry must be fresh and use the configured `world_frame` (`map`).
- Depth accepts `32FC1` in metres or `16UC1` in millimetres.
- Depth and odometry subscriptions use the ROS 2 sensor-data QoS profile.
- No node in this port arms the vehicle or requests OFFBOARD mode.

The ROS 1 `Controller` and `Simulator` directories are excluded from colcon.
The controller, MAVROS interface, VINS alignment and flight supervisor are not
part of this first planner-only port.

## Packages

- `YOPO/YOPO`: `yopo_planner` (`ament_python`)
- `YOPO/ros2_interfaces/quadrotor_msgs`: ROS 2 `PositionCommand` interface

The official `policy`, `config`, model and trajectory code remains unchanged.

## Build in WSL2

```bash
source /opt/ros/humble/setup.bash
cd /root/YOPO
colcon list
colcon build --symlink-install \
  --packages-select quadrotor_msgs yopo_planner \
  --event-handlers console_direct+
source install/setup.bash
ros2 interface show quadrotor_msgs/msg/PositionCommand
ros2 pkg executables yopo_planner
```

## Passive launch

The default parameter file points at the official epoch-50 PyTorch weight and
keeps `output_enabled: false`.

```bash
ros2 launch yopo_planner yopo_real.launch.py
```

This first version is intended for package compilation and passive topic tests.
Before active control, later revisions still need timestamp-aligned odometry,
full camera extrinsics, an independently verified controller, command timeout
handling and a supervisor that restores PX4 `AUTO.LOITER`.
