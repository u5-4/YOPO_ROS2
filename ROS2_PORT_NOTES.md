# Official YOPO ROS 2 Port

This first port keeps the official YOPO-Simple network and trajectory code and
replaces only the runtime ROS interface.

Safety defaults:

- `output_enabled` is `false`.
- `mavros_output_enabled` is `false`; the MAVROS publisher is not created.
- Odometry must satisfy an explicit parent/child/timestamp/velocity profile.
- Depth accepts `32FC1` in metres or `16UC1` in millimetres.
- Depth and odometry subscriptions use the ROS 2 sensor-data QoS profile.
- Planner and bridge independently limit the 3-D reference norm to 0.30 m/s;
  runtime configuration cannot exceed the compiled 0.50 m/s ceiling.
- No node in this port arms the vehicle or requests OFFBOARD mode.

The ROS 1 `Controller` and `Simulator` directories are excluded from colcon.
The ROS 1 SO3 controller is not used. `yopo_px4_bridge` provides only a
position setpoint to the PX4 internal controller. A full flight supervisor is
still outside this delivery.

## Packages

- `YOPO/YOPO`: `yopo_planner` (`ament_python`)
- `YOPO/ros2_interfaces/quadrotor_msgs`: ROS 2 `PositionCommand` interface
- `YOPO/yopo_px4_bridge`: shadow-first PX4 position setpoint bridge

The official `policy`, `config`, model and trajectory code remains unchanged.

## Build in WSL2

```bash
source /opt/ros/humble/setup.bash
cd /root/YOPO
colcon list
colcon build --symlink-install \
  --packages-select quadrotor_msgs yopo_planner yopo_px4_bridge \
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

Before active control, classify the recorded MAVROS velocity semantics with
`tools/analyze_mavros_odom_velocity.py`, run the bridge in shadow mode, and
verify both reference limits and PX4-side velocity parameters. The bridge
stops publishing stale input, but a complete mode-restoration supervisor is
still deferred.
