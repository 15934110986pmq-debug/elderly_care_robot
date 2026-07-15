#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ElderCare Patrol Controller ROS2 Node
居家陪护巡检机器人 - 多模式巡检控制 ROS2 节点

Adapted from: patrol_controller.py (PyQt5 desktop version)
Now: ROS2 Humble node using Nav2 Simple Commander for navigation

Four patrol modes:
  0 = NORMAL    - 常规巡航 (按动态权重排序循环巡检)
  1 = FOLLOWING - 重点跟随 (老人静止>10min触发)
  2 = EMERGENCY - 异常处置 (跌倒/火情触发, 直达异常点)
  3 = NIGHT     - 夜间低扰 (22:00-06:00, 仅卧室+卫生间)

Subscriptions:
  /eldercare/patrol/mode          (std_msgs/Int32)   - Mode override
  /eldercare/alert/emergency      (std_msgs/Bool)     - Emergency trigger
  /eldercare/voice/navigate_to    (std_msgs/String)   - Voice nav command

Published Topics:
  /eldercare/patrol/current_mode  (std_msgs/Int32)
  /eldercare/patrol/status        (std_msgs/String)

Uses Nav2 Simple Commander:
  - nav2_simple_commander (GitHub: ros-planning/navigation2)

GitHub Dependencies:
  - ros-planning/navigation2 (Nav2 Simple Commander API)
============================================================================
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy

from std_msgs.msg import Bool, Int32, String
from geometry_msgs.msg import PoseStamped, Point, Quaternion

import math
import time
from enum import IntEnum


class PatrolMode(IntEnum):
    NORMAL = 0
    FOLLOWING = 1
    EMERGENCY = 2
    NIGHT = 3


class PatrolControllerNode(Node):
    """ROS2 多模式巡检控制节点"""

    # Region definitions (center coordinates in map frame) - same as original project
    REGIONS = {
        "living_room":  {"pos": (1.5, -2.0), "weight": 1.0},
        "dining":       {"pos": (-2.0, -2.0), "weight": 0.8},
        "bedroom_main": {"pos": (-4.5, -2.0), "weight": 0.9},
        "bedroom_2nd":  {"pos": (4.5, -2.0), "weight": 0.7},
        "kitchen":      {"pos": (-4.5, 3.5), "weight": 0.6},
        "bathroom":     {"pos": (-3.0, 4.5), "weight": 0.7},
        "balcony":      {"pos": (5.5, -1.5), "weight": 0.5},
        "corridor":     {"pos": (0, 0), "weight": 0.3},
    }

    # Observation waypoints (5m spacing for full coverage)
    OBSERVATION_WAYPOINTS = [
        (1.0,  -2.0, 1.57),   # Living room facing center
        (3.0,  -2.0, 1.57),   # Living room east
        (-2.0, -2.5, 1.57),   # Dining
        (-4.5, -1.0, 3.14),   # Master bedroom entrance
        (-4.5, -3.5, 0.0),    # Master bedroom far
        (4.5,  -1.0, 3.14),   # Secondary bedroom entrance
        (4.5,  -3.5, 0.0),    # Secondary bedroom far
        (-4.5, 3.5,  0.0),    # Kitchen
        (-3.0, 4.5,  1.57),   # Bathroom
        (5.5,  -2.0, 1.57),   # Balcony
        (0,    0,     0.0),   # Hallway center
    ]

    NIGHT_WAYPOINTS = [
        (-4.5, -1.5, 3.14),   # Main bedroom
        (4.5,  -1.5, 3.14),   # Secondary bedroom
        (-3.0, 4.0,  1.57),   # Bathroom
    ]

    def __init__(self):
        super().__init__('patrol_controller')

        # ---- Parameters ----
        self.declare_parameter('patrol_cycle_interval', 60.0)      # seconds between patrol cycles
        self.declare_parameter('sedentary_trigger_seconds', 600.0)  # 10 min for following mode
        self.declare_parameter('night_start_hour', 22)
        self.declare_parameter('night_end_hour', 6)
        self.declare_parameter('emergency_speed_factor', 2.0)
        self.declare_parameter('navigation_timeout', 60.0)
        self.declare_parameter('use_nav2', True)                    # Enable Nav2 integration

        self.use_nav2 = self.get_parameter('use_nav2').value
        self.patrol_interval = self.get_parameter('patrol_cycle_interval').value
        self.sedentary_trigger = self.get_parameter('sedentary_trigger_seconds').value

        # ---- Nav2 Simple Commander ----
        self.navigator = None
        if self.use_nav2:
            try:
                from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
                self.navigator = BasicNavigator()
                self.TaskResult = TaskResult
                self.get_logger().info("Nav2 Simple Commander initialized")
                # Wait for Nav2 to be ready
                self.navigator.waitUntilNav2Active()
            except ImportError:
                self.get_logger().warn("nav2_simple_commander not available - using simulated navigation")
                self.use_nav2 = False

        # ---- State ----
        self.current_mode = PatrolMode.NORMAL
        self.is_navigating = False
        self.current_waypoint_index = 0
        self.mode_override = None
        self.person_last_seen = time.time()
        self.person_position = None

        # ---- QoS ----
        reliable_qos = QoSProfile(depth=10)

        # ---- Publishers ----
        self.mode_pub = self.create_publisher(Int32, '/eldercare/patrol/current_mode', reliable_qos)
        self.status_pub = self.create_publisher(String, '/eldercare/patrol/status', reliable_qos)

        # ---- Subscribers ----
        self.mode_sub = self.create_subscription(
            Int32, '/eldercare/patrol/mode', self.mode_override_callback, reliable_qos)
        self.emergency_sub = self.create_subscription(
            Bool, '/eldercare/alert/emergency', self.emergency_callback, reliable_qos)
        self.nav_voice_sub = self.create_subscription(
            String, '/eldercare/voice/navigate_to', self.voice_nav_callback, reliable_qos)

        # ---- Main patrol timer (1Hz) ----
        self.patrol_timer = self.create_timer(1.0, self.patrol_timer_callback)
        self.mode_check_timer = self.create_timer(30.0, self.mode_switch_check)

        self.get_logger().info("Patrol Controller Node started (Mode: NORMAL)")

    # =====================================================================
    # Callbacks
    # =====================================================================

    def mode_override_callback(self, msg: Int32):
        """External mode override (from alert_aggregator or voice)"""
        new_mode = PatrolMode(msg.data)
        if new_mode != self.current_mode:
            self.get_logger().info(f"Mode override: {self.current_mode.name} -> {new_mode.name}")
            self.current_mode = new_mode
            self.mode_pub.publish(Int32(data=int(new_mode)))
            self.cancel_navigation()

    def emergency_callback(self, msg: Bool):
        """Emergency state callback"""
        if msg.data:
            if self.current_mode != PatrolMode.EMERGENCY:
                self.get_logger().warn("EMERGENCY triggered - switching to emergency patrol")
                self.current_mode = PatrolMode.EMERGENCY
                self.mode_pub.publish(Int32(data=int(PatrolMode.EMERGENCY)))
                self.cancel_navigation()
        else:
            if self.current_mode == PatrolMode.EMERGENCY:
                self.get_logger().info("Emergency cleared - returning to NORMAL patrol")
                self.current_mode = PatrolMode.NORMAL
                self.mode_pub.publish(Int32(data=int(PatrolMode.NORMAL)))

    def voice_nav_callback(self, msg: String):
        """Voice navigation command: 'go to living room' -> navigate"""
        room_name = msg.data.strip()
        if room_name in self.REGIONS:
            pos = self.REGIONS[room_name]["pos"]
            self.get_logger().info(f"Voice nav: navigating to {room_name} ({pos})")
            self.navigate_to(pos[0], pos[1], 0.0)
        else:
            self.get_logger().warn(f"Unknown room: {room_name}")

    # =====================================================================
    # Mode Switch Logic
    # =====================================================================

    def mode_switch_check(self):
        """Check conditions for automatic mode switching"""
        if self.mode_override is not None:
            return

        now_hour = time.localtime().tm_hour
        night_start = self.get_parameter('night_start_hour').value
        night_end = self.get_parameter('night_end_hour').value

        is_night = (now_hour >= night_start) or (now_hour < night_end)

        if is_night and self.current_mode != PatrolMode.NIGHT:
            self.current_mode = PatrolMode.NIGHT
            self.get_logger().info("Night time - switching to NIGHT patrol")
            self.mode_pub.publish(Int32(data=int(PatrolMode.NIGHT)))
            self.cancel_navigation()
        elif not is_night and self.current_mode == PatrolMode.NIGHT:
            self.current_mode = PatrolMode.NORMAL
            self.get_logger().info("Day time - switching to NORMAL patrol")
            self.mode_pub.publish(Int32(data=int(PatrolMode.NORMAL)))

    def patrol_timer_callback(self):
        """Main patrol execution loop (1Hz)"""
        if self.is_navigating:
            self.check_navigation_status()
            return

        # Select waypoint based on mode
        waypoints = self.get_active_waypoints()
        if not waypoints:
            return

        if self.current_waypoint_index >= len(waypoints):
            self.current_waypoint_index = 0

        wp = waypoints[self.current_waypoint_index]
        self.navigate_to(wp[0], wp[1], wp[2] if len(wp) > 2 else 0.0)
        self.current_waypoint_index = (self.current_waypoint_index + 1) % len(waypoints)

    def get_active_waypoints(self):
        """Get waypoints based on current patrol mode"""
        if self.current_mode == PatrolMode.NIGHT:
            return self.NIGHT_WAYPOINTS
        elif self.current_mode == PatrolMode.EMERGENCY:
            # Go directly to person's last known location
            if self.person_position:
                return [(self.person_position[0], self.person_position[1], 0.0)]
            return [(0, 0, 0.0)]
        elif self.current_mode == PatrolMode.FOLLOWING:
            # Patrol around person's position
            if self.person_position:
                px, py = self.person_position
                return [
                    (px + 2.0, py, 0.0),
                    (px - 2.0, py, 3.14),
                    (px, py + 2.0, 1.57),
                    (px, py - 2.0, -1.57),
                ]
            return self.OBSERVATION_WAYPOINTS  # fallback
        else:
            # NORMAL: all waypoints sorted by weight
            return self.OBSERVATION_WAYPOINTS

    # =====================================================================
    # Navigation
    # =====================================================================

    def navigate_to(self, x: float, y: float, yaw: float):
        """Navigate to absolute coordinates using Nav2"""
        self.status_pub.publish(String(data=f"Navigating to ({x:.1f}, {y:.1f})"))

        if self.use_nav2 and self.navigator:
            goal = PoseStamped()
            goal.header.frame_id = 'map'
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.pose.position = Point(x=x, y=y, z=0.0)

            # Convert yaw to quaternion
            qz = math.sin(yaw / 2.0)
            qw = math.cos(yaw / 2.0)
            goal.pose.orientation = Quaternion(x=0.0, y=0.0, z=qz, w=qw)

            self.navigator.goToPose(goal)
            self.is_navigating = True
        else:
            self.get_logger().debug(f"Simulated nav: {x:.1f}, {y:.1f}, {yaw:.2f}")
            self.is_navigating = True

    def check_navigation_status(self):
        """Check if current navigation has completed"""
        if self.use_nav2 and self.navigator:
            if self.navigator.isTaskComplete():
                result = self.navigator.getResult()
                self.is_navigating = False
                status_str = f"Nav complete: {result.name}" if hasattr(result, 'name') else "Nav complete"
                self.status_pub.publish(String(data=status_str))
                self.get_logger().debug(status_str)
        else:
            # Simulated: complete after short delay
            self.is_navigating = False

    def cancel_navigation(self):
        """Cancel current navigation task"""
        if self.use_nav2 and self.navigator and self.is_navigating:
            self.navigator.cancelTask()
        self.is_navigating = False
        self.status_pub.publish(String(data="Navigation cancelled"))

    # =====================================================================
    # External Interface
    # =====================================================================

    def on_person_detected(self, position=None):
        """Called when person is detected - updates tracking"""
        self.person_last_seen = time.time()
        if position:
            self.person_position = position

        # Check if sedentary (stationary for > 10 min)
        if (time.time() - self.person_last_seen) > self.sedentary_trigger:
            if self.current_mode == PatrolMode.NORMAL:
                self.current_mode = PatrolMode.FOLLOWING
                self.mode_pub.publish(Int32(data=int(PatrolMode.FOLLOWING)))
                self.get_logger().info("Person stationary >10min - switching to FOLLOWING")

    def destroy_node(self):
        self.cancel_navigation()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PatrolControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
