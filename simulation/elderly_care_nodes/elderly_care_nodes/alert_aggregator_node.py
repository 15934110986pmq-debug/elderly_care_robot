#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ElderCare Alert Aggregator ROS2 Node
居家陪护巡检机器人 - 告警聚合 ROS2 节点

Orchestrates the alert response workflow:
  Fall/Fire detected -> TTS voice alert -> WeChat push -> Navigation emergency mode

Subscriptions:
  /eldercare/fall_detection/level     (std_msgs/Int32)
  /eldercare/fire_detection/confirmed  (std_msgs/Bool)

Published Topics:
  /eldercare/alert/emergency           (std_msgs/Bool)      - Emergency trigger
  /eldercare/alert/type                (std_msgs/String)     - Alert type
  /eldercare/alert/message             (std_msgs/String)     - Alert description
  /eldercare/voice/speak               (std_msgs/String)     - TTS command
  /eldercare/patrol/mode               (std_msgs/Int32)       - Navigation mode

Services Called:
  /eldercare/wechat/send              (custom)               - WeChat push
============================================================================
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from std_msgs.msg import Bool, Int32, String, Float32
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

import threading
import urllib.request
import urllib.parse
import json
import time


class AlertAggregatorNode(Node):
    """ROS2 告警聚合节点 - 协调告警全链路响应"""

    ALERT_COOLDOWN = 120.0  # seconds between same-type alerts

    def __init__(self):
        super().__init__('alert_aggregator')

        # ---- Parameters ----
        self.declare_parameter('wechat_send_key', '')
        self.declare_parameter('alert_cooldown_seconds', 120)
        self.declare_parameter('enable_tts', True)
        self.declare_parameter('enable_wechat', True)

        self.send_key = self.get_parameter('wechat_send_key').value
        self.alert_cooldown = self.get_parameter('alert_cooldown_seconds').value
        self.enable_tts = self.get_parameter('enable_tts').value
        self.enable_wechat = self.get_parameter('enable_wechat').value

        # ---- Alert cooldown tracking ----
        self.last_fall_alert = 0.0
        self.last_fire_alert = 0.0

        # ---- Current state ----
        self.fall_level = 0
        self.fire_confirmed = False
        self.emergency_active = False

        # ---- QoS ----
        reliable_qos = QoSProfile(depth=10)

        # ---- Publishers ----
        self.emergency_pub = self.create_publisher(Bool, '/eldercare/alert/emergency', reliable_qos)
        self.alert_type_pub = self.create_publisher(String, '/eldercare/alert/type', reliable_qos)
        self.alert_message_pub = self.create_publisher(String, '/eldercare/alert/message', reliable_qos)
        self.tts_pub = self.create_publisher(String, '/eldercare/voice/speak', reliable_qos)
        self.patrol_mode_pub = self.create_publisher(Int32, '/eldercare/patrol/mode', reliable_qos)

        # ---- Subscribers ----
        self.fall_sub = self.create_subscription(
            Int32, '/eldercare/fall_detection/level', self.fall_callback, reliable_qos)
        self.fire_sub = self.create_subscription(
            Bool, '/eldercare/fire_detection/confirmed', self.fire_callback, reliable_qos)

        self.get_logger().info("Alert Aggregator Node started")

    # =====================================================================
    # Callbacks
    # =====================================================================

    def fall_callback(self, msg: Int32):
        """Handle fall detection level changes"""
        prev_level = self.fall_level
        self.fall_level = msg.data

        if self.fall_level > prev_level:
            level_labels = {1: "Sedentary", 2: "Pre-Fall", 3: "High Risk"}
            label = level_labels.get(self.fall_level, f"Level {self.fall_level}")

            # Level 2 (pre-fall) and 3 (high-risk) trigger emergency
            if self.fall_level >= 2:
                self.trigger_emergency("fall", f"Fall risk detected: {label} (tilt anomaly)")
                self.tts_alert(f"Attention: {label} detected.")

            elif self.fall_level == 1:
                self.get_logger().info(f"Sedentary alert: {label}")
                self.tts_alert("You have been sitting for a while. Please stand up and move around.")

        elif self.fall_level < prev_level:
            self.get_logger().info(f"Fall level reduced: {prev_level} -> {self.fall_level}")
            if self.fall_level == 0 and prev_level >= 2:
                self.clear_emergency("fall_recovery")

    def fire_callback(self, msg: Bool):
        """Handle fire detection state changes"""
        prev_state = self.fire_confirmed
        self.fire_confirmed = msg.data

        if self.fire_confirmed and not prev_state:
            self.trigger_emergency("fire", "Fire detected! Please verify immediately.")
            self.tts_alert("Warning: Fire detected! Please check immediately!")

        elif not self.fire_confirmed and prev_state:
            self.clear_emergency("fire_cleared")

    # =====================================================================
    # Emergency Logic
    # =====================================================================

    def trigger_emergency(self, alert_type: str, message: str):
        """Trigger full emergency response workflow"""

        # Cooldown check
        now = time.time()
        if alert_type == "fall":
            if now - self.last_fall_alert < self.alert_cooldown:
                self.get_logger().debug("Fall alert cooldown, skipping")
                return
            self.last_fall_alert = now
        elif alert_type == "fire":
            if now - self.last_fire_alert < self.alert_cooldown:
                self.get_logger().debug("Fire alert cooldown, skipping")
                return
            self.last_fire_alert = now

        self.emergency_active = True
        self.get_logger().error(f"EMERGENCY: {alert_type} - {message}")

        # 1. Publish emergency signal
        self.emergency_pub.publish(Bool(data=True))
        self.alert_type_pub.publish(String(data=alert_type))
        self.alert_message_pub.publish(String(data=message))

        # 2. Set patrol to EMERGENCY mode (mode=2)
        self.patrol_mode_pub.publish(Int32(data=2))

        # 3. Send WeChat alert (non-blocking thread)
        if self.enable_wechat and self.send_key:
            threading.Thread(
                target=self.send_wechat_alert,
                args=(alert_type, message),
                daemon=True
            ).start()

    def clear_emergency(self, reason: str):
        """Clear emergency state"""
        self.emergency_active = False
        self.get_logger().info(f"Emergency cleared: {reason}")
        self.emergency_pub.publish(Bool(data=False))
        # Return to normal patrol
        self.patrol_mode_pub.publish(Int32(data=0))

    def tts_alert(self, text: str):
        """Publish TTS command"""
        if self.enable_tts:
            self.tts_pub.publish(String(data=text))

    # =====================================================================
    # WeChat Push (Server酱 API)
    # =====================================================================

    def send_wechat_alert(self, alert_type: str, message: str):
        """Send WeChat push notification via Server酱 API (async thread)"""
        if not self.send_key:
            self.get_logger().warn("No WeChat SendKey configured")
            return

        url = f"https://sctapi.ftqq.com/{self.send_key}.send"

        severity = {
            "fall": "⚠️ HIGH",
            "fire": "🔥 CRITICAL"
        }.get(alert_type, "⚠️ WARNING")

        now_str = time.strftime("%Y-%m-%d %H:%M:%S")

        # Markdown formatted message
        content = f"""## ElderCare Alert Notification

**Time:** {now_str}
**Type:** {alert_type}
**Severity:** {severity}
**Details:** {message}

---

> ElderCare Guardian Robot - Automated Alert System
> Please check on the elderly person immediately"""

        data = {
            "title": f"[{severity}] ElderCare Alert - {alert_type}",
            "desp": content
        }

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    data=urllib.parse.urlencode(data).encode('utf-8'),
                    headers={"Content-Type": "application/x-www-form-urlencoded"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    result = json.loads(resp.read().decode('utf-8'))
                    if result.get('code') == 0:
                        self.get_logger().info("WeChat alert sent successfully")
                        return
                    else:
                        self.get_logger().warn(f"WeChat API error: {result}")
            except Exception as e:
                self.get_logger().error(f"WeChat send attempt {attempt+1} failed: {e}")
                if attempt < max_retries:
                    time.sleep(1.0)


def main(args=None):
    rclpy.init(args=args)
    node = AlertAggregatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
