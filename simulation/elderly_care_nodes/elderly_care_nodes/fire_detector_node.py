#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ElderCare Fire Detector ROS2 Node
居家陪护巡检机器人 - 火焰检测 ROS2 节点

Adapted from: fire_detector.py (PyQt5 desktop version)
Now: ROS2 Humble node with standard sensor_msgs/Image input

Uses OpenCV HSV color-space segmentation with morphological processing
for flame detection with 1.5s debounce confirmation.

Published Topics:
  /eldercare/fire_detection/confirmed  (std_msgs/Bool)
  /eldercare/fire_detection/area_ratio (std_msgs/Float32)
  /eldercare/fire_detection/annotated  (sensor_msgs/Image)

Subscription:
  /eldercare/camera/image_raw (sensor_msgs/Image)

GitHub Dependencies:
  - ros-perception/vision_opencv (cv_bridge)
============================================================================
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String
from cv_bridge import CvBridge

import cv2
import numpy as np


class FireDetectorNode(Node):
    """ROS2 火焰检测节点"""

    def __init__(self):
        super().__init__('fire_detector')

        # ---- Parameters ----
        self.declare_parameter('debounce_seconds', 1.5)
        self.declare_parameter('min_contour_area', 500.0)
        self.declare_parameter('max_contour_area', 100000.0)
        self.declare_parameter('morph_open_kernel', 5)
        self.declare_parameter('morph_close_kernel', 9)

        self.debounce_sec = self.get_parameter('debounce_seconds').value
        self.min_area = self.get_parameter('min_contour_area').value
        self.max_area = self.get_parameter('max_contour_area').value

        # ---- HSV Color Ranges for Fire ----
        # Orange-Red
        self.lower_orange_red_1 = np.array([0, 50, 150])
        self.upper_orange_red_1 = np.array([10, 255, 255])
        self.lower_orange_red_2 = np.array([170, 50, 150])
        self.upper_orange_red_2 = np.array([180, 255, 255])

        # Orange-Yellow
        self.lower_orange_yellow = np.array([10, 60, 180])
        self.upper_orange_yellow = np.array([35, 255, 255])

        # Yellow-White core
        self.lower_yellow_white = np.array([15, 30, 200])
        self.upper_yellow_white = np.array([35, 100, 255])

        # ---- State ----
        self.fire_confirmed = False
        self.debounce_timer = 0.0
        self.fire_area_ratio = 0.0
        self.last_detection_time = self.get_clock().now()

        # ---- CV Bridge ----
        self.bridge = CvBridge()

        # ---- QoS ----
        sensor_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )
        reliable_qos = QoSProfile(depth=10)

        # ---- Publishers ----
        self.confirmed_pub = self.create_publisher(Bool, '/eldercare/fire_detection/confirmed', reliable_qos)
        self.area_pub = self.create_publisher(Float32, '/eldercare/fire_detection/area_ratio', reliable_qos)
        self.status_pub = self.create_publisher(String, '/eldercare/fire_detection/status', reliable_qos)
        self.annotated_pub = self.create_publisher(Image, '/eldercare/fire_detection/annotated', sensor_qos)

        # ---- Subscribers ----
        self.image_sub = self.create_subscription(
            Image,
            '/eldercare/camera/image_raw',
            self.image_callback,
            sensor_qos
        )

        self.latest_frame = None
        self.frame_available = False

        self.get_logger().info("Fire Detector Node started")

    def image_callback(self, msg: Image):
        """Receive camera frame"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_frame = cv_image
            self.frame_available = True
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")

    def detect_fire(self, frame):
        """Core fire detection using HSV + morphological processing

        Returns:
            (mask, contours, annotated_frame)
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Create masks for each fire color range
        mask1 = cv2.inRange(hsv, self.lower_orange_red_1, self.upper_orange_red_1)
        mask2 = cv2.inRange(hsv, self.lower_orange_red_2, self.upper_orange_red_2)
        mask3 = cv2.inRange(hsv, self.lower_orange_yellow, self.upper_orange_yellow)
        mask4 = cv2.inRange(hsv, self.lower_yellow_white, self.upper_yellow_white)

        # Combine all masks
        combined = cv2.bitwise_or(mask1, mask2)
        combined = cv2.bitwise_or(combined, mask3)
        combined = cv2.bitwise_or(combined, mask4)

        # Morphological processing
        open_kernel = np.ones((self.get_parameter('morph_open_kernel').value,
                                self.get_parameter('morph_open_kernel').value), np.uint8)
        close_kernel = np.ones((self.get_parameter('morph_close_kernel').value,
                                 self.get_parameter('morph_close_kernel').value), np.uint8)

        opened = cv2.morphologyEx(combined, cv2.MORPH_OPEN, open_kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)

        # Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter by area
        valid_contours = []
        total_area = 0
        frame_area = frame.shape[0] * frame.shape[1]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                valid_contours.append(cnt)
                total_area += area

        # Draw on annotated frame
        annotated = frame.copy()
        for cnt in valid_contours:
            cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 2)

        if valid_contours:
            # Add semi-transparent red overlay on fire regions
            overlay = annotated.copy()
            mask_overlay = np.zeros(frame.shape[:2], dtype=np.uint8)
            for cnt in valid_contours:
                cv2.drawContours(mask_overlay, [cnt], -1, 255, -1)
            overlay[mask_overlay > 0] = (0, 0, 255)
            cv2.addWeighted(overlay, 0.3, annotated, 0.7, 0, annotated)

        area_ratio = total_area / frame_area if frame_area > 0 else 0

        return closed, valid_contours, annotated, area_ratio

    def image_callback(self, msg: Image):
        """Receive camera frame"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_frame = cv_image
            self.frame_available = True
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")

    def process_frame(self):
        """Process latest frame and publish results"""
        if not self.frame_available or self.latest_frame is None:
            return

        frame = self.latest_frame.copy()
        self.frame_available = False

        _, contours, annotated, area_ratio = self.detect_fire(frame)

        now = self.get_clock().now()
        dt = (now - self.last_detection_time).nanoseconds / 1e9
        self.last_detection_time = now

        # 1.5s debounce: fire must persist to confirm, disappear to cancel
        fire_present = len(contours) > 0

        if fire_present:
            self.debounce_timer += dt
            if self.debounce_timer >= self.debounce_sec and not self.fire_confirmed:
                self.fire_confirmed = True
                self.get_logger().warn(f"FIRE CONFIRMED! Area ratio: {area_ratio:.4f}")
        else:
            self.debounce_timer = max(0.0, self.debounce_timer - dt)
            if self.debounce_timer <= 0.0 and self.fire_confirmed:
                self.fire_confirmed = False
                self.get_logger().info("Fire alarm cleared")

        self.fire_area_ratio = area_ratio

        # Status overlay on annotated frame
        status_text = "FIRE!" if self.fire_confirmed else ("Detecting..." if fire_present else "Normal")
        status_color = (0, 0, 255) if self.fire_confirmed else ((0, 255, 255) if fire_present else (0, 255, 0))
        cv2.putText(annotated, f"Status: {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(annotated, f"Fire Area: {area_ratio:.4f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(annotated, f"Contours: {len(contours)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Publish
        self.confirmed_pub.publish(Bool(data=self.fire_confirmed))
        self.area_pub.publish(Float32(data=area_ratio))
        self.status_pub.publish(String(data=status_text))

        try:
            out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out_msg.header.stamp = now.to_msg()
            out_msg.header.frame_id = 'camera_rgb_frame'
            self.annotated_pub.publish(out_msg)
        except Exception as e:
            self.get_logger().error(f"Annotated publish error: {e}")

    def spin_once(self):
        """Manual spin for timer-driven processing"""
        self.process_frame()


def main(args=None):
    rclpy.init(args=args)
    node = FireDetectorNode()

    # Create a timer-driven processing loop (15Hz)
    def timer_callback():
        node.process_frame()

    timer = node.create_timer(1.0 / 15.0, timer_callback)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
