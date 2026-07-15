#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ElderCare Fall Detector ROS2 Node
居家陪护巡检机器人 - 跌倒检测 ROS2 节点

Adapted from: fall_detector.py (PyQt5 desktop version)
Now: ROS2 Humble node with standard sensor_msgs/Image input

Uses MediaPipe Pose (33 landmarks) to compute torso tilt angle
and movement speed for 4-level fall detection.

Published Topics:
  /eldercare/fall_detection/level  (std_msgs/Int32) - 0=Normal, 1=Sedentary, 2=Pre-fall, 3=High-risk
  /eldercare/fall_detection/angle  (std_msgs/Float32) - Torso tilt angle
  /eldercare/fall_detection/annotated (sensor_msgs/Image) - Annotated output

Subscription:
  /eldercare/camera/image_raw (sensor_msgs/Image) - RGB input

GitHub Dependencies:
  - google/mediapipe (MediaPipe Pose)
  - ros-perception/vision_opencv (cv_bridge)
============================================================================
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import Int32, Float32, String
from cv_bridge import CvBridge

import cv2
import numpy as np
import math

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


class FallDetectorNode(Node):
    """ROS2 跌倒检测节点"""

    # Four risk levels
    LEVEL_NORMAL = 0
    LEVEL_SEDENTARY = 1
    LEVEL_PRE_FALL = 2
    LEVEL_HIGH_RISK = 3

    LEVEL_LABELS = {
        0: "Normal",
        1: "Sedentary",
        2: "Pre-Fall",
        3: "High Risk"
    }

    def __init__(self):
        super().__init__('fall_detector')

        # ---- Parameters ----
        self.declare_parameter('tilt_threshold_normal', 20.0)     # degrees
        self.declare_parameter('tilt_threshold_medium', 45.0)
        self.declare_parameter('tilt_threshold_high', 60.0)
        self.declare_parameter('sedentary_seconds', 30.0)
        self.declare_parameter('debounce_confirm_seconds', 2.0)
        self.declare_parameter('debounce_prefall_seconds', 1.0)
        self.declare_parameter('debounce_recover_seconds', 0.5)
        self.declare_parameter('history_frames', 10)
        self.declare_parameter('movement_threshold', 0.03)         # meters/frame

        self.tilt_normal = self.get_parameter('tilt_threshold_normal').value
        self.tilt_medium = self.get_parameter('tilt_threshold_medium').value
        self.tilt_high = self.get_parameter('tilt_threshold_high').value
        self.sedentary_sec = self.get_parameter('sedentary_seconds').value
        self.history_len = self.get_parameter('history_frames').value

        # ---- MediaPipe Pose ----
        if MEDIAPIPE_AVAILABLE:
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_draw = mp.solutions.drawing_utils
            self.get_logger().info("MediaPipe Pose initialized (33 landmarks)")
        else:
            self.pose = None
            self.get_logger().warn("MediaPipe not available - using simulated detection")

        # ---- State ----
        self.current_level = self.LEVEL_NORMAL
        self.candidate_level = self.LEVEL_NORMAL
        self.debounce_timer = 0.0
        self.sedentary_timer = 0.0
        self.torso_angle = 0.0
        self.hip_positions = []  # history for movement calc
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
        self.level_pub = self.create_publisher(Int32, '/eldercare/fall_detection/level', reliable_qos)
        self.angle_pub = self.create_publisher(Float32, '/eldercare/fall_detection/angle', reliable_qos)
        self.label_pub = self.create_publisher(String, '/eldercare/fall_detection/label', reliable_qos)
        self.annotated_pub = self.create_publisher(Image, '/eldercare/fall_detection/annotated', sensor_qos)

        # ---- Subscribers ----
        self.image_sub = self.create_subscription(
            Image,
            '/eldercare/camera/image_raw',
            self.image_callback,
            sensor_qos
        )

        # ---- Timer (10Hz processing) ----
        self.timer = self.create_timer(0.1, self.processing_timer_callback)

        self.latest_frame = None
        self.frame_available = False

        self.get_logger().info("Fall Detector Node started")

    def image_callback(self, msg: Image):
        """Receive camera frame"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_frame = cv_image
            self.frame_available = True
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")

    def processing_timer_callback(self):
        """Main processing loop at 10Hz"""
        if not self.frame_available or self.latest_frame is None:
            return

        frame = self.latest_frame.copy()
        self.frame_available = False

        annotated = frame.copy()

        # Detect pose landmarks
        if self.pose is not None:
            h, w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark

                # Extract shoulder and hip landmarks
                shoulder_left = landmarks[11]
                shoulder_right = landmarks[12]
                hip_left = landmarks[23]
                hip_right = landmarks[24]

                # Compute torso center
                shoulder_center = np.array([
                    (shoulder_left.x + shoulder_right.x) / 2,
                    (shoulder_left.y + shoulder_right.y) / 2
                ])
                hip_center = np.array([
                    (hip_left.x + hip_right.x) / 2,
                    (hip_left.y + hip_right.y) / 2
                ])

                # Torso vector (pointing upward from hip to shoulder)
                torso_vector = shoulder_center - hip_center

                # Angle from vertical: vertical is [0, -1] in image coords
                # cos(theta) = dot(torso_vector, [0, -1]) / norm(torso_vector)
                vertical = np.array([0, -1])
                torso_norm = np.linalg.norm(torso_vector)
                if torso_norm > 0.001:
                    cos_angle = np.dot(torso_vector, vertical) / torso_norm
                    cos_angle = np.clip(cos_angle, -1, 1)
                    self.torso_angle = math.degrees(math.acos(cos_angle))
                else:
                    self.torso_angle = 0.0

                # Track hip position for movement
                hip_pos_pixels = np.array([hip_center[0] * w, hip_center[1] * h])
                self.hip_positions.append(hip_pos_pixels)
                if len(self.hip_positions) > self.history_len:
                    self.hip_positions.pop(0)

                # Draw landmarks on annotated frame
                self.mp_draw.draw_landmarks(
                    annotated, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
            else:
                self.torso_angle = 0.0
        else:
            # Simulated detection for testing without MediaPipe
            self.torso_angle = 0.0  # Would be real angle in deployment

        # ---- Determine candidate level based on angle ----
        if self.torso_angle < self.tilt_normal:
            new_candidate = self.LEVEL_NORMAL
        elif self.torso_angle < self.tilt_medium:
            new_candidate = self.LEVEL_SEDENTARY
        elif self.torso_angle < self.tilt_high:
            new_candidate = self.LEVEL_PRE_FALL
        else:
            new_candidate = self.LEVEL_HIGH_RISK

        # Movement detection for sedentary (LEVEL 1)
        if new_candidate == self.LEVEL_NORMAL and len(self.hip_positions) >= self.history_len:
            displacements = []
            for i in range(1, len(self.hip_positions)):
                d = np.linalg.norm(self.hip_positions[i] - self.hip_positions[i-1])
                displacements.append(d)
            mean_displacement = np.mean(displacements) if displacements else 0
            if mean_displacement < 5.0:  # pixels/frame
                self.sedentary_timer += 0.1
                if self.sedentary_timer >= self.sedentary_sec:
                    new_candidate = self.LEVEL_SEDENTARY
            else:
                self.sedentary_timer = 0.0

        # ---- Two-stage debounce ----
        now = self.get_clock().now()
        dt = (now - self.last_detection_time).nanoseconds / 1e9
        self.last_detection_time = now

        if new_candidate > self.current_level:
            # Level UP: require sustained confirmation
            if new_candidate == self.candidate_level:
                self.debounce_timer += dt
                # Different confirmation times per level
                if new_candidate == self.LEVEL_HIGH_RISK:
                    confirm_time = self.get_parameter('debounce_confirm_seconds').value
                elif new_candidate == self.LEVEL_PRE_FALL:
                    confirm_time = self.get_parameter('debounce_prefall_seconds').value
                else:
                    confirm_time = 1.0

                if self.debounce_timer >= confirm_time:
                    self.current_level = new_candidate
                    self.debounce_timer = 0.0
            else:
                self.candidate_level = new_candidate
                self.debounce_timer = 0.0
        elif new_candidate < self.current_level:
            # Level DOWN: quick response
            recover_time = self.get_parameter('debounce_recover_seconds').value
            self.debounce_timer += dt
            if self.debounce_timer >= recover_time:
                self.current_level = new_candidate
                self.candidate_level = new_candidate
                self.debounce_timer = 0.0

        # ---- Publish ----
        self.level_pub.publish(Int32(data=self.current_level))
        self.angle_pub.publish(Float32(data=self.torso_angle))
        self.label_pub.publish(String(data=self.LEVEL_LABELS[self.current_level]))

        # Annotate frame
        color_map = {
            self.LEVEL_NORMAL: (0, 255, 0),
            self.LEVEL_SEDENTARY: (0, 255, 255),
            self.LEVEL_PRE_FALL: (0, 165, 255),
            self.LEVEL_HIGH_RISK: (0, 0, 255)
        }
        color = color_map[self.current_level]
        cv2.putText(annotated, f"Level: {self.LEVEL_LABELS[self.current_level]}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(annotated, f"Angle: {self.torso_angle:.1f} deg",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Draw torso line and skeleton overlay indicator
        if self.pose is not None:
            h, w = annotated.shape[:2]
            cx, cy = w // 2, h // 2
            line_len = 80
            rad = math.radians(self.torso_angle)
            end_x = int(cx - line_len * math.sin(rad))
            end_y = int(cy - line_len * math.cos(rad))
            cv2.arrowedLine(annotated, (cx, int(cy + line_len*0.3)), (end_x, end_y),
                            color, 3, tipLength=0.15)

        # Draw risk level bar at top
        bar_h = 10
        cv2.rectangle(annotated, (0, annotated.shape[0] - bar_h),
                      (annotated.shape[1], annotated.shape[0]),
                      (50, 50, 50), -1)
        seg_w = annotated.shape[1] // 4
        seg_colors = [(0, 255, 0), (0, 255, 255), (0, 165, 255), (0, 0, 255)]
        for i, sc in enumerate(seg_colors):
            cv2.rectangle(annotated,
                          (i * seg_w, annotated.shape[0] - bar_h),
                          ((i + 1) * seg_w - 2, annotated.shape[0]),
                          sc, -1 if i <= self.current_level else 1)

        try:
            out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out_msg.header.stamp = now.to_msg()
            out_msg.header.frame_id = 'camera_rgb_frame'
            self.annotated_pub.publish(out_msg)
        except Exception as e:
            self.get_logger().error(f"Annotated publish error: {e}")

    def destroy_node(self):
        if self.pose is not None:
            self.pose.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = FallDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
