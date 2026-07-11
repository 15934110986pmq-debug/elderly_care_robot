#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ElderCare Perception Launch
仅启动视觉检测节点 + RViz -- 无需 Gazebo

启动: ros2 launch elderly_care_nodes perception.launch.py

适用场景:
  - 使用真实摄像头测试跌倒/火焰检测
  - MediaPipe 人体姿态可视化
  - 不需要 Gazebo/导航的轻量测试

GitHub Dependencies:
  - ros-perception/vision_opencv (cv_bridge)
  - google/mediapipe (人体姿态)
============================================================================
"""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from launch.actions import TimerAction


def generate_launch_description():
    pkg_nodes = FindPackageShare('elderly_care_nodes')
    pkg_description = FindPackageShare('elderly_care_description')

    use_sim_time = LaunchConfiguration('use_sim_time', default='false')
    use_rviz = LaunchConfiguration('use_rviz', default='true')
    use_camera = LaunchConfiguration('use_camera', default='true')

    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time', default_value='false')
    declare_use_rviz = DeclareLaunchArgument(
        'use_rviz', default_value='true')
    declare_use_camera = DeclareLaunchArgument(
        'use_camera', default_value='true')

    # Camera driver (USB webcam via v4l2)
    camera_node = Node(
        package='v4l2_camera',
        executable='v4l2_camera_node',
        name='camera',
        output='screen',
        parameters=[{
            'image_size': [640, 480],
            'camera_frame_id': 'camera_rgb_frame',
        }],
        remappings=[
            ('/image_raw', '/eldercare/camera/image_raw'),
        ],
        condition=IfCondition(use_camera),
    )

    # Fall detector
    fall_detector = Node(
        package='elderly_care_nodes',
        executable='fall_detector',
        name='fall_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # Fire detector
    fire_detector = Node(
        package='elderly_care_nodes',
        executable='fire_detector',
        name='fire_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # RViz2
    rviz_config = PathJoinSubstitution([
        pkg_description, 'rviz', 'eldercare_rviz2.rviz'
    ])
    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(use_rviz),
    )

    ld = LaunchDescription()
    ld.add_action(declare_use_sim_time)
    ld.add_action(declare_use_rviz)
    ld.add_action(declare_use_camera)

    ld.add_action(camera_node)
    ld.add_action(TimerAction(period=2.0, actions=[fall_detector]))
    ld.add_action(TimerAction(period=2.0, actions=[fire_detector]))
    ld.add_action(TimerAction(period=4.0, actions=[rviz2]))

    return ld
