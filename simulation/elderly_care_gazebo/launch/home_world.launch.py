#!/usr/bin/env python3
# ============================================================================
# ElderCare - Gazebo 居家环境启动文件
# 启动: ros2 launch elderly_care_gazebo home_world.launch.py
# ============================================================================

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_gazebo = FindPackageShare('elderly_care_gazebo')
    pkg_description = FindPackageShare('elderly_care_description')

    # Arguments
    world_file = LaunchConfiguration('world_file')
    use_rviz = LaunchConfiguration('use_rviz')

    declare_world = DeclareLaunchArgument(
        'world_file',
        default_value=PathJoinSubstitution([pkg_gazebo, 'worlds', 'eldercare_home.sdf']),
        description='SDF world file')

    declare_rviz = DeclareLaunchArgument(
        'use_rviz', default_value='true',
        description='Launch RViz2')

    # Gazebo
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={'world': world_file}.items(),
    )

    # Robot State Publisher (process XACRO -> URDF via Command substitution)
    robot_description_content = Command([
        'xacro', ' ',
        PathJoinSubstitution([pkg_description, 'urdf', 'eldercare_guardian_g1.xacro'])
    ])

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': ParameterValue(robot_description_content, value_type=str),
        }],
    )

    # Spawn Robot (delayed to ensure Gazebo is ready)
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_robot',
        output='screen',
        arguments=[
            '-entity', 'eldercare',
            '-topic', 'robot_description',
            '-x', '2.0',
            '-y', '0.0',
            '-z', '0.15',
            '-Y', '0.0',
        ],
    )

    # Delay spawn until Gazebo is fully loaded
    delayed_spawn = TimerAction(period=3.0, actions=[spawn_robot])

    # RViz2
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', PathJoinSubstitution([pkg_description, 'rviz', 'eldercare_rviz2.rviz'])],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(use_rviz),
    )

    ld = LaunchDescription()
    ld.add_action(declare_world)
    ld.add_action(declare_rviz)
    ld.add_action(gazebo)
    ld.add_action(robot_state_publisher)
    ld.add_action(delayed_spawn)
    ld.add_action(rviz)

    return ld
