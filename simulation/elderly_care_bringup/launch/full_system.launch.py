# ElderCare Guardian G1 - 完整仿真启动文件
# ============================================================
# 启动: ros2 launch elderly_care_bringup full_system.launch.py
#
# 启动内容:
#   1. Gazebo Fortress 仿真环境 + 居家世界
#   2. 机器人模型 (URDF -> robot_state_publisher)
#   3. 传感器驱动 (LiDAR, RGB-D, IMU, 超声波, 碰撞)
#   4. Nav2 导航栈 (planner + controller + behavior + AMCL)
#   5. SLAM (slam_toolbox, 在线建图模式)
#   6. 跌倒检测 + 火焰检测节点
#   7. 告警聚合节点
#   8. 巡检控制节点
#   9. RViz2 可视化
# ============================================================

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    ExecuteProcess,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessStart, OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # ============================================================
    # Package Paths
    # ============================================================
    pkg_description = FindPackageShare('elderly_care_description')
    pkg_gazebo = FindPackageShare('elderly_care_gazebo')
    pkg_navigation = FindPackageShare('elderly_care_navigation')
    pkg_nodes = FindPackageShare('elderly_care_nodes')
    pkg_bringup = FindPackageShare('elderly_care_bringup')

    # ============================================================
    # Launch Arguments
    # ============================================================
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    use_rviz = LaunchConfiguration('use_rviz', default='true')
    use_gazebo = LaunchConfiguration('use_gazebo', default='true')
    world_file = LaunchConfiguration('world_file', default='')
    rviz_config = LaunchConfiguration('rviz_config', default='')
    use_slam = LaunchConfiguration('use_slam', default='true')
    slam_params_file = LaunchConfiguration('slam_params_file', default='')
    use_nav2 = LaunchConfiguration('use_nav2', default='true')

    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time', default_value='true',
        description='Use simulation (Gazebo) clock if true')

    declare_use_rviz = DeclareLaunchArgument(
        'use_rviz', default_value='true',
        description='Start RViz2')

    declare_use_gazebo = DeclareLaunchArgument(
        'use_gazebo', default_value='true',
        description='Start Gazebo simulation')

    declare_world_file = DeclareLaunchArgument(
        'world_file',
        default_value=PathJoinSubstitution([pkg_gazebo, 'worlds', 'eldercare_home.sdf']),
        description='SDF world file')

    declare_rviz_config = DeclareLaunchArgument(
        'rviz_config',
        default_value=PathJoinSubstitution([pkg_description, 'rviz', 'eldercare_rviz2.rviz']),
        description='RViz2 config file')

    declare_use_slam = DeclareLaunchArgument(
        'use_slam', default_value='true',
        description='Launch slam_toolbox for online mapping')

    declare_use_nav2 = DeclareLaunchArgument(
        'use_nav2', default_value='true',
        description='Launch Nav2 navigation stack')

    # ============================================================
    # 1. Gazebo Simulation
    # ============================================================
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={
            'world': world_file,
            'verbose': 'true',
        }.items(),
        condition=IfCondition(use_gazebo),
    )

    # ============================================================
    # 2. Robot State Publisher (URDF -> TF)
    # ============================================================
    robot_description = {
        'robot_description': PathJoinSubstitution([
            pkg_description, 'urdf', 'eldercare_guardian_g1.xacro'
        ])
    }

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'robot_description': robot_description['robot_description'],
            'publish_frequency': 30.0,
        }],
        arguments=[robot_description['robot_description']],
        condition=IfCondition(use_gazebo),
    )

    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time, 'rate': 50}],
        condition=IfCondition(use_gazebo),
    )

    # ============================================================
    # 3. Spawn Robot in Gazebo
    # ============================================================
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_eldercare',
        output='screen',
        arguments=[
            '-entity', 'eldercare_guardian_g1',
            '-topic', 'robot_description',
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.15',
            '-Y', '0.0',
        ],
        condition=IfCondition(use_gazebo),
    )

    # ============================================================
    # 4. SLAM Toolbox (在线建图) - GitHub: SteveMacenski/slam_toolbox
    # ============================================================
    slam_toolbox = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'base_frame': 'base_footprint',
            'odom_frame': 'odom',
            'map_frame': 'map',
            'scan_topic': '/eldercare/scan',
            'mode': 'mapping',
        }],
        condition=IfCondition(use_slam),
    )

    # ============================================================
    # 5. Nav2 Navigation Stack
    # ============================================================
    nav2_params_file = PathJoinSubstitution(
        [pkg_navigation, 'config', 'nav2_params.yaml']
    )

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('nav2_bringup'), 'launch', 'navigation_launch.py'])
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': nav2_params_file,
        }.items(),
        condition=IfCondition(use_nav2),
    )

    # ============================================================
    # 6. Perception Nodes
    # ============================================================
    fall_detector = Node(
        package='elderly_care_nodes',
        executable='fall_detector',
        name='fall_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    fire_detector = Node(
        package='elderly_care_nodes',
        executable='fire_detector',
        name='fire_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # ============================================================
    # 7. Alert Aggregator
    # ============================================================
    alert_aggregator = Node(
        package='elderly_care_nodes',
        executable='alert_aggregator',
        name='alert_aggregator',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'enable_tts': False,       # No TTS in sim
            'enable_wechat': False,    # No WeChat in sim
        }],
    )

    # ============================================================
    # 8. Patrol Controller
    # ============================================================
    patrol_controller = Node(
        package='elderly_care_nodes',
        executable='patrol_controller',
        name='patrol_controller',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'use_nav2': use_nav2,
        }],
    )

    # ============================================================
    # 9. RViz2 Visualization
    # ============================================================
    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(use_rviz),
    )

    # ============================================================
    # 10. Joint State (for visualizing wheels/pan/tilt in RViz)
    # ============================================================
    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster'],
        output='screen',
        condition=IfCondition(use_gazebo),
    )

    # ============================================================
    # Launch Sequence
    # ============================================================
    ld = LaunchDescription()

    # Add launch arguments
    ld.add_action(declare_use_sim_time)
    ld.add_action(declare_use_rviz)
    ld.add_action(declare_use_gazebo)
    ld.add_action(declare_world_file)
    ld.add_action(declare_rviz_config)
    ld.add_action(declare_use_slam)
    ld.add_action(declare_use_nav2)

    # Gazebo first
    ld.add_action(gazebo_launch)

    # Robot model (after Gazebo)
    ld.add_action(robot_state_publisher)
    ld.add_action(joint_state_publisher)
    ld.add_action(joint_state_broadcaster)

    # Spawn robot (delayed, after Gazebo is ready)
    ld.add_action(TimerAction(period=3.0, actions=[spawn_robot]))

    # SLAM (delayed, after robot spawn)
    ld.add_action(TimerAction(period=5.0, actions=[slam_toolbox]))

    # Nav2 (delayed, after SLAM is up)
    ld.add_action(TimerAction(period=8.0, actions=[nav2_launch]))

    # Perception nodes (delayed)
    ld.add_action(TimerAction(period=10.0, actions=[
        fall_detector,
        fire_detector,
    ]))

    # Alert and patrol (delayed)
    ld.add_action(TimerAction(period=12.0, actions=[
        alert_aggregator,
        patrol_controller,
    ]))

    # RViz2 (last)
    ld.add_action(TimerAction(period=14.0, actions=[rviz2]))

    return ld
