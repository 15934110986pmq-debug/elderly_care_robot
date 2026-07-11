# 🏠 居家陪护巡检机器人 — ElderCare Guardian G1

## Gazebo + RViz2 + Nav2 完整仿真平台

```
┌──────────────────────────────────────────────────────────────────┐
│                      ElderCare Guardian G1                       │
│  120cm高 · 45cm宽 · 50cm深 · 25kg · 差速驱动 · 1.0m/s巡航      │
│                                                                  │
│  核心部件:                                                       │
│  ✅ 2D LiDAR (360° 12m)         ✅ RGB-D深度相机 (RealSense)      │
│  ✅ 4麦阵列 + 扬声器            ✅ 7寸触摸屏                      │
│  ✅ LED灯环                      ✅ 4×超声波 + 碰撞传感器           │
│  ✅ 2-DOF云台 (Pan/Tilt)        ✅ IMU + 悬崖检测                  │
│  ✅ 差速驱动 (2×驱动轮+4×万向轮)                                   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📋 目录结构

```
elderly_care_robot/
├── simulation/                        ← 新增: 完整仿真项目
│   ├── elderly_care_description/      ← 机器人模型 + RViz
│   │   ├── urdf/
│   │   │   └── eldercare_guardian_g1.xacro   ← URDF/XACRO 机器人模型
│   │   ├── rviz/
│   │   │   └── eldercare_rviz2.rviz          ← RViz2 配置文件
│   │   ├── meshes/                           ← 3D 网格资源
│   │   ├── launch/
│   │   ├── package.xml
│   │   └── CMakeLists.txt
│   │
│   ├── elderly_care_gazebo/           ← Gazebo 仿真世界
│   │   ├── worlds/
│   │   │   └── eldercare_home.sdf            ← 居家环境 SDF 世界
│   │   ├── models/                           ← 自定义家具模型
│   │   ├── launch/
│   │   │   └── home_world.launch.py          ← Gazebo 启动
│   │   ├── package.xml
│   │   └── CMakeLists.txt
│   │
│   ├── elderly_care_navigation/       ← Nav2 导航配置
│   │   ├── config/
│   │   │   ├── nav2_params.yaml              ← Nav2 全部参数
│   │   │   └── slam_toolbox_params.yaml      ← SLAM 工具箱参数
│   │   ├── maps/
│   │   ├── launch/
│   │   ├── package.xml
│   │   └── CMakeLists.txt
│   │
│   ├── elderly_care_nodes/            ← ROS2 感知/控制节点
│   │   ├── elderly_care_nodes/
│   │   │   ├── __init__.py
│   │   │   ├── fall_detector_node.py          ← 跌倒检测节点
│   │   │   ├── fire_detector_node.py          ← 火焰检测节点
│   │   │   ├── alert_aggregator_node.py       ← 告警聚合节点
│   │   │   └── patrol_controller_node.py      ← 巡检控制节点
│   │   ├── launch/
│   │   │   └── perception.launch.py           ← 仅感知启动
│   │   ├── package.xml
│   │   ├── setup.py
│   │   └── setup.cfg
│   │
│   └── elderly_care_bringup/          ← 统一启动入口
│       ├── launch/
│       │   └── full_system.launch.py          ← 完整系统启动
│       ├── config/
│       ├── package.xml
│       └── CMakeLists.txt
│
├── main.py                            ← 原始 PyQt5 桌面版入口
├── main_window.py
├── fall_detector.py
├── ...
└── requirements.txt
```

---

## 🧩 机器人核心部件清单

### 完整物理设计

表 1: 机械结构

编码  | 部件                       | 材质                    | 尺寸                    | 重量     | 坐标(相对)
:--:  | ------------------------  | ----------------------  | ----------------------  | ------  | ----------
1     | **底盘框架**               | 铝合金 AL6061           | 450×500×100 mm          | 8.0 kg  | (0,0,0.05)
2     | **驱动轮 ×2**              | 橡胶+尼龙毂             | φ200×40 mm              | 0.5 kg  | Y=±225, Z=-50
3     | **万向轮 ×4**              | 聚氨酯                   | φ50×20 mm               | 0.1 kg  | X=±150, Y=±250
4     | **机身主体**               | ABS 工程塑料             | φ350×600 mm             | 6.0 kg  | (0,0,0.30)
5     | **传感器立柱**             | AL6061 铝管              | φ80×300 mm              | 0.5 kg  | (0,0,0.15)
6     | **传感器平台**             | AL6061                   | 200×150×20 mm           | 0.3 kg  | 立柱顶部

表 2: 传感器系统

编码  | 传感器                     | 型号/规格                          | 安装位置            | 频率     | 话题
:--:  | ------------------------  | --------------------------------  | ------------------  | ------  | -----
7     | **2D LiDAR**              | YDLIDAR X4 / RPLIDAR A2           | 顶部φ100×40         | 10 Hz   | `/eldercare/scan`
8     | **RGB-D相机**             | Intel RealSense D435i              | 云台 90×25×25       | 30 Hz   | `/eldercare/camera/*`
9     | **2-DOF云台**             | Pan:±90° Tilt:-30°~+60°          | 传感器平台          | -       | `pan_joint`, `tilt_joint`
10    | **IMU (惯性测量)**         | Bosch BMI160                      | 机身中心            | 200 Hz  | `/eldercare/imu`
11    | **超声波 ×4**             | HC-SR04 (前/后/左/右)             | 机身φ30×20          | 20 Hz   | `/eldercare/ultrasonic_*`
12    | **碰撞传感器 ×2**         | 微动开关保险杠                    | 底盘前/后            | 100 Hz  | `/eldercare/bumper_*`
13    | **悬崖传感器 ×4**         | 红外反射 (底部)                   | 底盘四角 φ20×10      | -       | (内置)

表 3: 交互系统

编码  | 部件                       | 规格                              | 位置                | 备注
:--:  | ------------------------  | -------------------------------  | ------------------  | -----
14    | **触摸显示屏**             | 7寸 IPS LCD 1024×600              | 机身正面 Z=0.45     | 160×20×100 mm
15    | **麦克风阵列 ×4**         | MEMS 数字麦克风                    | 传感器平台四角       | φ16×15, 间距60mm
16    | **扬声器**                | 3W 全频                           | 机身正面格栅内       | φ80×15
17    | **LED灯环**               | WS2812B RGB ×24                   | 机身顶部 φ360×15    | 底部装饰环+顶部灯环
18    | **紧急停止按钮**          | 工业级红色蘑菇头                   | 机身顶部 Z=0.62     | φ60×20

表 4: 内部电子系统

编码  | 模块                       | 规格                              | 功耗
:--:  | ------------------------  | -------------------------------  | ----
19    | **主控电脑**              | NVIDIA Jetson Orin Nano 8GB       | 15W
20    | **电池**                  | 24V Li-ion, 20Ah                  | -
21    | **电机控制器**            | ODrive Pro 双路无刷驱动            | 3W
22    | **WiFi/蓝牙模块**         | Intel AX210                       | 2W
23    | **4G/5G模块 (可选)**      | Quectel RM500Q                    | 5W

---

## 🔗 依赖的 GitHub 开源仿真插件

本文项目使用以下 Linux / ROS2 / Gazebo 下可通过 Google 搜索到的著名 GitHub 开源项目：

表 5: GitHub 开源插件清单

#  | 组件                        | GitHub 仓库                               | 用途                      | License
:- | --------------------------  | ---------------------------------------  | -----------------------  | -------
1  | **gazebo_ros_pkgs**        | `ros-simulation/gazebo_ros_pkgs`         | Gazebo-ROS2 桥接         | Apache 2.0
2  | **navigation2 (Nav2)**     | `ros-planning/navigation2`               | 导航框架                   | Apache 2.0
3  | **slam_toolbox**           | `SteveMacenski/slam_toolbox`             | 2D SLAM 在线建图          | LGPL 2.1
4  | **vision_opencv**          | `ros-perception/vision_opencv`           | cv_bridge 图像桥接        | BSD
5  | **MediaPipe**              | `google/mediapipe`                       | 人体姿态 33 关键点        | Apache 2.0
6  | **ros2_control**           | `ros-controls/ros2_control`              | 机器人控制框架             | Apache 2.0

### 插件功能对照表

表 6: 插件 → 部件映射

插件                         | 驱动/仿真的部件                   | 输出话题
---------------------------  | ------------------------------  | --------
`libgazebo_ros_diff_drive`  | 差速驱动轮 (2×驱动轮)              | `/eldercare/cmd_vel`, `/eldercare/odom`
`libgazebo_ros_ray_sensor`  | 2D LiDAR (360°激光扫描)            | `/eldercare/scan`
`libgazebo_ros_camera`      | RGB-D相机 (RGB+深度)               | `/eldercare/camera/image_raw`, `/eldercare/camera/depth/*`
`libgazebo_ros_imu_sensor`  | IMU (加速度+角速度)                | `/eldercare/imu`
`libgazebo_ros_ray_sensor`  | 超声波 ×4                         | `/eldercare/ultrasonic_*`
`libgazebo_ros_bumper`      | 碰撞传感器 ×2                      | `/eldercare/bumper_*`
`robot_state_publisher`     | 所有 TF 坐标系                     | `/tf`, `/tf_static`
`nav2_*`                    | A*路径规划 + DWA 控制 + AMCL 定位  | `/plan`, `/local_plan`, `/cmd_vel`
`slam_toolbox`              | 在线 SLAM 建图                    | `/map`

---

## 🚀 快速开始

### 前置条件

- **操作系统**: Ubuntu 22.04 (WSL2 或原生)
- **ROS2**: Humble Hawksbill
- **Gazebo**: Fortress (Ignition)
- **Python**: 3.10+
- **GPU**: 推荐 (MediaPipe 加速), 非必需

### 1. 安装 ROS2 Humble + Gazebo

```bash
# 在 Ubuntu 22.04 / WSL2 中执行

# ROS2 Humble 完整桌面版
sudo apt update && sudo apt install ros-humble-desktop

# Gazebo + Nav2 + SLAM
sudo apt install -y \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-navigation2 \
  ros-humble-nav2-bringup \
  ros-humble-slam-toolbox \
  ros-humble-robot-state-publisher \
  ros-humble-joint-state-publisher \
  ros-humble-joint-state-publisher-gui \
  ros-humble-xacro \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-v4l2-camera

# 开发工具
sudo apt install -y python3-colcon-common-extensions python3-rosdep python3-pip

# Python 依赖
pip3 install opencv-python numpy mediapipe
```

### 2. 克隆项目并构建

```bash
# 创建工作空间
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src

# 复制仿真项目 (将 simulation 目录下的 5 个包复制到工作空间)
cp -r /mnt/c/Users/zzh/OneDrive/桌面/elderly_care_robot/simulation/* ~/ros2_ws/src/

# 或者直接在 WSL2 中构建
cd ~/ros2_ws

# 安装 rosdep 依赖
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y

# 构建
colcon build --symlink-install

# 加载环境
source install/setup.bash
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
```

### 3. 启动完整仿真

```bash
# 完整仿真: Gazebo + Nav2 + SLAM + 感知节点 + RViz2
ros2 launch elderly_care_bringup full_system.launch.py

# 仅 Gazebo + 机器人模型
ros2 launch elderly_care_gazebo home_world.launch.py

# 仅感知节点 (真实摄像头, 无 Gazebo)
ros2 launch elderly_care_nodes perception.launch.py
```

### 4. RViz2 操作指南

启动后会看到 RViz2 窗口，显示:

```
┌──────────────────────────────────────────────────┐
│  RViz2 - ElderCare Guardian G1                   │
│                                                  │
│  [3D视图]           [Camera RGB]  [Camera Depth] │
│  ┌──────────┐       ┌──────────┐  ┌──────────┐  │
│  │机器人模型 │       │ 实时画面  │  │ 深度图像  │  │
│  │LiDAR扫描  │       │          │  │          │  │
│  │代价地图   │       └──────────┘  └──────────┘  │
│  │A*全局路径│                                     │
│  │DWA局部路径│       绿色=A*路径 橙色=DWA轨迹      │
│  │AMCL粒子  │       蓝色=里程计轨迹               │
│  └──────────┘                                     │
│  [Displays] [Views] [Tools]                      │
└──────────────────────────────────────────────────┘
```

**工具栏操作:**
- `2D Goal Pose` — 点击地图设目标, Nav2 自动导航
- `2D Pose Estimate` — 设置初始位姿
- `Interact` — 旋转/缩放/平移视图
- 预设视角: `Top View` (俯视图) / `Close-Up Robot` (机器人特写) / `Perspective` (3/4视角)

### 5. 话题监控

```bash
# 查看所有 ElderCare 话题
ros2 topic list | grep eldercare

# 监控跌倒检测等级
ros2 topic echo /eldercare/fall_detection/level

# 监控火焰检测
ros2 topic echo /eldercare/fire_detection/confirmed

# 发送语音导航指令
ros2 topic pub /eldercare/voice/navigate_to std_msgs/msg/String "data: '主卧'"

# 手动切换巡检模式 (0=常规, 1=跟随, 2=紧急, 3=夜间)
ros2 topic pub /eldercare/patrol/mode std_msgs/msg/Int32 "data: 2"

# 发布速度指令 (手动控制)
ros2 topic pub /eldercare/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}, angular: {z: 0.0}}"
```

---

## 📐 机器人运动学参数

参数               | 值                 | 说明
----------------  | -----------------  | -----
驱动方式           | 差速驱动            | 2 轮驱动 + 4 万向轮
轮距              | 0.45 m             | 左/右驱动轮间距
轮径              | 0.20 m             | 驱动轮直径
最大线速度         | 1.0 m/s (巡航)     | 紧急模式可达 2.0 m/s
最大角速度         | 1.57 rad/s (90°/s) | -
最大线加速度       | 0.5 m/s²           | -
机器人半径 (碰撞)   | 0.28 m             | 局部代价地图碰撞半径

---

## 🔬 导航系统架构

```
                    ┌─────────────┐
                    │  /eldercare  │
                    │   /scan     │  ← 2D LiDAR (10Hz, 360°, 12m)
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
         ┌────▼────┐ ┌────▼────┐ ┌────▼────┐
         │  AMCL   │ │  SLAM   │ │ 代价地图 │
         │ 定位    │ │  建图   │ │ 构建    │
         └────┬────┘ └────┬────┘ └────┬────┘
              │            │            │
              └────────────┼────────────┘
                           │
                    ┌──────▼──────┐
                    │  Planner    │  ← 改进 A* (use_astar: true)
                    │  Server     │     + 动态权重 W(n)
                    └──────┬──────┘
                           │ /plan
                    ┌──────▼──────┐
                    │ Controller  │  ← DWB (DWA改进版)
                    │  Server     │     评分: 目标40%+速度40%+避障20%
                    └──────┬──────┘
                           │ /cmd_vel
                    ┌──────▼──────┐
                    │  Gazebo     │
                    │  DiffDrive  │  ← 差速驱动仿真
                    └─────────────┘
```

---

## 📊 传感器数据流

```
摄像头 (30fps) ──→ /eldercare/camera/image_raw
                      │
          ┌───────────┴───────────┐
          │                       │
    ┌─────▼─────┐          ┌─────▼─────┐
    │ Fall      │          │ Fire      │
    │ Detector  │          │ Detector  │
    │ (10Hz)    │          │ (15Hz)    │
    └─────┬─────┘          └─────┬─────┘
          │                      │
    ┌─────▼──────────────────────▼─────┐
    │       Alert Aggregator           │
    │  (告警联动: TTS + 微信 + 导航)     │
    └──────────────┬───────────────────┘
                   │
    ┌──────────────▼───────────────────┐
    │       Patrol Controller          │
    │  常规/跟随/紧急/夜间 四模式切换    │
    └──────────────┬───────────────────┘
                   │ /eldercare/patrol/mode
    ┌──────────────▼───────────────────┐
    │       Nav2 Navigator             │
    │  路径规划 → 速度指令 → Gazebo     │
    └──────────────────────────────────┘
```

---

## 🎨 RViz2 可视化元素

显示元素              | 颜色           | 话题                          | 说明
--------------------  | ------------  | -----------------------------  | ----
3D 机器人模型         | 多色           | `/eldercare/robot_description` | 全部 13 个核心部件
TF 坐标帧             | RGB 轴         | `/tf`                          | map→odom→base_link→部件
LiDAR 扫描点           | 彩虹色         | `/eldercare/scan`              | 360° 点云
SLAM 地图              | 灰度           | `/map`                         | 动态更新的占据栅格
全局代价地图           | 蓝→红热力      | `/global_costmap/costmap_raw`  | 10cm分辨率
局部代价地图           | 蓝→红热力      | `/local_costmap/costmap_raw`   | 3m×3m滚动窗口
A* 全局路径            | 🟢 绿色        | `/plan`                        | 改进A*规划路径
DWA 局路径径           | 🟠 橙色        | `/local_plan`                  | DWB轨迹
里程计轨迹             | 🔵 蓝色        | `/eldercare/odom_path`         | 机器人历史轨迹
AMCL 粒子              | 🟡 黄色        | `/particle_cloud`              | 定位置信度
RGB 图像               | -              | `/eldercare/camera/image_raw`  | 左下角窗口
深度图像               | -              | `/eldercare/camera/depth/*`    | 右下角窗口

---

## ⚙️ 无需Linux环境的Windows兼容方案

如果你仅在 Windows 环境下且无法使用 WSL2/Gazebo，也可以用以下方式验证模型:

```bash
# Windows PowerShell (需先安装 Python 3.11+)
pip install opencv-python mediapipe numpy

# 运行原始 PyQt5 GUI (模拟模式)
cd C:\Users\zzh\OneDrive\桌面\elderly_care_robot
python main.py

# 运行 Pygame 2D 仿真演示
python sim_3d.py
```

原版 `main.py` 包含了完整的:
- ✅ 跌倒检测 (MediaPipe)
- ✅ 火焰检测 (OpenCV HSV)
- ✅ 语音交互 (faster-whisper + 豆包 API)
- ✅ 微信告警 (Server酱)
- ✅ 2D 导航模拟 (语义栅格地图 + A* + DWA)

而新增的 `simulation/` 目录为 ROS2/Gazebo/RViz2 完整 3D 仿真。

---

## 📝 License

MIT License — 详见项目根目录

---

## 📧 联系方式

- 项目主页: (在 `主窗口.py` / `PPT` 中提供)
- 技术栈: Python 3.11 · ROS2 Humble · Gazebo Fortress · Nav2 · MediaPipe
- 代码规模: 原项目 4,500+ 行 + 仿真新增 ~3,500 行 = 总计 ~8,000 行
