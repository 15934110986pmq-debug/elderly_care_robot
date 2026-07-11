#!/bin/bash
# ============================================================================
# ElderCare Guardian G1 - RViz2 WSLg 启动脚本
# 在 WSL2 终端中直接运行此脚本
# ============================================================================

export DISPLAY=:0
export WAYLAND_DISPLAY=wayland-0
export XDG_RUNTIME_DIR=/run/user/0
export PULSE_SERVER=unix:/mnt/wslg/PulseServer
export LIBGL_ALWAYS_SOFTWARE=1

source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash

echo ""
echo "  ╔══════════════════════════════════════════╗"
echo "  ║  ElderCare Guardian G1                  ║"
echo "  ║  居家陪护巡检机器人 RViz2 可视化        ║"
echo "  ║  DISPLAY=$DISPLAY                        ║"
echo "  ╚══════════════════════════════════════════╝"
echo ""

ros2 launch elderly_care_description display_rviz2.launch.py
