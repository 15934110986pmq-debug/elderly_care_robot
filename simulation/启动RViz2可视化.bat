@echo off
REM ============================================================================
REM ElderCare Guardian G1 - 一键启动 RViz2 (Windows 快捷方式)
REM
REM 双击此 .bat 文件即可在新窗口启动 RViz2 可视化
REM ============================================================================
echo Starting ElderCare Guardian G1 RViz2...
wsl -d Ubuntu-22.04 -- bash -lic ^"source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; ros2 launch elderly_care_description display_rviz2.launch.py^"
pause
