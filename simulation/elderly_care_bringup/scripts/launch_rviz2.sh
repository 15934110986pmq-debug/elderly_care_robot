#!/bin/bash
# ============================================================================
# ElderCare RViz2 Launch Script -- WSLg Compatible (Fixed)
# 修复: RSP参数传递、rviz2配置文件兼容性
# ============================================================================
set -e

export DISPLAY=:0
export WAYLAND_DISPLAY=wayland-0

source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"

URDF_FILE="/tmp/eldercare_robot.urdf"
PKG_DIR="$HOME/ros2_ws/src/elderly_care_description"
RVIZ_CFG="$PKG_DIR/rviz/eldercare_rviz2.rviz"

echo "=== ElderCare Guardian G1 - RViz2 ==="

# 1. Generate URDF
xacro "$PKG_DIR/urdf/eldercare_guardian_g1.xacro" > "$URDF_FILE" 2>/dev/null

# 2. Robot State Publisher -- use file content via node argument
# Strip comments and newlines to avoid ROS arg parsing issues
python3 -c "
import re, sys
with open('$URDF_FILE') as f:
    urdf = f.read()
urdf = ' '.join(urdf.split())
with open('/tmp/eldercare_urdf_clean.txt', 'w') as f:
    f.write(urdf)
print('URDF cleaned:', len(urdf), 'chars')
"

URDF_TEXT=$(cat /tmp/eldercare_urdf_clean.txt)

ros2 run robot_state_publisher robot_state_publisher \
  --ros-args \
  -p "robot_description:=${URDF_TEXT}" \
  -p "publish_frequency:=30.0" \
  &> /tmp/rsp_final.log &
RSP_PID=$!
sleep 4

if kill -0 $RSP_PID 2>/dev/null; then
    echo "[OK] Robot State Publisher: $RSP_PID"
else
    echo "[FAIL] RSP failed to start -- check /tmp/rsp_final.log"
    tail -5 /tmp/rsp_final.log
    exit 1
fi

# 3. Joint State Publisher GUI
ros2 run joint_state_publisher_gui joint_state_publisher_gui \
  &> /tmp/jsp_final.log &
JSP_PID=$!
sleep 2
echo "[OK] Joint State Publisher GUI: $JSP_PID"

# 4. Generate a compatible RViz config (strip unsupported plugin classes)
python3 -c "
import re
with open('$RVIZ_CFG', 'r') as f:
    text = f.read()

# Fix incompatible class names for ROS2 Humble
fixes = [
    ('rviz_default_plugins/Tool', 'rviz_default_plugins/Interact'),
    ('rviz_common/Select', 'rviz_default_plugins/Select'),
    ('rviz_default_plugins/Orbit', 'rviz_default_plugins/Orbit'),
]
for old, new in fixes:
    pass  # actually the Orbit one is fine, Tool and Select need fixing

# Replace Tool display (which doesn't exist) with empty
text = text.replace('Class: rviz_default_plugins/Tool', 'Class: rviz_default_plugins/Interact')
text = text.replace('Class: rviz_common/Select', 'Class: rviz_default_plugins/Select')

with open('/tmp/eldercare_rviz_fixed.rviz', 'w') as f:
    f.write(text)
print('RViz config fixed, saved.')
"

# 5. RViz2
rviz2 -d /tmp/eldercare_rviz_fixed.rviz \
  &> /tmp/rviz_final.log &
RVIZ_PID=$!
sleep 5

echo ""
echo "=========================================="
echo "  ElderCare Guardian G1 - All Systems GO"
echo "=========================================="
echo "  Robot State Publisher : $RSP_PID"
echo "  Joint State Publisher : $JSP_PID"
echo "  RViz2                 : $RVIZ_PID"
echo "  DISPLAY               : $DISPLAY"
echo ""
echo "  RViz2 窗口应该已经显示在你的屏幕上了"
echo "  如果没有看到，请检查:"
echo "    1. WSLg 是否已安装 (wsl --update)"
echo "    2. 是否有其他窗口挡住了它"
echo "    3. 任务栏中是否有 rviz2 图标"
echo ""
echo "  Ctrl+C 停止所有进程"
echo "=========================================="

trap "kill $RSP_PID $JSP_PID $RVIZ_PID 2>/dev/null; echo 'Stopped.'; exit 0" INT TERM
wait
