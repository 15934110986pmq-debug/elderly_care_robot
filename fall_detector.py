# =============================================================================
# 居家陪护巡检机器人 - 四级跌倒检测模块
# 基于 MediaPipe Pose 人体关键点检测，计算躯干倾角，实现四级预警
# =============================================================================

import math
import time
import numpy as np
import cv2

# MediaPipe 导入
try:
    import mediapipe as mp
except ImportError:
    print("[错误] 请安装 mediapipe: pip install mediapipe")
    raise


class FallDetector:
    """
    四级跌倒检测器

    基于 MediaPipe Pose 提取 33 个人体关键点，计算躯干与竖直方向的夹角，
    结合姿态持续时间和人体移动速度，将状态分为四个等级：

    - LEVEL_NORMAL (0):       正常站立/行走，躯干倾角 < 20°
    - LEVEL_SEDENTARY (1):    久坐/久卧提醒，长时间无大幅移动
    - LEVEL_PRE_FALL (2):     跌倒前兆，躯干倾角 30°~60°
    - LEVEL_HIGH_RISK (3):    高危跌倒，躯干倾角 > 60° 且持续

    关键改进：
    1. 两阶段防抖：瞬时姿态 → 候选等级 → 持续确认 → 正式等级
    2. 移动速度辅助判断，区分"久坐"与"正常休息"
    3. 仅在有姿态检测结果时更新状态，避免无人物时误判
    """

    # ---- 四个预警等级 ----
    LEVEL_NORMAL = 0
    LEVEL_SEDENTARY = 1
    LEVEL_PRE_FALL = 2
    LEVEL_HIGH_RISK = 3

    # 等级对应的中文标签
    LEVEL_LABELS = {
        0: "✅ 正常",
        1: "⚠ 久坐提醒",
        2: "⚠ 跌倒前兆",
        3: "🚨 高危跌倒",
    }

    # ---- 可调节阈值参数 ----
    ANGLE_NORMAL_MAX = 20.0        # 正常站立最大倾角（度）
    ANGLE_PRE_FALL_MIN = 30.0      # 跌倒前兆最小倾角
    ANGLE_PRE_FALL_MAX = 60.0      # 跌倒前兆最大倾角（超过即为高危）
    MOVEMENT_LOW_THRESHOLD = 0.015 # 低移动速度阈值（归一化坐标）
    SEDENTARY_TIME = 30.0          # 久坐触发时间（秒），演示用 30 秒
    DEBOUNCE_PRE_FALL = 1.0        # 跌倒前兆确认时间（秒）
    DEBOUNCE_HIGH_RISK = 2.0       # 高危跌倒确认时间（秒）
    HISTORY_SIZE = 10              # 移动速度计算的历史帧数

    def __init__(self,
                 static_image_mode=False,
                 model_complexity=1,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        """
        初始化跌倒检测器

        :param static_image_mode: 是否静态图片模式（视频流用 False）
        :param model_complexity:  模型复杂度 0/1/2，越高越准但越慢
        :param min_detection_confidence: 人物检测最低置信度
        :param min_tracking_confidence:  关键点跟踪最低置信度
        """
        # ---- 初始化 MediaPipe Pose ----
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # ---- 状态管理 ----
        self.current_level = self.LEVEL_NORMAL         # 当前确认的预警等级
        self.current_angle = 0.0                       # 当前躯干倾角
        self.pose_detected = False                     # 是否检测到人体

        # ---- 防抖机制 ----
        self._pending_level = self.LEVEL_NORMAL        # 候选等级
        self._pending_start_time = time.time()         # 候选等级首次出现时间

        # ---- 移动速度追踪 ----
        self._hip_history = []                         # 臀部中心位置历史 [(y, x), ...]

        # ---- 可视化配置 ----
        self._landmark_draw_spec = self.mp_drawing.DrawingSpec(
            color=(0, 255, 0), thickness=2, circle_radius=2)
        self._connection_draw_spec = self.mp_drawing.DrawingSpec(
            color=(0, 200, 0), thickness=2, circle_radius=1)

    # =========================================================================
    # 核心接口
    # =========================================================================

    def detect(self, frame_bgr):
        """
        对输入帧进行跌倒检测

        :param frame_bgr: OpenCV BGR 格式图像 (H, W, 3)
        :return: (level, angle, annotated_frame) 三元组
                 level  - 当前确认的预警等级 (0~3)
                 angle  - 当前躯干倾角（度），无人时为 -1
                 annotated_frame - 绘制了骨骼和状态信息的图像
        """
        h, w = frame_bgr.shape[:2]

        # Step 1: MediaPipe 推理（需要 RGB 输入）
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.pose.process(frame_rgb)
        frame_rgb.flags.writeable = True

        # 默认输出
        annotated = frame_bgr.copy()
        self.pose_detected = False
        self.current_angle = -1.0

        # Step 2: 如果有姿态检测结果，提取关键点并计算
        if results.pose_landmarks is not None:
            self.pose_detected = True
            landmarks = results.pose_landmarks.landmark

            # 提取躯干关键点（归一化坐标）
            shoulder_mid, hip_mid = self._extract_torso_keypoints(landmarks, h, w)

            # 计算躯干倾角
            self.current_angle = self._calc_torso_angle(shoulder_mid, hip_mid)

            # 追踪臀部位置用于移动速度计算
            self._update_movement_history(hip_mid)

            # 获取移动速度
            movement_speed = self._calc_movement_speed()

            # 根据角度和移动速度确定原始等级
            raw_level = self._classify_raw_level(self.current_angle, movement_speed)

            # 防抖确认
            self._apply_debounce(raw_level)

            # 绘制骨骼
            self.mp_drawing.draw_landmarks(
                annotated,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self._landmark_draw_spec,
                connection_drawing_spec=self._connection_draw_spec,
            )
            # 绘制躯干线
            annotated = self._draw_torso_line(annotated, shoulder_mid, hip_mid)
        else:
            # 没有检测到人体时，重置移动历史
            self._hip_history.clear()
            # 注意：不重置等级——如果没有检测到人物，保持上一帧状态
            # 这样短暂丢失不会导致漏报

        # Step 3: 在画面上叠加状态信息
        annotated = self._draw_status_overlay(annotated)

        return self.current_level, self.current_angle, annotated

    # =========================================================================
    # 关键点提取
    # =========================================================================

    def _extract_torso_keypoints(self, landmarks, h, w):
        """
        提取躯干关键点：双肩中点 和 双髋中点

        MediaPipe Pose 关键点索引：
        - 11: 左肩 (LEFT_SHOULDER)
        - 12: 右肩 (RIGHT_SHOULDER)
        - 23: 左髋 (LEFT_HIP)
        - 24: 右髋 (RIGHT_HIP)

        :param landmarks: MediaPipe 输出的 33 个关键点列表
        :param h: 图像高度
        :param w: 图像宽度
        :return: (shoulder_mid, hip_mid)  均为 (y, x) 像素坐标
        """
        # 获取四个关键点的像素坐标
        ls = landmarks[11]  # 左肩
        rs = landmarks[12]  # 右肩
        lh = landmarks[23]  # 左髋
        rh = landmarks[24]  # 右髋

        # 计算中点（使用像素坐标以提高精度）
        shoulder_mid = (
            int((ls.y + rs.y) / 2 * h),
            int((ls.x + rs.x) / 2 * w),
        )
        hip_mid = (
            int((lh.y + rh.y) / 2 * h),
            int((lh.x + rh.x) / 2 * w),
        )

        return shoulder_mid, hip_mid

    # =========================================================================
    # 躯干倾角计算
    # =========================================================================

    def _calc_torso_angle(self, shoulder_mid, hip_mid):
        """
        计算躯干与竖直方向（重力方向）的倾角

        原理：
        - 躯干向量 v = shoulder_mid - hip_mid（从髋指向肩）
        - 竖直向下向量 g = (1, 0)（图像坐标中 y 轴向下）
        - 倾角 = 躯干与竖直向上方向的夹角
        - 站立时躯干竖直向上，倾角 ≈ 0°
        - 水平倒地时倾角 ≈ 90°

        :param shoulder_mid: 肩中点 (y, x) 像素坐标
        :param hip_mid:      髋中点 (y, x) 像素坐标
        :return: 倾角度数，范围 [0, 180]
        """
        sy, sx = shoulder_mid
        hy, hx = hip_mid

        # 躯干向量：从髋到肩
        vy = sy - hy  # y 分量（图像坐标，向上为负）
        vx = sx - hx  # x 分量

        # 向量长度
        length = math.sqrt(vx * vx + vy * vy)
        if length < 1e-6:
            return 0.0  # 关键点重叠，无法计算

        # 躯干与竖直向下方向 (1, 0) 的点积
        # cos(θ) = dot(v, gravity) / |v|
        # gravity = (1, 0) 在图像坐标中（y 正方向 = 向下）
        cos_angle = vy / length  # v · (1,0) = vy

        # 限制数值范围防止浮点误差
        cos_angle = max(-1.0, min(1.0, cos_angle))

        # 夹角（弧度）
        angle_rad = math.acos(cos_angle)
        angle_deg = math.degrees(angle_rad)

        # 将角度转换为"偏离竖直向上方向"的度数
        # angle_deg = 180° 表示躯干竖直向上（正常站立）
        # angle_deg = 90°  表示躯干水平（倒地）
        inclination = abs(180.0 - angle_deg)

        return inclination

    # =========================================================================
    # 移动速度追踪
    # =========================================================================

    def _update_movement_history(self, hip_mid):
        """
        更新臀部位置历史，用于计算移动速度

        :param hip_mid: 当前帧的髋中点 (y, x) 像素坐标
        """
        self._hip_history.append(hip_mid)
        # 只保留最近的 HISTORY_SIZE 个位置
        if len(self._hip_history) > self.HISTORY_SIZE:
            self._hip_history.pop(0)

    def _calc_movement_speed(self):
        """
        计算近期平均移动速度（归一化坐标）

        使用最近 HISTORY_SIZE 帧的髋中点位移均值作为移动速度指标。
        位移在归一化坐标空间计算（0~1 范围）。

        :return: 平均移动速度，历史不足时返回一个很大的值（表示正常移动中）
        """
        if len(self._hip_history) < 2:
            return 1.0  # 历史不足，假设正常移动

        total_displacement = 0.0
        for i in range(1, len(self._hip_history)):
            prev = self._hip_history[i - 1]
            curr = self._hip_history[i]
            displacement = math.sqrt(
                (curr[0] - prev[0]) ** 2 + (curr[1] - prev[1]) ** 2
            )
            total_displacement += displacement

        avg_speed = total_displacement / (len(self._hip_history) - 1)
        return avg_speed

    # =========================================================================
    # 等级分类
    # =========================================================================

    def _classify_raw_level(self, angle, movement_speed):
        """
        根据躯干倾角和移动速度确定原始（瞬时）预警等级

        分类逻辑：
        - 倾角 < 20° 且移动正常  → 正常
        - 倾角 < 20° 但移动缓慢  → 久坐提醒（待防抖确认）
        - 30° ≤ 倾角 < 60°      → 跌倒前兆
        - 倾角 ≥ 60°             → 高危跌倒

        :param angle:          躯干倾角（度）
        :param movement_speed: 平均移动速度（归一化坐标）
        :return: 原始预警等级 0~3
        """
        # 高危跌倒：倾角超过 60°
        if angle >= self.ANGLE_PRE_FALL_MAX:
            return self.LEVEL_HIGH_RISK

        # 跌倒前兆：倾角在 30° ~ 60° 之间
        if angle >= self.ANGLE_PRE_FALL_MIN:
            return self.LEVEL_PRE_FALL

        # 正常站立范围（倾角 < 20°）
        if angle < self.ANGLE_NORMAL_MAX:
            # 移动速度低 → 可能久坐/久卧
            if movement_speed < self.MOVEMENT_LOW_THRESHOLD:
                return self.LEVEL_SEDENTARY
            return self.LEVEL_NORMAL

        # 倾角在 20°~30° 之间的过渡区间，视为正常（避免频繁切换）
        return self.LEVEL_NORMAL

    # =========================================================================
    # 防抖机制
    # =========================================================================

    def _apply_debounce(self, raw_level):
        """
        两阶段防抖机制：只有候选等级持续足够时间后，才确认切换

        防抖策略（从宽松到严格）：
        - 低→高（如正常→高危）：需要持续确认时间
        - 高→低（如高危→正常）：立即恢复（宁可误报不可漏报）

        :param raw_level: 当前帧的瞬时等级
        """
        now = time.time()

        # 如果瞬时等级与候选等级不同，重置候选计时器
        if raw_level != self._pending_level:
            self._pending_level = raw_level
            self._pending_start_time = now
            return

        # 同等级持续中，检查是否到达确认时间
        elapsed = now - self._pending_start_time
        required = self._get_debounce_duration(self._pending_level)

        if elapsed >= required and self._pending_level != self.current_level:
            # 确认等级切换
            self.current_level = self._pending_level

        # 高危等级允许快速恢复（回到正常不需要防抖）
        if raw_level < self.current_level:
            # 降级时缩短确认时间：只需 0.5 秒即可降级
            if elapsed >= 0.5:
                self.current_level = self._pending_level

    def _get_debounce_duration(self, level):
        """获取指定等级的防抖确认时长"""
        durations = {
            self.LEVEL_NORMAL: 0.0,
            self.LEVEL_SEDENTARY: self.SEDENTARY_TIME,
            self.LEVEL_PRE_FALL: self.DEBOUNCE_PRE_FALL,
            self.LEVEL_HIGH_RISK: self.DEBOUNCE_HIGH_RISK,
        }
        return durations.get(level, 0.0)

    # =========================================================================
    # 可视化
    # =========================================================================

    def _draw_torso_line(self, image, shoulder_mid, hip_mid):
        """
        在图像上绘制躯干指示线

        颜色含义：
        - 绿色：倾角正常（< 20°）
        - 黄色：跌倒前兆区间（30°~60°）
        - 红色：高危区间（> 60°）

        :param image:        待绘制的图像
        :param shoulder_mid: 肩中点 (y, x)
        :param hip_mid:      髋中点 (y, x)
        :return: 绘制后的图像
        """
        sy, sx = shoulder_mid
        hy, hx = hip_mid

        # 根据倾角选择颜色
        if self.current_angle < self.ANGLE_NORMAL_MAX:
            color = (0, 255, 0)    # 绿色：安全
        elif self.current_angle < self.ANGLE_PRE_FALL_MIN:
            color = (0, 255, 255)  # 黄色：过渡
        elif self.current_angle < self.ANGLE_PRE_FALL_MAX:
            color = (0, 165, 255)  # 橙色：前兆
        else:
            color = (0, 0, 255)    # 红色：高危

        # 绘制躯干线
        cv2.line(image, (hx, hy), (sx, sy), color, 3)
        # 绘制端点圆
        cv2.circle(image, (sx, sy), 6, color, -1)
        cv2.circle(image, (hx, hy), 6, color, -1)

        return image

    def _draw_status_overlay(self, image):
        """
        在图像左上角叠加检测状态信息

        :param image: 待绘制的图像
        :return: 绘制后的图像
        """
        h, w = image.shape[:2]

        # 半透明背景
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (min(420, w - 10), 130),
                      (0, 0, 0), -1)
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)

        y_offset = 40
        line_height = 28

        # 状态文字
        label = self.LEVEL_LABELS.get(self.current_level, "未知")
        color_map = {
            self.LEVEL_NORMAL: (0, 255, 0),
            self.LEVEL_SEDENTARY: (0, 255, 255),
            self.LEVEL_PRE_FALL: (0, 165, 255),
            self.LEVEL_HIGH_RISK: (0, 0, 255),
        }
        text_color = color_map.get(self.current_level, (255, 255, 255))

        cv2.putText(image, f"跌倒检测: {label}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

        y_offset += line_height

        # 倾角信息
        angle_str = f"{self.current_angle:.1f}°" if self.current_angle >= 0 else "无人"
        cv2.putText(image, f"躯干倾角: {angle_str}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        y_offset += line_height

        # 人物检测状态
        person_str = "已检测" if self.pose_detected else "未检测"
        cv2.putText(image, f"人体检测: {person_str}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return image

    # =========================================================================
    # 工具方法
    # =========================================================================

    def reset(self):
        """重置所有状态"""
        self.current_level = self.LEVEL_NORMAL
        self.current_angle = 0.0
        self.pose_detected = False
        self._pending_level = self.LEVEL_NORMAL
        self._pending_start_time = time.time()
        self._hip_history.clear()

    def is_alert_level(self):
        """判断当前是否需要触发告警（跌倒前兆或高危跌倒）"""
        return self.current_level in (self.LEVEL_PRE_FALL, self.LEVEL_HIGH_RISK)

    def close(self):
        """释放 MediaPipe 资源"""
        if hasattr(self, 'pose') and self.pose:
            self.pose.close()
