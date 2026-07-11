# =============================================================================
# 居家陪护巡检机器人 - 火焰检测模块
# 基于 OpenCV HSV 颜色空间 + 轮廓检测实现火焰识别
# =============================================================================

import time
import numpy as np
import cv2


class FireDetector:
    """
    火焰检测器

    使用 HSV 颜色空间提取火焰颜色区域（橙红/黄白），结合轮廓检测过滤
    噪点，通过持续时间防抖降低误报率。

    检测流程：
    1. BGR → HSV 颜色空间转换
    2. 多范围颜色掩码（覆盖火焰的橙红到黄白光谱）
    3. 形态学操作（开运算去噪 + 闭运算填洞）
    4. 轮廓检测与面积过滤
    5. 持续时间防抖确认
    """

    # ---- 火焰 HSV 颜色范围 ----
    # 范围1：橙红色火焰（HSV 色调 0°~10° 和 170°~180° 为红色系）
    HSV_RED_LOWER_1 = np.array([0, 50, 150])
    HSV_RED_UPPER_1 = np.array([10, 255, 255])
    HSV_RED_LOWER_2 = np.array([170, 50, 150])
    HSV_RED_UPPER_2 = np.array([180, 255, 255])

    # 范围2：橙黄色火焰（色调 10°~35°）
    HSV_ORANGE_LOWER = np.array([10, 60, 180])
    HSV_ORANGE_UPPER = np.array([35, 255, 255])

    # 范围3：黄白色火焰核心（色调 15°~35°，高亮度低饱和度）
    HSV_YELLOW_LOWER = np.array([15, 30, 200])
    HSV_YELLOW_UPPER = np.array([35, 100, 255])

    # ---- 轮廓面积阈值 ----
    MIN_CONTOUR_AREA = 500       # 最小火焰区域面积（像素），过滤小噪点
    MAX_CONTOUR_AREA = 100000    # 最大火焰区域面积（像素），过滤全屏误检

    # ---- 防抖时间 ----
    DEBOUNCE_DURATION = 1.5      # 火焰持续 1.5 秒才确认告警

    def __init__(self,
                 min_contour_area=None,
                 debounce_duration=None):
        """
        初始化火焰检测器

        :param min_contour_area:  最小火焰面积阈值（像素），None 使用默认值
        :param debounce_duration: 防抖持续时间（秒），None 使用默认值
        """
        if min_contour_area is not None:
            self.MIN_CONTOUR_AREA = min_contour_area
        if debounce_duration is not None:
            self.DEBOUNCE_DURATION = debounce_duration

        # ---- 状态管理 ----
        self.fire_detected = False          # 当前帧是否检测到火焰颜色区域
        self.fire_confirmed = False         # 经防抖确认后的火焰告警状态
        self.fire_contours = []             # 当前帧的火焰轮廓列表
        self.fire_area_ratio = 0.0          # 火焰面积占图像的比例

        # ---- 防抖机制 ----
        self._fire_candidate = False        # 候选火焰状态
        self._fire_start_time = 0.0         # 首次检测到火焰的时间

        # ---- 形态学核 ----
        self._kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5))     # 开运算核（去噪）
        self._kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (9, 9))     # 闭运算核（填洞）

    # =========================================================================
    # 核心接口
    # =========================================================================

    def detect(self, frame_bgr):
        """
        对输入帧进行火焰检测

        :param frame_bgr: OpenCV BGR 格式图像 (H, W, 3)
        :return: (confirmed, annotated_frame) 二元组
                 confirmed        - 经防抖确认的火焰告警状态
                 annotated_frame  - 标注了火焰区域的图像
        """
        h, w = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()

        # Step 1: 提取火焰颜色区域掩码
        fire_mask = self._extract_fire_mask(frame_bgr)

        # Step 2: 形态学处理
        fire_mask = self._apply_morphology(fire_mask)

        # Step 3: 轮廓检测与过滤
        self.fire_contours, valid_mask = self._find_and_filter_contours(
            fire_mask, h, w)

        # 计算火焰面积比例
        fire_pixels = cv2.countNonZero(valid_mask)
        self.fire_area_ratio = fire_pixels / (h * w) if h * w > 0 else 0.0

        # Step 4: 判断当前帧是否检测到火焰
        self.fire_detected = len(self.fire_contours) > 0

        # Step 5: 防抖确认
        self._apply_debounce()

        # Step 6: 可选：在帧率低时缩短防抖（自适应）
        # 这里保持固定阈值，实际部署可扩展

        # Step 7: 在画面上标注火焰区域
        if self.fire_contours:
            annotated = self._draw_fire_regions(annotated)

        # Step 8: 叠加状态信息
        annotated = self._draw_status_overlay(annotated)

        return self.fire_confirmed, annotated

    # =========================================================================
    # 火焰颜色提取
    # =========================================================================

    def _extract_fire_mask(self, frame_bgr):
        """
        基于 HSV 颜色空间提取火焰颜色掩码

        火焰颜色特征：
        - 核心高温区：亮白/亮黄，高 V（亮度），低 S（饱和度）
        - 外围火焰区：橙红/橙黄，中高 S，中高 V
        - 烟雾边缘：灰白，低 S，中 V（本实现主要聚焦明火）

        :param frame_bgr: BGR 图像
        :return: 二值掩码，白色(255)表示疑似火焰区域
        """
        # 转为 HSV 色彩空间
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        # 多个颜色范围的掩码（覆盖火焰的多种颜色表现）
        mask_red_1 = cv2.inRange(hsv, self.HSV_RED_LOWER_1, self.HSV_RED_UPPER_1)
        mask_red_2 = cv2.inRange(hsv, self.HSV_RED_LOWER_2, self.HSV_RED_UPPER_2)
        mask_red = cv2.bitwise_or(mask_red_1, mask_red_2)      # 红色火焰

        mask_orange = cv2.inRange(hsv, self.HSV_ORANGE_LOWER, self.HSV_ORANGE_UPPER)  # 橙黄火焰
        mask_yellow = cv2.inRange(hsv, self.HSV_YELLOW_LOWER, self.HSV_YELLOW_UPPER)  # 黄白火焰核心

        # 合并所有掩码
        combined_mask = cv2.bitwise_or(mask_red, mask_orange)
        combined_mask = cv2.bitwise_or(combined_mask, mask_yellow)

        return combined_mask

    # =========================================================================
    # 形态学处理
    # =========================================================================

    def _apply_morphology(self, binary_mask):
        """
        形态学操作：先开运算去除噪点，再闭运算填充火焰区域内部空洞

        :param binary_mask: 原始二值掩码
        :return: 处理后的二值掩码
        """
        # 开运算：先腐蚀后膨胀，去除孤立的小噪点
        mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, self._kernel_open)

        # 闭运算：先膨胀后腐蚀，填充火焰区域内部的小空洞
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel_close)

        return mask

    # =========================================================================
    # 轮廓检测与过滤
    # =========================================================================

    def _find_and_filter_contours(self, binary_mask, h, w):
        """
        检测轮廓并按面积过滤

        过滤规则：
        - 面积小于 MIN_CONTOUR_AREA → 噪点，剔除
        - 面积大于 MAX_CONTOUR_AREA → 可能全屏误检（如大面积暖色灯光），剔除
        - 面积在合理范围内 → 保留

        :param binary_mask: 二值掩码
        :param h: 图像高度
        :param w: 图像宽度
        :return: (filtered_contours, valid_mask) 过滤后的轮廓列表和有效掩码
        """
        # 查找所有外部轮廓
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        filtered = []
        valid_mask = np.zeros((h, w), dtype=np.uint8)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.MIN_CONTOUR_AREA <= area <= self.MAX_CONTOUR_AREA:
                filtered.append(cnt)
                # 将有效轮廓绘制到掩码上
                cv2.drawContours(valid_mask, [cnt], -1, 255, -1)

        return filtered, valid_mask

    # =========================================================================
    # 防抖机制
    # =========================================================================

    def _apply_debounce(self):
        """
        持续时间防抖：火焰颜色区域需连续存在 DEBOUNCE_DURATION 秒
        才确认为真实火焰告警

        上升沿（无火→有火）：需要持续确认
        下降沿（有火→无火）：立即清除（避免持续误报）
        """
        now = time.time()

        if self.fire_detected:
            # 本帧检测到火焰
            if not self._fire_candidate:
                # 从无到有的上升沿，记录开始时间
                self._fire_candidate = True
                self._fire_start_time = now
                self.fire_confirmed = False
            else:
                # 持续检测到，检查是否达到防抖时间
                if not self.fire_confirmed:
                    elapsed = now - self._fire_start_time
                    if elapsed >= self.DEBOUNCE_DURATION:
                        self.fire_confirmed = True
        else:
            # 本帧没有检测到火焰 → 立即清除
            self._fire_candidate = False
            self._fire_start_time = 0.0
            self.fire_confirmed = False

    # =========================================================================
    # 可视化
    # =========================================================================

    def _draw_fire_regions(self, image):
        """
        在图像上绘制火焰检测区域（红色边框 + 半透明红色遮罩）

        :param image: 待绘制的图像
        :return: 绘制后的图像
        """
        # 创建半透明红色遮罩层
        overlay = image.copy()
        for cnt in self.fire_contours:
            # 填充红色遮罩
            cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), -1)
            # 绘制绿色边框
            cv2.drawContours(image, [cnt], -1, (0, 255, 0), 2)

        # 混合遮罩（30% 透明度）
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)

        return image

    def _draw_status_overlay(self, image):
        """
        在图像右下角叠加火焰检测状态

        :param image: 待绘制的图像
        :return: 绘制后的图像
        """
        h, w = image.shape[:2]

        # 状态文字配置
        if self.fire_confirmed:
            status_text = "火焰告警!"
            text_color = (0, 0, 255)  # 红色
            bg_color = (0, 0, 0)
        elif self.fire_detected:
            status_text = "疑似火焰..."
            text_color = (0, 200, 255)  # 橙色
            bg_color = (0, 0, 0)
        else:
            status_text = "火焰检测: 安全"
            text_color = (0, 255, 0)  # 绿色
            bg_color = (0, 0, 0)

        # 计算文字大小
        (tw, th), baseline = cv2.getTextSize(
            status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

        # 半透明背景框
        overlay = image.copy()
        margin = 10
        rect_x1 = w - tw - margin * 2 - 10
        rect_y1 = h - th - margin * 2 - 10
        rect_x2 = w - 10
        rect_y2 = h - 10
        cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2),
                      bg_color, -1)
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)

        # 绘制文字
        cv2.putText(image, status_text,
                    (rect_x1 + margin, rect_y2 - margin - baseline),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

        return image

    # =========================================================================
    # 工具方法
    # =========================================================================

    def reset(self):
        """重置所有状态"""
        self.fire_detected = False
        self.fire_confirmed = False
        self.fire_contours = []
        self.fire_area_ratio = 0.0
        self._fire_candidate = False
        self._fire_start_time = 0.0

    def is_alert_level(self):
        """判断当前是否处于火焰告警状态"""
        return self.fire_confirmed

    def get_debug_image(self):
        """获取中间掩码图像（用于调试和展示，外部不需要此方法）"""
        # 此方法由主程序按需调用，返回 None 表示无额外调试图像
        # 实际掩码在 detect() 内部使用，这里预留接口
        return None
