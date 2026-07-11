# =============================================================================
# 居家陪护巡检机器人 - 主界面模块 (PyQt5)
# 实时显示检测画面、状态信息、告警日志
# =============================================================================

import sys
import time
import datetime
import threading

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QGroupBox, QSplitter,
    QMessageBox, QFrame, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QTextCursor, QPalette
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

# ---- 导入各功能模块 ----
from fall_detector import FallDetector
from fire_detector import FireDetector
from wechat_alerter import WeChatAlerter
from voice_assistant import VoiceAssistant
from navigation_map import SemanticGridMap, EnvironmentMemory
from patrol_controller import NavigationThread, PatrolMode


# =============================================================================
# 摄像头采集线程
# =============================================================================

class CameraThread(QThread):
    """
    摄像头采集线程

    在独立线程中持续读取摄像头帧，通过信号发送给主线程处理。
    避免因图像处理耗时导致 UI 卡顿。
    """

    # 信号：发送采集到的帧（BGR numpy 数组）
    frame_ready = pyqtSignal(np.ndarray)
    # 信号：摄像头状态变化
    camera_status = pyqtSignal(bool, str)

    def __init__(self, camera_id=0, target_fps=30):
        """
        :param camera_id:  摄像头设备 ID（默认 0 = 内置摄像头）
        :param target_fps: 目标帧率
        """
        super().__init__()
        self.camera_id = camera_id
        self.target_fps = target_fps
        self._running = False
        self._cap = None

    def run(self):
        """线程主循环：持续读取摄像头"""
        self._running = True
        self._cap = cv2.VideoCapture(self.camera_id)

        if not self._cap.isOpened():
            self.camera_status.emit(False, f"无法打开摄像头 (ID={self.camera_id})")
            self._running = False
            return

        # 设置摄像头参数
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self.camera_status.emit(True, "摄像头已连接")

        frame_interval = 1.0 / max(1, self.target_fps)
        last_frame_time = time.time()

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                # 读取失败，短暂等待后重试
                self.msleep(50)
                continue

            # 限帧率
            now = time.time()
            if now - last_frame_time >= frame_interval:
                last_frame_time = now
                # 水平翻转（镜像效果）——更自然的交互体验
                frame = cv2.flip(frame, 1)
                self.frame_ready.emit(frame)

            # 短暂休眠，避免空转占满 CPU
            self.msleep(1)

        # 释放摄像头
        if self._cap:
            self._cap.release()
        self.camera_status.emit(False, "摄像头已断开")

    def stop(self):
        """安全停止采集线程"""
        self._running = False
        self.wait(3000)  # 最多等待 3 秒


# =============================================================================
# 主界面
# =============================================================================

class MainWindow(QMainWindow):
    """
    居家陪护巡检机器人 - 主窗口

    布局：
    ┌──────────────────────────────────────────────┐
    │            居家陪护巡检机器人 v1.0            │
    ├───────────────────────┬──────────────────────┤
    │                       │   【控制面板】        │
    │                       │   [▶ 开始检测]        │
    │    实时检测画面        │   [■ 停止检测]        │
    │    (640×480)          │                      │
    │                       │   【状态信息】        │
    │    跌倒检测状态        │   系统状态: ...       │
    │    火焰检测状态        │   跌倒等级: ...       │
    │    躯干倾角指示        │   火焰状态: ...       │
    │                       │                      │
    │                       │   【告警日志】        │
    │                       │   [12:00:01] ...     │
    │                       │   [12:00:05] ...     │
    │                       │                      │
    ├───────────────────────┴──────────────────────┤
    │  状态栏：运行时间 | 检测帧数 | 告警次数       │
    └──────────────────────────────────────────────┘
    """

    # ---- 样式常量 ----
    STYLE_BUTTON_START = """
        QPushButton {
            background-color: #4CAF50; color: white;
            font-size: 16px; font-weight: bold;
            padding: 12px 24px; border: none;
            border-radius: 6px;
        }
        QPushButton:hover { background-color: #45a049; }
        QPushButton:disabled { background-color: #cccccc; }
    """

    STYLE_BUTTON_STOP = """
        QPushButton {
            background-color: #f44336; color: white;
            font-size: 16px; font-weight: bold;
            padding: 12px 24px; border: none;
            border-radius: 6px;
        }
        QPushButton:hover { background-color: #da190b; }
        QPushButton:disabled { background-color: #cccccc; }
    """

    STYLE_GROUP_BOX = """
        QGroupBox {
            font-size: 14px; font-weight: bold;
            border: 2px solid #cccccc; border-radius: 8px;
            margin-top: 12px; padding-top: 18px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px; padding: 0 8px;
        }
    """

    # ---- 信号：用于线程安全的日志追加 ----
    log_signal = pyqtSignal(str, str)  # (level, message)

    def __init__(self, wechat_send_key="YOUR_SEND_KEY_HERE",
                 llm_api_key="", llm_base_url="", llm_model="",
                 voice_mode="push_to_talk", whisper_model_size="small",
                 reminder_schedule=None):
        super().__init__()

        # ---- 保存语音配置 ----
        self._llm_api_key = llm_api_key
        self._llm_base_url = llm_base_url
        self._llm_model = llm_model
        self._voice_mode = voice_mode
        self._whisper_model_size = whisper_model_size
        self._reminder_schedule = reminder_schedule or []

        # ---- 初始化检测模块 ----
        self.fall_detector = FallDetector()
        self.fire_detector = FireDetector()

        # ---- 初始化微信告警模块 ----
        self.wechat_alerter = None
        self.wechat_configured = False
        try:
            if wechat_send_key and wechat_send_key != "YOUR_SEND_KEY_HERE":
                self.wechat_alerter = WeChatAlerter(
                    send_key=wechat_send_key, cooldown_seconds=120)
                self.wechat_configured = True
        except ValueError as e:
            print(f"[主程序] 微信告警未配置: {e}")

        # ---- 运行状态 ----
        self.is_running = False
        self.start_time = None
        self.frame_count = 0
        self.total_alerts = 0

        # ---- 摄像头线程 ----
        self.camera_thread = None

        # ---- 帧处理定时器 ----
        self._frame_timer = QTimer()
        self._frame_timer.timeout.connect(self._process_frame_queue)

        # ---- 帧队列（线程安全） ----
        self._latest_frame = None
        self._frame_lock = threading.Lock()

        # ---- 告警状态追踪（防止重复推送） ----
        self._fall_alert_active = False   # 当前是否处于跌倒告警持续状态
        self._fire_alert_active = False   # 当前是否处于火焰告警持续状态

        # ---- 语音助手 ----
        self.voice_assistant = None       # VoiceAssistant 实例
        self._is_voice_active = False     # 语音助手是否已启动
        self._push_to_talk = True          # 默认按键说话模式
        self._tts_engine = None            # pyttsx3 TTS 引擎（主线程使用）
        self._voice_signals_connected = False

        # ---- 导航模块 ----
        self.nav_thread = None            # NavigationThread 实例
        self._is_nav_active = False       # 导航是否已启动
        self._nav_map = None              # SemanticGridMap 实例
        self._nav_memory = None           # EnvironmentMemory 实例

        # ---- 构建 UI ----
        self._init_ui()
        self._connect_signals()

        # ---- 初始化显示 ----
        self._update_status_display()
        self._show_placeholder()

    # =========================================================================
    # UI 构建
    # =========================================================================

    def _init_ui(self):
        """初始化用户界面"""
        # 窗口基本设置
        self.setWindowTitle("居家陪护巡检机器人 v1.0")
        self.setMinimumSize(1100, 650)
        self.resize(1200, 700)

        # 全局字体
        font = QFont("Microsoft YaHei", 9)
        self.setFont(font)

        # 中心部件
        central = QWidget()
        self.setCentralWidget(central)

        # 主水平分割器
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.addWidget(main_splitter)

        # ---- 左侧：视频显示区域 ----
        left_panel = self._create_left_panel()
        main_splitter.addWidget(left_panel)

        # ---- 右侧：控制面板 ----
        right_panel = self._create_right_panel()
        main_splitter.addWidget(right_panel)

        # 设置分割比例（左侧 65%，右侧 35%）
        main_splitter.setSizes([750, 400])
        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 2)

        # ---- 状态栏 ----
        self.status_bar = self.statusBar()
        self.status_label_runtime = QLabel("运行时间: 00:00:00")
        self.status_label_frames = QLabel("帧数: 0")
        self.status_label_alerts = QLabel("告警: 0 次")
        self.status_bar.addWidget(self.status_label_runtime)
        self.status_bar.addWidget(self.status_label_frames)
        self.status_bar.addWidget(self.status_label_alerts)

    def _create_left_panel(self):
        """创建左侧视频显示面板"""
        panel = QFrame()
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setStyleSheet("background-color: #1a1a2e; border-radius: 4px;")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)

        # 视频显示标签
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setStyleSheet(
            "background-color: #16213e; border-radius: 4px;")
        layout.addWidget(self.video_label)

        return panel

    def _create_right_panel(self):
        """创建右侧控制面板"""
        panel = QFrame()
        panel.setFrameShape(QFrame.StyledPanel)

        layout = QVBoxLayout(panel)
        layout.setSpacing(10)

        # ===== 控制按钮区 =====
        control_group = QGroupBox("控制面板")
        control_group.setStyleSheet(self.STYLE_GROUP_BOX)
        control_layout = QVBoxLayout(control_group)

        # 开始按钮
        self.btn_start = QPushButton("▶  开始检测")
        self.btn_start.setStyleSheet(self.STYLE_BUTTON_START)
        self.btn_start.setMinimumHeight(45)
        control_layout.addWidget(self.btn_start)

        # 停止按钮
        self.btn_stop = QPushButton("■  停止检测")
        self.btn_stop.setStyleSheet(self.STYLE_BUTTON_STOP)
        self.btn_stop.setMinimumHeight(45)
        self.btn_stop.setEnabled(False)
        control_layout.addWidget(self.btn_stop)

        layout.addWidget(control_group)

        # ===== 语音助手区 =====
        voice_group = self._create_voice_panel()
        layout.addWidget(voice_group)

        # ===== 系统状态区 =====
        status_group = QGroupBox("系统状态")
        status_group.setStyleSheet(self.STYLE_GROUP_BOX)
        status_layout = QVBoxLayout(status_group)

        # 系统运行状态
        self.label_sys_status = QLabel("系统状态: ⏸ 已停止")
        self.label_sys_status.setStyleSheet("font-size: 13px; padding: 4px;")
        status_layout.addWidget(self.label_sys_status)

        # 跌倒检测状态
        self.label_fall_status = QLabel("跌倒检测: --")
        self.label_fall_status.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #888;")
        status_layout.addWidget(self.label_fall_status)

        # 躯干倾角
        self.label_angle = QLabel("躯干倾角: --")
        self.label_angle.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #888;")
        status_layout.addWidget(self.label_angle)

        # 火焰检测状态
        self.label_fire_status = QLabel("火焰检测: --")
        self.label_fire_status.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #888;")
        status_layout.addWidget(self.label_fire_status)

        # 微信告警状态
        wx_status = "已配置" if self.wechat_configured else "未配置"
        wx_color = "#4CAF50" if self.wechat_configured else "#f44336"
        self.label_wx_status = QLabel(f"微信告警: {wx_status}")
        self.label_wx_status.setStyleSheet(
            f"font-size: 13px; padding: 4px; color: {wx_color};")
        status_layout.addWidget(self.label_wx_status)

        # 导航状态
        self.label_nav_status = QLabel("导航状态: --")
        self.label_nav_status.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #888;")
        status_layout.addWidget(self.label_nav_status)

        # 巡检模式
        self.label_patrol_mode = QLabel("巡检模式: --")
        self.label_patrol_mode.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #888;")
        status_layout.addWidget(self.label_patrol_mode)

        layout.addWidget(status_group)

        # ===== 告警日志区 =====
        log_group = QGroupBox("告警日志")
        log_group.setStyleSheet(self.STYLE_GROUP_BOX)
        log_layout = QVBoxLayout(log_group)

        # 日志文本框
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(180)
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                font-family: "Consolas", "Microsoft YaHei";
                font-size: 12px;
                border: 1px solid #333;
                border-radius: 4px;
                padding: 6px;
            }
        """)
        log_layout.addWidget(self.log_text)

        # 清空日志按钮
        btn_clear_log = QPushButton("清空日志")
        btn_clear_log.setStyleSheet("""
            QPushButton {
                background-color: #555; color: white;
                padding: 6px 12px; border: none; border-radius: 4px;
            }
            QPushButton:hover { background-color: #777; }
        """)
        btn_clear_log.clicked.connect(self._clear_log)
        log_layout.addWidget(btn_clear_log)

        layout.addWidget(log_group)

        # 弹性空间
        layout.addStretch()

        return panel

    def _create_voice_panel(self):
        """创建语音助手面板（老人友好的大号 UI）"""
        voice_group = QGroupBox("语音助手 - AI 对话")
        voice_group.setStyleSheet(self.STYLE_GROUP_BOX)
        voice_layout = QVBoxLayout(voice_group)
        voice_layout.setSpacing(6)

        # ---- 语音状态指示器（大号明显） ----
        self.label_voice_status = QLabel("语音助手: 未启动")
        self.label_voice_status.setAlignment(Qt.AlignCenter)
        self.label_voice_status.setStyleSheet("""
            font-size: 15px; font-weight: bold; padding: 8px;
            color: #888; background-color: #333; border-radius: 6px;
        """)
        voice_layout.addWidget(self.label_voice_status)

        # ---- 按住说话按钮（超大，老人友好） ----
        self.btn_voice_talk = QPushButton("按住说话")
        self.btn_voice_talk.setMinimumHeight(65)
        self.btn_voice_talk.setStyleSheet("""
            QPushButton {
                background-color: #2196F3; color: white;
                font-size: 22px; font-weight: bold;
                padding: 14px 28px; border: none;
                border-radius: 12px;
            }
            QPushButton:hover { background-color: #1976D2; }
            QPushButton:pressed { background-color: #0D47A1; }
            QPushButton:disabled { background-color: #555; color: #999; font-size: 18px; }
        """)
        self.btn_voice_talk.pressed.connect(self._on_voice_press)
        self.btn_voice_talk.released.connect(self._on_voice_release)
        self.btn_voice_talk.setEnabled(False)
        voice_layout.addWidget(self.btn_voice_talk)

        # ---- 模式切换 + 启动按钮 ----
        btn_row = QHBoxLayout()
        self.btn_voice_mode = QPushButton("自由对话模式")
        self.btn_voice_mode.setStyleSheet("""
            QPushButton {
                background-color: #555; color: white;
                font-size: 11px; padding: 5px 10px;
                border: none; border-radius: 4px;
            }
            QPushButton:hover { background-color: #777; }
            QPushButton:disabled { background-color: #333; color: #666; }
        """)
        self.btn_voice_mode.setEnabled(False)
        self.btn_voice_mode.clicked.connect(self._on_toggle_voice_mode)
        btn_row.addWidget(self.btn_voice_mode)

        self.btn_voice_start = QPushButton("启动语音")
        self.btn_voice_start.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50; color: white;
                font-size: 12px; padding: 6px 12px;
                border: none; border-radius: 4px;
            }
            QPushButton:hover { background-color: #45a049; }
        """)
        self.btn_voice_start.clicked.connect(self._on_voice_start)
        btn_row.addWidget(self.btn_voice_start)
        voice_layout.addLayout(btn_row)

        # ---- 对话显示区 ----
        self.voice_conversation = QTextEdit()
        self.voice_conversation.setReadOnly(True)
        self.voice_conversation.setMinimumHeight(100)
        self.voice_conversation.setMaximumHeight(160)
        self.voice_conversation.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a2e;
                color: #d4d4d4;
                font-family: "Microsoft YaHei";
                font-size: 12px;
                border: 1px solid #333;
                border-radius: 4px;
                padding: 6px;
            }
        """)
        voice_layout.addWidget(self.voice_conversation)

        # ---- 用药提醒开关 ----
        reminder_row = QHBoxLayout()
        reminder_label = QLabel("用药提醒:")
        reminder_label.setStyleSheet("font-size: 11px; color: #aaa;")
        reminder_row.addWidget(reminder_label)

        self._reminder_buttons = {}  # (hh, mm) -> QPushButton
        preset_times = [
            ("早8", 8, 0),
            ("午12", 12, 0),
            ("晚18", 18, 0),
            ("睡21", 21, 0),
        ]
        for label, hh, mm in preset_times:
            btn = QPushButton(label)
            btn.setFixedSize(55, 26)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #444; color: #ddd;
                    font-size: 10px; border: 1px solid #666;
                    border-radius: 3px;
                }
                QPushButton:hover { background-color: #666; }
                QPushButton:checked { background-color: #FF9800; color: white; }
            """)
            btn.setCheckable(True)
            btn.setChecked(True)  # 默认全部启用
            btn.toggled.connect(lambda checked, h=hh, m=mm, l=label:
                                self._on_reminder_toggle(h, m, l, checked))
            self._reminder_buttons[(hh, mm)] = btn
            reminder_row.addWidget(btn)

        reminder_row.addStretch()
        voice_layout.addLayout(reminder_row)

        return voice_group

    def _connect_signals(self):
        """连接信号和槽"""
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.log_signal.connect(self._append_log)

    # =========================================================================
    # 开始 / 停止
    # =========================================================================

    def _on_start(self):
        """开始检测"""
        if self.is_running:
            return

        # 启动摄像头线程
        self.camera_thread = CameraThread(camera_id=0, target_fps=25)
        self.camera_thread.frame_ready.connect(self._on_frame_received)
        self.camera_thread.camera_status.connect(self._on_camera_status)
        self.camera_thread.start()

        # 启动帧处理定时器（30ms ≈ 33fps）
        self._frame_timer.start(30)

        # 更新状态
        self.is_running = True
        self.start_time = time.time()
        self.frame_count = 0
        self.total_alerts = 0
        self._fall_alert_active = False
        self._fire_alert_active = False

        # 重置检测模块
        self.fall_detector.reset()
        self.fire_detector.reset()

        # 更新 UI
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.label_sys_status.setText("系统状态: ▶ 运行中")
        self.label_sys_status.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #4CAF50;")

        self._add_log("info", "系统启动 - 开始巡检")

        # 自动启动导航模块
        self._start_navigation()

    def _on_stop(self):
        """停止检测"""
        if not self.is_running:
            return

        self.is_running = False

        # 停止定时器
        self._frame_timer.stop()

        # 停止摄像头线程
        if self.camera_thread:
            self.camera_thread.frame_ready.disconnect()
            self.camera_thread.camera_status.disconnect()
            self.camera_thread.stop()
            self.camera_thread = None

        # 更新 UI
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.label_sys_status.setText("系统状态: ⏸ 已停止")
        self.label_sys_status.setStyleSheet(
            "font-size: 13px; padding: 4px; color: #888;")

        # 重置状态标签
        self._reset_status_labels()

        # 显示占位图
        self._show_placeholder()

        self._add_log("info", "系统停止 - 巡检结束")
        self._update_status_bar()

        # 停止导航
        self._stop_navigation()

    # =========================================================================
    # 导航模块
    # =========================================================================

    def _start_navigation(self):
        """初始化并启动自主导航模块"""
        if self._is_nav_active:
            return

        self._add_log("info", "启动自主导航系统...")

        try:
            # 创建语义地图和环境记忆
            self._nav_map = SemanticGridMap(width=120, height=100, resolution=0.1)
            self._nav_memory = EnvironmentMemory()

            # 创建导航线程
            self.nav_thread = NavigationThread(
                semantic_map=self._nav_map,
                env_memory=self._nav_memory,
            )
            self.nav_thread._sim_mode = True  # 模拟模式
            self.nav_thread._sim_move_step = 2

            # 连接导航信号
            self.nav_thread.patrol_log.connect(self._on_nav_log)
            self.nav_thread.mode_changed.connect(self._on_nav_mode_changed)
            self.nav_thread.waypoint_reached.connect(self._on_nav_waypoint)
            self.nav_thread.nav_status.connect(self._on_nav_status_change)

            # 启动导航线程
            self.nav_thread.start()

            self._is_nav_active = True
            self._add_log("info", "自主导航系统已启动（模拟模式）")

        except Exception as e:
            self._add_log("error", f"导航系统启动失败: {e}")
            print(f"[导航] 启动失败: {e}")

    def _stop_navigation(self):
        """停止自主导航"""
        if self._is_nav_active and self.nav_thread:
            try:
                self.nav_thread.stop()
            except Exception:
                pass
            self._is_nav_active = False
            self._add_log("info", "自主导航已停止")

    # ---- 导航信号处理 ----

    @pyqtSlot(str, str)
    def _on_nav_log(self, level, message):
        """导航日志"""
        self._add_log(level, f"[导航] {message}")

    @pyqtSlot(str, str)
    def _on_nav_mode_changed(self, old_mode, new_mode):
        """导航模式切换"""
        labels = {"normal": "常规巡航", "following": "重点跟随",
                  "emergency": "异常处置", "night": "夜间低扰"}
        new_label = labels.get(new_mode, new_mode)
        self._add_log("info", f"巡检模式: {new_label}")

    @pyqtSlot(str, tuple)
    def _on_nav_waypoint(self, region, pos):
        """到达航点"""
        region_names = {"living_room": "客厅", "bedroom": "卧室",
                        "kitchen": "厨房", "bathroom": "卫生间",
                        "balcony": "阳台", "corridor": "走廊"}
        name = region_names.get(region, region)
        self._add_log("info", f"已到达: {name} ({pos[0]}, {pos[1]})")

    @pyqtSlot(str)
    def _on_nav_status_change(self, status):
        """导航线程状态变化"""
        status_map = {
            "idle": "待命中", "navigating": "导航中",
            "exploring": "探索建图中", "emergency": "紧急处置中",
            "error": "导航错误",
        }
        label = status_map.get(status, status)
        # 更新导航状态到系统状态区（如果存在对应 label）
        if hasattr(self, 'label_nav_status'):
            colors = {"idle": "#4CAF50", "navigating": "#2196F3",
                      "exploring": "#FF9800", "emergency": "#f44336",
                      "error": "#f44336"}
            self.label_nav_status.setText(f"导航状态: {label}")
            self.label_nav_status.setStyleSheet(
                f"font-size: 13px; padding: 4px; color: {colors.get(status, '#888')}; "
                f"font-weight: bold;")
    # 语音助手事件处理
    # =========================================================================

    def _on_voice_start(self):
        """初始化并启动语音助手"""
        if self._is_voice_active:
            return

        self._add_log("info", "正在启动语音助手...")

        # LLM 配置
        llm_config = {
            "api_key": self._llm_api_key,
            "base_url": self._llm_base_url or "https://ark.cn-beijing.volces.com/api/v3",
            "model": self._llm_model or "doubao-seed-1-6-lite-251015",
            "system_prompt": (
                "你是小护，一位温柔的居家陪护机器人，专门陪伴独居老人。"
                "你的性格亲切温暖，像家人一样自然交流。"
                "回答问题时请像豆包一样知识丰富、耐心细致，"
                "能解答生活常识、健康养生、新闻趣事、回忆往事、天气查询等各种话题。"
                "用温暖口语化的中文交流，语速适中、通俗易懂。"
                "如果老人表达身体不适或危险情况，要提醒呼叫家人或就医。"
            ),
        }

        # 创建语音助手
        try:
            self.voice_assistant = VoiceAssistant(
                llm_config=llm_config,
                reminder_times=self._reminder_schedule,
                whisper_model_size=self._whisper_model_size,
            )
        except Exception as e:
            self._add_log("error", f"语音助手初始化失败: {e}")
            QMessageBox.warning(self, "语音助手", f"初始化失败:\n{e}")
            return

        # 连接信号
        self._connect_voice_signals()

        # 启动语音线程
        self.voice_assistant.start()

        # 初始化 TTS 引擎（主线程）
        if PYTTSX3_AVAILABLE:
            try:
                self._tts_engine = pyttsx3.init()
                self._tts_engine.setProperty('rate', 160)    # 语速稍慢，方便老人听
                self._tts_engine.setProperty('volume', 0.9)
                # 尝试选择中文语音
                voices = self._tts_engine.getProperty('voices')
                for v in voices:
                    if 'Chinese' in v.name or 'Hui' in v.name or 'Yating' in v.name or 'Yaoyao' in v.name:
                        self._tts_engine.setProperty('voice', v.id)
                        break
            except Exception as e:
                print(f"[语音助手] TTS 引擎初始化失败: {e}")
                self._tts_engine = None

        self._is_voice_active = True
        self.btn_voice_start.setEnabled(False)
        self.btn_voice_talk.setEnabled(True)
        self.btn_voice_mode.setEnabled(True)
        self._add_log("info", "语音助手已启动（按住说话模式）")

    def _connect_voice_signals(self):
        """连接 VoiceThread 信号到主线程槽"""
        if self._voice_signals_connected:
            return
        vt = self.voice_assistant.thread

        vt.voice_status.connect(self._on_voice_status_change)
        vt.transcription_ready.connect(self._on_transcription)
        vt.response_ready.connect(self._on_voice_response)
        vt.command_recognized.connect(self._on_voice_command)
        vt.reminder_triggered.connect(self._on_reminder)
        vt.tts_request.connect(self._on_tts_request)
        self._voice_signals_connected = True

    @pyqtSlot(str)
    def _on_voice_status_change(self, status):
        """更新语音状态指示器"""
        status_map = {
            "idle":      ("语音助手: 待命中", "#4CAF50"),
            "listening": ("语音助手: 正在聆听...", "#2196F3"),
            "thinking":  ("语音助手: 思考中...", "#FF9800"),
            "speaking":  ("语音助手: 正在说话...", "#9C27B0"),
            "error":     ("语音助手: 出错", "#f44336"),
            "loading":   ("语音助手: 模型加载中...", "#FF9800"),
        }
        text, color = status_map.get(status, ("语音助手: 未知", "#888"))
        self.label_voice_status.setText(text)
        self.label_voice_status.setStyleSheet(f"""
            font-size: 15px; font-weight: bold; padding: 8px;
            color: white; background-color: {color}; border-radius: 6px;
        """)

    @pyqtSlot(str)
    def _on_transcription(self, text):
        """显示用户语音识别结果"""
        self._append_voice_message("user", text)

    @pyqtSlot(str, str)
    def _on_voice_response(self, response_type, text):
        """显示机器人回复"""
        prefix_map = {
            "command":  "执行",
            "chat":     "回复",
            "reminder": "提醒",
            "error":    "错误",
        }
        prefix = prefix_map.get(response_type, "")
        display_text = f"[{prefix}] {text}" if prefix else text
        self._append_voice_message("assistant", display_text)

    @pyqtSlot(str, dict)
    def _on_voice_command(self, command, params):
        """
        执行语音指令（需要 MainWindow 资源的指令）

        :param command: 指令名
        :param params:  参数字典
        """
        if command == "start_monitor":
            if not self.is_running:
                self._on_start()
                self._add_log("info", f"语音指令: 开始巡检")

        elif command == "stop_monitor":
            if self.is_running:
                self._on_stop()
                self._add_log("info", f"语音指令: 停止巡检")

        elif command == "call_family":
            person = params.get("person", "家人")
            self._add_log("info", f"语音指令: 呼叫{person}")
            if self.wechat_alerter:
                self.wechat_alerter.send_fall_alert(
                    angle=-1, level=0,
                    level_label=f"语音指令 - 呼叫{person}")
            # TTS 播报
            self._speak_from_main(f"正在呼叫{person}，请稍等")

        elif command == "status_query":
            fall_label = FallDetector.LEVEL_LABELS.get(
                self.fall_detector.current_level, "未知")
            fire_status = "发现火焰" if self.fire_detector.fire_confirmed else "安全"
            running = "运行中" if self.is_running else "已停止"
            status_text = f"系统{running}，跌倒检测{fall_label}，火焰检测{fire_status}"
            self._add_log("info", f"语音指令: 状态查询 -> {status_text}")
            self._speak_from_main(status_text)

        elif command == "go_to_room":
            room = params.get("room", "指定位置")
            self._add_log("info", f"语音指令: 前往{room}")
            # 调用导航模块
            if self._is_nav_active and self.nav_thread:
                result = self.nav_thread.on_voice_navigate(room)
                if result:
                    self._speak_from_main(f"好的，正在前往{room}")
                else:
                    self._speak_from_main(f"抱歉，我不知道{room}在哪里")
            else:
                self._speak_from_main(f"好的，正在前往{room}（导航未启动，模拟移动）")

        elif command == "toggle_device":
            device = params.get("device", "设备")
            state = "打开" if params.get("on", True) else "关闭"
            self._add_log("info", f"语音指令: {state}{device}（功能预留）")

    @pyqtSlot(str, str)
    def _on_reminder(self, label, message):
        """用药提醒回调"""
        self._add_log("info", f"用药提醒: {message}")
        self._append_voice_message("assistant", f"[提醒] {message}")

    @pyqtSlot(str)
    def _on_tts_request(self, text):
        """主线程执行 TTS 播放（pyttsx3 需要 COM 事件循环）"""
        if not self._tts_engine or not text:
            if self.voice_assistant:
                self.voice_assistant.thread.on_tts_complete()
            return

        try:
            self._tts_engine.say(text)
            self._tts_engine.runAndWait()
        except Exception as e:
            print(f"[语音助手] TTS 播放失败: {e}")
        finally:
            # 通知语音线程 TTS 已完成
            if self.voice_assistant:
                self.voice_assistant.thread.on_tts_complete()

    def _speak_from_main(self, text):
        """从主线程直接播报（用于紧急告警等场景）"""
        if self._tts_engine and text:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception:
                pass

    # =========================================================================
    # 语音助手 UI 交互
    # =========================================================================

    def _on_voice_press(self):
        """按住说话按钮按下"""
        if self.voice_assistant and self._push_to_talk:
            self.voice_assistant.thread.start_listening()
            self.btn_voice_talk.setText("正在聆听...")
            self.btn_voice_talk.setStyleSheet("""
                QPushButton {
                    background-color: #FF5722; color: white;
                    font-size: 22px; font-weight: bold;
                    padding: 14px 28px; border: none;
                    border-radius: 12px;
                }
            """)

    def _on_voice_release(self):
        """按住说话按钮松开"""
        if self.voice_assistant and self._push_to_talk:
            self.voice_assistant.thread.stop_listening()
            self.btn_voice_talk.setText("按住说话")
            self.btn_voice_talk.setStyleSheet("""
                QPushButton {
                    background-color: #2196F3; color: white;
                    font-size: 22px; font-weight: bold;
                    padding: 14px 28px; border: none;
                    border-radius: 12px;
                }
                QPushButton:hover { background-color: #1976D2; }
                QPushButton:pressed { background-color: #0D47A1; }
                QPushButton:disabled { background-color: #555; color: #999; font-size: 18px; }
            """)

    def _on_toggle_voice_mode(self):
        """切换语音交互模式"""
        if not self.voice_assistant:
            return

        self._push_to_talk = not self._push_to_talk

        if self._push_to_talk:
            self.voice_assistant.thread.set_mode("push_to_talk")
            self.btn_voice_talk.setText("按住说话")
            self.btn_voice_mode.setText("自由对话模式")
            self._add_log("info", "语音: 已切换为按键说话模式")
        else:
            self.voice_assistant.thread.set_mode("open_mic")
            self.btn_voice_talk.setText("轻点说话")
            self.btn_voice_mode.setText("按键说话模式")
            self._add_log("info", "语音: 已切换为自由对话模式")

    def _on_reminder_toggle(self, hh, mm, label, checked):
        """启用/禁用用药提醒"""
        state = "已启用" if checked else "已禁用"
        self._add_log("info", f"用药提醒 {label} ({hh:02d}:{mm:02d}) {state}")

    # =========================================================================
    # 对话显示
    # =========================================================================

    def _append_voice_message(self, sender, text):
        """追加对话记录到显示区"""
        now = datetime.datetime.now().strftime("%H:%M:%S")
        if sender == "user":
            color = "#64B5F6"
            prefix = "您"
        else:
            color = "#81C784"
            prefix = "小护"

        html = (
            f'<div style="margin:3px 0;">'
            f'<span style="color:#888; font-size:10px;">[{now}]</span> '
            f'<span style="color:{color}; font-weight:bold;">{prefix}:</span> '
            f'<span style="color:#ddd;">{text}</span>'
            f'</div>'
        )
        self.voice_conversation.insertHtml(html)

        # 自动滚动到底部
        scrollbar = self.voice_conversation.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

        # 限制行数
        if self.voice_conversation.document().blockCount() > 200:
            self._trim_voice_conversation()

    def _trim_voice_conversation(self):
        """裁剪对话记录，保留最近 100 条"""
        doc = self.voice_conversation.document()
        total = doc.blockCount()
        if total > 100:
            for _ in range(50):
                block = doc.begin()
                cursor = QTextCursor(block)
                cursor.select(QTextCursor.BlockUnderCursor)
                cursor.removeSelectedText()
                cursor.deleteChar()

    # =========================================================================
    # 帧处理
    # =========================================================================

    @pyqtSlot(np.ndarray)
    def _on_frame_received(self, frame):
        """
        接收摄像头采集的帧（线程安全入队）

        :param frame: BGR numpy 数组
        """
        with self._frame_lock:
            self._latest_frame = frame
        self.frame_count += 1

    def _process_frame_queue(self):
        """
        定时器回调：从队列取出最新帧并处理
        这是主线程的操作，安全更新 UI
        """
        if not self.is_running:
            return

        # 获取最新帧
        with self._frame_lock:
            frame = self._latest_frame
            self._latest_frame = None

        if frame is None:
            return

        # ---- 执行跌倒检测 ----
        fall_level, fall_angle, annotated = self.fall_detector.detect(frame)

        # ---- 执行火焰检测 ----
        fire_confirmed, annotated = self.fire_detector.detect(annotated)

        # ---- 触发告警推送 ----
        self._check_and_alert(fall_level, fall_angle, fire_confirmed)

        # ---- 更新状态显示 ----
        self._update_status_labels_detail(fall_level, fall_angle, fire_confirmed)

        # ---- 显示处理后的画面 ----
        self._display_frame(annotated)

        # ---- 更新状态栏 ----
        self._update_status_bar()

    # =========================================================================
    # 告警推送逻辑
    # =========================================================================

    def _check_and_alert(self, fall_level, fall_angle, fire_confirmed):
        """
        检查是否需要触发微信告警推送

        策略：
        - 跌倒前兆（level=2）或高危跌倒（level=3）：立即推送
        - 火焰确认：立即推送
        - 使用 _fall_alert_active / _fire_alert_active 追踪持续告警状态
        - 告警状态解除（恢复正常）时重置标记，允许下次再推

        :param fall_level:     跌倒预警等级 0~3
        :param fall_angle:     躯干倾角
        :param fire_confirmed: 火焰是否确认
        """
        # ---- 跌倒告警 ----
        fall_is_alert = fall_level >= 2  # 前兆或高危
        if fall_is_alert and not self._fall_alert_active:
            # 刚进入告警状态 → 推送
            self._fall_alert_active = True
            self.total_alerts += 1
            label = FallDetector.LEVEL_LABELS.get(fall_level, "未知")
            self._add_log("alert", f"跌倒告警: {label} (倾角={fall_angle:.1f}°)")

            # 语音播报告警
            severity = "严重" if fall_level >= 3 else "轻微"
            self._speak_from_main(f"紧急提醒：检测到{severity}跌倒风险，请立即查看")

            # 触发导航紧急模式
            if self._is_nav_active and self.nav_thread:
                self.nav_thread.on_fall_alert()

            if self.wechat_alerter:
                self.wechat_alerter.send_fall_alert(
                    fall_angle, fall_level, label)
            else:
                self._add_log("warn", "微信告警未配置，跳过推送")

        elif not fall_is_alert and self._fall_alert_active:
            # 告警解除 → 重置标记
            self._fall_alert_active = False
            self._add_log("info", "跌倒告警已解除 - 恢复正常")

        # ---- 火焰告警 ----
        if fire_confirmed and not self._fire_alert_active:
            # 刚进入火焰告警状态 → 推送
            self._fire_alert_active = True
            self.total_alerts += 1
            area = self.fire_detector.fire_area_ratio
            self._add_log("alert", f"火焰告警! (面积比={area:.4f})")

            # 语音播报火焰告警
            self._speak_from_main("火灾警告：检测到火焰，请立即检查")

            # 触发导航紧急模式
            if self._is_nav_active and self.nav_thread:
                self.nav_thread.on_fire_alert()

            if self.wechat_alerter:
                self.wechat_alerter.send_fire_alert(area)
            else:
                self._add_log("warn", "微信告警未配置，跳过推送")

        elif not fire_confirmed and self._fire_alert_active:
            # 告警解除 → 重置标记
            self._fire_alert_active = False
            self._add_log("info", "火焰告警已解除 - 恢复正常")

    # =========================================================================
    # UI 更新
    # =========================================================================

    def _display_frame(self, frame_bgr):
        """
        将 OpenCV BGR 图像转换为 QPixmap 并显示

        :param frame_bgr: BGR 格式的 numpy 数组
        """
        h, w, ch = frame_bgr.shape
        bytes_per_line = ch * w
        # BGR → RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)

        # 缩放以适应标签大小（保持宽高比）
        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled)

    def _show_placeholder(self):
        """显示占位画面（未启动时）"""
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        placeholder[:] = (22, 33, 62)  # 深蓝色背景

        # 绘制提示文字
        cv2.putText(placeholder, "居家陪护巡检机器人",
                    (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (200, 200, 200), 2)
        cv2.putText(placeholder, "点击「开始检测」启动巡检",
                    (140, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (150, 150, 150), 1)
        cv2.putText(placeholder, "支持: 跌倒检测 | 火焰检测 | 微信告警",
                    (100, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (120, 120, 120), 1)

        self._display_frame(placeholder)

    def _update_status_labels_detail(self, fall_level, fall_angle, fire_confirmed):
        """
        更新右侧状态标签的详细内容

        :param fall_level:     跌倒预警等级
        :param fall_angle:     躯干倾角
        :param fire_confirmed: 火焰是否确认告警
        """
        # 跌倒状态
        fall_label = FallDetector.LEVEL_LABELS.get(fall_level, "未知")
        fall_colors = {
            0: "#4CAF50",  # 绿
            1: "#FF9800",  # 橙
            2: "#FF5722",  # 深橙
            3: "#f44336",  # 红
        }
        fall_color = fall_colors.get(fall_level, "#888")

        self.label_fall_status.setText(f"跌倒检测: {fall_label}")
        self.label_fall_status.setStyleSheet(
            f"font-size: 13px; padding: 4px; color: {fall_color}; "
            f"font-weight: bold;")

        # 倾角
        angle_str = f"{fall_angle:.1f}°" if fall_angle >= 0 else "无人"
        self.label_angle.setText(f"躯干倾角: {angle_str}")
        angle_color = "#f44336" if fall_level >= 3 else "#d4d4d4"
        self.label_angle.setStyleSheet(
            f"font-size: 13px; padding: 4px; color: {angle_color};")

        # 火焰状态
        if fire_confirmed:
            fire_text = "火焰检测: 🔥 告警!"
            fire_color = "#f44336"
        elif self.fire_detector.fire_detected:
            fire_text = "火焰检测: ⚠ 疑似火焰"
            fire_color = "#FF9800"
        else:
            fire_text = "火焰检测: ✅ 安全"
            fire_color = "#4CAF50"

        self.label_fire_status.setText(fire_text)
        self.label_fire_status.setStyleSheet(
            f"font-size: 13px; padding: 4px; color: {fire_color}; "
            f"font-weight: bold;")

    def _reset_status_labels(self):
        """重置状态标签为默认"""
        for label, style in [
            (self.label_fall_status, "font-size: 13px; padding: 4px; color: #888;"),
            (self.label_angle, "font-size: 13px; padding: 4px; color: #888;"),
            (self.label_fire_status, "font-size: 13px; padding: 4px; color: #888;"),
            (self.label_nav_status, "font-size: 13px; padding: 4px; color: #888;"),
            (self.label_patrol_mode, "font-size: 13px; padding: 4px; color: #888;"),
        ]:
            label.setText(label.text().split(":")[0] + ": --")
            label.setStyleSheet(style)

    def _update_status_display(self):
        """更新状态栏基本信息"""
        pass  # 在 _update_status_bar 中统一处理

    def _update_status_bar(self):
        """更新底部状态栏（运行时间 / 帧数 / 告警次数）"""
        if self.is_running and self.start_time:
            elapsed = int(time.time() - self.start_time)
            hh = elapsed // 3600
            mm = (elapsed % 3600) // 60
            ss = elapsed % 60
            runtime = f"{hh:02d}:{mm:02d}:{ss:02d}"
        else:
            runtime = "00:00:00"

        self.status_label_runtime.setText(f"运行时间: {runtime}")
        self.status_label_frames.setText(f"帧数: {self.frame_count}")
        self.status_label_alerts.setText(f"告警: {self.total_alerts} 次")

    # =========================================================================
    # 日志管理
    # =========================================================================

    def _add_log(self, level, message):
        """
        添加日志条目（线程安全）

        :param level:   日志级别 "info" / "warn" / "alert" / "error"
        :param message: 日志内容
        """
        self.log_signal.emit(level, message)

    @pyqtSlot(str, str)
    def _append_log(self, level, message):
        """
        实际追加日志到文本框（主线程执行）

        :param level:   日志级别
        :param message: 日志内容
        """
        now = datetime.datetime.now().strftime("%H:%M:%S")

        # 根据级别选择颜色
        color_map = {
            "info": "#4CAF50",
            "warn": "#FF9800",
            "alert": "#f44336",
            "error": "#FF0000",
        }
        color = color_map.get(level, "#d4d4d4")

        # 构建 HTML 格式日志行
        log_line = (
            f'<span style="color:#888;">[{now}]</span> '
            f'<span style="color:{color};">[{level.upper()}]</span> '
            f'<span style="color:#d4d4d4;">{message}</span><br>'
        )

        # 追加到文本框
        cursor = self.log_text.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.log_text.setTextCursor(cursor)
        self.log_text.insertHtml(log_line)

        # 自动滚动到底部
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

        # 限制日志行数（最多保留 500 行）
        if self.log_text.document().blockCount() > 500:
            self._trim_log()

    def _trim_log(self):
        """裁剪日志，保留最近 300 行"""
        doc = self.log_text.document()
        total = doc.blockCount()
        if total > 300:
            # 清除前 100 行
            for _ in range(100):
                block = doc.begin()
                cursor = QTextCursor(block)
                cursor.select(QTextCursor.BlockUnderCursor)
                cursor.removeSelectedText()
                cursor.deleteChar()

    def _clear_log(self):
        """清空告警日志"""
        self.log_text.clear()

    # =========================================================================
    # 事件处理
    # =========================================================================

    def _on_camera_status(self, ok, message):
        """摄像头状态变化处理"""
        if not ok:
            self._add_log("error", f"摄像头错误: {message}")
            QMessageBox.warning(self, "摄像头错误", message)
            self._on_stop()

    def closeEvent(self, event):
        """
        窗口关闭事件：确保资源正确释放
        """
        # 停止语音助手
        if self._is_voice_active and self.voice_assistant:
            try:
                self.voice_assistant.stop()
            except Exception:
                pass

        # 停止导航
        self._stop_navigation()

        # 停止检测
        if self.is_running:
            self._on_stop()

        # 释放 MediaPipe 资源
        if hasattr(self, 'fall_detector') and self.fall_detector:
            self.fall_detector.close()

        self._add_log("info", "系统退出")
        event.accept()


# =============================================================================
# 模块自测入口
# =============================================================================
def run_app(wechat_send_key="YOUR_SEND_KEY_HERE",
            llm_api_key="", llm_base_url="", llm_model="",
            voice_mode="push_to_talk", whisper_model_size="small",
            reminder_schedule=None):
    """
    启动巡检机器人应用

    :param wechat_send_key:    Server酱 SendKey（可选）
    :param llm_api_key:        豆包 API Key（可选，未配置则使用本地回退）
    :param llm_base_url:       豆包 API 端点
    :param llm_model:          豆包模型 ID
    :param voice_mode:         语音模式 "push_to_talk" / "open_mic"
    :param whisper_model_size: Whisper 模型大小
    :param reminder_schedule:  用药提醒时间列表
    """
    app = QApplication(sys.argv)

    # 全局样式表
    app.setStyleSheet("""
        QMainWindow {
            background-color: #2d2d30;
        }
        QLabel {
            color: #d4d4d4;
        }
        QGroupBox {
            color: #d4d4d4;
        }
    """)

    window = MainWindow(
        wechat_send_key=wechat_send_key,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        voice_mode=voice_mode,
        whisper_model_size=whisper_model_size,
        reminder_schedule=reminder_schedule,
    )
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    run_app()
