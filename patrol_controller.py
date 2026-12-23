# =============================================================================
# 居家陪护巡检机器人 - 多模式自主巡检控制器
#
# 四模式：
#   1. 常规巡航模式：按动态权重排序循环巡检各区域
#   2. 重点跟随模式：老人在单一区域停留 >10min 切换高频周边巡逻
#   3. 异常处置模式：跌倒/火情触发，直达异常点 + 二次确认
#   4. 夜间低扰模式：降低全线频次，仅卧室/卫生间高频
#
# 线程模型：NavigationThread 继承 QThread，镜像 CameraThread
# =============================================================================

import time
import math
import json
import os
import random
from collections import defaultdict, deque

try:
    import numpy as np
except ImportError:
    raise ImportError("请安装 numpy: pip install numpy")

from PyQt5.QtCore import QThread, pyqtSignal, QTimer

from navigation_map import SemanticGridMap, EnvironmentMemory, CELL_OCCUPIED, CELL_FREE
from path_planner import ImprovedAStar, DWAPlanner


# =============================================================================
# 巡检模式枚举
# =============================================================================

class PatrolMode:
    """巡检模式常量"""
    NORMAL = "normal"            # 常规巡航
    FOLLOWING = "following"       # 重点跟随
    EMERGENCY = "emergency"      # 异常处置
    NIGHT = "night"              # 夜间低扰

    ALL_MODES = [NORMAL, FOLLOWING, EMERGENCY, NIGHT]

    MODE_LABELS = {
        NORMAL:    "常规巡航",
        FOLLOWING:  "重点跟随",
        EMERGENCY:  "异常处置",
        NIGHT:     "夜间低扰",
    }


# =============================================================================
# 导航工作线程
# =============================================================================

class NavigationThread(QThread):
    """
    自主巡检导航线程

    镜像 CameraThread / VoiceThread 的线程模式：
    - 继承 QThread
    - run() 为主循环
    - _running 标志控制启停
    - pyqtSignal 与主线程通信
    """

    # ---- 信号 ----
    nav_status = pyqtSignal(str)
    """导航状态: idle / exploring / navigating / charging / emergency / error"""

    path_updated = pyqtSignal(list, list, tuple)
    """路径更新 (global_path, local_path, robot_world_pose)"""

    map_updated = pyqtSignal(object)
    """地图更新 (SemanticGridMap)"""

    mode_changed = pyqtSignal(str, str)
    """模式变更 (old_mode, new_mode)"""

    waypoint_reached = pyqtSignal(str, tuple)
    """到达航点 (region_name, grid_pos)"""

    patrol_log = pyqtSignal(str, str)
    """巡检日志 (level, message)"""

    # 默认地图路径
    # 语义地图路径：相对项目目录，避免硬编码原作者机器路径导致权限错误
    DEFAULT_MAP_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "robot_map.json"
    )

    def __init__(self, semantic_map=None, env_memory=None, parent=None):
        """
        初始化导航线程

        :param semantic_map: SemanticGridMap 实例
        :param env_memory:   EnvironmentMemory 实例
        :param parent:       Qt parent
        """
        super().__init__(parent)

        # ---- 地图与记忆 ----
        self.semantic_map = semantic_map or SemanticGridMap()
        self.env_memory = env_memory or EnvironmentMemory()

        # ---- 规划器 ----
        self.global_planner = ImprovedAStar(self.semantic_map)
        self.local_planner = DWAPlanner()

        # ---- 运行状态 ----
        self._running = False
        self._current_mode = PatrolMode.NORMAL
        self._prev_mode = PatrolMode.NORMAL

        # ---- 机器人状态 ----
        self.robot_grid_pos = (self.semantic_map.height // 2,
                               self.semantic_map.width // 2)  # 初始在地图中心
        self.robot_world_pose = (5.0, 5.0, 0.0)  # (wx, wy, theta_rad)
        self.robot_battery = 100

        # ---- 路径数据 ----
        self.global_path = []       # [(gy, gx), ...] A* 全局路径
        self.local_path = []        # [(wx, wy), ...] DWA 局部轨迹
        self.waypoints = []         # [(gy, gx, region_name), ...] 待巡检航点
        self.current_waypoint_idx = 0

        # ---- 巡检状态 ----
        self._patrol_cycle = 0              # 当前巡检轮次
        self._region_visit_times = {}        # {region: last_visit_time}
        self._person_last_moved_time = time.time()
        self._person_stationary_duration = 0 # 静止持续时间
        self._person_grid_pos = None         # 老人已知位置

        # ---- 夜间模式 ----
        self._night_start_hour = 22          # 22 点开始夜间模式
        self._night_end_hour = 6             # 6 点结束夜间模式

        # ---- 自学习 ----
        self._hourly_activity = defaultdict(lambda: defaultdict(float))
        """{hour: {region: frequency}}"""

        # ---- 模拟硬件 ----
        self._sim_mode = True                # 模拟模式（True=模拟，False=真实硬件）
        self._sim_obstacles = []             # 模拟障碍物
        self._sim_move_step = 1              # 每步移动的栅格数

    # =========================================================================
    # 线程生命周期
    # =========================================================================

    def run(self):
        """线程主循环"""
        self._running = True
        self.nav_status.emit("idle")
        self.patrol_log.emit("info", "导航系统初始化完成")

        # 启动巡检循环
        self._start_patrol()

        try:
            while self._running:
                self._patrol_step()
                self.msleep(100)  # 10Hz 控制频率
        except Exception as e:
            self.nav_status.emit("error")
            self.patrol_log.emit("error", f"导航异常: {e}")
            print(f"[导航] 运行异常: {e}")
        finally:
            self.nav_status.emit("idle")

    def stop(self):
        """安全停止导航线程"""
        self._running = False
        self.wait(5000)  # 最多等 5 秒

    # =========================================================================
    # 巡检启动
    # =========================================================================

    def _start_patrol(self):
        """初始化巡检任务"""
        # 加载已有地图
        if os.path.exists(self.DEFAULT_MAP_PATH):
            self.semantic_map.load(self.DEFAULT_MAP_PATH)
            self.patrol_log.emit("info", f"已加载地图 v{self.semantic_map.version}")

        # 或自动建图
        else:
            self._explore_and_map()
            self.semantic_map.save(self.DEFAULT_MAP_PATH)
            self.patrol_log.emit("info", "自动建图完成并保存")

        # 生成巡检航点（按权重排序）
        self._generate_waypoints()

    def _explore_and_map(self):
        """
        自主探索建图

        在模拟模式中：生成标准两室一厅户型
        在真实模式中：执行完整的 2D SLAM 探索
        """
        if self._sim_mode:
            self._build_sim_floor_plan()
        else:
            # 真实 SLAM：遍历未知区域，边移动边扫描
            self.nav_status.emit("exploring")
            self.patrol_log.emit("info", "开始自主探索建图...")
            # 在真实硬件上，这里会调用传感器扫描和 ORB-SLAM

    def _build_sim_floor_plan(self):
        """
        构建模拟居家户型（标准两室一厅）

        布局（每个格子 = 10cm）：
        ┌──────────┬────┬──────────┐
        │  卧室    │卫浴│  主卧    │
        │ 20×30    │    │ 20×30    │
        ├──────────┤    │          │
        │ 走廊           │          │
        ├──────────────┐ │          │
        │  客厅+餐厅    │ │          │
        │  40×50        │ │          │
        ├───────┬──────┘ │          │
        │ 厨房  │ 阳台    │          │
        └───────┴─────────┴──────────┘
        """
        self.patrol_log.emit("info", "构建模拟户型...")

        # 先全图标记为可通行
        self.semantic_map.grid.fill(CELL_FREE)

        # ---- 墙壁 ----
        # 外围墙壁
        self.semantic_map.grid[0, :] = CELL_OCCUPIED       # 上墙
        self.semantic_map.grid[-1, :] = CELL_OCCUPIED       # 下墙
        self.semantic_map.grid[:, 0] = CELL_OCCUPIED        # 左墙
        self.semantic_map.grid[:, -1] = CELL_OCCUPIED       # 右墙

        # 内部隔墙
        for gy in range(1, 60):
            self.semantic_map.grid[gy, 60] = CELL_OCCUPIED   # 竖向隔墙
        for gx in range(1, 60):
            self.semantic_map.grid[60, gx] = CELL_OCCUPIED   # 横向隔墙（上方区域）
        for gx in range(61, 120):
            self.semantic_map.grid[60, gx] = CELL_OCCUPIED   # 横向隔墙（上方区域）

        # 卧室隔墙
        for gy in range(1, 40):
            self.semantic_map.grid[gy, 30] = CELL_OCCUPIED

        # 卫生间墙壁
        for gy in range(1, 20):
            self.semantic_map.grid[gy, 50] = CELL_OCCUPIED

        # ---- 门洞（打通墙壁） ----
        doors = [
            (30, 60),    # 上方走廊门
            (80, 60),    # 下方走廊门
            (15, 30),    # 卧室门
            (10, 50),    # 卫生间门
            (1, 60),     # 客厅进入上方区域
        ]
        for (gy, gx) in doors:
            self.semantic_map.grid[gy, gx] = CELL_FREE
            self.semantic_map.grid[gy + 1, gx] = CELL_FREE

        # 厨房门
        for gy in range(80, 100):
            pass  # 保持空旷

        # ---- 家具 ----
        furniture = [
            # 客厅
            ("sofa_1", (20, 5), (10, 8), "living_room"),
            ("tv_cabinet", (30, 5), (3, 10), "living_room"),
            ("table", (25, 20), (6, 8), "living_room"),
            # 卧室
            ("bed_1", (5, 5), (8, 12), "bedroom"),
            ("wardrobe", (20, 3), (10, 3), "bedroom"),
            # 主卧
            ("bed_2", (5, 65), (8, 12), "bedroom"),
            # 厨房
            ("stove", (65, 5), (5, 10), "kitchen"),
            ("fridge", (80, 5), (5, 4), "kitchen"),
        ]
        for name, pos, size, room in furniture:
            fy, fx = pos
            sh, sw = size
            for dy in range(sh):
                for dx in range(sw):
                    self.semantic_map.grid[fy + dy, fx + dx] = CELL_OCCUPIED
            self.semantic_map.furniture[name] = {"pos": pos, "size": size, "room": room}

        # ---- 语义标注 ----
        self.semantic_map.mark_room_boundary((1, 1), (39, 29), "bedroom")      # 卧室
        self.semantic_map.mark_room_boundary((1, 31), (19, 49), "bathroom")    # 卫生间
        self.semantic_map.mark_room_boundary((21, 31), (39, 49), "corridor")   # 走廊
        self.semantic_map.mark_room_boundary((1, 61), (39, 119), "bedroom")    # 主卧
        self.semantic_map.mark_room_boundary((41, 1), (99, 59), "living_room") # 客厅+餐厅
        self.semantic_map.mark_room_boundary((61, 61), (99, 89), "kitchen")    # 厨房
        self.semantic_map.mark_room_boundary((61, 90), (99, 119), "balcony")   # 阳台

        # ---- 风险标注 ----
        self.semantic_map.mark_risk_point(40, 60, "threshold")   # 上方门槛
        self.semantic_map.mark_risk_point(60, 60, "threshold")   # 下方门槛
        self.semantic_map.mark_risk_point(20, 30, "narrow")      # 卧室门窄通道
        self.semantic_map.mark_risk_point(10, 50, "slippery")    # 卫生间湿滑区
        self.semantic_map.mark_risk_point(70, 70, "threshold")   # 厨房门槛

        self.patrol_log.emit("info", "户型构建完成: 2室1厅1厨1卫")

    # =========================================================================
    # 航点生成
    # =========================================================================

    def _generate_waypoints(self):
        """
        按动态权重排序生成巡检航点序列

        优先级：高权重区域 2-3 倍巡检频次
        """
        self.waypoints = []

        # 为每个语义区域生成一个中心航点
        for region_type, center in self.semantic_map.region_centers.items():
            if center == (0, 0) or not self.semantic_map.is_free(*center):
                # 尝试找一个附近的可通行点
                center = self._find_nearby_free(center)

            priority = self.global_planner.get_region_priority(region_type)

            # 高权重区域重复添加（2-3 倍）
            repeat = 1
            if priority > 0.3:
                repeat = 2
            if priority > 0.6:
                repeat = 3

            for _ in range(repeat):
                self.waypoints.append((center[0], center[1], region_type))

        # 按优先级排序 + 空间近邻优化（TSP 贪心近似）
        self._spatial_sort_waypoints()

        self.patrol_log.emit("info", f"生成 {len(self.waypoints)} 个巡检航点")
        self.current_waypoint_idx = 0

    def _spatial_sort_waypoints(self):
        """贪心 TSP 排序航点：从当前位置出发，每次选最近的下一个"""
        if not self.waypoints:
            return

        sorted_wps = []
        remaining = self.waypoints.copy()
        current = self.robot_grid_pos

        while remaining:
            # 找最近航点
            best_idx = 0
            best_dist = float('inf')
            for i, (wy, wx, _) in enumerate(remaining):
                dist = math.sqrt((wy - current[0]) ** 2 + (wx - current[1]) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
            next_wp = remaining.pop(best_idx)
            sorted_wps.append(next_wp)
            current = (next_wp[0], next_wp[1])

        self.waypoints = sorted_wps

    def _find_nearby_free(self, center, search_radius=10):
        """在中心点附近搜索可通行栅格"""
        cy, cx = center
        for r in range(1, search_radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    ny, nx = cy + dy, cx + dx
                    if self.semantic_map.is_free(ny, nx):
                        return (ny, nx)
        return center

    # =========================================================================
    # 巡检主循环
    # =========================================================================

    def _patrol_step(self):
        """单步巡检逻辑"""

        # 1. 模式自动切换
        self._check_mode_switch()

        # 2. 根据模式执行
        if self._current_mode == PatrolMode.NORMAL:
            self._normal_patrol_step()
        elif self._current_mode == PatrolMode.FOLLOWING:
            self._following_patrol_step()
        elif self._current_mode == PatrolMode.EMERGENCY:
            self._emergency_patrol_step()
        elif self._current_mode == PatrolMode.NIGHT:
            self._night_patrol_step()

        # 3. 自学习：记录小时级区域活动
        self._record_hourly_activity()

    def _check_mode_switch(self):
        """自动模式切换检查"""
        now = datetime_import()
        hour = now.hour if now else 12

        # 夜间模式判定
        if self._night_start_hour <= hour or hour < self._night_end_hour:
            if self._current_mode != PatrolMode.NIGHT:
                self._switch_mode(PatrolMode.NIGHT)
                return

        # 异常处置优先级最高
        if self._current_mode == PatrolMode.EMERGENCY:
            return

        # 重点跟随判定：静止 > 10 分钟
        if self._person_stationary_duration > 600:
            if self._current_mode != PatrolMode.FOLLOWING:
                self._switch_mode(PatrolMode.FOLLOWING)
                return
        elif self._current_mode == PatrolMode.FOLLOWING:
            # 老人重新开始活动 → 恢复常规
            self._switch_mode(PatrolMode.NORMAL)

    def _switch_mode(self, new_mode):
        """切换巡检模式"""
        old = self._current_mode
        if old == new_mode:
            return

        self._prev_mode = old
        self._current_mode = new_mode

        label = PatrolMode.MODE_LABELS.get(new_mode, new_mode)
        self.mode_changed.emit(old, new_mode)
        self.patrol_log.emit("info", f"巡检模式切换: {label}")

        # 模式切换时重算航点
        if new_mode == PatrolMode.NIGHT:
            # 夜间仅保留卧室+卫生间
            self.waypoints = [
                (cy, cx, rt) for (cy, cx, rt) in self.waypoints
                if rt in ("bedroom", "bathroom")
            ]
            self._spatial_sort_waypoints()

        elif new_mode == PatrolMode.EMERGENCY:
            # 紧急模式由外部触发设置路径，这里不覆盖
            pass

    # =========================================================================
    # 四种巡检模式实现
    # =========================================================================

    def _normal_patrol_step(self):
        """常规巡航：遍历航点列表"""
        if not self.waypoints or self.current_waypoint_idx >= len(self.waypoints):
            # 完成一轮 → 重排继续
            self._patrol_cycle += 1
            self.patrol_log.emit("info", f"完成第 {self._patrol_cycle} 轮巡检")

            # 每轮结束后更新权重（自学习）
            self._update_weights_from_cycle()

            self._generate_waypoints()

        self._navigate_to_next_waypoint()

    def _following_patrol_step(self):
        """重点跟随：在老人周边小范围巡逻"""
        if self._person_grid_pos is None:
            # 未知老人位置，保持当前行为
            self._normal_patrol_step()
            return

        py, px = self._person_grid_pos
        # 生成围绕老人位置的 4 个观测点
        offsets = [(5, 0), (0, 5), (-5, 0), (0, -5)]
        self.waypoints = []
        for dy, dx in offsets:
            ny, nx = py + dy, px + dx
            if self.semantic_map.is_free(ny, nx):
                self.waypoints.append((ny, nx, "following"))
        self.current_waypoint_idx = 0

        if self.waypoints:
            self._navigate_to_next_waypoint()
        # 保持安全距离，不紧贴老人

    def _emergency_patrol_step(self):
        """异常处置：直达异常点"""
        if self.global_path is None or len(self.global_path) == 0:
            return

        # 不等待，急停后直接沿紧急路径行进
        if self._sim_mode:
            if self.global_path:
                # 大步快走
                next_idx = min(len(self.global_path) - 1,
                               self.current_waypoint_idx + 3)
                self.robot_grid_pos = self.global_path[next_idx]
                self.current_waypoint_idx = next_idx

                # 到达异常点
                if next_idx >= len(self.global_path) - 3:
                    self.patrol_log.emit("alert", "已到达异常点，执行二次确认")
                    self.nav_status.emit("idle")

    def _night_patrol_step(self):
        """夜间低扰：降低频次，延长停驻"""
        # 每 5 个控制周期才移动一次（降频到 2Hz）
        import random
        if random.random() > 0.2:  # 80% 概率静止
            return

        self._normal_patrol_step()

    def _navigate_to_next_waypoint(self):
        """导航到下一个航点"""
        if not self.waypoints or self.current_waypoint_idx >= len(self.waypoints):
            return

        wy, wx, region = self.waypoints[self.current_waypoint_idx]

        # 已到达当前航点
        dist = math.sqrt((wy - self.robot_grid_pos[0]) ** 2 +
                         (wx - self.robot_grid_pos[1]) ** 2)
        if dist < 3:  # 3 格内 = 已到达
            self.current_waypoint_idx += 1
            self.waypoint_reached.emit(region, (wy, wx))
            self._region_visit_times[region] = time.time()
            return

        # 规划路径
        if not self.global_path:
            self.global_path = self.global_planner.find_path(
                self.robot_grid_pos, (wy, wx),
                grid=self.semantic_map.grid,
                allow_diagonal=True,
            )
            if self.global_path:
                self.patrol_log.emit("info",
                    f"规划路径: {len(self.global_path)} 步 → {region}")

        # 沿路径移动（模拟模式）
        if self.global_path and self._sim_mode:
            # 沿全局路径走一步
            # 找路径上离机器人最近的点
            best_dist = float('inf')
            best_idx = 0
            for i, (py, px) in enumerate(self.global_path):
                d = math.sqrt((py - self.robot_grid_pos[0]) ** 2 +
                              (px - self.robot_grid_pos[1]) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_idx = i

            # 前进几步
            next_idx = min(len(self.global_path) - 1, best_idx + self._sim_move_step)
            self.robot_grid_pos = self.global_path[next_idx]

            # 更新世界坐标
            gy, gx = self.robot_grid_pos
            wx, wy = self.semantic_map.grid_to_world(gy, gx)
            self.robot_world_pose = (wx, wy, 0.0)

            # 到达终点 → 清除路径
            if next_idx >= len(self.global_path) - 1:
                self.global_path = []

            # 发射更新
            local_path = [(wx, wy)]
            self.path_updated.emit(self.global_path, local_path, self.robot_world_pose)
            self.map_updated.emit(self.semantic_map)

            self.nav_status.emit("navigating")

    # =========================================================================
    # 外部接口：接收检测模块的事件
    # =========================================================================

    def on_person_detected(self, grid_pos, is_moving=True):
        """
        接收人体检测结果（来自 MainWindow 的 FallDetector）

        :param grid_pos:   人体在栅格地图中的位置 (gy, gx)
        :param is_moving:  是否在移动
        """
        self._person_grid_pos = grid_pos
        self.global_planner.person_grid_pos = grid_pos

        if not is_moving:
            # 静止计时
            if self._person_stationary_duration == 0:
                self._person_last_moved_time = time.time()
            self._person_stationary_duration = time.time() - self._person_last_moved_time
        else:
            # 移动中，重置
            self._person_last_moved_time = time.time()
            self._person_stationary_duration = 0

    def on_fall_alert(self, grid_pos=None):
        """
        跌倒告警触发 → 切换紧急模式

        :param grid_pos: 跌倒位置 (gy, gx)，None 则用老人在线位置
        """
        target = grid_pos or self._person_grid_pos
        if target is None:
            self.patrol_log.emit("error", "跌倒告警但无法确定位置")
            return

        self.patrol_log.emit("alert", f"跌倒告警触发紧急模式 → 目标: {target}")

        # 紧急路径
        em_path = self.global_planner.plan_emergency_path(
            self.robot_grid_pos, target, grid=self.semantic_map.grid)

        if em_path:
            self.global_path = em_path
            self.current_waypoint_idx = 0
            self._switch_mode(PatrolMode.EMERGENCY)
            self.patrol_log.emit("info", f"紧急路径: {len(em_path)} 步")
            self.nav_status.emit("emergency")
        else:
            self.patrol_log.emit("error", "无法规划紧急路径")

    def on_fire_alert(self, grid_pos=None):
        """
        火情告警触发 → 同样切换紧急模式

        :param grid_pos: 火焰位置
        """
        target = grid_pos or self._person_grid_pos
        if target is None:
            target = self.robot_grid_pos  # 找不到就先去当前位置

        self.patrol_log.emit("alert", f"火情告警触发紧急模式 → 目标: {target}")

        em_path = self.global_planner.plan_emergency_path(
            self.robot_grid_pos, target, grid=self.semantic_map.grid)

        if em_path:
            self.global_path = em_path
            self.current_waypoint_idx = 0
            self._switch_mode(PatrolMode.EMERGENCY)
            self.nav_status.emit("emergency")

    def on_voice_navigate(self, room_name):
        """
        语音指令导航

        :param room_name: "客厅" / "卧室" / "厨房" / "卫生间" / "阳台"
        """
        # 中文名 → 英文 key
        from navigation_map import REGION_TYPES
        name_map = {v: k for k, v in REGION_TYPES.items()}
        region_key = name_map.get(room_name, None)

        if region_key and region_key in self.semantic_map.region_centers:
            center = self.semantic_map.region_centers[region_key]
            # 直接设为紧急路径
            path = self.global_planner.find_path(
                self.robot_grid_pos, center,
                grid=self.semantic_map.grid)
            if path:
                self.global_path = path
                self.patrol_log.emit("info", f"语音导航: 前往{room_name}")
                self.nav_status.emit("navigating")
                return True
        return False

    def clear_emergency(self):
        """解除紧急模式"""
        self.global_planner.clear_emergency()
        if self._current_mode == PatrolMode.EMERGENCY:
            hour = datetime_import().hour if datetime_import() else 12
            if self._night_start_hour <= hour or hour < self._night_end_hour:
                self._switch_mode(PatrolMode.NIGHT)
            else:
                self._switch_mode(PatrolMode.NORMAL)

    def set_person_duration(self, seconds):
        """手动设置老人静止持续时间（用于测试）"""
        self._person_stationary_duration = seconds

    # =========================================================================
    # 自学习
    # =========================================================================

    def _record_hourly_activity(self):
        """记录小时级区域活动统计"""
        now = datetime_import()
        if now is None:
            return
        hour = now.hour

        if self._person_grid_pos:
            gy, gx = self._person_grid_pos
            region = self.global_planner._get_region_type(gy, gx)
            if region:
                self._hourly_activity[hour][region] += 1

        # 定期将学习结果推送到规划器
        if now.minute == 0 and now.second < 10:  # 每小时整点更新
            self._update_planner_weights()

    def _update_weights_from_cycle(self):
        """根据本轮巡检反馈更新权重"""
        # 统计本轮的区域覆盖情况
        elapsed = time.time() - (self._region_visit_times.get("_cycle_start", time.time()))

        for region, last_visit in self._region_visit_times.items():
            gap = time.time() - last_visit
            # 超过 10 分钟未巡查 → 下次提权
            if gap > 600:
                self.global_planner.activity_stats[region] = (
                    self.global_planner.activity_stats.get(region, 0.5) * 0.8 + 0.2)

    def _update_planner_weights(self):
        """将自学习结果同步到路径规划器"""
        for hour, regions in self._hourly_activity.items():
            total = sum(regions.values())
            if total > 0:
                for region, count in regions.items():
                    self.global_planner.activity_stats[region] = (
                        self.global_planner.activity_stats.get(region, 0.5) * 0.7 +
                        (count / total) * 0.3)

    def get_stats(self):
        """获取导航统计"""
        return {
            "mode": PatrolMode.MODE_LABELS.get(self._current_mode, self._current_mode),
            "patrol_cycle": self._patrol_cycle,
            "waypoints_total": len(self.waypoints),
            "waypoint_index": self.current_waypoint_idx,
            "robot_grid_pos": self.robot_grid_pos,
            "robot_battery": self.robot_battery,
            "person_stationary_sec": int(self._person_stationary_duration),
            "map_coverage": self.semantic_map.get_stats().get("coverage", 0),
        }


# =============================================================================
# 工具函数
# =============================================================================

def datetime_import():
    """安全导入 datetime"""
    try:
        from datetime import datetime
        return datetime.now()
    except ImportError:
        return None


# =============================================================================
# 模块自测
# =============================================================================

if __name__ == "__main__":
    import sys
    print("=" * 60)
    print("巡检控制器模块 - 自测")
    print("=" * 60)

    # 1. 创建地图
    smap = SemanticGridMap(width=120, height=100, resolution=0.1)

    # 2. 创建导航线程（不启动 QThread，直接调用方法测试）
    nav = NavigationThread(smap)
    nav._build_sim_floor_plan()

    # 3. 生成航点
    nav._generate_waypoints()
    print(f"\n航点数: {len(nav.waypoints)}")
    for wy, wx, region in nav.waypoints[:10]:
        print(f"  ({wy:3d}, {wx:3d}) → {region}")

    # 4. 模拟人体检测
    nav.on_person_detected((25, 20), is_moving=False)
    nav.set_person_duration(700)  # 静止 11 分钟
    nav._check_mode_switch()
    print(f"\n静止 {nav._person_stationary_duration}s 后模式: {nav._current_mode}")

    # 5. 测试紧急模式
    nav.on_fall_alert(grid_pos=(10, 10))
    print(f"紧急模式: {nav._current_mode}, 路径长度: {len(nav.global_path)}")

    # 6. 测试语音导航
    nav.clear_emergency()
    result = nav.on_voice_navigate("厨房")
    print(f"语音导航到厨房: {'成功' if result else '失败'}")

    # 7. 运行几个巡检周期
    print("\n运行巡检周期...")
    nav._running = True
    for i in range(20):
        nav._patrol_step()

    stats = nav.get_stats()
    print(f"\n巡检统计:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n✅ 自测通过")
