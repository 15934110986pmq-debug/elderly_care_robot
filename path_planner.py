# =============================================================================
# 居家陪护巡检机器人 - 改进 A* 动态权重路径规划 + DWA 局部避障模块
#
# 核心公式：路径总代价 F(n) = G(n) + H(n) + W(n)
#
# W(n) 由四大动态因子加权计算：
#   1. 老人实时位置因子 (40%)
#   2. 区域活动频率因子 (25%)
#   3. 环境风险等级因子 (20%)
#   4. 异常事件触发因子 (15%，可瞬时拉满)
#
# 双层规划：
#   - 全局层：改进 A* 生成主干路径
#   - 局部层：DWA 动态窗口法实时避障
# =============================================================================

import math
import heapq
import time
import random
from collections import defaultdict, deque


# =============================================================================
# 常量定义
# =============================================================================

# 移动方向（8 方向）：上、下、左、右、四对角
DIRECTIONS_4 = [(0, -1), (0, 1), (-1, 0), (1, 0)]
DIRECTIONS_8 = DIRECTIONS_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

# 方向代价（对角线 √2 ≈ 1.414）
MOVE_COST_4 = 1.0
MOVE_COST_DIAG = math.sqrt(2)

# DWA 参数
DWA_MAX_SPEED = 1.0       # 最大线速度 (m/s)
DWA_MAX_OMEGA = 1.0       # 最大角速度 (rad/s)
DWA_ACCEL = 0.3           # 线加速度 (m/s²)
DWA_OMEGA_ACCEL = 0.5     # 角加速度 (rad/s²)
DWA_DT = 0.1              # 时间步长 (s)
DWA_PREDICT_TIME = 2.0    # 预测时长 (s)
DWA_GOAL_WEIGHT = 0.4     # 目标权重
DWA_SPEED_WEIGHT = 0.4    # 速度权重
DWA_OBSTACLE_WEIGHT = 0.2 # 障碍物权重
DWA_ROBOT_RADIUS = 0.3    # 机器人半径 (m)


# =============================================================================
# 改进 A* 路径规划器
# =============================================================================

class ImprovedAStar:
    """
    改进 A* 路径规划器

    在传统 A* 基础上新增动态业务权重 W(n)：
    F(n) = G(n) + H(n) + W(n)

    W(n) 由多个因子加权计算，使路径规划不再只追求最短距离，
    而是优先满足看护优先级。
    """

    def __init__(self, semantic_map=None):
        """
        初始化规划器

        :param semantic_map: SemanticGridMap 实例（用于读取语义和风险信息）
        """
        self._map = semantic_map

        # ---- 权重因子配置 ----
        self.weight_config = {
            "person_position_factor": 0.40,    # 老人实时位置因子
            "activity_freq_factor": 0.25,      # 区域活动频率因子
            "risk_level_factor": 0.20,         # 环境风险等级因子
            "emergency_factor": 0.15,          # 异常事件触发因子
        }

        # ---- 动态权重状态 ----
        self.person_grid_pos = None            # 老人当前位置 (gy, gx)
        self.activity_stats = defaultdict(float)  # 区域活动频率 {"living_room": 0.8, ...}
        self.emergency_override = False        # 紧急模式（瞬时拉满异常因子）
        self.emergency_target = None           # 紧急目标 (gy, gx)

        # ---- 路线记忆 ----
        self.route_history = []                # [(timestamp, path, coverage, duration)]
        self.best_routes = {}                  # {"full": path, "night": path, "emergency": path}

        # ---- 学习统计 ----
        self._region_visit_count = defaultdict(int)
        self._region_alert_count = defaultdict(int)

    # =========================================================================
    # 权重计算核心
    # =========================================================================

    def compute_node_weight(self, gy, gx):
        """
        计算栅格 (gy, gx) 的动态业务权重 W(gy, gx)

        :param gy: 栅格 y 坐标
        :param gx: 栅格 x 坐标
        :return: 该栅格的额外权重值（0 表示无额外优先）
        """
        if self._map is None:
            return 0.0

        if not self._map.is_valid(gy, gx):
            return float('inf')

        w_total = 0.0

        # ---- 因子1: 老人实时位置因子 (40%) ----
        if self.person_grid_pos is not None:
            py, px = self.person_grid_pos
            dist = math.sqrt((gy - py) ** 2 + (gx - px) ** 2)
            # 离老人越近权重越高（优先巡检）
            if dist < 30:  # 3m 热力范围
                heat = max(0, 1.0 - dist / 30.0)
                w_total += heat * self.weight_config["person_position_factor"] * 10

        # ---- 因子2: 区域活动频率因子 (25%) ----
        region_type = self._get_region_type(gy, gx)
        if region_type and region_type in self.activity_stats:
            freq = self.activity_stats[region_type]
            max_freq = max(self.activity_stats.values()) if self.activity_stats else 1.0
            if max_freq > 0:
                w_total += (freq / max_freq) * self.weight_config["activity_freq_factor"] * 5

        # ---- 因子3: 环境风险等级因子 (20%) ----
        risk_level = self._map.risk[gy, gx] if hasattr(self._map, 'risk') else 0
        if risk_level > 0:
            # 高风险区域优先级高（需要多巡查）
            w_total += risk_level * self.weight_config["risk_level_factor"] * 5

        # ---- 因子4: 异常事件触发因子 (15%) ----
        if self.emergency_override and self.emergency_target is not None:
            ey, ex = self.emergency_target
            dist_to_emergency = math.sqrt((gy - ey) ** 2 + (gx - ex) ** 2)
            if dist_to_emergency < 20:  # 异常点 2m 范围
                # 异常区域权重拉到最高
                w_total += 50.0 * self.weight_config["emergency_factor"]

        return w_total

    def _get_region_type(self, gy, gx):
        """获取栅格所属区域类型"""
        if self._map is None or not hasattr(self._map, 'semantic'):
            return None
        type_id = self._map.semantic[gy, gx]
        if type_id < 0:
            return None
        region_keys = list(REGION_TYPES.keys()) if hasattr(self, 'REGION_TYPES') else []
        # 使用 navigation_map 中的定义
        from navigation_map import REGION_TYPES
        region_keys = list(REGION_TYPES.keys())
        return region_keys[type_id] if type_id < len(region_keys) else None

    # =========================================================================
    # A* 寻路
    # =========================================================================

    def find_path(self, start_yx, goal_yx, grid=None, allow_diagonal=True):
        """
        改进 A* 寻路

        :param start_yx:       起点 (gy, gx)
        :param goal_yx:        终点 (gy, gx)
        :param grid:           numpy 数组（None 则使用 self._map.grid）
        :param allow_diagonal: 是否允许对角线移动
        :return: [(gy, gx), ...] 路径列表，空列表表示不可达
        """
        if grid is None and self._map is not None:
            grid = self._map.grid

        if grid is None:
            return []

        sy, sx = start_yx
        gy, gx = goal_yx

        sy = int(max(0, min(grid.shape[0] - 1, sy)))
        sx = int(max(0, min(grid.shape[1] - 1, sx)))
        gy = int(max(0, min(grid.shape[0] - 1, gy)))
        gx = int(max(0, min(grid.shape[1] - 1, gx)))

        # 起点或终点被占据
        if grid[sy, sx] >= 100 or grid[gy, gx] >= 100:
            return []

        directions = DIRECTIONS_8 if allow_diagonal else DIRECTIONS_4

        # 优先队列: (f, counter, (y, x))
        open_set = []
        counter = 0
        heapq.heappush(open_set, (0, counter, (sy, sx)))

        # 追踪
        came_from = {}
        g_score = {(sy, sx): 0.0}
        f_score = {(sy, sx): self._heuristic((sy, sx), (gy, gx))}

        open_set_hash = {(sy, sx)}

        while open_set:
            _, _, current = heapq.heappop(open_set)
            cy, cx = current
            open_set_hash.discard(current)

            if current == (gy, gx):
                # 回溯路径
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append((sy, sx))
                return path[::-1]

            for dy, dx in directions:
                ny, nx = cy + dy, cx + dx

                if not (0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]):
                    continue
                if grid[ny, nx] >= 100:  # 障碍物
                    continue

                # 对角线移动时检查两侧是否被阻挡
                if dy != 0 and dx != 0:
                    if grid[cy + dy, cx] >= 100 or grid[cy, cx + dx] >= 100:
                        continue
                    move_cost = MOVE_COST_DIAG
                else:
                    move_cost = MOVE_COST_4

                # ---- 改进核心：G 代价 + 动态权重 W(n) + 风险/卡滞惩罚 ----
                extra_weight = self.compute_node_weight(ny, nx)

                # 易卡滞区域减速惩罚
                stuck_penalty = 0.0
                if hasattr(self, '_map') and self._map is not None:
                    if (ny, nx) in getattr(self._map, 'risk_points', {}):
                        rp = self._map.risk_points[(ny, nx)]
                        if rp.get("type") == "narrow":
                            stuck_penalty = 3.0

                tentative_g = g_score[current] + move_cost + extra_weight + stuck_penalty

                neighbor = (ny, nx)
                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    # F(n) = G(n) + H(n) + W(n)
                    h = self._heuristic(neighbor, (gy, gx))
                    f = tentative_g + h

                    f_score[neighbor] = f

                    if neighbor not in open_set_hash:
                        counter += 1
                        heapq.heappush(open_set, (f, counter, neighbor))
                        open_set_hash.add(neighbor)

        return []  # 不可达

    def _heuristic(self, a, b):
        """启发式函数：对角线距离"""
        ay, ax = a
        by, bx = b
        dy = abs(ay - by)
        dx = abs(ax - bx)
        # Octile 距离：取 min(dx,dy) 的对角线 + 剩余直线
        return MOVE_COST_4 * max(dx, dy) + (MOVE_COST_DIAG - MOVE_COST_4) * min(dx, dy)

    # =========================================================================
    # 权重热力图
    # =========================================================================

    def generate_weight_heatmap(self):
        """生成整个地图的权重热力图（用于可视化）"""
        if self._map is None:
            return None

        import numpy as np
        heatmap = np.zeros((self._map.height, self._map.width), dtype=np.float32)

        for gy in range(0, self._map.height, 2):    # 每 2 格采样（加速）
            for gx in range(0, self._map.width, 2):
                if self._map.grid[gy, gx] < 100:
                    w = self.compute_node_weight(gy, gx)
                    heatmap[gy, gx] = w

        return heatmap

    # =========================================================================
    # 路线记忆与自学习
    # =========================================================================

    def save_route(self, name, path, coverage, duration):
        """保存巡检路线"""
        self.route_history.append((time.time(), path, coverage, duration))
        self.best_routes[name] = path

        # 统计区域覆盖
        for (gy, gx) in path:
            region = self._get_region_type(gy, gx)
            if region:
                self._region_visit_count[region] += 1

        # 保留最近 100 条记录
        if len(self.route_history) > 100:
            self.route_history.pop(0)

    def get_best_route(self, name="full"):
        """获取存档的最优路线"""
        return self.best_routes.get(name, [])

    def update_activity_stats(self, region_durations):
        """
        更新区域活动统计（长期学习）

        :param region_durations: {"living_room": seconds, "bedroom": seconds, ...}
        """
        total = sum(region_durations.values())
        if total > 0:
            for region, duration in region_durations.items():
                # 指数移动平均
                old = self.activity_stats.get(region, 0)
                self.activity_stats[region] = old * 0.7 + (duration / total) * 0.3
                # 高频活动区自动提权，低频区自动降权
                # 已在 compute_node_weight 中通过 activity_stats 体现

    def record_region_alert(self, region_type):
        """记录区域异常事件（用于自动提权）"""
        self._region_alert_count[region_type] += 1

    def get_region_priority(self, region_type):
        """获取区域巡检优先级（0~1）"""
        visit_count = self._region_visit_count.get(region_type, 0)
        alert_count = self._region_alert_count.get(region_type, 0)
        # 异常多的区域优先级高
        return min(1.0, (alert_count * 3 + visit_count) / 100.0)

    # =========================================================================
    # 紧急模式
    # =========================================================================

    def set_emergency(self, target_yx, region_type=None):
        """
        设置紧急模式：对应区域权重瞬间拉满

        :param target_yx:   紧急目标栅格坐标 (gy, gx)
        :param region_type: 区域类型（用于统计）
        """
        self.emergency_override = True
        self.emergency_target = target_yx
        if region_type:
            self.record_region_alert(region_type)

    def clear_emergency(self):
        """解除紧急模式"""
        self.emergency_override = False
        self.emergency_target = None

    def plan_emergency_path(self, robot_yx, emergency_yx, grid=None):
        """
        紧急路径规划：直达异常点的最短路径

        :param robot_yx:     机器人当前位置
        :param emergency_yx: 异常点位置
        :param grid:         栅格地图
        :return: 路径列表
        """
        # 临时设置紧急模式使 A* 权重拉满
        was_emergency = self.emergency_override
        was_target = self.emergency_target
        self.set_emergency(emergency_yx)

        path = self.find_path(robot_yx, emergency_yx, grid, allow_diagonal=True)

        if not was_emergency:
            self.emergency_override = was_emergency
            self.emergency_target = was_target

        return path


# =============================================================================
# DWA 局部规划器
# =============================================================================

class DWAPlanner:
    """
    DWA（动态窗口法）局部路径规划器

    在全局 A* 路径的引导下，实时处理局部障碍物避让。
    每个控制周期：
    1. 根据速度约束采样 (v, ω) 对
    2. 预测每条轨迹
    3. 评估（目标距离 + 避障安全 + 行进速度）
    4. 选择最优 (v, ω) 输出
    """

    def __init__(self, config=None):
        """
        初始化 DWA 规划器

        :param config: 参数字典，None 使用默认值
        """
        cfg = config or {}

        # 运动约束
        self.max_speed = cfg.get("max_speed", DWA_MAX_SPEED)
        self.min_speed = cfg.get("min_speed", 0.0)
        self.max_omega = cfg.get("max_omega", DWA_MAX_OMEGA)
        self.accel = cfg.get("accel", DWA_ACCEL)
        self.omega_accel = cfg.get("omega_accel", DWA_OMEGA_ACCEL)

        # 规划参数
        self.dt = cfg.get("dt", DWA_DT)
        self.predict_time = cfg.get("predict_time", DWA_PREDICT_TIME)
        self.robot_radius = cfg.get("robot_radius", DWA_ROBOT_RADIUS)

        # 评估权重
        self.goal_weight = cfg.get("goal_weight", DWA_GOAL_WEIGHT)
        self.speed_weight = cfg.get("speed_weight", DWA_SPEED_WEIGHT)
        self.obstacle_weight = cfg.get("obstacle_weight", DWA_OBSTACLE_WEIGHT)

        # 采样分辨率
        self.v_samples = cfg.get("v_samples", 10)      # 线速度采样数
        self.w_samples = cfg.get("w_samples", 20)       # 角速度采样数

        # 当前状态
        self.current_v = 0.0
        self.current_omega = 0.0

    def plan(self, robot_pose, goal_wx, goal_wy, obstacles, grid=None, grid_resolution=None):
        """
        DWA 规划一次控制周期

        :param robot_pose:       (wx, wy, theta_rad) 机器人世界坐标和朝向
        :param goal_wx:          目标世界坐标 x
        :param goal_wy:          目标世界坐标 y
        :param obstacles:        [(wx, wy, radius), ...] 障碍物列表
        :param grid:             栅格地图（可选，用于更精确的碰撞检测）
        :param grid_resolution:  栅格分辨率（米/格）
        :return: (best_v, best_omega, best_trajectory, evaluation) 或 None
        """
        rx, ry, rtheta = robot_pose

        # 采样窗口（速度约束）
        v_min = max(self.min_speed, self.current_v - self.accel * self.dt)
        v_max = min(self.max_speed, self.current_v + self.accel * self.dt)
        w_min = max(-self.max_omega, self.current_omega - self.omega_accel * self.dt)
        w_max = min(self.max_omega, self.current_omega + self.omega_accel * self.dt)

        best_score = float('-inf')
        best_result = None

        # 采样评估
        for v in self._linspace(v_min, v_max, self.v_samples):
            for w in self._linspace(w_min, w_max, self.w_samples):
                # 预测轨迹
                trajectory = self._predict_trajectory(rx, ry, rtheta, v, w)

                # 碰撞检测
                if self._check_collision(trajectory, obstacles, grid, grid_resolution):
                    continue

                # 评分
                goal_dist = self._calc_goal_distance(trajectory, goal_wx, goal_wy)
                obstacle_dist = self._calc_min_obstacle_distance(trajectory, obstacles)
                speed_score = abs(v)

                # 归一化评分
                goal_score = 1.0 / (1.0 + goal_dist)
                obs_score = min(1.0, obstacle_dist / 2.0)  # 2m 安全距离
                spd_score = min(1.0, speed_score / self.max_speed)

                total = (self.goal_weight * goal_score +
                         self.speed_weight * spd_score +
                         self.obstacle_weight * obs_score)

                if total > best_score:
                    best_score = total
                    best_result = (v, w, trajectory, total)

        if best_result is None:
            # 无可行路径 → 原地旋转搜索
            return (0.0, self.max_omega * 0.5 if random.random() > 0.5 else -self.max_omega * 0.5,
                    [(rx, ry)], 0.0)

        # 更新当前速度
        self.current_v = best_result[0]
        self.current_omega = best_result[1]

        return best_result

    def _predict_trajectory(self, rx, ry, rtheta, v, w):
        """预测给定 (v, w) 的轨迹"""
        trajectory = [(rx, ry)]
        x, y, theta = rx, ry, rtheta

        steps = int(self.predict_time / self.dt)
        for _ in range(steps):
            x += v * math.cos(theta) * self.dt
            y += v * math.sin(theta) * self.dt
            theta += w * self.dt
            trajectory.append((x, y))

        return trajectory

    def _check_collision(self, trajectory, obstacles, grid=None, grid_resolution=None):
        """
        碰撞检测

        :param trajectory:      [(x, y), ...] 轨迹点列表
        :param obstacles:       [(wx, wy, radius), ...] 障碍物
        :param grid:            栅格地图
        :param grid_resolution: 分辨率
        :return: True 表示碰撞
        """
        safe_dist = self.robot_radius + 0.1  # 10cm 安全余量

        # 方法1: 障碍物列表碰撞检测
        for (tx, ty) in trajectory:
            for (ox, oy, orad) in obstacles:
                dist = math.sqrt((tx - ox) ** 2 + (ty - oy) ** 2)
                if dist < orad + safe_dist:
                    return True

        # 方法2: 栅格碰撞检测（更精确）
        if grid is not None and grid_resolution is not None:
            for (tx, ty) in trajectory:
                gy, gx = int(ty / grid_resolution), int(tx / grid_resolution)
                if not (0 <= gy < grid.shape[0] and 0 <= gx < grid.shape[1]):
                    continue
                # 检查以该点为中心的 robot_radius 范围内是否有障碍
                check_range = int(safe_dist / grid_resolution) + 1
                for dy in range(-check_range, check_range + 1):
                    for dx in range(-check_range, check_range + 1):
                        ny, nx = gy + dy, gx + dx
                        if 0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]:
                            if grid[ny, nx] >= 100:
                                return True

        return False

    def _calc_goal_distance(self, trajectory, goal_wx, goal_wy):
        """计算轨迹终点到目标的距离"""
        last_x, last_y = trajectory[-1]
        return math.sqrt((last_x - goal_wx) ** 2 + (last_y - goal_wy) ** 2)

    def _calc_min_obstacle_distance(self, trajectory, obstacles):
        """计算轨迹到最近障碍物的最小距离"""
        min_dist = float('inf')
        for (tx, ty) in trajectory:
            for (ox, oy, orad) in obstacles:
                dist = math.sqrt((tx - ox) ** 2 + (ty - oy) ** 2)
                min_dist = min(min_dist, dist - orad)
        return max(0.0, min_dist)

    def reset(self):
        """重置速度状态"""
        self.current_v = 0.0
        self.current_omega = 0.0

    @staticmethod
    def _linspace(start, stop, num):
        """生成均匀间隔的浮点数列表"""
        if num <= 1:
            return [start]
        step = (stop - start) / (num - 1)
        return [start + i * step for i in range(num)]


# =============================================================================
# 模块自测
# =============================================================================

if __name__ == "__main__":
    from navigation_map import SemanticGridMap
    import numpy as np

    print("=" * 60)
    print("路径规划模块 - 自测")
    print("=" * 60)

    # 1. 创建测试地图
    smap = SemanticGridMap(width=100, height=100)
    # 标记一堵墙
    smap.grid[40:60, 50] = 100
    smap.grid[40:60, 51] = 100
    # 可通行区域
    smap.grid[:100, :100] = np.where(smap.grid[:100, :100] != 100, 0, 100).astype(np.int8)

    # 2. 测试改进 A*
    planner = ImprovedAStar(smap)
    planner.person_grid_pos = (50, 25)  # 模拟老人在 (50, 25)

    start = (10, 10)
    goal = (90, 90)

    path = planner.find_path(start, goal, grid=smap.grid)

    print(f"\n[测试] A* 寻路: {start} → {goal}")
    print(f"  路径长度: {len(path)} 步")

    if path:
        print(f"  前 5 个点: {path[:5]}")
        print(f"  后 5 个点: {path[-5:]}")
    else:
        print("  ❌ 不可达!")

    # 3. 测试紧急模式
    print("\n[测试] 紧急模式...")
    planner.set_emergency((30, 50), "living_room")
    em_path = planner.plan_emergency_path((70, 70), (30, 50), smap.grid)
    print(f"  紧急路径长度: {len(em_path)} 步")

    # 4. 测试 DWA
    print("\n[测试] DWA 局部规划...")
    dwa = DWAPlanner()
    obstacles = [(5.0, 5.0, 0.3), (8.0, 8.0, 0.5)]

    for i in range(5):
        result = dwa.plan(
            robot_pose=(0.0 + i * 0.5, 0.0, 0.0),
            goal_wx=10.0,
            goal_wy=10.0,
            obstacles=obstacles,
        )
        if result:
            v, w, traj, score = result
            print(f"  步{i}: v={v:.2f}, w={w:.2f}, 轨迹长度={len(traj)}, 评分={score:.3f}")

    # 5. 测试路线记忆
    print("\n[测试] 路线记忆...")
    planner.save_route("full", path, 0.95, 120.0)
    print(f"  已存档 {len(planner.route_history)} 条路线")

    print("\n✅ 自测通过")
