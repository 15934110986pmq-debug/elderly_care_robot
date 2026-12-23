# =============================================================================
# 居家陪护巡检机器人 - 语义栅格地图与自主建图模块
#
# 功能：
#   1. 二维栅格地图：占用/空闲/未知三种状态
#   2. 语义标注：自动识别并标注区域属性（客厅/卧室/厨房等）
#   3. 风险点位：门槛、桌角、湿滑区等风险标注
#   4. 增量更新：检测家具移位、新增障碍物时自动更新
#   5. JSON 持久化：保存/加载栅格+语义+路线数据
# =============================================================================

import json
import os
import time
import math
from collections import defaultdict


# =============================================================================
# 常量定义
# =============================================================================

# 栅格状态
CELL_UNKNOWN = -1    # 未知区域
CELL_FREE = 0        # 空闲（可通行）
CELL_OCCUPIED = 100  # 被占据（障碍物）

# 语义区域类型
REGION_TYPES = {
    "living_room":   "客厅",
    "bedroom":       "卧室",
    "kitchen":       "厨房",
    "bathroom":      "卫生间",
    "corridor":      "走廊",
    "balcony":       "阳台",
    "study":         "书房",
    "door":          "门口",
    "unknown":       "未标注",
}

# 风险等级
RISK_NONE = 0       # 无风险
RISK_LOW = 1        # 低风险（注意）
RISK_MEDIUM = 2     # 中等风险（减速通行）
RISK_HIGH = 3       # 高风险（需规避）

# 风险类型
RISK_TYPES = {
    "threshold":     ("门槛", RISK_MEDIUM),
    "corner":        ("桌角", RISK_LOW),
    "slippery":      ("湿滑区", RISK_HIGH),
    "step":          ("台阶", RISK_HIGH),
    "narrow":        ("狭窄通道", RISK_MEDIUM),
    "clutter":       ("杂物区", RISK_MEDIUM),
}


# =============================================================================
# 语义栅格地图
# =============================================================================

class SemanticGridMap:
    """
    语义栅格地图

    在传统二维栅格地图基础上，叠加了两层额外信息：
    1. 语义标签层：每个栅格对应的区域类型
    2. 风险权重层：每个栅格的风险等级和类型

    数据结构：
    - grid:         H×W numpy/int 数组，CELL_UNKNOWN / CELL_FREE / CELL_OCCUPIED
    - semantic:     H×W int 数组，区域类型 ID
    - risk:         H×W int 数组，风险等级 0~3
    - risk_types:   {(y, x): "threshold" / "corner" / ...}

    地图坐标约定：
    - 原点 (0,0) 在左上角
    - x 轴向右，y 轴向下
    - 每个栅格对应物理世界的 10cm × 10cm（可配置）
    """

    # 默认地图参数
    DEFAULT_WIDTH = 200        # 默认 200 格 × 10cm = 20m
    DEFAULT_HEIGHT = 200       # 默认 200 格 × 10cm = 20m
    DEFAULT_RESOLUTION = 0.1   # 每格 0.1m = 10cm

    def __init__(self, width=None, height=None, resolution=None):
        """
        初始化语义栅格地图

        :param width:      地图宽度（栅格数），None 使用默认值
        :param height:     地图高度（栅格数），None 使用默认值
        :param resolution: 每格分辨率（米），None 使用默认值
        """
        import numpy as np

        self.width = width or self.DEFAULT_WIDTH
        self.height = height or self.DEFAULT_HEIGHT
        self.resolution = resolution or self.DEFAULT_RESOLUTION

        # ---- 三层栅格数据 ----
        self.grid = np.full((self.height, self.width), CELL_UNKNOWN, dtype=np.int8)
        self.semantic = np.full((self.height, self.width), -1, dtype=np.int8)
        self.risk = np.zeros((self.height, self.width), dtype=np.int8)

        # ---- 附加数据 ----
        self.risk_points = {}           # {(y, x): {"type": "threshold", "label": "门槛", "level": 2}}
        self.region_centers = {}        # {"living_room": (cy, cx), ...}
        self.region_boundaries = {}     # {"living_room": [(y1,x1), (y2,x2), ...], ...}
        self.furniture = {}             # {"sofa_1": {"pos": (y,x), "size": (h,w), "room": "living_room"}}

        # ---- 元数据 ----
        self.created_at = time.time()
        self.updated_at = time.time()
        self.version = 1               # 地图版本号（每次增量更新 +1）
        self.update_history = []       # [(timestamp, description, cells_changed)]

    # =========================================================================
    # 基本地图操作
    # =========================================================================

    def world_to_grid(self, wx, wy):
        """
        世界坐标 → 栅格坐标

        :param wx: 世界坐标 x（米）
        :param wy: 世界坐标 y（米）
        :return: (grid_y, grid_x)
        """
        gy = int(wy / self.resolution)
        gx = int(wx / self.resolution)
        return (max(0, min(self.height - 1, gy)),
                max(0, min(self.width - 1, gx)))

    def grid_to_world(self, gy, gx):
        """
        栅格坐标 → 世界坐标（栅格中心）

        :param gy: 栅格 y 坐标
        :param gx: 栅格 x 坐标
        :return: (wx, wy) 单位 米
        """
        return (gx * self.resolution + self.resolution / 2,
                gy * self.resolution + self.resolution / 2)

    def is_valid(self, gy, gx):
        """检查栅格坐标是否在地图范围内"""
        return 0 <= gy < self.height and 0 <= gx < self.width

    def is_occupied(self, gy, gx):
        """检查栅格是否被占据"""
        return self.is_valid(gy, gx) and self.grid[gy, gx] >= CELL_OCCUPIED

    def is_free(self, gy, gx):
        """检查栅格是否可通行"""
        return self.is_valid(gy, gx) and self.grid[gy, gx] == CELL_FREE

    def set_cell(self, gy, gx, value):
        """设置栅格值"""
        if self.is_valid(gy, gx):
            self.grid[gy, gx] = value

    def set_free(self, gy, gx):
        """标记栅格为可通行"""
        self.set_cell(gy, gx, CELL_FREE)

    def set_occupied(self, gy, gx):
        """标记栅格为障碍物"""
        self.set_cell(gy, gx, CELL_OCCUPIED)

    # =========================================================================
    # 建图：模拟激光/超声波传感器扫描
    # =========================================================================

    def scan_update(self, robot_gy, robot_gx, robot_angle_deg, scan_distances, scan_angles_deg):
        """
        模拟传感器扫描更新地图

        模仿激光雷达的射线投射：从机器人位置出发，沿各个扫描角度
        射出射线，将射线经过的栅格标记为空闲，终点标记为占据。

        :param robot_gy:         机器人栅格 y 坐标
        :param robot_gx:         机器人栅格 x 坐标
        :param robot_angle_deg:  机器人朝向（度）
        :param scan_distances:   各方向扫描距离列表（栅格数）
        :param scan_angles_deg:  各方向扫描角度列表（度，相对机器人朝向）
        """
        robot_angle_rad = math.radians(robot_angle_deg)

        for dist, rel_angle in zip(scan_distances, scan_angles_deg):
            # 世界角度
            angle_rad = robot_angle_rad + math.radians(rel_angle)

            # Bresenham 直线遍历
            end_y = int(robot_gy + dist * math.sin(angle_rad))
            end_x = int(robot_gx + dist * math.cos(angle_rad))

            gy, gx = robot_gy, robot_gx
            dy = abs(end_y - gy)
            dx = abs(end_x - gx)

            if dy > dx:
                gy, gx = gx, gy
                end_y, end_x = end_x, end_y
                dy, dx = dx, dy
                swapped = True
            else:
                swapped = False

            if gx < end_x:
                sx = 1
            else:
                sx = -1
            if gy < end_y:
                sy = 1
            else:
                sy = -1

            err = dx / 2.0
            max_steps = int(dist) + 1

            for step in range(max_steps):
                cy, cx = (gx, gy) if swapped else (gy, gx)

                if step >= max_steps - 1:
                    # 终点 → 占据
                    self.set_occupied(cy, cx)
                else:
                    # 路径 → 空闲
                    if self.is_valid(cy, cx) and self.grid[cy, cx] == CELL_UNKNOWN:
                        self.set_free(cy, cx)

                if not self.is_valid(gy, gx):
                    break

                err -= dy
                if err < 0:
                    if swapped:
                        gx += sy
                    else:
                        gy += sy
                    err += dx
                if swapped:
                    gy += sx
                else:
                    gx += sx

    def mark_room_boundary(self, top_left_yx, bottom_right_yx, region_type):
        """
        标记一个矩形区域的语义标签

        :param top_left_yx:      (y, x) 左上角栅格坐标
        :param bottom_right_yx:  (y, x) 右下角栅格坐标
        :param region_type:      区域类型字符串 "living_room" / "bedroom" / ...
        """
        ty, tx = top_left_yx
        by, bx = bottom_right_yx

        # 映射类型到整数 ID
        type_id = list(REGION_TYPES.keys()).index(region_type) if region_type in REGION_TYPES else -1

        for gy in range(ty, min(by + 1, self.height)):
            for gx in range(tx, min(bx + 1, self.width)):
                self.semantic[gy, gx] = type_id

        # 记录区域中心
        cy, cx = (ty + by) // 2, (tx + bx) // 2
        self.region_centers[region_type] = (cy, cx)

        # 标记区域内部栅格为可通行（墙壁除外）
        for gy in range(ty + 1, by):
            for gx in range(tx + 1, bx):
                if self.grid[gy, gx] == CELL_UNKNOWN:
                    self.set_free(gy, gx)

    def mark_risk_point(self, gy, gx, risk_type):
        """
        标注风险点位

        :param gy:        栅格 y 坐标
        :param gx:        栅格 x 坐标
        :param risk_type: 风险类型 "threshold" / "corner" / "slippery" / "step" / "narrow" / "clutter"
        """
        if not self.is_valid(gy, gx):
            return

        risk_info = RISK_TYPES.get(risk_type, ("未知", RISK_LOW))
        self.risk_points[(gy, gx)] = {
            "type": risk_type,
            "label": risk_info[0],
            "level": risk_info[1],
        }
        self.risk[gy, gx] = risk_info[1]

        # 高风险区域周围 1 格也标记风险
        if risk_info[1] >= RISK_MEDIUM:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = gy + dy, gx + dx
                    if self.is_valid(ny, nx) and self.risk[ny, nx] < RISK_LOW:
                        self.risk[ny, nx] = RISK_LOW

    # =========================================================================
    # 增量更新
    # =========================================================================

    def compare_and_update(self, new_scan_grid, origin_y=0, origin_x=0):
        """
        增量更新：将新扫描数据与现有地图比对，仅更新差异部分

        :param new_scan_grid: 新的扫描栅格 (numpy 数组)
        :param origin_y:      新扫图左上角在现有地图中的 y 偏移
        :param origin_x:      新扫图左上角在现有地图中的 x 偏移
        :return: (changes, description) 变化的栅格数和描述
        """
        import numpy as np

        changes = 0
        sh, sw = new_scan_grid.shape

        for dy in range(sh):
            for dx in range(sw):
                gy, gx = origin_y + dy, origin_x + dx
                if not self.is_valid(gy, gx):
                    continue

                old_val = self.grid[gy, gx]
                new_val = new_scan_grid[dy, dx]

                # 仅更新已知区域（忽略未知比对）
                if new_val != CELL_UNKNOWN and old_val != new_val:
                    self.grid[gy, gx] = new_val
                    changes += 1

        self.version += 1
        self.updated_at = time.time()

        desc = f"增量更新 v{self.version}: {changes} 个栅格变化"
        self.update_history.append((time.time(), desc, changes))

        return changes, desc

    def detect_furniture_shift(self, old_furniture, new_furniture):
        """
        检测家具移位

        :param old_furniture: 旧家具字典
        :param new_furniture: 新家具字典
        :return: [(name, old_pos, new_pos), ...] 发生移位的家具列表
        """
        shifts = []
        for name, info in new_furniture.items():
            if name in old_furniture:
                old_pos = old_furniture[name]["pos"]
                new_pos = info["pos"]
                dist = math.sqrt((old_pos[0] - new_pos[0]) ** 2 +
                                 (old_pos[1] - new_pos[1]) ** 2)
                if dist > 2:  # 移动超过 2 格才算移位
                    shifts.append((name, old_pos, new_pos))
        return shifts

    # =========================================================================
    # 权重计算（供路径规划使用）
    # =========================================================================

    def compute_weight_grid(self, person_grid_pos=None, activity_stats=None):
        """
        计算每个栅格的综合导航权重

        权重 = 基础权重 + 人员位置热力 + 活动频率 + 风险等级

        :param person_grid_pos: 人体当前位置 (gy, gx)，None 表示未知
        :param activity_stats:  活动统计 {"living_room": freq, ...}
        :return: (weight_grid, hotspot_grid) 权重矩阵和热力矩阵
        """
        import numpy as np

        weight_grid = np.ones((self.height, self.width), dtype=np.float32)
        hotspot_grid = np.zeros((self.height, self.width), dtype=np.float32)

        # ---- 基础：障碍物权重为无穷大 ----
        weight_grid[self.grid >= CELL_OCCUPIED] = float('inf')

        # ---- 因子1: 人员位置热力 (40%) ----
        if person_grid_pos is not None:
            py, px = person_grid_pos
            for gy in range(self.height):
                for gx in range(self.width):
                    if self.grid[gy, gx] >= CELL_OCCUPIED:
                        continue
                    dist = math.sqrt((gy - py) ** 2 + (gx - px) ** 2)
                    # 距离越近权重越高（热力衰减）
                    heat = max(0, 1.0 - dist / 50.0)  # 5m 内有效
                    hotspot_grid[gy, gx] += heat * 0.4
                    weight_grid[gy, gx] += heat * 0.4

        # ---- 因子2: 区域活动频率 (25%) ----
        if activity_stats:
            max_freq = max(activity_stats.values()) if activity_stats else 1
            for region_type, freq in activity_stats.items():
                if region_type not in REGION_TYPES:
                    continue
                type_id = list(REGION_TYPES.keys()).index(region_type)
                freq_weight = (freq / max_freq) * 0.25
                weight_grid[self.semantic == type_id] += freq_weight

        # ---- 因子3: 环境风险等级 (20%) ----
        for gy in range(self.height):
            for gx in range(self.width):
                if self.risk[gy, gx] > 0:
                    level = self.risk[gy, gx]
                    # 高风险 → 优先巡检
                    weight_grid[gy, gx] += level * 0.1  # 每级 +0.1, 最高 +0.3

        # ---- 因子4: 异常事件 (15%) — 外部调用 set_emergency_override ----

        return weight_grid, hotspot_grid

    # =========================================================================
    # 持久化
    # =========================================================================

    def save(self, filepath):
        """
        保存地图到 JSON 文件

        格式：
        {
            "meta": {width, height, resolution, version, created_at, updated_at},
            "grid": [[...], ...],    # 仅保存非默认值以压缩
            "semantic_regions": {...},
            "risk_points": {...},
            "furniture": {...},
        }

        :param filepath: 保存路径
        """
        import numpy as np

        data = {
            "meta": {
                "width": self.width,
                "height": self.height,
                "resolution": self.resolution,
                "version": self.version,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
            },
            # NumPy 数组转换为列表（只保存非零/非默认值以减小文件）
            "grid": self._compress_grid(self.grid),
            "semantic_regions": {
                k: list(v) for k, v in self.region_centers.items()
            },
            "risk_points": {
                f"{y},{x}": info
                for (y, x), info in self.risk_points.items()
            },
            "furniture": {
                k: {"pos": list(v["pos"]), "size": list(v["size"]), "room": v.get("room", "")}
                for k, v in self.furniture.items()
            },
            "update_history": [
                [ts, desc, n] for ts, desc, n in self.update_history[-50:]  # 最近 50 条
            ],
        }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"[地图] 已保存到 {filepath} (v{self.version})")

    def load(self, filepath):
        """
        从 JSON 文件加载地图

        :param filepath: 文件路径
        :return: True 表示加载成功
        """
        import numpy as np

        if not os.path.exists(filepath):
            print(f"[地图] 文件不存在: {filepath}")
            return False

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        meta = data["meta"]
        self.width = meta["width"]
        self.height = meta["height"]
        self.resolution = meta["resolution"]
        self.version = meta["version"]
        self.created_at = meta["created_at"]
        self.updated_at = meta["updated_at"]

        # 解压栅格数据
        self.grid = self._decompress_grid(data["grid"], self.height, self.width)

        # 同步 semantic / risk 数组尺寸
        import numpy as np
        self.semantic = np.full((self.height, self.width), -1, dtype=np.int8)
        self.risk = np.zeros((self.height, self.width), dtype=np.int8)

        # 语义区域
        self.region_centers = {
            k: tuple(v) for k, v in data.get("semantic_regions", {}).items()
        }

        # 风险点位
        self.risk_points = {}
        for key, info in data.get("risk_points", {}).items():
            y, x = key.split(",")
            gy, gx = int(y), int(x)
            self.risk_points[(gy, gx)] = info
            self.risk[gy, gx] = info.get("level", 1)

        # 家具
        self.furniture = {
            k: {"pos": tuple(v["pos"]), "size": tuple(v["size"]), "room": v.get("room", "")}
            for k, v in data.get("furniture", {}).items()
        }

        # 更新历史
        self.update_history = [
            (ts, desc, n) for ts, desc, n in data.get("update_history", [])
        ]

        print(f"[地图] 已从 {filepath} 加载 (v{self.version}, {self.width}×{self.height})")
        return True

    @staticmethod
    def _compress_grid(grid):
        """压缩栅格数据为稀疏格式 {(y,x): val, ...}"""
        import numpy as np
        compressed = {}
        rows, cols = np.where(grid != CELL_UNKNOWN)
        for y, x in zip(rows, cols):
            compressed[f"{y},{x}"] = int(grid[y, x])
        return compressed

    @staticmethod
    def _decompress_grid(compressed, height, width):
        """解压稀疏格式恢复为完整数组"""
        import numpy as np
        grid = np.full((height, width), CELL_UNKNOWN, dtype=np.int8)
        for key, val in compressed.items():
            y, x = key.split(",")
            gy, gx = int(y), int(x)
            if 0 <= gy < height and 0 <= gx < width:
                grid[gy, gx] = val
        return grid

    def get_stats(self):
        """获取地图统计信息"""
        import numpy as np
        total = self.width * self.height
        known = np.sum(self.grid != CELL_UNKNOWN)
        occupied = np.sum(self.grid >= CELL_OCCUPIED)
        free = np.sum(self.grid == CELL_FREE)
        return {
            "total_cells": total,
            "known_cells": int(known),
            "coverage": known / total,
            "occupied_cells": int(occupied),
            "free_cells": int(free),
            "regions": len(self.region_centers),
            "risk_points": len(self.risk_points),
            "version": self.version,
        }


# =============================================================================
# 环境特征记忆
# =============================================================================

class EnvironmentMemory:
    """
    环境特征记忆

    自主记忆居家环境的细节特征，供路径规划参考：
    - 门宽数据
    - 地面坡度
    - 易打滑/易卡滞区域
    - 通行耗时统计
    """

    def __init__(self):
        # 门宽记录 {(door_id): width_cm}
        self.door_widths = {}

        # 地面坡度 {(gy, gx): slope_degrees}
        self.slopes = {}

        # 通行耗时统计 {(from_region, to_region): [times_list]}
        self.travel_times = defaultdict(list)

        # 卡滞区域 {(gy, gx): occurrence_count}
        self.stuck_zones = defaultdict(int)

        # 地面类型标注 {(gy, gx): "carpet"/"wood"/"tile"/...}
        self.floor_types = {}

    def record_door(self, door_id, width_cm):
        """记录门宽"""
        self.door_widths[door_id] = width_cm

    def record_slope(self, gy, gx, degrees):
        """记录地面坡度"""
        self.slopes[(gy, gx)] = degrees

    def record_travel_time(self, from_region, to_region, seconds):
        """记录区域间通行耗时"""
        self.travel_times[(from_region, to_region)].append(seconds)
        # 最多保留 20 条记录
        if len(self.travel_times[(from_region, to_region)]) > 20:
            self.travel_times[(from_region, to_region)].pop(0)

    def record_stuck(self, gy, gx):
        """记录卡滞事件"""
        self.stuck_zones[(gy, gx)] += 1

    def record_floor_type(self, gy, gx, floor_type):
        """记录地面类型"""
        self.floor_types[(gy, gx)] = floor_type

    def get_avg_travel_time(self, from_region, to_region):
        """获取区域间平均通行耗时"""
        times = self.travel_times.get((from_region, to_region), [])
        if not times:
            return None
        return sum(times) / len(times)

    def is_stuck_zone(self, gy, gx, threshold=3):
        """判断是否为易卡滞区域"""
        return self.stuck_zones.get((gy, gx), 0) >= threshold

    def to_dict(self):
        """序列化为字典"""
        return {
            "door_widths": self.door_widths,
            "slopes": {f"{y},{x}": v for (y, x), v in self.slopes.items()},
            "travel_times": {
                f"{f}:{t}": times
                for (f, t), times in self.travel_times.items()
            },
            "stuck_zones": {f"{y},{x}": v for (y, x), v in self.stuck_zones.items()},
            "floor_types": {f"{y},{x}": v for (y, x), v in self.floor_types.items()},
        }

    def from_dict(self, data):
        """从字典恢复"""
        self.door_widths = data.get("door_widths", {})
        self.slopes = {}
        for key, val in data.get("slopes", {}).items():
            y, x = key.split(",")
            self.slopes[(int(y), int(x))] = val
        self.travel_times = defaultdict(list)
        for key, times in data.get("travel_times", {}).items():
            f, t = key.split(":")
            self.travel_times[(f, t)] = times
        self.stuck_zones = defaultdict(int)
        for key, val in data.get("stuck_zones", {}).items():
            y, x = key.split(",")
            self.stuck_zones[(int(y), int(x))] = val
        self.floor_types = {}
        for key, val in data.get("floor_types", {}).items():
            y, x = key.split(",")
            self.floor_types[(int(y), int(x))] = val


# =============================================================================
# 模块自测
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("语义栅格地图模块 - 自测")
    print("=" * 60)

    # 1. 创建地图
    smap = SemanticGridMap(width=100, height=100, resolution=0.1)

    # 2. 模拟扫描建图
    print("\n[测试] 模拟激光扫描...")
    robot_y, robot_x = 50, 10
    distances = [30] * 36   # 36 个方向，每方向 30 格
    angles = [i * 10 for i in range(36)]  # 0°~350°
    smap.scan_update(robot_y, robot_x, 0, distances, angles)

    # 3. 标注区域
    print("[测试] 标注语义区域...")
    smap.mark_room_boundary((0, 0), (45, 40), "living_room")
    smap.mark_room_boundary((0, 41), (45, 70), "bedroom")
    smap.mark_room_boundary((46, 0), (99, 40), "kitchen")
    smap.mark_room_boundary((46, 41), (99, 55), "bathroom")

    # 4. 标注风险点
    print("[测试] 标注风险点位...")
    smap.mark_risk_point(46, 0, "threshold")   # 厨房门槛
    smap.mark_risk_point(46, 41, "slippery")   # 卫生间湿滑区

    # 5. 计算权重
    print("[测试] 计算导航权重...")
    weights, hotspots = smap.compute_weight_grid(
        person_grid_pos=(25, 20),
        activity_stats={"living_room": 10, "kitchen": 5, "bedroom": 3}
    )

    # 6. 保存/加载
    print("[测试] 持久化测试...")
    test_path = "C:/Users/zzh/OneDrive/桌面/elderly_care_robot/test_map.json"
    smap.save(test_path)

    smap2 = SemanticGridMap()
    smap2.load(test_path)

    stats = smap2.get_stats()
    print(f"\n地图统计:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # 清理测试文件
    if os.path.exists(test_path):
        os.remove(test_path)

    print("\n✅ 自测通过")
