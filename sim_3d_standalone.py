#!/usr/bin/env python3
# =============================================================================
# 居家陪护巡检机器人 - 全功能 3D 独立演示 (Ursina/Panda3D)
#
# 可在 Windows/Mac/Linux 上运行，无需 ROS2/Gazebo
# 完整展示：机器人3D模型 + 居家环境 + 巡检/跟随/紧急逻辑
#
# 安装: pip install ursina numpy
# 运行: python sim_3d_standalone.py
#
# 操作: 鼠标左键拖拽旋转 | 滚轮缩放 | 右键平移 | 空格暂停 | ESC退出
# =============================================================================

import sys, os, math, time
import numpy as np
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from ursina import *
except ImportError:
    print("Please install: pip install ursina")
    sys.exit(1)

from navigation_map import SemanticGridMap, CELL_OCCUPIED, CELL_FREE, REGION_TYPES
from path_planner import ImprovedAStar
from patrol_controller import PatrolMode

# =============================================================================
# Procedural cylinder mesh (Ursina lacks a built-in cylinder model)
# =============================================================================
def _make_cylinder_mesh(radius=0.5, height=1.0, segments=24):
    verts = [Vec3(0, height/2, 0), Vec3(0, -height/2, 0)]
    for i in range(segments):
        a = 2 * math.pi * i / segments
        verts.append(Vec3(radius * math.cos(a), height/2, radius * math.sin(a)))
    for i in range(segments):
        a = 2 * math.pi * i / segments
        verts.append(Vec3(radius * math.cos(a), -height/2, radius * math.sin(a)))
    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        ti, bi = 2 + i, 2 + segments + i
        tj, bj = 2 + j, 2 + segments + j
        tris.extend([(0, ti, tj), (1, bj, bi), (ti, bi, tj), (tj, bi, bj)])
    return Mesh(vertices=verts, triangles=tris, mode='triangle')

cylinder_mesh = None  # created lazily after Ursina() init

# =============================================================================
# Constants
# =============================================================================
MAP_W, MAP_H = 120, 100        # grid cells
CELL_SIZE = 0.1                 # 10cm per cell -> 12m x 10m world
WORLD_W = MAP_W * CELL_SIZE     # 12m
WORLD_H = MAP_H * CELL_SIZE     # 10m

# Colors
C_WHITE  = color.rgb(255, 255, 255)
C_BLACK  = color.rgb(30, 30, 30)
C_GRAY   = color.rgb(160, 160, 160)
C_DARK   = color.rgb(60, 60, 80)
C_RED    = color.rgb(220, 50, 50)
C_BLUE   = color.rgb(50, 140, 240)
C_ORANGE = color.rgb(255, 140, 0)
C_GREEN  = color.rgb(50, 220, 50)
C_YELLOW = color.rgb(240, 210, 50)
C_BROWN  = color.rgb(120, 90, 60)
C_WALL   = color.rgb(220, 215, 205)
C_FLOOR  = color.rgb(210, 200, 180)
C_CREAM  = color.rgb(245, 240, 230)
C_DARK_WOOD = color.rgb(90, 60, 30)
C_LIGHT_WOOD = color.rgb(180, 150, 120)
C_WHITE_BODY = color.rgb(240, 240, 245)


def g2w(gx, gy):
    """Grid (gx, gy) -> world (x, z) in meters, centered at origin"""
    wx = (gx - MAP_W / 2) * CELL_SIZE
    wz = (gy - MAP_H / 2) * CELL_SIZE
    return wx, wz


# =============================================================================
# 3D Home Builder - constructs the apartment from semantic grid map
# =============================================================================
class HomeBuilder:
    """Build the 3D apartment environment matching the SDF world spec"""

    def __init__(self, smap: SemanticGridMap):
        self.smap = smap
        self.container = Entity(name="home")

    def build(self):
        self._build_floor()
        self._build_walls()
        self._build_furniture()
        self._build_room_floors()
        self._build_risk_markers()
        return self.container

    def _build_floor(self):
        Entity(model='plane', scale=(WORLD_W, 1, WORLD_H),
               position=(0, 0, 0), color=C_FLOOR,
               parent=self.container)

    def _build_walls(self):
        wall_h = 2.8
        # Build from grid data - only place at wall edges to reduce entity count
        for gy in range(0, MAP_H, 2):
            for gx in range(0, MAP_W, 2):
                if self.smap.grid[gy, gx] < CELL_OCCUPIED:
                    continue
                # Skip furniture cells
                is_furn = False
                for n, info in self.smap.furniture.items():
                    fy, fx = info["pos"]; sh, sw = info["size"]
                    if fy <= gy < fy + sh and fx <= gx < fx + sw:
                        is_furn = True; break
                if is_furn:
                    continue
                # Only place if adjacent to free space
                neighbors = [(gy-1,gx),(gy+1,gx),(gy,gx-1),(gy,gx+1)]
                has_free = any(0 <= ny < MAP_H and 0 <= nx < MAP_W and
                               self.smap.grid[ny, nx] < CELL_OCCUPIED
                               for ny, nx in neighbors)
                if has_free:
                    wx, wz = g2w(gx, gy)
                    is_outer = (gy < 2 or gy > MAP_H-3 or gx < 2 or gx > MAP_W-3)
                    Entity(model='cube',
                           scale=(CELL_SIZE*2, wall_h, CELL_SIZE*2),
                           position=(wx, wall_h/2, wz),
                           color=C_CREAM if is_outer else color.rgb(210,200,185),
                           parent=self.container)

    def _build_furniture(self):
        for name, info in self.smap.furniture.items():
            fy, fx = info["pos"]
            sh, sw = info["size"]
            # World center of furniture
            wx, wz = g2w(fx + sw/2, fy + sh/2)
            w = sw * CELL_SIZE
            d = sh * CELL_SIZE

            if "sofa" in name:
                h = 0.85
                Entity(model='cube', scale=(w, h, d), position=(wx, h/2, wz),
                       color=color.rgb(140, 100, 70), parent=self.container)
                for ox in [-w*0.25, w*0.25]:
                    Entity(model='cube', scale=(w*0.4, 0.25, d*0.85),
                           position=(wx+ox, h+0.05, wz),
                           color=color.rgb(160, 120, 90), parent=self.container)

            elif "bed" in name:
                h = 0.5
                Entity(model='cube', scale=(w, h, d), position=(wx, h/2, wz),
                       color=C_WHITE_BODY, parent=self.container)
                Entity(model='cube', scale=(w*0.9, 0.03, d*0.9),
                       position=(wx, h+0.05, wz),
                       color=color.rgb(230, 230, 240), parent=self.container)
                pillow_z = wz - d*0.35
                Entity(model='cube', scale=(w*0.35, 0.1, d*0.22),
                       position=(wx, h+0.1, pillow_z),
                       color=C_WHITE, parent=self.container)

            elif "desk" in name:
                h = 0.75
                Entity(model='cube', scale=(w, 0.04, d), position=(wx, h, wz),
                       color=C_LIGHT_WOOD, parent=self.container)
                for lx, lz in [(-w/2+0.1, -d/2+0.1), (w/2-0.1, -d/2+0.1),
                               (-w/2+0.1, d/2-0.1), (w/2-0.1, d/2-0.1)]:
                    Entity(model='cube', scale=(0.06, h, 0.06),
                           position=(wx+lx, h/2, wz+lz),
                           color=C_DARK_WOOD, parent=self.container)

            elif "stove" in name:
                h = 0.9
                Entity(model='cube', scale=(w, h, d), position=(wx, h/2, wz),
                       color=color.rgb(50, 50, 50), parent=self.container)
                for bx, bz in [(-0.12, -0.12), (0.12, -0.12),
                               (-0.12, 0.12), (0.12, 0.12)]:
                    Entity(model=cylinder_mesh, scale=(0.08, 0.01, 0.08),
                           position=(wx+bx, h+0.01, wz+bz),
                           rotation=(90, 0, 0), color=C_RED, parent=self.container)

            elif "fridge" in name:
                h = 1.8
                Entity(model='cube', scale=(w, h, d), position=(wx, h/2, wz),
                       color=color.rgb(220, 220, 225), parent=self.container)

    def _build_room_floors(self):
        """Colored translucent overlays for each room"""
        room_colors = {
            "living_room": color.rgba(255, 230, 180, 40),
            "bedroom": color.rgba(180, 210, 250, 35),
            "kitchen": color.rgba(255, 200, 160, 35),
            "bathroom": color.rgba(180, 235, 225, 35),
            "corridor": color.rgba(200, 200, 200, 25),
            "balcony": color.rgba(200, 230, 210, 35),
        }
        for rtype, center in self.smap.region_centers.items():
            if center == (0, 0) or rtype not in room_colors:
                continue
            tid = list(REGION_TYPES.keys()).index(rtype) if rtype in REGION_TYPES else -1
            if tid < 0:
                continue
            mask = self.smap.semantic == tid
            if not np.any(mask):
                continue
            rows, cols = np.where(mask)
            my, My, mx, Mx = rows.min(), rows.max(), cols.min(), cols.max()
            cwx, cwz = g2w((mx + Mx) / 2, (my + My) / 2)
            rw = (Mx - mx + 1) * CELL_SIZE
            rd = (My - my + 1) * CELL_SIZE
            Entity(model='cube', scale=(rw, 0.004, rd),
                   position=(cwx, 0.004, cwz),
                   color=room_colors.get(rtype, color.rgba(200,200,200,25)),
                   parent=self.container)

    def _build_risk_markers(self):
        for (gy, gx), info in self.smap.risk_points.items():
            wx, wz = g2w(gx, gy)
            lv = info.get("level", 1)
            col = C_RED if lv >= 3 else (C_ORANGE if lv >= 2 else C_YELLOW)
            Entity(model=cylinder_mesh, scale=(0.3, 0.05, 0.3),
                   position=(wx, 0.015, wz), rotation=(90, 0, 0),
                   color=col, parent=self.container)


# =============================================================================
# 3D Robot Builder - detailed model matching elderCare_guardian_g1.xacro
# =============================================================================
class RobotBuilder:
    """Build detailed 3D robot model from XACRO specifications"""

    def __init__(self):
        self.robot = Entity(name="robot")
        self.led_ring = None

    def build(self):
        self._build_chassis()
        self._build_wheels()
        self._build_body()
        self._build_sensor_mast()
        self._build_lidar()
        self._build_camera_ptu()
        self._build_display()
        self._build_led_ring()
        self._build_emergency_stop()
        self._build_bumpers()
        self._build_speaker()
        self._build_microphones()
        return self.robot

    def _build_chassis(self):
        # Base: 0.45 x 0.50 x 0.10m at base_footprint + 0.15m
        Entity(model='cube', scale=(0.45, 0.10, 0.50),
               position=(0, 0.15, 0),
               color=color.rgb(60, 60, 60), parent=self.robot)
        Entity(model='cube', scale=(0.47, 0.02, 0.52),
               position=(0, 0.21, 0),
               color=color.rgb(80, 80, 85), parent=self.robot)

    def _build_wheels(self):
        # Main drive wheels: dia 20cm, width 4cm
        for side in [-1, 1]:
            wx_pos = side * 0.225
            Entity(model=cylinder_mesh, scale=(0.20, 0.04, 0.20),
                   position=(wx_pos, 0.10, -0.05), rotation=(90, 0, 0),
                   color=C_BLACK, parent=self.robot)
            Entity(model=cylinder_mesh, scale=(0.06, 0.045, 0.06),
                   position=(wx_pos, 0.10, -0.05), rotation=(90, 0, 0),
                   color=C_GRAY, parent=self.robot)
        # Caster wheels: 4 corners
        for fx, fz in [(0.15, 0.22), (0.15, -0.22), (-0.15, 0.22), (-0.15, -0.22)]:
            Entity(model=cylinder_mesh, scale=(0.03, 0.04, 0.03),
                   position=(fx, 0.06, fz), rotation=(90, 0, 0),
                   color=C_GRAY, parent=self.robot)
            Entity(model='sphere', scale=(0.05, 0.05, 0.05),
                   position=(fx, 0.02, fz),
                   color=color.rgb(40, 40, 40), parent=self.robot)

    def _build_body(self):
        # Cylindrical body: radius 0.175m, height 0.60m
        Entity(model=cylinder_mesh, scale=(0.35, 0.60, 0.35),
               position=(0, 0.50, 0), rotation=(90, 0, 0),
               color=C_WHITE_BODY, parent=self.robot)
        # Decorative rings
        for y_pos in [0.22, 0.78]:
            Entity(model=cylinder_mesh, scale=(0.36, 0.02, 0.36),
                   position=(0, y_pos, 0), rotation=(90, 0, 0),
                   color=C_BLUE, parent=self.robot)

    def _build_sensor_mast(self):
        Entity(model=cylinder_mesh, scale=(0.08, 0.30, 0.08),
               position=(0, 0.95, 0), rotation=(90, 0, 0),
               color=color.rgb(50, 50, 55), parent=self.robot)
        Entity(model='cube', scale=(0.20, 0.02, 0.15),
               position=(0, 1.10, 0),
               color=C_GRAY, parent=self.robot)

    def _build_lidar(self):
        Entity(model=cylinder_mesh, scale=(0.10, 0.04, 0.10),
               position=(0, 1.14, 0), rotation=(90, 0, 0),
               color=C_BLACK, parent=self.robot)
        # Spinning scan element
        self.lidar_spin = Entity(model=cylinder_mesh, scale=(0.096, 0.012, 0.096),
                                 position=(0, 1.17, 0), rotation=(90, 0, 0),
                                 color=color.rgba(0, 100, 255, 200),
                                 parent=self.robot)

    def _build_camera_ptu(self):
        Entity(model=cylinder_mesh, scale=(0.06, 0.03, 0.06),
               position=(0.05, 1.13, 0), rotation=(90, 0, 0),
               color=color.rgb(50, 50, 50), parent=self.robot)
        Entity(model='cube', scale=(0.03, 0.05, 0.03),
               position=(0.05, 1.17, 0),
               color=C_GRAY, parent=self.robot)
        Entity(model='cube', scale=(0.09, 0.025, 0.025),
               position=(0.095, 1.20, 0),
               color=C_BLACK, parent=self.robot)
        Entity(model=cylinder_mesh, scale=(0.015, 0.028, 0.015),
               position=(0.14, 1.20, 0), rotation=(0, 0, 90),
               color=color.rgb(20, 20, 30), parent=self.robot)

    def _build_display(self):
        Entity(model='cube', scale=(0.18, 0.12, 0.025),
               position=(0, 0.65, 0.172),
               color=color.rgb(180, 180, 185), parent=self.robot)
        Entity(model='cube', scale=(0.16, 0.10, 0.022),
               position=(0, 0.65, 0.183),
               color=color.rgb(20, 30, 50), parent=self.robot)

    def _build_led_ring(self):
        self.led_ring = Entity(model=cylinder_mesh, scale=(0.36, 0.015, 0.36),
                               position=(0, 0.80, 0), rotation=(90, 0, 0),
                               color=color.rgba(0, 255, 0, 200),
                               parent=self.robot)

    def _build_emergency_stop(self):
        self.emergency_btn = Entity(model=cylinder_mesh, scale=(0.06, 0.02, 0.06),
                                    position=(0, 0.82, 0), rotation=(90, 0, 0),
                                    color=C_RED, parent=self.robot)

    def _build_bumpers(self):
        for fz in [0.27, -0.27]:
            Entity(model='cube', scale=(0.40, 0.06, 0.03),
                   position=(0, 0.15, fz),
                   color=color.rgba(40, 40, 40, 150), parent=self.robot)

    def _build_speaker(self):
        Entity(model=cylinder_mesh, scale=(0.08, 0.015, 0.08),
               position=(0, 0.55, 0.173), rotation=(0, 0, 90),
               color=color.rgb(60, 60, 60), parent=self.robot)

    def _build_microphones(self):
        for angle in [0, 90, 180, 270]:
            rad = math.radians(angle)
            mx = 0.06 * math.cos(rad)
            mz = 0.06 * math.sin(rad)
            Entity(model=cylinder_mesh, scale=(0.016, 0.015, 0.016),
                   position=(mx, 1.12, mz), rotation=(90, 0, 0),
                   color=color.rgb(200, 200, 210), parent=self.robot)


# =============================================================================
# 3D Simulation Controller - same logic as sim_3d.py
# =============================================================================
class Simulation3D:
    """Full simulation: person movement, patrol, fall/fire detection"""

    def __init__(self):
        self.smap = SemanticGridMap(MAP_W, MAP_H, CELL_SIZE)
        self.planner = ImprovedAStar(self.smap)
        self._mode = PatrolMode.NORMAL
        self._step = 0

        # World positions (meters, centered origin)
        self.robot_pos = list(g2w(10, 10))
        self.robot_theta = 0.0
        self.person_pos = list(g2w(50, 30))
        self._trail = deque(maxlen=600)
        self._trail.append(tuple(self.robot_pos))
        self._path_grid = []
        self._person_targets_world = []
        self._person_idx = 0
        self._alerts = deque(maxlen=20)
        self._stats = {"fall": 0, "fire": 0, "cycles": 0}
        self._fall_countdown = 0
        self._last_fall = 0
        self._build_map()

    def _build_map(self):
        sm = self.smap
        sm.grid.fill(CELL_FREE)
        sm.grid[0, :] = CELL_OCCUPIED; sm.grid[-1, :] = CELL_OCCUPIED
        sm.grid[:, 0] = CELL_OCCUPIED; sm.grid[:, -1] = CELL_OCCUPIED
        for gy in range(1, 60): sm.grid[gy, 60] = CELL_OCCUPIED
        for gx in range(61, 120): sm.grid[60, gx] = CELL_OCCUPIED
        for gy in range(1, 40): sm.grid[gy, 30] = CELL_OCCUPIED
        for gy in range(1, 20): sm.grid[gy, 50] = CELL_OCCUPIED
        # Doorways
        for gy, gx in [(30, 60), (15, 30), (10, 50), (1, 60)]:
            sm.grid[gy, gx] = CELL_FREE; sm.grid[gy+1, gx] = CELL_FREE

        furniture = [
            ("sofa", (20, 5), (10, 8)), ("bed", (5, 5), (8, 12)),
            ("bed2", (5, 65), (8, 12)), ("desk", (25, 20), (6, 8)),
            ("stove", (65, 5), (5, 10)), ("fridge", (80, 5), (5, 4)),
        ]
        for n, (fy, fx), (sh, sw) in furniture:
            sm.furniture[n] = {"pos": (fy, fx), "size": (sh, sw), "room": "room"}
            for dy in range(sh):
                for dx in range(sw):
                    if sm.is_valid(fy+dy, fx+dx):
                        sm.grid[fy+dy, fx+dx] = CELL_OCCUPIED

        sm.mark_room_boundary((1, 1), (39, 29), "bedroom")
        sm.mark_room_boundary((1, 31), (19, 49), "bathroom")
        sm.mark_room_boundary((1, 61), (39, 119), "bedroom")
        sm.mark_room_boundary((41, 1), (99, 59), "living_room")
        sm.mark_room_boundary((61, 61), (99, 89), "kitchen")
        sm.mark_room_boundary((61, 90), (99, 119), "balcony")
        sm.mark_risk_point(40, 60, "threshold")
        sm.mark_risk_point(10, 50, "slippery")

        # Person waypoints (world coords)
        centers = {}
        for r, (gy, gx) in sm.region_centers.items():
            if gy > 0 and gx > 0:
                centers[r] = g2w(gx, gy)
        order = ["living_room", "kitchen", "living_room", "bathroom",
                 "bedroom", "living_room"]
        self._person_targets_world = [centers[r] for r in order if r in centers]

    def step(self, dt):
        self._step += 1

        # --- Person movement ---
        if self._person_targets_world:
            tx, tz = self._person_targets_world[self._person_idx]
            dx, dz = tx - self.person_pos[0], tz - self.person_pos[1]
            d = math.hypot(dx, dz)
            speed = 0.5 * dt
            if d > 0.1:
                self.person_pos[0] += speed * dx / d
                self.person_pos[1] += speed * dz / d
            else:
                self._person_idx = (self._person_idx + 1) % len(self._person_targets_world)
                if self._person_idx == 0:
                    self._stats["cycles"] += 1

        # --- Fall simulation ---
        if self._person_idx == 0 and self._step > 60:
            if self._step - self._last_fall > 400:
                self._fall_countdown = 30
                self._last_fall = self._step
        if self._fall_countdown == 15:
            self._mode = PatrolMode.EMERGENCY
            self._stats["fall"] += 1
            self._alerts.append((self._step, "FALL ALERT! Emergency response"))
        if self._fall_countdown > 0:
            self._fall_countdown -= 1
        elif self._mode == PatrolMode.EMERGENCY:
            self._mode = PatrolMode.FOLLOWING

        # --- Fire simulation ---
        if self._step % 350 == 150:
            self._mode = PatrolMode.EMERGENCY
            self._stats["fire"] += 1
            self._alerts.append((self._step, "FIRE ALERT! Emergency dispatch"))

        # --- Mode decision ---
        dx = self.person_pos[0] - self.robot_pos[0]
        dz = self.person_pos[1] - self.robot_pos[1]
        dist = math.hypot(dx, dz)
        if self._mode != PatrolMode.EMERGENCY:
            self._mode = PatrolMode.FOLLOWING if dist < 3.0 else PatrolMode.NORMAL

        # Grid positions for path planning
        rp_gx = int(self.robot_pos[0] / CELL_SIZE + MAP_W/2)
        rp_gy = int(self.robot_pos[1] / CELL_SIZE + MAP_H/2)
        pp_gx = int(self.person_pos[0] / CELL_SIZE + MAP_W/2)
        pp_gy = int(self.person_pos[1] / CELL_SIZE + MAP_H/2)

        # --- A* path planning ---
        if self._step % 30 == 0:
            self.planner.person_grid_pos = (pp_gy, pp_gx)
            if self._mode == PatrolMode.EMERGENCY:
                self.planner.set_emergency((pp_gy, pp_gx))
            else:
                self.planner.clear_emergency()
            self._path_grid = self.planner.find_path(
                (rp_gy, rp_gx), (pp_gy, pp_gx),
                self.smap.grid, True) or []

        # --- Robot movement along path ---
        speed = 2.0 if self._mode == PatrolMode.EMERGENCY else (1.0 if dist > 2.0 else 0.5)
        speed *= dt
        if self._path_grid and len(self._path_grid) > 1:
            best_i, best_d = 0, float('inf')
            for i, (gy, gx) in enumerate(self._path_grid):
                wx, wz = g2w(gx, gy)
                d2 = (wx - self.robot_pos[0])**2 + (wz - self.robot_pos[1])**2
                if d2 < best_d:
                    best_i, best_d = i, d2
            ni = min(len(self._path_grid) - 1, best_i + 3)
            gy2, gx2 = self._path_grid[ni]
            twx, twz = g2w(gx2, gy2)
            dx2, dz2 = twx - self.robot_pos[0], twz - self.robot_pos[1]
            d2 = math.hypot(dx2, dz2)
            if d2 > 0.01:
                self.robot_theta = math.atan2(dx2, dz2)
                spd = min(speed, d2)
                self.robot_pos[0] += spd * math.sin(self.robot_theta)
                self.robot_pos[1] += spd * math.cos(self.robot_theta)

        self._trail.append(tuple(self.robot_pos))

    def get_stats(self):
        labels = {PatrolMode.NORMAL: "Normal Patrol",
                  PatrolMode.FOLLOWING: "Following",
                  PatrolMode.EMERGENCY: "Emergency!",
                  PatrolMode.NIGHT: "Night Mode"}
        dx = self.person_pos[0] - self.robot_pos[0]
        dz = self.person_pos[1] - self.robot_pos[1]
        return {
            "step": self._step, "mode": labels.get(self._mode, str(self._mode)),
            "dist": math.hypot(dx, dz), "fall": self._stats["fall"],
            "fire": self._stats["fire"], "cycles": self._stats["cycles"],
            "path_len": len(self._path_grid),
        }


# =============================================================================
# Orbit Camera Controller
# =============================================================================
class OrbitCamera:
    """Mouse-driven orbit camera: left-drag=rotate, right-drag=pan, scroll=zoom"""

    def __init__(self, target=(0, 0.5, 0), distance=12, azimuth=45, elevation=50):
        self.target = Vec3(*target)
        self.distance = distance
        self.azimuth = azimuth
        self.elevation = elevation
        self._last_mouse = None
        self._dragging = False
        self._right_dragging = False

    def update(self):
        # Left drag = orbit
        if mouse.left and not mouse.right:
            if not self._dragging:
                self._last_mouse = (mouse.x, mouse.y)
                self._dragging = True
            else:
                dx = mouse.x - self._last_mouse[0]
                dy = mouse.y - self._last_mouse[1]
                self.azimuth -= dx * 180
                self.elevation -= dy * 90
                self.elevation = max(5, min(85, self.elevation))
                self._last_mouse = (mouse.x, mouse.y)
        else:
            self._dragging = False

        # Right drag = pan
        if mouse.right:
            if not self._right_dragging:
                self._last_mouse = (mouse.x, mouse.y)
                self._right_dragging = True
            else:
                dx = mouse.x - self._last_mouse[0]
                dy = mouse.y - self._last_mouse[1]
                right = Vec3(math.cos(math.radians(self.azimuth)), 0,
                             -math.sin(math.radians(self.azimuth)))
                up = Vec3(0, 1, 0)
                self.target -= right * dx * self.distance * 2
                self.target -= up * dy * self.distance * 2
                self._last_mouse = (mouse.x, mouse.y)
        else:
            self._right_dragging = False

        # Scroll = zoom
        self.distance -= mouse.scroll_y * 0.5
        self.distance = max(3, min(25, self.distance))

        # Compute camera position
        az = math.radians(self.azimuth)
        el = math.radians(self.elevation)
        cam_x = self.target.x + self.distance * math.cos(el) * math.sin(az)
        cam_y = self.target.y + self.distance * math.sin(el)
        cam_z = self.target.z + self.distance * math.cos(el) * math.cos(az)
        camera.position = (cam_x, cam_y, cam_z)
        camera.look_at(self.target)


# =============================================================================
# Main 3D Application
# =============================================================================
class ElderCare3DApp:
    def __init__(self):
        self.app = Ursina(borderless=False,
                          title="ElderCare Guardian Robot - 3D Demo",
                          development_mode=False)
        window.size = (1280, 720)
        window.position = (100, 50)
        window.color = color.rgb(25, 25, 35)

        # Lazy-init cylinder mesh (requires Panda3D engine)
        global cylinder_mesh
        if cylinder_mesh is None:
            cylinder_mesh = _make_cylinder_mesh()

        # Scene lighting
        DirectionalLight(parent=scene, rotation=(45, -30, 0),
                         color=color.rgba(255, 255, 240, 255))
        AmbientLight(color=color.rgba(80, 80, 100, 255))

        # Simulation engine
        self.sim = Simulation3D()

        # Build 3D scene
        self.home = HomeBuilder(self.sim.smap).build()
        self.robot_entity = RobotBuilder().build()

        # Person avatar
        self.person_entity = Entity(model='sphere', scale=(0.25, 0.25, 0.25),
                                    color=C_RED, name="person")
        Entity(model=cylinder_mesh, scale=(0.15, 0.60, 0.15),
               position=(0, 0.30, 0), rotation=(90, 0, 0),
               color=C_RED, parent=self.person_entity)

        # Path visualization containers
        self.path_lines = Entity(name="path_lines")
        self.trail_lines = Entity(name="trail_lines")

        # Mode indicator light on robot
        self.mode_light = Entity(model='sphere', scale=(0.12, 0.12, 0.12),
                                 position=(0, 0.82, 0),
                                 color=C_GREEN, parent=self.robot_entity)

        # ---- HUD ----
        self._build_hud()

        # State
        self.paused = False
        self.time_acc = 0.0
        self._path_mesh_idx = 0

        print("=" * 55)
        print("  ElderCare Guardian Robot - 3D Demo")
        print("=" * 55)
        print("  SPACE: Pause | ESC: Quit")
        print("  Left-drag: Orbit | Right-drag: Pan | Scroll: Zoom")
        print()

    def _build_hud(self):
        """Build the on-screen HUD panel"""
        # Panel background
        Entity(model='quad', scale=(0.36, 0.58),
               position=(0.64, 0.22), parent=camera.ui,
               color=color.rgba(15, 15, 25, 210))

        # Title
        Text(text="ElderCare Robot v3.0", position=(-0.56, 0.43),
             scale=1.5, parent=camera.ui, color=C_WHITE)

        # Stats
        self.hud_lines = []
        for i in range(8):
            t = Text(text="", position=(-0.56, 0.32 - i*0.055),
                     scale=1.0, parent=camera.ui, color=C_GRAY)
            self.hud_lines.append(t)

        # Alert log header
        Text(text="Alert Log", position=(-0.56, -0.15),
             scale=1.2, parent=camera.ui, color=C_YELLOW)
        self.alert_lines = []
        for i in range(5):
            t = Text(text="", position=(-0.56, -0.22 - i*0.045),
                     scale=0.8, parent=camera.ui, color=C_RED)
            self.alert_lines.append(t)

        # Legend
        Text(text="Legend", position=(-0.56, -0.47), scale=1.0,
             parent=camera.ui, color=C_GRAY)
        legend = [(C_BLUE, "Robot"), (C_RED, "Person"), (C_GREEN, "Trail"),
                  (C_ORANGE, "Risk Point")]
        for i, (col, label) in enumerate(legend):
            Entity(model='quad', scale=(0.016, 0.016),
                   position=(-0.55, -0.50 - i*0.03), parent=camera.ui, color=col)
            Text(text=label, position=(-0.53, -0.505 - i*0.03),
                 scale=0.7, parent=camera.ui, color=C_WHITE)

        # Controls hint
        Text(text="Mouse: Orbit/Rmb-Pan/Scroll-Zoom | SPACE: Pause | ESC: Quit",
             position=(0, -0.48), scale=0.65, origin=(0, 0),
             parent=camera.ui, color=color.rgba(140, 140, 140, 140))

    def update(self):
        if self.paused:
            return

        dt = time.dt
        self.time_acc += dt

        # Run simulation at ~30Hz
        if self.time_acc > 1/30:
            self.sim.step(self.time_acc)
            self.time_acc = 0.0

        self._sync_scene()
        self._sync_hud()

    def _sync_scene(self):
        sim = self.sim

        # Robot position + rotation
        self.robot_entity.position = (sim.robot_pos[0], 0.15, sim.robot_pos[1])
        self.robot_entity.rotation_y = math.degrees(sim.robot_theta) - 90

        # Person position
        self.person_entity.position = (sim.person_pos[0], 0, sim.person_pos[1])

        # Mode light
        mode_colors = {PatrolMode.NORMAL: C_GREEN, PatrolMode.FOLLOWING: C_ORANGE,
                       PatrolMode.EMERGENCY: C_RED,
                       PatrolMode.NIGHT: color.rgb(150, 50, 200)}
        self.mode_light.color = mode_colors.get(sim._mode, C_GREEN)
        if sim._mode == PatrolMode.EMERGENCY:
            a = 0.5 + 0.5 * math.sin(time.time() * 12)
            self.mode_light.color = color.rgb(255, int(50*a), int(50*a))

        # Path lines
        for e in self.path_lines.children:
            destroy(e)
        self.path_lines.children.clear()
        if sim._path_grid and len(sim._path_grid) > 1:
            for i in range(len(sim._path_grid) - 1):
                gy1, gx1 = sim._path_grid[i]
                gy2, gx2 = sim._path_grid[i+1]
                wx1, wz1 = g2w(gx1, gy1)
                wx2, wz2 = g2w(gx2, gy2)
                dx, dz = wx2-wx1, wz2-wz1
                seg_len = max(math.hypot(dx, dz), 0.02)
                Entity(model='cube', scale=(0.03, 0.008, seg_len),
                       position=((wx1+wx2)/2, 0.01, (wz1+wz2)/2),
                       rotation_y=math.degrees(math.atan2(dx, dz)),
                       color=color.rgba(100, 255, 100, 140),
                       parent=self.path_lines)

        # Trail
        for e in self.trail_lines.children:
            destroy(e)
        self.trail_lines.children.clear()
        trail = list(sim._trail)
        if len(trail) > 1:
            step = max(1, len(trail) // 200)
            for i in range(0, len(trail) - 1, step):
                x1, z1 = trail[i]
                x2, z2 = trail[min(i+step, len(trail)-1)]
                dx, dz = x2-x1, z2-z1
                seg_len = max(math.hypot(dx, dz), 0.02)
                Entity(model='cube', scale=(0.05, 0.004, seg_len),
                       position=((x1+x2)/2, 0.003, (z1+z2)/2),
                       rotation_y=math.degrees(math.atan2(dx, dz)),
                       color=color.rgba(50, 255, 50, 90),
                       parent=self.trail_lines)

    def _sync_hud(self):
        stats = self.sim.get_stats()
        items = [
            ("Steps", f"{stats['step']}"),
            ("Mode", stats['mode']),
            ("Distance", f"{stats['dist']:.1f} m"),
            ("Path Length", f"{stats['path_len']}"),
            ("Fall Alerts", f"{stats['fall']}"),
            ("Fire Alerts", f"{stats['fire']}"),
            ("Patrol Cycles", f"{stats['cycles']}"),
        ]
        mode_col = {"Normal Patrol": C_GREEN, "Following": C_ORANGE,
                     "Emergency!": C_RED, "Night Mode": color.rgb(150, 50, 200)}
        for i, (label, value) in enumerate(items):
            self.hud_lines[i].text = f"{label}: {value}"
            self.hud_lines[i].color = mode_col.get(value, C_WHITE) if label == "Mode" else C_WHITE

        # Alert log
        alerts = list(self.sim._alerts)
        for i in range(5):
            if i < len(alerts):
                step, msg = alerts[-(i+1)]
                self.alert_lines[i].text = f"[{step}] {msg}"
                self.alert_lines[i].color = C_RED if "FALL" in msg else C_ORANGE
            else:
                self.alert_lines[i].text = ""

    def input(self, key):
        if key == 'space':
            self.paused = not self.paused
            status = "PAUSED" if self.paused else "RESUMED"
            print(f"[{status}]")
        elif key == 'escape':
            self._on_quit()

    def _on_quit(self):
        print(f"\n[Done] Total steps: {self.sim._step}")
        print(f"  Fall alerts: {self.sim._stats['fall']}")
        print(f"  Fire alerts: {self.sim._stats['fire']}")
        print(f"  Patrol cycles: {self.sim._stats['cycles']}")
        application.quit()


# =============================================================================
# Entry Point
# =============================================================================
def main():
    app = ElderCare3DApp()
    orbit = OrbitCamera(target=(0, 0.5, 0), distance=12, azimuth=45, elevation=50)

    # Chain update: orbit camera then app logic
    _app_update = app.update
    def combined_update():
        orbit.update()
        _app_update()
    app.update = combined_update

    try:
        app.app.run()
    except SystemExit:
        pass


if __name__ == "__main__":
    main()
