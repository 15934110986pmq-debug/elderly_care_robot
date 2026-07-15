# =============================================================================
# 居家陪护巡检机器人 - 全功能2D动画演示 (Pygame)
# 解决Open3D在后台终端灰屏问题，使用pygame直接在桌面弹出窗口
# =============================================================================

import sys, os, math, time
import numpy as np

try:
    import pygame
except ImportError:
    print("请安装: pip install pygame")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from navigation_map import SemanticGridMap, CELL_OCCUPIED, CELL_FREE, REGION_TYPES
from path_planner import ImprovedAStar
from patrol_controller import PatrolMode

# ===== 颜色 =====
WHITE  = (255,255,255); BLACK = (0,0,0)
GRAY   = (200,200,200); DARK  = (60,60,80)
RED    = (220,50,50);   BLUE  = (50,140,240)
ORANGE = (255,140,0);   GREEN = (50,200,50)
YELLOW = (240,210,50);  PURPLE = (150,50,200)
CYAN   = (50,200,200);  BROWN = (120,90,60)
WALL   = (80,80,100);   FLOOR = (240,235,225)

# ===== 配置 =====
MAP_W, MAP_H = 120, 100
CELL = 6  # 每个栅格6像素
WINDOW_W = 1280; WINDOW_H = 720
PANEL_X = MAP_W * CELL + 20  # 右侧信息面板

# 地图到屏幕坐标
def m2s(gx, gy):
    return (gx * CELL, gy * CELL)

class FullSimulation2D:
    def __init__(self):
        self.smap = SemanticGridMap(MAP_W, MAP_H, 0.1)
        self.planner = ImprovedAStar(self.smap)
        self._mode = PatrolMode.NORMAL
        self._step = 0
        # 世界坐标
        self.robot = [10, 10]      # (gx, gy) 栅格
        self.robot_theta = 0.0
        self.person = [30, 50]     # (gx, gy)
        self._trail = [(10, 10)]
        self._path = []
        self._person_targets = []
        self._person_idx = 0
        self._alerts = []
        self._stats = {"fall": 0, "fire": 0, "cycles": 0}
        self._fall_countdown = 0
        self._build_map()

    def _build_map(self):
        sm = self.smap
        sm.grid.fill(CELL_FREE)
        sm.grid[0,:]=CELL_OCCUPIED; sm.grid[-1,:]=CELL_OCCUPIED
        sm.grid[:,0]=CELL_OCCUPIED; sm.grid[:,-1]=CELL_OCCUPIED
        for gy in range(1,60): sm.grid[gy,60]=CELL_OCCUPIED
        for gx in range(61,120): sm.grid[60,gx]=CELL_OCCUPIED
        for gy in range(1,40): sm.grid[gy,30]=CELL_OCCUPIED
        for gy in range(1,20): sm.grid[gy,50]=CELL_OCCUPIED
        for gy,gx in [(30,60),(15,30),(10,50),(1,60)]:
            sm.grid[gy,gx]=CELL_FREE; sm.grid[gy+1,gx]=CELL_FREE
        for n,(fy,fx),(sh,sw) in [("sofa",(20,5),(10,8)),("bed",(5,5),(8,12)),
            ("bed2",(5,65),(8,12)),("desk",(25,20),(6,8)),
            ("stove",(65,5),(5,10)),("fridge",(80,5),(5,4))]:
            sm.furniture[n]={"pos":(fy,fx),"size":(sh,sw),"room":"room"}
            for dy in range(sh):
                for dx in range(sw):
                    if sm.is_valid(fy+dy,fx+dx): sm.grid[fy+dy,fx+dx]=CELL_OCCUPIED
        sm.mark_room_boundary((1,1),(39,29),"bedroom")
        sm.mark_room_boundary((1,31),(19,49),"bathroom")
        sm.mark_room_boundary((1,61),(39,119),"bedroom")
        sm.mark_room_boundary((41,1),(99,59),"living_room")
        sm.mark_room_boundary((61,61),(99,89),"kitchen")
        sm.mark_room_boundary((61,90),(99,119),"balcony")
        sm.mark_risk_point(40,60,"threshold"); sm.mark_risk_point(10,50,"slippery")
        centers = {}
        for r,(gy,gx) in sm.region_centers.items():
            if gy>0 and gx>0: centers[r]=(gx,gy)
        order = ["living_room","kitchen","living_room","bathroom","bedroom","living_room"]
        self._person_targets = [centers[r] for r in order if r in centers]

    def step(self):
        self._step += 1
        # 老人移动
        if self._person_targets:
            tx,ty = self._person_targets[self._person_idx]
            dx,dy = tx - self.person[0], ty - self.person[1]
            d = math.hypot(dx, dy)
            if d > 0.8:
                self.person[0] += 0.6 * dx / d; self.person[1] += 0.6 * dy / d
            else:
                self._person_idx = (self._person_idx + 1) % len(self._person_targets)
                if self._person_idx == 0: self._stats["cycles"] += 1

        # 跌倒模拟
        if self._person_idx == 0 and self._step > 60:
            if self._step - getattr(self, '_last_fall', 0) > 400:
                self._fall_countdown = 30
                self._last_fall = self._step
        if self._fall_countdown == 15:
            self._mode = PatrolMode.EMERGENCY
            self._stats["fall"] += 1
            self._alerts.append((self._step, "FALL ALERT! Emergency response"))
        if self._fall_countdown > 0: self._fall_countdown -= 1
        elif self._mode == PatrolMode.EMERGENCY: self._mode = PatrolMode.FOLLOWING

        # 火焰模拟
        if self._step % 350 == 150:
            self._mode = PatrolMode.EMERGENCY
            self._stats["fire"] += 1
            self._alerts.append((self._step, "FIRE ALERT! Emergency dispatch"))

        # 模式决策
        px,py = self.person; rx,ry = self.robot
        dx,dy = px - rx, py - ry
        dist = math.hypot(dx, dy)
        if self._mode != PatrolMode.EMERGENCY:
            self._mode = PatrolMode.FOLLOWING if dist < 30 else PatrolMode.NORMAL

        # A* 路径
        if self._step % 30 == 0:
            self.planner.person_grid_pos = (int(py), int(px))
            if self._mode == PatrolMode.EMERGENCY:
                self.planner.set_emergency((int(py), int(px)))
            else:
                self.planner.clear_emergency()
            self._path = self.planner.find_path(
                (int(ry), int(rx)), (int(py), int(px)),
                self.smap.grid, True)

        # 沿路径移动
        speed = 1.5 if self._mode == PatrolMode.EMERGENCY else (0.8 if dist > 20 else 0.4)
        if self._path and len(self._path) > 1:
            best_i = 0
            best_d = float('inf')
            for i,(gy,gx) in enumerate(self._path):
                d2 = (gx-rx)**2 + (gy-ry)**2
                if d2 < best_d: best_i, best_d = i, d2
            ni = min(len(self._path)-1, best_i + 2)
            gy2,gx2 = self._path[ni]
            dx2,dy2 = gx2 - rx, gy2 - ry
            d2 = math.hypot(dx2, dy2)
            if d2 > 0.1:
                self.robot_theta = math.atan2(dx2, dy2)
                spd = min(speed, d2)
                self.robot[0] += spd * math.sin(self.robot_theta)
                self.robot[1] += spd * math.cos(self.robot_theta)

        self._trail.append(tuple(self.robot))
        if len(self._trail) > 600: self._trail = self._trail[-600:]

    def get_stats(self):
        labels = {PatrolMode.NORMAL:"Normal Patrol", PatrolMode.FOLLOWING:"Following",
                  PatrolMode.EMERGENCY:"Emergency!", PatrolMode.NIGHT:"Night Mode"}
        px,py = self.person; rx,ry = self.robot
        dist = math.hypot(px-rx, py-ry)
        return {
            "step": self._step, "mode": labels.get(self._mode, self._mode),
            "dist": dist, "fall": self._stats["fall"],
            "fire": self._stats["fire"], "cycles": self._stats["cycles"],
            "path_len": len(self._path),
        }


def draw_map(screen, smap, font_small):
    """绘制地图"""
    # 地面
    screen.fill(FLOOR, (0, 0, MAP_W*CELL, MAP_H*CELL))
    # 栅格
    for gy in range(MAP_H):
        for gx in range(MAP_W):
            v = smap.grid[gy, gx]
            sx, sy = gx*CELL, gy*CELL
            if v >= CELL_OCCUPIED:
                is_wall = (gy < 2 or gy > MAP_H-3 or gx < 2 or gx > MAP_W-3 or
                           (30 < gy < 60 and abs(gx-60) < 1) or
                           (gx > 60 and abs(gy-60) < 1) or
                           (gy < 40 and abs(gx-30) < 1) or
                           (gy < 20 and abs(gx-50) < 1))
                # 检查是否是家具
                is_furniture = False
                for n,i in smap.furniture.items():
                    fy,fx = i["pos"]; sh,sw = i["size"]
                    if fy <= gy < fy+sh and fx <= gx < fx+sw:
                        is_furniture = True; break
                if is_furniture:
                    pygame.draw.rect(screen, BROWN, (sx, sy, CELL-0, CELL-0))
                elif is_wall:
                    pygame.draw.rect(screen, WALL, (sx, sy, CELL-0, CELL-0))
                else:
                    pygame.draw.rect(screen, DARK, (sx, sy, CELL-0, CELL-0))

    # 区域底色
    rc = {"living_room":(255,240,200),"bedroom":(200,230,255),
          "kitchen":(255,210,180),"bathroom":(200,245,235),
          "corridor":(230,230,230),"balcony":(220,240,215)}
    for r,c in smap.region_centers.items():
        if c==(0,0) or r not in list(REGION_TYPES.keys()): continue
        tid = list(REGION_TYPES.keys()).index(r)
        mask = smap.semantic == tid
        if not np.any(mask): continue
        rows,cols = np.where(mask)
        my,My,mx,Mx = rows.min(),rows.max(),cols.min(),cols.max()
        col = rc.get(r, (235,235,225))
        surf = pygame.Surface(((Mx-mx+1)*CELL, (My-my+1)*CELL), pygame.SRCALPHA)
        surf.fill((*col, 40))
        screen.blit(surf, (mx*CELL, my*CELL))
        # 标签
        labels = {"living_room":"Living Room","bedroom":"Bedroom","kitchen":"Kitchen",
                  "bathroom":"Bathroom","balcony":"Balcony","corridor":"Corridor"}
        txt = font_small.render(labels.get(r,r), True, (100,100,100))
        cx = (mx+Mx)//2*CELL; cy = (my+My)//2*CELL
        screen.blit(txt, (cx-20, cy-8))

    # 风险点
    for (gy,gx),info in smap.risk_points.items():
        lv = info.get("level",1)
        col = RED if lv>=3 else (ORANGE if lv>=2 else YELLOW)
        pygame.draw.circle(screen, col, (gx*CELL, gy*CELL), 5)


def draw_panel(screen, stats, alerts, font, font_small, mode):
    """绘制右侧信息面板"""
    pygame.draw.rect(screen, (40,40,50), (PANEL_X, 0, WINDOW_W-PANEL_X, WINDOW_H))

    # 标题
    t = font.render("ElderCare Robot v3.0", True, WHITE)
    screen.blit(t, (PANEL_X+20, 15))

    # 模式指示器
    mc = {"常规巡航":GREEN, "重点跟随":ORANGE, "紧急处置":RED, "夜间低扰":PURPLE}
    mode_col = mc.get(stats["mode"], BLUE)
    pygame.draw.circle(screen, mode_col, (PANEL_X+30, 65), 12)
    pygame.draw.circle(screen, WHITE, (PANEL_X+30, 65), 12, 2)
    t = font.render(stats["mode"], True, mode_col)
    screen.blit(t, (PANEL_X+55, 55))

    # 统计信息
    y = 100
    items = [
        ("Steps", f"{stats['step']}"),
        ("Distance", f"{stats['dist']:.1f} cells"),
        ("Path Length", f"{stats['path_len']} steps"),
        ("Fall Alerts", f"{stats['fall']}"),
        ("Fire Alerts", f"{stats['fire']}"),
        ("Patrol Cycles", f"{stats['cycles']}"),
    ]
    for label, value in items:
        t1 = font_small.render(f"{label}:", True, GRAY)
        t2 = font_small.render(value, True, WHITE)
        screen.blit(t1, (PANEL_X+20, y))
        screen.blit(t2, (PANEL_X+120, y))
        y += 28

    # 告警日志
    y += 20
    t = font.render("Alert Log", True, YELLOW)
    screen.blit(t, (PANEL_X+20, y))
    y += 30
    for step, msg in alerts[-8:]:
        c = RED if "FALL" in msg else ORANGE
        t = font_small.render(f"[{step}] {msg}", True, c)
        screen.blit(t, (PANEL_X+20, y))
        y += 22

    # 图例
    y = WINDOW_H - 160
    t = font.render("Legend", True, GRAY)
    screen.blit(t, (PANEL_X+20, y))
    y += 25
    legend = [
        (BLUE, "Robot"), (RED, "Person"), (GREEN, "Trail"),
        (ORANGE, "Risk Point"), (WALL, "Wall"), (BROWN, "Furniture")
    ]
    for col, txt in legend:
        pygame.draw.rect(screen, col, (PANEL_X+20, y, 15, 15))
        t = font_small.render(txt, True, WHITE)
        screen.blit(t, (PANEL_X+42, y-1))
        y += 22


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("ElderCare Guardian Robot - Full Demo")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)
    font_small = pygame.font.Font(None, 16)

    demo = FullSimulation2D()
    running = True
    paused = False

    print("=" * 50)
    print("  ElderCare Guardian Robot - 2D Demo")
    print("=" * 50)
    print("  SPACE: Pause/Resume | ESC: Quit")
    print("  Watch: Robot follows person + alert responses")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                paused = not paused

        if not paused:
            demo.step()

        stats = demo.get_stats()

        # 绘制地图
        screen.fill(FLOOR, (0, 0, MAP_W*CELL, MAP_H*CELL))
        draw_map(screen, demo.smap, font_small)

        # 绘制A*路径
        if demo._path:
            for i in range(len(demo._path)-1):
                gy1,gx1 = demo._path[i]; gy2,gx2 = demo._path[i+1]
                pygame.draw.line(screen, (100,200,100),
                    (gx1*CELL+3, gy1*CELL+3),
                    (gx2*CELL+3, gy2*CELL+3), 1)

        # 绘制轨迹
        for i in range(len(demo._trail)-1):
            x1,y1 = demo._trail[i]; x2,y2 = demo._trail[i+1]
            pygame.draw.line(screen, GREEN,
                (int(x1)*CELL+3, int(y1)*CELL+3),
                (int(x2)*CELL+3, int(y2)*CELL+3), 2)

        # 绘制老人
        px, py = demo.person
        pygame.draw.circle(screen, RED, (int(px*CELL+3), int(py*CELL+3)), 7)
        pygame.draw.circle(screen, (255,150,150), (int(px*CELL+3), int(py*CELL+3)), 7, 2)

        # 绘制机器人
        rx, ry = demo.robot
        mc = {PatrolMode.NORMAL: BLUE, PatrolMode.FOLLOWING: ORANGE,
              PatrolMode.EMERGENCY: RED}.get(demo._mode, BLUE)
        pygame.draw.circle(screen, mc, (int(rx*CELL+3), int(ry*CELL+3)), 8)
        pygame.draw.circle(screen, WHITE, (int(rx*CELL+3), int(ry*CELL+3)), 8, 2)
        # 方向指示
        ex = int(rx*CELL+3 + 10*math.sin(demo.robot_theta))
        ey = int(ry*CELL+3 + 10*math.cos(demo.robot_theta))
        pygame.draw.line(screen, WHITE, (int(rx*CELL+3), int(ry*CELL+3)), (ex, ey), 2)

        # 右侧面板
        draw_panel(screen, stats, demo._alerts, font, font_small, demo._mode)

        pygame.display.flip()
        clock.tick(40)

    pygame.quit()
    print(f"\n[Done] Total steps: {demo._step}")
    print(f"  Fall alerts: {demo._stats['fall']}")
    print(f"  Fire alerts: {demo._stats['fire']}")
    print(f"  Patrol cycles: {demo._stats['cycles']}")


if __name__ == "__main__":
    main()
