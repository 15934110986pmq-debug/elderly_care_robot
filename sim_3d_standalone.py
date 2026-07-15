#!/usr/bin/env python3
"""ElderCare Guardian Robot - 3D Demo (Ursina/Panda3D)"""
import sys, os, math, time, random
from enum import Enum
import numpy as np
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ursina import *
from navigation_map import SemanticGridMap, CELL_OCCUPIED, CELL_FREE, REGION_TYPES
from path_planner import ImprovedAStar
from patrol_controller import PatrolMode

# =============================================================================
# Config
# =============================================================================
MAP_W, MAP_H = 120, 100
CELL = 0.1
WORLD_W = MAP_W * CELL  # 12m
WORLD_H = MAP_H * CELL  # 10m

def g2w(gx, gy):
    return ((gx - MAP_W/2) * CELL, (gy - MAP_H/2) * CELL)

# =============================================================================
# Person State Machine
# =============================================================================
class PersonState(Enum):
    WALKING = "walking"     # moving to destination
    IDLE = "idle"           # standing around
    SITTING = "sitting"     # on sofa/chair
    LYING = "lying"         # on bed
    FALLEN = "fallen"       # fallen on ground (emergency)

# =============================================================================
# Simulation
# =============================================================================
class Sim:
    def __init__(self):
        self.smap = SemanticGridMap(MAP_W, MAP_H, CELL)
        self.planner = ImprovedAStar(self.smap)
        self.mode = PatrolMode.NORMAL
        self.step_n = 0
        self.robot = list(g2w(30, 70))  # living room center (free cell)
        self.robot_theta = 0.0
        self.trail = deque(maxlen=600)
        self.trail.append(tuple(self.robot))
        self.path = []
        self.alerts = deque(maxlen=20)
        self.stats = {"fall": 0, "fire": 0, "cycles": 0}

        # Person state machine
        self.person = list(g2w(71, 9))      # start in bedroom (bed2 area)
        self.person_state = PersonState.LYING
        self.person_activity = "Sleeping"
        self.person_state_timer = 0
        self._last_fall = 0
        self._build_map()
        self._build_schedule()
        self.schedule_idx = 0

    def _build_map(self):
        sm = self.smap
        sm.grid.fill(CELL_FREE)
        sm.grid[0,:] = CELL_OCCUPIED; sm.grid[-1,:] = CELL_OCCUPIED
        sm.grid[:,0] = CELL_OCCUPIED; sm.grid[:,-1] = CELL_OCCUPIED
        for gy in range(1,60): sm.grid[gy,60] = CELL_OCCUPIED
        for gx in range(61,120): sm.grid[60,gx] = CELL_OCCUPIED
        for gy in range(1,40): sm.grid[gy,30] = CELL_OCCUPIED
        for gy in range(1,20): sm.grid[gy,50] = CELL_OCCUPIED
        for gy,gx in [(30,60),(15,30),(10,50),(1,60)]:
            sm.grid[gy,gx] = CELL_FREE; sm.grid[gy+1,gx] = CELL_FREE
        furniture = [
            ("sofa",(20,5),(10,8)),("bed",(5,5),(8,12)),
            ("bed2",(5,65),(8,12)),("desk",(25,20),(6,8)),
            ("stove",(65,5),(5,10)),("fridge",(80,5),(5,4)),
        ]
        for n,(fy,fx),(sh,sw) in furniture:
            sm.furniture[n]={"pos":(fy,fx),"size":(sh,sw),"room":"room"}
            for dy in range(sh):
                for dx in range(sw):
                    if sm.is_valid(fy+dy,fx+dx): sm.grid[fy+dy,fx+dx] = CELL_OCCUPIED
        sm.mark_room_boundary((1,1),(39,29),"bedroom")
        sm.mark_room_boundary((1,31),(19,49),"bathroom")
        sm.mark_room_boundary((1,61),(39,119),"bedroom")
        sm.mark_room_boundary((41,1),(99,59),"living_room")
        sm.mark_room_boundary((61,61),(99,89),"kitchen")
        sm.mark_room_boundary((61,90),(99,119),"balcony")
        sm.mark_risk_point(40,60,"threshold"); sm.mark_risk_point(10,50,"slippery")

    def _build_schedule(self):
        """Build elderly person's daily routine schedule.
        Each entry: (dest_world_xy, activity_label, duration_steps, target_state)
        """
        rc = {}
        for r, (gy, gx) in self.smap.region_centers.items():
            if gy > 0 and gx > 0:
                rc[r] = g2w(gx, gy)

        S = PersonState
        self.schedule = [
            # Morning: wake up, bathroom, breakfast
            (rc.get("bedroom", g2w(71, 9)),     "Sleeping",             400, S.LYING),
            (rc.get("bathroom", g2w(40, 25)),   "Washing up",           120, S.IDLE),
            (rc.get("kitchen", g2w(75, 75)),    "Making breakfast",     200, S.IDLE),
            # Midday: living room activities
            (rc.get("living_room", g2w(30, 70)),"Watching TV",          200, S.IDLE),
            (g2w(9, 30),                         "Resting on sofa",      250, S.SITTING),
            (rc.get("kitchen", g2w(75, 75)),    "Cooking lunch",        200, S.IDLE),
            (rc.get("living_room", g2w(30, 70)),"Afternoon tea",        150, S.IDLE),
            (rc.get("balcony", g2w(105, 75)),   "Enjoying balcony",     180, S.IDLE),
            # Late afternoon
            (g2w(9, 30),                         "Napping on sofa",      200, S.SITTING),
            (rc.get("bathroom", g2w(40, 25)),   "Washing hands",        100, S.IDLE),
            (rc.get("kitchen", g2w(75, 75)),    "Preparing dinner",     200, S.IDLE),
            (rc.get("living_room", g2w(30, 70)),"Reading",              180, S.IDLE),
            # Evening
            (rc.get("bathroom", g2w(40, 25)),   "Evening shower",       150, S.IDLE),
            (rc.get("bedroom", g2w(71, 9)),     "Going to bed",         600, S.LYING),
        ]
        self.schedule_idx = 0
        # Set initial destination for first walk
        self._person_dest = self.schedule[0][0]

    def _near_room(self, room_name):
        """Check if person's grid position is in a given room."""
        pp_gx = int(self.person[0]/CELL+MAP_W/2)
        pp_gy = int(self.person[1]/CELL+MAP_H/2)
        if not self.smap.is_valid(pp_gy, pp_gx):
            return False
        keys = list(REGION_TYPES.keys())
        tid = keys.index(room_name) if room_name in keys else -1
        return tid >= 0 and self.smap.semantic[pp_gy, pp_gx] == tid

    def update(self, dt):
        self.step_n += 1
        self.person_state_timer += 1

        # =====================================================================
        # Person state machine
        # =====================================================================
        if self.person_state == PersonState.FALLEN:
            # Fallen: stay down, robot should come help
            self.person_activity = "FALLEN - needs help!"
            if self.person_state_timer > 250:
                # Recover after a while
                self.person_state = PersonState.IDLE
                self.person_state_timer = 0
                self.person_activity = "Recovered"
                self.stats["cycles"] += 1
                if self.mode == PatrolMode.EMERGENCY:
                    self.mode = PatrolMode.FOLLOWING
        else:
            # Get current schedule item
            dest, activity, duration, target_state = self.schedule[self.schedule_idx]
            self.person_activity = activity

            if self.person_state == PersonState.WALKING:
                # Move toward destination
                dx = dest[0] - self.person[0]
                dz = dest[1] - self.person[1]
                d = math.hypot(dx, dz)
                if d > 0.1:
                    spd = 0.35 * dt  # elderly person walks slowly
                    self.person[0] += spd * dx / d
                    self.person[1] += spd * dz / d
                else:
                    # Arrived — start the activity
                    self.person_state = target_state
                    self.person_state_timer = 0
                    self.person_activity = activity
            else:
                # Doing activity (IDLE / SITTING / LYING)
                if self.person_state_timer >= duration:
                    # Activity done, advance schedule
                    self.schedule_idx = (self.schedule_idx + 1) % len(self.schedule)
                    if self.schedule_idx == 0:
                        self.stats["cycles"] += 1
                    self.person_state = PersonState.WALKING
                    self.person_state_timer = 0
                    self._person_dest = self.schedule[self.schedule_idx][0]

        # =====================================================================
        # Random falls (more likely in bathroom / while walking)
        # =====================================================================
        if self.person_state in (PersonState.WALKING, PersonState.IDLE):
            if self.step_n - self._last_fall > 500:
                in_bathroom = self._near_room("bathroom")
                chance = 0.004 if in_bathroom else 0.001
                if random.random() < chance:
                    self.person_state = PersonState.FALLEN
                    self.person_state_timer = 0
                    self.person_activity = "FALLEN!"
                    self.mode = PatrolMode.EMERGENCY
                    self.stats["fall"] += 1
                    loc = "bathroom" if in_bathroom else "home"
                    self.alerts.append((self.step_n, f"FALL ALERT! Elderly person fell in {loc}!"))
                    self._last_fall = self.step_n

        # =====================================================================
        # Fire events (periodic emergency test)
        # =====================================================================
        if self.step_n % 350 == 150:
            self.mode = PatrolMode.EMERGENCY
            self.stats["fire"] += 1
            self.alerts.append((self.step_n, "FIRE ALERT! Emergency dispatch"))

        # =====================================================================
        # Robot mode switching
        # =====================================================================
        dx = self.person[0] - self.robot[0]
        dz = self.person[1] - self.robot[1]
        dist = math.hypot(dx, dz)
        if self.mode != PatrolMode.EMERGENCY:
            self.mode = PatrolMode.FOLLOWING if dist < 3.0 else PatrolMode.NORMAL

        # =====================================================================
        # Path planning (every 30 steps)
        # =====================================================================
        rp_gx = int(self.robot[0]/CELL+MAP_W/2)
        rp_gy = int(self.robot[1]/CELL+MAP_H/2)
        pp_gx = int(self.person[0]/CELL+MAP_W/2)
        pp_gy = int(self.person[1]/CELL+MAP_H/2)
        if self.step_n % 30 == 0:
            self.planner.person_grid_pos = (pp_gy, pp_gx)
            if self.mode == PatrolMode.EMERGENCY:
                self.planner.set_emergency((pp_gy, pp_gx))
            else:
                self.planner.clear_emergency()
            self.path = self.planner.find_path(
                (rp_gy, rp_gx), (pp_gy, pp_gx), self.smap.grid, True) or []

        # =====================================================================
        # Robot movement along path
        # =====================================================================
        speed = 2.0 if self.mode == PatrolMode.EMERGENCY else (1.0 if dist > 2.0 else 0.5)
        speed *= dt
        if self.path and len(self.path) > 1:
            best_i, best_d = 0, float('inf')
            for i, (gy, gx) in enumerate(self.path):
                wx, wz = g2w(gx, gy)
                d2 = (wx-self.robot[0])**2 + (wz-self.robot[1])**2
                if d2 < best_d:
                    best_i, best_d = i, d2
            ni = min(len(self.path)-1, best_i+3)
            gy2, gx2 = self.path[ni]
            twx, twz = g2w(gx2, gy2)
            dx2, dz2 = twx-self.robot[0], twz-self.robot[1]
            d2 = math.hypot(dx2, dz2)
            if d2 > 0.01:
                self.robot_theta = math.atan2(dx2, dz2)
                spd = min(speed, d2)
                self.robot[0] += spd * math.sin(self.robot_theta)
                self.robot[1] += spd * math.cos(self.robot_theta)
        self.trail.append(tuple(self.robot))

    def get_stats(self):
        labels = {PatrolMode.NORMAL: "Normal Patrol", PatrolMode.FOLLOWING: "Following",
                  PatrolMode.EMERGENCY: "Emergency!", PatrolMode.NIGHT: "Night Mode"}
        dx, dz = self.person[0]-self.robot[0], self.person[1]-self.robot[1]
        return {"step": self.step_n, "mode": labels.get(self.mode, str(self.mode)),
                "dist": math.hypot(dx, dz), "fall": self.stats["fall"],
                "fire": self.stats["fire"], "cycles": self.stats["cycles"],
                "path_len": len(self.path),
                "person_state": self.person_activity}


# =============================================================================
# 3D Scene Builder
# =============================================================================
class Scene3D:
    def __init__(self, sim: Sim):
        self.sim = sim

    def build(self):
        self._floor()
        self._walls()
        self._furniture()
        self._rooms()
        self._robot()
        self._person()
        self._lights()

    def _floor(self):
        Entity(model='plane', scale=(12, 1, 10), position=(0,0,0),
               color=color.hex('#c8b896'), texture='white_cube')

    def _walls(self):
        h, t = 2.8, 0.12
        Entity(model='cube', scale=(12, h, t), position=(0, h/2, -5), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(12, h, t), position=(0, h/2, 5), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(t, h, 10), position=(-6, h/2, 0), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(t, h, 10), position=(6, h/2, 0), color=color.hex('#e8e2d8'))

    def _furniture(self):
        for name, info in self.sim.smap.furniture.items():
            fy, fx = info["pos"]; sh, sw = info["size"]
            wx, wz = g2w(fx+sw/2, fy+sh/2)
            w, d = sw*CELL, sh*CELL
            if "sofa" in name:
                Entity(model='cube', scale=(w, 0.85, d), position=(wx, 0.425, wz), color=color.hex('#8c6446'))
            elif "bed" in name:
                Entity(model='cube', scale=(w, 0.5, d), position=(wx, 0.25, wz), color=color.hex('#f0f0f5'))
                Entity(model='cube', scale=(w, 0.06, d), position=(wx, 0.53, wz), color=color.hex('#e6e6f0'))
            elif "desk" in name:
                Entity(model='cube', scale=(w, 0.04, d), position=(wx, 0.75, wz), color=color.hex('#b49678'))
                for lx, lz in [(-w/2+0.1,-d/2+0.1),(w/2-0.1,-d/2+0.1),(-w/2+0.1,d/2-0.1),(w/2-0.1,d/2-0.1)]:
                    Entity(model='cube', scale=(0.06, 0.75, 0.06), position=(wx+lx, 0.375, wz+lz), color=color.hex('#5a3c1e'))
            elif "stove" in name:
                Entity(model='cube', scale=(w, 0.9, d), position=(wx, 0.45, wz), color=color.hex('#323232'))
            elif "fridge" in name:
                Entity(model='cube', scale=(w, 1.8, d), position=(wx, 0.9, wz), color=color.hex('#dcdce1'))

    def _rooms(self):
        rc = {"living_room": (255,230,180,30), "bedroom": (180,210,250,25),
              "kitchen": (255,200,160,25), "bathroom": (180,235,225,25),
              "corridor": (200,200,200,20), "balcony": (200,230,210,25)}
        for rtype, center in self.sim.smap.region_centers.items():
            if center == (0,0) or rtype not in rc:
                continue
            tid = list(REGION_TYPES.keys()).index(rtype) if rtype in REGION_TYPES else -1
            if tid < 0:
                continue
            mask = self.sim.smap.semantic == tid
            if not np.any(mask):
                continue
            rows, cols = np.where(mask)
            my, My, mx, Mx = rows.min(), rows.max(), cols.min(), cols.max()
            cwx, cwz = g2w((mx+Mx)/2, (my+My)/2)
            rw, rd = (Mx-mx+1)*CELL, (My-my+1)*CELL
            r, g, b, a = rc[rtype]
            Entity(model='cube', scale=(rw, 0.003, rd), position=(cwx, 0.003, cwz),
                   color=Color(r/255, g/255, b/255, a/255))

    def _robot(self):
        """Simple robot from cubes (scaled up for visibility)"""
        self.robot_root = Entity(position=(*self.sim.robot, 0.15))
        s = 2.0
        Entity(model='cube', scale=(0.45*s, 0.10*s, 0.50*s), position=(0,0.05*s,0),
               color=color.hex('#3c3c3c'), parent=self.robot_root)
        Entity(model='cube', scale=(0.30*s, 0.55*s, 0.30*s), position=(0,0.35*s,0),
               color=color.hex('#f0f0f5'), parent=self.robot_root)
        Entity(model='cube', scale=(0.12*s, 0.20*s, 0.10*s), position=(0,0.72*s,0),
               color=color.hex('#323237'), parent=self.robot_root)
        Entity(model='cube', scale=(0.10*s, 0.03*s, 0.10*s), position=(0,0.83*s,0),
               color=color.hex('#1a1a1a'), parent=self.robot_root)
        Entity(model='cube', scale=(0.14*s, 0.10*s, 0.02*s), position=(0,0.42*s,0.17*s),
               color=color.hex('#b4b4b9'), parent=self.robot_root)
        self.led = Entity(model='cube', scale=(0.32*s, 0.015*s, 0.05*s), position=(0,0.62*s,0),
                          color=color.hex('#00ff00'), parent=self.robot_root)
        self.led2 = Entity(model='cube', scale=(0.05*s, 0.015*s, 0.32*s), position=(0,0.62*s,0),
                           color=color.hex('#00ff00'), parent=self.robot_root)
        for sx in [-0.22*s, 0.22*s]:
            Entity(model='cube', scale=(0.04*s, 0.20*s, 0.04*s), position=(sx,0.10*s,-0.05*s),
                   color=color.hex('#1e1e1e'), parent=self.robot_root)
        self.emerg = Entity(model='cube', scale=(0.05*s, 0.02*s, 0.05*s), position=(0,0.64*s,0),
                            color=color.hex('#dc3232'), parent=self.robot_root)

    def _person(self):
        """Elderly person built from cubes — body + head, pose varies by state"""
        self.person_root = Entity(position=(*self.sim.person, 0))
        self.person_body = Entity(model='cube', scale=(0.20, 0.55, 0.20), position=(0,0.28,0),
                                  color=color.hex('#dc3232'), parent=self.person_root)
        self.person_head = Entity(model='cube', scale=(0.22, 0.22, 0.22), position=(0,0.72,0),
                                  color=color.hex('#ffb4a0'), parent=self.person_root)

    def _lights(self):
        DirectionalLight(parent=scene, rotation=(45,-30,0), color=Color(1,1,0.94,1))
        AmbientLight(color=Color(0.3,0.3,0.4,1))

    def sync(self):
        """Sync 3D entities to simulation state"""
        self.robot_root.position = (self.sim.robot[0], 0.30, self.sim.robot[1])
        self.robot_root.rotation_y = math.degrees(self.sim.robot_theta) - 90

        # ---- Person pose by state ----
        px, pz = self.sim.person[0], self.sim.person[1]
        state = self.sim.person_state

        if state == PersonState.FALLEN:
            # Flat on floor, red alert color
            self.person_root.position = (px, 0.05, pz)
            self.person_root.rotation_x = 0
            self.person_body.scale = (0.55, 0.10, 0.20)   # flat body
            self.person_body.position = (0, 0.05, 0)
            self.person_body.color = Color(1, 0.2, 0.2, 1)  # bright red
            self.person_head.position = (0, 0.05, 0.15)
            self.person_head.color = Color(1, 0.5, 0.4, 1)
        elif state == PersonState.LYING:
            # Lying flat on bed (horizontal)
            self.person_root.position = (px, 0.53, pz)
            self.person_root.rotation_x = 0
            self.person_body.scale = (0.55, 0.10, 0.20)
            self.person_body.position = (0, 0.05, 0)
            self.person_body.color = color.hex('#dc3232')
            self.person_head.position = (0, 0.05, 0.15)
            self.person_head.color = color.hex('#ffb4a0')
        elif state == PersonState.SITTING:
            # Sitting — shorter, wider body
            self.person_root.position = (px, 0.30, pz)  # sofa height
            self.person_root.rotation_x = 0
            self.person_body.scale = (0.30, 0.35, 0.20)
            self.person_body.position = (0, 0.18, 0)
            self.person_body.color = color.hex('#dc3232')
            self.person_head.position = (0, 0.45, 0)
            self.person_head.color = color.hex('#ffb4a0')
        else:
            # Standing (WALKING / IDLE)
            self.person_root.position = (px, 0, pz)
            self.person_root.rotation_x = 0
            self.person_body.scale = (0.20, 0.55, 0.20)
            self.person_body.position = (0, 0.28, 0)
            self.person_body.color = color.hex('#dc3232')
            self.person_head.position = (0, 0.72, 0)
            self.person_head.color = color.hex('#ffb4a0')

        # ---- LED color by mode ----
        mc = {PatrolMode.NORMAL: color.hex('#00ff00'), PatrolMode.FOLLOWING: color.hex('#ff8c00'),
              PatrolMode.EMERGENCY: color.hex('#ff0000'), PatrolMode.NIGHT: color.hex('#9632c8')}
        c = mc.get(self.sim.mode, color.hex('#00ff00'))
        if self.sim.mode == PatrolMode.EMERGENCY:
            a = 0.5 + 0.5*math.sin(time.time()*12)
            c = Color(1, a*0.2, a*0.2, 1)
        self.led.color = c; self.led2.color = c
        self.emerg.color = color.hex('#ff0000') if self.sim.mode == PatrolMode.EMERGENCY else color.hex('#dc3232')


# =============================================================================
# Main App
# =============================================================================
app = Ursina(borderless=False, title="ElderCare Guardian Robot - 3D Demo")
window.size = (1280, 720)
window.position = (100, 50)
window.color = Color(0.1, 0.1, 0.15, 1)
window.fps_counter.enabled = True

sim = Sim()
scene3d = Scene3D(sim)
scene3d.build()

# Path/trail containers
path_lines = Entity()
trail_lines = Entity()

# ── Multi-view Camera System ─────────────────────────────────────────
# V / F5-F8  to switch views
cam_mode = "free"        # free | top | follow_robot | follow_person
cam_smooth = Vec3(0, 0, 0)  # current smoothed position for lerp

editor_cam = EditorCamera(rotation=(30, -45, 0), zoom_speed=2)

def set_cam_view(mode):
    global cam_mode
    cam_mode = mode
    if mode == "free":
        editor_cam.enabled = True
    else:
        editor_cam.enabled = False
    print(f"[CAM] {mode}")

def update_camera():
    """Called every frame — smooth-follow for non-free views."""
    global cam_smooth
    target_pos = None
    target_look = None

    if cam_mode == "free":
        return  # EditorCamera handles itself

    elif cam_mode == "top":
        # Bird's-eye: high above center of apartment
        target_pos = Vec3(0, 14, 0)
        target_look = Vec3(0, 0, 0)

    elif cam_mode == "follow_robot":
        rx, rz = sim.robot[0], sim.robot[1]
        angle = sim.robot_theta
        # Behind and above robot
        behind_x = rx - math.sin(angle) * 3.5
        behind_z = rz - math.cos(angle) * 3.5
        target_pos = Vec3(behind_x, 3.2, behind_z)
        target_look = Vec3(rx, 0.8, rz)

    elif cam_mode == "follow_person":
        px, pz = sim.person[0], sim.person[1]
        # Slightly offset, looking at person
        target_pos = Vec3(px + 2.5, 3.0, pz + 2.5)
        target_look = Vec3(px, 0.6, pz)

    if target_pos is not None:
        # Smooth lerp
        cam_smooth = Vec3(
            cam_smooth.x + (target_pos.x - cam_smooth.x) * 0.08,
            cam_smooth.y + (target_pos.y - cam_smooth.y) * 0.08,
            cam_smooth.z + (target_pos.z - cam_smooth.z) * 0.08,
        )
        camera.position = cam_smooth
        if target_look is not None:
            camera.look_at(target_look)

# Init cam_smooth to a sensible starting position
cam_smooth = Vec3(3, 6, -4)

# HUD
hud_bg = Entity(model='quad', scale=(0.32, 0.56), position=(0.65, 0.18),
                parent=camera.ui, color=Color(0.06,0.06,0.12,0.85))
hud_title = Text("ElderCare Robot v3.0", position=(-0.60, 0.44), scale=1.4)
hud_lines = [Text("", position=(-0.60, 0.32-i*0.047), scale=0.85, color=color.gray) for i in range(9)]
alert_title = Text("Alert Log", position=(-0.60, -0.14), scale=1.05, color=color.yellow)
alert_lines = [Text("", position=(-0.60, -0.21-i*0.04), scale=0.72, color=color.red) for i in range(5)]
Text("1-4:Mode | V:View | F5-F8:Cam | Right-drag:Orbit | Scroll:Zoom | SPACE:Pause",
     position=(0,-0.48), scale=0.55, origin=(0,0), color=color.rgba(160,160,160,160))
diag_marker = Text("", position=(0.62,-0.45), scale=0.52, origin=(0,0), color=color.rgba(100,255,100,200))

paused = False; t_acc = 0.0

print("="*50)
print("  ElderCare Guardian Robot - 3D Demo")
print("="*50)
print("  SPACE:Pause | ESC:Quit | Mouse:Orbit/Pan/Zoom")
print("  1:Normal  2:Follow  3:Emergency  4:Night")
print("  Person daily routine: Sleep→Bathroom→Kitchen→TV→Sofa→...")
print()

def update():
    global t_acc, paused
    if paused: return
    dt = time.dt; t_acc += dt
    if t_acc >= 1/30: sim.update(t_acc); t_acc = 0.0
    scene3d.sync()
    update_camera()

    # Path/trail line updates (every 10 frames)
    if sim.step_n % 10 == 0:
        for e in path_lines.children: destroy(e)
        path_lines.children.clear()
        if sim.path and len(sim.path) > 1:
            for i in range(len(sim.path)-1):
                gy1,gx1 = sim.path[i]; gy2,gx2 = sim.path[i+1]
                wx1,wz1 = g2w(gx1,gy1); wx2,wz2 = g2w(gx2,gy2)
                dx,dz = wx2-wx1, wz2-wz1
                seg = max(math.hypot(dx,dz), 0.02)
                Entity(model='cube', scale=(0.03,0.006,seg),
                       position=((wx1+wx2)/2, 0.01, (wz1+wz2)/2),
                       rotation_y=math.degrees(math.atan2(dx,dz)),
                       color=Color(0.4,1,0.4,0.5), parent=path_lines)

        for e in trail_lines.children: destroy(e)
        trail_lines.children.clear()
        trail = list(sim.trail)
        if len(trail) > 1:
            step = max(1, len(trail)//200)
            for i in range(0, len(trail)-1, step):
                x1,z1 = trail[i]; x2,z2 = trail[min(i+step, len(trail)-1)]
                dx,dz = x2-x1, z2-z1
                seg = max(math.hypot(dx,dz), 0.02)
                Entity(model='cube', scale=(0.04,0.003,seg),
                       position=((x1+x2)/2, 0.002, (z1+z2)/2),
                       rotation_y=math.degrees(math.atan2(dx,dz)),
                       color=Color(0.2,1,0.2,0.35), parent=trail_lines)

    # HUD
    stats = sim.get_stats()
    items = [("Steps", f"{stats['step']}"), ("Mode", stats['mode']),
             ("Distance", f"{stats['dist']:.1f}m"), ("Path", f"{stats['path_len']}"),
             ("Fall", f"{stats['fall']}"), ("Fire", f"{stats['fire']}"),
             ("Cycles", f"{stats['cycles']}"),
             ("Person", stats.get('person_state', ''))]
    mode_colors = {"Normal Patrol": color.green, "Following": color.orange,
                   "Emergency!": color.red, "Night Mode": color.magenta}
    for i, (label, value) in enumerate(items):
        hud_lines[i].text = f"{label}: {value}"
        if label == "Mode":
            hud_lines[i].color = mode_colors.get(value, color.white)
        elif label == "Person":
            hud_lines[i].color = color.hex('#ffcc80')  # warm orange for activity
        else:
            hud_lines[i].color = color.white

    # Alert log
    for i in range(5):
        al = list(sim.alerts)
        if i < len(al):
            s, msg = al[-(i+1)]
            alert_lines[i].text = f"[{s}] {msg}"
            alert_lines[i].color = color.red if "FALL" in msg else color.orange
        else:
            alert_lines[i].text = ""

    # Diagnostic marker
    fps = int(1/time.dt) if time.dt > 0 else 0
    cam_labels = {"free": "Free", "top": "Top", "follow_robot": "Robot", "follow_person": "Person"}
    diag_marker.text = f"[{'PAUSED' if paused else 'LIVE'}] fps:{fps} step:{sim.step_n} cam:{cam_labels.get(cam_mode, cam_mode)}"

def input(key):
    global paused
    if key == 'space':
        paused = not paused
        print("[PAUSED]" if paused else "[RESUMED]")
    elif key == '1': sim.mode = PatrolMode.NORMAL; print("[MODE] Normal Patrol")
    elif key == '2': sim.mode = PatrolMode.FOLLOWING; print("[MODE] Following")
    elif key == '3': sim.mode = PatrolMode.EMERGENCY; print("[MODE] Emergency!")
    elif key == '4': sim.mode = PatrolMode.NIGHT; print("[MODE] Night Mode")
    elif key == 'escape':
        print(f"\n[Done] Steps:{sim.step_n} Fall:{sim.stats['fall']} Fire:{sim.stats['fire']}")
        application.quit()
    # Camera views
    elif key == 'v':
        # Cycle: free → top → follow_robot → follow_person → free
        order = ["free", "top", "follow_robot", "follow_person"]
        nxt = order[(order.index(cam_mode) + 1) % len(order)]
        set_cam_view(nxt)
    elif key == 'f5': set_cam_view("free")
    elif key == 'f6': set_cam_view("top")
    elif key == 'f7': set_cam_view("follow_robot")
    elif key == 'f8': set_cam_view("follow_person")

if __name__ == '__main__':
    app.run()
