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
# Procedural cylinder mesh (loaded lazily after Ursina init)
# =============================================================================
_cylinder_mesh = None

def get_cylinder_mesh():
    global _cylinder_mesh
    if _cylinder_mesh is not None:
        return _cylinder_mesh
    segments = 16
    radius = 0.5
    half_h = 0.5
    verts = []
    # top center, bottom center
    verts.append(Vec3(0, half_h, 0))
    verts.append(Vec3(0, -half_h, 0))
    # top ring, then bottom ring
    for i in range(segments):
        a = 2 * math.pi * i / segments
        verts.append(Vec3(radius * math.cos(a), half_h, radius * math.sin(a)))
    for i in range(segments):
        a = 2 * math.pi * i / segments
        verts.append(Vec3(radius * math.cos(a), -half_h, radius * math.sin(a)))
    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        ti, bi = 2 + i, 2 + segments + i
        tj, bj = 2 + j, 2 + segments + j
        tris.extend([(ti, 0, tj), (1, bj, bi), (ti, bi, tj), (tj, bi, bj)])
    _cylinder_mesh = Mesh(vertices=verts, triangles=tris, mode='triangle')
    return _cylinder_mesh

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
        self.stats = {"fall": 0, "fire": 0, "cycles": 0, "rescue": 0, "night_checks": 0}

        # Person state machine
        self.person = list(g2w(60, 50))      # center of living room
        self.person_state = PersonState.WALKING  # start walking immediately
        self.person_activity = "Starting daily routine"
        self.person_state_timer = 0
        self._last_fall = 0
        # Category 3 additions
        self._following_first_enter = False  # for proximity greeting
        self._night_is_stopped = False       # whether currently paused for night check
        self._fall_count_total = 0           # total falls (never resets)
        self._alert_escalated = False        # permanent FOLLOWING mode after 3+ falls
        self.rescue_active = False           # robot attending to fallen person
        self.rescue_timer = 0                # steps spent attending
        self._prev_mode = PatrolMode.NORMAL  # track mode transitions
        self.night_pause = 0                 # night patrol pause counter
        self._turn_lean = 0.0                # visual lean angle when turning
        self._dist = 999.0                    # cached distance to person
        self._build_map()
        self._build_schedule()
        self.schedule_idx = 1  # start with schedule[1] = walk to bathroom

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

            # Emergency rescue: robot close enough to attend to fallen person
            if self._dist < 1.0 and not self.rescue_active:
                self.rescue_active = True
                self.rescue_timer = 0
                self.alerts.append((self.step_n, "Robot attending to fallen person - rescue in progress."))

            if self.rescue_active:
                self.rescue_timer += 1
                if self.rescue_timer >= 150:
                    # Recovery accelerated by robot assistance
                    self.person_state = PersonState.IDLE
                    self.person_state_timer = 0
                    self.person_activity = "Recovered with robot assistance"
                    self.rescue_active = False
                    self.rescue_timer = 0
                    self.stats["rescue"] += 1
                    self.stats["cycles"] += 1
                    self.alerts.append((self.step_n, "RESCUE SUCCESS: Person recovered with robot assistance."))
                    if self.mode == PatrolMode.EMERGENCY:
                        self.mode = PatrolMode.FOLLOWING
            elif self.person_state_timer > 250:
                # Recover after a while (natural recovery)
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

        # --- Night patrol: pause every 200 steps for 40 steps ---
        if self.mode == PatrolMode.NIGHT:
            self.night_pause += 1
            if self.night_pause >= 200 and not self._night_is_stopped:
                self._night_is_stopped = True
                self.night_pause = 0
                self.stats["night_checks"] += 1
            if self._night_is_stopped and self.night_pause >= 40:
                self._night_is_stopped = False
                self.night_pause = 0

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
        # Night mode: slower
        if self.mode == PatrolMode.NIGHT:
            speed = min(speed, 0.6)
        # Night pause: stop (only in NIGHT mode — emergency overrides)
        if self.mode == PatrolMode.NIGHT and self._night_is_stopped:
            speed = 0.0
        # Rescue: stay with fallen person
        if self.rescue_active:
            speed = 0.0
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
                target_theta = math.atan2(dx2, dz2)
                angle_diff = target_theta - self.robot_theta
                # Normalize to [-pi, pi]
                while angle_diff > math.pi: angle_diff -= 2*math.pi
                while angle_diff < -math.pi: angle_diff += 2*math.pi
                turn_rate = 4.0 * dt
                self.robot_theta += max(-turn_rate, min(turn_rate, angle_diff))
                self._turn_lean = angle_diff * 0.12  # visual lean when turning
                spd = min(speed, d2)
                self.robot[0] += spd * math.sin(self.robot_theta)
                self.robot[1] += spd * math.cos(self.robot_theta)

        # =====================================================================
        # Category 3: Person-Robot Interactions
        # =====================================================================
        self._dist = math.hypot(
            self.person[0] - self.robot[0],
            self.person[1] - self.robot[1]
        )

        # --- Fall count accumulation ---
        if self.person_state == PersonState.FALLEN and self.person_state_timer == 1:
            self._fall_count_total += 1
            self.stats["fall"] = self._fall_count_total

        # --- Alert escalation: 3+ falls -> permanent FOLLOWING ---
        if self._fall_count_total >= 3 and not self._alert_escalated:
            self._alert_escalated = True
            self.alerts.append(
                (self.step_n, "ALERT: Multiple falls detected - continuous monitoring active")
            )
        # If escalated, prevent mode from returning to NORMAL
        if self._alert_escalated:
            if self.mode == PatrolMode.NORMAL:
                self.mode = PatrolMode.FOLLOWING

        # --- Proximity alert: entering FOLLOWING range ---
        if not self._following_first_enter and self._dist < 3.0 and self.mode != PatrolMode.EMERGENCY:
            self._following_first_enter = True
            self.alerts.append((self.step_n, "Robot now following elderly person"))

        # --- Mode transition alerts + night-state cleanup ---
        if self._prev_mode != self.mode:
            if self.mode == PatrolMode.EMERGENCY:
                self.alerts.append((self.step_n, f"EMERGENCY MODE activated. Distance to person: {self._dist:.1f}m"))
            # Clear night-pause state when exiting NIGHT mode (prevents stuck flags)
            if self._prev_mode == PatrolMode.NIGHT:
                self._night_is_stopped = False
                self.night_pause = 0
            self._prev_mode = self.mode

        # --- Emergency rescue: robot close to fallen person ---
        self._is_emergency_rescue = (
            self.mode == PatrolMode.EMERGENCY
            and self.person_state == PersonState.FALLEN
            and self._dist < 1.0
        )

        self.trail.append(tuple(self.robot))

    def get_stats(self):
        labels = {PatrolMode.NORMAL: "Normal Patrol", PatrolMode.FOLLOWING: "Following",
                  PatrolMode.EMERGENCY: "Emergency!", PatrolMode.NIGHT: "Night Mode"}
        dx, dz = self.person[0]-self.robot[0], self.person[1]-self.robot[1]
        return {"step": self.step_n, "mode": labels.get(self.mode, str(self.mode)),
                "dist": math.hypot(dx, dz), "fall": self.stats["fall"],
                "fire": self.stats["fire"], "cycles": self.stats["cycles"],
                "rescue": self.stats["rescue"], "night_checks": self.stats["night_checks"],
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
        self._details()

    def _floor(self):
        # Procedural wood plank texture
        try:
            from PIL import Image
            import numpy as np
            w, h = 256, 256
            tex = np.zeros((h, w, 4), dtype=np.uint8)
            base_r, base_g, base_b = 185, 142, 98
            rng = np.random.RandomState(42)
            for y in range(h):
                plank_y = y % 32
                if plank_y < 2:
                    tex[y, :] = [55, 35, 18, 255]
                else:
                    noise = rng.randint(-10, 10, (w, 3))
                    tex[y, :, :3] = np.clip([base_r, base_g, base_b] + noise, 0, 255)
                    tex[y, :, 3] = 255
            wood_tex = Texture(Image.fromarray(tex, 'RGBA'))
            Entity(model='plane', scale=(12, 1, 10), position=(0, 0, 0), texture=wood_tex)
        except Exception:
            Entity(model='plane', scale=(12, 1, 10), position=(0, 0, 0),
                   color=color.hex('#c8b896'), texture='white_cube')

    def _walls(self):
        h, t = 2.8, 0.12
        Entity(model='cube', scale=(12, h, t), position=(0, h/2, -5), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(12, h, t), position=(0, h/2, 5), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(t, h, 10), position=(-6, h/2, 0), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(t, h, 10), position=(6, h/2, 0), color=color.hex('#e8e2d8'))
        # Baseboard trim (darker strip at wall bottom)
        bh = 0.08
        Entity(model='cube', scale=(12, bh, t+0.01), position=(0, bh/2, -5), color=color.hex('#c8b8a8'))
        Entity(model='cube', scale=(12, bh, t+0.01), position=(0, bh/2, 5), color=color.hex('#c8b8a8'))
        Entity(model='cube', scale=(t+0.01, bh, 10), position=(-6, bh/2, 0), color=color.hex('#c8b8a8'))
        Entity(model='cube', scale=(t+0.01, bh, 10), position=(6, bh/2, 0), color=color.hex('#c8b8a8'))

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
        """Articulated robot model from cube/sphere primitives. All parts parented to self.robot_root."""
        self.robot_root = Entity(position=(*self.sim.robot, 0.30))
        S = 2.0  # master scale

        # -- Colors --
        CHASSIS   = color.hex('#3c3c3c')  # dark gray body
        BODY_PANEL = color.hex('#f0f0f5')  # off-white upper housing
        ACCENT    = color.hex('#4a6fa5')  # blue accent trim
        DARK      = color.hex('#1a1a1c')  # near-black (cameras/sensors)
        METAL     = color.hex('#7a7a80')  # brushed metal look
        WHEEL_COLOR = color.hex('#2a2a2a')
        IR_COLOR  = color.hex('#442266')  # deep purple for IR illuminators
        DISPLAY_COLOR = color.hex('#1a1a2e')  # dark blue-black screen

        # ---- BASE / CHASSIS ----
        # Bottom plate
        Entity(model='cube', scale=(0.48*S, 0.06*S, 0.60*S), position=(0, 0.03*S, 0),
               color=CHASSIS, parent=self.robot_root)
        # Main body box
        Entity(model='cube', scale=(0.40*S, 0.45*S, 0.50*S), position=(0, 0.28*S, 0),
               color=BODY_PANEL, parent=self.robot_root)
        # Top housing (slightly narrower)
        Entity(model='cube', scale=(0.32*S, 0.18*S, 0.38*S), position=(0, 0.58*S, 0),
               color=CHASSIS, parent=self.robot_root)

        # ---- Chamfer corner cubes (octagonal body look) ----
        chamfer_s = 0.06*S
        body_hx, body_hz = 0.20*S, 0.25*S
        for cx, cz in [(-body_hx + chamfer_s*0.4,  body_hz - chamfer_s*0.4),
                        ( body_hx - chamfer_s*0.4,  body_hz - chamfer_s*0.4),
                        (-body_hx + chamfer_s*0.4, -body_hz + chamfer_s*0.4),
                        ( body_hx - chamfer_s*0.4, -body_hz + chamfer_s*0.4)]:
            Entity(model='cube', scale=(chamfer_s, 0.43*S, 0.03*S),
                   position=(cx, 0.28*S, cz), rotation_y=45,
                   color=BODY_PANEL, parent=self.robot_root)

        # ---- NECK AND CAMERA GIMBAL HEAD ----
        # Neck: thin vertical cube, parented to root for rotation independence
        self.robot_neck = Entity(model='cube', scale=(0.06*S, 0.12*S, 0.06*S),
                                 position=(0, 0.70*S, 0), color=DARK, parent=self.robot_root)
        # Head container (rotates as child of neck or independently)
        self.robot_head = Entity(position=(0, 0.78*S, 0), parent=self.robot_root)
        # Main head sphere (camera dome)
        Entity(model='sphere', scale=(0.14*S, 0.14*S, 0.14*S),
               position=(0, 0, 0), color=DARK, parent=self.robot_head)
        # Lens detail: small flat cube on front of head
        Entity(model='cube', scale=(0.04*S, 0.02*S, 0.07*S),
               position=(0, -0.01*S, 0.07*S), color=color.hex('#334455'), parent=self.robot_head)
        # Lens ring: two small spheres flanking the lens
        Entity(model='sphere', scale=(0.025*S, 0.025*S, 0.025*S),
               position=(-0.03*S, 0.01*S, 0.05*S), color=color.hex('#aaccff'), parent=self.robot_head)
        Entity(model='sphere', scale=(0.025*S, 0.025*S, 0.025*S),
               position=(0.03*S, 0.01*S, 0.05*S), color=color.hex('#aaccff'), parent=self.robot_head)

        # ---- MECHANICAL ARM (right side, 2-segment) ----
        # Shoulder pivot point (parent to root)
        arm_root_y = 0.40*S; arm_root_x = 0.24*S
        self.robot_arm_upper = Entity(model='cube', scale=(0.05*S, 0.22*S, 0.05*S),
                                      position=(arm_root_x, arm_root_y, -0.02*S),
                                      color=METAL, parent=self.robot_root)
        # Elbow joint (sphere)
        elbow_y = arm_root_y - 0.22*S
        Entity(model='sphere', scale=(0.04*S, 0.04*S, 0.04*S),
               position=(arm_root_x, elbow_y, -0.02*S), color=DARK, parent=self.robot_root)
        # Forearm
        self.robot_arm_lower = Entity(model='cube', scale=(0.04*S, 0.20*S, 0.04*S),
                                      position=(arm_root_x, elbow_y - 0.10*S, -0.02*S),
                                      color=METAL, parent=self.robot_root)
        # Gripper: two small cubes at forearm tip
        gripper_y = elbow_y - 0.22*S
        self.robot_gripper_l = Entity(model='cube', scale=(0.015*S, 0.06*S, 0.04*S),
                                      position=(arm_root_x - 0.015*S, gripper_y, -0.02*S),
                                      color=ACCENT, parent=self.robot_root)
        self.robot_gripper_r = Entity(model='cube', scale=(0.015*S, 0.06*S, 0.04*S),
                                      position=(arm_root_x + 0.015*S, gripper_y, -0.02*S),
                                      color=ACCENT, parent=self.robot_root)

        # ---- WHEELS (4 wheel groups, each with 8-cube circular arrangement) ----
        wheel_radius = 0.14*S
        wheel_positions = [
            (-0.26*S, 0.08*S,  0.22*S),
            ( 0.26*S, 0.08*S,  0.22*S),
            (-0.26*S, 0.08*S, -0.22*S),
            ( 0.26*S, 0.08*S, -0.22*S),
        ]
        self.robot_wheels = []
        for i, (wx, wy, wz) in enumerate(wheel_positions):
            # Parent entity per wheel so rotation_x spin animates the whole group
            wheel_parent = Entity(position=(wx, wy, wz), parent=self.robot_root)
            # 8 thin cubes rotated 45deg apart around X axis to form a wheel cylinder
            for j in range(8):
                Entity(model='cube', scale=(0.04*S, 0.025*S, wheel_radius*0.88),
                       position=(0, 0, 0), rotation_x=j*45,
                       color=WHEEL_COLOR if j % 2 == 0 else color.hex('#3a3a3a'),
                       parent=wheel_parent)
            self.robot_wheels.append(wheel_parent)

        # ---- DISPLAY SCREEN (thin flat cube on front) ----
        self.robot_display = Entity(model='cube', scale=(0.24*S, 0.10*S, 0.01*S),
                                    position=(0, 0.32*S, 0.26*S), color=DISPLAY_COLOR,
                                    parent=self.robot_root)

        # ---- IR ILLUMINATORS (small colored cubes on front) ----
        self.robot_ir = []
        ir_positions = [
            (-0.08*S, 0.42*S, 0.23*S),
            ( 0.08*S, 0.42*S, 0.23*S),
            (-0.08*S, 0.22*S, 0.27*S),
            ( 0.08*S, 0.22*S, 0.27*S),
        ]
        for ipos in ir_positions:
            ir = Entity(model='cube', scale=(0.025*S, 0.025*S, 0.015*S),
                         position=ipos, color=IR_COLOR, parent=self.robot_root)
            self.robot_ir.append(ir)

        # ---- LED STRIPS ----
        self.robot_led_top = Entity(model='cube', scale=(0.32*S, 0.015*S, 0.05*S),
                                    position=(0, 0.62*S, 0.24*S),
                                    color=color.hex('#00ff00'), parent=self.robot_root)
        self.robot_led_bot = Entity(model='cube', scale=(0.05*S, 0.015*S, 0.32*S),
                                    position=(0, 0.62*S, 0.24*S),
                                    color=color.hex('#00ff00'), parent=self.robot_root)

        # ---- EMERGENCY BEACON (top sphere) ----
        self.robot_beacon = Entity(model='sphere', scale=(0.06*S, 0.06*S, 0.06*S),
                                   position=(0, 0.88*S, 0), color=color.hex('#dc3232'),
                                   parent=self.robot_root)

        # ---- Bumper strip (front bottom, 5 cubes in slight arc) ----
        bumper_y, bumper_base_z = 0.08*S, 0.31*S
        for i in range(5):
            t = (i - 2) / 2.0  # -1.0 .. 1.0
            bx = t * 0.15*S
            bz = bumper_base_z + abs(t) * 0.02*S  # slight forward arc at edges
            Entity(model='cube', scale=(0.06*S, 0.03*S, 0.025*S),
                   position=(bx, bumper_y, bz), color=ACCENT, parent=self.robot_root)

        # ---- Antenna (top) ----
        Entity(model='cube', scale=(0.012*S, 0.08*S, 0.012*S),
               position=(0, 0.92*S, -0.05*S), color=METAL, parent=self.robot_root)
        Entity(model='sphere', scale=(0.02*S, 0.02*S, 0.02*S),
               position=(0, 0.97*S, -0.05*S), color=color.hex('#ff4444'), parent=self.robot_root)

        # ---- LiDAR spinner (small spinning sensor atop head) ----
        self.robot_lidar = Entity(model='cube', scale=(0.03*S, 0.01*S, 0.03*S),
                                  position=(0, 0.86*S, 0.04*S), color=color.hex('#3366cc'),
                                  parent=self.robot_root)

    def _person(self):
        """Elderly person — low-poly humanoid from sphere/cylinder primitives"""
        self.person_root = Entity(position=(*self.sim.person, 0))

        # Colors for elderly person
        SKIN  = color.hex('#e8b896')     # warm skin tone
        HAIR  = color.hex('#c8c8d0')     # silver-gray hair
        SHIRT = color.hex('#6878a8')     # blue-gray top
        PANTS = color.hex('#5a4a3a')     # brown trousers
        SHOE  = color.hex('#3a2a1a')     # dark brown shoes
        STICK = color.hex('#8b6b3f')     # wooden walking stick

        S = 2.0  # overall scale (match robot scale)

        # ---- Torso ----
        self.p_torso = Entity(model='cube', scale=(0.16*S, 0.38*S, 0.13*S),
                              position=(0, 0.48*S, 0), color=SHIRT, parent=self.person_root)

        # ---- Shoulder pads ----
        self.p_shoulder_l = Entity(model='cube', scale=(0.055*S, 0.04*S, 0.04*S),
                                    position=(-0.09*S, 0.66*S, 0), color=SHIRT, parent=self.person_root)
        self.p_shoulder_r = Entity(model='cube', scale=(0.055*S, 0.04*S, 0.04*S),
                                    position=(0.09*S, 0.66*S, 0), color=SHIRT, parent=self.person_root)
        # ---- Belt line ----
        self.p_belt = Entity(model='cube', scale=(0.17*S, 0.02*S, 0.14*S),
                              position=(0, 0.30*S, 0), color=color.hex('#3a2a1a'), parent=self.person_root)

        # ---- Head (sphere) + gray hair ----
        self.p_head = Entity(model='sphere', scale=(0.14*S, 0.16*S, 0.12*S),
                             position=(0, 0.76*S, 0), color=SKIN, parent=self.person_root)
        self.p_hair = Entity(model='sphere', scale=(0.15*S, 0.05*S, 0.13*S),
                             position=(0, 0.84*S, 0.005*S), color=HAIR, parent=self.person_root)

        # ---- Face details ----
        self.p_eye_l = Entity(model='sphere', scale=(0.016*S, 0.016*S, 0.016*S),
                               position=(-0.025*S, 0.78*S, 0.055*S), color=color.hex('#1a1a1a'),
                               parent=self.person_root)
        self.p_eye_r = Entity(model='sphere', scale=(0.016*S, 0.016*S, 0.016*S),
                               position=(0.025*S, 0.78*S, 0.055*S), color=color.hex('#1a1a1a'),
                               parent=self.person_root)
        self.p_nose = Entity(model='cube', scale=(0.010*S, 0.012*S, 0.016*S),
                              position=(0, 0.76*S, 0.065*S), color=color.hex('#d4a078'),
                              parent=self.person_root)
        # ---- V-shaped collar ----
        self.p_collar = Entity(model='cube', scale=(0.09*S, 0.02*S, 0.07*S),
                                position=(0, 0.64*S, 0.07*S), color=color.hex('#ddeeff'),
                                parent=self.person_root)

        # ---- Arms ----
        self.p_l_arm = Entity(model='cube', scale=(0.04*S, 0.28*S, 0.04*S),
                              position=(-0.10*S, 0.48*S, 0), color=SHIRT, parent=self.person_root)
        self.p_r_arm = Entity(model='cube', scale=(0.04*S, 0.28*S, 0.04*S),
                              position=(0.10*S, 0.48*S, 0), color=SHIRT, parent=self.person_root)
        # Hands
        self.p_l_hand = Entity(model='sphere', scale=(0.035*S, 0.035*S, 0.035*S),
                               position=(-0.10*S, 0.26*S, 0), color=SKIN, parent=self.person_root)
        self.p_r_hand = Entity(model='sphere', scale=(0.035*S, 0.035*S, 0.035*S),
                               position=(0.10*S, 0.26*S, 0), color=SKIN, parent=self.person_root)
        # Elbow joints
        self.p_elbow_l = Entity(model='sphere', scale=(0.028*S, 0.028*S, 0.028*S),
                                 position=(-0.10*S, 0.36*S, 0), color=SKIN, parent=self.person_root)
        self.p_elbow_r = Entity(model='sphere', scale=(0.028*S, 0.028*S, 0.028*S),
                                 position=(0.10*S, 0.36*S, 0), color=SKIN, parent=self.person_root)
        # Finger cubes (3 per hand)
        self.p_fingers_l = []
        self.p_fingers_r = []
        for fi in range(3):
            fx = -0.10*S + (fi - 1) * 0.013*S
            f = Entity(model='cube', scale=(0.009*S, 0.022*S, 0.008*S),
                       position=(fx, 0.22*S, 0), color=SKIN, parent=self.person_root)
            self.p_fingers_l.append(f)
        for fi in range(3):
            fx = 0.10*S + (fi - 1) * 0.013*S
            f = Entity(model='cube', scale=(0.009*S, 0.022*S, 0.008*S),
                       position=(fx, 0.22*S, 0), color=SKIN, parent=self.person_root)
            self.p_fingers_r.append(f)

        # ---- Legs ----
        self.p_l_leg = Entity(model='cube', scale=(0.05*S, 0.32*S, 0.05*S),
                              position=(-0.05*S, 0.12*S, 0), color=PANTS, parent=self.person_root)
        self.p_r_leg = Entity(model='cube', scale=(0.05*S, 0.32*S, 0.05*S),
                              position=(0.05*S, 0.12*S, 0), color=PANTS, parent=self.person_root)
        # Knee joints
        self.p_knee_l = Entity(model='sphere', scale=(0.028*S, 0.028*S, 0.028*S),
                                position=(-0.05*S, -0.04*S, 0), color=color.hex('#d4a078'),
                                parent=self.person_root)
        self.p_knee_r = Entity(model='sphere', scale=(0.028*S, 0.028*S, 0.028*S),
                                position=(0.05*S, -0.04*S, 0), color=color.hex('#d4a078'),
                                parent=self.person_root)
        # Feet
        self.p_l_foot = Entity(model='cube', scale=(0.06*S, 0.03*S, 0.10*S),
                               position=(-0.05*S, -0.05*S, 0.03*S), color=SHOE, parent=self.person_root)
        self.p_r_foot = Entity(model='cube', scale=(0.06*S, 0.03*S, 0.10*S),
                               position=(0.05*S, -0.05*S, 0.03*S), color=SHOE, parent=self.person_root)
        # Toe blocks
        self.p_toe_l = Entity(model='cube', scale=(0.05*S, 0.02*S, 0.04*S),
                               position=(-0.05*S, -0.065*S, 0.10*S), color=color.hex('#1a0a00'),
                               parent=self.person_root)
        self.p_toe_r = Entity(model='cube', scale=(0.05*S, 0.02*S, 0.04*S),
                               position=(0.05*S, -0.065*S, 0.10*S), color=color.hex('#1a0a00'),
                               parent=self.person_root)

        # ---- Walking stick ----
        self.p_stick = Entity(model='cube', scale=(0.012*S, 0.50*S, 0.012*S),
                              position=(0.12*S, 0.15*S, 0.05*S), color=STICK, parent=self.person_root)
        # Walking stick handle (perpendicular cube at top)
        self.p_stick_handle = Entity(model='cube', scale=(0.06*S, 0.012*S, 0.012*S),
                                      position=(0.12*S, 0.40*S, 0.05*S), color=STICK,
                                      parent=self.person_root)

        # Track all parts for pose updates (includes all new visible parts)
        self._person_parts = [self.p_torso, self.p_head, self.p_hair,
                              self.p_l_arm, self.p_r_arm, self.p_l_hand, self.p_r_hand,
                              self.p_l_leg, self.p_r_leg, self.p_l_foot, self.p_r_foot, self.p_stick,
                              self.p_shoulder_l, self.p_shoulder_r, self.p_belt,
                              self.p_eye_l, self.p_eye_r, self.p_nose, self.p_collar,
                              self.p_elbow_l, self.p_elbow_r,
                              self.p_knee_l, self.p_knee_r,
                              self.p_toe_l, self.p_toe_r,
                              self.p_stick_handle,
                              *self.p_fingers_l, *self.p_fingers_r]

    def _lights(self):
        # Main directional light with shadows (simulates sun through windows)
        self.sun = DirectionalLight(parent=scene, rotation=(45, -30, 0),
                                     color=Color(1, 0.98, 0.92, 1), shadows=True)
        # Fill light from opposite side for depth
        DirectionalLight(parent=scene, rotation=(20, 150, 0),
                         color=Color(0.35, 0.35, 0.45, 1), shadows=False)
        # Ambient to prevent pure black shadows
        AmbientLight(color=Color(0.22, 0.22, 0.30, 1))

    def _details(self):
        """Add visual scene details: windows, lights, rugs, decorations."""

        def _make_window(wx, wy, wz, ww=1.2, wh=0.9):
            """Helper: semi-transparent window with dark frame."""
            Entity(model='cube', scale=(ww, wh, 0.02), position=(wx, wy, wz),
                   color=Color(0.4, 0.6, 0.9, 0.3))
            ft = 0.04
            Entity(model='cube', scale=(ww+ft*2, ft, ft), position=(wx, wy+wh/2, wz),
                   color=color.hex('#5a4a3a'))
            Entity(model='cube', scale=(ww+ft*2, ft, ft), position=(wx, wy-wh/2, wz),
                   color=color.hex('#5a4a3a'))
            Entity(model='cube', scale=(ft, wh, ft), position=(wx-ww/2, wy, wz),
                   color=color.hex('#5a4a3a'))
            Entity(model='cube', scale=(ft, wh, ft), position=(wx+ww/2, wy, wz),
                   color=color.hex('#5a4a3a'))

        def _make_ceiling_light(lx, lz):
            """Helper: hanging ceiling light panel."""
            Entity(model='cube', scale=(0.04, 0.3, 0.04), position=(lx, 2.65, lz),
                   color=color.hex('#888888'))
            Entity(model='cube', scale=(0.8, 0.04, 0.5), position=(lx, 2.75, lz),
                   color=color.hex('#fffef5'))

        def _make_picture(px, py, pz, pw=0.5, ph=0.4, pic_color=None):
            """Helper: picture frame on wall."""
            if pic_color is None:
                pic_color = color.hex('#8aaccc')
            Entity(model='cube', scale=(pw+0.1, ph+0.1, 0.02), position=(px, py, pz),
                   color=color.hex('#3a2a1a'))
            Entity(model='cube', scale=(pw, ph, 0.03), position=(px, py, pz-0.005),
                   color=pic_color)

        # ---- Windows ----
        _make_window(-1.5, 1.6, 4.99, 1.2, 0.9)   # Living room north
        _make_window(4.0, 1.6, 4.99, 1.0, 0.8)     # Bedroom north
        _make_window(5.99, 1.6, 2.0, 0.9, 0.8)     # Kitchen east

        # ---- Ceiling lights ----
        _make_ceiling_light(0, 0)         # Living room
        _make_ceiling_light(2.5, 2.5)     # Kitchen
        _make_ceiling_light(4.5, -2.0)    # Bedroom

        # ---- Rugs ----
        Entity(model='cube', scale=(3.0, 0.003, 2.0), position=(0, 0.004, 0),
               color=Color(0.65, 0.15, 0.12, 0.85))
        Entity(model='cube', scale=(2.0, 0.003, 1.5), position=(4.5, 0.004, -1.0),
               color=Color(0.2, 0.3, 0.55, 0.8))

        # ---- Picture frames ----
        _make_picture(-1.5, 2.0, -4.99, 0.5, 0.4, color.hex('#8aaccc'))
        _make_picture(1.0, 2.2, -4.99, 0.4, 0.35, color.hex('#ccaa8a'))
        _make_picture(4.5, 2.0, -4.99, 0.4, 0.35, color.hex('#aaccaa'))

        # ---- Potted plant ----
        px, pz = -4.5, -3.5
        Entity(model='cube', scale=(0.3, 0.4, 0.3), position=(px, 0.2, pz),
               color=color.hex('#8b5a3c'))
        for ox, oy, oz in [(0, 0.4, 0), (0.1, 0.35, 0.05), (-0.08, 0.38, -0.06),
                            (0.05, 0.42, -0.03), (-0.05, 0.44, 0.04)]:
            Entity(model='sphere', scale=(0.12, 0.12, 0.12),
                   position=(px+ox, pz+oz, 0.4+oy), color=color.hex('#3a7a3a'))

        # ---- Coffee table ----
        cx, cz = -0.5, -1.5
        Entity(model='cube', scale=(1.2, 0.04, 0.7), position=(cx, 0.42, cz),
               color=color.hex('#b49678'))
        for lx, lz in [(-0.5, -0.25), (0.5, -0.25), (-0.5, 0.25), (0.5, 0.25)]:
            Entity(model='cube', scale=(0.06, 0.4, 0.06), position=(cx+lx, 0.2, cz+lz),
                   color=color.hex('#5a3c1e'))

        # ---- TV + stand ----
        tvx, tvz = 1.5, -4.85
        Entity(model='cube', scale=(1.4, 0.5, 0.4), position=(tvx, 0.25, tvz),
               color=color.hex('#3a3028'))
        Entity(model='cube', scale=(1.3, 0.8, 0.02), position=(tvx, 0.8, tvz+0.01),
               color=color.hex('#222222'))
        Entity(model='cube', scale=(1.2, 0.7, 0.03), position=(tvx, 0.8, tvz+0.02),
               color=color.hex('#111111'))

        # ---- Doorway threshold strips ----
        for dx, dz in [g2w(60, 30), g2w(60, 50), g2w(60, 60)]:
            Entity(model='cube', scale=(0.8, 0.006, 0.12), position=(dx, 0.005, dz),
                   color=color.hex('#8b7355'))

    def sync(self):
        """Sync 3D entities to simulation state"""
        self._sync_robot()

        # ---- Person pose by state ----
        px, pz = self.sim.person[0], self.sim.person[1]
        state = self.sim.person_state
        S = 2.0

        # Helper: reset all parts to default standing pose
        def _reset_parts():
            self.person_root.rotation_x = 0
            self.p_torso.scale = (0.16*S, 0.38*S, 0.13*S)
            self.p_torso.position = (0, 0.48*S, 0)
            self.p_torso.rotation_x = 0
            self.p_torso.color = color.hex('#6878a8')
            self.p_head.position = (0, 0.76*S, 0)
            self.p_head.scale = (0.14*S, 0.16*S, 0.12*S)
            self.p_head.color = color.hex('#e8b896')
            self.p_hair.position = (0, 0.84*S, 0.005*S)
            self.p_hair.color = color.hex('#c8c8d0')
            for a in [self.p_l_arm, self.p_r_arm]:
                a.scale = (0.04*S, 0.28*S, 0.04*S); a.color = color.hex('#6878a8')
            self.p_l_arm.position = (-0.10*S, 0.48*S, 0)
            self.p_r_arm.position = (0.10*S, 0.48*S, 0)
            self.p_l_hand.position = (-0.10*S, 0.26*S, 0)
            self.p_r_hand.position = (0.10*S, 0.26*S, 0)
            for lg in [self.p_l_leg, self.p_r_leg]:
                lg.scale = (0.05*S, 0.32*S, 0.05*S); lg.color = color.hex('#5a4a3a')
            self.p_l_leg.position = (-0.05*S, 0.12*S, 0)
            self.p_r_leg.position = (0.05*S, 0.12*S, 0)
            self.p_l_foot.position = (-0.05*S, -0.05*S, 0.03*S)
            self.p_r_foot.position = (0.05*S, -0.05*S, 0.03*S)
            # New decorative parts
            self.p_shoulder_l.position = (-0.09*S, 0.66*S, 0)
            self.p_shoulder_r.position = (0.09*S, 0.66*S, 0)
            self.p_belt.position = (0, 0.30*S, 0)
            self.p_eye_l.position = (-0.025*S, 0.78*S, 0.055*S)
            self.p_eye_r.position = (0.025*S, 0.78*S, 0.055*S)
            self.p_nose.position = (0, 0.76*S, 0.065*S)
            self.p_collar.position = (0, 0.64*S, 0.07*S)
            self.p_elbow_l.position = (-0.10*S, 0.36*S, 0)
            self.p_elbow_r.position = (0.10*S, 0.36*S, 0)
            self.p_knee_l.position = (-0.05*S, -0.04*S, 0)
            self.p_knee_r.position = (0.05*S, -0.04*S, 0)
            self.p_toe_l.position = (-0.05*S, -0.065*S, 0.10*S)
            self.p_toe_r.position = (0.05*S, -0.065*S, 0.10*S)
            self.p_stick_handle.position = (0.12*S, 0.40*S, 0.05*S)
            # Fingers
            for fi in range(3):
                fx_l = -0.10*S + (fi - 1) * 0.013*S
                fx_r = 0.10*S + (fi - 1) * 0.013*S
                self.p_fingers_l[fi].position = (fx_l, 0.22*S, 0)
                self.p_fingers_r[fi].position = (fx_r, 0.22*S, 0)
            # Show all decorative parts
            for p in [self.p_shoulder_l, self.p_shoulder_r, self.p_belt,
                       self.p_eye_l, self.p_eye_r, self.p_nose, self.p_collar,
                       self.p_elbow_l, self.p_elbow_r,
                       self.p_knee_l, self.p_knee_r,
                       self.p_toe_l, self.p_toe_r,
                       self.p_stick_handle]:
                p.visible = True
            for fl in self.p_fingers_l + self.p_fingers_r:
                fl.visible = True
            self.p_stick.visible = True

        def _hide_parts():
            for p in self._person_parts:
                p.visible = False

        def _show_parts():
            for p in self._person_parts:
                p.visible = True

        if state == PersonState.FALLEN:
            # Flat on floor, red alert — splayed limbs
            _show_parts()
            self.person_root.position = (px, 0.02, pz)
            self.person_root.rotation_x = 0
            # Torso flat
            self.p_torso.scale = (0.40*S, 0.06*S, 0.16*S)
            self.p_torso.position = (0, 0.03*S, 0)
            self.p_torso.color = Color(1, 0.2, 0.2, 1)
            # Head to the side
            self.p_head.position = (-0.06*S, 0.03*S, 0.10*S)
            self.p_head.color = Color(1, 0.5, 0.4, 1)
            self.p_hair.position = (-0.06*S, 0.03*S, 0.17*S)
            # Arms splayed
            self.p_l_arm.scale = (0.04*S, 0.25*S, 0.04*S)
            self.p_l_arm.position = (-0.25*S, 0.03*S, 0)
            self.p_r_arm.scale = (0.04*S, 0.25*S, 0.04*S)
            self.p_r_arm.position = (0.25*S, 0.03*S, 0)
            self.p_l_hand.position = (-0.38*S, 0.03*S, 0)
            self.p_r_hand.position = (0.38*S, 0.03*S, 0)
            # Legs splayed
            self.p_l_leg.position = (-0.10*S, -0.08*S, -0.10*S)
            self.p_r_leg.position = (0.10*S, -0.08*S, -0.10*S)
            self.p_l_foot.position = (-0.10*S, -0.24*S, -0.10*S)
            self.p_r_foot.position = (0.10*S, -0.24*S, -0.10*S)
            self.p_stick.visible = False
            # Hide decorative parts when fallen
            for dp in [self.p_shoulder_l, self.p_shoulder_r, self.p_belt,
                        self.p_eye_l, self.p_eye_r, self.p_nose, self.p_collar,
                        self.p_elbow_l, self.p_elbow_r,
                        self.p_knee_l, self.p_knee_r,
                        self.p_toe_l, self.p_toe_r,
                        self.p_stick_handle]:
                dp.visible = False
            for fl in self.p_fingers_l + self.p_fingers_r:
                fl.visible = False

        elif state == PersonState.LYING:
            # Lying on bed — horizontal, relaxed
            _show_parts()
            self.person_root.position = (px, 0.53, pz)
            self.person_root.rotation_x = 0
            self.p_torso.scale = (0.45*S, 0.07*S, 0.16*S)
            self.p_torso.position = (0, 0.04*S, 0)
            self.p_head.position = (-0.01*S, 0.04*S, 0.10*S)
            self.p_hair.position = (-0.01*S, 0.04*S, 0.17*S)
            # Arms at sides
            self.p_l_arm.position = (-0.22*S, 0.04*S, 0)
            self.p_l_hand.position = (-0.35*S, 0.04*S, 0)
            self.p_r_arm.position = (0.22*S, 0.04*S, 0)
            self.p_r_hand.position = (0.35*S, 0.04*S, 0)
            self.p_l_leg.position = (-0.06*S, -0.10*S, -0.08*S)
            self.p_r_leg.position = (0.06*S, -0.10*S, -0.08*S)
            self.p_l_foot.position = (-0.06*S, -0.26*S, -0.08*S)
            self.p_r_foot.position = (0.06*S, -0.26*S, -0.08*S)
            self.p_stick.visible = False
            # Hide decorative parts when lying down
            for dp in [self.p_shoulder_l, self.p_shoulder_r, self.p_belt,
                        self.p_eye_l, self.p_eye_r, self.p_nose, self.p_collar,
                        self.p_elbow_l, self.p_elbow_r,
                        self.p_knee_l, self.p_knee_r,
                        self.p_toe_l, self.p_toe_r,
                        self.p_stick_handle]:
                dp.visible = False
            for fl in self.p_fingers_l + self.p_fingers_r:
                fl.visible = False

        elif state == PersonState.SITTING:
            # Sitting on sofa/chair
            _show_parts()
            self.person_root.position = (px, 0.30, pz)
            self.person_root.rotation_x = 0
            # Torso shortened
            self.p_torso.scale = (0.22*S, 0.25*S, 0.16*S)
            self.p_torso.position = (0, 0.33*S, 0)
            # Head lower
            self.p_head.position = (0, 0.56*S, 0)
            self.p_hair.position = (0, 0.64*S, 0.005*S)
            # Arms resting on lap/knees
            self.p_l_arm.position = (-0.14*S, 0.28*S, 0.06*S)
            self.p_l_hand.position = (-0.18*S, 0.18*S, 0.08*S)
            self.p_r_arm.position = (0.14*S, 0.28*S, 0.06*S)
            self.p_r_hand.position = (0.18*S, 0.18*S, 0.08*S)
            # Legs shortened (bent at knees)
            for lg in [self.p_l_leg, self.p_r_leg]:
                lg.scale = (0.06*S, 0.15*S, 0.06*S)
            self.p_l_leg.position = (-0.08*S, 0.10*S, 0)
            self.p_r_leg.position = (0.08*S, 0.10*S, 0)
            self.p_l_foot.position = (-0.08*S, 0.01*S, 0.05*S)
            self.p_r_foot.position = (0.08*S, 0.01*S, 0.05*S)
            self.p_stick.visible = True
            # Adjust decorative parts for sitting pose
            sit_head_y = 0.56*S; sit_torso_y = 0.33*S
            self.p_shoulder_l.position = (-0.09*S, sit_torso_y + 0.22*S, 0.03*S)
            self.p_shoulder_r.position = (0.09*S, sit_torso_y + 0.22*S, 0.03*S)
            self.p_belt.position = (0, sit_torso_y - 0.08*S, 0)
            self.p_collar.position = (0, sit_head_y + 0.06*S, 0.06*S)
            self.p_eye_l.position = (-0.025*S, sit_head_y + 0.02*S, 0.055*S)
            self.p_eye_r.position = (0.025*S, sit_head_y + 0.02*S, 0.055*S)
            self.p_nose.position = (0, sit_head_y, 0.065*S)
            self.p_elbow_l.position = (-0.14*S, 0.28*S, 0.06*S)
            self.p_elbow_r.position = (0.14*S, 0.28*S, 0.06*S)
            self.p_knee_l.position = (-0.07*S, 0.08*S, 0.02*S)
            self.p_knee_r.position = (0.07*S, 0.08*S, 0.02*S)
            self.p_toe_l.position = (-0.08*S, -0.01*S, 0.09*S)
            self.p_toe_r.position = (0.08*S, -0.01*S, 0.09*S)
            self.p_stick_handle.position = (0.12*S, 0.40*S, 0.05*S)
            for fi in range(3):
                self.p_fingers_l[fi].position = (-0.18*S + (fi - 1) * 0.013*S, 0.18*S, 0.08*S)
                self.p_fingers_r[fi].position = (0.18*S + (fi - 1) * 0.013*S, 0.18*S, 0.08*S)
            for dp in [self.p_shoulder_l, self.p_shoulder_r, self.p_belt,
                        self.p_collar, self.p_eye_l, self.p_eye_r, self.p_nose,
                        self.p_elbow_l, self.p_elbow_r, self.p_knee_l, self.p_knee_r,
                        self.p_toe_l, self.p_toe_r, self.p_stick_handle]:
                dp.visible = True
            for fl in self.p_fingers_l + self.p_fingers_r:
                fl.visible = True

        else:
            # Standing (WALKING / IDLE) — default pose
            _show_parts()
            _reset_parts()
            self.person_root.position = (px, 0, pz)
            # Slight forward hunch for elderly look
            self.p_torso.rotation_x = -5
            self.p_head.position = (0, 0.76*S, -0.02*S)
            self.p_hair.position = (0, 0.84*S, -0.015*S)
            # Gentle walking bob
            if state == PersonState.WALKING:
                t = time.time()
                cycle = math.sin(t * 4)  # slower elderly pace
                # Double-bounce vertical bob
                bob = 0.025 * abs(cycle) * S
                self.person_root.y = bob
                # Torso twist
                self.p_torso.rotation_y = 3 * cycle
                # Arm swing
                swing = 0.07 * cycle * S
                self.p_l_arm.position = (-0.10*S, 0.48*S, swing)
                self.p_r_arm.position = (0.10*S, 0.48*S, -swing)
                self.p_l_hand.position = (-0.10*S, 0.26*S, swing * 1.4)
                self.p_r_hand.position = (0.10*S, 0.26*S, -swing * 1.4)
                # Leg alternating (phase offset from arms)
                leg_phase = math.sin(t * 4 + 0.3)
                leg_swing = 0.05 * leg_phase * S
                self.p_l_leg.position = (-0.05*S, 0.12*S, leg_swing)
                self.p_r_leg.position = (0.05*S, 0.12*S, -leg_swing)
                # Foot lift during swing phase
                self.p_l_foot.position = (-0.05*S, -0.05*S + max(0, leg_swing*0.3), 0.03*S + leg_swing*0.5)
                self.p_r_foot.position = (0.05*S, -0.05*S + max(0, -leg_swing*0.3), 0.03*S - leg_swing*0.5)
                self.p_stick.visible = True
            elif state == PersonState.IDLE:
                t = time.time()
                # Breathing: subtle torso scale oscillation
                self.p_torso.scale_y = 0.38*S + 0.005 * math.sin(t * 1.5) * S
                # Subtle weight shift
                self.person_root.rotation_z = 0.5 * math.sin(t * 0.7)
                # Slow head turn
                self.p_head.rotation_y = 15 * math.sin(t * 0.3)
                self.p_stick.visible = True
            else:
                self.p_stick.visible = False

        self._interaction_effects()

    def _interaction_effects(self):
        """Visual effects for person-robot interactions."""
        t = time.time()
        mode = self.sim.mode
        S = 2.0

        # Emergency: flash robot body slightly red via neck and arm tint
        if mode == PatrolMode.EMERGENCY:
            flash = 0.5 + 0.5 * math.sin(t * 10)
            if hasattr(self, 'robot_neck'):
                self.robot_neck.color = Color(0.6 + flash * 0.4, flash * 0.15, flash * 0.15, 1)
            if hasattr(self, 'robot_arm_upper'):
                self.robot_arm_upper.color = Color(0.6 + flash * 0.4, flash * 0.2, flash * 0.2, 1)
            if hasattr(self, 'robot_arm_lower'):
                self.robot_arm_lower.color = Color(0.6 + flash * 0.4, flash * 0.2, flash * 0.2, 1)

        # Rescue active: overwrite beacon to steady green for success indication
        if getattr(self.sim, 'rescue_active', False):
            if hasattr(self, 'robot_beacon'):
                self.robot_beacon.color = Color(0.1, 1.0, 0.2, 1)

    def _sync_robot(self):
        """Handle ALL robot visual updates: position, animations, LEDs, display, etc."""
        t = time.time()
        mode = self.sim.mode
        S = 2.0

        # ---- Robot root position & rotation ----
        self.robot_root.position = (self.sim.robot[0], 0.30, self.sim.robot[1])
        self.robot_root.rotation_y = math.degrees(self.sim.robot_theta)
        # Turning lean (subtle tilt toward turn direction)
        lean = getattr(self.sim, '_turn_lean', 0.0)
        self.robot_root.rotation_z = lean * 0.5

        # ---- LiDAR spinner (continuous rotation atop head) ----
        if hasattr(self, 'robot_lidar'):
            self.robot_lidar.rotation_y += 120 * time.dt

        # ---- Wheel spin animation ----
        if not hasattr(self, '_last_robot_pos'):
            self._last_robot_pos = (self.sim.robot[0], self.sim.robot[1])
            self._wheel_angle = 0.0
        dx_r = self.sim.robot[0] - self._last_robot_pos[0]
        dz_r = self.sim.robot[1] - self._last_robot_pos[1]
        robot_speed = math.hypot(dx_r, dz_r)
        self._last_robot_pos = (self.sim.robot[0], self.sim.robot[1])
        WHEEL_CIRCUM = 0.14 * S * math.pi
        self._wheel_angle += (robot_speed / WHEEL_CIRCUM) * math.pi if robot_speed > 0.001 else 0
        for w in self.robot_wheels:
            w.rotation_x = math.degrees(self._wheel_angle)

        # ---- Head movement ----
        if mode == PatrolMode.NORMAL:
            # Pan left-right using sin oscillation, 25 degrees
            scan_angle = 25 * math.sin(t * 0.8)
            self.robot_head.rotation_y = scan_angle
        elif mode == PatrolMode.NIGHT:
            # Slow wide scan
            scan_angle = 40 * math.sin(t * 0.4)
            self.robot_head.rotation_y = scan_angle
        elif mode in (PatrolMode.FOLLOWING, PatrolMode.EMERGENCY):
            # Face the person
            dx_p = self.sim.person[0] - self.sim.robot[0]
            dz_p = self.sim.person[1] - self.sim.robot[1]
            angle_to_person = math.degrees(math.atan2(dx_p, dz_p))
            robot_yaw = math.degrees(self.sim.robot_theta)
            head_relative = angle_to_person - robot_yaw
            head_relative = max(-60, min(60, head_relative))
            current_h = self.robot_head.rotation_y if hasattr(self.robot_head, 'rotation_y') else 0.0
            self.robot_head.rotation_y = current_h + (head_relative - current_h) * 0.1

        # ---- Arm animation ----
        dist = getattr(self.sim, '_dist', 999.0)
        if mode == PatrolMode.EMERGENCY:
            if dist < 1.0:
                # Near person (<1m): extend arm forward with tremor
                tremor = 0.6 * math.sin(t * 22)  # high-frequency small shake
                self.robot_arm_upper.rotation_x = 40 + tremor
                self.robot_arm_lower.rotation_x = -30 + tremor * 0.5
                grip_open = 0.06 + 0.03 * math.sin(t * 6)
                self.robot_gripper_l.x = 0.24*S - grip_open*S
                self.robot_gripper_r.x = 0.24*S + grip_open*S
            else:
                # Far from person: arm ready (slightly raised)
                self.robot_arm_upper.rotation_x = 15
                self.robot_arm_lower.rotation_x = -10
        else:
            # IDLE (NORMAL/FOLLOWING/NIGHT): gentle sway +/-5 degrees
            sway = 5 * math.sin(t * 1.2)
            self.robot_arm_upper.rotation_x = sway
            self.robot_arm_lower.rotation_x = sway * 0.5

        # ---- LED breathing (NORMAL mode) ----
        if mode == PatrolMode.NORMAL:
            # Pulse opacity/brightness with sin
            breath = math.sin(t * 2) * 0.3 + 0.7
            self.robot_led_top.color = Color(0, breath, 0, 1)
            self.robot_led_bot.color = Color(0, breath, 0, 1)
        elif mode == PatrolMode.FOLLOWING:
            self.robot_led_top.color = color.hex('#ff8c00')
            self.robot_led_bot.color = color.hex('#ff8c00')
        elif mode == PatrolMode.EMERGENCY:
            flash = 0.5 + 0.5 * math.sin(t * 12)
            self.robot_led_top.color = Color(1, flash * 0.1, flash * 0.1, 1)
            self.robot_led_bot.color = Color(1, flash * 0.1, flash * 0.1, 1)
        elif mode == PatrolMode.NIGHT:
            purple_b = 0.15 + 0.10 * math.sin(t * 1.2)
            self.robot_led_top.color = Color(0.3 * purple_b, 0.05, purple_b, 1)
            self.robot_led_bot.color = Color(0.3 * purple_b, 0.05, purple_b, 1)

        # ---- Beacon ----
        if mode == PatrolMode.NORMAL:
            self.robot_beacon.color = color.hex('#332222')
        elif mode == PatrolMode.FOLLOWING:
            self.robot_beacon.color = color.hex('#332222')
        elif mode == PatrolMode.EMERGENCY:
            flash = 0.5 + 0.5 * math.sin(t * 12)
            self.robot_beacon.color = Color(1, flash * 0.15, flash * 0.15, 1)
        elif mode == PatrolMode.NIGHT:
            self.robot_beacon.color = color.hex('#111111')

        # ---- Display screen ----
        if mode == PatrolMode.NORMAL:
            self.robot_display.color = Color(0, 0.5, 0, 1)  # soft green
        elif mode == PatrolMode.FOLLOWING:
            # Warm orange with slight pulse
            pulse = 0.5 + 0.5 * math.sin(t * 3)
            self.robot_display.color = Color(1.0, 0.55 + pulse * 0.15, 0.1, 1)
        elif mode == PatrolMode.EMERGENCY:
            if getattr(self.sim, '_is_emergency_rescue', False):
                self.robot_display.color = Color(1, 0, 0, 1)  # solid red when near fallen
            else:
                # Rapid red flash
                flash = 0.5 + 0.5 * math.sin(t * 10)
                self.robot_display.color = Color(1, flash * 0.2, flash * 0.2, 1)
        elif mode == PatrolMode.NIGHT:
            self.robot_display.color = Color(0.3, 0.1, 0.5, 1)  # dim purple

        # ---- Proximity greeting flash override ----
        if getattr(self.sim, '_following_first_enter', False) and self.sim._following_first_enter:
            if not hasattr(self.sim, '_greeting_flash_timer'):
                self.sim._greeting_flash_timer = 0
            self.sim._greeting_flash_timer += 1
            if self.sim._greeting_flash_timer < 90:
                wave = 0.5 + 0.5 * math.sin(t * 6)
                self.robot_display.color = Color(0, 0.7 * wave, 1.0 * wave, 1)
            else:
                self.sim._following_first_enter = False

        # ---- IR Illuminators (NIGHT mode) ----
        if mode == PatrolMode.NIGHT:
            # Glow purple, brightness pulses
            ir_brightness = 0.3 + 0.3 * math.sin(t * 2.0)
            for ir in self.robot_ir:
                ir.color = Color(0.5 * ir_brightness, 0.1 * ir_brightness, ir_brightness, 1)
        else:
            for ir in self.robot_ir:
                ir.color = color.hex('#0a0a0a')

        # ---- Robot root idle bob ----
        if robot_speed < 0.005:
            bob = 0.02 * math.sin(t * 1.5)
            self.robot_root.y = 0.30 + bob
        else:
            self.robot_root.y += (0.30 - self.robot_root.y) * 0.1

        # ---- Emergency pulse ring ----
        if not hasattr(self, '_pulse_ring'):
            self._pulse_ring = Entity(model='cube', scale=(0.01, 0.002, 0.01),
                                      position=(0, 0.005, 0), parent=self.robot_root,
                                      color=Color(1, 0, 0, 0), enabled=False)

        if mode == PatrolMode.EMERGENCY:
            self._pulse_ring.enabled = True
            pulse_t = (t % 1.5) / 1.5
            ring_s = 0.5 + 2.0 * pulse_t
            ring_alpha = 0.6 * (1.0 - pulse_t)
            self._pulse_ring.scale = (ring_s * S, 0.002, ring_s * S)
            self._pulse_ring.color = Color(1, 0.05, 0.05, ring_alpha)
        else:
            self._pulse_ring.enabled = False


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
hud_lines = [Text("", position=(-0.60, 0.32-i*0.047), scale=0.85, color=color.gray) for i in range(10)]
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
        # Mode-dependent colors
        path_mode_colors = {
            PatrolMode.NORMAL:    Color(0.3, 1, 0.3, 0.5),
            PatrolMode.FOLLOWING:  Color(1, 0.7, 0.2, 0.5),
            PatrolMode.EMERGENCY: Color(1, 0.1, 0.1, 0.6),
            PatrolMode.NIGHT:     Color(0.6, 0.3, 1.0, 0.4),
        }
        trail_mode_colors = {
            PatrolMode.NORMAL:    Color(0.2, 1, 0.2, 0.35),
            PatrolMode.FOLLOWING:  Color(1, 0.6, 0.1, 0.35),
            PatrolMode.EMERGENCY: Color(1, 0.1, 0.1, 0.5),
            PatrolMode.NIGHT:     Color(0.5, 0.2, 0.9, 0.25),
        }
        path_c = path_mode_colors.get(sim.mode, Color(0.4, 1, 0.4, 0.5))
        trail_c = trail_mode_colors.get(sim.mode, Color(0.2, 1, 0.2, 0.35))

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
                       color=path_c, parent=path_lines)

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
                       color=trail_c, parent=trail_lines)

    # HUD
    stats = sim.get_stats()
    items = [("Steps", f"{stats['step']}"), ("Mode", stats['mode']),
             ("Distance", f"{stats['dist']:.1f}m"), ("Path", f"{stats['path_len']}"),
             ("Fall", f"{stats['fall']}"), ("Fire", f"{stats['fire']}"),
             ("Cycles", f"{stats['cycles']}"), ("Rescue", f"{stats['rescue']}"),
             ("NightChk", f"{stats['night_checks']}"),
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
