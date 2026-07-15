#!/usr/bin/env python3
"""ElderCare Guardian Robot - 3D Demo (Ursina/Panda3D)"""
import sys, os, math, time
import numpy as np
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ursina import *
from navigation_map import SemanticGridMap, CELL_OCCUPIED, CELL_FREE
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
# Simulation (same logic as sim_3d.py)
# =============================================================================
class Sim:
    def __init__(self):
        self.smap = SemanticGridMap(MAP_W, MAP_H, CELL)
        self.planner = ImprovedAStar(self.smap)
        self.mode = PatrolMode.NORMAL
        self.step_n = 0
        self.robot = list(g2w(10, 10))
        self.robot_theta = 0.0
        self.person = list(g2w(50, 30))
        self.trail = deque(maxlen=600)
        self.trail.append(tuple(self.robot))
        self.path = []
        self.targets = []
        self.tgt_idx = 0
        self.alerts = deque(maxlen=20)
        self.stats = {"fall": 0, "fire": 0, "cycles": 0}
        self.fall_cd = 0
        self._last_fall = 0
        self._build_map()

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
        centers = {}
        for r,(gy,gx) in sm.region_centers.items():
            if gy>0 and gx>0: centers[r] = g2w(gx,gy)
        order = ["living_room","kitchen","living_room","bathroom","bedroom","living_room"]
        self.targets = [centers[r] for r in order if r in centers]

    def update(self, dt):
        self.step_n += 1
        # Person movement
        if self.targets:
            tx,tz = self.targets[self.tgt_idx]
            dx,dz = tx-self.person[0], tz-self.person[1]
            d = math.hypot(dx,dz)
            if d > 0.1:
                spd = 0.5*dt
                self.person[0] += spd*dx/d; self.person[1] += spd*dz/d
            else:
                self.tgt_idx = (self.tgt_idx+1)%len(self.targets)
                if self.tgt_idx==0: self.stats["cycles"]+=1
        # Falls
        if self.tgt_idx==0 and self.step_n>60:
            if self.step_n-self._last_fall>400: self.fall_cd=30; self._last_fall=self.step_n
        if self.fall_cd==15:
            self.mode=PatrolMode.EMERGENCY; self.stats["fall"]+=1
            self.alerts.append((self.step_n,"FALL ALERT! Emergency response"))
        if self.fall_cd>0: self.fall_cd-=1
        elif self.mode==PatrolMode.EMERGENCY: self.mode=PatrolMode.FOLLOWING
        # Fire
        if self.step_n%350==150:
            self.mode=PatrolMode.EMERGENCY; self.stats["fire"]+=1
            self.alerts.append((self.step_n,"FIRE ALERT! Emergency dispatch"))
        # Mode
        dx,dz = self.person[0]-self.robot[0], self.person[1]-self.robot[1]
        dist = math.hypot(dx,dz)
        if self.mode!=PatrolMode.EMERGENCY:
            self.mode = PatrolMode.FOLLOWING if dist<3.0 else PatrolMode.NORMAL
        # Path planning
        rp_gx = int(self.robot[0]/CELL+MAP_W/2); rp_gy = int(self.robot[1]/CELL+MAP_H/2)
        pp_gx = int(self.person[0]/CELL+MAP_W/2); pp_gy = int(self.person[1]/CELL+MAP_H/2)
        if self.step_n%30==0:
            self.planner.person_grid_pos = (pp_gy,pp_gx)
            if self.mode==PatrolMode.EMERGENCY: self.planner.set_emergency((pp_gy,pp_gx))
            else: self.planner.clear_emergency()
            self.path = self.planner.find_path((rp_gy,rp_gx),(pp_gy,pp_gx),self.smap.grid,True) or []
        # Move robot
        speed = 2.0 if self.mode==PatrolMode.EMERGENCY else (1.0 if dist>2.0 else 0.5)
        speed*=dt
        if self.path and len(self.path)>1:
            best_i,best_d=0,float('inf')
            for i,(gy,gx) in enumerate(self.path):
                wx,wz=g2w(gx,gy); d2=(wx-self.robot[0])**2+(wz-self.robot[1])**2
                if d2<best_d: best_i,best_d=i,d2
            ni=min(len(self.path)-1,best_i+3)
            gy2,gx2=self.path[ni]; twx,twz=g2w(gx2,gy2)
            dx2,dz2=twx-self.robot[0],twz-self.robot[1]; d2=math.hypot(dx2,dz2)
            if d2>0.01:
                self.robot_theta=math.atan2(dx2,dz2)
                spd=min(speed,d2)
                self.robot[0]+=spd*math.sin(self.robot_theta)
                self.robot[1]+=spd*math.cos(self.robot_theta)
        self.trail.append(tuple(self.robot))

    def get_stats(self):
        labels = {PatrolMode.NORMAL:"Normal Patrol",PatrolMode.FOLLOWING:"Following",
                  PatrolMode.EMERGENCY:"Emergency!",PatrolMode.NIGHT:"Night Mode"}
        dx,dz = self.person[0]-self.robot[0], self.person[1]-self.robot[1]
        return {"step":self.step_n,"mode":labels.get(self.mode,str(self.mode)),
                "dist":math.hypot(dx,dz),"fall":self.stats["fall"],
                "fire":self.stats["fire"],"cycles":self.stats["cycles"],
                "path_len":len(self.path)}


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
        """Build simple outer walls only"""
        h, t = 2.8, 0.12
        # Four outer walls
        Entity(model='cube', scale=(12, h, t), position=(0, h/2, -5), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(12, h, t), position=(0, h/2, 5), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(t, h, 10), position=(-6, h/2, 0), color=color.hex('#e8e2d8'))
        Entity(model='cube', scale=(t, h, 10), position=(6, h/2, 0), color=color.hex('#e8e2d8'))

    def _furniture(self):
        for name, info in self.sim.smap.furniture.items():
            fy,fx = info["pos"]; sh,sw = info["size"]
            wx,wz = g2w(fx+sw/2, fy+sh/2)
            w,d = sw*CELL, sh*CELL
            if "sofa" in name:
                Entity(model='cube', scale=(w, 0.85, d), position=(wx, 0.425, wz), color=color.hex('#8c6446'))
            elif "bed" in name:
                Entity(model='cube', scale=(w, 0.5, d), position=(wx, 0.25, wz), color=color.hex('#f0f0f5'))
                Entity(model='cube', scale=(w, 0.06, d), position=(wx, 0.53, wz), color=color.hex('#e6e6f0'))
            elif "desk" in name:
                Entity(model='cube', scale=(w, 0.04, d), position=(wx, 0.75, wz), color=color.hex('#b49678'))
                for lx,lz in [(-w/2+0.1,-d/2+0.1),(w/2-0.1,-d/2+0.1),(-w/2+0.1,d/2-0.1),(w/2-0.1,d/2-0.1)]:
                    Entity(model='cube', scale=(0.06, 0.75, 0.06), position=(wx+lx, 0.375, wz+lz), color=color.hex('#5a3c1e'))
            elif "stove" in name:
                Entity(model='cube', scale=(w, 0.9, d), position=(wx, 0.45, wz), color=color.hex('#323232'))
            elif "fridge" in name:
                Entity(model='cube', scale=(w, 1.8, d), position=(wx, 0.9, wz), color=color.hex('#dcdce1'))

    def _rooms(self):
        """Colored floor overlays for room zones"""
        rc = {"living_room": (255,230,180,30),"bedroom": (180,210,250,25),
              "kitchen": (255,200,160,25),"bathroom": (180,235,225,25),
              "corridor": (200,200,200,20),"balcony": (200,230,210,25)}
        from navigation_map import REGION_TYPES
        for rtype, center in self.sim.smap.region_centers.items():
            if center==(0,0) or rtype not in rc: continue
            tid = list(REGION_TYPES.keys()).index(rtype) if rtype in REGION_TYPES else -1
            if tid<0: continue
            mask = self.sim.smap.semantic==tid
            if not np.any(mask): continue
            rows,cols = np.where(mask)
            my,My,mx,Mx = rows.min(),rows.max(),cols.min(),cols.max()
            cwx,cwz = g2w((mx+Mx)/2,(my+My)/2)
            rw,rd = (Mx-mx+1)*CELL,(My-my+1)*CELL
            r,g,b,a = rc[rtype]
            Entity(model='cube', scale=(rw, 0.003, rd), position=(cwx, 0.003, cwz),
                   color=Color(r/255,g/255,b/255,a/255))

    def _robot(self):
        """Simple robot from cubes"""
        self.robot_root = Entity(position=(*self.sim.robot, 0.15))
        # Chassis
        Entity(model='cube', scale=(0.45, 0.10, 0.50), position=(0,0.05,0),
               color=color.hex('#3c3c3c'), parent=self.robot_root)
        # Body
        Entity(model='cube', scale=(0.30, 0.55, 0.30), position=(0,0.35,0),
               color=color.hex('#f0f0f5'), parent=self.robot_root)
        # Head/top sensor
        Entity(model='cube', scale=(0.12, 0.20, 0.10), position=(0,0.72,0),
               color=color.hex('#323237'), parent=self.robot_root)
        # LiDAR
        Entity(model='cube', scale=(0.10, 0.03, 0.10), position=(0,0.83,0),
               color=color.hex('#1a1a1a'), parent=self.robot_root)
        # Display
        Entity(model='cube', scale=(0.14, 0.10, 0.02), position=(0,0.42,0.17),
               color=color.hex('#b4b4b9'), parent=self.robot_root)
        # LED ring (thin bar on top)
        self.led = Entity(model='cube', scale=(0.32, 0.015, 0.05), position=(0,0.62,0),
                          color=color.hex('#00ff00'), parent=self.robot_root)
        self.led2 = Entity(model='cube', scale=(0.05, 0.015, 0.32), position=(0,0.62,0),
                           color=color.hex('#00ff00'), parent=self.robot_root)
        # Wheels
        for sx in [-0.22, 0.22]:
            Entity(model='cube', scale=(0.04, 0.20, 0.04), position=(sx,0.10,-0.05),
                   color=color.hex('#1e1e1e'), parent=self.robot_root)
        # Emergency stop
        self.emerg = Entity(model='cube', scale=(0.05, 0.02, 0.05), position=(0,0.64,0),
                            color=color.hex('#dc3232'), parent=self.robot_root)

    def _person(self):
        self.person_root = Entity(position=(*self.sim.person, 0))
        Entity(model='cube', scale=(0.20, 0.55, 0.20), position=(0,0.28,0),
               color=color.hex('#dc3232'), parent=self.person_root)
        Entity(model='cube', scale=(0.22, 0.22, 0.22), position=(0,0.72,0),
               color=color.hex('#ffb4a0'), parent=self.person_root)

    def _lights(self):
        DirectionalLight(parent=scene, rotation=(45,-30,0), color=Color(1,1,0.94,1))
        AmbientLight(color=Color(0.3,0.3,0.4,1))

    def sync(self):
        """Sync 3D entities to simulation state"""
        self.robot_root.position = (self.sim.robot[0], 0.15, self.sim.robot[1])
        self.robot_root.rotation_y = math.degrees(self.sim.robot_theta)-90
        self.person_root.position = (self.sim.person[0], 0, self.sim.person[1])
        # LED color by mode
        mc = {PatrolMode.NORMAL: color.hex('#00ff00'), PatrolMode.FOLLOWING: color.hex('#ff8c00'),
              PatrolMode.EMERGENCY: color.hex('#ff0000'), PatrolMode.NIGHT: color.hex('#9632c8')}
        c = mc.get(self.sim.mode, color.hex('#00ff00'))
        if self.sim.mode==PatrolMode.EMERGENCY:
            a=0.5+0.5*math.sin(time.time()*12)
            c=Color(1,a*0.2,a*0.2,1)
        self.led.color = c; self.led2.color = c
        self.emerg.color = color.hex('#ff0000') if self.sim.mode==PatrolMode.EMERGENCY else color.hex('#dc3232')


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

# Camera
cam_target = Vec3(0, 0.5, 0)
cam_dist = 12; cam_az = 45; cam_el = 50
_drag = False; _rdrag = False; _lmouse = None

# HUD
hud_bg = Entity(model='quad', scale=(0.30, 0.50), position=(0.66, 0.22),
                parent=camera.ui, color=Color(0.06,0.06,0.12,0.85))
hud_title = Text("ElderCare Robot v3.0", position=(-0.58,0.42), scale=1.4)
hud_lines = [Text("", position=(-0.58,0.30-i*0.05), scale=0.9, color=color.gray) for i in range(7)]
alert_title = Text("Alert Log", position=(-0.58,-0.10), scale=1.1, color=color.yellow)
alert_lines = [Text("", position=(-0.58,-0.17-i*0.04), scale=0.75, color=color.red) for i in range(5)]
Text("1-4:Mode | SPACE:Pause | Mouse:Orbit/Pan/Zoom | ESC:Quit",
     position=(0,-0.48), scale=0.6, origin=(0,0), color=color.rgba(160,160,160,160))
diag_marker = Text("", position=(0.62,-0.45), scale=0.55, origin=(0,0), color=color.rgba(100,255,100,200))

paused = False; t_acc = 0.0; _scroll = 0.0  # Ursina 7.0: track scroll via input()

print("="*50)
print("  ElderCare Guardian Robot - 3D Demo")
print("="*50)
print("  SPACE:Pause | ESC:Quit | Mouse:Orbit/Pan/Zoom")
print()

def update():
    global t_acc, cam_target, cam_dist, cam_az, cam_el, _drag, _rdrag, _lmouse, _scroll, paused
    if paused: return
    dt = time.dt; t_acc += dt
    if t_acc > 1/30: sim.update(t_acc); t_acc=0.0
    scene3d.sync()

    # Camera orbit
    if mouse.left and not mouse.right:
        if not _drag: _lmouse=(mouse.x,mouse.y); _drag=True
        else:
            dx,dy = mouse.x-_lmouse[0], mouse.y-_lmouse[1]
            cam_az-=dx*180; cam_el-=dy*90; cam_el=max(5,min(85,cam_el))
            _lmouse=(mouse.x,mouse.y)
    else: _drag=False
    if mouse.right:
        if not _rdrag: _lmouse=(mouse.x,mouse.y); _rdrag=True
        else:
            dx,dy = mouse.x-_lmouse[0], mouse.y-_lmouse[1]
            rvec = Vec3(math.cos(math.radians(cam_az)),0,-math.sin(math.radians(cam_az)))
            cam_target -= rvec*dx*cam_dist*2 + Vec3(0,1,0)*dy*cam_dist*2
            _lmouse=(mouse.x,mouse.y)
    else: _rdrag=False
    cam_dist -= _scroll*0.5; cam_dist=max(3,min(25,cam_dist))
    _scroll = 0  # consumed
    az,el = math.radians(cam_az),math.radians(cam_el)
    camera.position = (cam_target.x+cam_dist*math.cos(el)*math.sin(az),
                       cam_target.y+cam_dist*math.sin(el),
                       cam_target.z+cam_dist*math.cos(el)*math.cos(az))
    camera.look_at(cam_target)

    # Path/trail updates (every 10 frames for performance)
    if sim.step_n % 10 == 0:
        for e in path_lines.children: destroy(e)
        path_lines.children.clear()
        if sim.path and len(sim.path)>1:
            for i in range(len(sim.path)-1):
                gy1,gx1=sim.path[i]; gy2,gx2=sim.path[i+1]
                wx1,wz1=g2w(gx1,gy1); wx2,wz2=g2w(gx2,gy2)
                dx,dz=wx2-wx1,wz2-wz1; seg=max(math.hypot(dx,dz),0.02)
                Entity(model='cube', scale=(0.03,0.006,seg),
                       position=((wx1+wx2)/2,0.01,(wz1+wz2)/2),
                       rotation_y=math.degrees(math.atan2(dx,dz)),
                       color=Color(0.4,1,0.4,0.5), parent=path_lines)

        for e in trail_lines.children: destroy(e)
        trail_lines.children.clear()
        trail=list(sim.trail)
        if len(trail)>1:
            step=max(1,len(trail)//200)
            for i in range(0,len(trail)-1,step):
                x1,z1=trail[i]; x2,z2=trail[min(i+step,len(trail)-1)]
                dx,dz=x2-x1,z2-z1; seg=max(math.hypot(dx,dz),0.02)
                Entity(model='cube', scale=(0.04,0.003,seg),
                       position=((x1+x2)/2,0.002,(z1+z2)/2),
                       rotation_y=math.degrees(math.atan2(dx,dz)),
                       color=Color(0.2,1,0.2,0.35), parent=trail_lines)

    # HUD
    stats=sim.get_stats()
    items=[("Steps",f"{stats['step']}"),("Mode",stats['mode']),
           ("Distance",f"{stats['dist']:.1f}m"),("Path",f"{stats['path_len']}"),
           ("Fall",f"{stats['fall']}"),("Fire",f"{stats['fire']}"),
           ("Cycles",f"{stats['cycles']}")]
    mc={"Normal Patrol":color.green,"Following":color.orange,
        "Emergency!":color.red,"Night Mode":color.magenta}
    for i,(label,value) in enumerate(items):
        hud_lines[i].text=f"{label}: {value}"
        hud_lines[i].color=mc.get(value,color.white) if label=="Mode" else color.white
    for i in range(5):
        al=list(sim.alerts)
        if i<len(al):
            s,msg=al[-(i+1)]; alert_lines[i].text=f"[{s}] {msg}"
            alert_lines[i].color=color.red if "FALL" in msg else color.orange
        else: alert_lines[i].text=""
    # Diagnostic marker
    fps = int(1/time.dt) if time.dt>0 else 0
    diag_marker.text = f"[{'PAUSED' if paused else 'LIVE'}] cam:{cam_dist:.0f}m fps:{fps} step:{sim.step_n}"

def input(key):
    global paused, _scroll
    if key=='space': paused=not paused; print("[PAUSED]" if paused else "[RESUMED]")
    elif key=='scroll up': _scroll += 1
    elif key=='scroll down': _scroll -= 1
    elif key=='1': sim.mode=PatrolMode.NORMAL; print("[MODE] Normal Patrol")
    elif key=='2': sim.mode=PatrolMode.FOLLOWING; print("[MODE] Following")
    elif key=='3': sim.mode=PatrolMode.EMERGENCY; print("[MODE] Emergency!")
    elif key=='4': sim.mode=PatrolMode.NIGHT; print("[MODE] Night Mode")
    elif key=='escape':
        print(f"\n[Done] Steps:{sim.step_n} Fall:{sim.stats['fall']} Fire:{sim.stats['fire']}")
        application.quit()

if __name__ == '__main__':
    app.run()
