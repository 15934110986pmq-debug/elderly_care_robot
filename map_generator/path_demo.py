# =============================================================================
# 路径规划演示 — 基于 190 Strand 公寓 OBJ 生成的地图
#
# 功能：
#   1. 加载生成的 SemanticGridMap
#   2. 使用改进 A* 规划巡检路径
#   3. 可视化：地图 + 路径 + 风险点 + 语义区域
# =============================================================================

import math
import os
import sys

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from navigation_map import SemanticGridMap, CELL_OCCUPIED, CELL_FREE, CELL_UNKNOWN
from path_planner import ImprovedAStar


def load_apartment_map(map_dir="maps", map_name="apartment_map"):
    """Load apartment map from generated JSON"""
    json_path = os.path.join(map_dir, f"{map_name}_semantic.json")
    smap = SemanticGridMap()
    if not os.path.exists(json_path):
        print(f"[Error] Map file not found: {json_path}")
        print("Run: python -m map_generator.obj_to_grid <obj_path> -o maps")
        return None
    smap.load(json_path)
    return smap


def print_map_info(smap):
    """Print map statistics"""
    stats = smap.get_stats()
    print("=" * 60)
    print("190 Strand Apartment - Navigation Map")
    print("=" * 60)
    print(f"  Size:       {smap.width} x {smap.height} cells")
    print(f"  Resolution: {smap.resolution}m/cell")
    print(f"  Area:       {smap.width * smap.resolution:.1f}m x "
          f"{smap.height * smap.resolution:.1f}m")
    free_area = stats['free_cells'] * smap.resolution**2
    print(f"  Free:       {stats['free_cells']} cells "
          f"({free_area:.1f} m^2)")
    print(f"  Occupied:   {stats['occupied_cells']} cells")
    known_no_free = stats['known_cells'] - stats['free_cells']
    print(f"  Unknown:    {known_no_free - stats['occupied_cells']} cells")
    print(f"  Coverage:   {stats['coverage']*100:.1f}%")
    print()


def plan_path(smap, start_grid, goal_grid,
              person_pos=None, activity_stats=None):
    """
    Plan path using ImprovedAStar on the apartment map.

    :param smap:           SemanticGridMap instance
    :param start_grid:     (gy, gx) start grid coordinates
    :param goal_grid:      (gy, gx) goal grid coordinates
    :param person_pos:     (gy, gx) elderly person position (optional)
    :param activity_stats: dict of region activity frequencies (optional)
    :return: (path, planner)
    """
    print("=" * 60)
    print("Path Planning")
    print("=" * 60)

    # Validate start/goal
    for label, (gy, gx) in [("Start", start_grid), ("Goal", goal_grid)]:
        if not smap.is_valid(gy, gx):
            print(f"[Error] {label} ({gx}, {gy}) outside map bounds!")
            return None, None
        if smap.is_occupied(gy, gx):
            print(f"[Error] {label} ({gx}, {gy}) inside a wall!")
            return None, None

    start_wx, start_wy = smap.grid_to_world(*start_grid)
    goal_wx, goal_wy = smap.grid_to_world(*goal_grid)
    print(f"  Start: grid({start_grid[1]}, {start_grid[0]}) "
          f"= world({start_wx:.2f}m, {start_wy:.2f}m)")
    print(f"  Goal:  grid({goal_grid[1]}, {goal_grid[0]}) "
          f"= world({goal_wx:.2f}m, {goal_wy:.2f}m)")

    planner = ImprovedAStar(semantic_map=smap)
    if activity_stats:
        planner.activity_stats.update(activity_stats)

    print("  Planning...")
    path = planner.find_path(start_grid, goal_grid)

    if path is None or len(path) == 0:
        print("[Error] No path found!")
        return None, planner

    straight_dist = math.sqrt((goal_grid[0] - start_grid[0])**2 +
                               (goal_grid[1] - start_grid[1])**2)
    total_dist = 0
    for i in range(len(path) - 1):
        dy = path[i+1][0] - path[i][0]
        dx = path[i+1][1] - path[i][1]
        total_dist += math.sqrt(dx**2 + dy**2) * smap.resolution

    print(f"  Path found: {len(path)} waypoints")
    print(f"  Physical distance: {total_dist:.2f}m")
    print(f"  Efficiency: {straight_dist/len(path)*100:.1f}%")

    # Visualize
    _render_map(smap, path, start_grid, goal_grid, person_pos)

    return path, planner


def _render_map(smap, path=None, start=None, goal=None, person_pos=None):
    """Render map + path using matplotlib"""
    try:
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Warning] matplotlib not available, skipping visualization")
        return
    except Exception as e:
        print(f"[Warning] matplotlib init error: {e}, skipping visualization")
        return

    h, w = smap.height, smap.width
    rgb = np.ones((h, w, 3), dtype=np.float32)

    for gy in range(h):
        for gx in range(w):
            val = smap.grid[gy, gx]
            risk = smap.risk[gy, gx]
            sem = smap.semantic[gy, gx]

            if val >= CELL_OCCUPIED:
                rgb[gy, gx] = (0.1, 0.1, 0.1)
            else:
                if sem >= 0:
                    region_colors = [
                        (0.95, 0.95, 0.85),
                        (0.85, 0.90, 0.95),
                        (0.95, 0.85, 0.85),
                        (0.85, 0.95, 0.90),
                    ]
                    if sem < len(region_colors):
                        rgb[gy, gx] = region_colors[sem]
                    else:
                        rgb[gy, gx] = (0.95, 0.95, 0.95)
                else:
                    rgb[gy, gx] = (0.95, 0.95, 0.95)

                if risk >= 3:
                    rgb[gy, gx] = (1.0, 0.7, 0.7)
                elif risk >= 2:
                    rgb[gy, gx] = (1.0, 0.85, 0.7)

    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    ax.imshow(rgb, origin='upper')

    if path and len(path) > 1:
        py = [p[0] for p in path]
        px = [p[1] for p in path]
        ax.plot(px, py, 'g-', linewidth=2, label='Path')
        ax.plot(px[0], py[0], 'bo', markersize=8, label='Start')
        ax.plot(px[-1], py[-1], 'ro', markersize=8, label='Goal')

    if person_pos:
        ax.plot(person_pos[1], person_pos[0], 'o', color='orange',
                markersize=10, markeredgecolor='red', markeredgewidth=2,
                label='Person')

    # Risk point markers
    for (gy, gx), info in smap.risk_points.items():
        marker_map = {
            "threshold": ('^', 'magenta'),
            "corner": ('s', 'orange'),
            "slippery": ('D', 'red'),
        }
        m = marker_map.get(info["type"], ('o', 'gray'))
        ax.plot(gx, gy, m[0], color=m[1], markersize=5)

    step = max(1, min(w, h) // 40)
    ax.set_xticks(range(0, w, step))
    ax.set_yticks(range(0, h, step))
    ax.set_xticklabels([f"{x * smap.resolution:.1f}" for x in range(0, w, step)])
    ax.set_yticklabels([f"{y * smap.resolution:.1f}" for y in range(0, h, step)])
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_title("190 Strand Apartment - Navigation Map with A* Path")
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "..", "maps", "path_plan_result.png")
    out_path = os.path.normpath(out_path)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"[Visual] Saved to: {out_path}")
    plt.close('all')


def find_free_points(smap, count=4):
    """Find spread-out free cells for path planning tests"""
    free_cells = []
    for gy in range(smap.height):
        for gx in range(smap.width):
            if smap.is_free(gy, gx):
                free_cells.append((gy, gx))

    if len(free_cells) < count:
        return free_cells

    step = max(1, len(free_cells) // count)
    return [free_cells[0], free_cells[step],
            free_cells[2*step], free_cells[min(3*step, len(free_cells)-1)]]


def demo():
    """Main demo: load map, plan paths"""
    print()
    print("=" * 60)
    print("  ElderCare Guardian G1 - Path Planning Demo")
    print("  190 Strand Apartment | OBJ-based Nav Map")
    print("=" * 60)
    print()

    smap = load_apartment_map()
    if smap is None:
        return

    print_map_info(smap)

    points = find_free_points(smap, 4)
    if len(points) < 2:
        print("[Error] Not enough free cells in map")
        return

    print("Auto-selected test points:")
    for i, (gy, gx) in enumerate(points):
        wx, wy = smap.grid_to_world(gy, gx)
        print(f"  Point {i}: grid({gx}, {gy}) = world({wx:.2f}m, {wy:.2f}m)")

    person_pos = (smap.height // 3, smap.width // 3)
    path, planner = plan_path(
        smap, points[0], points[2],
        person_pos=person_pos,
        activity_stats={"living_room": 8, "kitchen": 5, "bedroom": 3}
    )

    if path:
        print("\n[OK] Path planning successful!")
        print(f"     Generated {len(path)} waypoints through the apartment")
    else:
        print("\n[FAIL] No path found between test points")

    print("\nMap files: maps/apartment_map.{pgm,yaml,semantic.json}")
    print("=" * 60)


if __name__ == "__main__":
    demo()
