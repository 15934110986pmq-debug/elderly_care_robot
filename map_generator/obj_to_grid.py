# =============================================================================
# OBJ 3D 模型 → 2D 占据栅格地图转换器
#
# 输入：190 Strand 公寓 OBJ 模型
# 输出：
#   1. PGM + YAML — ROS2 Nav2 map_server 标准格式
#   2. JSON — SemanticGridMap 语义地图（含区域标注、风险点）
#
# 原理：
#   - 水平切片法：在 LIDAR 高度 (0.8m) 处水平切片模型
#   - 提取所有垂直面（墙壁）在切片平面的交线
#   - 栅格化交线 → 占据栅格
#   - 漫水填充识别室内可通行区域
# =============================================================================

import math
import json
import os
import sys
from collections import deque, defaultdict
from pathlib import Path

# ---- 常量 ----
CELL_UNKNOWN = -1
CELL_FREE = 0
CELL_OCCUPIED = 100

# 墙壁相关材质组名称关键词
WALL_GROUPS = {
    "Gypsum_Wall_Board", "Default_Wall", "Brick", "Plaster",
    "Concrete", "Wall", "Drywall", "Masonry", "Stucco",
}

# 被视为障碍物的家具/设施
OBSTACLE_GROUPS = {
    "Cabinets", "Door_-_Frame", "Door_-_Panel", "Window_Frame",
    "Plumbing_Fixtures", "Railings", "Top_Rails",
}

# 半透明/可穿越的组（忽略）
IGNORE_GROUPS = {
    "Glass", "Window_-_Glass", "Mirror", "Door_-_Handle",
}

# SketchUp 模型单位 → 米
# 常见单位: 英寸=0.0254, 英尺=0.3048, 厘米=0.01, 毫米=0.001
# 190 Strand 模型实际为英尺 (墙壁高~8.5ft=2.6m 为标准层高)
FOOT_TO_METER = 0.3048
INCH_TO_METER = 0.0254


class OBJParser:
    """轻量级 OBJ 解析器 — 不依赖任何第三方库"""

    def __init__(self, filepath):
        self.filepath = filepath
        self.vertices = []
        self.faces = []
        self.current_group = "default"
        self.current_material = "default"

    def parse(self):
        print(f"[OBJ] 正在解析 {self.filepath} ...")
        with open(self.filepath, "r", encoding="utf-8", errors="replace") as f:
            for line_num, line in enumerate(f, 1):
                if line_num % 100000 == 0:
                    print(f"  ... 已处理 {line_num} 行")

                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                cmd = parts[0]

                if cmd == "v":
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    self.vertices.append((x, y, z))
                elif cmd == "g":
                    self.current_group = " ".join(parts[1:]) if len(parts) > 1 else "default"
                elif cmd == "usemtl":
                    self.current_material = " ".join(parts[1:]) if len(parts) > 1 else "default"
                elif cmd == "f":
                    face_verts = []
                    for p in parts[1:]:
                        indices = p.split("/")
                        v_idx = int(indices[0]) - 1
                        vt_idx = int(indices[1]) - 1 if len(indices) > 1 and indices[1] else -1
                        vn_idx = int(indices[2]) - 1 if len(indices) > 2 and indices[2] else -1
                        face_verts.append((v_idx, vt_idx, vn_idx))
                    self.faces.append({
                        "group": self.current_group,
                        "material": self.current_material,
                        "verts": face_verts,
                    })

        print(f"[OBJ] 解析完成: {len(self.vertices)} 顶点, {len(self.faces)} 面")
        return self

    def get_face_vertices_3d(self, face):
        return [self.vertices[v[0]] for v in face["verts"]]

    def is_wall_face(self, face):
        combined = (face["group"] + " " + face["material"]).lower()
        return any(kw.lower() in combined for kw in WALL_GROUPS)

    def is_obstacle_face(self, face):
        combined = (face["group"] + " " + face["material"]).lower()
        return any(kw.lower() in combined for kw in OBSTACLE_GROUPS)

    def is_ignored_face(self, face):
        combined = (face["group"] + " " + face["material"]).lower()
        return any(kw.lower() in combined for kw in IGNORE_GROUPS)


class OccupancyGridGenerator:
    """从 OBJ 几何体生成 2D 占据栅格地图"""

    def __init__(self, obj_parser, slice_height=0.8, resolution=0.05,
                 unit_scale=FOOT_TO_METER):
        self.obj = obj_parser
        self.slice_height = slice_height / unit_scale
        self.resolution = resolution
        self.unit_scale = unit_scale
        self.grid = None
        self.width = 0
        self.height = 0
        self.origin_x = 0.0
        self.origin_y = 0.0

    def _get_bbox(self):
        verts = self.obj.vertices
        if not verts:
            return 0, 0, 0, 0
        min_x = min(v[0] for v in verts)
        max_x = max(v[0] for v in verts)
        min_z = min(v[2] for v in verts)
        max_z = max(v[2] for v in verts)
        return min_x, max_x, min_z, max_z

    def _triangle_plane_intersection(self, t, slice_y):
        """
        三角形与水平平面 y=slice_y 的交线
        :return: [(x1,z1), (x2,z2)] 或 None
        """
        sides = []
        for v in t:
            if v[1] > slice_y + 1e-6:
                sides.append(1)
            elif v[1] < slice_y - 1e-6:
                sides.append(-1)
            else:
                sides.append(0)

        if all(s > 0 for s in sides) or all(s < 0 for s in sides):
            return None

        intersections = []
        for i in range(3):
            j = (i + 1) % 3
            y1, y2 = t[i][1], t[j][1]
            if abs(y2 - y1) < 1e-10:
                if abs(y1 - slice_y) < 1e-6:
                    intersections.append((t[i][0], t[i][2]))
                    intersections.append((t[j][0], t[j][2]))
                continue
            if (y1 < slice_y < y2) or (y2 < slice_y < y1):
                k = (slice_y - y1) / (y2 - y1)
                ix = t[i][0] + k * (t[j][0] - t[i][0])
                iz = t[i][2] + k * (t[j][2] - t[i][2])
                intersections.append((ix, iz))
            if abs(y1 - slice_y) < 1e-6:
                intersections.append((t[i][0], t[i][2]))

        if len(intersections) < 2:
            return None

        max_dist = 0
        best_pair = None
        for i in range(len(intersections)):
            for j in range(i + 1, len(intersections)):
                dx = intersections[i][0] - intersections[j][0]
                dz = intersections[i][1] - intersections[j][1]
                d = dx * dx + dz * dz
                if d > max_dist:
                    max_dist = d
                    best_pair = (intersections[i], intersections[j])

        return best_pair if best_pair and max_dist >= 1e-10 else None

    def generate(self, margin_cells=10):
        import numpy as np

        min_x, max_x, min_z, max_z = self._get_bbox()

        map_w_m = (max_x - min_x) * self.unit_scale
        map_h_m = (max_z - min_z) * self.unit_scale

        self.width = int(map_w_m / self.resolution) + 2 * margin_cells
        self.height = int(map_h_m / self.resolution) + 2 * margin_cells
        # 栅格内坐标以模型最小角为原点，origin 只需留白偏移
        self.origin_x = -margin_cells * self.resolution
        self.origin_y = -margin_cells * self.resolution
        # 记录真实世界原点（ROS2 map_server 需要）
        self.world_origin_x = min_x * self.unit_scale - margin_cells * self.resolution
        self.world_origin_y = min_z * self.unit_scale - margin_cells * self.resolution

        print(f"[网格] 地图: {self.width}×{self.height} 格 "
              f"({map_w_m:.2f}m × {map_h_m:.2f}m), "
              f"分辨率 {self.resolution}m/格")

        self.grid = np.full((self.height, self.width), CELL_UNKNOWN, dtype=np.int8)

        # 收集墙壁/障碍物切面交线
        print("[切片] 正在进行水平切片...")
        segments = []
        total = len(self.obj.faces)
        for i, face in enumerate(self.obj.faces):
            if i % 50000 == 0 and i > 0:
                print(f"  ... {i}/{total} 面, {len(segments)} 条交线")
            if self.obj.is_ignored_face(face):
                continue
            if not self.obj.is_wall_face(face) and not self.obj.is_obstacle_face(face):
                continue
            verts_3d = self.obj.get_face_vertices_3d(face)
            if len(verts_3d) < 3:
                continue
            for j in range(len(verts_3d) - 2):
                tri = (verts_3d[0], verts_3d[j + 1], verts_3d[j + 2])
                seg = self._triangle_plane_intersection(tri, self.slice_height)
                if seg:
                    segments.append(seg)

        print(f"[切片] 完成: {len(segments)} 条交线段")

        # 栅格化
        print("[栅格化] 正在绘制到栅格...")
        for s in segments:
            self._rasterize_line(
                (s[0][0] - min_x) * self.unit_scale,
                (s[0][1] - min_z) * self.unit_scale,
                (s[1][0] - min_x) * self.unit_scale,
                (s[1][1] - min_z) * self.unit_scale,
            )
        print(f"[栅格化] {np.sum(self.grid >= CELL_OCCUPIED)} 个占据栅格")

        # 膨胀墙壁
        print("[膨胀] 正在膨胀墙壁...")
        self._dilate_walls(iterations=3)
        print(f"[膨胀] {np.sum(self.grid >= CELL_OCCUPIED)} 个占据栅格")

        # 漫水填充室内
        print("[填充] 正在识别室内可通行区域...")
        self._flood_fill_interior()

        free = np.sum(self.grid == CELL_FREE)
        occ = np.sum(self.grid >= CELL_OCCUPIED)
        unk = np.sum(self.grid == CELL_UNKNOWN)
        print(f"[填充] 空闲:{free} 占据:{occ} 未知:{unk}")

        return self

    def world_to_grid(self, wx, wz):
        gx = int((wx - self.origin_x) / self.resolution)
        gy = int((wz - self.origin_y) / self.resolution)
        return gy, gx

    def _rasterize_line(self, x0, z0, x1, z1):
        from math import sqrt
        gy0, gx0 = self.world_to_grid(x0, z0)
        gy1, gx1 = self.world_to_grid(x1, z1)

        dx = abs(gx1 - gx0)
        dy = abs(gy1 - gy0)
        sx = 1 if gx0 < gx1 else -1
        sy = 1 if gy0 < gy1 else -1
        err = dx - dy

        while True:
            if 0 <= gy0 < self.height and 0 <= gx0 < self.width:
                self.grid[gy0, gx0] = CELL_OCCUPIED
            if gx0 == gx1 and gy0 == gy1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                gx0 += sx
            if e2 < dx:
                err += dx
                gy0 += sy

    def _dilate_walls(self, iterations=2):
        import numpy as np
        for _ in range(iterations):
            occupied = self.grid >= CELL_OCCUPIED
            dilated = np.copy(occupied)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    shifted = np.roll(occupied, (dy, dx), axis=(0, 1))
                    if dy > 0:
                        shifted[:dy, :] = False
                    elif dy < 0:
                        shifted[dy:, :] = False
                    if dx > 0:
                        shifted[:, :dx] = False
                    elif dx < 0:
                        shifted[:, dx:] = False
                    dilated |= shifted
            self.grid[dilated] = CELL_OCCUPIED

    def _flood_fill_interior(self):
        import numpy as np

        # 找种子点：地图中心附近第一个非占据格
        cy, cx = self.height // 2, self.width // 2
        best_seed = None
        for r in range(0, max(self.height, self.width) // 2, 3):
            for dy in range(-r, r + 1, 3):
                for dx in range(-r, r + 1, 3):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < self.height and 0 <= nx < self.width:
                        if self.grid[ny, nx] != CELL_OCCUPIED:
                            best_seed = (ny, nx)
                            break
                if best_seed:
                    break
            if best_seed:
                break

        if best_seed is None:
            print("[填充] 警告：找不到种子点")
            return

        print(f"[填充] 种子点: ({best_seed[1]}, {best_seed[0]})")
        q = deque([best_seed])
        self.grid[best_seed] = CELL_FREE
        filled = 0

        while q:
            gy, gx = q.popleft()
            filled += 1
            if filled % 200000 == 0:
                print(f"  ... 已填充 {filled} 格")
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = gy + dy, gx + dx
                if 0 <= ny < self.height and 0 <= nx < self.width:
                    if self.grid[ny, nx] == CELL_UNKNOWN:
                        self.grid[ny, nx] = CELL_FREE
                        q.append((ny, nx))


class MapExporter:
    """导出为 ROS2 Nav2 和 SemanticGridMap 格式"""

    def __init__(self, generator, output_dir):
        self.gen = generator
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_pgm_yaml(self, map_name="apartment_map"):
        import numpy as np
        from PIL import Image

        pgm = np.zeros_like(self.gen.grid, dtype=np.uint8)
        pgm[self.gen.grid == CELL_FREE] = 254
        pgm[self.gen.grid >= CELL_OCCUPIED] = 0
        pgm[self.gen.grid == CELL_UNKNOWN] = 205

        pgm_path = self.output_dir / f"{map_name}.pgm"
        img = Image.fromarray(pgm, mode="L")
        img.save(pgm_path)
        print(f"[导出] PGM: {pgm_path}")

        yaml_path = self.output_dir / f"{map_name}.yaml"
        yaml_path.write_text(f"""# ROS2 Nav2 map_server YAML
image: {map_name}.pgm
mode: trinary
resolution: {self.gen.resolution}
origin: [{self.gen.world_origin_x}, {self.gen.world_origin_y}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
""")
        print(f"[导出] YAML: {yaml_path}")
        return pgm_path, yaml_path

    def export_semantic_json(self, map_name="apartment_map"):
        import numpy as np

        compressed = {}
        rows, cols = np.where(self.gen.grid != CELL_UNKNOWN)
        for y, x in zip(rows, cols):
            compressed[f"{y},{x}"] = int(self.gen.grid[y, x])

        import time
        now = time.time()
        data = {
            "meta": {
                "width": self.gen.width,
                "height": self.gen.height,
                "resolution": self.gen.resolution,
                "version": 1,
                "created_at": now,
                "updated_at": now,
                "source": "190 Strand Apartment OBJ",
            },
            "grid": compressed,
            "semantic_regions": {},
            "risk_points": {},
            "furniture": {},
        }

        json_path = self.output_dir / f"{map_name}_semantic.json"
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        print(f"[导出] JSON: {json_path}")
        return json_path

    def export_all(self, map_name="apartment_map"):
        print("=" * 60)
        print("[导出] 导出全部地图格式")
        print("=" * 60)
        pgm, yaml = self.export_pgm_yaml(map_name)
        js = self.export_semantic_json(map_name)
        print(f"\n使用方法:")
        print(f"  ROS2: ros2 run nav2_map_server map_server --ros-args -p yaml_filename:={yaml}")
        print(f"  Python: SemanticGridMap().load('{js}')")
        return pgm, yaml, js


def main():
    import argparse
    parser = argparse.ArgumentParser(description="OBJ → 2D 导航地图生成器")
    parser.add_argument("obj_path", help="OBJ 模型文件路径")
    parser.add_argument("-o", "--output", default="./maps", help="输出目录")
    parser.add_argument("-r", "--resolution", type=float, default=0.05,
                        help="栅格分辨率 m/格 (默认 0.05)")
    parser.add_argument("-s", "--slice-height", type=float, default=0.8,
                        help="水平切片高度 m (默认 0.8)")
    parser.add_argument("--scale", type=float, default=FOOT_TO_METER,
                        help="OBJ 单位→米 比例 (英尺=0.3048, 英寸=0.0254)")
    parser.add_argument("--name", default="apartment_map", help="地图名称")

    args = parser.parse_args()

    print("=" * 60)
    print("OBJ → 2D 导航地图生成器")
    print("=" * 60)
    print(f"  输入: {args.obj_path}")
    print(f"  输出: {args.output}")
    print(f"  分辨率: {args.resolution}m/格")
    print(f"  切片高度: {args.slice_height}m")

    obj = OBJParser(args.obj_path)
    obj.parse()

    gen = OccupancyGridGenerator(obj, slice_height=args.slice_height,
                                  resolution=args.resolution, unit_scale=args.scale)
    gen.generate()

    exp = MapExporter(gen, args.output)
    exp.export_all(args.name)

    print("\n[Done] Map generation complete!")


if __name__ == "__main__":
    main()
