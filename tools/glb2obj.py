#!/usr/bin/env python
"""
glb2obj.py — Convert GLB (binary glTF 2.0) to Wavefront OBJ + MTL.

Pure stdlib — no dependencies.
Outputs OBJ with normals, UVs, and material references.
"""
import struct
import json
import os
import sys
import base64
from collections import OrderedDict

GLTF_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN  = 0x004E4942


def read_glb(path):
    """Read a GLB file, return (gltf_json, binary_data)."""
    with open(path, 'rb') as f:
        header = f.read(12)
        magic, version, total_length = struct.unpack('<III', header)
        if magic != GLTF_MAGIC:
            raise ValueError(f"Not a GLB file (magic={magic:08X})")
        if version != 2:
            raise ValueError(f"Unsupported glTF version: {version}")

        json_data = None
        bin_data = None

        while f.tell() < total_length:
            chunk_header = f.read(8)
            if len(chunk_header) < 8:
                break
            chunk_len, chunk_type = struct.unpack('<II', chunk_header)
            chunk_bytes = f.read(chunk_len)
            if chunk_len % 4:
                f.read(4 - (chunk_len % 4))

            if chunk_type == CHUNK_JSON:
                json_data = json.loads(chunk_bytes.decode('utf-8'))
            elif chunk_type == CHUNK_BIN:
                bin_data = chunk_bytes

        if json_data is None:
            raise ValueError("No JSON chunk found in GLB")
        return json_data, bin_data


def get_buffer_uri_data(gltf, bin_data, buffer_idx=0):
    """Resolve buffer data from uri or binary chunk."""
    buf = gltf.get('buffers', [])[buffer_idx]
    uri = buf.get('uri', '')
    if uri.startswith('data:'):
        header, b64 = uri.split(',', 1)
        return base64.b64decode(b64)
    return bin_data


def read_accessor(gltf, accessor_idx, buffer_data, byte_offset=0):
    """Read an accessor into a list of flat floats or ints."""
    acc = gltf['accessors'][accessor_idx]
    bv = gltf['bufferViews'][acc.get('bufferView', 0)]

    comp_types = {5120: 'b', 5121: 'B', 5122: 'h', 5123: 'H',
                  5125: 'I', 5126: 'f'}
    comp_type = comp_types[acc['componentType']]
    comp_size = struct.calcsize(comp_type)

    type_counts = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4,
                   'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
    num_components = type_counts[acc['type']]

    count = acc['count']
    stride = bv.get('byteStride', num_components * comp_size)
    start = (bv.get('byteOffset', 0) + acc.get('byteOffset', 0) +
             byte_offset)

    result = []
    for i in range(count):
        offset = start + i * stride
        values = struct.unpack_from(
            f'<{num_components}{comp_type}', buffer_data, offset)
        result.append(values)
    return result


def extract_indices(gltf, primitive, buffer_data):
    """Extract triangle indices from a primitive."""
    idx_acc_idx = primitive.get('indices')
    if idx_acc_idx is None:
        pos_acc_idx = primitive['attributes']['POSITION']
        count = gltf['accessors'][pos_acc_idx]['count']
        return list(range(count))

    raw = read_accessor(gltf, idx_acc_idx, buffer_data)
    return [v[0] if isinstance(v, tuple) else v for v in raw]


def build_mesh_data(gltf, buffer_data, mesh_idx):
    """Extract all vertex data for a mesh as list of primitives."""
    mesh = gltf['meshes'][mesh_idx]
    primitives = []

    for prim in mesh.get('primitives', []):
        attrs = prim['attributes']
        indices = extract_indices(gltf, prim, buffer_data)

        positions = read_accessor(gltf, attrs['POSITION'], buffer_data)

        normals = None
        if 'NORMAL' in attrs:
            normals = read_accessor(gltf, attrs['NORMAL'], buffer_data)

        texcoords = None
        if 'TEXCOORD_0' in attrs:
            texcoords = read_accessor(gltf, attrs['TEXCOORD_0'], buffer_data)

        material_idx = prim.get('material', -1)

        primitives.append({
            'positions': positions,
            'normals': normals,
            'texcoords': texcoords,
            'indices': indices,
            'material': material_idx,
        })

    return primitives


def sanitize_name(name):
    """Clean up a name for OBJ/MTL compatibility."""
    import re
    s = name.replace(',', '_').replace('/', '_').replace('\\', '_')
    s = s.replace('(', '_').replace(')', '_').replace('&', '_')
    s = s.replace('#', '_').replace(' ', '_')
    s = re.sub(r'_{3,}', '_', s)
    return s.strip('_') or '_unnamed'


def extract_embedded_textures(gltf, buffer_data, output_dir):
    """Extract embedded images from GLB and save them to output_dir."""
    textures_dir = os.path.join(output_dir, 'textures')
    os.makedirs(textures_dir, exist_ok=True)

    image_map = {}

    for i, img in enumerate(gltf.get('images', [])):
        if 'uri' in img:
            uri = img['uri']
            if uri.startswith('data:'):
                header, b64 = uri.split(',', 1)
                if 'image/png' in header:
                    ext = '.png'
                elif 'image/jpeg' in header or 'image/jpg' in header:
                    ext = '.jpg'
                else:
                    ext = '.bin'
                fname = f"texture_{i}{ext}"
                fpath = os.path.join(textures_dir, fname)
                with open(fpath, 'wb') as f:
                    f.write(base64.b64decode(b64))
                image_map[i] = f"textures/{fname}"
            else:
                image_map[i] = uri
        elif 'bufferView' in img:
            bv = gltf['bufferViews'][img['bufferView']]
            start = bv.get('byteOffset', 0)
            length = bv['byteLength']
            mime = img.get('mimeType', 'image/jpeg')
            ext = '.png' if 'png' in mime else '.jpg'
            fname = f"texture_{i}{ext}"
            fpath = os.path.join(textures_dir, fname)
            with open(fpath, 'wb') as f:
                f.write(buffer_data[start:start + length])
            image_map[i] = f"textures/{fname}"

    return image_map


def write_mtl(gltf, image_map, output_path):
    """Write MTL file with materials from glTF."""
    lines = []
    lines.append("# MTL generated from GLB — glb2obj.py")

    for i, mat in enumerate(gltf.get('materials', [])):
        name = sanitize_name(mat.get('name', f'material_{i}'))
        lines.append(f"newmtl {name}")

        pbr = mat.get('pbrMetallicRoughness', {})
        base_color = pbr.get('baseColorFactor', [1, 1, 1, 1])
        lines.append(f"Kd {base_color[0]:.4f} {base_color[1]:.4f} "
                     f"{base_color[2]:.4f}")
        lines.append(f"d {base_color[3]:.4f}")

        metallic = pbr.get('metallicFactor', 1.0)
        roughness = pbr.get('roughnessFactor', 1.0)
        lines.append(f"Ka {metallic:.4f} {metallic:.4f} {metallic:.4f}")
        shininess = (1.0 - roughness) * 255
        lines.append(f"Ns {shininess:.1f}")

        base_tex = pbr.get('baseColorTexture')
        if base_tex is not None:
            tex_idx = gltf['textures'][base_tex['index']]['source']
            if tex_idx in image_map:
                lines.append(f"map_Kd {image_map[tex_idx]}")

        normal_tex = mat.get('normalTexture')
        if normal_tex is not None:
            tex_idx = gltf['textures'][normal_tex['index']]['source']
            if tex_idx in image_map:
                lines.append(f"map_Bump {image_map[tex_idx]}")

        emissive = mat.get('emissiveFactor', [0, 0, 0])
        lines.append(f"Ke {emissive[0]:.4f} {emissive[1]:.4f} "
                     f"{emissive[2]:.4f}")

        lines.append("")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    return output_path


def write_obj(gltf, primitives_by_mesh, output_path, mtl_name, mesh_nodes):
    """Write OBJ file from extracted mesh data."""
    lines = []
    lines.append("# OBJ generated from GLB — glb2obj.py")
    lines.append(f"mtllib {mtl_name}")
    lines.append("")

    global_v_offset = 0

    for node_idx, mesh_idx, node_name, transform in mesh_nodes:
        if mesh_idx is None or mesh_idx >= len(primitives_by_mesh):
            continue

        prims = primitives_by_mesh[mesh_idx]
        lines.append(f"o {sanitize_name(node_name)}")

        for pi, prim in enumerate(prims):
            mat_name = "_default"
            if prim['material'] >= 0:
                mat = gltf['materials'][prim['material']]
                mat_name = sanitize_name(
                    mat.get('name', f"material_{prim['material']}"))

            lines.append(f"g {sanitize_name(node_name)}_prim{pi}")
            lines.append(f"usemtl {mat_name}")

            positions = prim['positions']
            if transform is not None:
                positions = apply_transform(positions, transform)

            for p in positions:
                lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")

            if prim['normals']:
                for n in prim['normals']:
                    lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")

            if prim['texcoords']:
                for t in prim['texcoords']:
                    lines.append(f"vt {t[0]:.6f} {1.0 - t[1]:.6f}")

            indices = prim['indices']
            has_n = prim['normals'] is not None
            has_t = prim['texcoords'] is not None
            base = global_v_offset + 1

            for fi in range(0, len(indices) - 2, 3):
                i0, i1, i2 = indices[fi], indices[fi + 1], indices[fi + 2]
                if has_n and has_t:
                    lines.append(
                        f"f {i0 + base}/{i0 + base}/{i0 + base} "
                        f"{i1 + base}/{i1 + base}/{i1 + base} "
                        f"{i2 + base}/{i2 + base}/{i2 + base}")
                elif has_n:
                    lines.append(
                        f"f {i0 + base}//{i0 + base} "
                        f"{i1 + base}//{i1 + base} "
                        f"{i2 + base}//{i2 + base}")
                elif has_t:
                    lines.append(
                        f"f {i0 + base}/{i0 + base} "
                        f"{i1 + base}/{i1 + base} "
                        f"{i2 + base}/{i2 + base}")
                else:
                    lines.append(
                        f"f {i0 + base} {i1 + base} {i2 + base}")

            global_v_offset += len(positions)
            lines.append("")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    return output_path


def apply_transform(positions, transform):
    """Apply a 4x4 column-major transform matrix to positions."""
    m = transform
    result = []
    for p in positions:
        x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]
        y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]
        z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
        result.append((x, y, z))
    return result


def collect_mesh_nodes(gltf):
    """Walk the node hierarchy, return [(node_idx, mesh_idx, name, transform)]."""
    nodes = gltf.get('nodes', [])
    scenes = gltf.get('scenes', [])
    if not scenes:
        result = []
        for i, node in enumerate(nodes):
            if 'mesh' in node:
                name = node.get('name', f'node_{i}')
                result.append((i, node['mesh'], name, node.get('matrix')))
        return result

    scene = scenes[0]
    result = []

    def walk(node_indices, parent_transform=None):
        if node_indices is None:
            return
        for ni in node_indices:
            node = nodes[ni]
            local = node.get('matrix')
            if local is None:
                t = node.get('translation', [0, 0, 0])
                r = node.get('rotation', [0, 0, 0, 1])
                s = node.get('scale', [1, 1, 1])
                local = trs_to_matrix(t, r, s)

            if parent_transform is not None and local is not None:
                transform = multiply_matrices(parent_transform, local)
            elif local is not None:
                transform = local
            else:
                transform = parent_transform

            if 'mesh' in node:
                name = node.get('name', f'node_{ni}')
                result.append((ni, node['mesh'], name, transform))

            if 'children' in node:
                walk(node['children'], transform)

    walk(scene.get('nodes', []))
    return result


def trs_to_matrix(translation, rotation, scale):
    """Convert TRS to 4x4 column-major matrix."""
    qx, qy, qz, qw = rotation
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    m = [
        (1 - 2 * (yy + zz)) * scale[0],
        (2 * (xy + wz)) * scale[0],
        (2 * (xz - wy)) * scale[0],
        0,
        (2 * (xy - wz)) * scale[1],
        (1 - 2 * (xx + zz)) * scale[1],
        (2 * (yz + wx)) * scale[1],
        0,
        (2 * (xz + wy)) * scale[2],
        (2 * (yz - wx)) * scale[2],
        (1 - 2 * (xx + yy)) * scale[2],
        0,
        translation[0],
        translation[1],
        translation[2],
        1,
    ]
    return m


def multiply_matrices(a, b):
    """Multiply two 4x4 column-major matrices."""
    result = [0] * 16
    for row in range(4):
        for col in range(4):
            result[col * 4 + row] = sum(
                a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return result


def convert(glb_path, output_dir):
    """Main conversion: GLB -> OBJ + MTL + textures."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"Reading: {glb_path}")
    gltf, bin_data = read_glb(glb_path)

    print(f"  Meshes: {len(gltf.get('meshes', []))}")
    print(f"  Nodes: {len(gltf.get('nodes', []))}")
    print(f"  Materials: {len(gltf.get('materials', []))}")
    print(f"  Textures: {len(gltf.get('textures', []))}")
    print(f"  Images: {len(gltf.get('images', []))}")
    print(f"  Binary buffer: {len(bin_data) if bin_data else 0} bytes")

    base_name = os.path.splitext(os.path.basename(glb_path))[0]

    image_map = extract_embedded_textures(gltf, bin_data or b'', output_dir)
    print(f"  Extracted {len(image_map)} embedded textures")

    primitives_by_mesh = []
    for mi in range(len(gltf.get('meshes', []))):
        prims = build_mesh_data(gltf, bin_data or b'', mi)
        primitives_by_mesh.append(prims)

    mesh_nodes = collect_mesh_nodes(gltf)
    print(f"  Mesh instances: {len(mesh_nodes)}")

    mtl_name = f"{base_name}.mtl"
    mtl_path = os.path.join(output_dir, mtl_name)
    write_mtl(gltf, image_map, mtl_path)
    print(f"  MTL written: {mtl_path}")

    obj_name = f"{base_name}.obj"
    obj_path = os.path.join(output_dir, obj_name)
    write_obj(gltf, primitives_by_mesh, obj_path, mtl_name, mesh_nodes)
    print(f"  OBJ written: {obj_path}")

    size = os.path.getsize(obj_path)
    print(f"\nDone! OBJ size: {size / 1024 / 1024:.1f} MB")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python glb2obj.py <input.glb> [output_dir]")
        sys.exit(1)

    glb_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(
        os.path.basename(glb_path))[0]

    convert(glb_path, output_dir)
