"""
Export QA-3DGS optimized_scene.ply to a MeshLab-compatible colored PLY file.

Why this is needed:
train.py saves custom Gaussian attributes (f_dc_0..2 in [0,1], scale_0..2, rot_0..3, opacity).
MeshLab expects standard RGB vertex colors (`uchar red, green, blue`) and optionally normals
(`nx, ny, nz`) to display color and enable point-cloud zooming or Poisson meshing.

Modes:
- dense (default): Expands each opaque Gaussian along its true 3D ellipsoid (scale + rotation)
  into multiple oriented colored points so surfaces look solid when zooming inside MeshLab.
- centers: Exports only the raw Gaussian centers with RGB colors and surface normals.
"""

import argparse
import os
import numpy as np


def q_to_rot_matrices(q: np.ndarray) -> np.ndarray:
    """Converts (N, 4) normalized quaternions (w, x, y, z) to (N, 3, 3) rotation matrices."""
    norms = np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    q = q / norms
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        1.0 - 2.0 * (y ** 2 + z ** 2), 2.0 * (x * y - w * z),         2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),         1.0 - 2.0 * (x ** 2 + z ** 2), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),         2.0 * (y * z + w * x),         1.0 - 2.0 * (x ** 2 + y ** 2),
    ], axis=1).reshape(-1, 3, 3)
    return R.astype(np.float32)


def load_qa3dgs_ply(path: str):
    with open(path, "rb") as f:
        content = f.read()

    marker = b"end_header\n"
    idx = content.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = content.find(marker)
    if idx < 0:
        raise ValueError(f"Could not locate end_header in {path}")
    header_end = idx + len(marker)

    dtype = np.dtype([
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ])
    elements = np.frombuffer(content[header_end:], dtype=dtype)
    xyz = np.stack([elements["x"], elements["y"], elements["z"]], axis=1).astype(np.float32)
    rgb = np.clip(np.stack([elements["f_dc_0"], elements["f_dc_1"], elements["f_dc_2"]], axis=1), 0.0, 1.0).astype(np.float32)
    opacity = elements["opacity"].astype(np.float32)
    scale = np.stack([elements["scale_0"], elements["scale_1"], elements["scale_2"]], axis=1).astype(np.float32)
    rot = np.stack([elements["rot_0"], elements["rot_1"], elements["rot_2"], elements["rot_3"]], axis=1).astype(np.float32)
    return xyz, rgb, opacity, scale, rot


def export_for_meshlab(
    ply_path: str,
    output_path: str = None,
    min_opacity: float = 0.05,
    max_scale: float = 0.8,
    samples_per_gaussian: int = 16,
    mode: str = "dense",
    seed: int = 42,
):
    xyz, rgb, opacity, scale, rot = load_qa3dgs_ply(ply_path)

    # Filter transparent haze and overly stretched outlier blobs
    scale_max = scale.max(axis=1)
    mask = (opacity >= min_opacity) & (scale_max <= max_scale)
    if mask.sum() == 0:
        mask = opacity >= 0.01

    xyz = xyz[mask]
    rgb = rgb[mask]
    scale = scale[mask]
    rot = rot[mask]

    R = q_to_rot_matrices(rot)
    # Surface normal = eigenvector corresponding to shortest Gaussian scale axis
    min_axis = np.argmin(scale, axis=1)
    normals = R[np.arange(len(xyz)), :, min_axis]

    if mode == "centers" or samples_per_gaussian <= 1:
        out_xyz = xyz
        out_normals = normals
        out_rgb = rgb
    else:
        rng = np.random.default_rng(seed)
        N = len(xyz)
        K = int(samples_per_gaussian)

        # Sample local offsets inside each Gaussian ellipsoid (~1.5 sigma)
        local = rng.normal(0.0, 0.75, size=(N, K, 3)).astype(np.float32)
        local[:, 0, :] = 0.0  # Always preserve exact Gaussian center
        local = np.clip(local, -1.8, 1.8)

        # Transform local offsets by scale and rotation: xyz + R @ (scale * local)
        scaled_local = local * scale[:, None, :]
        world_offsets = np.einsum("nij,nkj->nki", R, scaled_local)
        out_xyz = (xyz[:, None, :] + world_offsets).reshape(-1, 3)
        out_normals = np.repeat(normals, K, axis=0)
        out_rgb = np.repeat(rgb, K, axis=0)

    rgb_u8 = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)

    if output_path is None:
        base, _ = os.path.splitext(ply_path)
        output_path = f"{base}_meshlab.ply"

    out_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ], align=False)

    verts = np.empty(len(out_xyz), dtype=out_dtype)
    verts["x"] = out_xyz[:, 0]
    verts["y"] = out_xyz[:, 1]
    verts["z"] = out_xyz[:, 2]
    verts["nx"] = out_normals[:, 0]
    verts["ny"] = out_normals[:, 1]
    verts["nz"] = out_normals[:, 2]
    verts["red"] = rgb_u8[:, 0]
    verts["green"] = rgb_u8[:, 1]
    verts["blue"] = rgb_u8[:, 2]

    with open(output_path, "wb") as f:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(verts)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        f.write(header.encode("ascii"))
        f.write(verts.tobytes())

    print(f"[SUCCESS] Exported MeshLab PLY -> {output_path}")
    print(f"  Kept Gaussians: {len(xyz)}/{len(opacity)} (opacity >= {min_opacity}, max_scale <= {max_scale})")
    print(f"  Mode:           {mode} ({len(verts)} colored oriented vertices)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert QA-3DGS optimized_scene.ply to MeshLab colored PLY")
    parser.add_argument("--ply_path", "-i", type=str, required=True, help="Path to optimized_scene.ply")
    parser.add_argument("--output_path", "-o", type=str, default=None, help="Output MeshLab PLY path")
    parser.add_argument("--min_opacity", type=float, default=0.05, help="Opacity threshold to strip faint floaters")
    parser.add_argument("--max_scale", type=float, default=0.8, help="Max Gaussian scale to strip oversized background blobs")
    parser.add_argument("--samples_per_gaussian", type=int, default=16, help="Samples per Gaussian in dense mode")
    parser.add_argument("--mode", choices=["dense", "centers"], default="dense", help="dense fills ellipsoid surfaces; centers keeps 1 pt/Gaussian")
    args = parser.parse_args()

    export_for_meshlab(
        ply_path=args.ply_path,
        output_path=args.output_path,
        min_opacity=args.min_opacity,
        max_scale=args.max_scale,
        samples_per_gaussian=args.samples_per_gaussian,
        mode=args.mode,
    )
