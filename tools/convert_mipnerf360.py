"""
Dataset Adapter: Mip-NeRF 360 (COLMAP / LLFF) -> QA-3DGS transforms.json

Reads COLMAP sparse reconstruction (sparse/0/cameras.bin, images.bin, points3D.bin),
cross-validates against poses_bounds.npy if present, applies a rigid Euclidean
world-frame alignment (up -> +Z, ray intersection -> origin, exact scale = 1.0),
converts OpenCV camera-to-world poses into NeRF/OpenGL convention expected by
train.py's load_dataset(), and exports transforms.json + sparse_points.npz.
"""

import argparse
import json
import math
import os
import struct
import numpy as np
from PIL import Image


# COLMAP camera model_id -> (name, num_params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


def _read_next_bytes(fid, num_bytes, fmt, endian="<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian + fmt, data)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Converts COLMAP Hamilton quaternion (qw, qx, qy, qz) to 3x3 rotation matrix."""
    qw, qx, qy, qz = qvec
    return np.array([
        [
            1.0 - 2.0 * (qy ** 2 + qz ** 2),
            2.0 * (qx * qy - qw * qz),
            2.0 * (qz * qx + qw * qy),
        ],
        [
            2.0 * (qx * qy + qw * qz),
            1.0 - 2.0 * (qx ** 2 + qz ** 2),
            2.0 * (qy * qz - qw * qx),
        ],
        [
            2.0 * (qz * qx - qw * qy),
            2.0 * (qy * qz + qw * qx),
            1.0 - 2.0 * (qx ** 2 + qy ** 2),
        ],
    ], dtype=np.float64)


def read_cameras_bin(path: str) -> dict:
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
            model_name, num_params = CAMERA_MODELS[model_id]
            params = _read_next_bytes(fid, 8 * num_params, "d" * num_params)
            if model_name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            else:
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            cameras[cam_id] = {
                "id": cam_id,
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(cx),
                "cy": float(cy),
            }
    return cameras


def read_images_bin(path: str) -> list:
    images = []
    with open(path, "rb") as fid:
        num_images = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = props[8]

            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if ch == b"\x00" or ch == b"":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")

            num_points2d = _read_next_bytes(fid, 8, "Q")[0]
            fid.seek(num_points2d * 24, 1)

            R_w2c = qvec2rotmat(qvec)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R_w2c
            w2c[:3, 3] = tvec
            c2w_cv = np.linalg.inv(w2c)

            images.append({
                "image_id": image_id,
                "name": name,
                "camera_id": camera_id,
                "w2c_cv": w2c,
                "c2w_cv": c2w_cv,
            })
    images.sort(key=lambda x: x["name"])
    return images


def read_points3d_bin(path: str):
    xyzs = []
    rgbs = []
    with open(path, "rb") as fid:
        num_points = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            xyzs.append(props[1:4])
            rgbs.append(props[4:7])
            track_length = _read_next_bytes(fid, 8, "Q")[0]
            fid.seek(track_length * 8, 1)
    xyz = np.asarray(xyzs, dtype=np.float32)
    rgb = np.asarray(rgbs, dtype=np.float32) / 255.0
    return xyz, rgb


def rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes SO(3) rotation matrix (det=+1) mapping unit vector a -> unit vector b."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        if c > 0:
            return np.eye(3, dtype=np.float64)
        # 180-degree rotation around an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s ** 2))


def compute_rigid_alignment(c2ws_cv: np.ndarray) -> np.ndarray:
    """
    Computes a rigid Euclidean transform T_align (scale = 1.0, det = +1):
    - Rotates mean camera up vector (-c2w_cv[:, 1]) to +Z [0, 0, 1].
    - Translates the optical-ray least-squares convergence point (room center) to origin.
    Preserves true metric distances, camera angles, and handedness.
    """
    centers = c2ws_cv[:, :3, 3]
    forwards = c2ws_cv[:, :3, 2]
    ups = -c2ws_cv[:, :3, 1]

    mean_up = ups.mean(axis=0)
    mean_up /= (np.linalg.norm(mean_up) + 1e-12)
    R_align = rotation_between_vectors(mean_up, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    # Least-squares optical ray intersection: min sum ||(I - d d^T)(x - o)||^2
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o, d in zip(centers, forwards):
        M = I3 - np.outer(d, d)
        A += M
        b += M @ o
    # Regularize slightly in case of purely parallel rays
    ray_focus = np.linalg.solve(A + 1e-6 * I3, b + 1e-6 * centers.mean(axis=0))

    T_align = np.eye(4, dtype=np.float64)
    T_align[:3, :3] = R_align
    T_align[:3, 3] = -R_align @ ray_focus
    return T_align


def cross_check_poses_bounds(dataset_path: str, images: list):
    pb_path = os.path.join(dataset_path, "poses_bounds.npy")
    if not os.path.exists(pb_path):
        return
    pb = np.load(pb_path)
    if len(pb) != len(images):
        print(f"[WARN] poses_bounds.npy has {len(pb)} rows vs {len(images)} COLMAP images.")
        return

    # LLFF convention in poses_bounds.npy: columns [Down, Right, Back | t | H, W, f]
    max_t_diff = 0.0
    max_r_diff = 0.0
    for idx, img in enumerate(images):
        pose_llff = pb[idx, :15].reshape(3, 5)
        c2w_pb = np.eye(4, dtype=np.float64)
        c2w_pb[:3, 0] = pose_llff[:, 1]   # Right
        c2w_pb[:3, 1] = pose_llff[:, 0]   # Down
        c2w_pb[:3, 2] = -pose_llff[:, 2]  # Forward = -Back
        c2w_pb[:3, 3] = pose_llff[:, 3]
        max_t_diff = max(max_t_diff, float(np.max(np.abs(c2w_pb[:3, 3] - img["c2w_cv"][:3, 3]))))
        max_r_diff = max(max_r_diff, float(np.max(np.abs(c2w_pb[:3, :3] - img["c2w_cv"][:3, :3]))))

    print(
        f"[CHECK] Verified COLMAP sparse/0 against poses_bounds.npy: "
        f"max_rot_diff={max_r_diff:.2e}, max_trans_diff={max_t_diff:.2e}"
    )


def resolve_images_dir(dataset_path: str, preferred: str) -> str:
    candidates = [preferred, "images_4", "images_2", "images_8", "images"]
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        p = os.path.join(dataset_path, cand)
        if os.path.isdir(p) and len(os.listdir(p)) > 0:
            return cand
    raise FileNotFoundError(f"No valid image directory found under {dataset_path}")


def convert_mipnerf360(
    dataset_path: str,
    images_dir: str = "images_4",
    output_json: str = None,
    align_world: bool = True,
):
    sparse_dir = os.path.join(dataset_path, "sparse", "0")
    cameras_bin = os.path.join(sparse_dir, "cameras.bin")
    images_bin = os.path.join(sparse_dir, "images.bin")
    points3d_bin = os.path.join(sparse_dir, "points3D.bin")

    if not os.path.exists(cameras_bin) or not os.path.exists(images_bin):
        raise FileNotFoundError(f"Expected COLMAP sparse/0 binaries in {sparse_dir}")

    cameras = read_cameras_bin(cameras_bin)
    images = read_images_bin(images_bin)
    cross_check_poses_bounds(dataset_path, images)

    chosen_img_dir = resolve_images_dir(dataset_path, images_dir)
    img_folder_abs = os.path.join(dataset_path, chosen_img_dir)

    # Filter to registered images that exist in chosen_img_dir
    valid_images = []
    for img in images:
        p = os.path.join(img_folder_abs, img["name"])
        if os.path.exists(p):
            valid_images.append(img)
    if not valid_images:
        raise FileNotFoundError(f"No COLMAP registered images found in {img_folder_abs}")

    # Inspect actual image dimensions in chosen_img_dir
    sample_img_path = os.path.join(img_folder_abs, valid_images[0]["name"])
    with Image.open(sample_img_path) as im:
        img_w, img_h = im.size

    cam0 = cameras[valid_images[0]["camera_id"]]
    scale_x = img_w / float(cam0["width"])
    scale_y = img_h / float(cam0["height"])
    fx_avg = 0.5 * (cam0["fx"] + cam0["fy"])
    camera_angle_x = 2.0 * math.atan(cam0["width"] / (2.0 * fx_avg))

    c2ws_cv = np.stack([img["c2w_cv"] for img in valid_images], axis=0)
    if align_world:
        T_align = compute_rigid_alignment(c2ws_cv)
        c2ws_cv_out = np.einsum("ij,njk->nik", T_align, c2ws_cv)
    else:
        T_align = np.eye(4, dtype=np.float64)
        c2ws_cv_out = c2ws_cv

    # Build NeRF/OpenGL transforms.json frames:
    # train.py's load_dataset applies `c2w[:, 1:3] *= -1` to convert OpenGL -> OpenCV.
    # So we store OpenGL c2w = [Right, Up, Back] = c2w_cv_out with columns 1 & 2 negated.
    frames = []
    for idx, img in enumerate(valid_images):
        c2w_opengl = c2ws_cv_out[idx].copy()
        c2w_opengl[:, 1:3] *= -1.0
        rel_path = f"{chosen_img_dir}/{img['name']}"
        frames.append({
            "file_path": rel_path,
            "transform_matrix": c2w_opengl.tolist(),
        })

    cam_centers = c2ws_cv_out[:, :3, 3]

    # Process sparse SfM points3D.bin for accurate room bounds & SfM initialization
    sparse_npz_name = "sparse_points.npz"
    sparse_npz_path = os.path.join(dataset_path, sparse_npz_name)
    if os.path.exists(points3d_bin):
        pts_xyz, pts_rgb = read_points3d_bin(points3d_bin)
        R_align = T_align[:3, :3]
        t_align = T_align[:3, 3]
        pts_xyz_aligned = (pts_xyz.astype(np.float64) @ R_align.T + t_align).astype(np.float32)

        # Robust inner bounding box (2nd-98th percentile filters extreme 50m+ SfM outliers)
        p_low = np.percentile(pts_xyz_aligned, 2.0, axis=0)
        p_high = np.percentile(pts_xyz_aligned, 98.0, axis=0)
        cam_low = cam_centers.min(axis=0) - 0.5
        cam_high = cam_centers.max(axis=0) + 0.5

        box_min = np.minimum(p_low, cam_low).astype(np.float32)
        box_max = np.maximum(p_high, cam_high).astype(np.float32)
        scene_center = (0.5 * (box_min + box_max)).astype(np.float32)
        scene_extent = float(0.5 * np.max(box_max - box_min))

        # Keep SfM points within extended robust room volume (1st-99th percentile + margin)
        in_room = np.all(
            (pts_xyz_aligned >= box_min - 1.0) & (pts_xyz_aligned <= box_max + 1.0),
            axis=1,
        )
        filtered_xyz = pts_xyz_aligned[in_room]
        filtered_rgb = pts_rgb[in_room]

        np.savez(
            sparse_npz_path,
            xyz=filtered_xyz,
            rgb=filtered_rgb,
            box_min=box_min,
            box_max=box_max,
            center=scene_center,
            extent=np.array([scene_extent], dtype=np.float32),
        )
        has_sparse = True
    else:
        box_min = (cam_centers.min(axis=0) - 2.0).astype(np.float32)
        box_max = (cam_centers.max(axis=0) + 2.0).astype(np.float32)
        scene_center = (0.5 * (box_min + box_max)).astype(np.float32)
        scene_extent = float(0.5 * np.max(box_max - box_min))
        has_sparse = False

    out_dict = {
        "dataset_type": "mipnerf360",
        "images_dir": chosen_img_dir,
        "w": int(img_w),
        "h": int(img_h),
        "fl_x": float(cam0["fx"] * scale_x),
        "fl_y": float(cam0["fy"] * scale_y),
        "cx": float(cam0["cx"] * scale_x),
        "cy": float(cam0["cy"] * scale_y),
        "camera_angle_x": float(camera_angle_x),
        "aligned_world": bool(align_world),
        "scene_bounds": {
            "center": scene_center.tolist(),
            "min": box_min.tolist(),
            "max": box_max.tolist(),
            "extent": float(scene_extent),
        },
        "frames": frames,
    }
    if has_sparse:
        out_dict["sparse_points_path"] = sparse_npz_name

    if output_json is None:
        output_json = os.path.join(dataset_path, "transforms.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)

    print(f"[SUCCESS] Converted Mip-NeRF 360 scene -> {output_json}")
    print(f"  Images dir:       {chosen_img_dir} ({img_w}x{img_h}), {len(frames)} frames")
    print(f"  Intrinsics (orig): W={cam0['width']}, H={cam0['height']}, fx={cam0['fx']:.2f}, fy={cam0['fy']:.2f}")
    print(f"  camera_angle_x:   {math.degrees(camera_angle_x):.2f} deg")
    print(f"  Scene center:     {np.round(scene_center, 3).tolist()}, extent={scene_extent:.2f}")
    if has_sparse:
        print(f"  Sparse SfM cloud: {filtered_xyz.shape[0]} points saved to {sparse_npz_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Mip-NeRF 360 COLMAP dataset to QA-3DGS transforms.json")
    parser.add_argument("--dataset_path", "--input", "-i", dest="dataset_path", type=str, default="datasets/room")
    parser.add_argument("--images_dir", type=str, default="images_4", help="Downsampled image directory (default: images_4)")
    parser.add_argument("--output_json", type=str, default=None, help="Output JSON path (default: <dataset_path>/transforms.json)")
    parser.add_argument("--no_align", action="store_true", help="Disable rigid gravity-up & ray-focus world alignment")
    args = parser.parse_args()

    convert_mipnerf360(
        dataset_path=args.dataset_path,
        images_dir=args.images_dir,
        output_json=args.output_json,
        align_world=not args.no_align,
    )
