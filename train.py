import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
import math
import argparse
import time

# Quality-Aware 3DGS Module
try:
    from quality import QualityController, run_distortion_suite
except ImportError:
    QualityController = None
    run_distortion_suite = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. MATHEMATICAL UTILITIES
# ==========================================
def q_to_rot_matrix(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        1 - 2 * (y**2 + z**2), 2 * (x*y - w*z),     2 * (x*z + w*y),
        2 * (x*y + w*z),       1 - 2 * (x**2 + z**2), 2 * (y*z - w*x),
        2 * (x*z - w*y),       2 * (y*z + w*x),       1 - 2 * (x**2 + y**2)
    ], dim=1).reshape(-1, 3, 3)
    return R

def compute_cov3d(scale, rot):
    S = torch.zeros((scale.shape[0], 3, 3), device=scale.device)
    S[:, 0, 0] = scale[:, 0]
    S[:, 1, 1] = scale[:, 1]
    S[:, 2, 2] = scale[:, 2]
    R = q_to_rot_matrix(rot)
    M = torch.bmm(R, S)
    return torch.bmm(M, M.transpose(1, 2))

def project_cov3d_to_cov2d(cov3d, view_pos, focal_x, focal_y, W, H):
    x, y, z = view_pos[:, 0], view_pos[:, 1], view_pos[:, 2]
    z = torch.clamp(z, min=1e-3)
    
    J = torch.zeros((view_pos.shape[0], 2, 3), device=view_pos.device)
    J[:, 0, 0] = focal_x / z
    J[:, 0, 2] = -(focal_x * x) / (z**2)
    J[:, 1, 1] = focal_y / z
    J[:, 1, 2] = -(focal_y * y) / (z**2)
    
    cov2d = torch.bmm(J, torch.bmm(cov3d, J.transpose(1, 2)))
    cov2d[:, 0, 0] += 0.3
    cov2d[:, 1, 1] += 0.3
    return cov2d

# ==========================================
# 2. SCENE REPRESENTATION & ADAPTIVE BOUNDS
# ==========================================
def get_scene_bounds(cameras):
    """
    Computes scene bounds adaptively from camera poses (or dataset scene_bounds metadata).
    - If dataset provides explicit scene_bounds (e.g. Mip-NeRF 360), uses those bounds directly.
    - If cameras point inward (single object), centers Gaussians on the focus point with tight radius (~1.0-1.2).
    - If cameras move through space (scene / room), spans across the visible camera trajectory.
    """
    scene_meta = cameras[0].get('scene_meta', {}) if cameras else {}
    if 'scene_bounds' in scene_meta and scene_meta['scene_bounds'] is not None:
        sb = scene_meta['scene_bounds']
        center = torch.tensor(sb['center'], dtype=torch.float32)
        extent = float(sb['extent'])
        return center, extent

    centers = torch.stack([cam['c2w'][:3, 3] for cam in cameras])
    scene_center = centers.mean(dim=0)
    forwards = torch.stack([cam['c2w'][:3, 2] for cam in cameras]) # In OpenCV w2c, forward is +Z in c2w
    rad = torch.norm(centers - scene_center, dim=-1).mean().item()
    
    # Check convergence of camera optical axes
    focus_pts = centers + forwards * rad
    focus_center = focus_pts.mean(dim=0)
    focus_spread = torch.norm(focus_pts - focus_center, dim=-1).mean().item()
    
    if focus_spread < rad * 0.4:
        # Inward-facing Object (e.g. Lego or scanned object): tightly bound around focus point
        center = focus_center.cpu()
        extent = min(1.3, max(0.8, rad * 0.35))
    else:
        # Complex Scene / Room trajectory (e.g. TUM, desk): span across camera bounds
        center = scene_center.cpu()
        extent = max(1.5, rad * 0.8)
    return center, extent

class GaussianModel(nn.Module):
    def __init__(self, num_points, scene_center=None, scene_extent=1.0, sparse_points_path=None):
        super().__init__()
        if num_points == 0:
            # Empty model for loading from PLY
            self.xyz = nn.Parameter(torch.empty(0, 3))
            self.features_dc = nn.Parameter(torch.empty(0, 3))
            self.scaling = nn.Parameter(torch.empty(0, 3))
            self.rotation = nn.Parameter(torch.empty(0, 4))
            self.opacity = nn.Parameter(torch.empty(0, 1))
            return

        if sparse_points_path is not None and os.path.exists(sparse_points_path):
            # Dataset-specific COLMAP/SfM initialization (e.g. Mip-NeRF 360 room)
            data = np.load(sparse_points_path)
            pts_xyz = data['xyz'].astype(np.float32)
            pts_rgb = data['rgb'].astype(np.float32)
            rng = np.random.default_rng(42)
            if len(pts_xyz) >= num_points:
                idx = rng.choice(len(pts_xyz), size=num_points, replace=False)
                sampled_xyz = pts_xyz[idx]
                sampled_rgb = pts_rgb[idx]
            else:
                idx = rng.choice(len(pts_xyz), size=num_points, replace=True)
                sampled_xyz = pts_xyz[idx] + rng.normal(0.0, 0.02, size=(num_points, 3)).astype(np.float32)
                sampled_rgb = pts_rgb[idx]

            self.xyz = nn.Parameter(torch.from_numpy(sampled_xyz).float())
            rgb_clipped = np.clip(sampled_rgb, 1e-3, 1.0 - 1e-3)
            self.features_dc = nn.Parameter(torch.from_numpy(-np.log(1.0 / rgb_clipped - 1.0)).float())

            # Adaptive initial scale from local 3-NN SfM spacing
            try:
                from scipy.spatial import cKDTree
                k_nn = min(4, len(sampled_xyz))
                dists, _ = cKDTree(sampled_xyz).query(sampled_xyz, k=k_nn)
                nn_dist = np.mean(dists[:, 1:], axis=1) if k_nn > 1 else np.full(num_points, 0.05)
                init_scale = np.clip(nn_dist * 0.6, 0.015, 0.25).astype(np.float32)
                self.scaling = nn.Parameter(torch.log(torch.from_numpy(np.repeat(init_scale[:, None], 3, axis=1)).float()))
            except Exception:
                base_scale = max(0.02, min(0.15, float(scene_extent) / (max(num_points, 100) ** (1/3) * 1.5)))
                self.scaling = nn.Parameter(torch.log(torch.rand(num_points, 3) * base_scale + base_scale * 0.5))

            self.rotation = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(num_points, 1))
            self.opacity = nn.Parameter(torch.zeros(num_points, 1)) # Sigmoid(0) = 0.5
            print(f"[INIT] Initialized {num_points} Gaussians from SfM sparse cloud ({len(pts_xyz)} pts)")
            return
            
        if scene_center is None:
            scene_center = torch.zeros(3)
        elif isinstance(scene_center, torch.Tensor):
            scene_center = scene_center.detach().cpu().float()
        elif isinstance(scene_center, np.ndarray):
            scene_center = torch.tensor(scene_center).float()
            
        # Initialize Gaussians tightly distributed inside the visible scene/object bounds
        rand_offset = (torch.rand(num_points, 3) * 2.0 - 1.0) * float(scene_extent)
        self.xyz = nn.Parameter(rand_offset + scene_center.view(1, 3))
        self.features_dc = nn.Parameter(torch.rand(num_points, 3)) # RGB
        # Adaptive initial scale based on scene extent and point count (tight discs, not giant balloons)
        base_scale = max(0.008, min(0.035, float(scene_extent) / (max(num_points, 100) ** (1/3) * 1.5)))
        self.scaling = nn.Parameter(torch.log(torch.rand(num_points, 3) * base_scale + base_scale * 0.5))
        self.rotation = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(num_points, 1))
        self.opacity = nn.Parameter(torch.zeros(num_points, 1)) # Sigmoid(0) = 0.5

    def get_xyz(self): return self.xyz
    def get_features(self): return torch.sigmoid(self.features_dc)
    def get_scaling(self): return torch.clamp(torch.exp(self.scaling), max=10.0)
    def get_rotation(self): return self.rotation
    def get_opacity(self): return torch.sigmoid(self.opacity)

    def save_ply(self, path):
        # 1. Opacity Culling (Delete invisible points to save space!)
        opacities = self.get_opacity().detach().cpu()
        mask = (opacities > 0.01).squeeze()
        
        xyz = self.xyz.detach().cpu()[mask].numpy()
        # 2. Float16 Quantization for colors
        f_dc = self.get_features().detach().cpu()[mask].half().float().numpy() 
        opacity = opacities[mask].numpy()
        scale = self.get_scaling().detach().cpu()[mask].numpy()
        rot = F.normalize(self.rotation.detach().cpu()[mask], dim=-1).numpy()
        
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                 ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
                 ('opacity', 'f4'),
                 ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
                 ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')]
        
        elements = np.empty(xyz.shape[0], dtype=dtype)
        attributes = np.concatenate((xyz, f_dc, opacity, scale, rot), axis=1)
        elements[:] = list(map(tuple, attributes))
        
        with open(path, 'wb') as f:
            f.write(b"ply\nformat binary_little_endian 1.0\n")
            f.write(f"element vertex {xyz.shape[0]}\n".encode())
            f.write(b"property float x\nproperty float y\nproperty float z\n")
            f.write(b"property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n")
            f.write(b"property float opacity\n")
            f.write(b"property float scale_0\nproperty float scale_1\nproperty float scale_2\n")
            f.write(b"property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n")
            f.write(b"end_header\n")
            f.write(elements.tobytes())
            
    def load_ply(self, path):
        with open(path, 'rb') as f:
            content = f.read()
        
        header_end = content.find(b'end_header\n') + 11
        vertex_line = [line for line in content[:header_end].split(b'\n') if b'element vertex' in line][0]
        num_points = int(vertex_line.split()[2])
        
        dtype = np.dtype([('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                 ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
                 ('opacity', 'f4'),
                 ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
                 ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')])
        
        elements = np.frombuffer(content[header_end:], dtype=dtype)
        
        self.xyz = nn.Parameter(torch.tensor(np.stack((elements['x'], elements['y'], elements['z']), axis=-1)).float())
        # Invert sigmoid on colors so render() does not apply sigmoid twice!
        f_colors = np.clip(np.stack((elements['f_dc_0'], elements['f_dc_1'], elements['f_dc_2']), axis=-1), 1e-4, 1.0 - 1e-4)
        self.features_dc = nn.Parameter(torch.tensor(-np.log(1.0 / f_colors - 1.0)).float())
        
        # Inverse sigmoid for opacity: -ln(1/y - 1)
        op = np.clip(elements['opacity'], 1e-4, 1.0 - 1e-4)
        self.opacity = nn.Parameter(torch.tensor(-np.log(1.0/op - 1.0)).unsqueeze(1).float())
        
        # Inverse exp for scaling
        sc = np.clip(np.stack((elements['scale_0'], elements['scale_1'], elements['scale_2']), axis=-1), 1e-4, None)
        self.scaling = nn.Parameter(torch.log(torch.tensor(sc).float()))
        
        rot = np.stack((elements['rot_0'], elements['rot_1'], elements['rot_2'], elements['rot_3']), axis=-1)
        self.rotation = nn.Parameter(torch.tensor(rot).float())

        print(f"Loaded optimized point cloud with {num_points} Gaussians from {path}")

# ==========================================
# 3. PURE PYTORCH RASTERIZER
# ==========================================
def render(camera_info, model: GaussianModel, bg_color):
    W, H = camera_info['width'], camera_info['height']
    fx, fy, cx, cy = camera_info['fx'], camera_info['fy'], camera_info['cx'], camera_info['cy']
    w2c = camera_info['w2c']
    
    xyz = model.get_xyz()
    color, scale = model.get_features(), model.get_scaling()
    rot, opacity = model.get_rotation(), model.get_opacity()
    
    xyz_homo = torch.cat([xyz, torch.ones((xyz.shape[0], 1), device=device)], dim=1)
    view_pos = torch.matmul(w2c, xyz_homo.T).T[:, :3]
    
    valid_mask = view_pos[:, 2] > 0.1
    if valid_mask.sum() == 0: return bg_color.view(3, 1, 1).expand(3, H, W) + (model.get_xyz()[0,0] * 0.0) # Dummy grad link
        
    view_pos, color, scale, rot, opacity = view_pos[valid_mask], color[valid_mask], scale[valid_mask], rot[valid_mask], opacity[valid_mask]
    
    z = view_pos[:, 2]
    u = (view_pos[:, 0] * fx / z) + cx
    v = (view_pos[:, 1] * fy / z) + cy
    uv = torch.stack([u, v], dim=1)
    
    cov3d = compute_cov3d(scale, rot)
    cov2d = project_cov3d_to_cov2d(cov3d, view_pos, fx, fy, W, H)

    # Exact 4-sigma screen overlap culling (since dist2 >= 16.0 is masked to 0.0)
    rx = 4.0 * torch.sqrt(torch.clamp(cov2d[:, 0, 0], min=1e-5)) + 1.0
    ry = 4.0 * torch.sqrt(torch.clamp(cov2d[:, 1, 1], min=1e-5)) + 1.0
    screen_mask = (u + rx >= 0) & (u - rx < W) & (v + ry >= 0) & (v - ry < H)
    if screen_mask.sum() == 0: return bg_color.view(3, 1, 1).expand(3, H, W) + (model.get_xyz()[0,0] * 0.0) # Dummy grad link
        
    view_pos, uv, cov2d, color, opacity, z = (
        view_pos[screen_mask], uv[screen_mask], cov2d[screen_mask],
        color[screen_mask], opacity[screen_mask], z[screen_mask]
    )
    
    det = torch.clamp(cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0], min=1e-5)
    
    inv_cov2d = torch.zeros_like(cov2d)
    inv_cov2d[:, 0, 0], inv_cov2d[:, 1, 1] = cov2d[:, 1, 1] / det, cov2d[:, 0, 0] / det
    inv_cov2d[:, 0, 1], inv_cov2d[:, 1, 0] = -cov2d[:, 0, 1] / det, -cov2d[:, 1, 0] / det
    
    sorted_indices = torch.argsort(z, descending=False)
    uv, inv_cov2d, opacity, color = uv[sorted_indices], inv_cov2d[sorted_indices], opacity[sorted_indices], color[sorted_indices]
    
    # Force grid to be float32 to prevent float16 overflow (inf/NaN) at resolutions > 256
    y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    grid = torch.stack([x_grid, y_grid], dim=-1).float()
    
    out_color = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    transmittance = torch.ones((H, W, 1), device=device, dtype=torch.float32)
    
    # Scale chunk size and use gradient checkpointing above 160x160 so 8GB GPUs don't OOM with 10k+ points
    high_res = (H * W) > (160 * 160)
    chunk_size = 512 if high_res else 1024
    
    def compute_chunk(mu, inv_cov, op, c, trans):
        # Fully Vectorized In-Place Math
        dx = grid[:,:,0:1] - mu[:, 0].view(1, 1, -1)
        dy = grid[:,:,1:2] - mu[:, 1].view(1, 1, -1)
        dist2 = dx.pow(2) * inv_cov[:,0,0].view(1,1,-1)
        dist2.add_(2 * dx * dy * inv_cov[:,0,1].view(1,1,-1))
        dist2.add_(dy.pow(2) * inv_cov[:,1,1].view(1,1,-1))
        
        alpha_chunk = torch.exp(-0.5 * dist2.half()) * op.view(1, 1, -1)
        alpha_chunk.masked_fill_(dist2.half() >= 16.0, 0.0)
            
        T = torch.cat([torch.ones(H, W, 1, device=device, dtype=torch.half), torch.cumprod(torch.clamp(1.0 - alpha_chunk[:, :, :-1], min=1e-4), dim=2)], dim=2)
        weight = T * alpha_chunk
        
        color_upd = (trans.half() * torch.matmul(weight, c)).float()
        trans_upd = torch.prod(torch.clamp(1.0 - alpha_chunk.float(), min=1e-4), dim=2, keepdim=True)
        return color_upd, trans_upd
    
    for i in range(0, view_pos.shape[0], chunk_size):
        # Early Stopping: If all pixels are saturated, skip the remaining points entirely!
        if transmittance.max() < 1e-3:
            break
        end = min(i + chunk_size, view_pos.shape[0])
        
        mu_chunk = uv[i:end]
        inv_cov_chunk = inv_cov2d[i:end]
        op_chunk = opacity[i:end].half()
        c_chunk = color[i:end].half()
        
        if high_res and torch.is_grad_enabled():
            color_update, trans_update = torch.utils.checkpoint.checkpoint(
                compute_chunk, mu_chunk, inv_cov_chunk, op_chunk, c_chunk, transmittance,
                use_reentrant=False
            )
        else:
            color_update, trans_update = compute_chunk(mu_chunk, inv_cov_chunk, op_chunk, c_chunk, transmittance)
        
        out_color = out_color + color_update
        transmittance = transmittance * trans_update
            
    return (out_color + transmittance * bg_color.view(1, 1, 3)).permute(2, 0, 1)

def ssim(img1, img2):
    mu1 = F.avg_pool2d(img1.unsqueeze(0), 11, 1, 5)
    mu2 = F.avg_pool2d(img2.unsqueeze(0), 11, 1, 5)
    sigma1_sq = F.avg_pool2d(img1.unsqueeze(0)**2, 11, 1, 5) - mu1**2
    sigma2_sq = F.avg_pool2d(img2.unsqueeze(0)**2, 11, 1, 5) - mu2**2
    sigma12 = F.avg_pool2d(img1.unsqueeze(0)*img2.unsqueeze(0), 11, 1, 5) - mu1*mu2
    C1, C2 = 0.0001, 0.0009
    return (((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))).mean()

# ==========================================
# 4. DATA LOADING
# ==========================================
def load_dataset(path, target_size=128, white_background=False):
    json_path = os.path.join(path, "transforms_train.json")
    if not os.path.exists(json_path):
        json_path = os.path.join(path, "transforms.json") # Fallback for real-world scenes
    with open(json_path, 'r') as f: meta = json.load(f)
    cameras = []
    print(f"Loading {len(meta['frames'])} images from {path}...")
    for frame in meta['frames']:
        base_path = os.path.join(path, frame['file_path'])
        img_path = next((base_path + ext for ext in ['.png', '.jpeg', '.jpg'] if os.path.exists(base_path + ext)), base_path if os.path.exists(base_path) else None)
        if not img_path: continue
        
        image = Image.open(img_path)
        if image.mode == 'RGBA':
            bg = Image.new('RGB', image.size, (255, 255, 255) if white_background else (0, 0, 0))
            bg.paste(image, mask=image.split()[3])
            image = bg
        else:
            image = image.convert("RGB")
        orig_W, orig_H = image.size
        # Correctly scale the height to preserve aspect ratio!
        new_W = target_size
        new_H = int(orig_H * (target_size / float(orig_W)))
        img_tensor = torch.from_numpy(np.array(image.resize((new_W, new_H), Image.Resampling.BILINEAR))).float() / 255.0
        
        c2w = torch.tensor(frame['transform_matrix']).float()
        c2w[:, 1:3] *= -1 # Coordinate system fix
        
        if 'fl_x' in meta and meta.get('w', 0) > 0:
            scale_x = new_W / float(meta['w'])
            scale_y = new_H / float(meta.get('h', orig_H))
            fx = float(meta['fl_x']) * scale_x
            fy = float(meta.get('fl_y', meta['fl_x'])) * scale_y
            cx = float(meta.get('cx', meta['w'] / 2.0)) * scale_x
            cy = float(meta.get('cy', meta.get('h', orig_H) / 2.0)) * scale_y
        else:
            fx = (.5 * orig_W / np.tan(.5 * meta.get('camera_angle_x', math.pi/2.0))) * (new_W / orig_W)
            fy = fx
            cx = new_W / 2.0
            cy = new_H / 2.0
        cameras.append({
            'w2c': torch.linalg.inv(c2w).to(device), 'width': new_W, 'height': new_H,
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'gt_image': img_tensor.to(device).permute(2, 0, 1), 'c2w': c2w.to(device)
        })
    if len(cameras) > 0 and ('dataset_type' in meta or 'scene_bounds' in meta or 'sparse_points_path' in meta):
        sparse_rel = meta.get('sparse_points_path', None)
        cameras[0]['scene_meta'] = {
            'dataset_type': meta.get('dataset_type', None),
            'scene_bounds': meta.get('scene_bounds', None),
            'sparse_points_path': os.path.join(path, sparse_rel) if sparse_rel else None,
        }
    return cameras

# ==========================================
# 5. NOVEL VIEW SYNTHESIS (3D VIDEO)
# ==========================================
def _render_room_trajectory(model, cameras, output_dir, num_frames=60, bg_color=None):
    """Renders a smooth novel-view indoor trajectory interpolated along the longest contiguous camera path."""
    print(f"Rendering Room Novel-View Trajectory ({num_frames} frames)...")
    video_dir = os.path.join(output_dir, "video_frames")
    os.makedirs(video_dir, exist_ok=True)
    if bg_color is None:
        bg_color = torch.tensor([0.0, 0.0, 0.0], device=device)

    centers = torch.stack([cam['c2w'][:3, 3] for cam in cameras]).cpu().numpy()
    if len(cameras) > 2:
        steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        med_step = float(np.median(steps)) if len(steps) > 0 else 1.0
        jump_thresh = max(1.0, 3.5 * med_step)
        breaks = np.where(steps > jump_thresh)[0]
        bounds = [-1] + breaks.tolist() + [len(cameras) - 1]
        best_start, best_end = 0, len(cameras) - 1
        best_len = 0
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg_start = b0 + 1
            seg_end = b1
            if (seg_end - seg_start + 1) > best_len:
                best_len = seg_end - seg_start + 1
                best_start, best_end = seg_start, seg_end
        arc_cams = cameras[best_start:best_end + 1]
    else:
        arc_cams = cameras

    M = len(arc_cams)
    arc_pos = torch.stack([c['c2w'][:3, 3] for c in arc_cams]).cpu().numpy()
    arc_fwd = torch.stack([c['c2w'][:3, 2] for c in arc_cams]).cpu().numpy()
    arc_up = torch.stack([-c['c2w'][:3, 1] for c in arc_cams]).cpu().numpy()

    cam0 = cameras[0]
    saved_frames = []
    for i in range(num_frames):
        # Smooth continuous position in [0, M-1]
        u = (i / max(1, num_frames - 1)) * (M - 1)
        idx0 = min(int(math.floor(u)), M - 1)
        idx1 = min(idx0 + 1, M - 1)
        alpha = u - idx0

        # Local smoothed interpolation across neighboring poses for jitter-free novel views
        pos = (1.0 - alpha) * arc_pos[idx0] + alpha * arc_pos[idx1]
        fwd = (1.0 - alpha) * arc_fwd[idx0] + alpha * arc_fwd[idx1]
        up = (1.0 - alpha) * arc_up[idx0] + alpha * arc_up[idx1]

        fwd_t = F.normalize(torch.tensor(fwd, dtype=torch.float32, device=device), dim=0)
        up_t = F.normalize(torch.tensor(up, dtype=torch.float32, device=device), dim=0)
        right_t = F.normalize(torch.linalg.cross(fwd_t, up_t), dim=0)
        down_t = F.normalize(torch.linalg.cross(fwd_t, right_t), dim=0)

        c2w = torch.eye(4, device=device)
        c2w[:3, 0] = right_t
        c2w[:3, 1] = down_t
        c2w[:3, 2] = fwd_t
        c2w[:3, 3] = torch.tensor(pos, dtype=torch.float32, device=device)

        test_cam = cam0.copy()
        test_cam['w2c'] = torch.linalg.inv(c2w)
        test_cam['c2w'] = c2w

        with torch.no_grad():
            rendered = render(test_cam, model, bg_color)
            out_img = (torch.clamp(rendered, 0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(out_img)
            pil_img.save(os.path.join(video_dir, f"frame_{i:04d}.png"))
            saved_frames.append(pil_img)

    gif_path = os.path.join(output_dir, "flythrough.gif")
    if len(saved_frames) > 0:
        saved_frames[0].save(
            gif_path,
            format='GIF',
            append_images=saved_frames[1:],
            save_all=True,
            duration=60,
            loop=0
        )
    print(f"Room trajectory saved to {video_dir} ({len(saved_frames)} frames)!")
    print(f"Animated GIF generated: {gif_path}")


def render_trajectory(model, cameras, output_dir, num_frames=60, bg_color=None):
    """Renders a smooth 3D video fly-through for the research paper evaluation."""
    scene_meta = cameras[0].get('scene_meta', {}) if cameras else {}
    if scene_meta.get('dataset_type') == 'mipnerf360':
        _render_room_trajectory(model, cameras, output_dir, num_frames=num_frames, bg_color=bg_color)
        return

    print(f"Rendering 3D Trajectory Video ({num_frames} frames)...")
    video_dir = os.path.join(output_dir, "video_frames")
    os.makedirs(video_dir, exist_ok=True)
    
    # Object is at the origin (0, 0, 0)
    scene_center = torch.zeros(3, device=device)
    centers = torch.stack([cam['c2w'][:3, 3] for cam in cameras])
    
    # Radius is the average distance from origin to original cameras
    radius = torch.norm(centers, dim=1).mean()
    
    # We want to orbit at the average Z-height of the original cameras
    z_height = centers[:, 2].mean()
    
    if bg_color is None:
        bg_color = torch.tensor([0.0, 0.0, 0.0], device=device)
    cam = cameras[0] # Use intrinsic parameters of first camera
    
    saved_frames = []
    for i in range(num_frames):
        angle = (i / num_frames) * 2 * math.pi
        
        # Spiral motion (Orbit in X-Y plane around the origin)
        cam_x = radius * math.cos(angle)
        cam_y = radius * math.sin(angle)
        cam_z = z_height + math.sin(angle * 2) * (radius * 0.1)
        
        c2w = torch.eye(4, device=device)
        c2w[0, 3], c2w[1, 3], c2w[2, 3] = cam_x, cam_y, cam_z
        
        # Look exactly at the bulldozer (the origin)
        forward = F.normalize(scene_center - c2w[:3, 3], dim=0)
        up_world = torch.tensor([0.0, 0.0, 1.0], device=device)
        right = F.normalize(torch.linalg.cross(forward, up_world), dim=0)
        down = F.normalize(torch.linalg.cross(forward, right), dim=0) # OpenCV Y is down
        
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2] = right, down, forward
        
        test_cam = cam.copy()
        test_cam['w2c'] = torch.linalg.inv(c2w)
        
        with torch.no_grad():
            rendered = render(test_cam, model, bg_color)
            out_img = (rendered.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(out_img)
            pil_img.save(os.path.join(video_dir, f"frame_{i:04d}.png"))
            saved_frames.append(pil_img)
            
    gif_path = os.path.join(output_dir, "flythrough.gif")
    if len(saved_frames) > 0:
        saved_frames[0].save(
            gif_path,
            format='GIF',
            append_images=saved_frames[1:],
            save_all=True,
            duration=50,
            loop=0
        )
    print(f"Trajectory saved to {video_dir}!")
    print(f"Animated GIF generated: {gif_path}")

def save_checkpoint(path, model, optimizer, scheduler, iteration, quality_controller=None):
    checkpoint = {
        'iteration': iteration,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
    }
    if quality_controller is not None:
        checkpoint['quality_controller_state'] = quality_controller.state_dict()
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path} at iteration {iteration}")

# ==========================================
# 6. MAIN TRAINING LOOP
# ==========================================
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Auto-scale intervals smartly based on the chosen total iterations
    if args.quality_interval >= args.iterations:
        args.quality_interval = max(50, args.iterations // 4)
    if args.quality_min_iterations is None:
        args.quality_min_iterations = max(args.quality_interval, int(args.iterations * 0.35))
    if args.save_freq > args.iterations:
        args.save_freq = max(50, args.iterations // 2)
        
    device_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    print(f"\n========================================================")
    print(f"[DEVICE] Main 3DGS Pipeline: {device.type.upper()} ({device_name})")
    if args.quality_aware:
        print(f"[DEVICE] Quality Assessment Module: CPU (Zero VRAM impact)")
    print(f"========================================================\n")
    cameras = load_dataset(args.dataset_path, args.resolution, args.white_background)
    scene_center, scene_extent = get_scene_bounds(cameras)
    print(f"[BOUNDS] Estimated Scene Center: {scene_center.cpu().numpy().round(2)}, Extent Radius: {scene_extent:.2f}")
    
    sparse_points_path = cameras[0].get('scene_meta', {}).get('sparse_points_path') if cameras else None
    model = GaussianModel(
        args.num_points,
        scene_center=scene_center,
        scene_extent=scene_extent,
        sparse_points_path=sparse_points_path
    ).to(device)
    optimizer = torch.optim.Adam([
        {'params': [model.xyz], 'lr': 1.6e-4},
        {'params': [model.features_dc], 'lr': 0.0025},
        {'params': [model.opacity], 'lr': 0.05},
        {'params': [model.scaling], 'lr': 0.005},
        {'params': [model.rotation], 'lr': 0.001}
    ])
    
    # Official 3DGS schedule: Only decay xyz (position) learning rate
    def xyz_decay(step):
        return (0.01) ** (step / args.iterations)
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, 
        lr_lambda=[xyz_decay, lambda _: 1.0, lambda _: 1.0, lambda _: 1.0, lambda _: 1.0]
    )
    
    # Mixed Precision Scaler for VRAM savings
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    
    bg_color = torch.tensor([1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device=device)
    
    # Initialize Quality Controller if requested
    quality_controller = None
    if args.quality_aware:
        if QualityController is None:
            print("[WARNING] Quality module not found. Falling back to standard baseline training.")
        else:
            print(f"[QUALITY] Initializing Quality-Aware Adaptive Controller (check interval: {args.quality_interval}, threshold: {args.quality_threshold})...")
            quality_controller = QualityController(
                cameras=cameras,
                render_fn=render,
                bg_color=bg_color,
                output_dir=args.output_dir,
                quality_interval=args.quality_interval,
                quality_threshold=args.quality_threshold,
                quality_min_improvement=args.quality_min_improvement,
                quality_patience=args.quality_patience,
                quality_min_iterations=args.quality_min_iterations,
                quality_max_iterations=args.iterations,
                quality_resolution=args.quality_resolution,
                quality_views=args.quality_views,
            )
            
    start_iter = 0
    if args.resume_checkpoint and os.path.exists(args.resume_checkpoint):
        checkpoint = torch.load(args.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        start_iter = checkpoint['iteration'] + 1
        if quality_controller is not None and 'quality_controller_state' in checkpoint:
            quality_controller.load_state_dict(checkpoint['quality_controller_state'])
        print(f"Resumed from checkpoint: {args.resume_checkpoint} at iteration {start_iter}")

    best_loss = float('inf')
    best_img_path = None
    
    print(f"Starting training from iteration {start_iter} for {args.iterations} iterations...")
    start_time = time.time()
    
    stopped_early = False
    for i in range(start_iter, args.iterations):
        optimizer.zero_grad()
        
        cam = cameras[np.random.randint(0, len(cameras))]
        
        rendered_img = render(cam, model, bg_color)
        loss = 0.8 * F.l1_loss(rendered_img, cam['gt_image']) + 0.2 * (1.0 - ssim(rendered_img, cam['gt_image']))
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        # Adaptive Quality Evaluation
        if quality_controller is not None:
            quality_controller.record_loss(i, loss.item())
            if quality_controller.should_check(i):
                decision = quality_controller.step(i, model, loss.item())
                if decision.startswith("EARLY_STOP"):
                    print(f"\n[QUALITY CONTROLLER] Early stopping triggered: {decision} at iteration {i}!")
                    # Save a final progress render at early stopping point
                    with torch.no_grad():
                        fixed_cam = cameras[0]
                        eval_img = render(fixed_cam, model, bg_color)
                        out_img = (eval_img.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        save_path = os.path.join(args.output_dir, f"render_{i}.png")
                        Image.fromarray(out_img).save(save_path)
                    if args.save_checkpoint:
                        ckpt_path = os.path.join(args.output_dir, "checkpoint.pt")
                        save_checkpoint(ckpt_path, model, optimizer, scheduler, i, quality_controller)
                    stopped_early = True
                    break
        
        if i % 10 == 0:
            if i > start_iter:
                elapsed = time.time() - start_time
                completed_iters = i - start_iter
                eta_seconds = (elapsed / completed_iters) * (args.iterations - i)
                eta_str = f"{int(eta_seconds // 60)}m {int(eta_seconds % 60)}s"
            else:
                eta_str = "Calculating..."
            
            print(f"Iter {i:05d}/{args.iterations} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f} | ETA: {eta_str}")
            
        if (i+1) % args.save_freq == 0 or i == args.iterations - 1:
            # Render a FIXED camera (cameras[0]) so we can compare apples-to-apples visually
            with torch.no_grad():
                fixed_cam = cameras[0]
                eval_img = render(fixed_cam, model, bg_color)
                out_img = (eval_img.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                save_path = os.path.join(args.output_dir, f"render_{i}.png")
                Image.fromarray(out_img).save(save_path)
                print(f"Saved progress image: {save_path}")
            if args.save_checkpoint:
                ckpt_path = os.path.join(args.output_dir, "checkpoint.pt")
                save_checkpoint(ckpt_path, model, optimizer, scheduler, i, quality_controller)
            
    total_time = time.time() - start_time
    if device.type == 'cuda':
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[VRAM] Peak GPU memory allocated: {peak_vram_gb:.2f} GB")
    print(f"Training {'completed early' if stopped_early else 'finished'} in {total_time:.2f}s!")
    
    ply_path = os.path.join(args.output_dir, "optimized_scene.ply")
    model.save_ply(ply_path)
    
    if quality_controller is not None:
        quality_controller.finish(total_time)
        
    if args.run_distortions and run_distortion_suite is not None:
        run_distortion_suite(
            model=model,
            cameras=cameras,
            render_fn=render,
            bg_color=bg_color,
            output_dir=os.path.join(args.output_dir, "distortion_benchmark"),
            num_views=args.quality_views,
            resolution=args.quality_resolution
        )
    
    if args.render_video:
        render_trajectory(model, cameras, args.output_dir, num_frames=args.video_frames, bg_color=bg_color)

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hardware-Agnostic PyTorch 3DGS (Quality-Aware Adaptive)")
    parser.add_argument("--dataset_path", "--input", "--input_path", "--input_dir", "-s", "--source_path", dest="dataset_path", type=str, default="datasets/lego", help="Path to dataset folder containing transforms_train.json (default: datasets/lego)")
    parser.add_argument("--output_dir", type=str, default="outputs/experiment_1", help="Where to save renders")
    parser.add_argument("--iterations", type=int, default=10000, help="Number of training iterations")
    parser.add_argument("--num_points", type=int, default=5000, help="Number of 3D Gaussians")
    parser.add_argument("--resolution", "--res", "-r", dest="resolution", type=int, default=128, help="Resolution to train at (lower is faster, e.g. 128, 256, 400, 800)")
    parser.add_argument("--save_freq", type=int, default=1000, help="Save a training snapshot every X iterations")
    parser.add_argument("--render_video", type=str2bool, nargs='?', const=True, default=True, help="Generate 360 flythrough video and GIF at end (default: True)")
    parser.add_argument("--video_frames", type=int, default=60, help="Number of frames in the 360-degree video")
    parser.add_argument("--white_background", action="store_true", help="Train on a white background instead of black")
    
    # Checkpointing arguments
    parser.add_argument("--save_checkpoint", type=str2bool, nargs='?', const=True, default=True, help="Save checkpoint.pt automatically (default: True)")
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="Path to checkpoint.pt to resume training from")
    
    # Quality-Aware Controller arguments (enabled by default with smart tuning)
    parser.add_argument("--quality_aware", type=str2bool, nargs='?', const=True, default=True, help="Enable Quality-Aware Controller (default: True, pass false for baseline)")
    parser.add_argument("--quality_interval", type=int, default=1000, help="Evaluate quality every N iterations (default: 1000)")
    parser.add_argument("--quality_threshold", type=float, default=8.0, help="NRQS convergence threshold (0-10) for early stopping")
    parser.add_argument("--quality_min_improvement", type=float, default=0.03, help="Minimum NRQS improvement to avoid stagnation")
    parser.add_argument("--quality_patience", type=int, default=4, help="Consecutive stagnation checks before early stopping")
    parser.add_argument("--quality_min_iterations", type=int, default=15000, help="Minimum iterations before early stopping can trigger (default: auto 35% of iterations)")
    parser.add_argument("--quality_resolution", type=int, default=128, help="Resolution for diagnostic quality renders")
    parser.add_argument("--quality_views", type=int, default=6, help="Number of deterministic diagnostic camera views")
    parser.add_argument("--run_distortions", action="store_true", help="Run controlled distortion benchmark after training")
    
    args = parser.parse_args()
    main(args)
