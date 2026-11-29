"""
Rendered Image Feature Extraction for 3D Gaussian Splatting Quality Assessment.
Uses the existing pure PyTorch renderer to render a deterministic subset of diagnostic views
at low resolution, extracting no-reference perceptual features and multi-view consistency.
"""

import math
import torch
import torch.nn.functional as F
import numpy as np


def get_deterministic_views(cameras: list, num_views: int = 6, target_resolution: int = None) -> list:
    """
    Selects a deterministic subset of camera views from the dataset.
    If target_resolution is specified, creates scaled camera configurations
    so the existing renderer executes quickly at low resolution.
    
    Args:
        cameras: List of camera dictionaries loaded from load_dataset().
        num_views: Number of diagnostic views to select (default 6).
        target_resolution: Target width for diagnostic rendering (e.g. 64 or 128).
        
    Returns:
        list: Deterministic diagnostic camera dictionaries.
    """
    N = len(cameras)
    if N == 0:
        return []
    
    num_views = min(num_views, N)
    if num_views == 1:
        indices = [0]
    else:
        indices = [int(round(i * (N - 1) / (num_views - 1))) for i in range(num_views)]
        # Ensure uniqueness while preserving order
        seen = set()
        indices = [x for x in indices if not (x in seen or seen.add(x))]
        
    diagnostic_cams = []
    for idx in indices:
        cam = cameras[idx]
        cam_copy = {
            'w2c': cam['w2c'],
            'c2w': cam.get('c2w', None),
            'width': cam['width'],
            'height': cam['height'],
            'fx': cam['fx'],
            'fy': cam['fy'],
            'cx': cam['cx'],
            'cy': cam['cy'],
            'gt_image': cam.get('gt_image', None),
            'orig_idx': idx
        }
        
        # Scale intrinsics if target_resolution is specified and different
        if target_resolution is not None and target_resolution != cam['width']:
            orig_W = cam['width']
            orig_H = cam['height']
            new_W = target_resolution
            new_H = int(orig_H * (target_resolution / float(orig_W)))
            scale_factor = new_W / float(orig_W)
            
            cam_copy['width'] = new_W
            cam_copy['height'] = new_H
            cam_copy['fx'] = cam['fx'] * scale_factor
            cam_copy['fy'] = cam['fy'] * scale_factor
            cam_copy['cx'] = cam['cx'] * scale_factor
            cam_copy['cy'] = cam['cy'] * scale_factor
            
            if cam_copy['gt_image'] is not None:
                gt = cam_copy['gt_image'].unsqueeze(0)
                cam_copy['gt_image'] = F.interpolate(gt, size=(new_H, new_W), mode='bilinear', align_corners=False).squeeze(0)
                
        diagnostic_cams.append(cam_copy)
        
    return diagnostic_cams


def extract_single_image_features(img: torch.Tensor) -> dict:

    """
    Extracts lightweight no-reference image quality features from a single rendered tensor (3, H, W).
    
    Features:
    - Brightness mean & luminance std (contrast)
    - Laplacian variance (focus / high-frequency sharpness)
    - Sobel edge magnitude & edge density
    - Shannon entropy of luminance
    - High-frequency energy ratio
    - Clipping/saturation ratio
    - Chroma diversity
    """
    device = img.device
    C, H, W = img.shape
    
    # 1. Convert to Luminance Y
    # Y = 0.299 R + 0.587 G + 0.114 B
    r, g, b = img[0], img[1], img[2]
    Y = 0.299 * r + 0.587 * g + 0.114 * b
    Y_clamped = torch.clamp(Y, 0.0, 1.0)
    
    brightness = float(Y_clamped.mean().item())
    contrast = float(Y_clamped.std().item())
    
    # 2. Laplacian Sharpness (High-Frequency Details)
    lap_kernel = torch.tensor([
        [0.0,  1.0, 0.0],
        [1.0, -4.0, 1.0],
        [0.0,  1.0, 0.0]
    ], device=device, dtype=torch.float32).view(1, 1, 3, 3)
    
    Y_4d = Y_clamped.unsqueeze(0).unsqueeze(0)
    lap = F.conv2d(Y_4d, lap_kernel, padding=1).squeeze()
    laplacian_var = float(torch.var(lap).item())
    
    # 3. Sobel Edge Gradient & Edge Density
    sobel_x = (torch.tensor([
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0]
    ], device=device, dtype=torch.float32) / 4.0).view(1, 1, 3, 3)
    
    sobel_y = (torch.tensor([
        [-1.0, -2.0, -1.0],
        [ 0.0,  0.0,  0.0],
        [ 1.0,  2.0,  1.0]
    ], device=device, dtype=torch.float32) / 4.0).view(1, 1, 3, 3)
    
    grad_x = F.conv2d(Y_4d, sobel_x, padding=1).squeeze()
    grad_y = F.conv2d(Y_4d, sobel_y, padding=1).squeeze()
    grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
    
    mean_edge_grad = float(grad_mag.mean().item())
    edge_density = float((grad_mag > 0.05).float().mean().item())
    
    # 4. Shannon Entropy of Luminance Distribution
    num_bins = 32
    hist = torch.histc(Y_clamped, bins=num_bins, min=0.0, max=1.0)
    p = hist / (hist.sum() + 1e-8)
    p_nonzero = p[p > 0]
    entropy = float((-torch.sum(p_nonzero * torch.log2(p_nonzero + 1e-10))).item())
    # Max possible entropy for 32 bins is log2(32) = 5.0
    normalized_entropy = float(entropy / 5.0)
    
    # 5. High-Frequency Energy Ratio
    total_energy = float(torch.sum(Y_clamped**2).item()) + 1e-6
    high_freq_energy = float(torch.sum(lap**2).item())
    hf_energy_ratio = float(min(high_freq_energy / total_energy, 1.0))
    
    # 6. Clipping & Dynamic Range
    dark_clipped = float((Y_clamped < 0.02).float().mean().item())
    bright_clipped = float((Y_clamped > 0.98).float().mean().item())
    saturation_ratio = dark_clipped + bright_clipped
    
    # 7. Color Chroma Variance
    chroma_u = r - Y_clamped
    chroma_v = b - Y_clamped
    color_variance = float((chroma_u.var() + chroma_v.var()).item())
    
    # 8. Foreground Object/Scene Coverage (Non-background pixel ratio)
    bg_diff_black = torch.norm(img, dim=0)
    bg_diff_white = torch.norm(img - 1.0, dim=0)
    is_foreground = (bg_diff_black > 0.08) & (bg_diff_white > 0.08)
    foreground_coverage = float(is_foreground.float().mean().item())
    
    return {
        "brightness": brightness,
        "contrast": contrast,
        "laplacian_var": laplacian_var,
        "mean_edge_grad": mean_edge_grad,
        "edge_density": edge_density,
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "hf_energy_ratio": hf_energy_ratio,
        "saturation_ratio": saturation_ratio,
        "color_variance": color_variance,
        "foreground_coverage": foreground_coverage,
    }


extract_image_features = extract_single_image_features


def extract_multiview_image_features(rendered_images: list) -> dict:
    """
    Extracts and aggregates features across multiple deterministic diagnostic views,
    computing mean properties and multi-view consistency.
    
    Args:
        rendered_images: List of rendered image tensors [(3, H, W), ...].
        
    Returns:
        dict: Aggregated image features and consistency metrics.
    """
    if not rendered_images:
        return _get_empty_image_features()
        
    per_view_features = [extract_single_image_features(img) for img in rendered_images]
    
    keys = per_view_features[0].keys()
    aggregated = {}
    for k in keys:
        vals = [f[k] for f in per_view_features]
        aggregated[f"img_{k}_mean"] = float(np.mean(vals))
        aggregated[f"img_{k}_std"] = float(np.std(vals))
        
    # Multi-view consistency metrics
    # Coefficient of variation (CV = std / mean) across views
    mean_bright = aggregated["img_brightness_mean"]
    std_bright = aggregated["img_brightness_std"]
    bright_cv = std_bright / (mean_bright + 1e-4)
    
    mean_contrast = aggregated["img_contrast_mean"]
    std_contrast = aggregated["img_contrast_std"]
    contrast_cv = std_contrast / (mean_contrast + 1e-4)
    
    mean_edge = aggregated["img_edge_density_mean"]
    std_edge = aggregated["img_edge_density_std"]
    edge_cv = std_edge / (mean_edge + 1e-4)
    
    # Combined multi-view visual consistency (0 = erratic, 1 = rock-solid consistency)
    # If the render is practically empty (no foreground content), consistency cannot be rewarded!
    cov = aggregated.get("img_foreground_coverage_mean", 0.0)
    if cov < 0.02 or mean_contrast < 0.02:
        multiview_consistency = 0.0
    else:
        avg_instability = (bright_cv + contrast_cv + edge_cv) / 3.0
        multiview_consistency = float(np.clip(1.0 - avg_instability, 0.0, 1.0))
        multiview_consistency *= min(1.0, cov / 0.08)
    
    aggregated["multiview_consistency"] = multiview_consistency
    aggregated["num_evaluated_views"] = len(rendered_images)
    
    return aggregated


def _get_empty_image_features() -> dict:
    return {
        "img_brightness_mean": 0.0,
        "img_brightness_std": 0.0,
        "img_contrast_mean": 0.0,
        "img_contrast_std": 0.0,
        "img_laplacian_var_mean": 0.0,
        "img_laplacian_var_std": 0.0,
        "img_mean_edge_grad_mean": 0.0,
        "img_mean_edge_grad_std": 0.0,
        "img_edge_density_mean": 0.0,
        "img_edge_density_std": 0.0,
        "img_entropy_mean": 0.0,
        "img_entropy_std": 0.0,
        "img_normalized_entropy_mean": 0.0,
        "img_normalized_entropy_std": 0.0,
        "img_hf_energy_ratio_mean": 0.0,
        "img_hf_energy_ratio_std": 0.0,
        "img_saturation_ratio_mean": 0.0,
        "img_foreground_coverage_mean": 0.0,
        "img_foreground_coverage_std": 0.0,
        "img_saturation_ratio_std": 0.0,
        "img_color_variance_mean": 0.0,
        "img_color_variance_std": 0.0,
        "multiview_consistency": 0.0,
        "num_evaluated_views": 0,
    }
