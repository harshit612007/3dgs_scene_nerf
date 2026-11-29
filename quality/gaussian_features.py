"""
Gaussian-Level Feature Extraction for 3D Gaussian Splatting Quality Assessment.
Extracts geometric, physical, density, scale anisotropy, opacity, and structural consistency metrics
directly from the explicit GaussianModel representation.
"""

import torch
import numpy as np


def extract_gaussian_features(model, max_sample_points: int = 1000) -> dict:
    """
    Extracts comprehensive Gaussian-level quality features from a GaussianModel.
    
    Args:
        model: GaussianModel instance from train.py.
        max_sample_points: Maximum number of points sampled for k-NN distance math
                           to maintain <10ms execution time during training.
                           
    Returns:
        dict: Extracted geometric and physical quality features.
    """
    with torch.no_grad():
        # Move extracted tensors to CPU so feature math doesn't consume GPU VRAM
        xyz = model.get_xyz().detach().cpu()
        scales = model.get_scaling().detach().cpu()
        rotations = model.get_rotation().detach().cpu()
        opacities = model.get_opacity().detach().cpu()
        features = model.get_features().detach().cpu()
        
        N = xyz.shape[0]
        if N == 0:
            return _get_empty_gaussian_features()
            
        op_flat = opacities.squeeze(-1)
        active_mask = op_flat > 0.01
        active_count = int(active_mask.sum().item())
        active_ratio = float(active_count) / float(N) if N > 0 else 0.0
        
        transparent_ratio = float((op_flat < 0.05).sum().item()) / float(N)
        solid_ratio = float((op_flat > 0.80).sum().item()) / float(N)
        
        # Work with active points for geometric statistics if available
        if active_count > 5:
            geom_xyz = xyz[active_mask]
            geom_scales = scales[active_mask]
            geom_opacities = op_flat[active_mask]
            geom_rot = rotations[active_mask]
            geom_feat = features[active_mask]
        else:
            geom_xyz = xyz
            geom_scales = scales
            geom_opacities = op_flat
            geom_rot = rotations
            geom_feat = features
            
        M = geom_xyz.shape[0]
        
        # 1. Position Statistics
        centroid = geom_xyz.mean(dim=0).cpu().numpy()
        xyz_std = geom_xyz.std(dim=0).cpu().numpy()
        spatial_spread = float(xyz_std.mean())
        
        xyz_min = geom_xyz.min(dim=0).values.cpu().numpy()
        xyz_max = geom_xyz.max(dim=0).values.cpu().numpy()
        spatial_extent = xyz_max - xyz_min
        bounding_radius = float(torch.norm(geom_xyz - geom_xyz.mean(dim=0), dim=1).max().item())
        
        # 2. Scale & Scale Anisotropy Statistics
        scale_mean = float(geom_scales.mean().item())
        scale_std = float(geom_scales.std().item())
        scale_min = float(geom_scales.min().item())
        scale_max = float(geom_scales.max().item())
        
        # Anisotropy: ratio between max and min dimension per Gaussian ellipsoid
        s_max_axis = geom_scales.max(dim=1).values
        s_min_axis = torch.clamp(geom_scales.min(dim=1).values, min=1e-5)
        anisotropy = s_max_axis / s_min_axis
        anisotropy_mean = float(anisotropy.mean().item())
        anisotropy_std = float(anisotropy.std().item())
        degenerate_needle_ratio = float((anisotropy > 20.0).sum().item()) / float(M)
        
        # Gaussian volume proxy: product of scales along 3 axes
        vol_proxy = torch.prod(geom_scales, dim=1)
        mean_volume = float(vol_proxy.mean().item())
        
        # 3. Opacity Statistics
        opacity_mean = float(geom_opacities.mean().item())
        opacity_std = float(geom_opacities.std().item())
        
        # 4. Local Density & k-NN Analysis
        # Efficient PyTorch pairwise distance on a representative subsample
        if M > max_sample_points:
            sample_idx = torch.randperm(M, device=geom_xyz.device)[:max_sample_points]
            sample_xyz = geom_xyz[sample_idx]
            sample_scales = geom_scales[sample_idx]
            sample_op = geom_opacities[sample_idx]
            sample_feat = geom_feat[sample_idx]
        else:
            sample_xyz = geom_xyz
            sample_scales = geom_scales
            sample_op = geom_opacities
            sample_feat = geom_feat
            
        S = sample_xyz.shape[0]
        if S > 5:
            # Pairwise distance matrix (S x S)
            dists = torch.cdist(sample_xyz, sample_xyz, p=2)
            # Fill diagonal with infinity to exclude self-distance
            dists.fill_diagonal_(float('inf'))
            
            # Top-k nearest neighbors (k=4)
            k = min(4, S - 1)
            knn_vals, knn_indices = torch.topk(dists, k=k, dim=1, largest=False)
            
            nn1_dists = knn_vals[:, 0]
            mean_nn_dist = float(nn1_dists.mean().item())
            std_nn_dist = float(nn1_dists.std().item())
            min_nn_dist = float(nn1_dists.min().item())
            max_nn_dist = float(nn1_dists.max().item())
            median_nn_dist = float(nn1_dists.median().item())
            
            density_variation = std_nn_dist / (mean_nn_dist + 1e-6)
            
            # Outlier detection: isolated Gaussians with nearest neighbor > 3x median
            outlier_threshold = 3.0 * median_nn_dist
            isolated_ratio = float((nn1_dists > outlier_threshold).sum().item()) / float(S)
            
            # 5. Local Structural Consistency between nearest neighbors
            # Compare scale, opacity, and color between each point and its 1-NN
            nn1_idx = knn_indices[:, 0]
            nn1_scales = sample_scales[nn1_idx]
            nn1_op = sample_op[nn1_idx]
            nn1_feat = sample_feat[nn1_idx]
            
            # Relative scale discrepancy
            scale_diff = torch.abs(sample_scales.mean(dim=1) - nn1_scales.mean(dim=1))
            scale_sum = sample_scales.mean(dim=1) + nn1_scales.mean(dim=1) + 1e-6
            rel_scale_inconsistency = float((scale_diff / scale_sum).mean().item())
            
            # Opacity discrepancy
            opacity_inconsistency = float(torch.abs(sample_op - nn1_op).mean().item())
            
            # Local color discrepancy: distance in RGB space between 1-NNs
            color_inconsistency = float(torch.norm(sample_feat - nn1_feat, dim=1).mean().item())
        else:
            mean_nn_dist = 0.1
            std_nn_dist = 0.0
            min_nn_dist = 0.1
            max_nn_dist = 0.1
            median_nn_dist = 0.1
            density_variation = 0.0
            isolated_ratio = 0.0
            rel_scale_inconsistency = 0.0
            opacity_inconsistency = 0.0
            color_inconsistency = 0.0

    return {
        # Counts
        "total_gaussians": int(N),
        "active_gaussians": active_count,
        "active_ratio": float(active_ratio),
        "transparent_ratio": float(transparent_ratio),
        "solid_ratio": float(solid_ratio),
        # Positions
        "centroid_x": float(centroid[0]),
        "centroid_y": float(centroid[1]),
        "centroid_z": float(centroid[2]),
        "spatial_spread": float(spatial_spread),
        "spatial_extent_x": float(spatial_extent[0]),
        "spatial_extent_y": float(spatial_extent[1]),
        "spatial_extent_z": float(spatial_extent[2]),
        "bounding_radius": float(bounding_radius),
        # Scales & Anisotropy
        "scale_mean": float(scale_mean),
        "scale_std": float(scale_std),
        "scale_min": float(scale_min),
        "scale_max": float(scale_max),
        "anisotropy_mean": float(anisotropy_mean),
        "anisotropy_std": float(anisotropy_std),
        "degenerate_needle_ratio": float(degenerate_needle_ratio),
        "mean_volume": float(mean_volume),
        # Opacities
        "opacity_mean": float(opacity_mean),
        "opacity_std": float(opacity_std),
        # Density & Structure
        "mean_nn_dist": float(mean_nn_dist),
        "std_nn_dist": float(std_nn_dist),
        "min_nn_dist": float(min_nn_dist),
        "max_nn_dist": float(max_nn_dist),
        "density_variation": float(density_variation),
        "isolated_ratio": float(isolated_ratio),
        "rel_scale_inconsistency": float(rel_scale_inconsistency),
        "opacity_inconsistency": float(opacity_inconsistency),
        "color_inconsistency": float(color_inconsistency),
    }


def _get_empty_gaussian_features() -> dict:
    return {
        "total_gaussians": 0,
        "active_gaussians": 0,
        "active_ratio": 0.0,
        "transparent_ratio": 1.0,
        "solid_ratio": 0.0,
        "centroid_x": 0.0,
        "centroid_y": 0.0,
        "centroid_z": 0.0,
        "spatial_spread": 0.0,
        "spatial_extent_x": 0.0,
        "spatial_extent_y": 0.0,
        "spatial_extent_z": 0.0,
        "bounding_radius": 0.0,
        "scale_mean": 0.0,
        "scale_std": 0.0,
        "scale_min": 0.0,
        "scale_max": 0.0,
        "anisotropy_mean": 1.0,
        "anisotropy_std": 0.0,
        "degenerate_needle_ratio": 0.0,
        "mean_volume": 0.0,
        "opacity_mean": 0.0,
        "opacity_std": 0.0,
        "mean_nn_dist": 0.0,
        "std_nn_dist": 0.0,
        "min_nn_dist": 0.0,
        "max_nn_dist": 0.0,
        "density_variation": 0.0,
        "isolated_ratio": 0.0,
        "rel_scale_inconsistency": 0.0,
        "opacity_inconsistency": 0.0,
        "color_inconsistency": 0.0,
    }
