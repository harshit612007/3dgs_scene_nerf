"""
Feature Fusion and Normalization for 3D Gaussian Splatting Quality Assessment.
Combines Gaussian-level structural/physical features and rendered multi-view image features
into a unified representation for quality evaluation and regression models.
Includes speckle noise rejection and surface polarization for explicit 3DGS representations.
"""

import numpy as np


def fuse_quality_features(gaussian_features: dict, image_features: dict) -> dict:
    """
    Fuses Gaussian-level features and rendered multi-view image features
    into a comprehensive feature dictionary.
    
    Args:
        gaussian_features: Output from extract_gaussian_features().
        image_features: Output from extract_multiview_image_features().
        
    Returns:
        dict: Complete fused feature dictionary with normalized representations.
    """
    fused = {}
    fused.update(gaussian_features)
    fused.update(image_features)
    
    # 1. Active Gaussian Ratio
    fused["norm_active_ratio"] = float(np.clip(fused.get("active_ratio", 0.0), 0.0, 1.0))
    
    # 2. Surface Polarization Index (P_polar)
    # Converged 3DGS has bimodal opacities (solid foreground > 0.7 and culled background < 0.05).
    # Unoptimized random clouds have uniform opacity ~0.5 with zero standard deviation and zero solid ratio.
    op_std = fused.get("opacity_std", 0.0)
    solid_ratio = fused.get("solid_ratio", 0.0)
    surface_polar = np.clip((op_std * 2.0 + solid_ratio) / 1.0, 0.0, 1.0)
    fused["norm_surface_polarization"] = float(surface_polar)
    
    # 3. Speckle Noise Rejection (R_speckle)
    # High-frequency speckle from random floating dots produces high high-frequency energy ratio (> 0.25).
    # Natural coherent object renders have low high-frequency energy ratio (< 0.12).
    hf_energy = fused.get("img_hf_energy_ratio_mean", 0.0)
    speckle_penalty = np.clip((hf_energy - 0.10) / 0.30, 0.0, 1.0)
    speckle_rejection = float(1.0 - speckle_penalty)
    fused["norm_speckle_rejection"] = speckle_rejection
    
    # 4. Geometric Compactness / Regularity
    # In unformed clouds, spatial spread is large (~1.7+ in [-3,3] box).
    # In converged scenes, points concentrate tightly on the object (spread ~0.5 - 0.8).
    spread = fused.get("spatial_spread", 1.5)
    spatial_compactness = np.clip(1.0 - max(0.0, spread - 0.75) / 1.2, 0.0, 1.0)
    
    needle_penalty = fused.get("degenerate_needle_ratio", 0.0)
    density_var = fused.get("density_variation", 0.0)
    isolated_pen = fused.get("isolated_ratio", 0.0)
    
    geom_regularity = (
        0.40 * spatial_compactness +
        0.30 * (1.0 - np.clip(needle_penalty, 0.0, 1.0)) +
        0.15 * (1.0 - np.clip(density_var / 3.0, 0.0, 1.0)) +
        0.15 * (1.0 - np.clip(isolated_pen, 0.0, 1.0))
    )
    fused["norm_geometric_regularity"] = float(np.clip(geom_regularity, 0.0, 1.0))
    
    # 5. Visual Sharpness (Modulated by speckle rejection to prevent random noise from masquerading as sharpness)
    lap_var = fused.get("img_laplacian_var_mean", 0.0)
    raw_sharpness = 1.0 / (1.0 + np.exp(-150.0 * (lap_var - 0.010)))
    # True structural sharpness must be coherent, not high-frequency speckle
    coherent_sharpness = raw_sharpness * (0.3 + 0.7 * speckle_rejection)
    fused["norm_sharpness"] = float(np.clip(coherent_sharpness, 0.0, 1.0))
    
    # 6. Edge Richness (Also filtered for coherent object contours)
    edge_dens = fused.get("img_edge_density_mean", 0.0)
    # Normal object edge density is around 0.15 - 0.35. Extreme >0.60 indicates salt-and-pepper noise.
    if edge_dens > 0.50:
        edge_norm = 1.0 - np.clip((edge_dens - 0.50) / 0.30, 0.0, 0.8)
    else:
        edge_norm = np.clip(edge_dens / 0.25, 0.0, 1.0)
    fused["norm_edge_richness"] = float(np.clip(edge_norm * (0.3 + 0.7 * speckle_rejection), 0.0, 1.0))
    
    # 7. Visual Contrast
    contrast = fused.get("img_contrast_mean", 0.0)
    contrast_norm = float(np.clip(contrast / 0.20, 0.0, 1.0))
    fused["norm_contrast"] = contrast_norm
    
    # 8. Chromatic Consistency (penalizing random rainbow noise / color dissonance between neighbors)
    color_incons = fused.get("color_inconsistency", 0.0)
    chromatic_consistency = 1.0 - np.clip(max(0.0, color_incons - 0.06) / 0.30, 0.0, 1.0)
    fused["norm_chromatic_consistency"] = float(chromatic_consistency)
    
    # 9. Multi-View Consistency
    mvc = fused.get("multiview_consistency", 0.0)
    fused["norm_multiview_consistency"] = float(np.clip(mvc, 0.0, 1.0))
    
    # 10. Information Entropy
    norm_entropy = fused.get("img_normalized_entropy_mean", 0.0)
    fused["norm_entropy"] = float(np.clip(norm_entropy, 0.0, 1.0))
    
    # 11. Foreground Object/Scene Coverage
    cov = fused.get("img_foreground_coverage_mean", 0.0)
    fused["norm_coverage"] = float(np.clip(cov / 0.12, 0.0, 1.0))
    
    # 12. Gaussian Population & Density (prevents 200 ellipsoids from scoring high)
    active_count = fused.get("active_gaussians", 0)
    fused["norm_population"] = float(np.clip(active_count / 1200.0, 0.0, 1.0))
    
    # 13. Training Loss Grounding (if loss is available)
    loss = fused.get("training_loss", None)
    if loss is not None and loss > 0:
        fused["norm_loss_quality"] = float(np.clip(1.0 - (loss - 0.05) / 0.35, 0.0, 1.0))
    else:
        fused["norm_loss_quality"] = 0.5
    
    return fused


def get_feature_vector(fused_features: dict) -> np.ndarray:
    """
    Extracts a canonical 1D floating-point numpy vector from fused features
    for use in future learned regression / neural network estimators.
    
    Returns:
        np.ndarray: 1D array of ordered feature values.
    """
    vector_keys = [
        "norm_sharpness",
        "norm_edge_richness",
        "norm_contrast",
        "norm_multiview_consistency",
        "norm_geometric_regularity",
        "norm_surface_polarization",
        "norm_speckle_rejection",
        "norm_active_ratio",
        "norm_entropy",
        "img_laplacian_var_mean",
        "img_mean_edge_grad_mean",
        "img_edge_density_mean",
        "img_contrast_mean",
        "img_brightness_mean",
        "img_color_variance_mean",
        "active_ratio",
        "anisotropy_mean",
        "degenerate_needle_ratio",
        "opacity_mean",
        "opacity_std",
        "solid_ratio",
        "density_variation",
        "isolated_ratio",
        "spatial_spread",
    ]
    return np.array([float(fused_features.get(k, 0.0)) for k in vector_keys], dtype=np.float32)
